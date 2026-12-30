# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 S5b-P FORMHP-PEER-ROWS: the field tails of a 3080's expert arena, emptied by PF2b's place swap, become that peer's STAGE POOL.

(S5b-P, the BAR1 finding): a 3080's experts are born in ONE exportable VMM allocation per layer that is dma-buf exported and bound
into the 5090 through BAR1 (formhp_swap_direct). Unmapping / re-mapping rows would leave the 5090's BAR1 binding on stale memory -- so nothing is
unmapped: the rows stay mapped and exported, and the transient stage memory of PF2b allocates INTO them through a ``torch.cuda.MemPool`` over a
pluggable allocator (PyTorch ``CUDAPluggableAllocator``, BSD: "one pool per owner"). Conditions: (1) the pool never allocates beyond the
lent rows -- an overflow is a named refusal to PF2b (OOM inside the pool), never a fallback into the normal allocator; (2) RETURN only with an empty
pool, a hanging stage never blocks the 3080's decode (the RETURN is refused, nothing waits); (3) an effect line (lend, return, pool peak, NACK).

ORDER (PF2b's episode; the move mechanism is PF2b's place swap -- formhp_pf2b_xfer.PlaceSwap / DeviceXferOps --, there is no second one):
  begin  place swap: the coldest tail experts -> free 5090 rows, the rest compacted down (committed) | the host sets the cascade bound of the tier and
         sends ROWS LEND (cells (layer, -1, tier, rows kept, 0)) | the peer checks no live expert of its tier sits at/above the rows kept (else NACK),
         registers every field tail [base + off + kept x per, base + off + slots x per) with the allocator, acks | the stage runs under ``stage_pool()``
  end    the stage's tensors are freed | the host sends ROWS RETURN | the peer drops the pool; live bytes 0 -> the tails leave the allocator, ack;
         else NACK (the host asks again at its next event; the bound stays -- no expert is placed into rows a stage still uses) | place swap restore

v100lend-peer-1110 (contract): the V100 seat is a peer too -- the SAME record, the same codes, a second BACKEND: the 3080 keeps the pool below
(its arena is exported into the 5090's BAR1, nothing may be un-mapped), a V100 RELEASES -- ``ReleaseLend`` un-maps the lent tails' whole chunks of its VMM arena (a 0xFF replacement page
covers every VA, no address moves) and maps them again on RETURN (formhp_v100_peer: guard at the round edge, VMM work on the lend thread in a quiet window, ack at completion). This file is
loaded by the V100 peer BY PATH (``python -I``): every flliper dependency below is package-relative and host-only.

PEER (3080: the pool; a V100 seat: ``register_release`` / ``ReleaseLend`` further down):
  ``register_born``  at construction (after the BAR1 adoption): every MoE layer's BornArena (base pointer + LayerLayout); compiles the allocator.
  ``apply``          the ROWS record at this peer's round boundary (PeerControl._apply_one); never raises, a refusal is a NACK.
  ``stage_pool``     the context PF2b's stage allocates in on this peer: ``torch.cuda.use_mem_pool`` of the pool; no lent rows -> StageRefused.
HOST:
  ``host_send`` / ``host_result``  the record from PF2b's step machine (scheduler thread) and its outcome; a NACK of a LEND marks the card not lendable.

S4d (formhp-vramboss-s4-1109, Hauptverteiler peer room): ``OP_LEND_ROOM`` = the same LEND record, but the peer's NORMAL prefill rounds then allocate in the tails
(``stage_pool(spill=True)``, ``fhpr_malloc_spill``: the tails first, then cudaMalloc -- the overflow table frees with cudaFree). ``pool_free_mib`` is published on the
board (``ST_PV_POOL``) so the host's width fit counts it. PF2b's pool (``OP_LEND``) keeps its no-overflow rule.

Switch ``FLLIPER_FORMHP_PEER_ROWS`` (default ON; 0 = nothing registered, every ROWS of this tier refused, the household lends nothing on a peer).
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import hashlib
import logging
import os
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PEER-ROWS"
FE_NAME = "peer-rows"
OP_LEND = 1
OP_RETURN = 2
#: formhp-vramboss-s4-1109 S4d: a LEND for the NORMAL prefill path (the Hauptverteiler's peer room): the same record as OP_LEND, but the peer then allocates its
#: prefill rounds' tensors in the tails (``stage_pool(spill=True)``). OP_LEND (PF2b) leaves the normal rounds on the normal allocator.
OP_LEND_ROOM = 3
#: formhp-pf2b-xput-1123 (plan 0a item 5: an exchange instead of overwriting, between the 3080s as well): the fourth ROWS
#: op -- this card WRITES runs of its own expert rows straight into rows of ANOTHER card's arena over that card's BAR1 (formhp_swap_direct: the 3080s bind each
#: other since formhp-p2ppeers-1123). The record changes no table and lends nothing: the host names rows whose content it owns for the episode.
OP_XPUT = 0
XPUT_MAGIC = 0x58505554          # "XPUT": word 4 of every cell of the op (a LEND / RETURN cell carries a small row count there)
NACK_XPUT_NO_PATH = 0xF030       # no 3080 <-> 3080 path on this card (the boot probe did not pass / switched off / no executor registered)
NACK_XPUT_MALFORMED = 0xF031
NACK_XPUT_FAILED = 0xF032        # the move job was not taken or raised: NOTHING is guaranteed written -- the host fills / restores those rows another way


def xput_runs_of(items: Any) -> list:
    """``items`` = (src_layer, src_row, dst_seat, dst_layer, dst_row) per expert -> runs (src_layer, src_row0, n, dst_seat, dst_layer, dst_row0): consecutive
    source AND destination rows of one (src layer, seat, dst layer) are one run -- a card's 1236 experts for the other card are a few dozen cells."""
    out: list = []
    for sl, sr, ds, dl, dr in sorted((int(a), int(b), int(c), int(d), int(e)) for a, b, c, d, e in items):
        if out and out[-1][0] == sl and out[-1][3] == ds and out[-1][4] == dl and out[-1][1] + out[-1][2] == sr and out[-1][5] + out[-1][2] == dr \
                and out[-1][2] < 0x7FFF:
            out[-1][2] += 1
        else:
            out.append([sl, sr, 1, ds, dl, dr])
    return [tuple(r) for r in out]


def xput_cells(tier: int, runs: Any) -> np.ndarray:
    """The cells of one card's XPUT: (src_layer | dst_layer << 8 | dst_seat << 16, src_row0 | n << 16, tier, dst_row0, XPUT_MAGIC)."""
    rows = []
    for sl, sr, n, ds, dl, dr in runs:
        sl, sr, n, ds, dl, dr = int(sl), int(sr), int(n), int(ds), int(dl), int(dr)
        if not (0 <= sl < 256 and 0 <= dl < 256 and 0 <= ds < 128 and 0 <= sr < 65536 and 0 < n < 32768 and 0 <= dr < (1 << 30)):
            raise ValueError(f"{MARK}: an XPUT run outside the cell's words: {(sl, sr, n, ds, dl, dr)}")
        rows.append([sl | (dl << 8) | (ds << 16), sr | (n << 16), int(tier), dr, XPUT_MAGIC])
    return np.asarray(rows, dtype=np.int32).reshape(-1, 5)


def xput_decode(cells: Any) -> list:
    """The runs of XPUT cells (one card's): (src_layer, src_row0, n, dst_seat, dst_layer, dst_row0). ValueError for a cell that is no XPUT cell."""
    out = []
    for w0, w1, _t, w3, w4 in np.asarray(cells, dtype=np.int64).reshape(-1, 5).tolist():
        if int(w4) != XPUT_MAGIC or w0 < 0 or w1 < 0 or w3 < 0:
            raise ValueError(f"cell {(w0, w1, _t, w3, w4)} is no XPUT cell")
        out.append((int(w0) & 0xFF, int(w1) & 0xFFFF, int(w1) >> 16, (int(w0) >> 16) & 0x7F, (int(w0) >> 8) & 0xFF, int(w3)))
    return out


#: PEER: the executor of an XPUT on this card (``formhp_swap_direct.peer_xput``; None = no 3080 <-> 3080 path here) and its counters
_XPUT: Dict[str, Any] = {"fn": None, "end": None, "jobs": 0, "experts": 0, "bytes": 0, "ms": 0.0, "nacks": 0, "last": ""}


def register_xput(fn: Any, end: Any = None) -> None:
    """PEER (construction): ``fn(runs, job, data) -> (bytes moved or None, why)`` -- None = nothing guaranteed written (the record is NACKed); ``data`` = this
    card's data plane (``PeerControl.data``: its arena blocks). ``end()`` = called at every ROWS RETURN (the episode is over on this card)."""
    _XPUT["fn"], _XPUT["end"] = fn, end


def xput_stats() -> Dict[str, Any]:
    return dict(_XPUT, fn=_XPUT["fn"] is not None)


ALIGN = 512

#: this process's born arena geometry {layer: (base, LayerLayout)}, its tier, why not registered, the rows each lent layer keeps for experts,
#: the allocator (ctypes lib + path), the pool, counters
_ST: Dict[str, Any] = {"geo": {}, "tier": None, "why": "not registered", "lent": {}, "lib": None, "path": None, "pool": None, "spill_pool": None, "pass_pool": None, "room_mode": False,
                       "lends": 0, "returns": 0, "nacks": 0, "return_nacks": 0, "stage_refused": 0, "release": None}
#: host: cards whose peer refused a LEND (NACK) -- the household lends nothing there any more this boot
HOST_NOT_LENDABLE: Dict[int, str] = {}
#: formhp-shadow-card-1111 D3: the shadow books of this card (each ``PeerSwapData`` registers ``_drop_tailed``) -- a LEND that takes a layer's
#: tail into the pool drops the shadows on those homes HERE, so no book ever promises a READY copy on a lent row
_BOOKS: list = []


def register_shadow_book(fn: Any) -> None:
    """One card-side shadow book joins the ROWS drop (idempotent per callable; ``PeerSwapData.__init__`` calls it)."""
    if fn not in _BOOKS:
        _BOOKS.append(fn)


def drop_tailed_shadows(layer: int, kept: int) -> None:
    """Tell every registered book: rows ``>= kept`` of ``layer`` left the arena with this LEND (tier = this peer's own). Never raises."""
    try:
        t = _ST.get("tier")
        for fn in list(_BOOKS):
            try:
                fn(int(layer), int(kept), int(t or 0))
            except Exception:  # noqa: BLE001 -- an instrument on the lend path
                pass
    except Exception:  # noqa: BLE001
        pass
#: pf2bfix2-1110: a NACK carries (layer, code, a, b) = 4 x u16; ``code`` < 0xF000 is an expert id (a live expert in the
#: lent tail: this EPISODE). Only the PERMANENT codes ban a card for the boot -- the peer cannot lend at all (no geometry / no backend / a layer it does not know);
#: every other refusal ends THIS episode only, named and counted, and the card stays lendable (the household cap is re-measured at the next planning event).
NACK_NO_GEOMETRY, NACK_NO_BACKEND, NACK_DENSE_ROWS, NACK_LAYER_UNKNOWN = 0xF001, 0xF002, 0xF003, 0xF004
NACK_BUSY, NACK_DECOMMIT_FAILED, NACK_REBACK_OOM, NACK_SLOT_STATE, NACK_RANGE_TABLE_FULL, NACK_POOL_LIVE = 0xF010, 0xF011, 0xF012, 0xF013, 0xF014, 0xF015
#: armskip-1110 (review pf2bfix2 d2): the tier map could not be read for the guard (no proof the tails are empty) -- an episode refusal with its own code (it was 0 = "expert 0")
NACK_TIERMAP_UNREADABLE = 0xF016
PERMANENT_NACK_CODES = (NACK_NO_GEOMETRY, NACK_NO_BACKEND, NACK_LAYER_UNKNOWN)
NACK_NAMES = {NACK_NO_GEOMETRY: "NO_GEOMETRY", NACK_NO_BACKEND: "NO_BACKEND", NACK_DENSE_ROWS: "DENSE_ROWS", NACK_LAYER_UNKNOWN: "LAYER_UNKNOWN", NACK_BUSY: "BUSY",
              NACK_DECOMMIT_FAILED: "DECOMMIT_FAILED", NACK_REBACK_OOM: "REBACK_OOM", NACK_SLOT_STATE: "SLOT_STATE", NACK_RANGE_TABLE_FULL: "RANGE_TABLE_FULL",
              NACK_POOL_LIVE: "POOL_LIVE", NACK_TIERMAP_UNREADABLE: "TIERMAP_UNREADABLE"}
#: host: refusals of ROWS LEND by class and by code (FEATURE-EFFECT peer-rows ``host_nacks_boot`` / ``host_nacks_episode``)
HOST_NACKS: Dict[str, int] = {"boot": 0, "episode": 0}
HOST_NACK_CODES: Dict[int, int] = {}
#: card -> (code, how many episode refusals in a row with that code); a granted LEND resets it (the repetition is named, never a ban)
HOST_NACK_STREAK: Dict[int, Tuple[int, int]] = {}
_LENDABLE_SAID: set = set()
_SEQ = [0]


class StageRefused(RuntimeError):
    """PF2b's stage may not allocate on this peer (no lent rows / no allocator): the episode does not run (named), nothing falls back."""


def enabled() -> bool:
    try:
        from .environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_ROWS.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        return str(os.environ.get("FLLIPER_FORMHP_PEER_ROWS", "1")).strip().lower() not in ("0", "false", "off", "no")


def reset_for_tests() -> None:
    _ST.update(geo={}, tier=None, why="not registered", lent={}, lib=None, path=None, pool=None, spill_pool=None, pass_pool=None, room_mode=False, lends=0, returns=0,
               nacks=0, return_nacks=0, stage_refused=0, room_rounds=0, release=None)
    _ST["alloc"] = {}
    HOST_NOT_LENDABLE.clear()
    HOST_NACKS.update(boot=0, episode=0)
    HOST_NACK_CODES.clear()
    HOST_NACK_STREAK.clear()
    _LENDABLE_SAID.clear()
    _HOST["driver"] = None
    _SEQ[0] = 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the allocator: first fit over the registered ranges; NULL when nothing fits (torch raises OOM inside the pool -- never a fallback)
# ---------------------------------------------------------------------------------------------------------------------------------------------
ALLOC_SRC = r"""
#define _GNU_SOURCE
#include <stddef.h>
#include <stdint.h>
#include <pthread.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <sys/types.h>
#define MAXR 4096
#define MAXB 65536
#define MAXS 4096
typedef struct { uintptr_t b, n; } R;
static R rg[MAXR]; static int nr = 0;
static R bl[MAXB]; static int nb = 0;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static size_t live = 0, peak = 0, fails = 0, total = 0, maxreq = 0;   /* formhp-vramboss-s4d-1109 D2: the largest SINGLE request the pool saw (boot max, kept across lends) */
/* formhp-vramboss-s4-1109 S4d: the overflow table of the NORMAL prefill path's pool (fhpr_malloc_spill): blocks that did not fit the lent tails and came from cudaMalloc */
static R sp[MAXS]; static int ns = 0; static size_t spill_live = 0, spill_peak = 0, spills = 0;
static size_t fr = 0;   /* formhp-roomalias-1111 B5(1): counts every RETURNED alias block (bl[] only, never spill/unknown) -- the
                           event the arena's busy latch hangs on: fhpr_free itself moves the epoch, no manual note needed */
typedef int (*cmalloc_t)(void**, size_t); typedef int (*cfree_t)(void*);
static cmalloc_t cm_ov = NULL; static cfree_t cf_ov = NULL;   /* a seam for tests: the CUDA entry points (default: dlsym) */
void fhpr_set_cuda(void* m, void* f) { cm_ov = (cmalloc_t)m; cf_ov = (cfree_t)f; }
int fhpr_reset(void) { pthread_mutex_lock(&mu); int ok = (nb == 0); if (ok) { nr = 0; peak = 0; } pthread_mutex_unlock(&mu); return ok; }
int fhpr_add(uintptr_t b, uintptr_t n) { pthread_mutex_lock(&mu); int ok = nr < MAXR; if (ok) { rg[nr].b = b; rg[nr].n = n; nr++; }
  pthread_mutex_unlock(&mu); return ok; }
/* nemochonk-1223 (FORMHP-ROOM-VA): fhpr_add that joins the range with a registered neighbour it touches -- a room that grows in two steps is one piece for a block larger than either step.
   Blocks know addresses, not ranges: joining under a live block changes nothing for it. */
int fhpr_add_joined(uintptr_t b, uintptr_t n) { pthread_mutex_lock(&mu);
  uintptr_t s = b, e = b + n; int k = 0;
  for (int r = 0; r < nr; r++) { uintptr_t rs = rg[r].b, re = rs + rg[r].n; if (re == s) s = rs; else if (rs == e) e = re; else rg[k++] = rg[r]; }
  int ok = k < MAXR; if (ok) { rg[k].b = s; rg[k].n = e - s; nr = k + 1; }
  pthread_mutex_unlock(&mu); return ok; }
int fhpr_nranges(void) {   /* formhp-roomalias-1111 B7: the TRUE count of registered ranges -- a cut SPLITS a range, so the Python
   wrapper keeps its pre-count _nr exact from this instead of subtracting the batch length (splits counted). */
  pthread_mutex_lock(&mu); int v = nr; pthread_mutex_unlock(&mu); return v; }
size_t fhpr_maxreq(void) { return maxreq; }
size_t fhpr_live(void) { return live; } size_t fhpr_peak(void) { return peak; } size_t fhpr_fails(void) { return fails; }
size_t fhpr_spill_live(void) { return spill_live; } size_t fhpr_spill_peak(void) { return spill_peak; } size_t fhpr_spills(void) { return spills; }
int fhpr_spill_blocks(void) { return ns; }
size_t fhpr_total(void) { size_t t = 0; for (int i = 0; i < nr; i++) t += rg[i].n; return t; } int fhpr_blocks(void) { return nb; }
static uintptr_t up(uintptr_t x) { return (x + 511u) & ~(uintptr_t)511u; }
static uintptr_t dn(uintptr_t x) { return x & ~(uintptr_t)511u; }
/* formhp-alias-busy-1112 F1: the placement policy. 0 = first fit from the BOTTOM of the registered ranges (the old rule, every other user of this source);
   1 = TOP-DOWN: the highest registered range that holds the block, the block at the TOP end of its gap. The arena hands cells back from the LOW end of every
   held range (the map-up to k rows re-covers rows [rows_on, k) first), so a live block at the low end blocked every partial return (alias busy); at the top end
   it is the last thing a return needs. Set per instance (fhpr_set_topdown) -- the peer instance of this source keeps the old rule. */
static int topdown = 0;
void fhpr_set_topdown(int v) { pthread_mutex_lock(&mu); topdown = v ? 1 : 0; pthread_mutex_unlock(&mu); }
int fhpr_topdown(void) { pthread_mutex_lock(&mu); int v = topdown; pthread_mutex_unlock(&mu); return v; }
static void* tail_alloc_top(uintptr_t n) {   /* top-down fit (the caller holds mu). formhp-alias-busy-1112 A2: the block goes where it sits HIGHEST RELATIVE TO ITS OWN RANGE ((c-lo)/len over every range
   that holds it, the top of the highest gap of each) -- a range is not filled to the bottom before the next gets a block: a give-back needs the LOW rows of EVERY range, so the live pool
   must spread over the tops of all of them. Ties: the higher address. */
  uintptr_t best_c = 0, best_lo = 0, best_len = 0, best_b = 0; int have = 0;
  for (int r = 0; r < nr; r++) {
    uintptr_t lo = up(rg[r].b), e = rg[r].b + rg[r].n;
    if (e < lo + n) continue;
    uintptr_t c = dn(e - n); int moved = 1, fail = 0;
    while (moved && !fail) { moved = 0;
      for (int i = 0; i < nb; i++) if (bl[i].b < c + n && c < bl[i].b + bl[i].n) {
        if (bl[i].b < lo + n) { fail = 1; break; }
        c = dn(bl[i].b - n); moved = 1; } }
    if (fail || c < lo) continue;
    uintptr_t len = e - lo; if (len == 0) continue;
    /* compare (c-lo)/len against the best by cross multiplication in long double (no overflow, no rounding for the sizes in play) */
    int better = !have;
    if (have) {
      long double a = (long double)(c - lo) / (long double)len, b = (long double)(best_c - best_lo) / (long double)best_len;
      better = a > b || (a == b && rg[r].b > best_b);
    }
    if (better) { best_c = c; best_lo = lo; best_len = len; best_b = rg[r].b; have = 1; }
  }
  if (!have || nb >= MAXB) return NULL;
  bl[nb].b = best_c; bl[nb].n = n; nb++; live += n; if (live > peak) peak = live;
  return (void*)best_c;
}
static void* tail_alloc(uintptr_t n) {   /* first fit over the registered ranges (the caller holds mu); topdown = 1: the top-down policy above */
  if (topdown) return tail_alloc_top(n);
  void* out = NULL;
  for (int r = 0; r < nr && !out && nb < MAXB; r++) {
    uintptr_t c = up(rg[r].b), e = rg[r].b + rg[r].n;
    int moved = 1;
    while (moved && c + n <= e) { moved = 0;
      for (int i = 0; i < nb; i++) if (bl[i].b < c + n && c < bl[i].b + bl[i].n) { c = up(bl[i].b + bl[i].n); moved = 1; } }
    if (c + n <= e) { bl[nb].b = c; bl[nb].n = n; nb++; live += n; if (live > peak) peak = live; out = (void*)c; }
  }
  return out;
}
/* formhp-pf2b-small-1122 (43) (Z1B62 20fd869e24 13:01:23Z: after every PF2b episode the last stage's card refused RETURN 2657 times, "22 MiB live in 2
   block(s)", and the largest python tensor in the lent rows had 256 BYTES): torch's SMALL-pool segments (2 MiB, tensors <= 1 MiB) of the stage thread lie in
   the lent rows, and what other modules cache at first use is born there and never dies (the GDN chunk tables, the QSA row-bound accumulator, the RoPE
   bad-position counter "address fixed for the life of the process"). The same finding as formhp-central-1118 jj on the host's alias, the same remedy for
   PF2b's pool: a block up to st_small_max comes from cudaMalloc, never from a lent row -- its own table, NOT part of RETURN's "empty pool" (live +
   spill_live), bounded by st_small_cap (beyond it: the tails, as before). 0 = off (every other user of this source). */
static R sm[MAXS]; static int nsm = 0; static uintptr_t st_small_max = 0, st_small_cap = 0;
static size_t st_small_live = 0, st_small_peak = 0, st_smalls = 0, st_small_full = 0;
void fhpr_set_stage_small(size_t max, size_t cap) { pthread_mutex_lock(&mu); st_small_max = (uintptr_t)max; st_small_cap = (uintptr_t)cap; pthread_mutex_unlock(&mu); }
size_t fhpr_stage_small_live(void) { return st_small_live; } size_t fhpr_stage_small_peak(void) { return st_small_peak; }
size_t fhpr_stage_smalls(void) { return st_smalls; } size_t fhpr_stage_small_full(void) { return st_small_full; } int fhpr_stage_small_blocks(void) { return nsm; }
static void* stage_small_alloc(uintptr_t n) {   /* the caller holds mu and has checked n <= st_small_max; NULL = the cap is reached or the driver has none */
  void* out = NULL;
  if (nsm < MAXS && st_small_live + n <= st_small_cap) {
    cmalloc_t cm = cm_ov ? cm_ov : (cmalloc_t)dlsym(RTLD_DEFAULT, "cudaMalloc");
    void* q = NULL;
    if (cm && cm(&q, (size_t)n) == 0 && q) { sm[nsm].b = (uintptr_t)q; sm[nsm].n = n; nsm++; st_small_live += n; if (st_small_live > st_small_peak) st_small_peak = st_small_live; st_smalls++; out = q; }
  }
  if (!out) st_small_full++;
  return out;
}
void* fhpr_malloc(ssize_t size, int device, void* stream) {
  (void)device; (void)stream; uintptr_t n = up((uintptr_t)size);
  pthread_mutex_lock(&mu);
  if (n > maxreq) maxreq = n;
  void* out = NULL;
  if (st_small_max && n <= st_small_max) out = stage_small_alloc(n);
  if (!out) out = tail_alloc(n);
  if (!out) fails++;
  pthread_mutex_unlock(&mu); total++; return out;
}
/* (45) Z1B64 ab90f208c2 13:53:48Z: the stage PASS does not allocate through fhpr_malloc -- only the BUILD does; the pass runs in the pool over
   fhpr_malloc_spill (formhp-pf2b-layerbound-1121 (26): the lent tails first, an overflow from cudaMalloc, counted). (43) therefore took the build's 3-4
   small segments out of the rows ("stage_small_taken=3 stage_small_full=0") and left the pass's one in ("2 MiB live in 1 block(s)", its 24 tensors
   allocated below formhp_pf2b_stagesvc._block). The pass pool gets its OWN entry: fhpr_malloc_spill's rules + the stage-small route. fhpr_malloc_spill
   itself -- the normal prefill round's room pool -- does not change. */
void* fhpr_malloc_stage(ssize_t size, int device, void* stream) {
  (void)device; (void)stream; uintptr_t n = up((uintptr_t)size);
  pthread_mutex_lock(&mu);
  if (n > maxreq) maxreq = n;
  void* out = NULL;
  if (st_small_max && n <= st_small_max) out = stage_small_alloc(n);
  if (!out) out = tail_alloc(n);
  if (!out && ns < MAXS) {
    cmalloc_t cm = cm_ov ? cm_ov : (cmalloc_t)dlsym(RTLD_DEFAULT, "cudaMalloc");
    void* q = NULL;
    if (cm && cm(&q, (size_t)n) == 0 && q) { sp[ns].b = (uintptr_t)q; sp[ns].n = n; ns++; spill_live += n; if (spill_live > spill_peak) spill_peak = spill_live; spills++; out = q; }
  }
  if (!out) fails++;
  pthread_mutex_unlock(&mu); total++; return out;
}
/* formhp-vramboss-s4-1109 S4d: the normal prefill path's pool -- the lent tails first; when they are full, cudaMalloc (found with dlsym, no CUDA header) and the block
   goes into the overflow table, so fhpr_free can hand it back with cudaFree. PF2b's pool (fhpr_malloc) keeps NO overflow (S5b-P condition 1). */
/* formhp-central-1118 jj (P2B56 3bc0735356 10:18-10:25Z: a 9874 MiB room stayed owed 7 min, 5090 experts 4500 -> 1367 rows, bs8 100-120 tok/s): torch's
   SMALL-pool segments (2 MiB, tensors < 1 MiB) of the pass stream lived for minutes inside the lent rows -- one in any layer caps every partial give-back
   (alias_free_level is one level for all layers). Per instance (fhpr_set_small_spill): a block up to small_max goes straight to the cudaMalloc spill, never
   into a lent row. 0 = off (every other user of this source). */
static uintptr_t small_max = 0; static size_t small_spills = 0;
void fhpr_set_small_spill(size_t v) { pthread_mutex_lock(&mu); small_max = (uintptr_t)v; pthread_mutex_unlock(&mu); }
size_t fhpr_small_spills(void) { return small_spills; }
void* fhpr_malloc_spill(ssize_t size, int device, void* stream) {
  (void)device; (void)stream; uintptr_t n = up((uintptr_t)size);
  pthread_mutex_lock(&mu);
  if (n > maxreq) maxreq = n;
  int small = (small_max && n <= small_max);
  void* out = small ? NULL : tail_alloc(n);
  if (small) small_spills++;
  if (!out && ns < MAXS) {
    cmalloc_t cm = cm_ov ? cm_ov : (cmalloc_t)dlsym(RTLD_DEFAULT, "cudaMalloc");
    void* q = NULL;
    if (cm && cm(&q, (size_t)n) == 0 && q) { sp[ns].b = (uintptr_t)q; sp[ns].n = n; ns++; spill_live += n; if (spill_live > spill_peak) spill_peak = spill_live; spills++; out = q; }
  }
  if (!out) fails++;
  pthread_mutex_unlock(&mu); total++; return out;
}
void fhpr_free(void* p, ssize_t size, int device, void* stream) {
  (void)size; (void)device; (void)stream; pthread_mutex_lock(&mu);
  int done = 0;
  for (int i = 0; i < nb; i++) if (bl[i].b == (uintptr_t)p) { live -= bl[i].n; bl[i] = bl[nb - 1]; nb--; fr++; done = 1; break; }
  if (!done) for (int i = 0; i < ns; i++) if (sp[i].b == (uintptr_t)p) {
    cfree_t cf = cf_ov ? cf_ov : (cfree_t)dlsym(RTLD_DEFAULT, "cudaFree");
    if (cf) cf(p);
    spill_live -= sp[i].n; sp[i] = sp[ns - 1]; ns--; done = 1; break; }
  if (!done) for (int i = 0; i < nsm; i++) if (sm[i].b == (uintptr_t)p) {   /* (43) a stage-small segment: back to the driver */
    cfree_t cf = cf_ov ? cf_ov : (cfree_t)dlsym(RTLD_DEFAULT, "cudaFree");
    if (cf) cf(p);
    st_small_live -= sm[i].n; sm[i] = sm[nsm - 1]; nsm--; break; }
  pthread_mutex_unlock(&mu);
}
/* formhp-roomalias-1111 (additive on top of the functions above -- none of them changes): the alias side UNREGISTERS single
   ranges when the arena hands cells back (fhpr_remove), asks what a NEW block really finds (fhpr_free_usable: whole gaps on the
   same 512 grid tail_alloc uses, never counted across a live block) and counts the live blocks of one area (fhpr_live_in) so the
   Python wrapper can check ALL ranges BEFORE cutting any of them. */
int fhpr_remove(uintptr_t b, uintptr_t n) {   /* cut [b,b+n) out of every registered range; a cut range SPLITS into its two sides.
   -> 0 ok (parts of [b,b+n) outside the registered table are simply ignored) | 16 EBUSY (a live block cuts the area: NOTHING changed)
   | -2 (the split would overflow MAXR: NOTHING changed). */
  if (n == 0) return 0;
  pthread_mutex_lock(&mu);
  uintptr_t s = b, e = b + n;
  for (int i = 0; i < nb; i++) if (bl[i].b < e && s < bl[i].b + bl[i].n) { pthread_mutex_unlock(&mu); return 16; }
  R tmp[MAXR]; int nt = 0;
  for (int r = 0; r < nr; r++) {
    uintptr_t rs = rg[r].b, re = rg[r].b + rg[r].n;
    if (re <= s || rs >= e) {                                   /* untouched by the cut: keep the whole range */
      if (nt >= MAXR) { pthread_mutex_unlock(&mu); return -2; }
      tmp[nt].b = rs; tmp[nt].n = re - rs; nt++; continue; }
    if (rs < s) {                                               /* left side of the cut */
      if (nt >= MAXR) { pthread_mutex_unlock(&mu); return -2; }
      tmp[nt].b = rs; tmp[nt].n = s - rs; nt++; }
    if (re > e) {                                               /* right side of the cut */
      if (nt >= MAXR) { pthread_mutex_unlock(&mu); return -2; }
      tmp[nt].b = e; tmp[nt].n = re - e; nt++; }
  }
  for (int i = 0; i < nt; i++) rg[i] = tmp[i];
  nr = nt;
  pthread_mutex_unlock(&mu);
  return 0;
}
size_t fhpr_free_usable(size_t minblock) {   /* SUM of the free gaps that hold >= minblock, on tail_alloc's 512 grid: a gap is the
   room from the cursor (up-aligned range start / up-aligned end of the last block) to the next live block start or the range end.
   Gaps SMALLER than minblock never count -- first fit does not split, so they carry no new block. */
  pthread_mutex_lock(&mu);
  size_t sum = 0;
  for (int r = 0; r < nr; r++) {
    uintptr_t c = up(rg[r].b), e = rg[r].b + rg[r].n;
    while (c < e) {
      int moved = 1;
      while (moved) { moved = 0;                                /* jump past every block covering the cursor (blocks stay disjoint, but stay safe) */
        for (int i = 0; i < nb; i++) if (bl[i].b <= c && c < bl[i].b + bl[i].n) { c = up(bl[i].b + bl[i].n); moved = 1; } }
      if (c >= e) break;
      uintptr_t nx = 0; int found = 0;                          /* earliest block start AFTER the cursor, inside the range */
      for (int i = 0; i < nb; i++) if (bl[i].b > c && bl[i].b < e && (!found || bl[i].b < nx)) { nx = bl[i].b; found = 1; }
      uintptr_t stop = found ? nx : (topdown ? dn(e) : e);   /* formhp-alias-busy-1112: top-down places on the 512 grid DOWN from the range end */
      if (stop > c && stop - c >= minblock) sum += stop - c;
      c = found ? nx : e;                                       /* strictly forward: the loop terminates */
    }
  }
  pthread_mutex_unlock(&mu);
  return sum;
}
int fhpr_live_in(uintptr_t b, uintptr_t n) {   /* number of LIVE blocks cutting [b,b+n) -- the pre-check of fhpr_remove over ALL ranges */
  pthread_mutex_lock(&mu); int cnt = 0;
  if (n > 0) for (int i = 0; i < nb; i++) if (bl[i].b < b + n && b < bl[i].b + bl[i].n) cnt++;
  pthread_mutex_unlock(&mu); return cnt;
}
size_t fhpr_frees(void) {   /* formhp-roomalias-1111 B5(1): how many alias blocks have RETURNED (every fhpr_free of a registered-table
   block, never the spill or unknown pointers). The arena's busy latch hangs on this: handing a block back moves the epoch by itself,
   no manual note needed. */
  pthread_mutex_lock(&mu); size_t v = fr; pthread_mutex_unlock(&mu); return v;
}
int fhpr_remove_many(uintptr_t* bs, uintptr_t* ns_, int count) {   /* formhp-roomalias-1111 A5: census ALL pieces against the live
   blocks FIRST, then cut them -- everything under ONE mutex hold, so no other writer slips between census and cut, and an
   overflowing batch rolls back WHOLE (the work array commits only at the very end).
   -> 0 removed | 16 EBUSY (nothing changed) | -2 (nothing changed). */
  pthread_mutex_lock(&mu);
  for (int j = 0; j < count; j++) {
    uintptr_t b = bs[j], n = ns_[j];
    if (n == 0) continue;
    for (int i = 0; i < nb; i++) if (bl[i].b < b + n && b < bl[i].b + bl[i].n) { pthread_mutex_unlock(&mu); return 16; }
  }
  R wr[MAXR]; int nwr = 0;
  for (int r = 0; r < nr; r++) wr[nwr++] = rg[r];
  for (int j = 0; j < count; j++) {
    uintptr_t s = bs[j], e = bs[j] + ns_[j];
    if (ns_[j] == 0) continue;
    R tmp[MAXR]; int nt = 0;
    for (int r = 0; r < nwr; r++) {
      uintptr_t rs = wr[r].b, re = wr[r].b + wr[r].n;
      if (re <= s || rs >= e) {                              /* untouched by this cut: keep the whole range */
        if (nt >= MAXR) { pthread_mutex_unlock(&mu); return -2; }
        tmp[nt++] = wr[r]; continue; }
      if (rs < s) {                                          /* left side of the cut */
        if (nt >= MAXR) { pthread_mutex_unlock(&mu); return -2; }
        tmp[nt].b = rs; tmp[nt].n = s - rs; nt++; }
      if (re > e) {                                          /* right side of the cut */
        if (nt >= MAXR) { pthread_mutex_unlock(&mu); return -2; }
        tmp[nt].b = e; tmp[nt].n = re - e; nt++; }
    }
    for (int i = 0; i < nt; i++) wr[i] = tmp[i];
    nwr = nt;
  }
  for (int i = 0; i < nwr; i++) rg[i] = wr[i];
  nr = nwr;
  pthread_mutex_unlock(&mu);
  return 0;
}
"""


def build_allocator(cache_dir: Optional[str] = None) -> Tuple[Optional[str], str]:
    """Compile the allocator (gcc, cached by source hash). -> (path to the .so or None, why)."""
    h = hashlib.sha1(ALLOC_SRC.encode()).hexdigest()[:12]
    d = cache_dir or os.path.join(os.environ.get("FLLIPER_CACHE_DIR", os.path.join(tempfile.gettempdir(), "flliper-cache")), "peer_rows")
    path = os.path.join(d, f"fhpr_{h}.so")
    if os.path.exists(path):
        return path, "cached"
    try:
        os.makedirs(d, exist_ok=True)
        # nemochonk-1224: a source of this process's own. The ranks of a boot build at the same moment; with one name for all, one of them emptied the file while the other's compiler read it: a
        # library without a single symbol, and that card's rows were not registered (Qwen, 24.12.2026)
        src = os.path.join(d, f"fhpr_{h}.{os.getpid()}.c")
        with open(src, "w") as fh:
            fh.write(ALLOC_SRC)
        tmp = f"{path}.{os.getpid()}.tmp"
        r = subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", tmp, src, "-lpthread", "-ldl"], capture_output=True, text=True, timeout=60)
        os.unlink(src)
        if r.returncode != 0:
            return None, f"gcc failed: {r.stderr.strip()[:200]}"
        os.replace(tmp, path)
        return path, "compiled"
    except Exception as exc:  # noqa: BLE001 -- no allocator: every LEND is refused (named)
        return None, f"{type(exc).__name__}: {exc}"


def _load(path: str) -> Any:
    lib = ctypes.CDLL(path)
    lib.fhpr_add.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.fhpr_add.restype = ctypes.c_int
    lib.fhpr_reset.restype = ctypes.c_int
    for fn in ("fhpr_live", "fhpr_peak", "fhpr_fails", "fhpr_total", "fhpr_spill_live", "fhpr_spill_peak", "fhpr_spills", "fhpr_maxreq"):
        getattr(lib, fn).restype = ctypes.c_size_t
    lib.fhpr_blocks.restype = ctypes.c_int
    lib.fhpr_spill_blocks.restype = ctypes.c_int
    for fn in ("fhpr_stage_small_live", "fhpr_stage_small_peak", "fhpr_stage_smalls", "fhpr_stage_small_full"):
        getattr(lib, fn).restype = ctypes.c_size_t
    lib.fhpr_stage_small_blocks.restype = ctypes.c_int
    lib.fhpr_set_stage_small.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.fhpr_set_stage_small.restype = None
    return lib


# ---------------------------------------------------------------------------------------------------------------------------------------------
# peer
# ---------------------------------------------------------------------------------------------------------------------------------------------
def register_geometry(geo: Mapping[int, Tuple[int, Any]], tier: int, *, lib: Any = None, path: Optional[str] = None, why: str = "") -> None:
    """``geo[layer] = (base pointer, layout with .fields {field: (offset, bytes per expert, slots)})`` -- tests inject ``lib``."""
    _ST.update(geo=dict(geo), tier=int(tier), lent={}, pool=None, spill_pool=None, pass_pool=None, room_mode=False, lib=lib, path=path, release=None,
               why=str(why or ("registered" if geo and lib is not None else "not registered")))


def _arena_of(m: Any) -> Optional[Tuple[int, Any, str]]:
    """formhp-bornmove-1110: (base pointer, layout, 'born' | 'moved') of one MoE block's exportable arena allocation, None = none.

    ``m`` is what ``form_a_moe_blocks`` yields as the block (the layer's ``mlp``): the arena sits on ``m.experts`` (``born_tensors`` / ``adopt_layers`` work on
    ``mlp.experts`` -- ``open_swap_direct`` reads it there), an object without ``experts`` is taken as the experts module itself. The 7xc boot
    (TP1/TP2) said ``arena born=48 moved=0`` and ``no born arena on this peer`` in the same second: the old lookup asked ``mlp`` itself, never the experts.
    born = the layer was created in its allocation (``_formhp_direct_arena``; the global scales re-pointed into their reserved rows -> the layout with their
    real widths, ``born_geometry``); moved = the opt-in move path (``adopt_layers(allow_move=True)``) copied it into one (``_formhp_moved_arena``)."""
    ex = getattr(m, "experts", m)
    a = getattr(ex, "_formhp_direct_arena", None)
    if a is not None and getattr(a, "layout", None) is not None and getattr(a, "buf", None) is not None:
        try:
            from .layers.moe.formhp_swap_direct import born_geometry

            lay = born_geometry(ex, a)
        except Exception:  # noqa: BLE001 -- the reserved layout is the born one (the big fields exact)
            lay = a.layout
        return int(a.buf.data_ptr()), lay, "born"
    mv = getattr(ex, "_formhp_moved_arena", None)
    if isinstance(mv, (tuple, list)) and len(mv) == 2 and mv[1] is not None:
        return int(mv[0]), mv[1], "moved"
    return None


def register_born(blocks: Sequence[Tuple[int, Any]], tier: int) -> Optional[str]:
    """PEER construction (after the BAR1 adoption): every MoE layer's exportable arena allocation (born or moved) and layout + the allocator. -> why not
    (None = ready). Never raises. The geometry is keyed by the block's ORDINAL in ``blocks`` -- the layer index of the tier map, of the ROWS cells and of
    ``open_swap_direct`` -- not by the model's layer id (the two differ as soon as a dense layer sits in front)."""
    _ST["tier"] = int(tier)
    if not enabled():
        register_geometry({}, tier, why="FLLIPER_FORMHP_PEER_ROWS=0")
        return _ST["why"]
    geo: Dict[int, Tuple[int, Any]] = {}
    alloc_b: Dict[int, int] = {}     # (438) ordinal -> bytes of the layer's own allocation (the neighbour test of tail_ranges)
    kinds = {"born": 0, "moved": 0}
    arena_b = 0
    missing: List[int] = []
    for ordinal, (_lid, m) in enumerate(blocks):
        got = _arena_of(m)
        if got is None:
            missing.append(int(ordinal))
            continue
        base, lay, kind = got
        geo[int(ordinal)] = (base, lay)
        try:
            # (439) the arena sits on ``m.experts`` (``_arena_of``), not on the block: Z1E66 said "0 of 47 neighbouring layer pairs" because this
            # read asked the block itself and found no arena at all
            _h = getattr(getattr(getattr(m, "experts", m), "_formhp_direct_arena", None), "handle", None)
            if kind == "born" and _h is not None and int(_h[0]) == int(base):
                alloc_b[int(ordinal)] = int(_h[2])
        except Exception:  # noqa: BLE001 -- no size known: this layer never merges with its neighbour
            pass
        kinds[kind] += 1
        arena_b += int(getattr(lay, "size", 0) or 0)
    _ST["alloc"] = alloc_b
    try:
        _adj = sum(1 for o in sorted(alloc_b) if (o + 1) in geo and int(geo[o + 1][0]) == int(geo[o][0]) + int(alloc_b[o]))
        logger.info("%s tier=%s born arenas: %d of %d neighbouring layer pairs lie back to back, allocation size known for %d layer(s) (two neighbours "
                    "lent whole are one pool range; FLLIPER_FORMHP_BORN_ADJACENT / FLLIPER_FORMHP_PEER_ROWS_MERGE_LAYERS)", MARK, tier, _adj,
                    max(0, len(geo) - 1), len(alloc_b))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    if not geo:
        register_geometry({}, tier, why="no born or moved arena on this peer (FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN off or the adoption failed)")
        logger.warning("%s tier=%d: %s -- ROWS records of this tier are refused", MARK, int(tier), _ST["why"])
        return _ST["why"]
    path, how = build_allocator()
    if path is None:
        register_geometry({}, tier, why=f"the stage-pool allocator did not build ({how})")
        logger.warning("%s tier=%d: %s", MARK, int(tier), _ST["why"])
        return _ST["why"]
    register_geometry(geo, tier, lib=_load(path), path=path, why="registered")
    logger.info("%s tier=%d ON: %d of %d MoE layers registered (born=%d moved=%d, %.0f MiB of arena allocations; allocator %s, %s)%s -- field tails emptied by PF2b's "
                "place swap are lent to this peer's stage pool by an acked ROWS LEND; never unmapped (BAR1 binding stays valid); FLLIPER_FORMHP_PEER_ROWS=0 = off",
                MARK, int(tier), len(geo), len(blocks), kinds["born"], kinds["moved"], arena_b / 2**20, os.path.basename(path), how,
                f"; NO arena on layers {missing[:8]}{'...' if len(missing) > 8 else ''} (a LEND naming them is refused)" if missing else "")
    return None


def _kd(v: Any) -> Tuple[int, int]:
    """A lent layer's (rows kept for experts, rows at the top of the tail that carry PF2b's dense views); a bare int = no dense rows."""
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1]) if len(v) > 1 else 0
    return int(v), 0


#: formhp-peerrows-merge-1130 (432): the fields of ONE layer allocation follow each other 4-KiB aligned (formhp_swap_direct.layer_layout: ``off = _align(off + nb)``);
#: the bytes between two fields are padding of that allocation. A layer lent WHOLE (no kept rows, no dense views) is therefore one contiguous range.
MERGE_ENV = "FLLIPER_FORMHP_PEER_ROWS_MERGE"
MERGE_GAP = 4096


def merge_on() -> bool:
    return str(os.environ.get(MERGE_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


MERGE_LAYERS_ENV = "FLLIPER_FORMHP_PEER_ROWS_MERGE_LAYERS"


def merge_layers_on() -> bool:
    return str(os.environ.get(MERGE_LAYERS_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def tail_ranges(geo: Mapping[int, Tuple[int, Any]], lent: Mapping[int, Any], merge: Optional[bool] = None,
                alloc: Optional[Mapping[int, int]] = None) -> List[Tuple[int, int]]:
    """The pool ranges of the lent layers: per field [base + off + kept x per, base + off + (slots - dense) x per) -- the top ``dense`` rows of the tail carry
    PF2b's dense views (formhp_pf2b_xfer bump-allocates them from the end; the 5090 writes them over BAR1) and stay OUT of the pool.

    formhp-peerrows-merge-1130 (432): field ranges of one layer that touch (at most the 4-KiB field padding between them) are ONE range. Measured Z1E59
    30.11., 524k tokens, both 3080: ``ARM step pools: OutOfMemoryError ... Tried to allocate 266.00 MiB`` -- the K buffer of one QSA layer (525 761
    token rows) fits no single field tail (the largest field of a 136-slot layer is ~239 MiB) although 13 layers were lent whole (~359 MiB each) and the pool's
    sum (5371 MiB) was far above the stage's need (~3.2 GiB). Ranges with kept rows or dense views between them never touch and stay per field.
    ``FLLIPER_FORMHP_PEER_ROWS_MERGE=0`` = per field as before.

    formhp-born-adjacent-1201 (438): ``alloc`` = {layer: bytes of its arena allocation}. Two layers lent WHOLE whose allocations lie back to back
    (``base[next] == base + alloc``: formhp_swap_direct asks the driver for exactly that) are one range -- between them lie the first layer's byte-check
    area (read at the boot's region open only) and the rounding of its allocation. ``FLLIPER_FORMHP_PEER_ROWS_MERGE_LAYERS=0`` = per layer."""
    out = []
    mg = merge_on() if merge is None else bool(merge)
    if alloc is None and geo is _ST.get("geo"):
        alloc = _ST.get("alloc")
    whole_end: Dict[int, int] = {}      # index in ``out`` of a whole layer's single range -> the address its allocation ends at
    for l, v in sorted(lent.items()):
        if int(l) not in geo:
            continue
        kept, dense = _kd(v)
        base, lay = geo[int(l)]
        rs = []
        for _f, (off, per, slots) in sorted(dict(lay.fields).items()):
            hi = int(slots) - max(0, int(dense))
            if int(kept) < hi:
                rs.append((int(base) + int(off) + int(kept) * int(per), (hi - int(kept)) * int(per)))
        if mg and len(rs) > 1 and int(kept) == 0 and int(dense) <= 0:
            # the layer is lent WHOLE: every range is a whole field, so the bytes between two fields are the allocation's alignment padding and nothing
            # else (with kept rows or dense views the same distance could be rows that are in use: never merged)
            rs.sort()
            m = [rs[0]]
            for b, n in rs[1:]:
                pb, pn = m[-1]
                if 0 <= b - (pb + pn) <= MERGE_GAP:
                    m[-1] = (pb, b + n - pb)
                else:
                    m.append((b, n))
            rs = m
        if mg and alloc and int(kept) == 0 and int(dense) <= 0 and len(rs) == 1 and merge_layers_on():
            prev = len(out) - 1
            if prev in whole_end and whole_end[prev] == int(base) and rs[0][0] >= int(base):
                pb, _pn = out[prev]
                out[prev] = (pb, rs[0][0] + rs[0][1] - pb)       # the neighbour starts where this allocation ends: one range
                if int(l) in alloc:
                    whole_end[prev] = int(base) + int(alloc[int(l)])
                else:
                    whole_end.pop(prev, None)
                continue
            out.extend(rs)
            if int(l) in alloc:
                whole_end[len(out) - 1] = int(base) + int(alloc[int(l)])
            continue
        out.extend(rs)
    return out


def pieces_that_fit(nbytes: int) -> int:
    """How many pieces of ``nbytes`` the standing lend's ranges hold side by side (sum over the ranges of range // nbytes); 0 = nothing lent / unknown.
    (439): Z1E66, 3080a -- one range of 401 MiB took the first 398 MiB K buffer, the second found none ("ARM step pools raised
    OutOfMemoryError ... 398.00 MiB"): the stage needs K and V of every QSA layer, each in one piece."""
    try:
        lib = _ST.get("lib")
        if lib is None or int(lib.fhpr_total()) <= 0 or int(nbytes) <= 0:
            return 0
        return sum(int(n) // int(nbytes) for _b, n in tail_ranges(_ST.get("geo") or {}, _ST.get("lent") or {}))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


def largest_range() -> int:
    """Bytes of the largest contiguous range the stage pool was given by the standing lend (0 = nothing lent / no geometry / no ranges registered in the
    allocator right now). Host ints only."""
    try:
        lib = _ST.get("lib")
        if lib is None or int(lib.fhpr_total()) <= 0:
            return 0
        return max((int(n) for _b, n in tail_ranges(_ST.get("geo") or {}, _ST.get("lent") or {})), default=0)
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


@dataclasses.dataclass
class Result:
    nack: Optional[str] = None
    detail: Tuple[int, int, int, int] = (0, 0, 0, 0)
    ms: float = 0.0
    cells: int = 0
    released_mib: float = 0.0   # v100lend-peer-1110: MiB un-mapped (LEND) / mapped again (RETURN) by this record
    arena: Optional[Dict[str, Any]] = None   # S5b arena3: the account ack of this record (VmmFields.event: ev / delta_bytes / committed_mib / seq ...); None = no event source (a pool card)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# v100lend-peer-1110: the RELEASE backend of a V100 (contract / 5.3 / 5.5). The expert arena's big fields sit on a fixed VMM reservation
# (formhp_arena_vmm); a LEND un-maps the chunks inside the lent tails (the VA moves nowhere, a replacement page covers it), a RETURN maps real memory at the same address.
# The wire (cells, codes, bound, ACK) is the 3080's: ONE protocol, two backends -- the 3080 keeps the pool (its arena is dma-buf exported into the 5090's BAR1: nothing may be
# un-mapped), the V100 releases (no foreign device holds its arena).
# ---------------------------------------------------------------------------------------------------------------------------------------------
#: v100lend-peer-1110: two more episode codes of this peer (no proof the tails are empty / an op this peer does not know); the constants above are the contract's 5.4 table, shared
#: with the host (pf2bfix2-1110 wrote the same block: one text)
NACK_TIERMAP_UNREADABLE = 0xF020
NACK_UNKNOWN_OP = 0xF021
NACK_YIELD_HOME = 0xF022          # (246) residents that yielded for the episode are not (all) home: a slot could not be backed / a record is missing -- the RETURN is asked again


def nack_code_name(code: int) -> str:
    """``'EXPERT'`` for an expert id (< 0xF000), the contract's name for a known code, ``'0xF...'`` for anything else."""
    c = int(code)
    return "EXPERT" if c < 0xF000 else NACK_NAMES.get(c, {NACK_TIERMAP_UNREADABLE: "TIERMAP_UNREADABLE", NACK_UNKNOWN_OP: "UNKNOWN_OP", NACK_YIELD_HOME: "YIELD_HOME"}.get(c, f"0x{c:04X}"))


def is_boot_code(code: int) -> bool:
    """True when a NACK with this ``code`` bans the card for the whole boot (HOST_NOT_LENDABLE); an expert id and every other code is an episode's."""
    return int(code) in PERMANENT_NACK_CODES


def chunk_yield(lo: int, hi: int, granule: int) -> int:
    """Bytes a field span [lo, hi) (relative to the FIELD start, a granule boundary) gives back when only WHOLE granules inside it can be un-mapped. ONE formula, the
    host's: :func:`flliper.srt.formhp_peer_release.yield_bytes` (the peer and the household must never disagree; S5b)."""
    from flliper.srt.formhp_peer_release import yield_bytes

    lo, hi = int(lo), int(hi)
    return yield_bytes(int(granule), 1, (("span", 1),), lo, max(0, hi - lo), max(0, hi - lo))


def layer_tail_yield(off_sub: int, cap: int, kept: int, nsh: int, per_sub_vmm: Mapping[str, int], granule: int) -> int:
    """Bytes a layer with ``cap`` expert slots at sub-row ``off_sub`` (``nsh`` sub-rows per expert) yields when it keeps ``kept`` experts (contract 5.2): the host's
    :func:`flliper.srt.formhp_peer_release.yield_bytes` over the VMM fields (``per_sub_vmm`` = {field: bytes per sub-row})."""
    from flliper.srt.formhp_peer_release import yield_bytes

    if int(kept) >= int(cap):
        return 0
    return yield_bytes(int(granule), int(nsh), tuple((str(f), int(p)) for f, p in per_sub_vmm.items()), int(off_sub), int(cap), int(cap) - int(kept))


def plan_yield(layers: Mapping[int, Tuple[int, int]], kept_by_layer: Mapping[int, int], nsh: int, per_sub_vmm: Mapping[str, int], granule: int) -> int:
    """Sum of :func:`layer_tail_yield` over ``kept_by_layer`` ({layer: kept}); ``layers`` = {layer: (off_sub, cap)}. A layer not in ``layers`` yields 0."""
    return sum(layer_tail_yield(layers[l][0], layers[l][1], k, nsh, per_sub_vmm, granule) for l, k in kept_by_layer.items() if l in layers)


class SimpleLayout:
    """The layout the geometry carries: ``fields = {field: (offset, bytes per expert, slots)}`` -- a V100's offset is the ABSOLUTE address of the layer's first slot."""

    def __init__(self, fields: Mapping[str, Tuple[int, int, int]]):
        self.fields = dict(fields)


class ReleaseError(RuntimeError):
    """The backend could not un-map / map a span: ``done`` = bytes it had handled before, ``code`` = the CUDA result name when the message carries one."""

    def __init__(self, msg: str, done: int = 0, cuda: int = 0):
        super().__init__(msg)
        self.done, self.cuda = int(done), int(cuda)


class ReleaseBackend:
    """V100 backend over a ``KvVmmArena``: ``fields`` = {field: (va start, arena offset, bytes)}. ``lend_range`` un-maps the whole granules inside an absolute VA range (the
    arena rounds INWARD and maps the replacement page), ``back_range`` maps real memory again (rounds outward, skips what is mapped)."""

    name = "release"

    def __init__(self, arena: Any, fields: Mapping[str, Tuple[int, int, int]], *, demand: bool = False, events: Optional[Any] = None):
        self.arena = arena
        #: S5b arena3: ``VmmFields.event`` -- every LEND / RETURN / NACK takes the card's next ``seq`` (the account's gapless counter) and returns the ack dict; None = not counted
        self.events = events
        self.fields = {f: (int(v[0]), int(v[1]), int(v[2])) for f, v in fields.items()}
        self.granule = int(arena.granularity)
        #: v3 (S5b): the arena's memory follows its occupants (formhp_arena_vmm.ChunkLedger): a lent tail holds no expert, so there is nothing to un-map (the bytes went back when the
        #: occupant was displaced), and a RETURN backs nothing (the slot is free and uncommitted until an expert lands in it)
        self.demand = bool(demand)       # (ReleaseBackend)

    def _locate(self, va: int, n: int) -> Tuple[int, int, int]:
        for _f, (start, off, size) in self.fields.items():
            if start <= va and va + n <= start + size:
                return off, va - start, va - start + n
        raise ReleaseError(f"VA range 0x{va:x}+{n} lies in no VMM field of this arena")

    def lend_range(self, va: int, n: int) -> int:
        if self.demand:
            self._locate(va, n)          # the range must still lie in a field
            return 0
        off, lo, hi = self._locate(va, n)
        try:
            return int(self.arena.decommit_span(off, lo, hi))
        except Exception as exc:  # noqa: BLE001
            raise ReleaseError(f"{type(exc).__name__}: {exc}", 0, _cuda_code(exc)) from exc

    def back_range(self, va: int, n: int) -> int:
        if self.demand:
            self._locate(va, n)
            return 0
        off, lo, hi = self._locate(va, n)
        try:
            return int(self.arena.commit_span(off, lo, hi))
        except Exception as exc:  # noqa: BLE001
            raise ReleaseError(f"{type(exc).__name__}: {exc}", 0, _cuda_code(exc)) from exc

    def released_bytes(self) -> int:
        return 0 if self.demand else int(getattr(self.arena, "sunk_bytes", 0))


def _cuda_code(exc: BaseException) -> int:
    """The numeric CUresult named in a driver error text ('... CUDA_ERROR_OUT_OF_MEMORY' -> 2, INVALID_VALUE -> 1); 0 = unknown."""
    t = str(exc)
    for name, code in (("OUT_OF_MEMORY", 2), ("INVALID_VALUE", 1), ("NOT_PERMITTED", 800), ("NOT_SUPPORTED", 801), ("ILLEGAL_ADDRESS", 700)):
        if name in t:
            return code
    return 0


def _u16(x: int) -> int:
    return max(0, min(0xFFFF, int(x)))


class ReleaseLend:
    """The V100's side of the ROWS protocol. ``plan`` runs at the round boundary (µs: the guard on the INGEST's slot states, never the host mirror -- the peer's local slots are
    its own --, then the slots go LENT); ``execute`` runs on the working thread inside a quiet window (the VMM calls); the peer acks when ``execute`` returns.
    ``geo`` = {layer: (0, SimpleLayout)} (absolute VAs); ``ingest`` offers ``tail_occupancy / lend_tail / return_tail`` (formhp_arena_1cat). State: idle | lending | lent | returning."""

    def __init__(self, backend: ReleaseBackend, geo: Mapping[int, Tuple[int, Any]], tier: int, ingest: Any, *, layers: Mapping[int, Tuple[int, int]],
                 nsh: int, per_sub_vmm: Mapping[str, int], logf: Optional[Any] = None):
        self.backend, self.geo, self.tier, self.ing = backend, dict(geo), int(tier), ingest
        self.layers, self.nsh, self.per_sub_vmm = dict(layers), int(nsh), dict(per_sub_vmm)
        self.logf = logf or (lambda m: logger.info("%s", m))
        self.state = "idle"
        self.abort_ack: Optional[Dict[str, Any]] = None
        self.lent: Dict[int, int] = {}
        self.stats: Dict[str, Any] = {"lends": 0, "returns": 0, "nacks": 0, "nacks_by_code": {}, "return_nacks": 0, "released_mib_max": 0.0, "last_ms": 0.0, "drift_events": 0,
                                      "yielded": 0, "homed": 0, "home_nacks": 0, "yield_ms": 0.0, "home_ms": 0.0}
        # formhp-pf2b-v100yield-1126 (246): the lent tail's residents YIELD for the episode (a LEND marked YIELD_ROWS_MARK) -- released here, home at the RETURN
        self.yielder: Optional[Any] = None                       # formhp_pf2b_v100yield.TailYield, set by the seat's builder (None: a tail with a resident is refused as before)
        self.away: Dict[int, List[Tuple[int, int, int]]] = {}    # layer -> [(slot, state, expert)] that left and are not home yet

    def predicted_yield(self, layers: Mapping[int, int]) -> int:
        """The bytes a LEND of ``layers`` ({layer: kept}) must give back: the shared yield formula over the geometry -- and 0 on a DEMAND arena (the tail slots are free and uncommitted: the
        yield was realised when their occupants left, a LEND only changes the slot state)."""
        if getattr(self.backend, "demand", False):
            return 0
        return plan_yield(self.layers, layers, self.nsh, self.per_sub_vmm, self.backend.granule)

    def _drift_guard(self, new: Mapping[int, int], freed: int) -> float:
        """VMM-DRIFT (S5b, the guard of the arena): the measured release of a LEND against the prediction. Reporting only (never a refusal): the line names both numbers and the mode;
        a difference of a granule or more is counted. -> the drift in MiB (measured - predicted)."""
        pred = self.predicted_yield(new)
        drift = int(freed) - int(pred)
        if abs(drift) >= int(self.backend.granule):
            self.stats["drift_events"] += 1
            self.logf(f"{MARK} tier={self.tier} VMM-DRIFT predicted_mib={pred / 2**20:.1f} released_mib={freed / 2**20:.1f} drift_mib={drift / 2**20:+.1f} "
                      f"mode={'demand' if getattr(self.backend, 'demand', False) else 'release'} layers={sorted(new.items())[:4]}")
        return drift / 2**20

    # -- the wire ---------------------------------------------------------------------------------------------------------------------
    def _ev(self, ev: str, layers: Any, delta: int = 0, nack: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The account event of one record: layer = the first layer of the record, slots = the number of layers (a LEND / RETURN has no slots of its own). Never raises."""
        fn = getattr(self.backend, "events", None)
        if fn is None:
            return None
        try:
            ls = sorted(layers) if layers else []
            return fn(ev, ls[0] if ls else None, len(ls), int(delta), nack)
        except Exception:  # noqa: BLE001 -- the account line never costs the record
            return None

    def _nack(self, op: int, why: str, detail: Tuple[int, int, int, int], t0: float, ncells: int, *, delta: int = 0, layers: Any = None) -> Result:
        code = int(detail[1])
        self.stats["nacks"] += 1
        self.stats["nacks_by_code"][code] = self.stats["nacks_by_code"].get(code, 0) + 1
        if op == OP_RETURN:
            self.stats["return_nacks"] += 1
        self.logf(f"{MARK} tier={self.tier} REFUSED (NACK) {'LEND' if op in (OP_LEND, OP_LEND_ROOM) else 'RETURN'} code={nack_code_name(code)}({code:#06x}) "
                  f"{'BOOT' if is_boot_code(code) else 'episode'} detail={tuple(detail)}: {why}")
        ack = self._ev("lend_nack" if op in (OP_LEND, OP_LEND_ROOM) else "return_nack", layers if layers is not None else (detail[0],), delta, nack_code_name(code))
        return Result(nack=why, detail=tuple(int(x) for x in detail), ms=(time.perf_counter() - t0) * 1e3, cells=ncells, arena=ack)

    def plan(self, cells: Any, job: int) -> Tuple[Optional[Dict[str, Any]], Optional[Result]]:
        """-> (plan, None) = go on with ``execute``; (None, Result) = a NACK, or an ack with nothing to do (``Result.nack is None``). Never raises, never touches the device."""
        t0 = time.perf_counter()
        op = int(job) & 3
        arr = np.asarray(cells, dtype=np.int64).reshape(-1, 5) if len(cells) else np.zeros((0, 5), np.int64)
        mine = arr[arr[:, 2] == self.tier]
        if len(mine) == 0:
            return None, Result(cells=0)
        targets = {int(r[0]): (max(0, int(r[3])), max(0, int(r[4]))) for r in mine}
        n = len(mine)
        first = int(mine[0][0])
        away = bool((mine[:, 1] == YIELD_AWAY_MARK).any())     # (423) ... and what they free is for another user of the card
        yld = away or bool((mine[:, 1] == YIELD_ROWS_MARK).any())      # (246) the tail's residents may yield
        if op in (OP_LEND, OP_LEND_ROOM):
            if self.state == "returning":
                return None, self._nack(op, "LEND while a RETURN is in flight", (first, NACK_BUSY, 0, 0), t0, n)
            for l, (kept, dense) in sorted(targets.items()):
                if l not in self.geo:
                    return None, self._nack(op, f"layer {l} is not in this card's geometry", (l, NACK_LAYER_UNKNOWN, l, 0), t0, n)
                if dense:
                    return None, self._nack(op, f"layer {l}: {dense} dense row(s) asked, this card has no dense views in its arena", (l, NACK_DENSE_ROWS, dense, 0), t0, n)
                if l in self.lent and self.lent[l] != min(kept, self.layers[l][1]):
                    return None, self._nack(op, f"layer {l} is lent with {self.lent[l]} rows kept, the record says {kept}: a lent layer's rows do not change", (l, NACK_BUSY, 0, 0), t0, n)
            new: Dict[int, int] = {}
            out: Dict[int, int] = {}                           # (246) layer -> residents of its tail that yield (released in ``execute``)
            for l, (kept, _d) in sorted(targets.items()):
                cap = self.layers[l][1]
                kept = min(kept, cap)
                if l in self.lent or kept >= cap:
                    continue                                   # already lent with these rows / nothing above the rows kept
                occ = self.ing.tail_occupancy(l, kept, cap) if (yld and self.yielder is not None) else ()
                if occ:                                        # (246) the mark and a yielder: the residents leave in ``execute`` -- after the guard that they have a way home
                    why_y = self.yielder.why_not(l, occ)
                    if why_y is not None:
                        return None, self._nack(op, f"layer {l}: the {len(occ)} resident(s) of the tail above {kept} rows cannot yield -- {why_y}",
                                                (l, NACK_SLOT_STATE, kept, len(occ)), t0, n)
                    out[l] = len(occ)
                    new[l] = kept
                    continue
                for slot, st, e in self.ing.tail_occupancy(l, kept, cap):
                    if st == 2:                                # LIVE: an expert that routes here
                        return None, self._nack(op, f"layer {l}: expert {e} lives in local slot {slot} >= {kept} rows kept (the place swap did not empty the tail)",
                                                (l, e, kept, slot), t0, n)
                    return None, self._nack(op, f"layer {l}: local slot {slot} >= {kept} rows kept is in state {st} (landed / in work)", (l, NACK_SLOT_STATE, slot, st), t0, n)
                new[l] = kept
            for l, kept in new.items():                        # the guard passed for every layer: now the slots are LENT (a LAND can never pick them)
                if l not in out:                               # (246) a layer with residents is lent in ``execute``, behind their release
                    self.ing.lend_tail(l, kept, self.layers[l][1])
            self.state = "lending"
            return {"op": op, "layers": new, "all": {l: min(k, self.layers[l][1]) for l, (k, _d) in targets.items()}, "t0": t0, "cells": n, "yield": out,
                    "away": away}, None
        if op == OP_RETURN:
            back = {l: self.lent[l] for l in sorted(targets) if l in self.lent}
            home = sorted(l for l in targets if self.away.get(l))      # (246) residents an earlier RETURN could not bring home: asked again
            if not back and not home:
                return None, Result(cells=n)                   # nothing of these layers is lent: acked unchanged (a RETURN after a failed LEND)
            self.state = "returning"
            return {"op": op, "layers": back, "t0": t0, "cells": n, "home": home}, None
        return None, self._nack(op, f"unknown ROWS op {op}", (first, NACK_UNKNOWN_OP, op, 0), t0, n)

    def _spans(self, layers: Mapping[int, int]) -> List[Tuple[int, int, int]]:
        """[(layer, va, bytes)] of the lent tails of ``layers`` ({layer: kept}) -- :func:`tail_ranges` per layer, in layer order."""
        out = []
        for l in sorted(layers):
            for va, nb in tail_ranges(self.geo, {l: layers[l]}):
                out.append((l, va, nb))
        return out

    def execute(self, plan: Mapping[str, Any]) -> Result:
        """The VMM work of a planned LEND / RETURN (the peer: working thread, inside the quiet window). Never raises. LEND: a failure rolls the layers back (spans mapped
        again, slots FREE) -> NACK DECOMMIT_FAILED; RETURN: layer by layer, the first refusal stops it -> NACK REBACK_OOM, the rest stays LENT."""
        op, t_exec = int(plan["op"]), time.perf_counter()
        n = int(plan["cells"])
        be = self.backend
        before = be.released_bytes()
        # formhp-peerrows-window-1201 (453): the memory ledger's PEAK WINDOW is closed BEFORE this card's rows are unmapped / mapped again
        # (formhp_vram_ledger.close_window, the rule of formhp-pfpartial-1031 that the KV elastic's and the prefill pool's mappers follow;
        # this mapper never did). Every PF2b episode's end, three lines of one kind: Z1E77 01.12. "FORMHP-VRAMLEDGER NEAR-OOM rank=1
        # card=1 phase=serve CUDA free at the peak -3365 MiB < 400 (hard line) booked=20077 used=23845 ... outside-torch 18582" (a 3080 of
        # 20 480 MiB; rank 2 the same, rank 3 "-1327 MiB") -- the stage pool's reserved peak inside the LENT rows, charged against the free
        # VRAM read after the RETURN had mapped the rows back: the same bytes twice. A reading, no decision hangs on it; it hid real lines.
        try:
            from flliper.srt import formhp_vram_ledger as _fvl453

            _fvl453.close_window(f"peer rows {'RETURN' if op == OP_RETURN else 'LEND'} ({n} cell(s))")
        except Exception:  # noqa: BLE001 -- an instrument never breaks the mapper
            pass
        if op in (OP_LEND, OP_LEND_ROOM):
            new = dict(plan["layers"])
            yl = dict(plan.get("yield") or {})
            n_out, t_y = 0, time.perf_counter()
            if yl:                                             # (246) the residents leave first: their slots are FREE, then LENT with the rest of the tail
                try:
                    n_out = self._leave(new, yl)
                except Exception as exc:  # noqa: BLE001 -- named: what left comes home, nothing stays lent, the record is refused
                    for l, kept in new.items():
                        self.ing.return_tail(l, kept, self.layers[l][1])
                    why_home = self._home_now(sorted(yl))
                    self.state = "lent" if self.lent else "idle"
                    return self._nack(op, f"the tail's residents could not yield ({type(exc).__name__}: {str(exc)[:160]})"
                                      + (f"; NOT every resident is home again: {why_home}" if why_home else "; every resident is home again"),
                                      (min(yl), NACK_YIELD_HOME if why_home else NACK_SLOT_STATE, _u16(self.away_n()), 0), plan["t0"], n)
            ms_y = (time.perf_counter() - t_y) * 1e3
            done: List[Tuple[int, int]] = []
            got = 0
            cur: Optional[Tuple[int, int]] = None
            _t_sp = time.perf_counter()
            try:
                for _l, va, nb in self._spans(new):
                    cur = (va, nb)
                    got += be.lend_range(va, nb)
                    done.append((va, nb))
            except ReleaseError as exc:
                stuck = False
                for va, nb in reversed(done + ([cur] if cur is not None else [])):   # the spans un-mapped so far go back, the failing span too (it may be half done); idempotent: mapped chunks are skipped
                    try:
                        be.back_range(va, nb)
                    except ReleaseError as exc2:
                        stuck = True
                        logger.error("%s rollback of 0x%x+%d failed: %s", MARK, va, nb, exc2)
                if stuck:                                      # a FREE slot over a covered VA would be written: the layers STAY lent (they are), the next RETURN takes them
                    self.lent.update(new)
                else:
                    for l, kept in new.items():
                        self.ing.return_tail(l, kept, self.layers[l][1])
                why_home = "" if stuck or not yl else self._home_now(sorted(yl))      # (246) the rows are mapped and FREE again: the residents come home
                if stuck and self.away_n():
                    why_home = "their rows stay LENT (the next RETURN brings them home)"
                self.state = "lent" if self.lent else "idle"
                return self._nack(op, f"un-map failed after {got >> 20} MiB: {exc}" + ("; the rollback could not map every span back: those rows stay LENT" if stuck else "")
                                  + (f"; residents NOT home: {why_home}" if why_home else ""),
                                  (min(new) if new else 0, NACK_YIELD_HOME if (why_home and not stuck) else NACK_DECOMMIT_FAILED, _u16(got >> 20), _u16(exc.cuda)), plan["t0"], n)
            ms_sp = (time.perf_counter() - _t_sp) * 1e3
            self.lent.update(new)
            self.state = "lent" if self.lent else "idle"
            self.stats["lends"] += 1
            freed = max(be.released_bytes() - before, got)
            self._drift_guard(new, freed)
            self.stats["released_mib_max"] = max(self.stats["released_mib_max"], be.released_bytes() / 2**20)
            ack = self._ev("lend", new, -int(got))        # a demand arena: got = 0 (the slot state is the lend); v2: minus the bytes un-mapped
            ms = (time.perf_counter() - plan["t0"]) * 1e3
            self.stats["last_ms"] = ms
            if yl:
                self.stats["yielded"] += n_out
                self.stats["yield_ms"] = ms_y
            self.logf(f"{MARK} tier={self.tier} {'LEND_ROOM' if op == OP_LEND_ROOM else 'LEND'}: {len(new)} layer(s) {sorted(new.items())[:4]} -> lent layers {len(self.lent)}, "
                      f"released_mib={freed / 2**20:.1f} (all lent now {be.released_bytes() / 2**20:.1f} MiB) ms={ms:.1f} (working thread {(time.perf_counter() - t_exec) * 1e3:.1f} ms; "
                      f"lends={self.stats['lends']} returns={self.stats['returns']} nacks={self.stats['nacks']})"
                      + (f" -- YIELD: {n_out} resident(s) of {len(yl)} layer(s) gave their slots up for the episode in {ms_y:.1f} ms (home at the RETURN from the form "
                         f"store; yielded={self.stats['yielded']} homed={self.stats['homed']})" if yl else "")
                      + (f" [{self._yield_split_text(ms_sp)}]" if yl else "")
                      + (" -- AWAY: the freed bytes are for another user of the card, nothing of the card's own is loaded into them" if plan.get("away") else ""))
            if not plan.get("away"):                       # (423) a yield for another user of the card: its bytes stay free
                self._yield_hook("after_lend_fn")          # formhp-pf2b-v100lend-preload-1128 (323): the card's bytes are free NOW
            return Result(ms=ms, cells=n, released_mib=freed / 2**20, arena=ack)
        # RETURN
        self._yield_hook("before_return_fn")               # (323) what the LEND loaded and no ARM took over goes BEFORE the rows are mapped again
        back = dict(plan["layers"])
        backed = 0
        for l in sorted(back):
            try:
                for _l, va, nb in self._spans({l: back[l]}):
                    backed += be.back_range(va, nb)
            except ReleaseError as exc:
                rest = {x: back[x] for x in back if x >= l}
                missing = plan_yield(self.layers, rest, self.nsh, self.per_sub_vmm, be.granule)
                self.state = "lent" if self.lent else "idle"
                return self._nack(op, f"re-map failed in layer {l} after {backed >> 20} MiB (still lent: {len(rest)} layer(s), ~{missing >> 20} MiB): {exc}",
                                  (l, NACK_REBACK_OOM, _u16(missing >> 20), _u16(backed >> 20)), plan["t0"], n, delta=backed, layers=sorted(back))
            self.ing.return_tail(l, back[l], self.layers[l][1])
            self.lent.pop(l, None)
        homes = sorted(l for l in set(plan.get("home") or ()) | set(back) if self.away.get(l))      # (246) the rows are mapped and FREE: the residents come home
        n_away, t_h, why_home = sum(len(self.away[l]) for l in homes), time.perf_counter(), ""
        if homes:
            why_home = self._home_now(homes)
        n_home = n_away - sum(len(self.away.get(l, ())) for l in homes)
        ms_h = (time.perf_counter() - t_h) * 1e3
        self.state = "lent" if self.lent else "idle"
        if why_home:
            self.stats["home_nacks"] += 1
            return self._nack(op, f"{n_away - n_home} of {n_away} resident(s) of the returned tails are NOT home ({why_home}) -- they stay away, the next RETURN asks again",
                              (homes[0], NACK_YIELD_HOME, _u16(n_away - n_home), _u16(n_home)), plan["t0"], n, delta=backed, layers=sorted(back) or homes)
        self.stats["returns"] += 1
        ack = self._ev("return", back, int(backed))
        ms = (time.perf_counter() - plan["t0"]) * 1e3
        self.stats["last_ms"] = ms
        if homes:
            self.stats["home_ms"] = ms_h
        self.logf(f"{MARK} tier={self.tier} RETURN: {len(back)} layer(s) -> lent layers {len(self.lent)}, backed_mib={backed / 2**20:.1f} (still released {be.released_bytes() / 2**20:.1f} MiB) "
                  f"ms={ms:.1f} (lends={self.stats['lends']} returns={self.stats['returns']} nacks={self.stats['nacks']})"
                  + (f" -- YIELD HOME: {n_home} resident(s) of {len(homes)} layer(s) back in their slots in {ms_h:.1f} ms [{self._home_split()}] (yielded={self.stats['yielded']} "
                     f"homed={self.stats['homed']})" if homes else ""))
        return Result(ms=ms, cells=n, released_mib=backed / 2**20, arena=ack)

    def _yield_split_text(self, ms_spans: float) -> str:
        """(347) an instrument: the yield's parts in ms -- the tails' occupancy read, the residents' leave (of it the g2l stores and the slots' unclaim, as far
        as the arena counts them; the rest of ``leave`` is the form copies' pre-read ask), the tails' lend, the spans' un-map behind them. Never raises."""
        try:
            sp = dict(getattr(self, "_leave_split", None) or {})
            inner = ""
            if "g2l" in sp or "unclaim" in sp:
                inner = (f" (g2l stores {float(sp.get('g2l', 0.0)):.1f}, unclaim {float(sp.get('unclaim', 0.0)):.1f}, the rest "
                         f"{max(0.0, float(sp.get('leave', 0.0)) - float(sp.get('g2l', 0.0)) - float(sp.get('unclaim', 0.0))):.1f})")
            return (f"yield parts ms: occupancy {float(sp.get('occ', 0.0)):.1f} | leave {float(sp.get('leave', 0.0)):.1f}{inner} | lend_tail "
                    f"{float(sp.get('tail', 0.0)):.1f} | spans {float(ms_spans):.1f}; formhp-pf2b-yieldsplit-1129")
        except Exception:  # noqa: BLE001
            return "yield parts: -"

    def _yield_hook(self, name: str) -> None:
        """(323) a hook the seat's builder hung on the yielder (``after_lend_fn`` / ``before_return_fn``); named when it raises, never raises."""
        fn = getattr(self.yielder, name, None) if self.yielder is not None else None
        if not callable(fn):
            return
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 -- an optimisation's hook: the lend / return goes on
            self.logf(f"{MARK} tier={self.tier} {name} failed ({type(exc).__name__}: {str(exc)[:160]})")

    # -- formhp-pf2b-v100yield-1126 (246)
    def away_n(self) -> int:
        return sum(len(v) for v in self.away.values())

    def _leave(self, new: Mapping[int, int], yl: Mapping[int, int]) -> int:
        """The residents of the yield layers' tails leave (THIS moment's occupancy: the record is applied at a round boundary, nothing lands or leaves beside it), the tails are
        LENT. ``away`` names them BEFORE they go. -> how many left. Raises what the ingest raises (the caller rolls back)."""
        n_out = 0
        sp = self._leave_split = {"occ": 0.0, "leave": 0.0, "tail": 0.0}      # (347) an instrument: where the yield's time goes
        _st = getattr(self.ing, "stats", None)
        _g0, _u0 = ((float(_st.get("release_g2l_ms", 0.0)), float(_st.get("release_unclaim_ms", 0.0))) if isinstance(_st, dict) else (0.0, 0.0))
        for l in sorted(yl):
            cap = self.layers[l][1]
            _t0 = time.perf_counter()
            occ = [tuple(int(x) for x in o) for o in self.ing.tail_occupancy(l, new[l], cap)]
            _t1 = time.perf_counter()
            sp["occ"] += (_t1 - _t0) * 1e3
            if occ:
                self.away[l] = occ
                try:
                    self.yielder.leave(l, occ)
                except BaseException:
                    self.away.pop(l, None)                     # release_many is all-or-nothing on its checks: nothing of this layer left
                    raise
                n_out += len(occ)
            _t2 = time.perf_counter()
            sp["leave"] += (_t2 - _t1) * 1e3
            self.ing.lend_tail(l, new[l], cap)
            sp["tail"] += (time.perf_counter() - _t2) * 1e3
        if isinstance(_st, dict):
            sp["g2l"] = float(_st.get("release_g2l_ms", 0.0)) - _g0
            sp["unclaim"] = float(_st.get("release_unclaim_ms", 0.0)) - _u0
        return n_out

    def _home_now(self, layers: Sequence[int]) -> str:
        """Every resident of ``layers`` that is away comes home into its slot (the slots must be FREE: mapped, not LENT). -> '' = all home; else why not (what is still away
        stays in ``away`` for the next RETURN). Never raises."""
        todo = {int(l): list(self.away[int(l)]) for l in layers if self.away.get(int(l))}
        if not todo:
            return ""
        if self.yielder is None:
            return "no yielder on this card"
        try:
            done, why = self.yielder.home(todo)
        except Exception as exc:  # noqa: BLE001 -- named; nothing is known to be home
            done, why = {}, f"{type(exc).__name__}: {str(exc)[:200]}"
        for l, items in todo.items():
            k = max(0, min(len(items), int(done.get(l, 0))))
            self.stats["homed"] += k
            if k >= len(items):
                self.away.pop(l, None)
            else:
                self.away[l] = items[k:]
        return why or ("" if not any(self.away.get(l) for l in todo) else "not every resident came home")

    def _home_split(self) -> str:
        fn = getattr(self.yielder, "split_line", None)
        try:
            return str(fn()) if callable(fn) else "-"
        except Exception:  # noqa: BLE001
            return "-"

    def abort(self, plan: Mapping[str, Any], why: str) -> str:
        """The record was aborted: :meth:`_abort` undoes it, and the abort is an account event too (a NACK takes a ``seq``, delta 0): ``self.abort_ack``."""
        msg = self._abort(plan, why)
        op = int(plan["op"])
        self.abort_ack = self._ev("lend_nack" if op in (OP_LEND, OP_LEND_ROOM) else "return_nack", plan.get("layers") or (), 0, "aborted")
        return msg

    def _abort(self, plan: Mapping[str, Any], why: str) -> str:
        """``execute`` did not run (the quiet window was never granted) or died: what ``plan`` changed is undone -- the slots it marked LENT are FREE again, the state goes back.
        A RETURN that did not run changes nothing (the layers stay lent). -> the refusal text."""
        if int(plan["op"]) in (OP_LEND, OP_LEND_ROOM):
            new = {l: k for l, k in dict(plan["layers"]).items() if l not in self.lent}
            try:                                   # whatever the work un-mapped goes back FIRST (idempotent: mapped chunks are skipped) -- a FREE slot over a covered VA would be written
                for _l, va, nb in self._spans(new):
                    self.backend.back_range(va, nb)
            except ReleaseError as exc:            # not back: the slots STAY lent (they ARE), the record is refused, the next RETURN takes them
                self.lent.update(new)
                self.state = "lent"
                return f"ROWS job aborted ({why}); the rows could not be mapped back ({exc}) and stay LENT"
            for l, kept in new.items():
                self.ing.return_tail(l, kept, self.layers[l][1])
        self.state = "lent" if self.lent else "idle"
        return f"ROWS job aborted before / during the VMM work: {why}"

    def apply(self, cells: Any, job: int) -> Result:
        """plan + execute in one call (tests / a caller without a round edge); the V100 peer calls the two halves itself."""
        plan, res = self.plan(cells, job)
        return res if plan is None else self.execute(plan)

    def status(self) -> Dict[str, Any]:
        """The M1 fields (contract 5.3): released_mib, lent_layers, lend_state."""
        return {"released_mib": round(self.backend.released_bytes() / 2**20, 1), "lent_layers": len(self.lent), "lend_state": self.state}


def register_release(rl: ReleaseLend, tier: int) -> None:
    """V100 construction: this process lends by RELEASE (``apply`` below dispatches to ``rl``); ``geo`` is the geometry the host's ``cap`` check is made against."""
    _ST.update(geo=dict(rl.geo), tier=int(tier), lent={}, pool=None, spill_pool=None, pass_pool=None, room_mode=False, lib=None, path=None, release=rl, why="registered")


def stage_small_bytes() -> Tuple[int, int]:
    """formhp-pf2b-small-1122 (43): ``(max, cap)`` in bytes. ``FLLIPER_FORMHP_PF2B_STAGE_SMALL_MIB`` (default 2 = torch's small-pool segment; 0 = off: every
    block of the stage pool lies in the lent rows, the state before) and ``FLLIPER_FORMHP_PF2B_STAGE_SMALL_CAP_MIB`` (default 64: what the stage pool may hold
    outside the lent rows at once; beyond it a small segment goes into the rows again and is counted, ``stage_small_full``)."""
    def mib(name: str, default: float) -> int:
        try:
            return max(0, int(float(os.environ.get(name, str(default))) * (1 << 20)))
        except ValueError:
            return int(default * (1 << 20))

    return mib("FLLIPER_FORMHP_PF2B_STAGE_SMALL_MIB", 2), mib("FLLIPER_FORMHP_PF2B_STAGE_SMALL_CAP_MIB", 64)


def _arm_stage_small(lib: Any) -> None:
    """PF2b's stage pool is about to be built on this peer: its small segments come from cudaMalloc (said once per boot)."""
    fn = getattr(lib, "fhpr_set_stage_small", None)
    if fn is None:   # a fake lib of a test
        return
    mx, cap = stage_small_bytes()
    fn(int(mx), int(cap))
    if not _ST.get("stage_small_said"):
        _ST["stage_small_said"] = True
        logger.info("%s tier=%s STAGE-SMALL %s: PF2b's stage pool takes blocks up to %d MiB (torch's small-pool segments: tensors <= 1 MiB) from cudaMalloc, never "
                    "from a lent row -- at most %d MiB at once, beyond it the rows again (counted: stage_small_full). What other modules cache at their first use "
                    "(GDN chunk tables, QSA counters) is small, is born in the stage thread and outlives the episode; in a lent row it refused every RETURN "
                    "(formhp-pf2b-small-1122; FLLIPER_FORMHP_PF2B_STAGE_SMALL_MIB=0 = off, FLLIPER_FORMHP_PF2B_STAGE_SMALL_CAP_MIB)",
                    MARK, _ST.get("tier"), "ON" if mx else "OFF", mx >> 20, cap >> 20)


def stage_small_stats() -> Dict[str, float]:
    """(43) what PF2b's stage pool holds OUTSIDE the lent rows: live / peak MiB, segments now, segments taken in all, refused by the cap. Zeros without it."""
    lib = _ST.get("lib")
    if lib is None or not hasattr(lib, "fhpr_stage_smalls"):
        return {"live_mib": 0.0, "peak_mib": 0.0, "blocks": 0.0, "taken": 0.0, "full": 0.0}
    return {"live_mib": float(lib.fhpr_stage_small_live()) / (1 << 20), "peak_mib": float(lib.fhpr_stage_small_peak()) / (1 << 20),
            "blocks": float(lib.fhpr_stage_small_blocks()), "taken": float(lib.fhpr_stage_smalls()), "full": float(lib.fhpr_stage_small_full())}


def alloc_stacks_on() -> bool:
    """(43) ``FLLIPER_FORMHP_PF2B_STAGE_ALLOC_STACKS`` (default ON; 0 = off): while a PF2b lend stands, torch keeps the python stack of every allocation that
    is still alive (``torch.cuda.memory._record_memory_history("state", context="alloc", stacks="python")`` -- torch's own instrument, nothing built here), so
    a refused RETURN names WHERE each leftover block was allocated. Off again at the accepted RETURN."""
    return os.environ.get("FLLIPER_FORMHP_PF2B_STAGE_ALLOC_STACKS", "1").strip().lower() not in ("0", "false", "off", "no")


def _alloc_stacks(on: bool, record: Any = None) -> None:
    if bool(_ST.get("alloc_stacks")) == bool(on) or (on and not alloc_stacks_on()):
        return
    try:
        if record is None:
            import torch

            if not torch.cuda.is_available():
                return
            record = torch.cuda.memory._record_memory_history
        if on:
            record("state", context="alloc", stacks="python")
        else:
            record(None)
        _ST["alloc_stacks"] = bool(on)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        if not _ST.get("alloc_stacks_said"):
            _ST["alloc_stacks_said"] = True
            logger.warning("%s allocation stacks not switched %s (%s: %s)", MARK, "on" if on else "off", type(exc).__name__, str(exc)[:120])


def leftover_blocks(ranges: Sequence[Tuple[int, int]], limit: int = 8, snapshot: Any = None) -> List[str]:
    """(43) torch's own view of the lent rows (``torch.cuda.memory_snapshot``): every block that is NOT free in a segment lying in a range -- ``MiB (requested
    bytes) state in a <small|large> segment of N MiB @ file:line:function < ...`` (the allocation's python stack, recorded while the lend stood: see
    :func:`alloc_stacks_on`) -- and every segment that is entirely free but still held (``... held free``: the pool object is still referenced somewhere).
    Largest first. This names what the tensor scan cannot see: a block held from C++, a block waiting for another stream. Never raises."""
    out: List[str] = []
    try:
        if snapshot is None:
            import torch

            try:
                segs = torch.cuda.memory_snapshot(include_traces=False)
            except TypeError:   # an older torch: no such argument
                segs = torch.cuda.memory_snapshot()
        else:
            segs = snapshot()
        rs = [(int(b), int(b) + int(n)) for b, n in ranges]
        hits: List[Tuple[int, str]] = []
        for seg in segs:
            a = int(seg.get("address", 0))
            if not any(lo <= a < hi for lo, hi in rs):
                continue
            total = int(seg.get("total_size", 0))
            kind = f"{seg.get('segment_type', '?')} segment of {total / float(1 << 20):.0f} MiB"
            busy = 0
            for blk in seg.get("blocks", ()):
                state = str(blk.get("state", "?"))
                if state == "inactive":
                    continue
                busy += 1
                size = int(blk.get("size", 0))
                where = [f"{os.path.basename(str(f.get('filename', '?')))}:{f.get('line', '?')}:{f.get('name', '?')}" for f in (blk.get("frames") or ())
                         if "/torch/" not in str(f.get("filename", ""))][:10]
                hits.append((size, f"{size / float(1 << 20):.2f}MiB (requested {int(blk.get('requested_size', 0))} B) {state} in a {kind} @ "
                                   + (" < ".join(where) if where else "no stack recorded")))
            if not busy:
                hits.append((total, f"a {kind} held free (no live block: torch did not hand it back -- the pool object is still referenced)"))
        hits.sort(key=lambda x: -x[0])
        out = [d for _n, d in hits[: int(limit)]]
        if len(hits) > int(limit):
            out.append(f"... ({len(hits)} in all)")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        out.append(f"(snapshot failed: {type(exc).__name__}: {str(exc)[:120]})")
    return out


def _drop_pool() -> None:
    """The pool reference goes (its cached segments return to the allocator once no tensor of it lives); the allocator cache is emptied."""
    _ST["pool"] = None
    _ST["spill_pool"] = None
    _ST["pass_pool"] = None
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 -- the live count decides
        pass


def leftover_tensors(ranges: Sequence[Tuple[int, int]], limit: int = 24, objects: Any = None, max_bytes: Optional[int] = None,
                     chains: Optional[List[str]] = None, n_chains: int = 2) -> List[str]:
    """formhp-pf2b-leftover-1122: WHICH tensors still lie in the pool ranges, and who holds them. Z1B58 / Z1B59: "the stage pool still holds 22 MiB
    (2 block(s))" on the 3080a after every episode, thousands of times -- the count names nobody. Every live torch tensor of the process is looked at once
    (gc.get_objects); one whose storage lies inside a range is described as ``shape dtype MiB <- holder``: the holder = the dict key / attribute it stands
    under and the type that owns that dict (two levels of gc.get_referrers), else the referrer's type. An instrument for the FIRST refusal of an episode:
    never raises, never keeps a tensor alive beyond its own frame."""
    import gc

    out: List[str] = []
    try:
        import torch

        rs = [(int(b), int(b) + int(n)) for b, n in ranges]
        seen: set = set()
        found: List[Tuple[int, str]] = []
        objs = gc.get_objects() if objects is None else list(objects)
        hctx: Dict[str, Any] = {"budget": 240, "ignore": {id(objs), id(objects)}}
        for o in objs:
            try:
                if not isinstance(o, torch.Tensor) or not getattr(o, "is_cuda", False) and objects is None:
                    continue
                st = o.untyped_storage()
                ptr, nb = int(st.data_ptr()), int(st.nbytes())
            except Exception:  # noqa: BLE001 -- an object torch cannot describe: not ours
                continue
            if ptr in seen or not any(lo <= ptr < hi for lo, hi in rs):
                continue
            seen.add(ptr)
            # (41) Z1B60: the first twelve hits were the card's own ARENA tensors ((135, 2) uint8, 354-362 MiB: the lent rows are views INTO them, so
            # their storage starts in a range) and the list was cut before the two leftovers. A storage larger than everything the pool holds live is not a
            # pool block; the rest goes out smallest first.
            if max_bytes is not None and nb > int(max_bytes):
                continue
            found.append((nb, f"{tuple(o.shape)} {str(o.dtype).replace('torch.', '')} {nb / float(1 << 20):.1f}MiB <- {_holder(o, objs, 0, hctx)}", o))
        found.sort(key=lambda x: -x[0])      # (42) the LARGEST first: Z1B61 listed 24 metadata tensors of a few bytes and was cut before the 11-MiB blocks
        out = [d for _n, d, _o in found[: int(limit)]]
        if chains is not None:
            # formhp-pf2b-leftchain-1126 (281): for the largest hits the PATH up to what keeps them (a frame, a module, a thread)
            for nb_, _d, o_ in found[: max(0, int(n_chains))]:
                chains.append(f"{tuple(o_.shape)} {nb_ / float(1 << 20):.1f}MiB <- "
                              + holder_chain(o_, frames=hctx.get("frames"), live=hctx.get("live"), ignore=set(hctx["ignore"]) | {id(found), id(objs)}))
        more = len(found) > int(limit)
        found = []                       # (281) the scan's own references to the tensors go before it returns
        if more:
            out.append("...")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        out.append(f"(scan failed: {type(exc).__name__}: {str(exc)[:120]})")
    return out


_LIST_ITER = type(iter([]))


def _frame_locals_index(limit_threads: int = 512, limit_depth: int = 64) -> Tuple[Dict[int, str], set]:
    """``(index, live)``: ``index[id(object)] = "frame file:function:line local NAME (thread T)"`` for every local of every frame of every OTHER thread, and
    for the items of a list / tuple / dict standing in such a local (one level); ``live`` = the ids of every frame that is on some thread's stack right now.
    gc.get_referrers does NOT see the locals of a frame that is still executing (CPython >= 3.11 keeps them in the interpreter's own frame, no gc object) --
    a service thread parked in its loop holds the last episode's objects exactly there (Z1B62: "(256,) bool <- cell", the scan's own cell and nothing
    else). Read once per scan; racy against the running threads, an instrument: never raises. No frame stays in a local of this function when it returns
    (a frame in its own locals is a cycle that keeps the whole calling stack, and every tensor in it, alive until the next gc)."""
    import sys
    import threading

    out: Dict[int, str] = {}
    live: set = set()
    fr = None
    stacks: List[Any] = []
    try:
        me = threading.get_ident()
        names = {th.ident: th.name for th in threading.enumerate()}
        stacks = list(sys._current_frames().items())
        for n, (tid, top) in enumerate(stacks):
            fr, depth = top, 0
            while fr is not None and depth < int(limit_depth):
                depth += 1
                live.add(id(fr))
                if tid != me and n < int(limit_threads):
                    try:
                        where = f"frame {os.path.basename(fr.f_code.co_filename)}:{fr.f_code.co_name}:{fr.f_lineno}"
                        for k, v in list(fr.f_locals.items()):
                            tag = f"{where} local {k} (thread {names.get(tid, tid)})"
                            out.setdefault(id(v), tag)
                            if isinstance(v, (list, tuple)) and len(v) <= 256:
                                for x in v:
                                    out.setdefault(id(x), tag + "[..]")
                            elif isinstance(v, dict) and len(v) <= 256:
                                for kk, x in list(v.items()):
                                    out.setdefault(id(x), tag + f"[{str(kk)[:24]}]")
                    except Exception:  # noqa: BLE001 -- a frame that changed under the read
                        pass
                fr = fr.f_back
    except Exception:  # noqa: BLE001
        pass
    finally:
        fr = top = None   # noqa: F841
        del stacks[:]
    return out, live


def _key_of(d: Any, v: Any) -> Optional[str]:
    """The key ``v`` stands under in ``d`` (a function of its own: a generator in :func:`_holder` would put the tensor into a cell -- and every tensor of
    Z1B61 / Z1B62 was 'held by a cell', the scan's own)."""
    try:
        for k, x in list(d.items()):
            if x is v:
                return str(k)
    except Exception:  # noqa: BLE001
        pass
    return None


def _chain_unseen(rs: List[Any], seen: set) -> List[Any]:
    out = []
    for r in rs:
        if id(r) not in seen:
            out.append(r)
    return out


def _chain_first(rs: List[Any], ty: Any) -> Any:
    for r in rs:
        if isinstance(r, ty):
            return r
    return None


def _attr_of(owner: Any, value: Any) -> Optional[str]:
    """The attribute of ``owner`` that IS ``value`` (its ``__dict__``, then its slots); None = not an attribute of it."""
    try:
        d = getattr(owner, "__dict__", None)
        if isinstance(d, dict):
            k = _key_of(d, value)
            if k is not None:
                return k
        for cls in type(owner).__mro__:
            for name in getattr(cls, "__slots__", ()) or ():
                try:
                    if getattr(owner, name, None) is value:
                        return str(name)
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        pass
    return None


def _dict_owner(d: Any, rs: List[Any]) -> Any:
    for o in rs:
        if getattr(o, "__dict__", None) is d:
            return o
    return None


def _chain_step(cur: Any, rs: List[Any], refs: Any) -> Tuple[Any, str]:
    """One level of :func:`holder_chain`: which referrer of ``cur`` is followed, and its name. No closure over a loop variable here or there: a cell
    that holds the object would show up as its referrer at the next level (the trap :func:`_key_of` names)."""
    import types as _types

    plain = (dict, list, tuple, set, frozenset, _types.FrameType, _types.CellType, _types.FunctionType, _types.MethodType, _types.GeneratorType)
    for r in rs:                                        # an object that holds it as an attribute (3.12: no __dict__ object in between)
        if isinstance(r, plain) or isinstance(r, type):
            continue
        k = _attr_of(r, cur)
        if k is not None:
            if isinstance(r, _types.ModuleType):
                return r, f"module {r.__name__.rsplit('.', 1)[-1]}.{k}"
            return r, f"{type(r).__name__}.{k}"
    for r in rs:                                        # an object's __dict__ gc shows as a dict
        if isinstance(r, dict):
            owner = _dict_owner(r, refs(r))
            if owner is not None:
                key = _key_of(r, cur) or "?"
                if isinstance(owner, _types.ModuleType):
                    return owner, f"module {owner.__name__.rsplit('.', 1)[-1]}.{key}"
                return owner, f"{type(owner).__name__}.{key}"
    for r in rs:
        if isinstance(r, dict):
            return r, f"dict[{_key_of(r, cur) or '?'}] (len {len(r)})"
        if isinstance(r, (list, tuple, set, frozenset)):
            return r, f"{type(r).__name__}(len {len(r)})"
    for r in rs:
        if isinstance(r, _types.CellType):
            return r, "cell"
    r = rs[0]
    if isinstance(r, (_types.FunctionType, _types.MethodType)):
        return r, f"function {str(getattr(r, '__module__', '?')).rsplit('.', 1)[-1]}.{getattr(r, '__qualname__', '?')}"
    return r, type(r).__name__


#: formhp-pf2b-leftchain-1126 (281): gc.get_referrers calls ONE chain may make (each walks the whole heap: a few hundred ms in a rank process)
CHAIN_BUDGET = 18
CHAIN_DEPTH = 12


def holder_chain(t: Any, frames: Optional[Dict[int, str]] = None, live: Optional[set] = None, ignore: Optional[set] = None,
                 budget: int = CHAIN_BUDGET, depth: int = CHAIN_DEPTH, referrers: Any = None) -> str:
    """formhp-pf2b-leftchain-1126 (281): the PATH from a leftover tensor up to what keeps it alive -- ``Type.attr <- Type.attr <- ... <- ROOT``.

    Z1D66 (b7e98e2b82), the abort inside a stage pass that ended the server: "LEFTOVER after the episode ... (6, 3, 48, 128, 128)
    float32 54.0MiB <- State.temporal | (3, 206528) int32 2.4MiB <- StageReqPool.req_to_token; QwenSparseAttnBackend.req_to_token | ... <-
    list(len 1) in [State.conv]" -- :func:`_holder` names who refers to the tensor, ONE level: the stage's own state pool and request pool.
    That those hold their tensors says nothing; the question is who still holds THEM 14 s after the stage's teardown ("teardown 3" ms in
    the STOP line), 1871 refused RETURNs long. Here one referrer is followed per level until a ROOT is met: a local of a frame on some
    thread's stack (``frames``: :func:`_frame_locals_index` -- gc does not see those), a frame object gc sees (finished: kept by a
    traceback or a cycle), a module, a thread. Preference per level: a frame, an object whose ``__dict__`` the value stands in, a cell
    (-> its function), a container, anything else. Bounded by ``budget`` heap walks and ``depth`` levels; never raises; keeps nothing."""
    import gc
    import sys
    import threading
    import types as _types

    refs_of = referrers or gc.get_referrers
    frames = frames or {}
    live = live or set()
    own = set(ignore or ())
    f = sys._getframe()
    while f is not None:
        own.add(id(f))
        f = f.f_back
    path: List[str] = []
    seen = {id(t)}
    left = {"n": int(budget)}

    def refs(x: Any) -> List[Any]:
        if left["n"] <= 0:
            return []
        left["n"] -= 1
        got = [r for r in refs_of(x) if id(r) not in own and not isinstance(r, _LIST_ITER)]
        own.add(id(got))
        return got

    def frame_text(fr: Any) -> str:
        return (("" if id(fr) in live else "FINISHED ") + f"frame {os.path.basename(fr.f_code.co_filename)}:{fr.f_code.co_name}:{fr.f_lineno}"
                + ("" if id(fr) in live else " (kept by a traceback or a cycle)"))

    cur: Any = t
    try:
        for _lvl in range(int(depth)):
            hit = frames.get(id(cur))
            if hit:
                path.append("ROOT " + hit)
                break
            if isinstance(cur, _types.ModuleType):
                path.append(f"ROOT module {cur.__name__}")
                break
            if isinstance(cur, threading.Thread):
                path.append(f"ROOT thread {cur.name} (alive={cur.is_alive()})")
                break
            rs = _chain_unseen(refs(cur), seen)
            if not rs:
                path.append("ROOT ? (no further referrer gc sees%s)" % ("; budget spent" if left["n"] <= 0 else ": a C-level holder or a live frame's temporary"))
                break
            fr = _chain_first(rs, _types.FrameType)
            if fr is not None:
                path.append("ROOT " + frame_text(fr))
                break
            nxt, label = _chain_step(cur, rs, refs)
            path.append(label)
            seen.add(id(nxt))
            cur = nxt
        else:
            path.append(f"... (deeper than {int(depth)} levels)")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        path.append(f"(chain not taken: {type(exc).__name__}: {str(exc)[:80]})")
    finally:
        cur = None
    return " <- ".join(path) or "-"


def _holder(t: Any, skip: Any, depth: int = 0, ctx: Optional[Dict[str, Any]] = None) -> str:
    """Who refers to ``t``: ``Type.attr`` (an attribute), ``Type._buffers[name]`` (a module buffer: the dict of a dict of an object), ``closure of
    module.function`` (a cell), ``frame file:function:line`` (a local of a frame that is NOT the scan's own: a parked thread), a container's type -- and, for a
    list / tuple, who holds THAT (two levels up). The scan's own frames and lists are left out (``ctx["ignore"]``, shared by the whole scan);
    ``ctx["budget"]`` bounds the gc.get_referrers calls of one scan (each walks the whole heap)."""
    import gc
    import sys
    import types as _types

    ctx = {"budget": 96, "ignore": set()} if ctx is None else ctx
    own = ctx["ignore"]
    own.add(id(skip))
    f = sys._getframe()
    while f is not None:
        own.add(id(f))
        f = f.f_back

    def refs(x: Any) -> List[Any]:
        if ctx["budget"] <= 0:
            return []
        ctx["budget"] -= 1
        got = [r for r in gc.get_referrers(x) if id(r) not in own and not isinstance(r, _LIST_ITER)]
        own.add(id(got))
        return got

    def owner_of(d: Any) -> List[Tuple[str, Optional[str]]]:
        got: List[Tuple[str, Optional[str]]] = []
        for rr in refs(d):
            if isinstance(rr, _types.FrameType):
                continue
            if getattr(rr, "__dict__", None) is d:
                got.append((type(rr).__name__ if not isinstance(rr, _types.ModuleType) else f"module {rr.__name__.rsplit('.', 1)[-1]}", None))
            elif isinstance(rr, dict):
                k2 = _key_of(rr, d)
                if k2 is None:
                    continue
                for r3 in refs(rr):
                    if getattr(r3, "__dict__", None) is rr:
                        got.append((type(r3).__name__ if not isinstance(r3, _types.ModuleType) else f"module {r3.__name__.rsplit('.', 1)[-1]}", k2))
        return got

    names: List[str] = []
    try:
        if "frames" not in ctx:
            ctx["frames"], ctx["live"] = _frame_locals_index()
        hit = ctx["frames"].get(id(t))
        if hit:
            names.append(hit)
        for r in refs(t):
            if isinstance(r, _types.FrameType):
                # a frame object gc can see: one that has FINISHED and is still referenced (a stored exception's traceback, a cycle) -- or a live one that
                # was materialized (sys._getframe, a debugger)
                names.append(("" if id(r) in ctx["live"] else "finished ") + f"frame {os.path.basename(r.f_code.co_filename)}:{r.f_code.co_name}:{r.f_lineno}"
                             + ("" if id(r) in ctx["live"] else " (kept by a traceback or a cycle)"))
            elif isinstance(r, _types.CellType):
                fns = [fn for clo in refs(r) if isinstance(clo, tuple) for fn in refs(clo) if isinstance(fn, _types.FunctionType)]
                names.append("closure of " + ", ".join(f"{str(fn.__module__).rsplit('.', 1)[-1]}.{fn.__qualname__}" for fn in fns[:2]) if fns else "cell")
            elif isinstance(r, dict):
                key = _key_of(r, t) or "?"
                ow = owner_of(r)
                if ow:
                    names += [f"{ty}.{key}" if k2 is None else f"{ty}.{k2}[{key}]" for ty, k2 in ow[:2]]
                else:
                    names.append(f"dict[{key}]")
            elif isinstance(r, (list, tuple)):
                above = _holder(r, skip, depth + 1, ctx) if depth < 2 and ctx["budget"] > 0 else ""
                names.append(f"{type(r).__name__}(len {len(r)})" + (f" in [{above}]" if above and not above.startswith("no python referrer") else ""))
            else:
                # an object that keeps its attributes inline (no dict object of its own: the referrer is the instance)
                d = getattr(r, "__dict__", None)
                key = _key_of(d, t) if isinstance(d, dict) else None
                names.append(f"{type(r).__name__}.{key}" if key else type(r).__name__)
            if len(names) >= 4:
                break
    except Exception as exc:  # noqa: BLE001
        names.append(f"?{type(exc).__name__}")
    return "; ".join(names) or "no python referrer (a C++ holder: a graph, a stream event, the allocator's deferred free)"


#: (44) refused RETURNs in a row with the SAME live bytes before torch's cuBLAS workspaces are cleared (the stage's teardown is over when the figure stands)
BLAS_CLEAR_NACKS = 3


def blas_clear_on() -> bool:
    """(44) ``FLLIPER_FORMHP_PF2B_BLAS_CLEAR`` (default ON; 0 = off): see :func:`_blas_clear`."""
    return os.environ.get("FLLIPER_FORMHP_PF2B_BLAS_CLEAR", "1").strip().lower() not in ("0", "false", "off", "no")


def _blas_clear(live: int, clear: Any = None, empty: Any = None) -> bool:
    """formhp-pf2b-blas-1122 (44): the stage pool still holds ``live`` bytes and the figure has stood for :data:`BLAS_CLEAR_NACKS` refused RETURNs -> torch's
    cuBLAS workspaces are cleared ONCE per lend (``torch._C._cuda_clearCublasWorkspaces``: torch's own call, the one it makes itself before a graph capture),
    the cache is emptied, and the pool's figure before / after is said. WHY (read from torch's source, to be confirmed by this very line): the first cuBLAS
    call on a (handle, stream) allocates that pair's workspace -- 4096 KiB x 2 + 16 KiB x 8 = 8320 KiB on every card but sm90 -- through torch's caching
    allocator, i.e. in the pool of the calling thread: the STAGE pool for a stage thread on its stage stream. It is kept in a process-wide C++ map, no python
    object refers to it, and between 1 and 10 MiB torch cuts it from a 20-MiB segment: "22 MiB in 2 blocks" = that segment + the 2-MiB small segment of
    (43), and no tensor larger than 256 bytes (Z1B62). The next cuBLAS call of any thread allocates its workspace again (8 MiB from the cache).
    -> True when the call was made."""
    key = int(_ST.get("lends", 0))
    st = _ST.get("blas_state")
    if not isinstance(st, dict) or st.get("lend") != key:
        st = _ST["blas_state"] = {"lend": key, "live": -1, "run": 0, "done": False}
    if int(live) == st["live"]:
        st["run"] += 1
    else:
        st["live"], st["run"] = int(live), 1
    if st["done"] or st["run"] < BLAS_CLEAR_NACKS or not blas_clear_on():
        return False
    st["done"] = True
    try:
        lib = _ST.get("lib")
        b0 = (int(lib.fhpr_live()), int(lib.fhpr_blocks())) if lib is not None else (int(live), -1)
        if clear is None or empty is None:
            import torch

            clear = clear or torch._C._cuda_clearCublasWorkspaces
            empty = empty or torch.cuda.empty_cache
        clear()
        empty()
        b1 = (int(lib.fhpr_live()), int(lib.fhpr_blocks())) if lib is not None else (-1, -1)
        _ST["blas_cleared"] = int(_ST.get("blas_cleared", 0)) + 1
        logger.info("%s tier=%s CUBLAS-WORKSPACE cleared (the figure stood for %d refused RETURNs): the stage pool held %.1f MiB in %d block(s) in the lent rows, "
                    "after torch's cuBLAS workspaces were cleared %.1f MiB in %d block(s) -- %s (formhp-pf2b-blas-1122; n=%d this boot; "
                    "FLLIPER_FORMHP_PF2B_BLAS_CLEAR=0 = off)", MARK, _ST.get("tier"), BLAS_CLEAR_NACKS, b0[0] / float(1 << 20), b0[1], b1[0] / float(1 << 20), b1[1],
                    "THAT was what the rows held: a stage thread's cuBLAS workspace" if 0 <= b1[0] < b0[0] else "nothing changed: the holder is another one",
                    int(_ST["blas_cleared"]))
    except Exception as exc:  # noqa: BLE001 -- the live count decides
        logger.warning("%s CUBLAS-WORKSPACE not cleared (%s: %s)", MARK, type(exc).__name__, str(exc)[:160])
    return True


#: (42) refused RETURNs in a row with the SAME live bytes before the scan runs: the first refusals come while the stage is still being torn down
#: (Z1B61: 102 MiB live and the whole stage runner among the hits); what is left behind is what stays when the figure stands still
LEFTOVER_STABLE_NACKS = 25


def _leftover_said(live: int) -> None:
    """A LEFTOVER line for every live figure that STANDS (the same bytes for :data:`LEFTOVER_STABLE_NACKS` refused RETURNs in a row), at most three per lend:
    the stage's own teardown is over by then, the hits are what really stays."""
    key = int(_ST.get("lends", 0))
    st = _ST.get("leftover_state")
    if not isinstance(st, dict) or st.get("lend") != key:
        st = _ST["leftover_state"] = {"lend": key, "live": -1, "run": 0, "said": []}
    if int(live) == st["live"]:
        st["run"] += 1
    else:
        st["live"], st["run"] = int(live), 1
    if st["run"] != LEFTOVER_STABLE_NACKS or int(live) in st["said"] or len(st["said"]) >= 3:
        return
    st["said"].append(int(live))
    try:
        ranges = tail_ranges(_ST["geo"], _ST["lent"])
        chains: List[str] = []
        # On request only: the search holds every object of the process for seconds, also a tuple another thread is just building -- that thread ends with "SystemError: tupleobject.c:909"
        # (gc_instrument.objects_tracked says how). The figures and the allocator's own blocks below need no such list.
        from .environ import envs

        asked = bool(envs.FLLIPER_FORMHP_PF2B_LEFTOVER_SCAN.get())
        got = leftover_tensors(ranges, max_bytes=int(live), chains=chains) if asked else []
        blks = leftover_blocks(ranges)
        lib = _ST.get("lib")
        in_pool = int(lib.fhpr_live()) if lib is not None else -1
        spill = int(getattr(lib, "fhpr_spill_live", lambda: 0)()) if lib is not None else -1
        blocks = int(lib.fhpr_blocks()) if lib is not None else -1
        logger.warning("%s tier=%s LEFTOVER after the episode (the figure stood for %d refused RETURNs): %d MiB live in %d block(s) (in the lent rows %d MiB, "
                       "spilled beyond them %d MiB), %d torch tensor(s) found in the %d lent range(s), largest first: %s || TORCH BLOCKS not free in the lent "
                       "rows, largest first: %s (formhp-pf2b-leftover-1122; a spilled block lies outside the ranges and is not located here; a block without "
                       "a tensor = held outside Python)", MARK, _ST.get("tier"), LEFTOVER_STABLE_NACKS, int(live) >> 20, blocks, in_pool >> 20, spill >> 20,
                       len([g for g in got if g != "..."]) if asked else -1, len(ranges),
                       (" | ".join(got) or "-") if asked else "not looked for (FLLIPER_FORMHP_PF2B_LEFTOVER_SCAN=1 asks for it)", " | ".join(blks) or "-")
        for i, ch in enumerate(chains):
            logger.warning("%s tier=%s LEFTOVER-CHAIN #%d (who keeps it, up to the root; formhp-pf2b-leftchain-1126): %s", MARK, _ST.get("tier"), i + 1, ch)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s LEFTOVER scan not taken (%s: %s)", MARK, type(exc).__name__, str(exc)[:160])


def apply(cells: Any, job: int, tier_map: Any, tier: Optional[int], *, drop_pool: Any = None, data: Any = None) -> Result:
    """The ROWS record at this peer's round boundary -- only the cells of this peer's tier (none: acked unchanged). Never raises, never waits."""
    t0 = time.perf_counter()
    t = tier if tier is not None else _ST["tier"]
    arr = np.asarray(cells, dtype=np.int64).reshape(-1, 5) if len(cells) else np.zeros((0, 5), np.int64)
    mine = arr[arr[:, 2] == int(t)] if t is not None else arr[:0]
    if len(mine) == 0:
        return Result(cells=0)
    op = int(job) & 3
    if op == OP_XPUT:
        return _apply_xput(mine, int(job), t, t0, data)
    if op == OP_RETURN and _XPUT.get("end") is not None:
        # formhp-pf2b-epbuf-1123 (71): the lent rows go back = the episode is over on this card -- whatever it still maps of the episode's RAM buffer is
        # dropped HERE, record or no record (Z1B96: a refused save left the drop unsent, both 3080s kept 22 GiB pinned, the next episode's buffer
        # ended in "No space left on device" and the host had 10 GiB left)
        try:
            _XPUT["end"]()
        except Exception as exc:  # noqa: BLE001 -- a clean-up never refuses the RETURN
            logger.warning("%s tier=%s the episode buffer's drop at the RETURN raised %s: %s", MARK, t, type(exc).__name__, exc)
    if isinstance(_ST.get("release"), ReleaseLend):   # v100lend-peer-1110: the V100's backend releases; the guard reads the ingest, not the tier map
        return _ST["release"].apply(cells, job)
    lib = _ST["lib"]

    def nack(why: str, detail=(0, 0, 0, 0)) -> Result:
        _ST["nacks"] = int(_ST["nacks"]) + 1
        if op == OP_RETURN:
            _ST["return_nacks"] = int(_ST["return_nacks"]) + 1
        logger.warning("%s tier=%s REFUSED (NACK) %s job=%d: %s", MARK, t, "LEND" if op in (OP_LEND, OP_LEND_ROOM) else "RETURN" if op == OP_RETURN else op,
                       int(job), why)
        _effect()
        return Result(nack=why, detail=tuple(int(x) for x in detail), ms=(time.perf_counter() - t0) * 1e3, cells=len(mine))

    if lib is None:
        return nack(f"no stage pool on this peer ({_ST['why']})", (int(mine[0][0]), NACK_NO_BACKEND, 0, 0))
    if not _ST["geo"]:
        return nack(f"no born arena geometry on this peer ({_ST['why']})", (int(mine[0][0]), NACK_NO_GEOMETRY, 0, 0))
    # cell (layer, -1, tier, rows kept, dense rows): the dense rows (word 4) stay out of the pool (PF2b's dense views, coordinated 08.11.)
    targets = {int(r[0]): (max(0, int(r[3])), max(0, int(r[4]))) for r in mine}
    if op in (OP_LEND, OP_LEND_ROOM):
        missing = [l for l in targets if l not in _ST["geo"]]
        if missing:
            return nack(f"layer(s) {missing[:4]} have no born arena on this peer", (missing[0], NACK_LAYER_UNKNOWN, missing[0], 0))
        layerbound = bool((mine[:, 1] == LB_ROWS_MARK).all())
        if layerbound:
            _ST["lb_lends"] = int(_ST.get("lb_lends", 0)) + 1
        try:  # the place swap emptied the tails: no live expert of this tier at/above the rows kept (host mirror of the tier map, no device read)
            tier_of, slot_of = (np.asarray(x) for x in tier_map.host_tables()[:2])
            for l, (kept, _dense) in ({} if layerbound else targets).items():
                live = np.nonzero((tier_of[l] == int(t)) & (slot_of[l] >= kept))[0]
                if len(live):
                    e = int(live[0])
                    return nack(f"layer {l}: expert {e} lives in slot {int(slot_of[l][e])} >= {kept} rows kept (the place swap did not empty the tail)",
                                (l, e, kept, int(slot_of[l][e])))
        except Exception as exc:  # noqa: BLE001 -- no proof the tails are empty: refuse
            return nack(f"the tier map could not be read for the guard: {type(exc).__name__}: {exc}", (int(mine[0][0]), NACK_TIERMAP_UNREADABLE, 0, 0))
        new = {l: k for l, k in targets.items() if _ST["lent"].get(l) != k}
        if any(l in _ST["lent"] for l in new) and int(lib.fhpr_live()) > 0:
            return nack("a lent layer changes its rows while the pool holds tensors", (next(iter(new)), NACK_BUSY, 0, 0))
        lent = dict(_ST["lent"])
        lent.update(targets)
        if int(lib.fhpr_live()) == 0 and lib.fhpr_reset():
            ranges = tail_ranges(_ST["geo"], lent)
        else:
            ranges = tail_ranges(_ST["geo"], {l: lent[l] for l in new})   # live tensors: only the new layers' tails are added
        for b, n in ranges:
            if not lib.fhpr_add(b, n):
                return nack("the allocator's range table is full", (0, NACK_RANGE_TABLE_FULL, len(ranges), 0))
        _ST["lent"] = lent
        _ST["lends"] = int(_ST["lends"]) + 1
        if op == OP_LEND:
            _alloc_stacks(True)        # (43) PF2b's lend: torch keeps the allocation stack of what stays alive, until the accepted RETURN
        for l, (kept, _dense) in targets.items():   # D3: the tails that just left the arena carry no READY shadow
            drop_tailed_shadows(int(l), int(kept))
        if op == OP_LEND_ROOM:
            _ST["room_mode"] = True    # formhp-vramboss-s4-1109 S4d: the normal prefill rounds allocate in the tails from the next round on
            _ST["room_rounds"] = 0
    elif op == OP_RETURN:
        if _ST.get("room_mode"):
            pool_line("episode end (RETURN)")   # the episode's pool figures, before the pool goes (one line per episode end)
        (drop_pool or _drop_pool)()
        live = int(lib.fhpr_live()) + int(getattr(lib, "fhpr_spill_live", lambda: 0)())   # (a fake lib of a test has no overflow table)
        if live > 0:
            # condition (2): a stage still holds tensors -- refused, nothing waits; the host asks again at its next event, the bound stays
            _blas_clear(live)          # (44) once per lend, when the figure stands: what no python object holds (the next ask finds the pool empty)
            _leftover_said(live)
            return nack(f"the stage pool still holds {live >> 20} MiB ({int(lib.fhpr_blocks())} block(s)): RETURN only with an empty pool",
                        (int(mine[0][0]), NACK_POOL_LIVE, live >> 20 & 0xFFFF, 0))
        lent = {l: k for l, k in _ST["lent"].items() if l not in targets}
        lib.fhpr_reset()
        for b, n in tail_ranges(_ST["geo"], lent):
            lib.fhpr_add(b, n)
        _ST["lent"] = lent
        if not lent:
            _ST["room_mode"] = False
            _alloc_stacks(False)
        _ST["returns"] = int(_ST["returns"]) + 1
        sm = stage_small_stats()
        if sm["taken"]:
            logger.info("%s tier=%s STAGE-SMALL at the accepted RETURN: %.0f MiB in %d segment(s) still held outside the lent rows (what outlives the episode: "
                        "caches of other modules), peak %.0f MiB, %d segment(s) taken in all this boot, %d refused by the cap (formhp-pf2b-small-1122)",
                        MARK, t, sm["live_mib"], int(sm["blocks"]), sm["peak_mib"], int(sm["taken"]), int(sm["full"]))
    else:
        return nack(f"unknown ROWS op {op}", (int(mine[0][0]), NACK_UNKNOWN_OP, op, 0))
    ms = (time.perf_counter() - t0) * 1e3
    logger.info("%s tier=%s %s: %d layer(s) %s -> lent layers %d, pool range %.0f MiB, live %.0f MiB, peak %.0f MiB, fhpr_maxreq %.0f MiB (%.1f ms; lends=%d returns=%d "
                "nacks=%d; largest range " + f"{largest_range() / (1 << 20):.0f} MiB)", MARK, t, ("LEND_ROOM" if op == OP_LEND_ROOM else "LEND") if op in (OP_LEND, OP_LEND_ROOM) else "RETURN", len(targets), sorted(targets.items())[:4], len(_ST["lent"]),
                float(lib.fhpr_total()) / (1 << 20), float(lib.fhpr_live()) / (1 << 20), float(lib.fhpr_peak()) / (1 << 20),
                (float(lib.fhpr_maxreq()) / (1 << 20)) if hasattr(lib, "fhpr_maxreq") else 0.0, ms,
                int(_ST["lends"]), int(_ST["returns"]), int(_ST["nacks"]))
    _effect()
    return Result(ms=ms, cells=len(mine))


def pool_stats() -> Dict[str, float]:
    lib = _ST["lib"]
    if lib is None:
        return {"range_mib": 0.0, "live_mib": 0.0, "peak_mib": 0.0, "fails": 0.0, "spills": 0.0, "spill_live_mib": 0.0, "spill_peak_mib": 0.0, "maxreq_mib": 0.0}
    if not hasattr(lib, "fhpr_spills"):   # a fake lib of a test
        return {"range_mib": float(lib.fhpr_total()) / (1 << 20), "live_mib": float(lib.fhpr_live()) / (1 << 20), "peak_mib": float(lib.fhpr_peak()) / (1 << 20),
                "fails": float(lib.fhpr_fails()), "spills": 0.0, "spill_live_mib": 0.0, "spill_peak_mib": 0.0,
                "maxreq_mib": (float(lib.fhpr_maxreq()) / (1 << 20)) if hasattr(lib, "fhpr_maxreq") else 0.0}
    return {"range_mib": float(lib.fhpr_total()) / (1 << 20), "live_mib": float(lib.fhpr_live()) / (1 << 20),
            "peak_mib": float(lib.fhpr_peak()) / (1 << 20), "fails": float(lib.fhpr_fails()), "spills": float(lib.fhpr_spills()),
            "spill_live_mib": float(lib.fhpr_spill_live()) / (1 << 20), "spill_peak_mib": float(lib.fhpr_spill_peak()) / (1 << 20),
            "maxreq_mib": (float(lib.fhpr_maxreq()) / (1 << 20)) if hasattr(lib, "fhpr_maxreq") else 0.0}


def pool_free_mib() -> float:
    """formhp-vramboss-s4-1109 S4d: the lent tails' FREE MiB (range - live) -- the board's ``ST_PV_POOL`` (what the next sub-chunk transient may take
    from the pool). 0 with no lent rows. Never raises.
    review-vramboss-s4-1109 B1: only in the ROOM mode (``OP_LEND_ROOM``) -- PF2b's LEND (``OP_LEND``) lends the same tails to PF2b's stage pool, but the normal
    prefill round does NOT allocate there (``_enter_room_pool`` needs ``room_mode``); publishing those tails would make the host's width fit
    (``formhp_peer_vram`` have = free + ret + pool) price the peer for MiB its normal round cannot use -> a wider chunk than the peer carries."""
    try:
        lib = _ST["lib"]
        if lib is None or not _ST["lent"] or not _ST.get("room_mode"):
            return 0.0
        return max(0.0, float(int(lib.fhpr_total()) - int(lib.fhpr_live())) / (1 << 20))
    except Exception:  # noqa: BLE001
        return 0.0


def pool_line(why: str) -> str:
    """formhp-vramboss-s4d-1109: ``FORMHP-PEER-ROWS POOL`` -- the figures of a peer room's pool (the normal prefill rounds that allocated in the lent tails): range, live,
    peak, the overflow (``spills`` = blocks that did not fit the tails and came from cudaMalloc, ``spill_peak_mib``) and ``maxreq_mib`` (``fhpr_maxreq``: the largest single
    request, the tail plan's minimum range). Said at the first round of the episode and at its end. -> the line."""
    st = pool_stats()
    line = (f"{MARK} POOL room_mode={int(bool(_ST.get('room_mode')))} rounds={int(_ST.get('room_rounds', 0))} range_mib={st['range_mib']:.0f} live_mib={st['live_mib']:.0f} "
            f"peak_mib={st['peak_mib']:.0f} spills={st['spills']:.0f} spill_peak_mib={st['spill_peak_mib']:.0f} fails={st['fails']:.0f} maxreq_mib={st['maxreq_mib']:.1f} "
            f"lent_layers={len(_ST['lent'])} ({why}; spills are allocations beyond the lent tails, counted: FE peer-rows)")
    sm = stage_small_stats()
    if sm["taken"]:
        line += f" stage_small_live_mib={sm['live_mib']:.0f} stage_small_peak_mib={sm['peak_mib']:.0f} stage_small_taken={sm['taken']:.0f} stage_small_full={sm['full']:.0f}"
    logger.info("%s", line)
    return line


def note_pool_round() -> None:
    """A prefill round of this peer that ran in the room pool ended (``formhp_peer_cold._exit_room_pool`` / ``formhp_peer_vram.board_round_end``): counted; the first
    round of an episode says the POOL line. Never raises."""
    try:
        _ST["room_rounds"] = int(_ST.get("room_rounds", 0)) + 1
        if _ST["room_rounds"] == 1:
            pool_line("first round of the episode in the pool")
        _effect()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def stage_pool(*, mempool_factory: Any = None, use_pool: Any = None, spill: bool = False, stage_pass: bool = False):
    """PF2b's stage allocates in here on this peer: ``with formhp_peer_rows.stage_pool(): ...``. No lent rows / no allocator -> StageRefused (named,
    the episode does not run). An allocation beyond the lent tails is an OOM INSIDE the pool (condition 1: never a fallback into the normal allocator)."""
    if not _ST["lent"] or _ST["lib"] is None or _ST["path"] is None and mempool_factory is None:
        _ST["stage_refused"] = int(_ST["stage_refused"]) + 1
        raise StageRefused(f"{MARK}: no lent rows on this peer ({_ST['why']}; lent layers {len(_ST['lent'])})")
    # formhp-vramboss-s4-1109 S4d: ``spill=True`` = the NORMAL prefill path's pool (its own MemPool over ``fhpr_malloc_spill``: the lent tails first, then cudaMalloc);
    # ``spill=False`` = PF2b's pool, no overflow (S5b-P condition 1 unchanged)
    # (45) ``stage_pass=True`` = PF2b's stage PASS (formhp_pf2b_stagesvc._pass_pool): the spill pool's rules (the lent tails first, an overflow from cudaMalloc,
    # counted) over ``fhpr_malloc_stage``, whose small segments never lie in a lent row -- a pool of its own, so the normal round's room pool keeps its entry
    key = "pass_pool" if stage_pass else ("spill_pool" if spill else "pool")
    if _ST.get(key) is None:
        if mempool_factory is not None:
            _ST[key] = mempool_factory()
        else:
            import torch

            if stage_pass or not spill:
                _arm_stage_small(_ST["lib"])
            entry = "fhpr_malloc_stage" if stage_pass else ("fhpr_malloc_spill" if spill else "fhpr_malloc")
            alloc = torch.cuda.memory.CUDAPluggableAllocator(_ST["path"], entry, "fhpr_free")
            _ST[key] = torch.cuda.MemPool(alloc.allocator())
    if use_pool is not None:
        return use_pool(_ST[key])
    import torch

    return torch.cuda.use_mem_pool(_ST[key])


def spill_on() -> bool:
    """``FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM`` (formhp-vramboss-s4-1109, default ON): the peer's normal prefill rounds allocate in the lent tails (with overflow)."""
    try:
        from .environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM", "1")).strip().lower() not in ("0", "false", "off", "no")


def _effect() -> None:
    """FEATURE-EFFECT peer-rows (condition 3): lends, returns, NACKs (return NACKs apart), the pool's peak / range / failed allocations. Never raises."""
    try:
        from . import feature_effect as fe

        fe.register(FE_NAME, "pool_peak_mib", 0.0, None, cost="none: applied at the peer's round boundary, the record holds rounds",
                    lower_is_better=False, physics_src="the lent field tails (pool range)")
        st = pool_stats()
        fe.observe(FE_NAME, st["peak_mib"])
        for k in ("range_mib", "live_mib", "fails", "spills", "spill_live_mib", "spill_peak_mib", "maxreq_mib"):   # maxreq_mib = fhpr_maxreq (D2: the tail plan's min range)
            fe.observe(FE_NAME, st[k], key=k)
        for k in ("lends", "returns", "nacks", "return_nacks", "stage_refused"):
            fe.observe(FE_NAME, float(_ST[k]), key=k)

    except Exception:  # noqa: BLE001 -- an instrument
        pass


# ---------------------------------------------------------------------------------------------------------------------------------------------
# host
# ---------------------------------------------------------------------------------------------------------------------------------------------
#: formhp-pf2b-layerbound-1121 (= formhp_pf2b_lbpool.LB_ROWS_MARK; this file is loaded by path on a V100 seat and imports nothing of the package at its top): word 1
#: of a ROWS cell of a LAYER-BOUND lend. The lent rows carry LIVE experts of the tier map on purpose -- a layer-bound episode changes no table, only the content of
#: rows, and puts every row's own expert back at its end -- so the LEND's guard "the place swap did not empty the tail" does not apply to such a record.
def _apply_xput(mine: Any, job: int, tier: Any, t0: float, data: Any = None) -> Result:
    """formhp-pf2b-xput-1123, PEER: the runs of this card's cells written into the other card's rows as the lanes' cross write (ONE moves job per destination
    seat, waited: the ack means the bytes are there). Never raises; anything short of that is a NACK -- the host then treats every row of the record as NOT written."""
    def nack(why: str, code: int) -> Result:
        _XPUT["nacks"] = int(_XPUT["nacks"]) + 1
        _XPUT["last"] = why
        logger.warning("%s tier=%s REFUSED (NACK) XPUT job=%d: %s", MARK, tier, int(job), why)
        return Result(nack=why, detail=(0, int(code), 0, 0), ms=(time.perf_counter() - t0) * 1e3, cells=len(mine))

    fn = _XPUT["fn"]
    if fn is None:
        return nack("no 3080 <-> 3080 executor on this card (formhp_swap_direct.peer_xput not registered)", NACK_XPUT_NO_PATH)
    try:
        runs = xput_decode(mine)
    except Exception as exc:  # noqa: BLE001
        return nack(f"malformed XPUT record: {type(exc).__name__}: {str(exc)[:120]}", NACK_XPUT_MALFORMED)
    try:
        moved, why = fn(runs, int(job), data)
    except Exception as exc:  # noqa: BLE001 -- the executor's failure is this record's refusal, never a dead peer loop
        moved, why = None, f"{type(exc).__name__}: {str(exc)[:160]}"
    if moved is None:
        return nack(f"the cross write was not done: {why}", NACK_XPUT_FAILED)
    ms = (time.perf_counter() - t0) * 1e3
    n = sum(int(r[2]) for r in runs)
    _XPUT["jobs"] = int(_XPUT["jobs"]) + 1
    _XPUT["experts"] = int(_XPUT["experts"]) + n
    _XPUT["bytes"] = int(_XPUT["bytes"]) + int(moved)
    _XPUT["ms"] = float(_XPUT["ms"]) + ms
    _XPUT["last"] = ""
    logger.info("%s tier=%s XPUT job=%d: %d expert(s) in %d run(s) written into another card's rows over BAR1: %.1f MiB in %.1f ms = %.2f GB/s (wall, incl. the "
                "job's build and wait)", MARK, tier, int(job), n, len(runs), int(moved) / 2**20, ms, int(moved) / max(1e-9, ms / 1e3) / 1e9)
    return Result(ms=ms, cells=len(mine))


def host_send_xput(control: Any, live_map: Any, tier: int, runs: Any) -> Tuple[Optional[str], int]:
    """HOST: one card's XPUT record (the card of ``tier`` writes ``runs`` of its rows into other cards' rows). -> (refusal reason or None, job); the outcome through
    :func:`host_result` with ``op=OP_XPUT`` (True = written, False = NACK: treat every row of the record as not written)."""
    from .layers.moe.formhp_control import KIND_ROWS, tier_map_digest

    cells = xput_cells(tier, runs)
    if len(cells) == 0:
        return "no runs", -1
    pf = getattr(control, "preflight_neutral", None)
    why = pf(len(cells)) if callable(pf) else control.preflight(len(cells))
    if why:
        return why, -1
    _SEQ[0] += 1
    job = (int(OP_XPUT) & 3) | (_SEQ[0] << 2)
    control.send(cells, tier_map_digest(live_map, prefer_host=True), kind=KIND_ROWS, job=job)
    return None, job


LB_ROWS_MARK = -2
#: formhp-pf2b-v100yield-1126 (246): a LEND whose cells carry this mark lets the lent tail's RESIDENTS yield for the episode -- a release card frees them itself and brings
#: them home at the RETURN from its own form copies (formhp_pf2b_v100yield); without the mark a tail with a resident is refused as before
YIELD_ROWS_MARK = -3
#: formhp-vram-yield-1130 (423): a yield LEND whose freed bytes are for ANOTHER user of the card (``formhp_vram_yield``): the residents yield exactly as with
#: ``YIELD_ROWS_MARK``, but the card loads NOTHING of its own into what they freed -- the stage layers a PF2b episode's LEND starts loading at once
#: (``after_lend_fn``, formhp-pf2b-v100lend-preload-1128) would take the bytes back. Z1E50 30.11.: 1360 residents left v100a (NVML free 2923 ->
#: 6619 MiB) "FORMHP-PF2B-V100FIXED card=v100a episode=-1: layer 37 / 38 / 39 stands WHOLE on this card ... 3.96 GiB", NVML free 2539 MiB
YIELD_AWAY_MARK = -4
#: HOST: card -> why its residents are not home after a refused yield LEND (the card could not roll its release back): no forward of today's path runs past this
HOST_YIELD_LOST: Dict[int, str] = {}


def rows_cells(tier: int, rows_by_layer: Mapping[int, int], dense_rows_by_layer: Optional[Mapping[int, int]] = None, *, layerbound: bool = False,
               yield_: bool = False, away: bool = False) -> np.ndarray:
    d = dict(dense_rows_by_layer or {})
    mark = (YIELD_AWAY_MARK if away else YIELD_ROWS_MARK) if yield_ else LB_ROWS_MARK if layerbound else -1
    return np.asarray([[int(l), mark, int(tier), int(r), int(d.get(int(l), 0))] for l, r in sorted(rows_by_layer.items())],
                      dtype=np.int32).reshape(-1, 5)


#: HOST: the cascade driver the peer room's jobs run on (``formhp_construct`` registers it; None = no mechanism, the Hauptverteiler decides no peer room)
_HOST: Dict[str, Any] = {"driver": None}


def register_host_driver(driver: Any) -> None:
    """formhp-vramboss-s4d-1109 D1 (host, construction): the cascade driver whose mirror answers ``peer_room_info`` and whose jobs execute a peer room."""
    _HOST["driver"] = driver


def peer_room_info() -> Optional[Dict[int, Dict[str, Any]]]:
    """formhp-vramboss-s4d-1109 D1 (host): what the Hauptverteiler needs to weigh a room on a 3080 -- ``{card: {"lend_ok", "ceiling_mib", "targets", "move_mib"}}``
    from the cascade's mirror (``CascadeSwapDriver.peer_room_boss_info``). None = no mechanism (no driver, the switch off): no peer room is decided (S4a only)."""
    drv = _HOST["driver"]
    if drv is None or not enabled() or not hasattr(drv, "peer_room_boss_info"):
        return None
    try:
        return drv.peer_room_boss_info()
    except Exception as exc:  # noqa: BLE001 -- no verdict: no peer room
        logger.warning("%s peer_room_info failed: %s: %s", MARK, type(exc).__name__, exc)
        return None


def _partner_room_info() -> Optional[Dict[int, Dict[str, Any]]]:
    """pf2b5k-1110: the same mirror reading for EVERY swapping partner tier (the V100 too: the household's room ceiling of a V100 stage card, one function for all partner
    cards). ``peer_room_info`` stays the Hauptverteiler's peer-room decision (the 3080 tiers). None = no mechanism / a driver that cannot say."""
    drv = _HOST["driver"]
    if drv is None or not enabled() or not hasattr(drv, "peer_room_boss_info"):
        return None
    try:
        return drv.peer_room_boss_info(partners=True)
    except TypeError:   # a driver / double without the argument: it knows the 3080 tiers only
        return None
    except Exception as exc:  # noqa: BLE001 -- no reading
        logger.warning("%s partner_room_info failed: %s: %s", MARK, type(exc).__name__, exc)
        return None


def lendable_mib(card: int) -> Optional[float]:
    """The tail MiB the mirror could lend on 3080 ``card`` at most. 0.0 = a reading that says none (the mirror answered, the card has no lendable tail / no row);
    **None = NO reading** (no driver registered / the switch off / the mirror raised -- ``peer_room_info`` None). pf2bfix2-1110 (N2): a failed reading must not
    become "0" -- the household would read it as "nothing to lend" and drop a ceiling the last good reading set."""
    info = peer_room_info()
    if info is None:
        key = (int(card), "none")
        if key not in _LENDABLE_SAID:
            _LENDABLE_SAID.add(key)
            logger.info("%s HOST card=%d lendable_mib=NONE (no reading: no cascade driver registered, the switch is off, or the mirror raised) -- "
                        "a ceiling set before stands", MARK, int(card))
        return None
    row = info.get(int(card))
    if row is None:   # a partner card beyond the 3080 tiers (the V100): the all-partners reading
        pinfo = _partner_room_info()
        row = (pinfo or {}).get(int(card))
    row = row or {}
    mib = float(row.get("ceiling_mib", 0.0))
    # formhp-bornmove-1110: every effect names itself -- the host's first reading per card and (ceiling > 0, lend_ok) this boot (lend_ok = the switch, a refused LEND, a LEND in flight)
    key = (int(card), mib > 0, bool(row.get("lend_ok", False)))
    if key not in _LENDABLE_SAID:
        _LENDABLE_SAID.add(key)
        logger.info("%s HOST card=%d lendable_mib=%.0f lend_ok=%s%s", MARK, int(card), mib, bool(row.get("lend_ok", False)),
                    "" if row else " (no row: no peer context / not a lendable peer tier)")
    return mib


def host_send(control: Any, live_map: Any, tier: int, rows_by_layer: Mapping[int, int], op: int, *, driver: Any = None,
              dense_rows_by_layer: Optional[Mapping[int, int]] = None, layerbound: bool = False, yield_: bool = False,
              away: bool = False) -> Tuple[Optional[str], int]:
    """HOST (PF2b's step machine, scheduler thread, after the place swap committed): send the ROWS record. -> (refusal reason or None, job).
    Before a LEND the cascade bound of the tier is set -- from here on no expert is placed into those rows. ``away`` (with ``yield_``; (423)): the
    freed bytes are for another user of the card (``YIELD_AWAY_MARK``)."""
    from .layers.moe.formhp_control import KIND_ROWS, tier_map_digest

    cells = rows_cells(tier, rows_by_layer, dense_rows_by_layer, layerbound=layerbound, yield_=yield_, away=away)
    # formhp-tiermap-1109 F2: a ROWS record changes no map -- the posted-COMMIT hold does not apply to it (a control without ``preflight_neutral``: the plain preflight)
    pf = getattr(control, "preflight_neutral", None)
    why = pf(len(cells)) if callable(pf) else control.preflight(len(cells))
    if why:
        return why, -1
    if op in (OP_LEND, OP_LEND_ROOM) and driver is not None and hasattr(driver, "set_peer_row_bound"):
        driver.set_peer_row_bound(int(tier), dict(rows_by_layer))
    _SEQ[0] += 1
    job = (int(op) & 3) | (_SEQ[0] << 2)
    # P3 (review s4d): the host copy of the map, no device read on the scheduler thread (the cascade digests ``prefer_host`` at its own commit, formhp-hostrunde2-1027)
    control.send(cells, tier_map_digest(live_map, prefer_host=True), kind=KIND_ROWS, job=job)
    return None, job


def host_send_many(control: Any, live_map: Any, items: Sequence[Tuple[int, Mapping[int, int]]], op: int) -> Tuple[Optional[str], int]:
    """formhp-pf2b-v100return-many-1126 (252) HOST: ONE ROWS RETURN record for the tails of SEVERAL cards -- every card takes the cells of its own tier
    (``ReleaseLend.plan``: ``mine = arr[arr[:, 2] == self.tier]``; a card without cells acks at once), so the cards work at the same time.

    Z1D49 (ba4ea04dd3), episode 3: the channel carries one record at a time and a V100 acks its RETURN when its residents are home -- "ACK-LAT record
    1476 3: ... seat2=2873.2" (tier 4), then tier 5's RETURN, "YIELD HOME: 922 resident(s) ... in 2881.5 ms": 5.8 s one behind the other, the request waited.
    Only a RETURN (a LEND sets a bound per tier and has its own refusal classes: one record a tier, as before). -> (refusal reason or None, job)."""
    from .layers.moe.formhp_control import KIND_ROWS, tier_map_digest

    if int(op) != OP_RETURN:
        return "one record for several tiers is a RETURN's form only", -1
    parts = [rows_cells(int(t), rows) for t, rows in items if rows]
    if not parts:
        return "no rows", -1
    cells = np.concatenate(parts, axis=0)
    pf = getattr(control, "preflight_neutral", None)
    why = pf(len(cells)) if callable(pf) else control.preflight(len(cells))
    if why:
        return why, -1
    _SEQ[0] += 1
    job = (int(op) & 3) | (_SEQ[0] << 2)
    control.send(cells, tier_map_digest(live_map, prefer_host=True), kind=KIND_ROWS, job=job)
    return None, job


def host_result_many(control: Any, job: int, tiers: Sequence[int], op: int, *, driver: Any = None,
                     cards: Optional[Mapping[int, int]] = None) -> Optional[Dict[int, bool]]:
    """(252) HOST: the outcome of :func:`host_send_many`'s record per tier. None = not acked by every seat yet (never waits); else ``{tier: applied}`` -- a NACK
    counts for the tier of the card that sent it (the NACK's ``peer`` = the card's rank); a NACK that names no card counts for every tier of the record. An
    applied RETURN lifts the tier's bound; a refused one keeps it (asked again). The cards' arena acks are read from their own rings, as :func:`host_result` does."""
    if not control.verify(block=False):
        return None
    nacks = control.take_nacks(int(job)) if hasattr(control, "take_nacks") else []
    cards = {int(t): int((cards or {}).get(int(t), int(t))) for t in tiers}
    bad = {int(n.get("peer", -1)) for n in nacks}
    unnamed = any(int(n.get("peer", -1)) < 0 for n in nacks)
    out = {int(t): not (unnamed or cards[int(t)] in bad) for t in tiers}
    try:
        from flliper.srt import formhp_vram_arena_acct as _aa
        from flliper.srt import formhp_vram_haus as _vh

        for c in sorted(set(cards.values())):
            _aa.drain_arena_acks(_vh.BOSS, int(c))
    except Exception:  # noqa: BLE001 -- an instrument of the account; the record's outcome is the NACK list
        pass
    if driver is not None and hasattr(driver, "set_peer_row_bound") and int(op) == OP_RETURN:
        for t, ok in out.items():
            if ok:
                driver.set_peer_row_bound(int(t), None)
    return out


def nack_name(code: int) -> str:
    """A NACK's ``code`` word as text: a named §5.4 code, an expert id (< 0xF000: a live expert in the lent tail), an unknown code, or unreadable (-1)."""
    k = int(code)
    if k < 0:
        return "unreadable"
    if k in NACK_NAMES:
        return f"{NACK_NAMES[k]} (0x{k:X})"
    return f"expert {k}" if k < 0xF000 else f"code 0x{k:X}"


def _host_effect() -> None:
    """FEATURE-EFFECT peer-rows, host side: the ROWS LEND refusals by class (a permanent one bans the card for the boot, any other ends one episode). Never raises."""
    try:
        from . import feature_effect as fe

        fe.register(FE_NAME, "pool_peak_mib", 0.0, None, cost="none: applied at the peer's round boundary, the record holds rounds",
                    lower_is_better=False, physics_src="the lent field tails (pool range)")
        fe.observe(FE_NAME, float(HOST_NACKS["boot"]), key="host_nacks_boot")
        fe.observe(FE_NAME, float(HOST_NACKS["episode"]), key="host_nacks_episode")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def host_result(control: Any, job: int, tier: int, op: int, *, driver: Any = None, card: Optional[int] = None) -> Optional[bool]:
    """HOST: the ROWS record's outcome. None = not acked yet (never waits); True = applied; False = refused (NACK). A refused LEND lifts the bound and marks
    the card not lendable for the household; an applied RETURN lifts the bound; a refused RETURN keeps it (the stage still holds tensors: ask again)."""
    if not control.verify(block=False):
        return None
    nacks = control.take_nacks(int(job)) if hasattr(control, "take_nacks") else []
    ok = not nacks
    try:   # formhp-roomoom-1110 (Image C, arena3): the arena's acks book the post ``arena_committed`` at the Hauptverteiler
        from flliper.srt import formhp_vram_arena_acct as _aa
        from flliper.srt import formhp_vram_haus as _vh

        _c = int(card) if card is not None else int(tier)
        if _aa.drain_arena_acks(_vh.BOSS, _c):     # the shm ring of this card's arena (formhp_arena_ackring): the acks of every event, read at this control step
            pass                                   # a ring is a full transport of its own -- the control's own acks below only ADD what the ring did not carry
        st_fn = getattr(control, "take_arena_acks", None)      # the STREAM: every event of the card in seq order (C's card side, not built on any control yet)
        one_fn = getattr(control, "take_arena_ack", None)      # the SNAPSHOT: one ack per ROWS record (the transport of today)
        if callable(st_fn):
            _aa.book_ack_stream(_vh.BOSS, _c, st_fn(int(job)) or ())
        elif callable(one_fn):
            ack = one_fn(int(job))
            if ack:
                _aa.book_ack_dict(_vh.BOSS, _c, ack, stream=False)
        elif int(_c) not in _aa._RINGS and not _aa._WARNED.get("no_transport"):   # a card with its own ring needs no control transport
            _aa._WARNED["no_transport"] = True
            logger.info("%s HOST arena acks: this control offers neither take_arena_acks (stream) nor take_arena_ack (one per record) -- the post arena_committed is NOT booked from the "
                        "peer (named once; formhp-roomoom-1110, review 7dfdf95a9f)", MARK)
    except Exception:  # noqa: BLE001 -- an instrument of the account; the record's outcome is the NACK list
        pass
    if driver is not None and hasattr(driver, "set_peer_row_bound") and ((op in (OP_LEND, OP_LEND_ROOM) and not ok) or (op == OP_RETURN and ok)):
        driver.set_peer_row_bound(int(tier), None)
    if ok and op in (OP_LEND, OP_LEND_ROOM):
        HOST_NACK_STREAK.pop(int(card) if card is not None else int(tier), None)
    if not ok and op in (OP_LEND, OP_LEND_ROOM):
        c = int(card) if card is not None else int(tier)
        codes = [int(n.get("expert", -1)) & 0xFFFF if int(n.get("expert", -1)) >= 0 else -1 for n in nacks]
        perm = [k for k in codes if k in PERMANENT_NACK_CODES]
        if NACK_YIELD_HOME in codes:      # (246) the card released residents of the tail and could not roll that back: nothing may compute with this card until they are home
            HOST_YIELD_LOST[c] = f"ROWS LEND job {int(job)} refused with YIELD_HOME: residents of the tail left and did not all come home ({nacks[:1]})"
            logger.error("%s HOST card=%d tier=%d: %s -- no forward of today's path runs past this (formhp_pf2b_v100yield)", MARK, c, int(tier), HOST_YIELD_LOST[c])
        for k in codes:
            HOST_NACK_CODES[k] = int(HOST_NACK_CODES.get(k, 0)) + 1
        what = ", ".join(nack_name(k) for k in codes[:3]) or "no detail"
        if perm:
            HOST_NACKS["boot"] += 1
            HOST_NOT_LENDABLE[c] = f"ROWS LEND job {job} refused by the peer: {nacks[:1]} [{what}]"
            logger.warning("%s HOST card=%d tier=%d: %s -- PERMANENT refusal (%s): the household lends no row of this card any more this boot", MARK, c, int(tier),
                           HOST_NOT_LENDABLE[c], what)
        else:
            HOST_NACKS["episode"] += 1
            code0 = codes[0] if codes else -1
            prev = HOST_NACK_STREAK.get(c)
            n_row = prev[1] + 1 if (prev is not None and prev[0] == code0) else 1
            HOST_NACK_STREAK[c] = (code0, n_row)
            if n_row >= 2:
                logger.warning("%s HOST card=%d: ROWS LEND refused with %s for the %d. time in a row (an episode refusal each time: no ban, the episodes run today's path "
                               "-- a cause that repeats wants a fix, not a wait)", MARK, c, nack_name(code0), n_row)
            logger.warning("%s HOST card=%d tier=%d: ROWS LEND job %d refused by the peer for THIS episode only (%s; detail %s): the card stays lendable, the "
                           "household's cap is re-measured at the next planning event (episode refusals %d, boot bans %d this boot)", MARK, c, int(tier), int(job), what,
                           nacks[:1], HOST_NACKS["episode"], HOST_NACKS["boot"])
        _host_effect()
    return ok
