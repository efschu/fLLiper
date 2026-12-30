# SPDX-License-Identifier: Apache-2.0
"""formhp-vramledger-1029 FORMHP-VRAMLEDGER: one exact VRAM booking per card, so no 1-GB corridor is needed.


WHAT THE CORRIDOR REALLY HELD (boot 190b, 4cf36229e, D.log boot_..._1029_114814, measured from its own lines):
  host 5090: planned CUDA-free at decode 1666 MiB (user reserve 640 + corridor 1024 + 2 MiB expert-layer rounding);
    measured PDFLIP-VRAM-PEAK phase=round card_free p5 963 / median 991 MiB (235 rounds; 3 dipped to 537-601) -> ~703 MiB
    of the corridor were in use by items no plan post names: the KV-AHEAD copy-down stream pool 355 MiB (CHUNK-FIT "kv-ahead
    355", 74 of 75 lines), the swap staging's booked room 256 MiB (``swap_stage_book_mib``) and the decode's sampling verify
    136 MiB (FORMHP-KEEP-VERIFY) = 747 MiB (the three overlap the allocator-cache post by ~44 MiB).
  peer1 3080: planned free 1024 MiB (the corridor; 6561 expert-layers fill the expert space), FORMHP-PEER-VRAM min free 37 MiB
    (reserved 2080 against allocated 230: the peer allocator's prefill transient) -> 987 MiB unbooked, 363 MiB BELOW near-OOM.
  peer2 3080: planned 1282 (OOM step 256 + corridor 1024 + 2), min free 401 -> 881 MiB unbooked; boot 190 (step 0) died
    there: "FORMHP-DETACH PEER rank 2 ERROR: OutOfMemoryError: Tried to allocate 100.00 MiB ... 93.44 MiB is free".
After peeroom (formb192, 46616eeab, the line f44478e42): host decode-round p5 free 1239-1309 vs planned 1664; both peers min
free 510 MiB, 254 of it the cold ring's lend above the stand-in lender's 1104 line (which ignored peer2's 256 reserve);
the Waechter's free-vram-5090 2.1-5.2 GiB = peak-booked posts not in use between peaks (decode cache emptied by the
hand-back, verify, staging) and the chunk room's lent rows held between chunks -- the BRACH line names each part.
So the corridor never was free room: on the host it carried 747 MiB of named runtime items, on the peers it was ~1 GiB too
SMALL. Booking those items exactly is what lets the corridor post fall to 0.

THE MODEL (per card, all MiB):
  floor      = user reserve + near-OOM 400 + OOM step               -- the only thing the plan keeps free at the peak
               (ADDITIVE, review Q1 MUSS 4: when another process takes the reserve -- its purpose -- near-OOM
               400 still stays free; the OOM steps of the old FORMB_D_RESERVE live in the store as
               ``oom_step_mib``, seeded, SEED_OOM_STEP_MIB)
  posts      = the plan's named posts (unchanged) + on the host the three side items above as named posts
  remainder  = what the posts still miss, MEASURED by this ledger on the previous boots of the same form (signed: an
               over-booked post gives back), seeded from boot 190b on the first ledger boot
  budget     = NVML total - floor; expert slots = what the posts + remainder leave of it.
The user reserve is never touched (the floor never goes below it); near-OOM 400 stays the one hard physical line; the
1-GB line is gone as a plan post (``corridor_gib`` 0).

REVIEW Q1 -- what changed against 9993d6df9:
  MUSS 1  the runtime line holds the peak-booked posts that sit free between peaks (host: "allocator cache", peer: "runtime:
          prefill sub-chunk transient"), full; an opportunistic lend gets only what entries + lends <= NVML total - floor leave
          (``CardLedger.lendable_mib``): the ledger never over-books, the line is never lent away.
  MUSS 2  the capture self-test learns against the SAME basis as the watch (all entries incl. the remainder): no ratchet.
  MUSS 3  at most ONE OOM step per card and boot; an OOM a back-off catches (``oom_caught``) is rescinded once the boot
          survived OOM_CAUGHT_GRACE_S after it (a boot that dies in the grace keeps the step).
  MUSS 4  floor additive (above); the OOM-step protocol seeded into the store.
  MUSS 5  every store write (record, lowered step, seed, rescind) on one background thread, never in the forward / serve path.
  SOLL 1  remainder and OOM step lower only after a boot that served >= STEP_DOWN_SERVE_S with >= STEP_DOWN_BUSY_S under load;
          lowering takes the max of the last KEEP_BOOTS clean boots.
  SOLL 2  other processes' bytes (NVML, refreshed off-path) come out of the learned use and the margin.
  SOLL 3  store path + origin in the ARMED line (loud on the tempdir fallback); form keys older than KEY_MAX_AGE_S dropped;
          arm (A/B) + revision in every boot record, the remainder learns from the same arm only.
  SOLL 5  the watch's evaluation + lines run on the background thread; the forward path keeps the throttle and ONE reading
          (mem_get_info + the raw stats call): the peak counter is re-based right after (vram_peak_window), a reading taken
          later on another thread would miss the forward's peak, and folding every re-base (formhp_peak_watch) would cost two
          memory_stats calls per re-base in the forward path -- more than the reading itself.
  SOLL 6  the BRACH line is INFO.

RUNTIME (the "allocator reports every deviation" half):
  * every rank holds a :class:`CardLedger` of its card: the plan's entries, each with the boot phase it becomes real in;
  * SELFTEST at every boot phase (load, load-draft, pools, pools-draft, capture, first serve sample): NVML-used (NVML total -
    CUDA free) against the entries booked by that phase; |delta| > FLLIPER_FORMHP_VRAMLEDGER_TOL_MIB (64) is a named
    ``DEVIATION`` line that splits the delta into torch-allocated / allocator-cache / outside-torch growth since the last phase;
  * WATCH on every forward end (host) / peer window (peers), throttled (FLLIPER_FORMHP_VRAMLEDGER_WATCH_MS, 250 ms): the
    peak-aware use (free now less the allocator's reserved peak above the reserved now when that peak moved since the last
    sample; the process-wide counter is never re-based here) against the booked entries + the scoped transients open now; over the tolerance = ``UNBOOKED`` line naming the phase, the open scopes
    and the split; below near-OOM = ``NEAR-OOM`` line;
  * ``scope(name, mib)``: a transient booked BEFORE it allocates and released after (``with ledger.scope(...)``);
  * the CUDA allocator's OOM observer: ``OOM`` line with the ledger state, and the OOM step of THIS card is raised in the store
    (only the crashing card, steps of 128-256 MiB, logged); a later clean boot whose free never
    dipped into the step lowers it again by 128 MiB (the cause is gone).
The store keeps per form key and card the last 3 boots' worst deviation per phase and the OOM step history
(``FLLIPER_FORMHP_VRAMLEDGER_FILE``, default ``$FLLIPER_PDFLIP_EVIDENCE_DIR/formhp-vram-ledger.json``, flock'ed, atomic).

Notaus: FLLIPER_FORMHP_VRAMLEDGER=0 -> the old plan (reserve + corridor 1.00 GiB per card, no ledger lines, the old lines).

Fremdprojekte: vLLM ``Worker.determine_available_memory``/``profile_run`` (Apache-2.0): measure the peak of one forward and
book it -- the measured-remainder idea, but Form B cannot run a forward before the plan (the plan places the experts), so the
measurement is carried across boots like FORMHP-BOOT-MEASURE. sglang ``mem_fraction_static`` (Apache-2.0): a fraction, i.e.
a corridor -- not taken. PyTorch ``torch.cuda.memory._record_memory_history``/``memory_snapshot`` (BSD): per-allocation
stacks, far too heavy per round; only the OOM observer (``_cuda_attach_out_of_memory_observer``) and the raw stats are
taken. Basalt (MIT, Basalt b9f9b125): "auto" = free after load - 700 MiB reserve - draft - later items, one
fixed reserve -- our floor is the user reserve (640 on the 5090) instead, the rest booked by name.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import json
import logging
import math
import os
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-VRAMLEDGER"
MIB = 1 << 20
#: The one hard physical line
NEAR_OOM_MIB = 400
#: formhp-pfpartial-1031: the chunk room's lent-rows scope (formhp_chunk_fit._ledger_room); every other LENT scope is a use it covers
ROOM_SCOPE_PREFIX = "chunk room lent"
#: the lent expert rows (formhp_lend_rows.LEDGER_NAME) -- the one LENT use whose bytes lie OUTSIDE torch (pages of the driver's): never in torch's cached blocks
LEND_ROWS_SCOPE = "lend rows (FORMHP-LEND-ROWS)"
#: the landing buffers of the partners' answers (layers/moe/formhp_exchange.DEVCOLLECT_LAND_BOOK_NAME, one post a card)
LAND_SCOPE = "devcollect-land"
#: the chunk fit's priced-need hold of a prefill pass (formhp_chunk_fit.CHUNK_HOLD_NAME, formhp_pfpool.LEDGER_CHUNK start with it)
PREFILL_CHUNK_SCOPE_PREFIX = "prefill chunk"
#: formhp-capscope-1104: the scopes that ARE a prefill pass's state in ``used`` (its transient / its unmapped rows) -- a capture sample taken while
#: one is open is no post-capture reading. ONE place: a new prefill scope must start with one of these (test_formhp_capscope_1104 pins the names)
PREFILL_SCOPE_PREFIXES = (PREFILL_CHUNK_SCOPE_PREFIX, ROOM_SCOPE_PREFIX)
#: the learned remainder is booked in steps of this (never a fraction of a step under-booked)
ROUND_MIB = 64
#: formhp-paketr-1103 (package R 1c): the host card's measured general allocator cache beyond the "allocator cache" post -- an OPPORTUNISTIC scope
#: (booked at runtime; the remainder learning leaves it out of its opportunistic deduction, so it learns exactly what it learned before); CHUNK-FIT's physical room leaves it out (the chunk prices that cache itself)
CACHE_REST_NAME = "allocator cache rest (measured)"
#: the cache rest is re-measured at most this often (the kept pools' free bytes are a MemPool snapshot; the evaluation runs every watch_s)
CACHE_REST_PERIOD_S = 1.0
#: nemochonk-1221 (k40):
#: posts the host card MEASURES at its boot phases and books at once (entry phase 'load', re-booked at every boot phase with the
#: reading of that phase); the store keeps the last reading and the NEXT plan books it (``plan_ledger``, host side items). Boot 53b724747d
#: 21.12.: the weights tag pool held 157 MiB of inactive blocks after the load and 287 after the draft load ("inactive_gib is what
#: empty_cache cannot reach here") -- CACHE-REST leaves every private pool's free bytes out of the general cache as "booked by their capture
#: posts", but no post booked these; outside torch grew +16 at the load (the MXFP8 boot selftest's modules) and +18 beyond the state cache's
#: VMM runs at the pools (+6 of its mapping beyond the runs) -- in no post either.
TAGPOOL_ITEM = "tag pools: inactive blocks (PDFLIP-TAG-POOL occupancy, measured)"
OUTSIDE_ITEM = "outside torch beyond its posts since init (kernel modules, driver objects, VMM overhead; measured)"
#: ds41-1230: .. and a third. A plan books tensors by the sizes a checkpoint's headers give them. torch gives one of 10 MiB and more whole granules of 2 MiB, and any the whole of a free block when 1 MiB or less of it would be left:
#: 127.5 MiB of 8 535 with DeepSeek-V4.1's two thousand weights each in a block of its own, 80 of 9 268 with the packed ones of the NemoChonk 422B, about 18 of 4 638 with the 95B's. Which tensors those are the headers do not
#: say (a model fuses some and splits others), so torch is asked: size less what was asked for, block by block (:func:`block_ends_mib`)
BLOCK_ENDS_ITEM = "torch: what its blocks take beyond the tensors in them (whole granules, ends too small to split; measured)"
#: MiB of them the plan has in its posts already, by the headers (formhp_construct.own_block_bytes), and where the experts' arenas begin. An arena in torch
#: (Qwen3.8-Flash-Next) has more: the granule its last mapped row is in, and the last one of the field, which formhp_kv_elastic never unmaps, some 3 MiB a field: a post of its own (:data:`ARENA_ENDS_ITEM`), reckoned by the plan. It follows the number of
#: rows, which the plan makes: measured, it would move the next plan, and that one the next
BLOCK_ENDS: Dict[str, Any] = {"booked_mib": 0.0, "arenas": set()}
#: ds41-1230: .. and what the main card has in use in front of the load beyond the two posts for that, figures of one start long ago (1 250 MiB together; Qwen3.8-Flash-Next has 1 286 or 1 288 there, DeepSeek-V4.1 and the 95B 60
#: less, which stays theirs). Read only while no other process is on the card
PRELOAD_ITEM = "in use in front of the load, beyond its posts (measured)"
#: the store keys of the readings (per form key and card, as the remainder)
MEASURED_STORE_KEYS = {PRELOAD_ITEM: "preload_beyond_mib", TAGPOOL_ITEM: "tagpool_inactive_mib", OUTSIDE_ITEM: "outside_beyond_mib", BLOCK_ENDS_ITEM: "block_ends_mib"}
#: the boot phases the host card reads them at (the reading of the latest one stands)
MEASURED_BOOT_PHASES = ("load", "load-draft", "pools", "pools-draft")
MEASURED_POSTS_ENV = "FLLIPER_FORMHP_VRAMLEDGER_MEASURED_POSTS"
#: nemochonk-1221 (k41):
#: what a model's boot selftest leaves ALLOCATED on the host card for the whole run (Mistral Large 5: the MXFP8 GEMM workspaces --
#: flashinfer's mm_mxfp8 workspace + the boot stream's cuBLAS / cuBLASLt workspaces), MEASURED by the selftest (torch allocated after less
#: before) and kept in the store under this key of the host card: {"bytes", "mib", "parts" (the switches it ran under), "libs" (the versions of
#: the libraries the plan reads figures from), "t"}. The next plan of the form books the reading instead of the libraries' figures
#: (formhp_construct.ml5_host_runtime_items) -- the device and the dry plan on the build box book the same bytes from the same store copy,
#: whatever flashinfer the planning process imports (K3⁵ 21.12.: the build box's flashinfer 0.6.14 read a 32 MiB workspace, the
#: device's 0.7.0 40 MiB -> the dry plan put 2 expert-layers more on the 5090 than the device).
SELFTEST_WS_STORE_KEY = "selftest_workspace"
#: the reading of THIS process's selftest, stored with the host card's next record (``CardLedger._record_task``); {} = none measured
_SELFTEST_WS: Dict[str, Any] = {}
#: OOM strategy: small steps, only on the crashing card
STEP_UP_MIN_MIB = 128
STEP_UP_MAX_MIB = 256
STEP_DOWN_MIB = 128
#: formhp-overbook-1107:
#: an OOM step the store holds that was raised ("up" event) by an image that did NOT yet carry a fix for the class of that OOM goes back to the value
#: before the first raise of that run at the first arming of an image that carries the fix -- once (the reset is an event of its own). New "up" events
#: carry the id of the newest fix of the running code: an OOM of the fixed image is a new finding and its step stays.
#:
#: formhp-oomreset-1109 (applied 09.11.): ONE registry, OLDEST FIRST, one row per OOM-cause fix: (fix id, signature of the "up"
#: event that fix cures). The stamp of new events (OOM_FIX_ID) is the LAST row and OOM_FIX_PRIOR_IDS the rows before it, both DERIVED -- a fix
#: adds one row and nothing else (09.11.: the devcollect fix df972e654 landed without a new id, so the raises stamped "overbook-1107"
#: stayed "fixed by this image" without any rule able to say so). An event is raised-by-a-fixable-image when its stamp is older than a row
#: whose signature it matches (no stamp = older than every row; an unknown stamp = never, a stamp from an image newer than this code is not ours to judge).
#: A fix that cures an OOM class MUST append its row (the id is also the bar: new code = new stamp = new finding if it OOMs again).


def _scopes_sum(e: Mapping[str, Any], prefix: str) -> float:
    return sum(float(v) for k, v in (e.get("scopes") or {}).items() if str(k).startswith(prefix))


def _sig_overbook(e: Mapping[str, Any]) -> bool:
    """overbook-1107 (review A2: the signature of THIS fault, not "a prefill hold was open"): the room lent AND the chunk hold above it (the hold the
    room no longer pays) -- 230v7d {room 196, hold 1803} {room 288, hold 2322}."""
    room, hold = _scopes_sum(e, ROOM_SCOPE_PREFIX), _scopes_sum(e, PREFILL_CHUNK_SCOPE_PREFIX)
    return room > 0 and hold > room


#: a small allocation (the 10 MiB landing buffers of the device collect) that fails inside a prefill pass: the pools were full of parked blocks,
#: the pass did not ask for more than the card had
DEVCOLLECT_SMALL_NEED_MIB = 64.0


def _sig_devcollect(e: Mapping[str, Any]) -> bool:
    """devcollect-1109 (fixes df972e654 record_stream -> PendFree in ``_collect_chunk_device``, ed515ca69, 7c97db644): an OOM INSIDE a prefill pass (a
    prefill-chunk hold among the scopes, NO room lent) that failed a SMALL allocation. 09.11. card 0, boot 122929 "tried 10 MiB with 11 MiB
    free ... {prefill chunk 1180}" (128 -> 256) and boot 124722 "tried 10 MiB with 1 MiB free ... {kept pass pool 868, prefill chunk 862}"
    (256 -> 384), both stamped overbook-1107 (rev 058c832b1 does not contain df972e654). Only raises WITH a stamp: the device collect with record_stream
    arrived 08.11., after the stamp existed (07.11.); an unstamped raise predates it and is not this fault (review A2 of 07.11. stays: a mere prefill OOM
    without the overbook signature is not reset). No room lent (review A1 09.11.): both 09.11. raises had no "chunk room lent" scope; the overbook class
    (07.11. need 44/36, room 288/52) and 08.11. (need 48, room 2048, hold 1731, stamp overbook-1107) had one and are NOT cured by this fix -- an
    OOM like that under a stamped image stays a new finding."""
    if not str(e.get("fix", "")):
        return False
    try:
        need = float(e.get("need_mib", 1e9))
    except (TypeError, ValueError):
        return False
    return (_scopes_sum(e, ROOM_SCOPE_PREFIX) <= 0 and _scopes_sum(e, PREFILL_CHUNK_SCOPE_PREFIX) > 0
            and need <= DEVCOLLECT_SMALL_NEED_MIB)


#: chainpark-1110: the allocation that failed was one of a whole fresh request taken UNPRICED in a parked pass (in_proj_qkvz: 8192 rows x 16384 x 2 B = 256 MiB)
CHAINPARK_NEED_MIB_MIN = DEVCOLLECT_SMALL_NEED_MIB   # above the devcollect class's landing buffers (exclusive)
CHAINPARK_NEED_MIB_MAX = 256.0


def _sig_chainpark(e: Mapping[str, Any]) -> bool:
    """chainpark-1110 (fix 629c8db4c: a parked pass admits no fresh request and never reports an unchecked width): the 10.11. OOM
    of card 0, boot auto-1110_005848 (rev 5d7fa924a, 8 seats, 32607-20480-20480-15000-15000): an OOM INSIDE a prefill pass with the room lent / held ("chunk room lent
    (held)" 318 MiB among the scopes) that failed a SMALL allocation ("tried 256 MiB with 81 MiB free", 0 -> 256). Stamped ``devcollect-1109`` -- only that stamp: the
    chain-hold park (formhp-raumopfer-1109 R4) exists in the images stamped with it; an older stamp (the overbook / 08.11. room-lend OOMs, need 36-48 MiB) is not
    cured by this fix. A request-sized allocation (need above the landing buffers, at most 256 MiB) and a lent room: a foreign OOM (no room, a big need, another stamp)
    stays a new finding and keeps its step."""
    if str(e.get("fix", "")) != "devcollect-1109":
        return False
    try:
        need = float(e.get("need_mib", 1e9))
    except (TypeError, ValueError):
        return False
    return _scopes_sum(e, ROOM_SCOPE_PREFIX) > 0 and CHAINPARK_NEED_MIB_MIN < need <= CHAINPARK_NEED_MIB_MAX


#: formhp-oomstep-1112: the smallest lent room (the "chunk room lent" scopes, MiB) of an OOM that the ctxpost-1112 fix cures -- the ROOM_ALIAS lend of hf7a..hf7d3 held 8-11 GB; the pre-hf7a room lends were 0.3-2 GB
CTXPOST_MIN_LEND_MIB = 8192.0


def _sig_ctxpost(e: Mapping[str, Any]) -> bool:
    """ctxpost-1112 (fixes formhp-ctxpost-1112 (A3) + formhp-roomcapdec-1112 (A2): formhp_pfpool CTX-OUTSIDE SHORT -- the QSA logits context buffer falls back into the kept pass pool when no driver-free bytes are left outside the route, its
    class block is priced as the outside floor -- and the decode-capped room: ChunkFit.room asks the Hauptverteiler only for the width the Basalt decode cap pays): the 12.11. OOM of
    card 0, boot auto-1112_154439 (hf7d3, form 5a2297cc2a): "tried 186 MiB with 47 MiB free ... open scopes={chunk room lent (held) 11460, prefill chunk (FORMHP-CHUNK-FIT need) 8113} |
    OOM-RESERVE card=0 256 -> 512" -- a request-sized allocation (above the devcollect landing buffers, at most 256 MiB) inside a pass while an alias lend held 11 GB that gives the driver
    nothing back; the boot then died on the 126 MiB context buffer (the same cause). Signature: a lent room of at least CTXPOST_MIN_LEND_MIB among the scopes AND a need in (DEVCOLLECT_SMALL_NEED_MIB, 256], stamped
    ``chainpark-1110`` (the image before this row; an older or unstamped raise predates the alias lend). A ``ctxpost-1112`` stamp is a new finding. THE ROW MUST NOT BE PICKED INTO A LINE WITHOUT THE FIXES it names (df839e1412 / formhp-ctxpost-1112 and formhp-roomcapdec-1112); no lent room (a pass without a lend), a big
    need (a pass that asked for more than the card had) or a landing-buffer-size need are other classes and keep their step.

    formhp-pfroom2-1113 (PR2B3, the prefill room is not capped by the decode): the roomcapdec-1112 half named above is REMOVED from the code (the decode stands during a prefill,
    the room is as large as the chunk needs). The row's signature and behaviour are UNCHANGED; its cure now rests on the ctxpost half (A3: the context buffer priced as the outside floor / cut in the pool)
    alone. An OOM of the same class under an image that carries this row is stamped ``ctxpost-1112`` = a new finding, keeps its step and raises it again (the registry corrects itself).
    """
    if str(e.get("fix", "")) != "chainpark-1110":
        return False   # only the images that carry the newest row before this one (hf7a..hf7d3): the alias lend of 11 GB exists since hf7a; an older or unstamped raise predates it
    try:
        need = float(e.get("need_mib", 1e9))
    except (TypeError, ValueError):
        return False
    # Review of 84e21ebabc: the class must not hit the 11.11. OOM (image 9c1d0d6f29, before hf7a: room 1740, chunk 1905, need 226, no alias lend of 11 GB) -- the cure is the
    # alias lend's: the lent room must be in the GB range (CTXPOST_MIN_LEND_MIB), the event held 11460
    return CTXPOST_MIN_LEND_MIB <= _scopes_sum(e, ROOM_SCOPE_PREFIX) and CHAINPARK_NEED_MIB_MIN < need <= CHAINPARK_NEED_MIB_MAX


OOM_FIXES: Tuple[Tuple[str, Callable[[Mapping[str, Any]], bool]], ...] = (
    ("overbook-1107", _sig_overbook),
    ("devcollect-1109", _sig_devcollect),
    ("chainpark-1110", _sig_chainpark),
    ("ctxpost-1112", _sig_ctxpost),
)
#: the stamp of new "up" events: the newest fix this code carries
OOM_FIX_ID = OOM_FIXES[-1][0]
#: the fix ids older than OOM_FIX_ID (derived; stamps that count as raised by an image without the newest fix)
OOM_FIX_PRIOR_IDS: Tuple[str, ...] = tuple(i for i, _sig in OOM_FIXES[:-1])
#: the learned remainder lowers at most this much per boot, raises at once to the measurement
LEARN_DOWN_MIB = 128
#: a measured over-booking gives back at most this much below the named posts (the named items are never learned away)
LEARN_FLOOR_MIB = -512
KEEP_BOOTS = 3
#: boot records kept per card (all arms; the lowering looks at the last KEEP_BOOTS of the boot's own arm)
KEEP_RECORDS = 8
#: a boot lowers the OOM step only after serving at least this long without dipping into it
STEP_DOWN_SERVE_S = 600.0
#: ... and with at least this much of it under load (watch samples no further apart than BUSY_GAP_S; review Q1 SOLL 1: a 30-s
#: A/B or cohgate boot without load lowers nothing)
STEP_DOWN_BUSY_S = 120.0
BUSY_GAP_S = 2.0
#: formhp-ledgerratchet-1102: a boot that served less than this (= STEP_DOWN_SERVE_S, a loaded boot) neither raises nor lowers the remainder / the OOM step (store records
#: without ``serve_s`` are older than the field and stay evidence). 230x..230z2 (02.11.): eight boots of 31-641 s, most died on a named
#: cause, ratcheted the host remainder 3520 -> 4032 -> 4480 -> 5632 -> 5952 -> 6144 -> 6528 MiB (56 expert slots per layer at boot, 122 in formb129).
HEALTHY_SERVE_S = 600.0
#: the OOM step lowers by STEP_DOWN_MIB per loaded OOM-free boot whose free never came within this much of the hard line (the cause was fixed
#: in code); the old rule asked the whole step unused, which the elastic planning never leaves
STEP_DOWN_MIN_MARGIN_MIB = 256
#: an OOM a back-off caught (``oom_caught``) gives its step back once the boot lived this long after it (review Q1 MUSS 3)
OOM_CAUGHT_GRACE_S = 60.0
#: other processes' NVML bytes older than this do not count (the learn pauses while the last known value is above the tolerance)
OTHERS_FRESH_S = 30.0
OTHERS_REFRESH_S = 10.0
#: a form key nobody wrote for this long leaves the store (review Q1 SOLL 3)
KEY_MAX_AGE_S = 14 * 86400.0

#: booking phases in the order a rank reaches them
PHASES = ("init", "load", "load-draft", "pools", "pools-draft", "capture", "serve")
_PHASE_IDX = {p: i for i, p in enumerate(PHASES)}
#: runtime watch phases -> the booking phase whose entries are all real by then
WATCH_PHASES = ("prefill", "decode", "serve")
#: phases whose measured deviation the plan books as the remainder: the host's prefill transient is the chunk fit's (FORMHP-
#: CHUNK-FIT prices every chunk, the chunk room lends it from the expert slots); a peer has no such lender
LEARN_PHASES = {"host": ("capture", "decode", "serve"), "peer": ("capture", "prefill", "decode", "serve")}

#: seed of the remainder for the first ledger boot of a form whose card totals match the rig: card -> (MiB, why). Measured on
#: the line's own boots formb192 (46616eeab, 29.10., three boots under load); replaced by the first ledger boot.
SEED_CARD_TOTALS = (32607, 20480, 20480)
SEED_REMAINDER_MIB: Mapping[int, Tuple[int, str]] = {
    0: (0, "seed formb192: decode-round p5 free 1239-1309 vs planned 1664 (reserve 640 + corridor 1024) = +355..+425 MiB, "
           "below the 747 MiB now named (kv-ahead pool 355 + swap staging 256 + sampling verify 136) -> 0 (not given back "
           "before a ledger boot measured it; round dips to 331-1005 MiB free sit in the chunk room's lending)"),
    1: (320, "seed formb192: FORMHP-PEER-VRAM peer1 min free 510 vs planned 1024 = +514 MiB, of it the cold ring's opportunistic "
             "lend above the line 254 (RING lent 254 MiB) -> 260 unbooked -> 320"),
    2: (320, "seed formb192: peer2 min free 510 like peer1 (the stand-in ring lender's 1104 line ignored the 256 reserve and "
             "grew into it) -> the same 260 unbooked -> 320"),
}
#: review Q1 MUSS 4: the OOM steps the old FORMB_D_RESERVE (640,0,256 on the line since formb189/190b) carried as "reserve",
#: per card, + mk_create_args_formb.sh's OOM step log -- the store's ``oom_step_mib`` of a
#: card that has none yet (same card totals as the rig), written into the store with the whole protocol at the first arming.
#: FORMB_D_RESERVE then carries only the user's reserve (0,0,0: "No user reserve on card0", the 3080 values are OOM steps).
SEED_OOM_STEP_MIB: Mapping[int, Tuple[int, str]] = {
    0: (640, "seed OOM-step protocol card 0 (5090): 640 since formb175 (5369bead0 books KV-AHEAD + staging + reserve), last raise "
             "formb173 c4e6989e07 28.10. 23:55Z OOM 90 MiB / 89 free, formb137 3ffeda2f2 cublasCreate ALLOC_FAILED"),
    1: (0, "seed OOM-step protocol card 1 (3080): 0 (formb175 29.10. 00:48Z 0->256 fused_marlin_moe OOM 100 MiB, 00:58Z back to 0: "
           "cause p2pdirect arena takeover named)"),
    2: (256, "seed OOM-step protocol card 2 (3080): 256 since formb189 (formb188c 29.10. 09:31Z PEERCOLD FALLBACK OOM 30 MiB, 17 "
             "free -> SIGQUIT; formb190 without it: FORMHP-DETACH PEER OOM 100 MiB / 93 free)"),
}
#: pf5l3-1113 / pf5l3b-1113 (ONLY the card that crashes):
#: the OOM step of an EXTERNAL partner card (a V100), keyed by the card's configured NAME (FLLIPER_FORMHP_PEER_CARDS ``name``: ``v100a`` = rank 3 = the V100x16 card, formhp_pf2b_program.RANKS;
#: the plan's ``card_names``) -> (that card's NVML total, MiB, why). Bound to the NAME and the NVML total, not to the list index (review (e): both V100 have 16144 MiB, an
#: index-3 seed would move to the other card if the operator re-orders the cards). RESIDUAL RISK, named: the name is the operator's label -- renaming v100a in FLLIPER_FORMHP_PEER_CARDS moves
#: the seed; the store's own per-card value (written once a card has been armed) wins over it. Applies on the rig's card set only (the three cards first) and only while the store
#: has no ``oom_step_mib`` for the card; the observer's raises and the stepwise lowering work on it as on every card. Only the V100x16 card: the stage's booked MiB is NOT an item of the V100
#: expert plan (formhp_v100_experts.vram_plan), so the boot capture meets the fully committed arena with the card's forecast free (~1.1 GiB) < stage 1166 MiB + near-OOM 400 -- boot fdddb8d01d
#: rank 3: stage_mib=1166, free 1101, cu_mem_create out of memory -> rank death. Rank 4 (stage 846..1007 MiB, free 9.5..12.3 GiB) gets NO step -- never all cards alike.
SEED_EXT_OOM_STEP_MIB: Mapping[str, Tuple[int, int, str]] = {}
#: formhp-einecode LA12l: REMOVED. The entry was ``"v100a": (16144, 256, ...)`` -- pf5l3-1113 step 1 of the OOM strategy for rank 3 (V100x16): boot fdddb8d01d_1114_010725 stage_mib=1166 vs free
#: 1101 MiB, cu_mem_create out of memory. An OOM is a booking finding, not a reason for a seed reserve: the V100 member's graph pools and stage are BOOKED (formhp_plan.v100_rank_graph_extra_mib); only the
#: user's reserve stays. ``_seed_ext_step`` stays (an empty table answers None for every card).
#: the protocol itself (date, card, old -> new MiB, boot, line), every step and of the OOM
#: step log in mk_create_args_formb.sh -- the store keeps it as the card's "seed" events (nothing of it is lost)
SEED_OOM_PROTOCOL: Tuple[Tuple[str, int, int, int, str, str], ...] = (
    ("26.10. 12:13Z", 0, 0, 256, "formb21", "torch OOM qwen4_exp._short_conv 4096-row extend, 25 free, wanted 80 MiB"),
    ("26.10. 13:00Z", 0, 256, 512, "formb22 1026_123751", "torch OOM hyperconnection.mix prefill, 49 free, wanted 260 MiB"),
    ("26.10. 13:48Z", 0, 512, 768, "formb25 1026_133906", "torch OOM qwen4_exp._short_conv first extend, 19 free, wanted 140"),
    ("26.10. 14:01Z", 0, 768, 512, "formb26 74e25dc58/205fc6363", "down: HC mix blocked + booked, chunk + allocator-cache posts"),
    ("26.10. 14:12Z", 0, 512, 768, "formb27 867b0736c", "torch OOM _short_conv F.conv1d, 57 free, wanted 140 MiB"),
    ("26.10. 21:40Z", 0, 768, 512, "formb66 213135", "down: the plan books the measured 16k prefill peak"),
    ("28.10. 01:33Z", 0, 512, 768, "formb126 ec9e5fddc 1028_012540", "torch OOM _prepare_qwen4_exp_attn 6x95k, 145 free, 192"),
    ("28.10. 02:45Z", 0, 768, 640, "formb127 e0772cbe5 1028_020911", "down: 442c2d1a7 packed PLE conv, 6x95k clean"),
    ("28.10. 04:12Z", 0, 640, 512, "formb129 b23e310d5 1028_033746", "down: 6 agents clean"),
    ("28.10. 05:22Z", 0, 512, 640, "formb130 e4be11ce3 1028_051139", "torch OOM 46 MiB build_dflash_verify_target_probs"),
    ("28.10. 05:46Z", 0, 640, 896, "formb130 1028_053159", "FORMHP-SWAP DISABLED staging_up OOM 118 MiB, 15 free"),
    ("28.10. 06:05Z", 0, 896, 512, "formb132 2c6e62fc3", "down: ffafed9b4 books verify transient + swap staging"),
    ("28.10. 08:46Z", 0, 512, 640, "formb137 3ffeda2f2 08:40:16Z", "CUBLAS_STATUS_ALLOC_FAILED cublasCreate PF wavefront thread"),
    ("28.10. 23:58Z", 0, 640, 896, "formb173 c4e6989e07 1028_234239", "torch OOM 90 MiB, 89 free, eager_runner.execute prefill"),
    ("29.10. 00:20Z", 0, 896, 640, "formb174/175 5369bead0", "down: chunk-fit side-book books KV-AHEAD + staging + reserve"),
    ("29.10. 00:33Z", 0, 640, 896, "1029_002703 (formb174 image)", "torch OOM 42 MiB, 21 free, mm_embed extend; 640 only formb175+"),
    ("29.10. 00:48Z", 1, 0, 256, "formb175 e984d7aba6 1029_004112", "TP1 torch OOM 100 MiB fused_marlin_moe, 31 free"),
    ("29.10. 00:58Z", 1, 256, 0, "1029_004905", "back: p2pdirect arena takeover 8b00fd51e named (TP2 18 MiB at 11 free)"),
    ("29.10. 09:31Z", 2, 0, 256, "formb188c 902af4c93 1029_092730", "TP2 PEERCOLD FALLBACK OOM 30 MiB, 17 free -> SIGQUIT"),
    ("29.10. 11:46Z", 2, 256, 256, "formb190 4cf36229e", "ran with 0 by mistake: FORMHP-DETACH PEER OOM 100 MiB, 93 free; 256 kept"),
)
#: the host's named runtime side items (seed values, boots 190b/192: CHUNK-FIT "kv-ahead 355"); the KV-AHEAD pool is
#: MEASURED by the ledger once it exists
SEED_AHEAD_POOL_MIB = 355


# ---------------------------------------------------------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------------------------------------------------------
def _env(name: str, default: str) -> str:
    try:
        from flliper.srt.environ import envs

        return str(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- unit context without the registry
        return str(os.environ.get(name, default))


def enabled() -> bool:
    """FLLIPER_FORMHP_VRAMLEDGER (default ON); 0 = Notaus: the old reserve + 1-GB corridor plan."""
    return _env("FLLIPER_FORMHP_VRAMLEDGER", "1").strip().lower() not in ("0", "false", "off", "no", "")


def tol_mib() -> int:
    try:
        return max(1, int(float(_env("FLLIPER_FORMHP_VRAMLEDGER_TOL_MIB", "64"))))
    except ValueError:
        return 64


def watch_s() -> float:
    try:
        return max(0.0, float(_env("FLLIPER_FORMHP_VRAMLEDGER_WATCH_MS", "250"))) / 1000.0
    except ValueError:
        return 0.25


def async_enabled() -> bool:
    """FLLIPER_FORMHP_VRAMLEDGER_ASYNC (default ON): evaluation + store writes on the background thread; 0 = all inline."""
    return _env("FLLIPER_FORMHP_VRAMLEDGER_ASYNC", "1").strip().lower() not in ("0", "false", "off", "no", "")


#: formhp-cost-store-1107: arm items that only say WHERE a cost store lives are no A/B arm -- moving the learned-cost stores from /tmp onto the evidence
#: dir (dropping ``FLLIPER_FORMHP_TIER_COST_FILE=/tmp/tiercost-fresh-1106.json`` from the launcher's env) must not turn the ledger's arm into a new one
#: (``remainder_for_plan`` would find no clean boot of it and fall back to the seed: formb230p's 71 NEAR-OOM lines). Dropped on both sides.
LOCATOR_ITEMS = ("FLLIPER_FORMHP_TIER_COST_FILE", "FLLIPER_FORMHP_CLASS_COST_SEED_FILE")


def norm_arm(tag: str) -> str:
    """formhp-ledgerarm-1101 (formb230p): an arm item ``NAME=value`` that sets a registered switch to its CODE DEFAULT is no A/B arm --
    it is the line. The launcher builds the tag from FORMB_EXTRA_ENV; 230p set ``FLLIPER_FORMHP_HC_SYNC=0`` (the default since 230o's finding),
    the tag became a NEW arm, ``remainder_for_plan`` found no clean boot of it and fell back to the formb192 seed (peers 832 / 1024 -> 320,
    host 1344 -> 0): the freed 512 MiB went to 2 more expert slots per peer layer and 71 NEAR-OOM lines followed (peer1 free 391 < 400 MiB,
    later 33). Items that are not registered switches (CUDA_COREDUMP_*, unknown names) and values that differ from the default stay.
    Applied to the boot's tag AND to every stored record's, so records written under the redundant spelling count for the line.
    Notaus FLLIPER_FORMHP_VRAMLEDGER_ARM_NORM=0: the old spelling-sensitive comparison (items kept as spelled)."""
    items = [i.strip() for i in str(tag or "").split(";") if i.strip()]
    if _env("FLLIPER_FORMHP_VRAMLEDGER_ARM_NORM", "1").strip().lower() in ("0", "false", "off", "no"):
        return ";".join(items)
    keep = []
    try:
        from flliper.srt.environ import envs
    except Exception:  # noqa: BLE001 -- no registry (bare unit context): nothing is known to be a default
        envs = None
    for it in items:
        name, eq, val = it.partition("=")
        if name in LOCATOR_ITEMS:
            continue
        f = getattr(envs, name, None) if (envs is not None and eq) else None
        try:
            if f is not None and hasattr(f, "parse") and hasattr(f, "_resolve_default") and f.parse(val) == f._resolve_default():
                continue
        except Exception:  # noqa: BLE001 -- unparsable: it stays (a real difference)
            pass
        keep.append(it)
    return ";".join(keep)


def arm_tag() -> str:
    """The A/B arm of this boot (FLLIPER_FORMHP_VRAMLEDGER_ARM; the launcher sets it from FORMB_EXTRA_ENV), items at their default dropped
    (:func:`norm_arm`); '' = the line."""
    return norm_arm(_env("FLLIPER_FORMHP_VRAMLEDGER_ARM", "").strip())


def rev_tag() -> str:
    return _env("FLLIPER_FORMHP_VRAMLEDGER_REV", "").strip()


def store_path_info(env: Optional[Mapping[str, str]] = None) -> Tuple[str, str]:
    """(path, origin) of the store. Origin ``tempdir-FALLBACK`` means volatile in a container: the OOM steps and the learned
    remainder die with it (review Q1 SOLL 3: named loudly in the ARMED line)."""
    env = os.environ if env is None else env
    p = str(env.get("FLLIPER_FORMHP_VRAMLEDGER_FILE", "") or "").strip()
    if p:
        return p, "FLLIPER_FORMHP_VRAMLEDGER_FILE"
    base = str(env.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "").strip()
    if base:
        return os.path.join(base, "formhp-vram-ledger.json"), "FLLIPER_PDFLIP_EVIDENCE_DIR"
    return os.path.join(tempfile.gettempdir(), "formhp-vram-ledger.json"), "tempdir-FALLBACK"


def store_path(env: Optional[Mapping[str, str]] = None) -> str:
    return store_path_info(env)[0]


def ceil_step(mib: float, step: int = ROUND_MIB) -> int:
    return int(math.ceil(float(mib) / step) * step)


def form_key(model_fp: str, totals_mib: Sequence[int], seats: Optional[int]) -> str:
    return f"{model_fp or 'nomodel'}/{'-'.join(str(int(t)) for t in totals_mib)}MiB/{int(seats or 0)}seats"


# ---------------------------------------------------------------------------------------------------------------------------
# the store: per form key and card -- the last boots' worst deviation per phase + the OOM step
# ---------------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _locked(path: str) -> Iterator[None]:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fh = open(path + ".lock", "a+")
    try:
        try:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except Exception:  # noqa: BLE001 -- no flock (non-POSIX): single writer per card anyway
            pass
        yield
    finally:
        fh.close()


def load_store(path: Optional[str] = None) -> Dict[str, Any]:
    try:
        with open(path or store_path()) as fh:
            got = json.load(fh)
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _save_store(data: Mapping[str, Any], path: str) -> None:
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".vramledger.", dir=d)
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def update_card(key: str, card: int, fn: Callable[[Dict[str, Any]], None], path: Optional[str] = None) -> Dict[str, Any]:
    """Read-modify-write ONE card's entry under the store lock (every rank writes only its own card)."""
    p = path or store_path()
    with _locked(p):
        data = load_store(p)
        now = time.time()
        # review Q1 SOLL 3: form keys nobody wrote for KEY_MAX_AGE_S leave the store (the write cost grows with them)
        for k in [k for k, v in data.items() if k != key and isinstance(v, dict)
                  and now - float(v.get("t", now) or now) > KEY_MAX_AGE_S]:
            del data[k]
        form = data.setdefault(key, {})
        form["t"] = now
        cards = form.setdefault("cards", {})
        ent = cards.setdefault(str(int(card)), {})
        fn(ent)
        _save_store(data, p)
        return dict(ent)


def card_entry(key: str, card: int, path: Optional[str] = None, data: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    d = load_store(path) if data is None else data
    return dict(((d.get(key) or {}).get("cards") or {}).get(str(int(card))) or {})


def _last_boot(ent: Mapping[str, Any], boot: str = "") -> Optional[Mapping[str, Any]]:
    """The newest recorded boot of a card entry that is not ``boot`` (a rank re-reading during its own boot)."""
    boots = [b for b in (ent.get("boots") or []) if not (boot and str(b.get("boot", "")) == str(boot))]
    return boots[-1] if boots else None


def _seed_applies(card: Optional[int], totals_mib: Optional[Sequence[int]]) -> bool:
    return (card is not None and totals_mib is not None
            and tuple(int(t) for t in totals_mib) == SEED_CARD_TOTALS)


def _seed_ext_step(card: Optional[int], totals_mib: Optional[Sequence[int]], name: Optional[str] = None) -> Optional[Tuple[int, str]]:
    """pf5l3b-1113: the seed OOM step of an external partner card (:data:`SEED_EXT_OOM_STEP_MIB`, by the card's NAME) -- only on the rig's card set (the three cards, then this card of the
    named NVML total); None for every other card / card set / unnamed card."""
    if card is None or totals_mib is None or not name or str(name) not in SEED_EXT_OOM_STEP_MIB:
        return None
    t = tuple(int(x) for x in totals_mib)
    total, mib, why = SEED_EXT_OOM_STEP_MIB[str(name)]
    if int(card) >= 3 and len(t) > int(card) and t[:3] == SEED_CARD_TOTALS and t[int(card)] == int(total):
        return int(mib), why
    return None


def stored_oom_step(ent: Mapping[str, Any], card: Optional[int] = None,
                    totals_mib: Optional[Sequence[int]] = None, name: Optional[str] = None) -> Tuple[int, str]:
    """The card's OOM step as the store holds it -- or, for a card the store has none for on the rig's card set, the step of
    the OOM-step protocol (SEED_OOM_STEP_MIB, review Q1 MUSS 4)."""
    if "oom_step_mib" in ent:
        return max(0, int(ent.get("oom_step_mib", 0) or 0)), "store"
    if _seed_applies(card, totals_mib) and int(card) in SEED_OOM_STEP_MIB:  # type: ignore[arg-type]
        mib, why = SEED_OOM_STEP_MIB[int(card)]  # type: ignore[arg-type]
        return int(mib), why
    ext = _seed_ext_step(card, totals_mib, name)
    if ext is not None:
        return ext
    return 0, "store"


def oom_event_fixable(e: Mapping[str, Any]) -> Optional[str]:
    """formhp-oomreset-1109: the id of the fix that cures an "up" event -- the first row of :data:`OOM_FIXES` NEWER than the event's stamp whose signature
    it matches -- or None (not an "up" event, a stamp this code does not know, or no newer fix names its class). Pure."""
    if str(e.get("kind", "")) != "up":
        return None
    stamp = str(e.get("fix", ""))
    ids = [i for i, _sig in OOM_FIXES]
    if stamp and stamp not in ids:
        return None
    for fid, sig in OOM_FIXES[(ids.index(stamp) + 1) if stamp else 0:]:
        if sig(e):
            return fid
    return None


def oom_fix_reset(ent: Mapping[str, Any]) -> Optional[Tuple[int, int, Dict[str, Any]]]:
    """formhp-overbook-1107 / formhp-oomreset-1109: ``(baseline MiB, raises in the run, first event)`` when the card's trailing OOM-step raises were made by
    an image older than a fix that cures their class (:func:`oom_event_fixable`); None otherwise. The run is the unbroken tail of such "up" events (a
    later "caught" / reset event, or an event that is not fixable, ends it); plain stepwise "down" events AFTER the newest raise are passed over (09.11.:
    384 had already gone to 256 stepwise when the reset rule could first have seen it), a "down" between or before raises ends the run. The baseline is
    the ``old`` of its FIRST event -- the step the card had before the raises. The step is the ledger's OOM step only: the user's reserve and the
    near-OOM line are separate posts of the floor and are never touched. Pure; ``FLLIPER_FORMHP_VRAMLEDGER_OOM_FIX_RESET=0`` = None."""
    if not _switch_on("FLLIPER_FORMHP_VRAMLEDGER_OOM_FIX_RESET"):
        return None
    run: List[Dict[str, Any]] = []
    for e in reversed(list(ent.get("events") or [])):
        if not run and str(e.get("kind", "")) == "down" and not e.get("fix_reset"):
            continue   # a stepwise lowering after the raises: the reset still brings the step back to the baseline
        if oom_event_fixable(e) is None:
            break
        run.append(e)
    if not run:
        return None
    first = run[-1]
    try:
        return max(0, int(first.get("old", 0) or 0)), len(run), first
    except (TypeError, ValueError):
        return None


def _switch_on(name: str) -> bool:
    return str(_env(name, "1")).strip().lower() not in ("0", "false", "off", "no")


def measured_posts_on() -> bool:
    """nemochonk-1221 (k40): the host's measured boot posts (``TAGPOOL_ITEM``, ``OUTSIDE_ITEM``, ``BLOCK_ENDS_ITEM``) -- default ON."""
    return _switch_on(MEASURED_POSTS_ENV)


def _weights_have_no_pool() -> bool:
    try:
        from flliper.srt.managers import pdflip_memory_saver as _pms

        return bool(_pms.weights_have_no_pool())
    except Exception:  # noqa: BLE001 -- cannot tell: the post as it was measured
        return False


def tag_pools_inactive_mib() -> Optional[float]:
    """nemochonk-1221 (k40): MiB of the inactive blocks in every tag pool of this process (``pdflip_memory_saver.tag_pool_occupancy``: the
    allocator's own snapshot of the pool, no traces) -- the bytes of dead transients that stay in a segment beside live blocks; None when
    this process has no tag pool or the allocator cannot be read. ds41-1230: without what is free behind a field of the experts' arena where :data:`ARENA_ENDS_ITEM` is booked: that has the whole last piece of every field in it
    (59 to 158 MiB of the pools' 197 to 296 in eight starts of nine)."""
    try:
        from flliper.srt.managers import pdflip_memory_saver as _pms

        tags = list(getattr(_pms, "_TAG_MEM_POOLS", {}) or {})
        if not tags:
            return None
        tot, seen, led = 0.0, False, _CARD["ledger"]
        arenas = BLOCK_ENDS["arenas"] if led is not None and ARENA_ENDS_ITEM in led.entries else ()
        for t in tags:
            occ = _pms.tag_pool_occupancy(t, arenas) if arenas else _pms.tag_pool_occupancy(t)
            if occ:
                tot += float(occ.get("inactive_gib", 0.0) or 0.0) * 1024.0
                seen = True
        return tot if seen else None
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def note_arenas(model: Any) -> None:
    """ds41-1230: the blocks that hold ``model``'s routed experts, for :func:`block_ends_mib`. Never raises."""
    try:
        BLOCK_ENDS["arenas"] |= {int(p.untyped_storage().data_ptr()) for n, p in model.named_parameters() if ".experts." in n and p.device.type == "cuda"}
    except Exception as exc:  # noqa: BLE001 -- no module, or a tensor without a storage: their ends count with the others
        logger.debug("%s the experts' blocks are not known: %s", MARK, exc)


def block_ends_mib() -> Optional[float]:
    """ds41-1230: MiB torch's blocks in use take beyond what was asked of it, the experts' arenas left out (:data:`BLOCK_ENDS_ITEM`); None = nobody can say."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        ends, card = 0, int(torch.cuda.current_device())
        for seg in torch.cuda.memory_snapshot():
            for b in seg.get("blocks", ()) if int(seg.get("device", card)) == card else ():
                if b.get("state") == "active_allocated" and int(b.get("address", 0) or 0) not in BLOCK_ENDS["arenas"]:
                    ends += max(0, int(b["size"]) - int(b.get("requested_size", 0) or b["size"]))
        return ends / MIB
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def statecache_device_mib() -> float:
    """nemochonk-1221 (k40): MiB of the state cache's VRAM runs (FORMHP-STATECACHE, mapped outside torch) -- booked inside the 'gdn+spec' post,
    so the measured outside-torch post leaves them out; 0 before the pool's birth / without the state cache."""
    try:
        from flliper.srt import formhp_statecache as _sc

        return float(int(_sc._STATE.get("device_bytes", 0) or 0)) / MIB
    except Exception:  # noqa: BLE001
        return 0.0


def unmapped_mib() -> float:
    """ds41-1230: MiB torch has reserved that have no page on the card (the rows a lender gave back, the seats nobody sits in): they are not its share of what is used. 0 = none, or the memory saver has no such account."""
    try:
        from flliper.srt.pdflip import d_seat_vram as _dsv

        return float(_dsv.tms().unmapped_bytes()) / MIB
    except Exception:  # noqa: BLE001 -- no saver: every reserved byte is a page
        return 0.0


def lendvmm_device_mib() -> float:
    """nemochonk-1221 (k48 way B): MiB of the host's VMM expert arena (FORMHP-LEND-VMM: its backed chunks + the replacement page, mapped outside torch) --
    booked by the 'experts' post and the arena's own hold, so the measured outside-torch post leaves them out. 20c16fc6a9: SELFTEST load
    booked=34232 used=19942 delta=-14290 = the arena booked twice (FORMHP-VRAMLEDGER OVERBOOKED by 14005 MiB, and the store would have handed the 14290 to
    the next plan). 0 without the arena."""
    try:
        from flliper.srt import formhp_lend_vmm as _lv

        mib = float(_lv.device_bytes()) / MIB
    except Exception:  # noqa: BLE001
        mib = 0.0
    try:   # FORMHP-ONE-PIECE: the rows of the check of drafted tokens -- booked by the 'gdn+spec' post
        from flliper.srt import formhp_one_piece as _one

        mib += float(_one.rows_device_bytes()) / MIB
    except Exception:  # noqa: BLE001
        pass
    try:   # FORMHP-SEAT-PAGES: the K/V ring that follows the requests -- booked by the kv post
        from flliper.srt import formhp_seats as _fs

        mib += float(_fs.ring_device_bytes()) / MIB
    except Exception:  # noqa: BLE001
        pass
    try:   # k48 (iii): the K/V index keys' reservation (FORMHP-KVINDEX) -- booked by the kv post
        from flliper.srt import formhp_kv_index_vmm as _kiv

        mib += float(_kiv.device_bytes()) / MIB
    except Exception:  # noqa: BLE001
        pass
    return mib


def note_selftest_workspace(nbytes: int, parts: str, libs: Mapping[str, str]) -> Dict[str, Any]:
    """nemochonk-1221 (k41): the host's model selftest hands its reading -- ``nbytes`` torch allocated it leaves for the run, measured under the
    switches ``parts``, with the versions ``libs`` of the libraries the plan reads figures from. Kept for the host card's next record (the
    store, ``SELFTEST_WS_STORE_KEY``); a negative reading (the selftest freed more than it made) is kept as 0. -> the noted record."""
    b = max(0, int(nbytes))
    _SELFTEST_WS.clear()
    _SELFTEST_WS.update({"bytes": b, "mib": round(b / MIB, 3), "parts": str(parts), "libs": {str(k): str(v) for k, v in dict(libs).items()},
                         "t": round(time.time(), 1)})
    return dict(_SELFTEST_WS)


def stored_selftest_workspace(key: str, path: Optional[str] = None, data: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """nemochonk-1221 (k41): the host card's stored selftest reading of the form ``key`` -- {} when the store holds none or the measured posts are
    switched off (``FLLIPER_FORMHP_VRAMLEDGER_MEASURED_POSTS=0``: the libraries' figures then, as before k41)."""
    if not measured_posts_on():
        return {}
    v = card_entry(key, 0, path=path, data=data).get(SELFTEST_WS_STORE_KEY)
    if not isinstance(v, dict) or v.get("bytes") is None:
        return {}
    try:
        int(v["bytes"])
    except (TypeError, ValueError):
        return {}
    return dict(v)


def healthy_boot(b: Mapping[str, Any]) -> bool:
    """formhp-ledgerratchet-1102: a boot whose record may raise or lower the remainder: no OOM, and served at least HEALTHY_SERVE_S (a record without
    ``serve_s`` is older than the field and counts). ``FLLIPER_FORMHP_VRAMLEDGER_HEALTHY_ONLY=0`` = every non-OOM boot, as before."""
    if b.get("oom"):
        return False
    if not _switch_on("FLLIPER_FORMHP_VRAMLEDGER_HEALTHY_ONLY"):
        return True
    return "serve_s" not in b or float(b.get("serve_s", 0.0) or 0.0) >= HEALTHY_SERVE_S


def loaded_boot(b: Mapping[str, Any]) -> bool:
    """A boot that served long enough under load to lower something (review Q1 SOLL 1; the OOM rule: one boot under load
    per step). Records without ``busy_s`` (before the review) never qualify."""
    return (float(b.get("serve_s", 0.0) or 0.0) >= STEP_DOWN_SERVE_S
            and float(b.get("busy_s", 0.0) or 0.0) >= STEP_DOWN_BUSY_S)


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-einecode LA12l.
# The OOM strategy of 24.10. (a learned remainder / a stepwise raised OOM reserve / their lowering) hides a missing BOOKING
# behind a reserve; an OOM is a booking finding. What stays: the user's own reserve (floor = reserve + near-OOM 400). What goes:
#   * the LOWERING of the learned remainder and of the OOM step, on EVERY card (switch ``FLLIPER_FORMHP_VRAMLEDGER_LOWER``, default OFF = the rule is gone; a stored value stays until the user removes it);
#   * everything automatic on the V100 WORLD MEMBERS' cards (FLLIPER_FOREIGN_RANKS): no learned remainder, no OOM step (store value ignored, no seed, no raise at an OOM, no lowering written) --
#     their graph pools are BOOKED instead (formhp_plan.v100_rank_graph_extra_mib). Switch ``FLLIPER_FORMHP_VRAMLEDGER_AUTO_RESERVE_V100=1`` = the old behaviour (bisect form only).
# LA12B5i5: the raises of the HOST and the 3080s are gone too --
# no learned remainder, no OOM step (stored value ignored, protocol seeds ignored), no raise at an OOM / NEAR-OOM death, no write of a step to the store, no seed_store; at an OOM only
# "OOM-RESERVE card=N NOT raised: find it, book it" with the allocation and the open scopes. What stays: the user's own reserve. Switch ``FLLIPER_FORMHP_VRAMLEDGER_AUTO=1`` = the old automatic
# behaviour (bisect form only; default OFF). The known unbooked host / 3080 allocations are listed at KNOWN_UNBOOKED_HOST_3080 below (booking tasks, not reserves).
# ---------------------------------------------------------------------------------------------------------------------------
def _foreign_cards() -> frozenset:
    """The ranks (= ledger cards) of the V100 WORLD MEMBERS named by FLLIPER_FOREIGN_RANKS (JSON list of specs with ``tp_rank``); empty without. Never raises."""
    raw = _env("FLLIPER_FOREIGN_RANKS", "").strip()
    if not raw:
        return frozenset()
    try:
        return frozenset(int(sp["tp_rank"]) for sp in json.loads(raw) if isinstance(sp, Mapping) and "tp_rank" in sp)
    except Exception:  # noqa: BLE001 -- no member cards: the rules as for every card
        return frozenset()


def lowering_on() -> bool:
    """The automatic LOWERING of the remainder / OOM step (default OFF since 14.11.: the rule goes)."""
    return _env("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "0").strip().lower() in ("1", "true", "on", "yes")


def auto_on() -> bool:
    """LA12B5i5: the OLD automatic reserve (learned remainder, OOM step, raise at an OOM) -- default OFF (the strategy is struck; an OOM is a booking error)."""
    return _env("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "0").strip().lower() in ("1", "true", "on", "yes")


def no_auto_card(card: Optional[int]) -> bool:
    """True when the card gets NO automatic reserve: every card unless ``FLLIPER_FORMHP_VRAMLEDGER_AUTO=1``; a V100 member's card additionally unless its own switch is set."""
    return (not auto_on()) or member_card_no_auto(card)


def member_card_no_auto(card: Optional[int]) -> bool:
    """A V100 world member's card: no learned remainder, no OOM step, no seed, no automatic raise (only the user's reserve)."""
    if card is None or int(card) not in _foreign_cards():
        return False
    return _env("FLLIPER_FORMHP_VRAMLEDGER_AUTO_RESERVE_V100", "0").strip().lower() not in ("1", "true", "on", "yes")


NO_AUTO_NOTE = "no automatic reserve (plan = booked demand, an OOM is a booking error; only the user's reserve + near-OOM 400)"


#: LA12B5i5: the KNOWN host / 3080 allocations that were covered by the removed automatic reserve (learned remainder / OOM step) and are NOT (or not provably) booked as a named plan post.
#: Each is a BOOKING task (find the allocation site, measure, book it at the main distributor), never a reserve. (card, allocation, evidence file:line, status)
KNOWN_UNBOOKED_HOST_3080: Tuple[Tuple[str, str, str, str], ...] = (
    ("3080 (card 1)", "fused_marlin_moe transient, OOM 100 MiB with 31 free (formb175 e984d7aba6, 29.10. 00:48Z)", "formhp_vram_ledger.py SEED_OOM_PROTOCOL (the row) + the fused Marlin MoE call of the peer",
     "OPEN: allocation site not itemized; measure at the peer's first prefill sub-chunk, compare with the plan's 'runtime: prefill sub-chunk transient'"),
    ("3080 (card 2)", "PEERCOLD FALLBACK allocation, OOM 30 MiB with 17 free (formb188c 902af4c93, 29.10. 09:31Z)", "formhp_vram_ledger.py SEED_OOM_PROTOCOL (the row), formhp_cold_stream.py cold fallback path",
     "OPEN: fallback copy path outside the cold ring's post; book the fallback buffer as its own post or remove the path"),
    ("3080 (peers)", "FORMHP-DETACH PEER allocation, OOM 100 MiB / 93 free (formb190, 29.10.)", "formhp_detach.py (peer detach), ledger scope 'peer detach'",
     "OPEN: scope 'peer detach' is booked 100 MiB in the runtime scope list; verify it covers the real peak before the capture"),
    ("3080 (card 1, 2)", "cold ring opportunistic lend above the stand-in lender's line, 254 MiB (formb192 seed note)", "formhp_vram_ledger.py SEED_REMAINDER_MIB rows 1/2; plan item 'runtime: cold ring' (formhp_vram_ledger.py:2838)",
     "CHECK: a lend is room accounting, not an allocation; the lender's hard line now carries near-OOM + user reserve + step (formhp_cold_stream.py:835); re-measure the ring lend at the next 3080 boot"),
    ("3080 + host", "prefill pass allocations the pass pool does not serve (outside the kept pool)", "formhp_pfpool.py note_outside_oom (the measured floor the price covers)",
     "BOOKED by measurement (the pass price carries it); a repeat OOM here names a new outside allocation"),
    ("3080 + host", "peer idle non-expert cache (656 / 694 MiB idle free against ~1067 planned, formb170g)", "formhp_peer_graph.py:1597 (cache trim switch)",
     "OPEN as a plan item: trimmed at the capture; the non-expert idle bytes are in the 'runtime' peer post, verify with the idle KPI"),
    ("3080 + host", "PF2b stage regions held beyond the booking", "formhp_pf2b_boot.py:904-913 (the boot names '... UNBOOKED' itself), formhp_plan.py PF2B_REGIONS_ITEM",
     "BOOKED (PF2B_REGIONS_ITEM); an excess is named at boot"),
    ("host (card 0)", "cuBLAS handle / default workspace created lazily per wavefront child thread (32 MiB sm90+, 4 MiB otherwise)", "formhp_pf_overlap.py:445-450 (cublas_booking_mib)",
     "BOOKED by measurement (cublas_booking_mib); thread B's own workspace is the plan item 'pdconc side thread attention workspace + cuBLAS' (formhp_pdconc.py:2350)"),
    ("host (card 0)", "state cache pool beyond the plan (all-VRAM pool of the old form)", "formhp_statecache.py:484",
     "BOOKED when FLLIPER_FORMHP_STATECACHE is on (pool placed by the plan); off = the unbooked all-VRAM pool"),
)


def oom_step_for_plan(ent: Mapping[str, Any], boot: str = "", card: Optional[int] = None,
                      totals_mib: Optional[Sequence[int]] = None, name: Optional[str] = None) -> Tuple[int, str]:
    """The OOM step the plan books for a card: the stored (or protocol-seeded) step, lowered by STEP_DOWN_MIB when the last
    boot served at least STEP_DOWN_SERVE_S of which STEP_DOWN_BUSY_S under load, did not OOM and its free never dipped into
    the step (the cause is gone). Pure (no write): every rank of a boot computes the same value; each rank's ledger records
    its card's lowered step at its first serve sample (background thread)."""
    if no_auto_card(card):
        return 0, NO_AUTO_NOTE
    step, src = stored_oom_step(ent, card, totals_mib)   # ``name``: kept for the callers of the LA12 line (no name-bound seed any more)
    if step <= 0:
        return 0, "no OOM step"
    seeded = "" if src == "store" else f" [{src}]"
    if not lowering_on():
        return step, f"OOM step {step} MiB (the lowering rule is removed, a stored step stays until the user removes it){seeded}"
    fx = oom_fix_reset(ent)
    if fx is not None and step > fx[0]:
        # formhp-overbook-1107: the cause of these raises is fixed in this image -> back to the step before them AT ONCE, not 128 per boot
        return fx[0], (f"OOM step {step} -> {fx[0]} MiB at once: its {fx[1]} raise(s) came from an image without fix {oom_event_fixable(fx[2])} "
                       f"(this image carries {OOM_FIX_ID}); an OOM of this image is a new finding){seeded}")
    lb = _last_boot(ent, boot)
    if lb is None:
        return step, f"OOM step {step} MiB (no boot since it was set){seeded}"
    margin = lb.get("min_margin_mib")
    # formhp-ledgerratchet-1102: the step (raised by an OOM whose cause is fixed in code) goes down STEP_DOWN_MIB per loaded, OOM-free boot whose
    # free stayed STEP_DOWN_MIN_MARGIN_MIB above the hard line -- not only when the whole step went unused (the plan line leaves it used)
    _need = (STEP_DOWN_MIN_MARGIN_MIB if _switch_on("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_LOOSE") else step - 32)
    if _switch_on("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_EVIDENCE"):
        # formhp-oomstep-1112 (review of 84e21ebabc, (b)): the step goes down by STEP_DOWN_MIB only on EVIDENCE over the last KEEP_BOOTS LOADED boots of this form that ran at THIS step: every one
        # without OOM (a caught one counts: ``ooms`` == 0), without NEAR-OOM (``near_oom_n`` == 0, free never below 400) and with a lowest free of at least STEP_DOWN_MIB above the BASE floor
        # (user reserve + 400) -- the step's own 128 MiB are what the lowering gives up. A margin that is merely >= 0 let a form that ran on 256 with nine of ~20 loaded boots below the base floor
        # (-384.9 ... -10.9) go down. Fewer than KEEP_BOOTS loaded boots at this step: no lowering. Never below 0, never touches the user's reserve, a real OOM raises it again.
        ev = [b for b in (ent.get("boots") or []) if not (boot and str(b.get("boot", "")) == str(boot)) and loaded_boot(b) and int(b.get("oom_step_mib", -1) or 0) == int(step)]
        last = ev[-KEEP_BOOTS:]
        if (len(last) >= KEEP_BOOTS and all(not b.get("oom") and int(b.get("ooms", 0) or 0) == 0 and int(b.get("near_oom_n", 0) or 0) == 0
                                           and b.get("min_margin_mib") is not None and float(b["min_margin_mib"]) >= STEP_DOWN_MIB for b in last)):
            new = max(0, step - STEP_DOWN_MIB)
            return new, (f"OOM step {step} -> {new} MiB (the last {KEEP_BOOTS} loaded boots at this step -- {', '.join(str(b.get('boot', '?')) for b in last)} -- without OOM / caught OOM / NEAR-OOM, "
                         f"lowest free at least {STEP_DOWN_MIB} MiB above the base floor: min margin {min(float(b['min_margin_mib']) for b in last):.0f} MiB){seeded}")
        return step, (f"OOM step {step} MiB (stepwise lowering needs the last {KEEP_BOOTS} loaded boots at this step without OOM / NEAR-OOM and margin >= {STEP_DOWN_MIB}; "
                      f"have {len(last)}: margins {[b.get('min_margin_mib') for b in last]}){seeded}")
    if not lb.get("oom") and loaded_boot(lb) and margin is not None and float(margin) >= min(step - 32, _need):
        new = max(0, step - STEP_DOWN_MIB)
        return new, (f"OOM step {step} -> {new} MiB (boot {lb.get('boot', '?')} served {float(lb.get('serve_s', 0)):.0f} s, "
                     f"{float(lb.get('busy_s', 0)):.0f} s under load, without OOM, min free {float(margin):.0f} MiB above "
                     f"the base floor: no OOM, so one step down per loaded boot){seeded}")
    return step, (f"OOM step {step} MiB (boot {lb.get('boot', '?')}: oom={bool(lb.get('oom'))} margin={margin} "
                  f"serve={float(lb.get('serve_s', 0) or 0):.0f}s busy={float(lb.get('busy_s', 0) or 0):.0f}s){seeded}")


def _boot_target(b: Mapping[str, Any], phases: Sequence[str]) -> Optional[Tuple[int, int, str, float]]:
    """(target, booked, phase, deviation) of one recorded boot: its booked remainder + its worst learn-phase deviation."""
    # formhp-ledgerratchet-1102: a capture sample taken at the end of the process's FIRST forward when that forward was a prefill pass is no
    # post-capture reading (``capture_idle`` False): it holds the pass pool and chunk transient and is no phase of the learn
    skip = {"capture"} if b.get("capture_idle") is False and _switch_on("FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_IDLE_ONLY") else set()
    worst = {p: float(v) for p, v in (b.get("worst") or {}).items() if p in phases and p not in skip}
    if not worst:
        return None
    ph, dev = max(worst.items(), key=lambda kv: kv[1])
    booked = int(b.get("booked_remainder_mib", 0) or 0)
    return ceil_step(booked + dev), booked, ph, dev


def remainder_for_plan(ent: Mapping[str, Any], role: str, card: int, totals_mib: Sequence[int],
                       boot: str = "", arm: Optional[str] = None) -> Tuple[int, str]:
    """The remainder MiB the plan books for this card from the clean ledger boots of the same A/B arm (review Q1 SOLL 3):
    the newest one's worst deviation over the learn phases added to what it booked RAISES at once; it LOWERS only when the
    newest boot was a loaded one (``loaded_boot``, SOLL 1), by at most LEARN_DOWN_MIB, and never below the highest target of
    the last KEEP_BOOTS clean boots (a rare peak is not learned away between two of its occurrences); never below
    LEARN_FLOOR_MIB. The boot 190b/192 seed when nothing is recorded and the card totals are the rig's; 0 otherwise."""
    if no_auto_card(card):
        return 0, NO_AUTO_NOTE
    arm = arm_tag() if arm is None else norm_arm(str(arm))
    boots = [b for b in (ent.get("boots") or []) if not (boot and str(b.get("boot", "")) == str(boot))]
    clean = [b for b in boots if healthy_boot(b) and b.get("worst") and norm_arm(str(b.get("arm", "") or "")) == arm]
    if not clean:
        # formhp-ledgerratchet-1102: records of this arm exist but none is healthy (every one short or dying): they neither raise nor lower -- the
        # booking of the newest one is kept (it was itself the plan the last healthy evidence gave), not reset to the seed
        _short = [b for b in boots if not b.get("oom") and b.get("worst") and norm_arm(str(b.get("arm", "") or "")) == arm]
        if _short:
            lb = _short[-1]
            return int(lb.get("booked_remainder_mib", 0) or 0), (
                f"boot {lb.get('boot', '?')} served {float(lb.get('serve_s', 0) or 0):.0f} s < {HEALTHY_SERVE_S:.0f} s (or died): neither raises nor "
                f"lowers -> kept {int(lb.get('booked_remainder_mib', 0) or 0)} MiB")
        # boot 230p read "seed formb192" without saying WHY clean boots of other arms went unused: name them (an arm miss is
        # fixable at the launcher, an unmeasured form is not)
        held = sorted({norm_arm(str(b.get("arm", "") or "")) or "(line)" for b in boots if b.get("worst") and not b.get("oom")})
        tail = "" if not held else f" [{len(held)} arm(s) hold clean boots: {', '.join(held)}]"
        if tuple(int(t) for t in totals_mib) == SEED_CARD_TOTALS and int(card) in SEED_REMAINDER_MIB:
            mib, why = SEED_REMAINDER_MIB[int(card)]
            return int(mib), why + tail
        return 0, ("no ledger boot recorded on this form" + (f" and arm {arm!r}" if arm else "")
                   + " yet (first boot measures it)" + tail)
    phases = LEARN_PHASES["host" if role == "host" else "peer"]
    # the newest healthy boot that measured a usable learn phase (formhp-ledgerratchet-1102: short / dying boots and capture samples taken at a
    # first prefill pass neither raise nor lower it)
    usable = [(b, _boot_target(b, phases)) for b in clean]
    usable = [(b, g) for b, g in usable if g is not None]
    if not usable:
        lb = clean[-1]
        return int(lb.get("booked_remainder_mib", 0) or 0), f"boot {lb.get('boot', '?')} measured no learn phase"
    lb, got = usable[-1]
    clean = clean[: clean.index(lb) + 1]
    target, booked, ph, dev = got
    cause = (lb.get("worst_cause") or {}).get(ph) if isinstance(lb.get("worst_cause"), Mapping) else None
    head = (f"measured boot {lb.get('boot', '?')}: worst {ph} deviation {dev:+.0f} MiB over its booked remainder {booked}"
            + (f" [{cause}]" if cause and dev >= 0 else ""))
    if target >= booked:
        return max(LEARN_FLOOR_MIB, int(target)), f"{head} -> {target} MiB"
    if not loaded_boot(lb):
        return booked, (f"{head} -> kept {booked} MiB (target {target}; lowered only after a boot of >= "
                        f"{STEP_DOWN_SERVE_S:.0f} s serve with >= {STEP_DOWN_BUSY_S:.0f} s under load)")
    last = [(b, _boot_target(b, phases)) for b in clean[-KEEP_BOOTS:]]
    keep = max(t[0] for _b, t in last if t is not None)
    # formhp-ledgerdrop-1101 (on the plan; corridor rule 24.10.):
    # when the last KEEP_BOOTS clean boots were ALL loaded and EACH measured below what it booked, the peak that raised the remainder
    # did not recur in three boots -- the remainder goes straight to their highest target instead of LEARN_DOWN_MIB per boot. Measured
    # 01.11. NVFP4 host: one boot (an older revision) raised -256 -> 960 MiB at once (+1195 capture deviation); the next five
    # were over-booked by 725-1429 MiB with a target of 128, yet the remainder fell only 960 -> 832 -> 704 -- 7 expert slots per layer
    # off the 5090 for five boots (bs6 cold lookups 120-138 -> 172-179 per round, bs6 40 -> 43.6 ms).
    confirmed = (len(last) >= KEEP_BOOTS
                 and all(t is not None and loaded_boot(bb) and t[0] < t[1] for bb, t in last))
    if not lowering_on():   # The lowering rule is gone -- the booked remainder stays, only a raise (target >= booked, above) changes it
        return booked, f"{head} -> kept {booked} MiB (the lowering rule is removed)"
    if confirmed:
        new = max(LEARN_FLOOR_MIB, int(max(target, keep)))
        return new, (f"{head} -> {new} MiB (the last {KEEP_BOOTS} clean boots all loaded and all below their booking: straight to "
                     f"their highest target {keep})")
    new = max(LEARN_FLOOR_MIB, int(max(target, keep, booked - LEARN_DOWN_MIB)))
    return new, (f"{head} -> {new} MiB (lowered stepwise; max target of the last {min(KEEP_BOOTS, len(clean))} clean boots "
                 f"{keep})")


# ---------------------------------------------------------------------------------------------------------------------------
# the plan side
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CardBooking:
    """What the plan keeps and books on one card beyond its named posts."""

    card: int
    role: str
    total_mib: int
    user_reserve_mib: int
    oom_step_mib: int
    oom_note: str
    remainder_mib: int
    remainder_note: str
    #: named runtime side items (host): booked as plan posts, MiB
    side_mib: Mapping[str, int] = field(default_factory=dict)

    @property
    def base_floor_mib(self) -> int:
        """User reserve + near-OOM 400, ADDITIVE (review Q1 MUSS 4): a process that takes the reserve -- its purpose -- still
        leaves the near-OOM line free; the same sum the chunk fit (``owed_keep_bytes``) and the staging hard line use."""
        return max(0, int(self.user_reserve_mib)) + NEAR_OOM_MIB

    @property
    def floor_mib(self) -> int:
        return self.base_floor_mib + int(self.oom_step_mib)

    @property
    def budget_mib(self) -> int:
        return int(self.total_mib) - self.floor_mib

    def extra_terms_gib(self) -> Dict[str, float]:
        t = {k: v / 1024.0 for k, v in self.side_mib.items() if v}
        t["ledger remainder"] = self.remainder_mib / 1024.0
        return t

    def runtime_line_mib(self, peak_posts_mib: float = 0.0) -> int:
        """The free line the runtime lenders / stagers leave on this card: the floor + the remainder (unnamed transient
        peaks) + the side items that are free until used (sampling verify, the swap staging's booked room; a stager takes its
        own room below this line) + ``peak_posts_mib``: the plan posts booked at their peak that sit free between peaks
        (review Q1 MUSS 1: host "allocator cache" -- the decode cache the hand-back empties --, peer "runtime: prefill
        sub-chunk transient"; ``CardLedger`` passes them, FULL -- conservative: when they are held, the line double-counts and
        lends less, never more). The KV-AHEAD pool is HELD once it exists: in the use, not in the line."""
        transient = sum(int(v) for k, v in self.side_mib.items() if k in ("sampling verify", "swap staging room"))
        return self.floor_mib + max(0, int(self.remainder_mib)) + transient + int(math.ceil(max(0.0, float(peak_posts_mib))))

    def pool_holdback_mib(self) -> int:
        """What the host's KV / mamba pool sizing must leave free beyond the user reserve (``pool_budget_mib`` deducts the
        reserve itself): the side items + the remainder + the floor above the reserve (near-OOM / OOM step)."""
        return (sum(int(v) for k, v in self.side_mib.items() if k not in (GROUP_PADDING_ITEM, ARENA_ENDS_ITEM, BLOCK_ENDS_ITEM, PRELOAD_ITEM)) + max(0, int(self.remainder_mib))
                + self.floor_mib - int(self.user_reserve_mib))


@dataclass(frozen=True)
class PlanLedger:
    key: str
    cards: Tuple[CardBooking, ...]
    #: what the old plan kept free per card (reserve + corridor), for the line
    old_kept_mib: Tuple[int, ...] = ()

    def card(self, idx: int) -> CardBooking:
        return self.cards[int(idx)]

    def lines(self, slots: Sequence[int] = (), old_slots: Sequence[int] = ()) -> List[str]:
        out = []
        for c in self.cards:
            i = c.card
            side = " + ".join(f"{k} {v}" for k, v in c.side_mib.items())
            kept = self.old_kept_mib[i] if i < len(self.old_kept_mib) else None
            s = (f"{MARK} PLAN card={i} role={c.role} total={c.total_mib} floor={c.floor_mib} (user reserve "
                 f"{c.user_reserve_mib} + near-OOM {NEAR_OOM_MIB} + OOM step {c.oom_step_mib}) corridor=0 remainder="
                 f"{c.remainder_mib} [{c.remainder_note}]" + (f" side={side}" if side else "")
                 + f" runtime_line={c.runtime_line_mib()}")
            if kept is not None:
                s += f" | old kept free {kept} (reserve + corridor 1024)"
            if i < len(slots) and i < len(old_slots):
                s += f" -> slots {old_slots[i]} -> {slots[i]} ({int(slots[i]) - int(old_slots[i]):+d})"
            s += f" | {c.oom_note}"
            out.append(s)
        return out


#: §97 (V5): the copy-ahead's persistent slot pairs (formhp_cold_stream._CA_SLOTS pairs of gu + down for one wave of experts, allocated
#: in the general pool, §93) are held for the length of a prefill round: 253 MiB on the 5090 (3 x 32 experts x 2.64 MiB x 1 pair each), listed in no ARMED side list of 230ek.
CA_SLOTS_ITEM = "copy-ahead slots"
CA_SLOTS_PAIRS = 3     # = formhp_cold_stream.CA_SLOT_PAIRS (GpuStreamColdWave._CA_SLOTS); read from there when the cold stream names it (q6)


def _ca_row_bytes(_cs, _fp) -> int:
    """nemochonk-1219 (q6): the bytes ONE row of a copy-ahead slot pair is booked at = what the allocation takes (``formhp_cold_stream.ca_row_bytes``); a cold stream
    without that function, or one that cannot say (0 / raises): the boot format's slot price (``formhp_plan.expert_layer_bytes``), the booking before q6."""
    fn = getattr(_cs, "ca_row_bytes", None)
    if callable(fn):
        try:
            b = int(fn())
            if b > 0:
                return b
        except Exception:  # noqa: BLE001 -- the slot price rather than no booking
            pass
    return int(_fp.expert_layer_bytes())


def copy_ahead_slots_book_mib(cold_max: Optional[int] = None) -> int:
    """MiB the host's copy-ahead slot pairs hold while a prefill round runs: ``_CA_SLOTS`` pairs x one wave of experts x the boot format's expert-layer bytes (formhp_plan.
    expert_layer_bytes: gu + down of ONE expert on ONE layer). 0 when the copy-ahead is off (``FLLIPER_FORMHP_COPY_AHEAD`` / ``_EST``) or FLLIPER_FORMHP_COPY_AHEAD_SLOT_BOOK=0.
    nemochonk-1219 (q5): ``cold_max`` = the most cold experts a layer can have in this boot -- the pairs are then booked at the rows the allocation itself takes
    (``formhp_cold_stream.ca_pair_rows(0, cold_max)``, the ONE size function of allocation and booking: max(need, min(wave, cold experts)), rounded up to 8). None
    (unknown, every caller before) or a cold stream without that function: one wave, as before.
    nemochonk-1219 (q6): the BYTES a row are the allocation's too -- ``formhp_cold_stream.ca_row_bytes()`` (line experten e20: a pair's rows are rows in the CPU
    tier's form, ``cpu_layer_bytes``; a grouped format holds a 2-byte scale per group there, the card slot 1 byte), not the card slot's price. Device 20.12.:
    "FORMHP-COPYAHEAD SLOTS ON: 3 persistent pairs of 8 rows (81 MiB held ...)" beside this post at 77 -- 4 MiB allocated and not booked (18 at a wave). The rule is
    booked >= allocated (an allocation that did not go through the distributor is the defect). NVFP4 at the seed: both sizes are 2 764 824 B, the Qwen
    post does not move. A cold stream without the function (an older tree): the slot price, as before."""
    try:
        from flliper.srt import formhp_chunk_fit as CF

        if not (CF._switch("FLLIPER_FORMHP_COPY_AHEAD") and CF._switch("FLLIPER_FORMHP_COPY_AHEAD_EST") and CF._switch("FLLIPER_FORMHP_COPY_AHEAD_SLOT_BOOK")):
            return 0
        from flliper.srt import formhp_plan as _fp
        from flliper.srt.layers.moe import formhp_cold_stream as _cs

        rows = int(_cs.DEFAULT_WAVE)
        pair_rows = getattr(_cs, "ca_pair_rows", None)
        if cold_max is not None and callable(pair_rows):
            rows = max(0, min(rows, int(pair_rows(0, max(0, int(cold_max))))))
        pairs = int(getattr(_cs, "CA_SLOT_PAIRS", CA_SLOTS_PAIRS) or CA_SLOTS_PAIRS)
        return int(math.ceil(pairs * rows * _ca_row_bytes(_cs, _fp) / MIB))
    except Exception:  # noqa: BLE001 -- no booking rather than no plan
        return 0


#: formhp-exl3-1121: the EXL3 kernels' persistent work buffers on the host card (expfmt/kernel_impl/exl3_cuda.py: the tier call's
#: scratch, the grouped kernel's buffers, the fixed layers' unpack scratch) -- a named plan post. They were unbooked up to X3A13 and
#: booked with a runtime hold in X3A15, which the ledger counted twice (see exl3_cuda.PLAN_*).
EXL3_BUFFERS_ITEM = "exl3 kernel work buffers"


#: nemochonk-422b-1223: what the zero-copy assist (formhp_zc / formhp_v100_zc) and a V100's streamed prefill share keep on a card of an EXL3 boot. Allocated
#: after the plan, so they are posts of it: unbooked they came out of the last MiB of a 3080 that was down to 237 MiB free once (23.12.).
EXL3_ZC_ITEM = "exl3 zero-copy stage"
#: the workspace of ExLlamaV3's kernels for few rows (exllamav3_ext/quant/exl3_devctx.cuh WORKSPACE_SIZE, allocated by the library itself, past torch, at their first call): DeepSeek-V4.1's plan holds it on the host card
#: wherever they may be asked for (models/deepseek_v41_few_rows.booked_mib -> formhp_construct._measure_posts_ds41)
EXL3_FEW_ROWS_WORKSPACE_MIB = 16
#: and of the kernel after them for rounds of 6 to 12 tokens (models/deepseek_v41_exl3_rows.py): so much for each of two places, the shared expert's and everything else's. More of it lets a product be cut into more slices
EXL3_WIDE_ROWS_WORKSPACE_MIB = 4
#: a second set of DeepSeek-V4.1's recorded rounds, for a start that compares two (models/deepseek_v41_server.ENV_TWO_SETS): as much as the forty of the first set took ("Capture target decode CUDA graph end"),
#: the memory they share counted twice
DS41_TWO_SETS_MIB = 450
EXL3_V100_COLD_ITEM = "exl3 V100 streamed prefill experts"


def exl3_card_posts_mib(v100: bool) -> Dict[str, int]:
    """{item: MiB} of one card ({} for another format / switched off): ``z`` experts of the assist's stage; a V100 also three blobs a streamed expert."""
    out: Dict[str, int] = {}
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_plan as _fp

        if str(getattr(_ef.current(), "name", "")) != "exl3":
            return out
        from flliper.srt.layers.moe import formhp_v100_experts_exl3 as _vx
        from flliper.srt.layers.moe import formhp_v100_zc as _vz
        from flliper.srt.layers.moe import formhp_zc as _zc

        eb = float(_fp.expert_layer_bytes())
        if _zc._env_on("FLLIPER_FORMHP_ZC", True):
            z = _zc._env_int(_vz.ENV_Z, 4) if v100 else _zc._env_int("FLLIPER_FORMHP_ZC_ZMAX", 16)
            out[EXL3_ZC_ITEM] = int(math.ceil(max(1, z) * eb / MIB))
        if v100 and _vx.cold_on():
            out[EXL3_V100_COLD_ITEM] = int(math.ceil(3 * _vx.cold_wave() * eb / MIB))
    except Exception as exc:  # noqa: BLE001 -- named; a post too few rather than no plan
        logger.warning("FORMHP-VRAMLEDGER exl3 card posts not read (%s: %s)", type(exc).__name__, exc)
    return out


#: GGUF experts: what llama.cpp's kernels hold on a card beside the rows. The modules (two ggml types, many variants) and one decode window's buffers a recorded width; a bound read from the code, not measured yet
GGUF_KERNELS_ITEM, GGUF_KERNELS_MIB = "gguf kernels: modules and a decode's buffers", 128
#: .. and on a partner card one call of a prompt's sub-chunk (the host card's is in the pass's own price, ``formhp_plan.tier_transient_excess_bytes``)
GGUF_PASS_ITEM = "gguf kernels: a prompt's sub-chunk beyond the runtime post"
#: .. and on a V100 the experts out of host RAM it stages for a prompt beside the rows its arena lends for them, or instead of them (``formhp_v100_gguf_cold.booked_bytes``)
GGUF_V100_COLD_ITEM = "gguf V100 streamed prefill experts"
#: the name under which a model's runtime posts hold what its own format's kernels take of a sub-chunk (``peer_runtime_items`` of the plan's profile)
SUB_CHUNK_WORD = "prefill sub-chunk transient"
#: on the 5090 where it maps the V100s' arenas (``layers/moe/formhp_card_direct``)
ARENA_TABLES_ITEM = "the driver's tables of the V100s' arenas (FORMHP-CARD-DIRECT)"


def gguf_card_posts_mib(role: str) -> Dict[str, int]:
    """{item: MiB} of one card of a start whose routed experts are GGUF ({} for another format). ``role`` = host | peer (llama.cpp's kernels as this tree compiles them) | v100 (1Cat's library, which cuts a prompt's rows
    into slabs). A call takes memory a routed row, whoever holds the experts, so it does not shrink with them."""
    out: Dict[str, int] = {}
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_model_geometry as _fmg

        if str(getattr(_ef.current(), "name", "")) != "gguf":
            return out
        out[GGUF_KERNELS_ITEM] = GGUF_KERNELS_MIB
        if role == "host":
            return out
        g = _fmg.boot_geometry()
        h, i, k = int(g.hidden), int(g.moe_intermediate), int(g.top_k)
        if role == "v100":
            from flliper.srt.layers.moe import formhp_v100_gguf_cold as _vgc
            from flliper.srt.layers.moe.formhp_v100_experts_gguf import SLAB_TOKENS as rows, prompt_bytes

            # (beside the call: the rows it was sent, copied out of the window, and the sums of the piece before, which live until its own are there. 140 MiB seen, 147 with the way of a card without GGUF-FUSED)
            need = prompt_bytes(h, i, k) + rows * (2 * h + 8 * k) + rows * 4 * h
            if _vgc.takes():
                need += rows * 4 * h                                                 # (.. and of the card's own experts while the streamed ones are computed)
                out[GGUF_V100_COLD_ITEM] = int(math.ceil(_vgc.booked_bytes() / MIB))
        else:
            from flliper.srt.expfmt.formats import gguf as _gg
            from flliper.srt.layers.moe.formhp_exchange import DEFAULT_PREFILL_SUB_CHUNK_ROWS as sub

            # (without GGUF-TILES' types: the fused chain, and a card that has not that ends the start: gguf_fuse.prepare)
            need = _gg.prompt_call_bytes(sub, h, i, k) if _gg.tiles_everywhere() else _gg.fused_transient_bytes(sub, h, i, k) + _gg.first_call_bytes(sub, h, k)
        have = sum(float(m) for n, m, _ph in _model_profile().get("peer_runtime_items") or () if SUB_CHUNK_WORD in str(n))
        out[GGUF_PASS_ITEM] = max(0, int(math.ceil(need / MIB - have)))
    except Exception as exc:  # noqa: BLE001 -- named; a post too few rather than no plan
        logger.warning("FORMHP-VRAMLEDGER gguf card posts not read (%s: %s)", type(exc).__name__, exc)
    return out


#: on a V100 whose process registers the GGUF experts in host RAM (``FLLIPER_FORMHP_COLD_PIN_V100``); and how much of all of them lies there at the most (DeepSeek-V4.1 UD-IQ1_S on five cards: 0.32 and 0.37 in two starts)
RAM_TABLES_ITEM, RAM_PART = "V100 member: the driver's tables of the experts in host RAM", 0.4


def ram_tables_post_mib() -> Dict[str, int]:
    """What a V100's driver keeps on the card for the experts in host RAM its process has registered: 8 B a page of 4 KiB. {} = it registers none, or another form's: those were in the figure that was measured
    (``FLLIPER_FORMHP_PEER_SIDE_MIB``), these were not."""
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_model_geometry as _fmg
        from flliper.srt.expfmt.formats.gguf import boot_types
        from flliper.srt.layers.moe.formhp_peer_cold import pins_share

        f = _ef.current()
        if str(getattr(f, "name", "")) != "gguf" or not pins_share("v100", False):
            return {}
        g = _fmg.boot_geometry()
        n = int(g.num_experts) * sum(int(f.plan_layer_bytes(int(g.hidden), int(g.moe_intermediate), l)) for l in boot_types())
        return {RAM_TABLES_ITEM: int(math.ceil(RAM_PART * n * 8 / 4096 / MIB))}
    except Exception as exc:  # noqa: BLE001 -- named; a post too few rather than no plan
        logger.warning("FORMHP-VRAMLEDGER the tables of the experts a V100 registers not booked (%s: %s)", type(exc).__name__, exc)
        return {}


def arena_tables_post_mib(totals_mib: Sequence[int]) -> Dict[str, int]:
    """The 5090's driver keeps tables for the V100s' arenas it maps (``formhp_card_direct.tables_mib``); {} = it maps none. ``totals_mib`` = of all cards."""
    try:
        from flliper.srt.layers.moe import formhp_card_direct as _cd

        n = _cd.tables_mib(int(t) for i, t in enumerate(totals_mib) if i in _foreign_cards())
        return {ARENA_TABLES_ITEM: int(n)} if n else {}
    except Exception as exc:  # noqa: BLE001 -- named; a post too few rather than no plan
        logger.warning("FORMHP-VRAMLEDGER the tables of the V100s' arenas not booked (%s: %s)", type(exc).__name__, exc)
        return {}


def ram_share_post_mib(seat: int) -> Dict[str, int]:
    """nemochonk-422b-1225 (FORMHP-RAM-SHARE): the stage buffer of partner card ``seat``, as many experts as it may take off the processor a layer. {} = this card takes none. An exact size, so a post of its own also
    beside a measured figure for the card's other posts (``FLLIPER_FORMHP_PEER_SIDE_MIB``), which was measured without it."""
    try:
        from flliper.srt import formhp_plan as _fp
        from flliper.srt.layers.moe import formhp_ram_share as _rs

        if not 0 <= int(seat) < _rs.SEATS or not _rs.wanted():
            return {}
        return {EXL3_ZC_ITEM: int(math.ceil(_rs.most() * float(_fp.expert_layer_bytes()) / MIB))}
    except Exception as exc:  # noqa: BLE001 -- named; a post too few rather than no plan (the buffer is booked when it is made)
        logger.warning("FORMHP-VRAMLEDGER the post of FORMHP-RAM-SHARE not read (%s: %s)", type(exc).__name__, exc)
        return {}


def exl3_work_buffers_book_mib() -> int:
    """MiB the host books for the EXL3 kernels' work buffers: 0 unless the boot's expert format is exl3, or the rest of the model is (its routed experts come from a folder of their own: the dense parts and the
    drafter go on using the buffers)."""
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.layers.moe.gguf_layout import ENV_EXPERTS

        if str(getattr(_ef.current(), "name", "")) != "exl3" and not os.environ.get(ENV_EXPERTS, "").strip():
            return 0
        from flliper.srt.expfmt.kernel_impl import exl3_cuda as _xc

        return int(_xc.host_work_buffers_plan_mib())
    except Exception:  # noqa: BLE001 -- no boot format / no kernel module: no post
        return 0


def has_entry(name: str) -> bool:
    """True when THIS process's armed ledger carries a plan entry ``name`` (a runtime hold of the same bytes must not book them a second time)."""
    led = _CARD["ledger"]
    try:
        return led is not None and any(e.name == name or e.name.endswith(": " + name) for e in led.entries.values())
    except Exception:  # noqa: BLE001
        return False


#: nemochonk-1219 (q1): the prefill pass as a FIXED post of a boot whose chunk room has no lender (no armed K/V ladder: nobody
#: hands expert rows to the pass). The plan leaves the chunk's transient out of the fixed posts since formhp-hostslots-1026
#: because the room lends it; without a lender the pass took VRAM no post held and its uses stood on top of a full book
#: (device 19.12., p5 boot: 126 x "OVERBOOKED ... a hold of 'prefill chunk (FORMHP-CHUNK-FIT need)' made it so", while
#: used_max=30766 of 32607). This module's side only NAMES and SIZES the post (a plan entry, phase 'serve'); that the pass's uses
#: (kept pass pool, the chunk's need) are paid out of it first is the booking's side (line prefill, on this name).
PASS_POST_NAME = "prefill pass (fixed: no lender)"


def _model_profile() -> Dict[str, Any]:
    try:
        from flliper.srt import formhp_plan as _fp

        return _fp.model_profile()
    except Exception:  # noqa: BLE001 -- no profile rather than no plan
        return {}


def room_lender_armed() -> bool:
    """True when this boot has a lender for the chunk room: the K/V ladder's executor (``formhp_kv_elastic.armed``)."""
    try:
        from flliper.srt import formhp_kv_elastic as _ke

        return bool(_ke.armed())
    except Exception:  # noqa: BLE001 -- unreadable: as before (every side post booked)
        return True


#: boots a pass width must have been measured in before its own largest hold alone is its booking
PASS_PEAK_OWN_BOOTS = 10


def pass_peak_mib(rows: int, peaks: Any) -> float:
    """nemochonk-1222 (v100): the MiB a pass of ``rows`` rows is booked at, from the largest holds ever measured by pass width (``peaks``: (width, MiB, boots,
    where)). A width measured in at least :data:`PASS_PEAK_OWN_BOOTS` boots: its own largest hold, and no narrower width books more than it. Any other: the
    upper CONCAVE envelope over all of them -- at least the measurement at a measured width, between two never below the line through them, so one low reading of a
    single boot pulls nothing down; beyond the widest along the last line or in proportion to the rows, whichever is more."""
    known = min((float(p[1]) for p in peaks if int(p[0]) >= int(rows) and int(p[2]) >= PASS_PEAK_OWN_BOOTS), default=math.inf)
    hull: List[Tuple[int, float]] = []
    for r, m in sorted({int(p[0]): float(p[1]) for p in peaks}.items()):
        while len(hull) >= 2 and (hull[-1][1] - hull[-2][1]) * (r - hull[-2][0]) <= (m - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append((r, m))
    if not hull:
        return 0.0
    if len(hull) == 1:
        return min(known, hull[0][1] * max(1.0, rows / float(hull[0][0])))
    i = next((k for k in range(1, len(hull)) if rows <= hull[k][0]), len(hull) - 1)
    (r0, m0), (r1, m1) = hull[i - 1], hull[i]
    v = m0 + (m1 - m0) * (rows - r0) / float(r1 - r0)
    return min(known, max(v, m1 * rows / float(r1)) if rows > hull[-1][0] else v)


def _pass_line_mib(rows: int, prof: Mapping[str, Any]) -> float:
    """ds41-1228: what the passes of earlier starts (profile ``passes_seen``) say of the widest pass a prompt of this start may take -- ``rows`` rows, or ``FLLIPER_FORMHP_PROMPT_ROWS`` where that is more (formhp_piece):
    their own part and what each row added, the line the width of a pass is chosen by (formhp_pass_price). 0.0 = the profile has none, or they say no slope.

    Half as many rows again are not half as much memory again: a DeepSeek-V4.1 pass of 8 192 rows takes 4 161 MiB, one of 12 288 5 245. A post in proportion would be 6 242, and a post for the old width leaves the wide pass no
    room: it was refused, rightly (start 51), or stood on top of the book."""
    seen = prof.get("passes_seen")
    if not seen:
        return 0.0
    from flliper.srt import formhp_pass_price as _pr
    from flliper.srt import formhp_piece as _piece

    ln = _pr._line_of([_pr.Pass(int(r), float(m)) for r, m in seen])
    return ln.high + ln.per * _piece.widest(int(rows)) if ln.known else 0.0


def pass_post_mib(rows: int) -> int:
    """MiB of PASS_POST_NAME for a boot whose passes are ``rows`` rows wide: the profile's measured largest holds (``pass_peaks``, :func:`pass_peak_mib`), the line through the passes it has seen (:func:`_pass_line_mib`:
    up to the widest a prompt may take), or its 4096-row figure times the width; 0 when the model's profile does not book side posts by need, a lender is armed (the room lends), or nothing was measured."""
    prof = _model_profile()
    if not prof.get("side_by_need") or int(rows) <= 0 or room_lender_armed():
        return 0
    peaks = prof.get("pass_peaks")
    own = pass_peak_mib(int(rows), peaks) if peaks else _pass_line_mib(int(rows), prof) or float(prof.get("pass_mib_at_4096") or 0.0) * int(rows) / 4096.0
    if own <= 0.0:
        return 0
    return max(int(math.ceil(own)), _pass_post_asked_mib())


#: nemochonk-422b-1225: a larger pass post than the measured one -- for wider passes. A pass of a long prompt costs 2.0 s whatever its width (the cold experts' way onto the card) and 0.25 s a 1 000 rows
#: (127 passes). What the post holds beyond a pass's need is no idle room: a decode lends it to experts (formhp_lend_rows), a short pass leaves them there, a long prompt takes it back.
PASS_POST_ENV = "FLLIPER_FORMHP_PASS_POST_MIB"


def _pass_post_asked_mib() -> int:
    try:
        return max(0, int(float(os.environ.get(PASS_POST_ENV, "") or 0)))
    except ValueError:
        return 0


_PASS_POST_SAID: set = set()


def _say_pass_post(rows: int, mib: int) -> None:
    """One line per (width, MiB) of a process: the pass post and where it comes from."""
    if (rows, mib) in _PASS_POST_SAID:
        return
    _PASS_POST_SAID.add((rows, mib))
    peaks = _model_profile().get("pass_peaks") or ()
    line = 0.0 if peaks else _pass_line_mib(int(rows), _model_profile())
    logger.info("FORMHP-PASS-POST rows=%d booked %d MiB%s | %s", int(rows), int(mib), f" (the line through the passes seen: {line:.0f} for the widest pass of a prompt)" if line > 0.0 else "",
                ("the largest holds ever measured by pass width: " + " ".join(f"{p[0]}:{p[1]}(n={p[2]})" for p in peaks)) if peaks
                else "the profile's 4096-row figure times the width")


_PASS_HOLD: Dict[str, float] = {"said_mib": 0.0, "over": 0.0, "max_mib": 0.0}


def note_pass_hold(pool_mib: float, outside_mib: float, rows: int, ctx_end: int, prompt_mib: float = 0.0) -> bool:
    """nemochonk-1222: what a finished pass held -- the kept pool behind it and its peak
    outside -- against the booked post. Above it: counted, and each new largest hold named once with what the table must say. -> True when it was above.
    ``prompt_mib`` = the prompt's keys and values in that pool (``formhp_kvstream.arena_in_pool_bytes``): booked apart, by the prompt's length, so the post does not pay for them. A pass above the scheduler's size
    takes seconds: each says what it held."""
    hold = max(0.0, float(pool_mib) - max(0.0, float(prompt_mib))) + max(0.0, float(outside_mib))
    _PASS_HOLD["max_mib"] = max(_PASS_HOLD["max_mib"], hold)
    post = pass_post_booked_mib()
    if post > 0.0:
        from flliper.srt import formhp_piece as _piece

        if _piece.over(int(rows)):
            logger.info("FORMHP-PASS-POST a pass of %d rows up to token %d held %.0f of the %.0f MiB booked (kept pass pool %.0f, of it the prompt's keys and values, booked apart, %.0f; peak outside it %.0f), in %d ranges "
                        "of at most %d rows", int(rows), int(ctx_end), hold, post, float(pool_mib), float(prompt_mib), float(outside_mib), _piece.ranges(int(rows)), _piece.range_rows())
    if post <= 0.0 or hold <= post:
        return False
    _PASS_HOLD["over"] += 1
    if hold > _PASS_HOLD["said_mib"] + 8.0:
        _PASS_HOLD["said_mib"] = hold
        logger.warning("FORMHP-PASS-POST EXCEEDED rows=%d ctx_end=%d hold=%.0f MiB (kept pass pool %.0f, less the prompt's keys and values, booked apart, %.0f + peak outside it %.0f) > "
                       "booked post %.0f MiB by %.0f MiB | %d pass(es) above it in this boot. The post is the largest hold ever measured: this one belongs in the "
                       "model's table (formhp_construct.ML5_POOL_PASS_PEAKS). Nothing is refused for it.", int(rows), int(ctx_end), hold, float(pool_mib), float(prompt_mib),
                       float(outside_mib), post, hold - post, int(_PASS_HOLD["over"]))
    return True


def pass_post_booked_mib() -> float:
    """nemochonk-1219 (q7): MiB of the fixed pass post THIS process's armed ledger books (the plan entry ``PASS_POST_NAME``, serve phase) --
    what a pass may HOLD without standing on top of the book. 0.0: no armed ledger, or the plan books no such post (a boot without a
    model profile, the Qwen rule: the room's lender pays the pass).
    The reader for the width of an UNMEASURED pass (line prefill, p8c): the first pass of a boot is priced by a floor estimate
    (1 792 MiB at 4 096 rows for Mistral Large 5), the post stands at the measured need (1 468) -- raising the post to the estimate
    would put 3 experts a layer on the CPU in the operation (rank plan 20.12.: 1 468 -> 132 slots / 514 of 512 / 0 cold; 1 792 -> 127 /
    509 / 3 cold) and create the cold stream it then had to pay for. So the pass runs as wide as the POST pays until it is measured.
    Not :func:`pass_post_mib` (rows): that is the plan's size function, linear in the rows -- the booked post does not shrink with a
    narrower pass."""
    led = _CARD["ledger"]
    if led is None:
        return 0.0
    try:
        with led._lock:
            return float(led._pass_post_locked())
    except Exception:  # noqa: BLE001 -- a reader: no post rather than no pass
        return 0.0


def host_side_items_mib(ahead_pool_mib: Optional[int] = None, cold_possible: Optional[bool] = None, pass_rows: int = 0,
                        cold_max: Optional[int] = None) -> Dict[str, int]:
    """The host's named runtime items the corridor carried (boot 190b): KV-AHEAD stream pool, swap staging room, sampling
    verify. MiB, from their own sizing functions (geometry / switches), the AHEAD pool from the store or the 190b seed.
    nemochonk-1219 (q1), only under a model profile with ``side_by_need``: the KV-AHEAD pool is booked with an armed K/V
    ladder (it is the ladder's), the copy-ahead slots unless ``cold_possible`` is False (no ladder and a plan without a cold
    expert: the cold stream moves nothing), and the prefill pass of ``pass_rows`` rows is a fixed post when nobody lends.
    (q2) A profile with ``copy_ahead`` False books no copy-ahead slots at all (the copy-ahead cannot run for that model)."""
    by_need = bool(_model_profile().get("side_by_need"))
    lender = room_lender_armed() if by_need else True
    out: Dict[str, int] = {}
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        out["swap staging room"] = int(SC.swap_stage_book_mib())
    except Exception:  # noqa: BLE001
        out["swap staging room"] = 256
    try:
        from flliper.srt import formhp_chunk_fit as CF

        v = int(CF.decode_verify_bytes()) // MIB
        if v <= 0 and CF._switch("FLLIPER_FORMHP_HANDBACK_KEEP_VERIFY"):
            v = 136  # the geometry is registered by the host scheduler after the plan: 6 seats x 8 rows x 248320 x 4 B x 3
        out["sampling verify"] = v
    except Exception:  # noqa: BLE001
        out["sampling verify"] = 136
    if lender:
        out["kv-ahead pool"] = int(SEED_AHEAD_POOL_MIB if ahead_pool_mib is None else ahead_pool_mib)
    # (q5) the pairs at the size their allocation takes: under such a profile WITHOUT a lender the most cold experts of a layer is what the plan places
    # (``cold_max``); with an armed ladder a layer can hold a whole wave of cold experts at any time -- one wave, like every boot without a profile
    ca = copy_ahead_slots_book_mib(cold_max if (by_need and not lender) else None)
    # nemochonk-1219 (q2): a model whose profile says the copy-ahead cannot run (``copy_ahead`` False: the estimator finds no router,
    # FORMHP-COPYAHEAD GATE closed reason=no_router) holds no slot pair -- nothing to book. Should it run after all, its pairs book
    # themselves as the hold 'ca pool' (formhp_cold_stream._ca_book: no plan entry of this name), never unbooked.
    if ca > 0 and (lender or cold_possible is not False) and _model_profile().get("copy_ahead", True) is not False:
        out[CA_SLOTS_ITEM] = ca       # §97: held for the length of a prefill round, booked beside the kv-ahead pool
    if by_need and not lender:
        pm = pass_post_mib(pass_rows)
        if pm > 0:
            out[PASS_POST_NAME] = pm
            _say_pass_post(int(pass_rows), pm)
    xb = exl3_work_buffers_book_mib()
    if xb > 0:
        out.update(exl3_card_posts_mib(False))
        out[EXL3_BUFFERS_ITEM] = xb   # formhp-exl3-1121: the EXL3 kernels' persistent work buffers (a resident post once allocated)
    out.update(gguf_card_posts_mib("host"))
    pad = group_padding_book_mib()
    if pad:
        out[GROUP_PADDING_ITEM] = pad
    ends = arena_ends_book_mib()
    if ends:
        out[ARENA_ENDS_ITEM] = ends
    rl = pf_relief_block_book_mib()
    if rl > 0:
        out[PF_RELIEF_ITEM] = rl      # formhp-pfrelief-1121: allocated at the first relieved prefill window, kept for the process
    return out


#: formhp-pfrelief-1121: the host card's block the relieved experts of a slow-link seat are streamed into (formhp_pf_relief.MarlinLander)
PF_RELIEF_ITEM = "prefill relief block"


def pf_relief_block_book_mib() -> int:
    """MiB of the prefill relief block (``FLLIPER_FORMHP_PF_RELIEF_WAVE`` slots x the boot format's expert-layer bytes); 0 = FLLIPER_FORMHP_PF_RELIEF=off."""
    try:
        from flliper.srt.layers.moe import formhp_pf_relief as _pr

        return int(_pr.block_book_mib())
    except Exception:  # noqa: BLE001 -- no booking rather than no plan
        return 0


#: formhp-reviewm-1031 (M3): the host card's named post for ``group_alloc``'s padding (a RESIDENT post: it is allocated at load,
#: so it is booked like the experts and never held back again from the pool sizing -- see ``CardBooking.pool_holdback_mib``)
GROUP_PADDING_ITEM = "kv group padding"


def group_padding_book_mib() -> int:
    """MiB the host's grouped small-field arenas (``formhp_kv_elastic.group_alloc``: every small per-expert field on its own
    granule, the allocation rounded to 2 MiB) hold beyond their payload, over every MoE layer, computed from
    ``group_layout`` of the boot's format at the boot geometry (``formhp_kv_elastic.group_padding_for``) -- 0 = no grouped arena
    (NVFP4 / INT4 sym, knob ``FLLIPER_FORMHP_KV_GROUP=0``). Rounded UP to whole MiB. One log line with the amount."""
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_kv_elastic as _fke
        from flliper.srt import formhp_model_geometry as _fmg

        fmt = _ef.current()
        r = _fke.group_padding_for(getattr(fmt, "descriptor", None), _fmg.boot_geometry())
    except Exception as exc:  # noqa: BLE001 -- no padding term rather than no plan; named
        logger.warning("%s FORMHP-GROUP-PADDING not computed (%s: %s): booked 0 MiB", MARK, type(exc).__name__, exc)
        return 0
    if not r:
        return 0
    mib = int(math.ceil(int(r["padding_bytes"]) / MIB))
    logger.info("%s FORMHP-GROUP-PADDING booked_mib=%d (padding %d B = %d B per layer x %d layers; allocation %d B per layer for %d B "
                "payload; granule %d B; fields %s) -- booked on the host card as '%s'", MARK, mib, int(r["padding_bytes"]),
                int(r["per_layer_padding_bytes"]), int(r["layers"]), int(r["per_layer_alloc_bytes"]),
                int(r["per_layer_payload_bytes"]), int(r["granule"]), ",".join(r["fields"]), GROUP_PADDING_ITEM)
    return mib


#: ds41-1230 (FORMHP-ARENA-ENDS): the host card's post for what its expert arena in torch keeps mapped beyond the rows (formhp_kv_elastic.arena_ends_for). There from the load on, as the padding above
ARENA_ENDS_ITEM = "expert rows: the 2 MiB pieces begun and left at the ends of their fields"
#: the start's own figure lies this far from the plan's before it is said aloud: the plan has it by its rows, or up to some 50 more
ARENA_ENDS_TOL_MIB = 64.0


def arena_ends_book_mib() -> int:
    """MiB of :data:`ARENA_ENDS_ITEM` for the boot's format and geometry, 0 = this arena has none, or one with a post of its own (FORMHP-LEND-VMM). By the granule and the lengths of the fields, no figure of a card's."""
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_kv_elastic as _fke
        from flliper.srt import formhp_model_geometry as _fmg

        r = _fke.arena_ends_for(getattr(_ef.current(), "descriptor", None), _fmg.boot_geometry())
    except Exception as exc:  # noqa: BLE001 -- no term rather than no plan; named
        logger.warning("%s FORMHP-ARENA-ENDS not computed (%s: %s): booked 0 MiB", MARK, type(exc).__name__, exc)
        return 0
    if not r:
        return 0
    mib = int(math.ceil(int(r["bytes"]) / MIB))
    logger.info("%s FORMHP-ARENA-ENDS booked_mib=%d (%d layers x %d fields: %.0f in the pieces their last rows end in, %.0f in the last piece of each, which is never unmapped; pieces of %d B) -- booked on the host card as '%s'",
                MARK, mib, int(r["layers"]), int(r["fields"]), int(r["begun"]) / MIB, int(r["last"]) / MIB, int(r["granule"]), ARENA_ENDS_ITEM)
    return mib


def note_arena_ends(nbytes: int) -> Optional[float]:
    """The arena stands and maps ``nbytes`` more than its rows: this start's figure takes the place of the plan's mean. -> MiB booked, None = this card has no such post."""
    led = _CARD["ledger"]
    was = None if led is None else led.entries.get(ARENA_ENDS_ITEM)
    if was is None:
        return None
    mib = max(0.0, float(nbytes) / MIB)
    led.book(ARENA_ENDS_ITEM, mib, was.phase, "what the arena maps beyond its rows, read where it stands")
    log = logger.info if abs(mib - float(was.mib)) <= ARENA_ENDS_TOL_MIB else logger.warning
    log("%s FORMHP-ARENA-ENDS mapped %.1f MiB beyond the rows, the plan had %.0f: booked as mapped%s", MARK, mib, float(was.mib),
        "" if log == logger.info else " (further apart than the rows of the layers explain: a field stayed whole, FORMHP-KVELASTIC FIELDS says which, or one has another size than the plan thinks)")
    return mib


def plan_ledger(*, key: str, totals_mib: Sequence[int], user_reserve_mib: Sequence[int], roles: Sequence[str],
                path: Optional[str] = None, boot: str = "", names: Optional[Sequence[str]] = None, peer_ladder_rungs: int = 0,
                cold_possible: Optional[bool] = None, pass_rows: int = 0, cold_max: Optional[int] = None, arena_ends_mib: Optional[int] = None) -> PlanLedger:
    """The per-card booking of the plan (pure: reads the store, writes nothing). ``arena_ends_mib``: :data:`ARENA_ENDS_ITEM` by the rows of a plan made before, in the place of the mean. ``peer_ladder_rungs``: the decode graphs the peers capture (formhp_construct.peer_ladder_rungs_for) -- the V100 WORLD MEMBERS'
    cards book their measured graph cost beyond the peer seed as named posts (LA12l: formhp_plan.v100_rank_graph_extra_mib)."""
    data = load_store(path)
    cards = []
    for i, (tot, res, role) in enumerate(zip(totals_mib, user_reserve_mib, roles)):
        ent = card_entry(key, i, data=data)
        step, step_note = oom_step_for_plan(ent, boot, card=i, totals_mib=totals_mib, name=(names[i] if names is not None and i < len(names) else None))
        rem, rem_note = remainder_for_plan(ent, role, i, totals_mib, boot)
        side = {}
        if role == "host":
            ahead = ent.get("ahead_pool_mib")
            side = host_side_items_mib(None if ahead is None else int(ahead), cold_possible=cold_possible, pass_rows=int(pass_rows or 0),
                                       cold_max=cold_max)
            if arena_ends_mib and side.get(ARENA_ENDS_ITEM):
                side[ARENA_ENDS_ITEM] = int(arena_ends_mib)
            side.update(arena_tables_post_mib(totals_mib))
            # nemochonk-1221 (k40): the last boot's measured posts of this form (the boot re-books them with its own reading)
            if measured_posts_on():
                for item, skey in MEASURED_STORE_KEYS.items():
                    if item == TAGPOOL_ITEM and _weights_have_no_pool():
                        continue   # FORMHP-WEIGHTS-POOL: what an earlier start measured in pools this one does not make. The figure stays in the store: a build with the pool reads it again
                    v = ent.get(skey)
                    if v is not None and float(v) > 0.0:
                        side[item] = int(math.ceil(float(v)))
        elif int(i) in _foreign_cards():
            try:   # LA12l: the member's graph pools are BOOKED (the card's plan = its demand), not found as an OOM
                from flliper.srt import formhp_plan as _fp

                side = {k: int(v) for k, v in _fp.v100_member_posts_mib((names[i] if names is not None and i < len(names) else None), int(peer_ladder_rungs or 0), int(tot)).items() if v}
            except Exception:  # noqa: BLE001 -- no extra post rather than no plan (named by the plan line: the card then books the peer seeds only)
                side = {}
        elif role == "peer":
            # nemochonk-1220 (v17): a Marlin PARTNER card's prefill relief block where its runtime post holds no cold ring (a model profile's own peer items):
            # allocated at the card's first relieved window and kept -- device (B''') 03cdc8f5e1 TP1 +306 MiB, then every prefill chunk one row
            try:
                from flliper.srt import formhp_plan as _fp
                from flliper.srt import formhp_topology as _topo_r

                try:
                    _rcards = _topo_r.peer_cards_from_env(max(0, len(tuple(totals_mib)) - 1))
                except Exception:  # noqa: BLE001 -- the form's cards not readable: booked (not known)
                    _rcards = None
                _rmib, _rwhy = _fp.peer_relief_block_mib(_rcards, seat=int(i) - 1)
                if _rmib > 0:
                    side = {_fp.PEER_RELIEF_ITEM: int(math.ceil(_rmib))}
                side = {**(side or {}), **exl3_card_posts_mib(False)}
                _meas = _fp.peer_side_measured_mib("peer")
                if _meas is not None:
                    from flliper.srt.formhp_partner_lend import stage_post_mib

                    side = {_fp.PEER_SIDE_MEASURED_ITEM: int(_meas), **stage_post_mib(False)}
                side = {**side, **ram_share_post_mib(int(i) - 1), **gguf_card_posts_mib("peer")}
                _less = _fp.peer_window_saving_mib()         # (every figure above was taken with a window as long as the host's)
                if _less > 0:
                    side[_fp.PEER_WINDOW_ITEM] = -_less
            except Exception:  # noqa: BLE001 -- no extra post rather than no plan
                side = {}
        cards.append(CardBooking(card=i, role=role, total_mib=int(tot), user_reserve_mib=max(0, int(res)),
                                 oom_step_mib=step, oom_note=step_note, remainder_mib=int(rem), remainder_note=rem_note,
                                 side_mib=side))
    old = tuple(max(0, int(r)) + 1024 for r in user_reserve_mib)
    return PlanLedger(key=key, cards=tuple(cards), old_kept_mib=old)


# process state: the plan this process booted with (every rank solves the same plan)
_PLAN: Dict[str, Any] = {"ledger": None}


def set_plan(pl: Optional[PlanLedger]) -> None:
    _PLAN["ledger"] = pl


def plan() -> Optional[PlanLedger]:
    return _PLAN["ledger"]


# ---------------------------------------------------------------------------------------------------------------------------
# the runtime ledger of one card
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass
class Entry:
    name: str
    mib: float
    phase: str = "serve"
    source: str = ""


class _TorchMem:
    """The device readers (one raw stats call; injectable for the tests). ``device`` is resolved to an index and the NVML UUID
    is cached when the ledger arms (main thread): the background thread has its own CUDA current device (0), and NVML's
    ``current_device_uuid`` enumerates every card (formb86 py-spy) -- neither may be asked from there."""

    def __init__(self, device: Any = None, uuid: Optional[str] = None) -> None:
        self.device = device
        self.uuid = uuid

    def _idx(self) -> int:
        import torch

        d = self.device
        if d is None:
            return int(torch.cuda.current_device())
        return int(getattr(d, "index", d) if getattr(d, "index", d) is not None else torch.cuda.current_device())

    def pin(self) -> "_TorchMem":
        """Resolve the device index and the NVML UUID now (the arming thread); best effort."""
        try:
            self.device = self._idx()
        except Exception:  # noqa: BLE001 -- no CUDA: the readers fail later and the instrument skips
            pass
        if self.uuid is None:
            try:
                from flliper.srt.registry import nvml as N

                self.uuid = N.current_device_uuid() or ""
            except Exception:  # noqa: BLE001
                self.uuid = ""
        return self

    def free_total(self) -> Tuple[int, int]:
        import torch

        f, t = torch.cuda.mem_get_info(self._idx())
        return int(f), int(t)

    def nvml(self) -> Optional[Dict[str, float]]:
        """The card as NVML sees it (self-test phases + the background refresh, never per round): ``used_mib`` (v1 used:
        processes + the driver's reservation), ``proc_mib`` (this pid's bytes) and ``others_mib`` (every other process's;
        None in a pid namespace NVML does not share)."""
        from flliper.srt.registry import nvml as N

        uuid = self.uuid if self.uuid is not None else N.current_device_uuid()
        if not uuid:
            return None
        mi = N.memory_info_for_uuid(uuid)
        out: Dict[str, float] = {"used_mib": mi.used_bytes / MIB, "total_mib": mi.total_bytes / MIB}
        try:
            procs = N.process_bytes_on_uuid(uuid)
            mine = procs.get(os.getpid())
            out["proc_mib"] = None if mine is None else mine / MIB
            out["others_mib"] = sum(v for k, v in procs.items() if k != os.getpid()) / MIB if mine is not None else None
        except Exception:  # noqa: BLE001
            pass
        return out

    def stats(self) -> Tuple[int, int, int]:
        """(allocated, reserved, max_reserved since the last sample) bytes."""
        import torch

        st = torch._C._cuda_memoryStats(self._idx())
        return (int(st["allocated_bytes"]["all"]["current"]), int(st["reserved_bytes"]["all"]["current"]),
                int(st["reserved_bytes"]["all"]["peak"]))


@dataclass
class Sample:
    t: float
    free: int
    total: int
    allocated: int
    reserved: int
    peak_reserved: int
    #: formhp-pfpartial-1031: bytes the reserved peak may NOT be charged at today's free VRAM -- non-torch bytes (expert arena
    #: rows / KV pages, VMM) that were mapped since the last reading without a window close (see ``CardLedger._sample``)
    peak_credit: int = 0

    def used_mib(self, nvml_total_mib: int, peak: bool = False) -> float:
        free = self.free - (max(0, self.peak_reserved - self.reserved - self.peak_credit) if peak else 0)
        return float(nvml_total_mib) - free / MIB


# ---------------------------------------------------------------------------------------------------------------------------
# the background thread (review Q1 MUSS 5 / SOLL 5): store writes + the watch's evaluation, never in the forward path
# ---------------------------------------------------------------------------------------------------------------------------
_IO: Dict[str, Any] = {"ex": None, "lock": threading.Lock()}


def _io_executor() -> Any:
    """One worker per process (stdlib ``concurrent.futures.ThreadPoolExecutor``, max_workers=1: the tasks run in order)."""
    with _IO["lock"]:
        if _IO["ex"] is None:
            from concurrent.futures import ThreadPoolExecutor

            _IO["ex"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="formhp-vramledger")
        return _IO["ex"]


#: formhp-ledgerlive-1110 (V159): the credit entry's name -- the plan books the seat-scaled posts (the K/V ring, the GDN hot zone) for the configured seat cap; this
#: NEGATIVE entry (phase ``pools``, where those posts become real) takes back what the UNMAPPED seat pairs do not hold. ``formhp_vram_haus.post_kind`` files it under ``kv``
#: ("state"), next to the posts it offsets.
SEAT_ZONE_NAME = "seat state zones (credit unmapped / surcharge mapped, formhp-ledgerlive-1110)"
#: the capture window's scope: the hot-zone pairs the boot's graph capture maps for its warm-ups, booked before they are mapped and dropped after they are given back
SEAT_CAPTURE_SCOPE = "seat zones mapped for the graph capture (formhp-ledgerlive-1110)"
SEAT_FE = "ledger-live"


def seat_live_enabled() -> bool:
    """FLLIPER_FORMHP_VRAMLEDGER_SEAT_LIVE (default ON); 0 = the seat-scaled posts stay booked at the configured cap as before."""
    return _switch_on("FLLIPER_FORMHP_VRAMLEDGER_SEAT_LIVE")


@dataclass
class SeatZones:
    """formhp-ledgerlive-1110: the seat pairs of the host card as the LEDGER books them. ``pairs`` seat pairs (``step`` seats each, ``formhp_seats.ZonePlan``);
    one pair holds ``gdn_pair_mib`` of GDN hot-zone SSM ids and ``ring_pair_mib`` of K/V ring, both PRICED BY THE PLAN (the same bytes the plan's ``gdn+spec`` /
    ``kv`` posts carry for the configured cap, divided by the pairs) -- the credit never exceeds what the plan itself booked for those pairs. ``mapped`` = the pairs
    that hold pages now (or are booked to get them: a map job's pairs are added at its SUBMIT, before the pages exist). ``phys_pair_mib`` (the seat runtime's measured
    MiB per pair, set at the engage) caps the credit per pair when the runtime holds LESS than the plan priced, so a pair is never credited for bytes it did not free."""

    pairs: int
    step: int
    cap_seats: int
    floor_seats: int
    gdn_pair_mib: float
    ring_pair_mib: float
    mapped: set = field(default_factory=set)
    phys_pair_mib: Optional[float] = None
    #: the runtime's measured K/V ring MiB per seat (``SeatRuntime.per_seat_parts['ring']``): the floor seats' ring is mapped from the boot, priced by the plan below it
    phys_ring_seat_mib: Optional[float] = None
    note: str = ""
    #: a pair's rows of the check in one piece, as the plan books them for the cap: they stand whole until the engage (the recordings of the start use them) and follow the seats behind it
    row_pair_mib: float = 0.0

    def plan_pair_mib(self) -> float:
        return float(self.gdn_pair_mib) + float(self.ring_pair_mib) + (float(self.row_pair_mib) if self.phys_pair_mib is not None else 0.0)

    def pair_mib(self) -> float:
        """The CREDIT per unmapped pair: at most min(plan, physics) -- a pair is never credited for bytes it does not free."""
        plan = self.plan_pair_mib()
        return plan if self.phys_pair_mib is None else min(plan, max(0.0, float(self.phys_pair_mib)))

    def book_pair_mib(self) -> float:
        """The BOOKING per mapped pair: at most max(plan, physics) -- the runtime's measured pair (``per_pair_mib[0]``, the one price the Hauptverteiler books), not below the plan."""
        plan = self.plan_pair_mib()
        return plan if self.phys_pair_mib is None else max(plan, float(self.phys_pair_mib))

    def n_mapped(self) -> int:
        return len(set(int(p) for p in self.mapped if 0 <= int(p) < int(self.pairs)))

    def unmapped(self) -> int:
        return max(0, int(self.pairs) - self.n_mapped())

    def credit_mib(self) -> float:
        return self.pair_mib() * self.unmapped()

    def surcharge_mib(self) -> float:
        """What the measured price adds over the plan's: every mapped pair (measured - plan) + the floor seats' ring (the arenas are born with their chunks)."""
        extra = (self.book_pair_mib() - self.plan_pair_mib()) * self.n_mapped()
        if self.phys_ring_seat_mib is not None and float(self.ring_pair_mib) > 0 and int(self.step) > 0:
            extra += max(0.0, float(self.phys_ring_seat_mib) - float(self.ring_pair_mib) / float(self.step)) * int(self.floor_seats)
        return extra

    def net_mib(self) -> float:
        """The entry's value: + surcharge (measured above plan, mapped pairs) - credit (unmapped pairs)."""
        return self.surcharge_mib() - self.credit_mib()

    def seats_mapped(self) -> int:
        return min(int(self.cap_seats), int(self.floor_seats) + (int(self.pairs) - self.unmapped()) * int(self.step))


# formhp-landbook-1111 (review 3): PULL hooks. A transient whose post lives only as long as a buffer class (the device collect's landing book) cannot always
# lower its own post at the free that emptied it (the next chunk is ms away; a clock thread is wrong). Instead the reader asks: before ``hard_room_mib`` /
# ``lendable_mib`` compute, every registered hook may settle its post (an EMPTY book drops its post). Held weakly; called OUTSIDE the ledger's lock (a hook calls
# ``hold`` itself); an exception in a hook is swallowed. Event driven: it runs exactly when somebody is about to read the number.
_PULLS: List[Any] = []


def register_pull(fn: Any) -> None:
    """Register ``fn()`` (a bound method or function) to run before the ledger's room readers compute. Weak: a dead owner drops out by itself."""
    try:
        ref = weakref.WeakMethod(fn) if hasattr(fn, "__self__") else weakref.ref(fn)
    except TypeError:
        return
    _PULLS.append(ref)


def _run_pulls() -> None:
    if not _PULLS:
        return
    for ref in list(_PULLS):
        fn = ref()
        if fn is None:
            try:
                _PULLS.remove(ref)
            except ValueError:
                pass
            continue
        try:
            fn()
        except Exception:  # noqa: BLE001 -- an instrument; the reader goes on
            pass


class ScopeOverFreeError(RuntimeError):
    """formhp-verein-1111: a scope asked for more MiB than the card has free -- the Hauptverteiler refuses it BY NAME
    before anything allocates (nothing runs past the distributor). The caller catches it and does not allocate (the
    capture stops, the probe falls back); it is never a silent pass that dies later in cuMemCreate / torch."""


class ScopeUnreadableError(RuntimeError):
    """formhp-verein-1111 (review A-Lesefehler): the card's free value could not be read at the event. The scope is REFUSED
    by name (not a silent pass) and the caller takes its fallback path. Unreadable is never treated as 'fits'."""


class CardLedger:
    """The booked VRAM of ONE card, as seen by the rank on it."""

    #: serve-time posts that are booked at their peak but sit free between peaks (the hand-back's empty_cache returns the
    #: decode cache to the driver; verify / staging / remainder only exist while in use) -- the BRACH accounting
    _PEAK_POSTS = ("allocator cache", "sampling verify", "swap staging room", "ledger remainder", "hc mix transient",
                   "ple conv transient", "runtime: prefill sub-chunk transient", "runtime: cold ring", PASS_POST_NAME)
    #: nemochonk-1220 (v100): posts booked BEFORE their first use -- the shared decode capture pool (recorded lazily after READY),
    #: the mamba COW copy chunk (per copy), the DFlash selacc sweep (the warm phases record it and re-book the measurement under this name): at a
    #: self-test before that use they sit free like a peak post (the serve self-test runs before the warm phases)
    _FIRST_USE_POSTS = ("runtime: decode capture pool (selacc / commit graphs)", "runtime: mamba COW copy chunk (bounded intermediate)",
                        "selacc-sweep-graphs")
    #: review Q1 MUSS 1: the peak posts the RUNTIME LINE holds (beyond the side items + remainder the booking holds itself):
    #: the lenders / stagers read free + allocator cache as room, and exactly these posts are in that room between peaks
    _LINE_PEAK_POSTS = {"host": ("allocator cache",), "peer": ("runtime: prefill sub-chunk transient",)}

    def __init__(self, *, card: int, role: str, rank: int, nvml_total_mib: int, booking: CardBooking, key: str = "",
                 boot: str = "", mem: Any = None, clock: Callable[[], float] = time.monotonic,
                 path: Optional[str] = None, async_io: bool = True, async_eval: bool = False,
                 arm: Optional[str] = None, rev: Optional[str] = None,
                 totals_mib: Optional[Sequence[int]] = None) -> None:
        self.card, self.role, self.rank = int(card), str(role), int(rank)
        self.nvml_total_mib = int(nvml_total_mib)
        self.booking = booking
        # the store path is fixed for the ledger's life (a write on the background thread never follows a later env change)
        self.key, self.boot, self.path = key, boot, (path or store_path())
        self.arm = arm_tag() if arm is None else str(arm)
        self.rev = rev_tag() if rev is None else str(rev)
        self.totals_mib = None if totals_mib is None else tuple(int(t) for t in totals_mib)
        self.mem = mem if mem is not None else _TorchMem()
        self.clock = clock
        self.entries: Dict[str, Entry] = {}
        self.seat_zones: Optional[SeatZones] = None   # formhp-ledgerlive-1110
        self.scopes: Dict[str, float] = {}
        #: A-doppelt bookkeeping: per scope-name the OPEN instances [mib, avail_mib_at_open or None]. scope() subtracts
        #: only the still-UNALLOCATED share of each instance from committed: allocated bytes already sit in the live
        #: avail reading, subtracting them again would refuse a second scope despite free VRAM (against the
        #: 1-GB rule -- only physical impossibility is hard, and that stands in the live avail anyway). Names written
        #: without an instance entry (hold(), seat_capture_open()) count with their full v, conservatively as before.
        self._scope_inst: Dict[str, List[List[Optional[float]]]] = {}
        self.lent: set = set()
        self.opportunistic: set = set()
        #: nemochonk-1221 (k46j): holds whose bytes are RESERVED already -- outside the live avail (``_scope_avail_mib``: driver-free + the general
        #: cache minus the kept pools' pinned share, the private pools not at all). The book counts them (booked_mib), a live decision
        #: (``scope``) must not take them off the avail a second time (device 21.12.: "vision lease: encode work 650 MiB > 296 MiB frei
        #: (avail=3482 MiB ..., davon 3186 MiB in offenen Posten)" -- the 3186 were the kept pass pool, reserved, outside the 3482)
        self.reserved_holds: set = set()
        self._lock = threading.Lock()
        #: nemochonk-1219 (p6): (MiB, scope) -- the part of the decided pass's chunk hold that the lent use ``scope`` books already (pass_net)
        self._pass_net: Tuple[float, str] = (0.0, "")
        self._rows_room = 0.0                 # ds41-1228 (:meth:`rows_room`): MiB the lend has measured for its rows
        #: nemochonk-1222: (MiB, scope) -- the part of the decided pass's chunk hold that the expert LEND gives back for this very pass (lend_net)
        self._lend_net: Tuple[float, str] = (0.0, "")
        self.tol = tol_mib()
        self.watch_s = watch_s()
        self.async_io = bool(async_io)
        self.async_eval = bool(async_eval)
        self._futs: List[Any] = []
        self._eval_pending = False
        self._last_watch = -1e18
        self._last_phase_sample: Optional[Sample] = None
        self._last_phase = "init"
        #: nemochonk-1221 (k40): the init sample (the base of the measured outside-torch post) and the measured posts' latest readings (MiB)
        self._init_sample: Optional[Sample] = None
        self.measured_posts: Dict[str, float] = {}
        self.worst: Dict[str, float] = {}
        #: formhp-ledgerratchet-1102: the capture sample is a post-capture reading (True) or was taken at a first prefill pass (False; None = no capture
        #: sample yet), and the allocation named for each phase's worst deviation
        self.capture_idle: Optional[bool] = None
        #: §99 (Fix 5 of vram-budget-5090-1106.md): the capture sample was taken at a prefill pass and not learned -- it is taken again at the first IDLE decode round
        #: (no prefill scope open, no pass standing) against the sample of the phase before the capture
        self._cg_pending: Optional[Sample] = None
        self.cause: Dict[str, str] = {}
        self._said: Dict[str, Tuple[Any, ...]] = {}
        self.min_margin_mib: Optional[float] = None
        self.serve_t0: Optional[float] = None
        self.busy_s = 0.0
        self._prev_load_t: Optional[float] = None
        self.peer_busy = str(_env("FLLIPER_FORMHP_VRAMLEDGER_PEER_BUSY", "1")).strip().lower() not in ("0", "false", "off", "no")
        self._prev_sample_t: Optional[float] = None
        # OOM (review Q1 MUSS 3): at most one step per boot; a caught one is rescinded after the grace
        self.oom = False
        self.ooms = 0
        self.oom_caught_n = 0
        self.near_oom_n = 0   # formhp-oomstep-1112: every serve sample whose CUDA free at the peak was below NEAR_OOM_MIB (the NEAR-OOM line itself is throttled; this is the count)
        self._step: Optional[Dict[str, Any]] = None  # {"old", "new", "t", "caught", "rescinded"}
        self._rescind_due: Optional[float] = None
        # other processes on the card (review Q1 SOLL 2)
        self.others_mib: Optional[float] = None
        self.others_t = -1e18
        self.others_max_mib = 0.0
        self.learn_paused = 0
        self._recorded_t = -1e18
        self._others_refresh_t = -1e18
        self._last_pk: Optional[int] = None
        #: formhp-pfpartial-1031 PEAK WINDOW: non-torch bytes (total - free - reserved) at the last reading, the lock of the
        #: reading's peak bookkeeping (the window close runs on the thread that maps), and the closed window's worst reading
        self._last_out: Optional[int] = None
        #: peaks that never stood beside what is on the card now (:meth:`_sample`)
        self.peaks_elsewhere = 0
        self._pk_lock = threading.Lock()
        self._cache_rest_t = -1e18  # formhp-paketr-1103: when the cache rest was last measured
        self.cache_rest_mib = 0.0
        self._carry: Optional[Tuple[Sample, float, float, str, Dict[str, float], float]] = None   # (396) + the alias-held MiB of the close
        self.window_closes = 0
        self.unhooked_out_mib = 0.0
        self.lines: List[str] = []  # the tests read them

    # -- booking ------------------------------------------------------------------------------------------------------------
    def book(self, name: str, mib: float, phase: str = "serve", source: str = "") -> None:
        if phase not in _PHASE_IDX:
            raise ValueError(f"{MARK}: unknown booking phase {phase!r} (one of {PHASES})")
        with self._lock:
            self.entries[name] = Entry(name, float(mib), phase, source)

    def release(self, name: str) -> None:
        with self._lock:
            self.entries.pop(name, None)

    def _scope_avail_mib(self, name: str) -> Optional[float]:
        """formhp-verein-1111 (review scope-Auflagen): the MiB a scope may take = driver-free + the GENERAL allocator cache
        (general_cache_bytes - pool_book_bytes, the SAME figure ChunkFit.decide / _ring_room_bytes use) MINUS the HARD line
        (near-OOM 400 + user reserve + OOM step), NOT the 1-GB plan line. A post that fits from the cache is not refused.
        A5.4: the Mapper is imported DIRECTLY (not sys.modules.get). A-Peer: every rank reads its OWN device -- frei(0),
        the process's own cuda ordinal (host AND peer), not self.card -> NVML. None = unreadable -> the caller REFUSES by
        name (ScopeUnreadableError), never a silent pass. Never raises."""
        try:
            from flliper.srt import formhp_vram_mapper as _vm   # A5.4: direct import, the ONE read Stelle
            from flliper.srt import formhp_chunk_fit as _cf
            import sys as _sys
            # A-Peer (review): EVERY rank reads its OWN device at the event. CUDA_VISIBLE_DEVICES isolates each rank, so the
            # process's own device is ordinal 0 -- frei(0) reads torch.cuda.mem_get_info of that device for the host AND
            # for a 3080/V100 peer alike (NOT self.card -> NVML, which the host's 595 cannot see for the V100 and which
            # ended every peer scope in UNREADABLE). The _v100_refresh branch is removed (side effects).
            free = _vm.frei(0, "scope:%s" % name)
            if free is None:
                return None   # A-Lesefehler: unreadable -> the caller REFUSES by name (ScopeUnreadableError), never passes
            torch = _sys.modules.get("torch")
            cache = 0.0
            try:   # the cache term for the OWN device (additive; a cache reading failure leaves the driver-free alone)
                if torch is not None and hasattr(torch, "cuda"):
                    g = int(_cf.general_cache_bytes(torch, None))
                    pb = int(_cf.pool_book_bytes(torch, g, None))
                    cache = max(0, g - pb) / (1 << 20)
            except Exception:  # noqa: BLE001
                cache = 0.0
            # A-hart (review): subtract the HARD line (near-OOM 400 + user reserve + OOM step, the same terms as
            # _ring_room_bytes), NOT the 1-GB plan line. avail = free + general cache - hard, never below 0.
            # formhp-verein-1111 (Auflage 2): the USER RESERVE of this rank is part of the hard line from the ARM on. The chunk
            # fit's process figure (``user_reserve_bytes``) is registered by the Scheduler (register_decode_verify_geometry) --
            # AFTER the boot's graph capture -- so at the capture it read 0 and the capture could take the user's reserve. The ledger
            # carries the rank's own reserve in its booking (armed before the capture, host AND peer): the larger of the two stands.
            reserve_mib = max(float(_cf.user_reserve_bytes()) / (1 << 20), float(_cf.user_reserve_left(max(0, int(self.booking.user_reserve_mib)) << 20)) / (1 << 20))
            step_mib = max(float(_cf.lend_keep_oom_step_mib()), float(max(0, int(self.booking.oom_step_mib))))
            hard = float(_cf.NEAR_OOM_MIB) + reserve_mib + step_mib
            return max(0.0, float(free) + cache - hard)
        except Exception:  # noqa: BLE001 -- unreadable: None, the caller refuses by name
            return None

    def _scope_v_eff(self, name: str, avail_now: Optional[float]) -> float:
        """formhp-verein-1111 (A-doppelt): the STILL-UNALLOCATED MiB one open scope-name commits. Per open instance
        [mib, avail_at_open] the allocation progress is the DROP of avail since the instance opened (foreign consumption
        counts as this scope's allocation -- deliberately the generous side; hard is only the physical remainder, which
        already stands in the live avail_now). avail_now None -> every instance counts full, conservatively as before.
        Names without any instance entry (hold()/seat_capture_open() write self.scopes directly) count with their full
        value; a positive rest between scopes[name] and the summed instance bytes counts full. Call under self._lock."""
        insts = self._scope_inst.get(name)
        if not insts:
            return float(self.scopes.get(name, 0.0))
        total = 0.0
        for mib_i, avail_i in insts:
            if avail_i is None or avail_now is None:
                total += float(mib_i)
            else:
                total += max(0.0, float(mib_i) - max(0.0, float(avail_i) - float(avail_now)))
        rest = float(self.scopes.get(name, 0.0)) - sum(float(mib_i) for mib_i, _avail_i in insts)
        return total + max(0.0, rest)

    @contextlib.contextmanager
    def scope(self, name: str, mib: float, lent: bool = False) -> Iterator[None]:
        """A transient booked BEFORE it allocates: while open it counts in the expected use (the watch names it).

        formhp-verein-1111 (case b, the distributor's side): a scope above the card's AVAILABLE value (driver-free +
        general cache, _scope_avail_mib) is refused BY NAME before anything allocates -- the Hauptverteiler decides before
        every VRAM use, it never silently lets an over-free scope through to die later in cuMemCreate / torch (int11:
        the seat zones were noted as a 3240 MiB open scope at 1 MiB free and mapped anyway). Unreadable free ->
        named, not a silent pass (A5.1). Raises ScopeOverFreeError.

        formhp-verein-1111 scope follow-ups (review, off 5be13326e0's open list):
          A-doppelt: the decision subtracts ONLY THE NOT-YET-ALLOCATED bytes of the open scopes (booked_mib's own scope
            terms: unlent + uses - room -- an open of the SAME name competes too, its unallocated bytes already stand).
            Bytes an open scope already allocated sit inside the live-measured avail the decision reads (free + cache -
            hard line), so subtracting them AGAIN would refuse a second scope despite free VRAM -- against the
            1-GB rule, where only physical impossibility is hard. Allocation progress = the drop of avail since the
            instance opened; foreign consumption counts as the scope's allocation (deliberately the generous side; hard
            is only the physical remainder, and that stands in the live avail). The avail is read FIRST (outside the
            ledger lock), the sums are computed under it, booked after the decision.
          A-lent: ``lent=True`` marks a lend post COVERED BY ROOM -- it is checked AGAINST the OPEN ROOM: what the room covers
            passes without the free check; only the uncovered excess runs through the distributor's decision (booked_mib's
            uses-minus-room term is exactly this excess; before, lent skipped the decision whole).
          A-Kosten: every decision names its cost (formhp-vramscope DECISION_MS: the ms of the free reading + the count of
            decisions / refusals, once per boot the FEATURE-EFFECT registers)."""
        mib = float(mib)
        ask = mib
        avail: Optional[float] = None
        if mib > 0.0:
            t_dec = time.monotonic()
            # A-doppelt: read FIRST (outside the lock, as today) -- the SAME figure feeds the instance bookkeeping and
            # the v_eff sums below, so an instance's allocation progress is exactly this reading minus its avail_at_open
            avail = self._scope_avail_mib(name)
            with self._lock:
                # booked_mib's scope terms: what OTHER holders still owe this card (own-name bytes included -- an open of
                # the same name competes with its still-unallocated bytes; already-allocated bytes sit in avail above).
                # v_eff (not the raw scope value) is the not-yet-allocated share; names without instances count full.
                # k46j: a RESERVED hold (its bytes already sit outside avail) owes the card nothing more -- not counted again here
                rsv = getattr(self, "reserved_holds", ())   # a ledger built without it (a test's __new__) has none
                committed = sum(self._scope_v_eff(k, avail) for k in self.scopes if k not in self.lent and k not in rsv)
                room = sum(self._scope_v_eff(k, avail)
                           for k in self.scopes if k in self.lent and k.startswith(ROOM_SCOPE_PREFIX) and k not in rsv)
                uses = sum(self._scope_v_eff(k, avail)
                           for k in self.scopes if k in self.lent and not k.startswith(ROOM_SCOPE_PREFIX) and k not in rsv)
                committed += max(0.0, uses - room)                      # what the open room does NOT cover still occupies the card
                if lent:
                    ask = max(0.0, mib - room)                          # A-lent: the open room covers its share
            if avail is None:
                # A-Lesefehler (review): unreadable is REFUSED by name with its own exception; the caller takes the fallback
                # path. Never a silent pass (the old behaviour let every unreadable peer scope through). Only bytes that
                # nothing covers must reach this point -- a room-covered lent post (ask == 0) is not a reading at all.
                if ask > 0.0:
                    logger.warning("%s SCOPE UNREADABLE card=%d name=%s scope=%.0f MiB -- no free figure at the event, REFUSED (formhp-verein-1111 A-Lesefehler)",
                                   MARK, int(self.card), name, mib)
                    _scope_effect(t_dec, "unreadable")
                    raise ScopeUnreadableError(f"{MARK}: scope {name!r} ({mib:.0f} MiB) refused -- the card's free value is unreadable at the event")
            elif ask > max(0.0, float(avail) - committed):
                logger.warning("%s SCOPE REFUSED card=%d name=%s scope=%.0f MiB > %.0f MiB frei (avail=%.0f MiB free+cache-hard, davon %.0f MiB in offenen Posten) -- the distributor decides before every VRAM use (formhp-verein-1111)",
                               MARK, int(self.card), name, mib, max(0.0, float(avail) - committed), float(avail), committed)
                _scope_effect(t_dec, "refused")
                raise ScopeOverFreeError(f"{MARK}: scope {name!r} asks {mib:.0f} MiB over the card's available {float(avail):.0f} MiB minus {committed:.0f} MiB already open (free+cache-hard)")
            _scope_effect(t_dec, "book")
        with self._lock:
            self.scopes[name] = self.scopes.get(name, 0.0) + mib
            (self.lent.add if lent else self.lent.discard)(name)     # the LENT COVER of booked_mib sees a lent scope like a lent hold
            # A-doppelt instance: [mib, avail_at_open] when the size and the reading stand -- with avail None (or no
            # positive size) the instance counts full later, conservatively like before
            self._scope_inst.setdefault(name, []).append(
                [mib, float(avail) if (mib > 0.0 and avail is not None) else None])
        try:
            yield
        finally:
            with self._lock:
                # drop this open's instance: the LAST added one of the name with matching mib, else the last added one
                insts = self._scope_inst.get(name)
                if insts:
                    cut = len(insts) - 1
                    for i in range(len(insts) - 1, -1, -1):
                        if abs(float(insts[i][0]) - mib) <= 1e-9:
                            cut = i
                            break
                    insts.pop(cut)
                    if not insts:
                        self._scope_inst.pop(name, None)
                v = self.scopes.get(name, 0.0) - mib
                if v <= 1e-9:
                    self.scopes.pop(name, None)
                    self.lent.discard(name)                          # only the last open of the name releases the cover
                else:
                    self.scopes[name] = v

    def hold(self, name: str, mib: float, lent: bool = False, opportunistic: bool = False, reserved: bool = False) -> None:
        """A transient booked until replaced or dropped (a decision that holds for a pass: the chunk fit's priced need).
        ``lent``: its room is LENT from the card's expert slots (the host chunk room unmaps rows for it), so it adds no use
        beyond the entries -- it only names free VRAM the room holds (BRACH accounting); an unlent transient counts as booked
        at runtime and stays inside the learned remainder (the plan books it). ``opportunistic``: a lender that grows into
        VRAM the entries leave (``lendable_mib``) -- booked at runtime, but never learned into the remainder (else the plan
        would book room for whatever the lender happened to take: a feedback loop).

        formhp-verein-1111 (review Kern 0): a PLAIN hold (not lent, not opportunistic) runs through the Hauptverteiler's
        decision BEFORE it books -- like scope()/seat_capture_open(), refused by name when it exceeds the available value
        (ScopeOverFreeError) or the free is unreadable (ScopeUnreadableError); no silent write past the distributor.
        lent/opportunistic holds name room-covered / lender bytes (A-lent checks lent against the open room, next block).

        nemochonk-1221 (k46j) ``reserved``: the hold's bytes are RESERVED already (the kept pass pools: their segments are outside the live avail,
        ``_scope_avail_mib``) -- the book counts them, a live scope decision does not take them off the avail a second time."""
        mib = float(mib)
        if mib > 0 and not lent and not opportunistic:
            avail = self._scope_avail_mib(name)
            if avail is None:
                logger.warning("%s HOLD REFUSED card=%d name=%s mib=%.0f -- free unreadable (formhp-verein-1111 Kern 0)",
                               MARK, int(self.card), name, mib)
                raise ScopeUnreadableError(f"{MARK}: hold {name!r} ({mib:.0f} MiB) refused -- the card's free value is unreadable")
            if mib > float(avail):
                logger.warning("%s HOLD REFUSED card=%d name=%s mib=%.0f > avail=%.0f MiB (free+cache-hard) -- the distributor decides before the hold (formhp-verein-1111 Kern 0)",
                               MARK, int(self.card), name, mib, float(avail))
                raise ScopeOverFreeError(f"{MARK}: hold {name!r} asks {mib:.0f} MiB over the card's available {float(avail):.0f} MiB")
        CardLedger._book(self, name, mib, lent, opportunistic, reserved)

    def post(self, name: str, mib: float) -> None:
        """nemochonk-1224: :meth:`hold` for bytes that are taken whatever the answer would be: the device collect's landing buffers. Their door at the card is the allocation itself, and the book that posts
        them swallowed a refusal, which only lost the booking. Booked and counted like any plain hold; the card is not asked. The question read the driver and walked the allocator, 0.65 ms each: the landing
        book posts some 250 times in a wide pass of the Qwen, 158 to 182 ms of the host's thread (pass profiles, 24.12.2026), and that pass waits for this thread."""
        CardLedger._book(self, name, float(mib), False, False, False)

    def _book(self, name: str, mib: float, lent: bool, opportunistic: bool, reserved: bool) -> None:
        with self._lock:
            (self.__dict__.get("part_names") or {}).pop(name, None)      # (its named parts were the old figure's)
            if mib > 0:
                self.scopes[name] = mib
                (self.lent.add if lent else self.lent.discard)(name)
                (self.opportunistic.add if opportunistic else self.opportunistic.discard)(name)
                rh = self.__dict__.setdefault("reserved_holds", set())
                (rh.add if reserved else rh.discard)(name)
            else:
                self.scopes.pop(name, None)
                self.lent.discard(name)
                self.opportunistic.discard(name)
                self.__dict__.setdefault("reserved_holds", set()).discard(name)
                if str(name).startswith(PREFILL_CHUNK_SCOPE_PREFIX):
                    self._pass_net = (0.0, "")   # nemochonk-1219 (p6): the decided pass's hold is gone, nothing of it is booked twice
                    self._lend_net = (0.0, "")   # nemochonk-1222: nor is anything of it funded by the lend's give-back any more
        if mib > 0:
            self._overbook_note(name)

    def pass_net(self, mib: float, against: str = "") -> None:
        """nemochonk-1219 (p6): ``mib`` of the decided pass's chunk hold are booked ALREADY by the lent use ``against`` (the kept pass pool).
        A pass wider than the widest of its lend is priced as a FRESH pool -- its hold is that whole pool -- while the kept pool's scope still
        stands at the pool the pass start drops to fund it (``formhp_pfpool._widen``), or, when the pass that runs is narrower than the decided
        one (CHUNK-EVEN, the adder), re-uses: the card never holds the kept pool AND the fresh price. Device 19.12.
        (boot_prefill3_283d95c1cd): "CHUNK-FIT rows=3479 need=1204 MiB ... pool-kept-free 924 MiB (inside cache; the next pass of the lend re-uses
        it) hull=1204" -> "OVERBOOKED ... open scopes={'kept pass pool (FORMHP-PFPOOL)': 962, 'prefill chunk (FORMHP-CHUNK-FIT need)': 1204}", the pass
        then ran 3425 rows inside the pool ("pool_start_mib=962 pool_after_mib=964"). ``booked_mib`` counts the two once (their sum less
        min(mib, kept scope, chunk hold): live values, so a dropped pool or a lowered hold nets nothing it no longer holds). The SCOPES stay as they
        are: every reader of the open need (the driver-room floor, the chunk's physical room, the re-book of a narrower pass) is untouched. Ends
        with the hold (``hold(<chunk hold>, 0)``: the pass end, an unrun decision) or by ``pass_net(0)``; set by the decision BEFORE its hold."""
        with self._lock:
            self._pass_net = (max(0.0, float(mib)), str(against)) if float(mib) > 0.0 and against else (0.0, "")

    def lend_net(self, mib: float, against: str = "") -> None:
        """nemochonk-1222 (d980a03d27: "OVERBOOKED ... by 82 MiB (a hold of 'prefill chunk (FORMHP-CHUNK-FIT need)' made it so; open scopes=
        {... 'lend rows (FORMHP-LEND-ROWS)': 4908, 'prefill chunk (FORMHP-CHUNK-FIT need)': 1399}" -- the decision booked its chunk, and the lend gave
        back the levels that fund it 144 ms later, right before the extend batch: the same bytes stood booked twice in between): ``mib`` of the decided
        pass's chunk hold are the lent levels the lend ``against`` gives back BEFORE this pass launches (formhp_lend_rows.before_prefill waits for
        it). Counted once, capped by the live scopes; set by the decision BEFORE its hold; ends with the hold, or by ``lend_net(0)`` (the give-back
        done, or not done in time -- then the books show both again)."""
        with self._lock:
            self._lend_net = (max(0.0, float(mib)), str(against)) if float(mib) > 0.0 and against else (0.0, "")

    def room_for_lent(self, name: str) -> float:
        """formhp-pd-1228: MiB the lent use ``name`` may hold before the card is booked over its total: what a hold of that name would book is tried on a copy of the books (:meth:`booked_mib` is the one sum).
        The decided pass's own need is counted once with it (``pass_net``): the two never stand together."""
        with self._lock:
            t = copy.copy(self)
            t.scopes, t.lent, t._pass_net = dict(self.scopes), set(self.lent) | {name}, (float(self.nvml_total_mib), name)
        t._lock = threading.Lock()
        lo, hi = 0.0, float(self.nvml_total_mib)
        while hi - lo > 1.0:
            t.scopes[name] = (lo + hi) / 2
            lo, hi = (t.scopes[name], hi) if t.booked_mib("serve") <= self.nvml_total_mib else (lo, t.scopes[name])
        return lo

    def _uses_net_locked(self) -> float:
        """MiB of the lent uses counted twice right now (``pass_net``, ``lend_net``); 0.0 without a net. The caller holds ``self._lock``."""
        chunk = sum(v for k, v in self.scopes.items() if k in self.lent and k.startswith(PREFILL_CHUNK_SCOPE_PREFIX))
        out = 0.0
        net, name = getattr(self, "_pass_net", (0.0, ""))
        if net > 0.0 and name in self.lent:
            out = max(0.0, min(float(net), float(self.scopes.get(name, 0.0)), float(chunk)))
        lnet, lname = getattr(self, "_lend_net", (0.0, ""))
        if lnet > 0.0 and lname in self.lent:
            out += max(0.0, min(float(lnet), float(self.scopes.get(lname, 0.0)), float(chunk) - out))
        return out

    def _overbook_note(self, name: str) -> None:
        """formhp-sidepool-1102 (230w card 0: "OOM ... booked=33260 open scopes={kept pass pool 2506, prefill chunk 878, chunk
        room lent 539}" -- more booked than the card's NVML total 32607 MiB, silent until the OOM): booked over the card's total is a LOUD
        warning the moment a hold makes it so (the names, the sum, the excess). v2 (review 4): once per prefill pass (the kept-pool
        scope is rewritten at a WIDEN, a transient over-count inside one pass is one line, not one per hold) and again when the excess
        grows by 256 MiB or after 60 s. A plan diagnosis -- nothing is refused. ``FLLIPER_FORMHP_VRAMLEDGER_OVERBOOK=0``
        = silent as before."""
        try:
            if str(_env("FLLIPER_FORMHP_VRAMLEDGER_OVERBOOK", "1")).strip().lower() in ("0", "false", "off", "no"):
                return
            booked = float(self.booked_mib("serve"))
            over = booked - float(self.nvml_total_mib)
            if over <= 0:
                return
            now = time.monotonic()
            try:
                from flliper.srt import formhp_pfpool as _pp

                pid = int(_pp.last_pass()["id"])
            except Exception:  # noqa: BLE001 -- no pass counter: the time/excess rule alone
                pid = -1
            last = self._said.get("overbook")
            if last is not None and last[2] == pid and over - last[1] < 256.0 and now - last[0] < 60.0:
                return
            self._said["overbook"] = (now, over, pid)
            with self._lock:
                scopes = dict(self.scopes)
            self.overbooked = int(getattr(self, "overbooked", 0)) + 1
            logger.warning("%s OVERBOOKED card=%d role=%s: booked %.0f MiB > NVML total %d MiB by %.0f MiB (a hold of '%s' made it so; open "
                           "scopes=%s; the plan books more than the card has -- the next allocation beyond the free bytes is an OOM; "
                           "overbooked=%d)", MARK, self.card, self.role, booked, self.nvml_total_mib, over, name,
                           {k: int(v) for k, v in scopes.items()}, self.overbooked)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def drop(self, name: str) -> None:
        with self._lock:
            self.scopes.pop(name, None)

    # -- formhp-ledgerlive-1110 (V159): the seat-scaled posts by the seat pairs that are mapped ------------------------------------
    def seat_zones_arm(self, zones: "SeatZones", why: str = "arm") -> None:
        """The boot's state: the growth zones are born UNMAPPED and the K/V ring's arenas with the floor seats' chunks only (``formhp_seats``), so ``zones.mapped`` is
        empty and the whole pair credit stands. The plan's posts stay booked at the cap; the credit entry takes the unmapped pairs back."""
        self.seat_zones = zones
        self._seat_apply("arm", why)

    def seat_zones_mapped(self, pairs: Sequence[int], why: str = "") -> None:
        """BEFORE the pairs' pages exist (a map job's SUBMIT, after the Hauptverteiler's grant): the pairs are booked. A grow that does not fit the card is the Hauptverteiler's
        refusal (``seat_book``, fresh NVML at the planning event) -- it never reaches here; the ledger itself refuses nothing (near-OOM 400 stays the one hard line)."""
        z = getattr(self, "seat_zones", None)
        if z is None:
            return
        z.mapped |= set(int(p) for p in pairs)
        self._seat_apply("map-ahead", why, pairs)
        self._overbook_note(SEAT_ZONE_NAME)

    def seat_zones_unmapped(self, pairs: Sequence[int], why: str = "") -> None:
        """The pairs' pages are GONE (the unmap's end read on the scheduler thread, or a failed map's pairs that never got pages): the booking is given back."""
        z = getattr(self, "seat_zones", None)
        if z is None:
            return
        z.mapped -= set(int(p) for p in pairs)
        self._seat_apply("unmapped", why, pairs)

    def seat_zones_sync(self, pairs: Sequence[int], why: str = "") -> None:
        """The physical truth read from the runtime (the engage: the pairs that hold pages at that moment)."""
        z = getattr(self, "seat_zones", None)
        if z is None:
            return
        z.mapped = set(int(p) for p in pairs)
        self._seat_apply("sync", why)

    def seat_zones_physical(self, pair_mib: Optional[float], why: str = "", ring_seat_mib: Optional[float] = None) -> None:
        z = getattr(self, "seat_zones", None)
        if z is None or pair_mib is None or float(pair_mib) <= 0:
            return
        z.phys_pair_mib = float(pair_mib)
        if ring_seat_mib is not None and float(ring_seat_mib) > 0:
            z.phys_ring_seat_mib = float(ring_seat_mib)
        self._seat_apply("physical", why)

    def seat_zones_verify(self, zone_born: bool, ring_arenas: bool, why: str = "") -> None:
        """The first physical event (the capture window): the credit stands only for what is really virtual. No zone born -> the pool is whole, every pair mapped (no credit);
        the ring's arenas not prefix-mapped -> the ring part of the credit goes."""
        z = getattr(self, "seat_zones", None)
        if z is None:
            return
        if not zone_born:
            z.mapped = set(range(int(z.pairs)))
            z.note = "no growth zone born: the GDN pool is whole"
        elif not ring_arenas and z.ring_pair_mib:
            z.ring_pair_mib = 0.0
            z.note = "the K/V ring is not prefix-mapped: no ring credit"
        else:
            return
        self._seat_apply("verify", f"{why}: {z.note}")

    def seat_capture_open(self, hot_pairs_unmapped: int) -> None:
        z = getattr(self, "seat_zones", None)
        if z is None or int(hot_pairs_unmapped) <= 0:
            return
        mib = float(z.gdn_pair_mib) * int(hot_pairs_unmapped)
        # formhp-verein-1111 (review Kern 0): the seat capture runs through the Hauptverteiler's decision BEFORE it occupies.
        # int11 wrote 3240 MiB into scopes at 1 MiB free and mapped past the distributor into cuMemCreate OOM --
        # hold()/seat_capture_open() wrote scopes with no check. Now the capture is refused by name when it does not fit
        # (ScopeOverFreeError) or the free is unreadable (ScopeUnreadableError); the caller (formhp_seats) takes the fallback.
        avail = self._scope_avail_mib(SEAT_CAPTURE_SCOPE)
        if avail is None or mib > float(avail):
            # formhp-hotfix-1111 (Review hf-b1 Auflage 1): the caller (formhp_seats._ledger_capture / capture_rung) still maps the hot pairs after a
            # refusal -- the capture is BOOKED anyway, so the ledger is never worse than before Kern 0 (hf4 booked it always); the refusal stays named.
            with self._lock:
                self.scopes[SEAT_CAPTURE_SCOPE] = mib
        if avail is None:
            logger.warning("%s SEAT-CAPTURE REFUSED card=%d pairs=%d mib=%.0f -- free unreadable (formhp-verein-1111 Kern 0)",
                           MARK, int(self.card), int(hot_pairs_unmapped), mib)
            raise ScopeUnreadableError(f"{MARK}: seat capture ({mib:.0f} MiB) refused -- the card's free value is unreadable")
        if mib > float(avail):
            logger.warning("%s SEAT-CAPTURE REFUSED card=%d pairs=%d mib=%.0f > avail=%.0f MiB (free+cache-hard) -- the distributor decides before the capture maps (formhp-verein-1111 Kern 0)",
                           MARK, int(self.card), int(hot_pairs_unmapped), mib, float(avail))
            raise ScopeOverFreeError(f"{MARK}: seat capture asks {mib:.0f} MiB over the card's available {float(avail):.0f} MiB")
        with self._lock:
            self.scopes[SEAT_CAPTURE_SCOPE] = mib

    def seat_capture_fit_pairs(self, n_unmapped: int) -> Optional[int]:
        """formhp-verein-1111 (Auflage 1, the Ersatzweg of the boot's seat capture): how many of ``n_unmapped`` hot-zone pairs the Hauptverteiler's decision lets the
        capture map NOW (``min(n, floor(avail / pair MiB))``, avail = ``_scope_avail_mib``: free + general cache - HARD line). Reads only; books nothing (``seat_capture_open`` does,
        and still refuses). None = the card's free is unreadable (the caller maps nothing over the floor seats). Never raises."""
        try:
            n = int(n_unmapped)
            z = getattr(self, "seat_zones", None)
            if z is None or n <= 0 or float(z.gdn_pair_mib) <= 0.0:
                return max(0, n)
            avail = self._scope_avail_mib(SEAT_CAPTURE_SCOPE)
            if avail is None:
                return None
            return max(0, min(n, int(float(avail) // float(z.gdn_pair_mib))))
        except Exception:  # noqa: BLE001 -- unreadable: the caller takes the smallest fallback, named
            return None

    def seat_capture_close(self) -> None:
        with self._lock:
            self.scopes.pop(SEAT_CAPTURE_SCOPE, None)

    def _learn_booked(self) -> float:
        """The booking the remainder learns against: every entry (the plan's posts, the seat credit / surcharge) + the boot's seat capture scope, counted like a plan entry
        (formhp-ledgerlive-1110 review A3: the capture maps the hot pairs for its warm-ups; before this change they sat inside the cap-booked entries, so a watch sample in
        the capture window must not read them as a deviation the plan should book)."""
        b = self.booked_mib("serve", with_scopes=False)
        with self._lock:
            return b + float(self.scopes.get(SEAT_CAPTURE_SCOPE, 0.0))

    def seat_live_numbers(self) -> Tuple[float, float, float]:
        """(booked configured, booked live, credit) in MiB at the serve phase, scopes left out. ``configured`` = the plan's entries without the seat entry, ``live`` = with it
        (credit of the unmapped pairs less the surcharge of the mapped ones at the measured price), ``credit`` = the credit alone."""
        z = getattr(self, "seat_zones", None)
        credit = 0.0 if z is None else float(z.credit_mib())
        net = 0.0 if z is None else float(z.net_mib())
        live = self.booked_mib("serve", with_scopes=False)
        return live - net, live, credit

    def _seat_apply(self, ev: str, why: str = "", pairs: Sequence[int] = ()) -> None:
        z = getattr(self, "seat_zones", None)
        if z is None:
            return
        credit, extra = float(z.credit_mib()), float(z.surcharge_mib())
        net = extra - credit
        with self._lock:
            if abs(net) > 0.5:
                self.entries[SEAT_ZONE_NAME] = Entry(SEAT_ZONE_NAME, net, "pools",
                                                     f"{z.unmapped()} of {z.pairs} seat pairs unmapped x {z.pair_mib():.1f} MiB credited (plan price of the pair: GDN hot ids "
                                                     f"{z.gdn_pair_mib:.1f} + K/V ring {z.ring_pair_mib:.1f}), {z.n_mapped()} mapped x {z.book_pair_mib():.1f} MiB booked "
                                                     f"+ floor ring gap = surcharge {extra:.1f} MiB")
            else:
                self.entries.pop(SEAT_ZONE_NAME, None)
        cfg, live, cr = self.seat_live_numbers()
        try:
            self._emit(f"{MARK} SEAT-LIVE rank={self.rank} card={self.card} ev={ev}{' pairs=' + str(sorted(int(p) for p in pairs)) if pairs else ''} "
                       f"pairs_mapped={z.pairs - z.unmapped()}/{z.pairs} seats_mapped={z.seats_mapped()} of cap {z.cap_seats} (floor {z.floor_seats}, {z.step} seats a pair) "
                       f"booked_live={live:.0f} booked_configured={cfg:.0f} credit={cr:.0f} surcharge={extra:.0f} MiB (plan pair {z.plan_pair_mib():.1f} = GDN hot ids "
                       f"{z.gdn_pair_mib:.1f} + K/V ring {z.ring_pair_mib:.1f}{'' if z.phys_pair_mib is None else f'; runtime pair {z.phys_pair_mib:.1f}'}) of NVML {self.nvml_total_mib}"
                       f"{' | ' + why if why else ''}{' | ' + z.note if z.note else ''} "
                       f"(FEATURE-EFFECT name={SEAT_FE}; FLLIPER_FORMHP_VRAMLEDGER_SEAT_LIVE=0 = booked at the cap)")
            _seat_fe(self.card, cfg, live, cr, z.pairs - z.unmapped(), z.pairs)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def booked_mib(self, phase: str = "serve", with_scopes: bool = True) -> float:
        lim = _PHASE_IDX[phase]
        with self._lock:
            b = sum(e.mib for e in self.entries.values() if _PHASE_IDX[e.phase] <= lim)
            if not with_scopes:
                return b
            unlent = sum(v for k, v in self.scopes.items() if k not in self.lent)
            # formhp-pfpartial-1031 LENT COVER (formb214 c95f46966 TP0 NEAR-OOM "delta=+1181 open scopes={prefill chunk
            # need 9467, chunk room lent (held) 8746}"; formb213 "delta=+723 ... {prefill chunk need 1037}" with NO
            # room open): a lent USE (the chunk's priced need, the kept pass pool) is paid by the expert rows the room unmapped
            # ONLY up to the room's size -- the rest comes from the card's free VRAM, priced by CHUNK-FIT and so booked. Before:
            # every lent use counted as covered whatever the room, so the priced excess (9467 - 8746) read as UNBOOKED. Now:
            # entries - room + uses (the room's unmapped rows are out of the entries' use; the uses are in it).
            room = sum(v for k, v in self.scopes.items() if k in self.lent and k.startswith(ROOM_SCOPE_PREFIX))
            uses = sum(v for k, v in self.scopes.items() if k in self.lent and not k.startswith(ROOM_SCOPE_PREFIX))
            # nemochonk-1219 (p6): the plan's fixed pass post (PASS_POST_NAME, in ``b``) pays the lent uses first -- only what they take
            # beyond it is on top of the entries (0 without that entry: the sum above, unchanged)
            uses -= self._uses_net_locked()   # nemochonk-1219 (p6): a fresh-priced pass beside the kept pool it replaces / re-uses is booked once
            post = self._pass_post_locked(lim)
            rows = min(uses, max(0.0, float(self.scopes.get(LEND_ROWS_SCOPE, 0.0)) if LEND_ROWS_SCOPE in self.lent else 0.0))
            beyond, total = max(0.0, uses - post), float(self.nvml_total_mib)
            whole = b + unlent - self._land_in_pass_locked() + beyond - room
            if whole <= total:
                return whole
            # What the lent uses take beyond the pass post comes from the driver, out of what the plan leaves of the card: booked whole. Only where all of that is given away they can stand in nothing but posts booked
            # at a peak, and then the card is full -- the book never says less than its total. 36 passes of DeepSeek-V4.1 that began a pool of their own left the allocator's empty blocks (615 to 1 555 MiB) where
            # they were: reserved memory grew by more than they used, every time. Counting such a pass into the cache's post at once hid up to 1 044 MiB on a card that had the room, too.
            # Which posts: a pass (nemochonk-1220, k26) in the host's "allocator cache" (:meth:`_line_cover_locked`) -- torch hands its empty blocks back before an allocation fails --, lent rows, pages of the
            # driver's, in none, unless the lend has measured room for them (:meth:`rows_room`)
            over = max(0.0, rows - post)
            cover = min(beyond - over, self._line_cover_locked(lim)) + (over if rows <= float(getattr(self, "_rows_room", 0.0)) + 1.0 else 0.0)
            return max(total, whole - cover)

    def _land_in_pass_locked(self) -> float:
        """ds41-1228: MiB of the landing buffers (:data:`LAND_SCOPE`) the running pass's hold has in it already. A pass is priced by what passes took, their pool AND what stood beside it at their peak
        (``formhp_pfpool`` "outside", ``formhp_pass_price``), and beside it stand the answers that land: booked with the pass's need and once more as they came -- DeepSeek-V4.1, start 49: 141 of 178 lines "booked
        over the card", by 14 and 302 MiB twice a pass. Without a pass's hold they count for themselves. The caller holds ``self._lock``."""
        chunk = sum(v for k, v in self.scopes.items() if k in self.lent and k.startswith(PREFILL_CHUNK_SCOPE_PREFIX))
        return 0.0 if LAND_SCOPE in self.lent else max(0.0, min(float(self.scopes.get(LAND_SCOPE, 0.0)), float(chunk)))

    def rows_room(self, mib: float) -> None:
        """ds41-1228: the lend (formhp_lend_rows) says how many MiB of rows it has MEASURED room for: the driver's free bytes with no row lent, less the most a decode of as many requests was seen to take beside them
        (its ``pass_post_mib``; the plan's post until then). The plan books the allocator's cache, the exchange's staging and the sampler at their peaks, together 1 436 MiB on the 5090; a decode of DeepSeek-V4.1 had 458
        of them in use. Rows in the rest of them are no overbooking: they were seen to be free, and the lend takes rows back as soon as the decode takes more (``LendRows._beside_a_decode_mib``)."""
        with self._lock:
            self._rows_room = max(0.0, float(mib))

    def _line_cover_locked(self, lim: Optional[int] = None) -> float:
        """nemochonk-1220 (k26): MiB of the line's peak posts (``_LINE_PEAK_POSTS`` of this role, host: "allocator cache") booked up to phase
        index ``lim`` (default serve) -- the room a pass beyond the fixed pass post may stand in where the plan has given the whole card away. The caller holds ``self._lock``.

        Device 20.12. (the 1-Mio. boot e4e2e99101, boot_nemochonk_formb5_v100_e4e2e99101_v100_betrieb_1220_105048.D.log): 11 x
        "OVERBOOKED card=0 role=host: booked 32743 MiB > NVML total 32607 MiB by 136 MiB (a hold of 'prefill chunk (FORMHP-CHUNK-FIT need)'
        ...; open scopes={'kept pass pool (FORMHP-PFPOOL)': 416, 'prefill chunk (FORMHP-CHUNK-FIT need)': 2066}" while the same decision read
        "avail=3091 MiB (free 2712 + cache 1520 - graph-private 622) ... book parts entries=32205 ... - fixed pass post=1529" and
        "ledger-ceiling-pessimistic ... gap_mib=952": the 537 MiB of the chunk beyond the pass post were the cached blocks the serve post
        "allocator cache" books (1044 MiB) -- booked twice. A physical reader (``hard_room_mib``, the scope decision) is unchanged: it reads the
        driver's free bytes, never this sum."""
        names = self._LINE_PEAK_POSTS.get(getattr(self, "role", ""), ())   # a stand-in of the class without a role covers nothing
        top = _PHASE_IDX["serve"] if lim is None else int(lim)
        return sum(max(0.0, float(e.mib)) for k, e in self.entries.items() if k in names and _PHASE_IDX[e.phase] <= top)   # by key, as _pass_post_locked

    def _pass_post_locked(self, lim: Optional[int] = None) -> float:
        """nemochonk-1219 (p6): MiB of the plan's fixed prefill-pass post (``PASS_POST_NAME``, q1) booked up to phase index ``lim`` (default
        serve); 0.0 = the plan books none (a lender pays the pass). The caller holds ``self._lock``.

        The booking's side of that post. With the chunk room ON the plan takes the pass off its fixed posts (``formhp_plan.chunk_room_posts``)
        and the pass's two LENT uses (the chunk's priced need, the kept pass pool) are paid by the rows the room unmapped (``booked_mib``:
        entries - room + uses). On a card whose room never lends there is no room scope: the uses stood ON TOP of the entries -- device 19.12.,
        Mistral Large 5 on the Form B host (boot_prefill3_283d95c1cd_1219_233627.D.log): 126 x "OVERBOOKED card=0 role=host: booked 33584
        MiB > NVML total 32607 MiB by 977 MiB ... open scopes={'kept pass pool (FORMHP-PFPOOL)': 1144, 'prefill chunk (FORMHP-CHUNK-FIT need)':
        230}". The plan of such a card books the pass as an entry of this name; the lent uses are paid by it FIRST, what they take beyond it is
        booked on top as before ("priced by CHUNK-FIT and so booked"). A peak post (``_PEAK_POSTS``): it sits free between two prefills. The
        physical readers (``_scope_avail_mib``, the committed sum of a scope's open, ``open_need_beyond_room_mib``) do not read it."""
        e = self.entries.get(PASS_POST_NAME)
        if e is None or _PHASE_IDX[e.phase] > (_PHASE_IDX["serve"] if lim is None else int(lim)):
            return 0.0
        return max(0.0, float(e.mib))

    def _pending_posts_locked(self, phase: str) -> Tuple[float, List[str]]:
        """nemochonk-1220 (v100): ``(MiB, names)`` of the posts booked up to ``phase`` whose peak or first use the
        card may not have reached yet -- BRACH's peak posts (``_PEAK_POSTS``) and the first-use posts (``_FIRST_USE_POSTS``) -- as far as they can sit
        free: the fixed pass post less what the open lent uses already occupy, exactly as ``_peak_posts_free_locked``. An UPPER bound (a post partly in
        use counts whole). The caller holds ``self._lock``."""
        lim = _PHASE_IDX[phase]
        names = self._PEAK_POSTS + self._FIRST_USE_POSTS
        ents = [e for e in self.entries.values() if e.name in names and float(e.mib) > 0.0 and _PHASE_IDX[e.phase] <= lim]
        mib = sum(float(e.mib) for e in ents)
        pp = self._pass_post_locked(lim)
        if pp > 0.0:
            uses = sum(v for k, v in self.scopes.items() if k in self.lent and not k.startswith(ROOM_SCOPE_PREFIX)) - self._uses_net_locked()
            mib -= min(pp, max(0.0, float(uses)))
        return max(0.0, mib), [e.name for e in ents]

    def _peak_posts_free_locked(self) -> float:
        """The posts booked at their peak (``_PEAK_POSTS``) as far as they can sit FREE right now: their sum, less the part of the fixed pass
        post the open lent uses occupy (nemochonk-1219 p6: a kept pass pool is a private pool, the chunk's need is being allocated -- neither is
        general cache or free VRAM). Without that post: the plain sum, as before. The caller holds ``self._lock``.

        nemochonk-1220 (k26b): NOT the line cover of ``booked_mib``. This reader answers which posts may be the MEASURED general cache
        (``cache_rest_bytes``): the lent uses live in PRIVATE pools (the kept pass pool, the pass's own pool), so they never sit in the
        general cache blocks the "allocator cache" post books -- that post may still be exactly this cache while a pass runs. The need
        side (``booked_mib``) nets the chunk against the post because decode cache and chunk never NEED those bytes at once; the
        measured side keeps the post whole (test_formhp_passpost_1219: "1333 - 1044" with a kept pool open)."""
        posts = sum(max(0.0, e.mib) for e in self.entries.values() if e.name in self._PEAK_POSTS)
        pp = self._pass_post_locked()
        if pp <= 0.0:
            return posts
        uses = sum(v for k, v in self.scopes.items() if k in self.lent and not k.startswith(ROOM_SCOPE_PREFIX)) - self._uses_net_locked()
        return posts - min(pp, max(0.0, float(uses)))

    def alias_held_mib(self) -> float:
        """(396) MiB of the lent chunk room whose rows are STILL MAPPED on this card (the room's alias cells, ``ArenaRows.alias_held_bytes``: they
        hold the pass pool or stand idle until the alias gives them to the driver). 0 on a peer, without a KV-elastic executor, on any error. A
        read of one counter; never raises."""
        if self.role != "host":
            return 0.0
        fn = self.__dict__.get("alias_held_fn")           # (tests set it; None = the installed executor's arena)
        try:
            if fn is None:
                from flliper.srt import formhp_kv_elastic as _ke

                ex = _ke.installed()
                if ex is None:
                    return 0.0
                return float(ex.arena.alias_held_bytes()) / MIB
            return float(fn())
        except Exception:  # noqa: BLE001 -- an instrument
            return 0.0

    def alias_idle_mib(self, scopes: Optional[Dict[str, float]] = None, alias_held: Optional[float] = None) -> float:
        """(396) the part of the alias-held rows no lent USE accounts for: ``max(0, held - uses)``, never more than the lent room. The lent uses
        (kept pass pool, the chunk's priced need) live in the held cells first; what is held beyond them is on the card and in no booking --
        ``booked_mib`` subtracts the WHOLE room from the entries. ``scopes`` = a snapshot of the scopes (the window's carry), default the live
        ones; lent-ness is read from the live set (a carry's names are the same names)."""
        held = float(self.alias_held_mib() if alias_held is None else alias_held)
        if held <= 0.0:
            return 0.0
        with self._lock:
            sc = dict(self.scopes) if scopes is None else dict(scopes)
            room = sum(v for k, v in sc.items() if k in self.lent and k.startswith(ROOM_SCOPE_PREFIX))
            uses = sum(v for k, v in sc.items() if k in self.lent and not k.startswith(ROOM_SCOPE_PREFIX))
        return max(0.0, min(held, float(room)) - float(uses))

    def floor_mib(self) -> int:
        return self.booking.floor_mib

    def line_peak_posts_mib(self) -> float:
        names = self._LINE_PEAK_POSTS.get(self.role, ())
        with self._lock:
            return sum(max(0.0, e.mib) for e in self.entries.values() if e.name in names)

    def runtime_line_mib(self) -> int:
        """The booking's line + the peak posts that sit free between peaks (review Q1 MUSS 1), less what other programs hold of the user's reserve: the line is held against the driver's free bytes, and that is
        not free any more (``registry.others``). The booked sums (:meth:`hard_room_mib`) start from the whole card and keep all of it."""
        reserve = max(0, int(self.booking.user_reserve_mib))
        if reserve > 0:
            from flliper.srt.registry.others import left

            reserve -= left(reserve << 20) >> 20
        return self.booking.runtime_line_mib(self.line_peak_posts_mib()) - reserve

    def hard_room_mib(self, own_scope: str) -> float:
        """formhp-k4-overbook-1102: the PHYSICAL room a transient whose hold is ``own_scope`` may take on this card -- NVML total less
        everything booked except that hold (entries - lent room + every other scope, :meth:`booked_mib`'s sum) less the base floor (user
        reserve + near-OOM 400). 164649: entries 31310 MiB, room lent 4861 -> 6158 - 400 = 5758 MiB, while CHUNK-FIT counted
        avail 7414 MiB and the chunk took the card to 1 MiB free. Can be negative (the plan already books over the card)."""
        _run_pulls()   # formhp-landbook-1111: an empty landing book settles its post before the number is computed (outside self._lock)
        lim = _PHASE_IDX["serve"]
        with self._lock:  # booked_mib's sum (formhp-pfpartial-1031 LENT COVER), the own hold left out -- read, never mutated
            b = sum(e.mib for e in self.entries.values() if _PHASE_IDX[e.phase] <= lim)
            # formhp-paketr-1103: the measured cache rest is reserved-but-free general cache the chunk's own price takes (CHUNK-FIT counts the part an
            # allocation of the pass gets); it is left out of the chunk's physical room so it is not counted twice (review B3)
            # formhp-chunkhold-1104 (review C-1): the persistent K/V staging held between two passes of a prompt is priced again in full by the next
            # pass (formhp_kvstream._persist_pass_price credits only in-pool holders) -- left out here too, or the chunk's ceiling counts it twice
            sc = {k: v for k, v in self.scopes.items() if k != own_scope and k != CACHE_REST_NAME and k != KV_STAGING_HELD_SCOPE}
            unlent = sum(v for k, v in sc.items() if k not in self.lent)
            room = sum(v for k, v in sc.items() if k in self.lent and k.startswith(ROOM_SCOPE_PREFIX))
            uses = sum(v for k, v in sc.items() if k in self.lent and not k.startswith(ROOM_SCOPE_PREFIX))
            post = self._pass_post_locked(lim)
        # nemochonk-1219 (p6): the plan's fixed pass post is the room OF THE PASS. Asked for the chunk's own hold, what the other lent uses (the
        # kept pass pool) leave of the post is the asker's (uses - post, also below 0); any other asker finds the post booked, like every peak
        # post, and only the uses beyond it on top. post = 0 (no such entry): the sum as before.
        paid = (uses - post) if str(own_scope).startswith(PREFILL_CHUNK_SCOPE_PREFIX) else max(0.0, uses - post)
        booked = float(b + unlent + paid - room)
        # ds41-1228: an answer that lands has its room in the running pass's hold (:meth:`_land_in_pass_locked`), whatever the rest of the card is booked for ("room -318 MiB < need 96 MiB", a pass whose hold had 1 471)
        inside = sum(v for k, v in sc.items() if own_scope == LAND_SCOPE and k in self.lent and k.startswith(PREFILL_CHUNK_SCOPE_PREFIX))
        return max(float(self.nvml_total_mib) - booked - float(self.booking.base_floor_mib), float(inside) if inside > 0.0 else -math.inf)

    def booked_parts(self, own_scope: str, k: int = 3) -> Dict[str, Any]:
        """formhp-ceiling-1112: the parts of the number ``hard_room_mib`` books (same sums, same exclusions), for NAMING the gap of a pessimistic ceiling: ``entries`` (the plan's
        entries up to the serve phase), ``unlent`` / ``uses`` (the open scopes the room does not cover, the lent uses) and ``room`` (the lent room that is subtracted) in MiB, plus the
        ``k`` largest ``unlent`` scopes as ``[(name, mib)]``. Read only."""
        lim = _PHASE_IDX["serve"]
        with self._lock:
            b = sum(e.mib for e in self.entries.values() if _PHASE_IDX[e.phase] <= lim)
            sc = {kk: v for kk, v in self.scopes.items() if kk != own_scope and kk != CACHE_REST_NAME and kk != KV_STAGING_HELD_SCOPE}
            unl = {kk: v for kk, v in sc.items() if kk not in self.lent}
            room = sum(v for kk, v in sc.items() if kk in self.lent and kk.startswith(ROOM_SCOPE_PREFIX))
            uses = sum(v for kk, v in sc.items() if kk in self.lent and not kk.startswith(ROOM_SCOPE_PREFIX))
            post = self._pass_post_locked(lim)
        top = sorted(unl.items(), key=lambda x: -float(x[1]))[: max(0, int(k))]
        out = {"entries": float(b), "unlent": float(sum(unl.values())), "uses": float(uses), "room": float(room), "unlent_top": [(n_, float(m_)) for n_, m_ in top]}
        if post > 0.0:
            out["pass_post"] = float(post)   # nemochonk-1219 (p6): in ``entries``; hard_room_mib takes it off the lent uses (the key only with such a post)
        return out

    def top_entries(self, k: int = 3) -> List[Tuple[str, float]]:
        """formhp-k4-overbook-1102 (review 56): the ``k`` largest booked entries (name, MiB) -- where a pessimistic booking would sit."""
        with self._lock:
            ents = [(e.name, float(e.mib)) for e in self.entries.values()]
        return sorted(ents, key=lambda x: -x[1])[: max(0, int(k))]

    def lendable_mib(self, exclude: str = "") -> float:
        """What an OPPORTUNISTIC lend may still take on this card (review Q1 MUSS 1): NVML total - floor - every entry (the
        plan's posts incl. the remainder and the peak posts at their peak) - the opportunistic holds already granted (but
        ``exclude``: the asking lender's own, which it subtracts itself). Entries + lends <= total - floor: never over-booked.
        Unlent runtime scopes are not added: they sit inside the remainder entry (the plan books them)."""
        _run_pulls()
        with self._lock:
            ent = sum(e.mib for e in self.entries.values())
            opp = sum(v for k, v in self.scopes.items() if k in self.opportunistic and k != exclude)
        return max(0.0, float(self.nvml_total_mib) - float(self.booking.floor_mib) - ent - opp)

    # -- measuring ----------------------------------------------------------------------------------------------------------
    def _sample(self) -> Sample:
        """One reading. The reserved PEAK is never re-based here (five other instruments re-base the process-wide counter,
        ``formhp_peak_watch``): a peak that moved since the last sample is a high reached since then (or since another
        instrument's re-base); an unmoved one is old, and the reserved now stands for the window."""
        with self._pk_lock:
            free, total = self.mem.free_total()
            a, r, pk = self.mem.stats()
            moved = self._last_pk is None or int(pk) != int(self._last_pk)
            self._last_pk = int(pk)
            # formhp-pfpartial-1031 PEAK WINDOW: the reserved peak is charged at TODAY's free VRAM, which is right only while the
            # card's non-torch bytes (VMM expert arena rows, KV pages) stood still since the peak. Every map/unmap of those closes
            # the window first (close_window); a growth no close saw (an unhooked mapper) may have come after the peak, so the
            # peak is not charged for it -- the one reading that cannot be physical otherwise (free at the peak -7503 MiB).
            # signed: torch's reserved counts VMM address space the lend unmapped (formb214 "outside-torch -4788"), so this term is
            # negative on the host card -- only its CHANGE between two readings is used
            out = int(self.nvml_total_mib) * MIB - int(free) - int(r)
            first, grew = self._last_out is None, 0 if self._last_out is None else max(0, out - int(self._last_out))
            self._last_out = out
            credit, over = 0, max(int(r), int(pk)) - int(r)
            # only where the uncharged reading is impossible (free at the peak below 0): then the peak predates the growth; a
            # possible reading is never reduced (an unhooked growth before a real peak must not hide it)
            if moved and int(free) - over < 0:
                if grew > self.tol * MIB:
                    credit = grew
                    self.unhooked_out_mib += grew / MIB
                if not first and int(free) - over + credit < -self.tol * MIB:
                    # ds41-1229: .. or something went and came back between two readings, and neither of them saw it (a stage of the pipeline takes the room of 182 experts and gives it back, formhp_pd_room; every
                    # partner card said "free at the peak -129 MiB" behind start 90, and nobody had been short of anything). So much was never on the card at once: how much was free then nobody knows
                    credit = over
                    self.peaks_elsewhere += 1
                    if self.peaks_elsewhere <= 3:
                        logger.info("%s card=%s: torch held %.0f MiB more than now since the last reading, and beside what else is on the card there is room for %.0f: that was while something else was away (a room that went back). "
                                    "It is not counted on top (%d so far, said three times)", MARK, self.card, over / MIB, free / MIB, self.peaks_elsewhere)
            return Sample(self.clock(), free, total, a, r, max(int(r), int(pk)) if moved else int(r), credit)

    def close_window(self, why: str) -> None:
        """formhp-pfpartial-1031 PEAK WINDOW (formb214 c95f46966, 9 NEAR-OOM lines "CUDA free at the peak -5053 .. -7503 MiB"):
        right BEFORE the card's non-torch bytes change (the expert arena's rows or the KV pages mapped / unmapped: KV-elastic
        grow / shrink / hand-back), the reserved peak of the window so far is read with the free VRAM it really had. Without
        this, l.21961 charged the prefill pass's reserved peak (44402 MiB, pool full, 8792 MiB of rows lent) at the
        free VRAM read AFTER the pool went and "FORMHP-KVELASTIC shrink ... arena_mib=+8792.0" mapped the rows back -- the
        same bytes twice. The worst closed reading is evaluated at the next watch (never inline on the mapping thread)."""
        try:
            s = self._sample()
            used = s.used_mib(self.nvml_total_mib, peak=True)
            booked = self.booked_mib("serve")
            held = self.alias_held_mib()           # (396) of THIS moment: the next watch may run after the alias gave the cells to the driver
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the mapper
            logger.debug("%s window close skipped: %s", MARK, exc)
            return
        with self._lock:
            self.window_closes += 1
            if self._carry is None or used > self._carry[1]:
                # formhp-overbook-1107: the scopes of THIS booking travel with it (230v7f printed booked=33193 of the window closed beside the
                # scopes of 8 s later {room 9660, kept pass pool 4054} -- two bookings in one line read as a double booking). O(1): <= 5 scopes copied
                self._carry = (s, used, booked, str(why), dict(self.scopes), float(held))

    def _emit(self, line: str, level: int = logging.INFO) -> str:
        self.lines.append(line)
        if len(self.lines) > 256:
            del self.lines[:128]
        logger.log(level, line)
        return line

    def decomp_text(self, s: Sample) -> str:
        """formhp-vram-1107 DECOMP: what the ``outside-torch`` / ``cache`` reads of this sample are made of, so one line answers "who holds it".
        (1) The chunk room's LEND moves bytes between outside-torch and torch's reserved (the expert rows it lends are mapped into torch's pool, the card's
        ``used`` stays): in boot 230v5r outside-torch read 84 / 694 / 856 / 1198 / 1350 / 1472 while ``outside + room lent`` stood at 1469 .. 1624 -- the true
        non-torch holding is ~1.54 GiB (CUDA context 758 + modules 132 + attention workspaces 262 + capture 356 + serve 28 MiB, the SELFTEST phase growth),
        not the raw read. (2) The cache is general (whole = ``empty_cache`` returns it; split = pinned beside a live block) + the PRIVATE pools' free bytes by
        owner (tag / graph / early), read from the pool census' last sample (age named). Never raises; '' when there is nothing to say."""
        try:
            parts = []
            with self._lock:
                room = float(sum(v for k, v in self.scopes.items() if str(k).startswith(ROOM_SCOPE_PREFIX)))
            raw = (s.total - s.free - s.reserved) / MIB
            if room > 0:
                parts.append(f"outside-torch ex-lent-room {raw + room:.0f} (raw {raw:.0f} + room lent {room:.0f}: the lend moves bytes from outside-torch "
                             "into torch's reserved, used stays)")
            from flliper.srt import formhp_pool_census as _pc

            last = _pc.STATE.get("last")
            if last and last.get("rows"):
                tot = last["totals"]
                age = max(0.0, time.monotonic() - float(last.get("t", 0.0)))
                parts.append(f"cache by census (age {age:.0f}s): general {tot['general_free'] // MIB} (whole {tot['general_whole'] // MIB} returnable, split "
                             f"{(tot['general_free'] - tot['general_whole']) // MIB} pinned beside live blocks) + {_pc.kinds_text(last['rows'])}")
            return ("DECOMP " + " | ".join(parts)) if parts else ""
        except Exception:  # noqa: BLE001 -- an instrument
            return ""

    def _split(self, s: Sample, base: Optional[Sample]) -> str:
        drv = self.nvml_total_mib - s.total / MIB
        out_torch = (s.total - s.free - s.reserved) / MIB
        txt = (f"driver-reserved {drv:.0f} | torch allocated {s.allocated / MIB:.0f} reserved {s.reserved / MIB:.0f} "
               f"cache {(s.reserved - s.allocated) / MIB:.0f} outside-torch {out_torch:.0f}")
        if base is not None:
            txt += (f" | since {self._last_phase}: allocated {(s.allocated - base.allocated) / MIB:+.0f} cache "
                    f"{((s.reserved - s.allocated) - (base.reserved - base.allocated)) / MIB:+.0f} outside-torch "
                    f"{((s.total - s.free - s.reserved) - (base.total - base.free - base.reserved)) / MIB:+.0f}")
        try:
            from flliper.srt import formhp_expandable as _fx

            if _fx.active():   # §100: torch's reserved is a VIRTUAL extent under expandable_segments -- the cache / outside-torch reads are not comparable from here
                txt += " | NOTE expandable_segments on: reserved/cache/outside-torch above are virtual-extent reads (physical = the driver's free bytes: driver-reserved + used)"
        except Exception:  # noqa: BLE001
            pass
        if self.role == "host":
            d = self.decomp_text(s)
            if d:
                txt += " | " + d
        return txt

    def _note_others(self, nv: Optional[Mapping[str, Any]], now: float) -> None:
        if not nv:
            return
        o = nv.get("others_mib")
        if o is None:  # NVML does not show this pid (container pid namespace): unknown, the earlier rule (no subtraction)
            return
        self.others_mib, self.others_t = float(o), float(now)
        self.others_max_mib = max(self.others_max_mib, float(o))

    def _first_pass_seen(self) -> str:
        """formhp-ledgerratchet-1102: '' when no prefill pass has run in this process, else the pass's name: the capture sample then holds its pool."""
        try:
            from flliper.srt import formhp_pfpool as _pp

            n = int(_pp.STATS.get("passes", 0))
            if n > 0 or bool(_pp._PASS.get("active")):
                return f"{n} pool pass(es) done, last {int(_pp.last_pass().get('rows', 0))} rows, kept pool {int(_pp.kept_bytes()) >> 20} MiB"
        except Exception:  # noqa: BLE001 -- no pool module: nothing seen
            pass
        # formhp-capscope-1104 (D1): a prefill pass that ran OUTSIDE the kept pass pool (a narrow chunk in the
        # general pool) is not in the pool's counter -- but the chunk fit's hold / the chunk room's lent scope is still open at the capture sample.
        # Every raise of the card-0 remainder 03.11.-04.11. was such a sample: +808 [open prefill chunk 1471, room lent 2678], +685 [1624, 2034],
        # +259 [617, 344], +444 [457], +410 [797] (boot auto-1104_142007 -> 1408 -> 1856 MiB = 15 expert slots per layer off the 5090 for 230bo..230bq).
        # The open scope IS the prefill pass's state in ``used`` (its transient, or its unmapped rows): no post-capture reading, not learned.
        # Notaus FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_SCOPE=0 (the pool counter alone, as before).
        if _switch_on("FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_SCOPE"):
            with self._lock:
                open_pf = {k: v for k, v in self.scopes.items() if v > 0 and k.startswith(PREFILL_SCOPE_PREFIXES)}
            if open_pf:
                return "open prefill scope(s) " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(open_pf.items()))
        return ""

    def _cause_text(self, phase: str, delta: float, s: Sample, base: Optional[Sample], since: str = "") -> str:
        """The allocation behind a deviation: the biggest of torch's allocated / cache / outside-torch growth since the last phase, named."""
        da = dc = do = 0.0
        if base is not None:
            da = (s.allocated - base.allocated) / MIB
            dc = ((s.reserved - s.allocated) - (base.reserved - base.allocated)) / MIB
            do = ((s.total - s.free - s.reserved) - (base.total - base.free - base.reserved)) / MIB
        top = max((("torch allocated", da), ("allocator cache", dc), ("outside torch", do)), key=lambda kv: kv[1])
        return (f"{phase} {delta:+.0f} MiB: since {since or self._last_phase} allocated {da:+.0f} cache {dc:+.0f} outside-torch {do:+.0f} (largest: {top[0]}); "
                f"open scopes {self._scopes_txt()}")

    def _book_preload(self, used_mib: float, others_mib: Optional[float]) -> None:
        """:data:`PRELOAD_ITEM`, at the first reading of all. Nothing is read (the plan's figure stands) where the plan has no post for that time, or another process may have a part in what is used."""
        from flliper.srt.formhp_plan import HOST_PRELOAD_CONTEXT_ITEM

        if self.role != "host" or not measured_posts_on() or others_mib is None or float(others_mib) > 0.0 or f"runtime: {HOST_PRELOAD_CONTEXT_ITEM}" not in self.entries:
            return
        was = self.entries.get(PRELOAD_ITEM)
        more = max(0.0, float(used_mib) - (self.booked_mib("init", with_scopes=False) - (0.0 if was is None else float(was.mib))))
        self.measured_posts[PRELOAD_ITEM] = more
        self.book(PRELOAD_ITEM, more, "init", f"measured at 'init': {float(used_mib):.0f} MiB in use")

    def _book_measured_boot_posts(self, phase: str, s: Sample) -> str:
        """nemochonk-1221 (k40): at the host card's boot phases, READ the posts no plan figure can hold (``TAGPOOL_ITEM``: the tag pools'
        inactive blocks; ``BLOCK_ENDS_ITEM``: what torch's blocks take beyond their tensors; ``OUTSIDE_ITEM``: outside torch since the init sample, less the state cache's VRAM runs its own post books) and book
        them (entry phase 'load'; every boot phase re-books the reading of that phase, so each self-test compares against what the card holds
        then). The readings go to the store with the boot record; the next plan books them (``plan_ledger``). -> the self-test line's text."""
        if phase == "init":
            self._init_sample = s
            return ""
        if self.role != "host" or phase not in MEASURED_BOOT_PHASES or not measured_posts_on():
            return ""
        parts: List[str] = []
        tag = tag_pools_inactive_mib()
        if tag is not None:
            self.book(TAGPOOL_ITEM, tag, "load", f"measured at '{phase}' (PDFLIP-TAG-POOL occupancy: the inactive blocks of every tag pool)")
            self.measured_posts[TAGPOOL_ITEM] = float(tag)
            parts.append(f"{TAGPOOL_ITEM} {tag:.0f}")
        ends = block_ends_mib()
        if ends is not None:
            there = float(BLOCK_ENDS["booked_mib"])
            self.measured_posts[BLOCK_ENDS_ITEM] = more = max(0.0, float(ends) - there)
            self.book(BLOCK_ENDS_ITEM, more, "load", f"measured at '{phase}': torch's own list of its blocks says {ends:.1f} MiB" + (f", {there:.1f} of them are in the weights' post" if there else ""))
            parts.append(f"{BLOCK_ENDS_ITEM} {more:.0f}" + (f" (and {there:.0f} in the weights' post)" if there else ""))
        base, bare = self._init_sample, unmapped_mib()
        if bare and phase.startswith("pools") and OUTSIDE_ITEM in self.entries:
            # ds41-1230: where the saver unmaps rows the pools are made of pages outside torch as well: the state cache's, the K/V ring's by its seats. Their posts have them, and not every one of them says what it maps: nine
            # starts would have read 0 here or 387 for the 143 behind their load. What was read there stands, and goes to the next plan
            parts.append(f"{OUTSIDE_ITEM} {self.entries[OUTSIDE_ITEM].mib:.0f} (as read behind the load: the pools' own pages have posts of their own)")
        elif base is not None:
            out_now = (s.total - s.free - s.reserved) / MIB + bare
            out_init = (base.total - base.free - base.reserved) / MIB
            runs = statecache_device_mib()
            arena = lendvmm_device_mib()
            extra = max(0.0, out_now - out_init - runs - arena)
            self.book(OUTSIDE_ITEM, extra, "load", f"measured at '{phase}': outside torch {out_now:.0f} - at init {out_init:.0f} - the state "
                                                   f"cache's VRAM runs {runs:.0f} (booked in 'gdn+spec') - the VMM expert arena {arena:.0f} (booked in "
                                                   f"'experts' + FORMHP-LEND-VMM)")
            self.measured_posts[OUTSIDE_ITEM] = float(extra)
            parts.append(f"{OUTSIDE_ITEM} {extra:.0f} (outside torch {out_now - out_init:+.0f} since init less the state cache's runs {runs:.0f} "
                         f"and the VMM expert arena {arena:.0f}" + (f"; {bare:.0f} MiB torch has reserved have no page" if bare else "") + ")")
        return (" | measured posts (k40, booked at 'load', the store hands them to the next plan): " + ", ".join(parts)) if parts else ""

    def selftest(self, phase: str, sample: Optional[Sample] = None, idle: bool = True) -> Optional[str]:
        """The boot self-test at a booking phase: NVML-used against the entries booked by it. ``idle`` False = the caller's forward was a prefill pass."""
        try:
            s = sample if sample is not None else self._sample()
        except Exception as exc:  # noqa: BLE001 -- an instrument never kills the boot
            logger.debug("%s selftest skipped: %s", MARK, exc)
            return None
        used = s.used_mib(self.nvml_total_mib)
        nv_txt, others = "", None
        reader = getattr(self.mem, "nvml", None)
        if callable(reader):
            try:
                nv = reader()
            except Exception as exc:  # noqa: BLE001 -- NVML unavailable: the CUDA-derived use stands, named
                nv, nv_txt = None, f" nvml=n/a ({type(exc).__name__})"
            if nv:
                cuda_used = used
                used = float(nv["used_mib"])
                nv_txt = f" nvml_used={used:.0f} (cuda-derived {cuda_used:.0f})"
                if nv.get("proc_mib") is not None:
                    nv_txt += f" this_process={nv['proc_mib']:.0f} other_processes={nv.get('others_mib') or 0:.0f}"
                    others = nv.get("others_mib")
                self._note_others(nv, self.clock())
        if phase == "init":
            self._book_preload(used, others)
        meas_txt = self._book_measured_boot_posts(phase, s)   # nemochonk-1221 (k40): read and booked BEFORE the comparison
        try:   # nemochonk-1221 (k40): the allocator snapshot of this phase (FLLIPER_LOAD_MEMSNAP_DIR only; the host's is the one read)
            from flliper.srt.model_executor.vram_family_census import phase_memsnap

            phase_memsnap(phase, dump=self.role == "host")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        # The sample behind the captures is taken when the process's first forward is over. With a prompt waiting at the start that is a prefill pass, and what it leaves in torch's cache is in ``used``: the pass has its post in the
        # book of the next phase, so that is the book the sample is held against. (DeepSeek-V4.1 on an RTX 5090: 615 MiB below the captures' book in front of that pass, "+162, unbooked" behind it, start after start.)
        seen = self._first_pass_seen() if phase == "capture" and _switch_on("FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_IDLE_ONLY") else ""
        against = "serve" if phase == "capture" and (seen or not idle) else phase
        booked = self.booked_mib(against)
        delta = used - booked
        with self._lock:
            ents = [e for e in self.entries.values() if e.phase == phase]
            pend, pend_names = self._pending_posts_locked(against)
        # nemochonk-1220 (v100): the posts booked at their peak / before their first use are named apart -- the serve self-test runs
        # before the warm phases, and every boot of 20.12. read them as an over-booking (MTP f2038eeb19 "serve booked= 32205 used= 28864 delta= -3341
        # DEVIATION over-booked": allocator cache 1044 + prefill pass 1529 + swap staging 256 + sampling verify 136 + decode capture pool 192 + COW 8
        # = 3165 of it). Over-booked only BEYOND them (net); a use above every booking stays "unbooked" as before.
        net = delta + pend
        if abs(delta) <= self.tol:
            verdict = "ok"
        elif delta > 0:
            verdict = "DEVIATION unbooked"
        elif net >= -self.tol:
            verdict = "ok (peak posts booked, peak not reached yet)"
        else:
            verdict = "DEVIATION over-booked"
        pend_txt = (f" | peak posts booked, peak not reached yet <= {pend:.0f} ({', '.join(pend_names)}) -> net={net:+.0f}" if pend > 0.0 else "")
        held = "" if against == phase else f" (behind the first prompt pass: held against the book of phase {against}, which has that pass's post)"
        line = (f"{MARK} SELFTEST rank={self.rank} card={self.card} role={self.role} phase={phase}{held} booked={booked:.0f} "
                f"used={used:.0f}{nv_txt} delta={delta:+.0f} tol={self.tol} -> {verdict}{pend_txt} | "
                + self._split(s, self._last_phase_sample)
                + (" | booked at this phase: " + ", ".join(f"{e.name} {e.mib:.0f}" for e in ents) if ents else "")
                + meas_txt)
        base_s, prev_ph = self._last_phase_sample, self._last_phase
        self._last_phase_sample, self._last_phase = s, phase
        if phase == "capture":
            # review Q1 MUSS 2: learned against the SAME basis the watch learns against and the plan adds it to -- every
            # entry incl. the remainder (``booked_mib("capture")`` lacks the serve posts and the remainder: adding that
            # deviation to the booked remainder raised it every boot, 320 -> 448 -> 576 ... at identical physics)
            #
            # formhp-ledgerratchet-1102 (230x..230z2): the sample is taken at the end of the process's FIRST forward after the captures
            # (vram_family_census.maybe_log_graph_pool). With load waiting at READY that forward is a prefill pass -- 5632 / 8960 rows, its pass
            # pool (4-6 GiB, "0.27:6046/49" live) and chunk transient are in ``used`` -- and the more VRAM the remainder freed, the wider that
            # first chunk: remainder up -> experts down -> first pass wider -> deviation up -> remainder up (3520 -> 6528 MiB in 6 boots). A
            # capture sample that follows a prefill pass is no post-capture reading: named, recorded as ``capture_idle: false`` and not learned.
            if (not idle) or seen:
                self.capture_idle = False
                dev_c = used - self._learn_booked()
                line += (f" | capture sample NOT learned: taken at the end of the first forward, a prefill pass ({seen or 'extend >= 2048 rows'}); its"
                         f" deviation {dev_c:+.0f} MiB holds that pass's pool, not the remainder's need")
                self.cause["capture"] = f"not learned: first forward was a prefill pass ({seen or 'extend'}), deviation {dev_c:+.0f} MiB"
                if _switch_on("FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_DEFER") and base_s is not None:
                    self._cg_pending = base_s      # §99: the sample again at the first idle decode round
            else:
                self.capture_idle = True
                dev_c = used - self._learn_booked()
                self._learn("capture", dev_c)
                if self.worst.get("capture") == dev_c - (self._others_now(self.clock())[0] if self.others_mib is not None else 0.0):
                    self.cause["capture"] = self._cause_text("capture", dev_c, s, base_s, since=prev_ph)
        out = self._emit(line, logging.INFO if verdict.startswith("ok") else logging.WARNING)
        if phase == "serve" and self.role == "host" and isinstance(self.mem, _TorchMem):
            try:  # §100: expandable segments after the boot's saver regions and captures (once; probes inside; named off on a failed probe)
                from flliper.srt import formhp_expandable as _fx

                _fx.activate_after_boot()
            except Exception as exc:  # noqa: BLE001 -- an instrument/optimisation never breaks the boot
                logger.warning("%s expandable activation failed (%s: %s)", MARK, type(exc).__name__, exc)
        return out

    def _idle_now(self) -> bool:
        """§99: no prefill scope open, no pool pass standing, no kept pass pool bytes held -- a reading now holds no pass's pool or chunk transient."""
        with self._lock:
            if any(v > 0 and k.startswith(PREFILL_SCOPE_PREFIXES) for k, v in self.scopes.items()):
                return False
        try:
            from flliper.srt import formhp_pfpool as _pp

            if bool(_pp._PASS.get("active")) or int(_pp.kept_bytes()) > 0:
                return False
        except Exception:  # noqa: BLE001 -- no pool module: only the scopes decide
            pass
        return True

    def _capture_growth(self, s: Sample) -> None:
        """§99 (Fix 5; 230v5h: the capture sample fell into the first prefill pass, "NOT learned", and the plan started serve with ~1.3 GiB of
        capture growth no item named): the deferred sample, taken at the first decode round with an empty scope list. The ratchet lock of formhp-ledgerratchet-1102 (a pass's pool
        in ``used`` raised the remainder every boot) does not apply: no pass is open. The deviation is learned as the capture phase's (so the next plan's remainder books it, by the
        remainder's own raise / lower rules) and the line NAMES it split into torch allocated / allocator cache / outside torch against the sample before the capture."""
        if not self._idle_now():
            return
        base, self._cg_pending = self._cg_pending, None
        used = s.used_mib(self.nvml_total_mib)
        booked = self._learn_booked()
        dev = used - booked
        da = (s.allocated - base.allocated) / MIB
        dc = ((s.reserved - s.allocated) - (base.reserved - base.allocated)) / MIB
        do = ((s.total - s.free - s.reserved) - (base.total - base.free - base.reserved)) / MIB
        self.capture_idle = True
        self._learn("capture", dev)
        self.cause["capture"] = (f"capture growth {dev:+.0f} MiB at the first idle decode round: since the sample before the capture allocated {da:+.0f} / allocator cache "
                                 f"{dc:+.0f} / outside-torch {do:+.0f}")
        self._emit(f"{MARK} CAPTURE-GROWTH rank={self.rank} card={self.card} role={self.role} deferred capture sample (the first one fell into a prefill pass) taken at the first "
                   f"idle decode round (no prefill scope, no pass, no kept pool): used={used:.0f} booked(serve, no scopes)={booked:.0f} unbooked={dev:+.0f} MiB | since the "
                   f"sample before the capture: allocated {da:+.0f} allocator cache {dc:+.0f} outside-torch {do:+.0f} | learned as the capture phase (the next plan's remainder "
                   f"books it; §99, FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_DEFER=0 = not learned as before)", logging.INFO if abs(dev) <= self.tol else logging.WARNING)

    def _note_worst(self, phase: str, delta: float) -> bool:
        old = self.worst.get(phase)
        if old is None or delta > old:
            self.worst[phase] = float(delta)
            return True
        return False

    def _others_now(self, now: float) -> Tuple[float, bool]:
        """(other processes' MiB to take out, learning allowed). Unknown = 0 and allowed (the pre-review rule); a stale value
        above the tolerance pauses the learning (review Q1 SOLL 2: never learn a game's bytes as the remainder)."""
        if self.others_mib is None:
            return 0.0, True
        if now - self.others_t <= OTHERS_FRESH_S:
            return float(self.others_mib), True
        return 0.0, float(self.others_mib) <= self.tol

    def _learn(self, phase: str, learned: float, now: Optional[float] = None) -> None:
        others, ok = self._others_now(self.clock() if now is None else now)
        if not ok:
            self.learn_paused += 1
            return
        self._note_worst(phase, learned - others)

    def watch(self, phase: str = "serve", force: bool = False) -> Optional[str]:
        """Throttled runtime check (forward end / peer window): peak-aware use against booked entries + open scopes. With
        ``async_eval`` the forward path keeps the throttle + ONE reading and hands the rest to the background thread."""
        now = self.clock()
        if not force and now - self._last_watch < self.watch_s:
            return None
        self._last_watch = now
        if self._prev_sample_t is not None and 0.0 < now - self._prev_sample_t <= BUSY_GAP_S:
            self.busy_s += now - self._prev_sample_t  # samples come from forwards / peer windows: close together = load
        self._prev_sample_t = now
        if self.async_eval and self._eval_pending:
            return None  # the background thread is behind: no reading now (the peak it would consume stays for the next)
        try:
            s = self._sample()
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s watch skipped: %s", MARK, exc)
            return None
        if phase == "decode":
            # a decode forward ends the prefill pass the chunk fit priced: its hold is no longer a booking
            with self._lock:
                for k in [k for k in self.scopes if k.startswith(PREFILL_CHUNK_SCOPE_PREFIX)]:
                    self.scopes.pop(k, None)
                    self.lent.discard(k)
            if self._cg_pending is not None:
                try:
                    self._capture_growth(s)
                except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the forward
                    logger.debug("%s capture growth skipped: %s", MARK, exc)
        if self.async_eval:
            self._eval_pending = True
            self._submit(lambda: self._evaluate(phase, s, now), sync=False)
            return None
        return self._evaluate(phase, s, now)

    def note_load(self, now: Optional[float] = None) -> None:
        """formhp-peerbusy-1102: one window / round start of a PEER card -- credits ``busy_s`` the way the host's forward-end watches do.
        The ledger's records showed ``busy_s = 0.0`` for the peers in EVERY boot (cards 1 and 2, 8 boots, serve up to 19276 s): the only peer
        call of ``watch`` sits in the cardload writer, seconds apart, so no two samples were ever within ``BUSY_GAP_S`` and the rule
        "lower the remainder / OOM step only after a boot with >= STEP_DOWN_BUSY_S under load" could never be met -- the peers' remainders
        only ratcheted up (576 -> 960). Round starts come every ~100 ms under decode: gaps up to BUSY_GAP_S count as load, longer ones
        (idle) do not. No device read. ``FLLIPER_FORMHP_VRAMLEDGER_PEER_BUSY=0`` = the old recording (always 0 on a peer)."""
        if not self.peer_busy:
            return
        now = self.clock() if now is None else float(now)
        prev, self._prev_load_t = self._prev_load_t, now
        if prev is not None and 0.0 < now - prev <= BUSY_GAP_S:
            self.busy_s += now - prev

    def _evaluate(self, phase: str, s: Sample, now: float) -> Optional[str]:
        try:
            self._refresh_cache_rest(s, now)  # formhp-paketr-1103 (review G5): before the first serve SELFTEST, so that line carries the rest too
            if self.serve_t0 is None:
                self.serve_t0 = now
                self.selftest("serve", s)
                self._submit(self._first_serve)
            used = s.used_mib(self.nvml_total_mib, peak=True)
            booked = self.booked_mib("serve")
            with self._lock:
                carry, self._carry = self._carry, None
            src = "sample"
            scopes_txt = None   # None = the scopes now (the booking above is the live one)
            held, sc_of = None, None
            if carry is not None and carry[1] > used:  # formhp-pfpartial-1031: the window closed before a map/unmap was worse
                s, used, booked = carry[0], carry[1], carry[2]
                src = f"carry:{carry[3]}"
                scopes_txt = "{" + ", ".join(f"{k} {v:.0f}" for k, v in carry[4].items()) + "} (as booked when the window closed)"
                sc_of, held = carry[4], (float(carry[5]) if len(carry) > 5 else 0.0)
            if scopes_txt is None:
                scopes_txt = self._scopes_txt()
            # (396) device Z1E29 30.11., a window closed inside a PF2b episode: "UNBOOKED ... used=30320 (peak-aware)
            # booked=22236 delta=+8085 ... free_at_peak=2287 open scopes={chunk room lent (held) 11520, ..., kept pass pool (FORMHP-PFPOOL) 1742,
            # prefill chunk (FORMHP-CHUNK-FIT need) 764}" -- while "ROOM-ALIAS lend held_mib=7378.0": 7378 of the 11520 lent MiB
            # were still mapped (the alias gave them to the driver, AFTER the close). ``booked_mib`` takes the whole room off the
            # entries and adds the lent uses; the held cells beyond those uses are on the card and in no booking. The DIAGNOSIS counts them
            # (delta, the UNBOOKED / NEAR-OOM lines, the remainder's reading); no decision reads this sum (``hard_room_mib`` / the scope
            # check / ``lendable_mib`` keep theirs: for a chunk the held cells ARE room).
            try:
                held = self.alias_held_mib() if held is None else held
                idle = self.alias_idle_mib(sc_of, held)
            except Exception:  # noqa: BLE001 -- an instrument
                held, idle = 0.0, 0.0
            if idle > 0.0:
                booked = booked + idle
                scopes_txt += f" + room rows still mapped {held:.0f} (alias-held; {idle:.0f} beyond the lent uses, counted)"
            delta = used - booked
            self._cache_rest_effect(delta, free_peak=self.nvml_total_mib - used, now=now)  # formhp-paketr-1103
            # the plan's remainder covers everything but the plan posts (an unlent scope stays inside it: the plan books it)
            with self._lock:
                # formhp-paketr-1103 (review SOLL 2): the measured cache rest is an instrument -- the remainder learns exactly what it learned before it
                opp = sum(v for k, v in self.scopes.items() if k in self.opportunistic and k != CACHE_REST_NAME)
            self._learn(phase, used - self._learn_booked() - opp, now)
            if now - self._others_refresh_t >= OTHERS_REFRESH_S:
                self._submit(lambda: self._refresh_others(now))  # NVML, never inline
            others, _ok = self._others_now(now)
            free_peak = self.nvml_total_mib - used
            if self.role == "peer":  # formhp-peervram-1102: the peer's lowest peak-aware free of the prefill round / NEAR-OOM count, onto the board
                try:
                    from flliper.srt import formhp_peer_vram as _pv

                    _pv.note_ledger(self.card, free_peak)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
            # review Q1 SOLL 2: another process's bytes are not this boot's margin (a game in the reserve is its purpose)
            margin = free_peak + others - self.booking.base_floor_mib
            self.min_margin_mib = margin if self.min_margin_mib is None else min(self.min_margin_mib, margin)
            self._inventory(phase, s, used, booked, free_peak, margin, now, src)
            line = None
            if free_peak < NEAR_OOM_MIB:  # used is NVML total - CUDA free: total - used IS the CUDA free at the peak
                self.near_oom_n += 1
                line = self._say("near-oom", now, 0.0,
                                 f"{MARK} NEAR-OOM rank={self.rank} card={self.card} phase={phase} CUDA free at the peak "
                                 f"{free_peak:.0f} MiB < {NEAR_OOM_MIB} (hard line) "
                                 f"booked={booked:.0f} used={used:.0f} delta={delta:+.0f} open scopes={scopes_txt}"
                                 f"{_pool_outside_note()} | " + self._split(s, None), logging.WARNING)
                if self.role == "host" and line is not None:   # one count per NEAR-OOM line the ledger says (its own throttle)
                    try:  # formhp-widenfit-1103: the chunk-width FEATURE-EFFECT line counts the host card's NEAR-OOM as HARM
                        from flliper.srt import formhp_chunkwidth_effect as _cwfx

                        _cwfx.note_near_oom(free_peak, delta, (s.total - s.free - s.reserved) / MIB, phase=phase)
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
            if delta > self.tol:
                prev = self._said.get(phase)
                if prev is None or delta >= prev[1] + ROUND_MIB or now - prev[0] >= 30.0:  # first, grown, or a 30-s reminder
                    line = self._say(phase, now, delta,
                                     f"{MARK} UNBOOKED rank={self.rank} card={self.card} role={self.role} phase={phase} "
                                     f"used={used:.0f} (peak-aware) booked={booked:.0f} delta={delta:+.0f} tol={self.tol} "
                                     f"floor={self.booking.floor_mib} free_at_peak={free_peak:.0f} open scopes="
                                     f"{scopes_txt} | " + self._split(s, None), logging.WARNING) or line
            brach = self._brach(s, phase, now)
            line = line or brach
            self._maybe_record(now)
            self._haus_note(s, now)
            return line
        finally:
            self._eval_pending = False

    def _haus_note(self, s: "Sample", now: float) -> None:
        """formhp-vramhaus-1108: the household's FEATURE-EFFECT feed, on THIS evaluation (the ledger's background thread when async; never the round
        path): the free VRAM above the runtime line, the decode rounds DSTEP closed so far, whether the chunk room is lent now. Module lookups only
        (no Form B import here); never raises."""
        if self.role != "host":
            return
        try:
            import sys as _sys

            vh = _sys.modules.get("flliper.srt.formhp_vram_haus")
            h = vh.get(int(self.card)) if vh is not None else None
            if h is None:
                return
            ds = _sys.modules.get("flliper.srt.formhp_dstep")
            rounds = int((getattr(ds, "EFF_ROUND", None) or {}).get("rounds_total", 0) or 0) if ds is not None else 0
            ke = _sys.modules.get("flliper.srt.formhp_kv_elastic")
            ex = ke.installed() if ke is not None else None
            lent = bool(ex is not None and ke.room_in_use(ex))
            h.note_idle(s.free / MIB - float(self.runtime_line_mib()), rounds, lent, t=now)
            vh.effect_tick(h, now)
            vh.partner_effect_tick(now)   # formhp-vramhaus-1108: the 3080 / V100 households' own lines
        except Exception as exc:  # noqa: BLE001 -- an instrument; formhp-bossfe-1109 (review A3): named once per boot, never silent -- this feed carries
            # every vram-haushalt / vram-boss / KONTO line
            try:
                import sys as _sys2

                _vh = _sys2.modules.get("flliper.srt.formhp_vram_haus")
                if _vh is not None:
                    _vh.BOSS.instrument_error("ledger._haus_note", exc)
                elif not getattr(self, "_haus_err_said", False):
                    self._haus_err_said = True
                    logger.warning("FORMHP-VRAMBOSS INSTRUMENT-ERROR where=ledger._haus_note exc=%s: %s", type(exc).__name__, exc)
            except Exception:  # noqa: BLE001
                pass

    def cache_rest_bytes(self, reserved: int, allocated: int, graph_private_free: int, kept_free: int) -> int:
        """formhp-paketr-1103 (package R 1c; review B3/A3): the general allocator cache no post books -- reserved - allocated (all of torch's free
        blocks) less the graph / tag private pools' free bytes (their capture posts book those pools) less the kept prefill pools' free bytes (the
        LENT 'kept pass pool' scope books those pools whole) less every post the ledger books at its peak although it sits free between peaks
        (``_PEAK_POSTS``: "allocator cache" -- the measured decode cache 1044 MiB --, sampling verify, swap staging room, ledger remainder, the
        transients): idle, their bytes may be exactly this cache, so none of them is booked twice. Measured, no formula of other bookings
        (``used - booked`` would book the delta by definition). Check against ..._1103_124411 SELFTEST serve (delta +1201, cache 7255,
        graph-private 2042, kept free 1715, peak posts 1044 + 136 + 256 + 1024): rest 1038 MiB -> delta +163."""
        with self._lock:
            post = self._peak_posts_free_locked()   # nemochonk-1219 (p6): the fixed pass post only as far as no lent use occupies it
        gen = max(0, int(reserved) - int(allocated) - max(0, int(graph_private_free)) - max(0, int(kept_free)))
        return max(0, gen - int(post * MIB))

    #: formhp-paketr-1103: seconds between two CACHE-REST lines of a card
    CACHE_REST_LINE_S = 60.0

    def _cache_rest_effect(self, delta: float, free_peak: float, now: float) -> None:
        """formhp-paketr-1103: FORMHP-VRAMLEDGER CACHE-REST ON / BLOCKED (one line a minute on the host card) + FEATURE-EFFECT name=ledger-delta
        (|used - booked| per evaluation, Soll < 256 MiB; NEAR-OOM counted). An instrument."""
        if self.role != "host":
            return
        on = str(_env("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", "1")).strip().lower() not in ("0", "false", "off", "no")
        rest = float(self.cache_rest_mib)
        try:
            from flliper.srt import feature_effect_lines as _fel

            _fel.ledger_delta(float(delta), rest, float(free_peak) < NEAR_OOM_MIB, on)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        try:
            last = float(getattr(self, "_cache_rest_line_t", -1e18))
            if now - last < self.CACHE_REST_LINE_S:
                return
            self._cache_rest_line_t = now
            if on:
                logger.info("%s CACHE-REST ON rank=%d card=%d rest=%.0f MiB booked opportunistic (general allocator cache - graph-private free - kept "
                            "pass pools' free - the posts booked at their peak; the remainder learns as before, left out of CHUNK-FIT's physical room) "
                            "delta=%+.0f MiB (without it %+.0f MiB; Soll |delta| < 256) formhp-paketr-1103", MARK, self.rank, self.card, rest,
                            float(delta), float(delta) + rest)
            else:
                logger.info("%s CACHE-REST BLOCKED rank=%d card=%d reason=switch off (FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST=0) delta=%+.0f MiB "
                            "formhp-paketr-1103", MARK, self.rank, self.card, float(delta))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _refresh_cache_rest(self, s: "Sample", now: float) -> None:
        """formhp-paketr-1103: the host card's cache rest as an opportunistic hold (in booked / delta / NEAR-OOM / OVERBOOKED; the remainder learning
        leaves it out, so the learned value is bit-identical to the ledger without it), re-measured at most every CACHE_REST_PERIOD_S (the kept pools'
        free bytes are a MemPool snapshot). Switch ``FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST`` (default ON; 0 = unbooked as before). Never raises."""
        try:
            if self.role != "host":
                return
            if str(_env("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", "1")).strip().lower() in ("0", "false", "off", "no"):
                if self.cache_rest_mib:
                    self.hold(CACHE_REST_NAME, 0.0)
                    self.cache_rest_mib = 0.0
                return
            if now - self._cache_rest_t < CACHE_REST_PERIOD_S:
                return
            self._cache_rest_t = now
            priv = kept = 0
            try:
                from flliper.srt.planner import graph_pool_ledger as gpl

                priv = int(gpl.last_graph_private_free_bytes())
            except Exception:  # noqa: BLE001 -- no record: nothing taken out (the over-booking side)
                priv = 0
            pools = False
            try:
                from flliper.srt import formhp_pfpool as _pp

                pools = bool(_pp.kept_pool_ids())
                kept = int(_pp.kept_free_bytes()) if pools else 0
            except Exception:  # noqa: BLE001
                pools, kept = False, 0
            if not pools:
                # no pass pool the module can read (pool off / unreadable / a pass without one): the open LENT uses (the chunk's priced need, a kept pool
                # booked by another path) may hold their free bytes in this cache -- taken off whole, so nothing is booked twice (the rest then
                # under-books at worst, the status quo direction)
                with self._lock:
                    # (lent expert rows hold nothing in torch's cache -- taken off it, "rest=0 MiB" stood in every line)
                    kept = int(sum(v for k, v in self.scopes.items() if k in self.lent and k != LEND_ROWS_SCOPE and not k.startswith(ROOM_SCOPE_PREFIX)) * MIB)
            rest = self.cache_rest_bytes(int(s.reserved), int(s.allocated), priv, kept) / MIB
            self.cache_rest_mib = float(rest)
            with self._lock:
                self.scopes[CACHE_REST_NAME] = float(rest) if rest > 0 else 0.0
                if rest > 0:
                    self.opportunistic.add(CACHE_REST_NAME)
                    self.lent.discard(CACHE_REST_NAME)
                else:
                    self.scopes.pop(CACHE_REST_NAME, None)
                    self.opportunistic.discard(CACHE_REST_NAME)
        except Exception:  # noqa: BLE001 -- an instrument of the booking
            pass

    #: seconds between two INVENTORY lines of a card (formhp-vraminv-1102)
    INVENTORY_PERIOD_S = 60.0

    def _inventory(self, phase: str, s: Sample, used: float, booked: float, free_peak: float, margin: float, now: float, src: str = "") -> None:
        """formhp-vraminv-1102 FORMHP-VRAMLEDGER INVENTORY: one MEASURED line per card per minute of load (no new device read, no sync: the
        sample ``_evaluate`` already holds): the window's worst (used / free / margin), the ledger's posts by name (largest first) against
        what the card really holds now (driver-reserved, torch allocated, reserved-but-free cache, outside-torch), the open scopes. The
        audit of 230x had to be reassembled from SELFTEST / NEAR-OOM / GRAPH-POOL lines of three ranks; this is the same table every
        boot, readable at any minute. ``FLLIPER_FORMHP_VRAMLEDGER_INVENTORY=0`` = off. An instrument: it changes no booking."""
        try:
            if str(_env("FLLIPER_FORMHP_VRAMLEDGER_INVENTORY", "1")).strip().lower() in ("0", "false", "off", "no"):
                return
            w = getattr(self, "_inv", None)
            if w is None:
                w = self._inv = {"t": now, "n": 0, "used_max": 0.0, "free_min": 1e18, "margin_min": 1e18, "min": None}
            w["n"] += 1
            w["used_max"] = max(w["used_max"], float(used))
            if float(free_peak) < w["free_min"]:
                # formhp-vraminv2-1103 (230ar peer2: free_min 373 over a 79-s window, the line named neither the moment nor what was open): the MINIMUM
                # sample's own context -- when (wall clock), its phase, where the reading came from (a plain sample or the carried worse reading of a map /
                # unmap with its reason), the allocator peak the reading charges (reserved peak above reserved now) and the credit, the scopes open then and the
                # torch / driver split of that sample. Read from the sample the evaluation already holds: no device read, no sync, no booking changes.
                try:
                    wall = time.time() - max(0.0, float(now) - float(s.t))
                    w["min"] = (wall, float(now) - float(s.t), phase, src,
                                max(0, int(s.peak_reserved) - int(s.reserved) - int(s.peak_credit)) / MIB, int(s.peak_credit) / MIB,
                                self._scopes_txt(), self._split(s, None), self.peak_posts_text())   # (q4): which peak posts sat unused at the minimum
                except Exception:  # noqa: BLE001 -- an instrument
                    w["min"] = None
            w["free_min"] = min(w["free_min"], float(free_peak))
            w["margin_min"] = min(w["margin_min"], float(margin))
            if now - w["t"] < self.INVENTORY_PERIOD_S or w["n"] < 2:
                return
            with self._lock:
                ents = sorted(((float(e.mib), k) for k, e in self.entries.items()), reverse=True)
            top = ", ".join(f"{k} {m:.0f}" for m, k in ents[:10])
            rest = sum(m for m, _k in ents[10:])
            m = w.get("min")
            if m:
                mtxt = (f" | min_sample: at {time.strftime('%H:%M:%S', time.localtime(m[0]))} ({max(0.0, time.time() - m[0]):.0f}s "
                        f"before this line) phase={m[2]} src={m[3] or 'sample'} peak_over_reserved={m[4]:.0f} credit={m[5]:.0f} open scopes={m[6]} | {m[7]}"
                        + (f" | {m[8]}" if len(m) > 8 and m[8] else ""))
            else:
                mtxt = ""
            logger.info("%s INVENTORY rank=%d card=%d role=%s phase=%s window=%.0fs samples=%d used_max=%.0f free_min=%.0f margin_min=%.0f "
                        "(floor %d) | booked now %.0f of %d: posts [%s%s] open scopes=%s | now: %s%s",
                        MARK, self.rank, self.card, self.role, phase, now - w["t"], w["n"], w["used_max"], w["free_min"], w["margin_min"],
                        self.booking.floor_mib, booked, self.nvml_total_mib, top, f", {len(ents) - 10} more {rest:.0f}" if rest else "",
                        self._scopes_txt(), self._split(s, None), mtxt)
            self._inv = {"t": now, "n": 0, "used_max": 0.0, "free_min": 1e18, "margin_min": 1e18, "min": None}
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _brach(self, s: Sample, phase: str, now: float) -> Optional[str]:
        """formb192 (Waechter free-vram-5090: 2.1-5.2 GiB free on the 5090): what the free VRAM IS, by name -- the floor
        (user reserve / near-OOM / OOM step), peak-booked posts not in use right now, the room LENT from the expert slots
        and held between chunks, and the rest: VRAM no booking explains (brach). A line when the rest exceeds the
        tolerance (30-s reminder), at INFO (review Q1 SOLL 6: mostly explained peak posts, not a warning for the Waechter);
        the boot record keeps its maximum."""
        free = s.free / MIB
        with self._lock:
            peak_posts = self._peak_posts_free_locked()   # nemochonk-1219 (p6): the fixed pass post only as far as no lent use occupies it
            lent = sum(v for k, v in self.scopes.items() if k in self.lent)
        floor = float(self.booking.floor_mib)
        rest = free - floor - peak_posts - lent
        if rest <= self.tol:
            return None
        self.brach_max_mib = max(float(getattr(self, "brach_max_mib", 0.0) or 0.0), rest)
        prev = self._said.get("brach")
        if prev is not None and now - prev[0] < 30.0 and rest < prev[1] + ROUND_MIB:
            return None
        return self._say("brach", now, rest,
                         f"{MARK} BRACH rank={self.rank} card={self.card} phase={phase} free={free:.0f} = floor {floor:.0f} + "
                         f"peak-booked posts not in use <= {peak_posts:.0f} + room lent and held {lent:.0f} + UNEXPLAINED "
                         f"{rest:.0f} MiB (VRAM no booking holds: an expert refill that lags, or a post booked above its "
                         f"use) | " + self._split(s, None), logging.INFO)

    def _say(self, what: str, now: float, delta: float, line: str, level: int) -> Optional[str]:
        prev = self._said.get(what)
        if what == "near-oom" and prev is not None and now - prev[0] < 5.0:
            return None
        self._said[what] = (now, float(delta))
        return self._emit(line, level)

    def name_parts(self, scope: str, parts: Mapping[str, float]) -> None:
        """ds41-1229: what of the MiB held under ``scope`` has a name of its own, until that is held anew. Words of the lines alone: every sum goes by the scope."""
        with self._lock:
            self.__dict__.setdefault("part_names", {})[str(scope)] = {str(k): float(v) for k, v in parts.items() if float(v) > 0}

    def _parts_txt(self, scope: str) -> str:
        parts = (self.__dict__.get("part_names") or {}).get(scope)
        return "" if not parts else " (of it " + ", ".join(f"{v:.0f} {k}" for k, v in parts.items()) + ")"

    def _scopes_txt(self) -> str:
        with self._lock:
            return "{" + ", ".join(f"{k} {v:.0f}{self._parts_txt(k)}" for k, v in self.scopes.items()) + "}"

    #: nemochonk-1219 (q4): the graph pools' posts, read TOGETHER -- the pool census knows a private pool's kind ('graph'), not its owner
    _GRAPH_POOL_POSTS = ("prefill graph pool", "runtime: decode capture pool (selacc / commit graphs)", "runtime: draft verify graph")
    #: booked at a peak, and nothing host-side reads its use: named as 'unread' (a transient of sampled rounds; a lump without an owner)
    _UNREAD_PEAK_POSTS = ("sampling verify", "runtime: post-capture runtime", "ledger remainder", "hc mix transient", "ple conv transient")

    def peak_posts_use(self) -> List[Tuple[str, float, Optional[float]]]:
        """nemochonk-1219 (q4), an instrument: ``[(post, booked MiB, MiB in use NOW or None when nothing reads it)]`` for the host's posts
        that are booked at their PEAK. Device 20.12. (the posts boot): "INVENTORY ... used_max=30902 free_min=1705 ... booked now
        32211" -- 1309 MiB booked and not on the card at the high-water mark, and which posts they were had to be worked out by hand from
        four other lines. Readers, all host-side (no device read, no sync): the allocator cache (general free + the weights' private pools'
        free) and the graph pools' reserved bytes from the pool census' LAST sample (its age is in the DECOMP text of the same line), the
        fixed pass post's uses from the ledger's own lent scopes, the swap staging from the stager's state. A use ABOVE its booking is shown
        as it is. Never raises ([] for a peer, without entries, on any error)."""
        try:
            if self.role != "host":
                return []
            with self._lock:
                ent = {k: float(e.mib) for k, e in self.entries.items() if float(e.mib) > 0.0}
                uses = float(sum(v for k, v in self.scopes.items() if k in self.lent and not str(k).startswith(ROOM_SCOPE_PREFIX)))
            general = graph = None
            try:
                from flliper.srt import formhp_pool_census as _pc

                last = _pc.STATE.get("last")
                if last and last.get("rows"):
                    kinds = _pc.private_by_kind(last["rows"])
                    # the post is "reserved - allocated" of the whole allocator (formb16 census): the general cache AND what the private pools
                    # of the weights hold free inside (kinds 'tag' / 'early': on the card, returnable by nobody) -- the graph pools have their own posts
                    general = (float(last["totals"]["general_free"]) + sum(float(v.get("free", 0)) for k, v in kinds.items() if k != "graph")) / MIB
                    graph = float(kinds.get("graph", {}).get("reserved", 0)) / MIB
            except Exception:  # noqa: BLE001 -- no census: those posts are unread
                general = graph = None
            out: List[Tuple[str, float, Optional[float]]] = []
            if "allocator cache" in ent:
                out.append(("allocator cache", ent["allocator cache"], general))
            g = [n for n in self._GRAPH_POOL_POSTS if n in ent]
            if g:
                out.append(("graph pools (" + " + ".join(n.replace("runtime: ", "") for n in g) + ")", sum(ent[n] for n in g), graph))
            if PASS_POST_NAME in ent:
                out.append((PASS_POST_NAME, ent[PASS_POST_NAME], uses))
            if "swap staging room" in ent:
                try:
                    from flliper.srt.layers.moe import formhp_swap_cascade as _sc

                    busy = bool(_sc.staging_pending()[0])
                    out.append(("swap staging room", ent["swap staging room"], ent["swap staging room"] if busy else 0.0))
                except Exception:  # noqa: BLE001 -- the stager is not readable
                    out.append(("swap staging room", ent["swap staging room"], None))
            for n in self._UNREAD_PEAK_POSTS:
                if n in ent:
                    out.append((n, ent[n], None))
            return out
        except Exception:  # noqa: BLE001 -- an instrument
            return []

    def peak_posts_text(self) -> str:
        """``peak posts: <post> <booked> use <now>, ... | unread: <post> <booked>, ... | unused (read) <sum> MiB`` -- '' when there is none."""
        rows = self.peak_posts_use()
        if not rows:
            return ""
        read = [(n, b, u) for n, b, u in rows if u is not None]
        unread = [(n, b) for n, b, u in rows if u is None]
        txt = "peak posts: " + (", ".join(f"{n} {b:.0f} use {u:.0f}" for n, b, u in read) if read else "-")
        if unread:
            txt += " | unread: " + ", ".join(f"{n} {b:.0f}" for n, b in unread)
        return txt + f" | unused (read) {sum(max(0.0, b - u) for _n, b, u in read):.0f} MiB"

    # -- the background thread ------------------------------------------------------------------------------------------------
    def _submit(self, fn: Callable[[], Any], sync: Optional[bool] = None) -> None:
        """Run ``fn`` on the background thread (``async_io``), else inline. Never raises."""
        if sync is None:
            sync = not self.async_io
        if sync:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                logger.debug("%s task skipped: %s", MARK, exc)
            return
        try:
            fut = _io_executor().submit(fn)
            self._futs = [f for f in self._futs if not f.done()] + [fut]
        except Exception as exc:  # noqa: BLE001 -- interpreter shutdown: inline
            logger.debug("%s background thread unavailable (%s): inline", MARK, exc)
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    def flush(self, timeout: float = 30.0) -> None:
        """Wait for the background thread's tasks of this ledger (tests, ``finish``)."""
        for _ in range(4):  # a task may submit another (first serve -> record)
            futs, self._futs = list(self._futs), []
            if not futs:
                return
            for f in futs:
                try:
                    f.result(timeout=timeout)
                except Exception:  # noqa: BLE001
                    pass

    def _first_serve(self) -> None:
        """The plan's OOM step lowering (or the protocol seed) is recorded once the boot serves (the plan never writes)."""
        if no_auto_card(self.card):   # LA12l / LA12B5i5: nothing to record (no step is planned, none is lowered)
            return
        stored, _src = stored_oom_step(card_entry(self.key, self.card, self.path), self.card, self.totals_mib)
        if self.booking.oom_step_mib == stored:
            return
        new = int(self.booking.oom_step_mib)
        st = self._step
        if st is not None and not st.get("caught") and not st.get("rescinded"):
            # L3OOM-1103 (boot 230ap2 attempt one, auto-1103_021336): THIS boot OOMed at capture and its observer raised
            # the card's step for the NEXT boot; the booking above was planned BEFORE that OOM, from the PREVIOUS boot's
            # records, and this sync pushed that stale booking over the raise 45 s later (log: raised 1408 -> 1536,
            # "lowered -> 1408" with the PREVIOUS boot's note). The rule 24.10. keeps a
            # raised step until a later CLEAN loaded boot lowers it stepwise: a raise of THIS boot wins over the stale
            # booking. A caught OOM (back-off held it; MUSS 3) is not such a raise -- its give-back is the rescind's.
            raised = int(st.get("new") or 0)
            if raised > new:
                new = raised
        if new == stored:
            return

        def fn(ent):
            old, _ = stored_oom_step(ent, self.card, self.totals_mib)
            fx = oom_fix_reset(ent)
            ent["oom_step_mib"] = new
            ev = {"kind": "down", "boot": self.boot, "t": time.time(), "old": old, "new": new, "why": self.booking.oom_note}
            if fx is not None and new == fx[0]:
                ev["fix_reset"] = OOM_FIX_ID   # the reset is an event of its own: it ends the run, the fix resets once
            ent.setdefault("events", []).append(ev)
            ent["events"] = ent["events"][-40:]

        try:
            update_card(self.key, self.card, fn, self.path)
            self._emit(f"{MARK} OOM-RESERVE card={self.card} lowered -> {new} MiB ({self.booking.oom_note}) boot={self.boot}")
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s OOM-RESERVE card=%d could not record the lowered step: %s", MARK, self.card, exc)

    def seed_store(self) -> Optional[str]:
        """Review Q1 MUSS 4: a card the store holds no OOM step for, on the rig's card set, gets the protocol's step + the
        whole protocol of this card as "seed" events (nothing of it is lost)."""
        if not self.key or not _seed_applies(self.card, self.totals_mib) or self.card not in SEED_OOM_STEP_MIB or no_auto_card(self.card):
            return None
        res: Dict[str, Any] = {}

        def fn(ent):
            if "oom_step_mib" in ent:
                return
            mib, why = SEED_OOM_STEP_MIB[self.card]
            ent["oom_step_mib"] = int(mib)
            ent["seed"] = why
            ent["events"] = ([{"kind": "seed", "date": d, "old": o, "new": n, "boot": b, "line": ln}
                              for d, c, o, n, b, ln in SEED_OOM_PROTOCOL if c == self.card] + list(ent.get("events") or []))
            res["mib"] = int(mib)

        try:
            update_card(self.key, self.card, fn, self.path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s OOM-RESERVE card=%d could not seed the store: %s", MARK, self.card, exc)
            return None
        if "mib" not in res:
            return None
        return self._emit(f"{MARK} OOM-RESERVE card={self.card} seeded {res['mib']} MiB from the OOM-step protocol "
                          f"({SEED_OOM_STEP_MIB[self.card][1]}) into {self.path or store_path()}")

    def _maybe_record(self, now: float, final: bool = False) -> None:
        """Every 30 s (and at the end / an OOM) the boot record into the store -- on the background thread (review Q1
        MUSS 5: 1-15 ms of flock + JSON per write, never in the forward / peer-serve path); the record is built when the
        write runs, so a late write never carries an older state. ``final``: inline (an OOM may end the process)."""
        if not self.key or (not final and now - self._recorded_t < 30.0):
            return
        self._recorded_t = now
        self._submit(self._record_task, sync=True if final else None)

    def _record_task(self) -> None:
        now = self.clock()
        self._refresh_others(now)
        self._maybe_rescind(now)
        rec = self.boot_record(now)

        def fn(ent):
            boots = [b for b in (ent.get("boots") or []) if str(b.get("boot", "")) != str(self.boot)]
            boots.append(merge_boot_record(ent, rec))
            ent["boots"] = boots[-KEEP_RECORDS:]
            ahead = self._ahead_pool_mib()
            if ahead:
                ent["ahead_pool_mib"] = ahead
            # nemochonk-1221 (k40): the measured boot posts' latest readings -- the next plan of this form books them (``plan_ledger``)
            for item, skey in MEASURED_STORE_KEYS.items():
                if item in self.measured_posts:
                    ent[skey] = round(float(self.measured_posts[item]), 1)
            # nemochonk-1221 (k41): the host's selftest reading (what the model's boot selftest leaves allocated) -- the next plan books it
            if self.role == "host" and _SELFTEST_WS and measured_posts_on():
                ent[SELFTEST_WS_STORE_KEY] = dict(_SELFTEST_WS)

        try:
            update_card(self.key, self.card, fn, self.path)
        except Exception as exc:  # noqa: BLE001 -- a read-only evidence dir: the lines still say it
            logger.debug("%s record skipped: %s", MARK, exc)

    def _refresh_others(self, now: float) -> None:
        """Other processes' bytes on the card (NVML, off the forward path; review Q1 SOLL 2)."""
        if now - self._others_refresh_t < OTHERS_REFRESH_S:
            return
        self._others_refresh_t = now
        reader = getattr(self.mem, "nvml", None)
        if not callable(reader):
            return
        try:
            self._note_others(reader(), now)
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s others refresh skipped: %s", MARK, exc)

    def _ahead_pool_mib(self) -> Optional[int]:
        if self.role != "host":
            return None
        try:
            from flliper.srt import formhp_kv_elastic as KE

            ex = KE.installed()
            b = int(getattr(ex, "ahead_pool_bytes", 0) or 0) if ex is not None else 0
            return ceil_step(b / MIB) if b > 0 else None
        except Exception:  # noqa: BLE001
            return None

    def boot_record(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = self.clock() if now is None else now
        return {"boot": self.boot, "t": time.time(), "role": self.role, "oom": bool(self.oom),
                "ooms": int(self.ooms), "oom_caught": int(self.oom_caught_n), "near_oom_n": int(self.near_oom_n),
                "arm": self.arm, "rev": self.rev,
                "worst": {k: round(v, 1) for k, v in self.worst.items()},
                "capture_idle": self.capture_idle, "worst_cause": dict(self.cause),
                "booked_remainder_mib": int(self.booking.remainder_mib),
                "oom_step_mib": int(self.booking.oom_step_mib),
                "serve_s": 0.0 if self.serve_t0 is None else round(now - self.serve_t0, 1),
                "busy_s": round(float(self.busy_s), 1),
                "min_margin_mib": None if self.min_margin_mib is None else round(self.min_margin_mib, 1),
                "others_max_mib": round(float(self.others_max_mib), 1), "learn_paused": int(self.learn_paused),
                "brach_max_mib": round(float(getattr(self, "brach_max_mib", 0.0) or 0.0), 1),
                # formhp-ledgerlive-1110 (review A6): the basis the deviations of this record were learned on -- booked by the mapped seat pairs (True) or at the configured cap (False)
                "seat_live": self.seat_zones is not None,
                "seat_net_mib": 0.0 if self.seat_zones is None else round(float(self.seat_zones.net_mib()), 1)}

    # -- OOM ----------------------------------------------------------------------------------------------------------------
    def on_oom(self, device: Any = None, alloc: int = 0, device_allocated: int = 0, device_free: int = 0) -> str:
        """The CUDA allocator's OOM observer: name it; raise this card's OOM step in the store by ONE step of 128-256 MiB --
        at most once per boot (review Q1 MUSS 3, small steps, one boot under load per step). Every
        further OOM of the boot is only named. Written inline: the process may end with this OOM."""
        self.ooms += 1
        need = int(alloc) / MIB
        step = int(min(STEP_UP_MAX_MIB, max(STEP_UP_MIN_MIB, ceil_step(need, STEP_UP_MIN_MIB))))
        live = self._step is not None and not self._step.get("rescinded")
        head = (f"{MARK} OOM rank={self.rank} card={self.card} role={self.role} tried {need:.0f} MiB with "
                f"{int(device_free) / MIB:.0f} MiB free (torch allocated {int(device_allocated) / MIB:.0f}) "
                f"booked={self.booked_mib('serve'):.0f} open scopes={self._scopes_txt()} | ")
        if no_auto_card(self.card):   # LA12l / LA12B5i5: an OOM is a BOOKING finding -- named, no reserve raised, nothing written to the store
            self.oom = True
            return self._emit(head + f"OOM-RESERVE card={self.card} NOT raised: {NO_AUTO_NOTE}; the allocation above was not booked by the plan -- find it, book it ooms={self.ooms} boot={self.boot}",
                              logging.ERROR)
        if live:
            # a later OOM of the same boot is named only; if it is not caught the process ends and the grace never runs out
            # (the step stays), so nothing here needs to touch the pending give-back
            st = self._step or {}
            line = (head + f"OOM-RESERVE card={self.card} already raised {st.get('old')} -> {st.get('new')} "
                    f"MiB this boot: named only (at most one step per card and boot) ooms={self.ooms} "
                    f"boot={self.boot}")
            if self.ooms <= 4 or self.ooms % 64 == 0:
                return self._emit(line, logging.ERROR)
            return line
        self.oom = True
        res: Dict[str, int] = {}

        def fn(ent):
            old, _src = stored_oom_step(ent, self.card, self.totals_mib)
            # review H1 (09.11.): raise from the step THIS boot ran with. The plan may have booked less than the store holds (a stepwise lowering or the
            # at-once reset is only written at the first serve sample); a boot that dies before that must not make the store jump two steps (256 -> 384
            # for a boot that ran on 128 and tried 128 + 128)
            try:
                booked_step = int(self.booking.oom_step_mib)
            except (AttributeError, TypeError, ValueError):
                booked_step = old
            old = min(old, max(0, booked_step))
            res["old"], res["new"] = old, old + step
            ent["oom_step_mib"] = old + step
            ent.setdefault("events", []).append({"kind": "up", "boot": self.boot, "t": time.time(), "old": old, "fix": OOM_FIX_ID, "rev": self.rev,
                                                 "new": old + step, "need_mib": round(need, 1),
                                                 "free_mib": round(int(device_free) / MIB, 1),
                                                 "scopes": dict(self.scopes)})
            ent["events"] = ent["events"][-40:]

        try:
            if self.key:
                update_card(self.key, self.card, fn, self.path)
                self._step = {"old": res["old"], "new": res["new"], "t": self.clock(), "caught": False, "rescinded": False}
                self._maybe_record(self.clock(), final=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s OOM-RESERVE card=%d could not record the step: %s", MARK, self.card, exc)
        return self._emit(
            head + f"OOM-RESERVE card={self.card} {res.get('old', '?')} -> {res.get('new', '?')} MiB for the next boot of this "
            f"form (only this card, step {step} MiB, at most one per boot; a back-off that catches it gives "
            f"it back after {OOM_CAUGHT_GRACE_S:.0f} s alive) boot={self.boot}", logging.ERROR)

    def oom_caught(self, why: str) -> Optional[str]:
        """A back-off / fallback caught the last OOM and the process goes on (review Q1 MUSS 3: a caught OOM is no step).
        The step it raised is given back once the boot lived OOM_CAUGHT_GRACE_S after it (background thread): a boot that
        dies in the grace -- the fallback did not save it (formb188c: PEERCOLD FALLBACK, then SIGQUIT) -- keeps the step."""
        self.oom_caught_n += 1
        st = self._step
        if st is not None and not st.get("rescinded") and self._rescind_due is not None:
            # formhp-verein-1111 (review follow-up to 4bd2c9fd0b): a REAL OOM inside the running grace that a back-off caught AGAIN. The snapshot of the first catch is stale (ooms grew since):
            # without this the later rescind would read the caught OOM as 'a further OOM came' and keep the step although the fallback saved the boot twice. The snapshot is taken at
            # THIS catch and the grace runs from it (the boot must live the grace after the LAST caught OOM). An OOM that is NOT caught kills the process or leaves ooms > snapshot.
            snap = int(st.get("ooms_at_catch", self.ooms))
            if self.ooms == snap:
                return None  # no further OOM since the first catch: the pending give-back stays as it is
            if self.ooms == snap + 1:
                # Why exactly +1: every on_oom raises self.ooms by exactly one, so ooms == snapshot + 1 means EXACTLY one further OOM came since the last catch -- and THIS call is the
                # back-off that caught it. Only that single caught OOM may re-snapshot the counter and restart the grace. If ooms grew by MORE than one (snap + 2 or later), at least one
                # OOM between the two catches was never caught: the fallback did not save the boot, so nothing restarts here.
                st["ooms_at_catch"] = self.ooms
                self._rescind_due = self.clock() + OOM_CAUGHT_GRACE_S
                return self._emit(f"{MARK} OOM-CAUGHT card={self.card} by {why}: a further OOM inside the grace was caught too (caught={self.oom_caught_n}); the grace "
                                  f"restarts, the step {st['old']} -> {st['new']} MiB goes back if the boot lives {OOM_CAUGHT_GRACE_S:.0f} s from now boot={self.boot}",
                                  logging.WARNING)
            # ooms > snap + 1: an UNCAUGHT OOM stands between the two catches. The snapshot stays (ooms != snapshot), so _maybe_rescind sees the growth and KEEPS the step -- the mask a
            # blanket "!= " would print (the step goes back although an uncaught OOM remained) is exactly what this branch prevents.
            return self._emit(f"{MARK} OOM-CAUGHT card={self.card} by {why}: an uncaught OOM stands between the catches: the step is kept "
                              f"(ooms {snap} -> {self.ooms}, caught={self.oom_caught_n}) boot={self.boot}", logging.WARNING)
        if st is None or st.get("rescinded"):
            return None  # nothing raised or already given back
        st["caught"] = True
        st["ooms_at_catch"] = self.ooms   # formhp-verein-1111 (review on 65b05d399b): snapshot the OOM counter; rescind only if no further OOM came
        self._rescind_due = self.clock() + OOM_CAUGHT_GRACE_S
        return self._emit(f"{MARK} OOM-CAUGHT card={self.card} by {why}: the step {st['old']} -> {st['new']} MiB goes back "
                          f"if the boot lives {OOM_CAUGHT_GRACE_S:.0f} s (caught={self.oom_caught_n}) boot={self.boot}",
                          logging.WARNING)

    def _maybe_rescind(self, now: float) -> None:
        st, due = self._step, self._rescind_due
        if st is None or due is None or not st.get("caught") or st.get("rescinded") or now < due:
            return
        # formhp-verein-1111 (review on 65b05d399b, pre-existing gap for ALL oom_caught callers): a real fatal OOM raised
        # AFTER the catch (self.ooms grew) means the fallback did not save the boot -- the step STAYS, it is not given back
        # just because the grace elapsed before the next background record. Only rescind when no further OOM came.
        if self.ooms != int(st.get("ooms_at_catch", self.ooms)):
            st["caught"] = False
            self._rescind_due = None
            self._emit(f"{MARK} OOM-RESERVE card={self.card} step {st['old']} -> {st['new']} MiB KEPT: a further OOM came after the catch "
                       f"(ooms {st.get('ooms_at_catch')} -> {self.ooms}), the fallback did not save the boot", logging.WARNING)
            return
        new, old = int(st["new"]), int(st["old"])

        def fn(ent):
            cur, _src = stored_oom_step(ent, self.card, self.totals_mib)
            if cur == new:
                ent["oom_step_mib"] = old
                ent.setdefault("events", []).append({"kind": "caught", "boot": self.boot, "t": time.time(), "old": new,
                                                     "new": old, "why": "caught by a back-off, the boot lived on"})
                ent["events"] = ent["events"][-40:]

        try:
            update_card(self.key, self.card, fn, self.path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s OOM-RESERVE card=%d could not give the caught step back: %s", MARK, self.card, exc)
            return
        st["rescinded"] = True
        self._rescind_due = None
        self.oom = False
        self._emit(f"{MARK} OOM-RESERVE card={self.card} {new} -> {old} MiB back: the OOM was caught and the boot lived "
                   f"{OOM_CAUGHT_GRACE_S:.0f} s on boot={self.boot}")

    def install_oom_observer(self) -> bool:  # the stack line: oom_stack_line below the class
        try:
            import torch

            def _observer(d: Any, a: int, da: int, df: int) -> None:
                try:
                    self.on_oom(d, a, da, df)
                    oom_stack_line(int(a), self._emit)   # (435) WHO asked: the observer runs in the allocating thread
                finally:
                    # §85: one allocator census at the OOM itself (which pool holds the "reserved but unallocated" bytes; snapshot pickle; never raises)
                    try:
                        from flliper.srt import formhp_pool_census as _pc

                        _v = _pc.on_oom(d, a)
                    except Exception:  # noqa: BLE001 -- an instrument
                        _v = None
                    try:   # formhp-pfroom-1113: an allocation the pass's pool does not serve is an OUTSIDE allocation the price must cover (a measured floor)
                        from flliper.srt import formhp_pfpool as _pp_o

                        _pp_o.note_outside_oom(int(a), served_by_pool=bool(_v and (_v.get("serves") or {}).get("kept")))
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass

            torch._C._cuda_attach_out_of_memory_observer(_observer)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s no OOM observer: %s", MARK, exc)
            return False

    def finish(self) -> None:
        self.flush()
        self._maybe_record(self.clock(), final=True)
        self.flush()


# ---------------------------------------------------------------------------------------------------------------------------
# the process's card ledger and the hooks the boot path calls
# ---------------------------------------------------------------------------------------------------------------------------
_CARD: Dict[str, Optional[CardLedger]] = {"ledger": None}

#: plan term -> (booking phase); terms not named here book at 'load'
_TERM_PHASE = {
    "kv": "pools", "gdn+spec": "pools", "allocator cache": "serve", "prefill graph pool": "capture",
    "hc mix transient": "serve", "ple conv transient": "serve", "vision encode transient": "serve",
    "ledger remainder": "serve", "swap staging room": "serve", "sampling verify": "serve", "kv-ahead pool": "serve", "copy-ahead slots": "serve",
    PASS_POST_NAME: "serve",
    "exl3 zero-copy stage": "capture", "exl3 V100 streamed prefill experts": "serve",
    GGUF_KERNELS_ITEM: "capture", GGUF_PASS_ITEM: "serve", GGUF_V100_COLD_ITEM: "serve",
    ARENA_TABLES_ITEM: "capture",                             # (made when the cards open their ways to each other, behind the load)
    RAM_TABLES_ITEM: "capture",                               # (registered when the shared file of the experts is opened)
    "exl3 kernel work buffers": "capture",   # formhp-exl3-1121: allocated by the first tier calls of the warm-up (before READY)
    "dispatch buffer": "load", "corridor": "serve",
    # nemochonk-1221 (k40): the host's measured boot posts -- the plan books the last boot's reading at 'load', the boot re-books its own there
    TAGPOOL_ITEM: "load", OUTSIDE_ITEM: "load", BLOCK_ENDS_ITEM: "load", ARENA_ENDS_ITEM: "load", PRELOAD_ITEM: "init",
    # LA12B5i5 (review A3): side terms book through THIS table (not _RUNTIME_ITEM_PHASE): the V100 world member's graph pools become real at the PEERGRAPH capture, its PF2b stage at the stage's
    # boot capture (install_seat, before READY)
    # formhp-z2r5-1116: the LAND block's temporaries are real at the first LAND of the serve (its buffer at the boot, the smaller part)
    "V100 member: LAND block buffer + batch temporaries": "serve",
    "V100 member: decode graph ladder beyond the peer seed": "capture",
    "peer: the empty part of its exchange window, no longer there (FLLIPER_FORMHP_SHORT_WINDOWS)": "capture",
    "V100 member: its exchange window, pinned into BAR1 (FORMHP-V100-WINDOWS)": "capture",      # v100-direkt-1228 (formhp_plan.V100_WINDOW_ITEM): opened with the exchange region
    "V100 member: landing area for the other cards' experts": "capture",      # v100-direkt-qwen-1228 (formhp_plan.V100_STATION_ITEM): made and checked when the cards open their ways to each other, behind the load
    "V100 member: the driver's tables of its arena in BAR1": "load",      # formhp_plan.V100_ARENA_ITEM: pinned as soon as it is made
    "V100 member: prefill graph pieces beyond the peer seed": "capture",
    # nemochonk-1220 (v17): the Marlin partner's prefill relief block is real at the card's first relieved prefill window (formhp_plan.PEER_RELIEF_ITEM)
    "peer prefill relief block (formhp_pf_relief.PfReliefPeer, kept from the first relieved window)": "serve",
    "peer cold staging in free memory (the card lends no rows)": "serve",      # formhp_partner_lend.STAGE_ITEM
    "peer posts beyond the runtime post (measured together)": "serve",      # nemochonk-422b-1225 (formhp_plan.PEER_SIDE_MEASURED_ITEM)
    "V100 member: PF2b stage (planned + graph pool + pinned windows)": "capture",
}
#: named host runtime items -> phase (the rest of the runtime lump books at 'load': context + modules come first)
_RUNTIME_ITEM_PHASE = {
    "cuda context (outside torch)": "init", "CUDA context + pre-load device buffers (in-process, measured 190b)": "init",
    "attention backends + workspaces": "pools", "draft verify graph": "capture", "post-capture runtime": "capture",
    "exchange region of the V100s' answers (FORMHP-V100-WINDOWS)": "capture",   # v100-direkt-1228 (formhp_plan.MEMBER_INBOX_ITEM): opened with the exchange region, after the pools
    "wide round (graph + key ring)": "capture",               # nemochonk-1223: speculative/formhp_wide_round, recorded behind the drafter rounds
    "penalty tables (token counts + biases of every seat)": "pools",   # speculative/formhp_penalties, made with the drafter's pools
    "live audit: the buffers of its thread (FORMHP-LIVE-AUDIT)": "serve",   # formhp_plan.LIVE_AUDIT_ITEM: taken at the first idle boundary
    "draft meter: the drafter's rows and what they are held against (DS41 DRAFT METER)": "pools",   # formhp_plan.DRAFT_METER_ITEM: made with the drafter
    "C++ round engine recordings (cxxloop)": "capture",       # (formhp_plan.CXXLOOP_RECORD_ITEM): made by the boot's warm rounds, behind the captures
    "prefill wavefront cuBLAS handles + workspaces": "capture", "prefill graph pool": "capture",
    # formhp-capturepool-1106 §96: the shared decode capture pool is recorded lazily after READY (the first selacc / commit graph key): booked at 'serve'
    "decode capture pool (selacc / commit graphs)": "serve",
    "mamba COW copy chunk (bounded intermediate)": "serve",   # formhp-roomoom-1110: the COW copy runs in the decode / prefill forward, booked with the serve posts
    # formhp-pdconc-1029: thread B's backend + cuBLAS are made at detach (prepare_side_at_construction, after the captures, before
    # READY) -- booked at 'load' it read as over-booked by 472 MiB in the load self-test (formb202pd delta=-158)
    "pdconc side thread attention workspace + cuBLAS": "capture",
    "draft vocabulary (order of the head's rows, a byte a draft row)": "capture",   # v100-1224 (formhp_plan.DRAFT_VOCAB_ITEM): made right before the draft's capture
}


def entries_for_card(boot_plan: Any, card: int) -> List[Entry]:
    """The ledger entries of ``card`` from a solved boot plan: its fixed terms (the host runtime lump split into its named
    items) + its expert rows, each with the phase it becomes real in."""
    p = boot_plan.plan
    terms = dict((getattr(p, "card_terms", None) or ())[card]) if getattr(p, "card_terms", None) else {}
    out: List[Entry] = []
    for name, gib in terms.items():
        mib = float(gib) * 1024.0
        if name == "runtime" and card == 0:
            try:
                from flliper.srt.formhp_plan import host_runtime_items_gib

                items = host_runtime_items_gib(p.posts)
            except Exception:  # noqa: BLE001
                items = {}
            named = 0.0
            # nemochonk-1221 (k40): a model profile names the phase an item becomes real in where the table's is not the model's (Mistral Large 5:
            # the exchange region and the cxxloop recordings land after the pools -- booked at 'load' they hid an unbooked use beside them)
            _ph_prof = dict(_model_profile().get("host_item_phases") or {})
            for k, v in items.items():
                out.append(Entry(f"runtime: {k}", float(v) * 1024.0, _ph_prof.get(k) or _RUNTIME_ITEM_PHASE.get(k, "load"),
                                 "plan runtime item" + (" (phase: model profile)" if k in _ph_prof else "")))
                named += float(v) * 1024.0
            out.append(Entry("runtime: unnamed lump (context, modules, non-model torch)", mib - named, "load",
                             "plan runtime post less its named items"))
            continue
        if name == "runtime" and card > 0:
            # the peer runtime post: idle non-expert bytes (driver-reserved, context, torch) at load, the prefill sub-chunk
            # transient + the cold ring at serve, the formb170g idle gap after the capture (formhp_plan.peer_runtime_measured_mib)
            try:
                from flliper.srt import formhp_model_geometry as _fmg
                from flliper.srt import formhp_plan as _fp

                # formhp-planfmt-1031: the BOOT's geometry (the plan's lump was priced from it), not the NVFP4 seed's
                # formhp-ladder3080b-1110 (B1): the 3080 decode graph ladder is its OWN entry (rungs x seed, phase capture) and the idle plan gap is the
                # gap LESS what that entry took over -- the lump (plan peer_runtime_gib) = the sum, no double booking, no second mechanism
                _inp = getattr(boot_plan, "inputs", None)   # the rungs the plan was priced with (BootInputs.peer_ladder_rungs; the caller's own posts carry none: then 0, the gap whole)
                _rungs = int(getattr(_inp, "peer_ladder_rungs", 0) or 0) if _inp is not None and getattr(_inp, "posts", None) is None else 0
                parts = [("runtime: prefill sub-chunk transient", _fp.peer_prefill_transient_mib_for(_fmg.boot_geometry()), "serve"),
                         ("runtime: cold ring", _fp.peer_cold_ring_mib(_fmg.boot_geometry()), "serve"),
                         ("runtime: peer decode graph ladder", _fp.peer_ladder_graph_mib(_rungs), "capture"),
                         (_fp.PEER_LADDER_ZC_ITEM, _fp.peer_ladder_zc_mib(_rungs), "capture"),
                         ("runtime: idle plan gap (formb170g)", _fp.peer_runtime_gap_mib(_rungs), "capture"),
                         # formhp-v100set-1110 (review of pf3080 B4): the 3080 prefill graph pieces, a SEED until the capture books the measurement under the same name
                         (_fp.PEER_PF_PIECES_ITEM, _fp.peer_pf_pieces_seed_mib(_fmg.boot_geometry()), "capture")]
            except Exception:  # noqa: BLE001
                parts = []
            # nemochonk-1219 (q9, e21): a model profile with its own measured peer items books THEM, each in its phase (the lump is their sum:
            # formhp_construct.ML5_POOL_PEER_RUNTIME_ITEMS_MIB) -- the Qwen split above priced a cold ring and a sub-chunk transient no peer of that
            # model holds and left the init / capture phases under the card's use
            _cards = tuple(getattr(p, "cards", None) or ())
            if card < len(_cards) and not bool(getattr(_cards[card], "cold_ring", True)):   # qwen-v100-1223: this card builds no cold ring, its lump has none (formhp_plan.solve_form_hp), nor the zero-copy steps
                parts = [x_ for x_ in parts if x_[0] not in ("runtime: cold ring", _fp.PEER_LADDER_ZC_ITEM)]
            _pitems = _model_profile().get("peer_runtime_items")
            if _pitems:
                parts = [(f"runtime: {str(n_)}", float(m_), str(ph_)) for n_, m_, ph_ in _pitems]
            rest = mib
            for k, v, ph in parts:
                v = max(0.0, min(float(v), rest))
                if v:
                    out.append(Entry(k, v, ph, "plan peer runtime item" + (" (SEED, replaced by the measurement at the capture)" if k == _fp.PEER_PF_PIECES_ITEM else "")))
                    rest -= v
            if rest > 1e-6 or not _pitems:   # (q9) a profile's items ARE the post: no empty rest entry
                out.append(Entry("runtime: idle non-expert (driver-reserved, context, torch)", rest, "load",
                                 "plan peer runtime post less its serve items"))
            continue
        if name.startswith("drafter"):
            kv = float(getattr(p.posts, "dflash2_draft_kv_gib", 0.0) or 0.0) * 1024.0 if "dflash2" in name else 0.0
            # nemochonk-1221 (k40): the MTP ring inside the drafter post (formhp_construct notes its MiB into the model profile) is booked in the
            # phase it becomes real in -- Mistral Large 5: FORMHP-MTP-RING ON after the pools (boot 53b724747d); at 'load-draft' its
            # 288.8 MiB hid the weights pool's inactive blocks of the draft load. No profile / no ring: the post whole at 'load-draft' as before
            _prof = _model_profile()
            ring = 0.0
            if "mtp" in name and _prof.get("mtp_ring_phase"):
                ring = min(max(0.0, float(_prof.get("mtp_ring_mib", 0.0) or 0.0)), max(0.0, mib - kv))
            out.append(Entry(f"{name} weights", mib - kv - ring, "load-draft", "plan"))
            if kv:
                out.append(Entry(f"{name} window-pool KV", kv, "pools-draft", "plan"))
            if ring:
                out.append(Entry(f"{name} K/V ring (FORMHP-MTP-RING)", ring, str(_prof["mtp_ring_phase"]),
                                 "plan: the ring inside the drafter post, booked in the phase it becomes real in (model profile)"))
            continue
        # nemochonk-422b-1225: a measured post below zero takes back what the capture's posts hold too much (formhp_plan.PEER_SIDE_ENV), as soon as they are booked
        out.append(Entry(name, mib, "capture" if mib < 0.0 and name.startswith("peer posts beyond the runtime post") else _TERM_PHASE.get(name, "load"), "plan"))
    try:
        geo = p.geometry
        if not getattr(geo, "uniform_bytes", True) and p.expert_bytes:
            # formhp-expfmt-gguf-1030: per-layer prices (GGUF types) -- the card books its whole expert space in bytes; the
            # per-layer counts fill at most this (formhp_layer_slots.check_layer_booking)
            out.append(Entry("experts", int(p.expert_bytes[card]) / MIB, "load",
                             f"{int(p.expert_bytes[card])} B expert space at per-layer bytes "
                             f"({min(geo.layer_bytes)}..{max(geo.layer_bytes)} B per expert-layer)"))
            return out
        layers = int(p.expert_layers[card]) if p.expert_layers else int(p.slots[card]) * int(p.geometry.num_layers)
        # nemochonk-1220 (v100): an sm70 card's expert-layer is its arena's (FormHPCard.slot_scale: the TurboMind stage's fp16 scale field) -- the plan
        # bought its slots at that price (formhp_plan.solve_form_hp), the book holds the same bytes (gebucht >= belegt once the book holds the built rows)
        try:
            _sc = float(getattr(p.cards[card], "slot_scale", 1.0) or 1.0)
        except Exception:  # noqa: BLE001 -- a plan without its cards: the plan's slot
            _sc = 1.0
        _elb = int(round(int(p.geometry.expert_layer_bytes) * _sc)) if _sc > 1.0 else int(p.geometry.expert_layer_bytes)
        out.append(Entry("experts", layers * _elb / MIB, "load",
                         f"{layers} expert-layers x {_elb} B" + (f" (the card's arena slot: x{_sc:.4f} the plan's {int(p.geometry.expert_layer_bytes)} B)" if _elb != int(p.geometry.expert_layer_bytes) else "")))
    except Exception:  # noqa: BLE001
        pass
    return out


def _seat_fe_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    def last(k: str) -> float:
        v = f.samples.get(k, [])
        return float(v[-1]) if v else 0.0

    extra = (f"card={int(last('card'))} booked_configured_mib={last('booked_configured_mib'):.0f} booked_live_mib={last('booked_live_mib'):.0f} "
             f"credit_mib={last('metric'):.0f} pairs_mapped={int(last('pairs_mapped'))}/{int(last('pairs'))} events={int(f.counters.get('events', 0))} "
             "(the same entries booked for the configured seat cap and for the seat pairs that hold pages; the credit is what the planning, the chunk room and the lenders "
             "may use that the cap-booking held back)")
    from flliper.srt import feature_effect as fe

    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _seat_fe(card: int, configured: float, live: float, credit: float, mapped: int, pairs: int) -> None:
    """FEATURE-EFFECT ``ledger-live``: booked MiB by the configured seats against the seat pairs that are mapped, per card (this rank's)."""
    from flliper.srt import feature_effect as fe

    fe.register(SEAT_FE, "credit_mib", 0.0, None, cost="a few dict operations per seat map / unmap event (never per round, never on the round path)",
                lower_is_better=False, physics_src="the unmapped seat pairs hold no pages: the credit is bytes the card has free", verdict_fn=_seat_fe_verdict)
    fe.count(SEAT_FE, "events")
    fe.observe(SEAT_FE, float(credit))
    fe.observe(SEAT_FE, float(configured), key="booked_configured_mib")
    fe.observe(SEAT_FE, float(live), key="booked_live_mib")
    fe.observe(SEAT_FE, float(card), key="card")
    fe.observe(SEAT_FE, float(mapped), key="pairs_mapped")
    fe.observe(SEAT_FE, float(pairs), key="pairs")


def seat_zones_spec(boot_plan: Any, card: int) -> Optional[SeatZones]:
    """formhp-ledgerlive-1110 (V159, 7xc3c: 8 seats booked, <= 7 live, over-booked -2397 MiB at serve): the seat pairs of the host card that the boot starts UNMAPPED, priced as
    the plan prices them. None (the posts stay booked at the cap) when: not the host card; the switch is off; the plan has no growth zone (the GDN pool is born whole: the
    seats are static, or ``formhp_seats.plan_allows`` said no); the dynamic seats are not armed. What is credited is only what ``formhp_seats`` really leaves virtual at the
    boot: the GDN hot-zone ids above the fixed range (per pair: ``step`` ids x the SSM bytes of one id, all GDN layers; a slot in one piece: its pages) and the K/V ring above the floor seats' chunks (the plan's
    ``kv_ring_bytes`` x ``step`` / cap seats; none when ``FLLIPER_FORMHP_KV_STREAM_SLOTS`` fixes the ring or the ring does not follow the seats). The span-mapped posts (spec
    ring rows, req_to_token), the ``spec verify`` rows and the conv rows of every slot are NOT credited: they are mapped whole at the boot and trimmed only at the engage (24 MiB
    in 7xc3c) -- they stay booked at the cap, the safe direction. The ring part is priced linear in the seats; the arenas hold whole chunks, so the physical ring is never below
    that price. A row of the check in one piece (FORMHP-ONE-PIECE) has pages of its own, 26 MiB: whole until the engage as well, and credited from there on (``row_pair_mib``)."""
    if int(card) != 0 or not seat_live_enabled():
        return None
    try:
        post = getattr(boot_plan, "gdn_post", None)
        sc = getattr(post, "statecache", None)
        zf = int(getattr(sc, "zone_floor", 0) or 0)
        if post is None or sc is None or zf <= 0:
            return None
        from flliper.srt import formhp_seats as _fs

        if not _fs.armed():
            return None
        geom = post.geometry
        layers = max(1, int(geom.layers))
        entry = int(getattr(sc, "entry_bytes", 0) or 0)
        per_layer = entry or int(geom.ssm_slot_bytes) // layers
        zp = _fs.zone_plan(int(post.seats), per_layer, int(sc.granule), track_per_seat=0 if entry else max(0, int(post.slots_per_seat) - 1))
        if zp is None or int(zp.pairs) <= 0 or int(zp.a_floor) != zf:
            return None
        gdn_pair = float(zp.step) * float(entry or int(geom.ssm_slot_bytes)) / MIB
        ring = int(getattr(getattr(boot_plan.plan, "posts", None), "kv_ring_bytes", 0) or 0)
        ring_pair = 0.0
        if ring > 0 and _fs.ring_armed() and not str(os.environ.get("FLLIPER_FORMHP_KV_STREAM_SLOTS", "") or "").strip():
            # the ring above the floor seats, spread over the pairs; a pair rounding past the cap never credits more ring than the cap-floor seats hold
            seats_above = max(0, int(zp.cap_seats) - int(zp.seats_for_pairs(0)))
            ring_pair = float(ring) / float(max(1, int(zp.cap_seats))) * min(float(zp.step), float(seats_above) / float(zp.pairs)) / MIB
        return SeatZones(pairs=int(zp.pairs), step=int(zp.step), cap_seats=int(zp.cap_seats), floor_seats=max(1, int(zp.seats_for_pairs(0))),
                         gdn_pair_mib=gdn_pair, ring_pair_mib=ring_pair, row_pair_mib=float(zp.step) * float(int(getattr(sc, "row_bytes", 0) or 0)) / MIB)
    except Exception as exc:  # noqa: BLE001 -- no credit is the old booking
        logger.debug("%s seat zones not credited: %s: %s", MARK, type(exc).__name__, exc)
        return None


def seat_zones_mapped(pairs: Sequence[int], why: str = "") -> None:
    led = _CARD["ledger"]
    if led is not None:
        led.seat_zones_mapped(pairs, why)


def seat_zones_unmapped(pairs: Sequence[int], why: str = "") -> None:
    led = _CARD["ledger"]
    if led is not None:
        led.seat_zones_unmapped(pairs, why)


def seat_zones_sync(pairs: Sequence[int], why: str = "", pair_mib: Optional[float] = None, ring_seat_mib: Optional[float] = None) -> None:
    led = _CARD["ledger"]
    if led is not None:
        led.seat_zones_sync(pairs, why)
        if pair_mib is not None:
            led.seat_zones_physical(pair_mib, why, ring_seat_mib)


def seat_zones_verify(zone_born: bool, ring_arenas: bool, why: str = "") -> None:
    led = _CARD["ledger"]
    if led is not None:
        led.seat_zones_verify(zone_born, ring_arenas, why)


def seat_capture_open(hot_pairs_unmapped: int) -> None:
    led = _CARD["ledger"]
    if led is not None:
        led.seat_capture_open(hot_pairs_unmapped)


def seat_capture_close() -> None:
    led = _CARD["ledger"]
    if led is not None:
        led.seat_capture_close()


def seat_capture_fit_pairs(n_unmapped: int) -> Optional[int]:
    """formhp-verein-1111: ``CardLedger.seat_capture_fit_pairs`` on THIS process's card; ``n_unmapped`` (nothing to refuse) without an armed ledger."""
    led = _CARD["ledger"]
    return int(n_unmapped) if led is None else led.seat_capture_fit_pairs(n_unmapped)


def plan_hash(pl: PlanLedger, boot_plan: Any = None) -> str:
    """A short hash of the per-card bookings + slots (review Q1 SOLL 4, the cheap half: every rank prints it in its ARMED
    line, so a plan divergence between ranks -- each solves from the shared store -- is visible in one grep)."""
    import hashlib

    parts = [pl.key] + [f"{c.card}:{c.floor_mib}:{c.oom_step_mib}:{c.remainder_mib}:{sorted(c.side_mib.items())}"
                        for c in pl.cards]
    try:
        parts.append(str(tuple(boot_plan.plan.slots)))
    except Exception:  # noqa: BLE001
        pass
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


def arm(boot_plan: Any, role: str, *, rank: int, boot: str = "", path: Optional[str] = None, mem: Any = None,
        observer: bool = True) -> Optional[CardLedger]:
    """Build this process's card ledger from the solved boot plan (called right after ``set_process_boot``)."""
    pl = getattr(boot_plan, "vram_ledger", None)
    if pl is None or not enabled():
        _CARD["ledger"] = None
        return None
    card = card_of_role(role, rank)
    if card >= len(pl.cards):
        return None
    # the boot's id in the store: the launcher's tag, else this arming's wall clock (each card is written by one rank only)
    boot = str(boot or "") or time.strftime("auto-%m%d_%H%M%S")
    if mem is None:
        mem = _TorchMem().pin()  # device index + NVML UUID resolved HERE (the background thread has another current device)
    sp, origin = (path, "arm(path=...)") if path else store_path_info()
    asy = async_enabled()
    led = CardLedger(card=card, role="host" if card == 0 else "peer", rank=rank,
                     nvml_total_mib=int(pl.cards[card].total_mib), booking=pl.cards[card], key=pl.key, boot=boot,
                     mem=mem, path=sp, async_io=asy, async_eval=asy,
                     totals_mib=tuple(int(c.total_mib) for c in pl.cards))
    for e in entries_for_card(boot_plan, card):
        led.book(e.name, e.mib, e.phase, e.source)
    zones = seat_zones_spec(boot_plan, card)          # formhp-ledgerlive-1110: the seat pairs the boot starts unmapped are not booked
    if zones is not None:
        led.seat_zones_arm(zones, "arm: the growth zones are born unmapped, the K/V ring with the floor seats' chunks")
    _CARD["ledger"] = led
    if observer:
        led.install_oom_observer()
    if origin == "tempdir-FALLBACK":
        led._emit(f"{MARK} STORE-VOLATILE rank={rank} card={card}: neither FLLIPER_FORMHP_VRAMLEDGER_FILE nor "
                  f"FLLIPER_PDFLIP_EVIDENCE_DIR is set -- the store is {sp} (a container's tempdir dies with it): the OOM "
                  "steps this boot raises and the learned remainder are LOST for the next boot (the protocol seed stays)",
                  logging.WARNING)
    try:  # §101-V2: pools made from here on are named by their caller (the loads, the captures)
        from flliper.srt import formhp_pool_census as _pc

        _pc.install_origin_hooks()
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    led.seed_store()  # inline: the boot path, before any forward
    led._emit(f"{MARK} ARMED rank={rank} card={card} role={led.role} booked {led.booked_mib('serve'):.0f} of NVML "
              f"{led.nvml_total_mib} MiB in {len(led.entries)} entries, floor {led.floor_mib()} (user reserve "
              f"{pl.cards[card].user_reserve_mib} + near-OOM {NEAR_OOM_MIB} + OOM step {pl.cards[card].oom_step_mib}), runtime "
              f"line {led.runtime_line_mib()} MiB (peak posts held {led.line_peak_posts_mib():.0f}), lendable "
              f"{led.lendable_mib():.0f} MiB; store {sp} ({origin}) key {pl.key} arm={led.arm or '-'} rev={led.rev or '-'} "
              f"plan_hash={plan_hash(pl, boot_plan)}; self-test per phase {'/'.join(PHASES)}, deviation > {led.tol} MiB = "
              f"named line; background thread {'on' if asy else 'off (FLLIPER_FORMHP_VRAMLEDGER_ASYNC=0)'} "
              f"(FLLIPER_FORMHP_VRAMLEDGER=0 = Notaus)")
    led.selftest("init")  # before the weights: driver-reserved + the in-process CUDA context
    return led


#: formhp-chunkhold-1104: = ``formhp_kvstream.KV_LEDGER_SCOPE`` (the persistent K/V staging held between the passes of a prompt; kept as a literal here --
#: the ledger imports no Form B module at load time); a test pins both to the same text
KV_STAGING_HELD_SCOPE = "kv staging held (FORMHP-KVSTREAM)"


def current() -> Optional[CardLedger]:
    return _CARD["ledger"]


def card_of_role(role: str, rank: int) -> int:
    """formhp-peernearoom-1103 (review M4, N partner cards): the ledger card of a role -- host 0, ``peerN`` N (= 1 + seat), a bare
    ``peer`` 1, anything else the TP rank. Same values as before for host / peer1 / peer2."""
    r = str(role or "")
    if r == "host":
        return 0
    if r == "peer":
        return 1
    if r.startswith("peer") and r[4:].isdigit():
        return int(r[4:])
    return int(rank)


def merge_boot_record(ent: Mapping[str, Any], rec: Dict[str, Any]) -> Dict[str, Any]:
    """formhp-peernearoom-1103 (review M3): a boot the host marked as a near-OOM death of this card stays an OOM boot when the card's own (late)
    record write replaces it -- else ``oom_step_for_plan`` would lower the step at once and ``healthy_boot`` would learn from the death boot."""
    old = next((b for b in (ent.get("boots") or []) if str(b.get("boot", "")) == str(rec.get("boot", ""))), None)
    if old is not None and old.get("near_oom_death"):
        rec = dict(rec, oom=True, near_oom_death=True, near_oom_death_why=old.get("near_oom_death_why", ""))
    return rec


def _near_death_switch() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMLEDGER_NEAR_DEATH_STEP.get())
    except Exception:  # noqa: BLE001
        return _switch_on("FLLIPER_FORMHP_VRAMLEDGER_NEAR_DEATH_STEP")


def near_oom_death(card: int, free_peak_mib: float, why: str) -> Optional[str]:
    """formhp-peernearoom-1103: a PEER card's near-OOM death, written by the HOST process (the dead / hung peer cannot write; 230be: its swap thread hung
    in cudaFree, the torch OOM observer -- ``CardLedger.on_oom``, the only other writer of an OOM step -- never fired, so the store kept step 0 for card
    1 and 2). The rule 24.10. OOM strategy: the reserve of ONLY this card goes up by one small step (128-256 MiB: the NEAR-OOM deficit 400 - lowest
    free, rounded up), at most once per card and boot (an OOM step this boot already raised -- the peer's own ``on_oom`` -- is not doubled), logged
    with card, old / new step, the NEAR-OOM figure and the boot. Review M3: the card's record of THIS boot is marked an OOM boot (created when the peer
    never wrote one), so the next boot neither lowers the step (``oom_step_for_plan``) nor learns its remainder from it (``healthy_boot``).
    ``FLLIPER_FORMHP_VRAMLEDGER_NEAR_DEATH_STEP=0`` = named only."""
    led = _CARD["ledger"]
    if led is None or not led.key:
        logger.warning("%s NEAR-OOM-DEATH card=%d not recorded: no armed ledger in this process (%s)", MARK, int(card), why)
        return None
    deficit = float(NEAR_OOM_MIB) - float(free_peak_mib) if float(free_peak_mib) > 0 else float(STEP_UP_MIN_MIB)
    step = int(min(STEP_UP_MAX_MIB, max(STEP_UP_MIN_MIB, ceil_step(max(1.0, deficit), STEP_UP_MIN_MIB))))
    if no_auto_card(int(card)) or not _near_death_switch():
        if no_auto_card(int(card)):
            return led._emit(f"{MARK} NEAR-OOM-DEATH card={int(card)} {why}: OOM-RESERVE card={int(card)} NOT raised: {NO_AUTO_NOTE}; the allocation that took the card below "
                             f"{NEAR_OOM_MIB} MiB (lowest free {float(free_peak_mib):.0f} MiB) was not booked by the plan -- find it, book it boot={led.boot}", logging.ERROR)
        return led._emit(f"{MARK} NEAR-OOM-DEATH card={int(card)} {why}: step {step} MiB NOT raised (FLLIPER_FORMHP_VRAMLEDGER_NEAR_DEATH_STEP=0) "
                         f"boot={led.boot}", logging.ERROR)
    res: Dict[str, Any] = {}

    def fn(ent):
        boots = ent.setdefault("boots", [])
        rec = next((b for b in boots if str(b.get("boot", "")) == str(led.boot)), None)
        if rec is None:
            rec = {"boot": led.boot, "t": time.time(), "role": "peer"}
            boots.append(rec)
        rec.update(oom=True, near_oom_death=True, near_oom_death_why=str(why)[:300])
        ent["boots"] = boots[-KEEP_RECORDS:]                            # review B (small): the same bound as _record_task
        old, _src = stored_oom_step(ent, int(card), led.totals_mib)
        evs = ent.setdefault("events", [])
        if any(str(e.get("boot", "")) == str(led.boot) and str(e.get("kind", "")).startswith("up") for e in evs):
            res["dup"], res["old"], res["new"] = True, old, old
            return
        res["old"], res["new"] = old, old + step
        ent["oom_step_mib"] = old + step
        evs.append({"kind": "up-near-oom-death", "boot": led.boot, "t": time.time(), "old": old, "new": old + step,
                    "free_mib": round(float(free_peak_mib), 1), "why": str(why)[:300]})
        ent["events"] = evs[-40:]

    try:
        update_card(led.key, int(card), fn, led.path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s NEAR-OOM-DEATH card=%d could not record the step: %s", MARK, int(card), exc)
        return None
    if res.get("dup"):
        return led._emit(f"{MARK} NEAR-OOM-DEATH card={int(card)} {why}: this boot already raised the card's OOM step ({res.get('old')} MiB): "
                         f"named only, the boot marked as an OOM boot (at most one step per card and boot) boot={led.boot}", logging.ERROR)
    return led._emit(f"{MARK} NEAR-OOM-DEATH card={int(card)} {why}: OOM-RESERVE card={int(card)} {res.get('old', '?')} -> {res.get('new', '?')} MiB "
                     f"for the next boot of this form (only this card, step {step} MiB = NEAR-OOM deficit "
                     f"{max(0.0, deficit):.0f} MiB rounded up, at most one per boot; the boot is marked an OOM boot; loaded boots without it step "
                     f"it back down) boot={led.boot}", logging.ERROR)


def phase(name: str, idle: bool = True) -> Optional[str]:
    """Boot hook: the self-test at a booking phase (no-op without an armed ledger). ``idle`` False = the hook fired at a prefill pass's forward end."""
    led = _CARD["ledger"]
    if led is None:
        return None
    return led.selftest(name, idle=idle)


def census_phase(tag: str, where: str) -> Optional[str]:
    """``[vram-census] <tag> <where>`` -> the self-test phase ("after load" / "after pools", ``-draft`` tags)."""
    w = str(where)
    base = "load" if "load" in w else "pools" if "pool" in w else None
    if base is None:
        return None
    return phase(base + ("-draft" if "-draft" in str(tag) else ""))


def note_load() -> None:
    """A peer's round start (formhp_peer_graph ``before``): credits the ledger's busy time; no-op without an armed ledger and on the host
    (its forward-end watches count it) -- formhp-peerbusy-1102."""
    led = _CARD["ledger"]
    if led is not None and led.role == "peer":
        led.note_load()


def watch(kind: str = "serve") -> Optional[str]:
    led = _CARD["ledger"]
    if led is None:
        return None
    return led.watch(kind)


def _pool_outside_note() -> str:
    """formhp-pfpartial-1031 (review 7bb567b93/3aaeb3c12/8cefa4279): the prefill pool's last measured bytes outside its pool
    (``formhp_pfpool.STATS["outside_mib"]``) beside a NEAR-OOM -- '' without a pool module or a measured pass."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        v = _pp.STATS.get("outside_mib")
        return "" if v is None else f" pool-outside-last={float(v):.0f} MiB (priced max {_pp.outside_bytes() / MIB:.0f})"
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def close_window(why: str) -> None:
    """formhp-pfpartial-1031: :meth:`CardLedger.close_window` on THIS process's card (no-op without an armed ledger; never raises)."""
    led = _CARD["ledger"]
    if led is not None:
        try:
            led.close_window(why)
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def open_need_beyond_room_mib() -> float:
    """formhp-drvroom-floor-1109: the MiB the OPEN prefill-chunk need still wants from free VRAM -- the chunk fit's priced need (scopes starting with
    ``PREFILL_CHUNK_SCOPE_PREFIX``) less the room's rows lent for it (``ROOM_SCOPE_PREFIX`` scopes: a lent use is paid by them up to their size,
    ``CardLedger.booked_mib``). 0 without an armed ledger / an open need. The kept pass pool is not in it (its bytes are allocated already)."""
    led = _CARD["ledger"]
    if led is None:
        return 0.0
    try:
        with led._lock:
            need = sum(v for k, v in led.scopes.items() if str(k).startswith(PREFILL_CHUNK_SCOPE_PREFIX))
            room = sum(v for k, v in led.scopes.items() if k in led.lent and str(k).startswith(ROOM_SCOPE_PREFIX))
        return max(0.0, float(need) - float(room))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0.0


def open_need_in_room_mib() -> float:
    """qwen-sitzraum-1223: the part of the OPEN prefill-chunk need that the room lent for it pays (``open_need_beyond_room_mib`` is the rest): bytes the driver calls free and the pass is about to
    take. A decode seat asked for in that moment took them (device 23.12.: a room of 1528 MiB lent, a seat pair mapped, 251 MiB left at the pass's peak). 0 without an open need."""
    led = _CARD["ledger"]
    if led is None:
        return 0.0
    try:
        with led._lock:
            need = sum(v for k, v in led.scopes.items() if str(k).startswith(PREFILL_CHUNK_SCOPE_PREFIX))
            room = sum(v for k, v in led.scopes.items() if k in led.lent and str(k).startswith(ROOM_SCOPE_PREFIX))
        return max(0.0, min(float(need), float(room)))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0.0


def card_floor_mib(default: int) -> int:
    """formhp-drvroom-floor-1109: THIS process's card floor (user reserve + near-OOM + OOM step) when the ledger is armed, else ``default``."""
    led = _CARD["ledger"]
    try:
        return int(led.floor_mib()) if led is not None else int(default)
    except Exception:  # noqa: BLE001
        return int(default)


def pass_net(mib: float, against: str = "") -> None:
    """nemochonk-1219 (p6): :meth:`CardLedger.pass_net` on THIS process's card; no-op without an armed ledger. Never raises."""
    led = _CARD["ledger"]
    if led is None:
        return
    try:
        led.pass_net(mib, against)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def rows_room(mib: float) -> None:
    """ds41-1228: :meth:`CardLedger.rows_room` on THIS process's card; no-op without an armed ledger. Never raises."""
    led = _CARD["ledger"]
    if led is None:
        return
    try:
        led.rows_room(mib)
    except Exception:  # noqa: BLE001 -- an instrument (or a stand-in ledger without the notion)
        pass


def lend_net(mib: float, against: str = "") -> None:
    """nemochonk-1222: :meth:`CardLedger.lend_net` on THIS process's card; no-op without an armed ledger. Never raises."""
    led = _CARD["ledger"]
    if led is None:
        return
    try:
        led.lend_net(mib, against)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def held_mib(name: str) -> Optional[float]:
    """formhp-widen-1031: the MiB held under ``name`` on THIS process's card (None without an armed ledger or no such scope)."""
    led = _CARD["ledger"]
    if led is None:
        return None
    with led._lock:
        v = led.scopes.get(name)
    return None if v is None else float(v)


def hold(name: str, mib: float, lent: bool = False, opportunistic: bool = False, reserved: bool = False) -> None:
    """Book ``mib`` under ``name`` until the next ``hold`` of the same name (0 drops it); no-op without an armed ledger. ``reserved`` (k46j): the
    bytes are reserved already (outside the live avail) -- booked, never subtracted again by a live scope decision."""
    led = _CARD["ledger"]
    if led is not None:
        if reserved and _hold_knows_reserved(led.hold):
            led.hold(name, mib, lent=lent, opportunistic=opportunistic, reserved=True)
        else:   # not reserved, or a stand-in ledger without the notion (the tests' fakes): booked as before
            led.hold(name, mib, lent=lent, opportunistic=opportunistic)


def post(name: str, mib: float) -> None:
    """:meth:`CardLedger.post` (nemochonk-1224) on this process's card: booked without asking it. No-op without an armed ledger."""
    led = _CARD["ledger"]
    if led is not None:
        getattr(led, "post", led.hold)(name, mib)   # (a stand-in ledger without the notion is asked, as before)


def name_parts(scope: str, parts: Mapping[str, float]) -> None:
    """:meth:`CardLedger.name_parts` on this process's card. No-op without an armed ledger, or with a stand-in that has no names."""
    fn = getattr(_CARD["ledger"], "name_parts", None)
    if callable(fn):
        fn(scope, parts)


def lent_standing_mib() -> float:
    """MiB that are lent and stand on this process's card now, without the experts' lent rows (``formhp_lend_rows`` knows those better): what the prompts' passes keep for the next one, a stage of the pipeline. All of it goes back
    by itself. 0 without an armed ledger."""
    led = _CARD["ledger"]
    if led is None:
        return 0.0
    with led._lock:
        return float(sum(v for k, v in led.scopes.items() if k in led.lent and k in led.reserved_holds and k != LEND_ROWS_SCOPE))


def stands(name: str, mib: float) -> bool:
    """qwen-1224: does the book hold exactly ``mib`` under ``name`` as a plain hold (``mib`` 0: nothing under it)? Then ``hold(name, mib)`` changes nothing. Asked of the book itself, never of a caller's memory of it.
    False without an armed ledger, for a lent / opportunistic / reserved hold, and where the figure differs by anything at all."""
    led = _CARD["ledger"]
    if led is None:
        return False
    try:
        with led._lock:
            v = led.scopes.get(name)
            if not float(mib) > 0:
                return v is None
            return v is not None and float(v) == float(mib) and not (name in led.lent or name in led.opportunistic or name in (led.__dict__.get("reserved_holds") or ()))
    except Exception:  # noqa: BLE001 -- a stand-in ledger: booked as before
        return False


def _hold_knows_reserved(fn) -> bool:
    """k46j-c: does this ledger's hold() take ``reserved``? Read from the signature (only on a reserved hold, rare), never by catching a
    TypeError -- that would also catch one raised INSIDE the real hold and book the same bytes a second time unreserved."""
    try:
        ps = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(q.name == "reserved" or q.kind is inspect.Parameter.VAR_KEYWORD for q in ps)


def runtime_line_mib(default: int) -> int:
    """The free line runtime lenders keep on THIS process's card: the ledger's when armed, else ``default`` (the old 1-GB
    plan line)."""
    led = _CARD["ledger"]
    return int(led.runtime_line_mib()) if led is not None else int(default)


def oom_step_mib(default: int) -> int:
    led = _CARD["ledger"]
    return int(led.booking.oom_step_mib) if led is not None else int(default)


def scope(name: str, mib: float, lent: bool = False):
    """``with formhp_vram_ledger.scope("peer detach", 100): ...`` -- a no-op context without an armed ledger.
    ``lent=True`` = a lend post covered by room (not refused, formhp-verein-1111)."""
    led = _CARD["ledger"]
    return led.scope(name, mib, lent=lent) if led is not None else contextlib.nullcontext()


def _scope_effect(t_dec: float, outcome: str) -> None:
    """formhp-verein-1111 A-Kosten: every distributor decision on a scope names its COST (design rules §3b: the feature
    names its effect). DECISION_MS is the wall time of one decision (the free reading + cache term + the open-post sums --
    this is what a per-chunk scope pays before it allocates); the counters separate book / refused / unreadable so a boot
    that only refuses is visible without reading the lines. Idempotent register; never raises."""
    try:
        from flliper.srt import feature_effect as _fe

        ms = max(0.0, (time.monotonic() - t_dec) * 1e3)
        _fe.register("vram-scope-decision", "decision_ms", 0.0, None, cost="one NVML/torch reading + open-post sums per scope", lower_is_better=True,
                     physics_src="a scope decides BEFORE it allocates; the reading is its price (formhp-verein-1111)")
        _fe.observe("vram-scope-decision", ms)
        _fe.count("vram-scope-decision", outcome)
    except Exception:  # noqa: BLE001 -- an instrument never holds a booking
        pass


def hard_room_mib(own_scope: str) -> Optional[float]:
    """formhp-k4-overbook-1102: ``CardLedger.hard_room_mib`` on THIS process's card; None without an armed ledger."""
    led = _CARD["ledger"]
    return None if led is None else led.hard_room_mib(own_scope)


def booked_parts(own_scope: str, k: int = 3) -> Optional[Dict[str, Any]]:
    """formhp-ceiling-1112: ``CardLedger.booked_parts`` on THIS process's card; None without an armed ledger."""
    led = _CARD["ledger"]
    return None if led is None else led.booked_parts(own_scope, k)


def top_entries(k: int = 3) -> List[Tuple[str, float]]:
    """formhp-k4-overbook-1102: ``CardLedger.top_entries`` on THIS process's card; [] without an armed ledger."""
    led = _CARD["ledger"]
    return [] if led is None else led.top_entries(k)


def lendable_mib(exclude: str = "") -> Optional[float]:
    """What an opportunistic lend may still take on THIS process's card (``CardLedger.lendable_mib``); None without a ledger."""
    led = _CARD["ledger"]
    return None if led is None else led.lendable_mib(exclude)


def is_oom(exc: Optional[BaseException]) -> bool:
    """A CUDA allocation refusal (torch.OutOfMemoryError, a RuntimeError naming one, cuBLAS ALLOC_FAILED)."""
    if exc is None:
        return False
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    t = str(exc).lower()
    return "out of memory" in t or "alloc_failed" in t


def driver_oom(alloc_bytes: int, why: str) -> Optional[str]:
    """formhp-om1-1113: an allocation the DRIVER refused outside torch's allocator -- ``tms_set_spans`` rc=2 (cuMemCreate out of memory: the arena's / KV's / the
    seats' VMM map). The torch OOM observer (``install_oom_observer``) never sees it, so such a boot died or waited without the card's OOM step moving. Same
    step rule as ``CardLedger.on_oom`` (this card only, one step per boot, 128-256 MiB, written inline, a back-off that catches it gives it back via
    ``oom_caught``). ``alloc_bytes`` = the bytes the map asked for beyond what was mapped. No-op without an armed ledger; never raises."""
    led = _CARD["ledger"]
    if led is None:
        return None
    try:
        if str(_env("FLLIPER_FORMHP_VRAMLEDGER_DRIVER_OOM", "1")).strip().lower() in ("0", "false", "off", "no"):
            return None
        free, alloc = 0, 0
        try:
            free = int(led.mem.free_total()[0])
            alloc = int(led.mem.stats()[0])
        except Exception:  # noqa: BLE001 -- the figures are naming only
            pass
        led._emit(f"{MARK} DRIVER-OOM card={led.card} {why}: the driver refused {max(0, int(alloc_bytes)) / MIB:.0f} MiB with {free / MIB:.0f} MiB free "
                  f"(not a torch allocation: the OOM observer cannot see it; the card's OOM step is raised exactly as for a torch OOM) boot={led.boot}", logging.ERROR)
        return led.on_oom(led.card, int(alloc_bytes), alloc, free)
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def oom_caught(why: str, exc: Optional[BaseException] = None) -> Optional[str]:
    """A back-off / fallback caught an OOM and goes on (review Q1 MUSS 3): the step that OOM raised goes back after the grace.
    With ``exc``: only when it IS an OOM. No-op without an armed ledger; never raises."""
    led = _CARD["ledger"]
    if led is None or (exc is not None and not is_oom(exc)):
        return None
    try:
        return led.oom_caught(why)
    except Exception:  # noqa: BLE001 -- an instrument
        return None


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-oomstack-1201 (435): the allocation's call path beside the OOM line
# ---------------------------------------------------------------------------------------------------------------------------------
OOM_STACK_ENV = "FLLIPER_FORMHP_VRAM_OOM_STACK"
OOM_STACK_MAX = 12          # lines per boot and process
OOM_STACK_FRAMES = 14
_OOM_STACK = {"n": 0, "sizes": {}}


def oom_stack_on() -> bool:
    return str(os.environ.get(OOM_STACK_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def oom_stack_text(frames: int = OOM_STACK_FRAMES) -> str:
    """The Python call path of the CURRENT thread, innermost first, without this module's own frames: ``file:line fn < file:line fn``."""
    import traceback

    out = []
    for fr in reversed(traceback.extract_stack()):
        name = os.path.basename(str(fr.filename))
        if name == os.path.basename(__file__):
            continue
        out.append(f"{name}:{fr.lineno} {fr.name}")
        if len(out) >= int(frames):
            break
    return " < ".join(out)


def oom_stack_line(nbytes: int, emit: Any = None) -> Optional[str]:
    """One line per OOM event with the allocation's call path (the observer is called by the allocator in the allocating thread). Measured Z1E60-Z1E62:
    "VRAMLEDGER OOM ... tried 642 MiB" once per PF2b episode on both 3080 with no way to name the asker from the log. At most ``OOM_STACK_MAX`` lines per
    boot, and a size that was named twice is not named again. Never raises. ``FLLIPER_FORMHP_VRAM_OOM_STACK=0`` = off."""
    try:
        if not oom_stack_on():
            return None
        mib = int(nbytes) >> 20
        seen = _OOM_STACK["sizes"].get(mib, 0)
        if _OOM_STACK["n"] >= OOM_STACK_MAX or seen >= 2:
            return None
        _OOM_STACK["n"] += 1
        _OOM_STACK["sizes"][mib] = seen + 1
        import threading

        line = (f"{MARK} OOM-STACK tried {mib} MiB thread={threading.current_thread().name} (n={_OOM_STACK['n']}; innermost first): "
                f"{oom_stack_text()}")
        (emit or logger.warning)(line)
        return line
    except Exception:  # noqa: BLE001 -- an instrument
        return None
