# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpool-1029: the Form B host's prefill chunk transient in its OWN memory pool (``torch.cuda.MemPool``), released whole
after the pass -- so the chunk room's lent host expert slots come back in full.

Finding (formb178d 77a94990f ``boot_..._1029_021322`` / formb179 4a2d0214d2 ``boot_..._1029_030121``): after every prefill the
chunk room's give-back stopped at "card free 1105-1217 MiB - keep 1408 ... pays no row back"; the rest stayed OWED for the whole
decode (``FORMHP-ROOM-HANDBACK owed_mib`` 1540-1624 MiB after 32k on 178d, 2100-2208 on 179; 236-628 vs 406-1020 MiB between the 4k
latte prompts). The rest follows the general allocator cache the give-back's ``empty_cache`` could NOT return ("general cache
left" 855-1304 MiB on 178d, 1091-2008 on 179; correlation 0.85 over 25 / 28 partial give-backs): the chunk's transient segments,
freed after the pass, were partly re-used by other threads' allocations (fill / KV-AHEAD / swap staging; ``FORMHP-OWED-ALLOC``:
1046 MiB of live blocks pinning them), so the segments could not go back to the driver and the arena rows could not
map into them. Wider chunks (adaptive lend, first-pass lend) left wider segments -> a larger rest.

Here: the forward of a large extend pass runs under ``torch.cuda.use_mem_pool`` of a fresh pool (the host's thread and every
wavefront child thread, each its own pool -- the context routes only the current thread). Nothing outside the pass allocates
into those segments; after the pass the pools are dropped, the last tensor of the pass frees its block, and the next
``empty_cache`` (the chunk room's give-back) returns them to the driver. A pool allocation that does not fit makes the caching
allocator release the general pool's free segments and retry (its OOM path); only the general pool's SPLIT free bytes (free
blocks in segments that also hold live blocks) cannot serve a pool allocation -- FORMHP-CHUNK-FIT books them
(:func:`pinned_general_bytes`). Off: FLLIPER_FORMHP_PF_POOL=0 (the general pool as before). Never a refusal: a pool that cannot
be made or entered runs the pass in the general pool, named once.

formhp-pfpool-fix-1030 (release boot c62f1add8 30.10.: the 58k prompt in 1600-row chunks, 45.5 s, against 14.7-16k with the pool
off): SHARED -- the pass's threads share ONE kept pool routed by the pass's stream (:func:`_stream_routed`; per-thread pools held
the sum of the threads' peaks, 0.9 MiB/row against the general pool's ~0.4); RATCHET -- a pass that grows the kept pools is priced
against the widest pass of the lend (:func:`note_pass`); DOUBLE COUNT -- the kept pools' free bytes are not graph-private
(:func:`kept_pool_ids`) and come back as a credit on the price of a pass the shared pool was cut for (:func:`kept_credit`); EMPTY --
torch 2.11 does not release the general cache on a failed cudaMalloc while a pool routes, so a pool pass priced into the general
cache empties it first (:func:`request_empty`); a small extend inside a lend runs in the kept pool (:func:`_eligible_rows`). The
module note's "the caching allocator releases the general pool's free segments for it" holds only without an active route.

formhp-pfcreep-1031 SIZE CLASS (AWQ boot ``boot_..._dkrnfawqbbar1sw310311339_a1152642b4_1031_133928.D.log`` TP0, PFPOOL PASS
id=38..42: the kept pool grew 102 / 110 / 116 / 122 / 128 MiB per 2624-row pass with ``torch allocated`` flat at 33490 MiB between
the passes and the pass peak flat at 34526 MiB -- no leak): torch never returns a segment of a LIVE private pool
(CUDACachingAllocator ``release_cached_blocks`` frees only pools with use_count 0) and never merges blocks across segments, so an
allocation whose size depends on the CONTEXT rather than the rows -- the QSA indexer's fp32 prefill logits [rows, compressed keys],
rows x prefix bytes below its 128 MiB budget (2624 x 40640 B = 101.7 MiB -> the 102 MiB segment, ... 2624 x 51136 B = 128.0 MiB) --
cuts a new exact-size segment every chunk of one long prompt and strands the last one until the lend's give-back. In the general
pool the per-pass empty_cache would return it; in the kept pool it accumulates (sum of a staircase, ~4 GiB at 1024-row chunks).
:func:`context_buffer` / :func:`class_bytes` carve such a buffer from the front of a power-of-two block while the kept pool routes
the caller: one segment per size class serves every later chunk (stranded at most 16+32+64 MiB per lend). Outside a pool pass the
allocation is the exact one as before. Notaus FLLIPER_FORMHP_PFPOOL_SIZE_CLASS=0. ``creep_mib`` on the PASS line names any other
growth of the kept pool at a width it was already sized for.

formhp-oom229d-1101 (formb229d f237eb10c2: NVFP4 ``boot_..._1101_041320`` OOM at the third PF58 pass, 11584 rows priced 9081
MiB, took >= 9605; INT4 ``boot_..._1101_042407`` OOM at the lend's first wavefront pass, 10752 rows priced 7859, its pool
alone 8200): :func:`price_parts` names every term. Measured over the 1101 boots (WIDEN-PEAK / PASS lines): the pool of a fresh pass
follows the prefill FORM (the wavefront's first range), the outside is bimodal (_OUT_FORM), and the context end does not move
either at equal form (NVFP4 1101_020648 4096/6080 ranges at context 23232 and 33408: pool 6450 / 6446). Rules: OUTSIDE PER FORM
(:func:`outside_price_bytes`, formhp-outtrace-1101; the 2048 MiB seed is gone), FRESH WIDTH (:func:`fresh_floor_mib`), CREDIT CAP (:func:`kept_credit`: the kept pool's free bytes
never pay the outside) and the CONTEXT TERM (:func:`context_term_bytes`: the one context-sized allocation, the QSA indexer's prefill
logits, bounded by one 128 MiB class). Notaus: FLLIPER_FORMHP_PFPOOL_FRESH_CORROB=0, _CREDIT_CAP=0,
_CONTEXT_PRICE=0.
"""
from __future__ import annotations

import bisect
import contextlib
import logging
import os
import sys
import threading
import weakref
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFPOOL"
_LOCK = threading.Lock()
#: the pass in flight: its pools (host thread first, then the children's)
_PASS: Dict[str, Any] = {"active": False, "pools": [], "rows": 0, "stream": 0, "thread": 0}
#: formhp-pf2b-layerbound-1121 (26): threads that run a PF2b stage pass in the partner card's own stage pool (:func:`stage_exempt`)
_STAGE_TLS = threading.local()
#: formhp-pfpool2-1029 REUSE (formb182: a fresh pool per pass cost cudaMalloc + cudaFree of 1-3.7 GiB every pass -- latte
#: prefill median 1841 tok/s per chunk against 3528 with the pool off, formb182p): the pools of a lend, kept across its passes
#: (one per thread: "host" and each child thread's name) and dropped only at the room's give-back (:func:`release`)
_KEPT: Dict[str, Any] = {}
#: formhp-pfpool2-1029 BOOKING: measured pool bytes per row of a pass that grew the pool (max of the recent ones); the seed is
#: above formb182's 0.69-0.89 MiB/row (FORMHP-PFPOOL OWED "pool 1682 MiB, rows 2304" .. "pool 3672 MiB, rows 4130")
SEED_POOL_MIB_PER_ROW = 0.9
#: qwen-1224: a model's own figure where NO boot of it has measured one on this card yet (:func:`arm_seed`), by the architecture its checkpoint declares; any other model starts at the seed above or its plan
#: profile's. Qwen Form B, NVFP4: 73 fresh passes of 8000 rows and more in the boots 2d1c9a3a92, b85770f34f and 667a93d5be (23. / 24.12.) took 0.17-0.337 MiB a row ("WIDEN-PEAK .. peak_mib="), the narrowest
#: of 2000 rows and more 0.43. October's 0.9 priced the first prompt behind a start at 10 090 MiB for 9408 rows: 12 GiB of experts left the 5090, it ran in ten passes instead of five
MODEL_SEED_MIB_PER_ROW = {"Qwen4ExpForConditionalGeneration": 0.45}
#: how much above the largest share of the last boots the first pass is priced; the stored share speaks for widths up to the widest pass / WIDE_KEEP_FRAC, a wider one is priced as before
STORED_MARGIN = 1.1
_BOOT_SEED: Dict[str, Any] = {"model": 0.0, "stored": 0.0, "rows": 0}


def arm_seed(key: Optional[str], architecture: str = "", path: Optional[str] = None) -> str:
    """qwen-1224, at the boot (host rank, once FORMHP-BOOT-MEASURE knows its key): what the passes of this model's last boots on this card took a row at most, or the model's own figure where none has measured
    one. A figure measured once grows old with the kernels; this one is the last boots'. -> the line said. Never raises (nothing stored = the model's figure / the seed)."""
    if not _env_on("FLLIPER_FORMHP_PFPOOL_BOOT_SEED", True):
        _BOOT_SEED.update(model=0.0, stored=0.0, rows=0)
        logger.info("%s SEED %.2f MiB a row for the first wide pass, as before (FLLIPER_FORMHP_PFPOOL_BOOT_SEED=0)", MARK, seed_pool_mib_per_row())
        return "off"
    _BOOT_SEED.update(model=float(MODEL_SEED_MIB_PER_ROW.get(str(architecture or ""), 0.0)), stored=0.0, rows=0)
    got = None
    try:
        from flliper.srt import formhp_boot_measure as _bm

        got = _bm.pool_share(key, path) if key else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s SEED: the last boots' figures could not be read (%s: %s)", MARK, type(exc).__name__, exc)
    if got is not None:
        _BOOT_SEED.update(stored=float(got[0]), rows=int(got[1]))
        upto = int(got[1] / WIDE_KEEP_FRAC)
        said = f"{seed_pool_mib_per_row(upto):.3f} MiB a row for the first wide pass up to {upto} rows = {got[0]:.3f} x {STORED_MARGIN} ({got[2]}); beyond that {seed_pool_mib_per_row(upto + 1):.2f}"
    else:
        said = f"{seed_pool_mib_per_row():.2f} MiB a row for the first wide pass: no boot of this model has measured one on this card (key {key or 'none'}, architecture {architecture or 'unknown'})"
    logger.info("%s SEED %s; the boot's own passes take over from the first on (qwen-1224)", MARK, said)
    return said


def seed_pool_mib_per_row(rows: Optional[int] = None) -> float:
    """What a row of a pass is priced at until THIS boot measured one: the last boots' largest share with a margin (:func:`arm_seed`), for a pass of ``rows`` rows no wider than what they measured; else the
    figure of :func:`_named_seed` -- never below that share. A plan profile's own figure is a floor (that model's price moves up only)."""
    named, floor = _named_seed()
    st = float(_BOOT_SEED["stored"]) * STORED_MARGIN
    if st <= 0.0:
        return named
    if rows is None or int(rows) * WIDE_KEEP_FRAC <= int(_BOOT_SEED["rows"]):
        return max(st, floor)
    return max(st, named)


def _named_seed() -> Tuple[float, float]:
    """(the figure without a stored one, the plan profile's figure or 0). nemochonk-1219 (p6): the pool MiB a row a pass is priced at until THIS boot measured one. ``SEED_POOL_MIB_PER_ROW`` is the Qwen Form B
    boots' value (formb182: 0.69-0.89 MiB/row); a boot whose model plan profile names its own (``formhp_plan.model_profile()``, key
    ``pool_seed_mib_per_row``: set by the boot plan before anything is priced) starts there. Mistral Large 5, device 19.12.
    (boot_prefill3_283d95c1cd): 124 x "FORMHP-PFPOOL PASS ... mib_per_row=" 0.2575-0.3229, yet the first passes of the boot were held at
    0.90 x rows ("CHUNK-FIT rows=1459 need=1313 MiB ... [pool terms: ratio 1313", "{'kept pass pool': 454, 'prefill chunk': 2005}") -- VRAM
    booked for the pass that it never takes. No profile / no such key / an unreadable one: the seed as before."""
    try:
        from flliper.srt import formhp_plan as _fp

        prof = getattr(_fp, "model_profile", None)
        v = float((prof() if callable(prof) else {}).get("pool_seed_mib_per_row") or 0.0)
        if v > 0.0:
            return v, v
    except Exception:  # noqa: BLE001 -- no profile: the seed
        pass
    return float(_BOOT_SEED["model"]) or SEED_POOL_MIB_PER_ROW, 0.0
_RATIO: List[float] = []
RATIO_KEEP = 16
#: formhp-chunkfit-1031 POOL LINE: (rows, pool MiB) of the passes :func:`note_pass` learned from (the same denominator and fixed
#: term as ``_RATIO``) -- their upper line a + b x rows prices a width inside 2x their rows (:func:`line_mib`)
_PTS: List[tuple] = []
#: nemochonk-422b-1222: {width class of 256 rows: (rows, pool MiB)} -- the dearest pass of each width of the whole boot (``_PTS`` forgets: after a few cheap
#: text passes the warm-up's random tokens would be gone from the price)
_SAT_TOP: Dict[int, Tuple[int, float]] = {}


def _note_sat(rows: int, mib: float) -> None:
    k = int(rows) // 256
    if k not in _SAT_TOP or float(mib) > _SAT_TOP[k][1]:
        _SAT_TOP[k] = (int(rows), float(mib))


#: formhp-pfpool-fix-1030 RATCHET: the rows of the largest pass of the CURRENT lend (reset at :func:`release`). A pass that grows
#: the kept pools is priced against the largest pass the pools were already sized for, not against its own rows: the release
#: boot (c62f1add8, 30.10.) priced 1664 rows at 8670 MiB (5.2 MiB/row) because a 1550-row pass grew the pools a 7360-row
#: pass had sized (kept 8670 MiB / 1664 rows) -- every later chunk of the 58k prompt was 1600 rows (45.5 s instead of ~10 s).
_LEND: Dict[str, int] = {"rows_max": 0}
#: formhp-pfpool-outside-1030 OUTSIDE: the last pool pass (its reserved bytes after the empty, the kept pools' bytes before /
#: after) and the measured card bytes a pool pass took OUTSIDE its pool beyond CHUNK-FIT's side books (max of the recent ones).
#: formb211a 9dbfef802: a 10752-row first pass of a lend priced 9108 MiB (pool 0.837 MiB/row; it took 8118) reached
#: PDFLIP-VRAM-PEAK peak_reserved 45246 MiB -> FORMHP-VRAMLEDGER NEAR-OOM "free at the peak 191 MiB" (5-27 MiB at three later
#: prompts, alloc_retries=1): the side streams' and other threads' allocations land in the general pool beside the pool, and
#: max(allocated price, pool price) carried none of them.
_LASTPASS: Dict[str, int] = {"id": 0, "res_start": 0, "pool_start": 0, "pool_after": 0, "rows": 0, "emptied": 0,
                             "cache_start": 0, "creep": 0, "ctx_end": 0, "returned": 0, "own_peak": 0}
_OUTSIDE: List[int] = []
#: formhp-w64-1103 PASS PEAK (230at 5d5ab8d59, PASS id=125: a SHRINK-DROP pass of 2560 rows recorded outside_gross 8652 MiB -- "peak_reserved_mib=41014"
#: was the reserved bytes BEFORE the drop (kept pool 10798 MiB, the decision's watch opened beside it), res_start 30350 after it; the pass's own trace
#: (OUTTRACE id=125) took +2180 on its stream and +28 beside it). The outside and the WIDEN peak are a reading of the PASS: a peak watch opened at the pass
#: start (after the drop / WIDEN / empty, when ``res_start`` is read), read when CHUNK-FIT hands its decision's peak to :func:`note_outside`.
_PASS_PEAK: Dict[str, Any] = {"watch": None, "id": 0, "alloc0": 0, "active0": 0, "alloc_peak": -1, "active_peak": -1}
#: formhp-roomsmall-1104 RS-4: the last SMALL extend pass (64 <= rows < MIN_SAMPLE_ROWS) measured over the FORWARD ITSELF -- the peak watch opens at
#: the scope entry and is read when the forward ends, so decode rounds, swap staging and KV-ahead that run AFTER the pass (each booked on its own:
#: CHUNK-FIT's side-booked line) never lift the point. CHUNK-FIT reads it in ``_note_small_pass`` instead of the decision's decide-to-decide window.
#: ``armed`` (review RV-3): 1 once the counter has worked -- with it, a small pass without a pass_scope reading gives NO point (graph replay, nested
#: scope); the decision-window fallback is only for environments without the counter (CPU tests).
_SMALLPASS: Dict[str, int] = {"id": 0, "rows": 0, "peak_alloc": 0, "base_alloc": 0, "peak_res": 0, "base_res": 0, "staged": 0, "freed": -1, "live": 0, "armed": 0}
#: the small window currently open (RV-4(i): _pass_scope_inner re-bases it after the WIDEN / drop / empty; _small_window_end reads and clears it)
_SMALLWIN: Dict[str, Any] = {"cur": None}
#: formhp-streamdrop-1102: the CUDA stream the kept shared pass pool's segments were cut on (0 = none kept / unknown). A pool's free blocks serve only
#: allocations on the stream that cut them (torch's BlockPool is ordered by stream first: ``get_free_block`` skips a block of another stream), so a
#: pass on another stream finds the pool empty and cuts fresh segments beside it.
_POOL_STREAM: Dict[str, Optional[int]] = {"h": None}  # None = no pool kept / stream unknown; 0 = the legacy default stream (review 02.11.: a real stream)
#: formhp-widen-1031 WIDEN PEAK: per fresh-pool pass (a lend's first pass or a WIDEN: the kept pool was empty before it) the card
#: bytes it took per row -- its reserved peak over the reserved bytes at its start, less CHUNK-FIT's side books (booked apart) --
#: learned per boot (the max of the recent ones). formb227 NVFP4 (boot_..._1031_213049.D.log): id=6 11200 rows +10700 MiB (pool
#: 8216 + outside 2484), id=10 10752 rows +10436 MiB; the 10816-row WIDEN after them died in a CUDA OOM (23 MiB free).
_WIDEN: List[float] = []
#: formhp-widen-1031 WIDEN RETURN: share of the kept shared pool's wholly free segments a WIDEN really gave back to the card
#: (reserved before the drop - reserved after the empty, over the wholly free bytes), min of the recent ones; 1.0 until measured
_WIDEN_RET: List[float] = []
#: formhp-oom229d-1101 FRESH (formb229d NVFP4 boot_..._1101_041320 + INT4 boot_..._1101_042407, both OOM in the PF58 prompt): the
#: fresh-pool passes measured (rows, context end, net MiB = WIDEN-PEAK pool + outside, side books apart), boot-wide (recent
#: RATIO_KEEP). They corroborate a width (:func:`fresh_floor_mib`) and carry the context reference of :func:`context_term_bytes`.
_FRESH: List[tuple] = []
#: formhp-oom229d-1101: the rows of every pass that started a fresh pool (:func:`note_pass` with an empty pool before it) -- they
#: corroborate a width as well, also when no peak reading reached :func:`note_outside` (recent RATIO_KEEP)
_FRESH_ROWS: List[int] = []
#: formhp-oom229d-1101 CONTEXT: the prefix rows of the first request of the pass CHUNK-FIT decides (``formhp_chunk_fit.ChunkFit.decide``
#: ``first_prefix``); the pass that follows records ``prefix + rows`` as its context end
_CTX: Dict[str, int] = {"prefix": 0}
#: formhp-oom229d-1101: the QSA indexer's prefill logits geometry (``QSAIndexer.__init__``): compress ratio, the logits budget of one
#: row slice (qsa_indexer._QSA_PREFILL_LOGITS_BUDGET_BYTES) and the row padding (tilelang block_q); ratio 0 = no QSA, no context term
_QSA: Dict[str, int] = {"ratio": 0, "budget": 0, "block_q": 1}
#: formhp-outtrace-1101 OUTSIDE PER FORM (replaces formhp-oom229d-1101's OUTSIDE SEED, a flat 2048 MiB from 7168 rows on -- a blanket
#: reserve the rule of 24.10. forbids). The
#: measured outside (PASS outside_mib) is BIMODAL at one width (NVFP4 1101_031038: 8960 rows 244 and 1818; 1101_025923 never above 538
#: in 16 passes; AWQ 2107-3729; never high below 8256 rows) and its source is not yet named (FORMHP-PFPOOL OUTTRACE names it). The
#: price learns it per prefill FORM -- wavefront ranges K and the largest range's rows, boot-wide (that form's own max; a form not yet
#: run: the wider forms of the same K, else the boot's measured max). Nothing is kept free for a mode no pass of the boot showed:
#: the plan line (formhp_chunk_fit.plan_line_mib, ~1 GB) is the soft margin, the stepwise OOM reserve the crash rule.
_OUT_FORM: Dict[tuple, int] = {}
#: formhp-outclean-1102 OUTSIDE WITHOUT EMPTY (formb230x boot_..._1102_062706: 18 measured pool passes -- the 14 with emptied=0 took
#: 0-60 MiB outside their pool, the 4 with emptied=1 took 712-996: the general cache had just gone back to the driver
#: (:func:`_empty_before`) and the decode beside the pass re-took its working set by cudaMalloc during it). That emptied-pass max (996)
#: became the boot max, every narrower unmeasured form inherited it, and 1859 of 1883 passes ran at 64 rows (avail 280-755 MiB). The
#: same per-form max, but only of passes WITHOUT an empty before them: the price of a pass inside the kept pool (it reaches neither a
#: fresh pool nor the general cache, so nothing is emptied before it). A fresh-pool pass keeps the all-pass price.
_OUT_FORM_CLEAN: Dict[tuple, int] = {}
#: largest-range buckets of the per-form outside (rows)
OUT_FORM_BUCKET_ROWS = 512
#: formhp-w64g-1103 OUTSIDE WINDOW (risk 2 of w64, 230at: one wrong reading -- 8049 MiB, PASS id=125 -- stood as the k=1 price for the rest of
#: the boot, 232 decisions at 64 rows): the price of a form is the max of the last OUT_FORM_KEEP readings OF THAT FORM (counted in passes of the
#: form, never in time). A real outside that recurs at least once in OUT_FORM_KEEP passes of its form stays in the price; a one-off leaves it
#: after OUT_FORM_KEEP further passes of the form. ``_OUT_FORM`` / ``_OUT_FORM_CLEAN`` keep the priced value (the window max) per form.
#: The all-pass table keeps one window per pass CLASS (emptied / not emptied before the pass) and prices their max: an emptied pass's outside
#: (230x: 712-996 MiB, the decode re-taking its working set after the empty -- the mode a fresh-pool pass meets) ages out only after
#: OUT_FORM_KEEP further EMPTIED passes of the form, never because clean passes of the same form ran in between.
OUT_FORM_KEEP = 8
_OUT_FORM_WIN: Dict[tuple, Dict[str, List[int]]] = {}
_OUT_FORM_CLEAN_WIN: Dict[tuple, List[int]] = {}
#: formhp-roomalias-1111 B2: the ART of every kept pool -- "alias" (made over the room alias, it rides the lent arena cells) or
#: "plain" (the stock torch MemPool). Keyed by id(pool): ``_new_pool`` knows the object, not the slot its caller picks. CHUNK-FIT
#: counts the alias room only while every kept pool rides the alias (``active_pool_is_alias``); plain keeps that only the alias
#: lends, so an alias-era drop of the plain ones is due once the alias carries ranges (``drop_plain_kept_pools``).
_KIND: Dict[int, str] = {}
#: formhp-roomalias-1111 B6: the pass-end events of the streams that ran a pass (one torch.cuda.Event per pass exit, oldest
#: beyond FENCE_KEEP falls away). ``fence_wait`` is the QUIESCE the arena's alias hand-back waits for before it unregisters
#: cells -- fhpr_free itself synchronizes nothing, the event is what orders "the pass is done writing" against the rewrite.
#: It does NOT replace empty_cache (that stays the give-back's trim); it is an event, not a timer.
FENCE_KEEP = 8
_FENCE: List[Any] = []
#: formhp-roomalias-1111 B2: ONE helper thread waits the open pass-end events out; while it runs, a further
#: fence_wait call starts nothing (the flag prevents the double start -- one thread per drain, never one per call).
_FENCE_WAITER: Dict[str, bool] = {"on": False}
#: counters + the last pass (``last_pool_mib``: the pools' reserved bytes at the pass end, all of it returned after the pass)
STATS: Dict[str, Any] = {"passes": 0, "children": 0, "failed": 0, "last_pool_mib": 0.0, "last_rows": 0, "max_pool_mib": 0.0,
                         "alias_pools": 0}
_SAID: Dict[str, bool] = {}

# formhp-kernrest-1031 SHUTDOWN: the kept pools are module globals; the interpreter's module teardown must not be what deletes them
# (``MemPool::~MemPool`` -> release_block -> std::terminate, peers TP1/TP2 of boot ..._1031_132322.D.log). See formhp_pool_exit.
from flliper.srt import formhp_pool_exit as _pool_exit  # noqa: E402


from flliper.srt import formhp_pass_price as _PASS_PRICE
from flliper.srt import formhp_piece as _PIECE  # noqa: E402  (qwen-1224: passes above the scheduler's piece)
from flliper.srt import formhp_price_memo as _PM  # noqa: E402  (nemochonk-1223: one width decision works every price out once)


def _price_moves() -> tuple:
    """What a price reads and a decision itself may change: the drop it assumes, the kept pools, the lend's widest pass."""
    return (_DROP["assume"], "pass" in _KEPT, bool(_KEPT), _LEND["rows_max"])


@_PM.once()
def _env_on(name: str, default: bool = True) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get(name, "") or "").strip().lower()
        return default if not raw else raw not in ("0", "false", "off", "no")


def min_rows() -> int:
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_PF_POOL_MIN_ROWS.get()))
    except Exception:  # noqa: BLE001
        try:
            return max(0, int(os.environ.get("FLLIPER_FORMHP_PF_POOL_MIN_ROWS", "") or 1024))
        except ValueError:
            return 1024


def on() -> bool:
    """FLLIPER_FORMHP_PF_POOL (default on) and a torch with ``MemPool`` / ``use_mem_pool``."""
    if not _env_on("FLLIPER_FORMHP_PF_POOL"):
        return False
    try:
        import torch

        return hasattr(torch.cuda, "MemPool") and hasattr(torch.cuda, "use_mem_pool") and torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def active() -> bool:
    return bool(_PASS["active"])


def _say_once(key: str, msg: str, *args: Any) -> None:
    if not _SAID.get(key):
        _SAID[key] = True
        logger.warning(msg, *args)


def _capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


#: nemochonk-1222: pool id -> (alloc_stamp before the read, the pool (weak), its segment list) -- see _pool_snapshot
_SNAP_MEMO: Dict[Any, Tuple[Any, Any, Any]] = {}


def _pool_snapshot(pool: Any) -> Any:
    """formhp-pfpoolsnap-1102: ``MemPool.snapshot()`` of the kept pools WITHOUT allocation traces. ``torch.cuda.MemPool.snapshot``
    defaults to ``include_traces=True`` (218-492 ms with the OWED-ALLOC history armed) and it ran per chunk-fit decision
    (``kept_free_bytes``) and in ``pass_scope``; every caller reads only block / segment SIZES and states, which are the same
    without traces. An older torch (``snapshot(self)`` without the argument) gets the plain call. Notaus
    ``FLLIPER_FORMHP_PFPOOL_SNAP_NOTRACES=0`` = the old call with traces (default on)."""
    # formhp-segv3-1109: torch 2.11's snapshot binding takes a reference from the pool-id ints (pytorch#198372); the wrapper gives it
    # back (installed by ModelRunner; here once more for any other process -- a flag check after the first)
    from flliper.srt.utils import torch_snapshot_refs as _snap_refs

    _snap_refs.install()
    # nemochonk-1222: one decision asks for the kept pool's list five times (surplus, kept free, general cache, credit, drop): the same list while the
    # allocator did nothing in between (formhp_side_mem.alloc_stamp); without its counters each call reads, as before
    stamp, key = None, None
    try:
        from flliper.srt import formhp_side_mem as _sm

        stamp, key = _sm.alloc_stamp(), tuple(int(x) for x in pool.id)
    except Exception:  # noqa: BLE001 -- no counters / a stand-in pool: read
        stamp = None
    if stamp is not None:
        m = _SNAP_MEMO.get(key)
        if m is not None and m[0] == stamp and m[1]() is pool:
            STATS["snap_same"] = int(STATS.get("snap_same", 0)) + 1
            return m[2]
    if not _env_on("FLLIPER_FORMHP_PFPOOL_SNAP_NOTRACES"):
        segs = pool.snapshot()
    else:
        try:
            segs = pool.snapshot(include_traces=False)
        except TypeError:
            segs = pool.snapshot()
    if stamp is not None:
        for k in [k for k, m in _SNAP_MEMO.items() if m[1]() is None or k == key]:
            del _SNAP_MEMO[k]
        _SNAP_MEMO[key] = (stamp, weakref.ref(pool), segs)
    return segs


def snapshots_idle() -> int:
    """nemochonk-1222: the kept pools' lists read while the server stands idle, for the next width decision (:func:`_pool_snapshot` hands them out as long as
    no block moves). -> pools read."""
    with _LOCK:
        pools = list(_KEPT.values())
    for p in pools:
        _pool_snapshot(p)
    return len(pools)


def _pool_bytes(pool: Any) -> int:
    """The pool's reserved bytes (its segments) from ``MemPool.snapshot()``; 0 when unreadable."""
    try:
        return int(sum(int(s.get("total_size", 0) or 0) for s in _pool_snapshot(pool)))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


def shared_on() -> bool:
    """formhp-pfpool-fix-1030 SHARED (FLLIPER_FORMHP_PF_POOL_SHARED, default on): the pass's threads share ONE pool."""
    return _env_on("FLLIPER_FORMHP_PF_POOL_SHARED")


def _stream_api(torch_mod: Any) -> Optional[Any]:
    """``(begin, end, release)`` of torch's stream-filtered pool routing (``torch._C._cuda_beginAllocateCurrentStreamToPool`` /
    ``_cuda_endAllocateToPool`` / ``_cuda_releasePool`` -- what ``use_mem_pool`` calls, with the CURRENT STREAM as the filter in place
    of the current thread); None when this torch has none of it (then every thread keeps its own pool)."""
    c = getattr(torch_mod, "_C", None)
    names = ("_cuda_beginAllocateCurrentStreamToPool", "_cuda_endAllocateToPool", "_cuda_releasePool")
    if c is None or not all(hasattr(c, n) for n in names) or not hasattr(torch_mod.cuda, "current_stream"):
        return None
    return tuple(getattr(c, n) for n in names)


def _stream_handle(torch_mod: Any) -> Optional[int]:
    """The current stream's CUDA handle (0 = the legacy default stream -- a real stream; None = unreadable)."""
    try:
        return int(getattr(torch_mod.cuda.current_stream(), "cuda_stream", 0) or 0)
    except Exception:  # noqa: BLE001
        return None


def _new_pool(torch_mod: Any) -> Any:
    """formhp-roomalias-1111: one kept pool. With the room alias up and regions of lent arena rows registered
    (``formhp_room_alias.enabled()`` and ``total_bytes() > 0``), the pool rides the alias allocator:
    ``formhp_room_alias.get(create=False).make_pool()`` -- the alias singleton may hand back None for its pool, and the
    singleton itself may be None; every absence falls back to the stock ``torch.cuda.MemPool()``. A missing module is the
    old way too: the lazy import sits in a try/except, never an exception out of here. Each pool made on the alias
    allocator is counted in STATS["alias_pools"]."""
    try:
        from flliper.srt import formhp_room_alias as _ra

        if _ra.enabled() and _ra.total_bytes() > 0:
            alias = _ra.get(create=False)
            pool = alias.make_pool() if alias is not None else None
            if pool is not None:
                STATS["alias_pools"] = int(STATS.get("alias_pools", 0)) + 1
                _KIND[id(pool)] = "alias"  # formhp-roomalias-1111 B2: every kept pool carries its ART
                return pool
    except Exception:  # noqa: BLE001 -- alias not up: the stock pool, never a refusal of the pass
        pass
    pool = torch_mod.cuda.MemPool()
    try:
        _KIND[id(pool)] = "plain"
    except Exception:  # noqa: BLE001 -- an unhashable stand-in: the kind tables stay a reader-side hint
        pass
    return pool


def pool_kinds() -> List[str]:
    """formhp-roomalias-1111 B2: the ART of every kept pool, in ``_KEPT`` order ("alias" | "plain"); a pool kept without a mark
    (made before the mark existed, or put into ``_KEPT`` directly by a test) counts as plain."""
    with _LOCK:
        return [_KIND.get(id(p), "plain") for p in _KEPT.values()]


def active_pool_is_alias() -> bool:
    """formhp-roomalias-1111 B2/P3: does the pass room ride the alias? True when AT LEAST ONE kept pool exists and ALL of them
    are alias pools; when NO pool is kept yet: True while the alias carries registered ranges (the next pool is made through it,
    see :func:`_new_pool`) -- with neither alias ranges nor pools there is nothing alias-backed to count, and an unreadable alias
    answer counts as True (the old plain sum then holds anyway). Never raises."""
    try:
        tb: Optional[int] = None
        try:
            from flliper.srt import formhp_room_alias as _ra

            fn = getattr(_ra, "total_bytes", None)
            tb = int(fn()) if callable(fn) else None
        except Exception:  # noqa: BLE001 -- alias unreadable: decided by the kept pools alone
            tb = None
        with _LOCK:
            kinds = [_KIND.get(id(p), "plain") for p in _KEPT.values()]
        if kinds:
            return all(k == "alias" for k in kinds)
        return True if tb is None else tb > 0
    except Exception:  # noqa: BLE001 -- never a refusal: the alias room may count
        return True


def drop_plain_kept_pools(why: str) -> int:
    """formhp-roomalias-1111 B2: the alias carried its first ranges -- kept pools that are plain stock MemPools only held the
    OLD shape: when NO pass runs, they go by the lend's give-back (:func:`release`, same rules: never during a pass, never while
    capturing matters to it). -> the released bytes from ``release``; 0 when no pass is in flight and no plain pool is kept, a
    missing layer, anything unreadable. Never raises."""
    try:
        plain = False
        with _LOCK:
            active = bool(_PASS["active"])
            plain = any(_KIND.get(id(p), "plain") == "plain" for p in _KEPT.values())
        if active or not plain:
            return 0
        return int(release(why))
    except Exception:  # noqa: BLE001 -- an instrument of the pool side, never a failed lend commit
        return 0


def _fence_note() -> None:
    """formhp-roomalias-1111 B6: record the pass-END event of the CURRENT stream (what :func:`fence_wait` waits for). An Event
    the torch cannot make just means the fence is satisfied by the pass end itself. Never raises."""
    try:
        import torch

        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        with _LOCK:
            _FENCE.append(ev)
            del _FENCE[:-FENCE_KEEP]  # keep the newest FENCE_KEEP exits; older ones are quiet long since
    except Exception:  # noqa: BLE001 -- no event seam: the alias hand-back's fence reads as quiet
        pass


def fence_open() -> bool:
    """formhp-roomalias-hf7a-1112 (condition 2, B7): SIDE-EFFECT-FREE look at the recorded pass-END events -- True when at
    least one is still open (``query()`` False), else False. It removes nothing from ``_FENCE``, starts no helper thread, moves no
    epoch and never blocks: the arena asks it BEFORE it unregisters returning ranges, so an open pass-end refuses the quiesce at
    once, with no remove / re-add round trip at the alias. An event without a query seam or an unreadable one counts as NOT open
    here (:func:`fence_wait` is the call that waits those out through its helper thread). Never raises (False)."""
    try:
        with _LOCK:
            pending = list(_FENCE)
        for ev in pending:
            fn = getattr(ev, "query", None)
            if fn is None:
                continue
            try:
                if not bool(fn()):
                    return True
            except Exception:  # noqa: BLE001 -- unreadable reads as quiet, like fence_wait's pre-check
                continue
        return False
    except Exception:  # noqa: BLE001
        return False


def fence_wait(timeout_s: float = 5.0) -> bool:
    """formhp-roomalias-1111 B2/A2: quiesce the recorded pass-END events BEFORE the arena rewrites or unregisters alias cells --
    a pass still writing its rows must be done when its cells change hands. THIS CALL NEVER BLOCKS: ``query()`` every recorded
    event; all quiet (or none recorded) -> True and the finished ones leave the list. ANY event still open -> the call returns
    False RIGHT away (no join on the calling scheduler thread); the caller (``ArenaRows.alias_quiesce``) treats False like every
    named refusal: busy latch, ask again at the next event. Waiting the open ones out is ONE helper thread's job
    (:data:`_FENCE_WAITER` keeps a second call from starting a second thread for the same events): after each event's
    ``synchronize()`` returns it removes that event from ``_FENCE`` -- finished events leave the list, STILL-OPEN ones stay for
    the next call -- and once its events are synced it sets the wake: :func:`formhp_room_alias.note_event` under
    ``"fence-quiet"`` moves the epoch, which lifts the arena's busy latch over the next decision, and the existing side-job
    seam is kicked the way ``formhp_handback_side.side_read_ended`` kicks it (one ``kick(JOB)``, no timer, no poll). An event
    the driver already ordered reads as quiet; an event without a query seam is waited through the helper thread too. Never
    raises; ``timeout_s`` keeps its seam for callers (the waiting itself lives on the helper thread now)."""
    try:
        def _q(ev):
            fn = getattr(ev, "query", None)
            if fn is None:
                return None  # no query seam: unknown -- the helper thread's synchronize decides
            try:
                return bool(fn())
            except Exception:  # noqa: BLE001 -- an unreadable event reads as quiet (the driver ordered the pass itself)
                return True

        with _LOCK:
            pending = list(_FENCE)
        states = [(ev, _q(ev)) for ev in pending]
        quiet_now = [ev for ev, q in states if q is True]
        open_evs = [ev for ev, q in states if q is not True]
        if quiet_now:
            with _LOCK:
                for ev in quiet_now:
                    try:
                        _FENCE.remove(ev)
                    except ValueError:
                        pass
        if not open_evs:
            return True

        def _wait():
            try:
                for ev in open_evs:
                    try:
                        ev.synchronize()
                    except Exception as _gone:  # noqa: BLE001 -- unreadable: quiet like in the pre-check
                        from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                        note_poison("formhp_pfpool wait", _gone)
                    with _LOCK:  # synced out: finished, this one leaves the list
                        try:
                            _FENCE.remove(ev)
                        except ValueError:
                            pass
                try:  # the wake: the moved epoch lifts the arena's busy latch at the next decision (formhp-roomalias B5)
                    from flliper.srt import formhp_room_alias as _ra

                    _ra.note_event("fence-quiet")
                except Exception:  # noqa: BLE001 -- no alias layer: the next call's query answers anyway
                    pass
                try:  # kick the existing side-job seam like formhp_handback_side.side_read_ended (no second worker)
                    from flliper.srt import formhp_handback_side as _hbs

                    _hbs._rs().kick(_hbs.JOB)
                except Exception:  # noqa: BLE001 -- no side worker: the epoch alone is the event
                    pass
            finally:
                with _LOCK:
                    _FENCE_WAITER["on"] = False

        with _LOCK:
            start = not _FENCE_WAITER["on"]
            if start:
                _FENCE_WAITER["on"] = True
        if start:
            import threading

            threading.Thread(target=_wait, name="pfpool-fence", daemon=True).start()
        _say_once("fence", "%s fence_wait: pass-end events still open -- refused this decision; ONE helper thread waits them "
                  "out and wakes the latch on the quiet", MARK)
        return False
    except Exception:  # noqa: BLE001 -- no fence layer: the arena may return right away
        return True


@contextlib.contextmanager
def _stream_routed() -> Iterator[Optional[Any]]:
    """formhp-pfpool-fix-1030 SHARED: the kept pass pool routed for the CURRENT STREAM -- every thread of the pass (the host and
    each wavefront child: :class:`formhp_pf_overlap.Wavefront` carries the caller's stream into its children) allocates there.

    Why (release boot c62f1add8, 30.10. PDFLIP-GRAPH-POOL pools=0.29:3754/38,0.28:2092/0 after a 7360-row chunk whose
    allocated transient was 2211 MiB, PDFLIP-VRAM-PEAK): one pool per thread holds the SUM of the threads' peaks -- the wavefront's
    baton runs exactly one range at a time on one stream, so in the general pool a range re-uses the blocks the previous one freed,
    in per-thread pools it cannot (0.88-0.92 MiB/row reserved against the general pool's 0.32-0.47 at 11.4k rows, formb208
    "measured 5347 MiB at 11405 rows"). torch refuses a second ``beginAllocateToPool`` on one pool ("already recording
    to mempool_id", CUDACachingAllocator.cpp), so the threads cannot share a pool by thread; one entry filtered by the stream can.
    Only the pass's stream routes: the fill / KV-ahead / swap threads run on their own streams, the decode beside a side-thread
    prefill on the forward stream while the prefill has its side stream. Yields None (the caller then takes the per-thread route)
    when the switch is off, the torch has no stream route, the stream is the legacy default stream (every thread's), or the
    entry fails."""
    pool = None
    api = None
    dev = None
    try:
        import torch

        api = _stream_api(torch) if shared_on() else None
        handle = _stream_handle(torch) if api is not None else 0
        if api is not None and handle:
            with _LOCK:
                pool = _KEPT.get("pass")
            if pool is None:
                pool = _new_pool(torch)
                with _LOCK:
                    _KEPT["pass"] = pool
                STATS["made"] = int(STATS.get("made", 0)) + 1
            dev = torch.cuda.current_device()
            api[0](dev, pool.id)
            with _LOCK:
                _PASS["stream"] = handle
                _POOL_STREAM["h"] = int(handle)  # formhp-streamdrop-1102: the pool is cut on THIS stream from now on
            if _OT["on"]:
                _OT["stream"] = int(handle)  # formhp-outtrace-1101: the pass's own stream ("pass" in OUTTRACE)
        else:
            api = None
    except Exception as exc:  # noqa: BLE001 -- the per-thread route, named once
        STATS["shared_failed"] = int(STATS.get("shared_failed", 0)) + 1
        _say_once("shared", "%s shared pass pool not entered (%s: %s) -- the threads keep their own pools", MARK,
                  type(exc).__name__, exc)
        pool, api = None, None
    if api is None:
        pool = None
    try:
        yield pool
    finally:
        _fence_note()  # formhp-roomalias-1111 B6: the pass ends HERE for its stream -- the alias hand-back waits on this event
        if pool is not None:
            with _LOCK:
                _PASS["stream"] = 0
            try:
                api[1](dev, pool.id)
                api[2](dev, pool.id)
            except Exception as exc:  # noqa: BLE001 -- named; the pool is dropped at the give-back either way
                STATS["failed"] += 1
                _say_once("exit_shared", "%s shared pool exit failed (%s: %s)", MARK, type(exc).__name__, exc)


@contextlib.contextmanager
def tail_scope(rows: int) -> Iterator[bool]:
    """nemochonk-422b-1224: the drafter's extend behind a prefill pass allocates in the pass pool that pass has just left -- its layers are over, its blocks are free. Yields True when routed.

    Device nacht35 .. nacht38 (OUTTRACE, e.g. nacht38 id=19: "pass +590/-0 n=11 @3520..3528ms"): the MTP drafter reads a prompt from its last 32 768 tokens on, behind every chunk, and cut 590 MiB
    of new segments in the general pool for it -- 328 MiB driver-free behind every such chunk of 4 096 rows, 918 before -- beside some 4 GiB free in the kept pool. Only an existing kept pool is
    entered, on the stream it was cut on and outside a pass: nothing is made, dropped, learned or priced here, and without it the general pool serves as before. What the drafter hands on (the
    picked rows, the logits) must be allocated outside. ``FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL`` = 0: as before."""
    enter = False
    try:
        if int(rows) > 0 and _env_on("FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL", True) and on() and shared_on() and not _capturing():
            import torch

            h = _stream_handle(torch)
            with _LOCK:
                enter = bool(h) and "pass" in _KEPT and not _PASS["active"] and int(_POOL_STREAM.get("h", 0) or 0) == int(h)
    except Exception:  # noqa: BLE001 -- unreadable: the general pool, as before
        enter = False
    if not enter:
        yield False
        return
    with _stream_routed() as pool:
        if pool is not None:
            STATS["draft_tails"] = int(STATS.get("draft_tails", 0)) + 1
            _say_once("draft_tail", "%s DRAFT-TAIL ON: the drafter's extend of %d rows runs in the kept pass pool (FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL, nemochonk-422b-1224)", MARK, int(rows))
        yield pool is not None


@contextlib.contextmanager
def _routed(kind: str, key: Optional[str] = None) -> Iterator[Optional[Any]]:
    """The thread's kept pool (made on first use; ``key`` = its slot in the kept set) routed for the current thread; yields
    the pool (None = the general pool: switched off / refused)."""
    pool = None
    ctx = None
    try:
        import torch

        with _LOCK:
            pool = _KEPT.get(key) if key is not None else None
        if pool is None:
            pool = _new_pool(torch)
            if key is not None:
                with _LOCK:
                    _KEPT[key] = pool
            STATS["made"] = int(STATS.get("made", 0)) + 1
        ctx = torch.cuda.use_mem_pool(pool)
        ctx.__enter__()
    except Exception as exc:  # noqa: BLE001 -- never a refusal of the pass: the general pool, named once
        STATS["failed"] += 1
        _say_once("enter_" + kind, "%s %s pool not entered (%s: %s) -- this pass runs in the general pool (failures=%d)", MARK,
                  kind, type(exc).__name__, exc, STATS["failed"])
        pool, ctx = None, None
    try:
        yield pool
    finally:
        _fence_note()  # formhp-roomalias-1111 B6: the thread's pass ends HERE -- the alias hand-back waits on this event
        if ctx is not None:
            try:
                ctx.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001 -- named; the pool is dropped below either way
                STATS["failed"] += 1
                _say_once("exit_" + kind, "%s %s pool exit failed (%s: %s)", MARK, kind, type(exc).__name__, exc)


@contextlib.contextmanager
def _pass_route() -> Iterator[Optional[Any]]:
    """The host thread's route: the shared stream pool, else its own thread pool."""
    with _stream_routed() as shared:
        if shared is not None:
            yield shared
            return
    with _routed("host", "host") as pool:
        yield pool


def _eligible_rows(rows: int) -> bool:
    """A pass of ``rows`` rows runs in the pool: at least FLLIPER_FORMHP_PF_POOL_MIN_ROWS -- or ANY extend while a lend's pools are
    kept (formhp-pfpool-fix-1030: CHUNK-FIT counts the kept pools' free bytes as avail, which only a pass inside them can take; the
    pools exist, so a small pass costs no cudaMalloc)."""
    if int(rows) >= min_rows():
        return True
    with _LOCK:
        return int(rows) > 0 and bool(_KEPT)


def chunk_hold_drop_on() -> bool:
    """``FLLIPER_FORMHP_CHUNK_HOLD_DROP`` (environ.py, default ON; 0 = the CHUNK-FIT hold stays until the next decide, as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CHUNK_HOLD_DROP.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        return (os.environ.get("FLLIPER_FORMHP_CHUNK_HOLD_DROP") or "1").strip().lower() not in ("0", "false", "off", "no", "n")


def _ledger_pass_end() -> None:
    """formhp-chunkhold-1104 (230bh 658d3f7c3, ..._1104_055626.D.log: ``open scopes={prefill chunk (FORMHP-CHUNK-FIT need) 457}`` on every
    card-0 line for ~2 min of DECODE after the only pass, ``rows=64 need=457 MiB`` -- the hold of a finished pass counted as booked and hid
    as much UNBOOKED: the low read ``delta=+956``, really +1413). The hold was meant to end at the first decode watch
    (``CardLedger.watch``), but a DFlash decode round is TARGET_VERIFY, which ``ForwardMode.is_extend()`` counts as an extend -> the watch kind
    stays "prefill" and that branch never ran. Now the pass itself ends it: the pass's reserved peak is read while its need is still booked
    (``close_window`` -> the next watch evaluates that reading against THAT booking), then the hold drops to 0 and the persistent K/V staging a
    multi-chunk prompt keeps between its passes is booked under its own scope (``formhp_kvstream.ledger_kv_live``). Never raises."""
    if not chunk_hold_drop_on():
        return
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        if _fvl.held_mib(LEDGER_CHUNK) is None:
            return
        _fvl.close_window("prefill pass end (its CHUNK-FIT need still booked)")
        _fvl.hold(LEDGER_CHUNK, 0)
        STATS["chunk_hold_drops"] = int(STATS.get("chunk_hold_drops", 0)) + 1
    except Exception:  # noqa: BLE001 -- an instrument never breaks a pass
        return
    try:
        from flliper.srt import formhp_kvstream as _kvs

        _kvs.ledger_kv_live()
    except Exception:  # noqa: BLE001
        pass


#: the extend pass under way, by its outermost scope: its rows (0 = none), and the most bytes it has had experts of host RAM in that its price knows nothing of (``formhp_chunk_fit.short_stage``), and whether that was
#: FORMHP-ROUTED-RING's memory, and how much of it torch has asked the driver for; kept until the next one begins
_NOW: Dict[str, int] = {"rows": 0, "staged": 0, "ring": 0, "drawn": 0}


def rows_now() -> int:
    """How many rows the extend pass under way has; 0 = there is none."""
    return int(_NOW["rows"])


def staged_now() -> Tuple[int, bool]:
    """(bytes, the ring's?) of :data:`_NOW`: of the pass under way, or of the last one."""
    return int(_NOW["staged"]), bool(_NOW["ring"])


def _short_stage_over() -> None:
    cf = sys.modules.get("flliper.srt.formhp_chunk_fit") if _NOW["staged"] else None
    if cf is not None:
        cf.short_stage_over()


def take_staged() -> Tuple[int, bool]:
    """:func:`staged_now`, asked for once: a pass behind this one that opens no scope (a recorded one, :func:`graph_replay_measured`) has none of it."""
    got = staged_now()
    _NOW.update(staged=0, ring=0, drawn=0)
    return got


def note_staged(n: int, ring: bool, drawn: Optional[int]) -> None:
    """``drawn`` = what torch's reserved bytes grew by for these buffers: each ring's come on top. None = nobody has looked, a call's own buffers: the next call's take the same blocks again."""
    had = int(_NOW["drawn"])
    _NOW.update(staged=max(int(_NOW["staged"]), int(n)), ring=int(ring or _NOW["ring"]), drawn=max(had, int(n)) if drawn is None else had + int(drawn))


def _small_window_bounds() -> Tuple[int, int]:
    """formhp-roomsmall-1104 RS-4: the row range of a measured small pass -- the same bounds CHUNK-FIT uses (one source: its module constants)."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf_rs

        return int(_cf_rs.SMALL_MEASURED_MIN_ROWS), int(_cf_rs.MIN_SAMPLE_ROWS)
    except Exception:  # noqa: BLE001 -- chunk fit not up: its documented bounds
        return 64, 1024


def _small_window_open(rows: int) -> Optional[Tuple[Any, int, int]]:
    """formhp-roomsmall-1104 RS-4: open the peak watch of a small extend pass at the pass start; None outside the small range / without the
    counter. Returns ``(watch, allocated_at_start, reserved_at_start)`` -- the bases of the pass-only deltas. review RV-4(ii): the current peaks
    fold into ``vram_peak_window`` FIRST (as :func:`_pass_peak_open` does), so PDFLIP-VRAM-PEAK's phase=chunk keeps the section before this
    scope. A successful open marks the counter ARMED (``small_watch_armed``): review RV-3 -- where the counter is armed, CHUNK-FIT takes
    "no reading, no point" for a small pass without a pass_scope reading (graph replay, nested scope); the decision-window fallback is only for
    environments where the counter itself is missing (a CPU test's fake torch: no reset, no watch, never armed)."""
    lo, hi = _small_window_bounds()
    try:
        import torch
        from flliper.srt import formhp_peak_watch as PW

        cuda = torch.cuda
        counter = callable(getattr(cuda, "reset_peak_memory_stats", None)) and callable(getattr(cuda, "max_memory_reserved", None))
        if not (lo <= int(rows) < hi):
            if counter:
                # review RV-3: the counter EXISTS, only this width is not a small one -- from now on a small pass WITHOUT a pass_scope reading is a
                # scope-less pass (graph replay, nested scope), not a CPU test without the counter: CHUNK-FIT takes no point instead of falling back
                _SMALLPASS["armed"] = 1
            return None
        if not counter:
            return None  # no counter (CPU test without the fake): the decision's window reading stays
        try:
            from flliper.srt.model_executor import vram_peak_window as _vpw

            _vpw.fold_foreign_rebase(cuda)
        except Exception:  # noqa: BLE001 -- the instrument's window then reads from the scope start; the point is unaffected
            pass
        opened = (PW.open_watch(cuda), int(cuda.memory_allocated()), int(cuda.memory_reserved()))
        _SMALLWIN["cur"] = opened
        _SMALLPASS["armed"] = 1
        return opened
    except Exception:  # noqa: BLE001 -- no counter (CPU test): CHUNK-FIT keeps the decision's window reading
        return None


def _small_window_rebase() -> None:
    """formhp-roomsmall-1104 review RV-4(i): a POOL small pass (a small pass inside a kept pool) opens its window at the scope entry -- BEFORE
    :func:`_pass_scope_inner` runs the WIDEN / SHRINK-DROP / ``_empty_before``. Those return reserved bytes to the driver, so the entry base sits
    over the post-drop start and the peak folds at the pre-drop high water: ``peak_res - base_res`` UNDER-reads the pass's own growth from its
    start (the case _PASS_PEAK documents: "after the drop / WIDEN / empty"). Re-open the window at the same instant :func:`_pass_peak_open`
    opens the pass peak (the ``res_start`` reading): same base, same peak origin. No-op while no small window is open."""
    cur = _SMALLWIN.get("cur")
    if cur is None:
        return
    try:
        import torch
        from flliper.srt import formhp_peak_watch as PW

        PW.close(cur[0])
        _SMALLWIN["cur"] = (PW.open_watch(torch.cuda), int(torch.cuda.memory_allocated()), int(torch.cuda.memory_reserved()))
    except Exception:  # noqa: BLE001 -- keep the entry-based window (the over-reading side: the peak still holds the pre-drop water)
        pass


def _small_left() -> Dict[str, int]:
    """nemochonk-422b-1225 (formhp_short_room): the K/V staging a small pass had, how many bytes torch had given back to the driver when it ended -- as long as that count stands, what the pass
    held lies in the cache for the next one -- and how many were in use. ``freed`` -1 = unknown: nothing is counted."""
    try:
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        if lr is None or lr.installed() is None:                      # no expert rows are lent: nobody asks
            return {"staged": 0, "freed": -1, "live": 0}
        from flliper.srt import formhp_kvstream as _ks
        from flliper.srt import formhp_short_room as _sr

        st = _sr.cache_stats()
        return {"staged": int(_ks.peek_staged_peak()), "freed": -1 if st is None else int(st[2]), "live": 0 if st is None else int(st[1])}
    except Exception:  # noqa: BLE001 -- an instrument
        return {"staged": 0, "freed": -1, "live": 0}


def _small_window_end(opened: Optional[Tuple[Any, int, int]], rows: int) -> None:
    """Read and close the pass-only watch at the END of the forward; store the reading for CHUNK-FIT (``small_pass_reading``). Never raises: an
    instrument of the price. Reads the CURRENT open window (RV-4(i) may have re-based it), falls back to the passed tuple."""
    opened = _SMALLWIN.get("cur") or opened
    _SMALLWIN["cur"] = None
    if opened is None:
        return
    watch, base_alloc, base_res = opened
    try:
        import torch
        from flliper.srt import formhp_peak_watch as PW

        peak_alloc, peak_res = PW.read(watch, torch.cuda)
        _SMALLPASS.update(id=int(_SMALLPASS["id"]) + 1, rows=int(rows), peak_alloc=int(peak_alloc), base_alloc=int(base_alloc),
                          peak_res=int(peak_res), base_res=int(base_res), ring=staged_now()[0], ring_drawn=int(_NOW["drawn"]), **_small_left())
    except Exception:  # noqa: BLE001 -- unreadable: the decision's window reading stands for this pass
        pass
    finally:
        try:
            from flliper.srt import formhp_peak_watch as PW

            PW.close(watch)
        except Exception:  # noqa: BLE001
            pass


#: formhp-smallgraph-1108 GRAPH-REPLAY POINTS: a Form B host prefill graph replay (formhp_pfgraph: bs=1, bucket 64..512) runs no pass_scope, so it
#: gave no small-pass point (230v7s: "graph/nested not taken 115", the measured small price BLOCKED the whole boot, the old price with SMALL_FIXED_MIB
#: 256 + ring stood for 111 replays at bucket 64). Each replay now carries a pass-only peak watch of its own; its growth max(tensors, reserved growth)
#: -- the eager breaks (MoE windows / attention / GDN) plus anything else it allocates beside the graph's private pool (booked graph-private) -- is kept
#: per BUCKET: [replays seen, the last GRAPH_WINDOW growths (bytes)]. KEPT APART from the eager small points (review RV-3: a replay never prices an
#: eager run of the same width); CHUNK-FIT prices only a pass that will replay with it (formhp_chunk_fit.graph_price_bytes).
GRAPH_MEASURED: Dict[int, List[Any]] = {}
GRAPH_WINDOW = 16
GRAPH_VER = [0]


#: formhp-smallgraph-fix-1108 (review F1/F4): the buckets the runner REALLY replays (self-test passed, not off after two failed replays, captured at
#: all -- the OOM retry captures fewer than configured); None = never published (no runner: no replay, so no point either). A bucket whose replay
#: RAISED loses its points and prices nothing until GRAPH_FAILED_CLEAR fresh replays of its own returned (no inheritance meanwhile).
GRAPH_LIVE: Dict[str, Any] = {"set": None}
GRAPH_FAILED: Dict[int, int] = {}
GRAPH_FAILED_CLEAR = 2


def set_graph_live(buckets: Optional[Any]) -> None:
    """formhp-smallgraph-fix-1108: formhp_pfgraph publishes its live replay buckets (self-test end, every bucket-off); None = unknown."""
    GRAPH_LIVE["set"] = None if buckets is None else frozenset(int(b) for b in buckets)
    GRAPH_VER[0] += 1


def graph_bucket_live(bucket: int) -> bool:
    """True when a pass padded to ``bucket`` replays (published set; unknown = True: without a runner there is no point to price with)."""
    live = GRAPH_LIVE.get("set")
    return live is None or int(bucket) in live


def graph_replay_failed(bucket: int) -> None:
    """formhp-smallgraph-fix-1108 F4: a replay of ``bucket`` raised (near-OOM at replay time): its points go, it prices nothing until it returned
    GRAPH_FAILED_CLEAR times again."""
    GRAPH_MEASURED.pop(int(bucket), None)
    GRAPH_FAILED[int(bucket)] = int(GRAPH_FAILED.get(int(bucket), 0)) + 1
    GRAPH_VER[0] += 1


def graph_bucket_failed(bucket: int) -> bool:
    return int(bucket) in GRAPH_FAILED


def _graph_note(bucket: int, grown: int, prefix: int = 0) -> None:
    import collections

    m = GRAPH_MEASURED.get(int(bucket))
    if m is None or len(m) < 3:
        m = GRAPH_MEASURED[int(bucket)] = [0, collections.deque(maxlen=GRAPH_WINDOW), collections.deque(maxlen=GRAPH_WINDOW)]
    m[0] += 1
    m[1].append(max(0, int(grown)))
    m[2].append(max(0, int(prefix)))  # formhp-smallgraph-fix-1108 F3: the replay's prefix (its QSA logits are context-sized)
    if int(bucket) in GRAPH_FAILED and m[0] >= GRAPH_FAILED_CLEAR:
        GRAPH_FAILED.pop(int(bucket), None)
    GRAPH_VER[0] += 1


def _raw_counters(cuda: Any) -> Optional[Tuple[int, int, int, int]]:
    """formhp-smallgraph-fix-1108 F5 (cost): (allocated, reserved, peak allocated, peak reserved) from ONE raw stats read -- the public readers
    each flatten the whole nested stats dict in Python (formhp-memstat-1028); None for a stand-in ``cuda`` (tests) or an unreadable counter."""
    try:
        import torch

        if cuda is not torch.cuda:
            return None
        st = torch._C._cuda_memoryStats(int(torch.cuda.current_device()))
        a, r = st["allocated_bytes"]["all"], st["reserved_bytes"]["all"]
        return int(a["current"]), int(r["current"]), int(a["peak"]), int(r["peak"])
    except Exception:  # noqa: BLE001 -- the public readers
        return None


def _replay_staged() -> int:
    """formhp-narrowtrap-1108: the largest KV-stream staging of the pass so far (formhp_kvstream.peek_staged_peak, the tensors' own bytes; CHUNK-FIT's
    ``_collect`` takes and resets it at the next decision) -- read via sys.modules (0 without the module)."""
    import sys

    ks = sys.modules.get("flliper.srt.formhp_kvstream")
    if ks is None:
        return 0
    try:
        return max(0, int(ks.peek_staged_peak()))
    except Exception:  # noqa: BLE001
        return 0


#: formhp-narrowtrap-fix-1108 (review of 26534605f, F1): the replay points' KV-staging deduction -- ``n`` replays whose window staged (deducted), ``ambiguous``
#: replays that found a staging peak ALREADY standing at their window's open and saw no larger one inside (nothing deducted: the safe side, the point keeps the
#: whole growth), ``mib_sum`` / ``mib_max`` the deducted bytes; FORMHP-PFGRAPH-STAGED at the first deduction / ambiguity and every GRAPH_STAGED_EVERY-th.
GRAPH_STAGED: Dict[str, int] = {"n": 0, "ambiguous": 0, "mib_sum": 0, "mib_max": 0}
GRAPH_STAGED_EVERY = 64


def _replay_staged_in_window(s0: int, s1: int) -> int:
    """formhp-narrowtrap-fix-1108 (review F1): the staging bytes THIS replay window allocated, from the pass peak at the window's open ``s0`` and close ``s1``.
    ``peek_staged_peak`` is a max since CHUNK-FIT's last take -- a staging between that take and the replay (a pass without a decision, a forward of the same
    decision before the replay) stands in ``s0`` but not in the window's growth. Deducting it would put the point BELOW what the replay grew (the OOM side).
    So: ``s1 > s0`` -> a call of the window allocated ``s1`` (deducted); ``s1 == s0 == 0`` -> nothing staged; ``s1 == s0 > 0`` -> ambiguous, nothing deducted
    (counted). Never raises; the counters and the line are the deduction's effect (§3b)."""
    try:
        s0, s1 = max(0, int(s0)), max(0, int(s1))
        st = GRAPH_STAGED
        if s1 > s0:
            st["n"] += 1
            st["mib_sum"] += s1 >> 20
            st["mib_max"] = max(int(st["mib_max"]), s1 >> 20)
            k, sub = int(st["n"]), s1
        elif s0 > 0:
            st["ambiguous"] += 1
            k, sub = int(st["ambiguous"]), 0
        else:
            return 0
        if k == 1 or k % GRAPH_STAGED_EVERY == 0:
            logger.info("FORMHP-PFGRAPH-STAGED deducted=%d ambiguous=%d mib_sum=%d mib_max=%d last=%d MiB (formhp-narrowtrap-1108/-fix: a replay point "
                        "leaves out the KV staging its window allocated -- priced apart, live per decision; a staging peak that stood before the window "
                        "is no deduction)", int(st["n"]), int(st["ambiguous"]), int(st["mib_sum"]), int(st["mib_max"]), sub >> 20)
        return sub
    except Exception:  # noqa: BLE001 -- an instrument of the price: nothing deducted
        return 0


def graph_replay_measured(rows: int, bucket: int, fn: Callable[[], Any], cuda: Any = None) -> Any:
    """formhp-smallgraph-1108: run one prefill graph replay ``fn`` under a pass-only peak watch and keep its growth for ``bucket`` (only a replay
    that RETURNED counts; a raising one propagates unrecorded). The watch is host counters only (no device sync); never breaks the replay."""
    opened = None
    prefix = 0
    s0 = _replay_staged()  # formhp-narrowtrap-fix-1108: the staging peak standing at the window's open (see _replay_staged_in_window)
    try:
        if cuda is None:
            import torch

            cuda = torch.cuda
        from flliper.srt import formhp_peak_watch as PW

        if callable(getattr(cuda, "reset_peak_memory_stats", None)) and callable(getattr(cuda, "max_memory_reserved", None)):
            w = PW.open_watch(cuda)
            raw = _raw_counters(cuda)
            if raw is not None:
                opened = (w, raw[0], raw[1])
            else:
                opened = (w, int(cuda.memory_allocated()), int(cuda.memory_reserved()))
            try:
                prefix = pass_prefix()
            except Exception:  # noqa: BLE001
                prefix = 0
    except Exception:  # noqa: BLE001 -- no counter: the replay runs unmeasured
        opened = None
    try:
        out = fn()
    except BaseException:
        if opened is not None:
            try:
                from flliper.srt import formhp_peak_watch as PW

                PW.close(opened[0])
            except Exception:  # noqa: BLE001
                pass
        raise
    if opened is not None:
        try:
            from flliper.srt import formhp_peak_watch as PW

            raw = _raw_counters(cuda)
            if raw is not None:  # PW.read's fold, from the one raw read
                pa, pr = max(int(opened[0].alloc), raw[2]), max(int(opened[0].reserved), raw[3])
            else:
                pa, pr = PW.read(opened[0], cuda)
            PW.close(opened[0])
            cp = max(int(pa) - int(opened[1]), int(pr) - int(opened[2]))
            # formhp-narrowtrap-1108 (230v7u: bucket-64 points 361-387 MiB, "dearer" on 74 decisions; the pass carried "kv staging 222 MiB" =
            # one layer's K/V of a long prefix): the KV-stream staging the replay allocated is priced APART, live per decision (CHUNK-FIT ``_kv_staging``,
            # added after the replay price) -- out of the point, as the eager small points do (``_note_small_pass``: got = cp - min(staged, cp)).
            # formhp-narrowtrap-fix-1108 (review F1): only the staging THIS window allocated (a peak standing before it is no deduction)
            cp -= min(_replay_staged_in_window(s0, _replay_staged()), cp)
            _graph_note(int(bucket), cp, prefix=prefix)
        except Exception:  # noqa: BLE001 -- an instrument of the price
            pass
    return out


def graph_measured_bytes(bucket: int) -> Optional[Tuple[int, int]]:
    """``(largest growth of the bucket's last GRAPH_WINDOW replays, replays seen)`` or None (never replayed)."""
    m = GRAPH_MEASURED.get(int(bucket))
    if m is None or not m[1]:
        return None
    return int(max(m[1])), int(m[0])


def graph_measured_prefix_min(bucket: int) -> int:
    """formhp-smallgraph-fix-1108 F3: the shallowest prefix among the bucket's kept replays (0 when none / unrecorded)."""
    m = GRAPH_MEASURED.get(int(bucket))
    if m is None or len(m) < 3 or not m[2]:
        return 0
    return int(min(m[2]))


def small_pass_reading() -> Optional[Dict[str, int]]:
    """formhp-roomsmall-1104 RS-4: the last small pass's peaks over its own forward -- ``{id, rows, peak_alloc, base_alloc, peak_res, base_res}``
    (bytes; id counts the small passes that ended; ``staged`` / ``freed`` / ``live``: :func:`_small_left`). None while no small pass ended since the process started."""
    return dict(_SMALLPASS) if int(_SMALLPASS["id"]) > 0 else None


def small_watch_armed() -> bool:
    """formhp-roomsmall-1104 review RV-3: True once the pass counter has worked (the first successful :func:`_small_window_open`). CHUNK-FIT's
    decide-window fallback is for the counter MISSING (CPU tests), not for passes the counter saw without a scope (graph replay: no point)."""
    return bool(_SMALLPASS.get("armed"))


@contextlib.contextmanager
def stage_exempt() -> Iterator[None]:
    """formhp-pf2b-layerbound-1121 (26): a PF2b stage pass on a partner card allocates in THAT card's stage pool (``formhp_peer_rows.stage_pool``: the lent
    rows the episode booked as the stage's working memory). The model forward opens this module's pass pool around every extend pass
    (``Qwen4ExpModel.forward``: ``formhp_active()`` is true in every process) -- a pool straight from cudaMalloc, which would take the pass's tensors OUT of
    the lent rows and into the card's free VRAM (3080, Z1B49: free 1077 MiB, 384 MiB of it the stage backend's workspace). Inside this scope
    :func:`pass_scope` is not eligible on THIS thread; every other thread is untouched."""
    prev = bool(getattr(_STAGE_TLS, "on", False))
    _STAGE_TLS.on = True
    try:
        yield
    finally:
        _STAGE_TLS.on = prev


def stage_exempt_on() -> bool:
    return bool(getattr(_STAGE_TLS, "on", False))


#: formhp-pf2b-stagectx-1124 (95): the QSA prefill logits workspace of a PF2b STAGE pass, MiB. On the stage thread it is BOTH the row-tiling budget of
#: the indexer (qsa_indexer._qsa_prefill_row_chunk_size) and the ONE block size every context buffer up to it is carved from. formhp-qsa-prefilltile-1201
#: (454): the default is ``auto`` = the card's share (qsa/prefill_tiling.logits_budget_bytes: one 256th of the card, a power of two -- 64 MiB on a 3080),
#: no longer a fixed 64; a number pins it (the PF2b switch file reaches it without a boot); 0 = no stage workspace (the indexer's own budget and
#: exact-size buffers, as before (95)).
STAGE_CTX_ENV = "FLLIPER_FORMHP_PF2B_STAGE_CTX_MIB"


def stage_ctx_bytes() -> int:
    """(95) 0 off a PF2b stage thread; on it the bytes of the stage's context workspace.

    Why: a stage pass allocates in the card's stage pool (``stage_exempt``: this module's kept pass pool is out on that thread), so ``routes_here`` is
    false and ``class_bytes`` returned the EXACT size -- and the logits [rows, compressed keys] grow with the context, block by block (+512 keys = +4 MiB
    per 2048-row block). torch re-uses a freed block only for a request that is not larger: every block stranded its predecessor's segment in the stage
    pool (the "pfcreep" of formhp-pfcreep-1031, on the stage card), the pool overflowed into the card's free VRAM and the pass died there -- Z1C14
    ``card=3080b episode=1 pass 3: ... Tried to allocate 100.00 MiB ... 47.44 MiB is free`` (cut 24/12/12), Z1C15 ``card=3080a episode=2 pass 4: ...
    Tried to allocate 128.00 MiB ... 29.44 MiB is free`` (basis; both tracebacks end in qsa/mqa.py tilelang_qsa_mqa_prefill -> _logits_buffer). One
    block size for the whole episode is re-used by every call.

    (454) ``auto`` (the default) = the share of the card this stage runs on; measured before the split grid on a 3080 (Z1E82, 524k): 32 | 64 | 128 |
    256 | 512 MiB -> 321-355 | 258-279 | 230-247 | 208-232 | 206-226 ms a block, the pool's peak 3192 -> 3684 MiB of a booked 5370 (1M: 4848 of
    5310 at 512) -- with the split grid the launch no longer costs its key count, so the workspace is the card's share again."""
    if not stage_exempt_on():
        return 0
    raw = str(os.environ.get(STAGE_CTX_ENV, "auto") or "auto").strip().lower()
    if raw != "auto":
        try:
            mib = float(raw)
        except ValueError:
            mib = -1.0
        if mib >= 0:
            return int(mib * 2**20)
    try:
        from flliper.srt.layers.attention.qsa import prefill_tiling as _pt

        return int(_pt.logits_budget_bytes())
    except Exception:  # noqa: BLE001 -- no QSA module: the figure of (95)
        return 64 << 20


def _seat_bell() -> None:
    """nemochonk-1223: behind the pass's end, once its need has left the ledger (formhp_seats.pass_ended)."""
    import sys

    fn = getattr(sys.modules.get("flliper.srt.formhp_seats"), "pass_ended", None)
    if callable(fn):
        fn()


def _room_guard() -> None:
    """HostKvElastic.room_guard of this rank, when there is one. Its finding is no ``Exception`` and ends the server; anything else here is counted, the pass runs."""
    import sys

    m = sys.modules.get("flliper.srt.formhp_kv_elastic")
    ex = m.installed() if m is not None else None
    if ex is None or not callable(getattr(ex, "room_guard", None)):
        return
    if getattr(getattr(ex, "arena", None), "room_va", None) is None:   # qwen-uebertrag-1223: FLLIPER_FORMHP_ROOM_VA=0 is the way before it, without a look that can end the server
        return
    try:
        ex.room_guard()
    except Exception as exc:  # noqa: BLE001
        from flliper.srt import formhp_swallowed as _sw

        _sw.note("room_guard", exc, "this pass was not looked at")


@contextlib.contextmanager
def pass_scope(rows: int, eligible: bool) -> Iterator[bool]:
    """formhp-chunkhold-1104: :func:`_pass_scope_inner` (the pool scope) -- and at the end of an extend pass, on EVERY exit (done, aborted, raised),
    the CHUNK-FIT hold of that pass leaves the ledger (:func:`_ledger_pass_end`). A nested scope leaves it to the outer one.
    formhp-roomsmall-1104 RS-4: the outermost scope of a SMALL extend pass also carries the pass-only peak watch (opened here, read at the pass end
    below) -- the window of the point is the forward itself, not the decide-to-decide window of the decision."""
    eligible = bool(eligible) and not stage_exempt_on()     # (26) a PF2b stage pass in the partner card's stage pool
    outer = bool(eligible) and not bool(_PASS["active"])
    if outer:
        _room_guard()                                       # nemochonk-1223 (FORMHP-ROOM-VA): no expert lives in a row this pass may write into
        _NOW.update(rows=int(rows), staged=0, ring=0, drawn=0)
    opened = _small_window_open(int(rows)) if outer else None
    try:
        with _pass_scope_inner(rows, eligible) as pooled:
            yield pooled
    finally:
        if outer:
            _short_stage_over()
            _NOW["rows"] = 0
            _small_window_end(opened, int(rows))
            _ledger_pass_end()
            _seat_bell()


@contextlib.contextmanager
def _pass_scope_inner(rows: int, eligible: bool) -> Iterator[bool]:
    """The host thread's scope around one extend pass's layer loop; yields True when the pass runs in its own pool. Nested /
    capturing / small (outside a lend) / switched off: the general pool (False)."""
    if not eligible or _PASS["active"] or not _eligible_rows(rows) or not on() or _capturing():
        yield False
        return
    with _LOCK:
        _PASS["active"], _PASS["pools"], _PASS["rows"], _PASS["stream"] = True, [], int(rows), 0
        _PASS["thread"] = threading.get_ident()
    e0 = int(STATS.get("emptied", 0))
    _dropped_here = int(STATS.get("drops", 0))  # formhp-pfpool-drop-1102: a SHRINK-DROP happens in the _widen below
    rb = ra = 0  # formhp-outnet-1102: reserved bytes before the widen / empty and after them
    whole = 0
    widened_here = kept_cache = False
    try:
        import torch

        w0 = int(STATS.get("widened", 0))
        whole = _shared_whole_free_bytes() if shared_on() else 0
        try:  # formhp-outnet-1102: the reading never stops the widen / empty below (a torch without the counter: no net figure)
            rb = int(torch.cuda.memory_reserved())
        except Exception:  # noqa: BLE001
            rb = 0
        r0 = rb if whole > 0 else 0
        if shared_on():
            _widen(int(rows), _stream_handle(torch))  # formhp-streamdrop-1102: the pass's stream decides a pool cut on another one
        _pf2b_block_low(torch)                        # (150) a 5090 block of a PF2b episode with the driver low: the general cache goes back first
        _empty_before(torch)
        kept_cache, _EMPTY["keep"] = bool(_EMPTY.get("keep")), False      # FORMHP-SAME-AGAIN
        widened_here = int(STATS.get("widened", 0)) > w0
        if rb > 0 or whole > 0:
            ra = int(torch.cuda.memory_reserved())
        if whole > 0 and widened_here:
            note_widen_return(whole, r0 - ra)
        if widened_here:
            # formhp-sidepool-1102 v2 (review 4): the WIDEN dropped the kept pool at the pass start; the ledger's 'kept pass pool' scope
            # was only updated at the pass END -- for the whole pass it stood at the dropped pool's size beside the chunk's need (230w:
            # kept pass pool 2506 + chunk 878 + room 539 over the total). Booked at what is kept NOW.
            _ledger_kept(kept_bytes())
            _ledger_net(0)  # nemochonk-1219 (p6): the pool the decided need was netted against is gone -- the fresh pool grows inside the need
    except Exception:  # noqa: BLE001 -- no torch: nothing to empty
        pass
    emptied = int(STATS.get("emptied", 0)) > e0
    # formhp-outnet-1102 (review of 15913e71a): the cache an empty before the pass handed back (reserved before - after; a WIDEN's dropped pool
    # is the new pool's growth, not cache: its wholly free bytes come off) is what the pass re-takes from the driver beside its pool -- the outside
    # it measures is that re-take, not an excess. NET of it the outside is the real excess.
    returned_cache = max(0, int(rb) - int(ra) - (int(whole) if widened_here else 0)) if emptied else 0
    if returned_cache > 0:
        STATS["returned_mib"] = float(STATS.get("returned_mib", 0.0)) + returned_cache / 2**20
    before = kept_bytes()
    res_start = 0
    cache_start = 0
    try:
        import torch

        res_start = int(torch.cuda.memory_reserved())
        # formhp-pfpartial-1031 FORMHP-PFPOOL PASS: the allocator cache outside the kept pools at the pass start (what can serve
        # the pass's allocations on other streams without a cudaMalloc)
        cache_start = max(0, res_start - int(torch.cuda.memory_allocated()) - kept_free_bytes())
        _pass_peak_open(torch)  # formhp-w64-1103: the pass's own reserved peak starts here, at the same instant as res_start
        _small_window_rebase()  # formhp-roomsmall-1104 review RV-4(i): a small pool pass's window bases here too (after the WIDEN/drop/empty)
    except Exception:  # noqa: BLE001 -- no reading: OUTSIDE learns nothing from this pass
        res_start = 0
    if _ot_due(int(before) <= 0):
        _ot_start(int(rows))  # formhp-outtrace-1101: cudaMalloc / cudaFree per stream until this pass's outside reading
    import time as _tm_pass

    _t_pass0 = _tm_pass.perf_counter()  # formhp-pfpool-drop-1102: the pass wall (the break-even's regrow measure)
    _pool_time(int(rows), res_start)
    try:
        with _pass_route() as pool:
            if pool is not None:
                with _LOCK:
                    _PASS["pools"].append(pool)
            yield pool is not None
    finally:
        _pool_time()
        with _LOCK:
            pools: List[Any] = list(_PASS["pools"])
            _pass_stream = int(_PASS.get("stream", 0) or 0)
            _PASS["active"], _PASS["pools"], _PASS["stream"], _PASS["thread"] = False, [], 0, 0
        if pools:
            after = kept_bytes()
            # formhp-kvstream-review9-1102 (review 9 MUST 3): the KV staging of a streamed pool's prefix extend is allocated inside this routed pass, so it sits in
            # the kept pool; CHUNK-FIT books it explicitly (formhp_kvstream.staging_need_bytes) and the kept pool's free bytes are credited as before -- what the
            # RATIO / creep learning sees is the pass WITHOUT it (else the price counts it twice: once learned as MiB/row, once as the explicit term)
            after_learn = max(int(before), int(after) - _staged_in_pass())
            # formhp-pfcreep-1031 CREEP: growth of a kept pool that a pass at least this wide had already sized (before the
            # ratchet below learns this pass)
            creep = creep_bytes(int(rows), before, after_learn)
            if int(before) > 0 and int(rows) <= int(_LEND["rows_max"]):
                try:  # the pass's pool use: its pool price at this width (the pool's measured MiB/row), capped later by its allocated peak
                    _used = int(price_parts(int(rows))["pool"])
                except Exception:  # noqa: BLE001
                    _used = 0
                note_kept_pass(int(rows), int(creep), _used, int(STATS["passes"]) + 1)  # formhp-paketr-1103: the credit's measured evidence
                try:  # formhp-paketr-1103: FEATURE-EFFECT pool-credit-usable -- a pass inside the kept pool that still grew it was credited too much
                    from flliper.srt import feature_effect_lines as _fel

                    _fel.pool_credit(int(creep), int(_CREDIT_CACHE.get("free", 0) or 0), credit_usable_on())
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
            STATS["passes"] += 1
            STATS["last_pool_mib"], STATS["last_rows"] = after / 2**20, int(rows)
            STATS["max_pool_mib"] = max(float(STATS["max_pool_mib"]), after / 2**20)
            note_pass(int(rows), before, after_learn)
            note_pass_ms(int(rows), (_tm_pass.perf_counter() - _t_pass0) * 1e3, before <= 0)  # formhp-pfpool-drop-1102
            _ledger_shift_need(max(0, after - before))  # formhp-widen-1031: the grown pool leaves the chunk need's scope
            _ledger_kept(after)  # formhp-pfpartial-1031 LENT COVER
            _LASTPASS.update(id=int(STATS["passes"]), res_start=int(res_start), pool_start=int(before), pool_after=int(after), own_peak=0,
                             rows=int(rows), emptied=int(emptied), cache_start=int(cache_start), creep=int(creep),
                             ctx_end=int(_CTX.get("prefix", 0) or 0) + int(rows),  # formhp-oom229d-1101
                             returned=int(returned_cache),  # formhp-outnet-1102
                             kept_cache=int(kept_cache),
                             dropped=int(STATS.get("drops", 0)) - _dropped_here,  # formhp-pfpool-drop-1102
                             pass_ms=int((_tm_pass.perf_counter() - _t_pass0) * 1e3))
            try:   # formhp-pf2b-hostroom-1122 (plan step 2): a 5090 block of a layer-bound PF2b episode -- its pool bytes are the episode's measured working
                # memory (one dict read outside a stage pass)
                from flliper.srt import formhp_pf2b_hostroom as _hr

                if _hr.in_block():
                    _hr.note_block(int(rows), int(before), int(after), _pass_alloc_peak_now(), int(STATS["passes"]))
            except Exception:  # noqa: BLE001 -- an instrument of the episode's room; the pass itself is unaffected
                pass
            _ot_pass_end(_pass_stream, int(STATS["passes"]))  # formhp-outtrace-1101
            _PASS_PEAK["id"] = int(STATS["passes"])  # formhp-w64-1103: the open watch belongs to this pass (read by note_outside)
        else:
            _pass_peak_close()  # formhp-w64-1103: no pool pass after all -- no reading
            if _OT["on"] and not _OT["t_end_ns"]:
                _ot_abort()  # formhp-outtrace-1101: no pool pass after all -- nothing to attribute
        del pools  # kept in _KEPT until the room's give-back (release)


def _pass_peak_open(torch_mod: Any) -> None:
    """formhp-w64-1103 PASS PEAK: open the peak watch of the pass that starts now (an older unread one is closed). The counter re-base folds
    into every open ``formhp_peak_watch`` (CHUNK-FIT's decision watch keeps its peak) and, first, into PDFLIP-VRAM-PEAK's shadow and open
    window (``vram_peak_window.fold_foreign_rebase``), so no other reader loses the peak before the pass. Host counters, no device sync.
    No counter / no reset (a CPU test's fake torch): no watch, :func:`note_outside` keeps the decision's peak."""
    _pass_peak_close()
    try:
        from flliper.srt import formhp_peak_watch as PW

        cuda = torch_mod.cuda
        if not callable(getattr(cuda, "reset_peak_memory_stats", None)) or not callable(getattr(cuda, "max_memory_reserved", None)):
            return
        try:
            from flliper.srt.model_executor import vram_peak_window as _vpw

            _vpw.fold_foreign_rebase(cuda)
        except Exception:  # noqa: BLE001 -- the instrument's window then reads from the pass start; the price reading below is unaffected
            pass
        # formhp-paketr-1103 I1 (paket10-fragmentierung-1103 Schritt 0): allocated and active bytes at the pass start -- the PASS line names the pass's
        # allocated peak and active peak over them (active - allocated at the peak = blocks freed but held by record_stream events, "pending free").
        # No other reader of the active-bytes peak exists (devindex where active_bytes, 03.11.); the re-base here is the one the watch already did.
        try:
            _st = cuda.memory_stats() or {}
            _PASS_PEAK["alloc0"] = int(_st.get("allocated_bytes.all.current", 0) or 0)
            _PASS_PEAK["active0"] = int(_st.get("active_bytes.all.current", 0) or 0)
        except Exception:  # noqa: BLE001 -- no stats: the line says -1
            _PASS_PEAK["alloc0"] = _PASS_PEAK["active0"] = 0
        _PASS_PEAK["alloc_peak"] = _PASS_PEAK["active_peak"] = -1
        _PASS_PEAK["watch"], _PASS_PEAK["id"] = PW.open_watch(cuda, track_active=True), 0
    except Exception:  # noqa: BLE001 -- no watch: the decision's peak (the old reading)
        _PASS_PEAK["watch"], _PASS_PEAK["id"] = None, 0


def _pass_alloc_peak_now() -> int:
    """formhp-pf2b-hostroom-1122 (52b): the allocated peak of the pass whose watch is open, over its start, in bytes -- a read that leaves the watch as it is
    (formhp_peak_watch.read folds, it does not close; ``pass_peak_reserved`` still reads and closes it later). -1 = no watch / no start figure."""
    w = _PASS_PEAK["watch"]
    if w is None or int(_PASS_PEAK.get("alloc0", 0) or 0) <= 0:
        return -1
    try:
        import torch
        from flliper.srt import formhp_peak_watch as PW

        a, _r = PW.read(w, torch.cuda)
        return max(0, int(a) - int(_PASS_PEAK["alloc0"]))
    except Exception:  # noqa: BLE001 -- unreadable: the block is measured by its pool alone
        return -1


def _pass_peak_close() -> None:
    w, _PASS_PEAK["watch"], _PASS_PEAK["id"] = _PASS_PEAK["watch"], None, 0
    if w is not None:
        try:
            from flliper.srt import formhp_peak_watch as PW

            PW.close(w)
        except Exception:  # noqa: BLE001
            pass


def pass_peak_reserved(pass_id: int) -> Optional[int]:
    """formhp-w64-1103: the reserved peak of pool pass ``pass_id`` from its start until now (the watch is closed by the read); None = no watch of that
    pass (another pass, no counter, unreadable)."""
    w = _PASS_PEAK["watch"]
    if w is None or int(_PASS_PEAK["id"]) != int(pass_id) or int(pass_id) <= 0:
        return None
    try:
        import torch
        from flliper.srt import formhp_peak_watch as PW

        _a, r = PW.read(w, torch.cuda)
        if int(_PASS_PEAK.get("alloc0", 0) or 0) > 0:  # formhp-paketr-1103 I1: the pass's allocated / active peaks over its start (MiB)
            _PASS_PEAK["alloc_peak"] = max(0, int(_a) - int(_PASS_PEAK["alloc0"])) >> 20
            note_kept_used(int(pass_id), max(0, int(_a) - int(_PASS_PEAK["alloc0"])))  # formhp-paketr-1103 review v2
            act = int(PW.read_active(w, torch.cuda))
            _PASS_PEAK["active_peak"] = (max(0, act - int(_PASS_PEAK["active0"])) >> 20) if act > 0 else -1
        return int(r)
    except Exception:  # noqa: BLE001 -- unreadable: the decision's peak
        return None
    finally:
        _pass_peak_close()


def _staged_in_pass() -> int:
    """formhp-kvstream-review9-1102: the largest KV staging of the pass that just ended (the staged tensors' own bytes), 0 without a streamed pool."""
    try:
        from flliper.srt import formhp_kvstream as _ks

        return int(_ks.peek_staged_peak())
    except Exception:  # noqa: BLE001 -- no streaming module
        return 0


def _release_stage_buffers(why: str, keep_credited: bool = False) -> None:
    """formhp-stagepersist-1103: the persistent KV staging buffer of a prompt may live in the kept pool; a live block would pin the segments of a pool that is dropped (the
    drop's wholly-free credit would not come back at the empty). Called BEFORE a kept pool is dropped (:func:`_widen`, :func:`release`, :func:`shutdown`); a holder in use
    is freed when its lease ends. ``keep_credited``: a holder the decided pass was priced with CREDITED stays (``formhp_kvstream.stage_release_all``): freeing it between the
    decision and the pass hands its bytes to another user and the pass makes it anew unbooked. Never raises."""
    freed = 0
    try:
        from flliper.srt import formhp_kvstream as _ks

        freed = int(_ks.stage_release_all(why, keep_credited=keep_credited) or 0)
    except Exception:  # noqa: BLE001 -- no streaming module / nothing held
        pass
    try:  # formhp-roomalias-1111 B5: freed stage buffers CAN have opened alias room -- mark the event for the arena's busy latch
        # (the latch clears when the epoch moved; no census per decision, no timer -- this here is the EVENT, not a tick).
        # B4 (review 1112): the trim of the freed bytes rides the EXISTING hand-back side job through the give-back's own
        # phase-1 post -- with the latch up, phase 1 still runs (chunk_fit.room), so a second post here ("alias-latch") only
        # overwrites the one pending slot of the real hand-back request and makes take() skip phase 1. It is not needed.
        from flliper.srt import formhp_room_alias as _ra

        _ra.note_event("stage-buffers-freed")
    except Exception:  # noqa: BLE001 -- an instrument of the alias side
        pass


def _releasable_stage_bytes() -> int:
    """formhp-stagewiden-1103: card bytes of the persistent KV staging buffer(s) the next pool drop provably frees (``formhp_kvstream.releasable_holder_bytes``); 0 when none /
    a credited pass keeps its holder. Never raises."""
    try:
        from flliper.srt import formhp_kvstream as _ks

        return int(_ks.releasable_holder_bytes())
    except Exception:  # noqa: BLE001 -- no streaming module
        return 0


def _kept_stage_bytes() -> int:
    """Card bytes of the persistent staging buffer(s) a release / WIDEN kept alive (``keep_credited``): they sit in the dropped pool's segments and are NOT returned."""
    try:
        from flliper.srt import formhp_kvstream as _ks

        return int(_ks.kept_credited_bytes())
    except Exception:  # noqa: BLE001
        return 0


def creep_bytes(rows: int, before: int, after: int) -> int:
    """formhp-pfcreep-1031 CREEP: the kept pools grew (``after > before``) in a pass no wider than the widest pass of the lend that
    sized them (``before > 0``): same-width growth -- a context-dependent allocation cutting a new segment (see the module note), not
    a wider pass. Counted in STATS["creep_mib"] / ["creep_passes"]; returns the bytes (0 = none). Read BEFORE :func:`note_pass`."""
    if int(before) <= 0 or int(after) <= int(before) or int(rows) > int(_LEND["rows_max"]):
        return 0
    n = int(after) - int(before)
    STATS["creep_mib"] = float(STATS.get("creep_mib", 0.0)) + n / 2**20
    STATS["creep_passes"] = int(STATS.get("creep_passes", 0)) + 1
    return n


#: formhp-pfcreep-1031 SIZE CLASS: from torch's kMinLargeAlloc (10 MiB) on an allocation gets its OWN segment (rounded to 2 MiB) --
#: the regime in which a size that changes from pass to pass strands the previous segment in a kept pool
CLASS_MIN_BYTES = 10 * 2**20


def size_class_on() -> bool:
    """formhp-pfcreep-1031 ``FLLIPER_FORMHP_PFPOOL_SIZE_CLASS`` (default ON; Notaus 0 = context buffers exact as before)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", True)


def routes_here() -> bool:
    """True while a pool pass is in flight AND the caller's allocations land in its kept pool: the shared pool routes the pass's
    stream (the caller is on it), the per-thread pool routes the pass's host thread (the caller is it). Never while capturing."""
    if not _PASS["active"] or _capturing():
        return False
    routed = int(_PASS.get("stream", 0) or 0)
    if routed:
        try:
            import torch

            return _stream_handle(torch) == routed
        except Exception:  # noqa: BLE001
            return False
    with _LOCK:
        return bool(_PASS["pools"]) and int(_PASS.get("thread", 0) or 0) == threading.get_ident()


def class_bytes(nbytes: int) -> int:
    """formhp-pfcreep-1031 SIZE CLASS: the bytes to allocate for a buffer of ``nbytes`` whose size follows the CONTEXT (prefix
    length), not the pass's rows: the next power of two while the kept pool routes the caller and ``nbytes`` >= CLASS_MIN_BYTES,
    else ``nbytes`` itself. A chunk sequence of one long prompt then re-uses one segment per class instead of cutting (and
    stranding) one per chunk; the pass's pool bytes stay measured (FORMHP-PFPOOL PASS), so the price books the class block."""
    n = int(nbytes)
    if n < CLASS_MIN_BYTES or not size_class_on() or not routes_here():
        return n
    c = 1 << (n - 1).bit_length()
    STATS["classed"] = int(STATS.get("classed", 0)) + 1
    STATS["classed_pad_mib"] = float(STATS.get("classed_pad_mib", 0.0)) + (c - n) / 2**20
    return c


def _context_alloc(shape: Tuple[int, ...], dtype: Any, device: Any, fill: Optional[float], numel: int, item: int, cb: int, nbytes: int) -> Any:
    """The allocation of :func:`context_buffer` itself (``cb`` = the class bytes, ``== nbytes`` = the exact plain allocation)."""
    import torch

    if cb == nbytes:
        if fill is None:
            return torch.empty(shape, dtype=dtype, device=device)
        if float(fill) == 0.0:
            return torch.zeros(shape, dtype=dtype, device=device)
        return torch.full(shape, fill, dtype=dtype, device=device)
    t = torch.empty(-(-cb // item), dtype=dtype, device=device)[:numel].view(shape)
    if fill is not None:
        t.fill_(fill)
    return t


class _OutsideShort(Exception):
    """formhp-ctxpost-1112: the context buffer found no driver-free bytes outside the route (class block and exact size both lost): the caller cuts it in the pool."""

    def __init__(self, exc: BaseException, nbytes: int) -> None:
        super().__init__(f"context buffer {nbytes >> 20} MiB: no driver-free bytes outside the route")
        self.exc = exc
        self.nbytes = int(nbytes)


#: formhp-ctxpost-1112: what the outside route found short (count, last request, last driver-free reading) -- the figure the grant (alias_budget) can read
CTX_SHORT: Dict[str, int] = {"n": 0, "bytes": 0, "free": -1}


def pool_fallback_on() -> bool:
    """formhp-ctxpost-1112 ``FLLIPER_FORMHP_CTX_OUTSIDE_POOL_FALLBACK`` (default ON; 0 = the old 2 s wait outside the route and then the OOM)."""
    return _env_on("FLLIPER_FORMHP_CTX_OUTSIDE_POOL_FALLBACK", True)


def _note_outside_short(short: "_OutsideShort", device: Any) -> None:
    """formhp-ctxpost-1112: count and name the fallback (first and every 8th: the card's driver-free at that moment, the pool the buffer is cut from)."""
    free = -1
    try:
        from flliper.srt import formhp_oom_retry as _oomr

        f = _oomr._driver_free(device)
        free = -1 if f is None else int(f)
    except Exception:  # noqa: BLE001 -- a reading
        pass
    CTX_SHORT["n"] = int(CTX_SHORT.get("n", 0)) + 1
    CTX_SHORT["bytes"] = int(short.nbytes)
    CTX_SHORT["free"] = free
    STATS["ctx_outside_short"] = int(STATS.get("ctx_outside_short", 0)) + 1
    n = int(CTX_SHORT["n"])
    if n == 1 or n % 8 == 0:
        logger.warning("%s CTX-OUTSIDE SHORT need_mib=%d driver_free_mib=%s (n=%d): no driver-free bytes for the QSA logits buffer outside the route (the lend's room is no driver-free); "
                       "the buffer is cut from the kept pass pool, whose price carries it (formhp-ctxpost-1112; FLLIPER_FORMHP_CTX_OUTSIDE_POOL_FALLBACK=0 = the old wait)",
                       MARK, short.nbytes >> 20, "-" if free < 0 else free >> 20, n)


def _context_alloc_outside(shape: Tuple[int, ...], dtype: Any, device: Any, fill: Optional[float], numel: int, item: int, cb: int, nbytes: int) -> Any:
    """The allocation of :func:`context_buffer` while the route is suspended: the class block; a failed cudaMalloc has already flushed the general cache (torch does it itself here), so
    the next step is the exact size once (review 87-1) and then the §78 helper with a WORKING empty_cache (``route_active`` False) for a short budget."""
    try:
        return _context_alloc(shape, dtype, device, fill, numel, item, cb, nbytes)
    except BaseException as exc:  # noqa: BLE001 -- only an OOM is handled
        from flliper.srt import formhp_oom_retry as _oomr

        if not _oomr._is_oom(exc):
            raise
        if cb != nbytes:
            _oomr.STATS["exact_fallback"] += 1
            try:
                out = _context_alloc(shape, dtype, device, fill, numel, item, nbytes, nbytes)
                _oomr.STATS["exact_immediate"] = int(_oomr.STATS.get("exact_immediate", 0)) + 1
                return out
            except BaseException as exc2:  # noqa: BLE001
                if not _oomr._is_oom(exc2):
                    raise
                exc = exc2
        if pool_fallback_on():
            # formhp-ctxpost-1112 (hf7d3 boot: ``OOM-RETRY FAILED what=qsa-context-buffer need 126 free 107 waited 2000.8 ms route=none``): the class block AND the exact
            # size lost outside the route, and the failed cudaMalloc has just flushed the general cache -- the card has no driver-free bytes for this buffer (a ROOM_ALIAS lend raises
            # no driver-free: the pass pool sits in held cells). The pass's pool PRICE carries this very buffer (the context term), so the pool is the place that was paid for it:
            # hand the allocation back to the caller, which cuts it inside the route (named, counted) -- no 2 s wait with the scheduler thread held, no death.
            raise _OutsideShort(exc, nbytes)
        return _oomr.alloc(lambda: _context_alloc(shape, dtype, device, fill, numel, item, nbytes, nbytes), nbytes, "qsa-context-buffer", device,
                           first_exc=exc, route_active=False, budget=_oomr.ctx_budget_s())


def outside_on() -> bool:
    """§92 ``FLLIPER_FORMHP_CTX_OUTSIDE_ROUTE`` (default ON; 0 = the context buffers stay class blocks of the kept pass pool, as before)."""
    return _env_on("FLLIPER_FORMHP_CTX_OUTSIDE_ROUTE", True)


def outside_available() -> bool:
    """§92: can a context buffer be allocated OUTSIDE the stream-routed kept pool (the shared stream route is the pass's route and torch has the stream API)?"""
    try:
        import torch

        return bool(outside_on() and shared_on() and _stream_api(torch) is not None)
    except Exception:  # noqa: BLE001
        return False


_SUSPEND_SAID = [False]


@contextlib.contextmanager
def _on_pass_stream(handle: int, dev: Any) -> Iterator[None]:
    """oomfix-1109 F4: the pass's own stream (raw CUDA handle) current for the body -- ``_cuda_beginAllocateCurrentStreamToPool`` filters by the CURRENT stream, so
    a route suspended from another stream (a seat chain's) must be entered again with the pass's stream current. Already current / no handle: no switch."""
    import torch

    if not handle or _stream_handle(torch) == int(handle):
        yield
        return
    with torch.cuda.stream(torch.cuda.ExternalStream(int(handle), device=dev)):
        yield


@contextlib.contextmanager
def _outside_route(any_stream: bool = False) -> Iterator[bool]:
    """§92 (230ej died: ``FORMHP-OOM-POOLS need=128 MiB ... serves general=True kept=False ... a pass routed into the kept pool cannot use it``; kept
    pool 3636 reserved, largest free block 71 MiB, general pool 1132 free with a 426 MiB block, ``empty_cache could return 22 MiB``): the QSA logits context buffer is a persistent,
    CLASSED buffer (one 128 MiB class block at a time, 24 allocations a pass, freed after its top-k) -- it has no business in a pool whose blocks the pass's activations cut up.
    The route of the pass's STREAM is suspended around the one allocation (``endAllocateToPool`` + ``releasePool`` -- the pair the pass exit uses -- then
    ``beginAllocateCurrentStreamToPool`` again): the block comes from the general pool (re-used class after class, creep 0), and a failed cudaMalloc in that moment
    flushes the general cache itself (torch releases it only while ``captures_underway`` is empty -- which it is again, for this stream, while the route is suspended).
    Only the shared stream route (the pass's own); anything else yields False and the caller keeps the old path. The same thread allocates, the baton runs one range at a
    time on the stream, the re-entry restores the entry for the rest of the pass; a failed re-entry is named and the pass goes on in the general pool.

    ``any_stream`` (oomfix-1109 F4, the device collect's landing buffer: allocated on a seat chain's stream while the pass pool routes ANOTHER one): suspend as soon as a
    pass route STANDS (``_PASS["active"]``, not capturing), whichever stream is current -- what an OOM there is about is ``captures_underway`` (torch parks frees and
    does not flush the general cache while the pass's pool stands in it), not the routing of this one allocation. The re-entry then runs with the PASS stream current
    (:func:`_on_pass_stream`), else ``begin`` would route the caller's stream. Default False = unchanged (the caller must be on the routed stream)."""
    pool = None
    api = None
    dev = None
    ok = False
    pass_handle = 0
    try:
        import torch

        standing = (bool(_PASS["active"]) and not _capturing()) if any_stream else routes_here()
        if outside_on() and standing and int(_PASS.get("stream", 0) or 0) and not _PASS.get("suspended"):
            api = _stream_api(torch)
            with _LOCK:
                pool = _KEPT.get("pass")
            if api is not None and pool is not None:
                dev = torch.cuda.current_device()
                pass_handle = int(_PASS.get("stream", 0) or 0)
                api[1](dev, pool.id)
                api[2](dev, pool.id)
                _PASS["suspended"] = True
                ok = True
    except Exception as exc:  # noqa: BLE001 -- the old path, named once
        STATS["outside_failed"] = int(STATS.get("outside_failed", 0)) + 1
        _say_once("outside", "%s context buffer: the route could not be suspended (%s: %s) -- the buffer stays in the kept pool", MARK, type(exc).__name__, exc)
        ok = False
    try:
        yield ok
    finally:
        if ok:
            _PASS["suspended"] = False
            try:
                if any_stream:
                    with _on_pass_stream(pass_handle, dev):
                        api[0](dev, pool.id)
                else:
                    api[0](dev, pool.id)
            except Exception as exc:  # noqa: BLE001 -- the rest of the pass runs in the general pool, named
                STATS["outside_failed"] = int(STATS.get("outside_failed", 0)) + 1
                _say_once("outside_reenter", "%s the pass's route could not be re-entered after a context buffer (%s: %s) -- the rest of the pass allocates in the general pool", MARK,
                          type(exc).__name__, exc)


def _fe_ctx(in_pool: bool) -> None:
    """§92 FEATURE-EFFECT ``pf-ctx-buffer``: 1.0 for a context buffer cut from the kept pass pool, 0.0 for one allocated outside the route; target 0."""
    try:
        from flliper.srt import feature_effect as fe

        fe.register("pf-ctx-buffer", "ctx_buffers_from_the_kept_pass_pool_share", 0.0, 0.0, cost="a pass's QSA logits class block (128 MiB) that fragments the kept pool and cannot flush the general cache",
                    physics_src="zero by construction: the block is allocated outside the route", verdict_fn=_ctx_verdict)
        fe.observe("pf-ctx-buffer", 1.0 if in_pool else 0.0)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _ctx_verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    n = int(f.seen.get("metric", 0))
    inpool = sum(1 for v in f.samples.get("metric", []) if v > 0)
    try:
        from flliper.srt import formhp_oom_retry as _o

        oo = _o.STATS
        extra = f"buffers={n} from_pool={inpool} outside={int(STATS.get('ctx_outside', 0))} ooms_recovered={int(oo.get('recovered', 0))} ooms_failed={int(oo.get('failed', 0))} exact_immediate={int(oo.get('exact_immediate', 0))}"
    except Exception:  # noqa: BLE001
        extra = f"buffers={n} from_pool={inpool}"
    if inpool == 0:
        return "OK", f"{n} context buffers, none from the kept pass pool", extra
    return "IMPL_GAP", f"{inpool} of {n} context buffers were cut from the kept pass pool (the route could not be suspended: see outside_failed)", extra


def context_buffer(shape: Any, dtype: Any, device: Any, fill: Optional[float] = None) -> Any:
    """formhp-pfcreep-1031: a contiguous tensor of ``shape`` for a context-sized buffer (``torch.empty`` / ``zeros`` / ``full`` with
    ``fill``) -- carved from the front of a :func:`class_bytes` block while the kept pool routes the caller (same values, same
    strides; the block lives as long as the tensor or a view of it), else exactly the plain allocation.

    §85 OOM RETRY (230eh, ``Tried to allocate 128.00 MiB ... 39.06 MiB is free ... 4.22 GiB reserved but unallocated`` here, in the QSA
    indexer's logits): inside the kept pool a failed cudaMalloc does not flush the general cache (module note), so the 128 MiB class block lost
    against bytes that ``empty_cache`` returns. An OOM here goes through ``formhp_oom_retry.alloc`` (the §78 path: a caught OOM to the VRAM ledger,
    ``empty_cache``, then retries while the driver-free bytes fit the request, for at most a quarter of the peer deadline; out of budget the
    original exception stands). The normal path is one ``try``: no extra call, no extra read. Notaus FLLIPER_FORMHP_OOM_RETRY_S=0."""
    import torch

    shape = tuple(int(x) for x in shape)
    numel = 1
    for x in shape:
        numel *= x
    item = int(getattr(dtype, "itemsize", 0) or torch.empty((), dtype=dtype).element_size())
    nbytes = numel * item
    cb = class_bytes(nbytes)
    sb = stage_ctx_bytes()
    if sb and 0 < nbytes <= sb and size_class_on():
        # (95) a PF2b stage pass: every context buffer up to the stage's workspace is carved from ONE block size (re-used by torch call after call)
        cb = max(cb, 1 << (sb - 1).bit_length())
        STATS["stage_ctx"] = int(STATS.get("stage_ctx", 0)) + 1
    big = nbytes >= CLASS_MIN_BYTES and routes_here()
    if big:
        # §92: a routed pass allocates its context buffer OUTSIDE the route (the class block, from the general pool; a failed cudaMalloc flushes the cache itself there)
        try:
            with _outside_route() as out_ok:
                if out_ok:
                    if not _SUSPEND_SAID[0]:
                        _SUSPEND_SAID[0] = True
                        logger.info("%s CTX-OUTSIDE ON: the QSA logits context buffer (class %d MiB for %d MiB) is allocated outside the kept pass pool's route; FEATURE-EFFECT name=pf-ctx-buffer "
                                    "(from_pool must stay 0); FLLIPER_FORMHP_CTX_OUTSIDE_ROUTE=0 = the old class block in the pool", MARK, cb >> 20, nbytes >> 20)
                    STATS["ctx_outside"] = int(STATS.get("ctx_outside", 0)) + 1
                    _fe_ctx(False)
                    return _context_alloc_outside(shape, dtype, device, fill, numel, item, cb, nbytes)
        except _OutsideShort as short:
            # the route is back (the context manager's finally ran): the buffer is cut inside it, the old in-pool path below
            _note_outside_short(short, device)
    if big:
        _fe_ctx(True)   # a big context buffer cut inside the kept pool (the route could not be suspended, or the knob is off)
    try:
        return _context_alloc(shape, dtype, device, fill, numel, item, cb, nbytes)
    except BaseException as exc:  # noqa: BLE001 -- only an OOM is handled; the rest re-raises at once
        try:
            from flliper.srt import formhp_oom_retry as _oomr
        except ImportError:  # no retry module: the original OOM
            raise exc
        if not _oomr._is_oom(exc):
            raise
        # §87-B: the retry waits, syncs and frees -- none of it may happen inside a CUDA graph capture (qsa/mqa.py tilelang_qsa_mqa_decode reaches this
        # function from the captured decode graph: a cudaFree during the capture invalidates it, and the poll would sit in the round path, §3c), and
        # outside a routed pass torch flushes the general cache on a failed cudaMalloc itself (nothing left for the retry to add)
        if _capturing():
            _oomr.STATS["capture_skipped"] += 1
            _oomr._fe("capture_skipped")
            raise
        if not routes_here():
            _oomr.STATS["unrouted_skipped"] += 1
            _oomr._fe("unrouted_skipped")
            raise
        # §87-A2: the retry asks for EXACTLY nbytes (not the power-of-two class block: up to 2x the bytes, the very reason a 128 MiB class lost) and
        # §87-C hands the caught OOM over (``first_exc``): the allocation is not tried a second time before the wait (one OOM was counted twice by the
        # allocator's observer and used up the census's pickles). §87-A3: ``route_active`` = empty_cache frees nothing here, the wait is short.
        if cb != nbytes:
            _oomr.STATS["exact_fallback"] += 1
            _oomr._fe("exact_fallback")
            # review 87-1: the exact size may come out of a free block of the kept pool (the class block did not fit anywhere): try it ONCE at once, no driver-free condition
            try:
                out = _context_alloc(shape, dtype, device, fill, numel, item, nbytes, nbytes)
                _oomr.STATS["exact_immediate"] = int(_oomr.STATS.get("exact_immediate", 0)) + 1
                return out
            except BaseException as exc2:  # noqa: BLE001 -- only an OOM goes on to the wait; anything else is the caller's
                if not _oomr._is_oom(exc2):
                    raise
                exc = exc2
        return _oomr.alloc(lambda: _context_alloc(shape, dtype, device, fill, numel, item, nbytes, nbytes), nbytes, "qsa-context-buffer", device,
                           first_exc=exc, route_active=True)


def note_widen_return(whole: int, returned: int) -> float:
    """formhp-widen-1031 WIDEN RETURN: a WIDEN dropped the kept shared pool whose wholly free segments were ``whole`` bytes; the
    reserved bytes fell by ``returned`` across the drop + empty_cache. Records min(1, returned / whole) (the general cache the same
    empty returns can only raise it); returns it."""
    if int(whole) <= 0:
        return 1.0
    frac = max(0.0, min(1.0, float(returned) / float(whole)))
    _WIDEN_RET.append(frac)
    del _WIDEN_RET[:-RATIO_KEEP]
    STATS["widen_returned_mib"] = max(0, int(returned)) / 2**20
    STATS["widen_whole_mib"] = int(whole) / 2**20
    logger.info("%s WIDEN dropped the kept pass pool: wholly free %d MiB, reserved fell by %d MiB -> returned share %.3f (min of the "
                "recent %d: %.3f; the credit of a wider pass is the wholly free bytes x that share, formhp-widen-1031)", MARK,
                int(whole) >> 20, max(0, int(returned)) >> 20, frac, len(_WIDEN_RET), widen_return_frac())
    return frac


def widen_return_frac() -> float:
    """formhp-widen-1031: the share of the wholly free segments a WIDEN gives back (min of the recent measured ones; 1.0 until one)."""
    return min(_WIDEN_RET) if _WIDEN_RET else 1.0


#: formhp-pbmin-1104 v4 (review SOLL): the WIDEN return share a fresh-pool LAYERPF window is credited while fewer than WIDEN_CREDIT_MIN_SAMPLES drops
#: were measured
WIDEN_CREDIT_FEW_SAMPLES_FRAC = 0.8
WIDEN_CREDIT_MIN_SAMPLES = 2


def widen_credit_two_samples_on() -> bool:
    """formhp-pbmin-1104 v4 ``FLLIPER_FORMHP_PFPOOL_WIDEN_CREDIT_TWO_SAMPLES`` (default ON; 0 = the window takes the measured share from the first drop)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_WIDEN_CREDIT_TWO_SAMPLES", True)


def widen_credit_window_scale() -> float:
    """formhp-pbmin-1104 v4 (review SOLL, 230bn: the 3498 MiB WIDEN credit of the fresh-pool window stood on ONE drop, "returned share 1.000 (min of the
    recent 1)", and the OOM showed 3.01 GiB reserved-but-unallocated): the factor on a fresh-pool WINDOW's WIDEN credit -- min(share, 0.8) / share
    while fewer than 2 drops were measured, 1.0 from the second (and with the switch off). The chunk path keeps the measured share (its WIDEN price is
    bound to the measured fresh-pool peak, review question 3)."""
    if not widen_credit_two_samples_on() or len(_WIDEN_RET) >= WIDEN_CREDIT_MIN_SAMPLES:
        return 1.0
    frac = widen_return_frac()
    if frac <= 0.0:
        return 1.0
    return min(frac, WIDEN_CREDIT_FEW_SAMPLES_FRAC) / frac


#: formhp-harmfloor-1104: the pass CHUNK-FIT decided last -- its rows and the gross pool-side price it booked (``raw``: before the kept pool's
#: credit, the KV staging booked apart); the HARM comparison of a fresh pass reads it
_DECIDED: Dict[str, int] = {"rows": 0, "raw": 0}


def note_decided(rows: int, raw_bytes: int) -> None:
    """formhp-harmfloor-1104: CHUNK-FIT's decision -- ``rows`` and the gross price it booked for the pass's pool side (``raw``)."""
    _DECIDED.update(rows=max(0, int(rows)), raw=max(0, int(raw_bytes)))


def harm_like_for_like_on() -> bool:
    """formhp-harmfloor-1104 ``FLLIPER_FORMHP_CHUNKWIDTH_HARM_BOOKED`` (default ON; 0 = the bare WIDEN floor at the rows that ran against the net with
    its staging, bisect only)."""
    return _env_on("FLLIPER_FORMHP_CHUNKWIDTH_HARM_BOOKED", True)


def harm_floor_mib(rows: int) -> float:
    """formhp-harmfloor-1104 (230bq FEATURE-EFFECT chunk-width verdict=HARM "a_fresh_pass_took_1.08_x / 1.19_x its floor"): the MiB a fresh pass of
    ``rows`` rows was BOOKED for -- the larger of the WIDEN floor at those rows and the gross price of the decision it ran under (a pass runs at most
    the decided rows: 230bq PASS id=3 ran 11226 of 12416 decided rows, booked 9754 MiB; the bare floor at 11226 rows said 8741). It is held against
    the pass's net LESS its KV staging (CHUNK-FIT books the staging apart: "kv staging 413 MiB")."""
    f = float(widen_floor_mib(int(rows))) if widen_mib_per_row() is not None else 0.0
    if f == float("inf"):
        f = 0.0
    if int(_DECIDED["rows"]) >= int(rows) > 0:
        f = max(f, float(_DECIDED["raw"]) / 2**20)
    return f


def note_widen_peak(rows: int, gross_bytes: int, side_books: int, staged: int = 0) -> Optional[float]:
    """formhp-widen-1031 WIDEN PEAK: a fresh-pool pass of ``rows`` rows took ``gross_bytes`` (reserved peak - reserved at its start,
    pool growth included) with ``side_books`` booked apart by CHUNK-FIT -> its MiB per row; None = nothing learned."""
    if int(rows) <= 0 or int(gross_bytes) <= 0:
        return None
    net_mib = max(0, int(gross_bytes) - max(0, int(side_books))) / 2**20
    try:  # formhp-widenfit-1102 v2 (review 70b): the floor that priced this pass, against what it took (OOM evidence)
        if widen_mib_per_row() is not None:
            if harm_like_for_like_on():  # formhp-harmfloor-1104: booked against measured, both without the KV staging CHUNK-FIT books apart
                _f, _m = float(harm_floor_mib(int(rows))), max(0.0, float(net_mib) - max(0, int(staged)) / 2**20)
            else:
                _f, _m = float(widen_floor_mib(int(rows))), float(net_mib)
            if _f > 0 and _f != float("inf"):
                from flliper.srt import formhp_chunkwidth_effect as _cwfx

                _cwfx.note_peak(_m, _f)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    r = net_mib / float(rows)
    _WIDEN.append(r)
    del _WIDEN[:-RATIO_KEEP]
    try:  # formhp-widenfit-1102 (Qwen-9 review): the pass's prefill FORM (wavefront ranges K) rides with the point
        _k = int(planned_form(int(rows))[0])
    except Exception:  # noqa: BLE001 -- no runtime: sequential
        _k = 1
    _WIDEN_PTS.append((int(rows), float(net_mib), _k))   # formhp-widenfit-1102: the line's points
    del _WIDEN_PTS[:-RATIO_KEEP]
    # v2 (review 70b MUST 1): the boot's WIDEST fresh passes in a slot of their own -- they never age out of the 16-ring
    _WIDEN_WIDE.append((int(rows), float(net_mib), _k))
    _WIDEN_WIDE.sort(key=lambda p: (-p[0], -p[1]))
    del _WIDEN_WIDE[WIDE_SLOT_KEEP:]
    return r


def widen_mib_per_row() -> Optional[float]:
    """formhp-widen-1031: the learned card MiB per row of a fresh-pool pass (max of the recent ones), None until measured."""
    return max(_WIDEN) if _WIDEN else None


#: formhp-widenfit-1102 (strand 4, review 70). R1 boot
#: ..._862730a3c3_1102_193243: WIDEN-PEAK id=89 (right after the 8305-row pass) took 5721 MiB at 1024 rows = 5.5872 MiB/row, every
#: other fresh pass 0.31-0.85 MiB/row (1035-9728 rows). As a PER-ROW floor (the max of the recent ratios x rows) it priced every fresh width
#: at >= 5.59 MiB/row: a 248772-row prompt ran in 1792-row chunks with 8-9 GB avail and 12 GB of expert slots lent for a 16384-row chunk,
#: self-sealing (a sample ages out only by a new fresh pass, which the floor priced out). The per-row model is the defect: a fresh pool's
#: peak is a FIXED part plus a per-row part, and a narrow pass carries the fixed part over few rows. The floor is now:
#: * the robust line a + b x rows over the recent (rows, net MiB) samples (formhp_pdconc.robust_line: Theil-Sen slope over pairs at least
#:   1.5x apart, median-residual intercept; same gate: >= 8 points, >= 2x width spread) -- a rare high peak stays in the data and moves
#:   the line only by its rank, no sample is ignored;
#: * never below what a pass of COMPARABLE width took per row (rows >= WIDE_KEEP_FRAC x the width): a measured peak is evidence for its own
#:   width range -- the 1024-row peak binds widths up to ~1365 rows, never a 10k-row pass;
#: * no line (too few samples or width spread) and no comparable sample: the old max ratio x rows (the conservative fallback, named).
#: The line is fitted from passes it priced, but it cannot seal its own window: it prices wider widths by its slope, so wide passes keep
#: coming (the pdconc lesson). FLLIPER_FORMHP_PFPOOL_WIDEN_FIT (default ON; Notaus 0 = the max ratio x rows, as before).
_WIDEN_PTS: List[tuple] = []
_WIDEN_FIT_SAID: Dict[str, Any] = {"key": None}
#: formhp-widenfit-1103 v5 (A3): robust_line per point set (keyed by the points themselves: never stale)
_WIDEN_LINE_MEMO: Dict[tuple, Any] = {}
_MISS = object()
#: v2 (review 70b): the boot's widest fresh passes (rows, net MiB, form), boot-wide, the WIDE_SLOT_KEEP widest
_WIDEN_WIDE: List[tuple] = []
WIDE_SLOT_KEEP = 4
#: v2 (review 70b MUST 1/2): a fresh width beyond WIDEN_RATCHET x the widest measured fresh pass is not priced in this step --
#: the next wider pass is evidence for the next step (the stepwise rule of the OOM strategy); it also breaks the seal a narrow-only
#: sample set had under the max-ratio fallback
WIDEN_RATCHET = 2.0


def widen_fit_on() -> bool:
    return _env_on("FLLIPER_FORMHP_PFPOOL_WIDEN_FIT", True)


def widen_beyond_on() -> bool:
    """formhp-pbmin-1104 (230bl: 97 of 109 LAYERPF decisions ``no_window_fits need_mib=1099511628139`` = ``_UNAFFORDABLE_BYTES``; the chunk room
    "priced for a 13056-row chunk, not 16384: wider is beyond the WIDEN ratchet"): a fresh width beyond WIDEN_RATCHET x the widest measured fresh
    pass is priced by the MEASURED envelope / line (the boot's own fresh-pool slope, never below the widest pass's ratio), not as unaffordable --
    the ratchet sealed itself (no wider pass ran, so no wider evidence ever came). The source is named ``<src>_beyond``; the pass after it is the
    next sample (WIDEN-PEAK), the near-OOM line stays the hard one. ``FLLIPER_FORMHP_PFPOOL_WIDEN_BEYOND`` (default ON; 0 = the ratchet's
    sentinel, for a bisect)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_WIDEN_BEYOND", True)


@_PM.once()
def _widen_pts() -> List[tuple]:
    """The (rows, net MiB) points -- only while they are the same samples as ``_WIDEN`` (one per ratio, same order); a ratio list set or
    cleared without its points (a hermetic fixture) has no points, and the floor takes the max ratio as before."""
    pts = list(_WIDEN_PTS)
    if len(pts) != len(_WIDEN) or any(abs(p[1] / float(p[0]) - float(x)) > 1e-9 for p, x in zip(pts, _WIDEN) if p[0] > 0):
        return []
    return pts


def _form_pts(rows: int, pts: List[tuple], need: int) -> List[tuple]:
    """formhp-widenfit-1102 (Qwen-9 review; :func:`fresh_floor_mib`: the pool of a fresh pass follows the prefill FORM -- the wavefront's
    first range -- not the rows): the points of the same form K as a ``rows``-row pass when there are at least ``need`` of them, else all."""
    try:
        k = int(planned_form(int(rows))[0])
    except Exception:  # noqa: BLE001
        k = 1
    same = [p for p in pts if (int(p[2]) if len(p) > 2 else 1) == k]
    return same if len(same) >= int(need) else pts


def widen_line(rows: Optional[int] = None) -> Optional[tuple]:
    """(a MiB, b MiB/row) of the fresh-pool peak, robust (formhp_pdconc.robust_line) -- over the points of ``rows``' prefill form when that
    form has the line's gate of points, else over all; None below the gate or with the switch off."""
    pts = _widen_pts()
    if not widen_fit_on() or not pts:
        return None
    try:
        from flliper.srt import formhp_chunk_fit as _CF
        from flliper.srt import formhp_pdconc as _pdc

        if rows is not None:
            pts = _form_pts(int(rows), pts, int(_CF.PREFILL_FIT_MIN_ROUNDS))
        xy = tuple((int(p[0]), float(p[1])) for p in pts)
        # formhp-widenfit-1103 v5 (review A3): the line of the same points is memoised -- Theil-Sen over the pairs of 16 points
        # was most of widen_floor's 86 us, paid per width of every price scan
        hit = _WIDEN_LINE_MEMO.get(xy, _MISS)
        if hit is _MISS:
            if len(_WIDEN_LINE_MEMO) >= 8:
                _WIDEN_LINE_MEMO.clear()
            hit = _WIDEN_LINE_MEMO[xy] = _pdc.robust_line(list(xy))
        return hit
    except Exception:  # noqa: BLE001 -- no line: the comparable / fallback terms
        return None


def widen_slope(wide: List[tuple]) -> float:
    """formhp-widenfit-1103 v6 (reviews A1 of v4 and v5): the envelope's slope (MiB per row) from the boot's widest fresh passes --
    max(the UPPER median of their ratios, the ratio of the widest pass itself).

    v5 (review of v4, OOM direction): a WIDEN-PEAK sample is the growth of the RESERVED bytes over the pass (``note_outside``: peak_reserved
    - res_start - side books); allocator cache present at the pass start (``pass_scope`` cache_start, 2.3-3.7 GB per fresh pass in boot
    ..._1103_024438) serves allocations without a cudaMalloc, and a side book that over-books nets the sample down -- every sample is a
    LOWER bound of its pass's real peak. The smallest ratio (v4) made the worst under-measurement the slope: the probe (1024, 900),
    (2048, 1800), (8192, 400) priced 16384 rows at 2500 MiB (honest 0.88 MiB/row: 14400). Adding the cache_start to every sample would
    be a blanket surcharge of GBs per pass, so the slope is the upper median (of 4: the second largest; of 3: the middle; of 2: the
    larger): it stands up to two under-measured passes of four and to one narrow rare peak among the widest (review 70b MUST 2).

    v6 (review of v5, under-price direction): a SUPERLINEAR peak (QSA logits ~ rows x ctx, workspaces) grows its MiB per row with the
    width -- then the widest pass carries the largest ratio, exactly the value the upper median drops (review probe y = 300 + 0.25 x +
    2e-5 x^2 over 1024..8192 rows: 16384 priced at 7145 MiB). The widest pass's own ratio is therefore a floor of the slope: it is the
    measurement at the width nearest to the one priced. A narrow rare peak is never the widest pass, and an under-measured widest pass
    only lowers its own ratio (the max ignores it): (1024, 900), (2048, 1800), (8192, 400) stays 0.879. Beyond the widest pass the
    linear envelope cannot bound a curved peak -- WIDEN_RATCHET (2 x the widest) limits that step, the next wider pass is its evidence."""
    rs = sorted(p[1] / float(p[0]) for p in wide if p[0] > 0)
    if not rs:
        return 0.0
    top = max((p for p in wide if p[0] > 0), key=lambda p: (int(p[0]), float(p[1])))
    return max(float(rs[len(rs) // 2]), float(top[1]) / float(top[0]))


def widen_floor(rows: int) -> tuple:
    """formhp-widenfit-1102 v2 (review 70b): (MiB, source) the fresh-pool peak floor of a ``rows``-row fresh pass; source = envelope |
    line | comparable | ratchet | max | none. A fresh pool's peak is a fixed part plus a per-row part, ``a + b x rows`` with ``a >= 0``; then
    every sample bounds the slope (``b <= y_j / x_j``) and every sample at a width ``x_i <= w`` bounds the peak at ``w``:
    ``peak(w) <= y_i + r x (w - x_i)``. With the fit on the floor is the max of

    * the ENVELOPE: max over the samples at or below ``w`` of ``y_i + r x (w - x_i)``, ``r`` the slope of :func:`widen_slope` (the
      UPPER median of the boot's widest passes' ratios, never below the widest pass's own) -- a real rare peak stays in (as a fixed
      part, never scaled by the rows), and every measured pass is covered at its own width (no median under-pricing);
    * the robust line plus its largest positive residual over the widest passes;
    * a comparable-width pass's ratio x rows (ring and widest slot, same form preferred);

    and beyond WIDEN_RATCHET x the widest measured fresh pass it is ``inf`` (source ratchet): one step at most doubles the evidence --
    the next pass is the evidence for the next step, which also breaks the seal a narrow-only set had under the max-ratio fallback.
    Fit off, or ratios without points (hermetic fixtures): the max ratio x rows, as before."""
    w = int(rows)
    wmax = widen_mib_per_row()
    if w <= 0 or wmax is None:
        return 0.0, "none"
    pts = _widen_pts() if widen_fit_on() else []
    if not pts:
        return float(wmax) * w, "max"
    wide = list(_WIDEN_WIDE) or sorted(pts, key=lambda p: -p[0])[:WIDE_SLOT_KEEP]
    widest = max(p[0] for p in wide)
    beyond = w > WIDEN_RATCHET * widest
    if beyond and not widen_beyond_on():
        return float("inf"), "ratchet"
    cands = list({(int(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 1) for p in pts + wide})
    r_up = widen_slope(wide)   # formhp-widenfit-1103 v5/v6 (review A1): max(upper median, the widest pass's ratio)
    best, src = 0.0, "none"
    # the prefill FORM (Qwen-9 review): another form's fixed part is no evidence -- the envelope and the line's residual use the samples of
    # this width's form whenever that form has any (a form not run yet: every sample, conservatively)
    same = _form_pts(w, cands, 1)
    same_wide = _form_pts(w, [(int(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 1) for p in wide], 1)
    below = [p for p in same if 0 < p[0] <= w]
    if below:
        best, src = max(p[1] + r_up * (w - p[0]) for p in below), "envelope"
    comp_pts = _form_pts(w, [p for p in cands if p[0] > 0 and p[0] >= WIDE_KEEP_FRAC * w], 1)
    if comp_pts:
        cv = max(p[1] / float(p[0]) for p in comp_pts) * w
        if cv > best:
            best, src = cv, "comparable"
    ln = widen_line(w)
    if ln is not None:
        la, lb = float(ln[0]), float(ln[1])
        lv = la + lb * w + max([0.0] + [p[1] - (la + lb * p[0]) for p in same_wide])
        if lv > best:
            best, src = lv, "line"
    if beyond:  # formhp-pbmin-1104: priced by the measured envelope, never below the boot's max ratio x rows (the widest evidence per row)
        best, src = max(best, float(wmax) * w), src + "_beyond"
    if best <= 0.0:
        return float(wmax) * w, "max"
    return best, src


def widen_floor_mib(rows: int) -> float:
    return float(widen_floor(rows)[0])


#: v2: the byte price of a ratchet-refused width (``widen_floor`` inf): far above any card, never an int overflow
_UNAFFORDABLE_BYTES = 1 << 60


def widen_floor_bytes(rows: int) -> int:
    f = widen_floor_mib(rows)
    return _UNAFFORDABLE_BYTES if f == float("inf") else int(f * 2**20)


def widen_ratchet_rows() -> Optional[int]:
    """formhp-widenfit-1103 v5 (review A2): the widest fresh width :func:`widen_floor` still prices (WIDEN_RATCHET x the widest
    measured fresh pass); None while the ratchet does not apply (no fresh-pool points, the fit or the WIDEN price off)."""
    if widen_mib_per_row() is None or not widen_price_on() or not widen_fit_on() or widen_beyond_on():
        return None  # formhp-pbmin-1104: beyond the ratchet the measured envelope prices -- no clamp of the room's target
    pts = _widen_pts()
    if not pts:
        return None
    wide = list(_WIDEN_WIDE) or pts
    return int(WIDEN_RATCHET * max(int(p[0]) for p in wide))


def fresh_pool_pass(rows: int) -> bool:
    """formhp-widen-1031: a pass of ``rows`` rows starts a fresh pass pool -- no kept shared pool, or wider than the widest pass of
    the lend (WIDEN drops the kept one)."""
    if _DROP["assume"]:  # formhp-pfpool-drop-1102: priced as the fresh pool after a SHRINK-DROP
        return True
    with _LOCK:
        kept = "pass" in _KEPT
    return (not kept) or int(rows) > int(_LEND["rows_max"])


def _asked_of(rows: int) -> int:
    """``formhp_chunk_fit.asked_of_the_last``; 0 without that module."""
    import sys

    cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
    try:
        return int(cf.asked_of_the_last(rows)) if cf is not None else 0
    except Exception:  # noqa: BLE001 -- a stand-in without it
        return 0


def note_pass(rows: int, before: int, after: int) -> Optional[float]:
    """formhp-pfpool-fix-1030 RATCHET: the pool bytes per row a pass teaches; returns the ratio recorded (None = nothing learned).

    A pass that grew the kept pools (``after > before``) needed at most ``after`` bytes. Its rows are the right denominator only
    when the pools were empty before it (the lend's first pass); otherwise the pools were sized by the largest pass of the lend
    so far and served this one with them -- ``after`` is the bound for THAT many rows, never for this pass's fewer rows (the
    release boot: 8670 MiB / 1664 rows = 5.2 MiB/row, the 58k prompt in 1600-row chunks). The growth alone ((after - before) /
    rows) would under-book: the next pass of that width needs the whole ``after``, and CHUNK-FIT counts the kept free bytes as
    avail only once."""
    rows = int(rows)
    lend_max = int(_LEND["rows_max"])
    _LEND["rows_max"] = max(lend_max, rows)
    if _PIECE.over(rows):  # qwen-1224 (FORMHP-PIECE): a pass above the scheduler's size teaches its own price alone (:func:`note_outside`), never that of the widths below it
        return None
    if before <= 0 < rows:  # formhp-oom229d-1101: a fresh pool of this width ran (corroborates it, :func:`fresh_floor_mib`)
        _FRESH_ROWS.append(rows)
        del _FRESH_ROWS[:-RATIO_KEEP]
    if after <= before or rows <= 0:
        return None
    denom = rows if before <= 0 else max(rows, lend_max)
    # formhp-ggufroom-1031: the boot format's tier call beyond the Marlin chain is a FIXED term of the pass (one sub-chunk's
    # buffers, reused by every later sub-chunk), not a per-row one -- taken off before the ratio, added back by :func:`need_bytes`
    # (at this pass's width the price is the measured ``after`` exactly; wider passes no longer multiply it). 0 for NVFP4.
    fixed = fmt_fixed_bytes(denom) if denom > 64 else 0
    if fixed >= after:
        # review s40 M3: the pass cannot have held a fixed term larger than its whole growth (the geometry term of a wide denom, 2024 MiB at 16k, against a ~266 MiB
        # batch): clamping the residual to 0 put a (denom, 0) point into the ratio and the measured line -- the fixed term is not taken off then
        fixed = 0
    r = max(0, after - fixed) / 2**20 / float(denom)
    _RATIO.append(r)
    del _RATIO[:-RATIO_KEEP]
    _PTS.append((int(denom), max(0, after - fixed) / 2**20))
    del _PTS[:-RATIO_KEEP]
    _note_sat(*_PTS[-1])
    return r


@contextlib.contextmanager
def child_scope() -> Iterator[bool]:
    """A wavefront child thread's scope: on the pass's stream its allocations already route to the shared pass pool (nothing to
    enter); on another stream, or without the shared pool, its own pool of the pass in flight."""
    if not _PASS["active"] or _capturing():
        yield False
        return
    routed = int(_PASS.get("stream", 0) or 0)
    if routed:
        try:
            import torch

            same = _stream_handle(torch) == routed
        except Exception:  # noqa: BLE001
            same = False
        if same:
            STATS["children"] += 1
            STATS["children_shared"] = int(STATS.get("children_shared", 0)) + 1
            yield True
            return
    with _routed("child", "child:" + threading.current_thread().name) as pool:
        if pool is not None:
            with _LOCK:
                if _PASS["active"]:
                    _PASS["pools"].append(pool)
            STATS["children"] += 1
        yield pool is not None


def pinned_general_bytes(torch_mod: Any = None) -> int:
    """The general pool's free bytes that a pool allocation cannot take: free blocks inside segments that still hold a live
    block (``inactive_split_bytes``); every wholly free segment goes back to the driver at an empty_cache (torch 2.11 releases
    it on a failed cudaMalloc only with no pool routing active -- :func:`request_empty`). 0 with the pool off or unreadable stats.

    formhp-pfpool-fix-1030: torch counts ``inactive_split_bytes`` over ALL pools; the graph/tag pools' split-free bytes (last
    PDFLIP-GRAPH-POOL record, ``graph_pool_ledger.last_graph_split_free_bytes``) and the kept prefill pools' (live) are not the
    general pool's -- CHUNK-FIT already keeps them out of ``avail`` (graph-private / kept free), and booking them again here took
    the whole general cache (release boot "pool-booked 692 MiB" before any pool pass 392 of 392 MiB)."""
    if not on():
        return 0
    return int(general_split_free_bytes(torch_mod) or 0)


def general_split_free_bytes(torch_mod: Any = None) -> Optional[int]:
    """nemochonk-1223: the general pool's free bytes beside live blocks, which no ``empty_cache`` returns -- whether the pass pool is on or not; None = torch's counters cannot be read (0 there would say
    "nothing is pinned": a seat then counts no cache at all, formhp_seats)."""
    try:
        import torch

        from flliper.srt import formhp_side_mem as _sm

        t = torch_mod if torch_mod is not None else torch
        raw = _sm.raw_counters(t)   # qwen-1224: the one figure without the whole table flattened
        allp = max(0, int(raw["inactive_split_bytes"]["all"]["current"] if raw is not None else t.cuda.memory_stats()["inactive_split_bytes.all.current"]))
    except Exception:  # noqa: BLE001 -- unreadable: said, not guessed
        return None
    graph = 0
    try:
        from flliper.srt.planner import graph_pool_ledger as gpl

        graph = int(gpl.last_graph_split_free_bytes())
    except Exception:  # noqa: BLE001 -- no record: the whole figure (over-booking side)
        graph = 0
    return max(0, allp - graph - kept_split_free_bytes())


def kept_split_free_bytes() -> int:
    """Free bytes of the kept pools inside segments that hold a live block (their share of torch's inactive_split_bytes). None of an expandable segment: torch leaves those out of that figure
    (CUDACachingAllocator.cpp ``free_block``), and what is taken off it here has to be in it -- 4 333 MiB of such a pool taken off 458 left 0, so 443 MiB beside live blocks stood in CHUNK-FIT's
    ``avail`` as room for a pass (start 44 of the DeepSeek-V4.1, 27.12.; every wide pass inside a kept pool)."""
    with _LOCK:
        pools = list(_KEPT.values())
    tot = 0
    for p in pools:
        try:
            for seg in _pool_snapshot(p):
                blocks = list(seg.get("blocks", ()))
                if not seg.get("is_expandable") and any(b.get("state") != "inactive" for b in blocks):
                    tot += sum(int(b.get("size", 0) or 0) for b in blocks if b.get("state") == "inactive")
        except Exception:  # noqa: BLE001 -- unreadable: nothing taken out (over-booking side)
            pass
    return int(tot)


def handback_text() -> str:
    """For the FORMHP-ROOM-HANDBACK line: the last pass's pool (returned whole after the pass)."""
    if not STATS["passes"]:
        return ""
    return (f" pfpool_mib={float(STATS['last_pool_mib']):.0f} pfpool_rows={int(STATS['last_rows'])}"
            f" pfpool_passes={int(STATS['passes'])}")


#: an owed rest above this after a pool pass is named (FORMHP-PFPOOL OWED): the pool should bring it to ~0
OWED_WARN_MIB = 256


def check_owed(owed_bytes: int, interrupted: bool) -> Optional[str]:
    """formhp-pfpool-1029: after a closed hand-back of a pool pass, the owed rest must be ~0; a rest above OWED_WARN_MIB is named
    with the general cache the give-back could not return (counted in STATS["owed_named"]). Returns the line's text or None."""
    if interrupted or not STATS["passes"]:
        return None
    mib = int(owed_bytes) / 2**20
    STATS["owed_checks"] = int(STATS.get("owed_checks", 0)) + 1
    if mib <= OWED_WARN_MIB:
        STATS["owed_ok"] = int(STATS.get("owed_ok", 0)) + 1
        return None
    STATS["owed_named"] = int(STATS.get("owed_named", 0)) + 1
    pinned = pinned_general_bytes() / 2**20
    txt = (f"{MARK} OWED rest {mib:.0f} MiB after a pool pass (pool {float(STATS['last_pool_mib']):.0f} MiB, rows "
           f"{int(STATS['last_rows'])}); general pool split-free {pinned:.0f} MiB -- checks={STATS['owed_checks']} "
           f"ok={STATS.get('owed_ok', 0)} named={STATS['owed_named']} (target: the lent room back whole)")
    logger.warning(txt)
    return txt


def kept_bytes() -> int:
    """Reserved bytes of the kept pools (their segments)."""
    with _LOCK:
        pools = list(_KEPT.values())
    return int(sum(_pool_bytes(p) for p in pools))


def kept_free_bytes() -> int:
    """formhp-pfpool2-1029: free bytes inside the kept pools -- the next pass of the lend reuses them (no driver byte needed)."""
    with _LOCK:
        pools = list(_KEPT.values())
    tot = 0
    for p in pools:
        try:
            for seg in _pool_snapshot(p):
                for b in seg.get("blocks", ()):
                    if b.get("state") == "inactive":
                        tot += int(b.get("size", 0) or 0)
        except Exception:  # noqa: BLE001 -- unreadable: no credit
            pass
    return int(tot)


def haus_usable_free_bytes() -> Tuple[int, str]:
    """formhp-vramhaus-1108: the kept pass pools' free bytes a next pass can MEASURABLY take, for the VRAM household (it replaces package R's packed
    credit there): inactive blocks of LARGE-pool segments only (review-coldfree-1108 F3: the small pool serves <= 1 MiB requests, never pass tensors),
    expandable segments' blocks only while expandable segments are usable (F1). -> (bytes, note of what was left out)."""
    with _LOCK:
        pools = list(_KEPT.values())
    exp_ok = _expandable_usable()   # formhp-coldfree-fix-1108's rule (one place): False while torch skips expandable blocks
    exp_why = "expandable segments not usable now (suspended around a saver region / off after the switch-on)"
    tot = small = exp_skip = 0
    for p in pools:
        try:
            for seg in _pool_snapshot(p):
                is_small = str(seg.get("segment_type", "large")) == "small" or seg.get("is_large", True) is False
                is_exp = bool(seg.get("is_expandable", False))
                free = sum(int(b.get("size", 0) or 0) for b in seg.get("blocks", ()) if b.get("state") == "inactive")
                if is_small:
                    small += free
                elif is_exp and not exp_ok:
                    exp_skip += free
                else:
                    tot += free
        except Exception:  # noqa: BLE001 -- unreadable: no credit
            pass
    notes = []
    if small:
        notes.append(f"small pool {small >> 20} MiB not counted")
    if exp_skip:
        notes.append(f"expandable {exp_skip >> 20} MiB not counted: {exp_why}")
    return int(tot), "; ".join(notes)


def _shared_free_bytes() -> int:
    """Free bytes inside the kept SHARED pass pool (``_KEPT["pass"]``)."""
    with _LOCK:
        pool = _KEPT.get("pass")
    if pool is None:
        return 0
    tot = 0
    try:
        for seg in _pool_snapshot(pool):
            for b in seg.get("blocks", ()):
                if b.get("state") == "inactive":
                    tot += int(b.get("size", 0) or 0)
    except Exception:  # noqa: BLE001 -- unreadable: no credit
        return 0
    return int(tot)


#: formhp-pfpool-fix-1030: the credit's snapshot walk, cached per pass / release (between passes nothing allocates into the
#: pool -- only the pass's stream routes there -- so the free bytes can only GROW by late frees: a stale value under-credits)
_CREDIT_CACHE: Dict[str, Any] = {"key": None, "free": 0, "whole": 0, "split": (), "packed": 0}


def credit_usable_on() -> bool:
    """formhp-paketr-1103 ``FLLIPER_FORMHP_PFPOOL_CREDIT_USABLE`` (default ON; 0 = every free byte of the kept shared pool is credited)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_CREDIT_USABLE")


def _shared_parts() -> Optional[Tuple[int, int, Tuple[int, ...], int]]:
    """formhp-paketr-1103 (review G8: one snapshot walk per credit key, not three): (free bytes, bytes of wholly free segments, sizes of the free blocks
    of segments that still hold a live block, the bytes the pool's own allocation set gets from its free blocks -- :func:`packed_usable_bytes`) of the
    kept shared pool; None when there is no pool or its snapshot is unreadable."""
    with _LOCK:
        pool = _KEPT.get("pass")
    if pool is None:
        return None
    free = whole = exp_free = unusable = 0
    split: List[int] = []
    wholes: List[int] = []
    segs: List[int] = []
    pack_exp = pack_expandable_on()
    exp_usable = _expandable_usable() if pack_exp else True
    try:
        for seg in _pool_snapshot(pool):
            total = int(seg.get("total_size", 0) or 0)
            blocks = list(seg.get("blocks", ()))
            fr = [int(b.get("size", 0) or 0) for b in blocks if b.get("state") == "inactive"]
            free += sum(fr)
            if pack_exp and seg.get("is_expandable"):
                # formhp-coldfree-1108: an EXPANDABLE segment is not one allocation of the lend's widest pass (the premise below) -- every allocation of
                # the pool's stream lands in it, so its size is the pass's whole set and no free block of it can ever "hold" it (230v7u: pool
                # 4374 MiB in 2 segments, 4210 MiB free, packing 14 MiB). Its free blocks are the coalesced remains of the lend's own freed allocations
                # (blocks only merge on a free; torch's snapshot reports only MAPPED ranges, one segment per contiguous mapped range); an allocation that
                # finds no block extends the segment at its end. That growth is mostly the pass's own extra need (priced in its CHUNK-FIT need), not
                # an unusable fragment: 230v7t2 (1108_170354) PASS 229 grew 944 MiB at an active peak 2202 MiB in a 1434-MiB pool (>= 900 MiB needed).
                # NOTE: credit_evidence "crept" does NOT cover this decision (it exists only after a pass of this width ran in the pool).
                # formhp-coldfree-fix-1108 (review): (a) torch's get_free_block SKIPS every expandable block while expandable_segments is off
                # (c10 CUDACachingAllocator v2.11 "only finding non-expandable blocks") -- during a formhp_expandable suspension or after it stayed
                # off, these free bytes serve nothing: credited 0; (b) a SMALL-pool segment (is_large False) serves only <= 1 MiB requests: not
                # credited as packed; (c) a wholly free expandable segment still counts in ``whole`` (the WIDEN / drop credit reads it; 230v7t3
                # 1108_180156 1860 MiB wholly free).
                if blocks and len(fr) == len(blocks):
                    whole += total
                if exp_usable and seg.get("is_large", True):
                    exp_free += sum(fr)
                elif not exp_usable and fr:
                    unusable += sum(fr)
                continue
            segs.append(total)
            if blocks and len(fr) == len(blocks):
                whole += total
                wholes.append(total)
            else:
                split.extend(fr)
    except Exception:  # noqa: BLE001 -- unreadable: the caller falls back to the separate readers
        return None
    _SHARED_EXP["free"] = int(exp_free)
    if unusable > 0:
        _SHARED_EXP["unusable"] = int(_SHARED_EXP.get("unusable", 0)) + 1
        _say_once("coldfree-unusable", "%s CREDIT-USABLE expandable free %d MiB credited 0: expandable_segments is off (formhp_expandable suspended / left off) and "
                  "torch's get_free_block skips expandable blocks then (formhp-coldfree-fix-1108; count on every CREDIT-USABLE line)", MARK, int(unusable) >> 20)
    return int(free), int(whole), tuple(sorted(split, reverse=True)), int(packed_usable_bytes(segs, wholes + split)) + int(exp_free)


#: formhp-coldfree-1108: the free bytes of the kept shared pool's EXPANDABLE segments at the latest snapshot walk (counted packed whole; the CREDIT-USABLE line);
#: formhp-coldfree-fix-1108: ``decided`` = credit decisions that came out ``packed`` only because of these bytes (the danger count: the first pass of that width
#: in the pool runs on them with no measurement yet), ``unusable`` = walks that found expandable segments while expandable_segments was off (credited 0)
_SHARED_EXP: Dict[str, int] = {"free": 0, "decided": 0, "unusable": 0}


def _expandable_usable() -> bool:
    """formhp-coldfree-fix-1108: whether torch can serve an allocation from an EXPANDABLE block right now. ``get_free_block`` skips every expandable block while
    ``expandable_segments`` is False; formhp_expandable switches it off around a saver region (``suspended`` > 0) and leaves it off when re-enabling failed (or
    a probe failed after the switch-on). True when formhp_expandable never tried (an env-configured allocator) or is unreadable."""
    try:
        from flliper.srt import formhp_expandable as _fx

        st = _fx.STATE
        if int(st.get("suspended", 0) or 0) > 0:
            return False
        if st.get("tried") and not st.get("active"):
            reason = str(st.get("off_reason", "") or "")
            return reason.startswith(_fx.ENV) or reason == "no cuda"  # never switched on by formhp: not ITS off
    except Exception:  # noqa: BLE001 -- unreadable: torch's own setting stands
        return True
    return True


def pack_expandable_on() -> bool:
    """formhp-coldfree-1108 ``FLLIPER_FORMHP_PFPOOL_PACK_EXPANDABLE`` (default ON; Notaus 0 = an expandable segment is packed like a fixed one, i.e. as ONE
    allocation of its whole size -- the 230v7u under-credit: 14 of 4210 MiB, the room lent 4.4 GiB more, those experts on the CPU)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_PACK_EXPANDABLE", True)


def packed_usable_bytes(demand: List[int], bins: List[int]) -> int:
    """formhp-paketr-1103: a MODEL (review G3: offline best fit, not torch's online order with frees in between -- no bound) of what an allocation
    set ``demand`` gets from the free blocks ``bins`` -- best fit, largest allocation first, each
    allocation in ONE block (torch's caching allocator never spreads a tensor over two blocks; a block serves an allocation only when it is at least
    that large, and the rest of it stays free for the next). The demand is the kept pool's own segment sizes: the pool was cut by the lend's widest pass
    and from torch's kMinLargeAlloc (10 MiB) on an allocation gets its OWN segment, so the segments ARE that pass's allocations. A fragment smaller
    than every allocation it is offered counts nothing. Monotone: a narrower pass (every allocation scaled by rows / rows_max <= 1) fits at least the
    same placement, so ``scale x packed`` is a floor of its usable bytes (:func:`usable_free_parts`)."""
    import bisect

    free = sorted(int(b) for b in bins if int(b) > 0)
    got = 0
    for d in sorted((int(x) for x in demand if int(x) > 0), reverse=True):
        i = bisect.bisect_left(free, d)
        if i >= len(free):
            continue
        rest = free.pop(i) - d
        got += d
        if rest > 0:
            bisect.insort(free, rest)
    return int(got)


def usable_free_parts(rows: int) -> Dict[str, int]:
    """formhp-paketr-1103 (package R, "zersplitterter Cache zaehlt nicht"; boot ..._1103_124411: pool-kept-free 1715 MiB credited whole, the
    pass died with "3.77 GiB reserved but unallocated" of which ~1183 MiB were free bytes of its own pool no allocation of it could take): what the
    kept shared pool can really give a pass of ``rows`` rows -- the bytes the pool's own allocation set (its segments, cut by the lend's widest pass)
    gets from its free blocks (:func:`packed_usable_bytes`), scaled by rows / rows_max for a narrower pass (a floor: the same placement fits), never
    above the free bytes. Read from the credit cache (the snapshot walk runs once per pass / release, the packing with it). Keys: free, whole, split,
    packed, usable."""
    free = int(_CREDIT_CACHE.get("free", 0) or 0)
    whole = int(_CREDIT_CACHE.get("whole", 0) or 0)
    split = tuple(_CREDIT_CACHE.get("split", ()) or ())
    packed = int(_CREDIT_CACHE.get("packed", 0) or 0)
    rmax = int(_LEND["rows_max"])
    scale = 1.0 if rmax <= 0 or int(rows) >= rmax else max(0.0, float(rows)) / float(rmax)
    usable = min(free, packed)  # review v2: the packing unscaled (the same trust in the model as ``packed``); ``scale`` named on the line only
    return {"free": free, "whole": whole, "split": int(sum(split)), "packed": packed, "usable": int(usable), "scale_pct": int(round(scale * 100))}


CREDIT_SAID: Dict[str, Any] = {"key": None, "n": 0}

#: formhp-paketr-1103 (review SOLL 3): the passes that ran INSIDE the kept pool of the current lend, as (rows, creep bytes) -- the measured evidence
#: whether the kept pool's free bytes served a pass of a width: creep 0 = they did. Reset with the lend (a fresh pool, a WIDEN, a drop, a release).
_EVID: Dict[str, Any] = {"lend": None, "passes": []}
#: credit decisions by mode (the CREDIT-USABLE line and the tests read them)
CREDIT_MODES: Dict[str, int] = {"clean": 0, "crept": 0, "settled": 0, "packed": 0, "fragments": 0}
#: the packing may miss a full credit by this much and still count as covering the need (block rounding)
PACKED_TOL = 16 * 2**20


def _lend_key() -> tuple:
    return (int(STATS.get("released", 0)), int(STATS.get("made", 0)), int(STATS.get("widened", 0)), int(STATS.get("drops", 0)))


def note_kept_pass(rows: int, creep: int, used: int = 0, pass_id: int = 0) -> None:
    """formhp-paketr-1103: a pass of ``rows`` rows ran inside the kept pool and grew it by ``creep`` bytes (``creep_bytes``); ``used`` = what it took
    from the pool, measured as far as it can be (:func:`note_kept_used` lowers it to the pass's allocated peak once CHUNK-FIT read it)."""
    k = _lend_key()
    if _EVID["lend"] != k:
        _EVID["lend"], _EVID["passes"] = k, []
    _EVID["passes"].append([int(rows), max(0, int(creep)), max(0, int(used)), int(pass_id)])
    del _EVID["passes"][:-16]


def note_kept_used(pass_id: int, alloc_peak: int) -> None:
    """formhp-paketr-1103 (review v2): the allocated peak of pool pass ``pass_id`` over its start (bytes; pool + outside tensors together, so never
    below what it took from the pool) caps that pass's recorded pool use."""
    for e in _EVID["passes"]:
        if int(e[3]) == int(pass_id) and int(pass_id) > 0 and int(alloc_peak) > 0:
            e[2] = min(int(e[2]), int(alloc_peak)) if int(e[2]) > 0 else int(alloc_peak)


def credit_evidence(rows: int) -> Tuple[Optional[str], int]:
    """formhp-paketr-1103: ("clean", 0) when the latest pass of this lend at least ``rows`` wide ran inside the kept pool without growing it,
    ("crept", bytes) when it grew it, (None, 0) without such a pass."""
    if _EVID["lend"] != _lend_key():
        return None, 0
    for e in reversed(_EVID["passes"]):
        if int(e[0]) >= int(rows):
            return ("crept", int(e[1])) if int(e[1]) > 0 else ("clean", 0)
    return None, 0


def _creep_settled(rows: int) -> bool:
    """nemochonk-422b-1224: the creep of the latest pass at least ``rows`` wide lies in the pool the free bytes were read from, and it was the first creep of this lend at such a
    width. Device nacht33: pass 4 (3669 rows, the first one behind a prefix) grew the kept pool by 758 MiB; the 3 687 free bytes read behind it were credited less these
    758 again, the chunk fell to 3118 rows, and no pass was that wide any more that could have shown it clean: the prompt stayed narrow to its end (nacht32: 2752). What such a pass
    really takes: nacht30, the same rows and the same creep, then 2, 0, 0 MiB in the passes behind it. A pool that creeps a second time has not settled: its creep comes off."""
    if _EVID["lend"] != _lend_key():
        return False
    at_least = [e for e in _EVID["passes"] if int(e[0]) >= int(rows)]
    if not at_least or int(at_least[-1][3]) <= 0:                                          # no pass id: nobody can say whether the free bytes were read behind it
        return False
    key = _CREDIT_CACHE.get("key")
    behind = bool(key) and int(key[0]) >= int(at_least[-1][3])
    return behind and not any(int(e[1]) > PACKED_TOL for e in at_least[:-1])


def clean_use_below(rows: int) -> int:
    """formhp-paketr-1103 (review v2 minimal fix): the measured pool use of the latest pass of this lend NARROWER than ``rows`` that ran inside the
    kept pool with creep 0 -- the free blocks provably served that much (0 = no such pass)."""
    if _EVID["lend"] != _lend_key():
        return 0
    for e in reversed(_EVID["passes"]):
        if int(e[0]) < int(rows) and int(e[1]) == 0:
            return int(e[2])
    return 0


def usable_credit(rows: int, free: int, pool_need: int) -> Tuple[int, str]:
    """formhp-paketr-1103 (package R, review SOLL 3): the kept pool's credit for a pass of ``rows`` rows inside the lend's widest -- never above HEAD's
    (every free byte), lower only where a measurement or the packing proves the free bytes cannot serve the pass:

    * ``clean``: the latest pass of this lend at least this wide ran inside the pool with creep 0 -> every free byte (HEAD's credit, measured honest);
    * ``crept``: it grew the pool by c -> every free byte less c (the measured over-credit);
    * ``settled``: it grew the pool by c, for the first time in this lend, and ``free`` was read behind it -> every free byte: the c lies in the pool now (:func:`_creep_settled`);
    * ``packed``: no such pass, and the pool's own allocation set placed into its free blocks covers min(free, the pass's pool need) -> every free byte;
    * ``fragments``: no such pass and the packing falls short (boot ..._1103_124411 12:47, a hypothesis: pass 2 of a lend, the first inside the pool,
      1715 MiB credited beside 1499 MiB of live blocks) -> max(min(free, packing), min(free, the measured pool use of the latest clean narrower pass
      of this lend)) (review v2: the same trust in the model as ``packed``, and every measured clean pass lifts the floor step by step -- a lend is never
      held narrow for good)."""
    ev, c = credit_evidence(int(rows))
    if ev == "clean":
        return int(free), "clean"
    if ev == "crept" and not _creep_settled(int(rows)):
        return max(0, int(free) - int(c)), "crept"
    if ev == "crept":
        return int(free), "settled"
    packed = int(_CREDIT_CACHE.get("packed", 0) or 0)
    want = min(int(free), int(pool_need)) if int(pool_need) > 0 else int(free)
    if packed >= want - PACKED_TOL:
        if packed - int(_SHARED_EXP.get("free", 0) or 0) < want - PACKED_TOL:
            _SHARED_EXP["decided"] = int(_SHARED_EXP.get("decided", 0)) + 1  # formhp-coldfree-fix-1108: packed only by the expandable free bytes
        return int(free), "packed"
    return max(min(int(free), packed), min(int(free), clean_use_below(int(rows)))), "fragments"


def kept_credit_old(rows: int) -> int:
    """formhp-paketr-1103: HEAD's credit (every free byte of the kept shared pool, capped) -- the FEATURE-EFFECT's reference for ``rows_lost``."""
    if not on() or int(rows) <= 0 or not _eligible_rows(rows) or _DROP["assume"] or int(rows) > int(_LEND["rows_max"]):
        return kept_credit(rows)
    _fill_credit_cache()  # no mode count, no line: an instrument's reference
    free = int(_CREDIT_CACHE["free"])
    return min(free, int(price_parts(rows)["pool"])) if credit_cap_on() else free


#: what a growing segment is mapped and given back in (torch's kLargeBuffer; the small pool's kSmallBuffer)
EXP_PAGE, EXP_PAGE_SMALL = 20 << 20, 2 << 20


def segment_returns(seg: Dict[str, Any]) -> int:
    """Bytes the driver gets back of a segment whose pool is let go in front of an ``empty_cache``: a fixed segment is all or nothing; of a growing one every whole piece no live block lies in (``unmap_block``)."""
    blocks = list(seg.get("blocks", ()))
    if not blocks or all(b.get("state") == "inactive" for b in blocks):
        return int(seg.get("total_size", 0) or 0) if blocks else 0
    if not seg.get("is_expandable"):
        return 0
    page, tot, at = EXP_PAGE if seg.get("is_large", True) else EXP_PAGE_SMALL, 0, 0
    for b in blocks:                                             # (torch lists them in the order they lie in, without a gap)
        end = at + int(b.get("size", 0) or 0)
        if b.get("state") == "inactive":
            tot += max(0, end // page - -(-at // page)) * page
        at = end
    return tot


def _shared_whole_free_bytes() -> int:
    """What dropping the kept shared pool + empty_cache returns (:func:`segment_returns`). ds41-1227: a pool in one growing segment counted for nothing as long as a single block lived in it, so no pass was ever
    offered the pool's bytes, however little it could do beside it."""
    with _LOCK:
        pool = _KEPT.get("pass")
    if pool is None:
        return 0
    try:
        return int(sum(segment_returns(seg) for seg in _pool_snapshot(pool)))
    except Exception:  # noqa: BLE001 -- unreadable: no credit
        return 0


def kept_whole_free_bytes() -> int:
    """formhp-outtrace-1101: bytes of the WHOLLY free segments of every kept pool -- what :func:`release` + the give-back's empty_cache
    hand the driver (times the measured WIDEN return share)."""
    with _LOCK:
        pools = list(_KEPT.values())
    tot = 0
    for p in pools:
        try:
            for seg in _pool_snapshot(p):
                blocks = list(seg.get("blocks", ()))
                if blocks and all(b.get("state") == "inactive" for b in blocks):
                    tot += int(seg.get("total_size", 0) or 0)
        except Exception:  # noqa: BLE001 -- unreadable: nothing credited
            pass
    return int(tot * widen_return_frac())


def _fill_credit_cache() -> tuple:
    """The credit's snapshot walk, once per pass / release / lend change (formhp-paketr-1103 G8: one walk for free, whole, split and packing)."""
    key = (int(STATS["passes"]), int(STATS.get("released", 0)), int(STATS.get("made", 0)), int(STATS.get("widened", 0)))
    if _CREDIT_CACHE["key"] != key:
        _CREDIT_CACHE["key"] = key
        _SHARED_EXP["free"] = 0  # formhp-coldfree-fix-1108: no stale value from an older walk when this one falls back
        got = _shared_parts() if credit_usable_on() else None
        if got is not None:
            _CREDIT_CACHE["free"], _CREDIT_CACHE["whole"], _CREDIT_CACHE["split"], _CREDIT_CACHE["packed"] = got
        else:
            _CREDIT_CACHE["free"], _CREDIT_CACHE["whole"] = _shared_free_bytes(), _shared_whole_free_bytes()
            _CREDIT_CACHE["split"], _CREDIT_CACHE["packed"] = (), 0
    return key


def kept_credit(rows: int) -> int:
    """formhp-pfpool-fix-1030 DOUBLE COUNT: what a pass of ``rows`` rows gets from the kept shared pool instead of the card.

    * no wider than the widest pass of the lend: the pool's free bytes (its segments were cut for that pass and serve it again);
    * wider: torch's caching allocator never merges blocks across segments, so the old segments cannot hold the wider tensors --
      :func:`pass_scope` drops the pool and empties the cache before such a pass (WIDEN), and the credit is the pool's WHOLLY free
      segments (the ones that go back to the card; a segment with a live block stays).
    0 with the pool off or no shared pool (per-thread pools serve only their own thread: the release boot's 3968-row pass grew
    them by 3 GiB with 5.8 GiB free in them). CHUNK-FIT subtracts it from the pass's price; ``avail`` holds none of these bytes."""
    if not on() or int(rows) <= 0 or not _eligible_rows(rows) or _DROP["assume"]:
        return 0
    key = _fill_credit_cache()
    if int(rows) <= int(_LEND["rows_max"]):
        # formhp-oom229d-1101 CREDIT CAP: the kept pool's free bytes serve only the pass's POOL allocations -- never its outside
        # term (side streams / other threads land in the general pool: NVFP4 1101_031038 PASS id=8 / 39 / 46, inside a kept pool,
        # outside 1910 / 1938 / 1960 MiB). Without the cap a pool sized wider than this pass paid the outside with bytes it cannot give.
        free = int(_CREDIT_CACHE["free"])
        if credit_usable_on():
            # formhp-paketr-1103: HEAD's credit unless a measurement (creep of this lend) or the packing proves the free bytes cannot serve the pass
            pool_need = int(price_parts(rows)["pool"])
            free, mode = usable_credit(int(rows), free, pool_need)
            CREDIT_MODES[mode] = int(CREDIT_MODES.get(mode, 0)) + 1
            _credit_line(int(rows), dict(usable_free_parts(int(rows)), mode=mode, credit=int(free)), key)
        elif CREDIT_SAID["key"] != key and free > 0:
            CREDIT_SAID["key"] = key
            logger.info("%s CREDIT-USABLE BLOCKED rows=%d reason=switch off (FLLIPER_FORMHP_PFPOOL_CREDIT_USABLE=0): every free byte %d MiB of the kept "
                        "pool is credited, fragments included (formhp-paketr-1103)", MARK, int(rows), free >> 20)
        if credit_cap_on():
            free = min(free, int(price_parts(rows)["pool"]))
        return free
    # WIDEN drops the pool only with the switch on; formhp-widen-1031: only the share a WIDEN measurably gave back is credited
    # formhp-stagewiden-1103: + the persistent KV staging buffer(s) _widen frees before the drop (``releasable_holder_bytes``): their segments carry a live block at the
    # decision, so ``whole`` misses them, and the new pass's buffer is booked in full -- the same bytes were booked twice. Scaled by the same measured return share.
    return int((int(_CREDIT_CACHE.get("whole", 0)) + _releasable_stage_bytes()) * widen_return_frac()) if shared_on() else 0


def stream_drop_on() -> bool:
    """formhp-streamdrop-1102 ``FLLIPER_FORMHP_PFPOOL_STREAM_DROP`` (default ON; Notaus 0 = a pass on another stream keeps the kept pool beside its own cut)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_STREAM_DROP", True)


#: formhp-pfpool-drop-1102 SHRINK-DROP: ``want`` = CHUNK-FIT decided the next pool pass drops the kept shared pool before it (like a
#: WIDEN, at a width the pool was sized for); ``assume`` = CHUNK-FIT prices a width as if the pool were dropped (fresh pool, no credit)
_DROP: Dict[str, bool] = {"want": False, "assume": False}


def _pool_time(rows: int = 0, held: int = 0) -> None:
    """FORMHP-POOL-TIME: a pass of ``rows`` rows begins with ``held`` bytes of the driver in torch's hands; without ``rows`` it is over. An instrument: never raises."""
    try:
        from flliper.srt import formhp_pool_time as _pt

        if rows > 0:
            _pt.begin(rows, held)
        else:
            import torch

            _pt.end(int(torch.cuda.memory_reserved()))
    except Exception:  # noqa: BLE001 -- the pass goes on without it
        pass


def drop_option_on() -> bool:
    """formhp-pfpool-drop-1102 ``FLLIPER_FORMHP_PFPOOL_DROP_OPTION`` (default ON; Notaus 0 = a narrower pass only ever runs inside the kept pool)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_DROP_OPTION", True)


@contextlib.contextmanager
def assume_drop() -> Iterator[None]:
    """formhp-pfpool-drop-1102: inside, every price is the one of a pass that starts a FRESH pool after the kept shared pool was dropped
    (:func:`fresh_pool_pass` True: fresh-width floor, fresh-pool peak per row, the all-pass outside; :func:`kept_credit` 0 -- the dropped
    pool's wholly free bytes are counted in CHUNK-FIT's budget instead, :func:`drop_credit_bytes`)."""
    prev = _DROP["assume"]
    _DROP["assume"] = True
    try:
        yield
    finally:
        _DROP["assume"] = prev


def drop_credit_bytes() -> int:
    """formhp-pfpool-drop-1102: the card bytes dropping the kept shared pool returns at the empty before the next pass -- its WHOLLY free
    segments times the share a WIDEN measurably gave back (the WIDEN credit, :func:`kept_credit` for a wider pass). 0 without a kept
    shared pool, with the pool / the shared pool / the option off."""
    if not on() or not shared_on() or not drop_option_on():
        return 0
    with _LOCK:
        kept = "pass" in _KEPT
    if not kept:
        return 0
    return int((_shared_whole_free_bytes() + _releasable_stage_bytes()) * widen_return_frac())  # formhp-stagewiden-1103: + the buffer the drop frees


def request_drop(want: bool) -> None:
    """CHUNK-FIT: the next pool pass drops the kept shared pool before it (its width was priced with :func:`assume_drop`)."""
    _DROP["want"] = bool(want) and drop_option_on()


#: formhp-pfpool-drop-1102 BREAK-EVEN (review 47): (rows, pass wall ms, fresh) of the recent pool passes -- fresh = its pool was empty
#: before it (a lend's first pass, a WIDEN, a SHRINK-DROP): it cut every pool segment by cudaMalloc
_PASS_MS: List[tuple] = []
#: comparable width for the regrow measure: an in-pool pass within this factor of a fresh pass's rows
REGROW_COMPARE = 1.25


def note_pass_ms(rows: int, ms: float, fresh: bool) -> None:
    if int(rows) > 0 and float(ms) > 0.0:
        _PASS_MS.append((int(rows), float(ms), bool(fresh)))
        del _PASS_MS[:-2 * RATIO_KEEP]


def regrow_ms() -> Optional[float]:
    """The measured price of cutting a pass pool afresh: per fresh pass, its wall less the median wall of the in-pool passes of a comparable width
    (within REGROW_COMPARE); the median over the fresh passes that have such a comparison, never below 0. None until one is measured."""
    extras = []
    for r, ms, fresh in _PASS_MS:
        if not fresh:
            continue
        cmp_ = sorted(m for r2, m, f2 in _PASS_MS if not f2 and r / REGROW_COMPARE <= r2 <= r * REGROW_COMPARE)
        if cmp_:
            extras.append(ms - cmp_[len(cmp_) // 2])
    if not extras:
        return None
    extras.sort()
    return max(0.0, extras[len(extras) // 2])


def empty_ms_each() -> Optional[float]:
    """The measured price of one ``empty_cache`` before a pool pass (a device-wide sync, formhp-outnet-1102); None before the first."""
    n = int(STATS.get("emptied", 0) or 0)
    return float(STATS.get("empty_ms", 0.0)) / n if n > 0 else None


def drop_cost_ms() -> Optional[float]:
    """formhp-pfpool-drop-1102 BREAK-EVEN: what a SHRINK-DROP costs -- the empty before the pass plus cutting the fresh pool (both measured on
    this boot); None while either is unmeasured (CHUNK-FIT then drops only a pool that leaves the pass no width at all)."""
    e, g = empty_ms_each(), regrow_ms()
    return None if e is None or g is None else float(e) + float(g)


def _widen(rows: int, stream: Optional[int] = None) -> bool:
    """formhp-pfpool-fix-1030 WIDEN: before a pass wider than the widest of the lend the kept shared pool is dropped (its
    wholly free segments go back to the card at the empty_cache that follows; :func:`kept_credit` counted exactly those) and
    the pass starts a fresh pool. Returns True when it dropped one.

    formhp-streamdrop-1102 (230y, CUDA OOM on card 0 at the first pass beside 30 side-thread passes): the pool was cut on the PDCONC
    side thread's stream (29 passes of 3968-4032 rows re-used 2834 MiB, pool growth 0); the 2-request pass of 4014 rows (``end=serial``, ``reason=bs=2``)
    ran on the scheduler's stream. torch serves an allocation only from free blocks of its own stream, so the 2834 MiB sat idle beside a second
    ~2866 MiB cut for the pass -- 5.7 GiB for a pass CHUNK-FIT priced at ``need 677 MiB = pool 3365 - credit 2688`` against ``free 2271``. A pass on a
    stream other than the pool's therefore drops the pool exactly like a WIDEN (its wholly free bytes return at the empty before the pass and fund the
    fresh pool: what the credit assumed). ``stream`` = the pass's stream handle (None = unknown: no stream rule; 0 = the default stream)."""
    with _LOCK:
        if "pass" not in _KEPT:
            return False
        st = _POOL_STREAM.get("h")
        # review 02.11. MUST: 0 is the legacy default stream (a pass there is not routed into the pool at all), only None is "unknown"
        mismatch = bool(stream_drop_on() and stream is not None and st is not None and int(stream) != int(st))
        forced = bool(_DROP["want"])  # formhp-pfpool-drop-1102: CHUNK-FIT priced this pass with the kept pool dropped
        _DROP["want"] = False
        if int(rows) <= int(_LEND["rows_max"]) and not mismatch and not forced:
            return False
        pool = _KEPT.pop("pass")
        _POOL_STREAM["h"] = None
        rows_max_was = int(_LEND["rows_max"])
        if forced and int(rows) <= rows_max_was:
            # the lend starts over with the fresh pool: its widest pass is this one (a later wider pass WIDENs again, priced fresh)
            _LEND["rows_max"] = 0
    _release_stage_buffers("the kept pass pool is dropped (WIDEN / SHRINK-DROP / STREAM-DROP)", keep_credited=True)  # formhp-stagepersist-1103: before the pool object goes
    del pool
    STATS["widened"] = int(STATS.get("widened", 0)) + 1
    _EMPTY["want"] = True
    if forced and int(rows) <= rows_max_was and not mismatch:
        STATS["drops"] = int(STATS.get("drops", 0)) + 1
        logger.info("%s SHRINK-DROP the kept pass pool (sized for %d rows) is dropped before a %d-row pass: CHUNK-FIT priced it with the pool's wholly "
                    "free bytes back on the card (the kept pool pays only a pass's pool allocations, the pass's general part did not fit beside it); "
                    "drops=%d (formhp-pfpool-drop-1102; FLLIPER_FORMHP_PFPOOL_DROP_OPTION=0 = never)", MARK, rows_max_was, int(rows),
                    int(STATS["drops"]))
    if mismatch and int(rows) <= int(_LEND["rows_max"]):
        STATS["stream_drops"] = int(STATS.get("stream_drops", 0)) + 1
        logger.info("%s STREAM-DROP the kept pass pool was cut on stream %#x, this pass of %d rows runs on stream %#x (a pool serves only the stream "
                    "that cut it): dropped like a WIDEN, its free bytes return at the empty before the pass; stream_drops=%d "
                    "(FLLIPER_FORMHP_PFPOOL_STREAM_DROP=0 = kept beside the new cut)", MARK, int(st or 0), int(rows), int(stream or 0),
                    int(STATS["stream_drops"]))
    return True


def pass_stays_in_kept_pool(rows: int, holder_stream: int) -> bool:
    """formhp-stagepersist-1103 (W1): True when a pool pass of ``rows`` rows is known to run in the CURRENT kept shared pool and its stream, without a drop -- what a live
    persistent KV staging buffer inside that pool needs to survive into the pass (and so to be credited in CHUNK-FIT's price). All of: the pool passes are on, the shared
    pool exists, no SHRINK-DROP is wanted (``_DROP["want"]``) nor assumed (``_DROP["assume"]``: the drop alternative is being priced), the pass is no wider than the lend's
    widest (a wider one WIDENs = drops), and the pool was cut on the holder's stream (a pass on another stream drops it, :func:`_widen`)."""
    if not on() or not shared_on():
        return False
    with _LOCK:
        kept = "pass" in _KEPT
        st = _POOL_STREAM.get("h")
        want, assume = bool(_DROP["want"]), bool(_DROP["assume"])
        rows_max = int(_LEND["rows_max"])
    if not kept or want or assume or st is None:
        return False
    return int(rows) <= rows_max and int(holder_stream) == int(st)


def _credit_line(rows: int, parts: Dict[str, int], key: Any) -> None:
    """formhp-paketr-1103 FORMHP-PFPOOL CREDIT-USABLE: once per credit-cache key (pass / release) -- what the kept pool holds free and what of it a pass
    can take. An instrument."""
    try:
        if CREDIT_SAID["key"] == key or int(parts["free"]) <= 0:
            return
        CREDIT_SAID["key"] = key
        CREDIT_SAID["n"] = int(CREDIT_SAID["n"]) + 1
        logger.info("%s CREDIT-USABLE ON rows=%d mode=%s credit=%d MiB of free=%d MiB (packing of the pool's own allocation set %d MiB at the lend's widest "
                    "%d rows; clean narrower pass's measured pool use %d; wholly free segments %d, split-segment free %d; expandable free %d (packed whole, "
                    "formhp-coldfree-1108; packed only by it %d, walks with expandable off %d); modes so far %s) (clean = the latest "
                    "pass this wide of the lend ran in the pool with creep 0, crept = it grew the pool: free less that creep, packed = the packing covers "
                    "the pass's need, fragments = it does not: max(packing, the latest clean narrower pass's measured use); formhp-paketr-1103, "
                    "FLLIPER_FORMHP_PFPOOL_CREDIT_USABLE=0 = every free byte)",
                    MARK, int(rows), parts.get("mode", "-"), int(parts.get("credit", 0)) >> 20, parts["free"] >> 20, parts["packed"] >> 20,
                    int(_LEND["rows_max"]), clean_use_below(int(rows)) >> 20, parts["whole"] >> 20, parts["split"] >> 20,
                    int(_SHARED_EXP["free"]) >> 20, int(_SHARED_EXP.get("decided", 0)), int(_SHARED_EXP.get("unusable", 0)), dict(CREDIT_MODES))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def pool_pass_rows(rows: int) -> bool:
    """A pass of ``rows`` rows would run in the pool (switch on and its rows eligible)."""
    return bool(on() and _eligible_rows(rows))


#: formhp-pfpool-fix-1030 EMPTY BEFORE THE POOL PASS (set by CHUNK-FIT for the next pool pass, consumed by it)
_EMPTY: Dict[str, Any] = {"want": False, "why": "", "keep": False}


def request_empty(want: bool, why: str = "", keep: bool = False) -> None:
    """CHUNK-FIT: the next pool pass needs the general pool's free segments back on the card (see :func:`pass_scope`). ``why`` = "ctx" when the
    request is §87's (the kept pool has no free block for the pass's context buffer). ``keep`` (FORMHP-SAME-AGAIN) with ``want`` False: the pass finds in the cache what the pass before it left there --
    what it takes from the driver then is not what such a pass takes, and teaches the price nothing (:func:`note_outside`)."""
    _EMPTY["want"] = bool(want)
    _EMPTY["keep"] = bool(keep) and not bool(want)
    _EMPTY["why"] = str(why) if want else ""
    try:
        from flliper.srt import formhp_oom_retry as _oomr

        _oomr.say_on()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def empty_decision(rows: int, general: int, pool_book: int, short: bool, free_bytes: Optional[int] = None, near_oom_bytes: int = 0) -> Tuple[bool, str]:
    """CHUNK-FIT's EMPTY-BEFORE-THE-POOL-PASS decision (formhp-pfpool-fix-1030 + §87): ``(want, why)``. The 1030 rule: the pass's price reaches into the
    general cache (``short``) and the cache holds more than the pool is booked for. §87-A1: otherwise, when the kept pool holds no free block for the
    pass's context buffer AND the card cannot serve it from the driver (review 87-2: ``free_bytes`` = CHUNK-FIT's driver-free reading; with room above the class block +
    ``near_oom_bytes`` the failed cudaMalloc cannot happen, and an empty_cache -- a device sync and a new cudaMalloc afterwards -- before every pass under load would only cost),
    the general cache goes back anyway (``why`` = "ctx")."""
    if not (on() and pool_pass_rows(rows)):
        return False, ""
    if general - pool_book > 0 and short:
        return True, ""
    if general > 0 and ctx_empty_wanted(rows, free_bytes, near_oom_bytes):
        return True, "ctx"
    return False, ""


def ctx_empty_on() -> bool:
    """§87 ``FLLIPER_FORMHP_OOM_CTX_EMPTY`` (default ON; 0 = no empty_cache for the context buffer's sake)."""
    return _env_on("FLLIPER_FORMHP_OOM_CTX_EMPTY", True)


def kept_max_free_block() -> int:
    """§87: the largest free block of the kept pools (bytes; segment snapshot without traces) -- what a context buffer of the next pass can be served from
    WITHOUT the driver. 0 without kept pools / unreadable."""
    with _LOCK:
        pools = list(_KEPT.values())
    best = 0
    for p in pools:
        try:
            for seg in _pool_snapshot(p):
                for b in seg.get("blocks", ()):
                    if b.get("state") == "inactive":
                        best = max(best, int(b.get("size", 0) or 0))
        except Exception:  # noqa: BLE001 -- unreadable: 0 (the empty is then requested: the safe side)
            pass
    return int(best)


def ctx_empty_wanted(rows: int, free_bytes: Optional[int] = None, near_oom_bytes: int = 0) -> bool:
    """§87-A1 (review of §85, the cause of the 230eh OOM): inside a pool route a failed cudaMalloc does not flush the general cache and an
    ``empty_cache`` is a no-op (torch ``captures_underway``), so the general pool's wholly free segments must go back to the driver BEFORE the route
    starts whenever the kept pool holds no free block for the pass's context buffer (the QSA logits class at ``prefix + rows``). True = ask CHUNK-FIT's
    ``request_empty`` for it (counted ``ctx_empty_wanted``)."""
    if not ctx_empty_on() or not size_class_on():
        return False
    if outside_available():
        return False   # §92: the context buffer no longer comes from the kept pool -- a failed cudaMalloc outside the route flushes the general cache itself
    try:
        need = int(qsa_logits_bytes(int(rows), pass_prefix() + int(rows)))
    except Exception:  # noqa: BLE001
        return False
    if need <= 0:
        return False
    if kept_max_free_block() >= need:
        return False
    if free_bytes is not None and int(free_bytes) >= need + int(near_oom_bytes):
        STATS["ctx_empty_free_enough"] = int(STATS.get("ctx_empty_free_enough", 0)) + 1   # review 87-2: the driver can serve the class block: no empty
        return False
    STATS["ctx_empty_wanted"] = int(STATS.get("ctx_empty_wanted", 0)) + 1
    return True


def _empty_before(torch_mod: Any) -> None:
    """torch 2.11 releases the general cache on a failed cudaMalloc only while no pool routing is active
    (CUDACachingAllocator.cpp malloc: ``captures_underway.empty() && release_cached_blocks``) -- so a pool pass that CHUNK-FIT
    priced into the general cache gets it released HERE, before its routing starts. Counted in STATS["emptied"]."""
    if not _EMPTY["want"]:
        return
    _EMPTY["want"] = _EMPTY["keep"] = False
    _ctx = _EMPTY.get("why") == "ctx"
    try:
        import time as _tm

        _t0 = _tm.perf_counter()
        torch_mod.cuda.empty_cache()
        STATS["empty_ms"] = float(STATS.get("empty_ms", 0.0)) + (_tm.perf_counter() - _t0) * 1e3  # formhp-outnet-1102: the device sync's price
        STATS["emptied"] = int(STATS.get("emptied", 0)) + 1
        if _ctx:
            STATS["emptied_ctx"] = int(STATS.get("emptied_ctx", 0)) + 1
    except Exception as exc:  # noqa: BLE001 -- named once; the pass runs (the soft line, never a refusal)
        _say_once("empty", "%s empty_cache before the pool pass failed (%s: %s)", MARK, type(exc).__name__, exc)


#: formhp-pf2b-blocklow-1124 (150): driver-free (MiB) below which a 5090 block of a layer-bound PF2b episode returns the general pool's wholly
#: free segments before its pool route starts (0 = off).
BLOCK_LOW_ENV = "FLLIPER_FORMHP_PF2B_BLOCK_LOW_MIB"
#: ... and the blocks that follow an empty that returned (almost) nothing without another try (an empty is a device sync: 6.5 ms measured)
BLOCK_LOW_SKIP = 8
BLOCK_LOW_MIN_MIB = 64
#: (150b) the driver is ASKED for its free bytes at most every this many blocks (and at a pass's first block: a gap of BLOCK_LOW_GAP_S since the
#: block before); in between the free bytes are the last reading less what torch reserved since -- a host counter, no driver call
BLOCK_LOW_EVERY = 32
BLOCK_LOW_GAP_S = 0.5
_BLOCK_LOW: Dict[str, Any] = {"skip": 0, "n": 0, "returned": 0, "idle": 0, "said": 0, "free0": -1, "res0": 0, "since": 0, "t": 0.0, "asked": 0}


#: (150c) the default line = the card's HARD line (near-OOM 400 MiB, only the physical limit is hard at runtime)
BLOCK_LOW_DEFAULT_MIB = 400


def block_low_bytes() -> int:
    """formhp-pf2b-blocklow-1124 (150c): the line is the near-OOM line, not 768 MiB.

    Z1C73 (4f3814cac5), the same boot, 72k-token requests in three pieces: the 5090 lives at 500-900 MiB driver-free in every
    episode, so the 768-MiB line fired once an episode ("a PF2b block starts with 505 / 745 MiB driver-free (< 768): the general cache went
    back first, 1020 MiB returned") -- at the start of the pass's second piece, where the empty_cache is a device sync behind the first
    piece's queued work: "empty_cache: emptied=19 empty_ms=2527.9" -> "emptied=28 empty_ms=9011.9" over three episodes (Z1C60 without (150):
    26 empties in 279 ms in the whole boot), the 5090's layer calls 92-114 ms instead of 74 ms, 3956-4609 tok/s instead of 5157. And what it
    returned was the working memory the next piece takes again: the block's measured need outside the pool rose from 282 to 1130 MiB
    ("HOSTROOM ... pool 4370 + outside 1130"), the room's ask from 8724 to 9678 MiB. The soft line stopped the work it was to protect.
    Below 400 MiB the return stays."""
    try:
        return max(0, int(float(os.environ.get(BLOCK_LOW_ENV, str(BLOCK_LOW_DEFAULT_MIB)) or 0))) << 20
    except ValueError:
        return BLOCK_LOW_DEFAULT_MIB << 20


def block_low_stats() -> Dict[str, int]:
    return dict(_BLOCK_LOW)


def _pf2b_block_low(torch_mod: Any) -> None:
    """formhp-pf2b-blocklow-1124 (150): a 5090 block (one layer call) of a READY layer-bound episode starts with the driver below
    ``FLLIPER_FORMHP_PF2B_BLOCK_LOW_MIB`` (768) -> the general pool's wholly free segments go back to the driver BEFORE the block's pool route
    (:func:`_empty_before`, the existing way: inside the route a failed cudaMalloc flushes nothing and ``empty_cache`` is a no-op).

    Z1C60 (a8b3908118), episode 6, a pass of three pieces: "VRAMLEDGER OOM rank=0 card=0 role=host tried 192 MiB with 167 MiB free",
    "OOM-POOLS need=192 MiB: unallocated 2547 MiB = general 1449 (whole 1060, largest block 803) + kept pass pool 62 (largest block 35) ... only
    the general pool had a block large enough: a pass routed into the kept pool cannot use it (other pool), the failed cudaMalloc does not flush
    it | general[0.0]=6086/4636 ... | kept[0.30]=4092/3389+640p free 62" -- the episode's pass pool grows with the context (3612 MiB after the
    first piece, 3952-4272 at the end of a pass of three), the empty at the episode's first block (the READY's drop) was 5 s old, and what the
    pieces before had taken and freed in the general pool (1060 MiB in whole segments) stood cached beside a driver with 167 MiB. The pass
    aborted, the request ended with the abort's answer. The same boot, episodes that ran: "NEAR-OOM ... CUDA free at the peak 295 / 385 / 47 MiB".
    an OOM is the distributor's error -- here the bytes were free and in the wrong pool.

    One ``mem_get_info`` per block (no sync); the empty only below the line, and after one that returned less than 64 MiB not again for 8 blocks."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        if not _hr.in_block():
            return
        low = block_low_bytes()
        if low <= 0 or _EMPTY["want"]:
            return
        if _BLOCK_LOW["skip"] > 0:
            _BLOCK_LOW["skip"] -= 1
            return
        # formhp-pf2b-blocklow-1124 (150b): NOT a driver call per block. Z1C72 (60dcd8a02b), the first boot with (150): the 5090's
        # layer calls took 77-124 ms ("layer by layer: ... calls=90 ms=8310 / 11191") against 64-83 ms in Z1C60 with the same landing time
        # ("5090 land ms" 4135-4344 vs 3714-4187) -- episodes of 3649-4733 tok/s instead of 5052-6002. One ``mem_get_info`` stood in front of
        # every one of those calls (90 a pass; it takes the driver's lock beside the copies of the layer landed ahead). Now: one reading at a
        # pass's first block and every BLOCK_LOW_EVERY blocks; in between the free bytes are estimated from torch's own reserved counter.
        import time as _tm

        now = _tm.monotonic()
        rsv = int(torch_mod.cuda.memory_reserved())
        fresh = (int(_BLOCK_LOW["free0"]) < 0 or int(_BLOCK_LOW["since"]) >= BLOCK_LOW_EVERY
                 or (now - float(_BLOCK_LOW["t"])) > BLOCK_LOW_GAP_S)
        _BLOCK_LOW["t"] = now
        if not fresh:
            _BLOCK_LOW["since"] = int(_BLOCK_LOW["since"]) + 1
            if int(_BLOCK_LOW["free0"]) - max(0, rsv - int(_BLOCK_LOW["res0"])) >= low:
                return
        free = int(torch_mod.cuda.mem_get_info()[0])          # the driver's word: at a pass's first block, every 32nd, or when the estimate is low
        _BLOCK_LOW["asked"] = int(_BLOCK_LOW["asked"]) + 1
        _BLOCK_LOW["free0"], _BLOCK_LOW["res0"], _BLOCK_LOW["since"] = free, rsv, 0
        if free >= low:
            return
        rb = rsv
        _EMPTY["want"], _EMPTY["why"] = True, "pf2b-block"
        _empty_before(torch_mod)
        back = max(0, rb - int(torch_mod.cuda.memory_reserved()))
        _BLOCK_LOW["free0"] = -1                              # the next block reads the driver afresh (the cache went back)
        _BLOCK_LOW["n"] += 1
        _BLOCK_LOW["returned"] += back
        if back < (BLOCK_LOW_MIN_MIB << 20):
            _BLOCK_LOW["idle"] += 1
            _BLOCK_LOW["skip"] = BLOCK_LOW_SKIP
        if _BLOCK_LOW["said"] < 12 or back >= (256 << 20):
            _BLOCK_LOW["said"] += 1
            logger.info("%s BLOCK-LOW a PF2b block starts with %d MiB driver-free (< %d): the general cache went back first, %d MiB returned "
                        "(%d time(s), %d MiB in all, %d returned nothing; formhp-pf2b-blocklow-1124)", MARK, free >> 20, low >> 20, back >> 20,
                        int(_BLOCK_LOW["n"]), int(_BLOCK_LOW["returned"]) >> 20, int(_BLOCK_LOW["idle"]))
    except Exception as exc:  # noqa: BLE001 -- named once; the block runs as before
        _say_once("blocklow", "%s BLOCK-LOW check failed (%s: %s)", MARK, type(exc).__name__, exc)


def fmt_fixed_bytes(rows: int) -> int:
    """formhp-ggufroom-1031: the boot expert format's tier-call bytes beyond the Marlin chain the pool seed / the measured NVFP4
    passes carry (``formhp_plan.tier_transient_excess_bytes``) -- a fixed term of a pool pass of ``rows`` rows; 0 for NVFP4 / every
    Marlin entry, and 0 when it cannot be read."""
    try:
        from flliper.srt import formhp_plan as _P

        # §40: + the grouped cold layer's batch (gathered + converted, P-g) -- a fixed term too: taken off before the ratio, added back by the price
        return int(_P.tier_transient_excess_bytes(int(rows))) + int(_P.cold_group_batch_bytes(int(rows)))
    except Exception:  # noqa: BLE001 -- the pre-1031 price
        return 0


def mib_per_row(rows: Optional[int] = None) -> float:
    """The booked pool bytes per row: the max of the recent measured ratios, the seed (for a pass of ``rows`` rows) until one is measured."""
    return max(_RATIO) if _RATIO else seed_pool_mib_per_row(rows)


def line_on() -> bool:
    """formhp-chunkfit-1031 ``FLLIPER_FORMHP_PFPOOL_LINE`` (default ON; Notaus 0 = the pool price is max ratio x rows alone)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_LINE", True)


@_PM.once()
def _pts() -> List[tuple]:
    """The learned (rows, MiB) points -- only while they are the points of ``_RATIO`` (same count, same ratios): a ``_RATIO`` set or
    cleared from outside (a reset, a test) leaves no stale line behind."""
    pts = list(_PTS)
    rat = list(_RATIO)
    if not pts or len(pts) != len(rat):
        return []
    for (r, m), q in zip(pts, rat):
        if int(r) <= 0 or abs(float(m) / float(r) - float(q)) > 1e-9 * max(1.0, abs(float(q))):
            return []
    return pts


def pool_line() -> Optional[tuple]:
    """(a MiB, b MiB per row, max rows it may price) of the learned passes (``formhp_chunk_fit.demand_hull``: least-squares slope,
    intercept raised over every point, at least two distinct widths >= its MIN_SAMPLE_ROWS), None otherwise / switched off."""
    pts = _pts()
    if not pts or not line_on():
        return None
    try:
        from flliper.srt.formhp_chunk_fit import demand_hull

        return demand_hull(pts)
    except Exception:  # noqa: BLE001 -- no line: the ratio price
        return None


def _line_text() -> str:
    """formhp-chunkfit-1031: the pool line for the PASS line (``a+b*rows<=rmax`` MiB, or ``none``)."""
    ln = pool_line()
    return "none" if ln is None else f"{ln[0]:.0f}+{ln[1]:.4f}*rows<={int(ln[2])}"


#: formhp-chunkfit-1031 POOL LINE: a pass at least this share of the widest learned pass's rows sets the per-row bound of the widths
#: at or beyond the widest (the SAMPLE_KEEP_FRAC rule of CHUNK-FIT's sample: a narrow pass never sets the slope of a wide one)
WIDE_KEEP_FRAC = 0.75
#: formhp-review6-1031 CORROBORATION (review HOCH of f837fa645): the line / the wide group may set a width's price below the ratio
#: price only while at least this many learned passes of a comparable width (>= WIDE_KEEP_FRAC x min(rows, the widest)) back it.
#: NVFP4 formb (boot_..._dkrnfnvfp4bbar1sw310311421_..._142155.D.log): the pool bytes per row of passes of one width scatter by
#: +-15 % (11670 rows 0.590, 10752 rows 0.756, 7872 rows 0.871 MiB/row) and rise with the width (no fixed part): a single low wide
#: pass (id=3, 11670 rows 6886 MiB) made the line price the first PF58 pass (id=5, 10752 rows) at 6481 MiB -- it took 8126 MiB
#: (the ratio price 7615 already left near-OOM 55 MiB free at its peak). One pass is no evidence of a width's need.
LINE_MIN_PASSES = 2


def line_mib(rows: int) -> Optional[float]:
    """formhp-chunkfit-1031 POOL RATCHET: the pool MiB a pass of ``rows`` rows needs by the learned passes, or None (none learned /
    switched off). Model: pool = a + b x rows with a >= 0 (fixed per-pass buffers + per-row tensors).

    * ``rows`` >= the widest learned pass: ``max(pool / rows over the passes >= WIDE_KEEP_FRAC x the widest) x rows`` -- with a >= 0
      a pass of r_p rows bounds every wider one by pool_p x rows / r_p (no fitted slope is extrapolated: no under-booking by a slope
      the noise flattened);
    * narrower: the upper line a + b x rows of the learned passes (``pool_line``: on or above every one of them);
    * formhp-review6-1031: both only with at least LINE_MIN_PASSES learned passes >= WIDE_KEEP_FRAC x min(rows, the widest), and
      never below their highest ratio x rows (None otherwise: the ratio price).

    Why: the ratio price ``max(pool / rows) x rows`` carries the FIXED part of a NARROW pass in every row -- a lend's first pass at a
    narrow width (a short request, a tail; formb225 AWQ "PFPOOL PASS id=1 rows=1408 ... mib_per_row=0.8324") raised the price of
    every wider width for the next RATIO_KEEP passes; a narrow chunk taught a high ratio, the high ratio made the next chunk narrow.
    :func:`need_bytes` takes the smaller of this and the ratio price, so no width is priced higher than before (never narrower)."""
    if not line_on():
        return None
    pts = [(int(r), float(m)) for r, m in _pts()]
    if not pts:
        return None
    r_w = max(r for r, _m in pts)
    # formhp-review6-1031 CORROBORATION: only passes of a comparable width speak for this width, and at least LINE_MIN_PASSES of
    # them -- else the ratio price holds (None). Their highest ratio x rows is a floor of the price as well: the measured scatter at
    # one width is never priced away by a line through other widths.
    comp = [(r, m) for r, m in pts if r >= WIDE_KEEP_FRAC * min(int(rows), r_w)]
    if len(comp) < LINE_MIN_PASSES:
        return None
    ratio_c = max(m / float(r) for r, m in comp) * float(rows)
    if int(rows) >= r_w:
        return ratio_c
    ln = pool_line()
    if ln is None:
        return None
    # never below a learned pass of at most this many rows (a wider pass needs at least what a narrower one took; the upper line
    # leaves out passes below the hull's MIN_SAMPLE_ROWS)
    floor = max((m for r, m in pts if r <= int(rows)), default=0.0)
    return max(float(ln[0]) + float(ln[1]) * float(rows), floor, ratio_c)


def last_pass() -> Dict[str, int]:
    """The last pool pass (``id`` = STATS["passes"] after it; 0 = none yet)."""
    return dict(_LASTPASS)


def note_outside(peak_reserved: int, side_books: int, swap_book: Optional[int] = None, staged: int = 0,
                 res_decision: Optional[int] = None) -> Optional[int]:
    """formhp-pfpool-outside-1030: CHUNK-FIT hands the peak reserved bytes of the decision that ran the last pool pass (its watch,
    every re-base folded) and the side books it held then (fill + KV-ahead + swap staging). The pass's card bytes beyond its
    pool = peak - reserved at the pass start - the pool's growth; less the side books (booked by CHUNK-FIT already). With this
    term the priced pool + outside equals the measured peak for that pass. Returns the bytes recorded (None = no reading).

    formhp-swapbook-1102 (boot_..._1102_110326 PASS id=21: outside_gross 3511 - side books 395 = outside 3116 MiB, of which the
    OUTTRACE put +1534 on <formhp-swap-stage> and +1534 on <formhp-swap-lane_1>, the swap cascade's private streams, against a flat
    book of 256). ONE mechanism takes the swap staging out of the outside: its BOOK inside ``side_books`` (review 26: dropping
    the swap streams by name on top would subtract the same bytes twice). The book is real by construction -- CHUNK-FIT books the
    measured uncapped staging size as far as the room allows (formhp_chunk_fit.pass_swap_book) and beside the pass the staging is
    held to exactly that booking (formhp_swap_cascade.pass_stage_cap_bytes). When the pass was traced, the swap streams' segment
    bytes at the peak (:func:`side_growth_at_peak`) are only NAMED against ``swap_book`` (the swap part of ``side_books``: a
    SWAP-BOOK line when they took more); they never enter the arithmetic below.

    formhp-w64f1-1103 STAGING ONCE: ``peak_reserved`` is the RAW reserved peak (CHUNK-FIT used to hand ``peak - staged``). The KV staging of a
    streamed prefix extend runs inside the routed pass, i.e. in the pass pool: either from the pool's free blocks (no reserved growth -- not in
    the peak, nothing to take off) or as new pool segments (in the peak AND in ``pool_after - pool_start``) -- so the pool growth takes it out
    exactly once. With ``peak - staged`` beside the growth a pass without a drop subtracted it twice (outside under-priced by the staging, OOM
    direction); ``staged`` is only named on the PASS line now. ``res_decision`` = reserved bytes when CHUNK-FIT's watch opened (the
    ``prepass_growth`` figure: a transient between the decision and the pass start, visible without a drop too)."""
    lp = _LASTPASS
    if int(lp["id"]) <= 0 or int(lp["res_start"]) <= 0 or int(peak_reserved) <= 0:
        return None
    # formhp-w64-1103 PASS PEAK: ``peak_reserved`` is CHUNK-FIT's decision peak -- it spans the time BEFORE the pass, when a SHRINK-DROP / WIDEN /
    # empty had not yet handed the kept pool or the cache back (230at PASS id=125: 41014 MiB with the 10798-MiB pool still kept, res_start 30350 after
    # the drop -> outside 8049 MiB learned for every k=1 form, WIDEN-PEAK 4.03 MiB/row; the pass's own trace: +28 MiB beside its pool). The pass's own
    # peak (watch from res_start) is the reading; never above the decision's (a sub-window of it). No watch: the decision's peak as before.
    own = pass_peak_reserved(int(lp["id"]))
    lp["own_peak"] = int(own) if own is not None and int(own) > 0 else 0  # formhp-paketr-1103: CHUNK-FIT's clean probe reads the pass's own peak (the watch is closed now)
    prepass = -1  # -1 = no pass watch (the decision's peak is the reading)
    dec_raw = int(peak_reserved)
    if own is not None and int(own) > 0:
        prepass = max(0, dec_raw - int(own))
        peak_reserved = min(dec_raw, int(own))
    STATS["prepass_peak_mib"] = -1 if prepass < 0 else prepass >> 20
    # formhp-w64f2-1103 PREPASS GROWTH: the highest reserved before the pass start over the reserved at the decision -- the decision's peak when it
    # lies above the pass's own (it came before the pass), else the reserved at the pass start (without an empty the reserved never falls, so a
    # transient between the decision and the pass stays in it). A dropped pool reads ~0 here (it was there at the decision); a pre-pass transient
    # without a drop reads its bytes. None / -1 = no decision reading or no pass watch.
    if res_decision is not None and int(res_decision) > 0 and prepass >= 0:
        pre_top = dec_raw if prepass > 0 else int(lp["res_start"])
        STATS["prepass_growth_mib"] = (int(pre_top) - int(res_decision)) // 2**20
    else:
        STATS["prepass_growth_mib"] = -1
    STATS["staged_mib"] = max(0, int(staged)) >> 20
    grow = max(0, int(lp["pool_after"]) - int(lp["pool_start"]))
    gross = int(peak_reserved) - int(lp["res_start"]) - grow
    try:   # formhp-pf2b-hostroom-1122 (plan step 2): what a 5090 block's pass took outside its pool (gross: nothing is taken off a measured need)
        from flliper.srt import formhp_pf2b_hostroom as _hr

        _hr.note_outside(int(lp["id"]), max(0, int(gross)))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    analysis = _ot_analysis()
    traced = side_growth_at_peak(analysis, "swap") if analysis is not None else None
    if traced is not None:
        _SIDE_GROWTH.update(swap=int(traced), pass_id=int(lp["id"]))
        if int(traced) > 0:
            import sys as _sys_seen

            _sc_seen = _sys_seen.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
            if _sc_seen is not None:
                _sc_seen.note_stage_seen(int(traced), "the trace of a pass shows the exchange's streams at its peak: a packet")       # main-1224 (FORMHP-STAGE-WHEN-USED)
        if swap_book is not None and int(traced) > int(swap_book) + 64 * 2**20:
            logger.warning("%s SWAP-BOOK pass id=%d: the swap streams took %d MiB at the peak, booked %d MiB (pass cap %s) -- more than "
                           "the booking beside the pass (formhp-swapbook-1102)", MARK, int(lp["id"]), int(traced) >> 20,
                           int(swap_book) >> 20, "on" if _swap_pass_cap_on() else "off")
    STATS["swap_traced_mib"] = -1 if traced is None else int(traced) >> 20
    out = max(0, gross - max(0, int(side_books)))
    kept_cache = bool(lp.get("kept_cache"))        # FORMHP-SAME-AGAIN: it found in the cache what the pass before it had taken from the driver -- its own reading of that is no price
    asked = _asked_of(int(lp.get("rows", 0) or 0))                                       # (ds41-1229: every row of the prompt was asked for: an item of its own, and no price of the passes nobody asks that of)
    kept_cache, out = kept_cache or asked > 0, max(0, out - asked)
    if not kept_cache:
        _PASS_PRICE.note(int(lp.get("rows", 0) or 0), int(lp["pool_start"]), int(lp["pool_after"]), out, int(staged))      # v100-1225
    wide = not kept_cache and _PIECE.learn(int(lp.get("rows", 0) or 0), max(0, int(lp["pool_after"]) - max(0, int(staged))) + out)
    priced = int(outside_bytes())
    if out > priced + OUTTRACE_OVER:
        _OT_SEEN["asked"] = OUTTRACE_AFTER
    if int(lp["pool_start"]) <= 0 and not wide and asked <= 0:  # formhp-widen-1031 WIDEN PEAK: a fresh-pool pass (a lend's first pass or a WIDEN)
        r = note_widen_peak(int(lp.get("rows", 0) or 0), int(peak_reserved) - int(lp["res_start"]), int(side_books), staged=int(staged))
        if r is not None:
            note_fresh(int(lp.get("rows", 0) or 0), int(lp.get("ctx_end", 0) or 0), r * int(lp.get("rows", 0) or 0))
            logger.info("%s WIDEN-PEAK id=%d rows=%d peak_mib=%d (reserved peak - start %d, side books %d off) mib_per_row=%.4f "
                        "learned_max=%.4f ctx_end=%d qsa_logits_mib=%d (the price of a fresh-pool pass is never below learned_max x "
                        "rows, formhp-widen-1031; ctx_end / qsa_logits = the context reference of formhp-oom229d-1101)",
                        MARK, int(lp["id"]), int(lp.get("rows", 0)), int(r * int(lp.get("rows", 0) or 0)),
                        (int(peak_reserved) - int(lp["res_start"])) >> 20, max(0, int(side_books)) >> 20, r,
                        widen_mib_per_row() or 0.0, int(lp.get("ctx_end", 0) or 0),
                        qsa_logits_bytes(int(lp.get("rows", 0) or 0), int(lp.get("ctx_end", 0) or 0)) >> 20)
            try:  # formhp-widenfit-1102: the fresh-pool line after this sample (named when it changes)
                _ln = widen_line()
                _key = None if _ln is None else (round(float(_ln[0]), 1), round(float(_ln[1]), 4))
                if _key != _WIDEN_FIT_SAID.get("key"):
                    _WIDEN_FIT_SAID["key"] = _key
                    _f16, _src16 = widen_floor(16384)
                    logger.info("%s WIDEN-FIT line=%s points=%d floor_16384_mib=%.0f (%s) slope=%.4f ratchet_rows=%s (the fresh-pool peak a + b x "
                                "rows, robust; the floor of a fresh width is max(envelope at the widest passes' upper-median slope, line + residual, "
                                "a comparable-width pass's ratio x rows), formhp-widenfit-1102/1103)", MARK,
                                "-" if _ln is None else "%.0f+%.4f*rows" % (float(_ln[0]), float(_ln[1])), len(_widen_pts()), _f16, _src16,
                                widen_slope(list(_WIDEN_WIDE)), widen_ratchet_rows())
            except Exception:  # noqa: BLE001 -- an instrument
                pass
    # formhp-outnet-1102: an emptied pass's outside is recorded NET of the cache the empty handed back (``pass_scope``: reserved before - after
    # the empty, a WIDEN's dropped pool off); its gross stays in the PASS line. FLLIPER_FORMHP_PFPOOL_OUTSIDE_NET=0 = the gross figure as before.
    ret = int(lp.get("returned", 0) or 0)
    was_emptied = bool(int(lp.get("emptied", 0) or 0))
    out_gross = out
    # Review 7 (under-price direction): not all of the returned cache is re-taken by the decode beside the pass -- only its measured WORKING SET is
    # no real demand. 900 MiB returned, the decode re-takes 100, the pass's real excess 500: gross 600, net 500 (not 0). The subtraction is
    # min(returned, the p90 of the decode round's transient, formhp_round_transient); unmeasured = 0 (nothing is called a re-take it did not show)
    sub = min(ret, _decode_working_set_bytes()) if (was_emptied and ret > 0 and outside_net_on()) else 0
    if sub > 0:
        out = max(0, out - sub)
    if not wide and not kept_cache:
        _OUTSIDE.append(out)
        del _OUTSIDE[:-RATIO_KEEP]
        note_outside_form(int(lp.get("rows", 0) or 0), out,  # formhp-outtrace-1101: per prefill form, boot-wide
                          emptied=was_emptied, net=(sub > 0))  # formhp-outclean-1102 / outnet-1102
    STATS["outside_mib"] = out / 2**20
    # formhp-pfpartial-1031 (formb214: two pool passes -- a WIDEN and a fresh pool, both with the general
    # cache emptied before them -- ended 293 / 285 MiB below the near-OOM line with alloc_retries=1; their reserved peak stood
    # 1088 / 1856 MiB above the pass end, and no line named the pass's bytes outside its pool against the priced ones): one
    # line per pool pass with every term of the price, so the outside term can be priced from measured passes
    logger.info("%s PASS id=%d rows=%d emptied=%s pool_start_mib=%d pool_after_mib=%d grow_mib=%d mib_per_row=%.4f res_start_mib=%d "
                "cache_start_mib=%d peak_reserved_mib=%d prepass_peak_mib=%d prepass_growth_mib=%d staged_mib=%d outside_gross_mib=%d side_booked_mib=%d swap_traced_mib=%d outside_mib=%d priced_outside_mib=%d "
                "fmt_fixed_mib=%d booked_mib_per_row=%.4f booked_line=%s creep_mib=%d classed=%d ctx_end=%d dropped=%d drops=%d pass_ms=%d regrow_ms=%s "
                "alloc_peak_mib=%d active_peak_mib=%d pending_free_mib=%d (formhp-paketr-1103 I1: allocated / active-bytes peak of the pass over its start, "
                "pending_free = active - allocated peak: blocks freed but held by record_stream events; -1 = unread) "
                "(dropped = this pass dropped the kept pool first, SHRINK-DROP, formhp-pfpool-drop-1102) (ctx_end = prefix + rows of the pass, formhp-oom229d-1101) (creep = growth at a width the kept pool "
                "was already sized for, formhp-pfcreep-1031; classed = context buffers in power-of-two size classes so far) (fmt_fixed = the expert format's tier call beyond the Marlin chain, a fixed "
                "term of the pass; booked = the ratio the price uses after it) (outside = peak - reserved at the pass start - pool growth - side books; peak = the pass's own "
                "reserved peak from its start, prepass_peak = the decision's peak above it (a dropped pool / emptied cache before the pass, never the pass's), -1 = no "
                "pass watch, formhp-w64-1103; prepass_growth = the highest reserved before the pass over the reserved at the decision, a pre-pass transient "
                "without a drop, -1 = unread, formhp-w64f2-1103; staged = the pass's KV staging, inside the pool growth, taken off once, formhp-w64f1-1103; "
                "swap_traced = the "
                "swap streams' bytes at the traced peak, the swap book's measurement, -1 = untraced, formhp-swapbook-1102; priced = the max the pass was priced "
                "with; cache_start = allocator cache outside the kept pools that served other streams without a cudaMalloc)",
                MARK, int(lp["id"]), int(lp.get("rows", 0)), "0 cache_kept=1" if kept_cache else int(lp.get("emptied", 0)), int(lp["pool_start"]) >> 20,
                int(lp["pool_after"]) >> 20, grow >> 20, (int(lp["pool_after"]) / 2**20 / max(1, int(lp.get("rows", 0) or 1))),
                int(lp["res_start"]) >> 20, int(lp.get("cache_start", 0)) >> 20, int(peak_reserved) >> 20, int(STATS["prepass_peak_mib"]),
                int(STATS["prepass_growth_mib"]), int(STATS["staged_mib"]), gross >> 20,
                max(0, int(side_books)) >> 20, int(STATS["swap_traced_mib"]), out >> 20, priced >> 20, fmt_fixed_bytes(int(lp.get("rows", 0) or 0)) >> 20,
                mib_per_row(), _line_text(), int(lp.get("creep", 0)) >> 20, int(STATS.get("classed", 0)),
                int(lp.get("ctx_end", 0) or 0), int(lp.get("dropped", 0) or 0), int(STATS.get("drops", 0) or 0),
                int(lp.get("pass_ms", 0) or 0), ("na" if regrow_ms() is None else f"{regrow_ms():.0f}"),
                int(_PASS_PEAK.get("alloc_peak", -1)), int(_PASS_PEAK.get("active_peak", -1)),
                (int(_PASS_PEAK["active_peak"]) - int(_PASS_PEAK["alloc_peak"]))
                if int(_PASS_PEAK.get("active_peak", -1)) >= 0 and int(_PASS_PEAK.get("alloc_peak", -1)) >= 0 else -1)
    try:  # nemochonk-1222 (v100): the pass's hold against the plan's fixed post, a hold above it named
        from flliper.srt import formhp_vram_ledger as _vlp

        from flliper.srt import formhp_kvstream as _ksp

        # (a prompt's arena goes with its last piece, before this line, its bytes stay in the pool)
        STATS["arena_mib"] = max(0 if int(lp["pool_start"]) <= 0 else int(STATS.get("arena_mib", 0)), _ksp.arena_in_pool_bytes() >> 20)
        _vlp.note_pass_hold(int(lp["pool_after"]) / 2**20, out_gross / 2**20, int(lp.get("rows", 0) or 0), int(lp.get("ctx_end", 0) or 0), float(STATS["arena_mib"]))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    if was_emptied or ret:
        logger.debug("%s PASS id=%d emptied: returned %d MiB, decode working set %d MiB, outside gross %d -> net %d MiB", MARK, int(lp["id"]), ret >> 20,
                     sub >> 20, out_gross >> 20, out >> 20)
    _empty_count_line()  # formhp-outnet-1102
    outside_trace_finish(out, analysis=analysis)  # formhp-outtrace-1101: the traced pass's cudaMalloc per stream beside this reading
    return out



#: formhp-outnet-1102 EMPTY-COUNT: seconds between two counter lines
EMPTY_COUNT_PERIOD_S = 60.0
_EMPTY_COUNT_T: Dict[str, float] = {"t": -1e18}


def _empty_count_line(now: Optional[float] = None) -> Optional[str]:
    """formhp-outnet-1102 (review of 15913e71a): every pool pass whose price reached into the general cache costs one ``empty_cache`` --
    a device-wide sync (the cudaFree) -- before its routing starts, and a short in-pool pass pays it as much as a wide one. The count against
    the passes, the time spent and the bytes handed back, once per EMPTY_COUNT_PERIOD_S (never silent). Returns the line (None = not due)."""
    import time as _tm

    t = _tm.monotonic() if now is None else float(now)
    if t - float(_EMPTY_COUNT_T["t"]) < EMPTY_COUNT_PERIOD_S:
        return None
    _EMPTY_COUNT_T["t"] = t
    n, passes = int(STATS.get("emptied", 0)), int(STATS.get("passes", 0))
    ms = float(STATS.get("empty_ms", 0.0))
    line = (f"{MARK} EMPTY-COUNT emptied={n} of passes={passes} ({100.0 * n / max(1, passes):.0f} %) empty_cache {ms:.0f} ms in all "
            f"({ms / max(1, n):.1f} ms each, a device-wide sync) returned {float(STATS.get('returned_mib', 0.0)):.0f} MiB of cache; "
            f"widened={int(STATS.get('widened', 0))} (every emptied pass re-takes what it returned from the driver beside its pool: the outside is priced "
            f"net of it, FLLIPER_FORMHP_PFPOOL_OUTSIDE_NET=0 = gross)")
    logger.info(line)
    return line


@_PM.once()
def outside_bytes() -> int:
    """The booked card bytes of a pool pass outside its pool (max of the recent measured ones; 0 until one is measured).

    formhp-pfroom-1113: never below the outside allocations an OOM OBSERVED during a pass (:func:`oom_outside_bytes`) -- the reserved-growth
    reading above can be nulled or phantom-inflated by other streams (BASIS-3 PASS id=39: outside 564 MiB while its own OUTTRACE said
    outside_net 0; b11811fad1: 'outside price 128 MiB' against real 168 / 172-204 MiB allocations that then died)."""
    return int(max(max(_OUTSIDE) if _OUTSIDE else 0, oom_outside_bytes()))


#: formhp-pfroom-1113: the outside allocations a pass could not get (OOM observer, formhp_vram_ledger.install_oom_observer): the last OUTSIDE_OOM_KEEP
#: of them, in bytes. A MEASURED floor of the outside price (the allocation that really came from the driver beside the pool), not a seed.
_OUTSIDE_OOM: List[int] = []
OUTSIDE_OOM_KEEP = 4


def outside_oom_floor_on() -> bool:
    """formhp-pfroom-1113 ``FLLIPER_FORMHP_PFPOOL_OUTSIDE_OOM_FLOOR`` (default ON; 0 = the outside price is the measured reserved growth and the
    context buffer's class block only, as before)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_OUTSIDE_OOM_FLOOR", True)


def note_outside_oom(alloc_bytes: int, served_by_pool: bool = False) -> bool:
    """formhp-pfroom-1113: an allocation of ``alloc_bytes`` failed while a pool pass was in flight and the pass's pool did not serve it (``served_by_pool``
    False: the census verdict says the kept pool is not a candidate for it) -- it is an OUTSIDE allocation the price did not cover. Recorded as a floor
    of :func:`outside_price_bytes` (window of the last OUTSIDE_OOM_KEEP). True when recorded. Called from the OOM observer: no lock, never raises."""
    try:
        n = int(alloc_bytes)
        if n <= 0 or served_by_pool or not outside_oom_floor_on() or not bool(_PASS["active"]):
            return False
        _OUTSIDE_OOM.append(n)
        del _OUTSIDE_OOM[:-OUTSIDE_OOM_KEEP]
        STATS["outside_oom_noted"] = int(STATS.get("outside_oom_noted", 0)) + 1
        return True
    except Exception:  # noqa: BLE001 -- an instrument at an OOM never adds a failure
        return False


def oom_outside_bytes() -> int:
    """The largest outside allocation that failed in the last OUTSIDE_OOM_KEEP noted OOMs (0 = none / switch off)."""
    try:
        return int(max(_OUTSIDE_OOM)) if (_OUTSIDE_OOM and outside_oom_floor_on()) else 0
    except Exception:  # noqa: BLE001
        return 0


def rot_term_bytes(rows: int) -> int:
    """formhp-pfgap-1110 ROTATION TERM: what a multi-request chunk moved to its long request's front allocates beyond the unrotated pass
    (:func:`flliper.srt.formhp_pf_overlap.rot_term_bytes`); 0 when it cannot be read."""
    try:
        from flliper.srt import formhp_pf_overlap as _pfo

        return int(_pfo.rot_term_bytes(int(rows)))
    except Exception:  # noqa: BLE001 -- the pre-pfgap price
        return 0


def need_bytes(rows: int) -> int:
    """formhp-pfpool2-1029 BOOKING: what a pass of ``rows`` rows takes in its own pool (0 with the pool off / outside its rows).
    FORMHP-CHUNK-FIT prices a chunk at the larger of this and the allocated-peak price: in a pool every allocation of the pass
    needs pool segment bytes (formb182: the hull priced 5824 rows at 3049 MiB, the pool took 0.7-0.9 MiB/row -> CUDA
    OOM "Tried to allocate 46.00 MiB ... 41.06 MiB is free").

    formhp-pfpool-fix-1030: the WHOLE pool a pass of this width needs -- the kept pools' free bytes are not subtracted here because
    CHUNK-FIT counts them as avail (inside ``cache``, no longer as graph-private: :func:`kept_pool_ids`); subtracting them on both
    sides would book them twice in the under-booking direction.

    formhp-oom229d-1101: the terms are :func:`price_parts` -- pool (ratio / line, the fresh-width floor, the format's fixed term, the
    QSA context term) + outside (measured max, the seed for wide passes), never below the fresh-pool peak per row."""
    p = price_parts(rows)
    return int(p["need"])


#: formhp-roomalias-1111 POOL CALIBRATE -- the two 1112 boots the calibration answers to:
#: NVFP4 boot ..._ad871d4226_1112_002106 (l.20681): rows=10688 priced pool=10610 MiB with ratio 9619 = the fresh-width floor
#: 0.90 x rows ("no measured fresh pass >= 0.75 x rows"), while the SAME pass measured WIDEN-PEAK peak_mib=4094 at those rows
#: (mib_per_row 0.3831, learned_max 0.4020): the first pass of an unknown width pays the floor -- right -- and every LATER pass
#: of a comparable width was still priced at the floor although the boot had measured its peak. INT4-side boot
#: ..._2cb92d0210_1112_055607 (TP0): CHUNK-PROBE measured tensors 3112 MiB = 0.220 MiB/row at rows=14144 while
#: VRAMHAUS kept asking need=6510(miB, measured) rows=16384 = the price line ~0.24/x ratio-ish 3800-ish + fmt-fixed 377 + outside 536
#: + kv staging ~715 BEFORE the pool credit (chunk_fit._haus_need_bytes), and the probe's old_basis 6459 = probe + the START
#: cache 3346 the pass did not take (the clean-sample note on the PROBE line): about twice the measured demand.
#: Calibrate: once THIS boot measured a fresh-pool pass of comparable width, that measurement -- not the floor -- prices the
#: next pass. Without such a measurement the fresh-width floor and the WIDEN rules stay EXACTLY as they are: the OOM guards of
#: formhp-oom229d-1101 and formhp-widen-1031 (first pass of an unknown width stays conservatively priced -- measured after the
#: pass, by note_pass/note_widen_peak at the pass-end event, for the next one).
#: The surcharge on a width ABOVE every measurement (OOM direction): a superlinear peak -- QSA logits ~ rows x ctx, workspaces
#: (widenfit-1103 v6) -- grows its MiB/row with the width, so the narrower reading is only a LOWER bound; x1.1 keeps the
#: calibration from eating the OOM protection it is supposed to sit on. Measured at the two boots above: 0.3831 x 1.1 = 0.421
#: MiB/row still prices 14784 rows at ~6.2k against the floor's ~13.3k -- half the room stays for the experts.
POOL_CALIB_BEYOND_FRAC = 1.1
#: The calibration's own evidence fraction. WIDE_KEEP_FRAC (0.75) is the floor's bar -- too strict for the calibration:
#: boot ..._ad871d4226 measured its peak at rows=10688 for the lend's LATER 14784-row chunks (10688 = 0.723 x 14784,
#: just under 0.75), and that is exactly the pair the boots show pricing at the floor although the peak was measured.
#: 0.7 keeps a narrow reading from speaking for a far wider pass while the boots' own pair speaks.
CALIB_KEEP_FRAC = 0.7


def pool_calibrate_on() -> bool:
    """formhp-roomalias-1111 ``FLLIPER_FORMHP_POOL_CALIBRATE`` (default ON; Notaus 0 = the price as before: floor / learned
    max, the measurement only ever lowering it through the existing WIDEN terms)."""
    return _env_on("FLLIPER_FORMHP_POOL_CALIBRATE", True)


def calibrated_row_mib(rows: int) -> Optional[float]:
    """The TOTAL MiB of pool-side bytes a ``rows``-row pass takes, from the measurements THIS boot made: the fresh-pool peaks
    the pass-end event recorded: ONLY the WIDEN points (``note_widen_peak``: WIDEN-PEAK peak_mib, the lists ``_WIDEN_WIDE`` /
    ``_WIDEN_PTS``) are read here -- the PFPOOL PASS grow of ``note_pass`` feeds other lines (ratio / POOL LINE), not this one. A measurement counts for
    the asked width when its pass was comparable -- its rows >= CALIB_KEEP_FRAC x the asked rows (the floor's own bar,
    WIDE_KEEP_FRAC, is stricter; see the constant); narrower readings are another width's evidence. ONLY measurements of the
    SAME prefill form (K ranges, ``planned_form``; a point without a form counts as K=1) speak for the asked pass -- another form
    allocates another pool shape; unlike :func:`_form_pts` there is no fall-back to all points: none of the same form = None =
    the legacy price stays (the measurement only ever lowers it, so the conservative side is "no reading"). The per-row figure is the
    existing robustness (:func:`widen_slope`: the UPPER median of the usable ratios, never below the widest usable pass's own
    -- not the maximum of every outlier, not the plain median), times the asked rows; above every measured width the ratio
    carries POOL_CALIB_BEYOND_FRAC. None = no usable measurement yet: the caller keeps the floor pricing."""
    try:  # hf7a (condition 3): the pool of a pass follows the prefill FORM (K ranges), not the rows -- same key as _form_pts
        k = int(planned_form(int(rows))[0])
    except Exception:  # noqa: BLE001
        k = 1
    pts = {(int(p[0]), float(p[1])) for p in (_widen_pts() + list(_WIDEN_WIDE))
           if int(p[0]) > 0 and (int(p[2]) if len(p) > 2 else 1) == k}
    usable = sorted(p for p in pts if p[0] >= CALIB_KEEP_FRAC * int(rows))
    if not usable:
        return None
    r = widen_slope(usable)
    if r <= 0.0:
        return None
    if float(rows) > float(max(p[0] for p in usable)):
        r *= POOL_CALIB_BEYOND_FRAC
    return float(r) * float(rows)


@_PM.once(_price_moves)
def price_parts(rows: int) -> Dict[str, int]:
    """formhp-oom229d-1101: the terms of :func:`need_bytes` for a pass of ``rows`` rows (bytes; all 0 with the pool off / outside
    its rows): ``pool`` (what the pass's own pool takes: ratio or line x rows, at least the fresh-width floor, + fmt_fixed + ctx),
    ``ratio`` (ratio / line part), ``floor`` (the fresh-width floor, 0 = not applied), ``ctx`` (:func:`context_term_bytes`),
    ``outside`` (priced: :func:`outside_price_bytes`, learned per form), ``outside_meas`` (the boot's recent max), ``widen`` (fresh-pool peak x rows, 0 = not
    applied), ``need`` = max(pool + outside, widen)."""
    z = {"pool": 0, "ratio": 0, "floor": 0, "ctx": 0, "fixed": 0, "rot": 0, "outside": 0, "outside_meas": 0, "widen": 0,
         "need": 0, "fresh": 0}
    if not _eligible_rows(rows) or not on():
        return z
    rows = int(rows)
    # formhp-chunkfit-1031 POOL RATCHET: the smaller of the ratio price and the measured line (never above the ratio price)
    mib = mib_per_row(rows) * float(rows)
    ln = line_mib(rows)
    if ln is not None:
        mib = min(mib, ln)
    fresh = fresh_pool_pass(rows)
    z["fresh"] = int(fresh)
    # formhp-oom229d-1101 FRESH WIDTH: a fresh pool of a width no measured fresh pass of this boot corroborates is priced at least
    # at the seed MiB/row (formb229d INT4: 10752 rows priced 0.72/row from 3584-7627-row sequential passes, the first wavefront
    # pass took 8200 MiB = 0.763/row in its pool alone and died at the pass end)
    # formhp-roomalias-1111 CALIBRATE: once the boot measured a fresh-pool pass of comparable width, that measurement prices
    # the per-row part (upper-median MiB/row x the asked rows, widened by BEYOND_FRAC beyond the measured widths). WITHOUT such
    # a measurement the fresh-width floor decides EXACTLY as before -- the first pass of an unknown width keeps the conservative
    # OOM sizing of formhp-oom229d-1101 / formhp-widen-1031 (they stay the unchanged fallback). Switch off: the price as before.
    fl = fresh_floor_mib(rows) if fresh else 0.0
    if fl > mib:
        z["floor"] = int(fl * 2**20)
        mib = fl
    cal = calibrated_row_mib(rows) if pool_calibrate_on() else None
    if cal is not None and cal < mib:
        # the measurement only ever LOWERS the legacy price (ratio / line / fresh-width floor): a measured peak above it never
        # raises a price the OOM rules already priced higher (review 1112: the calibration must not change a price upward)
        z["floor"] = 0
        mib = cal
    z["ratio"] = int(mib * 2**20)
    z["fixed"] = int(fmt_fixed_bytes(rows))  # formhp-ggufroom-1031: the format's fixed tier-call excess (0 for NVFP4)
    z["ctx"] = int(context_term_bytes(rows))
    z["rot"] = int(rot_term_bytes(rows))  # formhp-pfgap-1110: the rotated multi-request chunk's last-range input + index tensors
    z["pool"] = z["ratio"] + z["fixed"] + z["ctx"] + z["rot"]
    # formhp-pfpool-outside-1030: + what such a pass measured outside its pool (side streams, other threads' general growth);
    # formhp-outtrace-1101: per prefill form (K ranges, largest range), boot-wide
    z["outside_meas"] = int(outside_bytes())
    z["outside"] = int(outside_price_bytes(rows, fresh=bool(fresh)))  # formhp-outtrace-1101 per form; formhp-outclean-1102 in-pool
    need = z["pool"] + z["outside"]
    # formhp-widen-1031 WIDEN PEAK: a pass that starts a fresh pool is never priced below what the fresh-pool passes of this boot
    # measurably took per row (pool + outside together, side books apart); a pass inside the kept pool keeps its price
    if widen_price_on() and fresh and widen_mib_per_row() is not None:
        z["widen"] = widen_floor_bytes(rows)   # formhp-widenfit-1102: the line / comparable / widest floor (v2: ratchet = unaffordable)
        need = max(need, z["widen"])
    sat = saturating_pool_mib(rows)
    if sat is not None:
        need = min(need, int(sat * 2**20) + z["fixed"] + z["ctx"] + z["rot"] + z["outside"])
    z["need"] = int(need)
    return z


#: nemochonk-422b-1222: MiB a row beyond the widest measured pass of a model whose pass pool saturates (the 95B's measured 0.33 at hidden 3 072, the 422B's 5 376)
SATURATED_MIB_PER_ROW = 0.7   # nacht8, random tokens: 1 024 rows 1 490 MiB, 2 048 rows 2 116 / 2 178 = 0.61-0.67
#: over the line between the measured passes (text and random tokens scatter around it)
SATURATED_MARGIN = 1.1
#: MiB such a pass takes outside its pool (nacht4 id=33: outside_gross 620)
TEXT_OUTSIDE_MIB = 620.0


def saturating_pool_mib(rows: int) -> Optional[float]:
    """nemochonk-422b-1222: the pool MiB of a pass whose bytes are the DISTINCT cold experts of a layer, not its rows (a model plan profile with
    ``pass_saturates``). Device nacht4: 1 024 random warm-up tokens (every cold expert of a layer) took 3 350 MiB, 1 138 tokens of text 1 112 --
    priced per row the first number made 1 170 rows cost 4 125 MiB and a 6 828-token prompt ran in chunks of 183 (150 tok/s). A price from TEXT was refuted by
    nacht7 (4 096 random tokens priced 3 139 MiB, OOM): the price holds for any content -- the measured pass x sqrt(rows / its rows) below it, + SATURATED_MIB_PER_ROW
    a row beyond it. None = no such profile / nothing measured: the price as before."""
    try:
        from flliper.srt import formhp_plan as _fp

        prof = getattr(_fp, "model_profile", None)
        if not bool((prof() if callable(prof) else {}).get("pass_saturates")) or not _PTS:
            return None
    except Exception:  # noqa: BLE001 -- no profile: the price as before
        return None
    pts = [(int(r), float(m)) for r, m in list(_PTS) + list(_SAT_TOP.values()) if int(r) > 0 and float(m) > 0.0]
    if not pts:
        return None
    r = max(1, int(rows))
    # nacht9: 1 330 MiB at 1 024 rows, 2 338 at 4 096 -- between two measured widths the line between them decides, not the steep one from the
    # narrow pass; a width's dearest pass counts, and no wider width is cheaper than a narrower one (random tokens and text scatter: the margin)
    top: Dict[int, float] = {}
    for r_, m in pts:
        top[r_] = max(m, top.get(r_, 0.0))
    env: List[Tuple[int, float]] = []
    for r_ in sorted(top):
        env.append((r_, max(top[r_], env[-1][1] if env else 0.0)))
    (ra, ma), (rz, mz) = env[0], env[-1]
    if r >= rz:
        return max(SATURATED_MARGIN * mz, mz + SATURATED_MIB_PER_ROW * (r - rz))
    if r <= ra:
        return SATURATED_MARGIN * ma * (r / float(ra)) ** 0.5
    for (r1, m1), (r2, m2) in zip(env, env[1:]):
        if r <= r2:
            return SATURATED_MARGIN * (m1 + (m2 - m1) * (r - r1) / float(r2 - r1))
    return SATURATED_MARGIN * mz


def fresh_floor_bytes_at(rows: int) -> int:
    """formhp-pbmin-1104 (B2): the fresh-pool floor at ``rows`` rows (``fresh_floor_mib`` and the WIDEN floor) WITHOUT asking whether such a pass
    would start a fresh pool -- LAYERPF prices one wavefront range with it (``formhp_chunk_fit.window_fresh_floor_bytes``). 0 when the pool is off
    or the rows are not pool-eligible."""
    try:
        if int(rows) <= 0 or not on() or not _eligible_rows(int(rows)):
            return 0
        mib = float(fresh_floor_mib(int(rows)))
        if widen_mib_per_row() is not None and widen_price_on():
            return max(int(mib * 2**20), widen_floor_bytes(int(rows)))
        return int(mib * 2**20)
    except Exception:  # noqa: BLE001 -- no floor
        return 0


def fresh_pool_floor_bytes(rows: int) -> int:
    """formhp-sidepool-1102 v3 (review 5): the floor of a pass of ``rows`` rows that will start a FRESH pass pool (no kept pool, or wider than
    the lend's widest -- WIDEN): the larger of the fresh-width floor (``fresh_floor_mib``) and the fresh-pool peak per row the boot measured
    (``widen_mib_per_row`` x rows; 230w: 0.9169 MiB/row) -- the terms ``price_parts`` applies to such a pass, without the context/outside terms.
    0 when the pool is off, the rows are not pool-eligible, or the pass runs inside the kept pool. LAYERPF prices a window with it."""
    try:
        if int(rows) <= 0 or not on() or not _eligible_rows(int(rows)) or not fresh_pool_pass(int(rows)):
            return 0
        mib = float(fresh_floor_mib(int(rows)))
        if widen_mib_per_row() is not None and widen_price_on():
            return max(int(mib * 2**20), widen_floor_bytes(int(rows)))   # formhp-widenfit-1102 (v2: the ratchet's price)
        return int(mib * 2**20)
    except Exception:  # noqa: BLE001 -- no floor: the range price alone
        return 0


def note_fresh(rows: int, ctx_end: int, net_mib: float) -> None:
    """formhp-oom229d-1101: a fresh-pool pass of ``rows`` rows up to context ``ctx_end`` took ``net_mib`` (WIDEN-PEAK)."""
    if int(rows) <= 0:
        return
    _FRESH.append((int(rows), max(0, int(ctx_end)), float(net_mib)))
    del _FRESH[:-RATIO_KEEP]
    try:  # qwen-1224: the next boot's first wide pass is priced at what the last ones took (arm_seed)
        from flliper.srt import formhp_boot_measure as _bm

        _bm.note_pool(int(rows), float(net_mib))
    except Exception:  # noqa: BLE001 -- the store is for the next boot, never in this one's way
        pass


def fresh_corrob_on() -> bool:
    """formhp-oom229d-1101 ``FLLIPER_FORMHP_PFPOOL_FRESH_CORROB`` (default ON; Notaus 0 = a fresh width priced by the ratio alone)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_FRESH_CORROB", True)


def fresh_floor_mib(rows: int) -> float:
    """formhp-oom229d-1101 FRESH WIDTH: the pool MiB floor of a fresh-pool pass of ``rows`` rows -- SEED_POOL_MIB_PER_ROW x rows while
    no fresh-pool pass of at least WIDE_KEEP_FRAC x rows was measured in this boot (0.0 once one was, or switched off). The pool of
    a fresh pass follows the prefill FORM, not the rows: the wavefront's first range sets it (NVFP4 1101 boots: 6144-row first range
    -> 7976-8428 MiB at 10304-11520 rows, 4096 -> 5750-7030 at 7680-10176, sequential 0.57-0.72 MiB/row), so a ratio learned on
    narrower passes (another form) is no evidence for a wider one (review6: one pass is no evidence of a width's need)."""
    if not fresh_corrob_on() or int(rows) <= 0:
        return 0.0
    if any(int(r) >= WIDE_KEEP_FRAC * int(rows) for r in [x[0] for x in _FRESH] + list(_FRESH_ROWS)):
        return 0.0
    return seed_pool_mib_per_row(rows) * float(rows)


def _env_int(name: str, default: int) -> int:
    try:
        from flliper.srt.environ import envs

        return int(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        try:
            return int(os.environ.get(name, "") or default)
        except ValueError:
            return int(default)


@_PM.once()
def planned_form(rows: int) -> tuple:
    """formhp-outtrace-1101: (K ranges, largest range rows) a prefill pass of ``rows`` rows is planned to run as -- the wavefront cut of
    formhp_pf_overlap.range_cuts with the host runtime's sub-chunk geometry; (1, rows) when no runtime / no cut (sequential)."""
    try:
        from flliper.srt import formhp_pf_overlap as _pfo
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

        rt = get_formhp_host_runtime()
        if rt is None or not _pfo.enabled():
            return (1, int(rows))
        geo = rt.exchange.geometry
        sub, depth = int(geo.prefill_sub_chunk_rows), int(geo.buffer_depth)
        cuts = [c for c in _pfo.range_cuts(int(rows), sub, depth, _pfo.min_range_rows(sub)) if 0 < int(c) < int(rows)]
        b = [0] + sorted(int(c) for c in cuts) + [int(rows)]
        return (len(b) - 1, max(y - x for x, y in zip(b[:-1], b[1:])))
    except Exception:  # noqa: BLE001 -- not the Form B host: the sequential form
        return (1, int(rows))


def _form_key(k: int, rmax: int) -> tuple:
    return (max(1, int(k)), -(-max(1, int(rmax)) // OUT_FORM_BUCKET_ROWS))


def _decode_working_set_bytes() -> int:
    """formhp-outnet-1102 (review 7): the decode's measured working set that re-takes the cache an empty returned -- the p90 of its round
    transient (``formhp_round_transient``, the figure CHUNK-FIT books beside a side read); 0 when unmeasured / unreadable."""
    try:
        from flliper.srt import formhp_round_transient as _frt

        p = _frt.p90_bytes()
        return max(0, int(p)) if p is not None else 0
    except Exception:  # noqa: BLE001 -- no figure: nothing is subtracted
        return 0


def outside_net_on() -> bool:
    """formhp-outnet-1102 ``FLLIPER_FORMHP_PFPOOL_OUTSIDE_NET`` (default ON; Notaus 0 = an emptied pass's outside gross, never learned by the in-pool price)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_OUTSIDE_NET", True)


def note_outside_form(rows: int, outside: int, emptied: bool = False, net: bool = False) -> Optional[tuple]:
    """formhp-outtrace-1101: the measured outside of the last pool pass under its form as it RAN (formhp_layerpf.last_pass: ranges and
    largest range of that pass; the planned form when it did not report), boot-wide max per form. Returns the key."""
    k, rmax = 1, int(rows)
    try:
        from flliper.srt import formhp_layerpf as _lpf

        lp = _lpf.last_pass()
        if int(lp.get("rows", 0) or 0) == int(rows) and int(lp.get("k", 0) or 0) >= 1:
            k, rmax = int(lp["k"]), int(lp.get("rmax", rows) or rows)
        else:
            k, rmax = planned_form(int(rows))
    except Exception:  # noqa: BLE001
        k, rmax = planned_form(int(rows))
    key = _form_key(k, rmax)
    _form_note_all(key, "emptied" if emptied else "plain", max(0, int(outside)))  # formhp-w64g-1103: the form's windows, not its boot max
    if not emptied or net:  # formhp-outclean-1102: the in-pool price learns passes without an empty before them; formhp-outnet-1102: and an emptied
        # pass's outside NET of the cache the empty returned (the real excess re-take is priced from measurement)
        _form_note(_OUT_FORM_CLEAN, _OUT_FORM_CLEAN_WIN, key, max(0, int(outside)))
    return key


def _form_note_all(key: tuple, cls: str, value: int) -> int:
    """formhp-w64g-1103: one reading of form ``key`` into the all-pass table's window of its pass class (``emptied`` / ``plain``); the price is
    the max over the classes' windows. The table is the authority: windows that no longer match it start over from its price (one reading of
    this class); a form missing from the table starts empty."""
    wins = _OUT_FORM_WIN.get(key)
    if key not in _OUT_FORM:
        wins = {}
    elif not wins or max((max(w) for w in wins.values() if w), default=None) != int(_OUT_FORM[key]):
        wins = {cls: [int(_OUT_FORM[key])]}
    win = wins.setdefault(cls, [])
    win.append(int(value))
    del win[:-OUT_FORM_KEEP]
    _OUT_FORM_WIN[key] = wins
    _OUT_FORM[key] = int(max(max(w) for w in wins.values() if w))
    return int(_OUT_FORM[key])


def _form_note(table: Dict[tuple, int], wins: Dict[tuple, List[int]], key: tuple, value: int) -> int:
    """formhp-w64g-1103 OUTSIDE WINDOW: one reading of form ``key`` into its window (the last OUT_FORM_KEEP readings of that form); the table keeps
    the window's max -- the form's price. The table is the authority: a window that no longer matches it (a price set or restored without a reading)
    starts over from that price as one reading; a form missing from the table starts empty."""
    win = wins.get(key)
    if key not in table:
        win = []
    elif win is None or not win or max(win) != int(table[key]):
        win = [int(table[key])]
    win.append(int(value))
    del win[:-OUT_FORM_KEEP]
    wins[key] = win
    table[key] = int(max(win))
    return int(table[key])


def outside_clean_on() -> bool:
    """formhp-outclean-1102 ``FLLIPER_FORMHP_PFPOOL_OUTSIDE_CLEAN`` (default ON; Notaus 0 = every pass priced with the all-pass max)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_OUTSIDE_CLEAN", True)


def _wider_form_price(table: Dict[tuple, int], key: tuple) -> Optional[int]:
    """formhp-w64g-1103 NEAREST WIDER: a form not yet run inherits the price of the NEAREST wider form of the same K that has run (a wider range
    bounds a narrower one -- the nearest is the tightest such bound). Was: the max of ALL wider forms, so one outlier of the widest form taxed every
    narrower one even after a nearer form had measured. None = no wider form of that K."""
    cands = [(b2, v) for (k2, b2), v in table.items() if k2 == key[0] and b2 > key[1]]
    return int(min(cands)[1]) if cands else None


def _form_price(table: Dict[tuple, int], key: tuple) -> Optional[int]:
    """That form's price (its window max); a form not yet run: the nearest wider form of the same K that ran; else the table's max; None = empty."""
    if key in table:
        return int(table[key])
    w = _wider_form_price(table, key)
    if w is not None:
        return w
    return int(max(table.values())) if table else None


def ctx_outside_floor_bytes(rows: int) -> int:
    """formhp-ctxpost-1112 (hf7d3: ``CHUNK-FIT rows=9536 ... ctx term 126 MiB ... outside 0``, then OOM qsa-context-buffer need 126 free 107): with the context route ON the
    QSA logits buffer of a pass of ``rows`` rows is allocated OUTSIDE the pass pool, from the driver -- so its class block (:func:`qsa_logits_bytes` at the
    pass's context end, already a class block; 0 below CLASS_MIN_BYTES, without the route or without QSA) is part of the pass's OUTSIDE however little any pass has measured yet (the boot's first pass
    reads outside 0). A floor, not a term on top: a measured outside already contains it (the reading is the growth beside the pool)."""
    try:
        if int(rows) <= 0 or not on() or not outside_available():
            return 0
        nb = int(qsa_logits_bytes(int(rows), pass_prefix() + int(rows)))   # already the budget class block (_class_of)
        return nb if nb >= CLASS_MIN_BYTES else 0
    except Exception:  # noqa: BLE001 -- no floor
        return 0


def outside_price_bytes(rows: int, fresh: Optional[bool] = None) -> int:
    """formhp-ctxpost-1112: the learned outside price (:func:`_outside_price_learned`) never below the context buffer's class block (:func:`ctx_outside_floor_bytes`).
    formhp-pfroom-1113: nor below the outside allocation an OOM observed in a pass (:func:`oom_outside_bytes`, measured -- not a flat 128 MiB)."""
    return max(int(_outside_price_learned(rows, fresh)), int(ctx_outside_floor_bytes(rows)), int(oom_outside_bytes()))   # formhp-pfroom-1113: + the OOM-observed outside


def _outside_price_learned(rows: int, fresh: Optional[bool] = None) -> int:
    """formhp-outtrace-1101 OUTSIDE PER FORM: the outside priced for a pass of ``rows`` rows -- what passes of its planned FORM (K ranges,
    largest-range bucket) took, the max of its last OUT_FORM_KEEP readings (formhp-w64g-1103); a form not yet run: the nearest wider form of the same K that ran (a wider range bounds a
    narrower one); none of those: the boot's measured max (recent ``outside_bytes`` and every form). 0 until anything was measured."""
    k, rmax = planned_form(int(rows))
    key = _form_key(k, rmax)
    if fresh is False and outside_clean_on():  # formhp-outclean-1102: a pass inside the kept pool -- no empty before it
        p = _form_price(_OUT_FORM_CLEAN, key)
        if p is not None:
            return p
    if key in _OUT_FORM:
        return int(_OUT_FORM[key])
    boot_max = int(max([outside_bytes()] + list(_OUT_FORM.values())))
    w = _wider_form_price(_OUT_FORM, key)  # formhp-w64g-1103: the nearest wider form that ran
    if w is not None:
        # formhp-harmfloor-1104 (230bq PASS id=53, rows=1152, fresh: "outside 0 (form k=1 rmax=1152, learned per form; boot max 430)",
        # measured outside_mib=247): a form NOT YET RUN took the nearest wider form's reading 0. A 0 is no bound -- the per-form reading of an
        # emptied pass is NET of the cache the empty returned (formhp-outnet-1102), a lower bound that can null it. Then the boot's measured max
        # outside prices the form until its own first pass reads it (a measurement, not a seed). A wider form that measured an outside > 0 still
        # bounds the narrower one (formhp-w64g-1103: one outlier of the widest form no longer taxes every narrower width).
        if int(w) <= 0 and new_form_boot_max_on():
            return boot_max
        return int(w)
    return boot_max


def new_form_boot_max_on() -> bool:
    """formhp-harmfloor-1104 ``FLLIPER_FORMHP_PFPOOL_OUTSIDE_NEW_FORM_BOOT_MAX`` (default ON; 0 = a form not yet run takes the nearest wider form's
    reading even when that is 0, bisect only)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_OUTSIDE_NEW_FORM_BOOT_MAX", True)


def next_width_reason(rows: int, cap: int, page: int) -> tuple:
    """formhp-widenfit-1102 (FEATURE-EFFECT chunk-width): (reason, widen-floor source) for the next wider width ``rows + page``: cap /
    widen_floor (the fresh-pool floor alone exceeds that pass's own price) / fresh_pool / kept_pool."""
    rows, cap, page = int(rows), int(cap), max(1, int(page))
    nxt = min(cap, rows + page)
    if nxt <= rows:
        return "cap", ""
    z = price_parts(nxt)
    src = widen_floor(nxt)[1] if int(z.get("fresh", 0)) else ""
    if int(z.get("widen", 0)) > int(z.get("pool", 0)) + int(z.get("outside", 0)):
        return "widen_floor", src
    return ("fresh_pool" if int(z.get("fresh", 0)) else "kept_pool"), src


def credit_cap_on() -> bool:
    """formhp-oom229d-1101 ``FLLIPER_FORMHP_PFPOOL_CREDIT_CAP`` (default ON; Notaus 0 = the kept pool's whole free bytes credited)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_CREDIT_CAP", True)


def set_pass_prefix(prefix: Optional[int]) -> None:
    """formhp-oom229d-1101: CHUNK-FIT hands the prefix rows of the first request of the pass it decides (None / unreadable = 0)."""
    try:
        _CTX["prefix"] = max(0, int(prefix or 0))
    except (TypeError, ValueError):
        _CTX["prefix"] = 0


def pass_prefix() -> int:
    return int(_CTX.get("prefix", 0) or 0)


def note_qsa_geometry(compress_ratio: int, budget_bytes: int, block_q: int = 1) -> None:
    """formhp-oom229d-1101: the QSA indexer's prefill logits geometry (QSAIndexer.__init__; every layer hands the same values)."""
    try:
        # (454) a negative budget = "the card's share" (qsa/prefill_tiling.logits_budget_bytes), resolved by qsa_logits_bytes
        _QSA.update(ratio=max(0, int(compress_ratio)), budget=(-1 if int(budget_bytes) < 0 else int(budget_bytes)), block_q=max(1, int(block_q)))
    except (TypeError, ValueError):
        pass


def context_price_on() -> bool:
    """formhp-oom229d-1101 ``FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE`` (default ON; Notaus 0 = no context term in the pool price)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE", True)


def _class_of(nbytes: int) -> int:
    """The bytes :func:`class_bytes` allocates for ``nbytes`` inside a routed pool pass (without its counters / route check)."""
    n = int(nbytes)
    if n < CLASS_MIN_BYTES or not size_class_on():
        return n
    return 1 << (n - 1).bit_length()


def qsa_logits_bytes(rows: int, ctx_end: int) -> int:
    """formhp-oom229d-1101 CONTEXT (static, qsa_indexer.select_prefill_tokens + mqa.tilelang_qsa_mqa_prefill): the one context-sized
    allocation of a prefill pass -- the indexer's fp32 logits of one row slice [padded slice rows, ctx // compress ratio], the slice
    cut to the logits budget ((454): the card's share, 64 MiB on a 16-32 GiB card; 128 MiB before), carved from a power-of-two block in the routed pool (formhp-pfcreep-1031). One slice lives
    at a time (freed after its top-k before the next slice / layer / wavefront range takes the same class block), so the pass's
    pool holds the largest class once. 0 without a registered QSA geometry. Rows are an upper bound of the slice (a wavefront range
    is narrower)."""
    ratio, budget, bq = int(_QSA.get("ratio", 0)), int(_QSA.get("budget", 0)), max(1, int(_QSA.get("block_q", 1)))
    if budget < 0:
        # (454) the indexer registered "the card's share": the SAME function its row tiling reads (qsa/prefill_tiling), asked here so
        # the price and the allocation can never name two workspaces
        try:
            from flliper.srt.layers.attention.qsa import prefill_tiling as _pt

            budget = int(_pt.logits_budget_bytes())
        except Exception:  # noqa: BLE001 -- no QSA module: no context term
            budget = 0
    keys = int(ctx_end) // ratio if ratio > 0 else 0
    if keys <= 0 or budget <= 0 or int(rows) <= 0:
        return 0
    per_row = keys * 4
    chunk = max(bq, budget // per_row)
    chunk = min(int(rows), max(bq, chunk // bq * bq))
    padded = chunk + (-chunk) % bq
    return _class_of(padded * per_row)


def context_term_bytes(rows: int) -> int:
    """formhp-oom229d-1101 CONTEXT TERM: the QSA logits of a pass of ``rows`` rows at its context end (``prefix + rows``) beyond the
    smallest such logits among the measured fresh-pool passes (their ratio carries their own logits; with none measured, the whole
    logits). At most one budget class (128 MiB): the logits reach the budget from ~4.4k compressed keys on (17.5k context), so a
    first pass at a short context under-books a later long-context pass by at most 128 - its class. 0 switched off / no QSA."""
    if not context_price_on() or int(rows) <= 0:
        return 0
    cur = qsa_logits_bytes(int(rows), pass_prefix() + int(rows))
    if cur <= 0:
        return 0
    refs = [qsa_logits_bytes(int(r), int(c)) for r, c, _n in _FRESH if int(c) > 0]
    return max(0, cur - (min(refs) if refs else 0))


def price_text(rows: int) -> str:
    """formhp-oom229d-1101 instrument for the CHUNK-FIT line: every term of the pool price of ``rows`` rows."""
    p = price_parts(rows)
    if not p["need"]:
        return ""
    fl = f" (fresh-width floor {seed_pool_mib_per_row(rows):.2f}/row: no measured fresh pass >= {WIDE_KEEP_FRAC:g} x rows)" if p["floor"] else ""
    wd = f"; fresh-pool peak x rows {p['widen'] >> 20}" if p["widen"] else ""
    return (f" [pool terms: ratio {p['ratio'] >> 20}{fl} + fmt-fixed {p['fixed'] >> 20} + ctx term {p['ctx'] >> 20} MiB (prefix "
            f"{pass_prefix()}, ctx_end {pass_prefix() + int(rows)}, QSA logits {qsa_logits_bytes(int(rows), pass_prefix() + int(rows)) >> 20} "
            f"MiB) + outside {p['outside'] >> 20} (form k={planned_form(int(rows))[0]} rmax={planned_form(int(rows))[1]}, learned per form; boot max "
            f"{p['outside_meas'] >> 20}){wd}; fresh={p['fresh']} "
            f"credit cap {'on' if credit_cap_on() else 'off'}; formhp-oom229d-1101]")


def widen_price_on() -> bool:
    """formhp-widen-1031 ``FLLIPER_FORMHP_PFPOOL_WIDEN_PRICE`` (default ON; Notaus 0 = the fresh-pool pass priced like any other)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_WIDEN_PRICE", True)


@_PM.once(_price_moves)
def price_sig() -> Any:
    """What :func:`need_bytes` reads besides ``rows`` (CHUNK-FIT's price memo key)."""
    with _LOCK:
        kept = bool(_KEPT)
        shared_kept = "pass" in _KEPT
    # formhp-widen-1031: + the fresh-pool price's inputs (outside_bytes stays the last entry, its readers index it)
    # formhp-oom229d-1101: + the fresh passes, the pass prefix, the QSA geometry and the new switches / seed
    return (on(), min_rows(), mib_per_row(), tuple(_BOOT_SEED.values()), kept, line_on(), tuple(_pts()) + tuple(sorted(_SAT_TOP.values())), widen_mib_per_row(), tuple(_WIDEN_PTS), widen_fit_on(), widen_price_on(), shared_kept,
            int(_LEND["rows_max"]), widen_return_frac(), tuple(_FRESH), tuple(_FRESH_ROWS), pass_prefix(), tuple(sorted(_QSA.items())),
            context_price_on(), fresh_corrob_on(), credit_cap_on(), tuple(sorted(_OUT_FORM.items())), tuple(sorted(_OUT_FORM_CLEAN.items())), outside_clean_on(),
            bool(_DROP["assume"]), outside_bytes())  # formhp-pfpool-drop-1102: the drop pricing is its own memo (outside_bytes stays last)


def kept_pool_ids() -> List[Any]:
    """formhp-pfpool-fix-1030 DOUBLE COUNT: the ``MemPool.id`` of every kept pool (as tuples). PDFLIP-GRAPH-POOL counts every
    private pool's free bytes, the kept pools' included (release boot private_free_mib=7288 = graph pools 962 + the kept
    pools' free bytes); CHUNK-FIT subtracted all of it as graph-private and so never counted the free bytes the next pass of the
    lend re-uses (avail 4000 MiB with cache 10232 MiB) -- the ledger leaves these ids out of the graph-private figure it hands
    CHUNK-FIT."""
    with _LOCK:
        pools = list(_KEPT.values())
    out: List[Any] = []
    for p in pools:
        try:
            out.append(tuple(int(x) for x in p.id))
        except Exception:  # noqa: BLE001 -- no id: nothing to leave out
            pass
    return out


#: formhp-pfpartial-1031: the host card ledger's scope of the kept pass pools (a LENT use: paid by the room's rows up to its size)
LEDGER_KEPT = "kept pass pool (FORMHP-PFPOOL)"


#: formhp-widen-1031: CHUNK-FIT's ledger scope of the decided pass (formhp_chunk_fit.decide holds it until the next decide)
LEDGER_CHUNK = "prefill chunk (FORMHP-CHUNK-FIT need)"


def _ledger_shift_need(grow_bytes: int) -> None:
    """formhp-widen-1031 BOOKED (formb227 l.21736 NEAR-OOM "booked=40485 used=32286 ... {prefill chunk need 10288, chunk room lent
    9231, kept pass pool 8118}"): the pass's priced need CONTAINS the pool it grows; after the pass that pool is the kept-pool scope,
    so the grown bytes leave the chunk need's scope (else the ledger's booked line counts them twice until the next decide). Display
    only: the ledger learns with_scopes=False."""
    if int(grow_bytes) <= 0:
        return
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        cur = _fvl.held_mib(LEDGER_CHUNK)
        if cur is not None and cur > 0:
            _fvl.hold(LEDGER_CHUNK, max(0.0, float(cur) - int(grow_bytes) / 2**20), lent=True)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def ledger_fresh_net_bytes(rows: int, need_bytes: int, credit_bytes: int = 0) -> int:
    """nemochonk-1219 (p6): the bytes of a decided pass's need (``need_bytes``: CHUNK-FIT's hold of a chunk, or of a LAYERPF window) that the
    'kept pass pool' scope books already: the pass is priced as a FRESH pool -- wider than the widest of the lend, or priced with the kept pool
    dropped (``_DROP["want"]``) -- while a shared pass pool is kept. ``_widen`` drops that pool before the fresh one grows; a pass that then runs
    narrower re-uses it. 0 = nothing kept (the pool layer off keeps nothing) / a pass inside the kept pool (its need is priced net of the pool's
    credit: additive). For the ledger's booked sum only (``formhp_vram_ledger.CardLedger.pass_net``). Never raises.

    p6b: ``credit_bytes`` = what the price ALREADY took off for the kept pool (a WIDEN give-back credit, ``formhp_chunk_fit._window_credit`` /
    the chunk price's credit): the need is then net of it, need + credit is the gross pool, and only min(kept, gross) - credit is counted twice
    (credit 0: min(need, kept), as p6 had it)."""
    try:
        if int(need_bytes) <= 0 or int(rows) <= 0:
            return 0
        with _LOCK:
            pool = _KEPT.get("pass")
            fresh = bool(_DROP["want"]) or int(rows) > int(_LEND["rows_max"])
        if pool is None or not fresh:
            return 0
        c = max(0, int(credit_bytes))
        return max(0, min(int(_pool_bytes(pool)), int(need_bytes) + c) - c)
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


def _ledger_net(nbytes: int) -> None:
    """nemochonk-1219 (p6): tell the host card's ledger how much of the chunk hold the kept-pool scope books already (0 = nothing)."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.pass_net(max(0, int(nbytes)) / 2**20, LEDGER_KEPT)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _ledger_kept(nbytes: int) -> None:
    """formhp-pfpartial-1031 LENT COVER: the kept pools' reserved bytes as a lent use of the host card's ledger -- they sit in
    the room the lend unmapped (formhp_vram_ledger.booked_mib: entries - room + uses), so a pass's growth beyond the room is
    booked, not UNBOOKED, and a pool inside the room adds nothing."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        # nemochonk-1221 (k46j): the kept pools' bytes are RESERVED (pinned in the general cache -- ``pool_book_bytes`` takes them off the
        # scope avail -- or in a private pool, never in it): booked for the book, not subtracted again by a live scope decision
        _fvl.hold(LEDGER_KEPT, max(0, int(nbytes)) / 2**20, lent=True, reserved=True)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def release(why: str = "give-back") -> int:
    """formhp-pfpool2-1029: the lend is over (the room's give-back after the last long prefill): the kept pools are dropped --
    their segments go to the driver at the caller's empty_cache once the last tensor of the passes is freed. Returns the
    reserved bytes dropped. Never during a pass."""
    with _LOCK:
        if _PASS["active"] or not _KEPT:
            return 0
        pools = list(_KEPT.values())
        _KEPT.clear()
        _POOL_STREAM["h"] = None
        _LEND["rows_max"] = 0
        _DROP["want"] = False  # formhp-pfpool-drop-1102: nothing kept, nothing to drop
        _CREDIT_CACHE.update(key=None, free=0, whole=0, split=(), packed=0)
        _SHARED_EXP["free"] = 0  # formhp-coldfree-fix-1108
        _EVID.update(lend=None, passes=[])
    _release_stage_buffers("the lend is over (the room's give-back)", keep_credited=True)  # formhp-stagepersist-1103: before the pools go
    held = _kept_stage_bytes()  # a credited holder stays allocated in the dropped pool's segments: not returned, not reported as returned
    n = max(0, int(sum(_pool_bytes(p) for p in pools)) - held)
    _ledger_kept(held)  # formhp-pfpartial-1031 LENT COVER (the kept staging buffer's own bytes stay booked there)
    STATS["released"] = int(STATS.get("released", 0)) + 1
    STATS["released_mib"] = float(STATS.get("released_mib", 0.0)) + n / 2**20
    del pools
    return n


#: formhp-pfroom-1113 KEPT-POOL SURPLUS: the least the kept pool must exceed the next pass's own price by before the surplus goes back (MiB)
SURPLUS_MIN_MIB = 256
#: ... and the slack the next pass keeps beside its price (MiB)
SURPLUS_SLACK_MIB = 128
#: ... and the most a MEASURED drop (``drop_cost_ms``: one empty_cache + cutting the fresh pool) may cost for the surplus to go (ms); BASIS-3: empty 6.5 ms, regrow 13 ms
SURPLUS_MAX_COST_MS = 100.0


def surplus_trim_on() -> bool:
    """formhp-pfroom-1113 ``FLLIPER_FORMHP_PFPOOL_SURPLUS_TRIM`` (default ON; 0 = a kept pool stays as wide as its widest pass until the give-back, as before)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_SURPLUS_TRIM", True)


def kept_surplus_bytes(rows_needed: int) -> int:
    """formhp-pfroom-1113 (BASIS-3 6429a75613 CHUNK-FIT 'pool-kept-free 2131 MiB ... kept pass pool credit 129 MiB' at rows=384): the WHOLLY free bytes of the kept
    pools that the next pass of ``rows_needed`` rows cannot use -- they exceed what even a FRESH pool of that width would take (``price_parts`` pool / widen
    terms, the larger) plus the slack. These bytes are neither avail (CHUNK-FIT takes the kept pool's free out of ``cache``) nor credit (capped at the
    pass's pool price): held for nobody. Whole segments only (a segment with a live block is not returnable). 0 = nothing to give back."""
    try:
        if not on() or int(rows_needed) <= 0:
            return 0
        with _LOCK:
            if not _KEPT or _PASS["active"]:
                return 0
        whole = int(kept_whole_free_bytes())
        if whole <= 0:
            return 0
        z = price_parts(int(rows_needed))
        own = max(int(z.get("pool", 0)), int(z.get("widen", 0)))
        if own <= 0:   # outside the pool's rows / pool off: no price, no verdict
            return 0
        return max(0, whole - own - SURPLUS_SLACK_MIB * 2**20)
    except Exception:  # noqa: BLE001 -- no reading: nothing is called surplus
        return 0


def surplus_trim(rows_needed: int, why: str = "chunk-fit") -> int:
    """formhp-pfroom-1113: give the kept pools back BEFORE the chunk is priced when the rest of the queue (``rows_needed`` rows) cannot use them
    (:func:`kept_surplus_bytes` >= SURPLUS_MIN_MIB). The caller (``ChunkFit.decide``) knows the forecast; it follows with the empty_cache that moves the
    segments to the driver, so the free bytes it reads next carry them. The CUDA caching allocator's own release path (pool drop + empty_cache) is used
    as it is (no allocator code here). Returns the reserved bytes dropped (0 = nothing / a pass in flight / switch off)."""
    if not surplus_trim_on():
        return 0
    sur = kept_surplus_bytes(int(rows_needed))
    if sur < SURPLUS_MIN_MIB * 2**20:
        return 0
    # the drop option's own rule (formhp-pfpool-drop-1102, review 47: no gain / cost factor assumed): the pool goes only at a MEASURED, cheap drop (one empty_cache +
    # cutting the fresh pool); unmeasured -> kept, as before; a costly drop (> SURPLUS_MAX_COST_MS) stays under the break-even of ``ChunkFit._drop_option``
    cost = drop_cost_ms()
    if cost is None or float(cost) > SURPLUS_MAX_COST_MS:
        return 0
    n = release("surplus")
    if n > 0:
        STATS["surplus_trims"] = int(STATS.get("surplus_trims", 0)) + 1
        STATS["surplus_trim_mib"] = float(STATS.get("surplus_trim_mib", 0.0)) + n / 2**20
        logger.info("%s SURPLUS-TRIM %s: the kept pass pool(s) held %d MiB beyond what the rest of the queue (%d rows) can use (surplus %d MiB whole-free over a "
                    "fresh pool's own price + %d MiB slack) -- dropped before the chunk is priced; the empty_cache that follows moves them to the driver "
                    "(formhp-pfroom-1113)", MARK, why, n // 2**20, int(rows_needed), sur // 2**20, SURPLUS_SLACK_MIB)
    return int(n)


def _pool_has_live_blocks(pool: Any) -> bool:
    """True when a block of the pool is still allocated (or the pool cannot be read -- then it is treated as live)."""
    try:
        for seg in _pool_snapshot(pool):
            for blk in seg.get("blocks", ()):
                if str(blk.get("state", "")).startswith("active"):
                    return True
        return False
    except Exception:  # noqa: BLE001 -- cannot tell: leave it to the exit hook's leak
        return True


def shutdown(why: str = "process exit") -> str:
    """formhp-kernrest-1031: the process is ending -- give the kept pools back by the run-time give-back (:func:`release`) while the
    CUDA context lives (the exit hook synchronised first). Only when no pass is in flight and no kept pool holds a live block; a pool
    that does is left for the exit hook's leak-on-purpose (its destructor must not run in the interpreter teardown). Returns a short
    status text for the exit line."""
    with _LOCK:
        if _PASS["active"]:
            return "pass in flight: left to the leak"
        pools = list(_KEPT.values())
    _release_stage_buffers("process exit")  # formhp-stagepersist-1103: a persistent staging buffer in the kept pool is a live block
    if not pools:
        return "no kept pools"
    if any(_pool_has_live_blocks(p) for p in pools):
        return "live blocks: left to the leak"
    n = release(why)
    return f"released {n / 2**20:.0f} MiB"


_pool_exit.register_orderly("formhp_pfpool", shutdown)
_pool_exit.install()


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-outtrace-1101 OUTSIDE TRACE (instrument, log lines only; FLLIPER_FORMHP_PFPOOL_OUTSIDE_TRACE, default ON)
# ---------------------------------------------------------------------------------------------------------------------------
#: the outside term of a pool pass (peak - start - pool growth - side books) is bimodal (0-716 or 1344-1960 MiB NVFP4 at one width,
#: _OUT_FORM) and unexplained. Reserved bytes grow only by cudaMalloc (or by pages mapped into an expandable segment), so torch's allocator
#: history restricted to those (no stacks, a few dozen entries a pass) names the stream that grew the card beside the pool, and when. Streams are named
#: by their creator (file:line + thread, :func:`install_stream_names`), the pass's own stream "pass"; the wavefront's baton hand-offs
#: (formhp_pf_overlap.Wavefront) say which range ran when an outside segment was cut.
OUTTRACE_MIN_ROWS = 2048
OUTTRACE_MAX_ENTRIES = 8192
OUTTRACE_MAX_BATONS = 4096
#: qwen-1224: every pass of a boot's first OUTTRACE_FIRST, every pass that begins with an empty pool, one in OUTTRACE_EVERY of the others -- the history is read block by block at the next width decision, 7 ms
#: of the scheduler's thread between two passes of a prompt (start 15c), and inside a kept pool of the right width hardly a pass cuts a segment (3 .. 6 in 41 .. 128). The bytes themselves are measured behind
#: EVERY pass, without the history (:func:`note_outside`); where they stand more than OUTTRACE_OVER above the price the next OUTTRACE_AFTER passes are traced, to say whose they are (6 of start 15c's 277 passes).
#: nemochonk-1224, the same found on the 95B (200k prompt, 24.12.2026: 1.3 .. 6.9 of 47 .. 74 ms of a pause, FORMHP-PFGAP-WHERE): ``FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY`` (16; 1 = every pass, as before)
OUTTRACE_FIRST, OUTTRACE_EVERY, OUTTRACE_OVER, OUTTRACE_AFTER = 8, 16, 64 * 2**20, 2
_OT_SEEN = {"passes": 0, "asked": 0}


def _ot_due(fresh: bool) -> bool:
    """Is this pass traced (see above)."""
    _OT_SEEN["passes"] += 1
    n, asked = _OT_SEEN["passes"], _OT_SEEN["asked"]
    _OT_SEEN["asked"] = max(0, asked - 1)
    return bool(fresh) or asked > 0 or n <= OUTTRACE_FIRST or n % max(1, _env_int("FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY", OUTTRACE_EVERY)) == 0
_OT: Dict[str, Any] = {"on": False, "dead": False, "id": 0, "rows": 0, "t0_ns": 0, "t_end_ns": 0, "stream": 0, "batons": [],
                       "res_start": 0}
#: CUDA stream handle -> its creator ("formhp_cold_stream.py:521 <thread>"), filled by the wrapped torch.cuda.Stream.__new__
_STREAM_NAMES: Dict[int, str] = {}


def outside_trace_on() -> bool:
    """formhp-outtrace-1101 ``FLLIPER_FORMHP_PFPOOL_OUTSIDE_TRACE`` (default ON; 0 = no allocator history, no OUTTRACE line)."""
    return _env_on("FLLIPER_FORMHP_PFPOOL_OUTSIDE_TRACE", True)


def _creator() -> str:
    """The first frame outside torch that created a stream: ``file.py:line func`` + the creating thread's name."""
    import sys

    f = sys._getframe(2)
    while f is not None and ("/torch/" in f.f_code.co_filename or f.f_code.co_filename.endswith(("formhp_pfpool.py", "formhp_stream_reserve.py"))):
        f = f.f_back
    where = "?" if f is None else f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} {f.f_code.co_name}"
    return f"{where} <{threading.current_thread().name}>"


def install_stream_names() -> bool:
    """formhp-outtrace-1101: wrap ``torch.cuda.Stream.__new__`` once so every stream made from now on is named by its creator (streams are
    made rarely; the wrapper costs one frame walk each). True when installed (now or before)."""
    try:
        import torch

        S = torch.cuda.Stream
        if getattr(S, "_formhp_named", False):
            return True
        orig = S.__new__

        def __new__(cls, *a: Any, **k: Any) -> Any:
            s = orig(cls, *a, **k)
            try:
                h = int(s.cuda_stream)
                if h not in _STREAM_NAMES:   # nemochonk-1222: ``torch.cuda.current_stream()`` comes through here many times a round -- a named stream needs no frame walk
                    _STREAM_NAMES[h] = _creator()
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            return s

        S.__new__ = staticmethod(__new__)  # type: ignore[method-assign]
        S._formhp_named = True  # type: ignore[attr-defined]
        return True
    except Exception:  # noqa: BLE001 -- no torch / no CUDA: unnamed streams (hex)
        return False


def name_stream(handle: int, label: str) -> None:
    """formhp-outtrace-1101: name a stream explicitly (overrides the creator)."""
    try:
        _STREAM_NAMES[int(handle)] = str(label)
    except (TypeError, ValueError):
        pass


def stream_label(handle: int, pass_stream: int = 0) -> str:
    h = int(handle or 0)
    if pass_stream and h == int(pass_stream):
        return "pass"
    if h == 0:
        return "default"
    return _STREAM_NAMES.get(h, hex(h))


#: formhp-swapbook-1102: streams whose card bytes CHUNK-FIT books on their own (a side book), by kind: the swap cascade's staging
#: worker and lane streams ("swap"). Their segment growth inside a traced pass is that side book's MEASUREMENT (:func:`note_outside`
#: records it; the book alone takes them out of the outside).
_SIDE_STREAMS: Dict[int, str] = {}
#: the swap streams' segment bytes at the peak of the last traced pass (``swap``, -1 = none yet) and its pass id -- the check of the swap
#: book against what ran (the book itself is CHUNK-FIT's: formhp_chunk_fit.pass_swap_book)
_SIDE_GROWTH: Dict[str, Any] = {"swap": -1, "pass_id": 0}


def register_side_stream(handle: int, kind: str = "swap") -> None:
    """formhp-swapbook-1102: a stream whose bytes are side-booked (the swap cascade registers its staging / lane streams)."""
    try:
        h = int(handle or 0)
    except (TypeError, ValueError):
        return
    if h:
        _SIDE_STREAMS[h] = str(kind)


def side_growth_at_peak(analysis: Optional[Dict[str, Any]], kind: str = "swap") -> Optional[int]:
    """formhp-swapbook-1102 (pure): the segment bytes the registered side streams of ``kind`` held, net of the pass start, at the
    traced peak of the segment sum (the moment the reserved peak was cut; :func:`analyze_trace`'s ``at_peak``), >= 0. None without an
    analysis. ds41-1229: pages mapped into expandable segments are not in it (``at_peak_cut``), as before the trace knew them: what comes out here is
    more than a word in a line, the exchange's room is booked by it (formhp_swap_cascade.note_stage_seen)."""
    if analysis is None:
        return None
    at = analysis.get("at_peak_cut", analysis.get("at_peak")) or {}
    return max(0, sum(int(v) for s, v in at.items() if _SIDE_STREAMS.get(int(s)) == kind))


def _swap_pass_cap_on() -> bool:
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        return bool(SC.pass_cap_on())
    except Exception:  # noqa: BLE001 -- no cascade: nothing staged, nothing capped
        return False


def _ot_start(rows: int) -> None:
    """A pool pass of ``rows`` rows begins (after its empty): record cudaMalloc / cudaFree from here (history cleared)."""
    if not outside_trace_on() or _OT["dead"] or int(rows) < OUTTRACE_MIN_ROWS or _capturing():
        return
    try:
        import time

        import torch

        install_stream_names()
        torch.cuda.memory._record_memory_history(enabled="all", context=None, stacks="python", max_entries=OUTTRACE_MAX_ENTRIES,
                                                 clear_history=True,
                                                 skip_actions=["alloc", "free_requested", "free_completed", "snapshot"])
        _OT.update(on=True, rows=int(rows), t0_ns=time.time_ns(), t_end_ns=0, stream=0, batons=[], id=0,
                   res_start=int(torch.cuda.memory_reserved()))
    except Exception as exc:  # noqa: BLE001 -- the instrument is off for the boot, named once
        _OT["dead"] = True
        _say_once("outtrace", "%s OUTTRACE off for this boot (%s: %s)", MARK, type(exc).__name__, exc)


def _ot_abort() -> None:
    _OT["on"] = False
    try:
        import torch

        torch.cuda.memory._record_memory_history(enabled=None)
    except Exception:  # noqa: BLE001
        pass


def note_baton(r: int) -> None:
    """formhp_pf_overlap.Wavefront: range ``r`` got the baton (during a traced pass only)."""
    if _OT["on"] and not _OT["t_end_ns"] and len(_OT["batons"]) < OUTTRACE_MAX_BATONS:
        import time

        _OT["batons"].append((time.time_ns(), int(r)))


def _ot_pass_end(stream: int, pass_id: int) -> None:
    if _OT["on"] and not _OT["t_end_ns"]:
        import time

        _OT.update(t_end_ns=time.time_ns(), stream=int(stream or _OT.get("stream", 0) or 0), id=int(pass_id))


#: what the allocator's history calls the card's memory coming and going, +1 / -1: whole segments, and the pages of expandable ones (ds41-1229: a server that runs with those cuts no whole segment, and the trace of every
#: pass said "segment_events=0")
_OT_CUT = {"segment_alloc": 1, "segment_free": -1}
_OT_PAGES = {"segment_map": 1, "segment_unmap": -1}


def _net_at_peak(events: List[tuple]) -> Dict[int, int]:
    """Pure: stream -> bytes net of the pass start at the moment their sum is highest. ``events`` = (time, sign, stream, bytes, ..) in order."""
    cur, peak, net, at = 0, 0, {}, {}
    for _t, sign, s, n, *_ in events:
        cur += sign * n
        net[s] = net.get(s, 0) + sign * n
        if cur > peak:
            peak, at = cur, dict(net)
    return at


def _pool_names(segments: Any) -> Callable[[int], str]:
    """address -> whose pool those pages are: ``pass pool`` (a kept one), ``general``, ``graph a.b`` (a private one), ``gone`` (given back since). By the allocator's own list, read with the history."""
    kept = set()
    for p in list(_KEPT.values()):
        try:
            kept.add(tuple(int(x) for x in p.id))
        except Exception:  # noqa: BLE001 -- a pool that does not say its number: its pages are a private pool's then
            pass
    rows = []
    for seg in segments or ():
        pid = tuple(int(x) for x in (seg.get("segment_pool_id") or (0, 0)))
        a = int(seg.get("address", 0) or 0)
        rows.append((a, a + int(seg.get("total_size", 0) or 0), "general" if pid == (0, 0) else "pass pool" if pid in kept else "graph " + ".".join(map(str, pid))))
    rows.sort()
    starts = [x[0] for x in rows]

    def name(addr: int) -> str:
        i = bisect.bisect_right(starts, int(addr)) - 1
        return rows[i][2] if i >= 0 and int(addr) < rows[i][1] else "gone"

    return name


def analyze_trace(entries: List[Dict[str, Any]], t0_us: int, t_end_us: int, pass_stream: int, batons: List[tuple], pool_of: Optional[Callable[[int], str]] = None) -> Dict[str, Any]:
    """formhp-outtrace-1101 (pure): the segment events of one traced pass window -> per stream (alloc / free bytes, count, first / last ms
    after the pass start, outside allocs by the range that held the baton or ``after`` the pass), the running sum's peak (ms, in or after
    the pass, every stream's net at that moment) and the baton hold time per range. ``pool_of`` (:func:`_pool_names`): the net at the peak by
    stream AND pool, too -- what the pass's own stream takes beside its pool is no other stream's."""
    ev = []
    ooms = 0
    for e in entries or ():
        a = e.get("action")
        t = int(e.get("time_us", 0) or 0)
        if t and t < int(t0_us) - 1000:
            continue
        if a == "oom":
            ooms += 1
            continue
        if a in _OT_CUT or a in _OT_PAGES:
            ev.append((t, _OT_CUT.get(a) or _OT_PAGES[a], int(e.get("stream", 0) or 0), int(e.get("size", 0) or 0), int(e.get("addr", 0) or 0), a in _OT_CUT))
    ev.sort(key=lambda x: x[0])
    bt = sorted((int(tn) // 1000, int(r)) for tn, r in (batons or ()))

    def range_at(t: int) -> str:
        if t_end_us and t > int(t_end_us):
            return "after"
        r = None
        for tb, rb in bt:
            if tb > t:
                break
            r = rb
        return "-" if r is None else str(r)

    streams: Dict[int, Dict[str, Any]] = {}
    cur, peak, t_peak = 0, 0, 0
    net: Dict[int, int] = {}
    at_peak: Dict[int, int] = {}
    pools: Dict[tuple, int] = {}
    pools_at_peak: Dict[tuple, int] = {}
    for t, sign, s, n, addr, _cut in ev:
        d = streams.setdefault(s, {"alloc": 0, "free": 0, "n": 0, "first": None, "last": None, "by": {}})
        rel = max(0, t - int(t0_us)) // 1000 if t else -1
        d["n"] += 1
        d["first"] = rel if d["first"] is None else d["first"]
        d["last"] = rel
        if pool_of is not None:
            k2 = (s, pool_of(addr))
            pools[k2] = pools.get(k2, 0) + sign * n
        if sign > 0:
            d["alloc"] += n
            cur += n
            net[s] = net.get(s, 0) + n
            if s != int(pass_stream):
                k = range_at(t)
                d["by"][k] = d["by"].get(k, 0) + n
            if cur > peak:
                peak, t_peak, at_peak, pools_at_peak = cur, rel, dict(net), dict(pools)
        else:
            d["free"] += n
            cur -= n
            net[s] = net.get(s, 0) - n
    hold: Dict[int, int] = {}
    end = int(t_end_us) if t_end_us else (bt[-1][0] if bt else 0)
    for (tb, rb), nxt in zip(bt, bt[1:] + [(end, -1)]):
        hold[rb] = hold.get(rb, 0) + max(0, int(nxt[0]) - int(tb)) // 1000
    outside = sum(v for s, v in net.items() if s != int(pass_stream))
    return {"streams": streams, "peak": peak, "t_peak_ms": t_peak, "at_peak": at_peak, "at_peak_cut": _net_at_peak([e for e in ev if e[5]]), "pools_at_peak": pools_at_peak, "outside_net": outside,
            "pass_net": net.get(int(pass_stream), 0), "in_pass": (not t_end_us) or (t_peak * 1000 + int(t0_us) <= int(t_end_us)),
            "pass_ms": max(0, int(t_end_us) - int(t0_us)) // 1000 if t_end_us else -1, "events": len(ev), "ooms": ooms,
            "batons": len(bt), "hold_ms": hold}


def outside_trace_text(a: Dict[str, Any], pass_stream: int, pass_id: int, rows: int, measured_outside: Optional[int]) -> str:
    """The FORMHP-PFPOOL OUTTRACE line of :func:`analyze_trace`'s result."""
    M = 2**20

    def lab(s: int) -> str:
        return stream_label(s, pass_stream)

    at = ",".join(f"{lab(s)}:{v // M:+d}" for s, v in sorted(a["at_peak"].items(), key=lambda kv: -abs(kv[1])) if v)
    where = ",".join(f"{lab(s)} in {p}:{v // M:+d}" for (s, p), v in sorted((a.get("pools_at_peak") or {}).items(), key=lambda kv: -abs(kv[1])) if v)
    parts = []
    for s, d in sorted(a["streams"].items(), key=lambda kv: -kv[1]["alloc"]):
        by = ",".join(f"{k}:{v // M}" for k, v in sorted(d["by"].items()))
        parts.append(f"{lab(s)} +{d['alloc'] // M}/-{d['free'] // M} n={d['n']} @{d['first']}..{d['last']}ms" + (f" by_range={{{by}}}" if by else ""))
    hold = ",".join(f"{r}:{ms}" for r, ms in sorted(a["hold_ms"].items()))
    meas = "-" if measured_outside is None else str(int(measured_outside) >> 20)
    return (f"{MARK} OUTTRACE id={int(pass_id)} rows={int(rows)} pass_ms={a['pass_ms']} segment_events={a['events']} "
            f"pass_stream_net_mib={a['pass_net'] // M} outside_net_mib={a['outside_net'] // M} measured_outside_mib={meas} "
            f"peak_cum_mib={a['peak'] // M} peak_at_ms={a['t_peak_ms']} ({'in the pass' if a['in_pass'] else 'after the pass'}) "
            f"at_peak={{{at}}} pools_at_peak={{{where}}} streams=[{'; '.join(parts)}] batons={a['batons']} hold_ms={{{hold}}} ooms={a['ooms']} "
            f"(cudaMalloc/cudaFree, and pages mapped into / out of expandable segments, per stream from the pass start to its outside reading; by_range = the wavefront range that held the "
            f"baton when an outside segment was cut, 'after' = after the pass; formhp-outtrace-1101)")


def beside_names(pass_id: int) -> str:
    """ds41-1229: who took the card's memory beside the pool of pass ``pass_id``, by its trace (:func:`analyze_trace`): stream, pool and MiB, the largest first."""
    a = _OT.get("analysis")
    if a is None or int(_OT.get("id", 0) or 0) != int(pass_id):
        return "not traced"
    who = sorted(((v, s, p) for (s, p), v in (a.get("pools_at_peak") or {}).items() if p != "pass pool" and v >= 2**20), reverse=True)
    return ", ".join(f"{stream_label(s, int(_OT.get('stream', 0) or 0))} in {p} {v >> 20} MiB" for v, s, p in who[:4]) or "nobody the trace knows"


def _ot_analysis() -> Optional[Dict[str, Any]]:
    """formhp-swapbook-1102: the traced pass's analysis, ONCE -- snapshot the history, stop recording (None when no pass is traced or the
    instrument failed: then it is off for the boot, named once). :func:`note_outside` takes the side streams out of the outside with it
    and hands it on to :func:`outside_trace_finish`."""
    if not _OT["on"]:
        return None
    _OT["on"] = False
    try:
        import torch

        snap = torch.cuda.memory._snapshot()
        torch.cuda.memory._record_memory_history(enabled=None)
        dev = int(torch.cuda.current_device())
        traces = snap.get("device_traces") or []
        entries = traces[dev] if dev < len(traces) else []
        a = analyze_trace(entries, int(_OT["t0_ns"]) // 1000, int(_OT["t_end_ns"]) // 1000, int(_OT["stream"]), list(_OT["batons"]), _pool_names(snap.get("segments")))
        _OT["analysis"] = a
        return a
    except Exception as exc:  # noqa: BLE001 -- the instrument is off for the boot, named once
        _OT["dead"] = True
        _say_once("outtrace_end", "%s OUTTRACE off for this boot (%s: %s)", MARK, type(exc).__name__, exc)
        try:
            import torch

            torch.cuda.memory._record_memory_history(enabled=None)
        except Exception:  # noqa: BLE001
            pass
        return None


def outside_trace_finish(measured_outside: Optional[int], analysis: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """CHUNK-FIT's outside reading of the traced pass (:func:`note_outside`): the analysis (taken by :func:`_ot_analysis`, or here when
    the caller did not), the OUTTRACE line."""
    a = analysis if analysis is not None else _ot_analysis()
    if a is None:
        return None
    try:
        import time

        txt = outside_trace_text(a, int(_OT["stream"]), int(_OT["id"]), int(_OT["rows"]), measured_outside)
        STATS["outtraces"] = int(STATS.get("outtraces", 0)) + 1
        STATS["outtrace_ms"] = (time.time_ns() - int(_OT["t_end_ns"] or _OT["t0_ns"])) / 1e6
        logger.info(txt)
        return txt
    except Exception as exc:  # noqa: BLE001 -- the instrument is off for the boot, named once
        _OT["dead"] = True
        _say_once("outtrace_end", "%s OUTTRACE off for this boot (%s: %s)", MARK, type(exc).__name__, exc)
        try:
            import torch

            torch.cuda.memory._record_memory_history(enabled=None)
        except Exception:  # noqa: BLE001
            pass
        return None
