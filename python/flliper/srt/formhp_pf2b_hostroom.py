"""formhp-pf2b-hostroom-1122 -- plan step 2 (plan 0a item 6: the 5090 takes working memory
by its measured need): the 5090's working memory in a layer-bound PF2b episode is what ITS block of a stage pass was measured to take -- not the
room of today's prefill.

MEASURED FIRST (boot Z1B76 dcc9de0117 with FLLIPER_FORMHP_PF2B_DENSE_FREE=0, D log ..._1122_201243, episode 1, 20 passes / 27 blocks,
42880 tokens, 120 tok/s, answer right):
* a 5090 block (layers 0-29, <= 2048 rows) takes 180-535 MiB allocated ("FORMHP-PFPOOL PASS ... rows=448..1920 ... alloc_peak_mib=180..535"), its pass pool
  stands at 562-628 MiB, 102-310 MiB more are taken outside the pool ("outside_gross_mib").
* the household is asked for 9.9-11.7 GiB at every pass start ("FORMHP-VRAMHAUS card=0 ev=pass_start consumer=chunk-room need=10304(measured) rows=7296 ...
  nachher={room:8382,...,experts:7854}") = today's price of a 5120-7296-row chunk of the WHOLE model (3.6-5.3 GiB) + 6450 MiB "PF2b extra". That extra is
  the planner's figure of the multi-sender form (formhp_pf2b_stages.vram: "The 5090 takes every swapped MiB ... into the room its own micro-batch leaves");
  layer-bound nothing of it arrives ("FORMHP-PF2B-LAYERBOUND SWITCH place ... no table changed; the rows' own experts come back at the episode's end").
* so 8.4-9.9 GiB of the 5090's expert rows stand vacated over the whole episode (ROOM_ALIAS: lent rows stay mapped, the pass pool rides them --
  "FORMHP-VRAMLEDGER UNBOOKED ... delta=+8039 ... open scopes={chunk room lent (held) 9906, kept pass pool 562}"), the card holds 2179-2371 experts instead
  of 5443, 1374 of them of its own 30 layers ("HOST-CENSUS layers=30 [0..29] experts=15360 resident=1374 (9 %) ... streamed per pass at most 13986
  experts = 36.0 GiB") -- every block streams the rest again: 11.1-13.8 s per pass whether it has 448 or 1920 rows.

WHAT THIS MODULE DOES: it keeps the measured need of the 5090's block (this boot's stage passes: the pass pool's bytes after the block + the bytes the
pass took outside its pool) and answers the chunk room's household ask with it while a layer-bound episode is READY (formhp_chunk_fit.ChunkFit.
_haus_need_raw). The household then gives the surplus of the standing room back to the expert rows by its own rule ("surplus ... back"); nothing is
decided here. Before the first block of a boot is measured the ask is today's (the first pass of the first episode); a width beyond the widest measured
block is priced proportionally to its rows (no slope is assumed below the measured peak).

``FLLIPER_FORMHP_PF2B_HOST_ROOM=0`` = today's sizing (the room of today's prefill + the planner's host extra).

(52b) AFTER THE FIRST DEVICE RUN (Z1B78 dab1a313c4, D log ..._1122_211109, episode 1, answer right, 7 passes / 28 blocks, 44533 tokens,
127 tok/s): the planner's extra was gone ("BOOK ... now 176 MiB"), the household's target was "room 9144->762 (-8382)" -- and the room STOOD at 8.9 GiB:
"FORMHP-KVELASTIC ROOM-ALIAS alias busy: live pool blocks -- the map-up to 95 rows asks again", "partial give-back: 2 of 12 owed rows go back now". The pass
pool kept from the passes of today's path BEFORE the READY (2344 MiB, sized for their 6-7k rows) served every block ("PFPOOL PASS ... pool_start_mib=2344
pool_after_mib=2344 ... dropped=0 ... alloc_peak_mib=388") and held the lent rows; my measure read that pool as the block's need (2832 MiB). Three changes:
* the READY asks formhp_pfpool for a DROP of the kept pass pool before the first block (``request_drop``: the block cuts a fresh pool of its own size; the
  executor names it) -- the lent rows the old pool lived in are free to map back;
* the measure is the BLOCK's: its allocated peak over its start (the pool pass's own watch, x ALLOC_OVER for the allocator's reserve) and the pool bytes only
  of a pool that was cut FRESH in this episode;
* a pass of a READY episode takes WHOLE blocks (``whole_block_rows``): the 6336-row passes of that run were 3 x 2048 + a 192-row block that streamed the
  5090's absent experts once more -- "streamed ... experts=322113 (11504 per block) gib=829.4 ... ms=343559 (12270 per block)" of 351927 ms: the episode's
  time IS the stream, per block, whatever the block's rows."""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-HOSTROOM"
ENV = "FLLIPER_FORMHP_PF2B_HOST_ROOM"
MIB = 1 << 20
#: on top of the measured peak: a share (allocator rounding of a pass that is not the measured one) + a fixed step (one more small segment)
MARGIN_FRAC = 0.125
MARGIN_MIB = 64.0
#: reserved over allocated of a block's pool: Z1B77 "pool_after_mib=562 ... alloc_peak_mib=420" (1.34), the fresh first block 704 / 606 (1.16)
ALLOC_OVER = 1.34
#: (173) a block whose allocated peak lies this much above the measure so far is named (PEAK-BLOCK)
PEAK_SAY_MIB = 128
WHOLE_ENV = "FLLIPER_FORMHP_PF2B_WHOLE_BLOCKS"
#: (52c) the episode's room reshape: at most this many room decisions try it (each releases the kept pass pool: a block re-cuts ~0.7 GiB)
RESHAPE_TRIES = 3
RESHAPE_ENV = "FLLIPER_FORMHP_PF2B_ROOM_RESHAPE"

#: ``calls`` (117b): the blocks per host call of THIS episode, fixed at its READY (1 while the boot had measured no block then)
_LIVE: Dict[str, int] = {"episode": 0, "width": 0, "calls": 1}
_BLOCK: Dict[str, int] = {"depth": 0}
_M: Dict[str, Any] = {"rows": 0, "pool": 0, "alloc": 0, "outside": 0, "blocks": 0, "ids": set()}
_EP: Dict[str, Any] = {"asks": 0, "blocks": 0, "need": 0, "today": 0, "extra": 0, "said": None, "fresh": False, "cut": 0, "reshape": 0, "reshape_from": 0,
                       "reshape_want": 0, "pool_released": 0}


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def reset_for_tests() -> None:
    _LAST["sized"] = 0
    _LIVE.update(episode=0, width=0, calls=1)
    _EP.update(ran=False, ran_need=0)          # (219) nothing of this episode is the next one's
    _BLOCK["depth"] = 0
    _M.update(rows=0, pool=0, alloc=0, outside=0, blocks=0, ids=set())
    _M.pop("narrowed", None)
    _NARROW["why"] = ""
    _EXTRA_DONE.update(episode=0, bytes=0)
    _EP.update(asks=0, blocks=0, need=0, today=0, extra=0, said=None, fresh=False, cut=0, reshape=0, reshape_from=0, reshape_want=0, pool_released=0, wide=0, wide_rows=0,
               tail=0, last_kept=0, auto_pieces=0, ran=False, ran_need=0, ran_passes=0)


def reshape_on() -> bool:
    """DEFAULT OFF since (52e) -- the reshape of (52c) is NOT SAFE as built and crashed the server. Z1B82 (a985aa6cb0): "CHUNK-ROOM host expert slots
    give 6414 MiB (was 9216) ... pays 2802 of 8084 MiB" with the kept pass pool released for it; the next pass cut a fresh pool and ran ("PFPOOL PASS id=8 ...
    pool_start_mib=560"); "KVELASTIC shrink slots_per_layer=83->106" (the map-up commits on the map thread at a later round boundary);
    "NVRM: Xid (PCI:0000:15:00): 13 ... MMU Fault" (480 lines) "Fatal Python error: Aborted". The room of a prefill is given back by the existing
    machinery only when no pass can still work in it (prefill-done / decode-protect: the pool released, an event recorded, the side thread waits for it) or
    while the alias latch stands ("alias busy: live pool blocks" refuses the map-up) -- releasing the pool BETWEEN the passes of a running stage pipeline
    opened that latch while the next pass allocates again and the pipeline's queued work still runs. Z1B81 did not crash only because the stream block (then
    still inside the first pass pool) kept the latch closed. Before this is switched on again the give-back has to happen where nothing of the episode works
    in the room yet (the episode's start, before the first block) and be committed before the first block allocates. 1 = the unsafe form (device tests only)."""
    return str(os.environ.get(RESHAPE_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def reshape_want(held: int, extra: int = 0, step: int = 0) -> Optional[int]:
    """(52c) The room the 5090's block needs (its measured need, ``need_bytes`` at the episode's width, + ``extra``) while the standing room ``held`` is more
    than ``step`` above it -- at most RESHAPE_TRIES times per episode (counted and named here: every answer is one try of the room's give-back). None: no
    READY layer-bound episode, nothing measured yet (the first blocks of a boot run in today's room), the room is already there, the tries are spent,
    ``FLLIPER_FORMHP_PF2B_ROOM_RESHAPE=0``."""
    if live_width() <= 0 or not reshape_on() or int(_EP["reshape"]) >= RESHAPE_TRIES:
        return None
    nb = need_bytes(live_width())
    if nb is None:
        return None
    want = int(nb[0]) + max(0, int(extra))
    if int(held) <= want + max(0, int(step)):
        return None
    _EP["reshape"] = int(_EP["reshape"]) + 1
    if not _EP["reshape_from"]:
        _EP["reshape_from"] = int(held)
    _EP["reshape_want"] = int(want)
    logger.info("%s episode=%d RESHAPE try %d/%d: the standing room %d MiB goes to the block's %d MiB (the kept pass pool is released first; block %s)", MARK,
                int(_LIVE["episode"]), int(_EP["reshape"]), RESHAPE_TRIES, int(held) >> 20, want >> 20, line_text())
    return want


LAYOUT_ENV = "FLLIPER_FORMHP_PF2B_ROOM_LAYOUT"


def room_layout_line(ex: Any = None, step: int = 2) -> str:
    """formhp-pf2b-hostroom-1123 (57), an INSTRUMENT for the open part of plan step 2 (the 5090's rows do not come back during an episode; the reshape of
    (52c) crashed Z1B82): how the lent room lies above the mapped rows at this moment, from the bottom -- which levels are HELD (the alias' cells: still
    mapped, they come back at no driver cost) and which are PLAIN unmaps (they need driver-free bytes). Read, not inferred: per level the bytes Plan(level)
    maps beyond the rows of now (``arena.mapped``) and what of them the hold already covers (``arena.alias_returning_bytes``), every ``step``-th level.
    One line; never raises. ``FLLIPER_FORMHP_PF2B_ROOM_LAYOUT=0`` = no reading (it costs the walk of every allocation's plan per sampled level)."""
    if str(os.environ.get(LAYOUT_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return "off"
    try:
        t0 = __import__("time").perf_counter()
        if ex is None:
            from flliper.srt import formhp_kv_elastic as _ke

            ex = _ke.installed()
        if ex is None:
            return "no elastic arena installed"
        arena = ex.arena
        k = int(ex.k)
        top = int(getattr(arena, "k_top", getattr(arena, "slots_boot", 0)))
        held_fn = getattr(arena, "alias_returning_bytes", None)
        held_all = int(arena.alias_held_bytes()) if callable(getattr(arena, "alias_held_bytes", None)) else 0
        base = int(arena.mapped(k))
        runs: List[List[Any]] = []          # [kind, first level, last level, plain bytes, held bytes]
        prev_m, prev_h, lv = base, 0, k
        step = max(1, int(step))
        while lv < top:
            nxt = min(top, lv + step)
            m = int(arena.mapped(nxt))
            h = int(held_fn(nxt)) if (callable(held_fn) and held_all > 0) else 0
            cost, got = max(0, m - prev_m), max(0, h - prev_h)
            kind = "held" if cost > 0 and got * 2 >= cost else "plain"
            if runs and runs[-1][0] == kind:
                runs[-1][2] = nxt
                runs[-1][3] += max(0, cost - got)
                runs[-1][4] += got
            else:
                runs.append([kind, lv + 1, nxt, max(0, cost - got), got])
            prev_m, prev_h, lv = m, h, nxt
        parts = ", ".join(f"levels {a}-{b} {kind} (plain {p_ >> 20} MiB, held {h_ >> 20} MiB)" for kind, a, b, p_, h_ in runs) or "nothing lent"
        return (f"k={k} top={top} room={int(getattr(ex, 'transient', 0)) >> 20} MiB alias_held={held_all >> 20} MiB | from the bottom: {parts} "
                f"[{(__import__('time').perf_counter() - t0) * 1e3:.0f} ms]")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f"unreadable ({type(exc).__name__}: {str(exc)[:100]})"


def note_pool_release(nbytes: int) -> None:
    _EP["pool_released"] = int(_EP["pool_released"]) + max(0, int(nbytes))


def whole_blocks_on() -> bool:
    return str(os.environ.get(WHOLE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def whole_block_rows(decided: int, first_rem: Any) -> int:
    """The rows a pass of a READY layer-bound episode TAKES: whole blocks of the episode's width. A pass of 3 x 2048 + 192 rows makes the 5090 stream the
    absent experts of its 30 layers a fourth time for 192 rows (Z1B78: 8.4-10.3 s each, 7 of 28 blocks); the 192 rows ride in the next pass instead. Fewer
    rows than decided -- never an unbooked byte. Unchanged: no such episode, the switch off, a pass below one block, the request's LAST pass (its tail has to
    be computed anyway), an unknown rest."""
    w = live_width()
    d = int(decided)
    if w <= 0 or d < w or d % w == 0 or not whole_blocks_on() or first_rem is None:
        return d
    try:
        rem = int(first_rem)
    except (TypeError, ValueError):
        return d
    if rem <= d:
        return d
    cut = (d // w) * w
    _EP["cut"] = int(_EP["cut"]) + 1
    return int(cut)


WIDE_ENV = "FLLIPER_FORMHP_PF2B_WIDE_PASS"
#: formhp-pf2b-pipeline-1123 (76): the PIECE -- what the 5090 computes layer by layer and hands to the next card before it starts the next one
PIECE_ENV = "FLLIPER_FORMHP_PF2B_PIECE_ROWS"
PIECES_ENV = "FLLIPER_FORMHP_PF2B_PASS_PIECES"
#: formhp-pf2b-go64-1126 (272): the blocks ONE stage pass carries at most. 64 = the V100 stage's metadata ring
#: (formhp_pf2b_compute_1cat.PF_MAX_BLOCKS). It was 40 with the comment "22 cells a block + 2 of the control channel's 1024" -- but the
#: channel a Form B host boots with has 8192 cells (formhp_construct.exchange_kw_for raises EXCHANGE_KW's 1024 to
#: formhp_kv_elastic.MAX_CELLS when the KV elastic is armed; a room lend's record alone is 2072-2340 cells): 40 was never the channel's
#: bound. Where a boot's channel IS smaller, :func:`note_channel_cells` holds the pass to what its GO carries.
#: formhp-pf2b-go128-1129 (339): 128 -- a request of up to 262 144 rows (the stage's fixed prefix) is ONE stage pass. 64 was "the V100 stage's
#: metadata ring"; that ring is taken modulo by a running counter and waits for an image's last copy (formhp_pf2b_compute_1cat.Meta.slot_img),
#: an image is 0.11 MiB -- it is 128 now as well, so it still holds a whole pass. See :func:`go_blocks_max`.
GO_BLOCKS_MAX = 128
#: what one pass carried from (272) to (339) -- ``FLLIPER_FORMHP_PF2B_PASS_BLOCKS_MAX=64`` is that form
GO_BLOCKS_272 = 64
#: what one pass carried before (272) -- ``FLLIPER_FORMHP_PF2B_PASS_BLOCKS_MAX=40`` is that form
GO_BLOCKS_BEFORE = 40
PASS_BLOCKS_MAX_ENV = "FLLIPER_FORMHP_PF2B_PASS_BLOCKS_MAX"
#: a GO record: its head cell + GO_BLOCK_CELLS a block (formhp_pf2b_order.BLOCK_CELLS) + a logit cell a request (at most GO_LOGIT_CELLS)
GO_BLOCK_CELLS = 22
GO_LOGIT_CELLS = 16
_CHAN: Dict[str, int] = {"cells": 0}


def note_channel_cells(cells: Any) -> int:
    """(272) The control channel's capacity as the executor reads it at an episode's READY (``HostControl.layout.max_cells``; 0 / None =
    unknown: no bound from here). -> the blocks a GO of that channel carries (0 = unknown)."""
    try:
        n = int(cells or 0)
    except (TypeError, ValueError):
        n = 0
    _CHAN["cells"] = max(0, n)
    return go_channel_blocks()


def go_channel_blocks() -> int:
    n = int(_CHAN.get("cells", 0) or 0)
    return max(1, (n - 1 - GO_LOGIT_CELLS) // GO_BLOCK_CELLS) if n > 0 else 0


def go_blocks_max() -> int:
    """formhp-pf2b-go64-1126 (272): the blocks ONE stage pass carries at most -- ``FLLIPER_FORMHP_PF2B_PASS_BLOCKS_MAX`` (default 64; read at every
    seam: the switch file), never above ``GO_BLOCKS_MAX``, never above what this boot's control channel carries in one GO
    (:func:`note_channel_cells`), never below one piece's 8 while the channel allows it.

    Why wider: every stage pass begins with the 5090's first piece -- its layers' experts over the bus, 1.7-1.9 s in which the stage cards stand.
    Z1D62 (4b1a4df8cc), 206k tokens, five cards: 40 + 40 + 19 blocks = 34.55 s, 13 + 40 + 40 + 6 = 36.97 s; inside a pass the chain
    runs at the 3080s' 269 ms a block, a pass of 40 blocks takes 12.6 s = 315 ms a block. 125k (59 blocks) is ONE pass at 64, 206k (99) two.

    formhp-pf2b-go128-1129 (339): default 128. Z1D93 / Z1D95 (9b54616ec3 / fa993bc8fa), cut 28 | 1 | 8 | 3 | 8, 12-block pieces, 206 478 tokens =
    60 + 39 blocks: "PFPAUSE ... rows=122880 ... " planned 4.2 s after the request, "rows=79488 prev_rows=122880 cycle_ms=18970" (60 blocks in
    17 s), "rows=14 prev_rows=79488 cycle_ms=15390" -- the 39 blocks of the second pass, its end and the put-back in 15.4 s, 12.3-13.3 s of it the
    pass: 320-340 ms a block where the chain runs at 216. Every pass pays the 5090's first piece before the chain has anything (12 blocks x 213 ms)
    and the chain's last piece behind the 5090 (12 x 216 ms); two passes pay both twice. What a pass holds on the 5090 does not grow with its
    width ("PDFLIP-VRAM-PEAK ... phase=chunk": peak over start 6474-7160 MiB at 34 blocks, 6589-7278 at 59-60); what does is the parking buffer
    of the draft features in system RAM, 25.6 KB a row (4941 MiB page-locked at 99 blocks; formhp_pf2b_auxpieces).
    ``FLLIPER_FORMHP_PF2B_PASS_BLOCKS_MAX=64`` (the switch file) = two passes, as before."""
    try:
        n = int(float(os.environ.get(PASS_BLOCKS_MAX_ENV, "") or GO_BLOCKS_MAX))
    except ValueError:
        n = GO_BLOCKS_MAX
    n = max(8, min(int(GO_BLOCKS_MAX), n))
    ch = go_channel_blocks()
    return min(n, ch) if ch > 0 else n


def piece_rows() -> int:
    """formhp-pf2b-pipeline-1123 (76): the rows of a PIECE (default 16384: plan 0a "ganze Stuecke (~16k)"). The 5090 lands the experts it does not hold once
    per layer and PIECE; 0 = the whole pass is one piece (the form of (54))."""
    try:
        return max(0, int(float(os.environ.get(PIECE_ENV, "16384") or 16384)))
    except ValueError:
        return 16384


def pass_pieces(cards: int) -> int:
    """The pieces ONE pass (one forward of the scheduler) of the episode may carry. The pipeline's depth is the episode's stage cards
    (piece n on the last card while n + 1 is on the card
    before it and the first card computes the newest) -- ``FLLIPER_FORMHP_PF2B_PASS_PIECES=cards`` asks for exactly that, a number for that many.

    DEFAULT 1 (a pass within the scheduler's cap) since (77): a forward WIDER than the cap is not safe as built. Z1C02 (79a383a9e9), the
    first wide pass, 45 813 rows as pieces [8, 8, 7]: the 5090 computed all three pieces, then "VRAMLEDGER OOM rank=0 ... tried 1120 MiB with 143 MiB free"
    -- the forward's END assembles tensors of ALL its rows (formhp_pf2b_exec._final_logits: ``full`` [T, H] fp32 = 1120 MiB at T = 45 813, one [T, H] per
    DFLASH aux layer, the per-block captures beside them), unbooked and growing with the width; and the abort handed the same 45 813-row batch to today's
    path (HostPassExecutor._abort_pass returns None: the model's forward runs) -- "tried 1432 MiB with 729 MiB free", "Scheduler hit an exception",
    "Fatal Python error: Aborted". Before a pass may exceed the cap: (a) the forward-end need is booked with the household per row and the pass takes only
    the rows that grant covers, (b) an aborted stage pass returns its own (aborted) result instead of falling to today's path. Until then several pieces
    a forward means pieces BELOW the cap (``FLLIPER_FORMHP_PF2B_PIECE_ROWS``)."""
    raw = str(os.environ.get(PIECES_ENV, "") or "").strip().lower()
    if raw in ("", "cards", "auto"):
        # (125) DEFAULT = the episode's cards (the pipeline's depth is the number of cards). What (77) named as missing is there:
        # the forward's END parks its captures in system RAM ((86), _wide_rows_max), a wide forward that cannot be a stage pass is aborted by
        # name instead of falling to today's path (WIDE-REFUSED), a pass of several pieces never takes the request's rest ((90)), the first
        # stage pass is one block ((119)) and the stream's blocks wait for the first wave where today's pool still holds the bytes ((121)).
        # Measured, 72 064 tokens, every answer right (Z1C30 / Z1C36 / Z1C39, 15 requests): 4146-4499 tok/s an episode against 3014-3568
        # without pieces under the same switches, the request 23.5-25.8 s against 25.6-27.7 s. 1 = one piece a pass.
        return max(1, int(cards))
    try:
        return max(1, int(float(raw)))
    except ValueError:
        return max(1, int(cards))


#: formhp-pf2b-piecesrest-1125 (178): with the default piece count a LONG request's passes carry more pieces (default on; 0 = the cards' count)
PIECES_BY_REST_ENV = "FLLIPER_FORMHP_PF2B_PIECES_BY_REST"
#: (the request's rest, in pieces, above which) -> (pieces a pass), the longest first -- the rule up to (272), and still the rule where a pass
#: carries at most GO_BLOCKS_BEFORE blocks (``FLLIPER_FORMHP_PF2B_PASS_BLOCKS_MAX=40``)
PIECES_REST_STEPS = ((8, 5), (4, 4))


def pieces_by_rest_on() -> bool:
    return str(os.environ.get(PIECES_BY_REST_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def pieces_for_rest(pieces: int, first_rem: Any) -> int:
    """formhp-pf2b-piecesrest-1125 (178): the pieces a pass of this episode carries when nobody set a number
    (``FLLIPER_FORMHP_PF2B_PASS_PIECES`` unset / "cards"): the cards' count, 4 while the request's rest at the episode's first wide pass is
    above 4 pieces, 5 above 8 -- decided ONCE per episode (its later passes keep it), never above what one GO carries (GO_BLOCKS_MAX).

    Measured, Z1C81 (ab1c6778b9) Reihe 56, three cards, every answer right: 124 801 tokens with 4 pieces a pass 29.2 / 30.6 / 31.7 / 33.3 s
    against today's 30.8-31.2 s (with the cards' 3 pieces the same request was never below today's); 206 478 tokens with 5 pieces 46.2 s
    against today's 52.2-53.4 s; 72 064 tokens gain nothing from a fourth piece (their rest is three pieces and the tail)."""
    n = int(pieces)
    raw = str(os.environ.get(PIECES_ENV, "") or "").strip().lower()
    if n <= 1 or raw not in ("", "cards", "auto") or not pieces_by_rest_on():
        return n
    w, pz = live_width(), piece_rows()
    if w <= 0 or pz <= 0:
        return n
    got = int(_EP.get("auto_pieces", 0) or 0)
    if got > 0:
        return max(n, got)
    try:
        rem = int(first_rem)
    except (TypeError, ValueError):
        return n
    cap = max(1, (go_blocks_max() * w) // pz)
    if go_blocks_max() > GO_BLOCKS_BEFORE:
        # (272) a rest above 4 pieces goes into as few passes as the GO carries: the pieces its rest has, at most the pass's cap
        if rem > 4 * pz:
            n = max(n, min(-(-rem // pz), cap))
    else:
        for above, k in PIECES_REST_STEPS:
            if rem > int(above) * pz:
                n = max(n, int(k))
                break
    n = max(1, min(n, cap))
    _EP["auto_pieces"] = n
    if n != int(pieces):
        logger.info("%s episode=%d PIECES: %d a pass instead of the cards' %d -- the request's rest is %d rows = %.1f pieces of %d (%s=0 = the "
                    "cards' count; formhp-pf2b-piecesrest-1125)", MARK, int(_LIVE["episode"]), n, int(pieces), rem, rem / float(pz), pz,
                    PIECES_BY_REST_ENV)
    return n


def wide_on() -> bool:
    return str(os.environ.get(WIDE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def episode_pass_rows(decided: int, first_rem: Any, cap: int, alone: bool, pieces: int = 1, rest_ok: bool = False,
                      wide_rows_max: Optional[int] = None) -> int:
    """formhp-pf2b-pieces-1123 (55), plan step 3 ("ganze Stuecke (~16k)"): the rows a pass of a READY, measured layer-bound episode TAKES.

    CHUNK-FIT decides a pass's width with today's price of the chunk on the whole model (Z1B80: "rows=4288..4992 cap=16384 need=2205..2427 MiB
    avail=3243..3453 ... source=measured 2811 MiB at 4672 rows") -- 2-3 blocks a pass. The 5090's need in the episode is its BLOCK's, whatever the pass's
    width (the household was asked that need for this pass, formhp_chunk_fit._haus_need_raw), and the 5090 lands a layer's experts once per PASS ((54)):
    the pass takes up to the scheduler's cap in whole blocks -- the request's last pass takes the rest.
    Only while the episode's request is ALONE (``alone``: nothing decodes, nothing waits): a forward the executor refuses (a decode member, another request)
    runs today's path with the batch it was given, and a batch wider than decided is not priced for that. Unmeasured (the first blocks of a boot), the
    switch off (``FLLIPER_FORMHP_PF2B_WIDE_PASS=0``), not alone: the decided width in whole blocks (:func:`whole_block_rows`)."""
    w = live_width()
    d = int(decided)
    if w <= 0 or first_rem is None or not wide_on() or not alone or measured() is None:
        return whole_block_rows(d, first_rem)
    try:
        rem, top = int(first_rem), int(cap)
    except (TypeError, ValueError):
        return whole_block_rows(d, first_rem)
    want = min(top, rem)
    if want < rem:
        want = (want // w) * w            # whole blocks, unless this pass takes the request's rest
    elif not rest_ok and d < rem:
        # formhp-pf2b-lastpass-1124 (126): the request's LAST pass of a natural episode is not a stage pass -- its track cut lies inside it, the
        # executor ends the episode by name and TODAY'S path runs the batch. Today's path is priced for the DECIDED width only. Z1C40
        # (cc14d3e966), the boot's first episode: "CHUNK-FIT rows=1024 cap=16384 need=396 MiB avail=1456 MiB", this seam made it
        # "PFGAP pass=71 rows=14016 ... chunked=0" (the request's rest), "END reason=break: turn-anchor tracks ... are not carried by a stage
        # pass", and today's path ran 14 016 rows in a room sized for 1024: "VRAMLEDGER OOM rank=0 ... tried 330 MiB with 295 MiB free ...
        # open scopes={chunk room lent (held) 10752, prefill chunk (FORMHP-CHUNK-FIT need) 397}", "Scheduler hit an exception" -- the server
        # stopped. (The boots before survived because today's own fit happened to cover the rest: Z1C29 "CHUNK-FIT rows=12288".)
        # The rest is taken only as far as today's decision reaches: a pass below the rest stays a stage pass of whole blocks.
        # (126b) ... and the episode ends BEFORE that pass: a stage pass of the decided width would be a few blocks with a whole load of the
        # 5090's layers each (2048-4096 rows in ~3 s, pass after pass until today's decision covers the rest) where today's path takes the
        # same rows at its own speed. ``tail_today`` tells the executor; the pass keeps today's decided width, as today's path runs it.
        _EP["last_kept"] = int(_EP.get("last_kept", 0)) + 1
        _EP["tail"] = 1
        return d
    pz = piece_rows()
    if int(pieces) > 1 and pz > 0 and rem > top:
        # (76) the pipeline: ONE pass carries up to ``pieces`` pieces, so the first card computes piece n + 2 while n + 1 and n are on the cards behind it --
        # the scheduler's cap (16384 = chunked_prefill_size) is today's path's (its working memory grows with the width); a stage pass needs a BLOCK's
        # memory on every card whatever its width. Whole blocks. The request's REST only where that pass cannot fall to today's path with a width it was
        # never priced for (``rest_ok``: the forced test's track skip); else what stays is below one block -- a natural episode's last pass (its track
        # cut lies inside it) is today's path's anyway.
        wide = min(int(pieces) * pz, go_blocks_max() * w)
        if wide_rows_max is not None:
            # (86) what the pass's END may need on the card (formhp_pf2b_exec._wide_rows_max: the captures of a pass that are not parked in system RAM):
            # never below the scheduler's cap -- a pass within the cap is the form that is priced
            wide = max(top, min(wide, (max(0, int(wide_rows_max)) // w) * w))
            _EP["wide_limit"] = int(wide)
        if rem <= wide and rest_ok:
            want = rem
        else:
            want = max(want, (min(wide, rem if rest_ok else rem - 1) // w) * w)
        _EP["pieces_rows"] = max(int(_EP.get("pieces_rows", 0)), int(want))
    if want <= d:
        return whole_block_rows(d, first_rem)
    _EP["wide"] = int(_EP.get("wide", 0)) + 1
    _EP["wide_rows"] = max(int(_EP.get("wide_rows", 0)), int(want))
    return int(want)


def tail_today() -> bool:
    """(126b) the READY episode's request has only its tail left (within the scheduler's cap) and today's decided width is below it: the
    executor ends the episode before the pass that was just sized (formhp_pf2b_exec: a named break)."""
    return bool(_EP.get("tail"))


def live_width() -> int:
    """The pass width of the READY layer-bound episode (0 = none: every ask is today's)."""
    return int(_LIVE["width"]) if int(_LIVE["episode"]) > 0 else 0


#: formhp-pf2b-measureseed-1125 (189): the block measure a boot starts with, until its first block ran -- MEASURED on this rig, a 16 384-row
#: host call of the 5090's 30 layers: Z1C81 013136 / 015958, Z1C86, Z1C88 "measured=5440 MiB at <= 16384 rows (pool 4370 [fresh pool 3952,
#: allocated peak 3261 x 1.34] + outside 1070)" in every boot. (rows, pool bytes, outside bytes, allocated peak bytes)
MEASURE_SEED: Tuple[int, int, int, int] = (16384, 4370 << 20, 1070 << 20, 3261 << 20)
#: default on; 0 = (117)'s rule alone: one block a host call until the boot's first block is measured
MEASURE_SEED_ENV = "FLLIPER_FORMHP_PF2B_MEASURE_SEED"
#: formhp-pf2b-outsidefloor-1129 (331): the block measure's OUTSIDE part is never below a floor while the seed is on (default on = the
#: floor below; a number = that many MiB; 0 = what this boot's blocks took outside their pool so far, as before). Read at every decision.
OUTSIDE_FLOOR_ENV = "FLLIPER_FORMHP_PF2B_OUTSIDE_FLOOR"
#: (333) the floor, MiB: what the boot's first 206k request takes outside its pool with 12-block pieces ("outside 722", Z1D91; 125k
#: requests 6-192), to the slot level above. The seed's 1070 (8-block pieces of 25.11.) made the room three slot levels larger than the
#: episode uses -- see :func:`outside_floor_bytes`.
OUTSIDE_FLOOR_MIB = 768


def measure_seed_on() -> bool:
    return str(os.environ.get(MEASURE_SEED_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def seeded() -> bool:
    """The boot has measured no block yet and :func:`measured` answers with the seed."""
    return int(_M["blocks"]) <= 0 and measure_seed_on()


def measured() -> Optional[Tuple[int, int, int]]:
    """(widest measured block rows, pool bytes, outside bytes) of this boot; before the first block the seed (189), None with the seed off.

    (117) made the boot's first episode compute one block a call because a wide call had no price ("sized for nothing of the kind": Z1C31,
    46 x "tried 96 MiB with 7 MiB free"). That episode is the 53-59 s of every boot's warm-up request (72 064 tokens; a wide episode takes
    21-23 s, today's path 18-19): unforced, the boot's first long request would pay it. The price of a wide call is the same in every boot
    of this rig; with it standing from the start the first episode is sized, asked and guarded ((177), (182)) like every later one."""
    pool = max(int(_M["pool"]), int(float(_M["alloc"]) * ALLOC_OVER))
    if int(_M["blocks"]) <= 0 or int(_M["rows"]) <= 0 or pool <= 0:
        return (int(MEASURE_SEED[0]), int(MEASURE_SEED[1]), int(MEASURE_SEED[2])) if measure_seed_on() else None
    return int(_M["rows"]), pool, max(int(_M["outside"]), outside_floor_bytes())


def outside_floor_bytes() -> int:
    """formhp-pf2b-outsidefloor-1129 (331) / (333): the least a measured block is taken to need OUTSIDE its pool -- ``OUTSIDE_FLOOR_MIB``
    (or the switch's number of MiB), 0 with the seed or this switch off.

    The measure's outside part is the most a block's pass of THIS boot took so far, and it starts at 0 with the boot's first block: the seed
    (pool 4370 + outside 1070, "in every boot") is dropped the moment one block ran. What a block takes outside its pool depends on the
    request's length and the piece, not on the boot: Z1D91 (d8f8be0819), cut 28 | 1 | 8 | 3 | 8, 29.11., "measured=4890 ...
    + outside 0" after the warm-up's first episode, "4896 ... outside 6", "4934 ... outside 44" over three 125k requests, "5612 ... outside
    722" with the boot's first 206k request, "5938 / 6216 ... outside 1048 / 1326" with 16-block pieces. A room sized by the early figure is
    short by what the measure has not seen yet: episode 3 (the boot's first 125k request) "the block does NOT fit ... its measured need 4896
    MiB > driver-free 3275 + kept pass pool 1908 - plan line 1024 MiB ... 6912 -> 7680 MiB" ran at "free_at_peak=475" (the plan line of
    (330) was all that kept it above the hard line; the boots before (330): 47 / 165 MiB at the first 206k request). The
    system may use the whole card -- a need this rig has shown is
    booked from the boot's first episode on, not learned again by running short. Above the floor the boot's own measure stands as before.

    (333) NOT the seed's 1070: Z1D92 (9212225d41, (331) with that floor) "measured=5960 MiB ... outside 1070 [the seed's
    floor; this boot's blocks took 192 so far]", rooms of 10 752 MiB at every READY, "free_at_peak=1953 / 1927 / 1997 / 2503" -- 0.9-1.5 GiB
    above the plan line -- and every request slower than in the boot before with rooms of 7680-8448: 125k 25.8 / 25.8 s against 24.5-25.3,
    206k 41.2 against 38.9, the stream the same ("clock 216-218" both), the time in the fixed parts ("SWITCH back ... back_ms=2096 / 2482"
    against 1733-1802, the stage pass planned 4.5-5.6 s after the request against 4.3-4.9): a slot level of room the episode does not use
    costs ~0.2 s a request. With 768 the first episodes' need is 5658 MiB: two levels above the READY's 6912 for the boot's first 125k
    request (free_at_peak ~1.2 GiB by the figures above), and the first 206k request's 722 MiB are inside it."""
    if not measure_seed_on():
        return 0
    raw = str(os.environ.get(OUTSIDE_FLOOR_ENV, "") or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return 0
    try:
        mib = float(OUTSIDE_FLOOR_MIB) if raw in ("", "1", "true", "yes", "on") else float(raw)
    except ValueError:
        mib = float(OUTSIDE_FLOOR_MIB)
    return max(0, int(mib * MIB))


def line_text() -> str:
    m = measured()
    if m is None:
        return "unmeasured"
    if seeded():
        return f"SEED {(m[1] + m[2]) / MIB:.0f} MiB at <= {m[0]} rows (pool {m[1] / MIB:.0f} + outside {m[2] / MIB:.0f}; no block of this boot yet)"
    floor = (f" [the floor of (331); this boot's blocks took {int(_M['outside']) / MIB:.0f} so far]" if int(m[2]) > int(_M["outside"]) else "")
    return (f"{(m[1] + m[2]) / MIB:.0f} MiB at <= {m[0]} rows (pool {m[1] / MIB:.0f} [fresh pool {int(_M['pool']) / MIB:.0f}, allocated peak "
            f"{int(_M['alloc']) / MIB:.0f} x {ALLOC_OVER}] + outside {m[2] / MIB:.0f}{floor}; {int(_M['blocks'])} block(s))")


#: formhp-pf2b-physroom-1125 (181): the 5090's room is sized by what the card physically has (default on; 0 = the sizing of before):
#: the host extra that is ALREADY allocated leaves the ask, and a plain (not alias-held) room is not counted on top of the free bytes
PHYS_ROOM_ENV = "FLLIPER_FORMHP_PF2B_PHYS_ROOM"
#: (episode, bytes the driver's free figure fell by when the episode's stream block was allocated at the stage's build)
_EXTRA_DONE: Dict[str, int] = {"episode": 0, "bytes": 0}


def phys_room_on() -> bool:
    return str(os.environ.get(PHYS_ROOM_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def note_extra_allocated(episode: int, nbytes: int) -> None:
    """The executor, at the stage's build: ``nbytes`` of this episode's host extra (the stream block) stand allocated -- MEASURED (the
    driver's free bytes before / after the allocation), never the booked figure."""
    _EXTRA_DONE.update(episode=int(episode), bytes=max(0, int(nbytes)))


def extra_allocated() -> int:
    """Bytes of the READY episode's host extra that are allocated already (0 = none / another episode's note / the switch off)."""
    if not phys_room_on() or int(_LIVE["episode"]) <= 0 or int(_EXTRA_DONE["episode"]) != int(_LIVE["episode"]):
        return 0
    return int(_EXTRA_DONE["bytes"])


#: formhp-pf2b-widehold-1125 (179): why the NEXT READY's host calls stay one block ("" = they are the boot's)
_NARROW: Dict[str, str] = {"why": ""}


def narrow_next(why: str) -> None:
    """The executor, right before a READY: this episode computes block by block (read and cleared by :func:`episode_ready`)."""
    _NARROW["why"] = str(why or "")


#: formhp-pf2b-roomkeep-1125 (219): the room of a READY episode does not grow for a pass whose need the pass BEFORE it ran with (default on)
ROOM_KEEP_ENV = "FLLIPER_FORMHP_PF2B_ROOM_KEEP"


def room_keep_on() -> bool:
    return str(os.environ.get(ROOM_KEEP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def note_pass_begin() -> None:
    """The executor, when a stage pass of the READY episode starts (its GO went out): from here the asks that come belong to the pass AFTER it."""
    if int(_LIVE["episode"]) > 0:
        _EP["ran"] = False


def note_pass_ran() -> None:
    """The executor, when a stage pass of the READY episode came home whole: the card HELD the need of its ask (``note_ask``) for the whole pass --
    its pool, its stream blocks and what it took outside stand allocated / cached and are the next pass's."""
    if int(_LIVE["episode"]) > 0:
        _EP["ran"] = True
        _EP["ran_need"] = int(_EP.get("need", 0) or 0)
        _EP["ran_passes"] = int(_EP.get("ran_passes", 0) or 0) + 1


#: formhp-pf2b-preproom-1125 (222a): while an episode is being PREPARED today's passes may grow the 5090's room only up to the need the boot's last
#: episode was sized at (default on; 0 = today's pass sizes the room for its own width, as before)
PREP_ROOM_ENV = "FLLIPER_FORMHP_PF2B_PREP_ROOM"
_LAST: Dict[str, int] = {"sized": 0}


def prep_room_on() -> bool:
    return str(os.environ.get(PREP_ROOM_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def expected_room_bytes() -> int:
    """(222a) The need the boot's LAST layer-bound episode was sized at ("END asks=.. sized_mib=6401..6806") = what the one being prepared will ask;
    0 = no episode of this boot ended yet / the switch off (no cap: today's pass sizes the room as before).

    Z1D25 (3581f3568d), a 206k request, the attempt in ``lendopen``: every pass of today's path asked "VRAMHAUS card=0 ev=pass_start
    consumer=chunk-room need=9923(measured) rows=15936 ... grant room 7680->12590 (+4910) ... opfer partner=6 cpu=0 zuege=1748 warte=victims-moved"
    -- 1748 experts to the partner cards whose rows the LEND of the same attempt was binding; the growth never finished, the attempt did not get
    its region, six passes of 14 400 rows ran today's way, "PREP lendopen 28128 ms". And whatever today's pass grew the room to, the episode
    inherited: "READY room=7680..10752 MiB" against "sized 6401..6806" -- the 5090 kept 26..421 of its own 13 312 experts."""
    return int(_LAST["sized"]) if prep_room_on() else 0


def covered_bytes() -> int:
    """formhp-pf2b-roomkeep-1125 (219): bytes of the NEXT pass's need that the READY episode already holds -- the need its last stage pass RAN with
    (0 = no stage pass of this episode came home yet / the next one has begun / the switch off).

    Z1D21 (49f8edf515) episode 5, 125k in two stage passes: "ROOM-LAYOUT at the READY: k=81 ... room=6912 MiB", pass 0 (40 blocks) ran in it;
    at pass 1's ask "VRAMHAUS card=0 ev=pass_start ... need=6743(measured) rows=13696 ... vorher={room:6912,pool:4271,experts:8112,pass:6742}
    ... grant room 6912->9984 (+3072) ... zuege=1165", "KVELASTIC grow ... slots_per_layer=81->57 ... demoted=1143", "5090 at the episode's end:
    ... resident=26 (0 %)" -- the same need was asked a second time against a free figure that pass 0's own allocations had lowered (its kept
    pool counts, its stream blocks -- "host extra 3094", of it 1969 MiB measured as allocated -- and what it took outside do not), and 1143 of the
    5090's experts left for it. Every multi-pass episode of the five-card boots ended with resident=26 (one expert a layer)."""
    if not room_keep_on() or int(_LIVE["episode"]) <= 0 or not _EP.get("ran"):
        return 0
    return max(0, int(_EP.get("ran_need", 0) or 0))


#: formhp-pf2b-nowiden-1125 (232): a READY layer-bound episode's stage pass is never WIDENED by the room (default on; 0 = the room grows
#: for the width the chunk fit wishes, as before)
NO_WIDEN_ENV = "FLLIPER_FORMHP_PF2B_ROOM_NO_WIDEN"
NO_WIDEN_STATS: Dict[str, int] = {"stayed": 0, "grew": 0, "unknown": 0}


def no_widen_on() -> bool:
    return str(os.environ.get(NO_WIDEN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def block_fits(free_bytes: int, floor_bytes: int) -> Optional[Tuple[bool, int]]:
    """(232) Does the READY episode's block fit the card AS IT STANDS? -> (fits, the block's physical need in bytes); None = no READY
    layer-bound episode, the switch off, or nothing measured (the room is decided as before).

    ``free_bytes`` = the driver's free bytes at this ask + the kept pass pool (the blocks cut their pool inside it / it goes before the
    first block), ``floor_bytes`` = the card's hard line. The need is what the widest block of this boot TOOK: the pool it cut + what it
    took outside its pool -- not the sized ask (x 1.125 margin, + 64 MiB: a booking figure for the household).

    Z1D34 (632dbde29e), episode 11, 125k: "ROOM-LAYOUT at the READY: k=81 ... room=6912 MiB" (the room (222a)'s cap left), then
    the first stage pass's ask "VRAMHAUS card=0 ev=pass_start ... need=6606(measured) rows=14592 ... grant room 6912->10752 (+3840) ...
    zuege=1456 warte=victims-moved max 1383 ms" and "CHUNK-ROOM host expert slots give 10752 MiB (was 6912) for a 16384-row chunk (fits
    10624, remaining 116611); pre-room fit, the room widens the pass -> ok", "the room lent in this pass widens it: 10624 -> 14592 rows",
    "KVELASTIC grow ... slots_per_layer=81->50 ... demoted=1476". A stage pass is not as wide as the chunk fit decides: it is the
    episode's pieces of whole blocks, the 5090 computes one call of them at a time ("measured=5272 MiB at <= 16384 rows"). The grow
    bought nothing and cost: 1456 experts moved on the first pass's path, "resident=472" at the READY -> "resident=26" at the end, and
    the 446 experts of the 5090's own layers that went to the CPU tier AFTER the ring's take-over at the READY came from the FILE for
    every piece -- "5090 stream records by source: ... form ring 91519 (90 %), the file reader 9776 (9 %)", "split_ms[... get=9316 ..."
    (206k, episodes 6-8: "the file reader 20381 / 16874 / 17017", get 16.3-19.7 s of a 47 s episode). The same boot's episode 10, where
    the deadband happened to hold ("slots stay at 6912 MiB ... saves 1 chunk(s) < 2 (deadband)"): "the file reader 0 (0 %)", "get=131",
    "resident=472" to the end, the blocks' pool "2588 MiB reserved", "free_at_peak=2055"."""
    if not no_widen_on() or live_width() <= 0:
        return None
    m = measured()
    if m is None:
        return None
    # (232c) the need is the POOL the widest block cut (never below its allocated peak x ALLOC_OVER) + what it took outside -- the figure of
    # the "measured=" line. (232) counted the allocated peak alone: Z1D38 (630a35a284), episode 5, 125k: "the block's measured need
    # 3706 MiB fits driver-free 3255 + kept pass pool 1868 - floor 400 MiB" beside "measured=5334 MiB at <= 16384 rows (pool 4890 [fresh pool
    # 4890, allocated peak 3262 x 1.34] + outside 444", and at that episode's end "NEAR-OOM ... CUDA free at the peak 17 MiB < 400" (21 /
    # 17 / 59 MiB in the three episodes of two and three stage passes; the single-pass 72k episodes stayed above the line).
    need = int(m[1]) + int(m[2])
    return bool(need <= int(free_bytes) - int(floor_bytes)), int(need)


def block_room(held_bytes: int, free_bytes: int, floor_bytes: int, slot_bytes: int) -> Optional[Tuple[int, int]]:
    """(232c) The room a READY episode's block needs on the card as it stands -> (room bytes, the block's need); None as :func:`block_fits`.

    ``held_bytes`` when the block fits; else ``held_bytes`` + the LACK (need + floor - free) in whole slots -- what the card physically
    misses, not the room of the width the chunk fit wishes (Z1D38: "the ask wished 10668 MiB" beside a lack of 611 MiB = one slot of
    762). ``slot_bytes`` <= 0: the lack to the byte."""
    v = block_fits(free_bytes, floor_bytes)
    if v is None:
        return None
    fits, need = v
    if fits:
        return int(held_bytes), int(need)
    lack = int(need) + int(floor_bytes) - int(free_bytes)
    if int(slot_bytes) > 0:
        lack = -(-lack // int(slot_bytes)) * int(slot_bytes)
    return int(held_bytes) + int(lack), int(need)


def episode_ready(episode: int, width: int, layerbound: bool) -> None:
    """The executor's READY of an episode: from here the chunk room's asks are the 5090 block's (a multi-sender episode keeps today's)."""
    _EP.update(asks=0, blocks=0, need=0, today=0, extra=0, said=None, fresh=False, cut=0, reshape=0, reshape_from=0, reshape_want=0, pool_released=0, wide=0, wide_rows=0,
               tail=0, last_kept=0, auto_pieces=0, ran=False, ran_need=0, ran_passes=0)
    if not on() or not layerbound or int(width) <= 0 or int(episode) <= 0:
        _LIVE.update(episode=0, width=0, calls=1)
        return
    # (117b) the blocks per host call are the EPISODE's: what the READY found measured decides for all its passes
    calls = host_wide() if measured() is not None else 1
    narrow = str(_NARROW.get("why") or "")
    _NARROW["why"] = ""
    if narrow and calls > 1:
        # formhp-pf2b-widehold-1125 (179): this episode's calls stay one block (formhp_pf2b_exec._wide_hold_verdict)
        logger.info("%s episode=%d NARROW: one block a host call instead of %d -- %s (formhp-pf2b-widehold-1125)", MARK, int(episode), calls, narrow[:400])
        _M["narrowed"] = int(_M.get("narrowed", 0) or 0) + 1
        calls = 1
    _LIVE.update(episode=int(episode), width=int(width), calls=calls)
    logger.info("%s episode=%d ON width=%d measured=%s (the 5090's working memory of a layer-bound episode = its block's measured need; unmeasured = "
                "today's ask until the first block; %s=0 = today's sizing)", MARK, int(episode), int(width), line_text(), ENV)


def episode_end(episode: int) -> None:
    """Every end path of an episode (the executor's one end line): today's sizing again."""
    if int(_LIVE["episode"]) <= 0 or int(_LIVE["episode"]) != int(episode):
        return
    logger.info("%s episode=%d END asks=%d sized_mib=%.0f todays_mib=%.0f (of it host extra %.0f) blocks=%d fresh_pool=%d whole_block_cuts=%d "
                "wide_passes=%d (widest %d rows) reshape_tries=%d (room %d -> want %d MiB, pool released %d MiB) measured=%s", MARK,
                int(episode), int(_EP["asks"]), int(_EP["need"]) / MIB, int(_EP["today"]) / MIB, int(_EP["extra"]) / MIB, int(_EP["blocks"]),
                int(bool(_EP["fresh"])), int(_EP["cut"]), int(_EP.get("wide", 0)), int(_EP.get("wide_rows", 0)), int(_EP["reshape"]),
                int(_EP["reshape_from"]) >> 20, int(_EP["reshape_want"]) >> 20, int(_EP["pool_released"]) >> 20, line_text())
    if int(_EP["need"]) > 0:
        _LAST["sized"] = int(_EP["need"])       # (222a) what the next episode of this boot is expected to ask
    _LIVE.update(episode=0, width=0, calls=1)
    _EP.update(ran=False, ran_need=0)          # (219) nothing of this episode is the next one's
    _BLOCK["depth"] = 0


def force_end(why: str) -> None:
    """One episode at a time per process: an end that found ANOTHER episode's sizing standing ends it too (named) -- a sizing that outlives its episode would
    ask today's prefill at a block's need."""
    if int(_LIVE["episode"]) > 0:
        logger.info("%s episode=%d END forced: %s", MARK, int(_LIVE["episode"]), str(why)[:160])
    _LIVE.update(episode=0, width=0, calls=1)
    _EP.update(ran=False, ran_need=0)          # (219) nothing of this episode is the next one's
    _BLOCK["depth"] = 0


@contextlib.contextmanager
def block_scope() -> Iterator[None]:
    """Around the pass runner of a stage pass: the pool passes that END in here are the 5090's blocks."""
    _BLOCK["depth"] = int(_BLOCK["depth"]) + 1
    try:
        yield
    finally:
        _BLOCK["depth"] = max(0, int(_BLOCK["depth"]) - 1)


def in_block() -> bool:
    """A 5090 block of a READY layer-bound episode runs now (formhp_pfpool reads its pass watch only then)."""
    return int(_BLOCK["depth"]) > 0 and int(_LIVE["episode"]) > 0


def note_block(rows: int, pool_before: int, pool_after: int, alloc_peak: int = -1, pass_id: int = 0) -> bool:
    """formhp_pfpool, at the end of a pool pass: a 5090 block of a layer-bound episode -- its allocated peak over its start (-1 = no watch) and its pass pool
    before / after. The pool's bytes count only for a pool cut FRESH in this episode (``pool_before`` 0 at one of its blocks: the READY's drop, a widen); a
    pool kept from today's passes says nothing about the block (Z1B78: 2344 MiB kept, 388 MiB used). One dict read outside a block."""
    if not in_block():
        return False
    if int(rows) <= 0 or (int(pool_after) <= 0 and int(alloc_peak) <= 0):
        return False
    if int(pool_before) <= 0 and int(pool_after) > 0:
        _EP["fresh"] = True
    _M["blocks"] = int(_M["blocks"]) + 1
    _EP["blocks"] = int(_EP["blocks"]) + 1
    _M["rows"] = max(int(_M["rows"]), int(rows))
    if _EP["fresh"]:
        _M["pool"] = max(int(_M["pool"]), int(pool_after))
    if int(alloc_peak) > 0:
        if int(alloc_peak) > int(_M["alloc"]) + (PEAK_SAY_MIB << 20):
            # formhp-pf2b-peakblock-1125 (173): WHICH block raises the measure. Reihe 53 (Z1C78, 6969563a0c): the measure's
            # "allocated peak" stood at 3261 MiB (x 1.34 = pool 4370) for many episodes and at 4748 MiB (pool 6363) from one block on --
            # in Z1C74 episode 11 and Z1C78 episode 12 behind the test abort, in Reihe 53 without one -- and the room's ask rose from
            # 8724 to 11 885 MiB with it. The block was never named.
            logger.info("%s episode=%d PEAK-BLOCK: allocated peak %d MiB (the measure stood at %d) at a block of %d rows, pass id %d, block #%d of "
                        "the episode, pool %d -> %d MiB%s (formhp-pf2b-peakblock-1125)", MARK, int(_LIVE["episode"]), int(alloc_peak) >> 20,
                        int(_M["alloc"]) >> 20, int(rows), int(pass_id), int(_EP["blocks"]), int(pool_before) >> 20, int(pool_after) >> 20,
                        " (the pool was cut FRESH in this episode)" if _EP["fresh"] else "")
        _M["alloc"] = max(int(_M["alloc"]), int(alloc_peak))
    if int(pass_id) > 0:
        ids = _M["ids"]
        ids.add(int(pass_id))
        if len(ids) > 64:
            ids.discard(min(ids))
    return True


def note_outside(pass_id: int, outside_bytes: int) -> bool:
    """formhp_pfpool.note_outside (read at the next decision): what a noted block's pass took OUTSIDE its pool (gross)."""
    if int(pass_id) not in _M["ids"]:
        return False
    _M["ids"].discard(int(pass_id))
    if int(outside_bytes) > int(_M["outside"]):
        _M["outside"] = int(outside_bytes)
    return True


#: formhp-pf2b-hostwide-1124 (104): 2048-row blocks the 5090 computes in ONE call per layer (default 4 = 8192 rows; 1 = block by block, as before).
#: The stage cards' micro-batch stays the episode's width; the hand-over cuts the wide stream back into its blocks.
HOST_WIDE_ENV = "FLLIPER_FORMHP_PF2B_HOST_WIDE"


def host_wide() -> int:
    try:
        return max(1, min(64, int(float(os.environ.get(HOST_WIDE_ENV, "4") or 4))))
    except ValueError:
        return 4


def host_wide_now() -> int:
    """formhp-pf2b-firstep-1124 (117): the blocks per host call of the NEXT call -- 1 until this boot measured a block (``measured``): a wide call's
    working memory is priced from that measurement (``need_bytes``: up to w x host_wide()); before it the room is today's ask, sized for nothing
    of the kind (Z1C31: 46 x "tried 96 MiB with 7 MiB free" in the boot's first episode, 8192-row calls)."""
    if int(_LIVE["episode"]) > 0:
        # (117b) inside an episode: never wider than its READY fixed. Z1C34 (5d9eb7dd84), the boot's first episode: its first pass (3
        # blocks, one a call) measured the block, the SECOND pass went 4 blocks a call -- into a pass pool cut for 2048-row blocks: "VRAMLEDGER
        # OOM rank=0 ... tried 400 MiB with 103 MiB free ... open scopes={chunk room lent (held) 9216, kept pass pool 2450}", the pass aborted,
        # "tried 192 MiB with 131 MiB free" behind it, the server stopped. (The runtime switch may still narrow the calls of a running episode.)
        return max(1, min(host_wide(), int(_LIVE.get("calls", 1) or 1)))
    return host_wide() if measured() is not None else 1


#: formhp-pf2b-epfloor-1125 (186): what the episode's region takes beside the stream block, MiB (measured: "regions_mib=0:397.9")
EPISODE_REGION_MIB = 400
#: ... and what today's first pass of the request leaves on the card outside its pass pool (general cache, staging, alias rest), MiB --
#: Z1C85 episode 3: room 9984 + 913 free at the lend, 5761 MiB available at the wide ask, 2700 of the rest the stream block = 2436 left
EPISODE_RESIDUAL_MIB = 2048


#: (186b) the floor's own switch -- DEFAULT OFF since Z1C88 (dd8e08a871, the first boot with it on), Reihe 65: room 12 288 MiB at every READY
#: (Z1C86 boot a: 6144-6912), BLOCK-LOW 0 (8), NARROW 0 (2), every answer right -- and no request faster: with the larger room fewer of the
#: 5090's stage layers' experts stay on the card, the episode lands more ("land 4608-4930 ms tier 3397 | 44344" records against "land
#: 1846-4217 tier 1393-1690 | 37243-38114"), 72k 22.3-25.5 s (21.3-23.4), 125k 30.5-35.6 (31.3-34.4), and at 206k the 41-GiB ring ran over
#: ("Ring 94 % | Datei 5 %", "get 9903-10458" ms against 3775-4461): 58.5-62.4 s (46.7-51.7). The room an episode wants is a trade between
#: the driver's bytes of the wide call and the experts that stay resident; until the trade is measured in ONE boot (the residual below is
#: the knob) the floor is asked only where a run sets the switch.
EPISODE_FLOOR_ENV = "FLLIPER_FORMHP_PF2B_EPISODE_FLOOR"
#: (186b) MiB of the residual term (default EPISODE_RESIDUAL_MIB; 0 = the wide call + the stream block + the region alone)
EPISODE_RESIDUAL_ENV = "FLLIPER_FORMHP_PF2B_EPISODE_RESIDUAL_MIB"


def episode_floor_on() -> bool:
    return str(os.environ.get(EPISODE_FLOOR_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def episode_residual_mib() -> float:
    try:
        return max(0.0, float(os.environ.get(EPISODE_RESIDUAL_ENV, "") or EPISODE_RESIDUAL_MIB))
    except ValueError:
        return float(EPISODE_RESIDUAL_MIB)


def episode_floor_bytes(stream_mib: float) -> int:
    """formhp-pf2b-epfloor-1125 (186): the least the 5090's room of a request must give when a layer-bound episode will run in it -- asked
    at the request's FIRST room decision, the only one that lends (inside a booked episode a growth is "booked only").

    wide call (pool + outside by this boot's measure, at a piece's rows, with the ask's margin) + the stream block(s) + the region + what
    today's first pass leaves behind. 0 = no floor: nothing measured yet (the boot's first episode computes block by block), wide calls
    off, the switch ``FLLIPER_FORMHP_PF2B_PHYS_ROOM=0``.

    The room was sized by today's price of the request's first chunk alone, before the episode was planned: Z1C85 "need=7887 ...
    grant room 1564->9984", the plan came behind it, "BOOK ... +2816 MiB" a second later -- and whether the planner's host need was in
    that first ask was a matter of timing: 12 160 MiB in the boots of Reihe 56 / 57 ("need=11496" = 4843 + 6653), 9984 in Z1C85, 7680 in
    Z1C84 ("need=4809", the server died in the wide pass). With 9984 the wide ask stood at 5361 MiB (driver-free - 400 + the kept pool):
    BLOCK-LOW in every second episode, 2 s each."""
    if not phys_room_on() or not episode_floor_on() or not wide_on():
        return 0
    m = measured()
    pz = piece_rows()
    if m is None or pz <= 0 or host_wide() <= 1:
        return 0
    ratio = max(1.0, float(pz) / float(m[0]))
    alloc = int(_M["alloc"])
    pool = max(int(_M["pool"]), int(float(alloc) * ALLOC_OVER * ratio)) if alloc > 0 else int(float(m[1]) * ratio)
    wide = float(pool + int(m[2])) * (1.0 + MARGIN_FRAC) + MARGIN_MIB * MIB
    return int(wide) + int((float(stream_mib) + EPISODE_REGION_MIB + episode_residual_mib()) * MIB)


#: formhp-pf2b-callguard-1125 (184): what the guard takes a call's pass pool to be over its allocated peak
GUARD_OVER = 1.10


def call_rows_of(rows: int) -> int:
    """The rows of ONE host call of a pass of ``rows`` rows in the READY episode: at most the episode's blocks a call, never more than a
    PIECE (the 5090 computes piece by piece: a 4096-row episode's call of 8 blocks is still one 16 384-row piece -- both boots of
    Reihe 56 / 57 ran their 206k episode at width 4096 and the measure stayed "at <= 16384 rows")."""
    w = live_width()
    if w <= 0:
        return 0
    top = int(w) * int(host_wide_now())
    pz = piece_rows()
    if pz > 0:
        top = min(top, max(int(w), pz))
    return max(int(w), min(int(rows), top))


def call_fit_bytes(call_rows: int) -> Optional[int]:
    """formhp-pf2b-callguard-1125 (182)(184): the bytes ONE host call of ``call_rows`` rows takes by this boot's measure -- the allocated
    peak of a block x GUARD_OVER in proportion to the rows (408 MiB at 2048 rows, 3261 at 16 384) + what the pass takes outside its pool
    (does not grow with the width). No further margin: this is compared with what the card HAS.

    Calibrated on the boots that ran every wide pass without an OOM (Z1C81 013136 / 015958, 26 wide passes): the driver's free bytes less
    the 400 MiB line plus the kept pool's free bytes stood at 4701-4953 MiB at their asks; this figure is 3261 x 1.10 + 904..1070 =
    4491-4657 MiB there. (182)'s first form (x 1.34, never below the widest pool cut = 5273 MiB, the kept pool counted by its WHOLLY free
    segments -- 0 with expandable segments) narrowed all 13 wide episodes of Z1C85 that would have run. None = nothing measured."""
    m = measured()
    if m is None or int(call_rows) <= 0:
        return None
    ratio = float(call_rows) / float(m[0])
    alloc = int(MEASURE_SEED[3]) if seeded() else int(_M["alloc"])
    pool = int(float(alloc) * GUARD_OVER * ratio) if alloc > 0 else int(float(m[1]) * max(1.0, ratio))
    return int(pool) + int(m[2])


def narrow_now(why: str) -> bool:
    """formhp-pf2b-callguard-1125 (182): the READY episode computes one block a host call from here on (never wider again in this episode).
    -> True when it narrowed now."""
    if int(_LIVE["episode"]) <= 0 or int(_LIVE.get("calls", 1) or 1) <= 1:
        return False
    logger.info("%s episode=%d NARROW (pass): one block a host call from here instead of %d -- %s (formhp-pf2b-callguard-1125)", MARK,
                int(_LIVE["episode"]), int(_LIVE["calls"]), str(why)[:400])
    _LIVE["calls"] = 1
    _M["narrowed"] = int(_M.get("narrowed", 0) or 0) + 1
    return True


#: formhp-pf2b-callprice-1125 (177): an episode's ask prices the 5090's CALL (width x blocks a call), not the decided rows (default on)
CALL_PRICE_ENV = "FLLIPER_FORMHP_PF2B_PRICE_CALL_WIDTH"


def call_price_on() -> bool:
    return str(os.environ.get(CALL_PRICE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def need_bytes(rows: int) -> Optional[Tuple[int, int]]:
    """(bytes, rows priced) of the 5090's block for a pass of ``rows`` while a layer-bound episode is READY, None = today's price (no such episode, the
    switch off, nothing measured yet). A pass wider than the episode's width runs as blocks of that width, one at a time on the 5090."""
    w = live_width()
    if w <= 0:
        return None
    m = measured()
    if m is None:
        return None
    # (104) the 5090's call is up to host_wide() blocks of the episode's width; the measure is the widest block that RAN (note_block: its real rows)
    calls = int(host_wide_now())
    r = max(1, min(int(rows), int(w) * calls))                        # (117b) the calls THIS episode makes (fixed at its READY)
    cp = call_price_on()
    if cp and calls > 1 and wide_on():
        # formhp-pf2b-callprice-1125 (177): the pass is widened BEHIND this ask (``episode_pass_rows``: whole blocks up to the cap, pieces) --
        # the 5090's call is the episode's whatever CHUNK-FIT decided. Z1C81 boot 025329: "ASK sized 6023 MiB" for "rows=512"
        # (the booking: "prefill chunk (FORMHP-CHUNK-FIT need) 575"), the pass then ran "PIPELINE pass=1 blocks=24 pieces=[8, 8, 8]" --
        # "PEAK-BLOCK: allocated peak 3069 MiB (the measure stood at 567) at a block of 16384 rows ... pool 0 -> 3088 MiB", "VRAMLEDGER OOM
        # ... tried 192 MiB with 55 MiB free". Boot 015958, the same moment with "rows=11968": "ASK sized 17645 MiB".
        r = int(w) * calls
        pz = piece_rows()
        if pz > 0:
            r = min(r, max(int(w), pz))                              # (184) a call is never more than a piece (see call_rows_of)
    scale = max(1.0, float(r) / float(m[0]))
    if cp and scale > 1.0 and int(_M["alloc"]) > 0:
        # ... and a width the boot has not measured yet is priced by what GROWS with the rows: the block's allocated peak (x ALLOC_OVER),
        # never below the pool that was cut; what the pass takes outside its pool does not grow with the width. Measured in both boots:
        # <= 2048 rows "pool 1086 [... allocated peak 408 ...] + outside 1070" / "pool 1278 [... 567 ...] + outside 1070", <= 16384 rows
        # "pool 4370 [fresh pool 3952, allocated peak 3261 ...] + outside 1070" / "pool 4112 [fresh pool 3088, allocated peak 3069 ...] +
        # outside 1070" -- the peak x 5.4-8.0 at 8 x the rows, the pool x 3.2-4.0, outside x 1.0 (the old line asked all three x 8).
        pool = max(int(_M["pool"]), int(float(_M["alloc"]) * ALLOC_OVER * scale))
        base = float(pool + int(m[2]))
    else:
        base = float(m[1] + m[2]) * scale
    need = base * (1.0 + MARGIN_FRAC) + MARGIN_MIB * MIB + plan_room_bytes()
    return int(need), int(r)


#: formhp-pf2b-planroom-1124 (171): MiB the episode's block need carries on top, so that the room is sized for the PLAN line (1 GiB free), not
#: for the hard line ("plan" = plan line - near-OOM line = 624, or a number of MiB; unset / 0 = the sizing of before -- (171b): default OFF)
PLAN_ROOM_ENV = "FLLIPER_FORMHP_PF2B_HOST_ROOM_PLAN_MIB"


def plan_room_bytes() -> int:
    """formhp-pf2b-planroom-1124 (171): the distance between the card's plan line and its hard line, asked with the episode's block.

    The household pays a pass's need from the lent room AND from the card's free bytes down to the hard line ("grant room 6912->4608 ...
    grund=live driver-free 1221 MiB - floor 400 caps the free part 2772 -> 821 MiB"): an episode whose ask is exactly right runs the 5090 at
    400 MiB free. Z1C76 (ddf1d84958), 72k-token requests: "a PF2b block starts with 143 MiB driver-free (< 400): the general
    cache went back first, 984 MiB returned" in episode 4 (its layer calls 94 ms instead of 68-69, the request 23.0 s instead of
    20.2-22.1), again at 391 MiB, "NEAR-OOM ... CUDA free at the peak 349 MiB < 400".
    The 1 GiB is the PLAN target, the 400 MiB the runtime's hard line. With the distance in the ask the room is one or two expert rows a
    layer larger (the experts come from the RAM ring), and the pass plans the card at the plan line."""
    # (171b) DEFAULT OFF since Z1C77 (217821e0e1, the first boot with (171) on): the warm-up episode ran the 5090 at "CUDA
    # free at the peak 7 / 17 / 265 / 263 MiB", its block's measure outside the pool rose to 922 MiB (Z1C76: 282-444), the first wide
    # episode asked "sized 10688 MiB" and died in "VRAMLEDGER OOM rank=0 ... tried 192 MiB with 31 MiB free ... booked=21528"; the abort
    # then stood 10 s in the stage threads ("steps_ms[start 0 | join 10335 ...]"), rank 2 went silent, the server was gone. Whether the
    # larger ask itself took the memory (the pass's pool grows to its price?) is NOT understood -- until it is, the distance is asked only
    # where a run sets the switch ("plan" = plan line - hard line, or a number of MiB).
    raw = os.environ.get(PLAN_ROOM_ENV)
    if raw is None or str(raw).strip() == "":
        return 0
    if str(raw).strip().lower() != "plan":
        try:
            return max(0, int(float(raw))) << 20
        except ValueError:
            return 0
    try:
        from flliper.srt import formhp_chunk_fit as _cf

        return max(0, int(_cf.plan_line_mib()) - int(_cf.NEAR_OOM_MIB)) << 20
    except Exception:  # noqa: BLE001 -- no chunk fit (a test without it): the lines' own figures
        return (1024 - 400) << 20


def note_ask(need: int, today: int, extra: int) -> None:
    """The chunk room's ask that was sized here, beside what it would have been (the END line; a change of the sized need is named once)."""
    _EP["asks"] = int(_EP["asks"]) + 1
    _EP["need"], _EP["today"], _EP["extra"] = int(need), int(today), int(extra)
    key = int(need) >> 26       # 64 MiB steps
    if _EP["said"] != key:
        _EP["said"] = key
        logger.info("%s episode=%d ASK sized %.0f MiB (block %s; today's ask %.0f MiB, of it host extra %.0f MiB)", MARK, int(_LIVE["episode"]), int(need) / MIB,
                    line_text(), int(today) / MIB, int(extra) / MIB)
