# SPDX-License-Identifier: Apache-2.0
"""Form B prefill: the cold (CPU-tier) experts of a prefill window are split over ALL THREE cards (formhp-peercold-1026).

Finding (formb20, 4096-row chunk, 1271 ms): ``cold_h2d_ms`` 469 of the chunk, ~3800 cold experts (~10.8 GiB) per chunk went
over the 5090's ONE link at ~23 GB/s while the two 3080s computed only their resident experts and waited (5090 ~90 %,
3080s ~30 % in prefill). The rule of the tiers: 5090 > 3080 > CPU in EVERY path -- so the 3080s take cold experts too,
each over its OWN link, and the three cards finish together.

What lives here:

* :class:`ColdShare` -- ONE shared memory object (a memfd on the internal shmem mount -- 2 MiB pages under shmem_enabled=advise
  --, else a file in ``FLLIPER_FORMHP_SHM_DIR``) that every rank maps ``MAP_SHARED``:
  the CPU tier's arena itself (the host's ``CpuTier.place`` allocates out of it through :func:`formhp_cpu_tier.set_arena_source`,
  so the door, the host's cold stream and the peers read the SAME bytes; an in-place swap write is seen by everybody) plus a
  small board: per (layer, CPU row) the byte offsets, the global scales (gate's for w13, down's for w2) and the OWNER of the
  row in the current prefill window, a stamp (the window's seq) per layer, failure words per peer seat and the cards' measured
  rates. Each process pins the mapping once (``cudaHostRegister``), so each card's copy engine DMAs its share over its own link.
* :func:`lpt_assign` -- the split. Longest processing time first over the window's cold rows: each row goes to the card whose
  projected finish (its resident work + what it already took + this expert: link bytes, conversion, routed rows) is the
  smallest; a tie goes to a 3080 (the tier rule). A peer takes at most its ring (it stages its whole share in one wave and keeps
  the converted experts for every sub-chunk of the window). Every rate is MEASURED on this boot (CUDA events, exponential
  average); the ``START_*`` values only seed the model until the first prefill round was measured.
* :class:`HostPeerCold` -- the host's side: assign + publish BEFORE the window's requests are put, hand the host its rows, read
  a peer's failure word after the collect (the host then computes that share itself, by name), feed the host's measurements.
* :class:`PeerColdExecutor` -- the peer's side: on chunk 0 of a prefill window read its rows (spin on the stamp), copy them out of
  the shared arena on a side stream, convert ggml -> Marlin on the card, and add the share's partial into the resident partial of
  every sub-chunk (one partial per chunk over the existing exchange, in the exchange's prefill wire precision -- bf16 since
  formhp-prefill2 -- so no byte more crosses the exchange). One ``FORMHP-PREFILLCLOCK`` line per prefill round per peer.

Ordering: the host writes owners + scales, then the stamp, then puts the requests; the peer reads the stamp (spins until it is
this window's seq), then the owners. A layer's board row is rewritten only in the next round, after the host collected every
partial of that layer. Swaps write the arena at round boundaries, when no peer copy is in flight.
"""

from __future__ import annotations

import bisect
import contextlib
from flliper.srt.formhp_boot_window import SERVING_DEADLINE_S  # nemochonk-422b-1225
import ctypes
import logging
import math
import mmap
import os
import struct
import sys
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PEERCOLD"
# the exchange's sequence modulus: formhp_exchange.SEQ_MODULUS (seq_of wraps mod 2**32), imported (einecode S2 C2)
from flliper.srt import formhp_fresh_fill as _fresh  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import SEQ_MODULUS  # noqa: E402,F401
MAGIC = 0x46484350434F4C44  # "FHCPCOLD"
VERSION = 7  # nemochonk-422b-1225 (7: N_ST 34 -> 35, ST_PV_LENT_N); formhp-vramboss-s4d-1109 (6: N_ST 32 -> 33, ST_PV_PUB_T); formhp-vramboss-s4-1109 (5: N_ST 31 -> 32, ST_PV_POOL; 4 was the N-peer board); formhp-zc3-1027 (2): + the zero-copy assist's board (two owner tables, announcement ring, live scales, ready words);
#: formhp-peerroom-fix-1104 (3): N_ST 29 -> 31 (ST_PV_STG_MEAS / ST_PV_STG_BOUND) moves every stats-following offset of the board (stats _pad64
#: 704 -> 768 B): a new version, and the stats width on the board (``header[5]`` = N_ST, review npeer-pcfix-1104 "benannt")
#: header words: [0] MAGIC, [1] VERSION, [2] size, [3] active, [4] cards (a board of N partner cards only), [5] N_ST
#: formhp-npeer-1104: the board of N partner cards (``n_cards`` > N_CARDS): stats / fail rows per card, the ZC control words in one block per
#: seat behind the host + two peers words, ``header[4]`` = n_cards. A board of host + two peers stays VERSION (byte for byte, no index moves).
VERSION_NPEER = 9
#: formhp-zc3-1027: the decode zero-copy board (``formhp_zc``): ring entries ((round + 1) << 1) | table, one per round modulo ZC_RING
ZC_RING = 64
#: control words: [0, 1] = READY word of peer seat 0 / 1 (formhp_zc.ZC_READY), [2, 3] = rows that seat mapped, [4..] spare
ZC_CTL = 16
HEADER_BYTES = 4096
ALIGN = 2 << 20  # 2 MiB: each layer's arena starts on a huge-page boundary (THP where the shm mount allows it)
#: card indices of the board: the host is card 0, peer seat s is card 1 + s (formhp-npeer-1104: any number of seats; CARD_P1 / CARD_P2 name
#: the first two for the v2 call sites and their tests, no loop may enumerate peers through them -- ``peer_cards(n)``)
CARD_HOST, CARD_P1, CARD_P2 = 0, 1, 2
#: the v2 board's card rows (host + two peers) -- the DEFAULT of a layout without ``n_cards``; never the bound of a peer loop
N_CARDS = 3
#: formhp-npeer-1104 (partner cards for N, 2x V100 coming -> up to 4 partners at the switch): the most cards a board carries
MAX_CARDS = 8
#: formhp-npeer-1104: ZC control words of a v3 board -- the v2 words [0, ZC_CTL) stay where they are (host-wide words keep their index), each seat
#: s >= 0 gets its own block at ZC_CTL + ZC_SEAT_WORDS x s: [ready, rows mapped, peer compute ns, arith ns, most rows a layer, link MB/s]
ZC_SEAT_WORDS = 6
ZC_SEAT_READY, ZC_SEAT_ROWS, ZC_SEAT_COMPUTE, ZC_SEAT_ARITH, ZC_SEAT_ZMAX, ZC_SEAT_LINK = 0, 1, 2, 3, 4, 5   # (the last two: boards of > 3 cards)
#: the v2 index of each per-seat word of seat s (formhp_zc: ZC_READY at [s], rows at [2 + s], ZC_CTL_PEER_COMPUTE 4 + s, ZC_CTL_ARITH_SEAT 7 + s)
_ZC_V2_BASE = {ZC_SEAT_READY: 0, ZC_SEAT_ROWS: 2, ZC_SEAT_COMPUTE: 4, ZC_SEAT_ARITH: 7}


def n_cards_of(layout: Optional[Mapping[str, Any]]) -> int:
    """formhp-npeer-1104: the cards of a board -- ``layout["n_cards"]`` (a v3 board), else the v2 board's N_CARDS."""
    n = int((layout or {}).get("n_cards", N_CARDS) or N_CARDS)
    if not 2 <= n <= MAX_CARDS:
        raise ValueError(f"{MARK}: a board of {n} cards (host + {n - 1} peers) -- supported 2..{MAX_CARDS}")
    return n


def peer_cards(n_cards: int) -> Tuple[int, ...]:
    """formhp-npeer-1104: the peer cards of a board of ``n_cards`` (1 .. n_cards - 1, the seats in rank order)."""
    return tuple(range(1, int(n_cards)))


def card_name(card: int) -> str:
    """'host' for card 0, 'peer<card>' for a peer -- the v2 names peer1 / peer2 for cards 1 / 2."""
    return "host" if int(card) == CARD_HOST else f"peer{int(card)}"


def tier_of_card(card: int) -> Optional[int]:
    """formhp-npeer-1104: the tier code (formhp_placement) of a board card -- host 0, the v2 peers 1 / 2 (TIER_PEER1 / TIER_PEER2).
    formhp-v100-1106: a further peer (card c >= 3 = seat c - 1) has the generic partner code ``formhp_placement.peer_tier`` (4, 5, ...),
    never TIER_CPU = 3. None only for a negative card."""
    c = int(card)
    if c < 0:
        return None
    if c == CARD_HOST:
        return 0
    from flliper.srt.formhp_placement import peer_tier

    return peer_tier(c - 1)


def board_version(n_cards: int) -> int:
    """VERSION for the v2 board (host + two peers or fewer), VERSION_NPEER beyond."""
    return VERSION if int(n_cards) <= N_CARDS else VERSION_NPEER


def zc_ctl_words(n_cards: int) -> int:
    """Control words of the board: ZC_CTL on a v2 board, plus one block per seat on a v3 board."""
    return ZC_CTL if int(n_cards) <= N_CARDS else ZC_CTL + ZC_SEAT_WORDS * (int(n_cards) - 1)


def zc_seat_word(seat: int, word: int, n_cards: int = N_CARDS) -> int:
    """formhp-npeer-1104: the index of seat ``seat``'s control word ``word`` (ZC_SEAT_*) -- the v2 index on a v2 board (unchanged), the seat's
    block on a v3 board. A seat outside the board raises (no silent write into another seat's word)."""
    seat, word = int(seat), int(word)
    if not 0 <= seat < int(n_cards) - 1:
        raise IndexError(f"{MARK}: seat {seat} is not on a board of {n_cards} cards")
    if int(n_cards) <= N_CARDS:
        return _ZC_V2_BASE[word] + seat
    return ZC_CTL + ZC_SEAT_WORDS * seat + word
NO_OWNER = -1
#: stats columns per card: valid, h2d ms/expert, convert ms/expert, compute ms/lookup, resident ms/token, cap (experts), windows,
#: formhp-pfbw-1026: compute ms per (expert x chunk token) -- the cost of a streamed expert in a stream-all window (no counts)
#: formhp-pfbal-1026: copy stall ms per expert (the compute stream waiting for a late copy), and the card's measured totals of its last
#: prefill round (resident ms, cold ms = convert + compute + stall, the round's tokens, its round count) for the host's FORMHP-PFBAL line
(ST_VALID, ST_H2D, ST_CONV, ST_COMP, ST_RES, ST_CAP, ST_N, ST_CET, ST_STALL, ST_M_RES, ST_M_COLD, ST_M_TOK, ST_M_N,
 ST_PV_FREE, ST_PV_RET, ST_PV_A, ST_PV_B, ST_PV_LASTMIN, ST_PV_NEAR, ST_PV_TRIMS, ST_PV_TRIMMIB, ST_PV_TRIMMS, ST_PV_ROUNDS, ST_PV_AMAX,
 ST_PV_NEAR_T, ST_PV_SUB, ST_PV_SBLOB, ST_PV_RING, ST_PV_PHYS, ST_PV_STG_MEAS, ST_PV_STG_BOUND, ST_PV_POOL, ST_PV_PUB_T, ST_PV_UUID, ST_PV_LENT_N, N_ST) = range(36)
#: formhp-peerroom-1104 (package C): the peer-room figures (formhp_peer_vram), appended -- every index above is unchanged. ST_PV_SUB = the rows knee of the
#: peer's row tensors (the exchange's prefill sub-chunk: a peer holds ONE sub-chunk's h / partials at a time; 0 = not published = the linear price of
#: formhp-peervram-1102), ST_PV_SBLOB = MiB one ring row of cold staging holds (PEER_RING_BLOBS_PER_ROW x the largest expert-layer), ST_PV_RING = the
#: ring before the room fit (ST_CAP = the ring the host's split may use = min(ring, the room fit)), ST_PV_PHYS = the row tensors' physics in MiB per row.
#: formhp-peerroom-fix-1104 (review pc-review-1104 point 2): ST_PV_STG_MEAS = the MEASURED cold staging peak of the last prefill round's worst window
#: (allocator counters around stage_copy and the convert, host-side, no sync), ST_PV_STG_BOUND = the computed bound of the same round
#: (most rows one window staged x PEER_RING_BLOBS_PER_ROW x the largest expert-layer); measured > bound = the bound under-books (IMPL_GAP on peer-room).
#: formhp-peernearoom-1103 (review M2): ST_PV_NEAR_T = ``time.monotonic()`` of the peer's last NEAR-OOM evaluation (CLOCK_MONOTONIC: one clock for every
#: process of the machine) -- the host classes a peer's death from it, not from when it happened to look. Appended: every index above is unchanged.
#: formhp-vramboss-s4-1109 S4d: ST_PV_POOL = the FREE MiB of the tails lent to this peer's normal-prefill pool (range - live, ``formhp_peer_rows.pool_free_mib``;
#: 0 = nothing lent). Appended: every index above is unchanged, but N_ST 31 -> 32 moves every stats-following board offset (stats _pad64 768 -> 768 B for
#: 3 cards: 3 x 32 x 8 = 768; the offsets behind it shift on a board of another card count), hence VERSION 3 -> 5 / VERSION_NPEER 4 -> 6 and header[5] = N_ST.
#: formhp-vramboss-s4d-1109 N1 (delta review): ST_PV_PUB_T = ``time.monotonic()`` of the peer's LAST publication of its free figures (CLOCK_MONOTONIC: one clock for every process of
#: the machine). The board-only publisher runs at events and by age, so the figure can be old: the HOST ages it against this stamp (the peer's), never against when the host looked.
#: ST_PV_UUID = a 48-bit hash of the peer's NVML UUID (``formhp_peer_vram.hash_uuid``; 0 = unknown): the HOST asks NVML for the physical card's free memory itself at every planning
#: event (09.11.: NVML free is the truth for whether it fits, nothing is aged); this column only tells it WHICH physical card a board row is.
#: N_ST 32 -> 34, VERSION 5 -> 6 / VERSION_NPEER 6 -> 7.
#: nemochonk-422b-1225 (FORMHP-PARTNER-LEND): ST_PV_LENT_N = the prefill rounds this card has staged in the lent rows of its arena (counted before the first byte): what a copy into such a row was ordered before
#: such a round is not switched to after it. N_ST 34 -> 35, VERSION 6 -> 7 / VERSION_NPEER 8 -> 9.
#: formhp-peervram-1102 (v2): the peer card's VRAM figures (formhp_peer_vram): ST_PV_FREE driver-free MiB after the round-start trim, ST_PV_RET the
#: allocator cache a trim could return (MiB), ST_PV_A / ST_PV_B the measured prefill transient line a MiB + b MiB per row (both 0 = not measured yet),
#: ST_PV_LASTMIN the lowest peak-aware free of the last prefill round, ST_PV_NEAR the NEAR-OOM evaluations, ST_PV_TRIMS / ST_PV_TRIMMIB / ST_PV_TRIMMS
#: the trims, the MiB they returned and the last trim's ms, ST_PV_ROUNDS the measured rounds, ST_PV_AMAX the MAXIMUM positive residual of the line (the intercept of the hard-line fallback). Appended after the rate columns: their indices are unchanged.

#: START values (seed of the cost model until this boot measured a prefill round; formb20 host numbers): 2.64 MiB per expert at
#: the measured 23.3 GB/s link, 54 ms conversion / 3800 experts, 103 ms compute / ~430k cold lookups, 92 ms host tier / 4096 rows
START_H2D_MS_PER_EXPERT = 0.119
START_CONV_MS_PER_EXPERT = 0.014
START_COMP_MS_PER_LOOKUP = 0.00024
START_RES_MS_PER_TOKEN = 92.0 / 4096 / 48
#: weight of a new measurement in the exponential average of the rates
RATE_EWMA = 0.3
#: formhp-pfbal-1026 (formb59): a rate is folded only from a sample that can carry it. formb59 round 0 was a 57-row routed
#: round in which peer1 took ONE cold expert: 7.1 ms compute / (1 expert x 57 rows) = 0.125 ms per expert-row became its ST_CET
#: (the first sample replaces the seed), priced 940 ms per expert at 7424 rows -- the split gave peer1 nothing from then on, so
#: the rate was never measured again (frozen). The same round put 143.8 ms / (57 x 48) into the host's ST_RES (10x too high).
#: Per-expert terms need this many experts, per-row terms (ST_RES, ST_CET) a round of this many rows, ST_COMP this many lookups.
MIN_RATE_EXPERTS = 8
MIN_RATE_ROWS = 512
MIN_RATE_LOOKUPS = 256
#: formhp-prefill4-1027: ST_CET (compute per expert-row) is folded only from a round with at least this many cold experts per
#: window on average. formb83 (boot_..._9e47183c0e_1027_074714.D.log) round 2677: each 3080 took ONLY its probe (1 expert per
#: window, 48 a round), cold_compute_ms=146.0 at 8384 rows -- the per-wave launch of the convert + Marlin calls over all 8384
#: rows (1028 rows / 12 experts a window: 0.48 ms a window; 8384 / 1: 1.5 ms) became 146 / (48 x 8384) per expert-row, i.e.
#: FORMHP-PFBAL per_expert_ms:3.0664 (host 0.0162): no cold expert could ever go to a 3080 again (frozen like formb59)
MIN_CET_EXPERTS_PER_WINDOW = 4
#: rows a peer stages at most per window when it did not publish its ring (its FLLIPER_FORMHP_COLD_STREAM_WAVE)
START_PEER_CAP = 32
#: nemochonk-422b-1225: experts a window of a short prompt stages in a card's free memory while experts live in its lent rows (nacht60: up to 200 rows one a window or none, 200 to 400 rows 3.6)
SMALL_RING = 4
#: formhp-pfbw-1026: seed of ST_CET per card (host, peer1, peer2) until this boot measured a round -- formb46
#: (boot_..._037bcf9507_1026_172326.D.log, 9920-row chunks, FORMHP-PREFILLCLOCK): host cold_compute 332.7 ms / (5629 experts x
#: 9920 rows) = 5.96e-6, peer1 181.7 / (1163 x 9920) = 1.57e-5, peer2 182.0 / (1137 x 9920) = 1.61e-5 ms per expert-row
START_CET_MS = (5.96e-6, 1.57e-5, 1.61e-5)


def start_cet_ms(n_cards: int) -> Tuple[float, ...]:
    """formhp-npeer-1104: the ST_CET seed per card -- START_CET_MS for the v2 board; a further peer takes the slower measured 3080's seed until
    its own round measures it (a seed, named as one; a V100's own figure comes from its first round)."""
    n = int(n_cards)
    return tuple(START_CET_MS[:n]) + (max(START_CET_MS[1:]),) * max(0, n - len(START_CET_MS))

_HDR = struct.Struct("<QQ" + "q" * 14)


def n_shared(experts: Sequence[Any]) -> int:
    """formhp-kvdb-1026: rows of a layer that live in the shared file -- the leading rows that are not a FORMHP-KVELASTIC
    RESERVE row (``_reserve``: uncommitted private rows behind the CPU tier, filled only by a demotion; host-only).

    nemochonk-1219 (e27, pin the reserve rows when the host RAM holds them): a RESERVE row marked for the boot pin
    (``_reserve_pin``, ``formhp_kv_elastic.plan_reserve_pin`` -- a prefix of the layer's reserve rows) IS a shared row: the region runs
    on through it, so the zero-copy views of the 5090 and the 3080s cover what the ladder demotes later. The count stops at the first
    lazy reserve row, and at a non-reserve row BEHIND the reserve rows (the S5e copies of a boot with a CPU rest stay host-only, as before)."""
    n = 0
    behind = False
    for e in experts:
        if getattr(e, "_reserve", False):
            if not getattr(e, "_reserve_pin", False):
                break
            behind = True
        elif behind:
            break
        n += 1
    return n


def carry_reserve_pin(old: Any, pe: Any) -> None:
    """nemochonk-1219 (e27): a pinned RESERVE row moved into the shared file keeps what makes it one (``rebind_rows`` builds a fresh row
    object): the reserve and pin markers, unfilled until a demotion writes it (``_filled``), and the page lock that is the FILE's --
    ``_arena_pinned`` (inside a registration the row does not own: ``release_cpu_row`` never MADV_DONTNEEDs it, kept_pinned),
    ``_row_pinned`` + ``_pin_settled`` (the write path registers nothing more for it: ``HostSwapStore._row_written``)."""
    pe._reserve = True
    pe._reserve_pin = True
    pe._filled = bool(getattr(old, "_filled", False))
    if hasattr(old, "_written_at"):
        pe._written_at = old._written_at
    pe._row_pinned = True
    pe._pin_settled = True
    pe._pin_addr = None
    pe._arena_pinned = True


def _pad64(n: int) -> int:
    return (int(n) + 63) // 64 * 64


def _align(n: int, a: int = ALIGN) -> int:
    return (int(n) + a - 1) // a * a


def layer_geometry(rows: Sequence[Any]) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...], int]]:
    """formhp-coldshape-1031: (gu shape, down shape, pitch) of ONE layer's shared rows -- the layer's own row form (GGUF: other ggml
    types per layer -> other row bytes per layer), pitch = gu padded to 64 + down padded to 64 (the bump allocator's record). None when
    the layer's own rows disagree (no lattice to plan: that layer stays private) or it has none."""
    if not len(rows):
        return None
    gu, dn = tuple(int(v) for v in rows[0].gu.shape), tuple(int(v) for v in rows[0].down.shape)
    for e in rows[1:]:
        if tuple(e.gu.shape) != gu or tuple(e.down.shape) != dn:
            return None
    return gu, dn, _pad64(int(np.prod(gu))) + _pad64(int(np.prod(dn)))


def _alloc_bytes(device: Any) -> int:
    """formhp-peerroom-fix-1104: the caching allocator's allocated bytes on ``device`` (a host-side counter: no device sync); 0 when unreadable."""
    try:
        return int(torch.cuda.memory_allocated(device))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


def _peer_prefetch_enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_COLD_PREFETCH.get())
    except Exception:  # noqa: BLE001 -- the knob missing (tests with a stub env): the default
        return True


#: formhp-peerring-1027: the 1-GB plan line (corridor 1024/1104 MiB, a PLAN target; hard is < 400 MiB) -- a
#: 3080's cold ring grows above the host's wave only out of VRAM above it
PEER_RING_PLAN_LINE_MIB = 1104
#: a peer window holds raw(l) + Marlin(l) + raw(l + 1, prefetch) of its share: 3 blobs per ring row
PEER_RING_BLOBS_PER_ROW = 3


def peer_ring_blobs() -> int:
    """formhp-422b-1222: blobs per ring row for the BOOT's format: a format whose cold converter offers ``views`` (EXL3: the staged row IS the arena row) holds
    raw(l) + raw(l + 1) = 2, every other one the three above."""
    try:
        from flliper.srt import formhp_expert_format as _ef

        return PEER_RING_BLOBS_PER_ROW - (1 if callable(getattr(_ef.current().cold_convert(), "views", None)) else 0)
    except Exception:  # noqa: BLE001 -- no boot format (a bare test): the general count
        return PEER_RING_BLOBS_PER_ROW


def staged_as_it_lies(fmt: Any) -> bool:
    """Does a partner card compute a staged expert of this format in the rows it came in (EXL3; GGUF, where no slot has guard rows behind it)? Then two buffers in turn are all its prompt windows stage in, and rows
    of its own arena can be these buffers (FORMHP-PARTNER-LEND)."""
    return str(getattr(fmt, "name", "")) == "exl3" or bool(getattr(fmt, "layout_identity", False)) and callable(getattr(fmt.cold_convert(), "views", None))


PEER_RING_MAX_DEFAULT = 64


def host_wave() -> int:
    """The cold experts the host's own stream takes at a time (``FLLIPER_FORMHP_COLD_STREAM_WAVE``)."""
    try:
        from flliper.srt.environ import envs

        return max(1, int(envs.FLLIPER_FORMHP_COLD_STREAM_WAVE.get()))
    except Exception:  # noqa: BLE001 -- unit context without the registry
        return max(1, int(os.environ.get("FLLIPER_FORMHP_COLD_STREAM_WAVE", 32)))


def peer_wave() -> int:
    """formhp-pfbal2-1031: the rows a 3080 stages per prefill window out of its BOOKED ring (``FLLIPER_FORMHP_PEER_COLD_WAVE``, default 64;
    0 = the host's ``FLLIPER_FORMHP_COLD_STREAM_WAVE``). The host's split cannot hand a 3080 more than this (ST_CAP): at 32 the peers took
    14 % of the cold experts and waited 75 % (formb227). The plan books it (``formhp_plan.peer_cold_ring_mib``) so the peer arena is sized
    around it -- a VRAM need is planned, never an unbooked peak."""
    try:
        from flliper.srt.environ import envs

        v = int(envs.FLLIPER_FORMHP_PEER_COLD_WAVE.get())
        host = int(envs.FLLIPER_FORMHP_COLD_STREAM_WAVE.get())
    except Exception:  # noqa: BLE001 -- unit context without the registry
        v = int(os.environ.get("FLLIPER_FORMHP_PEER_COLD_WAVE", 64))
        host = int(os.environ.get("FLLIPER_FORMHP_COLD_STREAM_WAVE", 32))
    return max(1, v if v > 0 else host)


def stall_fix_on() -> bool:
    """``FLLIPER_FORMHP_PFBAL_STALL_FIX`` (default on): fold the copy-stall rate only from stream-all-like rounds."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PFBAL_STALL_FIX.get())
    except Exception:  # noqa: BLE001
        raw = str(os.environ.get("FLLIPER_FORMHP_PFBAL_STALL_FIX", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


#: formhp-pfbalwarm-1101: build seconds of this process at the last fold (None = no fold yet), and the cold rounds skipped so far
_JIT_SEEN: List[Optional[float]] = [None]
JIT_SKIPPED = [0]
#: a window shorter than this is a cached Triton module load (logged "after 0.0s"), not a compile -- no reason to drop a round
JIT_SKIP_MIN_S = 0.05


def _jit_round_skip() -> bool:
    """formhp-pfbalwarm-1101 (``FLLIPER_FORMHP_PFBAL_JIT_SKIP``, default on): True when this process spent more than
    ``JIT_SKIP_MIN_S`` in a JIT cold-build window since the previous fold (or since start, for the first one) -- that round's
    times are a compile, not a rate. The first call primes the reading at 0 build seconds of the process."""
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_PFBAL_JIT_SKIP.get()):
            return False
    except Exception:  # noqa: BLE001 -- bare unit context: the default (on)
        pass
    try:
        from flliper.srt.utils.jit_cold_build import cold_build_seconds

        now = float(cold_build_seconds())
    except Exception:  # noqa: BLE001 -- no build accounting: never skip
        return False
    prev = _JIT_SEEN[0] if _JIT_SEEN[0] is not None else 0.0
    _JIT_SEEN[0] = now
    if now - prev > JIT_SKIP_MIN_S:
        JIT_SKIPPED[0] += 1
        logger.info("FORMHP-PFBAL JIT-SKIP: %.2f s of JIT cold build fell into this prefill round -- its times are a compile, "
                    "not folded into the rates (skipped %d round(s) so far; FLLIPER_FORMHP_PFBAL_JIT_SKIP=0 = fold)",
                    now - prev, JIT_SKIPPED[0])
        return True
    return False


def peer_ring_max() -> int:
    """formhp-peerring-1027: the most cold rows a 3080 stages per prefill window (FLLIPER_FORMHP_PEER_COLD_RING, default 64);
    the ring in use grows to it from the host's wave only out of VRAM above PEER_RING_PLAN_LINE_MIB."""
    try:
        from flliper.srt.environ import envs

        v = int(envs.FLLIPER_FORMHP_PEER_COLD_RING.get())
    except Exception:  # noqa: BLE001 -- unit context without the registry: the env or the default
        v = int(os.environ.get("FLLIPER_FORMHP_PEER_COLD_RING", PEER_RING_MAX_DEFAULT))
    return max(1, v)


def _stream_all_host_only() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_STREAM_ALL_HOST_ONLY.get())
    except Exception:  # noqa: BLE001 -- the knob missing (tests with a stub env): the default
        return True


def peer_cold_enabled() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PEER_COLD.get())


#: qwen-1225 (FORMHP-PEERCOLD-PASS): does a prompt's pass deal its cold experts to the partner cards out of the CPU tier's own rows (:class:`HostPeerCold`)? auto (default) = not where the host's Marlin ring is
#: shared with them (``formhp_pf_relief``: a wide pass hands them those experts from it, a narrow one takes them on the host card), nor while no expert lies in host RAM; 1 = every pass, as before; 0 = none.
#: Read at the first window of a pass (``FormhpHostRuntime._deal_or_not``).
PASS_ENV = "FLLIPER_FORMHP_PEER_COLD_PASS"
#: the board's word for it, header word 6: 0 = every pass does (a board that says nothing), else 2 x round + w: from that round on it does (w = 0) or does not (w = 1), before that round the other way
PASS_WORD = 6


def pass_way(env: Optional[Mapping[str, str]] = None) -> str:
    raw = str((os.environ if env is None else env).get(PASS_ENV, "") or "").strip().lower()
    return "1" if raw in ("1", "on", "true", "yes") else "0" if raw in ("0", "off", "false", "no") else "auto"


def deals_in(share: Any, round_no: int) -> bool:
    """PEER, behind the arrival of a request of prefill round ``round_no``: does the host deal cold rows in it (and stamp them, window by window)?"""
    says = getattr(share, "deals", None)
    return bool(says(int(round_no))) if says is not None else bool(getattr(share, "active", False))


def vram_board_enabled() -> bool:
    """formhp-vramboss-s4d-1109 D0b ``FLLIPER_FORMHP_PEER_VRAM_BOARD`` (default ON): without a cold share the peers' VRAM figures still reach the host on a
    board-only share (``open_cold_share(board_only=True)``). 0 = the host sees no peer figure unless the cold share exists (the 7xa state)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_VRAM_BOARD.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the default (on)
        return str(os.environ.get("FLLIPER_FORMHP_PEER_VRAM_BOARD", "1")).strip().lower() not in ("0", "false", "off", "no")


# ---------------------------------------------------------------------------------------------------------------------
# the shared file
# ---------------------------------------------------------------------------------------------------------------------
class ColdShare:
    """The mapped file on one rank. Layout: header | owners int64 [L, R+1] (col 0 = stamp) | fail int64 [2, L, 2] (seq, word: what became of the
    peer's share in its answers of that window, :meth:`PeerColdExecutor.say`) |
    stats float64 [3, N_ST] | scales float32 [L, R, 2] | offs int64 [L, R, 2] (gu, down byte offset; -1 = not in the file) |
    rows int64 [L] | data (2 MiB aligned; every stamp / failure word holds seq + 1, so a fresh zeroed file never matches), bump-allocated by the host's CpuTier.place)."""

    def __init__(self, buf: Any, layout: Mapping[str, Any], *, path: str = "", keep: Any = None):
        self.buf = buf
        self.keep = keep
        self.path = path
        self.layout = dict(layout)
        L, R = int(layout["layers"]), int(layout["rows"])
        self.L, self.R = L, R
        self.gu_shape = tuple(int(v) for v in layout["gu_shape"])
        self.down_shape = tuple(int(v) for v in layout["down_shape"])
        self.size = int(layout["size"])
        #: formhp-npeer-1104: host + peers of this board (N_CARDS without ``n_cards`` in the layout = the v2 board)
        self.n_cards = n_cards_of(layout)
        self._geo_src: Any = None   # formhp-coldshape-1031: the parsed region table (rebuilt when layout["regions"] is another object)
        self._geo: Dict[int, Tuple[int, int, Tuple[int, ...], Tuple[int, ...], int, int]] = {}
        off = HEADER_BYTES

        def take(dtype, shape):
            nonlocal off
            n = int(np.prod(shape)) * np.dtype(dtype).itemsize
            a = np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape)), offset=off).reshape(shape)
            off = _pad64(off + n)
            return a

        self.header = np.frombuffer(buf, dtype=np.int64, count=HEADER_BYTES // 8, offset=0)
        self.owners = take(np.int64, (L, R + 1))
        self.fail = take(np.int64, (self.n_cards - 1, L, 2))     # one row per peer seat (v2: 2)
        self.stats = take(np.float64, (self.n_cards, N_ST))     # one row per card (v2: 3)
        self.scales = take(np.float32, (L, R, 2))
        self.offs = take(np.int64, (L, R, 2))
        self.rows = take(np.int64, (L,))
        # formhp-zc3-1027: the decode zero-copy board. The host writes it at round boundaries only; a 3080's split kernel reads it live
        # (mapped, volatile) after the round's request: owner tables [2, L, R] (int8 owner codes, ring entry picks one), the rows' scales
        # [3, L, R] (sg, su, sd -- a swap rewrites them with the row), the announcement ring, the peers' ready words.
        self.zc_owner = take(np.int8, (2, L, R))
        self.zc_scale = take(np.float32, (3, L, R))
        self.zc_ring = take(np.int64, (ZC_RING,))
        self.zc_ctl = take(np.int64, (zc_ctl_words(self.n_cards),))
        if layout.get("ram_share"):      # nemochonk-422b-1225 (FORMHP-RAM-SHARE): what a partner computed of the experts in host RAM, a word a layer and round, and what it says about itself
            from flliper.srt.layers.moe import formhp_ram_share as _rs

            self.ram_taken = take(np.int64, (_rs.SEATS, _rs.RING, L))
            self.ram_ctl = take(np.int64, (_rs.SEATS, _rs.CTL))
        self.data_off = _align(off)
        if self.data_off > self.size:
            raise ValueError(f"shared cold file of {self.size} B cannot hold its board ({self.data_off} B)")
        self._bump = self.data_off
        self.flat = torch.frombuffer(buf, dtype=torch.uint8)
        self.alloc_failures = 0

    # -- layout --------------------------------------------------------------------------------------------------
    @staticmethod
    def layout_for(cpu_arenas: Mapping[int, Sequence[Any]], n_cards: int = N_CARDS, ram_share: bool = False,
                   later: Optional[Mapping[int, Mapping[int, int]]] = None) -> Dict[str, Any]:
        """The plan of the file: board, then ONE region per layer in sorted layer order, each region 2 MiB aligned and carrying THE
        LAYER'S OWN row form (formhp-coldshape-1031: ``regions[layer] = (offset, rows, gu_shape, down_shape, pitch)``; a checkpoint with
        per-layer formats -- GGUF: gate/up IQ3_S x47 + IQ4_XS x1, down IQ4_NL x43 + Q8_0 x5 -- has other row bytes per layer, and the one
        row form of the first layer left the five odd layers private on the host: no 3080 computed or streamed their cold rows, and the host
        held them twice). A uniform format (NVFP4, grouped) yields byte for byte the file it always did: every layer's pitch is the one
        pitch. ``gu_shape`` / ``down_shape`` / ``expert_bytes`` stay as the DEFAULT row form (first layer) and the per-row price.

        ``later`` = {card: {layer: rows}} (FORMHP-LATER-ROWS): areas behind the end that get their memory while the server runs. ``size`` stays the end of what the start fills, ``map_size`` is the file's."""
        layers = sorted(int(l) for l in cpu_arenas)
        L = (max(layers) + 1) if layers else 0
        R = max((len(v) + sum(int(n.get(l, 0)) for n in (later or {}).values()) for l, v in cpu_arenas.items()), default=0)
        e0 = next((v[0] for v in cpu_arenas.values() if len(v)), None)
        if e0 is None:
            raise ValueError("the CPU tier holds no expert: nothing to share")
        if not any(n_shared(v) for v in cpu_arenas.values()):
            # formhp-v100-standby-1106 (review 1107): only host-only RESERVE rows -- an empty CPU tier WITHOUT prefill copies. With
            # S5e copies the construction puts them FIRST (formhp_construct.place_reserve_and_copies): they are the leading shared
            # rows and the share is ON, as in the boots before 53e87b55e
            raise ValueError("the CPU tier holds no shared row: nothing to share (only host-only RESERVE rows)")
        gu, dn = tuple(e0.gu.shape), tuple(e0.down.shape)
        per = _pad64(int(np.prod(gu))) + _pad64(int(np.prod(dn)))
        nc = int(n_cards)   # formhp-npeer-1104: the board's cards (host + peers); N_CARDS = the v2 board, byte for byte
        board = HEADER_BYTES + sum(_pad64(n) for n in (L * (R + 1) * 8, (nc - 1) * L * 2 * 8, nc * N_ST * 8, L * R * 2 * 4,
                                                        L * R * 2 * 8, L * 8, 2 * L * R, 3 * L * R * 4, ZC_RING * 8, zc_ctl_words(nc) * 8))
        if ram_share:
            from flliper.srt.layers.moe import formhp_ram_share as _rs

            board += _pad64(_rs.SEATS * _rs.RING * L * 8) + _pad64(_rs.SEATS * _rs.CTL * 8)
        # formhp-peerzc-1031: WHERE each layer's region will be (the bump allocator of ``relocate_into_share``, replayed: sorted layers,
        # 2 MiB aligned starts). A 3080's captured zero-copy window over a format's own kernel bakes the mapped address of its rows at
        # CAPTURE time -- before the host relocated and published -- so the geometry is part of the layout every rank gets from the
        # gather; ``fmt_rows_ok`` checks it against what the host really published.
        regions: Dict[int, Tuple[int, int, Tuple[int, ...], Tuple[int, ...], int]] = {}
        bump = _align(board)
        rows_total = bytes_total = per_max = 0
        for l in sorted(int(x) for x in cpu_arenas):   # lazy reserve rows stay out (host RAM rule); pinned ones are shared rows (e27)
            lst = cpu_arenas[l]
            n = n_shared(lst)
            geo = layer_geometry(lst[:n]) if n else None
            if geo is None:   # no rows, or a layer whose OWN rows disagree: private, no region
                continue
            gu_l, dn_l, per_l = geo
            start = _align(bump)
            regions[l] = (start, n, gu_l, dn_l, per_l)
            bump = start + per_l * n
            rows_total += n
            bytes_total += per_l * n
            per_max = max(per_max, per_l)
        data = sum(_align(v[4] * v[1]) for v in regions.values())
        out = {"layers": L, "rows": R, "gu_shape": gu, "down_shape": dn, "size": _align(board) + data,
               "expert_bytes": (-(-bytes_total // rows_total) if rows_total else per),   # = the pitch for a uniform format
               "expert_bytes_max": per_max or per, "regions": regions}
        if nc != N_CARDS:      # formhp-npeer-1104: only a board other than the v2 one names its cards (the v2 layout stays as it was)
            out["n_cards"] = n_cards_of({"n_cards": nc})
        if ram_share:
            out["ram_share"] = 1
        if later:
            from flliper.srt.layers.moe.formhp_later_rows import lay_out

            out["later"], out["map_size"] = lay_out(regions, out["size"], later)
            out["host_pid"], out["born"] = os.getpid(), time.time_ns()       # (which server this is: in a container every one has the same process number)
        return out

    @staticmethod
    def layout_board_only(n_cards: int = N_CARDS) -> Dict[str, Any]:
        """formhp-vramboss-s4d-1109 D0b: the layout of a share that holds ONLY the board (no expert region, no data) -- the VRAM board of a boot whose
        CPU tier shares no row (NF Form B: 7xa ``FORMHP-PEERCOLD off ... nothing to share``). One dummy layer / row gives every board array a real shape;
        ``regions`` is empty, so the share stays INACTIVE (header[3] = 0: no peer waits for a cold owner stamp) and carries only the figures the peers
        publish (``formhp_peer_vram``: ST_PV_* columns of ``stats``). The board part is ``layout_for``'s own expression for L = R = 1."""
        nc = int(n_cards)
        L = R = 1
        board = HEADER_BYTES + sum(_pad64(n) for n in (L * (R + 1) * 8, (nc - 1) * L * 2 * 8, nc * N_ST * 8, L * R * 2 * 4, L * R * 2 * 8, L * 8,
                                                        2 * L * R, 3 * L * R * 4, ZC_RING * 8, zc_ctl_words(nc) * 8))
        out = {"layers": L, "rows": R, "gu_shape": (1,), "down_shape": (1,), "size": _align(board), "expert_bytes": 64, "expert_bytes_max": 64,
               "regions": {}, "board_only": True}
        if nc != N_CARDS:
            out["n_cards"] = n_cards_of({"n_cards": nc})
        return out

    # -- formhp-coldshape-1031: the row form of ONE layer ----------------------------------------------------------------
    def _geometry(self) -> Dict[int, Tuple[int, int, Tuple[int, ...], Tuple[int, ...], int, int]]:
        """{layer: (start, rows, gu_shape, down_shape, pitch, down_off)} parsed from ``layout["regions"]`` (a legacy two-field entry
        (start, rows) takes the layout's default row form; no table = {})."""
        src = self.layout.get("regions")
        if src is not self._geo_src:
            geo = {}
            for l, v in dict(src or {}).items():
                if len(v) >= 5:
                    gu_l, dn_l, pitch = (tuple(int(x) for x in v[2]), tuple(int(x) for x in v[3]), int(v[4]))
                else:
                    gu_l, dn_l, pitch = self.gu_shape, self.down_shape, self.row_pitch
                geo[int(l)] = (int(v[0]), int(v[1]), gu_l, dn_l, pitch, _pad64(int(np.prod(gu_l))))
            self._geo, self._geo_src = geo, src
        return self._geo

    def geometry_of(self, layer: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], int, int]:
        """(gu_shape, down_shape, pitch, down_off) of ``layer``'s rows; a layer without a planned region takes the default row form."""
        g = self._geometry().get(int(layer))
        if g is None:
            return self.gu_shape, self.down_shape, self.row_pitch, self.down_off
        return g[2], g[3], g[4], g[5]

    @property
    def expert_bytes(self) -> int:
        """Bytes of one shared row, averaged over the file's rows (the pitch itself for a uniform format): the price of a cold row."""
        return int(self.layout["expert_bytes"])

    @property
    def expert_bytes_max(self) -> int:
        """formhp-coldshape-1031: bytes of the LARGEST row form of any layer: what a peer's ring must be sized by (its buffers take the
        layer's own row form, the next layer may be the big one)."""
        return int(self.layout.get("expert_bytes_max", self.layout["expert_bytes"]))

    def thp_mib(self) -> float:
        """MiB of this mapping backed by 2 MiB pages (``/proc/self/smaps``: ShmemPmdMapped / FilePmdMapped); -1 = unreadable."""
        lo = self.base_ptr()
        try:
            n, cur = 0, False
            with open("/proc/self/smaps") as f:
                for line in f:
                    head = line.split(None, 1)[0]
                    if "-" in head and not head.endswith(":"):
                        a, b = (int(x, 16) for x in head.split("-"))
                        cur = a <= lo < b
                    elif cur and (head == "ShmemPmdMapped:" or head == "FilePmdMapped:"):
                        n += int(line.split()[1])
            return n / 1024.0
        except (OSError, ValueError):
            return -1.0

    @property
    def active(self) -> bool:
        return int(self.header[3]) == 1

    def deal(self, round_no: int, on: bool) -> None:
        """HOST, before the first request of prefill round ``round_no``: from it on the partner cards get cold rows, or none. They read it behind that request, as they read the owners' stamps."""
        self.header[PASS_WORD] = 2 * int(round_no) + (0 if on else 1)

    def deals(self, round_no: int) -> bool:
        """Are cold rows dealt in prefill round ``round_no``? The word names the round it holds from: a card that is still at the round before goes by what held then."""
        word = int(self.header[PASS_WORD])
        return self.active and (word == 0 or (int(round_no) >= word >> 1) != bool(word & 1))

    @property
    def peer_cards(self) -> Tuple[int, ...]:
        """formhp-npeer-1104: this board's peer cards (1 .. n_cards - 1)."""
        return peer_cards(self.n_cards)

    def header_mismatch(self) -> str:
        """formhp-npeer-1104: '' when the published header is this board's (magic, version of its card count, cards on a v3 board), else what
        differs -- a peer that maps a board of another card count must stop by name, never read rows at shifted indices."""
        if int(self.header[3]) != 1 or int(self.header[0]) != MAGIC:   # not published by ``publish`` (a test board set active by hand): no verdict
            return ""
        want_v = board_version(self.n_cards)
        got = (int(self.header[0]), int(self.header[1]), int(self.header[4]), int(self.header[5]))
        want = (MAGIC, want_v, self.n_cards if want_v == VERSION_NPEER else 0, N_ST)
        return "" if got == want else f"board header (magic, version, cards, stats width) {got} != {want} of this layout ({self.n_cards} cards)"

    def base_ptr(self) -> int:
        return int(self.flat.data_ptr())

    # -- host: placement -----------------------------------------------------------------------------------------
    def alloc(self, nbytes: int) -> Optional[memoryview]:
        """A 2 MiB aligned region of ``nbytes`` for one ``CpuTier.place`` batch (one layer); None when the file is full (that
        batch then takes its private mapping and its rows stay host-only, counted)."""
        start = _align(self._bump)
        if start + int(nbytes) > self.size:
            self.alloc_failures += 1
            return None
        self._bump = start + int(nbytes)
        return memoryview(self.buf)[start : start + int(nbytes)]

    def publish(self, placed: Mapping[int, Sequence[Any]]) -> Tuple[int, int]:
        """Host, after placement: the byte offset of every placed expert's gu/down (-1 when it lives outside the file) and the
        rows per layer; then the header goes ACTIVE. Returns (rows in the file, rows outside)."""
        base, end = self.base_ptr(), self.base_ptr() + self.size
        inside = outside = 0
        self.offs[:] = -1
        for layer, experts in placed.items():
            self.rows[int(layer)] = len(experts)
            gsh, dsh = self.geometry_of(int(layer))[:2]   # formhp-coldshape-1031: the layer's own row form
            for r, e in enumerate(experts):
                pg, pd = int(e.gu.data_ptr()), int(e.down.data_ptr())
                if base + self.data_off <= pg < end and base + self.data_off <= pd < end and tuple(e.gu.shape) == gsh \
                        and tuple(e.down.shape) == dsh:
                    self.offs[int(layer), r] = (pg - base, pd - base)
                    self.scales[int(layer), r] = (float(e.sg), float(e.sd))
                    self.zc_scale[:, int(layer), r] = (float(e.sg), float(e.su), float(e.sd))
                    inside += 1
                else:
                    outside += 1
        self.owners[:] = NO_OWNER
        self.owners[:, 0] = 0  # stamps are seq + 1: 0 = never stamped
        self.fail[:] = 0
        self.header[0], self.header[1], self.header[2] = MAGIC, board_version(self.n_cards), self.size
        if self.n_cards > N_CARDS:   # formhp-npeer-1104: a board of N partner cards names its cards; host + two peers leaves header[4] at 0
            self.header[4] = self.n_cards
        self.header[5] = N_ST   # formhp-peerroom-fix-1104: the stats width every rank must agree on
        self.header[3] = 1
        return inside, outside

    # -- formhp-peerzc-1031: the arena's row lattice (a format's own zero-copy kernel reads strided mapped views) ---------------
    @property
    def row_pitch(self) -> int:
        """Bytes between row r and row r + 1 of a layer's region (gu padded to 64, then down padded to 64) -- of the DEFAULT row form;
        a layer's own is ``geometry_of(layer)`` (formhp-coldshape-1031)."""
        return int(self.layout["expert_bytes"])

    @property
    def down_off(self) -> int:
        """Byte offset of a row's down blob from its gu blob (DEFAULT row form; a layer's own: ``geometry_of(layer)``)."""
        return _pad64(int(np.prod(self.gu_shape)))

    def regions(self) -> Dict[int, Tuple[int, int]]:
        """{layer: (region start offset in the file, rows)} as the host's layout planned it ({} = the layout predates the table)."""
        return {l: (g[0], g[1]) for l, g in self._geometry().items()}

    def fmt_rows_ok(self) -> np.ndarray:
        """bool [L, R]: the rows a strided zero-copy view over the PLANNED lattice reads correctly -- the host published them inside
        the file (``offs``) at exactly ``region + r * pitch`` (gu) and ``+ down_off`` (down). Pure function of the board: the host's plan
        (``ZcHost.peers_ready``) and each 3080's activation read the same bytes, so both sides agree which rows a peer may own."""
        ok = np.zeros((self.L, self.R), dtype=bool)
        reg = self.regions()
        if not reg:
            return ok
        first = paged_from(self.layout.get("regions") or {})
        for l, (start, n) in reg.items():
            if not 0 <= l < self.L:
                continue
            _gsh, _dsh, pitch, doff = self.geometry_of(l)   # formhp-coldshape-1031: the layer's own pitch
            n = min(int(n), self.R)
            r = np.arange(n, dtype=np.int64)
            g, d = self.offs[l, :n, 0], self.offs[l, :n, 1]
            ok[l, :n] = (g == start + r * pitch) & (d == start + r * pitch + doff)
            ok[l, first.get(l, n):] = False                     # rows that may be paged out: no card may read them in place
        return ok

    #: ds41-1227 (:func:`register_share`): the (offset, bytes) this process has page-locked for its card, None = nobody has asked yet, of how many; {layer: its first row that is not}, {} = all are
    spans: Optional[List[Tuple[int, int]]] = None
    spans_of = 0
    first_out: Mapping[int, int] = {}

    def rows_here(self) -> np.ndarray:
        """bool [L, R]: the rows THIS process's card may read in place: :meth:`fmt_rows_ok`, less those its driver did not take."""
        ok = self.fmt_rows_ok()
        for l, r in self.first_out.items():
            ok[int(l), int(r):] = False
        return ok

    # -- peers: views --------------------------------------------------------------------------------------------
    def expert_view(self, layer: int, row: int):
        """ggml expert ``(layer, row)`` as views into the mapping (``None`` when the row is not in the file)."""
        og, od = (int(v) for v in self.offs[layer, row])
        if og < 0 or od < 0:
            return None
        sg, sd = (float(v) for v in self.scales[layer, row])
        return self.view_at(layer, og, od, sg, sg, sd)

    def view_at(self, layer: int, og: int, od: int, sg: float, su: float, sd: float):
        """The expert whose gate/up bytes lie at ``og`` and whose down bytes lie at ``od`` of the file, whatever the board says of the row (nemochonk-1223: before the publication)."""
        from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import row_view   # formhp-expfmt-more-1030: the boot format's rows

        gsh, dsh = self.geometry_of(layer)[:2]   # formhp-coldshape-1031: the layer's own row form
        return row_view(layer, self.flat[og : og + int(np.prod(gsh))].view(gsh), self.flat[od : od + int(np.prod(dsh))].view(dsh), sg, su, sd)


#: FLLIPER_FORMHP_COLD_PAGED_GIB (default 0 = none): so many GiB of the CPU tier's rows, the last ones of every layer, are neither registered with CUDA nor locked: under
#: memory pressure the kernel moves the least used of them to the swap device and reads them back when the processor computes them. For a model whose experts and the
#: driver's page lists (some 48 B a 4 KiB page and registering process) do not fit the host together. No card reads these rows in place (``fmt_rows_ok``); a copy of one is staged.
PAGED_ENV = "FLLIPER_FORMHP_COLD_PAGED_GIB"
_PAGE = 4096


def paged_from(regions: Mapping[int, Sequence[Any]]) -> Dict[int, int]:
    """{layer: first row that may be paged out}; the cut lies on a page boundary, so no row is half registered. {} = every row is pinned."""
    try:
        want = int(float(os.environ.get(PAGED_ENV, "") or 0) * 2**30)
    except ValueError:
        want = 0
    if want <= 0 or not regions:
        return {}
    out = {}
    for l, g in regions.items():
        n, pitch = int(g[1]), int(g[4])
        step = _PAGE // math.gcd(pitch, _PAGE)
        keep = max(0, n - -(-want // (len(regions) * pitch)))
        out[int(l)] = keep // step * step
    return out


def pin_ranges(layout: Mapping[str, Any]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """(offset, bytes) in the file: what a process registers, and what stays with the kernel (:data:`PAGED_ENV`)."""
    reg, size = layout.get("regions") or {}, int(layout["size"])
    first, pinned, paged, at = paged_from(reg), [], [], 0
    for l in sorted(first):
        cut, end = int(reg[l][0]) + first[l] * int(reg[l][4]), min(size, _align(int(reg[l][0]) + int(reg[l][1]) * int(reg[l][4])))
        if end > cut:
            pinned.append((at, cut - at))
            paged.append((cut, end - cut))
            at = end
    if at < size:
        pinned.append((at, size - at))
    return [r for r in pinned if r[1] > 0], paged


#: GB/s at which the driver takes a row nobody registered over the link: through its own staging buffer, inside the copy call (5.13 ms an expert of 11.1 MB, regression over 31 passes, 27.12.)
FAR_COPY_GBPS = 2.2
#: ds41-1228: ms the thread stands in front of the first of them: the driver lets the card do all that was queued before it. A wide pass of DeepSeek-V4.1 had 10 to 24 such calls, 6 to 135 ms each (50 in the middle), its
#: other 75 to 170 took 0.1 to 0.9
FAR_STAND_MS = 50.0
#: (also in the switch file, read at every window) 0 = the cards load such a row of a routed window themselves, ``routed`` = of a wide one alone
FAR_CPU_ENV = "FLLIPER_FORMHP_PAGED_TO_CPU"


def far_to_cpu_on(wide: bool = False) -> bool:
    v = str(os.environ.get(FAR_CPU_ENV, "1") or "1").strip().lower()
    return v not in ("0", "false", "no", "off") and not (wide and v == "routed")


def far_to_load(cost_ms: Mapping[int, float], expert_bytes: int) -> List[int]:
    """ds41-1228: rows that no process registered, with what the processor would take for each: the ones the card loads all the same. The processor computes beside the window, the call holds the thread that serves all cards:
    only where all of them together take longer than that. Through the landing place (FORMHP-LANDED) nobody stands: whichever takes it longer than such a row's bytes."""
    from flliper.srt.layers.moe import formhp_landed as _landed

    row, stand = float(expert_bytes) / (FAR_COPY_GBPS * 1e6), 0.0 if _landed.usable() else FAR_STAND_MS
    heavy = [int(r) for r, c in cost_ms.items() if c > row]
    return sorted(heavy) if sum(cost_ms[r] for r in heavy) > stand + row * len(heavy) else []


def trade_paged(split: Dict[int, List[int]], first: int, bare: Iterable[int], cnt: Optional[Mapping[int, float]] = None, comp_ms: Optional[Sequence[float]] = None,
                room_ms: Optional[Mapping[int, float]] = None, keep: Iterable[int] = (), can: Optional[Callable[[int], bool]] = None) -> Tuple[int, int]:
    """ds41-1227: the rows no process registered (row ``first`` of the layer and those behind it, :data:`PAGED_ENV`) go to the cards of ``bare``, whose processes registered none (:data:`PIN_V100_ENV` = 0): to
    them every row is alike. To a card that registered the others they are not: the driver stages such a row inside the copy call, behind all that its copy stream still has to do, and the thread that serves the
    card stands there. They are the coldest of their layer and so the last of its copies: one is enough to wait for all of them (65 wide passes of 27.12. spent 67 % of their copies' time in the copy calls,
    17 passes without such rows 5 %).

    One for one: every card loads as many rows as the split found for it. ``cnt`` = the token rows of a row (a routed window): the row with as many or a few more is given back; where only one with fewer is left, the
    trade costs that card ``comp_ms`` a token row more and is made within its ``room_ms`` alone -- what it has left until the host card is done by the split's own prices. ``keep`` = rows whose bytes are on
    the host card already. ``can(row)`` = a partner card can read the row at all: one that cannot be read there stays (its bytes are the host process's own, the card would compute with others). The host card's
    rows first: its thread serves all the others. -> (rows traded, rows that stay where they were: loaded as before)"""
    bare, keep = [v for v in bare if split.get(v)], set(keep)
    far = [(c, r) for c in sorted(split) if c not in bare for r in split[c] if r >= first and r not in keep]
    if not far or not bare:
        return 0, len(far)
    n_of = (lambda r: 0.0) if cnt is None else (lambda r: float(cnt.get(r, 0.0)))
    have = {v: sorted((n_of(r), r) for r in split[v] if r < first) for v in bare}
    room = {v: float((room_ms or {}).get(v, 0.0)) for v in bare}
    traded = 0
    for c, r in sorted(far, key=lambda x: (x[0] != CARD_HOST, -n_of(x[1]), x[1])):
        if can is not None and not can(r):
            continue
        n, best = n_of(r), None
        for v in bare:
            if have[v]:
                j = min(bisect.bisect_left(have[v], (n, -1)), len(have[v]) - 1)
                more = max(0.0, n - have[v][j][0]) * float(comp_ms[v] if comp_ms is not None else 0.0)
                key = (more, abs(have[v][j][0] - n), -len(have[v]), v)
                if more <= room[v] and (best is None or key < best[0]):
                    best = (key, v, j)
        if best is not None:
            (more, *_), v, j = best
            q = have[v].pop(j)[1]
            room[v] -= more
            split[c][split[c].index(r)], split[v][split[v].index(q)] = q, r
            traded += 1
    return traded, len(far) - traded


def part_mapping(share: "ColdShare") -> List[Tuple[int, int]]:
    """Give the rows that may be paged out mappings of their own (FORMHP-PIN-LOCK locks a mapping whole) -> the (address, bytes) this process registers."""
    pinned, paged = pin_ranges(share.layout)
    if paged:
        libc = ctypes.CDLL(None, use_errno=True)
        for off, n in paged:
            if libc.madvise(ctypes.c_void_p(share.base_ptr() + off), ctypes.c_size_t(n), 16):      # MADV_DONTDUMP: a flag of its own is a mapping of its own
                raise OSError(ctypes.get_errno(), "madvise of the rows that may be paged out")
        logger.info("%s PAGED: %.2f of %.2f GiB of the shared rows are not pinned, the kernel may move their least used to the swap device (%s)", MARK,
                    sum(n for _o, n in paged) / 2**30, share.size / 2**30, PAGED_ENV)
    return [(share.base_ptr() + off, n) for off, n in pinned]


#: the part of every layer's rows, its least used, that is registered last, and the bytes of one such range at least
TAIL, TAIL_BYTES = 0.1, 64 << 20


def share_cuts(layout: Mapping[str, Any], tail: float = TAIL, paged: Optional[Mapping[int, int]] = None) -> List[Tuple[int, int]]:
    """(offset, bytes): the whole file in the order its ranges are registered when the driver does not take it in one: the board and the first rows of every layer, a range a layer; then the rows behind them, a few of
    every layer in turn, so that what is left when the driver has enough are the least used rows of all of them. No row lies across two ranges -- a copy over two registrations is no page-locked one to the driver.
    ``paged`` (:func:`paged_from`): a layer's rows from there on lie in none."""
    reg, size, heads, tails, at = layout.get("regions") or {}, int(layout["size"]), [], [], 0
    for l in sorted(reg):
        start, n, pitch = int(reg[l][0]), int(reg[l][1]), int(reg[l][4])
        behind = min(size, _align(start + n * pitch))
        cut = min(n, int((paged or {}).get(l, n)))               # (on a page boundary, as :func:`paged_from` has it)
        n, end, step = cut, behind if cut == n else start + cut * pitch, _PAGE // math.gcd(pitch, _PAGE)
        step *= max(1, -(-TAIL_BYTES // (step * pitch)))
        cuts = [start + r * pitch for r in range(int(n * (1.0 - tail)) // step * step, n, step)] + [end]
        heads.append((at, cuts[0] - at))
        tails.append([(a, b - a) for a, b in zip(cuts, cuts[1:])])
        at = behind
    if at < size:
        heads.append((at, size - at))
    return [c for c in heads if c[1] > 0] + [t[j] for j in range(max(map(len, tails), default=0)) for t in tails if j < len(t)]


def register_share(share: "ColdShare", register: Optional[Callable[[int, int], bool]] = None, unregister: Optional[Callable[[int], Any]] = None) -> List[Tuple[int, int]]:
    """ds41-1227: page-lock the shared rows for this process's card, once -> the (offset, bytes) that are.

    In one call, unless the driver refuses or the file is so large that nothing else would fit behind it (``_large_arena``): then range by range (:func:`share_cuts`) until it refuses one, and the last ones go back until
    ``SPARE_PIN_BYTES`` are free for others. Starts 42 and 43 of the DeepSeek-V4.1 (27.12.): one call for 88.37 GiB, refused, and the first card took no expert out of host RAM in the decode; three seconds
    later 43 ranges with 87.1 GiB of the same file went through, with 8.3 GiB of the host's memory available both times. What stays out is locked in RAM and named in ONE warning.

    Rows that may be paged out (:data:`PAGED_ENV`) are in no process's ranges. The others go in a call a layer where the driver has room for them and for all that is page-locked later (``formhp_registered.leave``), else
    range by range as well: those of them that stay out come on top of the paged ones, the next in the order of use."""
    from flliper.srt.layers.moe import formhp_cold_stream as _cs
    from flliper.srt.layers.moe import formhp_transport as _tr

    if share.spans is not None:
        return share.spans
    register, unregister, base = register or _tr.register_host_range, unregister or _tr.unregister_host_range, share.base_ptr()
    if _tr.is_registered_range(base, share.size):                 # (the zero-copy assist of a processor format, ``formhp_zc.register_arenas``)
        share.spans, share.spans_of = [(0, share.size)], 1
        return share.spans
    paged = sum(n for _o, n in pin_ranges(share.layout)[1])
    whole = [(p - base, n) for p, n in part_mapping(share)]
    _reckon(whole)
    cuts, got, why = whole, [], ""
    pieces = _cs._pin_pieces_on() and bool(share.layout.get("regions"))
    if not pieces or (not _leave(0, sum(n for _o, n in whole)) if paged else not _cs._large_arena(share.size)):
        got = [(o, n) for o, n in whole if register(base + o, n)]
    if len(got) < len(whole) and pieces:
        for o, _n in got:
            unregister(base + o)
        reg = share.layout["regions"]
        first = paged_from(reg)
        rows = sum(min(int(g[1]), first.get(int(l), int(g[1]))) * int(g[4]) for l, g in reg.items())
        # (the ranges that may go back are the last rows of every layer: as many of them as will have to, or a whole layer would go behind them)
        tail = max(TAIL, min(0.5, 1.25 * _leave(_cs.SPARE_PIN_BYTES, sum(n for _o, n in whole)) / max(1, rows)))
        cuts, got = share_cuts(share.layout, tail, first), []
        for o, n in cuts:
            if not register(base + o, n):
                why = f"the driver took {sum(n for _o, n in got) / 2**30:.2f} GiB in {len(got)} ranges and refused the next one, of {n / 2**20:.0f} MiB"
                break
            got.append((o, n))
        free, need = 0, _leave(_cs.SPARE_PIN_BYTES) if why or paged or _cs._large_arena(share.size) else 0
        while len(got) > 1 and free < need:
            o, n = got.pop()
            unregister(base + o)
            free += n
        why = (why + f"; {free / 2**20:.0f} MiB were given back, for what else has to be page-locked") if why else f"{free / 2**20:.0f} MiB are left to what else has to be page-locked"
    share.spans, share.spans_of, have = got, len(cuts), set(got)
    out = [(o, n) for o, n in cuts if (o, n) not in have]
    if out:
        ends = sorted((o, o + n) for o, n in got)
        starts = [a for a, _b in ends]

        def inside(a: int, b: int) -> bool:
            i = bisect.bisect_right(starts, a) - 1
            return i >= 0 and b <= ends[i][1]

        first = {}
        for l, g in (share.layout.get("regions") or {}).items():
            r = next((r for r in range(int(g[1])) if not inside(int(g[0]) + r * int(g[4]), int(g[0]) + (r + 1) * int(g[4]))), None)
            if r is not None:
                first[int(l)] = r
        share.first_out = first
        _cs.lock_rest([(base + o, n) for o, n in out])
        logger.warning("%s NOT REGISTERED: %.2f of %.2f GiB of the experts in host RAM are not page-locked for this card (%s). They are the last rows, the least used, of %d of %d layers; a copy of one goes through the "
                       "driver's own buffer, at 8 to 10 GB/s instead of 16 to 27, and holds the thread that asks for it; no kernel reads them in place. Host memory available: %.1f GiB", MARK,
                       sum(n for _o, n in out) / 2**30, share.size / 2**30, why or f"the driver refused {len(out)} of {len(cuts)} ranges", len(first), len(share.layout.get("regions") or {}), _available_gib())
    return got


def _reckon(ranges: Sequence[Tuple[int, int]]) -> None:
    """The largest registration of all, the last but for some rings: does this card's driver take it beside what it has? (``formhp_registered``)"""
    from flliper.srt.formhp_registered import before

    before("the experts in RAM", sum(n for _at, n in ranges))


def _leave(least: int, coming: int = 0) -> int:
    """How much of it stays out, for what is page-locked later: ``least``, and what still grows. ``coming``: so much of it is not registered yet."""
    from flliper.srt.formhp_registered import leave

    return leave(least, coming)


def places_to_come() -> int:
    """The page-locked places through which rows nobody registered come to this card, made at the first such row (``formhp_landing``, ``formhp_ram_far``): 40 experts."""
    from flliper.srt import formhp_plan as fp
    from flliper.srt.layers.moe import formhp_landed, formhp_landing, formhp_ram_far

    try:
        if float(os.environ.get(PAGED_ENV, "") or 0) <= 0:
            return 0
    except ValueError:
        return 0
    return int(((formhp_landing.SLOTS if formhp_landed.on() else 0) + (formhp_ram_far.PLACES if formhp_ram_far.on() else 0)) * float(fp.expert_layer_bytes()))


def _available_gib() -> float:
    from flliper.srt.formhp_pf2b_formdirect import mem_available_bytes

    return (mem_available_bytes() or 0) / 2**30


#: FLLIPER_FORMHP_COLD_PIN_V100 (default 1): 0 = the V100 members do not register the shared rows. The driver keeps some 48 B a 4 KiB page and registration (measured; its user page array 8,
#: ``nvidia_pte_t`` 16, the memory descriptor's arrays; the same with 2 MiB pages: it counts 4 KiB ones): 1.0 GiB for 86 GiB, in EVERY process
#: that registers them. A V100 of a large model gains nothing by it: its driver registers some 87 GiB at most, and with the rows the shared ring its exchange loads from was
#: refused. Without them its loads take that ring, its cold prompt share is staged by the driver.
PIN_V100_ENV = "FLLIPER_FORMHP_COLD_PIN_V100"
#: FLLIPER_FORMHP_COLD_SHARE_DIR (default empty = a memfd): a directory the shared file is created in. For a tmpfs mounted ``huge=always``: the rows then lie in 2 MiB pages
#: whatever the host's ``shmem_enabled`` says, and the page tables of every process that maps them (0.17 GiB each for 86 GiB) are gone.
SHARE_DIR_ENV = "FLLIPER_FORMHP_COLD_SHARE_DIR"


def pins_share(role: str, marlin_card: bool) -> bool:
    """Does a rank register the whole shared file at the boot? Not the host (its cold stream does, piece by piece), a V100 member unless :data:`PIN_V100_ENV` = 0."""
    if role == "host":
        return False
    return bool(marlin_card) or str(os.environ.get(PIN_V100_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _share_dir(size: int) -> str:
    """:data:`SHARE_DIR_ENV` if the file fits there, "" = not asked for. A mapping that outgrows its tmpfs kills the process at the first write, so the room is asked for first."""
    d = os.environ.get(SHARE_DIR_ENV, "").strip()
    if d:
        st = os.statvfs(d)
        if st.f_bavail * st.f_frsize < int(size):
            raise OSError(f"{d} has {st.f_bavail * st.f_frsize / 2**30:.1f} GiB free, the shared rows need {int(size) / 2**30:.1f}")
    return d


def create_local(layout: Mapping[str, Any]) -> ColdShare:
    """An anonymous (single-process) share: tests and the in-process world."""
    mm = mmap.mmap(-1, _file_size(layout))
    return ColdShare(mm, layout, keep=mm)


def _file_size(layout: Mapping[str, Any]) -> int:
    return int(layout.get("map_size", layout["size"]))


def _map_file(path: str, size: int, ask_huge: bool = True) -> mmap.mmap:
    """``ask_huge`` False = no MADV_HUGEPAGE: a tmpfs mounted ``huge=always`` (:data:`SHARE_DIR_ENV`) hands out 2 MiB pages without it, those that are free. With it every page the kernel
    does not have in one piece is worth reclaiming for: DeepSeek-V4.1, 27.12. 17:02, 8 485 of 45 534 requests came through and 6.6 GiB of the server went to the swap while 44 GiB stood free."""
    fd = os.open(path, os.O_RDWR)
    try:
        mm = mmap.mmap(fd, size, flags=mmap.MAP_SHARED)
    finally:
        os.close(fd)
    with contextlib.suppress(OSError, AttributeError):
        if ask_huge:
            mm.madvise(mmap.MADV_HUGEPAGE)  # effective where the shm mount / shmem_enabled allows it (logged at boot)
    return mm


#: formhp-422b-1222: this rank's open cold file (``open_cold_share``): the buffer-swap lane writes a card's coldest expert back into its CPU rows
SHARE: Dict[str, Any] = {"share": None}


def open_cold_share(rv: Any, cpu_arenas: Optional[Mapping[int, Sequence[Any]]], *, directory: Optional[str] = None,
                    pin: bool = True, memfd: bool = True, board_only: bool = False,
                    later: Optional[Callable[[], Mapping[int, Mapping[int, int]]]] = None) -> Tuple[Optional[ColdShare], str]:
    """Collective over the TP group (boot only, same order on every rank). Rank 0 (the host, holding ``cpu_arenas``) creates the
    backing, every rank maps it ``MAP_SHARED`` (``madvise(MADV_HUGEPAGE)``), the group votes, the mapping is pinned in every
    process. ``(share, "")`` on every rank or ``(None, why)`` on every rank (uniform verdict).

    Backing: a ``memfd`` first -- it lives on the kernel's INTERNAL shmem mount, whose huge pages follow
    ``/sys/kernel/mm/transparent_hugepage/shmem_enabled`` (``advise`` on this host since 26.10.: the madvise gives 2 MiB pages;
    measured: 64 MiB memfd -> 64 MiB ShmemPmdMapped, a /dev/shm file -> 0, because a tmpfs MOUNT follows its own ``huge=``
    option); the peers open it as ``/proc/<host pid>/fd/<n>``. If any rank cannot, the group falls back to a file in
    ``directory`` (``FLLIPER_FORMHP_SHM_DIR``, default /dev/shm), unlinked after every rank mapped it.

    ``board_only`` (formhp-vramboss-s4d-1109 D0b): the share holds the board alone (``ColdShare.layout_board_only``; ``cpu_arenas`` not needed, nothing
    pinned) -- the peers' VRAM figures for a boot whose cold file does not exist."""
    tried: List[str] = []
    own_dir = not board_only and directory is None and bool(os.environ.get(SHARE_DIR_ENV, "").strip())
    for kind in ((("dir",) if own_dir else ()) + (("memfd", "file") if memfd else ("file",))):
        share, why = _open_round(rv, cpu_arenas, kind, directory, board_only=board_only, later=later)
        if share is not None:
            share.backing = kind
            share.pinned = False
            if pin and not board_only and torch.cuda.is_available():
                from flliper.srt.layers.moe.formhp_transport import register_host_range

                ranges = part_mapping(share)
                _reckon(ranges)
                share.pinned = all([bool(register_host_range(p, n)) for p, n in ranges])
            if not board_only:
                SHARE["share"] = share
            return share, ""
        tried.append(f"{kind}: {why}")
    return None, "; ".join(tried)


def _open_round(rv: Any, cpu_arenas: Optional[Mapping[int, Sequence[Any]]], kind: str,
                directory: Optional[str], board_only: bool = False, later: Any = None) -> Tuple[Optional[ColdShare], str]:
    d = directory or (os.environ.get("FLLIPER_FORMHP_SHM_DIR", "").strip() or "/dev/shm")
    err, path, layout, fd = "", "", None, -1
    if rv.rank == 0:
        try:
            if board_only:   # formhp-vramboss-s4d-1109 D0b: the board alone
                layout = ColdShare.layout_board_only(int(getattr(rv, "world", N_CARDS) or N_CARDS))
            else:
                if not cpu_arenas:
                    raise ValueError("the host holds no CPU tier arenas")
                from flliper.srt.layers.moe import formhp_ram_share as _rs

                layout = ColdShare.layout_for(cpu_arenas, n_cards=int(getattr(rv, "world", N_CARDS) or N_CARDS), ram_share=_rs.wanted(),   # formhp-npeer-1104
                                              later=later() if later is not None else None)
            if kind == "memfd":
                fd = os.memfd_create("formhp-peercold")
                os.ftruncate(fd, _file_size(layout))
                path = f"/proc/{os.getpid()}/fd/{fd}"
            else:
                d = _share_dir(int(layout["size"])) if kind == "dir" else d
                path = os.path.join(d, f"formhp-peercold-{os.getpid()}-{uuid.uuid4().hex[:8]}")
                with open(path, "wb") as f:
                    f.truncate(_file_size(layout))
            from flliper.srt import formhp_host_konto as _hk453

            _hk453.note_shared("cold_arena_shared", int(layout["size"]), f"shared cold arena created (host, {kind})")       # (453)
        except Exception as e:  # noqa: BLE001 -- the peers wait in the gather: never raise past it
            err, path = f"cannot create the shared cold arena ({kind}{'' if kind == 'memfd' else ' in ' + repr(d)}): {e}", ""
    got = rv.gather((path, err, layout))
    path, err0, layout = got[0]
    local, share = "", None
    if not err0 and path:
        try:
            if rv.rank == 0 and fd >= 0:
                mm = mmap.mmap(fd, _file_size(layout), flags=mmap.MAP_SHARED)
                with contextlib.suppress(OSError, AttributeError):
                    mm.madvise(mmap.MADV_HUGEPAGE)
            else:
                mm = _map_file(path, _file_size(layout), ask_huge=kind != "dir")
            if layout.get("later"):
                from flliper.srt.layers.moe.formhp_later_rows import small_pages

                small_pages(mm, layout)
            share = ColdShare(mm, layout, path=path, keep=mm)
        except Exception as e:  # noqa: BLE001
            local = f"cannot map {path}: {type(e).__name__}: {e}"
    votes = rv.gather(local)
    rv.barrier()
    if rv.rank == 0:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)  # every rank mapped it: the mappings keep the memory
        elif path:
            with contextlib.suppress(OSError):
                os.unlink(path)
    if err0 or not path:
        return None, err0 or "rank 0 reported no shared cold arena"
    if any(votes):
        return None, "; ".join(f"rank {r}: {v}" for r, v in enumerate(votes) if v)
    return share, ""


def relocate_into_share(share: ColdShare, cpu_arenas: Dict[int, List[Any]], *, threads: int = 8) -> Dict[str, Any]:
    """formhp-prefill3-1026: move the CPU tier's placed experts INTO the shared file (host, boot, before the door / the cold stream /
    the graphs take any address).

    Why: since formhp-swapbw-1026 the boot store places every CPU-tier expert straight into PRIVATE per-layer mappings
    (``formhp_cpu_store``, ``_placed``) and ``CpuTier.place`` hands them back as they are -- the shared file stayed EMPTY, the board
    inactive (formb31: ``FORMHP-PEERCOLD off: ... 11066 outside``), the 3080s computed no cold expert in prefill, and both peers
    still pinned the empty 28.55 GiB file (one extra resident copy in host RAM). Here every expert's ggml bytes are copied into
    the file (layer by layer, in ``alloc`` order -- the file's layout has exactly one region per layer), the expert objects are
    REBOUND in place (``lst[r] = ExpertGGML(view, ...)``, ``_placed``, ``_arena`` = the file's mapping: the host's cold stream pins
    the whole file once), and each layer's private mapping is closed once nothing references it (its RAM goes back at once).
    The door, the cold stream, the swaps and the peers then all read ONE copy. A layer whose region cannot be allocated keeps its
    private mapping (counted: its rows stay host-only, named by ``publish``). Returns the report for the log line.

    formhp-coldshape-1031: EVERY layer moves, each by its OWN row form (``layer_geometry`` of its rows: pitch, gu / down shapes -- a
    GGUF checkpoint has other row bytes per layer, five of 48 differ in the formb GGUF boot), into the region the layout planned for
    it. Only a layer whose own rows disagree with each other (no lattice) or whose region does not fit stays private. ``off_plan`` counts
    regions that landed elsewhere than planned (their rows are no peer rows: ``fmt_rows_ok``); ``row_shapes`` = distinct row forms."""
    from concurrent.futures import ThreadPoolExecutor

    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML, rebind_rows  # noqa: F401
    from flliper.srt.layers.moe.formhp_cpu_store import read_deferred_row

    t0 = time.perf_counter()
    rep = {"layers": 0, "experts": 0, "bytes": 0, "kept_private": 0, "closed": 0, "open": 0, "s": 0.0, "off_plan": 0, "row_shapes": 0}
    planned = share.regions()
    forms = set()
    olds: List[Any] = []
    plan: List[Tuple[int, List[Any], torch.Tensor, Tuple[Tuple[int, ...], Tuple[int, ...], int]]] = []
    for layer in sorted(cpu_arenas):
        lst = cpu_arenas[layer]
        n = n_shared(lst)  # formhp-kvdb-1026: the RESERVE rows behind stay private and untouched
        if not n:
            continue
        geo = layer_geometry(lst[:n])
        if geo is None:   # the layer's OWN rows disagree: no lattice
            rep["kept_private"] += n
            continue
        want = _align(share._bump)
        region = share.alloc(geo[2] * n)
        if region is None:
            rep["kept_private"] += n
            continue
        if planned and int(layer) in planned and planned[int(layer)][0] != want:
            rep["off_plan"] += n
        forms.add(geo[:2])
        plan.append((int(layer), lst, torch.frombuffer(region, dtype=torch.uint8), geo))
    rep["row_shapes"] = len(forms)

    def copy_layer(item):
        layer, lst, flat, (gu_shape, dn_shape, per) = item
        ng, nd = int(np.prod(gu_shape)), int(np.prod(dn_shape))
        new = []
        for r, e in enumerate(lst[:n_shared(lst)]):
            gu = flat[r * per : r * per + ng].view(gu_shape)
            dn = flat[r * per + _pad64(ng) : r * per + _pad64(ng) + nd].view(dn_shape)
            pin = bool(getattr(e, "_reserve_pin", False))
            if not pin or getattr(e, "_filled", False):
                # nemochonk-1219 (e27): an EMPTY pinned reserve row copies no byte -- it holds no expert (``_filled`` False: door-invisible,
                # never owned), a demotion writes it whole; copying its zero pages would only fault them in twice
                if not read_deferred_row(e, gu, dn):     # nemochonk-422b-1222: a row that waited for this place is read into it, never copied
                    gu.copy_(e.gu)
                    dn.copy_(e.down)
            pe = rebind_rows(e, gu, dn)   # formhp-expfmt-more-1030: keeps the row object's format (GGUF / grouped word)
            pe._arena = share.keep if share.keep is not None else share.buf
            pe._placed = True
            if pin:
                carry_reserve_pin(e, pe)
            new.append(pe)
        return layer, new

    keep_ids = {id(share.buf), id(share.keep)}
    pending: List[Any] = []

    def close(mms: List[Any]) -> List[Any]:
        left = []
        for mm in mms:
            try:
                mm.close()  # BufferError while a view still exports it: retried after one GC at the end, else counted
                rep["closed"] += 1
            except (BufferError, AttributeError, ValueError):
                left.append(mm)
        return left

    with ThreadPoolExecutor(max_workers=max(1, int(threads)), thread_name_prefix="formhp-peercold-relocate") as pool:
        # results arrive in layer order while the pool copies ahead: each layer is rebound and its private mapping closed as
        # soon as it is copied, so the host holds ~threads layers twice at most, never the whole tier
        for (layer, lst, _flat, lgeo), (_l, new) in zip(plan, pool.map(copy_layer, plan)):
            olds: List[Any] = []
            for e in lst[:len(new)]:
                mm = getattr(e, "_arena", None)
                if mm is not None and id(mm) not in keep_ids and all(mm is not o for o in olds):
                    olds.append(mm)
            e = None  # no loop variable keeps an old expert (and its private mapping) alive
            lst[:len(new)] = new  # IN PLACE (the reserve rows behind stay): every holder of the list sees the shared rows
            rep["layers"] += 1
            rep["experts"] += len(new)
            rep["bytes"] += len(new) * lgeo[2]
            rep["pinned_reserve"] = rep.get("pinned_reserve", 0) + sum(1 for x in new if getattr(x, "_reserve_pin", False))   # e27
            new = None
            pending.extend(close(olds))
            olds = []
    plan = []
    if pending:
        import gc

        gc.collect()
        pending = close(pending)
    rep["open"] = len(pending)
    rep["s"] = time.perf_counter() - t0
    if rep["experts"]:
        try:  # formhp-hostram-1027: FORMHP-HOSTMEM's cpu_arena now names the shared file (the private ranges are closed)
            from flliper.srt import formhp_hostmem as _fhm

            if rep["kept_private"] == 0 and rep["open"] == 0:
                _fhm.replace_regions("cpu_arena", share.base_ptr(), share.size)
            else:
                _fhm.register_region("cpu_arena", share.base_ptr(), share.size)
        except Exception:  # noqa: BLE001 -- an instrument never fails the boot
            pass
    return rep


def shmem_thp_state(path_hint: str = "/sys/kernel/mm/transparent_hugepage/shmem_enabled") -> str:
    """The kernel's shmem THP setting (``[never]`` -> the shared arena runs on 4 KiB pages; measured 26.10. on cores 17-23: the
    AVX2 kernel streams within ~5 % of the private THP arena, inside the noise of a loaded host)."""
    try:
        with open(path_hint) as f:
            s = f.read()
        i, j = s.find("["), s.find("]")
        return s[i + 1 : j] if 0 <= i < j else s.strip()
    except OSError:
        return "?"


# ---------------------------------------------------------------------------------------------------------------------
# the split
# ---------------------------------------------------------------------------------------------------------------------
def lpt_assign(rows: Sequence[int], counts: Optional[Mapping[int, float]], rates: np.ndarray, base_ms: Sequence[float],
               caps: Sequence[int], eligible: Optional[Callable[[int, int], bool]] = None,
               prefer: Optional[Sequence[int]] = None,
               per_expert_ms: Optional[Sequence[float]] = None) -> Tuple[Dict[int, List[int]], List[float]]:
    """Greedy longest-processing-time split of ``rows`` over the cards.

    ``rates[c]`` = (h2d ms/expert, convert ms/expert, compute ms/lookup) of card ``c``; ``base_ms[c]`` = the card's resident work of
    this window; ``caps[c]`` = experts the card may take (a peer's ring); ``counts[row]`` = routed lookups (None = uniform);
    ``eligible(card, row)`` = the card can read the row (a peer only rows in the shared file). Rows go in descending cost; each to
    the card with the smallest projected finish; ties (within 1e-9 ms) by ``prefer`` -- the 3080s first, the tier rule. Returns
    ({card: rows}, projected finish per card).

    formhp-pfbw-1026: TWO resources per card, not one. The copy runs on the card's copy engine (a side stream), the resident
    experts, the conversion and the compute on its SMs (the compute stream) -- they overlap. The old model added the resident work
    and every expert's ``max(h2d, convert)`` on ONE clock, so a card with a long resident share (a 3080: formb46 resident 10 ms a
    window at 9920 rows against the host tier's 3.4) looked busy on its link and its copies looked serial behind its resident
    experts. Now per card: ``link += h2d``; ``sm = max(sm, link) + convert + compute`` (an expert is converted once its bytes landed
    and the SMs are free); ``sm`` starts at ``base_ms``; the finish is ``sm``. ``per_expert_ms[c]`` (a stream-all window: no counts)
    is the compute of one streamed expert on card ``c`` (measured ms per expert-row x the window's rows); without it the compute is
    ``compute/lookup x counts[row]`` (1 lookup when counts is None, the old behaviour)."""
    n = len(base_ms)
    if prefer is None:   # formhp-npeer-1104: every peer card first (rank order), then the host -- (1, 2, 0) on the v2 board as before
        prefer = tuple(peer_cards(n)) + (CARD_HOST,)
    sm = [float(b) for b in base_ms]
    link = [0.0] * n
    taken = [0] * n
    out: Dict[int, List[int]] = {c: [] for c in range(n)}
    rank = {c: i for i, c in enumerate(prefer)}

    def cnt(r: int) -> float:
        return float(counts.get(r, 0.0)) if counts is not None else 1.0

    def cost(c: int, r: int) -> Tuple[float, float]:
        h, v, k = (float(x) for x in rates[c][:3])
        comp = float(per_expert_ms[c]) if (per_expert_ms is not None and counts is None) else k * cnt(r)
        ln = link[c] + h
        return ln, max(sm[c], ln) + v + comp

    # formhp-pfsmall-1028: rows fewer cards can read first (the KV elastic's host-only RESERVE rows), the old order within that
    from flliper.srt.layers.moe.formhp_pfbal import _n_eligible

    order = sorted(rows, key=lambda r: (_n_eligible(r, n, caps, eligible), -cnt(r), r))
    for r in order:
        best, best_key, best_val = -1, None, None
        for c in range(n):
            if taken[c] >= caps[c] or (eligible is not None and not eligible(c, r)):
                continue
            val = cost(c, r)
            key = (round(val[1], 9), rank.get(c, n + c))
            if best_key is None or key < best_key:
                best, best_key, best_val = c, key, val
        if best < 0:  # nobody can take it (caps): the host always can
            best = CARD_HOST
            best_val = cost(best, r)
        link[best], sm[best] = best_val
        taken[best] += 1
        out[best].append(int(r))
    return out, sm


class RateModel:
    """Per card: h2d ms/expert, convert ms/expert, compute ms/lookup, resident ms/token -- exponential averages of this boot's
    measurements, seeded by the START values. Peers publish theirs on the board; the host reads them per window."""

    def __init__(self, share: Optional[ColdShare] = None, n_cards: Optional[int] = None):
        self.share = share
        #: formhp-npeer-1104: the board's cards (the share's; N_CARDS = the v2 board)
        self.n_cards = int(n_cards if n_cards is not None else getattr(share, "n_cards", N_CARDS))
        self.local = np.zeros((self.n_cards, N_ST), dtype=np.float64)
        self.local[:, ST_H2D] = START_H2D_MS_PER_EXPERT
        self.local[:, ST_CONV] = START_CONV_MS_PER_EXPERT
        self.local[:, ST_COMP] = START_COMP_MS_PER_LOOKUP
        self.local[:, ST_RES] = START_RES_MS_PER_TOKEN
        self.local[:, ST_CET] = start_cet_ms(self.n_cards)
        self.local[:, ST_CAP] = START_PEER_CAP
        self.local[CARD_HOST, ST_CAP] = 1 << 30

    def table(self) -> np.ndarray:
        """Rows with a valid measurement come from the board, the others keep the seed."""
        t = self.local.copy()
        if self.share is not None:
            for c in range(self.n_cards):
                row = self.share.stats[c]
                if row[ST_VALID] > 0:
                    # ds41-1227: a round folds the rates its size can carry, the others stay 0 on the board -- not measured, no rate of 0. A question of 20 tokens before the first long prompt measured the
                    # V100s' copies; their residents went into that prompt's split for nothing, it foretold 47 ms for 469 (start 33), and the price scale learnt from the ratio stood at 3 for several prompts
                    for col, by in ((ST_H2D, ST_H2D), (ST_CONV, ST_H2D), (ST_COMP, ST_COMP), (ST_RES, ST_RES)):
                        if row[by] > 0:
                            t[c, col] = row[col]
                    t[c, ST_N] = row[ST_N]
                    #: 1 = a wide pass has measured all it is priced with, -1 = a part of its price is a seed's (PfBal.terms: ``seeded``), 0 = nobody has measured this card
                    t[c, ST_VALID] = 1.0 if row[ST_RES] > 0 and row[ST_CET] > 0 else -1.0
                    if row[ST_CET] > 0:  # formhp-pfbw-1026: measured compute per expert-row (else the seed)
                        t[c, ST_CET] = row[ST_CET]
                    t[c, ST_STALL] = row[ST_STALL]  # formhp-pfbal-1026
                if row[ST_M_N] > 0:
                    t[c, ST_M_RES:ST_M_N + 1] = row[ST_M_RES:ST_M_N + 1]
                if c != CARD_HOST and row[ST_CAP] > 0:
                    t[c, ST_CAP] = row[ST_CAP]
            pl = sys.modules.get("flliper.srt.formhp_partner_lend")
            for c, ring in (pl.small_rings() if pl is not None else {}).items():      # (a card that will not stage in its lent rows in this pass, whatever its board says of them)
                if CARD_HOST < c < self.n_cards:
                    t[c, ST_CAP] = min(t[c, ST_CAP], float(ring))
        return t

    @staticmethod
    def update(row: np.ndarray, *, h2d_ms: float, conv_ms: float, comp_ms: float, experts: int, lookups: int,
               res_ms: float, tokens: int, chunk_rows: int = 0, wait_ms: Optional[float] = None,
               round_rows: Optional[int] = None, windows: int = 0) -> None:
        """Fold one prefill round's measurement into ``row`` (in place, so a board row is updated where it lives).
        ``chunk_rows`` (formhp-pfbw-1026): the round's rows -- with it the compute per expert-row (ST_CET) is folded too.
        ``wait_ms`` (formhp-pfbal-1026): the compute stream's stall on late copies -> ST_STALL per expert; and the round's totals
        (ST_M_*) are written as measured (no average: the host's line prints the last round as it was)."""
        if chunk_rows > 0:
            row[ST_M_RES] = float(res_ms)
            row[ST_M_COLD] = float(conv_ms) + float(comp_ms) + float(wait_ms or 0.0)
            row[ST_M_TOK] = float(chunk_rows)
            row[ST_M_N] += 1
        # formhp-pfbalwarm-1101: a round during which this process sat in a JIT cold-build window (nvcc / Triton cold load) measured
        # compile time, not a rate. The first measured round sets the rate outright (``first`` below) and the EWMA (0.3) forgets it
        # slowly: one cold round priced a 3080 at several times its warm cost and the water-fill gave the peers ~0.5 % of the cold
        # experts for the rest of the boot. Such a round is not folded (the measured totals above stay: they print the round as it was).
        if _jit_round_skip():
            return
        # formhp-pfbal-1026: only samples large enough to carry a rate (MIN_RATE_*; ``round_rows`` = the round's rows, default
        # ``chunk_rows``) -- a tiny round's launch and fixed costs are not a per-expert / per-row rate
        rows = int(round_rows) if round_rows is not None else int(chunk_rows)
        new = {}
        if experts >= MIN_RATE_EXPERTS:
            new[ST_H2D] = h2d_ms / experts
            new[ST_CONV] = conv_ms / experts
            # formhp-pfbal2-1031: the stall is the compute stream waiting for a late copy -- a property of the round's SIZE (a 64-row round
            # exposes the copy, an 8960-row window hides it: h2d_exposed 9.9 of 925 ms). The per-expert rate of a small round priced every
            # expert of the next stream-all window (formb227 PFBAL round 9: peers 0.47 ms/expert against 0.156 measured), the peers got
            # nothing. Folded like ST_CET: only a round with rows and >= MIN_CET_EXPERTS_PER_WINDOW experts a window.
            stall_ok = (not stall_fix_on()) or (chunk_rows >= MIN_RATE_ROWS and (windows <= 0 or experts >= MIN_CET_EXPERTS_PER_WINDOW * windows))
            if wait_ms is not None and stall_ok:
                new[ST_STALL] = max(0.0, float(wait_ms)) / experts
            # ``windows`` (formhp-prefill4-1027): the round's windows -- a per-window launch is not a per-expert-row rate
            if chunk_rows >= MIN_RATE_ROWS and comp_ms > 0 and (windows <= 0 or experts >= MIN_CET_EXPERTS_PER_WINDOW * windows):
                new[ST_CET] = comp_ms / (experts * float(chunk_rows))
        if lookups >= MIN_RATE_LOOKUPS:
            new[ST_COMP] = comp_ms / lookups
        if tokens > 0 and res_ms > 0 and rows >= MIN_RATE_ROWS:
            new[ST_RES] = res_ms / tokens
        if not new:
            return
        first = row[ST_VALID] <= 0
        for col, val in new.items():
            row[col] = val if (first or row[col] <= 0) else (1 - RATE_EWMA) * row[col] + RATE_EWMA * val
        row[ST_N] += 1
        row[ST_VALID] = 1.0


# ---------------------------------------------------------------------------------------------------------------------
# the host's side
# ---------------------------------------------------------------------------------------------------------------------
class HostPeerCold:
    """``FormhpHostRuntime.peer_cold``. ``assign`` before the window's puts; ``failures`` after its collect."""

    #: the cards that are out of the running server (FORMHP-CARDS), changed between two passes
    gone: frozenset = frozenset()

    def __init__(self, share: ColdShare, *, layers: int, stream_all_min: int, rates: Optional[RateModel] = None):
        self.share = share
        try:  # formhp-peervram-1102: the chunk fit reads the peers' published VRAM figures from this board
            from flliper.srt import formhp_peer_vram as _pv

            _pv.attach_host(share)
        except Exception:  # noqa: BLE001 -- no module: the chunk fit prices the host card only, as before
            pass
        self.L = int(layers)
        self.stream_all_min = int(stream_all_min)
        self.rates = rates if rates is not None else RateModel(share)
        #: formhp-npeer-1104: one counter per card of the board ("host", "peer1", "peer2", ... -- the v2 keys and order unchanged)
        self.n_cards = int(getattr(share, "n_cards", N_CARDS))
        self.peers = peer_cards(self.n_cards)
        names = [card_name(c) for c in range(self.n_cards)]
        self.stats = {"windows": 0, **{n: 0 for n in names}, "fallbacks": 0, "lookups_host": 0, "pre_assigned": 0, "pre_assign_mismatch": 0}
        self.round = {**{n: 0 for n in names}, "lookups_host": 0, "idle_skipped": 0}
        self.last: Dict[int, Dict[int, List[int]]] = {}
        #: the rates table of the running round (frozen at its layer 0: a stream-all split is then a pure function of (layer, T),
        #: so the host's prefetch of layer + 1 and that layer's assignment agree); (layer, T) -> the split
        self._tab: Optional[np.ndarray] = None
        self._predicted: Dict[Tuple[int, int], Dict[int, List[int]]] = {}
        #: formhp-prefill3-1026: ``live_rows(layer)`` -> the CPU rows holding a CPU-tier expert now (the tier map's host mirror); a
        #: stream-all window splits only those (a standby row of a host-resident expert has no lookup). None = every row.
        self.live_rows: Optional[Callable[[int], Sequence[int]]] = None
        #: formhp-prefill3-1026: the CPU tier's arenas (layer -> experts; the cold stream's), read for the scales of a pre-assigned
        #: layer + 1; ``pre_assign`` (FLLIPER_FORMHP_PEER_COLD_PREFETCH, default on) writes layer + 1's owners one window early
        self.arenas: Optional[Mapping[int, Sequence[Any]]] = None
        self.pre_assign = True
        self._pre: Dict[int, Tuple[int, int, Dict[int, List[int]]]] = {}
        #: formhp-prefill3-1026: the cold stream's StreamAllPolicy (it writes this object's ``stream_all_min`` at a round end)
        self.policy: Optional[Any] = None
        #: formhp-pfbw-1026: the projected finish per card (ms, SM clock of the two-resource model) of the last split
        self.last_finish: List[float] = []
        #: formhp-pfbw-1026 (Basalt prefill.cpp 1672-1673: a streamed chunk's peer computes only what it holds): a stream-all window
        #: gives every live cold row to the host card (FLLIPER_FORMHP_STREAM_ALL_HOST_ONLY, default on). formb46: each 3080 streamed
        #: ~3.4 GB a 9920-row chunk at 9-10 GB/s and computed it 2.6x slower than the 5090 (cold_compute 182 ms for 1163 experts
        #: against the host's 333 ms for 5629), its partial then went back through host memory -- the host waited in collect
        #: ~1 s a chunk. The routed split (counts known) is unchanged.
        self.stream_all_host_only = _stream_all_host_only()
        self._host_only_env = self.stream_all_host_only      # what the switch said last (:meth:`_follow_switches`)
        self._hyb_on = True
        #: formhp-pfbal-1026: the water-filling split over measured per-card terms (``formhp_pfbal.PfBal``; None = off: the pfbw
        #: LPT). Its round trip is frozen at layer 0 like the rates (``_rt_ab``), so a round's split stays a pure function of (layer, T).
        self.bal: Optional[Any] = None
        self._rt_ab = (0.0, 0.0)
        #: layer -> the split's projected finish per card (ms, incl. the round trip in the peers' fixed term) and its terms
        self.finish_by_layer: Dict[int, List[float]] = {}
        self.terms_by_layer: Dict[int, Any] = {}
        #: layer -> did a 3080 take its full ring (the cap bound the solve)
        self.capped_by_layer: Dict[int, bool] = {}
        #: formhp-prefill-1027 FORMHP-PFHYB (``formhp_pfhyb.HybridColdSet``; None = off): a stream-all window streams only the
        #: live cold rows worth their uplink bytes; the dropped rows' routed lookups run on the CPU engine (the host's window)
        self.hyb: Optional[Any] = None
        #: (layer, T) -> the rows the stream-all split of the running round left out. By T as well: whoever asked for a layer with the rows of a part of the window (a range's, a failed partner's) wrote over what the
        #: pass had left to the processor there, and nobody computed it
        self._dropped: Dict[Tuple[int, int], List[int]] = {}
        self._hyb_noted: set = set()
        #: formhp-einecode LA12g A2: the board cards (1 + seat) that take NO cold rows -- the seats whose prefill requests are compact (set by formhp_construct.attach_peer_cold)
        self.no_cold_cards: frozenset = frozenset()
        #: () -> those that take none for now, by a switch of the running server (the V100s: FLLIPER_FORMHP_V100_COLD); None = there is no such card
        self.none_now: Optional[Callable[[], frozenset]] = None
        #: nemochonk-422b-1223: () -> [L, E] the CPU row of every expert (-1 = none): :meth:`compact_cold_mask`
        self.expert_rows_fn: Optional[Callable[[], np.ndarray]] = None
        #: nemochonk-422b-1225 FORMHP-PFLEVEL (``formhp_pflevel.Level``; None = off): a routed window's experts over the CPU and the cards in ONE step, all done at one
        #: time (:meth:`level_plan`, asked by the window's CPU split); layer -> the cards' part of it, which :meth:`assign` then writes
        self.level: Optional[Any] = None
        self.level_split: Dict[int, Dict[int, List[int]]] = {}
        self._lv_caps: List[int] = []
        #: ds41-1227: {layer: its first row no process registered} ({} = all are), and the board cards whose process registered none (:func:`trade_paged`; set by formhp_construct.attach_peer_cold)
        self.paged_first: Dict[int, int] = paged_from((getattr(share, "layout", None) or {}).get("regions") or {})
        self.bare_cards: frozenset = frozenset()
        self._lv_comp: Optional[np.ndarray] = None

    @property
    def no_cold_cards(self) -> frozenset:
        now = self.__dict__.get("none_now")
        some = self._no_cold | self.gone if self.gone else self._no_cold
        return some if now is None else some | now()

    @no_cold_cards.setter
    def no_cold_cards(self, cards: Sequence[int]) -> None:
        self._no_cold = frozenset(cards)

    def level_on(self, round_no: int) -> bool:
        """Is this round split by :attr:`level`? Asked at every routed window, decided at the round's first one (the switch may be turned while the server runs)."""
        lv = self.level
        if lv is None:
            return False
        if lv.round_no != int(round_no):
            tab = self.rates.table()
            nominal = float(self.share.expert_bytes) / (_level_uplink_gbps() * 1e6)
            lv.begin_round(round_no, [float(tab[c, ST_H2D]) + float(tab[c, ST_CONV]) if tab[c, ST_N] > 0 else nominal * self.n_cards for c in range(self.n_cards)], nominal)
            self._lv_caps = [0 if c in self.no_cold_cards else int(tab[c, ST_CAP]) for c in range(self.n_cards)]
            self._lv_comp = tab[:, ST_COMP]
            self.level_split.clear()
        return bool(lv.active)

    def level_plan(self, layer: int, rows: np.ndarray, cnt: np.ndarray, cost_ms: np.ndarray, here: Optional[Sequence[int]] = None) -> Any:
        """:meth:`formhp_pflevel.Level.plan` of this window: which routed CPU rows the CPU computes and which card loads the others."""
        ra = np.asarray(rows, dtype=np.int64)
        ok = ra < int(self.share.R)
        ok[ok] = self.share.offs[int(layer)][ra[ok], 0] >= 0
        p = self.level.plan(ra, cnt, cost_ms, self._lv_caps, readable=ok, here=here)
        lv = self.level
        if self._trade(layer, p.split, lambda: dict(zip(ra.tolist(), np.asarray(cnt).tolist())), self._lv_comp,
                       lambda c: p.end_ms - lv.lead[c] - lv.price(c) * len(p.split[c]), keep=here or ()):
            for v in p.split.values():
                v.sort()
        p = self._far_to_cpu(layer, p, ra, np.asarray(cnt), np.asarray(cost_ms, dtype=np.float64), ok, here or ())
        self.level_split[int(layer)] = p.split
        return p

    def far_from(self, layer: int, card: int = CARD_HOST) -> Optional[int]:
        """The layer's first row whose copy to ``card`` the driver stages inside the call; None = there is none, or the card brings every row by its own lane."""
        first, out = self.paged_first.get(int(layer)), self.share.first_out.get(int(layer))
        if card == CARD_HOST:
            return min((v for v in (first, out) if v is not None), default=None)
        return None if card in self.bare_cards else first

    def _far_home(self, layer: int, split: Dict[int, List[int]]) -> None:
        """ds41-1228: such rows of a wide window that the split gave another card go to this one, whose landing place takes them, for a registered row each: every row costs a card the same there."""
        offs, first = self.share.offs[int(layer)], self.far_from(layer)
        mine = split.get(CARD_HOST, [])
        give = [j for j, r in enumerate(mine) if first is not None and r < first and r < int(self.share.R) and offs[r, 0] >= 0]
        for c in sorted(split):
            edge = None if c == CARD_HOST or not give else self.far_from(layer, c)
            for i, r in enumerate(split[c]) if edge is not None else ():
                if r >= edge and give:
                    j = give.pop()
                    split[c][i], mine[j] = mine[j], r

    def _far_beside(self, layer: int, split: Dict[int, List[int]], dropped: List[int], T: int) -> List[int]:
        """ds41-1228: the same in a wide window (:meth:`_far_to_cpu`). Rows that no process registered and no V100 had one to give for join the ones the cards leave to the processor (``dropped``), the cheapest first, while
        its part stays below what the link takes for the rest. By what is expected of them: one the prompt then asks for more often is loaded late, by :func:`far_to_load`. Where the landing place takes them (FORMHP-LANDED) the
        card keeps the ones that would take the processor longer than their bytes, and all of them while the prompt has shown nothing of its own: what others asked for says little. -> the rows left to it now."""
        from flliper.srt.layers.moe import formhp_landed as _landed

        lands = _landed.usable()
        if lands:
            self._far_home(layer, split)
        if not far_to_cpu_on(wide=True) or (lands and not self.hyb.knows(layer)):
            return dropped
        far = {r: c for c, v in split.items() for e in (self.far_from(layer, c),) if e is not None for r in v if r >= e}
        cost = self.hyb.prices(layer, [*far, *dropped], T) if far else None
        if not cost:
            return dropped
        left, rest = sum(cost[r] for r in dropped), sum(len(v) for v in split.values())
        moved = []
        for r in sorted(far, key=lambda r: (cost[r], r)):
            left, rest = left + cost[r], rest - 1
            if not left <= rest * self.hyb.stream_ms or (lands and cost[r] > float(self.share.expert_bytes) / (FAR_COPY_GBPS * 1e6)):
                break
            split[far[r]].remove(r)
            moved.append(r)
        if moved:
            self.round["far_cpu"] = self.round.get("far_cpu", 0) + len(moved)
            self.round["paged_left"] = self.round.get("paged_left", 0) - len(moved)
        return sorted([*dropped, *moved])

    def _far_to_cpu(self, layer: int, p: Any, rows: np.ndarray, cnt: np.ndarray, cost_ms: np.ndarray, readable: np.ndarray, keep: Iterable[int]) -> Any:
        """ds41-1227: a routed window's rows that no process registered and no V100 had one to give for (:meth:`_trade`): the processor computes them, it reads any row alike, and gives the card its registered one with the
        most token rows. On the card's side the driver stages such a row inside the copy call (:data:`FAR_COPY_GBPS`), the thread that serves the card stands there. 31 passes of 14 to 393 rows, 27.12.: 5.1 ms a
        row (scatter 17 ms a pass), 100 to 400 ms of the passes of 342 to 393; up to 495 ms on a 3080's thread. Only where the processor needs less for it than the call would stand."""
        if self.far_from(layer) is None or not far_to_cpu_on():
            return p
        kept, edge = set(int(r) for r in keep), {c: self.far_from(layer, c) for c in p.split if c not in self.bare_cards}
        far = [(c, int(r)) for c, e in sorted(edge.items()) if e is not None for r in p.split[c] if r >= e and int(r) not in kept]
        if not far:
            return p
        n, ms, ok = dict(zip(rows.tolist(), cnt.tolist())), dict(zip(rows.tolist(), cost_ms.tolist())), dict(zip(rows.tolist(), readable.tolist()))
        stand = float(self.share.expert_bytes) / (FAR_COPY_GBPS * 1e6)
        cpu, more, moved = sorted(p.cpu_rows, key=lambda r: (n[r], r)), 0.0, 0
        for c, r in sorted(far, key=lambda x: (x[0] != CARD_HOST, n[x[1]], x[1])):
            j = next((j for j in range(len(cpu) - 1, -1, -1) if cpu[j] < edge[c] and (c == CARD_HOST or ok[cpu[j]])), None)
            extra = ms[r] - (ms[cpu[j]] if j is not None else 0.0)
            if j is None or extra >= stand:
                continue
            split = p.split[c]
            split[split.index(r)] = cpu.pop(j)
            split.sort()
            bisect.insort(cpu, r, key=lambda q: (n[q], q))
            more += extra
            moved += 1
        if not moved:
            return p
        self.round["far_cpu"] = self.round.get("far_cpu", 0) + moved
        self.round["paged_left"] = self.round.get("paged_left", 0) - moved
        return p._replace(cpu_rows=sorted(cpu), cpu_ms=p.cpu_ms + more, end_ms=max(p.end_ms, self.level.cpu_lead + p.cpu_ms + more))

    def _trade(self, layer: int, split: Dict[int, List[int]], cnt: Optional[Callable[[], Mapping[int, float]]], comp_ms: Optional[Sequence[float]], room: Callable[[int], float], keep: Iterable[int] = ()) -> int:
        """:func:`trade_paged` of one window's split, in place; counted in the round's line (``paged=``). ``cnt`` None = a stream-all window, there every row costs a card the same.
        Every way of the split keeps the rows a partner card cannot read on the host card (outside the shared file: beyond its rows, or without an offset on the board); so does this one, by the same rule."""
        first, out = self.paged_first.get(int(layer)), self.share.first_out.get(int(layer))
        if out is not None and (first is None or out < first):    # rows this process's driver did not take (:func:`register_share`)
            if first is None:                                     # .. far to the host card, to no other
                split = {c: v for c, v in split.items() if c == CARD_HOST or c in self.bare_cards}
            first = out
        if first is None:
            return 0
        offs, rows_in = self.share.offs[int(layer)], int(self.share.R)
        n, left = trade_paged(split, first, self.bare_cards, None if cnt is None else cnt(), comp_ms, {c: max(0.0, room(c)) for c in self.bare_cards if c in split}, keep,
                              can=lambda r: 0 <= r < rows_in and offs[r, 0] >= 0)
        self.round["paged"] = self.round.get("paged", 0) + n
        self.round["paged_left"] = self.round.get("paged_left", 0) + left
        return n

    def _hyb_budget(self, T: int) -> Optional[Tuple[float, int]]:
        """formhp-prefill4-1027 TIER ORDER (5090 > 3080 > CPU in every path, the rule relayed 27.10.): (``budget_ms``,
        ``cards_rows``) of a stream-all window of ``T`` rows. ``budget_ms`` = the ms the cards spend on it anyway: the host's
        dense layer plus the largest fixed term of the split (residents, the host's read, a 3080's round trip) -- cold copies
        that fit under it cost the cards nothing. ``cards_rows`` = the cold rows the cards take within it: both 3080s' rings
        first, then the host's room (budget - its fixed term) / its per-expert cost (compute + its thread's issue + its
        ingress, HOST-SIDE). FORMHP-PFHYB sends a row to the CPU only beyond those rows or while the uplink binds.
        None (no split model) = the old rule."""
        bal = self.bal
        if bal is None or self._tab is None:
            return None
        try:
            a, b = self._rt_ab
            terms = bal.terms(self._tab, int(T), None, rt_T=a + b * float(T))
            budget = float(bal.dense_layer_ms(T)) + float(max(terms.fixed))
            caps = sum(max(0, int(self._tab[c, ST_CAP])) for c in self.peers if c not in self.no_cold_cards)
            pe = float(terms.per_expert[CARD_HOST])
            room = max(0.0, budget - float(terms.fixed[CARD_HOST]))
            host_rows = int(room / pe) if pe > 0 else 1 << 30
            return budget, int(min(1 << 30, caps + host_rows))
        except Exception:  # noqa: BLE001 -- the old rule, named on the PFHYB line (budget=-)
            logger.exception("%s: the cards' window budget for the hybrid cold set could not be priced", MARK)
            return None

    def _first_rows(self, T: int) -> Optional[int]:
        """ds41-1227 (``FLLIPER_FORMHP_PFHYB_FIRST``, also in the switch file, read at a pass's first window): the rows a layer streams at least while a prompt has shown nothing of its own: what all cards' rings hold (the
        partners' as they stand on the board, this card's slots), and no more than the link brings in :data:`formhp_pfhyb.FIRST_LINK_SHARE` of a window's measured time (formhp_stream_learn). None = the rule by the heat
        alone: a model that counts nothing for the next piece, no measured window."""
        from flliper.srt.formhp_chunk_fit import saturating_model
        from flliper.srt.layers.moe import formhp_cold_stream as _cs
        from flliper.srt.layers.moe import formhp_pfhyb as _ph
        from flliper.srt.layers.moe import formhp_stream_learn as _sl

        pol = self.policy
        w = getattr(pol, "windows", None)
        if w is None or not saturating_model() or str(os.environ.get(_ph.FIRST_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        wave = pol.waves is not None and bool(pol.waves(int(T)))
        ms = w.ms(int((getattr(pol, "_cur", None) or {}).get("cls", 0)), _sl.WAVE if wave else _sl.STREAMED, T) or w.ms(0, _sl.WAVE if wave else _sl.STREAMED, T)
        if ms is None or self._tab is None:
            return None
        rings = sum(max(0, int(self._tab[c, ST_CAP])) for c in self.peers if c not in self.no_cold_cards) + int(_cs.ring_slots_now(host_wave())[0])
        return max(0, min(rings, int(_ph.FIRST_LINK_SHARE * ms * _level_uplink_gbps() * 1e6 / max(1, int(self.share.expert_bytes)))))

    def finish_of(self, layer: int) -> Optional[List[float]]:
        return self.finish_by_layer.get(int(layer))

    def terms_of(self, layer: int) -> Any:
        return self.terms_by_layer.get(int(layer))

    def compact_cold_mask(self, seat: int, layer: int, seq: int, device: Any) -> Optional[torch.Tensor]:
        """nemochonk-422b-1223 (``FormhpExchangeV2.compact_cold_of``): int32 [E], 1 = an expert whose CPU row card ``1 + seat`` streams in window ``seq`` of
        ``layer``; None = it streams none. One upload a window (kept for its other chunks)."""
        key = (int(seat), int(layer), int(seq))
        memo = self.__dict__.setdefault("_cold_masks", {})
        got = memo.get(int(seat))
        if got is not None and got[0] == key:
            return got[1]
        own = self.share.owners[int(layer)]
        mask = None
        if self.expert_rows_fn is not None and int(own[0]) == int(seq) + 1:
            rows = np.flatnonzero(np.asarray(own[1:]) == 1 + int(seat))
            if rows.size:
                hr = np.asarray(self.expert_rows_fn()[int(layer)])
                m = np.isin(hr, rows) & (hr >= 0)
                t = torch.from_numpy(m.astype(np.int32))
                if torch.device(device).type == "cuda":
                    from flliper.srt import formhp_blocking_sync as _bsync

                    t = _bsync.h2d_small(t, device)
                mask = t
        memo[int(seat)] = (key, mask)
        return mask

    def _all_rows(self, layer: int, n_rows: int) -> List[int]:
        if self.live_rows is None:
            return list(range(n_rows))
        return [int(r) for r in self.live_rows(layer) if 0 <= int(r) < n_rows]

    def _split(self, layer: int, rows: List[int], counts: Optional[Dict[int, float]], T: int) -> Dict[int, List[int]]:
        tab = self._tab if self._tab is not None else self.rates.table()
        nc = int(tab.shape[0])   # formhp-npeer-1104: the board's cards
        base = [tab[c, ST_RES] * T for c in range(nc)]
        caps = [int(tab[c, ST_CAP]) for c in range(nc)]
        for c in self.no_cold_cards:   # formhp-einecode LA12g A2: a COMPACT seat gets only the rows that hit its experts (FORMHP-PFCOMPACT) -- it cannot take part of the cold share, which needs every row
            if 0 <= int(c) < nc:
                caps[int(c)] = 0
        if counts is None and self.stream_all_host_only:
            caps = [caps[CARD_HOST]] + [0] * (nc - 1)
        sh, offs = self.share, self.share.offs[layer]
        if self.bal is not None:
            # formhp-pfbal-1026: water-filling over the measured per-card terms of THIS window's T (residents, the host's dense
            # inside the window, a 3080's round trip, convert + copy stall + compute per expert)
            from flliper.srt.layers.moe.formhp_pfbal import waterfill_mat

            a, b = self._rt_ab
            terms = self.bal.terms(tab, int(T), counts, rt_T=a + b * float(T))
            # formhp-pfpy-1028: the window's costs and readability as matrices (one numpy pass), the solve without a Python call
            # per (card, row) -- bit-identical to waterfill(rows, terms.fixed, terms.cost, caps, eligible=...)
            ra = np.asarray(rows, dtype=np.int64)
            per = np.asarray(terms.per_expert, dtype=np.float64)
            if terms.comp is None or terms.counts is None:
                cmat = np.repeat(per[:, None], len(rows), axis=1)
            else:
                cnt = np.fromiter((float(terms.counts.get(r, 0.0)) for r in rows), dtype=np.float64, count=len(rows))
                cmat = per[:, None] + np.asarray(terms.comp, dtype=np.float64)[:, None] * cnt[None, :]
            inside = ra < int(sh.R)
            readable = inside.copy()
            if inside.any():
                readable[inside] = offs[ra[inside], 0] >= 0
            emat = np.ones((nc, len(rows)), dtype=bool)
            for c in range(nc):
                if c != CARD_HOST:
                    emat[c] = readable
            split, fin = waterfill_mat(rows, terms.fixed, cmat, emat, caps, probe=int(getattr(self.bal, "probe", 0)))
            terms.n = [len(split.get(c, ())) for c in range(nc)]      # (what ``fin`` stands for: before a trade)
            self._trade(layer, split, None if counts is None else (lambda: counts), tab[:, ST_COMP], lambda c: fin[CARD_HOST] - fin[c])
            self.last_finish = fin
            self.finish_by_layer[int(layer)] = [float(v) for v in fin]
            self.terms_by_layer[int(layer)] = terms
            self.capped_by_layer[int(layer)] = any(caps[c] > 0 and len(split[c]) >= caps[c] for c in range(1, nc))
            return split
        # formhp-pfbw-1026: a stream-all window has no counts -- a streamed expert costs its card the measured compute per
        # expert-row x the window's rows (was 1 lookup: the compute of a 9920-row window priced at ~0)
        per_expert = [float(tab[c, ST_CET]) * int(T) for c in range(nc)] if counts is None else None
        split, fin = lpt_assign(rows, counts, tab[:, ST_H2D:ST_COMP + 1], base, caps,
                                eligible=lambda c, r: c == CARD_HOST or (r < sh.R and offs[r, 0] >= 0),
                                per_expert_ms=per_expert)
        self._trade(layer, split, None if counts is None else (lambda: counts), tab[:, ST_COMP], lambda c: fin[CARD_HOST] - fin[c])
        self.last_finish = fin
        self.finish_by_layer[int(layer)] = [float(v) for v in fin]
        return split

    def _predict_split(self, layer: int, n_rows: int, T: int) -> Dict[int, List[int]]:
        """The stream-all split of ``layer`` for ``T`` rows, computed once per round (rates frozen at layer 0, live rows fixed
        within a round): the host's prefetch, the pre-assignment of layer + 1 and that layer's own assignment all read it."""
        key = (int(layer), int(T))
        got = self._predicted.get(key)
        if got is not None:
            return got
        rows = self._all_rows(layer, n_rows)
        if self.hyb is not None and self._hyb_on:
            # formhp-prefill-1027: only the rows worth their uplink bytes are split over the cards (FORMHP-PFHYB)
            live = len(rows)
            rows, dropped, pred = self.hyb.select(layer, rows, T)
            split = self._split(layer, rows, None, T)
            dropped = self._far_beside(layer, split, dropped, T)
            self._dropped[key] = dropped
            if layer not in self._hyb_noted:
                self._hyb_noted.add(layer)
                self.hyb.note_window(live, live - len(dropped), len(dropped), pred)
        else:
            split = self._split(layer, rows, None, T)
        self._predicted[key] = split
        return split

    def dropped_of(self, layer: int, T: int) -> List[int]:
        """formhp-prefill-1027: the live cold rows of ``layer`` the stream-all split of a ``T``-row window left to the CPU. A streamed window is never told "none" because the layer was split for another number of rows alone
        (its sums would lack them): what no card has been given is the processor's then, and the log says so."""
        at, T = int(layer), int(T)
        got = self._dropped.get((at, T))
        if got is None and T >= self.stream_all_min and at in self.last and any(la == at for la, _t in self._dropped):
            dealt = {int(r) for rows in self.last[at].values() for r in rows}
            got = [r for r in self._all_rows(at, len(self.arenas[at]) if self.arenas is not None else int(self.share.R)) if r not in dealt]
            logger.error("%s layer %d was split for %s rows and the window has %d: somebody asked with the rows of a part of it. The %d experts no card was given go to the processor", MARK, at,
                         sorted(t for la, t in self._dropped if la == at), T, len(got))
        return list(got or ())

    def _split_stream_all(self, layer: int, n_rows: int, T: int) -> Dict[int, List[int]]:
        return self._predict_split(layer, n_rows, T)

    def predict(self, layer: int, n_rows: int, T: int) -> Optional[List[int]]:
        """The host's rows of ``layer`` in a stream-all window of ``T`` rows (the prefetch of the cold stream queues only those);
        the assignment of that window uses the same split. None = not a stream-all window (no prediction)."""
        if T < self.stream_all_min or layer >= self.share.L or n_rows <= 0:
            return None
        return list(self._predict_split(layer, n_rows, T)[CARD_HOST])

    def _write(self, layer: int, seq: int, split: Dict[int, List[int]], cpu_arena: Sequence[Any]) -> None:
        """Owners (+ the scales of every row a peer takes), then the stamp LAST (the peer reads the owners only after it)."""
        sh = self.share
        own = sh.owners[layer]
        own[1:] = NO_OWNER
        for c in self.peers:            # formhp-npeer-1104: every peer card of the board
            for r in split.get(c, ()):
                e = cpu_arena[r]
                sh.scales[layer, r] = (float(e.sg), float(e.sd))  # a swap may have rewritten the row's scales
                own[1 + r] = c
        for r in split[CARD_HOST]:
            if r < sh.R:
                own[1 + r] = CARD_HOST
        own[0] = int(seq) + 1  # seq + 1: a zeroed board never matches

    def _follow_switches(self) -> None:
        """The first layer of a pass: what the switch file of a running server says by now (``formhp_pf2b_switches``) -- one answer for the whole pass, its owners are written a layer ahead. The split
        is this card's alone, the partners take what the board gives them. A value set by hand stands until the switch moves."""
        now = _stream_all_host_only()
        if now != self._host_only_env:
            self._host_only_env = self.stream_all_host_only = now
        if self.hyb is not None:
            from flliper.srt.layers.moe.formhp_pfhyb import switched_on

            self._hyb_on = switched_on()

    def _not_split(self, layer: int, T: int, split: Mapping[int, Sequence[int]], counts: Optional[Mapping[int, float]]) -> None:
        """A window FORMHP-PFBAL has not split: its part of what the pass takes the partners (:meth:`formhp_pfbal.PfBal.other_window`)."""
        if self.bal is not None and self._tab is not None:
            self.bal.other_window(layer, self._tab, int(T), split, counts)

    def assign(self, layer: int, seq: int, cpu_slots: torch.Tensor, cpu_arena: Sequence[Any], T: int, *, stream: bool,
               n_cold: int, counts_host: Optional[Mapping[int, float]] = None) -> Optional[List[int]]:
        """Write this window's owners (and the scales of every row a peer takes), then the stamp. ``stream`` False (the cold
        lookups go to the door / CPU wave): an empty assignment, stamp only. Returns the host's rows (None = stream nothing).

        formhp-prefill3-1026 pre-assignment: a stream-all window of the no-sync prefill path (``n_cold`` < 0) also writes the owners
        + stamp of layer + 1 right away (its split is the same pure function of (layer, T) the host's prefetch already uses), so
        each 3080 copies its share of layer + 1 over its own link WHILE layer l runs (``PeerColdExecutor.prefetch_next``). Layer
        l + 1's own assign then rewrites nothing (a peer may already be reading those owners)."""
        sh = self.share
        own = sh.owners[layer]
        if layer == 0:
            self._follow_switches()
            self._tab = self.rates.table()
            if self.bal is not None:
                from flliper.srt.layers.moe.formhp_pfbal import LAT_MAX_MS

                self.bal.pass_begins(int(T))
                est = self.bal.est
                self._rt_ab = (float(est.a), float(est.b)) if est.a + est.b * float(T) <= LAT_MAX_MS else (LAT_MAX_MS, 0.0)
            if self.hyb is not None:  # formhp-prefill-1027: the hybrid's inputs are frozen with the rates
                try:
                    bud = self._hyb_budget(int(T))
                    first = self._first_rows(int(T))
                    self.hyb.freeze(int(T), float(self._tab[CARD_HOST, ST_H2D]), budget_ms=None if bud is None else bud[0],
                                    cards_rows=None if bud is None else bud[1], **({} if first is None else {"first_rows": first}))
                except Exception:  # noqa: BLE001 -- unfrozen: nothing dropped this round (the line names it)
                    logger.exception("%s: the hybrid cold set could not freeze its inputs", MARK)
            self._dropped.clear()
            self._hyb_noted = set()
            self._predicted.clear()
            self._pre.clear()
            self.finish_by_layer.clear()
            self.terms_by_layer.clear()
            self.capped_by_layer.clear()
        pre = self._pre.pop(layer, None)
        if pre is not None and pre[0] == int(seq) and pre[1] == int(T):
            split = pre[2]
            if not stream:
                # cannot happen on the production path (stream / no-sync are fixed for a round); named, never silent
                self.stats["pre_assign_mismatch"] += 1
                logger.error("%s pre-assigned layer %d seq %d is not streamed by the host (stream=%s n_cold=%d): its peer rows "
                             "were computed by the 3080s and may be counted twice", MARK, layer, seq, stream, n_cold)
        else:
            if not stream or n_cold == 0:  # n_cold < 0 = unknown (classify without a host read): stream
                own[1:] = NO_OWNER
                own[0] = int(seq) + 1
                self.last[layer] = {}
                self._not_split(layer, T, {}, None)
                return None
            n_rows = len(cpu_arena)
            counts = None
            if T >= self.stream_all_min:
                split = self._split_stream_all(layer, n_rows, T)  # no device read at all (live rows: the tier map's host mirror)
            else:
                if counts_host is not None:
                    # formhp-pfpy-1028: the window's CPU split already read these slots to the host and counted them (the
                    # streamed rows): no second device read of the same slots
                    rows = sorted(int(r) for r in counts_host if 0 <= int(r) < n_rows and counts_host[r] > 0)
                    counts = {r: float(counts_host[r]) for r in rows}
                else:
                    # formhp-pfpy-1028: no boolean-mask index (its result size is a second device sync per layer): -1 lands in
                    # bin 0, which is dropped; then ONE device->host read and the counts from numpy (was a torch scalar index)
                    flat = cpu_slots.reshape(-1).to(torch.int64) + 1
                    bc1 = (torch.bincount(flat, minlength=n_rows + 1) if flat.numel()
                           else torch.zeros(n_rows + 1, dtype=torch.int64, device=flat.device))
                    bcn = bc1.cpu().numpy()[1 : n_rows + 1]  # THE one device->host read of a routed-only window
                    nzn = np.flatnonzero(bcn)
                    rows = nzn.tolist()
                    counts = dict(zip(rows, bcn[nzn].astype(np.float64).tolist()))
                split = self.level_split.pop(int(layer), None)     # nemochonk-422b-1225: the window's split was made together with the CPU's part
                if split is None or sorted(r for v in split.values() for r in v) != rows:
                    split = self._split(layer, rows, counts, T)
                else:
                    self._not_split(layer, T, split, counts)
                if self.policy is not None:  # formhp-prefill3-1026: the routed fraction feeds the stream-all threshold
                    self.policy.observe(T, len(rows), len(self._all_rows(layer, n_rows)), layer=layer)
            self._write(layer, seq, split, cpu_arena)
            if counts is not None:
                # the host's lookups are known only in a routed window (its counts); a stream-all window adds none (no read), so
                # the compute rate is learnt from routed windows
                self.round["lookups_host"] += int(sum(counts[r] for r in split[CARD_HOST]))
        if T >= self.stream_all_min:
            n_drop = len(self.dropped_of(layer, T))  # formhp-prefill-1027: live rows left to the CPU are not idle rows
            self.round["idle_skipped"] += max(0, len(cpu_arena) - sum(len(v) for v in split.values()) - n_drop)
        self.last[layer] = split
        self.stats["windows"] += 1
        for c in range(self.n_cards):   # formhp-npeer-1104: host, then every peer card (v2: host, peer1, peer2)
            name = card_name(c)
            self.stats[name] += len(split.get(c, ()))
            self.round[name] += len(split.get(c, ()))
        # pre-assign layer + 1 (no-sync stream-all only: that path's decisions are fixed for the whole round)
        nxt_l = layer + 1
        if (self.pre_assign and stream and n_cold < 0 and T >= self.stream_all_min and nxt_l < self.L
                and self.arenas is not None):
            nxt = self.arenas.get(nxt_l) if hasattr(self.arenas, "get") else None
            if nxt:
                seq_n = (int(seq) + 1) % SEQ_MODULUS
                split_n = self._predict_split(nxt_l, len(nxt), T)
                self._write(nxt_l, seq_n, split_n, nxt)
                self._pre[nxt_l] = (seq_n, int(T), split_n)
                self.stats["pre_assigned"] += 1
        return split[CARD_HOST]

    def dealt_ahead(self, layer: int, seq: int, T: int) -> bool:
        """ds41-1227: are the owners of this window on the board already, written with the window before it (always as of a streamed one)?"""
        p = self._pre.get(int(layer))
        return p is not None and int(p[0]) == int(seq) and int(p[1]) == int(T)

    def unsaid(self, layer: int, seq: int, chunks: int) -> Optional[int]:
        """The card of a peer that has a share in this window and has not said yet what became of it in its first ``chunks`` answers; None = every one has. No word is not a good word: where the answers are
        only queued on the card (FORMHP-SE5-DEVCOLLECT) this thread is here before a peer has begun, and a share that failed after its look was missing in the sum, with nobody to compute it."""
        dealt = (self.last.get(layer) or {}) if int(self.share.owners[layer, 0]) == int(seq) + 1 else {}      # (a pass that deals none stamps none: ``last`` is an older one's)
        for seat in range(self.n_cards - 1):
            if dealt.get(1 + seat):
                f = self.share.fail[seat, layer]
                if int(f[0]) != int(seq) + 1 or -int(chunks) < int(f[1]) < 0:
                    return 1 + seat
        return None

    def failures(self, layer: int, seq: int) -> List[Tuple[int, List[int], int]]:
        """``[(card, rows, from_chunk)]`` of every peer that reported its share of this window failed (its partials carry no
        cold share from ``from_chunk`` on). Complete once nobody is :meth:`unsaid`."""
        out = []
        for seat in range(self.n_cards - 1):   # formhp-npeer-1104: every peer seat's failure word
            s, k = (int(v) for v in self.share.fail[seat, layer])
            if s == int(seq) + 1 and k >= 0:
                rows = self.last.get(layer, {}).get(1 + seat, [])
                if rows:
                    out.append((1 + seat, rows, k))
                    self.stats["fallbacks"] += 1
                    self.round["failed"] = self.round.get("failed", 0) + 1
        return out

    def waited(self, ms: float) -> None:
        """This thread has waited for the partners' word (:meth:`unsaid`)."""
        for d in (self.stats, self.round):
            d["said_waits"], d["said_ms"] = d.get("said_waits", 0) + 1, d.get("said_ms", 0.0) + float(ms)

    @staticmethod
    def words_line(r: Mapping[str, Any]) -> str:
        """Of a pass: how often and how long the host waited for the partners' word, and the shares that failed and were computed here."""
        return f" peer_word_waits={int(r.get('said_waits', 0))} peer_word_ms={float(r.get('said_ms', 0.0)):.1f} peer_shares_failed={int(r.get('failed', 0))}"

    def take_round(self) -> Dict[str, int]:
        r = dict(self.round)
        for kk in self.round:
            self.round[kk] = 0
        return r

    def observe_host(self, times: Mapping[str, float], experts: int, lookups: int, host_tier_ms: float, tokens: int,
                     chunk_rows: int = 0) -> None:
        # ST_CET prices a STREAM-ALL window's experts: only such a round measures it (a routed round's experts are its routed ones)
        cet_rows = int(chunk_rows) if int(chunk_rows) >= self.stream_all_min else 0
        RateModel.update(self.share.stats[CARD_HOST], h2d_ms=float(times.get("cold_h2d", 0.0)),
                         conv_ms=float(times.get("cold_convert", 0.0)), comp_ms=float(times.get("cold_compute", 0.0)),
                         experts=int(experts), lookups=int(lookups), res_ms=float(host_tier_ms), tokens=int(tokens),
                         chunk_rows=cet_rows, wait_ms=float(times.get("cold_wait", 0.0)), round_rows=int(chunk_rows))


def _level_uplink_gbps() -> float:
    """The shared uplink the routed split prices a loaded expert with (FLLIPER_FORMHP_PFHYB_UPLINK_GBPS), until this boot measured a card's copies."""
    from flliper.srt.layers.moe import formhp_pfhyb as _ph

    v = float(_ph._env("FLLIPER_FORMHP_PFHYB_UPLINK_GBPS", _ph.UPLINK_GBPS_MEASURED))
    return v if v > 0 else float(_ph.UPLINK_GBPS_MEASURED)


def host_only_rows_on() -> bool:
    """``FLLIPER_FORMHP_PEERCOLD_HOST_ONLY`` (default ON, formhp-peercold-hostonly-1128 (305)): a peer's cold apply reads a lane whose CPU row
    lies behind its own position table (a row only the host's arena has) as "not streamed here"; 0 = the lane indexes the table as it is
    (a device assert on a card)."""
    return str(os.environ.get("FLLIPER_FORMHP_PEERCOLD_HOST_ONLY", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def restrict_slots(cpu_slots: torch.Tensor, cpu_w: torch.Tensor, rows: Sequence[int], n_rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """``cpu_slots`` / ``cpu_w`` with every lookup outside ``rows`` masked (-1 / 0)."""
    keep = torch.zeros(n_rows + 1, dtype=torch.bool, device=cpu_slots.device)
    if rows:
        keep[torch.tensor([int(r) + 1 for r in rows], dtype=torch.int64, device=cpu_slots.device)] = True
    m = keep.index_select(0, (cpu_slots.to(torch.int64) + 1).reshape(-1)).view(cpu_slots.shape)
    return torch.where(m, cpu_slots, torch.full_like(cpu_slots, -1)), torch.where(m, cpu_w, torch.zeros_like(cpu_w))


# ---------------------------------------------------------------------------------------------------------------------
# the peer's side
# ---------------------------------------------------------------------------------------------------------------------
def _cold_engine_on() -> bool:
    """formhp-coldstart-1029 stage 2d ``FLLIPER_FORMHP_PEER_COLD_ENGINE`` (default on): a peer's cold share -> card copy of a prefill
    window as ONE swap-engine job of raw addresses (per row the gu and the down range, consecutive rows of the pinned shared arena merged
    by the engine's caller below) instead of a torch ``_foreach_copy_`` of 2n views on the prefill thread."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_COLD_ENGINE.get())
    except Exception:  # noqa: BLE001 -- no registry (unit context)
        raw = str(os.environ.get("FLLIPER_FORMHP_PEER_COLD_ENGINE", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def _slot_step(buf: torch.Tensor, row_bytes: int) -> Optional[int]:
    """formhp-review7-1031: bytes from one slot of the staging stack ``buf`` ``[n, ...]`` (uint8) to the next when every slot is ONE
    contiguous run of ``row_bytes`` bytes (a plain stack: the row bytes; a GGUF guarded down stack: rows + guard rows); None else."""
    if buf.dtype != torch.uint8 or buf.dim() < 2 or int(buf[0].numel()) != int(row_bytes) or not buf[0].is_contiguous():
        return None
    step = int(buf.stride(0))
    return step if step >= int(row_bytes) else None


def _cold_ops(experts: Sequence[Any], rows: Sequence[int], w13b: torch.Tensor, w2b: torch.Tensor) -> Optional[np.ndarray]:
    """The rows' ggml bytes -> the stacked staging buffers as the swap engine's copies (two an expert, in the rows' order); None = a form they do not take."""
    from flliper.srt.layers.moe import formhp_swap_engine as se

    n = len(rows)
    g0, d0 = experts[rows[0]].gu, experts[rows[0]].down
    bg, bd = int(g0.numel()), int(d0.numel())
    srcs = np.empty((2, n), dtype=np.uint64)
    for j, r in enumerate(rows):
        e = experts[r]
        g, d = e.gu, e.down
        if (g.dtype != torch.uint8 or d.dtype != torch.uint8 or not g.is_contiguous() or not d.is_contiguous()
                or int(g.numel()) != bg or int(d.numel()) != bd):
            return None
        srcs[0, j], srcs[1, j] = g.data_ptr(), d.data_ptr()
    # formhp-review7-1031: each buffer's slot at ITS OWN step -- a GGUF down buffer (ExpertFormat.slot_buffer, formhp-ggufpad-1031) carries
    # zeroed guard rows behind every slot, so its step is rows + guard, not the row bytes; ``j * bd`` wrote slot j over slot j-1's guard and
    # shifted every slot after the first (the arena view reads at the step: wrong weights). A slot that is not ONE contiguous run of the
    # row bytes: not taken (the foreach copy writes through the views).
    pg, pd = _slot_step(w13b, bg), _slot_step(w2b, bd)
    if pg is None or pd is None:
        return None
    at = np.arange(n, dtype=np.uint64)
    ops = se.copy_ops(2 * n)
    ops["dst"][0::2], ops["src"][0::2], ops["width"][0::2] = np.uint64(w13b.data_ptr()) + at * np.uint64(pg), srcs[0], bg
    ops["dst"][1::2], ops["src"][1::2], ops["width"][1::2] = np.uint64(w2b.data_ptr()) + at * np.uint64(pd), srcs[1], bd
    return ops


def _cold_engine_copy(experts: Sequence[Any], rows: Sequence[int], w13b: torch.Tensor, w2b: torch.Tensor, device: Any) -> bool:
    """The rows' ggml bytes (pinned shared arena) -> the stacked staging buffers on this card in ONE engine job, issued after the
    CURRENT stream's work (the copy stream), the current stream continues after it (F_AFTER: no host wait). Runs where a row's gu /
    down follow each other in the arena and in the buffers are merged. Same bytes as the foreach copy. False = not taken (switch off,
    a CPU device, the engine not up, a row not contiguous uint8): the caller's foreach copy runs."""
    if not _cold_engine_on() or getattr(w13b, "device", torch.device("cpu")).type != "cuda":
        return False
    from flliper.srt.layers.moe import formhp_swap_engine as se

    ops = _cold_ops(experts, rows, w13b, w2b)
    return ops is not None and bool(se.submit_copies(w13b.device, experts[rows[0]].gu, ops, "peer_cold_stage"))


#: ds41-1227 FLLIPER_FORMHP_COLD_RING_MIB: page-locked memory of a card's process that did not register the shared rows (:data:`PIN_V100_ENV` = 0), for its copies out of them in a wide pass; 0 = the driver's own buffer
LANE_ENV = "FLLIPER_FORMHP_COLD_RING_MIB"
LANE_MIB = 16


def lane_ring_mib() -> int:
    try:
        return max(0, int(float(os.environ.get(LANE_ENV, "") or LANE_MIB)))
    except ValueError:
        return LANE_MIB


#: jobs nobody asks for any more that were not over then. The engine goes on with them, so their handles stay until they are: whoever takes memory away asks by them whose addresses they name (``formhp_swap_engine.naming``)
_LEFT: List[int] = []


def _over(handle: int) -> bool:
    """Is nothing more sent for that job? (Not ``async_done``: that counts a job that has failed as one more failure each time it is asked, and some of them end the engine.)"""
    from flliper.srt.layers.moe import formhp_swap_engine as se

    key, ticket, _ops = se._ASYNC.get(int(handle)) or (("", 0), 0, None)
    h, lib = se._ENGINES.get(key) or se._GONE.get(key), se._LIBS.get(key[0])
    return h is None or lib is None or int(lib.formhp_swap_query(h, ticket)) != 0


def _let_be(handle: int) -> None:
    """The job is of no interest any more; those that are over by now are let go of. Never waits."""
    from flliper.srt.layers.moe import formhp_swap_engine as se

    _LEFT.append(int(handle))
    for h in list(_LEFT):
        if _over(h):
            se.async_release(h)
            with contextlib.suppress(ValueError):              # (another thread's look has taken it out)
                _LEFT.remove(h)


class _LaneCopy:
    """ds41-1227: a window's experts on their way out of rows this process did not register: a staged job of the swap engine (``formhp_swap_engine.staged_ring``). A lane thread reads the rows, the thread that
    serves the host's requests goes on; :meth:`after` is where the compute stream needs them. To the round's clock the job is the two marks around a copy."""

    __slots__ = ("handle",)

    def __init__(self, handle: int):
        self.handle = int(handle)

    def after(self, stream: Any) -> bool:
        """``stream`` goes on behind the copies (returns once the last row has been read). False = the job failed, what it did copy lies in front of ``stream`` all the same."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        return bool(se.async_after(self.handle, int(stream.cuda_stream), "peer_cold_lane"))

    def synchronize(self) -> None:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        se.async_wait(self.handle)

    def elapsed_time(self, _end: Any) -> float:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        return max(0, int(se.async_info(self.handle).get("device_ns", 0))) / 1e6

    def __del__(self):
        try:
            _let_be(self.handle)
        except Exception:  # noqa: BLE001 -- the interpreter goes down
            pass


class _Staged:
    __slots__ = ("layer", "rows", "mb", "pos_lut", "experts", "nbytes")

    def __init__(self, layer, rows, mb, pos_lut, experts, nbytes):
        self.layer, self.rows, self.mb, self.pos_lut, self.experts, self.nbytes = layer, rows, mb, pos_lut, experts, nbytes


class PeerColdExecutor:
    """``FormhpPeerRuntime.cold``: stage this peer's share of a prefill window's cold rows on its own card, then add the share's
    partial into every sub-chunk's resident partial. ``stager`` (tests) replaces the CUDA staging: ``stager(layer, rows) ->
    (apply(h, cpu_slots, cpu_w) -> fp32 [c, H], experts, bytes)``."""

    #: nemochonk-422b-1225 FORMHP-COPY-GATE: this card's requests come over the link its experts come over (set at the first one, FormhpPeerRuntime._serve): the staged experts go out in pieces then, the rows
    #: of a window's next part would stand behind all of layer + 1's
    rows_from_host = False
    #: 422b-1227 FORMHP-COPY-GATE: something small of this card's own needs the engine its experts come over -- of every answer the header and the flag, copied out of host memory, and the fence's read-back
    #: (``formhp_pf_put``; ``_pack`` where the 5090 fetches the answer). They stood behind layer + 1's experts, on the compute stream: 1 283 ms of a 3080's pass of 3 085 (:meth:`_in_pieces`)
    #: nemochonk-422b-1225: buffers of a whole window this card holds at a time -- a converter of its own without ``views`` (a V100's: every field of a window in one piece) copies into a third one
    blobs = PEER_RING_BLOBS_PER_ROW
    #: a window's staged rows come into buffers held for the round (set where the format's slot buffers are plain rows)
    two_bufs = False
    #: is this a V100 by its converter; bytes its kernels read behind the last staged row, room every buffer has there (``formhp_v100_gguf_cold``)
    sm70, reads_on = False, 0
    #: nemochonk-422b-1225 FORMHP-PARTNER-LEND: the arena rows this card stages in while no expert lives there (formhp_lent_stage.LentStage); None = in its free memory
    lent: Optional[Any] = None
    #: experts of a window for which this card's free memory is booked, where a card without lent rows stages no more than that (:meth:`keep_to_booked`; a V100 with GGUF experts); None = as many as fit there
    booked: Optional[int] = None
    #: ds41-1227: the last window's copies a lane thread took (:class:`_LaneCopy`), None = none yet
    _lane_last: Optional[_LaneCopy] = None
    _lanes0 = 0
    _gated0 = (0, 0)

    def __init__(self, share: ColdShare, seat: int, *, device: Any, wave: int = START_PEER_CAP, deadline_s: float = SERVING_DEADLINE_S,
                 stager: Optional[Callable[..., Any]] = None, convert: Optional[Callable] = None,
                 tier_fn: Optional[Callable] = None, rank: int = 1, emit: Optional[Callable[[str], None]] = None,
                 ring_max: Optional[int] = None, sub_rows: Optional[int] = None, hidden: Optional[int] = None):
        self.share = share
        self.seat = int(seat)
        self.card = 1 + self.seat
        nc = int(getattr(share, "n_cards", N_CARDS))
        if not 0 <= self.seat < nc - 1:   # formhp-npeer-1104: a seat the board has no row for stops by name (never another seat's row)
            raise ValueError(f"{MARK}: peer seat {self.seat} (card {self.card}) is not on this board of {nc} cards")
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.wave = max(1, int(wave))
        self.deadline_s = float(deadline_s)
        self.stager = stager
        self.rank = rank
        self.emit = emit if emit is not None else logger.info
        self._stream = None
        self._views: Dict[int, List[Any]] = {}
        if stager is None:
            from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave

            class _Arenas(dict):
                def __missing__(self2, layer):  # noqa: N805
                    v = self._layer_views(layer)
                    self2[layer] = v
                    return v

            self._stream = GpuStreamColdWave(_Arenas(), device=self.device, wave=self.wave, convert=convert, tier_fn=tier_fn,
                                             pin=False)
            self._stream.gate.asks = False      # ds41-1228 (FORMHP-COPY-GATE): in turns, without a probe -- one wave beside four other cards' copies is no measurement, and its "no" held all run
        share.stats[self.card, ST_CAP] = float(self.wave)
        self.blobs = PEER_RING_BLOBS_PER_ROW if convert is not None and not callable(getattr(convert, "views", None)) else peer_ring_blobs()
        self.sm70, self.reads_on = bool(getattr(convert, "sm70", self.blobs > 2)), int(getattr(convert, "reads_on", 0))
        try:  # formhp-peervram-1102: this card publishes its free bytes / prefill price on the board and trims its allocator cache
            from flliper.srt import formhp_peer_vram as _pv

            _pv.attach_peer(share, self.card, self.device)
            # formhp-peerroom-1104 (package C): the rows knee (the exchange's prefill sub-chunk) and the staging a ring row holds -- the peer's price is
            # a + ring x staging + b x min(rows, knee), not a line in the chunk's rows (sub_rows None = not known: the linear price of 1102)
            _pv.set_room_geometry(sub_rows, self.blobs * int(getattr(share, "expert_bytes_max", 0) or 0) / float(1 << 20), hidden)
        except Exception:  # noqa: BLE001
            pass
        #: formhp-peerring-1027 (formb88 cap_bound 19..48/48, the 3080s waiting 78 %): the ring in use (published as ST_CAP) grows
        #: from ``wave`` to ``ring_max`` out of VRAM above the plan line (``update_ring`` at each prefill round's end)
        self.ring_max = max(self.wave, int(ring_max) if ring_max is not None else peer_ring_max())
        self.ring = self.wave
        self.mem_fn: Optional[Callable[[], int]] = None  # tests inject the card's avail bytes
        self._ring_said = -1
        self.lent_mib = 0
        self._stand_in: Optional[Any] = None
        self._round_max = 0  # the most rows the host gave this card in one window of the running round
        #: formhp-peerroom-fix-1104: the measured staging (bytes): raw blobs per staged layer, the current window's raw + convert peak, the round's max
        self._stg_raw: Dict[int, int] = {}
        self._stg_win = 0
        self._stg_round = 0
        self._last_round_t = time.monotonic()
        self.stats = {"windows": 0, "experts": 0, "bytes": 0, "failures": 0, "spins": 0, "prefetched": 0, "prefetch_hits": 0,
                      "prefetch_stale": 0}
        self.clock = PeerPrefillClock(rank=rank, card=self.card, emit=self.emit)
        #: formhp-prefill3-1026: copy layer + 1's share while layer l computes (FLLIPER_FORMHP_PEER_COLD_PREFETCH, default on)
        self.prefetch = _peer_prefetch_enabled()
        self._next: Optional[Tuple[int, int, Tuple[int, ...], Any]] = None
        try:
            from flliper.srt import formhp_expert_format as _ef

            self.two_bufs = staged_as_it_lies(_ef.current())      # (its slot buffers are plain rows; another format keeps its own layout and lifetime)
        except Exception:  # noqa: BLE001 -- no boot format (a bare test)
            self.two_bufs = False

    def _in_pieces(self) -> bool:
        """Do this card's experts go out in pieces (formhp_copy_gate)? Where its requests come over the same link, always; else for its answers' sake (``FLLIPER_FORMHP_COPY_GATE_ANSWERS``, also in the
        switch file). WHY: a 3080 brings the next layer's experts ahead behind the FIRST sub-chunk of this one -- 285 MiB on the 422B, ~40 ms at the 7.4 GB/s five cards leave it --, and each of its answers
        needs the engine three times: 16 bytes of header and 4 of flag out of host memory, 4 read back over the bus. Measured (nacht72, passes of 6 121 rows): 12 ms an answer on the 3080s, 1.4 on the V100s,
        whose experts come in pieces; the same sum a pass with two sub-chunks a layer and with three; 0.28 ms where nothing was loading. The 5090 stood ~650 ms a pass for its partners' answers."""
        if self.rows_from_host:
            return True
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_COPY_GATE_ANSWERS.get())

    @property
    def rows_first(self) -> bool:
        """This card's requests and its experts share a link and nothing gets in between the experts (``Gate.stuck``): layer + 1's go out behind the window's last rows, not behind its first."""
        gate = getattr(self._stream, "gate", None)
        return self.rows_from_host and gate is not None and gate.stuck and self._lane_last is None      # (a lane's copies come a few MiB at a time: the rows get in between)

    # -- views ---------------------------------------------------------------------------------------------------
    def _layer_views(self, layer: int) -> List[Any]:
        n = int(self.share.rows[layer])
        return [self.share.expert_view(layer, r) for r in range(n)]

    def _rows_there(self, layer: int, rows: Sequence[int]) -> List[Any]:
        """The layer's rows as this card knows them, each of ``rows`` among them. The list is made once, at the first prompt -- and a card that leaves later has its experts in rows of the file that were not there
        then (``formhp_later_rows``): whoever is given one of them looks at the board again. Raises by name for a row the file really does not have."""
        experts = self._stream.arenas[layer]
        for r in rows:
            if r < len(experts) and experts[r] is not None:
                continue
            e = self.share.expert_view(layer, r) if r < int(self.share.R) else None
            if e is None:
                raise ValueError(f"{MARK}: row {r} of layer {layer} is not in the shared file")
            experts.extend([None] * (r + 1 - len(experts)))
            experts[r] = e
            self.stats["rows_later"] = self.stats.get("rows_later", 0) + 1
        return experts

    # -- the window ------------------------------------------------------------------------------------------------
    def rows_of(self, layer: int, seq: int) -> List[int]:
        """Spin until the host stamped this window (or the deadline names it), then this card's rows."""
        sh = self.share
        t0 = time.monotonic()
        bad = sh.header_mismatch() if hasattr(sh, "header_mismatch") else ""
        if bad:   # formhp-npeer-1104: the host published a board of another card count -- stop by name
            from flliper.srt.formhp_worker_forward import FormhpSequenceDisagreement

            raise FormhpSequenceDisagreement(f"{MARK}: layer {layer} window seq {seq}: {bad}")
        while int(sh.owners[layer, 0]) != int(seq) + 1:
            self.stats["spins"] += 1
            if time.monotonic() - t0 > self.deadline_s:
                from flliper.srt.formhp_worker_forward import FormhpSequenceDisagreement

                raise FormhpSequenceDisagreement(
                    f"{MARK}: layer {layer} window seq {seq}: the host's cold-owner stamp is {int(sh.owners[layer, 0]) - 1} after "
                    f"{self.deadline_s:.1f} s (the host did not assign this prefill window)")
            time.sleep(0)
        own = sh.owners[layer, 1:]
        return [int(r) for r in np.flatnonzero(own == self.card)]

    def _stage_buf(self, n: int, s13: Tuple[int, ...], s2: Tuple[int, ...]) -> Tuple[torch.Tensor, torch.Tensor]:
        """nemochonk-422b-1223: the staged rows alternate between TWO buffers for the length of a prefill round. A fresh pair per window was a THIRD blob: the
        window before was freed on the compute stream but stayed parked behind the copy stream (``record_stream``) while the next one was allocated --
        nacht19, 3080b: 1 620 MiB over the reserved, 237 MiB free, against the two blobs a row the room price counts. The buffer taken here was
        filled two stagings ago: its window's launches are all on the compute stream, and the copy stream waits for that stream before it writes.
        nemochonk-422b-1225: where the round stages in the arena's lent rows these two ARE the buffers, no memory is taken."""
        got = self.lent.raw(n, s13, s2) if self.lent is not None else None
        if got is not None:
            return got
        self._buf_i = 1 - int(self.__dict__.get("_buf_i", 1))
        bufs = self.__dict__.setdefault("_bufs", [None, None])
        b = bufs[self._buf_i]
        if b is not None and (tuple(b[0].shape[1:]) != s13 or tuple(b[1].shape[1:]) != s2):
            b = bufs[self._buf_i] = self._as_rows(b, s13, s2)
        if b is None or int(b[0].shape[0]) < n:
            self._buf_drop(self._buf_i)
            m = self._buf_rows(n)
            self._round_held = max(int(self.__dict__.get("_round_held", 0) or 0), m)    # what the round's staging HOLDS (the room price; _round_max = what it was asked)
            b = bufs[self._buf_i] = self._as_rows([torch.empty(m * each + self.reads_on, dtype=torch.uint8, device=self.device) for each in self._row_most(s13, s2)], s13, s2)
        return b[0][:n], b[1][:n]

    def _as_rows(self, b: Sequence[torch.Tensor], s13: Tuple[int, ...], s2: Tuple[int, ...]) -> Tuple[torch.Tensor, torch.Tensor]:
        """The memory of a pair of staging buffers as rows of these shapes, as many as both have room for."""
        flat, each = [torch.empty(0, dtype=torch.uint8, device=t.device).set_(t.untyped_storage()) for t in b], (math.prod(s13), math.prod(s2))
        m = min((int(f.numel()) - self.reads_on) // k for f, k in zip(flat, each))
        g, d = (f[: m * k].view(m, *s) for f, k, s in zip(flat, each, (s13, s2)))
        return g, d

    def _row_most(self, s13: Tuple[int, ...], s2: Tuple[int, ...]) -> Tuple[int, int]:
        """Bytes of the two parts of an expert in RAM, the most any layer has: a GGUF checkpoint's types change with the layer, and buffers of each layer's own size came one behind the other -- a new pair at every change, the ones
        before parked behind the copy stream or left in torch's cache for nobody."""
        most = self.__dict__.get("_most")
        if most is None:
            forms = [(s13, s2)]
            with contextlib.suppress(Exception):             # (a stand-in share: the shapes it is asked for)
                forms += [self.share.geometry_of(l)[:2] for l in range(int(self.share.L)) if int(self.share.rows[l])]
            most = self._most = tuple(max(math.prod(f[j]) for f in forms) for j in (0, 1))
        return max(most[0], math.prod(s13)), max(most[1], math.prod(s2))

    def _whole_buf(self, w13b: torch.Tensor, w2b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The memory a window's rows are staged in, all of it: the round's held pair where they are the front of it, else the rows as they are (the arena's lent rows, a format with buffers of its own)."""
        held = (self.__dict__.get("_bufs") or (None, None))[int(self.__dict__.get("_buf_i", 0))] if self.two_bufs else None
        return held if held is not None and held[0].data_ptr() == w13b.data_ptr() else (w13b, w2b)

    def _third_buf(self, layer: int, n: int) -> Optional[Dict[str, torch.Tensor]]:
        """nemochonk-422b-1225: the rows a converter copies a window's experts into, held for the round at the ring's size like the two they come from. A fresh set a window was booked by nobody (the price had two
        buffers a row) and, cut to each window's own number, left segments the next one could not use: nacht60, a V100, 13 experts a window at most, 560 MiB taken where 206 were priced, 345 free at the
        lowest -- "the measured cold staging of a peer window exceeded its computed bound" in every minute with a wide pass. The copy runs on the compute stream, behind the kernels of the window
        before. None = the converter offers none (its own memory, as before)."""
        make = getattr(self._stream.convert, "rows_for", None)
        if not callable(make):
            return None
        form = self.share.geometry_of(layer)[:2]
        have = self.__dict__.get("_third")
        if have is None or have[0] != form or have[1] < n:
            self._third = None
            m = self._buf_rows(n)
            self._round_held = max(int(self.__dict__.get("_round_held", 0) or 0), m)
            have = self._third = (form, m, make(layer, m, self.device))
        return {f: t[:n] for f, t in have[2].items()}

    def _buf_rows(self, n: int) -> int:
        """Rows of a fresh staging buffer: the most this card may be handed a window (its own published ring cap), at ONCE. Growing by eights kept every smaller
        generation parked behind the copy stream and left segments the next one cannot use -- nacht24: 3080s down to 171 / 279 MiB free beside a cap that was
        priced to leave a GiB."""
        cap = 0
        try:
            cap = int(self.share.stats[self.card, ST_CAP])
        except Exception:  # noqa: BLE001 -- no board (a unit world): the window's own rows
            pass
        if self.lent is not None:
            return max(int(n), min(cap, self._small_ring()) if cap > 0 else self._small_ring())      # (beside lent rows: the small ring -- the board may still say the rows are its own)
        return max(int(n), min(int(self.ring_max), max(-(-int(n) // 8) * 8, cap)))

    def _by_lane(self, experts: Sequence[Any], rows: Sequence[int], w13b: torch.Tensor, w2b: torch.Tensor, stream: Any) -> Optional[_LaneCopy]:
        """ds41-1227: the share's bytes on a lane thread, behind what ``stream`` (the copy stream) was given so far -- where this process did not register the shared rows. None = not taken: as before."""
        if stream is None or getattr(self.share, "pinned", True) or not _cold_engine_on():
            return None
        from flliper.srt.layers.moe import formhp_swap_engine as se

        mib = lane_ring_mib()
        if mib <= 0 or not se.staged_ring(self.device, mib << 20):
            return None
        ops = _cold_ops(experts, rows, w13b, w2b)
        got = None if ops is None else se.submit_async(self.device, experts[rows[0]].gu, ops, "peer_cold_lane", stream=int(stream.cuda_stream), staged=True, piece=self._lane_piece())
        if got is None:
            self._lane_join()          # (the copy that runs instead goes over the copy stream, into buffers a lane may still be writing)
            return None
        self._lane_last = _LaneCopy(got)
        self.stats["lane"] = self.stats.get("lane", 0) + 1
        return self._lane_last

    def _lane_piece(self) -> int:
        """FORMHP-COPY-GATE for the lane: this card's answers go in between the experts it brings ahead, after so many bytes at most (0 = behind all the ring holds)."""
        ask = getattr(getattr(self._stream, "gate", None), "lane_piece", None)
        return 0 if ask is None else ask()

    def _lane_join(self) -> None:
        """The copy stream goes on behind the lane's copies, and every row they read has been read: whoever hands the staging buffers on behind that stream means these copies, too."""
        cs = getattr(self._stream, "_copy_stream", None)
        if self._lane_last is not None and cs is not None:
            self._lane_last.after(cs)

    def _buf_drop(self, i: int) -> None:
        bufs = self.__dict__.get("_bufs")
        b = bufs[i] if bufs else None
        if b is None:
            return
        self._lane_join()
        cs = getattr(self._stream, "_copy_stream", None)
        if self.cuda and cs is not None:
            for t in b:
                t.record_stream(cs)
        bufs[i] = None

    def stage_copy(self, layer: int, rows: Sequence[int]) -> Any:
        """Phase 1: queue the share's bytes host -> this card on the side stream (returns at once; the resident experts of the
        sub-chunk are launched while the copy runs). None when this card took no row."""
        if not rows:
            return None
        if len(rows) > self.ring_max:
            raise ValueError(f"{MARK}: {len(rows)} rows assigned, this peer's ring holds at most {self.ring_max}")
        self._round_max = max(self._round_max, len(rows))  # formhp-peerring-1027: the ring's pressure this round
        rows = list(rows)
        if self.stager is not None:
            return ("injected", layer, rows)
        cs = self._stream
        experts = self._rows_there(layer, rows)
        from flliper.srt.environ import envs

        fe = bool(envs.FLLIPER_FORMHP_PEER_COLD_FOREACH.get())
        n = len(rows)
        if fe:
            # formhp-pfcold-1028: the row scales in ONE numpy gather (tolist = the same float32 -> float as float(np.float32))
            sc = self.share.scales[layer, rows].tolist()
            for r, (g, d) in zip(rows, sc):  # a swap may have rewritten a row's scales: the host published them with the owners
                e = experts[r]
                e.sg = e.su = g
                e.sd = d
        else:
            for r in rows:  # the scales of a row may have been rewritten by a swap: the host published them with the owners
                e = experts[r]
                e.sg = e.su = float(self.share.scales[layer, r, 0])
                e.sd = float(self.share.scales[layer, r, 1])
            sc = None
        e0 = experts[rows[0]]
        a_pre = _alloc_bytes(self.device) if self.cuda else 0   # formhp-peerroom-fix-1104: the raw blobs' allocator bytes (host counter, no sync)
        # formhp-ggufpad-1031: the format lays the down slots out (GGUF: zeroed guard rows where the llama.cpp MMQ reads past K = I)
        from flliper.srt import formhp_expert_format as _ef

        if self.two_bufs:
            w13b, w2b = self._stage_buf(n, tuple(e0.gu.shape), tuple(e0.down.shape))
        else:
            w13b = torch.empty((n, *e0.gu.shape), dtype=torch.uint8, device=self.device)
            w2b = _ef.current().slot_buffer("w2", n, tuple(e0.down.shape), self.device)
        pos_lut, sg, sd = cs._plan(layer, experts, rows, scales=sc)
        if self.cuda:
            self._stg_raw[int(layer)] = max(0, _alloc_bytes(self.device) - a_pre)
        cur = torch.cuda.current_stream(self.device) if self.cuda else None
        st = cs._copy_stream
        sp = self.clock.spans
        if st is not None:
            st.wait_stream(cur)  # the buffers were allocated on the compute stream
            if self.lent is not None:
                self.lent.order(st)
        copied = None
        with (torch.cuda.stream(st) if st is not None else contextlib.nullcontext()):
            _fresh.slot(*self._whole_buf(w13b, w2b))        # FORMHP-FRESH-FILL: nothing unless the switch is on
            lane = self._by_lane(experts, rows, w13b, w2b, st)
            if lane is not None:                            # (its time on the card is the job's own)
                if sp.enabled and sp.cuda:
                    sp.add("h2d", lane, lane)               # (read at the round's end, when the job is through)
                return ("cuda", layer, rows, w13b, w2b, pos_lut, sg, sd, lane)
            t0 = sp.mark(st)
            if self._in_pieces() and cs.gate.wave(w13b, w2b, [experts[r].gu for r in rows], [experts[r].down for r in rows], st):
                pass  # FORMHP-COPY-GATE: in pieces, the next request's rows go in between
            elif fe and _cold_engine_copy(experts, rows, w13b, w2b, self.device):
                pass  # formhp-coldstart-1029 stage 2d: ONE swap-engine job of raw addresses (the copy stream waits for it)
            elif fe:
                # formhp-pfcold-1028: the 2n row copies as ONE _foreach_copy_ (one dispatcher call / GIL hand-over instead of
                # 2n inside the peer's cold_apply -- prefetch_next stages layer + 1 there); views by plain getitem
                srcs = [experts[r].gu for r in rows] + [experts[r].down for r in rows]
                torch._foreach_copy_(list(w13b.unbind(0)) + list(w2b.unbind(0)), srcs, non_blocking=True)
            else:
                for j, r in enumerate(rows):
                    e = experts[r]
                    w13b[j].copy_(e.gu, non_blocking=True)
                    w2b[j].copy_(e.down, non_blocking=True)
            t1 = sp.mark(st)
            if st is not None:
                copied = torch.cuda.Event()
                copied.record(st)
        sp.add("h2d", t0, t1)
        return ("cuda", layer, rows, w13b, w2b, pos_lut, sg, sd, copied)

    def stage_finish(self, pending: Any) -> Optional[_Staged]:
        """Phase 2: the compute stream waits for the copy, converts ggml -> Marlin on this card; the result is kept for every
        sub-chunk of the window."""
        if pending is None:
            return None
        if pending[0] == "injected":
            _k, layer, rows = pending
            apply, n, nb = self.stager(layer, rows)
            self.stats["bytes"] += nb
            if self.clock.active:
                self.clock.nbytes += nb
            return _Staged(layer, rows, apply, None, n, nb)
        _k, layer, rows, w13b, w2b, pos_lut, sg, sd, copied = pending
        cs = self._stream
        sp = self.clock.spans
        if copied is not None:
            # formhp-pfbw-1026: the compute stream's stall on the copy (two events with only the wait between them)
            tw = sp.mark()
            cur = torch.cuda.current_stream(self.device)
            if not isinstance(copied, _LaneCopy):
                cur.wait_event(copied)
            elif not copied.after(cur):                     # (named by the engine: every byte once more, the way without it)
                srcs = [cs.arenas[layer][r].gu for r in rows] + [cs.arenas[layer][r].down for r in rows]
                torch._foreach_copy_(list(w13b.unbind(0)) + list(w2b.unbind(0)), srcs, non_blocking=True)
            sp.add("wait_copy", tw, sp.mark())
        t2 = sp.mark()
        watch = None
        if self.cuda:   # formhp-peerroom-fix-1104: the convert's peak above its start (its temporaries + the Marlin blobs), a nested peak watch
            try:
                from flliper.srt import formhp_peak_watch as _pw

                c0, watch = _alloc_bytes(self.device), _pw.open_watch(torch.cuda)
            except Exception:  # noqa: BLE001 -- an instrument
                watch = None
        views = getattr(cs.convert, "views", None)
        third = None
        if self.two_bufs and not callable(views):
            third = self.lent.out(len(rows)) if self.lent is not None else None      # (FORMHP-PARTNER-LEND: the round stages in the arena's lent rows, this buffer too)
            third = self._third_buf(layer, len(rows)) if third is None else third
        # the converter's own switch, unchanged by the measurement (review npeer-pcfix-1104 P1: NVFP4 / INT4 converters take no ``layer``)
        if callable(views):
            mb = views(w13b, w2b, sg, sd, layer=layer)       # formhp-422b-1222: the staged rows themselves (no second blob, no copy)
        elif getattr(cs.convert, "wants_layer", False):
            # formb219 (GGUF, per-layer ggml types: gate/up IQ3_S x47 + IQ4_XS x1, down IQ4_NL x43 + Q8_0 x5): the converter needs the
            # layer -- without it both 3080s fell back to the host ("the layer's types are needed (mixed per-layer types)")
            mb = cs.convert(w13b, w2b, sg, sd, layer=layer, **({} if third is None else {"out": third}))
        else:
            mb = cs.convert(w13b, w2b, sg, sd)
        sp.add("convert", t2, sp.mark())
        if watch is not None:
            try:
                from flliper.srt import formhp_peak_watch as _pw

                conv = max(0, int(_pw.read(watch, torch.cuda)[0]) - c0)
                _pw.close(watch)
                # the window's staging at its peak: raw(l) + the convert's peak + raw(l + 1) of the prefetch staged beside it (its bytes are
                # added when it is staged, ``note_prefetch_bytes``) -- the three blobs the bound counts
                self._stg_win = int(self._stg_raw.pop(int(layer), 0)) + conv
                self._stg_round = max(self._stg_round, self._stg_win)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        if self.cuda and cs._copy_stream is not None:
            # the ring buffers are freed on the compute stream; their copy ran on the side stream
            w13b.record_stream(cs._copy_stream)
            w2b.record_stream(cs._copy_stream)
        n = len(rows)
        nb = n * (w13b[0].numel() + w2b[0].numel())
        self.stats["bytes"] += nb
        if self.clock.active:
            self.clock.nbytes += nb
        return _Staged(layer, rows, mb, pos_lut, n, nb)

    def stage(self, layer: int, rows: Sequence[int]) -> Optional[_Staged]:
        return self.stage_finish(self.stage_copy(layer, rows))

    # -- formhp-prefill3-1026: the copy of layer + 1's share runs while layer l computes ------------------------------
    def prefetch_next(self, layer: int, seq: int, layers: int) -> bool:
        """After layer ``layer``'s share was staged: if the host already stamped layer + 1 (its pre-assignment, same round), queue
        the copy of this card's rows of layer + 1 on the side stream now -- the link works through the rest of layer l, the
        host's dense layers and its own puts. Never waits (one read of the stamp). True when a copy was queued."""
        self._next = None
        nl = int(layer) + 1
        if not self.prefetch or nl >= int(layers) or nl >= self.share.L:
            return False
        seq_n = (int(seq) + 1) % SEQ_MODULUS
        if int(self.share.owners[nl, 0]) != seq_n + 1:
            return False
        own = self.share.owners[nl, 1:]
        rows = [int(r) for r in np.flatnonzero(own == self.card)]
        if not rows or len(rows) > self.ring_max:
            return False
        try:
            self._next = (nl, seq_n, tuple(rows), self.stage_copy(nl, rows))
            if self.cuda:   # formhp-peerroom-fix-1104: raw(l + 1) lives beside the window's raw(l) + Marlin(l): the third blob, measured
                self._stg_round = max(self._stg_round, self._stg_win + int(self._stg_raw.get(nl, 0)))
        except Exception as exc:  # noqa: BLE001 -- the window then copies at its first request (the old order), sampled + named
            self.stats["prefetch_errors"] = self.stats.get("prefetch_errors", 0) + 1
            try:  # review Q1 MUSS 3: a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
                from flliper.srt import formhp_vram_ledger as _fvl

                _fvl.oom_caught("FORMHP-PEERCOLD prefetch (copied at first request)", exc)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            if self.stats["prefetch_errors"] == 1 or self.stats["prefetch_errors"] % 1024 == 0:
                logger.warning("%s prefetch of layer %d failed on card %d (%s: %s): copied at its first request (errors=%d)",
                               MARK, nl, self.card, type(exc).__name__, exc, self.stats["prefetch_errors"])
            return False
        self.stats["prefetched"] += 1
        return True

    def take_prefetched(self, layer: int, seq: int, rows: Sequence[int]) -> Any:
        """The pending copy of (layer, seq) when its rows are exactly ``rows`` (the host's owners for that window), else None
        (a stale prefetch is dropped: its buffers die with it, the copy stream ordering keeps them alive until the copy ran)."""
        nxt, self._next = self._next, None
        if nxt is None:
            return None
        if nxt[0] == int(layer) and nxt[1] == int(seq) and nxt[2] == tuple(int(r) for r in rows):
            self.stats["prefetch_hits"] += 1
            return nxt[3]
        self.stats["prefetch_stale"] += 1
        pend = nxt[3]
        self._lane_join()
        if self.cuda and isinstance(pend, tuple) and pend and pend[0] == "cuda" and self._stream._copy_stream is not None:
            pend[3].record_stream(self._stream._copy_stream)
            pend[4].record_stream(self._stream._copy_stream)
        return None

    def apply(self, staged: _Staged, h: torch.Tensor, cpu_slots: torch.Tensor, cpu_w: torch.Tensor, add: Optional[Callable[..., None]] = None) -> Optional[torch.Tensor]:
        """This card's share of the window's cold experts for one sub-chunk, fp32 [T, H]. ``add(tier_fn, staged block, h, places, weights)`` (FORMHP-PEER-SUMS): the caller adds them where his sums stand, and None comes back."""
        sp = self.clock.spans
        t0 = sp.mark()
        if staged.pos_lut is None:  # injected stager
            part = staged.mb(h, cpu_slots, cpu_w)
        else:
            T, k = int(cpu_slots.shape[0]), int(cpu_slots.shape[1])
            idx = (cpu_slots.to(torch.int64) + 1).reshape(-1)
            if host_only_rows_on():
                # formhp-peercold-hostonly-1128 (305), RECURRING (Z1D13 / g25v 25.11. ``gpucore.977``; Z1D78 / g25ur38 28.11.
                # ``gpucore.979`` on the 3080b and ``gpucore.978`` on the 3080a -- every boot whose cut left experts without a GPU place):
                # ``pos_lut`` has ONE entry per CPU row THIS CARD knows (``_plan``: ``n_rows = len(experts)`` = the rows of the shared file), the
                # window's ``cpu_slots`` are the HOST's row numbers. "FORMHP-PEERCOLD on (host): ... rows_shared=1854 rows_host_only=5395": 5395 rows
                # lived in the host's arena only, their numbers lie behind this card's table. ``index_select`` with more than 16 indices is a
                # ``gather`` inside torch (creditwait-0749-1109; the Python gather guard does not see it): the device assert of
                # ``_scatter_gather_elementwise_kernel<128, 8, ... OpaqueType<8>, long>`` (cuda-gdb: 5120 lanes = the 512-row warm pass x top-k 10,
                # registers 84 / 148), "Fatal Python error: Aborted", "CUDA error: unspecified launch failure", the host's ``FormhpPeerGone``, BOOT
                # FAIL. A row this card does not know is never one of ITS rows (``stage`` maps only rows of its own table): the lane reads entry 0
                # = -1 = "not streamed here", like every lane of another card's row -- the host computes it. Counted, named on the round's line.
                n_lut = int(staged.pos_lut.shape[0])
                beyond = idx >= n_lut
                idx = torch.where(beyond, torch.zeros_like(idx), idx)
                if self.clock.active:
                    self.clock.host_only = self.clock.host_only + beyond.sum()  # read once at the round end
            pos = staged.pos_lut.index_select(0, idx).view(T, k)
            if add is None:
                part = self._stream.tier_fn(staged.mb, h, pos.to(torch.int32), cpu_w)
            else:
                part = add(self._stream.tier_fn, staged.mb, h, pos.to(torch.int32), cpu_w)
            if self.clock.active:
                self.clock.lookups = self.clock.lookups + (pos >= 0).sum()  # read once at the round end
        sp.add("compute", t0, sp.mark())
        return part

    def note_window(self, layer: int, mine: int) -> None:
        self.stats["windows"] += 1
        self.stats["experts"] += int(mine)
        self.clock.experts += int(mine)
        self.clock.windows += 1 if mine else 0
        self.clock.round_total += int(np.count_nonzero(self.share.owners[layer, 1:] >= 0))

    def _avail_bytes(self) -> int:
        if self.mem_fn is not None:
            return int(self.mem_fn())
        if not self.cuda:
            return 0
        from flliper.srt.formhp_card_room import available_bytes

        return int(available_bytes(self.device, exact=False) or 0)

    def _lender(self) -> Any:
        """formhp-peerring-1027: the card's lender -- the VRAM part's (``formhp_card_lend.install``), else the stand-in that
        grants only VRAM above the plan line (the booked wave's buffers counted as in use)."""
        from flliper.srt import formhp_card_lend as CL

        got = CL.installed()
        if got is not None:
            return got
        if self._stand_in is None:
            self._stand_in = CL.AvailLender(self._avail_bytes,
                                            lambda: self.blobs * int(self.share.expert_bytes_max) * self.wave)
        return self._stand_in

    def _small_ring(self) -> int:
        """nemochonk-422b-1225: the experts a window stages in the free memory of a card whose lent rows are not its own now."""
        from flliper.srt import formhp_peer_vram as _pv

        return int(_pv.ring_cap(min(SMALL_RING, int(self.ring)), self.share, air=0))

    def keep_to_booked(self) -> None:
        """The construction, on a card that lends no rows although the start does: its windows are staged in its free memory, all of them."""
        if self.lent is None and self.booked is not None and self.booked < self.ring_max:
            self.wave = self.ring = self.ring_max = max(1, int(self.booked))
            logger.info("%s card=%d lends no rows: a window stages up to %d experts here, in the memory booked for them", MARK, self.card, self.ring)
            self.publish_room()

    def _room_cap(self) -> int:
        """formhp-peerroom-1104 (package C): the ring the host's split may use -- ``formhp_peer_vram.ring_cap``: min(ring, the cold staging that fits
        beside the row tensors of a full sub-chunk above the plan line), never below 1 (ST_CAP <= 0 reads as 'not published' = START_PEER_CAP on the
        host, ``RateModel.table``). Never raises: the ring.

        nemochonk-422b-1225: with lent rows it is theirs while no expert lives there; while they do, what a SHORT prompt streams over this card (:data:`SMALL_RING`), in the memory above the hard line."""
        try:
            from flliper.srt import formhp_peer_vram as _pv

            if self.lent is not None:
                return min(int(self.ring_max), int(self.lent.cap)) if self.lent.vacant() else self._small_ring()
            return int(_pv.ring_cap(int(self.ring), self.share))
        except Exception:  # noqa: BLE001 -- the ring as before
            return int(self.ring)

    def publish_room(self) -> None:
        """What the host's next split may give this card, and what it has for it beside its free memory. (The pool last: the host waits for it and then reads the ring.)"""
        row = self.share.stats[self.card]
        row[ST_CAP] = float(self._room_cap())
        if self.lent is not None:
            row[ST_PV_LENT_N] = float(self.lent.n["rounds"])
            row[ST_PV_POOL] = self.lent.mine_mib()

    def _publish_ring(self, why: str) -> None:
        self.publish_room()
        try:  # formhp-peerroom-1104: the ring before the fit, for the host's peer-room effect line
            self.share.stats[self.card, ST_PV_RING] = float(self.ring)
        except Exception:  # noqa: BLE001 -- an old board without the column
            pass
        if self.ring != self._ring_said:
            self._ring_said = self.ring
            logger.info("%s RING card=%d ring=%d (wave %d, max %d, lent %d MiB from the card's expert slots: %s; %d blobs a row; "
                        "FLLIPER_FORMHP_PEER_COLD_RING)", MARK, self.card, self.ring, self.wave, self.ring_max, self.lent_mib,
                        why, self.blobs)

    def update_ring(self) -> int:
        """formhp-peerring-1027 (the ring borrows from the 3080's expert slots in prefill, the
        CHUNK-ROOM pattern): at a prefill round's end -- the host filled the ring in some window (``_round_max >= ring``) and
        it can grow: lend (ring_max - ring) rows x 3 blobs; the round stayed within the wave: give the loan back. Published as
        ST_CAP (the host's next split); never below the wave (booked since boot)."""
        self._buf_drop(0)      # (the round is over: its staging buffers go back)
        self._buf_drop(1)
        self._third = None
        per = self.blobs * int(self.share.expert_bytes_max)   # formhp-coldshape-1031: the largest layer form
        used, self._round_max, self._round_held = self._round_max, 0, 0
        try:
            if per > 0 and used >= self.ring and self.ring < self.ring_max:
                want = -(-(self.ring_max - self.ring) * per // (1 << 20))
                got = int(self._lender().lend(int(want), f"peer{self.card} cold ring {self.ring}->{self.ring_max}"))
                if got > 0:
                    self.lent_mib += got
                    self.ring = min(self.ring_max, self.wave + int(self.lent_mib * (1 << 20) // per))
                self._publish_ring(f"lend {got} of {want} MiB")
            elif self.lent_mib > 0 and used < self.wave:
                self.give_back("prefill within the wave")
            else:
                self._publish_ring("kept")
        except Exception as exc:  # noqa: BLE001 -- the wave (booked), named
            self.ring = self.wave
            self._publish_ring(f"{type(exc).__name__}: {exc}")
        self._last_round_t = time.monotonic()
        return self.ring

    def give_back(self, why: str) -> None:
        """The loan goes back to the card's expert slots; the ring returns to the wave."""
        try:
            if self.lent_mib > 0:
                self._lender().give_back(f"peer{self.card} cold ring: {why}")
        finally:
            self.lent_mib = 0
            self.ring = self.wave
            self._publish_ring(f"give back ({why})")

    def idle_tick(self, linger_s: float = 5.0) -> None:
        """At a round start on the peer (any round): a loan whose last prefill round ended more than ``linger_s`` ago goes back
        -- the decode gets the 3080's expert slots back (formb59 class: a room held through the decode)."""
        if self.lent_mib > 0 and time.monotonic() - self._last_round_t > float(linger_s):
            self.give_back(f"no prefill round for {linger_s:.0f} s")
        if self.cuda:  # formhp-peervram-1102: trim the allocator cache under the line, publish free + trimmable
            from flliper.srt import formhp_chunk_fit as _cf
            from flliper.srt import formhp_peer_vram as _pv

            # at an event (a prefill round's end, an applied record; 2.5 s of age), as a card without a cold share has done since P4 -- not in front of every round of an answer: 0.24 to 0.33 ms on this
            # card's thread, up to 68 times a second (94602ccf9b). A model that takes its cache back in front of each round stays with that
            if _pv.publish_due() or _cf.saturating_model():
                _pv.round_start()
                # formhp-peerroom-1104 (package C): the ring the host's next split may use follows the card's free bytes of THIS round start (ST_CAP;
                # a board write, no allocation, no sync)
                self.publish_room()

    def end_round(self, layers: int) -> str:
        """The prefill round's line, and this card's measured rates published on the board (the host's next split reads them)."""
        # formhp-peerroom-1104 (package C): the round's cold staging bound = the most rows one window staged x the blobs a row holds (raw l + Marlin l +
        # raw l + 1) -- read before update_ring takes _round_max back to 0; the peer's price splits it off the round's transient
        # nemochonk-422b-1225: a round that staged in the arena's lent rows took none of it
        self._lane_join()
        in_rows = self.lent is not None and self.lent.leave(getattr(self._stream, "_copy_stream", None))
        #: v100-1226: a round in the free memory beside lent rows says nothing of the passes the price is for, which stage in the rows (9e40ed63da: one such round, 248 MiB of its staging in the intercept,
        #: and every later pass was one row wide)
        self.clock.sample = self.lent is None or in_rows
        held = int(self.__dict__.get("_round_held", 0) or 0)
        self.clock.stage_mib = float(held if in_rows else max(self._round_max, held)) * self.blobs * int(getattr(self.share, "expert_bytes_max", 0) or 0) / float(1 << 20)
        # formhp-peerroom-fix-1104: the MEASURED staging peak of the round's worst window beside the bound (-1 = not measured: no CUDA staging)
        self.clock.stage_meas_mib = (self._stg_round / float(1 << 20)) if (self.cuda and self._stg_round > 0) else -1.0
        self._stg_round, self._stg_win = 0, 0
        self._stg_raw.clear()
        self.update_ring()
        st = self.stats
        h0 = getattr(self, "_hits0", (0, 0))
        gate = getattr(self._stream, "gate", None)
        lanes = st.get("lane", 0)
        from flliper.srt.layers.moe import formhp_swap_engine as _se

        g0 = getattr(self, "_gated0", (0, 0))
        turns = _se.gate_counts(self.device) if lanes > self._lanes0 else g0
        self.clock.extra = " ".join([f"prefetch_hits={st['prefetch_hits'] - h0[0]} prefetch_stale={st['prefetch_stale'] - h0[1]}"] + ([t] if gate is not None and (t := gate.take()) else [])
                                    + ([f"lane=windows:{lanes - self._lanes0},ring_mib:{lane_ring_mib()}"
                                        + (f",gated:{turns[0] - g0[0]},seams:{turns[1] - g0[1]},piece_mib:{self._lane_piece() / 2**20:.1f}" if turns[0] > g0[0] else "")] if lanes > self._lanes0 else []))
        self._hits0, self._lanes0, self._gated0 = (st["prefetch_hits"], st["prefetch_stale"]), lanes, turns
        res = self.clock.end()
        if self.cuda:
            from flliper.srt import formhp_peer_vram as _pv

            _pv.note_event()                                  # its memory moved: the next round start publishes
        if res and gate is not None:
            gate.note_round(self.clock.nbytes, res["h2d"])
        if res:
            RateModel.update(self.share.stats[self.card], h2d_ms=res["h2d"], conv_ms=res["convert"], comp_ms=res["compute"],
                             experts=self.clock.experts, lookups=int(res["lookups"]), res_ms=res["resident"],
                             tokens=int(self.clock.walked), chunk_rows=int(self.clock.tokens),      # (ds41-1227: the rows of all its windows: a model may skip rows in its upper blocks)
                             wait_ms=res.get("wait_copy", 0.0), windows=int(self.clock.windows) or int(layers))      # (ds41-1227: the windows it had experts in: beside a pass's empty ones 120
                                                                                                      #  experts in 20 windows were 3 a window, too few to measure by, and its price froze)
        return self.clock.last_line

    def say(self, layer: int, seq: int, word: int) -> None:
        """What became of this card's share in its answers of the window: ``word`` = -n, it is in the first n of them; >= 0, it is in none from that one on. In front of the answer it speaks of. The host takes
        no window for whole before every peer with a share has said so (``HostPeerCold.unsaid``). The word first, then whose it is: whoever sees the window's stamp sees its word, not the last round's."""
        f = self.share.fail[self.seat, layer]
        f[1] = int(word)
        f[0] = int(seq) + 1

    def fail(self, layer: int, seq: int, chunk: int, exc: BaseException) -> None:
        """Name the failure on the board: the host computes this share (from ``chunk`` on) itself after the collect."""
        self.say(layer, seq, int(chunk))
        self.stats["failures"] += 1
        try:  # review Q1 MUSS 3: a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
            from flliper.srt import formhp_vram_ledger as _fvl

            _fvl.oom_caught("FORMHP-PEERCOLD fallback (the host computes the share)", exc)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if self.stats["failures"] == 1 or self.stats["failures"] % 1024 == 0:
            logger.warning("%s FALLBACK host card=%d layer=%d seq=%d chunk=%d failures=%d: %s: %s (the host computes this share; "
                           "sampled)", MARK, self.card, layer, seq, chunk, self.stats["failures"], type(exc).__name__,
                           str(exc).strip().splitlines()[0][:300] if str(exc).strip() else "")


def _pfclock_stream_sync() -> bool:
    """``FLLIPER_FORMHP_PEER_PFCLOCK_STREAM_SYNC`` (environ.py, default ON; 0 = the device-wide ``torch.cuda.synchronize`` at the round end, as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_PFCLOCK_STREAM_SYNC.get())
    except Exception:  # noqa: BLE001
        return (os.environ.get("FLLIPER_FORMHP_PEER_PFCLOCK_STREAM_SYNC") or "1").strip().lower() not in ("0", "false", "off", "no")


_ROOM_POOL_FAILS = [0]


def _enter_room_pool() -> Any:
    """formhp-vramboss-s4-1109 S4d (peer, the prefill round's start): while rows are lent to this peer (a ROWS LEND of the Hauptverteiler's peer room) and
    the switch is on, the round's allocations go into the lent field tails (``formhp_peer_rows.stage_pool(spill=True)``: the tails first, then cudaMalloc).
    -> the entered context (to leave at the round's end) or None (nothing lent / off / not available: the normal allocator, as before). Never raises."""
    try:
        from flliper.srt import formhp_peer_rows as _pr

        if not _pr._ST["lent"] or not _pr._ST.get("room_mode") or _pr._ST["lib"] is None or not _pr.spill_on():
            return None
        cm = _pr.stage_pool(spill=True)
        cm.__enter__()
        return cm
    except Exception as exc:  # noqa: BLE001 -- the normal allocator, named (once)
        _ROOM_POOL_FAILS[0] += 1
        if _ROOM_POOL_FAILS[0] == 1:
            logger.warning("%s peer room pool not entered: %s: %s (the round allocates as before; further failures only counted)", MARK, type(exc).__name__, exc)
        return None


def _exit_room_pool(cm: Any) -> None:
    if cm is None:
        return
    try:
        cm.__exit__(None, None, None)
        from flliper.srt import formhp_peer_rows as _pr

        _pr.note_pool_round()   # formhp-vramboss-s4d-1109: the round ran in the room pool (the first one of an episode says the POOL line)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s peer room pool exit failed: %s: %s", MARK, type(exc).__name__, exc)


class PeerPrefillClock:
    """``FORMHP-PREFILLCLOCK rank=<peer>`` -- one line per prefill round on each peer: wall (first request -> last partial sent),
    wait (spin on the request flags and the owner stamp), h2d / convert / compute of its cold share (CUDA events, read once at the
    round end), resident (its resident experts), the cold experts it took and their share of the round's cold experts."""

    def __init__(self, rank: int, card: int, emit: Callable[[str], None]):
        from flliper.srt.layers.moe.formhp_cold_stream import _Spans

        self.rank, self.card, self.emit = rank, card, emit
        #: formhp-pfbw-1026: FORMHP-PREFILLBW goes to the log (its own sink: callers counting the PREFILLCLOCK lines see exactly those)
        self.emit_bw: Callable[[str], None] = logger.info
        self.last_bw_line = ""
        self._Spans = _Spans
        self.spans = _Spans(False, enabled=False)
        self.active = False
        self.n = 0
        self.last_line = ""

    def begin(self, cuda: bool) -> None:
        self.spans = self._Spans(cuda)
        self.active = True
        self.t0 = time.perf_counter()
        self.wait_ms = 0.0
        self.experts = 0
        self.nbytes = 0
        self.lookups: Any = 0
        self.host_only: Any = 0   # formhp-peercold-hostonly-1128 (305): lanes whose CPU row only the host knows
        self.tokens = 0
        self.walked = 0     # ds41-1227: the rows of every window of the round (``tokens`` = its first window's)
        self.windows = 0    # ... and the windows this card had cold experts in
        self.round_total = 0
        self.stage_mib = 0.0  # formhp-peerroom-1104: the round's cold staging bound (PeerColdExecutor.end_round)
        self.stage_meas_mib = -1.0  # formhp-peerroom-fix-1104: the round's measured staging peak (-1 = not measured)
        self.sample = True  # v100-1226: does the round's transient join the price of this card (PeerColdExecutor.end_round)
        if cuda:  # formhp-peervram-1102: the round's allocator peak is measured from here
            from flliper.srt import formhp_peer_vram as _pv

            _pv.prefill_begin()
            self._pool_cm = _enter_room_pool()   # formhp-vramboss-s4-1109 S4d: the round allocates in the lent tails (with overflow) while a peer room stands

    def add_wait(self, ms: float) -> None:
        if self.active:
            self.wait_ms += float(ms)

    def end(self) -> Dict[str, float]:
        if not self.active:
            return {}
        _exit_room_pool(getattr(self, "_pool_cm", None))   # formhp-vramboss-s4-1109 S4d: the round's allocations are done (the pool is left before the measurement's sync)
        self._pool_cm = None
        ms = self.spans.resolve()
        if self.spans.cuda:
            if _pfclock_stream_sync():
                # formhp-peerdeadlock-1103 (review S4): the round's own stream only -- a device-wide synchronize on lane P also waits for lane D's
                # PREARMED resident round (it ends when the host's next decode request comes): the 230be deadlock pattern, without the driver's
                # writer lock. The round's kernels all ran on this stream (the copies are joined by their events in stage_finish).
                from flliper.srt import formhp_blocking_sync as _bsync

                _bsync.wait_stream(torch.cuda.current_stream(), site="peer_pfclock_end")
            else:
                torch.cuda.synchronize()
        wall = (time.perf_counter() - self.t0) * 1000.0
        self.active = False
        self.n += 1
        if self.spans.cuda:  # formhp-peervram-1102: the round's transient per row, published on the board
            from flliper.srt import formhp_peer_vram as _pv

            _pv.prefill_end(int(self.tokens), stage_mib=float(getattr(self, "stage_mib", 0.0)),
                            stage_meas_mib=float(getattr(self, "stage_meas_mib", -1.0)), sample=bool(getattr(self, "sample", True)))
        lookups = int(self.lookups.item()) if torch.is_tensor(self.lookups) else int(self.lookups)
        _ho = getattr(self, "host_only", 0)
        host_only = int(_ho.item()) if torch.is_tensor(_ho) else int(_ho)
        share = (100.0 * self.experts / self.round_total) if self.round_total > 0 else 0.0
        line = (f"FORMHP-PREFILLCLOCK rank={self.rank} card=peer{self.card} tokens={self.tokens} wall_ms={wall:.1f} "
                f"wait_ms={self.wait_ms:.1f} resident_ms={ms.get('resident', 0.0):.1f} cold_h2d_ms={ms.get('h2d', 0.0):.1f} "
                f"cold_convert_ms={ms.get('convert', 0.0):.1f} cold_compute_ms={ms.get('compute', 0.0):.1f} "
                f"cold_experts={self.experts} cold_lookups={lookups} cold_share_pct={share:.1f} "
                f"cold_mib={self.nbytes / 2**20:.0f} h2d_gbps="
                f"{(self.nbytes / 1e9) / (ms['h2d'] / 1000.0) if ms.get('h2d', 0.0) > 0 else 0.0:.1f} "
                f"{(getattr(self, 'extra', '') + ' ') if getattr(self, 'extra', '') else ''}"
                f"{f'host_only_lanes={host_only} (rows only the host knows: computed there, (305)) ' if host_only else ''}n={self.n} "
                f"(peer prefill round: its cold share streamed over its own link; CUDA-event ms on this card; wait = request "
                f"flags + owner stamp)")
        self.last_line = line
        self.emit(line)
        # formhp-pfbw-1026: FORMHP-PREFILLBW -- this card's link rate and where its round went (copy / convert / wait)
        try:
            from flliper.srt.layers.moe.formhp_cold_stream import bandwidth_line

            self.last_bw_line = bandwidth_line(
                rank=self.rank, card=f"peer{self.card}", tokens=self.tokens, wall_ms=wall, copy_bytes=self.nbytes,
                copy_ms=ms.get("h2d", 0.0), convert_ms=ms.get("convert", 0.0), compute_ms=ms.get("compute", 0.0),
                wait_copy_ms=ms.get("wait_copy", 0.0), resident_ms=ms.get("resident", 0.0), idle_ms=self.wait_ms)
            self.emit_bw(self.last_bw_line)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round
            logger.exception("FORMHP-PREFILLBW: the peer line could not be built")
        return {"h2d": ms.get("h2d", 0.0), "convert": ms.get("convert", 0.0), "compute": ms.get("compute", 0.0),
                "resident": ms.get("resident", 0.0), "lookups": lookups, "wait_copy": ms.get("wait_copy", 0.0)}
