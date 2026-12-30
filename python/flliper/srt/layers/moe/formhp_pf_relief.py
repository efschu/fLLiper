# SPDX-License-Identifier: Apache-2.0
"""formhp-pfrelief-1121 FORMHP-PFRELIEF: a slow-link partner card computes only PART of its experts in a large prefill window; the
rest is computed on the host card (the 5090) from the Marlin form records in pinned host memory.

So a number of experts can be computed on the V100s in the normal prefill as well, and the rest is spread over the
5090 and the 3080s, streamed from the buffer in system RAM.


Measured (P2B112 line, boot 5aac64775e, one prefill pass of 10 688 tokens = 2 441 ms, FORMHP-PFSEAT): the V100 at the
Gen3 x4 link (3.3 GB/s, the COMPACT seat) is the critical seat of every chunk window -- ``marg_ms:1305.5*``: the pass would be 1.3 s
shorter without it. Its 233 614 hit rows (45.5 % of the dense rows: a prefill uses the experts almost evenly, the "coldest experts"
of the compact design are not cold in a prefill) cross that link twice: ~810 rows x 5 KiB per chunk window, 2.5 - 3.8 ms of the
~4.5 ms it arrives after every other card. The V100 at x16 is not the critical seat; the 3080s idle 88 % of the pass.

What changes in a relieved window (``n_chunks >= min_chunks``, default 2 = more than one 2048-row sub-chunk):

  * the relieved seat keeps the first ``keep`` experts of each layer in its slot order (default 0); the others -- as far as their
    records lie in the relief ring and fit one wave -- are RELIEVED for this window;
  * on the wire: in the payload of THAT seat the relieved lookups carry weight 0 and the id of an expert the seat does not own
    (a host-tier expert of the layer). Nothing changes on the partner: its classify skips a lookup that is not its tier's, and
    the compact put (FORMHP-PFCOMPACT) selects the hit rows from the very ids it sends -- a row whose only hits were relieved
    experts does not cross the link at all;
  * on the host card: the relieved experts' Marlin records go H2D on a copy stream into ONE block (``wave`` slots, booked as the
    plan post ``prefill relief block``) while the card computes its own tier, and their lookups are computed by the tier's
    Marlin call (the cold stream's form path: ``formhp_swap_cascade.land_records`` + ``marlin_masked_moe``) into the window's
    cold partial. The next layer's records are staged when this layer's call is queued: they cross the uplink while the card
    computes the dense part of layer + 1.

The routes stay an exact partition: every lookup the seat's payload masks is one the host computes, and no other (both come from
the one snapshot staged for the (round, layer)). A decode window and a one-chunk prefill window are untouched.

qwen-uebertrag-1223 (q9): a window of the WAVEFRONT is relieved too. Which experts are relieved follows from the tier map and the
ring alone, never from the routes, so range A opens the relieved window before its first early put (:meth:`PfRelief.open_window`),
masks its own rows (:meth:`PfRelief.payloads`) and arms the table row; the window's owner fills in the other ranges' rows
(:meth:`PfRelief.fill`). Until 23.12. such a window was never relieved: the device run of 23.12. streamed 3 333 cold experts a
pass on the 5090 (285 in December) and the card behind the x2 link was last in all five wide passes, 0.79 - 0.92 s each. Every prefill
window that is NOT relieved is counted by its reason (``not_open=`` on the line, ``relief=`` on FORMHP-PFOVERLAP), and a wide pass
without one relieved window says so by name.

The records come from a ring of their OWN (a second ``FormStore`` on the Marlin form file): the shared host ring is sized for the
lend band and the exchange, a cyclic reader just above its capacity misses at every record (formhp-coldring-1121). A record that
is not in the relief ring is never read on the scheduler thread: its expert simply stays with the seat for that window and the
background readers fetch it (``FormStore.prefetch``; the wanted set is the ring's keep set, so a prefetch only takes stale slots).

Taken over, not rebuilt: the form records and their pinned ring (formhp-formstore-1117), the record -> Marlin block landing and the
Marlin tier call of the cold stream's form path (formhp-buffer-swap-1119 S6a), the compact put (formhp-pfcompact-1106), the fold
into the cold partial (formhp-pincopy-1107, ``_stream_lent``). The S5e prefill copies (formhp-v100-1106, ``PeerCard.prefill=0``)
serve the same purpose with ggml copies made at boot for the boot placement; they do not follow the placer's moves and know no
``keep`` -- this path reads the live tier map at every round.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.layers.moe import formhp_relief_price as _RP
from flliper.srt.layers.moe import formhp_pass_end as _pass_end
from flliper.srt.layers.moe import formhp_pf_own as _own

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFRELIEF"
#: auto (default: every compact seat in force, each keeping ``FLLIPER_FORMHP_PF_RELIEF_KEEP`` experts per layer) | off |
#: ``seat=keep[,seat=keep]`` (only those seats; a seat without ``=keep`` takes the default keep)
ENV = "FLLIPER_FORMHP_PF_RELIEF"
#: experts per layer a relieved seat still computes itself in a relieved window (its first ones in slot order)
ENV_KEEP = "FLLIPER_FORMHP_PF_RELIEF_KEEP"
KEEP_DEFAULT = 0
#: a prefill window is relieved from this many sub-chunks on (2 = more than one 2048-row chunk). Below it the seat's rows are
#: cheaper than the experts' bytes: one expert is 2.64 MiB over the uplink (~0.1 ms at 25 GB/s) whatever the window's size, its
#: rows cost ~0.2 kB per token over the seat's link -- at 3.3 GB/s the two are equal near 1 800 tokens.
ENV_MIN_CHUNKS = "FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS"
MIN_CHUNKS_DEFAULT = 2
#: slots of the relief block on the host card = the most experts ONE layer can be relieved of (the rest stays with the seat)
ENV_WAVE = "FLLIPER_FORMHP_PF_RELIEF_WAVE"
WAVE_DEFAULT = 192
#: MiB of the relief ring (pinned host RAM); 0 / unset = 1.25 x the experts wanted at boot + 128, at least RING_MIN_RECORDS
ENV_RING_MIB = "FLLIPER_FORMHP_PF_RELIEF_RING_MIB"
RING_MIN_RECORDS = 1024
#: the MEASUREMENT control file (read at a round's first window when its mtime changed): ``off`` / ``on``, ``keep=<n>`` (every relieved
#: seat), ``min_chunks=<n>`` -- separated by blanks, commas or newlines. One boot then measures several settings (a boot is ~10 min of
#: the shared rig); the boot's values come back with ``on`` and an empty rest. Default path: <FLLIPER_FORMHP_SHM_DIR>/pf-relief.ctl.
ENV_CTL = "FLLIPER_FORMHP_PF_RELIEF_CTL"
#: step 2 (measured 21.11. on P2B113, one boot, the same 42 585-token request with the relief on / off): streaming the x4 seat's experts to the
#: HOST card gained nothing (4416-4486 against 4094-4468 tok/s at 14 208-token chunks) -- the seat's lateness fell from ~1350 to ~340 ms a pass, but the host
#: thread paid +385 ms a pass for the landing (5.5 ms a window: one H2D per field and expert) and the host card / the x16 seat bound the pass right behind it.
#: Both 3080s compute 0.17-0.19 s of a 3.1 s pass and wait 2.8 s (FORMHP-PFPY role=peer). So: 1 (default) = the relieved experts are computed by the Marlin
#: PARTNER cards (each loads its share over its own link from the shared relief ring, the host only writes the table); 0 = by the host card (step 1).
ENV_PEERS = "FLLIPER_FORMHP_PF_RELIEF_PEERS"
#: slots of a partner card's relief block = the most experts of ONE layer it takes (inside its booked ``runtime: cold ring`` post, 506 MiB)
ENV_PEER_SLOTS = "FLLIPER_FORMHP_PF_RELIEF_PEER_SLOTS"
PEER_SLOTS_DEFAULT = 96
LOG_EVERY_S = 30.0
#: the partner card's plan post whose room the relief block takes (formhp_plan's Qwen peer post)
COLD_RING_ITEM = "runtime: cold ring"
#: a layer with records still missing in the ring is looked at again at most this often
RETRY_S = 1.0
#: step 3b: how long a partner card waits AT ITS BOOT for the host's shared files before it gives up (it then takes no share for this boot). The rings are
#: registered there and never while the card serves: P2B115 / P2B116 registered the 7 GiB relief ring in the card's first round
#: boundary for 13 - 17.6 s (P2B114: ~1.5 s for 11 GiB), the host waited for the card's partials and a V100 ran into its 10 s arrival deadline
ENV_ATTACH_WAIT_S = "FLLIPER_FORMHP_PF_RELIEF_ATTACH_WAIT_S"
ATTACH_WAIT_S_DEFAULT = 45.0
#: step 2: how long the host waits at a pass's last window for the owner cards' ACK words (they are a chunk or two behind the host thread: the device
#: collect queues a seat's partial on the card, the thread runs on) before the missing share is a named error
ACK_WAIT_S = 10.0
#: the shared table (int64 words): header, then one row per layer
TAB_MAGIC = 0x5046524C54414231      # "PFRLTAB1"
TAB_VERSION = 2
TAB_HDR = 32                        # [0] magic [1] version [2] layers [3] wave [4] ring stride [5] record bytes [6] ring bytes [7] peer slots [8 + card] READY
TAB_READY0 = 8
TAB_MAX_CARDS = 16
TAB_MAIN_BYTES = 24                 # header word: bytes of the host's shared MAIN Marlin ring (0 = the cards load from the relief ring only)
TAB_NOBODY = 25                     # header word (qwen-1226): seq + 1 of the first window of the latest prompt pass that hands nothing over in any layer
#: step 3: a table entry's slot word carries the ring in its high bits -- RING_RELIEF = the relief ring (the relieved seats' experts), RING_MAIN = the host's
#: shared Marlin form ring (the CPU-tier experts: they are there already, no second copy in host RAM)
RING_RELIEF, RING_MAIN = 0, 1
RING_SHIFT = 40
#: step 3 (measured P2B114, FORMHP-PREFILLBW): the host card's OWN MoE work was still running when every partner's partial was in in 27-44 of 48
#: windows of a pass (37-42 with the x4 seat relieved) -- its cold stream of ~3000 CPU-tier experts a pass (copy 410 ms, issue 530 ms of the host thread).
#: 1 (default) = the CPU-tier experts of a stream-all prefill window are computed by the Marlin partner cards too; 0 = by the host's cold stream as before
ENV_CPU = "FLLIPER_FORMHP_PF_RELIEF_CPU"
#: a row: [0] stamp = window seq + 1 (0 = being written / never): the row's CONTENT is this window's -- a card may load it ahead; [1] n; [2] round;
#: [3] ARMED = seq + 1 once the host built the masked payloads of that window (only then a card COMPUTES its share: a window the host staged ahead but then
#: ran unmasked -- an overlap split, a failed open -- must not be computed twice); [4 + card] ACK = seq + 1 written by a card that took its share (the host
#: checks every owner's at the window's close: a share nobody computed is a named error, never a short sum); then n x (expert, owner card, ring slot)
TAB_ARMED = 3
TAB_ACK0 = 4
TAB_ROW = 4 + TAB_MAX_CARDS


class PfReliefError(RuntimeError):
    """The relieved lookups of a window could not be computed AFTER its requests went out masked: the window has no partial for
    them. Raised by name -- never a silently short sum."""


def _env_int(name: str, default: int, env: Optional[Mapping[str, str]] = None) -> int:
    try:
        return int(str((os.environ if env is None else env).get(name, "") or "").strip() or default)
    except ValueError:
        return int(default)


def keep_default(env: Optional[Mapping[str, str]] = None) -> int:
    return max(0, _env_int(ENV_KEEP, KEEP_DEFAULT, env))


def min_chunks(env: Optional[Mapping[str, str]] = None) -> int:
    return max(1, _env_int(ENV_MIN_CHUNKS, MIN_CHUNKS_DEFAULT, env))


def wave_slots(env: Optional[Mapping[str, str]] = None) -> int:
    return max(1, _env_int(ENV_WAVE, WAVE_DEFAULT, env))


def parse_seats(text: Optional[str], auto_seats: Sequence[int], env: Optional[Mapping[str, str]] = None) -> Dict[int, int]:
    """``{seat: keep}`` of :data:`ENV`. ``auto_seats`` = the compact seats in force. A malformed entry raises ValueError (named by
    the caller: the feature stays off for the boot, never half a list)."""
    t = str(text if text is not None else "auto").strip().lower()
    kd = keep_default(env)
    if t in ("0", "off", "false", "no"):
        return {}
    if t in ("", "auto", "1", "on", "true", "yes"):
        return {int(s): kd for s in auto_seats}
    out: Dict[int, int] = {}
    for part in t.split(","):
        part = part.strip()
        if not part:
            continue
        s, sep, k = part.partition("=")
        seat = int(s)
        keep = int(k) if (sep and k.strip()) else kd
        if seat < 0 or keep < 0:
            raise ValueError(f"{ENV}: seat and keep must be >= 0, got {part!r}")
        out[seat] = keep
    return out


def peer_has_work(cards: Sequence[Any], env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the host can relieve ANY seat in this boot -- asked by a Marlin card before it builds its executor and waits for the host's shared
    files (:meth:`PfReliefPeer.attach_at_boot`). The seats the host relieves are :data:`ENV`'s, ``auto`` = the compact seats; those come from the card
    table every rank reads (``FLLIPER_FORMHP_PEER_CARDS``), so the answer is the host's own (it may drop a seat, never add one).

    Without a V100 seat the host said and made no file; both 3080s waited their
    45 s for it, 33 s of every Mistral boot with no other line in the log (29e490000e)."""
    from flliper.srt.layers.moe import formhp_prefill_compact as pcm

    e = os.environ if env is None else env
    try:
        return bool(parse_seats(e.get(ENV), pcm.compact_seats(cards, env), env))
    except ValueError:                                        # malformed: the host names it and attaches nothing
        return False


def on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV, "auto") or "auto").strip().lower() not in ("0", "off", "false", "no")


def peers_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_PEERS, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def cpu_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """Read at the boot (is the host's ring shared with the cards) and, qwen-uebertrag-1223 (q17), at every pass: ``0`` in the switch file gives the CPU stage back to the host card."""
    return str((os.environ if env is None else env).get(ENV_CPU, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: qwen-uebertrag-1223 (q17): 1 (default) = a prefill pass asks the ONE store for the records of its CPU-stage experts as well (:meth:`PfRelief.want_cold`), not only for the relieved seats'.
#: Without it the partner cards got the CPU-stage experts whose record a swap happened to leave in the ring: 28 % of them after three minutes, 60 % after ten (cbfa805182, 23.12.2026,
#: cpu_experts=15439 cpu_host=33126), the host card streamed 1628 a pass itself (172 of its ms, 324 of its host thread's) while the 3080s had no request for 1.7 of 2.2 s
ENV_WANT_COLD = "FLLIPER_FORMHP_PF_RELIEF_WANT_COLD"


def want_cold_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_WANT_COLD, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: (368) formhp-pfrelief-onestore-1129: 1 (default) = the
#: relieved experts' records are taken from the host's ONE shared Marlin form ring (the table's RING_MAIN entries, as the CPU-tier experts since step 3) --
#: no relief ring of its own is opened, pinned or kept; a record that is not in that ring leaves its expert with the seat for the window. 0 = a relief
#: ring of its own (the form of 21.11.: 4.5 GiB pinned on the main line's boot of 24.11.).
ENV_ONE_STORE = "FLLIPER_FORMHP_PF_RELIEF_ONE_STORE"


def one_store_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_ONE_STORE, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: qwen-uebertrag-1223 (q5): 1 (default) = the relief asks the ONE store for the records it needs and has not got (``FormStore.want``: background reads, never
#: into the slot of a record that is kept or that a PF2b episode will ask for again). 0 = a look only: 43 % of the relieved seat's experts had no record on
#: 7.-19.12.2026 (missing=1831096 against experts=2436009), stayed with the card behind the x2 link, and it came last in ALL 2330 prefill passes of those days
#: (FORMHP-PFSEAT). Measured 29.11. (Z1E15, a 72k prompt on the normal way): 23.6 / 20.2 / 18.6 s while the ring held 191 of 2018 records, 17.8 / 18.4 /
#: 17.6 s once a PF2b request had left 1786 of 2114 there
ENV_WANT = "FLLIPER_FORMHP_PF_RELIEF_WANT"
#: between two looks of a decoding server (:meth:`PfRelief.tick`): the exchange moves an expert onto or off the seat about once a second
WANT_EVERY_S = 1.0


def want_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_WANT, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: qwen-uebertrag-1223 (q9): 1 (default) = the windows of a wavefront pass (formhp_pf_overlap: two token ranges, range A's requests early) are relieved as well;
#: 0 = only those of a sequential pass, as before. Read at every pass (the switch file turns it in the running server; so does ``ENV`` = off).
ENV_OVERLAP = "FLLIPER_FORMHP_PF_RELIEF_OVERLAP"


def overlap_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_OVERLAP, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: qwen-uebertrag-1223 (q14): 1 (default) = a relieved seat whose experts the partner cards compute ALL, in every layer of a prefill pass, sits the pass out: one header instead of a
#: request per layer and sub-chunk, and nobody waits for its empty answers (``FormhpExchangeV2.sit_out``; 0.57 of 2.3 s a pass, boot 2639e5248a, 23.12.2026). 0 = it is asked as before.
#: Read at every pass (the switch file turns it in the running server). Basalt does the same with its sm70 card from a chunk width on (prefill.cpp, main's list of 23.12. point 1).
ENV_SIT_OUT = "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT"
#: records a pass start reads AT ONCE when they alone keep a seat from sitting out (swaps moved experts onto it a moment ago): 256 x 2.8 MB in parallel are ~0.1 s, the seat costs 0.57 s
SIT_OUT_READS = 256


#: qwen-1223 (q19): 1 (default) = where not ALL relieved seats can sit a pass out, those behind the slower links still do and the fastest computes its own experts. 0 = then none sits out, as before.
#: Device, 23.12.2026: one layer with more than 144 relieved experts (``no_slot``: what two shares side by side hold) kept BOTH V100s in the whole pass, the one behind the x2 link as well -- passes of
#: 12 400 to 12 600 rows with as many cold experts: 7 180 - 7 380 tok/s so, 9 290 - 9 450 with both sitting out (start 13); 18 of 65 wide passes of start 12b (median 6 844 against 9 060).
#: With the x16 card computing for itself and the x2 card out the same pass runs at about 9 300 (start 13). Read at every pass (the switch file turns it in the running server)
ENV_SIT_OUT_PART = "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_PART"


def sit_out_part_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_SIT_OUT_PART, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: qwen-1224: 1 (default) = all relieved seats sit a pass out only where that leaves the host card no cold expert a part of them would have spared it; 0 = whenever all can, as in start 14 .. 16. Read at every pass
ENV_SIT_OUT_COLD = "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD"


def sit_out_cold_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_SIT_OUT_COLD, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: ... and how many cold experts A LAYER, on the average over a pass, the host card may keep for that. 1 = none to speak of. Wide passes at the same depth, both V100s out
#: against V100a in, one start: -2.6 % (59 against 17 passes below 50 000 tokens) and -4.3 % (39 against 17, to 100 000) with 830 cold experts a pass on the 5090; another: +5.9 % and +3.0 % with
#: 1 000 to 1 125. It turns near 900 = 19 a layer; 8 stays well below. Read at every pass
ENV_SIT_OUT_COLD_N = "FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD_N"
SIT_OUT_COLD_N_DEFAULT = 8


def sit_out_cold_n(env: Optional[Mapping[str, str]] = None) -> int:
    return max(1, _env_int(ENV_SIT_OUT_COLD_N, SIT_OUT_COLD_N_DEFAULT, env))


#: qwen-1225 (FORMHP-RELIEF-PRICE, formhp_relief_price): the rows of a pass from which on ALL relieved seats sit it out where their experts find a slot; a narrower one is over sooner when the seats with the
#: faster links compute their own experts and the one behind the slowest link alone sits out. 0 = no limit, all sit out wherever they can, as before. Read at every pass (switch file)
ENV_ALL_ROWS = "FLLIPER_FORMHP_PF_RELIEF_ALL_ROWS"
ALL_ROWS_DEFAULT = 12000
#: ... and the rows from which on a pass is relieved at all; in a narrower one every seat computes what it holds. 0 = no such limit, FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS alone says it; that one stays the least
#: there can be. Read at every pass (switch file)
ENV_FROM_ROWS = "FLLIPER_FORMHP_PF_RELIEF_FROM_ROWS"
FROM_ROWS_DEFAULT = 0
#: 1 (default) = that is where the limits start, and they follow what the passes of this run take either way; 0 = they stay there. Read at every pass (switch file)
ENV_PRICE = "FLLIPER_FORMHP_PF_RELIEF_PRICE"
#: FORMHP-RELIEF-SHARE (formhp_relief_price.SlowShare): 1 (default) = the lower limit is held against what the card behind the slowest link is going to compute, the pass's rows times its part of the lookups as the
#: last passes routed them and the experts lie now; 0 = against the rows alone, as before. Read at every pass (switch file)
ENV_BY_SHARE = "FLLIPER_FORMHP_PF_RELIEF_BY_SHARE"


#: FORMHP-PFRELIEF-COLD: a pass nobody is relieved in (too narrow, or its width says so) hands its experts of host RAM to the partner cards all the same, from so many on that this spares the host card. 0 = never:
#: the host card loads them, as before. Read at every pass (switch file). What it takes: the partner cards run a pass of one sub-chunk from Python then, not from their recorded pieces, 28 ms a pass; and what an
#: expert took on the host card: 0.14 to 0.27 ms (the Qwen, passes of 65 to 4 096 rows, 39cf3cfaa7). A pass of several sub-chunks runs from Python on them anyway: there one is enough
ENV_COLD_FROM = "FLLIPER_FORMHP_PF_RELIEF_COLD_FROM"
COLD_FROM_DEFAULT = 128
#: 1 (default) = a pass that is not relieved copies the experts of host RAM ahead that the host card is going to load; 0 = those the last relieved pass had left it, as before (to compare). Read at every pass
ENV_AHEAD = "FLLIPER_FORMHP_PF_RELIEF_AHEAD"


def cold_from(env: Optional[Mapping[str, str]] = None) -> int:
    return _rows_of(ENV_COLD_FROM, COLD_FROM_DEFAULT, env)


def ahead_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_AHEAD, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def _rows_of(name: str, default: int, env: Optional[Mapping[str, str]]) -> int:
    raw = str((os.environ if env is None else env).get(name, "") or "").strip()
    try:
        return max(0, int(raw)) if raw else default
    except ValueError:
        return default


def all_rows(env: Optional[Mapping[str, str]] = None) -> int:
    return _rows_of(ENV_ALL_ROWS, ALL_ROWS_DEFAULT, env)


def from_rows(env: Optional[Mapping[str, str]] = None) -> int:
    return _rows_of(ENV_FROM_ROWS, FROM_ROWS_DEFAULT, env)


def price_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_PRICE, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def by_share_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_BY_SHARE, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def _depth(rows: int) -> int:
    """The tokens in front of the pass that just ended, as the staging of its keys and values saw them (formhp_pdconc.LAST_ROUND); 0 = not known."""
    last = getattr(sys.modules.get("flliper.srt.formhp_pdconc"), "LAST_ROUND", None) or {}
    return max(0, int(last.get("depth", 0) or 0) - rows) if int(last.get("tokens", -1)) == rows else 0


def sit_out_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_SIT_OUT, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: qwen-uebertrag-1223 (q18): 1 (default) = a partner card loads the next layer's share beside the one it computes when both fit its block; 0 = behind the last sub-chunk, as before.
#: Read at every sub-chunk (the partner's own process: the switch file reaches it as well)
ENV_TWO = "FLLIPER_FORMHP_PF_RELIEF_TWO"


#: qwen-1226: 1 (default) = the host tells the partner cards of a prompt pass that hands nothing over (:meth:`ReliefTable.say_nobody`), and they run it from their recordings; 0 = a pass of several sub-chunks goes by
#: hand on every card that could have a share in one, as before. Read at every pass's first window (the switch file reaches it as well)
ENV_TELL = "FLLIPER_FORMHP_PF_RELIEF_TELL"


def tell_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_TELL, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def two_shares_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_TWO, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


#: q18: the most experts of a layer ONE partner card takes where its block holds two shares. The form this is for (Qwen, both V100s sit out) has 118 - 132 relieved experts a layer in the plan, 59 - 66
#: a card; 144 slots are what a 3080 has room for without giving up an expert (:meth:`MarlinLander` puts the largest field that fits into the idle part of the card's exchange window)
TWO_SHARE_SLOTS = 72


#: FORMHP-PFRELIEF-HALVES: 1 (default) = a partner card's block of two shares is laid as two halves where more of it then fits into the idle part of the exchange window; 0 = every field
#: in one piece. Read when the block is made. WHY: with 96 experts a share (192 slots) no weight field fits the 119 idle MiB in one piece, only the scales do: 450 MiB of the card's own memory
#: against 267 with 144 slots, and a 3080 had 587 MiB free at a full cache -- 404 would be left. Half a field fits: 394 MiB, 460 left. A share never lies across the
#: middle, so the kernel reads one half as a block of its own
ENV_HALVES = "FLLIPER_FORMHP_PF_RELIEF_HALVES"


def halves_on(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV_HALVES, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def _two_share_form(env: Optional[Mapping[str, str]] = None) -> bool:
    try:
        from flliper.srt import formhp_plan as _fp

        return two_shares_on(env) and bool(_fp.peer_post_books_cold_ring())
    except Exception:  # noqa: BLE001 -- no plan module: one share, as before
        return False


#: FORMHP-PFRELIEF-SHARE: the most experts of a layer the host gives one partner card, turned while the server runs (read at every layer's plan); unset / 0 = all the start made room for.
#: WHY. A share of 72 a card is 144 a layer. The Qwen's table grew the slower V100 from 1 500 to 2 324 experts within an hour, and one layer with a 145th expert of the two V100s keeps the other one in the
#: WHOLE pass (``no_slot(part)``): 391 wide passes with the 3080s alone against those with that V100 in, -152 ms from 100 000 tokens on (95 %: -209 to -96). A start with
#: ``FLLIPER_FORMHP_PF_RELIEF_PEER_SLOTS=96`` makes the block for twice 96, what the card's plan books for a cold ring it does not build (:func:`post_slots`); how many of them are used is this switch, so
#: the sizes are compared inside one run -- a 3080 at its 230 W does not give every idle millisecond back.
ENV_SHARE = "FLLIPER_FORMHP_PF_RELIEF_SHARE"


def share_now(most: int, env: Optional[Mapping[str, str]] = None) -> int:
    v = _env_int(ENV_SHARE, 0, env)
    return min(int(most), v) if v > 0 else int(most)


def post_slots() -> int:
    """The experts a partner card's booked cold ring holds (``formhp_plan.peer_cold_ring_mib``: its wave times the copies of a wave). A block of two shares lies in that post: never more slots."""
    from flliper.srt import formhp_plan as _fp
    from flliper.srt.layers.moe import formhp_peer_cold as _pc

    return int(_pc.peer_wave() * _fp.peer_cold_ring_blobs())


def share_slots(env: Optional[Mapping[str, str]] = None) -> int:
    """qwen-uebertrag-1223 (q18): the most experts of a layer the host gives ONE partner card (``ReliefTable.peer_slots``): :data:`TWO_SHARE_SLOTS` where two shares lie side by side, unless
    :data:`ENV_PEER_SLOTS` names a number (then at most half of what the card's post books, :func:`post_slots`); else that number / its default, as before."""
    e = os.environ if env is None else env
    if not _two_share_form(env):
        return peer_slots(env)
    return min(peer_slots(env), max(TWO_SHARE_SLOTS, post_slots() // 2)) if str(e.get(ENV_PEER_SLOTS, "") or "").strip() else min(TWO_SHARE_SLOTS, PEER_SLOTS_DEFAULT)


def block_slots(cold_built: bool, env: Optional[Mapping[str, str]] = None) -> int:
    """q18: the slots of a partner card's block: two shares where its plan books the room (the cold ring post) and the card built no cold ring in it; else one share as before."""
    return 2 * share_slots(env) if _two_share_form(env) and not cold_built else peer_slots(env)


def peer_slots(env: Optional[Mapping[str, str]] = None) -> int:
    return max(1, _env_int(ENV_PEER_SLOTS, PEER_SLOTS_DEFAULT, env))


def relief_paths(mailbox_path: str) -> Dict[str, str]:
    """The shared files of one boot, named after the swap mailbox's file like the buffer swap's (``formhp_bufswap_peer.paths_for``):
    the relief ring (Marlin form records, pinned) and the table the partner cards read their share from."""
    base = str(mailbox_path)
    return {"ring": base + ".pfrelief-marlin", "tab": base + ".pfrelief-tab", "main": base + ".bufswap-marlin"}


class ReliefTable:
    """The shared table of the relieved windows: per layer a stamp (the window's seq + 1) and the relieved experts with their owner card
    and their slot in the shared relief ring. ONE writer (the host, before the window's first put); the partner cards read a row after
    their chunk-0 request arrived (the host's stores precede its put, as formhp_peer_cold's owners / stamp order) or -- one window early,
    for the copy ahead -- under the stamp's seqlock (stamp 0 while a row is written, read before and after)."""

    def __init__(self, words: Any, path: str = ""):
        self.w = words
        self.path = path
        if int(words[0]) != TAB_MAGIC or int(words[1]) != TAB_VERSION:
            raise PfReliefError(f"{MARK}: {path or 'table'}: not a relief table of this version (magic {int(words[0]):#x}, version {int(words[1])})")
        self.n_layers, self.wave = int(words[2]), int(words[3])
        self.stride, self.rec_bytes, self.ring_bytes, self.peer_slots = int(words[4]), int(words[5]), int(words[6]), int(words[7])
        self.row_words = TAB_ROW + 3 * self.wave
        self.main_bytes = int(words[TAB_MAIN_BYTES])

    @staticmethod
    def words_for(n_layers: int, wave: int) -> int:
        return TAB_HDR + int(n_layers) * (TAB_ROW + 3 * int(wave))

    @classmethod
    def create(cls, path: Optional[str], n_layers: int, wave: int, *, stride: int, rec_bytes: int, ring_bytes: int, peer_slots_: int,
               main_bytes: int = 0) -> "ReliefTable":
        n = cls.words_for(n_layers, wave)
        if path:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
            words = np.memmap(path, dtype=np.int64, mode="w+", shape=(n,))
        else:
            words = np.zeros(n, dtype=np.int64)
        words[:] = 0
        words[2:8] = (int(n_layers), int(wave), int(stride), int(rec_bytes), int(ring_bytes), int(peer_slots_))
        words[TAB_MAIN_BYTES] = int(main_bytes)
        words[1] = TAB_VERSION
        words[0] = TAB_MAGIC
        return cls(words, path or "")

    @classmethod
    def attach(cls, path: str) -> "ReliefTable":
        hdr = np.memmap(path, dtype=np.int64, mode="r", shape=(TAB_HDR,))
        if int(hdr[0]) != TAB_MAGIC:
            raise PfReliefError(f"{MARK}: {path}: the host has not finished the relief table yet")
        n = cls.words_for(int(hdr[2]), int(hdr[3]))
        return cls(np.memmap(path, dtype=np.int64, mode="r+", shape=(n,)), path)

    def set_ready(self, card: int, value: int = 1) -> None:
        if not 0 <= int(card) < TAB_MAX_CARDS:
            raise PfReliefError(f"{MARK}: card {card} outside the table's {TAB_MAX_CARDS} READY words")
        self.w[TAB_READY0 + int(card)] = int(value)

    def ready(self, card: int) -> bool:
        return 0 <= int(card) < TAB_MAX_CARDS and int(self.w[TAB_READY0 + int(card)]) == 1

    def say_nobody(self, seq: int) -> None:
        """The prompt pass whose first window is ``seq`` hands nothing over, in no layer. Written before its first request, like a row."""
        self.w[TAB_NOBODY] = int(seq) + 1

    def nobody(self, seq: int) -> bool:
        return int(self.w[TAB_NOBODY]) == int(seq) + 1

    def _row0(self, layer: int) -> int:
        if not 0 <= int(layer) < self.n_layers:
            raise PfReliefError(f"{MARK}: layer {layer} outside the table's {self.n_layers}")
        return TAB_HDR + int(layer) * self.row_words

    def write_row(self, layer: int, seq: int, round_no: int, entries: Sequence[Tuple[int, int, int]]) -> None:
        """``entries`` = (expert, owner card, ring slot). Stamp 0 first, the stamp of the window last."""
        if len(entries) > self.wave:
            raise PfReliefError(f"{MARK}: {len(entries)} entries for a table row of {self.wave}")
        r = self._row0(layer)
        self.w[r] = 0
        self.w[r + TAB_ARMED] = 0
        self.w[r + TAB_ACK0: r + TAB_ACK0 + TAB_MAX_CARDS] = 0
        if entries:
            self.w[r + TAB_ROW: r + TAB_ROW + 3 * len(entries)] = np.asarray(entries, dtype=np.int64).reshape(-1)
        self.w[r + 1] = len(entries)
        self.w[r + 2] = int(round_no)
        self.w[r] = int(seq) + 1

    def arm_row(self, layer: int, seq: int) -> None:
        """The host built the masked payloads of window ``seq``: the owner cards compute their shares."""
        r = self._row0(layer)
        if int(self.w[r]) != int(seq) + 1:
            raise PfReliefError(f"{MARK}: layer {layer}: the row does not carry window {seq}'s stamp, it cannot be armed")
        self.w[r + TAB_ARMED] = int(seq) + 1

    def ack_row(self, layer: int, seq: int, card: int) -> None:
        self.w[self._row0(layer) + TAB_ACK0 + int(card)] = int(seq) + 1

    def acked(self, layer: int, seq: int, card: int) -> bool:
        return int(self.w[self._row0(layer) + TAB_ACK0 + int(card)]) == int(seq) + 1

    def clear_row(self, layer: int) -> None:
        r = self._row0(layer)
        self.w[r] = 0
        self.w[r + TAB_ARMED] = 0

    def read_row(self, layer: int, seq: int, armed: bool = False) -> Optional[List[Tuple[int, int, int]]]:
        """The row's entries when it carries the stamp of window ``seq`` (before AND after the read) -- with ``armed`` only when the host armed
        it for that window --, else None."""
        r = self._row0(layer)
        want = int(seq) + 1
        if int(self.w[r]) != want or (armed and int(self.w[r + TAB_ARMED]) != want):
            return None
        n = int(self.w[r + 1])
        if not 0 <= n <= self.wave:
            return None
        body = np.array(self.w[r + TAB_ROW: r + TAB_ROW + 3 * n], dtype=np.int64).reshape(n, 3)
        if int(self.w[r]) != want or (armed and int(self.w[r + TAB_ARMED]) != want):
            return None
        return [(int(a), int(b), int(c)) for a, b, c in body.tolist()]


def layer_candidates(tier_row: np.ndarray, slot_row: np.ndarray, code: int, keep: int) -> List[int]:
    """The experts of tier ``code`` in one layer BEYOND its first ``keep`` in slot order (slot 0 first; a stable order both of
    one map version)."""
    mine = np.flatnonzero(np.asarray(tier_row) == int(code))
    if mine.size == 0:
        return []
    order = mine[np.argsort(np.asarray(slot_row)[mine], kind="stable")]
    return [int(e) for e in order[max(0, int(keep)):]]


def redirect_expert(tier_row: np.ndarray, relieved_codes: Sequence[int], host_code: int, cpu_code: int) -> int:
    """An expert of this layer no relieved seat owns -- the id a masked lookup carries on the wire (its weight is 0 as well). The
    host tier first (no partner computes a host-tier lookup), then another partner's, then the CPU tier; -1 = the layer has none."""
    row = np.asarray(tier_row)
    rel = {int(c) for c in relieved_codes}
    host = np.flatnonzero(row == int(host_code))
    if host.size:
        return int(host[0])
    other = [int(e) for e in range(row.size) if int(row[e]) not in rel and int(row[e]) != int(cpu_code)]
    if other:
        return other[0]
    cpu = np.flatnonzero(row == int(cpu_code))
    return int(cpu[0]) if cpu.size else -1


def wanted_keys(tier_map: Any, seats: Mapping[int, Tuple[int, int]], wave: int) -> List[Tuple[int, int]]:
    """Every (layer, expert) a relieved window may take: per layer the seats' experts beyond their keep, at most ``wave`` (host
    tables only, no device read after the map's first host copy)."""
    tiers, slots, _ = tier_map.host_tables()
    tn, sn = tiers.numpy(), slots.numpy()
    out: List[Tuple[int, int]] = []
    for L in range(int(tn.shape[0])):
        left = int(wave)
        for peer in sorted(seats):
            code, keep = seats[peer]
            for e in layer_candidates(tn[L], sn[L], code, keep)[:left]:
                out.append((L, e))
                left -= 1
            if left <= 0:
                break
    return out


def control_path(env: Optional[Mapping[str, str]] = None) -> str:
    e = os.environ if env is None else env
    p = str(e.get(ENV_CTL, "") or "").strip()
    if p:
        return p
    d = str(e.get("FLLIPER_FORMHP_SHM_DIR", "") or "").strip()
    return os.path.join(d, "pf-relief.ctl") if d else ""


_CTL_KEEP_SEAT = re.compile(r"^keep(\d+)=(\d+)$")


def parse_control(text: str) -> Dict[str, int]:
    """``{"on": 0/1, "keep": n, "keep<seat>": n, "min_chunks": n}`` (only the words present) of a control file's text; an unknown word raises ValueError.
    ``keep=<n>`` sets every relieved seat's keep, ``keep<seat>=<n>`` (seat number as in :data:`ENV`, e.g. ``keep2=40``) ONE seat's -- behind a ``keep=`` it wins."""
    out: Dict[str, int] = {}
    for tok in str(text).replace(",", " ").split():
        t = tok.strip().lower()
        m = _CTL_KEEP_SEAT.match(t)
        if t in ("off", "0"):
            out["on"] = 0
        elif t in ("on", "1", "auto"):
            out["on"] = 1
        elif m is not None:
            out[f"keep{int(m.group(1))}"] = int(m.group(2))
        elif t.startswith("keep=") or t.startswith("min_chunks="):
            k, _, v = t.partition("=")
            n = int(v)
            if n < 0 or (k == "min_chunks" and n < 1):
                raise ValueError(f"{ENV_CTL}: {tok!r} out of range")
            out[k] = n
        else:
            raise ValueError(f"{ENV_CTL}: unknown word {tok!r} (off | on | keep=<n> | keep<seat>=<n> | min_chunks=<n>)")
    return out


def block_book_mib() -> int:
    """MiB of the relief block on the host card (``formhp_vram_ledger.host_side_items_mib``: the plan post ``prefill relief
    block``): ``wave`` slots x the boot format's expert-layer bytes. 0 = the feature is switched off."""
    if not on() or peers_on():       # step 2: the partner cards hold the blocks (inside their booked cold ring post), the host card none
        return 0
    try:
        import math

        from flliper.srt import formhp_plan as _fp

        return int(math.ceil(wave_slots() * int(_fp.expert_layer_bytes()) / (1 << 20)))
    except Exception:  # noqa: BLE001 -- no booking rather than no plan
        return 0


def _persistent() -> Any:
    """The context a PERSISTENT device allocation of this module is made in (the relief block, a layer plan's lookup tensors): a prefill
    pass routes its stream's allocations into the pass pool, whose blocks the pass's activations cut up and its end gives back -- a buffer
    that outlives the pass comes from the general pool (``formhp_pfpool._outside_route``, the copy-ahead slots' rule §93). No pass: a no-op."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        return _pp._outside_route()
    except Exception:  # noqa: BLE001 -- the allocation in place
        return contextlib.nullcontext(False)


#: qwen-uebertrag-1223 (q18): what a guard page around the block's part of the exchange window holds
GUARD_BYTE = 0xA5


class MarlinLander:
    """The relief block of the host card and the landing of form records in it: the cold stream's form path
    (``GpuStreamColdWave._form_grouped``) with one block kept for the process."""

    def __init__(self, device: Any, slots: int, spare: Any = None):
        self.device, self.slots = device, int(slots)
        self.block: Any = None
        self.plan: Any = None
        #: qwen-uebertrag-1223 (q18): memory of this card that lies idle (uint8, ``FormhpExchangeV2.idle_own_window``): the fields of the block that fit are laid into it
        self.spare = spare
        self.in_spare: Tuple[str, ...] = ()
        #: ... with a page of :data:`GUARD_BYTE` at either end: whoever writes past his part of the window is seen (:meth:`guard`), he does not change an expert silently
        self._bands: Tuple[torch.Tensor, ...] = ()
        self._seen: Any = None                              # (the count of changed guard bytes on its way to the host, its event)
        #: FORMHP-PFRELIEF-HALVES: the most experts of one share, told by the owner before the first share lands; 0 = unknown, the block stays whole
        self.share = 0
        #: ... the slots of a half where the block is laid as two (0 = whole), its blocks and their landing plans. ``block`` / ``plan`` are then the first half's
        self.half = 0
        self.blocks: Tuple[Any, ...] = ()
        self.plans: Tuple[Any, ...] = ()

    def block_at(self, first: int) -> Tuple[Any, int]:
        """``(block, first slot in it)`` of the share that lies at slot ``first``."""
        if not self.half:
            return self.block, int(first)
        k, at = divmod(int(first), self.half)
        return self.blocks[k], at

    def own_bytes(self) -> int:
        """What the block takes of the card's own memory: its fields that do not lie in the idle part of the exchange window."""
        blks = self.blocks if self.half else (() if self.block is None else (self.block,))
        return sum(int(v.numel()) * int(v.element_size()) for k, b in enumerate(blks) for f, v in (vars(b).items() if hasattr(b, "__dict__") else ())
                   if torch.is_tensor(v) and (f"{f}.{k}" if self.half else f) not in self.in_spare)

    def laid_bytes(self) -> int:
        """... and what of it lies there."""
        blks = self.blocks if self.half else (() if self.block is None else (self.block,))
        return sum(int(v.numel()) * int(v.element_size()) for k, b in enumerate(blks) for f, v in (vars(b).items() if hasattr(b, "__dict__") else ())
                   if torch.is_tensor(v) and (f"{f}.{k}" if self.half else f) in self.in_spare)

    def drop(self) -> None:
        """The block goes; the next share makes a new one."""
        self.block, self.plan, self.blocks, self.plans, self.half = None, None, (), (), 0

    def guard(self) -> int:
        """The guard bytes that changed, as of the call before (the card is never waited for). 0 = nobody wrote into the block's part of the window from outside."""
        got = 0
        if self._seen is not None and (self._seen[1] is None or self._seen[1].query()):
            got, self._seen = int(self._seen[0]), None
        if self._bands and self._seen is None:
            n = sum((b != GUARD_BYTE).sum() for b in self._bands)
            if n.is_cuda:
                from flliper.srt.formhp_capture_gate import gated_pin

                host = gated_pin(torch.zeros, (), dtype=torch.int64, what="pf_relief.guard")
                host.copy_(n, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                self._seen = (host, ev)
            else:
                self._seen = (n, None)
        return got

    def _spare_pick(self, sizes: Mapping[str, Tuple[Tuple[int, ...], Any, int]]) -> Tuple[int, Tuple[str, ...]]:
        """The choice of fields that fills ``spare`` best -> (the bytes it takes there, the fields); (0, ()) = none fits. ``sizes``: field -> (shape, dtype, bytes)."""
        page = 4096
        if self.spare is None or int(self.spare.numel()) <= 2 * page:
            return 0, ()
        inner = self.spare[page:-page]
        room = int(inner.numel()) - (-int(inner.data_ptr())) % page
        best: Tuple[int, Tuple[str, ...]] = (0, ())
        names = sorted(sizes, key=lambda f: -sizes[f][2])[:8]
        for bits in range(1, 1 << len(names)):
            pick = tuple(f for i, f in enumerate(names) if bits >> i & 1)
            need = sum(-(-sizes[f][2] // page) * page for f in pick)
            if need <= room and need > best[0]:
                best = (need, pick)
        return best

    def _spare_views(self, sizes: Mapping[str, Tuple[Tuple[int, ...], Any, int]]) -> Dict[str, torch.Tensor]:
        """The choice of fields that fills ``spare`` best -> their tensors in it. ``sizes``: field -> (shape, dtype, bytes)."""
        self.in_spare, self._bands, self._seen = (), (), None
        page = 4096
        best = self._spare_pick(sizes)
        if not best[1]:
            return {}
        inner = self.spare[page:-page]
        out, off = {}, (-int(inner.data_ptr())) % page
        for f in best[1]:
            shape, dt, nb = sizes[f]
            out[f] = inner[off: off + nb].view(dt).view(shape)
            off += -(-nb // page) * page
        self.in_spare = best[1]
        self._bands = (self.spare[:page], self.spare[-page:])
        for b in self._bands:
            b.fill_(GUARD_BYTE)
        return out

    def ensure(self, codec: Any) -> Any:
        if self.block is None:
            from flliper.srt.layers.moe import formhp_swap_cascade as SC
            from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock
            from flliper.srt import formhp_expert_format as _ef

            def sizes(n: int) -> Dict[str, Tuple[Tuple[int, ...], Any, int]]:
                out = {}
                for f in codec.fields:
                    sh, dt = (n,) + tuple(int(x) for x in codec.shapes[f][0]), codec.shapes[f][1]
                    out[f] = (sh, dt, int(torch.Size(sh).numel()) * int(torch.empty((), dtype=dt).element_size()))
                return out

            want, self.half = sizes(self.slots), 0
            if halves_on() and self.slots % 2 == 0 and 0 < 2 * int(self.share) <= self.slots:
                part = sizes(self.slots // 2)
                two = {f"{f}.{k}": v for k in (0, 1) for f, v in part.items()}
                if self._spare_pick(two)[0] > self._spare_pick(want)[0]:
                    want, self.half = two, self.slots // 2
            laid = self._spare_views(want)
            blks, plans = [], []
            for k in range(2 if self.half else 1):
                n, tail = (self.half, f".{k}") if self.half else (self.slots, "")
                side = {} if "gs13" not in codec.fields else {"gs13_f32": torch.zeros(n, dtype=torch.float32, device=self.device),
                                                             "gs2_f32": torch.zeros(n, dtype=torch.float32, device=self.device)}
                # nemochonk-1220 (v15, device 20.12.2026 TP1: "ExpertFormatError: Marlin block with scales float8_e8m0fnu and global scale absent: no expert format ... has this arena"): a block filled from the boot's form records carries the boot's format by name, as every other builder -- the Marlin call asks format_of_arena first, and a non-built-in format (grouped MXFP4: e8m0, no global scale) is never guessed from its fields
                blk = MarlinExpertBlock(**{f: laid[f + tail] if f + tail in laid else torch.empty(want[f + tail][0], dtype=want[f + tail][1], device=self.device) for f in codec.fields}, **side,
                                        fmt=_ef.current().name)
                pd = SC.record_land_plan(blk, codec)
                if pd is None:
                    self.half = 0
                    raise PfReliefError(f"{MARK}: the form record layout does not fit a Marlin block on the host card")
                blks.append(blk)
                plans.append(pd[0])
            self.block, self.plan = blks[0], plans[0]
            if self.half:
                self.blocks, self.plans = tuple(blks), tuple(plans)
        return self.block

    def check(self, recs: Sequence[torch.Tensor], codec: Any) -> bool:
        """Every record carries its exact fp32 global-scale pair (rule 04.11.: no precision change)."""
        if "gs13" not in codec.fields:
            return True
        eo = int(codec.exact_off)
        return all(bool(torch.isfinite(r[eo:eo + 8].view(torch.float32)).all()) for r in recs)

    def land(self, recs: Sequence[torch.Tensor], codec: Any, first: int = 0) -> int:
        """``recs`` into the block's slots from ``first`` on -> bytes."""
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        blk, at = self.block_at(first)
        if self.half and at + len(recs) > self.half:
            raise PfReliefError(f"{MARK}: {len(recs)} experts from slot {int(first)} on lie across the middle of a block of two halves of {self.half}")
        plan = self.plans[int(first) // self.half] if self.half else self.plan
        return int(SC.land_records(blk, plan, recs, list(range(at, at + len(recs))), codec))


def _default_tier_fn(block: Any, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from flliper.srt.layers.moe.formhp_cold_stream import _default_tier_fn as fn

    return fn(block, h, slots, w)


class _LayerPlan:
    __slots__ = ("version", "t", "cap", "experts", "by_peer", "missing", "over", "redirect", "lut", "masks", "redirect_t", "zero_w", "owners", "ready",
                 "cpu", "cpu_experts", "cpu_host_rows", "cpu_taken_rows", "cpu_mask", "cpu_missing", "lack", "over_by", "own_experts", "own_mask", "base")

    def __init__(self) -> None:
        self.version = -1
        self.t = 0.0
        self.cap = -1                          # the experts the cards had room for when the plan was made (:func:`share_now`)
        self.experts: Tuple[int, ...] = ()
        self.by_peer: Dict[int, Tuple[int, ...]] = {}
        self.missing = 0
        self.over = 0
        self.lack: Dict[int, Tuple[int, ...]] = {}     # q14: per seat the experts ``missing`` counts (no record in the ring) and how many ``over`` counts (no slot left)
        self.over_by: Dict[int, int] = {}
        self.redirect = -1
        self.lut: Any = None
        self.masks: Dict[int, torch.Tensor] = {}
        self.redirect_t: Any = None
        self.zero_w: Any = None
        self.owners: Tuple[int, ...] = ()      # step 2: the owner CARD of each relieved expert (() = the host card computes them)
        self.ready: Tuple[int, ...] = ()       # the partner cards that were READY when the plan was made
        self.cpu = False                       # step 3: the plan covers the layer's CPU-tier experts as well
        self.cpu_experts: Tuple[int, ...] = () # ... those the partner cards compute (owners continue behind the seats' experts)
        self.cpu_host_rows: Optional[List[int]] = None   # ... and the CPU rows the HOST's cold stream still streams (None = no CPU part: all of them)
        self.cpu_taken_rows: Tuple[int, ...] = ()
        self.cpu_mask: Any = None              # bool [CPU rows] on the card: a lookup of a taken row leaves the host's cold inputs
        self.cpu_missing = 0
        self.own_experts: Tuple[int, ...] = () # FORMHP-PF-OWN: experts of the HOST card's own the partner cards compute in this pass (owners continue behind the CPU tier's) ...
        self.own_mask: Any = None              # ... bool [host slots] on the card: their lookups leave the host's own inputs
        self.base: Optional["_LayerPlan"] = None   # ... and the plan without them

    def plus_own(self, own: Sequence[Tuple[int, int]], mask: Any) -> "_LayerPlan":
        """This plan with ``own`` = ((expert, owner card), ..) of the host's experts behind it."""
        q = _LayerPlan()
        for f in _LayerPlan.__slots__:
            setattr(q, f, getattr(self, f))
        q.own_experts, q.own_mask, q.base = tuple(int(e) for e, _c in own), mask, self
        q.owners = self.owners + tuple(int(c) for _e, c in own)
        return q


class _Staged:
    __slots__ = ("key", "plan", "event", "nbytes", "t_ev", "remote", "keys", "cpu")

    def __init__(self, key: Tuple[int, int], plan: _LayerPlan, event: Any, nbytes: int, t_ev: Any, remote: bool = False, keys: Sequence[Tuple[int, int]] = ()):
        self.key, self.plan, self.event, self.nbytes, self.t_ev = key, plan, event, nbytes, t_ev
        self.remote = bool(remote)             # the partner cards compute this layer's relieved experts (the table row is written)
        self.keys = tuple(keys)                # ... and these ring records stay leased until the window closed
        self.cpu = False                       # step 3: staged with the layer's CPU part


def _without(mask: torch.Tensor, slots: torch.Tensor, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """A tier's inputs without the lookups of the places ``mask`` names: place -1, weight 0."""
    n = int(mask.numel())
    flat = slots.reshape(-1)
    hit = (mask.index_select(0, flat.clamp(0, n - 1).long()) & (flat >= 0) & (flat < n)).view(slots.shape)
    return (torch.where(hit, torch.full_like(slots, -1), slots).contiguous(),
            torch.where(hit, torch.zeros((), dtype=w.dtype, device=w.device), w).contiguous())


class ReliefWindow:
    """One relieved window: ``wire[peer] = (ids, weights)`` of that seat's request payload ([T, k], the window's dtypes), and the
    host's own inputs (``slots`` into the relief block, ``wf``). The caller keeps it until the window's last collect returned: the put
    streams read ``wire`` (a seat's partial of a chunk proves its put kernel ran), then its tensors go back to the pass's pool."""

    __slots__ = ("key", "staged", "wire", "slots", "wf", "peers", "cpu_host_rows", "cpu_mask", "armed", "own_mask")

    def __init__(self, key: Tuple[int, int], staged: _Staged):
        self.key, self.staged = key, staged
        self.wire: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.slots: Any = None
        self.wf: Any = None
        self.peers: Tuple[int, ...] = ()
        #: step 3: None = the host's cold stream computes every CPU-tier lookup (as before); a list = the CPU rows it still streams -- the partner cards compute
        #: the others, whose lookups :meth:`host_cold_inputs` takes out of the cold inputs
        self.cpu_host_rows: Optional[List[int]] = None
        self.cpu_mask: Any = None
        self.own_mask: Any = None              # the host's slots whose lookups the partner cards compute in this window
        self.armed = False                     # the owner cards may compute their shares: a request with masked rows is about to go out

    def host_own_inputs(self, host_slots: torch.Tensor, host_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """FORMHP-PF-OWN: the host's own inputs without the lookups of its experts the partner cards compute (slot -1, weight 0)."""
        if self.own_mask is None:
            return host_slots, host_w
        return _without(self.own_mask, host_slots, host_w)

    def host_cold_inputs(self, cpu_slots: torch.Tensor, cpu_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The host's cold inputs without the lookups of the CPU rows the partner cards compute (slot -1, weight 0): whatever path serves the host's
        cold share (the stream, its named CPU fall-back) then computes exactly the host's rows."""
        if self.cpu_mask is None:
            return cpu_slots, cpu_w
        return _without(self.cpu_mask, cpu_slots, cpu_w)


class PfRelief:
    """The host's prefill relief of its slow-link seats (see the module text). ``seats = {peer rank: (tier code, keep)}``.

    ``store``: the relief ring (``get_many`` / ``ring_has`` / ``prefetch`` / ``set_keep`` / ``release_after`` / ``release_now``);
    ``codec_fn(layer)`` its record codec; ``lander`` lands records in the block (:class:`MarlinLander`); ``tier_fn`` computes a
    block's lookups (the cold stream's Marlin call)."""

    #: FORMHP-PFRELIEF-COLD: the round whose windows hand over the experts of host RAM alone, the round whose first layer's row the partner cards were given, and (round, experts of host RAM they took in it)
    _alone, _told = -1, -1
    _given: Tuple[int, int] = (-1, 0)
    #: FORMHP-RELIEF-SHARE: what the last passes routed (none here: every object has its own), and the slowest card's part of it as it was reckoned in front of the pass running (None = not known, or not asked)
    shares: Any = _RP.SlowShare(0)
    _share: Optional[float] = None

    def __init__(self, tier_map: Any, seats: Mapping[int, Tuple[int, int]], store: Any, codec_fn: Callable[[int], Any], device: Any, *,
                 wave: Optional[int] = None, min_chunks_: Optional[int] = None, sub_chunk_rows: int = 2048, tier_fn: Any = None,
                 lander: Any = None, host_tier: int = 0, cpu_tier: Optional[int] = None, small: Optional[Callable[[torch.Tensor, Any], torch.Tensor]] = None,
                 table: Optional[ReliefTable] = None, owner_cards: Optional[Sequence[int]] = None, layers_per_round: Optional[int] = None,
                 cpu_store: Any = None, seat_of: Optional[Mapping[int, int]] = None, store_ring: int = RING_RELIEF, own_store: bool = True,
                 link_of: Optional[Mapping[int, float]] = None, heat_fn: Optional[Callable[[], Any]] = None, owner_ranks: Optional[Mapping[int, int]] = None):
        self.tm = tier_map
        #: FORMHP-PF-OWN, formhp_pf_own: how often the prompts of the last passes asked each expert ([layers, experts]; None = nobody counts, then the host lends none of its own),
        #: how many a layer the passes' times say, the pass running (round, that number, its key), the last set of every layer and its mask
        self.heat_fn = heat_fn
        #: ... and the peer rank of every owner card: a pass one of them takes no part in lends nothing
        self.owner_ranks = {int(c): int(r) for c, r in dict(owner_ranks or {}).items()}
        self.own_share = _own.Share()
        self._own_pass: Tuple[int, int, Any] = (-1, 0, None)
        self._own_sets: Dict[int, Tuple[int, ...]] = {}
        self._own_plans: Dict[int, Tuple[Any, _LayerPlan]] = {}
        self._own_masks: Dict[int, Tuple[Tuple[int, ...], Any]] = {}
        self._own_t = 0.0
        #: q19: peer rank -> GB/s of its link (the board's figure): who sits out first where not all can. Empty = nobody knows, then all or none
        self.link_of = {int(p): float(g) for p, g in dict(link_of or {}).items()}
        #: (368) the ring id the relieved experts' table entries carry (RING_MAIN = ``store`` IS the host's shared main ring) and whether this object
        #: owns ``store`` -- only an own ring gets a keep set; of the main ring, which others fill too, the missing records are wanted (q5)
        self.store_ring = int(store_ring)
        self.own_store = bool(own_store)
        #: peer rank -> its seat number (the number FLLIPER_FORMHP_PF_RELIEF and the control word ``keep<seat>=`` name); empty = a per-seat word is refused by name
        self.seat_of = {int(p): int(s_) for p, s_ in dict(seat_of or {}).items()}
        self.seats = {int(p): (int(c), max(0, int(k))) for p, (c, k) in dict(seats).items()}
        #: q19: what the boot / the control file say. ``seats`` is that, but for a pass one of them computes itself (:meth:`_part`); the ring's wishes follow this one: that seat's records are wanted again
        self.asked = dict(self.seats)
        self._plans_of: Dict[Tuple[Tuple[int, Tuple[int, int]], ...], Dict[Tuple[int, bool], _LayerPlan]] = {}      # the plans of either form: a prompt's passes change between them for nothing
        self.store, self.codec_fn = store, codec_fn
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.cuda = self.device.type == "cuda"
        self.wave = int(wave if wave is not None else wave_slots())
        self.min_chunks = int(min_chunks_ if min_chunks_ is not None else min_chunks())
        self.sub_chunk_rows = max(1, int(sub_chunk_rows))
        self.tier_fn = tier_fn or _default_tier_fn
        self.lander = lander if lander is not None else MarlinLander(self.device, self.wave)
        self.host_tier = int(host_tier)
        if cpu_tier is None:
            from flliper.srt.layers.moe.formhp_tier_map import TIER_CPU as cpu_tier  # noqa: N811
        self.cpu_tier = int(cpu_tier)
        self._small = small
        #: step 2: the shared table and the board cards (1 + seat) of the Marlin partner cards that may take relieved experts; None = the host card computes them
        self.table = table
        self.owner_cards = tuple(sorted(int(c) for c in (owner_cards or ()))) if table is not None else ()
        self.remote = table is not None and bool(self.owner_cards)
        self.layers_per_round = int(layers_per_round) if layers_per_round is not None else None
        #: step 3: the host's shared MAIN Marlin ring -- the CPU-tier experts of a stream-all window go to the partner cards from it (None = not shared / off)
        self.cpu_store = cpu_store if (self.remote and int(getattr(table, "main_bytes", 0) or 0) > 0) else None
        self._last_cpu: Tuple[int, bool] = (-1, False)     # (round, the latest window's cpu flag): what the cold stream's prefetch may expect
        self._leases: Dict[Tuple[int, int], Tuple[Tuple[Any, Tuple[int, int]], ...]] = {}
        self._closed: List[Tuple[Tuple[int, int], int, Tuple[int, ...], Tuple[int, ...], Any]] = []   # closed windows whose ACKs are still to be checked, each with the end of its last collect
        self._scale_ok: set = set()
        self.enabled = True
        self._env_off = ""
        self._mc_env = os.environ.get(ENV_MIN_CHUNKS)
        self._boot = (dict(self.seats), self.min_chunks)      # the boot's values (the control file's ``on`` without words restores them)
        self._ctl_path = control_path()
        self._ctl_mtime: Optional[float] = None
        self._ctl_boot = time.time()        # a control file written before this boot is ignored (P2B114: the file of the measurement before switched
        self._ctl_stale_said = False        # the relief off at the boot -- the shared directory outlives the container)
        self._ctl_t = 0.0
        tabs = tier_map.host_tables()
        self.n_layers, self.n_experts = int(tabs[0].shape[0]), int(tabs[0].shape[1])
        self._plans: Dict[int, _LayerPlan] = {}
        self._staged: Optional[_Staged] = None
        self._compute_ev: Any = None     # the block's last reader on the compute stream
        self._copy_stream: Any = None
        self._ring_version = -1
        self._ring_t = 0.0
        self._cold_at: Tuple[int, float, int] = (-1, 0.0, 0)      # q17: (map version, time, reads started) of the latest wish for the CPU stage's records
        self._cpu_live = True                                     # q17: the switch, as the pass running read it
        self._timed: List[Tuple[Any, Any, int]] = []
        self._last_line = 0.0
        self.stats: Dict[str, Any] = {"windows": 0, "experts": 0, "bytes": 0, "missing": 0, "over": 0, "restaged": 0,
                                      "small_skipped": 0, "open_failed": 0, "wave_windows": 0, "copy_ms": 0.0, "copy_bytes": 0, "issue_ms": 0.0,
                                      "compute_issue_ms": 0.0, "wanted": 0, "in_ring": 0, "no_redirect": 0, "remote_windows": 0, "no_peer_ready": 0, "ack_wait_ms": 0.0, "cpu_experts": 0, "cpu_host": 0, "cpu_windows": 0,
                                      "own_experts": 0, "own_windows": 0, "own_reads": 0, "own_lost": 0,
                                      "alone_passes": 0, "alone_windows": 0, "alone_experts": 0}
        #: q9: every prefill window of ``min_chunks`` sub-chunks or more that was NOT relieved, by its reason; the pass running (round, its windows so far, the relieved
        #: ones, its own reasons) for FORMHP-PFOVERLAP's ``relief=``; passes without one relieved window, by reason (named: the first of a reason, then every 64th)
        self.not_open: Counter = Counter()
        self._pass: Tuple[int, int, int, Counter] = (-1, 0, 0, Counter())
        self.blind_passes: Counter = Counter()
        self._why = ""
        #: q14: (round, the seats that sit this prefill pass out): until that pass ends their experts are ours to hand over, in every window (:meth:`promised`)
        self._promise: Tuple[int, Tuple[int, ...]] = (-1, ())
        self.sit_not: Counter = Counter()       # passes of ``min_chunks`` sub-chunks or more nobody sat out, by reason
        self._sit = "-"                         # ... the latest pass's word for FORMHP-PFOVERLAP
        #: qwen-1225 FORMHP-RELIEF-PRICE: the limits by the width -- somebody sits out, all do -- of overlapped passes (True) and of those in one part; what they were made for; the pass running: (round, its
        #: begin, the experts in host RAM then, overlapped); the round nobody is relieved in because it is narrow; why its seats sit out, and the limits and the times for FORMHP-PFOVERLAP
        self._limit_of: Tuple[Any, ...] = ()
        self.limits: Dict[bool, Tuple[Any, Any]] = {}
        self.shares = _RP.SlowShare()
        self._new_limits()
        self._began: Tuple[int, float, int, bool] = (-1, 0.0, 0, False)
        self._skip = -1
        self._nobody = -1                       # qwen-1226: the round the partner cards were told hands nothing over
        self._sit_why, self._limit_word = "-", ""
        self._cold_of: Tuple[Any, int] = (None, 0)

    # -- small host tensors on the card (no stream synchronize) ------------------------------------------------------------------
    def _dev(self, t: torch.Tensor) -> torch.Tensor:
        if self._small is not None:
            return self._small(t, self.device)
        if not self.cuda:
            return t.to(self.device)
        from flliper.srt import formhp_blocking_sync as _bsync

        return _bsync.h2d_small(t, self.device)

    # -- the measurement control (a round's first window) -------------------------------------------------------------------------
    def apply_control(self, words: Mapping[str, int]) -> None:
        """Apply a parsed control text at a round boundary: the plans and the ring's wanted set follow a changed keep."""
        seats, mc = dict(self._boot[0]), int(self._boot[1])
        if "keep" in words:
            seats = {p: (c, int(words["keep"])) for p, (c, _k) in seats.items()}
        for word, n in words.items():   # keep<seat>=<n>: ONE seat (the balance point of a seat is searched in one boot, not one boot per value)
            m = _CTL_KEEP_SEAT.match(f"{word}={int(n)}")
            if m is None:
                continue
            hit = [p for p in seats if self.seat_of.get(p) == int(m.group(1))]
            if not hit:
                logger.warning("%s CONTROL: %s names seat %s, which this boot does not relieve (relieved seats %s): ignored", MARK, word, m.group(1),
                               sorted(self.seat_of.get(p, -1) for p in seats))
            for p in hit:
                seats[p] = (seats[p][0], int(n))
        if "min_chunks" in words:
            mc = int(words["min_chunks"])
        en = bool(words.get("on", 1))
        if seats != self.asked:
            self.seats, self.asked = seats, dict(seats)
            self._plans_of.clear()
            self._plans = {}
            self._staged = None
            self._ring_version = -1
        self.min_chunks, self.enabled = mc, en
        logger.info("%s CONTROL %s: enabled=%d seats=%s min_chunks=%d (from the next round on; boot values: seats=%s min_chunks=%d)", MARK,
                    self._ctl_path or "-", int(en), {p: v for p, v in sorted(self.seats.items())}, self.min_chunks,
                    {p: v for p, v in sorted(self._boot[0].items())}, int(self._boot[1]))

    def poll_control(self) -> None:
        """One ``stat`` at most every second; the file is read only when its mtime changed (a missing file after one was read = the boot's values)."""
        path = self._ctl_path
        now = time.monotonic()
        if not path or now - self._ctl_t < 1.0:
            return
        self._ctl_t = now
        try:
            mt: Optional[float] = os.stat(path).st_mtime
        except OSError:
            mt = None
        if mt is not None and mt < self._ctl_boot - 2.0:     # (file times are coarser than this clock: two seconds of slack)
            if not self._ctl_stale_said:
                self._ctl_stale_said = True
                logger.info("%s CONTROL %s is older than this boot: ignored (the boot's values stand; write it again to switch)", MARK, path)
            mt = None
        if mt == self._ctl_mtime:
            return
        self._ctl_mtime = mt
        try:
            words = parse_control(open(path).read()) if mt is not None else {}
        except (OSError, ValueError) as exc:
            logger.warning("%s CONTROL %s ignored: %s", MARK, path, exc)
            return
        self.apply_control(words)

    # -- the ring's wanted set ----------------------------------------------------------------------------------------------------
    def wanted_keys(self) -> List[Tuple[int, int]]:
        """Every (layer, expert) a relieved window may take (:func:`wanted_keys`)."""
        return wanted_keys(self.tm, self.asked, self.wave)

    def tick(self) -> None:
        """q5: once a decode round (the cascade's :meth:`tick_run` / ``after_launch``), a look at most every :data:`WANT_EVERY_S`: the exchange moves experts onto the
        relieved seat while the server decodes; their records are read then, not when the next prompt's first windows find them missing."""
        now = time.monotonic()
        if self.enabled and now - self._ring_t >= WANT_EVERY_S and self.ring_serves():      # (a ring that never serves the relief is the exchange's alone: no reads into it)
            self.refresh_ring()

    def refresh_ring(self, force: bool = False) -> int:
        """Keep set + background reads of the wanted records that are not in the ring. Called at the boot and at a round's first
        window when the tier map changed (or records are still missing, at most every :data:`RETRY_S`). -> reads started."""
        v = int(getattr(self.tm, "version", 0))
        now = time.monotonic()
        if not force and v == self._ring_version and (self.stats["wanted"] == self.stats["in_ring"] or now - self._ring_t < RETRY_S):
            return 0
        self._ring_version, self._ring_t = v, now
        want = self.wanted_keys()
        cap = max(0, int(getattr(self.store, "n_slots", len(want))) - 8)
        kept = want[:cap]
        started = 0
        try:
            if self.own_store:
                self.store.set_keep(kept)
                started = int(self.store.prefetch(kept, limit=len(kept)) or 0)
            elif want_on():
                started = int(self.store.want(kept) or 0)     # q5: the ONE store: no keep set of ours, the missing records are read behind what others announced
                self.stats["wanted_reads"] = int(self.stats.get("wanted_reads", 0)) + started
            have = self.store.ring_has(kept)
            self.stats["wanted"], self.stats["in_ring"] = len(want), int(sum(1 for x in have if x))
        except Exception as exc:  # noqa: BLE001 -- a hint: an expert without a record stays with its seat
            logger.warning("%s ring refresh failed (%s: %s): the seats keep the experts whose records are not in the ring", MARK,
                           type(exc).__name__, exc)
        return started

    def want_cold(self) -> int:
        """qwen-uebertrag-1223 (q17): the records of the CPU-stage experts of the pass that begins, wished for in the ONE store behind the relieved seats' own (background reads; the pass takes
        what is there, the host's cold stream the rest). Asked at a pass's start and never while the server decodes: only a prompt's room puts that many experts into the CPU stage. -> reads
        started. A hint: it never raises."""
        if self.cpu_store is None or self.cpu_store is not self.store or not (self._cpu_live and want_on() and want_cold_on()):
            return 0
        v, now = int(getattr(self.tm, "version", 0)), time.monotonic()
        if v == self._cold_at[0] and (self._cold_at[2] == 0 or now - self._cold_at[1] < RETRY_S):
            return 0
        n = 0
        try:
            tiers, _slots, crows = self.tm.host_tables()
            cold = [(int(l), int(e)) for l, e in zip(*np.nonzero((tiers.numpy() == self.cpu_tier) & (crows.numpy() >= 0)))]
            if cold:
                cap = max(0, int(getattr(self.store, "n_slots", 0)) - 8)
                n = int(self.store.want((self.wanted_keys() + cold)[:cap]) or 0)        # in ONE wish: neither kind's reads take a slot of the other
            self.stats["cold_wanted"], self.stats["cold_reads"] = len(cold), int(self.stats.get("cold_reads", 0)) + n
        except Exception as exc:  # noqa: BLE001 -- the host's cold stream computes them, as before
            logger.warning("%s the CPU stage's records were not asked for (%s: %s): the host card streams what is not in the ring", MARK, type(exc).__name__, exc)
        self._cold_at = (v, now, n)
        return n

    def ready_cards(self) -> Tuple[int, ...]:
        """The partner cards whose relief executor attached the ring and the table (their READY word); () in step 1."""
        if not self.remote:
            return ()
        return tuple(c for c in self.owner_cards if self.table.ready(c))

    def _seq(self, round_no: int, layer: int) -> int:
        from flliper.srt.layers.moe.formhp_exchange import seq_of

        return int(seq_of(int(round_no), int(layer), self.layers_per_round)) if self.layers_per_round else int(seq_of(int(round_no), int(layer)))

    def _each(self) -> int:
        """The most experts of a layer one partner card is given now: what its block was made for, or fewer (:data:`ENV_SHARE`)."""
        return share_now(int(self.table.peer_slots))

    # -- the plan of one layer (host) ---------------------------------------------------------------------------------------------
    def _plan(self, layer: int, cpu: bool = False) -> _LayerPlan:
        L = int(layer)
        cpu = bool(cpu) and self.cpu_store is not None
        v = int(getattr(self.tm, "version", 0))
        p = self._plans.get((L, cpu))
        now = time.monotonic()
        ready = self.ready_cards()
        # step 2: what the READY partner cards can hold of one layer; none ready = nothing is relieved (the seat computes)
        cap = min(self.wave, len(ready) * self._each()) if self.remote else self.wave
        if p is not None and p.version == v and p.ready == ready and p.cap == cap and ((p.missing == 0 and p.cpu_missing == 0) or now - p.t < RETRY_S):
            return p
        tiers, slots, crows = self.tm.host_tables()
        tr, sr = tiers[L].numpy(), slots[L].numpy()
        experts: List[int] = []
        by_peer: Dict[int, Tuple[int, ...]] = {}
        lack: Dict[int, Tuple[int, ...]] = {}
        over_by: Dict[int, int] = {}
        missing = over = 0
        for peer in sorted(self.seats):
            code, keep = self.seats[peer]
            cand = layer_candidates(tr, sr, code, keep)
            have = self.store.ring_has([(L, e) for e in cand]) if cand else []
            mine: List[int] = []
            gone: List[int] = []
            for e, ok in zip(cand, have):
                if not ok:
                    gone.append(e)
                elif len(experts) + len(mine) >= cap:
                    over_by[peer] = over_by.get(peer, 0) + 1
                else:
                    mine.append(e)
            by_peer[peer], lack[peer] = tuple(mine), tuple(gone)
            missing, over = missing + len(gone), over + over_by.get(peer, 0)
            experts += mine
        q = _LayerPlan()
        q.cap = cap
        q.version, q.t, q.experts, q.by_peer, q.missing, q.over, q.lack, q.over_by = v, now, tuple(experts), by_peer, missing, over, lack, over_by
        q.ready = ready
        q.cpu = cpu
        if cpu and ready:
            # step 3: the layer's CPU-tier experts (the cold stream's live rows) -- those whose record is in the shared MAIN ring go to the partner cards as
            # far as their blocks hold them, the host's cold stream keeps the rest
            cr = crows[L].numpy()
            cold = [int(e) for e in np.flatnonzero(tr == self.cpu_tier) if int(cr[int(e)]) >= 0]
            cold.sort(key=lambda e: int(cr[e]))
            have = self.cpu_store.ring_has([(L, e) for e in cold]) if cold else []
            taken: List[int] = []
            for e, ok in zip(cold, have):
                if not ok:
                    q.cpu_missing += 1
                elif len(experts) + len(taken) < cap:
                    taken.append(e)
            tk = set(taken)
            q.cpu_experts = tuple(taken)
            q.cpu_taken_rows = tuple(int(cr[e]) for e in taken)
            q.cpu_host_rows = sorted(int(cr[e]) for e in cold if e not in tk)
        n_all = len(experts) + len(q.cpu_experts)
        q.owners = tuple(ready[i % len(ready)] for i in range(n_all)) if (self.remote and ready) else ()
        q.redirect = redirect_expert(tr, [c for c, _ in self.seats.values()], self.host_tier, self.cpu_tier) if experts else -1
        if q.cpu_taken_rows:
            if p is not None and p.cpu_taken_rows == q.cpu_taken_rows and p.cpu_mask is not None:
                q.cpu_mask = p.cpu_mask
            else:
                cm = torch.zeros(max(q.cpu_taken_rows) + 1, dtype=torch.bool)
                cm[torch.tensor(q.cpu_taken_rows, dtype=torch.long)] = True
                with _persistent():
                    q.cpu_mask = self._dev(cm)
        if p is not None and p.experts == q.experts and p.by_peer == q.by_peer and p.redirect == q.redirect and p.lut is not None:
            q.lut, q.masks, q.redirect_t, q.zero_w = p.lut, p.masks, p.redirect_t, p.zero_w   # the same partition: the same device tensors
        elif experts:
            E = self.n_experts
            lut = torch.full((E,), -1, dtype=torch.int32)
            lut[torch.tensor(experts, dtype=torch.long)] = torch.arange(len(experts), dtype=torch.int32)
            with _persistent():     # these outlive the pass that first needs them
                q.lut = self._dev(lut)
                for peer, mine in by_peer.items():
                    if mine:
                        m = torch.zeros(E, dtype=torch.bool)
                        m[torch.tensor(mine, dtype=torch.long)] = True
                        q.masks[peer] = self._dev(m)
                q.redirect_t = self._dev(torch.tensor(max(0, q.redirect), dtype=torch.int32))
                q.zero_w = self._dev(torch.zeros((), dtype=torch.float32))
        self._plans[(L, cpu)] = q
        return q

    # -- q14: a whole pass without the relieved seats -----------------------------------------------------------------------------
    def promised(self, round_no: int) -> Tuple[int, ...]:
        """The seats that sit prefill round ``round_no`` out (() = none): each of its windows MUST hand their experts to the partner cards."""
        return self._promise[1] if self._promise[0] == int(round_no) else ()

    def promise_nothing(self) -> None:
        self._promise = (-1, ())
        self._sit = self._sit_why = "-"
        self._limit_word = ""

    def _switches(self, wave: bool) -> None:
        """The control file and the switches, looked at once a pass (its first window)."""
        self.poll_control()
        self._env_off = "switched_off" if not on() else "switched_off_in_wavefront" if (wave and not overlap_on()) else "" if self.ring_serves() else "ring_below_a_wave"
        mc = os.environ.get(ENV_MIN_CHUNKS)
        if mc != self._mc_env:              # qwen-1224: FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS in the running server (formhp_pf2b_switches): the new lower limit is the boot's; a control file that names one still wins
            self._mc_env, self.min_chunks = mc, min_chunks()
            self._boot = (self._boot[0], self.min_chunks)
        self._new_limits()
        self._cpu_live = cpu_on()

    def _new_limits(self) -> None:
        """The limits by the width, from their start values on; another start value, or another share (other times: what passes took with the one before says nothing about the next), or another measure of a pass (its
        rows, what it loads the slowest card with), and they begin anew."""
        of = (from_rows(), all_rows(), os.environ.get(ENV_SHARE), by_share_on() and bool(self.shares.passes))
        if of != self._limit_of:
            self.limits = {w: (_RP.SitLimit(of[0], _RP.EVERYONE, _RP.SLOWEST), _RP.SitLimit(of[1], _RP.SLOWEST, _RP.ALL)) for w in (True, False)}
            self._limit_of = of

    def _in_host_ram(self) -> int:
        """The experts of the host card's CPU stage by the tier map as it stands (counted once a version of the map)."""
        v = getattr(self.tm, "version", None)
        if v is None or v != self._cold_of[0]:
            self._cold_of = (v, int((self.tm.host_tables()[0].numpy() == self.cpu_tier).sum()))
        return self._cold_of[1]

    def _limited(self) -> bool:
        """Is there a choice: seats relieved of everything behind links of different speed (:meth:`_part` leaves the fastest at work)."""
        gbs = [0.0 if k else float(self.link_of.get(p, 0.0)) for p, (_c, k) in self.asked.items()]
        return len(gbs) > 1 and min(gbs) > 0.0 and len(set(gbs)) > 1 and sit_out_on() and sit_out_part_on()

    def note_counts(self, round_no: int, layers: Sequence[int], counts: Sequence[Any]) -> None:
        """FORMHP-RELIEF-SHARE: prefill round ``round_no`` routed ``counts[i]`` (lookups an expert) in ``layers[i]``. The host read them for the exchange's heat anyway; the next passes' share is reckoned from them."""
        if from_rows() > 0 and by_share_on() and len(layers) == self.n_layers and len(set(int(x) for x in layers)) == self.n_layers:
            got = np.zeros((self.n_layers, int(self.n_experts)), dtype=np.int64)
            for layer, c in zip(layers, counts):
                got[int(layer)] = np.asarray(c)
            self.shares.note(round_no, got)

    def _slow_share(self, round_no: Optional[int] = None) -> Optional[float]:
        """The part of a pass's lookups the seats compute that :data:`_RP.SLOWEST` sends home (all relieved ones but the one with the fastest link), by where the experts lie now. ``round_no``: of that pass alone."""
        gbs = {c: float(self.link_of.get(p, 0.0)) for p, (c, k) in self.asked.items() if not k}
        slow = sorted(gbs, key=lambda c: (gbs[c], c))[:-1]
        return self.shares.of(self.tm.host_tables()[0].numpy(), slow, round_no) if slow and self.shares.passes else None

    def _by_width(self, r: int, rows: int, wave: bool) -> Tuple[str, str]:
        """FORMHP-RELIEF-PRICE: round ``r`` begins. -> (its way: nobody is relieved, or who sits it out where all can; why)."""
        self._skip, self._began = -1, (r, time.perf_counter(), self._in_host_ram(), bool(wave))
        choice, lims = self._limited(), self.limits[bool(wave)]
        self._share = self._slow_share() if choice and lims[0].start > 0 and by_share_on() else None
        way = _RP.ALL
        for lim in lims if choice else lims[:1]:                            # (all of them or nobody: the lower limit alone, where it starts)
            at = _RP.loaded(rows, self._share, lim.start) if lim is lims[0] else rows
            way, once = lim.way(at) if lim.start > 0 and choice and price_on() else (lim.above if at >= lim.start else lim.below, False)
            if once:
                return way, "compared"
            if way == lim.below:
                break                       # the next one lies higher
        why = {_RP.EVERYONE: "narrow", _RP.SLOWEST: "middle", _RP.ALL: "wide"}[_RP.ALL if way == _RP.SLOWEST and not choice else way]
        if way == _RP.SLOWEST and choice and rows < (lims[0].rows if price_on() else lims[0].start):
            why = "loaded"                  # by its rows alone nobody would have sat it out
        return _RP.ALL if way == _RP.SLOWEST and not choice else way, why

    def note_pass(self, round_no: int, rows: int, n_chunks: int) -> None:
        """The last window of prefill round ``round_no`` ended: what it took goes to the way it ran, and the limit may move."""
        r, t0, cold, wave = self._began
        self._began, self._limit_word = (-1, 0.0, 0, False), ""
        lims = [lim for lim in self.limits[wave] if lim.start > 0]
        if r != int(round_no) or int(n_chunks) < self.min_chunks or not lims or not self._limited():
            return
        sat, took, depth = self.promised(r), (time.perf_counter() - t0) * 1e3, _depth(int(rows))
        way = _RP.EVERYONE if self._skip == r else None if not sat else _RP.ALL if len(sat) >= len(self.asked) else _RP.SLOWEST
        said, times, share = [], {}, ""
        for lim in lims:
            stood, by = lim.rows if price_on() else lim.start, ()
            if self._share is not None and lim is self.limits[wave][0]:          # what it was goes into the comparison, what it was taken for made the choice
                was = self._slow_share(r)
                stood, by = _RP.rows_at(stood, self._share, lim.start), (_RP.loaded(int(rows), self._share if was is None else was, lim.start),)
                share = f" sit_share={100.0 * self._share:.1f}%/{'?' if was is None else '%.1f%%' % (100.0 * was)}"
            said.append(str(stood))
            old = lim.note(way, int(rows), depth, took, cold, *by) if way is not None else None
            if old is not None:
                logger.info("%s LIMIT %d -> %d rows for %s passes%s, %s below it, %s from it on (nobody / the one behind the slowest link / all relieved seats sit a pass out: %s, %s, %s; %d comparisons among the "
                            "last %d passes, start value %d, move no. %d%s)", MARK, old, lim.rows, "overlapped" if wave else "one-part",
                            f" of which the slowest card computes {100.0 * _RP.AT_SHARE:.2f} % (another part, so many times the rows the other way round)" if lim.by_load else "", lim.below, lim.above, _RP.EVERYONE,
                            _RP.SLOWEST, _RP.ALL, len(lim.places()), len(lim.seen), lim.start, lim.moves, "" if price_on() else f"; {ENV_PRICE}=0: the start value stands")
            for w, t in lim.times(int(rows), depth).items():
                times[w] = max(times.get(w, t), t, key=lambda x: x[1])
        self._limit_word = f" sit_why={self._sit_why}{share} sit_limit={'/'.join(said)} sit_ms=" + ",".join(f"{w}:{'?' if ms is None else '%.0f' % ms}({n})" for w, (ms, n) in times.items())

    def covers_pass(self, round_no: int, n_chunks: int, peers: Sequence[int], cpu_ok: bool = False, wave: bool = False, rows: int = 0) -> Tuple[int, ...]:
        """qwen-uebertrag-1223 (q14): the relieved seats that have NOTHING to do in all of prefill round ``round_no``: every expert they hold, in every layer, has its record in the ring, a
        slot on a partner card, and a card that is ready. Asked once, before the round's first request (the tier map does not move inside a pass). Records that are missing are read here
        when they are few (:data:`SIT_OUT_READS`). -> their ranks; from then on :meth:`promised` holds for the round. () = everybody takes part, the reason counted in ``sit_not``."""
        r = int(round_no)
        self.promise_nothing()
        self._switches(wave)
        self._take_seats(self.asked)        # q19: what one pass kept with its seat is asked anew at the next
        if int(n_chunks) < self.min_chunks:
            return ()                       # a narrow pass is not relieved: the seats compute their rows
        way, by = self._by_width(r, int(rows), wave)
        if way == _RP.EVERYONE:
            self._skip, self._sit_why = r, by
            self.sit_not[by] += 1
            return ()                       # nor is this one: :meth:`open_window` opens nothing in it
        here = set(int(x) for x in peers)
        who = tuple(p for p in sorted(self.seats) if p in here and self.seats[p][1] == 0)
        if not sit_out_on():
            why = "switched_off"
        elif not self.enabled or self._env_off:
            why = "no_relief"
        elif not self.remote:
            why = "host_card_computes"      # step 1: the relieved lookups are found through the seat's masked payload
        elif not who or len(who) >= len(here):
            why = "no_seat"                 # each keeps some experts, or nobody would be left
        elif not self.ready_cards():
            why = "no_card_ready"
        else:
            self.refresh_ring()
            if cpu_ok:
                self.want_cold()
            part = self._part(who, self._takes_cold(cpu_ok)) if way == _RP.SLOWEST and len(who) > 1 else ()
            why = "" if part else self._cover(who, self._takes_cold(cpu_ok))
            if part:
                self.stats["sat_part"] = int(self.stats.get("sat_part", 0)) + 1
                self.sit_not[f"{by}(part)"] += 1
                who = part
            elif not why and len(who) > 1 and sit_out_part_on() and sit_out_cold_on():
                # qwen-1224: all of them could sit it out. But their experts fill the partner cards' slots, and a CPU-tier expert without one stays with the host, the card a pass waits for: start 14 ran
                # its first 24 passes so, 938 to 1 650 of them on the 5090 a pass and 5 % slower than the passes later, when only the slow card sat out and none was left
                cold = self._takes_cold(cpu_ok)
                left, few = self._host_cold(cold), self.n_layers * sit_out_cold_n()
                if left >= few:
                    part = self._part(who, cold)
                    if part and self._host_cold(cold) <= left - few:
                        self.stats["sat_part"] = int(self.stats.get("sat_part", 0)) + 1
                        self.sit_not["host_cold(part)"] += 1
                        who, by = part, "host_cold"
                    else:
                        self._take_seats(self.asked)
            elif why and way != _RP.SLOWEST and len(who) > 1 and sit_out_part_on():
                part = self._part(who, self._takes_cold(cpu_ok))
                if part:
                    self.stats["sat_part"] = int(self.stats.get("sat_part", 0)) + 1
                    self.sit_not[f"{why}(part)"] += 1
                    who, by, why = part, why, ""
        if why:
            self.sit_not[why] += 1
            self._sit = f"-:{why}"
            return ()
        self._promise, self._sit, self._sit_why = (r, who), ",".join(str(p) for p in who), by
        self.stats["sat_out"] = int(self.stats.get("sat_out", 0)) + 1
        return who

    def gives_cold(self, round_no: int, n_chunks: int, peers: Sequence[int], used: float = 1.0) -> bool:
        """FORMHP-PFRELIEF-COLD, behind :meth:`covers_pass` and before the round's first request: nobody is relieved in this pass, so do the partner cards compute its experts of host RAM alone? ``used`` = the share
        of them the host card would load otherwise (1 = the pass streams every row). True = the round's windows open for them: every seat computes what it holds, no request is masked."""
        r = int(round_no)
        self._alone = self._told = -1
        least = cold_from()
        if least <= 0 or self.promised(r) or (int(n_chunks) >= self.min_chunks and self._skip != r) or not self.enabled or self._env_off or not self._takes_cold(True):
            return False                    # (a relieved pass takes them along in every window that streams its rows)
        least = 1 if int(n_chunks) >= MIN_CHUNKS_DEFAULT else least
        cards = self.ready_cards()
        if self._in_host_ram() * float(used) < least or not cards or not set(self.owner_ranks.get(c, -1) for c in cards) <= set(int(p) for p in peers):
            return False                    # too few, or a card that is not asked in this pass
        tiers, _slots, crows = self.tm.host_tables()
        at, exp = np.nonzero((tiers.numpy() == self.cpu_tier) & (crows.numpy() >= 0))
        have = np.asarray(self.cpu_store.ring_has(list(zip(at.tolist(), exp.tolist()))), dtype=bool)
        cap = min(self.wave, len(cards) * self._each())
        left = int(at.size) - int(np.minimum(np.bincount(at[have], minlength=self.n_layers), cap).sum())      # no record in the ring, or no slot: the host card's in any case, every one of them
        if float(used) * at.size - left < least:
            self.want_cold()                # (their records are read behind this pass: the next one finds them)
            return False
        self._alone = r
        self.stats["alone_passes"] += 1
        self._take_seats({p: (c, int(self.n_experts)) for p, (c, _k) in self.asked.items()})
        return True

    def _host_cold(self, cpu: bool) -> int:
        """The CPU-tier experts of a pass with the seats as they stand that no partner card has a slot for: what the host card loads and computes itself."""
        return sum(len(self._plan(layer, cpu).cpu_host_rows or ()) for layer in range(self.n_layers))

    def _take_seats(self, seats: Mapping[int, Tuple[int, int]]) -> None:
        """q19: the seats the plans are made for from here on; the plans of a form used before are taken up again (:meth:`_plan` looks at the map's version)."""
        if dict(seats) == self.seats:
            return
        self._plans_of[tuple(sorted(self.seats.items()))] = self._plans
        self.seats = dict(seats)
        self._plans = self._plans_of.setdefault(tuple(sorted(self.seats.items())), {})
        self._staged = None

    def _part(self, who: Sequence[int], cpu: bool) -> Tuple[int, ...]:
        """q19: not all of ``who`` can sit this pass out: as many as possible do, slowest link first, and the others keep every expert they hold for this pass. () = not even the slowest alone, or no
        link figure tells them apart: the seats stand as they were."""
        gbs = [float(self.link_of.get(p, 0.0)) for p in who]
        if min(gbs) <= 0.0 or len(set(gbs)) < 2:
            return ()
        order = sorted(who, key=lambda p: (float(self.link_of[p]), p))
        for n in range(len(order) - 1, 0, -1):
            sit = tuple(sorted(order[:n]))
            self._take_seats({p: (c, k if p in sit or p not in who else int(self.n_experts)) for p, (c, k) in self.asked.items()})
            if not self._cover(sit, cpu):
                return sit
        self._take_seats(self.asked)
        return ()

    def _takes_cold(self, cpu_ok: bool) -> bool:
        """May the partner cards take the CPU-stage experts of this window: the window streams them all, the ring is shared, the switch stands."""
        return bool(cpu_ok) and self.cpu_store is not None and self._cpu_live

    def _cover(self, who: Sequence[int], cpu: bool) -> str:
        """"" = the partner cards can take every expert of the seats ``who`` in every layer, else the reason they cannot."""
        lack: List[Tuple[int, int]] = []
        for layer in range(self.n_layers):
            p = self._plan(layer, cpu)
            lack += [(layer, int(e)) for s in who for e in p.lack.get(s, ())]
        if len(lack) > SIT_OUT_READS:
            return "records_missing"
        if lack:
            self._read_now(lack, cpu)
        for layer in range(self.n_layers):
            p = self._plan(layer, cpu)
            if any(p.lack.get(s) for s in who):
                return "record_unreadable"
            if any(p.over_by.get(s) for s in who):
                return "no_slot"
            mine = [int(e) for s in who for e in p.by_peer.get(s, ())]
            if mine and (p.redirect < 0 or not p.owners):
                return "no_redirect" if p.redirect < 0 else "no_card_ready"
            if mine and not self._vouch(layer, mine):
                return "no_exact_scale"
        return ""

    def _read_now(self, keys: Sequence[Tuple[int, int]], cpu: bool) -> None:
        """The records of ``keys`` into the ring, read in parallel while this thread waits (one the background is reading already: only its end); the plans of their layers are made afresh."""
        t0 = time.perf_counter()
        got = self.store.lease(list(keys))
        for k, ls in zip(keys, got):
            if ls is not None:
                self.store.release_now(*k)
        for layer in sorted(set(k[0] for k in keys)):
            p = self._plans.get((int(layer), cpu))
            if p is not None:
                p.t = 0.0
        self.stats["sit_reads"] = int(self.stats.get("sit_reads", 0)) + len(keys)
        self.stats["sit_read_ms"] = float(self.stats.get("sit_read_ms", 0.0)) + (time.perf_counter() - t0) * 1e3

    def _vouch(self, layer: int, experts: Sequence[int]) -> bool:
        """Does every record carry the exact scale pair a partner card needs (looked at once per record, as :meth:`_stage_remote` does)? Known BEFORE anybody sits out."""
        keys = [(int(layer), int(e)) for e in experts if (self.store_ring, (int(layer), int(e))) not in self._scale_ok]
        if not keys:
            return True
        leases = self.store.lease(keys)
        try:
            codec = self.codec_fn(int(layer))
            for k, ls in zip(keys, leases):
                if ls is None or not self.lander.check([self.store.ring.t[int(ls[0]): int(ls[0]) + int(ls[1])]], codec):
                    return False
                self._scale_ok.add((self.store_ring, k))
            return True
        finally:
            for k, ls in zip(keys, leases):
                if ls is not None:
                    self.store.release_now(*k)

    # -- staging: the layer's records into the block ------------------------------------------------------------------------------
    def _stream(self) -> Any:
        if self._copy_stream is None and self.cuda:
            self._copy_stream = torch.cuda.Stream(device=self.device)
        return self._copy_stream

    def _stage(self, round_no: int, layer: int, cpu: bool = False) -> Optional[_Staged]:
        key = (int(round_no), int(layer))
        cpu = bool(cpu) and self.cpu_store is not None
        st = self._staged
        if st is not None and st.key == key and st.cpu == cpu and st.plan.version == int(getattr(self.tm, "version", 0)):
            return st
        if st is not None and st.key == key:
            self.stats["restaged"] += 1     # the map moved (or the window's cold path changed) between the early staging and the window: staged afresh
        plan = self._plan(layer, cpu)
        lack = [(int(layer), int(e)) for s in self.promised(round_no) for e in plan.lack.get(s, ())]
        if lack:                            # q14: gone from the ring since the pass began, and their seat sits it out: read again, now
            self._read_now(lack, cpu)
            plan = self._plan(layer, cpu)
        if not (plan.experts and plan.redirect < 0):
            plan = self._with_own(round_no, layer, plan)
        if not (plan.experts or plan.cpu_experts or plan.own_experts) or (plan.experts and plan.redirect < 0):
            self._why = "no_record_in_ring" if (plan.missing or plan.cpu_missing) else "nothing_to_relieve"
            if plan.experts and plan.redirect < 0:
                self.stats["no_redirect"] += 1
                self._why = "no_redirect"
            if self.remote and not plan.ready:
                self.stats["no_peer_ready"] += 1     # step 2: no partner card attached yet -- the seat computes
                self._why = "no_card_ready"
            if st is not None and st.key == key:
                self._drop_row(key)
            self._staged = None
            return None
        if self.remote:
            return self._stage_remote(key, plan)
        t0 = time.perf_counter()
        codec = self.codec_fn(int(layer))
        fresh_ev = None
        if getattr(self.lander, "block", None) is None:
            with _persistent():
                self.lander.ensure(codec)
            if self.cuda:
                # the block (its zeroed scale sidecars) was just created on the COMPUTE stream: the copy stream's first landing waits for that point --
                # otherwise the zero fill, queued behind the card's dense work, could run after the exact scales were written
                fresh_ev = torch.cuda.Event()
                fresh_ev.record(torch.cuda.current_stream(self.device))
        keys = [(int(layer), int(e)) for e in plan.experts]
        recs = self.store.get_many(keys)
        ev = t_ev = None
        nbytes = 0
        ok = False
        try:
            if any(r is None for r in recs) or not self.lander.check(recs, codec):
                # a record left the ring between the look and the read, or carries no exact scale: the layer is not relieved in this
                # window (the seat computes its experts); the plan is looked at again at the next one
                plan.missing = max(1, plan.missing)
                plan.t = 0.0
                self._staged = None
                self._why = "record_left"
                return None
            cs = self._stream()
            if cs is not None:
                with torch.cuda.stream(cs):
                    if fresh_ev is not None:
                        cs.wait_event(fresh_ev)
                    if self._compute_ev is not None:
                        cs.wait_event(self._compute_ev)     # the block's last reader (the tier calls of the layer before)
                    t_a = torch.cuda.Event(enable_timing=True)
                    t_a.record(cs)
                    nbytes = self.lander.land(recs, codec)
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record(cs)
                    t_ev = (t_a, ev)
            else:
                nbytes = self.lander.land(recs, codec)
            ok = True
        finally:
            for k, r in zip(keys, recs):
                if r is None:
                    continue
                if ev is not None:
                    self.store.release_after(k[0], k[1], ev)
                else:
                    self.store.release_now(*k)
            if not ok:
                self._staged = None
        st = _Staged(key, plan, ev, nbytes, t_ev)
        self._staged = st
        if t_ev is not None:
            self._timed.append((t_ev[0], t_ev[1], nbytes))
            if len(self._timed) > 256:
                self._timed = self._timed[-256:]
        self.stats["issue_ms"] += (time.perf_counter() - t0) * 1e3
        return st

    def _drop_row(self, key: Tuple[int, int]) -> None:
        """A window staged before is not relieved after all: its row loses its stamp, its leases go back."""
        if self.table is not None:
            self.table.clear_row(int(key[1]))
        for st_, k in self._leases.pop(key, ()):
            st_.release_now(*k)

    def _stage_remote(self, key: Tuple[int, int], plan: _LayerPlan) -> Optional[_Staged]:
        """Step 2: lease the layer's records in the shared rings and write the table row -- the owner cards load and compute them. The leases
        hold the ring slots until :meth:`settle` (the owners acknowledged: their copies are done)."""
        t0 = time.perf_counter()
        layer = int(key[1])
        self._drop_row(key) if key in self._leases else None     # the same window staged again: its first leases go back
        if not plan.owners:
            self._staged = None
            self._why = "no_card_ready"
            return None
        parts = [(self.store, self.store_ring, [(layer, int(e)) for e in plan.experts])]
        if plan.cpu_experts:
            parts.append((self.cpu_store, RING_MAIN, [(layer, int(e)) for e in plan.cpu_experts]))
        if plan.own_experts:                                    # ... and the host's own ones. A record that has left the ring since costs the window these alone
            own_keys = [(layer, int(e)) for e in plan.own_experts]
            if not all(self.cpu_store.ring_has(own_keys)):
                return self._stage_remote_base(key, plan)
            parts.append((self.cpu_store, RING_MAIN, own_keys))
        held: List[Tuple[Any, Tuple[int, int]]] = []
        entries: List[Tuple[int, int, int]] = []
        ok = True
        codec = None
        owners = iter(plan.owners)
        if not self.promised(key[0]) and not all(all(st_.ring_has(ks)) for st_, _r, ks in parts if ks):
            # a record left the ring (or is being read again) since the plan was made: a lease would read it on THIS thread (P2B117: one pass with
            # issue_ms 2008 instead of ~30). The window runs unrelieved -- every seat computes its experts, the host's cold stream every cold one -- and the
            # plan is made afresh at the next one.
            plan.missing = max(1, plan.missing)
            plan.t = 0.0
            self._staged = None
            self._why = "record_left"
            return None
        for store, ring_id, keys in parts:
            if not keys:
                continue
            leases = store.lease(keys)
            held += [(store, k) for k, ls in zip(keys, leases) if ls is not None]
            if any(ls is None for ls in leases):
                ok = False
                break
            stride = int(store.stride)
            for k, (off, nb) in zip(keys, leases):
                if (ring_id, k) not in self._scale_ok:
                    codec = codec if codec is not None else self.codec_fn(layer)
                    if not self.lander.check([store.ring.t[int(off): int(off) + int(nb)]], codec):
                        ok = False
                        break
                    self._scale_ok.add((ring_id, k))
                entries.append((int(k[1]), int(next(owners)), (int(off) // stride) | (ring_id << RING_SHIFT)))
            if not ok:
                break
        if not ok:
            for store, k in held:
                store.release_now(*k)
            if plan.own_experts:
                return self._stage_remote_base(key, plan)
            plan.missing = max(1, plan.missing)
            plan.t = 0.0
            self._staged = None
            self._why = "record_left"
            return None
        self.table.write_row(layer, self._seq(key[0], layer), int(key[0]), entries)
        self._leases[key] = tuple(held)
        st = _Staged(key, plan, None, len(entries) * int(self.table.rec_bytes), None, remote=True, keys=[k for _s, k in held])
        st.cpu = bool(plan.cpu)
        self._staged = st
        self.stats["issue_ms"] += (time.perf_counter() - t0) * 1e3
        return st

    def ring_serves(self) -> bool:
        """nemochonk-422b-1223: the relief reads its experts from the record ring, a wave a window. A ring smaller than one wave (422B: 96 slots for 10 151
        experts in RAM, only passing through) never holds a window's share: nacht13 ``experts=1 missing=81``, and for that ONE expert the 3080 took
        a block of the whole wave -- in the Marlin layout, which an EXL3 record does not have (TypeError, the rank died)."""
        ok = self.__dict__.get("_ring_ok")
        if ok is None:
            n = getattr(self.store, "n_slots", None)
            ok = self.__dict__["_ring_ok"] = not isinstance(n, int) or n >= WAVE_DEFAULT
            if not ok:
                logger.info("%s stands aside: the record ring has %d slots, a wave needs %d -- the prefill's split deals these experts", MARK, n, WAVE_DEFAULT)
        return ok

    def _stage_remote_base(self, key: Tuple[int, int], plan: _LayerPlan) -> Optional[_Staged]:
        """the window without the host's own experts (one of their records is not there any more): the host computes them."""
        self.stats["own_lost"] += 1
        base = plan.base
        if not (base.experts or base.cpu_experts):
            self._staged, self._why = None, "record_left"
            return None
        return self._stage_remote(key, base)

    # -- FORMHP-PF-OWN: some of the host's own experts ------------------------------------------------------------------
    def _own_begin(self, round_no: int, n_chunks: int, cpu: bool, peers: Sequence[int]) -> None:
        """A pass's first window: how many of its own experts a layer the host hands over in ALL of it (the passes' own times say, formhp_pf_own.Share)."""
        self._own_pass = (int(round_no), 0, None)
        want = _own.setting()
        cards = self.ready_cards()
        if want == 0 or self.heat_fn is None or self.cpu_store is None or not cards or int(n_chunks) < _own.MIN_CHUNKS:
            return
        if not set(self.owner_ranks.get(c, -1) for c in cards) <= set(int(p) for p in peers):       # nobody computes the experts of a card that is not asked in this pass
            return
        cap = min(self.wave, len(cards) * self._each())
        rooms = sorted(cap - len(p.experts) - len(p.cpu_experts) for p in (self._plan(l, cpu) for l in range(self.n_layers)))
        room = max(0, rooms[len(rooms) // 2])
        key = (self.promised(round_no), min(int(n_chunks), 6))      # who sits it out decides what the partners have to do; passes of six sub-chunks and more are one kind
        n = self.own_share.choose(key, room) if want is None else min(want, room)
        self._own_pass = (int(round_no), int(n), key)
        self._own_wish(max(n, max(_own.LEVELS) if want is None else 0))

    def _own_wish(self, n: int) -> None:
        """Their records into the shared ring, in the background, behind the relieved seats' own; the pass takes those that are there."""
        now = time.monotonic()
        if n <= 0 or now - self._own_t < RETRY_S or not want_on():
            return
        self._own_t = now
        try:
            heat = self.heat_fn()
            if heat is None:
                return
            tiers, _slots, _rows = self.tm.host_tables()
            t = tiers.numpy()
            keys = [(l, e) for l in range(self.n_layers) for e in _own.pick(heat[l], np.flatnonzero(t[l] == self.host_tier), n)]
            if keys and not all(self.cpu_store.ring_has(keys)):
                cap = max(0, int(getattr(self.cpu_store, "n_slots", 0)) - 8)
                ours = self.wanted_keys() if self.cpu_store is self.store else []
                self.stats["own_reads"] += int(self.cpu_store.want((ours + keys)[:cap]) or 0)      # in ONE wish: neither kind's reads take a slot of the other
        except Exception as exc:  # noqa: BLE001 -- a hint: without a record the host computes the expert
            logger.warning("%s the records of the host's own experts were not asked for (%s: %s)", _own.TAG, type(exc).__name__, exc)

    def _with_own(self, round_no: int, layer: int, plan: _LayerPlan) -> _LayerPlan:
        """``plan`` with this pass's number of the host's own experts behind it: the ones the prompts ask most whose record lies in the ring, as many as the partner cards have slots for."""
        rnd, n, _key = self._own_pass
        L = int(layer)
        if rnd != int(round_no) or n <= 0 or not plan.ready or not self.remote:
            return plan
        done = self._own_plans.get(L)
        if done is not None and done[0] == (rnd, id(plan)) and done[1].base is plan:
            return done[1]
        slots = self._each()
        n = min(n, min(self.wave, len(plan.ready) * slots) - len(plan.owners))
        heat = self.heat_fn() if n > 0 else None
        if heat is None:
            return plan
        tiers, places, _rows = self.tm.host_tables()
        mine = [int(e) for e in np.flatnonzero(tiers[L].numpy() == self.host_tier) if int(e) != plan.redirect]     # a masked lookup carries the redirect's id: no partner may compute that one
        first = _own.pick(heat[L], mine, 2 * n)                                                                    # (a look into the ring for these, not for every place of the card)
        have = [e for e, ok in zip(first, self.cpu_store.ring_has([(L, e) for e in first])) if ok] if first else []
        load = {c: plan.owners.count(c) for c in plan.ready}
        own = _own.deal(_own.pick(heat[L], have, n, self._own_sets.get(L, ())), heat[L], load, plan.ready, slots)
        if not own:
            return plan
        self._own_sets[L] = tuple(e for e, _c in own)
        at = tuple(sorted(int(places[L][e]) for e, _c in own))
        kept = self._own_masks.get(L)
        if kept is None or kept[0] != at:
            m = torch.zeros(at[-1] + 1, dtype=torch.bool)
            m[torch.tensor(at, dtype=torch.long)] = True
            with _persistent():
                kept = (at, self._dev(m))
            self._own_masks[L] = kept
        q = plan.plus_own(own, kept[1])
        self._own_plans[L] = ((rnd, id(plan)), q)
        return q

    def pass_over(self, round_no: int, rows: int, ms: float) -> None:
        """The pass of ``rows`` rows took ``ms``: what the number of the host's own experts it ran with was worth."""
        rnd, n, key = self._own_pass
        if rnd == int(round_no) and key is not None and self._pass[0] == rnd and self._pass[2] == self.n_layers:      # every window relieved, so every one had them
            self.own_share.observe(key, n, rows, ms, _depth(int(rows)))

    def next_cpu_rows(self, layer: int, T: Any = None) -> Optional[List[int]]:
        """The cold stream's prefetch hook (``GpuStreamColdWave.next_rows``): the CPU rows the HOST streams in the coming window of ``layer`` -- its
        share when the round's windows run with the CPU part, else None (every live row, as before). A wrong guess costs a copy, never a result:
        the window's own call names its rows. It costs that copy in every layer, though: a pass that is not relieved used to go by what the last relieved one had
        left the host, and of 5 450 groups of copies its layers asked for 720 were there (the Qwen, passes of 2 049 to 4 096 rows; 97 % in the relieved ones)."""
        if not (self.enabled and self.cpu_store is not None and self._last_cpu[1]):
            return None
        try:
            return list(self._plan(int(layer), True).cpu_host_rows or []) if self.ready_cards() else None
        except Exception:  # noqa: BLE001 -- a hint
            return None

    def close(self, win: Optional["ReliefWindow"]) -> None:
        """After the window's last collect was issued (step 2; a no-op in step 1). The owner cards may still be a chunk or two behind the host thread, so
        the window is only NOTED here; its ACK words are checked and its ring leases given back by :meth:`settle` -- with a wait at the pass's last window.

        formhp-1225: an ACK says that the card has issued the copies of its share, not that it has read the ring's slots. What says so is the end of the window's last collect on this card: it waits for
        the owners' partials, and those are computed from the copies. The leases go back behind it."""
        if win is None:
            return
        st = win.staged
        if st.remote:
            end = None
            if self.cuda:
                end = torch.cuda.Event()
                end.record(torch.cuda.current_stream(self.device))
            self._closed.append((win.key, self._seq(win.key[0], win.key[1]), tuple(sorted(set(st.plan.owners))), tuple(win.peers), end))
            if win.key[1] == self.n_layers - 1:
                self.settle(ACK_WAIT_S)
            elif _pass_end.on():
                self.settle_some()

    def close_pass(self) -> None:
        """Behind the last layer's last collect, where that layer had nothing to hand over: the windows before it are settled here (:meth:`close` does it behind a window of its own)."""
        if self._closed:
            self.settle(ACK_WAIT_S)

    def settle_some(self) -> int:
        """qwen-1226 (FORMHP-PASS-END): the closed windows whose own cards have taken their shares by now, oldest first; nobody is waited for. -> windows settled. Their leases (some 140 a window) went back
        all at once behind the pass's last window, 8 ms in which no card had anything to do; here the thread is ahead of the cards. What is open at the end is :meth:`settle`'s, as ever."""
        n = 0
        while self._closed:
            key, seq, owners, _peers, last = self._closed[0]
            if not all(self.table.acked(key[1], seq, c) for c in owners):
                break
            self._closed.pop(0)
            self._give_leases_back(key, last)
            n += 1
        return n

    def _give_leases_back(self, key: Tuple[int, int], last: Any) -> None:
        """The ring's slots of window ``key``, behind ``last`` = the end of its last collect on this card (None = nothing read them any more)."""
        by: Dict[int, Tuple[Any, List[Tuple[int, int]]]] = {}
        for st_, k in self._leases.pop(key, ()):
            by.setdefault(id(st_), (st_, []))[1].append(k)
        for st_, ks in by.values():
            many = getattr(st_, "release_many", None)
            if many is not None:
                many(ks, last)
                continue
            for k in ks:
                st_.release_after(k[0], k[1], last) if last is not None else st_.release_now(*k)

    def settle(self, wait_s: float = 0.0) -> None:
        """Every closed window: each owner card's ACK must be there (it took its share of the relieved experts) -- then the window's ring leases go
        back. A share nobody took after ``wait_s`` is the named PfReliefError: its seat's requests went out masked, the window's sum is short."""
        t0 = time.monotonic()
        end = t0 + max(0.0, float(wait_s))
        waited = False
        while self._closed:
            key, seq, owners, peers, last = self._closed[0]
            silent = [c for c in owners if not self.table.acked(key[1], seq, c)]
            if silent:
                if time.monotonic() < end:
                    waited = True
                    time.sleep(0.00005)
                    continue
                self._closed.pop(0)
                for st_, k in self._leases.pop(key, ()):
                    st_.release_now(*k)
                raise PfReliefError(f"{MARK}: window (round {key[0]}, layer {key[1]}): the partner card(s) {sorted(silent)} did not take their share of the relieved "
                                    f"experts of seats {list(peers)} although their requests went out masked -- the window's sum is short")
            self._closed.pop(0)
            self._give_leases_back(key, last)
        if waited:
            self.stats["ack_wait_ms"] += (time.monotonic() - t0) * 1e3

    def _release_stale(self, round_no: int) -> None:
        """A round's first window: the closed windows of the rounds before are settled (their cards are done by now), and the leases of windows that
        never closed (an aborted pass) go back."""
        if self._closed:
            self.settle(ACK_WAIT_S)
        for key in [k for k in self._leases if k[0] != int(round_no)]:
            for st_, k in self._leases.pop(key):
                st_.release_now(*k)

    # -- one window ---------------------------------------------------------------------------------------------------------------
    def open(self, round_no: int, layer: int, n_chunks: int, ids32: torch.Tensor, w32: torch.Tensor,
             peers: Sequence[int], cpu_ok: bool = False) -> Optional[ReliefWindow]:
        """Before the window's first put, on the compute stream: stage the layer (no-op when the window before staged it), build the
        relieved seats' payloads. None = the window is not relieved (every seat computes its experts, nothing is masked)."""
        win = self.open_window(round_no, layer, n_chunks, peers, cpu_ok=cpu_ok)
        if win is None:
            return None
        self.fill(win, ids32, w32)
        # the masked payloads exist -- from here the owner cards compute their shares of this window (never before: a window staged ahead that
        # then runs unmasked must not be computed twice)
        self.arm(win)
        return win

    def open_window(self, round_no: int, layer: int, n_chunks: int, peers: Sequence[int], cpu_ok: bool = False, wave: bool = False) -> Optional[ReliefWindow]:
        """The relieved window without its rows: staged, its seats and the CPU rows the host keeps are known. What is relieved follows from the tier map and the
        ring, never from the routes -- so range A of a wavefront (``wave``) opens it before the other ranges were routed. None = not relieved, the reason counted."""
        r = int(round_no)
        kept = self.promised(r)             # q14: somebody sits this pass out: its switches were read by covers_pass and stand until it ends
        if int(layer) == 0:
            if ahead_on():
                self._last_cpu = (r, False)     # until a window of THIS pass hands experts of the CPU stage over, the host streams them all (:meth:`next_cpu_rows`)
            if self._alone not in (-1, r):
                self._alone = -1            # a pass that asked neither covers_pass nor gives_cold, behind one that handed over the host RAM's alone: the seats are relieved again
                if not kept:
                    self._take_seats(self.asked)
        if int(layer) == 0 and not kept:
            self._switches(wave)
        if self._pass[0] != r:
            self._pass = (r, 0, 0, Counter())
        alone = self._alone == r and not kept
        if (int(n_chunks) < self.min_chunks or self._skip == r) and not kept and not (alone and (int(layer) == 0 or self._told == r)):
            self.stats["small_skipped"] += 1
            if int(layer) == 0 and self.table is not None and tell_on():
                # qwen-1226: no later window of this pass opens either (its width, the switches and who hands over what stand until it ends). A partner card that is not told has to take a pass of several sub-chunks
                # by hand, in case a share comes with one: on 5ef74690f2 every pass of 2 049 to 4 095 rows went so, and nobody was relieved in any of them
                self.table.say_nobody(self._seq(r, 0))
                self._nobody = r
            return None
        win = None
        self._why = "failed"
        self._chunks = int(n_chunks)
        try:
            win = self._open_window(r, int(layer), peers, cpu_ok)
        finally:
            rnd, n, m, why = self._pass
            if win is None and alone and int(layer) == 0:
                # a partner card asks once a pass, at its first request, whether it has a share in it (PfReliefPeer.may_share): with nothing to hand over in the first layer the row says so, empty
                self.table.write_row(0, self._seq(r, 0), r, ())
                self.table.arm_row(0, self._seq(r, 0))
                self._told = r
            if win is None and alone and self._why == "nothing_to_relieve":
                pass                        # a layer without an expert in host RAM
            elif win is None:
                why[self._why] += 1
                self.not_open[self._why] += 1
            elif wave:
                self.stats["wave_windows"] += 1
            self._pass = (rnd, n + 1, m + (win is not None), why)
            if int(layer) == self.n_layers - 1:
                self._pass_end(int(n_chunks))
        if kept:
            # q14: whatever the window does not hand over nobody computes -- an unopened one leaves all of their experts out, an opened one those without a record or a slot
            p = win.staged.plan if win is not None else self._plan(int(layer), self._takes_cold(cpu_ok))
            n = sum(len(p.lack.get(s, ())) + p.over_by.get(s, 0) + (0 if win is not None else len(p.by_peer.get(s, ()))) for s in kept)
            if n:
                if win is not None:
                    self._drop_row(win.key)
                    self._staged = None
                raise PfReliefError(f"{MARK}: window (round {r}, layer {int(layer)}): {n} experts of the seats {list(kept)}, which sit this pass out, were not handed to the partner "
                                    f"cards ({self._why if win is None else 'no record or no slot'})")
        return win

    def _open_window(self, round_no: int, layer: int, peers: Sequence[int], cpu_ok: bool) -> Optional[ReliefWindow]:
        kept = self.promised(round_no)
        off = "" if kept else ("control_file_off" if not self.enabled else self._env_off)
        if off:
            self._why = off
            if self._staged is not None:       # a layer staged ahead before the switch turned
                if self._staged.remote:
                    self._drop_row(self._staged.key)
                self._staged = None
            return None
        if layer == 0:
            self._release_stale(round_no)
            self.refresh_ring()
            if cpu_ok:
                self.want_cold()
        cpu_ok = self._takes_cold(cpu_ok)
        alone = self._alone == int(round_no) and not kept
        if layer == 0:
            self._own_begin(round_no, 0 if alone else self._chunks, cpu_ok, peers)
        self._last_cpu = (int(round_no), cpu_ok)
        st = self._stage(round_no, layer, cpu_ok)
        if st is None:
            if alone and layer + 1 < self.n_layers:      # nothing in this layer: the next one's row is written now all the same, its experts are loaded while this window runs
                why = self._why
                self._stage(round_no, layer + 1, cpu_ok)
                self._why = why
            return None
        plan = st.plan
        here = set(int(x) for x in peers)
        live = tuple(p for p in sorted(plan.masks) if p in here)
        out = [p for p in plan.masks if p in kept and p not in here]        # q14: they sit the pass out: no request of theirs to mask, their experts all the same
        if len(live) + len(out) != len(plan.masks) or not (live or out or plan.cpu_experts or plan.own_experts):
            # a relieved seat is not among this window's peers (its requests cannot be masked), or nothing is relieved: the window as before
            if st.remote:
                self._drop_row(st.key)
            self._staged = None
            self._why = "seat_not_in_window"
            return None
        win = ReliefWindow(st.key, st)
        if st.remote and plan.cpu_experts:
            win.cpu_host_rows, win.cpu_mask = list(plan.cpu_host_rows or []), plan.cpu_mask
        if st.remote and plan.own_experts:
            win.own_mask = plan.own_mask
        win.peers = live
        return win

    def _pass_end(self, n_chunks: int) -> None:
        """The pass's last window was opened (or not): a pass of ``min_chunks`` sub-chunks or more without ONE relieved window is a loss somebody has to see."""
        _r, n, m, why = self._pass
        if m or not n:
            return
        k = why.most_common(1)[0][0] if why else "-"
        self.blind_passes[k] += 1
        c = self.blind_passes[k]
        if c == 1 or c % 64 == 0:
            logger.warning("%s NOT OPEN in a whole prefill pass: windows=%d sub_chunks=%d reason=%s passes_so_far=%d -- every seat computes its own experts (the one behind "
                           "the slow link too) and the host card streams every CPU-tier expert itself", MARK, n, n_chunks, ",".join(f"{a}:{b}" for a, b in why.most_common()), c)

    def pass_word(self) -> str:
        """``relief=<relieved>/<windows> relief_not=<reason:count> sit_out=<ranks>`` of the pass running, for FORMHP-PFOVERLAP. Where there are limits by the width, also why (``sit_why=`` narrow: nobody is
        relieved; middle: the slowest alone; loaded: the slowest alone, by what it would have had to compute and not by the rows; wide: all; compared: the other way for once; no_slot, host_cold, ...: all cannot, or
        shall not), ``sit_share=<a>%/<b>%`` the slowest card's part of the lookups as it was taken for and as it was, the limits the pass went by (the lower one = the rows from which on a pass with this part is sat
        out) and what a pass of its width and depth takes each way by the passes remembered, itself among them: ``sit_ms=everyone:<ms>(<passes>),slowest:<ms>(<passes>),all:<ms>(<passes>)``. ``cold_given=<n>`` in
        front = the experts of host RAM the partner cards computed in it, ``(alone)``: nobody was relieved of anything else."""
        _r, n, m, why = self._pass
        given = f"cold_given={self._given[1]}{'(alone)' if self._alone == _r else ''} " if self._given[0] == _r else ""
        told = " told=nobody" if self._nobody == _r else ""
        return f"{given}relief={m}/{n} relief_not={','.join(f'{a}:{b}' for a, b in why.most_common()) or '-'}{told} sit_out={self._sit}{self._limit_word}"

    def payloads(self, win: ReliefWindow, ids32: torch.Tensor, w32: torch.Tensor) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Any]:
        """``({peer: (ids, weights)}, the relieved lookups)`` of SOME rows of the window (a wavefront range's, or all of them): in a relieved seat's payload the
        relieved lookups carry weight 0 and a host-tier expert's id."""
        plan = win.staged.plan
        E = self.n_experts
        flat = ids32.reshape(-1)
        safe = flat.clamp(0, E - 1).long()
        valid = (flat >= 0) & (flat < E)
        wire: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        any_rl = None
        for p in win.peers:
            rl = (plan.masks[p].index_select(0, safe) & valid).view(ids32.shape)
            wire[p] = (torch.where(rl, plan.redirect_t.to(ids32.dtype), ids32).contiguous(),
                       torch.where(rl, plan.zero_w.to(w32.dtype), w32).contiguous())
            any_rl = rl if any_rl is None else (any_rl | rl)
        return wire, any_rl

    def fill(self, win: ReliefWindow, ids32: torch.Tensor, w32: torch.Tensor) -> None:
        """All rows of the window: the relieved seats' payloads and, in step 1, the host card's own inputs."""
        win.wire, any_rl = self.payloads(win, ids32, w32)
        if not win.staged.remote and any_rl is not None:    # step 1: the host card computes them itself
            plan, E = win.staged.plan, self.n_experts
            safe = ids32.reshape(-1).clamp(0, E - 1).long()
            win.slots = torch.where(any_rl, plan.lut.index_select(0, safe).view(ids32.shape), torch.full_like(ids32, -1)).to(torch.int32).contiguous()
            win.wf = torch.where(any_rl, w32.to(torch.float32), torch.zeros((), dtype=torch.float32, device=w32.device)).contiguous()

    def arm(self, win: ReliefWindow) -> None:
        """The first masked request of the window is about to go out: the owner cards compute their shares of it."""
        if win.staged.remote and not win.armed:
            if self._nobody == int(win.key[0]):         # (nothing is masked yet: the window runs unrelieved, by name)
                raise PfReliefError(f"{MARK}: window (round {int(win.key[0])}, layer {int(win.key[1])}) would hand experts over in a pass the partner cards were told hands nothing over")
            self.table.arm_row(int(win.key[1]), self._seq(win.key[0], win.key[1]))
            if int(win.key[1]) == 0:
                self._told = int(win.key[0])
        win.armed = True

    def withdraw(self, win: ReliefWindow, exc: BaseException) -> None:
        """Range A could not build its masked rows: nothing went out yet, the window runs as if it had never been opened."""
        self.note_open_failure(int(win.key[1]), exc)
        if win.staged.remote:
            self._drop_row(win.key)
        self._staged = None
        self.stats["wave_windows"] -= 1
        self.not_open["failed"] += 1
        rnd, n, m, why = self._pass
        why["failed"] += 1
        self._pass = (rnd, n, max(0, m - 1), why)

    def compute(self, win: ReliefWindow, h_wire: torch.Tensor, out: Optional[torch.Tensor] = None, *, stage_next: bool = True) -> torch.Tensor:
        """The relieved lookups of the window into ``out`` (fp32 [T, H]; None = a fresh zero partial). Queued behind the copies'
        event; then the next layer's records are staged. A failure here is a :class:`PfReliefError`: the requests went out masked."""
        t0 = time.perf_counter()
        st = win.staged
        if st.remote:
            # step 2: nothing to compute here -- the owner cards add the relieved lookups to their own partials; the next layer's row is written now, so
            # they copy its records one window early
            s = self.stats
            s["windows"] += 1
            s["remote_windows"] += 1
            s["experts"] += len(st.plan.experts)
            s["bytes"] += int(st.nbytes)
            s["missing"] += int(st.plan.missing)
            s["over"] += int(st.plan.over)
            if st.plan.cpu_experts:
                s["cpu_windows"] += 1
                s["cpu_experts"] += len(st.plan.cpu_experts)
                s["cpu_host"] += len(st.plan.cpu_host_rows or ())
                r = int(win.key[0])
                self._given = (r, len(st.plan.cpu_experts) + (self._given[1] if self._given[0] == r else 0))
                if self._alone == r:
                    s["alone_windows"] += 1
                    s["alone_experts"] += len(st.plan.cpu_experts)
            if st.plan.own_experts:
                s["own_windows"] += 1
                s["own_experts"] += len(st.plan.own_experts)
            if stage_next and self.enabled and win.key[1] + 1 < self.n_layers:
                try:
                    self._stage(win.key[0], win.key[1] + 1, st.cpu)
                except Exception as exc:  # noqa: BLE001 -- named at its own window (open stages again)
                    self._staged = None
                    self.note_open_failure(win.key[1] + 1, exc)
            s["compute_issue_ms"] += (time.perf_counter() - t0) * 1e3
            self._maybe_line()
            return out
        try:
            T, H = int(h_wire.shape[0]), int(h_wire.shape[1])
            if out is None:
                out = torch.zeros((T, H), dtype=torch.float32, device=h_wire.device)
            cur = torch.cuda.current_stream(self.device) if self.cuda else None
            if cur is not None and st.event is not None:
                cur.wait_event(st.event)
            blk = self.lander.block
            sub = self.sub_chunk_rows
            for s0 in range(0, T, sub):
                c = min(sub, T - s0)
                out[s0:s0 + c] += self.tier_fn(blk, h_wire[s0:s0 + c], win.slots[s0:s0 + c], win.wf[s0:s0 + c]).to(out.dtype)
            if cur is not None:
                ev = torch.cuda.Event()
                ev.record(cur)
                self._compute_ev = ev
        except Exception as exc:
            raise PfReliefError(f"{MARK}: window (round {win.key[0]}, layer {win.key[1]}): the relieved lookups of seats {list(win.peers)} "
                                f"could not be computed after their requests went out masked ({type(exc).__name__}: {exc})") from exc
        s = self.stats
        s["windows"] += 1
        s["experts"] += len(st.plan.experts)
        s["bytes"] += int(st.nbytes)
        s["missing"] += int(st.plan.missing)
        s["over"] += int(st.plan.over)
        s["compute_issue_ms"] += (time.perf_counter() - t0) * 1e3
        if stage_next and self.enabled and win.key[1] + 1 < self.n_layers:
            try:    # layer + 1's records cross the uplink while the card computes the dense part of layer + 1
                self._stage(win.key[0], win.key[1] + 1)
            except Exception as exc:  # noqa: BLE001 -- named at its own window (open stages again)
                self._staged = None
                self.note_open_failure(win.key[1] + 1, exc)
        self._maybe_line()
        return out

    def note_open_failure(self, layer: int, exc: BaseException) -> None:
        self.stats["open_failed"] += 1
        if self.stats["open_failed"] <= 3 or self.stats["open_failed"] % 256 == 0:
            logger.warning("%s layer %d not relieved in this window (%s: %s) -- the seats compute their experts; failures so far %d", MARK,
                           int(layer), type(exc).__name__, exc, self.stats["open_failed"])

    # -- the effect line ----------------------------------------------------------------------------------------------------------
    def _drain_timed(self) -> None:
        left: List[Tuple[Any, Any, int]] = []
        for a, b, n in self._timed:
            try:
                if b.query():
                    self.stats["copy_ms"] += float(a.elapsed_time(b))
                    self.stats["copy_bytes"] += int(n)
                else:
                    left.append((a, b, n))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        self._timed = left

    def line(self) -> str:
        self._drain_timed()
        s = self.stats
        gbs = (s["copy_bytes"] / 1e9) / (s["copy_ms"] / 1e3) if s["copy_ms"] > 0 else 0.0
        w = max(1, s["windows"])
        seats = ",".join(f"rank{p}:tier{c}:keep{k}" for p, (c, k) in sorted(self.seats.items()))
        return (f"{MARK} seats={seats} windows={s['windows']} experts={s['experts']} ({s['experts'] / w:.1f}/window) mib={s['bytes'] / (1 << 20):.0f} "
                f"copy_ms={s['copy_ms']:.1f} copy_gbs={gbs:.1f} issue_ms={s['issue_ms']:.1f} compute_issue_ms={s['compute_issue_ms']:.1f} "
                f"missing={s['missing']} over_wave={s['over']} ring={s['in_ring']}/{s['wanted']} wanted_reads={s.get('wanted_reads', 0)} restaged={s['restaged']} "
                f"small_skipped={s['small_skipped']} wave_windows={s['wave_windows']} not_open={','.join(f'{a}:{b}' for a, b in self.not_open.most_common()) or '-'} "
                f"open_failed={s['open_failed']} no_redirect={s['no_redirect']} "
                f"sat_out={s.get('sat_out', 0)} sat_part={s.get('sat_part', 0)} sit_not={','.join(f'{a}:{b}' for a, b in self.sit_not.most_common()) or '-'} "
                f"sit_reads={s.get('sit_reads', 0)}/{s.get('sit_read_ms', 0.0):.0f}ms "
                f"wave={self.wave} min_chunks={self.min_chunks} computed_by={'cards ' + ','.join(str(c) for c in self.ready_cards()) if self.remote else 'host'} "
                f"remote_windows={s['remote_windows']} no_peer_ready={s['no_peer_ready']} ack_wait_ms={s['ack_wait_ms']:.1f} "
                f"cpu_windows={s['cpu_windows']} cpu_experts={s['cpu_experts']} cpu_host={s['cpu_host']} cpu_wanted={s.get('cold_wanted', 0)} cpu_reads={s.get('cold_reads', 0)} "
                f"cold_alone={s['alone_passes']}/{s['alone_windows']}/{s['alone_experts']} "
                f"own_windows={s['own_windows']} own_experts={s['own_experts']} own_reads={s['own_reads']} own_lost={s['own_lost']} own_us_a_row={self._own_words()} (cpu_experts = CPU-tier experts the cards computed, cpu_host = "
                f"those the host's cold stream kept, cold_alone = passes / windows / experts of those in passes nobody was relieved in; experts = relieved experts streamed to the computing card(s); missing = their record "
                f"was not in the relief ring, over_wave = more than one block holds: both stay with the seat for that window; sat_part = those only the slower links' seats sat out; sat_out = passes the relieved seats took no part in; "
                f"{ENV}=off = no relief)")

    def _own_words(self) -> str:
        """The latest pass's kind and what a row took with each number of the host's own experts handed over."""
        key = self._own_pass[2]
        return "-" if key is None else f"[{self.own_share.words(key).replace(' ', '')}]"

    def _maybe_line(self) -> None:
        now = time.monotonic()
        if now - self._last_line >= LOG_EVERY_S:
            self._last_line = now
            logger.info("%s", self.line())


# ---------------------------------------------------------------------------------------------------------------------------------
# step 2: the partner card's side
# ---------------------------------------------------------------------------------------------------------------------------------
#: (369) formhp-pfrelief-phaseblock-1129: this process's partner executors -- a PF2b stage that is built on the card asks for their block back
_PEERS: List[Any] = []


def release_blocks(why: str = "a PF2b stage is built on this card") -> Tuple[int, float]:
    """(369) Every partner executor of this process gives its relief block back (:meth:`PfReliefPeer.release_block`). -> (blocks released, MiB).
    Called by the PF2b stage build (formhp_pf2b_stagesvc._build_real) before it takes its room; never raises."""
    n, mib = 0, 0.0
    for ref in list(_PEERS):
        rp = ref()
        if rp is None:
            with contextlib.suppress(ValueError):
                _PEERS.remove(ref)
            continue
        try:
            got = float(rp.release_block(why))
        except Exception as exc:  # noqa: BLE001 -- the block stays; the stage's own room check names what is missing
            logger.warning("%s PEER card=%s: the relief block could not be released (%s: %s)", MARK, getattr(rp, "card", "?"), type(exc).__name__, exc)
            continue
        if got > 0.0:
            n, mib = n + 1, mib + got
    return n, mib


class _PeerStaged:
    __slots__ = ("seq", "layer", "experts", "ring_slots", "event", "lut", "nbytes", "first")

    def __init__(self, seq: int, layer: int, experts: Tuple[int, ...], ring_slots: Tuple[int, ...], event: Any, lut: Any, nbytes: int, first: int = 0):
        self.seq, self.layer, self.experts, self.ring_slots = int(seq), int(layer), experts, ring_slots
        self.event, self.lut, self.nbytes, self.first = event, lut, int(nbytes), int(first)

    @property
    def end(self) -> int:
        """The slot behind this share's last one (it lies in ``[first, end)`` of the block)."""
        return self.first + len(self.experts)


class PfReliefPeer:
    """A Marlin partner card's share of the relieved experts (step 2): at chunk 0 of a prefill window it reads the layer's table row; when the row
    carries this window's stamp, the experts whose owner is this card are loaded from the shared relief ring over the card's own link into ONE
    block (inside the card's booked ``runtime: cold ring`` post) and their lookups are added to the card's partial of every sub-chunk. When the
    window's last chunk is queued, the next layer's row -- the host wrote it while this window ran -- is loaded ahead.

    qwen-uebertrag-1223 (q18): two shares lie in the block side by side when both fit (``FLLIPER_FORMHP_PF_RELIEF_TWO``, default 1). The next layer's is then loaded as soon as the host
    wrote its row, WHILE this window's sub-chunks are computed, not behind the last of them. Measured on the 3080s, 23.12.2026 (9a82c284cd, a 14 336-row pass, both V100s sitting out):
    820 - 950 of 1 750 ms of the card in the relieved experts, of which their compute is ~150 -- the rest is the stream waiting for 8 GB to land. Two shares that do not fit beside each
    other are loaded one after the other, as before.

    ``card`` = the board card index (1 + seat). Files and their attach are lazy (:meth:`tick` at a round boundary): the READY word in the table
    tells the host this card takes shares; until then the host assigns it none. A failure after the stamp matched raises (the host masked
    those lookups for their seat): never a silently short partial."""

    def __init__(self, card: int, device: Any, codec_fn: Callable[[int], Any], mailbox_path: str, *, layers_per_round: int, n_experts: int,
                 sub_chunk_rows: int = 2048, tier_fn: Any = None, lander: Any = None, slots: Optional[int] = None,
                 attach: Optional[Callable[[Dict[str, str]], Tuple[Any, Any]]] = None, small: Optional[Callable[[torch.Tensor, Any], torch.Tensor]] = None,
                 main_ring: Optional[Callable[[], Any]] = None, spare: Any = None):
        self.card = int(card)
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.cuda = self.device.type == "cuda"
        self.codec_fn = codec_fn
        self.paths = relief_paths(mailbox_path) if mailbox_path else {}
        self.layers_per_round, self.n_experts = int(layers_per_round), int(n_experts)
        self.sub_chunk_rows = max(1, int(sub_chunk_rows))
        self.tier_fn = tier_fn or _default_tier_fn
        self.slots = int(slots if slots is not None else peer_slots())
        self.lander = lander if lander is not None else MarlinLander(self.device, self.slots, spare)
        self._attach_fn = attach
        self._small = small
        #: step 3: ``main_ring()`` -> this card's EXISTING mapping of the host's shared Marlin ring (the buffer swap loader's pinned block) or None while it
        #: is not attached. Never a second registration: P2B115 both 3080s spent 13 s in this tick registering the 7 GiB relief ring AND
        #: the 10 GiB main ring again, the host waited for their partials and a V100 ran into its 10 s arrival deadline (the boot died in round 0)
        self._main_fn = main_ring
        self.table: Optional[ReliefTable] = None
        self.ring: Any = None            # uint8 tensor over the shared relief ring
        self.rings: Dict[int, Any] = {}  # ring id -> uint8 tensor (RING_RELIEF, and RING_MAIN when the host shares its Marlin form ring: step 3)
        self._ring_block: Any = None
        #: (369) the window this card is computing a share of (begin .. end_window): its block is not released under it
        self._open: Optional[Tuple[int, int]] = None
        import weakref

        _PEERS.append(weakref.ref(self))
        self._main_block: Any = None
        self._tick_t = 0.0
        self._failed = False
        self._staged: Optional[_PeerStaged] = None
        #: q18: the last reader of each share that may still be in the block: (first slot, slot behind the last, event) -- a landing waits for those it overwrites
        self._readers: List[Tuple[int, int, Any]] = []
        self._copy_stream: Any = None
        self._luts: Dict[int, Tuple[Tuple[int, ...], int, Any]] = {}
        self._last_line = 0.0
        self.stats: Dict[str, Any] = {"windows": 0, "experts": 0, "bytes": 0, "ahead": 0, "ahead_hits": 0, "beside": 0, "chunks": 0, "issue_ms": 0.0, "apply_ms": 0.0}
        #: {"load": [(begin, end, bytes) of a share's landing on the copy stream], "wait": [(before, behind the wait for it on the compute stream, experts)]} of the pass whose clock
        #: runs (formhp_peer_cardclock opens and reads it); None = nobody asks. ``_waited_for``: the share whose wait is taken already
        self.spans: Optional[Dict[str, List[Tuple[Any, Any, int]]]] = None
        self._waited_for: Any = None

    # -- attach ---------------------------------------------------------------------------------------------------------------
    def tick(self) -> bool:
        """A round boundary. True = attached. The production attach is :meth:`attach_at_boot` (the registration of a ring can take many seconds:
        never while the card serves); here only a stand-in ``attach`` (tests) is tried, once a second."""
        if self.table is not None:
            return True
        if self._attach_fn is None:
            return False
        now = time.monotonic()
        if self._failed or now - self._tick_t < 1.0:
            return False
        self._tick_t = now
        return self._try_attach()

    def attach_at_boot(self, wait_s: Optional[float] = None) -> bool:
        """The card's boot, before it serves a window: wait (bounded) for the host's shared table and rings, map and pin them, set READY. A host that
        never creates them (relief off there, no form file) costs the wait once; the card then takes no share for this boot."""
        if self.table is not None:
            return True
        if not self.paths:
            return False
        w = float(wait_s) if wait_s is not None else float(_env_int(ENV_ATTACH_WAIT_S, int(ATTACH_WAIT_S_DEFAULT)))
        t0 = time.monotonic()
        while not self._failed:
            if self._try_attach():
                return True
            if time.monotonic() - t0 >= w:
                break
            time.sleep(0.25)
        if not self._failed:
            logger.warning("%s PEER card=%d: the host's shared files did not appear within %.0f s of this card's boot (%s) -- it takes no share of the relieved "
                           "experts in this boot (%s)", MARK, self.card, w, self.paths.get("tab", "-"), ENV_ATTACH_WAIT_S)
        return False

    def _try_attach(self) -> bool:
        try:
            if self._attach_fn is not None:
                got = self._attach_fn(self.paths)
                if got is None:
                    return False
                table, ring = got[0], got[1]
                main = got[2] if len(got) > 2 else None
            else:
                if not os.path.exists(self.paths["tab"]):
                    return False
                from flliper.srt.layers.moe import formhp_formstore as FS

                table = ReliefTable.attach(self.paths["tab"])
                own_ring = int(table.ring_bytes) > 0     # (368) 0 = the host opened no relief ring: every entry names its MAIN ring
                if own_ring and not os.path.exists(self.paths["ring"]):
                    return False
                main = None
                t_reg = time.perf_counter()
                if int(table.main_bytes) > 0:       # step 3: the host's shared Marlin form ring (the CPU-tier experts come from it)
                    mb = self._main_fn() if self._main_fn is not None else None
                    if mb is None or mb is False:
                        if not os.path.exists(self.paths["main"]):
                            return False
                        from flliper.srt.layers.moe import formhp_bufswap_peer as _bsp

                        mb = _bsp._RING_BLOCKS.get(self.paths["main"])
                        if mb is None:      # this process's ONE mapping of the main ring: the buffer swap loader takes it from here
                            mb = FS.PinnedBlock.attach(self.paths["main"], int(table.main_bytes))
                            _bsp._RING_BLOCKS[self.paths["main"]] = mb
                    if int(getattr(mb, "nbytes", 0)) < int(table.main_bytes):
                        raise PfReliefError(f"{MARK}: this card's mapping of the main ring has {getattr(mb, 'nbytes', 0)} B, the table names {table.main_bytes}")
                    self._main_block = mb
                    main = mb.t
                ring = None
                if own_ring:
                    blk = FS.PinnedBlock.attach(self.paths["ring"], int(table.ring_bytes))
                    self._ring_block = blk
                    ring = blk.t
                self._attach_ms = (time.perf_counter() - t_reg) * 1e3
            if int(table.peer_slots) > self.slots:
                raise PfReliefError(f"{MARK}: the host plans {table.peer_slots} experts a layer for a partner card, this card's block has {self.slots}")
            if int(table.main_bytes) > 0 and main is None:
                raise PfReliefError(f"{MARK}: the table names the host's main ring ({table.main_bytes} B), this card could not map it")
            if ring is None and main is None:
                raise PfReliefError(f"{MARK}: the table names neither a relief ring nor the host's main ring: this card has nothing to load from")
            self.table, self.ring = table, ring
            self.rings = {} if ring is None else {RING_RELIEF: ring}     # (368) no relief ring: the entries carry RING_MAIN only
            if main is not None:
                self.rings[RING_MAIN] = main
            table.set_ready(self.card, 1)
            logger.info("%s PEER card=%d attached in %.0f ms: ring %s (%d MiB, pinned=%d), table %s (%d layers x %d), block %d slots, main ring %s -- this card takes its "
                        "share of the relieved experts of a prefill window (%s=0 = the host card computes them)", MARK, self.card, float(getattr(self, "_attach_ms", 0.0)),
                        self.paths.get("ring", "-"), int(table.ring_bytes) >> 20, int(getattr(self._ring_block, "pinned", 0)), self.paths.get("tab", "-"),
                        table.n_layers, table.wave, self.slots, f"mapped ({int(table.main_bytes) >> 20} MiB)" if main is not None else "not used", ENV_PEERS)
            return True
        except PfReliefError as exc:
            if "not finished" in str(exc):
                return False        # the host is still writing the header: the next look
            self._failed = True
            logger.warning("%s PEER card=%d not attached: %s -- the host assigns this card no relieved expert", MARK, self.card, exc)
            return False
        except Exception as exc:  # noqa: BLE001 -- named once; the READY word stays 0
            self._failed = True
            logger.warning("%s PEER card=%d not attached: %s: %s -- the host assigns this card no relieved expert", MARK, self.card, type(exc).__name__, exc)
            return False

    def _dev(self, t: torch.Tensor) -> torch.Tensor:
        if self._small is not None:
            return self._small(t, self.device)
        if not self.cuda:
            return t.to(self.device)
        from flliper.srt import formhp_blocking_sync as _bsync

        return _bsync.h2d_small(t, self.device)

    def _seq(self, round_no: int, layer: int) -> int:
        from flliper.srt.layers.moe.formhp_exchange import seq_of

        return int(seq_of(int(round_no), int(layer), self.layers_per_round))

    # -- staging ----------------------------------------------------------------------------------------------------------------
    def _place(self, n: int) -> Tuple[int, bool]:
        """q18: ``(first slot, beside)`` of a share of ``n`` experts: beside the latest one when the block has room there, else over it from slot 0 on."""
        last = self._staged
        if last is None:
            return 0, True
        half = int(getattr(self.lander, "half", 0) or 0)
        if half:                             # two halves, a share in each
            return (half if last.first < half else 0), True
        if n <= last.first:
            return 0, True
        if last.end + n <= self.slots:
            return last.end, True
        return 0, False

    def _stage(self, layer: int, seq: int, armed: bool = False, beside_only: bool = False) -> Optional[_PeerStaged]:
        """The row of (layer, seq) is read EVERY time (a few words): a share loaded ahead is used only when the row still names the same
        experts in the same ring slots -- the host writes a row again when the tier map moved between its early staging and the window.
        ``armed`` (the window itself): only a row the host armed -- its requests carry the masked payloads. ``beside_only`` (q18: the window before still
        has sub-chunks to compute): only into slots its share does not use, else nothing now."""
        rows = self.table.read_row(layer, seq, armed=armed)
        if rows is None:
            return None                      # not this window's stamp: the window is not relieved (or, for a look ahead, not written yet)
        mine = [(e, slot) for e, owner, slot in rows if owner == self.card]
        if not mine:
            return None
        if len(mine) > self.slots:
            raise PfReliefError(f"{MARK}: PEER card={self.card} layer {layer}: {len(mine)} experts assigned, the block holds {self.slots}")
        t0 = time.perf_counter()
        experts = tuple(int(e) for e, _s in mine)
        ring_slots = tuple(int(sl) for _e, sl in mine)
        st = self._staged
        if st is not None and st.seq == int(seq) and st.layer == int(layer) and st.experts == experts and st.ring_slots == ring_slots:
            return st
        first, beside = self._place(len(mine))
        if beside_only and not beside:
            return None
        codec = self.codec_fn(int(layer))
        fresh_ev = None
        if getattr(self.lander, "block", None) is None:
            if hasattr(self.lander, "share"):
                self.lander.share = int(self.table.peer_slots)          # no share is larger, so the block may be laid as two halves
            with _persistent():
                self.lander.ensure(codec)
            try:
                from flliper.srt import formhp_peer_vram as _pv

                _pv.note_standing(self._block_mib())          # qwen-uebertrag-1223: this round takes it for good -- no part of the price of a round
            except Exception:  # noqa: BLE001 -- a price figure
                pass
            self._book_block()
            if self.cuda:
                fresh_ev = torch.cuda.Event()
                fresh_ev.record(torch.cuda.current_stream(self.device))
        stride, nb = int(self.table.stride), int(self.table.rec_bytes)
        recs = []
        for _e, word in mine:
            ring = self.rings.get(int(word) >> RING_SHIFT)
            if ring is None:
                raise PfReliefError(f"{MARK}: PEER card={self.card} layer {layer}: an entry names ring {int(word) >> RING_SHIFT}, which this card has not mapped")
            slot = int(word) & ((1 << RING_SHIFT) - 1)
            recs.append(ring[slot * stride: slot * stride + nb])
        # (the exact scale pair of every record was checked by the host before it assigned the expert: no second read of the pinned bytes here)
        got = self._luts.get(int(layer))
        if got is not None and got[0] == experts and got[1] == first:
            lut = got[2]
        else:
            lt = torch.full((self.n_experts,), -1, dtype=torch.int32)
            at = first % int(self.lander.half) if getattr(self.lander, "half", 0) else first          # (the slot in the half this share lies in)
            lt[torch.tensor(experts, dtype=torch.long)] = torch.arange(at, at + len(experts), dtype=torch.int32)
            with _persistent():
                lut = self._dev(lt)
            self._luts[int(layer)] = (experts, first, lut)
        ev = t_a = None
        end = first + len(mine)
        over = [r for r in self._readers if r[0] < end and first < r[1]]
        if self.cuda:
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(device=self.device)
            cs = self._copy_stream
            with torch.cuda.stream(cs):
                if fresh_ev is not None:
                    cs.wait_event(fresh_ev)
                for _a, _b, r_ev in over:
                    if r_ev is not None:
                        cs.wait_event(r_ev)               # the last reader of the slots this share takes over
                timed = self.spans is not None            # this pass's clock (formhp_peer_cardclock) asks how long the loads take and whether the card waits for them
                if timed:
                    t_a = torch.cuda.Event(enable_timing=True)
                    t_a.record(cs)
                nbytes = self.lander.land(recs, codec, first) if first else self.lander.land(recs, codec)
                ev = torch.cuda.Event(enable_timing=timed)
                ev.record(cs)
                if timed:
                    self.spans["load"].append((t_a, ev, int(nbytes)))
        else:
            nbytes = self.lander.land(recs, codec, first) if first else self.lander.land(recs, codec)
        self._readers = [r for r in self._readers if r not in over]
        st = _PeerStaged(seq, layer, experts, ring_slots, ev, lut, nbytes, first)
        self._staged = st
        self.stats["issue_ms"] += (time.perf_counter() - t0) * 1e3
        return st

    # -- one window ---------------------------------------------------------------------------------------------------------------
    def may_share(self, round_no: int, n_chunks: int) -> bool:
        """qwen-uebertrag-1223 (q16): asked at the first request of a prefill round -- can this card have relieved experts to compute in it? A pass of several sub-chunks: yes (the host
        relieves from :data:`MIN_CHUNKS_DEFAULT` on) unless the host said that nobody has any (qwen-1226); one of a single sub-chunk only when the host armed its first layer (a control file may set
        ``min_chunks=1``)."""
        if self.table is None or self._failed or self.table.nobody(self._seq(round_no, 0)):
            return False
        return int(n_chunks) >= MIN_CHUNKS_DEFAULT or self.table.read_row(0, self._seq(round_no, 0), armed=True) is not None

    def begin(self, round_no: int, layer: int) -> Optional[_PeerStaged]:
        """Chunk 0 of a prefill window, after its request arrived: this card's staged share (loaded now unless the window before loaded it
        ahead), None = nothing of this window is this card's."""
        if self.table is None:
            return None
        seq = self._seq(round_no, layer)
        pre = self._staged is not None and self._staged.seq == seq
        st = self._stage(layer, seq, armed=True)
        if st is not None:
            self._open = (int(round_no), int(layer))
            self.table.ack_row(int(layer), seq, self.card)      # the host checks every owner's ACK at the window's close
            self.stats["windows"] += 1
            self.stats["experts"] += len(st.experts)
            self.stats["bytes"] += int(st.nbytes)
            self.stats["ahead_hits"] += 1 if pre else 0
        return st

    def apply(self, st: _PeerStaged, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """fp32 ``(rows, H)``: this card's relieved lookups of one request chunk."""
        t0 = time.perf_counter()
        E = self.n_experts
        flat = ids.reshape(-1)
        valid = (flat >= 0) & (flat < E)
        s = st.lut.index_select(0, flat.clamp(0, E - 1).long())
        s = torch.where(valid, s, torch.full_like(s, -1)).view(ids.shape).to(torch.int32).contiguous()
        wf = torch.where(s >= 0, w.to(torch.float32), torch.zeros((), dtype=torch.float32, device=w.device)).contiguous()
        cur = torch.cuda.current_stream(self.device) if self.cuda else None
        if cur is not None and st.event is not None:
            timed = self.spans is not None and self._waited_for is not st
            if timed:                                     # the window's first sub-chunk: does the card stand here until its share has landed
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(cur)
            cur.wait_event(st.event)
            if timed:
                b.record(cur)
                self.spans["wait"].append((a, b, len(st.experts)))
                self._waited_for = st
        y = self.tier_fn(self.lander.block_at(st.first)[0] if getattr(self.lander, "half", 0) else self.lander.block, h, s, wf).to(torch.float32)
        ev = None
        if cur is not None:
            ev = torch.cuda.Event()
            ev.record(cur)
        self._readers = [r for r in self._readers if (r[0], r[1]) != (st.first, st.end)] + [(st.first, st.end, ev)]
        self.stats["chunks"] += 1
        self._look_ahead(st)
        self.stats["apply_ms"] += (time.perf_counter() - t0) * 1e3
        return y

    def _look_ahead(self, st: _PeerStaged) -> None:
        """q18: behind a sub-chunk of the window that is open -- the next layer's share beside this one, as soon as the host wrote its row (it does while its own part of this window runs)."""
        if self._open is None or self._staged is not st or not two_shares_on():
            return
        round_no, layer = self._open
        if layer + 1 < self.layers_per_round and self._stage(layer + 1, self._seq(round_no, layer + 1), beside_only=True) is not None:
            self.stats["ahead"] += 1
            self.stats["beside"] += 1

    def end_window(self, round_no: int, layer: int) -> None:
        """The window's last chunk is queued: load the next layer's share ahead when the host already wrote its row (it does so while this
        window runs). A row that is not there yet is simply loaded at its own chunk 0."""
        self._open = None
        if self.table is None or int(layer) + 1 >= self.layers_per_round:
            self._maybe_line()
            return
        try:
            seq = self._seq(round_no, int(layer) + 1)
            had = self._staged is not None and self._staged.seq == seq            # q18: loaded beside this window's share already
            if self._stage(int(layer) + 1, seq) is not None and not had:
                self.stats["ahead"] += 1
        except PfReliefError:
            raise
        self._maybe_line()

    def _book_block(self) -> None:
        """q18: the block in the card's ledger under its own name, out of the cold ring post that holds its room (a model with its own relief post books none: nothing moves). Its part in the
        exchange window is the window's (``dispatch buffer``): named in the line, counted there."""
        own, lander = self._block_mib(), self.lander
        idle = getattr(lander, "in_spare", ())
        laid = lander.laid_bytes() / float(1 << 20) if hasattr(lander, "laid_bytes") else 0.0
        moved = "-"
        try:
            from flliper.srt import formhp_plan as _fp
            from flliper.srt import formhp_vram_ledger as _vl

            led = _vl.current()
            cold = None if led is None else led.entries.get(COLD_RING_ITEM)
            if cold is not None and own > 0.0:
                self._cold_post = (float(cold.mib), cold.phase, cold.source)
                led.book(COLD_RING_ITEM, max(0.0, float(cold.mib) - own), cold.phase, cold.source)
                led.book(_fp.PEER_RELIEF_ITEM, own, "serve", f"measured: {self.slots} slots, {','.join(idle) or 'no field'} in the idle part of the exchange window")
                moved = f"{COLD_RING_ITEM} {float(cold.mib):.0f} -> {max(0.0, float(cold.mib) - own):.0f} MiB"
        except Exception as exc:  # noqa: BLE001 -- a booking figure
            moved = f"not booked ({type(exc).__name__}: {exc})"
        spare = getattr(lander, "spare", None)
        logger.info("%s PEER card=%d BLOCK %d slots%s: %.0f MiB of the card's free memory (ledger: %s) + %.0f MiB (%s) in the idle part of its exchange window (%.0f MiB of it lie behind the last request "
                    "slot, a guard page at either end)", MARK, self.card, self.slots, " in two halves" if getattr(lander, "half", 0) else "", own, moved, laid, ",".join(idle) or "-", 0.0 if spare is None else int(spare.numel()) / float(1 << 20))

    def _unbook_block(self) -> None:
        """The block went back (:meth:`release_block`): so does its room in the post it came out of."""
        post, self._cold_post = getattr(self, "_cold_post", None), None
        if post is None:
            return
        try:
            from flliper.srt import formhp_plan as _fp
            from flliper.srt import formhp_vram_ledger as _vl

            led = _vl.current()
            if led is not None:
                led.release(_fp.PEER_RELIEF_ITEM)
                led.book(COLD_RING_ITEM, *post)
        except Exception as exc:  # noqa: BLE001 -- a booking figure
            logger.warning("%s PEER card=%d: the block's post did not go back (%s: %s)", MARK, self.card, type(exc).__name__, exc)

    def _look_at_guard(self) -> None:
        """Somebody wrote past his part of the exchange window, up to where this card's relieved experts lie: said aloud, and the block leaves the window for good."""
        guard = getattr(self.lander, "guard", None)
        n = int(guard()) if guard is not None and self.lander.block is not None else 0
        if not n:
            return
        logger.error("%s PEER card=%d GUARD: %d bytes beside the relieved experts in this card's exchange window were overwritten -- a put past the request slots or in front of the control tail. "
                     "The prompt passes of the last %.0f s may hold a damaged expert; the block now goes to the card's own memory", MARK, self.card, n, 2 * LOG_EVERY_S)
        self.stats["guard"] = int(self.stats.get("guard", 0)) + n
        self.release_block("its guard page in the exchange window was overwritten")
        self.lander.spare = None

    def _block_mib(self) -> float:
        """The MiB the block's tensors take from the card's free memory (0.0 without a block); a field that lies in the idle part of the exchange window takes none."""
        if hasattr(self.lander, "own_bytes"):
            return self.lander.own_bytes() / float(1 << 20)
        blk, idle = getattr(self.lander, "block", None), getattr(self.lander, "in_spare", ())
        return sum(int(v.numel()) * int(v.element_size()) for f, v in (vars(blk).items() if hasattr(blk, "__dict__") else ()) if torch.is_tensor(v) and f not in idle) / float(1 << 20)

    def release_block(self, why: str = "") -> float:
        """(369) formhp-pfrelief-phaseblock-1129: this card's relief block goes back to the driver -- the next relieved window lands into a new one.

        Rule 14.11.: an
        OOM is an allocation nobody booked for that moment. Z1E14 (a90047b8b1) 29.11.: the block of 96 experts (253 MiB) a 3080 took at its first relieved
        window stayed while a PF2b stage was built on the card -- "VRAMBOSS KONTO card=1 pf2b episode 1 gebucht: ... frei=679" (Z1E13 without the relief:
        frei=1005) "FORMHP-VRAMLEDGER OOM rank=1 card=1 role=peer tried 642 MiB with 505 MiB free (torch allocated 20055)" twice on each 3080
        in the first block of the first stage pass.

        Not while this card computes a share (``begin`` .. ``end_window``): then nothing goes and 0 comes back (counted ``block_busy``). A share loaded
        AHEAD for a window that has not begun goes with the block; that window lands it again. -> MiB released (0.0 = there was no block)."""
        blk = getattr(self.lander, "block", None)
        if blk is None:
            return 0.0
        if self._open is not None:
            self.stats["block_busy"] = int(self.stats.get("block_busy", 0)) + 1
            return 0.0
        mib = self._block_mib()
        if self.cuda:
            try:
                if self._copy_stream is not None:
                    self._copy_stream.synchronize()            # a landing still writing into the block
                for _a, _b, r_ev in self._readers:
                    if r_ev is not None:
                        r_ev.synchronize()                     # the block's last readers
            except Exception as exc:  # noqa: BLE001 -- named; without the two waits the block stays
                logger.warning("%s PEER card=%d: the block's streams could not be waited for (%s: %s) -- the block stays", MARK, self.card, type(exc).__name__, exc)
                return 0.0
        self._staged = None
        self._luts.clear()
        self._readers = []
        self.lander.block = None
        self._unbook_block()
        if hasattr(self.lander, "drop"):
            self.lander.drop()
        elif hasattr(self.lander, "plan"):
            self.lander.plan = None
        del blk
        freed = -1.0
        if self.cuda:
            import gc

            gc.collect()
            try:
                r0 = int(torch.cuda.memory_reserved(self.device))
                torch.cuda.empty_cache()
                freed = max(0, r0 - int(torch.cuda.memory_reserved(self.device))) / float(1 << 20)
            except Exception as exc:  # noqa: BLE001 -- the block is free inside the allocator all the same
                logger.warning("%s PEER card=%d: empty_cache behind the block's release raised %s: %s", MARK, self.card, type(exc).__name__, exc)
        self.stats["block_released"] = n = int(self.stats.get("block_released", 0)) + 1
        if n <= 8 or (n & (n - 1)) == 0:
            logger.info("%s PEER card=%d: the relief block (%d slots, %.0f MiB) is released -- %s; %s back to the driver; the next relieved window lands "
                        "into a new block (n=%d; formhp-pfrelief-phaseblock-1129)", MARK, self.card, self.slots, mib, why or "-",
                        "? MiB" if freed < 0 else f"{freed:.0f} MiB", n)
        return max(mib, 1e-6)

    def line(self) -> str:
        s = self.stats
        w = max(1, s["windows"])
        return (f"{MARK} PEER card={self.card} windows={s['windows']} experts={s['experts']} ({s['experts'] / w:.1f}/window) mib={s['bytes'] / (1 << 20):.0f} "
                f"chunks={s['chunks']} ahead={s['ahead']} ahead_hits={s['ahead_hits']} beside={s['beside']} issue_ms={s['issue_ms']:.1f} apply_ms={s['apply_ms']:.1f} slots={self.slots} "
                "(this card's share of the relieved experts: loaded from the shared relief ring over its own link, added to its partial; beside = shares loaded while the window before was "
                "still computed)")

    def _maybe_line(self) -> None:
        now = time.monotonic()
        if self.stats["windows"] and now - self._last_line >= LOG_EVERY_S:
            self._last_line = now
            logger.info("%s", self.line())
            self._look_at_guard()
