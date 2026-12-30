# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-auxpieces-1123: the DFLASH features of a WIDE stage pass, handed to the draft worker PIECE BY PIECE.

Why (Z1C02 79a383a9e9, 23.11., the first stage pass wider than the scheduler's chunk: 45 813 rows as pieces [8, 8, 7]): the 5090 computed
all three pieces, then "FORMHP-VRAMLEDGER OOM rank=0 ... tried 1120 MiB with 143 MiB free". 1120 MiB = 45 813 rows x 5 capture layers x 2560 x bf16: the
logits processor's ``torch.cat(aux_hidden_states, dim=-1)`` (layers/logits_processor.py ``_get_hidden_states_to_store``, capture mode FULL). Before it the
pass's END had already built the same bytes twice more -- the per-block captures (``_PassRunner.aux``) and one [T, H] per capture layer
(``formhp_pf2b_exec._final_logits``) -- plus ``full`` [T, H]: ~3 x 25.6 KB a row, unbooked, growing with the pass's width.

And the consumer cannot take a wide pass in one call anyway: the draft's window pool is sized for ONE scheduler chunk a forward ("32897 draft slots = 1 +
chunk 16384 + max_running 8 x (W 2048 + block 8)", speculative/dflash_solo_pool.py) -- every row a forward writes is protected for that forward's round
(``DraftKVSlotMapper._reclaim``: "DFLASH small solo pool exhausted" when the untouched slots do not cover the shortfall). 45 813 rows in one append would
have died there had the memory held.

What the consumer does with the features (speculative/dflash_worker_v2.py ``prefill_after_target`` -> ``_append_target_hidden_to_draft_kv_by_loc``): project
every prompt row, per draft layer K/V (norm, RoPE by the row's position), write at the row's draft slot. Every step is PER ROW -- a pass's rows can be
written in any partition, piece by piece, each piece one mapper round (``begin_round``) exactly like the consecutive 16k chunks of today's path.

So: a wide pass's captures go into :class:`AuxPieces` as they are produced (the host's own capture layers at the capture call, a stage card's at the
collect), by default PARKED in pinned system RAM (one async D2H per block and layer on the stream that produced it; the card keeps nothing), and the worker
takes one piece at a time: [rows of the piece, layers x H] straight into its concat layout -- the forward's end holds ONE piece's features, like a 16k
forward of today's path, whatever the pass's width. System RAM while the pass runs: 25.6 KB a row (1.2 GiB at 49 152 rows), the episode's.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-AUXPIECES"
ON_ENV = "FLLIPER_FORMHP_PF2B_AUX_PIECES"
PARK_ENV = "FLLIPER_FORMHP_PF2B_AUX_PARK"

__all__ = ["MARK", "ON_ENV", "PARK_ENV", "on", "park_on", "AuxPark", "AuxPieces", "is_pieces", "row_bytes"]


def _flag(name: str, default: str = "1") -> bool:
    return str(os.environ.get(name, default) or default).strip().lower() not in ("0", "false", "no", "off")


def on() -> bool:
    """FLLIPER_FORMHP_PF2B_AUX_PIECES (default ON): a stage pass of several pieces hands its DFLASH features piece by piece (0 = one [T, layers x H] tensor
    at the pass's end, the form before -- a pass wider than the scheduler's chunk then does not fit the card and not the draft's window pool)."""
    return _flag(ON_ENV)


def park_on() -> bool:
    """FLLIPER_FORMHP_PF2B_AUX_PARK (default ON): the captures of a wide pass wait in pinned system RAM, not on the card (0 = they stay on the card until
    the worker takes their piece: 25.6 KB a row at the pass's end)."""
    return _flag(PARK_ENV)


PARK_KEEP_ENV = "FLLIPER_FORMHP_PF2B_AUX_PARK_KEEP"
#: the rows the kept buffer is made for at once (0, the default = as wide as the widest pass so far asked: it grows, it is never given back).
#: (142b) Z1C56 (e53b5541c6): made for the widest pass a GO carries (40 blocks = 81 920 rows = 2000 MiB) at the boot's first
#: stage pass -- "parking buffer in system RAM: 5 layers x 81920 rows x 2560 = 2000 MiB pinned=1" -- and the boot's first episode of several
#: pieces lost its OTHER page-locked allocation: "dense release not done: AcceleratorError: CUDA error: out of memory", the pass aborted 3 s
#: later with the same error (Z1C52, 1200 MiB an episode, ran seven such episodes). The host has no 800 MiB of page-locked memory to spare.
PARK_KEEP_ROWS_ENV = "FLLIPER_FORMHP_PF2B_AUX_PARK_KEEP_ROWS"
PARK_KEEP_ROWS_DEFAULT = 0
_KEPT: List[Any] = [None]


def park_keep_on() -> bool:
    """formhp-pf2b-parkkeep-1124 (142), default on: ONE parking buffer for the whole boot, pinned once (0 = one per episode, as before)."""
    return str(os.environ.get(PARK_KEEP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def park_keep_rows() -> int:
    try:
        return max(0, int(float(os.environ.get(PARK_KEEP_ROWS_ENV, PARK_KEEP_ROWS_DEFAULT) or PARK_KEEP_ROWS_DEFAULT)))
    except ValueError:
        return PARK_KEEP_ROWS_DEFAULT


def park_of(run: Any) -> "AuxPark":
    """The parking buffer ``run``'s episode works with. (142) With the keep (default): the PROCESS's one -- made at the boot's first stage pass for
    the widest pass a GO can carry and never given back, so no later episode asks the driver for page-locked memory again.

    Z1C54 (29111fc0e9), the host at 2.7 GiB available and 36 GiB in swap: every episode of a long request "the parking
    buffer of 1200 / 2000 MiB could not be PINNED (AcceleratorError: CUDA error: out of memory" and ran on the unpinned one ((140): no abort,
    no narrow passes) -- with synchronous pageable copies of 1.2-2.0 GiB a pass: episodes 3681-4065 tok/s where the pinned ones made
    5218-5460, the requests 38.0-41.1 s (124 801 tokens; today's path on the same image 30.8-31.2 s), 43.1-45.6 s (142 458; 34.9-35.7),
    60.8 s (206 478; 52.2-53.4). The first episodes of the same boot HAD their pinned buffer ("parked=1 ... pinned=1") -- it was
    given back to the driver at each episode's end. Without the keep: the run's own, gone with its episode."""
    if park_keep_on():
        if _KEPT[0] is None:
            _KEPT[0] = AuxPark()
            _KEPT[0].kept = True
        return _KEPT[0]
    park = getattr(run, "_aux_park", None)
    if park is None:
        park = run._aux_park = AuxPark()
    return park


def reset_for_tests() -> None:
    _WINDOW["w"] = 0
    _KEPT[0] = None
    try:
        del _RETIRED[:]
    except NameError:
        pass


PARK_UNPINNED_ENV = "FLLIPER_FORMHP_PF2B_AUX_PARK_UNPINNED"


def unpinned_fallback_on() -> bool:
    """(140) default on: a parking buffer that cannot be pinned is taken unpinned (0 = the captures stay on the card, as before)."""
    return str(os.environ.get(PARK_UNPINNED_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def is_pieces(obj: Any) -> bool:
    return bool(getattr(obj, "is_aux_pieces", False))


def row_bytes(n_layers: int, hidden: int, dtype: Any = torch.bfloat16) -> int:
    """The bytes ONE pass row's features take (all capture layers)."""
    return int(n_layers) * int(hidden) * int(torch.empty((), dtype=dtype).element_size())


#: (142) how often a kept buffer that came unpinned asks for page-locked memory again (one try per ask)
PIN_RETRIES = 8


#: formhp-pf2b-parkexact-1127 (287): the parking buffer is ONE page-locked mapping of exactly its size (default on; 0 = torch's pinned
#: allocator, which rounds it up to a power of two, as before)
PARK_EXACT_ENV = "FLLIPER_FORMHP_PF2B_AUX_PARK_EXACT"
#: blocks a wider buffer replaced (or an episode's park gave up): [(block, the event behind the last read out of it)] -- unregistered and
#: unmapped at a LATER ask, never at the replacement itself (a copy of the pass before may still be queued on some stream)
_RETIRED: List[Tuple[Any, Any]] = []
EXACT_STATS: Dict[str, float] = {"made": 0, "refused": 0, "released": 0, "mib": 0.0}


#: formhp-pf2b-parkgrow-1129 (337): a parking buffer that must grow is made for the widest pass a GO carries (default on; 0 = exactly the
#: asking pass's rows, as before -- one more mapping at every wider pass)
PARK_GROW_CAP_ENV = "FLLIPER_FORMHP_PF2B_AUX_PARK_GROW_CAP"


#: (337)/(339) the blocks the growth of :func:`park_cap_rows` goes to at once
PARK_CAP_BLOCKS = 64


#: formhp-pf2b-parkstep-1129 (341): past ``PARK_CAP_BLOCKS`` a growing buffer goes up in steps of this many blocks (4 x 2048 rows = 200 MiB at 5 layers
#: x 2560) -- see :func:`park_step_rows`
PARK_STEP_BLOCKS = 4


#: formhp-pf2b-auxtail-1129 (344): only the END of a pass is kept for the draft worker -- the last ``TAIL_ROWS`` rows of every request of the forward, in
#: whole blocks. 0 = every row, as before. See :func:`tail_rows`.
TAIL_ENV = "FLLIPER_FORMHP_PF2B_AUX_TAIL_ROWS"
TAIL_ROWS = 16384
#: the draft worker's word (dflash_worker_v2._maybe_init_solo_small_pool): W > 0 = its pool is the WINDOW pool (a request keeps its last W rows); 0 =
#: unknown or a pool that mirrors every row (full-context DFLASH) -- then every row is kept, whatever the switch says
_WINDOW: Dict[str, int] = {"w": 0}


def note_window_pool(on: Any, window: Any) -> int:
    """(344) The draft worker tells what its pool keeps: ``on`` + the window W (rows a request's decode reads). -> the noted W (0 = every row is needed)."""
    try:
        _WINDOW["w"] = max(0, int(window)) if bool(on) else 0
    except (TypeError, ValueError):
        _WINDOW["w"] = 0
    return int(_WINDOW["w"])


def tail_rows() -> int:
    """formhp-pf2b-auxtail-1129 (344): the rows at a request's end of a pass whose DFLASH features are kept (default ``TAIL_ROWS`` = one scheduler chunk).

    The draft's window pool holds ONE scheduler chunk a round beside the running requests' windows ("32897 draft slots = 1 + chunk 16384 + max_running 8 x
    (W 2048 + block 8)", speculative/dflash_solo_pool) and a request's decode reads its last W rows ("ctx cap 2048"). A stage pass of 202 368 rows wrote
    ALL its rows through that pool, piece by piece -- Z1D96 (267aca133f) 29.11.: "AUXPIECES pieces=9 rows=202368 layers=5 parked=1 puts=495
    parked_mib=4940" and right behind it "DFLASH small solo pool: LRU reclaim of 20352 draft slots (event #32 ...)": every piece's write threw the piece
    before it out again; what stood at the end were the last ~30 000 rows. For that the pass page-locked 25.6 KB a row in system RAM -- "parking buffer in
    system RAM: 5 layers x 212992 rows x 2560 = 5200 MiB pinned=1" (Z1D97) on a host with 0.3-4.0 GiB available and 38 GiB in swap -- copied 5 GiB card ->
    RAM beside the stream and RAM -> card at its end, and projected 202 368 rows. Today's path leaves the same pool the rows of its LAST forward (at most
    one chunk). So: the blocks that hold one of the last TAIL_ROWS rows of a request are parked and written (8-9 blocks = 400-450 MiB), the others are
    not captured at all -- for the draft the same as rows the pool's reclaim took (a hole is a state the window pool knows). 0 = every row, as before."""
    w = int(_WINDOW.get("w", 0) or 0)
    if w <= 0:
        return 0                      # no window pool noted: the draft may read every row
    raw = str(os.environ.get(TAIL_ENV, "") or "").strip()
    try:
        t = max(0, int(float(raw))) if raw else TAIL_ROWS
    except ValueError:
        t = TAIL_ROWS
    return max(t, w) if t > 0 else 0  # never less than the window itself


def tail_keep(desc: Sequence[Sequence[Tuple[int, int, Any]]], req_rows: Optional[Sequence[int]], tail: int) -> Optional[set]:
    """(344) The block seqs of a pass whose captures are kept: every block that holds one of the last ``tail`` rows of a request. ``desc`` = the pieces as
    :class:`AuxPieces` takes them, ``req_rows`` = the rows of each request of the forward in the forward's row order (``extend_seq_lens_cpu``). None =
    every block (the switch off, the requests' rows unknown, or home rows outside them -- then nothing is dropped)."""
    if int(tail) <= 0 or not req_rows:
        return None
    total = int(sum(int(n) for n in req_rows))
    if total <= 0:
        return None
    keep_row = torch.zeros(total, dtype=torch.bool)
    o = 0
    for n in req_rows:
        n = int(n)
        keep_row[max(o, o + n - int(tail)):o + n] = True
        o += n
    out: set = set()
    for piece in desc:
        for seq, n, home in piece:
            h = torch.as_tensor(home, dtype=torch.int64).reshape(-1)
            if int(h.numel()) == 0:
                continue
            if int(h.min()) < 0 or int(h.max()) >= total:
                return None
            if bool(keep_row[h].any()):
                out.add(int(seq))
    return out


def park_grow_cap_on() -> bool:
    return str(os.environ.get(PARK_GROW_CAP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def park_cap_rows() -> int:
    """formhp-pf2b-parkgrow-1129 (337): the rows a growing buffer is made for at once -- ``PARK_CAP_BLOCKS`` blocks of the READY episode's width (never
    more than ONE GO carries: formhp_pf2b_hostroom.go_blocks_max / live_width; 64 x 2048 = 131 072 rows = 3200 MiB at 5 layers x 2560); 0 = no READY
    episode (no cap known).

    The kept buffer grows with the widest pass asked so far, each time as a NEW page-locked mapping of exactly that pass while the one it replaces
    stays mapped until a later ask ((287)). Z1D94 (36d50f1f2d) 29.11., one boot: "parking buffer in system RAM: 5 layers x 67968 rows x 2560 = 1659
    MiB ... allocation #1" (warm-up), "x 120640 rows ... = 2945 MiB ... allocation #2" (the first 125k request: 26.4 s, the next ones 25.1 / 24.9),
    "x 122880 rows ... = 3000 MiB ... allocation #3" -- the first 206k request, two blocks wider: READY, the GO,
    "PFPAUSE ... rows=122880 ... queue_ms" 15.31 s after the request against 4.2-4.8 s, the request 50.4 s against 40.8. The host: "Mem: 128712
    total, 125336 used, 3376 available; Swap 38004 used" -- 3000 MiB page-locked beside the 2945 still mapped. Every boot of the night shows the
    step at the first request of a new width (the first 125k +1.3-1.9 s, the first 206k +1.5-10 s). The first allocation of a boot stays exactly
    its pass ((142b): the widest at the boot's first stage pass cost that episode its other page-locked allocation); the FIRST growth goes to
    the cap at once -- 200-255 MiB more page-locked memory than the widest pass so far, and no third mapping."""
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        w = int(_hr.live_width())
        # (339) a GO carries up to 128 blocks now (6400 MiB of captures): the growth goes to the width the requests up to ~135k tokens need
        # (PARK_CAP_BLOCKS = 64 blocks = 3200 MiB) -- a wider pass asks exactly its rows (4941 MiB at 99 blocks), its predecessor released first
        blocks = min(int(_hr.go_blocks_max()), PARK_CAP_BLOCKS)
        t = tail_rows()
        if t > 0 and w > 0:
            blocks = min(blocks, -(-t // w) + 1)      # (344) the tail of a pass: its blocks + the one the cut falls into (9 blocks = 450 MiB at 16384 / 2048)
        return blocks * w if w > 0 else 0
    except Exception:  # noqa: BLE001 -- no episode / no hostroom: exactly the asking pass, as before
        return 0


def park_step_rows(rows: int) -> int:
    """formhp-pf2b-parkstep-1129 (341): the rows a buffer that has to grow PAST the cap of :func:`park_cap_rows` is made for -- the asking pass rounded
    up to ``PARK_STEP_BLOCKS`` blocks of the READY episode's width, never more than one GO carries; ``rows`` itself without an episode.

    Z1D96 (267aca133f) 29.11., the first boot whose 206k requests run as ONE pass of 99 blocks ((339)): "parking buffer in system RAM: 5
    layers x 202304 rows x 2560 = 4939 MiB pinned=1 (the episode's; allocation #3)", "x 202368 rows ... = 4940 MiB ... allocation #4" --
     the SAME prompt, 64 rows more in the pass -- and "x 203776 rows ... = 4975 MiB ... allocation #5" (the needle chain's 207 920
    tokens): three page-locked mappings of 4.9 GiB for 0.7 % more rows. Each one stands between READY and the GO: those three requests took 38.4 /
    38.5 / 39.3 s, the three whose buffer stood 36.6 / 36.2 / 35.9 s. (339) had left "a wider pass asks exactly its rows". One step = 200 MiB more
    page-locked memory at most (204 800 rows = 5000 MiB for all three)."""
    r = int(rows)
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        w = int(_hr.live_width())
        if w <= 0 or r <= 0:
            return r
        step = PARK_STEP_BLOCKS * w
        return max(r, min(-(-r // step) * step, int(_hr.go_blocks_max()) * w))
    except Exception:  # noqa: BLE001 -- no episode / no hostroom: exactly the asking pass
        return r


def park_exact_on() -> bool:
    return str(os.environ.get(PARK_EXACT_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _exact_block(nbytes: int) -> Any:
    """One anonymous mapping of ``nbytes`` registered with CUDA (formhp_formstore.PinnedBlock: the form ring's kind). Tests replace this."""
    from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

    return PinnedBlock(int(nbytes))


def reap_retired() -> int:
    """(287) The blocks retired at an EARLIER ask whose last read has passed go back to the host now. -> blocks released. Never raises."""
    n = 0
    keep: List[Tuple[Any, Any]] = []
    for blk, ev in list(_RETIRED):
        try:
            if ev is not None and not ev.query():
                keep.append((blk, ev))
                continue
        except Exception:  # noqa: BLE001 -- an event that cannot be asked: the block goes at the next ask's turn
            pass
        try:
            blk.release()
            EXACT_STATS["released"] += 1
            n += 1
        except Exception as exc:  # noqa: BLE001 -- named; the mapping stays (host RAM, not a wrong byte)
            logger.warning("%s a retired parking block could not be released (%s: %s)", MARK, type(exc).__name__, str(exc)[:120])
    _RETIRED[:] = keep
    return n


def _is_pinned(t: Any) -> bool:
    """(279) did the pinned allocation give a page-locked buffer? False only where the gate answered an exhausted pinned pool with pageable
    memory (formhp_pin_fallback.was_fallback); anything else is what the caller asked for, as before."""
    try:
        from flliper.srt.formhp_pin_fallback import was_fallback

        return not was_fallback(t)
    except Exception:  # noqa: BLE001
        return True


class AuxPark:
    """The episode's parking buffer in system RAM: [layers, rows, H], pinned when the pass's device is a card (so every copy in and out is asynchronous).
    One per episode (the run keeps it), grown to the widest pass; gone with the episode."""

    def __init__(self) -> None:
        self.buf: Optional[torch.Tensor] = None
        self.pinned = False
        self.allocs = 0
        self.why = ""
        #: (142) the process's kept buffer (:func:`park_of`): made for :func:`park_keep_rows` at once, an unpinned one tries to pin again
        self.kept = False
        self._pin_tries = 0
        #: the event after the LAST read out of the buffer (a piece's copy onto the card, asynchronous): the next pass's first parking copy on any stream
        #: waits for it -- the buffer is reused pass after pass, and a read may be queued on another stream than the next write
        self.read_ev: Any = None

    def ensure(self, n_layers: int, rows: int, hidden: int, dtype: Any, device: Any) -> Optional[torch.Tensor]:
        """A buffer of at least [n_layers, rows, hidden]; None (named in ``why``) when it cannot be had -- the captures then stay on the card."""
        reap_retired()          # (287) the blocks an earlier ask replaced: their last copies have long passed
        b = self.buf
        pin = getattr(device, "type", str(device)) == "cuda"
        if self.kept:
            rows = max(int(rows), park_keep_rows())          # (142) made once for the widest pass: it never has to grow
        fits = b is not None and b.dtype == dtype and int(b.shape[0]) == int(n_layers) and int(b.shape[2]) == int(hidden) and int(b.shape[1]) >= int(rows)
        if fits and (self.pinned or not pin or not self.kept or self._pin_tries >= PIN_RETRIES):
            return b
        if fits:
            # (142) the kept buffer is unpinned (the boot's first ask found no page-locked memory): ONE more try per ask, a few times; it stays
            # the buffer when the try fails
            self._pin_tries += 1
            try:
                from flliper.srt.formhp_capture_gate import gated_pin_if

                nb = gated_pin_if(True, torch.empty, tuple(b.shape), dtype=dtype, what="pf2b.auxpieces.park")
            except Exception:  # noqa: BLE001 -- still none: the unpinned one goes on
                return b
            if not _is_pinned(nb):           # (279) the gate answered the exhausted pool with pageable memory: the kept one goes on
                return b
            self.buf, self.pinned = nb, True
            self.allocs += 1
            logger.info("%s the kept parking buffer of %d MiB is PINNED now (try %d; it was unpinned since the boot's first ask)", MARK,
                        (nb.numel() * nb.element_size()) >> 20, self._pin_tries)
            return nb
        grown_to_cap = False
        grown_step = 0
        if b is not None and park_grow_cap_on():
            # formhp-pf2b-parkgrow-1129 (337): a buffer that has to GROW grows ONCE -- to the widest pass a GO carries -- and the block it replaces
            # goes back to the host BEFORE its successor is page-locked (when the last read out of it has passed). See :func:`park_cap_rows`.
            cap = park_cap_rows()
            if cap > int(rows):
                rows, grown_to_cap = int(cap), True
            elif cap > 0:
                # (341) past the cap: in steps -- a pass 64 rows wider than the last one must not map 4.9 GiB anew
                _r0 = int(rows)
                rows = park_step_rows(_r0)
                grown_step = int(rows) - _r0
        self.buf = None
        self._retire(now=bool(b is not None and park_grow_cap_on()))   # (287) the block of the buffer this one replaces: released at a later ask; (337) now, when nothing reads it any more
        try:
            if pin:
                b = self._exact(int(n_layers), int(rows), int(hidden), dtype)       # (287) exactly its size; None = the allocator's block
                if b is None:
                    from flliper.srt.formhp_capture_gate import gated_pin_if

                    b = gated_pin_if(True, torch.empty, (int(n_layers), int(rows), int(hidden)), dtype=dtype, what="pf2b.auxpieces.park")
            else:
                b = torch.empty((int(n_layers), int(rows), int(hidden)), dtype=dtype)
        except Exception as exc:  # noqa: BLE001 -- named: the captures stay on the card (the caller's width limit knows it)
            self.why = f"{type(exc).__name__}: {str(exc)[:120]}"
            b = None
            if pin and unpinned_fallback_on():
                # formhp-pf2b-parkpageable-1124 (140): the PINNING failed, not the memory -- the same buffer unpinned. Z1C52 (6ead2502fb),
                # a request of 124 801 tokens, the host at 6.7 GiB available: "no parking buffer of 1200 MiB in system RAM
                # (AcceleratorError: CUDA error: out of memory", "AUXPIECES pieces=3 rows=49152 ... parked=0 ... card_peak_mib=1200" -- and
                # every later pass of the episode took ONE piece ("PFGAP pass=70 rows=16384", 71, 72: 4.35-4.39 s each = 3750 tok/s, below
                # today's path), because a pass whose captures stay on the card may not be wider (_wide_rows_max): 35.4 s for the request
                # against 29.9-32.3 s on today's path. An unpinned buffer makes the copies in and out synchronous (~0.4 GiB a piece) -- a
                # few hundred ms a pass against the loss of the pipeline.
                try:
                    b = torch.empty((int(n_layers), int(rows), int(hidden)), dtype=dtype)
                    pin = False
                    logger.warning("%s the parking buffer of %d MiB could not be PINNED (%s): taken unpinned -- the copies of this episode's "
                                   "captures are synchronous, its passes keep their pieces (formhp-pf2b-parkpageable-1124)%s", MARK,
                                   (int(n_layers) * int(rows) * int(hidden) * 2) >> 20, self.why, pin_room_text())
                except Exception as exc2:  # noqa: BLE001 -- no memory at all: named below
                    self.why = f"{self.why}; unpinned: {type(exc2).__name__}: {str(exc2)[:80]}"
                    b = None
            if b is None:
                logger.warning("%s no parking buffer of %d MiB in system RAM (%s): the captures of this pass stay on the card", MARK,
                               (int(n_layers) * int(rows) * int(hidden) * 2) >> 20, self.why)
                return None
        self.buf, self.pinned, self.why = b, bool(pin) and _is_pinned(b), ""      # (279) what the buffer IS (the gate may have answered pageable)
        self.allocs += 1
        logger.info("%s parking buffer in system RAM: %d layers x %d rows x %d = %d MiB pinned=%d (the episode's; allocation #%d)%s", MARK, int(n_layers),
                    int(rows), int(hidden), (b.numel() * b.element_size()) >> 20, int(pin), self.allocs,
                    (" -- ONE registered mapping of exactly that size (formhp-pf2b-parkexact-1127)" if getattr(self, "_blk", None) is not None else "")
                    + (" | grown at once to the widest pass a GO carries: no later mapping (formhp-pf2b-parkgrow-1129)" if grown_to_cap else "")
                    + (f" | past the cap in steps of {PARK_STEP_BLOCKS} blocks: {grown_step} rows more than this pass asks, a pass that little wider maps "
                       f"nothing (formhp-pf2b-parkstep-1129)" if grown_step > 0 else ""))
        return b

    def _exact(self, n_layers: int, rows: int, hidden: int, dtype: Any) -> Optional[torch.Tensor]:
        """formhp-pf2b-parkexact-1127 (287): the buffer as ONE page-locked mapping of exactly its bytes. None = not to be had (the switch off,
        the registration refused, no CUDA): torch's pinned allocator, as before.

        Z1D71 (12af352e9e), the pin census of rank 0: "#1: 2048 MiB in blocks (1608 MiB used) = 1 x bfloat16[5, 65856, 2560]";
        Z1D68 "parking buffer in system RAM: 5 layers x 122112 rows x 2560 = 2981 MiB" -- a 4096-MiB block ("pin_torch_held_mib"
        9347 -> 13349), and 3200 MiB of a 64-block pass the same: torch's pinned-host allocator rounds every block up to a power of two,
        0.4-1.1 GiB of page-locked host memory for nothing on a host with 2 GiB available. The block of a buffer that a wider pass replaces
        is NOT given back at the replacement (a copy of the pass before may still be queued): it is retired and released at a later ask,
        behind the event of its last read (:func:`reap_retired`)."""
        if not park_exact_on():
            return None
        nb = int(n_layers) * int(rows) * int(hidden) * int(torch.empty((), dtype=dtype).element_size())
        blk = None
        try:
            blk = _exact_block(nb)
            if not getattr(blk, "pinned", False):
                raise RuntimeError("the mapping was not registered (no page-locked memory, or no CUDA here)")
            t = blk.t.view(dtype).view(int(n_layers), int(rows), int(hidden))
        except Exception as exc:  # noqa: BLE001 -- the allocator's block, as before
            EXACT_STATS["refused"] += 1
            self.exact_why = f"{type(exc).__name__}: {str(exc)[:100]}"
            if blk is not None:
                try:
                    blk.release()
                except Exception:  # noqa: BLE001
                    pass
            return None
        self._blk = blk
        EXACT_STATS["made"] += 1
        EXACT_STATS["mib"] = nb / float(1 << 20)
        return t

    def _retire(self, now: bool = False) -> None:
        """(287) the exact block behind the buffer that goes: onto the retired list, with the event of the last read out of it. (337) ``now``:
        released at once when that event has passed (or there never was a read) -- the successor is then page-locked beside NOTHING of the old one."""
        blk, self._blk = getattr(self, "_blk", None), None
        if blk is None:
            return
        if now:
            ev = self.read_ev
            try:
                passed = ev is None or bool(ev.query())
            except Exception:  # noqa: BLE001 -- an event that cannot be asked: retired, released at a later ask (as before)
                passed = False
            if passed:
                try:
                    blk.release()
                    EXACT_STATS["released"] += 1
                    EXACT_STATS["released_now"] = EXACT_STATS.get("released_now", 0) + 1
                    return
                except Exception as exc:  # noqa: BLE001 -- named; retired instead (host RAM, not a wrong byte)
                    logger.warning("%s the replaced parking block could not be released at once (%s: %s): retired", MARK, type(exc).__name__, str(exc)[:120])
        _RETIRED.append((blk, self.read_ev))

    def release(self) -> int:
        b, self.buf = self.buf, None
        self._retire()
        return 0 if b is None else int(b.numel() * b.element_size())


def pin_room_text() -> str:
    """formhp-pf2b-pinroom-1124 (170): " | at this moment: host MemAvailable A MiB, MemFree F MiB, card driver-free C of T MiB" -- what a
    refused page-locked allocation had to work with.

    Z1C74 (085ec6a9e0, form ring 45 056 MiB instead of 36 864): "the parking buffer of 1200 MiB could not be PINNED
    (AcceleratorError: CUDA error: out of memory" (Z1C73, ring 36 864: "pinned=1"), every copy into it synchronous -- "pipeline: ...
    hand-overs=4 through_ms sum=6314 ... host_ms sum=6339" (Z1C73: host_ms sum=76), py-spy: the 5090's thread in AuxPieces.put <- _aux_in
    <- _collect; 72k-token requests 24.1-24.5 s instead of 22.6-23.7 s although the 5090's layer calls fell to 63-65 ms and nothing was
    read from the file any more. The host: 10 GiB free at the READY, 2 GiB at the series' end -- the line did not say what was free at the
    refusal, nor whether the card's own memory was the short one. "" when nothing can be read; never raises."""
    out = []
    try:
        mi = {}
        with open("/proc/meminfo") as fh:
            for ln in fh:
                k, _, v = ln.partition(":")
                if k in ("MemAvailable", "MemFree"):
                    mi[k] = int(v.split()[0]) >> 10
        if mi:
            out.append(f"host MemAvailable {mi.get('MemAvailable', -1)} MiB, MemFree {mi.get('MemFree', -1)} MiB")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:
        if torch.cuda.is_available():
            fr, tot = torch.cuda.mem_get_info()
            out.append(f"card driver-free {int(fr) >> 20} of {int(tot) >> 20} MiB")
    except Exception:  # noqa: BLE001
        pass
    return (" | at this moment: " + ", ".join(out)) if out else ""


#: (174) how often a piece's take found the card full and went on after torch's free cache went back to the driver
TAKE_STATS: Dict[str, int] = {"retried": 0, "failed": 0}


def _take_alloc(shape: Tuple[int, int], dtype: Any, device: Any, k: int) -> torch.Tensor:
    """formhp-pf2b-takeroom-1125 (174): the card buffer of ONE piece's features (400 MiB at 16 384 rows) for the draft worker -- on a refused
    allocation torch's free cache goes back to the driver once and the allocation is tried again; a second refusal is raised as before.

    Z1C80 (f5df1f7f98), a request of 124 801 tokens at four pieces: the episode's stream blocks could not be allocated at the
    stage's build ("left to the first wave: the card has 2695 MiB free, the block(s) and the pass's first allocations need 3584 MiB"), the
    first block peaked at 4748 MiB ("PEAK-BLOCK ... block #1 of the episode"), "VRAMLEDGER OOM ... tried 160 MiB with 27 MiB free" -- and
    then the draft worker's take of a piece ("_prefill_pieces_to_draft_kv <- prefill_after_target <- forward_extend_finish") asked 400 MiB
    with 325 MiB free while gigabytes lay free in torch's cache (the episode's dropped pool, its stream blocks): "torch.OutOfMemoryError",
    "Scheduler hit an exception", the server gone. The take runs behind the pass, outside its pool route -- the place where a refused
    cudaMalloc may return the general cache (formhp_pfpool._empty_before does the same in front of a pass)."""
    try:
        return torch.empty(shape, dtype=dtype, device=device)
    except Exception as exc:  # noqa: BLE001 -- only an allocation refusal is retried
        if "out of memory" not in str(exc).lower() or getattr(device, "type", str(device)) != "cuda":
            raise
        TAKE_STATS["retried"] += 1
        fr0 = -1
        try:
            fr0 = int(torch.cuda.mem_get_info(device)[0]) >> 20
            torch.cuda.empty_cache()
            fr1 = int(torch.cuda.mem_get_info(device)[0]) >> 20
        except Exception:  # noqa: BLE001
            fr1 = -1
        logger.warning("%s piece %d: the card refused the piece's %d MiB with %d MiB driver-free -- torch's free cache went back (now %d MiB), "
                       "the take is tried once more (retried=%d; formhp-pf2b-takeroom-1125)", MARK, int(k),
                       (int(shape[0]) * int(shape[1]) * int(torch.empty((), dtype=dtype).element_size())) >> 20, fr0, fr1, TAKE_STATS["retried"])
        try:
            return torch.empty(shape, dtype=dtype, device=device)
        except Exception:
            TAKE_STATS["failed"] += 1
            raise


class AuxPieces:
    """The DFLASH features of one stage pass: put per (capture layer, block), taken per piece.

    ``pieces`` = the pass's pieces in order, each a list of ``(block seq, real rows, home rows)`` -- ``home rows`` = the block's rows in the forward's row
    order (1-D int64, as ``_PassRunner._rows_of``). ``host`` = a parking buffer [layers, >= rows, H] in system RAM or None (the captures stay where they
    were produced until their piece is taken)."""

    is_aux_pieces = True

    def __init__(self, layer_ids: Sequence[int], hidden: int, dtype: Any, device: Any, pieces: Sequence[Sequence[Tuple[int, int, Any]]],
                 host: Optional[torch.Tensor] = None, park: Any = None, keep: Optional[set] = None):
        self.park = park
        #: (344) the block seqs whose captures are kept (None = all): a block outside it gets no slot, its puts are dropped, its piece hands on fewer rows
        self.keep = None if keep is None else set(int(q) for q in keep)
        self.rows_all = 0
        self.layer_ids = [int(i) for i in layer_ids]
        self.col = {int(i): j for j, i in enumerate(self.layer_ids)}
        self.hidden, self.dtype, self.device = int(hidden), dtype, device
        self.host = host
        self.slot: Dict[int, Tuple[int, int]] = {}          # block seq -> (first slot, real rows)
        self.blocks: List[List[int]] = []                   # piece -> its block seqs
        self.bounds: List[Tuple[int, int]] = []             # piece -> [slot0, slot1)
        self.idx: List[torch.Tensor] = []                   # piece -> home rows (int64, CPU)
        s = 0
        for piece in pieces:
            s0, seqs, rows = s, [], []
            for seq, n, home in piece:
                n = int(n)
                home = torch.as_tensor(home, dtype=torch.int64).reshape(-1).cpu()
                if int(home.numel()) != n:
                    raise ValueError(f"{MARK}: block {seq}: {int(home.numel())} home rows for {n} real rows")
                self.rows_all += n
                if self.keep is not None and int(seq) not in self.keep:
                    continue                                    # (344) not the end of a request: no slot, no capture
                self.slot[int(seq)] = (s, n)
                seqs.append(int(seq))
                rows.append(home)
                s += n
            self.blocks.append(seqs)
            self.bounds.append((s0, s))
            self.idx.append(torch.cat(rows) if rows else torch.empty(0, dtype=torch.int64))
        self.rows = s
        if host is not None and (int(host.shape[0]) != len(self.layer_ids) or int(host.shape[1]) < s or int(host.shape[2]) != self.hidden):
            raise ValueError(f"{MARK}: the parking buffer {tuple(host.shape)} does not hold {len(self.layer_ids)} layers x {s} rows x {self.hidden}")
        self.caps: Dict[Tuple[int, int], torch.Tensor] = {}
        self.got: set = set()
        self.taken: set = set()
        self._evs: Dict[int, Any] = {}
        self.stats = {"puts": 0, "parked_bytes": 0, "card_bytes": 0, "card_peak": 0, "taken_rows": 0, "dropped_puts": 0}

    # -- the pass's side ----------------------------------------------------------------------------------------------------------------
    def put(self, layer_id: int, seq: int, t: torch.Tensor) -> None:
        """The capture of ``layer_id`` for block ``seq`` ([>= real rows, H]; trailing rows are the block's padding). Parked: ONE copy into system RAM, queued
        on the CURRENT stream (the one that produced ``t``: the block's memory is not handed out again on that stream before the copy read it)."""
        j = self.col[int(layer_id)]
        if self.keep is not None and int(seq) not in self.slot:
            self.stats["dropped_puts"] += 1                     # (344) a block before the kept end: nothing is copied, nothing stays on the card
            return
        s0, n = self.slot[int(seq)]
        src = t[:n]
        if tuple(src.shape) != (n, self.hidden):
            raise ValueError(f"{MARK}: capture of layer {layer_id}, block {seq}: shape {tuple(t.shape)}, expected [>= {n}, {self.hidden}]")
        nb = n * self.hidden * int(src.element_size())
        if self.host is not None:
            if src.is_cuda:
                rd = getattr(self.park, "read_ev", None)
                if rd is not None:
                    if rd.query():
                        self.park.read_ev = None
                    else:
                        torch.cuda.current_stream(src.device).wait_event(rd)     # the last pass's read of this buffer is through first
            self.host[j, s0:s0 + n].copy_(src, non_blocking=True)
            if src.is_cuda:
                st = torch.cuda.current_stream(src.device)
                ev = torch.cuda.Event()
                ev.record(st)
                self._evs[int(getattr(st, "cuda_stream", 0) or 0)] = ev
            self.stats["parked_bytes"] += nb
        else:
            if (j, int(seq)) not in self.caps:
                self.stats["card_bytes"] += nb
                self.stats["card_peak"] = max(self.stats["card_peak"], self.stats["card_bytes"])
            self.caps[(j, int(seq))] = src
        self.got.add((j, int(seq)))
        self.stats["puts"] += 1

    def missing(self) -> List[Tuple[int, int]]:
        """(capture layer, block seq) not put yet."""
        return [(i, seq) for i, j in self.col.items() for seq in self.slot if (j, seq) not in self.got]

    # -- the draft worker's side --------------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.bounds)

    def take(self, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Piece ``k`` -> (its home rows [n] int64 CPU, its features [n, layers x H] on the pass's device, the layers side by side in capture order -- the
        layout ``torch.cat(aux, dim=-1)`` gives). Its captures are released; a piece is taken once."""
        if k in self.taken:
            raise RuntimeError(f"{MARK}: piece {k} was taken already")
        s0, s1 = self.bounds[k]
        n, H, L = s1 - s0, self.hidden, len(self.layer_ids)
        if n == 0:                                              # (344) a piece wholly before the kept end (or an empty one): nothing to hand on
            self.taken.add(k)
            return self.idx[k], torch.empty((0, L * H), dtype=self.dtype, device=self.device)
        miss = [(i, seq) for i, j in self.col.items() for seq in self.blocks[k] if (j, seq) not in self.got]
        if miss:
            raise RuntimeError(f"{MARK}: piece {k}: no capture of (layer, block) {miss[:4]}")
        hid = _take_alloc((n, L * H), self.dtype, self.device, k)
        if self.host is not None:
            if hid.is_cuda and self._evs:
                cur = torch.cuda.current_stream(hid.device)
                for ev in list(self._evs.values()):
                    cur.wait_event(ev)          # every parking copy has landed before this stream reads the buffer
            for j in range(L):
                hid[:, j * H:(j + 1) * H].copy_(self.host[j, s0:s1], non_blocking=True)
            if hid.is_cuda and self.park is not None:
                rd = torch.cuda.Event()
                rd.record(torch.cuda.current_stream(hid.device))
                self.park.read_ev = rd
        else:
            for seq in self.blocks[k]:
                b0, bn = self.slot[seq]
                for j in range(L):
                    src = self.caps.pop((j, seq))
                    hid[b0 - s0:b0 - s0 + bn, j * H:(j + 1) * H] = src.to(hid.device)
                    self.stats["card_bytes"] -= bn * H * int(src.element_size())
        self.taken.add(k)
        self.stats["taken_rows"] += n
        return self.idx[k], hid

    def release(self) -> None:
        """Whatever was not taken goes (an aborted pass); the parking buffer is the episode's and stays."""
        self.caps.clear()
        self.stats["card_bytes"] = 0
        self.host = None

    def line(self) -> str:
        st = self.stats
        tail = "" if self.keep is None else (f" | kept for the draft: the end of each request, {self.rows} of {self.rows_all} rows in {len(self.slot)} "
                                             f"block(s), {st['dropped_puts']} capture(s) not copied ({TAIL_ENV}=0 = every row; formhp-pf2b-auxtail-1129)")
        return (f"{MARK} pieces={len(self.bounds)} rows={self.rows} layers={len(self.layer_ids)} parked={int(self.host is not None)} puts={st['puts']} "
                f"parked_mib={st['parked_bytes'] >> 20} card_peak_mib={st['card_peak'] >> 20} taken_rows={st['taken_rows']}{tail}")
