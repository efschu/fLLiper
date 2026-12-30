# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48): LEND ROWS -- the decode-idle posts of the Form B host lent as expert rows (S1-S4 approved; user via main).

Device (H 160a929921, boot_..._1221_161020 / 172047): FORMHP-VRAMLEDGER BRACH card=0 phase=decode free=5749 = floor 400 + peak-booked posts not in use
<= 4494 (prefill pass (fixed: no lender) 3058, allocator cache 1044, swap staging 256, sampling verify 136) + room lent and held 0 + UNEXPLAINED 855.
The fixed pass post exists because the Mistral form runs no K/V ladder (formhp_vram_ledger.py ``PASS_POST_NAME`` / ``room_lender_armed``,
formhp_kv_elastic.armed() needs group D) -- nobody hands expert rows to the pass, so the 3058 MiB stand empty through every decode.

WHAT IS TAKEN OVER (nothing of the mechanism is new):
  * the host arena's VA headroom (formhp-surplus-1109, ``formhp_va_head``): the tier modules are born with ``slots + H`` rows, the tail unmapped (S1);
  * the arena's row lattice (``formhp_kv_elastic.ArenaRows``: ``relattice`` at the construction, ``set_rows`` maps / unmaps whole levels with the
    device fence and the readers' bound) -- built for the Mistral host without the K/V ladder's executor (S2);
  * the FILL is the expert exchange's own free-place promotion (k46 Basalt rule, k46e P2P): the mapped lent rows are free places of the 5090, the
    rule promotes the hottest admitted experts of the 3080s into them (S3). A promotion INTO a lent row keeps the 3080 row it came from as the
    expert's STANDBY (its bytes stay there: the row is reserved, no other expert is placed into it); a lent-row expert is never the rule's victim;
  * the GIVE-BACK before a prefill pass is the exchange's zero-copy SWITCH (``CascadeSwapDriver.bufswap_flip``: every byte sits in its destination
    row already, ONE commit record flips every cell) of every lent expert back onto its standby row, then ``ArenaRows.set_rows`` unmaps the lent
    levels (S4) -- as the K/V ladder's room lend flips its victims onto their CPU standby rows.

THE CYCLE (scheduler thread, :func:`tick` from the round hook, :func:`before_prefill` before an extend batch launches):
  decode, no prefill waiting, the pass post idle (no kept pass pool)  -> GROW: map ``levels`` lent levels (rows a layer +levels), book them as a
                                                                        lent use of the pass post (ledger: "room lent and held")
  a prefill waits                                                     -> GIVE-BACK: launch the switch of every lent expert onto its standby
  the switch's job is done (every card acked)                         -> unmap the lent levels, drop the booking
  an extend batch about to launch with lent levels still mapped        -> the same, waited for (bounded)

Switch ``FLLIPER_FORMHP_LEND_ROWS`` (default ON, ``formhp_va_head.lend_rows_on``). Pure Python, no thread, no timer.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from flliper.srt import formhp_vram_rest as _rest
from flliper.srt.formhp_lend_clock import BackClock, fill_text

logger = logging.getLogger(__name__)

MARK = "FORMHP-LEND-ROWS"
MIB = 1 << 20
MEASURED_ENV = "FLLIPER_FORMHP_LEND_ROWS_MEASURED"
#: MiB a lend never fills: the plan line (about 1 GB free is the plan's target) and the exchange's staging room
PLAN_LINE_MIB = 1024.0
STAGING_MIB = 256.0
#: main-1224 (FORMHP-LEND-ROWS-REST): what stays free beside lent rows is measured. Beside a pass: the most one has taken over its booking (formhp_vram_rest) and what is booked to run beside it. Beside a decode: what
#: its rounds, the exchange and all the rest take of the card while the rows stand -- the most ever seen with as many requests less what they hold at this moment -- once that was looked at for BESIDE_SURE_S; before it
#: the lines above. And always what the user keeps free for others. 0 = those lines always
REST_ENV = "FLLIPER_FORMHP_LEND_ROWS_REST"
BESIDE_SURE_S = 2.0
#: the ledger's name of the lent levels (a lent use: the plan's fixed pass post pays it first, formhp_vram_ledger p6)
LEDGER_NAME = "lend rows (FORMHP-LEND-ROWS)"
#: nemochonk-1222: the words of the line an extend batch beside lent levels it needed back is named with (:func:`_defect`; census_delta.py counts them)
DEFECT_MARK = "GIVE-BACK DEFECT"
#: TIER_HOST of the exchange (formhp_swap_cascade): the 5090
TIER_HOST = 0
#: TIER_CPU of the exchange. k48 (the 95B: every expert on a card) filled lent rows with 3080 experts only; nemochonk-422b-1222: where experts live in RAM
#: those are the tenants -- each one is a CPU expert less in every round, a 3080 expert would only leave its row empty
TIER_CPU = 3
#: nemochonk-1221 (k48): the lend's hold file -- while it exists the lend grows no level and gives the lent levels back (the
#: switch "Leihe aus" at runtime, beside FLLIPER_FORMHP_LEND_ROWS=0 at the boot). Default: the evidence directory (the store's), empty = no hold file
HOLD_ENV = "FLLIPER_FORMHP_LEND_ROWS_HOLD"
HOLD_DEFAULT = "/var/lib/htsglang/evidence/formhp-lend-rows.hold"
HOLD_CHECK_S = 1.0
#: nemochonk-1221 (k48 (i)):
#: a give-back keeps the levels the pass post holds beyond the kept pass pool and the pass's priced need. Growth
#: beside a waiting prefill goes in steps (the claims run on the scheduler thread), never right after a give-back, never for less than GROW_MIN levels
GROW_MIN_LEVELS = 2
GROW_STEP_WAITING = 4
GROW_QUIET_S = 1.0
GROW_ASYNC_ENV = "FLLIPER_FORMHP_LEND_GROW_ASYNC"
#: nemochonk-1222 (plan point 7):
#: THE HEIGHT a lend grows back to. A level grows again unless
#: the prefills of the last WINDOW seconds took it more often than once in STAND seconds: the height is the (WINDOW / STAND + 1)-th smallest of what
#: those prefills left standing. Small extends once a second leave 33 of 38 levels -> the lend stays at 33; ONE large prefill in the window leaves 9 ->
#: it grows back to 33 at the first decode tick behind it. STAND > WINDOW = the plain minimum of the window, STAND 0 = no height (every level grows).
#: Why a rate and not the minimum: replayed on five device traces (5886 extends, 77940b7d7f / 105d88e0f8 / 160a929921) the minimum of the last 60 s holds
#: 22 of 38 levels -- fewer than the 5 s wait (27) -- because one large prefill pins the whole window; the rate rule holds 30 at half the give-backs.
#: Why 20 s: a taken level costs ~4.9 ms of unmap on the scheduler thread (d980a03d27, 80 give-backs: 10.5 ms + 4.9 ms a level) and its 28 refill
#: exchanges; a standing one saves the decode at most 0.2-0.9 ms a second (GRAPHCLOCK against the hit share, the recorded lookups against FORMHP-TIER-COST).
HEIGHT_STAND_ENV = "FLLIPER_FORMHP_LEND_HEIGHT_STAND_S"
HEIGHT_STAND_DEFAULT_S = 20.0
HEIGHT_WINDOW_ENV = "FLLIPER_FORMHP_LEND_HEIGHT_WINDOW_S"
HEIGHT_WINDOW_DEFAULT_S = 60.0
#: the HEIGHT line at most once in this many seconds (a changed height is said at the next look after it)
HEIGHT_SAY_S = 10.0
#: 687d43e825's fixed wait: a lend grows AGAIN only after the decode ran this many seconds without a prefill. Under agent load an extend comes every 1-2 s
#: (77940b7d7f: 281 of 1201 gaps reach 5 s), so the lend stood low most of the time -- the switch stays, its default is OFF (0): the height decides.
REGROW_DECODE_ENV = "FLLIPER_FORMHP_LEND_REGROW_DECODE_S"
REGROW_DECODE_DEFAULT_S = 0.0
#: ds41-1229 (FORMHP-LEND-PAUSE): while nobody writes, nobody waits and no pass is out, the lend stands no higher than the last PAUSE_PROMPTS prompts left it. What the next one needs has gone back before it
#: comes, not while it waits. A give-back takes 75 ms and 17 a level (DeepSeek-V4.1, 15 of them); its agents asked again 1.4 s behind an answer, 106 of 119 times with nobody else there. Played with those 119
#: requests: 161 ms of waiting a turn before; with the most the last three took, 82 of waiting and of levels that went for nothing (at 6 ms each: their experts are in host RAM while the prompt is read).
#: The last one alone 93, the last eight 86. An answer gets every level back, as before; more than one conversation at a time hardly ever leaves a pause
PAUSE_ENV = "FLLIPER_FORMHP_LEND_PAUSE"
PAUSE_PROMPTS = 3


def _mono() -> float:
    """The module's clock (monotonic seconds) -- one name, so a test drives minutes of ticks and extends in milliseconds."""
    return time.monotonic()


def _env_seconds(name: str, default: float) -> float:
    """A named setting in seconds: unset = ``default``, below 0 or no number = 0 (off)."""
    raw = str(os.environ.get(name, "") or "").strip()
    if not raw:
        return float(default)
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0


def grow_async_on() -> bool:
    """``FLLIPER_FORMHP_LEND_GROW_ASYNC`` (default ON): a GROW's rows are backed by the page thread, the round tick only switches them on."""
    return str(os.environ.get(GROW_ASYNC_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def switch_cap(drv: Any) -> int:
    """nemochonk-1222: the most moves ONE switch record carries -- the host control's capacity (``drv.control.layout.max_cells``, formhp_control
    ControlLayout; one cell a move), read from the driver, else formhp_control.DEFAULT_MAX_CELLS. Never below 1."""
    try:
        return max(1, int(drv.control.layout.max_cells))
    except Exception:  # noqa: BLE001
        try:
            from flliper.srt.layers.moe.formhp_control import DEFAULT_MAX_CELLS

            return max(1, int(DEFAULT_MAX_CELLS))
        except Exception:  # noqa: BLE001
            return 1024


def regrow_decode_s() -> float:
    """``FLLIPER_FORMHP_LEND_REGROW_DECODE_S`` (default 0 = off): the seconds of decode without a prefill before a lend grows again."""
    return _env_seconds(REGROW_DECODE_ENV, REGROW_DECODE_DEFAULT_S)


#: MiB kept free beside a decode on top of the user's reserve + near-OOM, and the share of the transient posts torch must hold for them to count as there (422B: 1 004 of 1 436 in a decode)
DECODE_SLACK_MIB = 128.0
DECODE_CACHE_SEEN = 0.6


def torch_cache_mib() -> float:
    """MiB torch holds on this card beyond what is allocated (0 off a card)."""
    try:
        import torch

        return max(0.0, float(torch.cuda.memory_reserved() - torch.cuda.memory_allocated())) / MIB if torch.cuda.is_available() else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def decode_line_mib() -> float:
    """nemochonk-422b-1225: what a decode with nothing waiting leaves free beside the lend and its :data:`STAGING_MIB`: the user's reserve + near-OOM + the booked transients of a decode, not the plan
    line (that one is the PLAN's target; a pass keeps it).
    The ledger's runtime line adds the allocator's cache post in full, also while torch HOLDS that cache -- then it is no part of the driver's free bytes, and keeping it free besides costs it twice
    (422B: line 1 836 = 400 + 392 + 1 044, with ~1 000 of the 1 044 in torch's hands: 1 800 MiB would have stayed free). Only what is not held yet counts here. No ledger = the plan line. (The
    callers take STAGING_MIB off as well: it is subtracted here.)"""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        led = _fvl._CARD["ledger"]
        if led is None:
            return PLAN_LINE_MIB
        # nemochonk-422b-1225, second step (NVML every 2 s): beside a running decode with its exchange at work the driver's free bytes do not move at all -- staging, verify and
        # the decode's cache all lie in what torch holds. So nothing is kept for them on top of the floor but DECODE_SLACK_MIB; while torch holds LESS than these posts the difference is still kept
        posts = float(led.line_peak_posts_mib()) + sum(float(v) for k, v in dict(led.booking.side_mib or {}).items() if k in ("swap staging room", "sampling verify"))
        held = torch_cache_mib()
        missing = max(0.0, posts - held) if held < DECODE_CACHE_SEEN * posts else 0.0
        return float(led.booking.floor_mib) + max(DECODE_SLACK_MIB, missing) - STAGING_MIB
    except Exception:  # noqa: BLE001
        return PLAN_LINE_MIB


def height_settings() -> Tuple[float, float]:
    """(STAND s, WINDOW s) of the height rule: ``FLLIPER_FORMHP_LEND_HEIGHT_STAND_S`` (default 20, 0 = no height) and
    ``FLLIPER_FORMHP_LEND_HEIGHT_WINDOW_S`` (default 60)."""
    return _env_seconds(HEIGHT_STAND_ENV, HEIGHT_STAND_DEFAULT_S), _env_seconds(HEIGHT_WINDOW_ENV, HEIGHT_WINDOW_DEFAULT_S)


_INSTALLED: Dict[str, Any] = {"lend": None}


def on() -> bool:
    from flliper.srt import formhp_va_head as _fva

    return bool(_fva.lend_rows_on())


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return int(default)


#: nemochonk-422b-1224: the first pass BEHIND A PREFIX grows the pass pool its predecessor cut, once (756 / 758 MiB in nacht30, 32, 33, 36 and 37, whatever the prompt), and no
#: price of the FIRST pass says so: nacht37 two lent levels (569 MiB) stayed beside a pass priced 3 446 MiB, the next one took 756 more: 335 MiB free. A pass that cuts a
#: fresh wide pool books that growth when it asks which levels may stay
#: ds41-1229: not for a model whose own passes say what a new pool takes beyond its price (formhp_vram_rest.missed): it is in the need already. (DeepSeek-V4.1: a kept pool grew by 222 MiB at the most in five starts.)
FRESH_WIDE_MIB, POOL_GROWTH_MIB = 2000.0, 768.0


class LendRows:
    """The host arena's lattice, the lent levels and the lent experts' standby rows."""

    def __init__(self, arena: Any, *, pass_post_mib: float = 0.0):
        self.arena = arena
        self.guard: Optional[Any] = None                         # formhp_row_guard.RowGuard: the writers and the kernels know the rows that have memory
        self.rows_boot = int(getattr(arena, "slots_boot", 0) or 0)
        self.k_boot = int(getattr(arena, "rows_on", self.rows_boot) or self.rows_boot)
        self.k_max = int(getattr(arena, "k_max", self.rows_boot) or self.rows_boot)
        layer_va = dict(getattr(arena, "layer_va", {}) or {})
        self.va_min = min(layer_va.values()) if layer_va else 0
        self.va_max = max(layer_va.values()) if layer_va else 0
        tensors = list(getattr(arena, "tensors", []) or [])
        self.fields = len(tensors)
        self.fields_elastic = sum(1 for t in tensors if getattr(t, "elastic", False))
        self.level_bytes = self._level_bytes(tensors)
        self.pass_post_mib = float(pass_post_mib or 0.0)
        #: {layer: {expert: (tier, row)}} -- the experts in lent rows and the 3080 row that still holds their bytes
        self.standby: Dict[int, Dict[int, Tuple[int, int]]] = {}
        #: the give-back in flight: the driver's job number of the switch (None = none)
        self.back_job: Optional[int] = None
        self.want: Optional[Tuple[Any, int, str]] = None         # (driver, levels that stay, why): the give-back that stands in the driver's line (:meth:`stand_in_line`)
        self.booked_levels = 0
        self.back_t0 = 0.0
        self.clock = BackClock()                                 # where the give-back's time goes (its line says it)
        #: a give-back is under way (a prefill waits): the lent rows are no free places any more -- the bound the exchange sees drops to the
        #: boot rows at once, so no new expert is placed into a row about to go (the lent experts stay referenced until the switch commits)
        self.draining = False
        #: nemochonk-1222: the need (MiB) of the decided pass whose chunk hold the lent levels above its cut fund until they are given back
        #: (formhp_vram_ledger.lend_net); None = no such pass (it launched, or none was decided)
        self.net_need: Optional[float] = None
        self.net_short: Optional[Any] = None
        self.disabled: Optional[str] = None
        #: so many levels stood when a prompt had waited for them in vain (formhp_reserve): until some have gone, or the lend grows again, no pass counts on them. None = they come when they are asked
        self.late: Optional[int] = None
        self.stopped: Optional[str] = None                       # :meth:`stop`: every level goes back and none comes again
        self.broken: List[Tuple[int, int, int]] = []             # with it: rows whose scales are broken, and whom the table has there
        self.stats: Dict[str, float] = {"grows": 0, "grow_ms": 0.0, "backs": 0, "back_ms": 0.0, "back_wait_ms": 0.0, "back_moves": 0, "refused": 0,
                                        "no_standby": 0, "fills": 0, "standby_overwritten": 0, "unbacked_refusals": 0,
                                        "partial_backs": 0, "back_defects": 0}
        #: nemochonk-1221 (k48): {layer: {expert: lent row}} -- experts in lent rows WITHOUT a standby a switch could take (a CPU source, a host row, or a
        #: standby a later move overwrote): never unmapped under them; the exchange moves them out (they stay movable), the give-back waits for that
        self.unbacked: Dict[int, Dict[int, int]] = {}
        #: {layer: {expert: its lent row}} -- every expert in a lent row (with or without a standby): what a partial give-back cuts along
        self.lent_row: Dict[int, Dict[int, int]] = {}
        #: the levels the give-back under way keeps (0 = all go back)
        self.keep_target = 0
        self.back_t_end = 0.0
        #: nemochonk-1222: the last moment a prefill waited or an extend batch launched (monotonic; 0 = none yet) -- the regrow waits
        #: ``regrow_decode_s()`` of decode beyond it; ``defer_said`` = the prefill moment whose deferral was named already (one line per episode)
        self.prefill_t = 0.0
        self.defer_said = -1.0
        #: nemochonk-1222 (the height): one entry per PREFILL -- (moment of its last extend, the fewest levels one of its extends left standing). The chunks
        #: of one prompt are one prefill: nothing can grow between them (a prefill waits). ``take_open`` = no tick without a waiting prefill came since
        self.takes: Deque[Tuple[float, int]] = deque()
        self.take_open = False
        #: ds41-1229: the fewest levels each of the last prompts left standing, whenever that was (:data:`PAUSE_ENV`)
        self.left: Deque[int] = deque(maxlen=PAUSE_PROMPTS)
        self.height_said: Tuple[int, float] = (-1, 0.0)
        self._boot_rows: Dict[int, int] = {}
        #: main-1224: the free MiB this decode began with, the lent rows' bytes counted in and the idle K/V index rows out (None = no decode, or not looked at); requests that decode; per number of them the seconds looked
        #: at and the most that was taken beside the rows
        self.room_free: Optional[float] = None
        self.seats = 0
        self.beside: Dict[int, List[float]] = {}
        self.beside_t = 0.0
        #: the same as it stood one and two times OTHERS_LATE_S ago: what another program takes is seen a little later than it is gone, and until then it is in the most (:meth:`_others`)
        self.beside_was: Tuple[Dict[int, List[float]], Dict[int, List[float]]] = ({}, {})
        self.beside_cut = float("-inf")
        #: when room_free was looked at; another program moved about that moment and nobody can tell what this decode takes: nothing is learned from it, what the ones before took stands
        self.room_t, self.blind = float("-inf"), False
        #: a RUN is under way and experts have to leave for another program: it ends for that (:func:`rows_must_go`); looked at every round while that may be so
        self.must_go = self.look_soon = False
        self.bare: Optional[float] = None        # what has to stay free beside the decode under way with nothing kept for others; None = not known yet
        self.way, self.way_t = 0, float("-inf")  # beside a decode: fewer levels may stand than do (-1), more (1), and since when
        self.rest_said: Dict[bool, List[Any]] = {}
        #: nemochonk-422b-1225: every unmap of lent levels -- (its number, the levels that stayed). What a copy put into a row above such a cut is gone, also when the row is mapped again since
        self.cut_gen = 0
        self.cuts: Deque[Tuple[int, int]] = deque(maxlen=256)

    def lost_since(self, gen: int, layer: int, row: int) -> bool:
        """Was 5090 row ``row`` of ``layer`` unmapped after cut number ``gen``? (A copy older than the log: every lent row counts as lost.)"""
        if int(gen) >= self.cut_gen or int(row) < self.boot_rows(int(layer)):
            return False
        if self.cuts and int(gen) < self.cuts[0][0] - 1:
            return True
        return any(g > int(gen) and int(row) >= self.cut_row(int(layer), keep) for g, keep in self.cuts)

    def job_above(self, drv: Any, keep: int) -> int:
        """Moves of the driver's OPEN job that end in a 5090 row at or above the cut of ``keep`` levels: neither the books nor the tables name them before its commit."""
        job = getattr(drv, "job", None)
        n = 0
        for m in getattr(job, "moves", None) or ():
            if int(m[4]) == TIER_HOST and int(m[5]) >= self.cut_row(int(m[0]), keep):
                n += 1
        return n

    def copies_above(self, drv: Any, keep: int) -> int:
        """The exchange's groups whose copy into a 5090 row at or above the cut of ``keep`` levels has not landed. The fence of the unmap waits for what the card has been given; two ways hand their copies over
        from a thread of their own (out of the RAM: ``formhp_ram_refill._copier``; card to card: the swap engine's lane) -- one that is still in line there would come behind the fence."""
        from flliper.srt.layers.moe import formhp_ahead_copies as AC

        n, bx = 0, getattr(drv, "_bufswap", None)
        # v100-direkt-qwen-1228: a copy OUT of such a row as well, also one made ahead (they came out of the RAM until then)
        for f in list(getattr(bx, "flights", None) or ()) + (AC.reading(bx) if bx is not None else []):
            rows = [(l, r) for t, l, r in f.rows if int(t) == TIER_HOST] + [(m[0], m[3]) for m in (f.moves if getattr(f, "p2p_down", 0) else ()) if int(m[2]) == TIER_HOST]
            if any(int(r) >= self.cut_row(int(l), keep) for l, r in rows) and any(AC._at_5090(ld) for ld in f.loads):
                n += 1
        return n

    def stop(self, why: str) -> None:
        """v100-1225 (formhp_answer_guard): an answer was computed with something that is no expert. The lent rows are the only ones that lose their memory in the run: they go back and stay away until the next start."""
        if self.guard is not None:
            try:
                self.broken = self.guard.broken()
            except Exception as exc:  # noqa: BLE001 -- the levels go back all the same
                logger.warning("%s the rows' scales could not be looked at: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
        if self.stopped is None:
            self.stopped = self.disabled = str(why)
            logger.error("%s OFF until the next start (%s): %d lent levels go back, none comes again", MARK, why, self.lent_levels())

    # -- census -------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _level_bytes(tensors: Any) -> int:
        """Bytes of ONE level = one row of every elastic field of every layer (what a step of ``set_rows`` maps)."""
        tot = 0
        for t in tensors:
            if getattr(t, "elastic", False):
                geom = getattr(t, "geom", None)
                tot += int(getattr(geom, "row_bytes", 0) or 0)
        return int(tot)

    def levels_for(self, mib: float) -> int:
        """Whole levels ``mib`` carries (0 without a level)."""
        return int(float(mib) * MIB // self.level_bytes) if self.level_bytes > 0 else 0

    def levels_lendable(self) -> int:
        cap = max(0, self.k_max - self.k_boot)
        cap = min(cap, _env_int("FLLIPER_FORMHP_LEND_ROWS_MAX_LEVELS", cap))
        n, most = max(0, min(self.levels_for(self.pass_post_mib + _kv_index_idle_mib()), cap)), _most_levels()          # (conversations beyond the plan's post take from the others: formhp_kv_index_vmm.idle_mib_for_lend)
        return n if most is None else min(n, most)

    def line(self) -> str:
        lv = self.level_bytes / MIB
        carry = self.levels_lendable()
        return (f"{MARK} READY rows_boot={self.rows_boot} k_max={self.k_max} va_rows=[{self.va_min}..{self.va_max}] fields={self.fields_elastic}/"
                f"{self.fields} elastic level_mib={lv:.1f} pass_post_mib={self.pass_post_mib:.0f} -> levels_lendable={carry} "
                f"(+{carry} rows in EVERY layer while the pass post is idle; the largest layer {self.rows_boot} -> {self.rows_boot + carry})")

    # -- the lattice --------------------------------------------------------------------------------------------------------------------
    @property
    def k_now(self) -> int:
        return int(getattr(self.arena, "rows_on", self.k_boot))

    def lent_levels(self) -> int:
        return max(0, self.k_now - self.k_boot)

    def boot_rows(self, layer: int) -> int:
        """The first lent row of ``layer`` = its rows at the boot level."""
        r = self._boot_rows.get(int(layer))
        if r is None:
            r = self._boot_rows[int(layer)] = int(self.arena.rows_of(int(layer), self.k_boot))
        return int(r)

    def is_lent_row(self, layer: int, row: int) -> bool:
        return self.lent_levels() > 0 and int(row) >= self.boot_rows(int(layer))

    def bound(self, layer: int) -> int:
        """The 5090 rows the exchange may place into (``CascadeSwapDriver.slot_bound``): the mapped rows while lent levels stand and no give-back
        runs; the boot rows while draining (no fill into a row about to go)."""
        if self.draining or self.lent_levels() <= 0:
            return min(int(self.arena.mapped_rows(int(layer))), self.cut_row(int(layer), self.keep_target if self.draining else 0))
        return int(self.arena.mapped_rows(int(layer)))

    def cut_row(self, layer: int, keep: int) -> int:
        """The first row of ``layer`` a give-back that keeps ``keep`` levels takes away (rows below it stay mapped)."""
        return int(self.arena.rows_of(int(layer), self.k_boot + max(0, int(keep))))

    def measure_room(self, free_mib: Optional[float] = None) -> float:
        """nemochonk-422b-1222 (tausch7: "phase=decode free=5651 = floor 400 + ... <= 4010 + UNEXPLAINED 1241" beside a pass post of 2 574 MiB): Basalt opens its
        elastic tail for whatever the card has free above the reserve (expert_tier_plan.cpp plan_ext: free - reserve - floor), not for one booked post. In a
        decode with no level lent and no kept pass pool the driver's free bytes above the plan line and the swap staging ARE the room; the lend's ``pass_post_mib``
        grows to it (never below the plan's post). ``FLLIPER_FORMHP_LEND_ROWS_MEASURED=0`` = the post only. -> MiB of the room."""
        if str(os.environ.get(MEASURED_ENV, "1") or "1").strip().lower() in ("0", "false", "off", "no"):
            return self.pass_post_mib
        try:
            coming = _kv_owed_mib() + _seats_coming_mib() + _keys_coming_mib()      # (in front of the card: what is laid between the two looks is off twice, not free)
            if free_mib is None:
                import torch

                free_mib = float(torch.cuda.mem_get_info()[0]) / MIB
            # nemochonk-422b-1223: the released K/V index rows are IN the driver's free bytes, and every reader of the post adds them again (levels_lendable,
            # keep_levels) -- at 1 Mi tokens 927 MiB twice: 5 levels stood beside a pass that left room for 1 (nacht21 OOM; 13 MiB free at the warm-up)
            free_mib = float(free_mib) - coming + _kv_parked_mib()
            idx = _kv_index_idle_mib()
            rest = self.decode_rest_mib()
            line = PLAN_LINE_MIB + STAGING_MIB + _rest.user_reserve_mib()      # (what the owner of the card keeps free is no part of the plan line: experts stood in it until a decode had been looked at)
            room = float(free_mib) - (line if rest is None else rest) - idx
        except Exception:  # noqa: BLE001 -- unreadable: the post
            return self.pass_post_mib
        if room > self.pass_post_mib + 1.0:
            logger.info("%s ROOM %.0f -> %.0f MiB = driver free %.0f - %s - idle K/V index rows %.0f (decode, nothing lent, no kept pass pool): up to %d levels%s", MARK,
                        self.pass_post_mib, room, float(free_mib), f"plan line {PLAN_LINE_MIB:.0f} - swap staging {STAGING_MIB:.0f}" if rest is None else
                        f"{rest:.0f} (the most a decode of {self.seats} or more took beside such rows, {_rest.no_second_try_mib():.0f} without a second try, {_rest.user_reserve_mib():.0f} the user's)", idx,
                        self.levels_for(room + idx),
                        "" if rest is None else f"; {self.levels_for(float(free_mib) - line)} at the plan line")
            self.pass_post_mib = room
        return self.pass_post_mib

    def decode_rest_mib(self) -> Optional[float]:
        """What a decode of ``seats`` requests needs free beside the lent rows, from its first round on; None = nobody has seen one of as many long enough (or it is switched off): the plan line and the staging room."""
        self._others()
        return self._rest_seen()

    def _rest_seen(self) -> Optional[float]:
        if not rest_on() or not any(n >= self.seats and s >= BESIDE_SURE_S for n, (s, _m) in self.beside.items()):
            return None
        return _rest.no_second_try_mib() + _rest.user_reserve_mib() + _rest.ahead_mib() + max(m for _s, m in self.beside.values())

    def _others(self) -> None:
        """Another program took or gave back memory of the card: the most a decode took is what it was before that (all of it forgotten, the next decode would find its own room lent away). What this one takes goes on:
        others' memory counts as free in it (:meth:`_beside_a_decode_mib`)."""
        now, copy = _mono(), lambda d: {n: list(v) for n, v in d.items()}  # noqa: E731
        if _rest.others_moved("decode"):
            self.beside = copy(self.beside_was[0])
            if self.room_free is not None and now - self.room_t < OTHERS_LATE_S:
                self.blind = True                # (it may have moved just before this decode began: what the decode began with has that memory in it twice, or not at all)
            self.beside_was, self.beside_cut = (copy(self.beside), copy(self.beside)), now
        elif now - self.beside_cut >= OTHERS_LATE_S:
            self.beside_was, self.beside_cut = (self.beside_was[1], copy(self.beside)), now

    def _beside_a_decode_mib(self, free: float) -> float:
        """The same for a decode under way that has ``free`` MiB at this moment: the part of it that is taken already is no longer free. Looks at what is taken while it is asked."""
        self._others()                           # (first: another program may have moved, and then this decode is looked at anew)
        now, held = _mono(), max(0, int(getattr(self.arena, "backed_to", self.k_now)) - self.k_boot) * self.level_bytes / MIB
        others = _rest.others_held_mib()
        have = free + held + others - _kv_index_idle_mib()
        room = self.room_free
        if room is None:
            room = self.room_free = have
            self.beside_t = self.room_t = now
            _rest.nudge_others(now)              # (who is there already is no part of what this decode takes)
        if self.blind:
            rest = self._rest_seen()
            self.bare, self.beside_t = None if rest is None else rest - _rest.user_reserve_mib(), now
            return PLAN_LINE_MIB + _rest.user_reserve_mib() if rest is None else rest
        took = max(0.0, room - have)
        b = self.beside.setdefault(int(self.seats), [0.0, 0.0])
        if took > b[1] + _rest.MOVED_MIB:
            _rest.nudge_others(now)              # (more than any such decode took: its own, or somebody else's?)
        b[0], b[1], self.beside_t = b[0] + min(1.0, max(0.0, now - self.beside_t)), max(b[1], took), now
        rest = self._rest_seen()
        self.bare = None if rest is None else rest - took - _rest.user_reserve_mib()
        if rest is None:
            return PLAN_LINE_MIB + _rest.user_reserve_mib()
        self.pass_post_mib = max(self.pass_post_mib, room - others - rest)      # (:meth:`measure_room` asks only where no level stands)
        return rest - took                       # (never less than what has no second try and the user's reserve: ``took`` is in the most seen)

    def settled(self, keep: int, free: Optional[float], now: float) -> int:
        """Beside a decode ``keep`` levels may stand. -> how many to go by: where a reserve is set, the number that stands until it has been too many, or too few, for :data:`SHORT_S`. At once where less is free than
        the decode needs without any reserve -- a program that takes the whole of its part leaves just that --, and where a conversation waits for the room."""
        lent, keep = self.lent_levels(), int(keep)
        way = (keep > lent) - (keep < lent)
        if way != self.way:
            self.way, self.way_t = way, float(now)
        if way == 0 or _rest.reserve_set_mib() <= 0 or float(now) - self.way_t >= SHORT_S:
            return keep
        most = _most_levels()
        if way < 0 and (free is None or float(free) < (HARD_MIB if self.bare is None else self.bare) or (most is not None and most < lent)):
            return keep
        return lent

    def keep_levels(self, need_mib: Optional[float], kept_mib: float = 0.0, short: Optional[Any] = None, decode: bool = False) -> int:
        """k48 (i): the lent levels that may stay while a pass of ``need_mib`` (the chunk fit's price: the fresh bytes beyond the kept pass pool) runs --
        the pass post holds the kept pool, the pass's need and the lend, never more (P >= K + N + L). None = no priced pass: every level goes back.
        nemochonk-422b-1225: ``short`` (``formhp_short_room.Ask``) = that pass is a short one -- what the card has free now, its lent levels with it, less what the driver has to give for the pass
        and what stays free beside it. ``decode`` = nothing waits and no pass runs: what has to stay free is measured (:meth:`_beside_a_decode_mib`); where that is off (:func:`rest_on`) the lend fills down to
        :func:`decode_line_mib`. None at all once the lend was stopped (:meth:`stop`)."""
        if self.stopped is not None:
            return 0
        free = free_for_rows_mib() if short is not None and now_bound_on() else None
        if free is not None:
            backed = max(0, int(getattr(self.arena, "backed_to", self.k_now)) - self.k_boot)
            have = float(free) + max(backed, self.lent_levels()) * self.level_bytes / MIB - float(short.rest_mib) - float(short.net_mib)
            return max(0, min(self.levels_lendable(), self.levels_for(max(0.0, have))))
        free = free_for_rows_mib() if decode and need_mib is not None and now_bound_on() and not rest_on() else None
        if free is not None:
            free += _kv_parked_mib()
            # the driver's free bytes ARE the room of a decode (422B: the post of the start carried 10 levels, 1 947 MiB stood free beside them -- with the short passes some level
            # always stays lent, and the post is measured only while none is)
            backed = max(0, int(getattr(self.arena, "backed_to", self.k_now)) - self.k_boot)
            have = float(free) + max(backed, self.lent_levels()) * self.level_bytes / MIB - decode_line_mib() - STAGING_MIB
            cap, most = max(0, self.k_max - self.k_boot), _most_levels()
            return max(0, min(_env_int("FLLIPER_FORMHP_LEND_ROWS_MAX_LEVELS", cap), cap if most is None else min(cap, most), self.levels_for(max(0.0, have))))
        idx = _kv_index_idle_mib()
        if need_mib is None:
            return max(0, min(self.levels_lendable(), self.levels_for(idx)))     # k48 (iii): the K/V index rows nobody holds or wants stay lendable
        if float(need_mib) >= FRESH_WIDE_MIB and float(kept_mib) <= 0.0 and _rest.missed() is None:
            need_mib = float(need_mib) + POOL_GROWTH_MIB
        room = float(self.pass_post_mib) - max(0.0, float(kept_mib)) - max(0.0, float(need_mib)) + idx
        keep = max(0, min(self.levels_lendable(), self.levels_for(max(0.0, room))))
        # nemochonk-422b-1223: the post was measured once, in a fresh decode -- what torch keeps since then is not in it (nacht24: post 4 051 MiB, the driver
        # had 2 236 free beside 9 lent levels, "9 may stay" beside a pass of 1 920: 17 MiB left at its peak; 18 such passes in 20 minutes). What the card has NOW
        # above the plan line, with the lent levels given back, is the bound: levels stay in what the pass leaves of it
        free = free_for_rows_mib() if keep > 0 and now_bound_on() else None
        if free is not None:
            free += _kv_parked_mib() if decode else 0.0                        # (what a conversation is about to get is off already: driver_free_mib)
            backed = max(0, int(getattr(self.arena, "backed_to", self.k_now)) - self.k_boot)
            have = float(free) + max(backed, self.lent_levels()) * self.level_bytes / MIB - max(0.0, float(need_mib))
            rest = PLAN_LINE_MIB + _rest.user_reserve_mib()
            if rest_on():
                rest = self._beside_a_decode_mib(float(free)) if decode else _rest.pass_rest_mib() + _rest.user_reserve_mib() + _beside_a_pass_mib()
            line, keep = min(keep, self.levels_for(max(0.0, have - PLAN_LINE_MIB))), min(keep, self.levels_for(max(0.0, have - rest)))
            self._count_rest(not decode, keep, line, rest)
        return keep

    def _count_rest(self, a_pass: bool, keep: int, line: int, rest: float) -> None:
        """How many levels stand by the measured rest and how many the plan line would have left: a line whenever the difference changes, at most one in HEIGHT_SAY_S."""
        c, now = self.rest_said.setdefault(a_pass, [0, 0, 0, None, -1e9]), _mono()
        c[0], c[1], c[2] = c[0] + 1, c[1] + keep, c[2] + line
        if keep - line != c[3] and now - c[4] >= HEIGHT_SAY_S:
            c[3], c[4] = keep - line, now
            logger.info("%s REST beside %s: %.0f MiB stay free, %d levels may stand, %d by the plan line %.0f (%s; so far %.1f against %.1f in the middle of %d looks)", MARK, "a pass" if a_pass else "a decode", rest, keep,
                        line, PLAN_LINE_MIB, _rest.text() if a_pass else f"{self.seats} request(s)", c[1] / c[0], c[2] / c[0], c[0])

    # -- the height a lend grows back to (nemochonk-1222) ------------------------------------------------------------------------------
    def note_extend(self, need_mib: Optional[float], now: Optional[float] = None, short: Optional[Any] = None) -> int:
        """An extend batch launches, whether levels stand or not: what its DECIDED need leaves of the lend (:meth:`keep_levels`) goes into the window. An
        extend of the prefill still open joins its entry (the fewest levels, the last moment); a prefill older than STAND is a new one -- a queue that
        never empties must not become one entry. -> the levels it leaves."""
        t = _mono() if now is None else float(now)
        keep = int(self.keep_levels(need_mib, _kept_pool_mib(), short))
        stand, window = height_settings()
        if self.take_open and self.takes and t - self.takes[-1][0] <= stand:
            self.takes[-1] = (t, min(keep, self.takes[-1][1]))
        else:
            self.takes.append((t, keep))
        if self.take_open and self.left:
            self.left[-1] = min(self.left[-1], keep)        # (a pass of the prompt that is being read)
        else:
            self.left.append(keep)
        self.take_open = True
        self._trim_takes(t, window)
        return keep

    def pause_levels(self) -> Optional[int]:
        """ds41-1229: the most levels that stand in a pause (:data:`PAUSE_ENV`), None = no prompt has come yet."""
        return min(self.left) if self.left else None

    def _trim_takes(self, now: float, window: float) -> None:
        while self.takes and now - self.takes[0][0] > window:
            self.takes.popleft()

    def height(self, now: Optional[float] = None) -> Optional[int]:
        """The most levels a grow may reach now, None = no bound (the rule off, or too few prefills in the window to bind): the largest level the prefills
        of the last WINDOW seconds took at most WINDOW / STAND times. While a prefill is open its own cut holds as well (nothing it took grows back
        between its chunks)."""
        t = _mono() if now is None else float(now)
        stand, window = height_settings()
        if stand <= 0.0:
            return None
        self._trim_takes(t, window)
        spare = int(window / stand)
        left = sorted(k for _t, k in self.takes)
        h: Optional[int] = left[spare] if len(left) > spare else None
        if self.take_open and self.takes:
            h = self.takes[-1][1] if h is None else min(h, self.takes[-1][1])
        return h

    def _say_height(self, h: int, keep: int, now: float) -> None:
        """One line per change of the height that holds a grow back, at most one in HEIGHT_SAY_S."""
        said, t = self.height_said
        self.stats["height_held"] = self.stats.get("height_held", 0) + 1
        if h == said or (t > 0.0 and now - t < HEIGHT_SAY_S):
            return
        self.height_said = (h, now)
        stand, window = height_settings()
        logger.info("%s HEIGHT %d of %d levels: %d of the %d prefill(s) in the last %.0f s left fewer than %d -- a level grows back unless they took it more "
                    "than once in %.0f s (%s, %s)", MARK, h, keep, sum(1 for _t, k in self.takes if k < keep), len(self.takes), window, keep, stand,
                    HEIGHT_STAND_ENV, HEIGHT_WINDOW_ENV)

    def standby_above(self, keep: int) -> int:
        """Lent experts WITH a standby at or above the cut of ``keep`` levels -- what the switch of a give-back moves."""
        n = 0
        for l, d in self.standby.items():
            cut = self.cut_row(int(l), keep)
            rows = self.lent_row.get(l, {})
            n += sum(1 for e in d if int(rows.get(e, cut)) >= cut)
        return n

    def occupied_above(self, keep: int) -> int:
        """Experts in lent rows at or above the cut of ``keep`` levels (standby and unbacked; an unbacked one of unknown row counts)."""
        n = 0
        for l, d in self.lent_row.items():
            cut = self.cut_row(int(l), keep)
            n += sum(1 for _e, r in d.items() if int(r) >= cut)
        for l, d in self.unbacked.items():
            n += sum(1 for e, r in d.items() if int(r) < 0 and e not in self.lent_row.get(l, {}))
        return n

    def bound_gen(self) -> Tuple[int, int, int]:
        return (int(self.k_now), 1 if self.draining else 0, int(getattr(self.arena, "plan_gen", 0)))

    # -- the standby book (S3) ----------------------------------------------------------------------------------------------------------
    def standby_rows(self) -> Dict[Tuple[int, int], Set[int]]:
        """(tier, layer) -> the 3080 rows reserved as standby of a lent expert (no other expert is placed there)."""
        out: Dict[Tuple[int, int], Set[int]] = {}
        for l, d in self.standby.items():
            for _e, (tr, row) in d.items():
                out.setdefault((int(tr), int(l)), set()).add(int(row))
        return out

    def lent_experts(self, layer: int) -> Set[int]:
        return set(self.standby.get(int(layer), {}).keys())

    def note_moves(self, moves: Sequence[Tuple[int, int, int, int, int, int]]) -> None:
        """A committed job's moves (layer, expert, source tier, source row, destination tier, destination row): an expert that comes INTO a lent row
        from a 3080 keeps that 3080 row as its standby; an expert that LEAVES a lent row drops its standby (a give-back lands on it, or the expert
        went elsewhere: the row is no standby any more)."""
        for m in moves:
            l, e, st_, sa, dt, da = (int(x) for x in m[:6])
            d = self.standby.get(l)
            into_lent = dt == TIER_HOST and self.is_lent_row(l, da)
            if dt == TIER_HOST and da >= int(self.arena.mapped_rows(l)):
                self.stats["into_unmapped"] = self.stats.get("into_unmapped", 0) + 1
                if self.stats["into_unmapped"] <= 8:
                    logger.error("%s MOVE INTO AN UNMAPPED ROW: layer %d expert %d was switched to 5090 row %d, %d are mapped -- its weights are not there (this must not happen: a give-back passed a move)",
                                 MARK, l, e, da, int(self.arena.mapped_rows(l)))
            if d and dt != TIER_HOST and da >= 0:
                # k48: a move that lands on ANOTHER lent expert's standby overwrites its bytes -- that expert has no switch back any more
                for e2, (tr2, row2) in list(d.items()):
                    if e2 != e and tr2 == dt and row2 == da:
                        d.pop(e2, None)
                        self.unbacked.setdefault(l, {})[e2] = int(self.lent_row.get(l, {}).get(e2, -1))
                        self.stats["standby_overwritten"] += 1
                        if self.stats["standby_overwritten"] <= 8:
                            logger.warning("%s STANDBY OVERWRITTEN: layer %d expert %d lands on tier %d row %d, the standby of lent expert %d -- that expert "
                                           "stays in its lent row until the exchange moves it out (no unmap under it)", MARK, l, e, dt, da, e2)
            if d is not None and e in d and not into_lent:
                d.pop(e, None)
            u = self.unbacked.get(l)
            if u is not None and e in u and not into_lent:
                u.pop(e, None)
            lr_ = self.lent_row.get(l)
            if lr_ is not None and e in lr_ and not into_lent:
                lr_.pop(e, None)
            if into_lent:
                self.lent_row.setdefault(l, {})[e] = int(da)
                if st_ != TIER_HOST and sa >= 0 and st_ not in getattr(self, "no_standby_tiers", ()):      # (deepseek-v41-1227: a V100 keeps no copy of who left it: formhp_heat_order)
                    # nemochonk-422b-1222: a CPU expert's row in RAM keeps its bytes just as a 3080's row does (the switch back is the exchange's zero-copy
                    # demote onto it); the RAM exchange leaves the row alone while it is a standby (standby_rows)
                    self.standby.setdefault(l, {})[e] = (st_, sa)
                    if u is not None:
                        u.pop(e, None)
                    self.stats["fills"] += 1
                else:
                    # into a lent row without a 3080 row behind it (k48: the exchange places only 3080 experts there): no switch can take it back
                    self.unbacked.setdefault(l, {})[e] = int(da)
                    self.stats["no_standby"] += 1
                    if self.stats["no_standby"] <= 8:
                        logger.warning("%s NO STANDBY: layer %d expert %d entered lent row %d from tier %d row %d -- no switch takes it back; the unmap waits "
                                       "until the exchange moves it out", MARK, l, e, da, st_, sa)

    # -- grow (S3) ----------------------------------------------------------------------------------------------------------------------
    def grow(self, levels: int, why: str = "") -> int:
        """Map ``levels`` lent levels (rows a layer + levels); book them inside the pass post. -> rc (0 = mapped, or nothing to do)."""
        if self.disabled or self.back_job is not None:
            return 0
        k = min(self.k_max, self.k_boot + max(0, int(levels)))
        if k <= self.k_now:
            return 0
        self.late = None
        prep = getattr(self.arena, "prepare", None)
        page_ms = ""
        if callable(prep) and grow_async_on():
            # nemochonk-1221 (k48 (i) d): the rows are backed by the page thread beside the rounds; this tick switches on what is backed
            st = prep(k)
            if self.claimed_levels() != self.booked_levels:
                self._book()
            if st == "refused":
                self.stats["refused"] += 1
                job = getattr(self.arena, "_job", None) or {}
                logger.warning("%s GROW: the page thread could not back level %d (%s) -- the levels backed so far are switched on, the next look "
                               "retries", MARK, int(getattr(self.arena, "backed_to", 0)) - self.k_boot, job.get("error"))
            k = min(k, int(getattr(self.arena, "backed_to", k)))
            if k <= self.k_now:
                return 0                                 # nothing backed beyond what stands yet: the page thread maps, a later tick switches on
            job = getattr(self.arena, "_job", None) or {}
            page_ms = f"; rows backed beside the rounds by the page thread ({int(job.get('levels', 0))} levels in {float(job.get('ms', 0.0)):.0f} ms so far)"
            if k >= int(job.get("target", k + 1)):          # the order's last level: what all of them took
                page_ms += fill_text(job.get("parts"))
        lv0 = self.lent_levels()
        named = self.guard.still_named() if self.guard is not None else None
        if named:
            self.guard.refuse(named, why)
            return 4
        t0 = time.perf_counter()
        try:
            self.arena.set_k_cap(k)
            rc = int(self.arena.set_rows(k))
        except Exception as exc:  # noqa: BLE001 -- the lend stops, nothing was mapped (set_rows rolls back on a failure)
            self.disabled = f"grow raised {type(exc).__name__}: {exc}"
            logger.error("%s DISABLED: %s", MARK, self.disabled)
            return -1
        ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            self.stats["refused"] += 1
            try:
                self.arena.set_k_cap(self.k_now)
            except Exception:  # noqa: BLE001
                pass
            logger.warning("%s GROW refused rc=%d (%d -> %d levels, %s): the pass post stays empty this decode", MARK, rc, self.lent_levels(), k - self.k_boot, why)
            return rc
        self.stats["grows"] += 1
        self.stats["grow_ms"] += ms
        self._book()
        logger.info("%s GROW %d -> %d lent levels (rows a layer +%d, %.0f MiB inside the pass post) in %.1f ms (%s)%s", MARK, lv0, self.lent_levels(),
                    self.lent_levels(), self.lent_levels() * self.level_bytes / MIB, ms, why, page_ms)
        return 0

    def claimed_levels(self) -> int:
        """Lent levels whose bytes are on the card or on their way: switched on, backed by the page thread, or the target of its running job."""
        a = self.arena
        up = max(int(getattr(a, "backed_to", 0) or 0) - self.k_boot, 0)
        job = getattr(a, "_job", None)
        if isinstance(job, dict) and not job["cancel"] and not job["done"].is_set():
            up = max(up, int(job["target"]) - self.k_boot)
        return max(self.lent_levels(), up)

    def _book(self) -> None:
        """nemochonk-422b-1223: booked BEFORE they are claimed. The page thread (formhp_lend_vmm.prepare) maps levels beside the rounds, the book took them only once they
        were switched on: device 23.12., 12 levels on the card, 9 in the book, 944 MiB unbooked and 9 MiB left at a pass's peak."""
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            self.booked_levels = self.claimed_levels()
            mib = self.booked_levels * self.level_bytes / MIB
            # nemochonk-422b-1225: rows that are backed are missing from the driver's free bytes already -- a live scope decision must not take them off a second time (422B: the encode of
            # an image, 486 MiB, refused beside 1 856 free). Levels still on their way are not, so they count until they are there
            there = max(0, int(getattr(self.arena, "backed_to", self.k_now)) - self.k_boot) >= self.booked_levels
            _fvl.rows_room(self.pass_post_mib + _kv_index_idle_mib())       # ds41-1228: what was measured free for them, before they are booked
            if there:
                _fvl.hold(LEDGER_NAME, mib, lent=True, reserved=True)
            else:
                _fvl.hold(LEDGER_NAME, mib, lent=True)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if self.net_need is not None:
            self.net_for_pass(self.net_need, self.net_short)      # nemochonk-1222: the levels changed -- the net is what is still to give back for the pass

    def net_for_pass(self, need_mib: Optional[float], short: Optional[Any] = None) -> float:
        """nemochonk-1222 (d980a03d27: "OVERBOOKED ... by 82 MiB (a hold of 'prefill chunk (FORMHP-CHUNK-FIT need)' made it so; open
        scopes={... 'lend rows (FORMHP-LEND-ROWS)': 4908, 'prefill chunk (FORMHP-CHUNK-FIT need)': 1399}" and 144 ms later "GIVE-BACK done ... an
        extend batch launches; 29 levels stay lent"): the decided pass of ``need_mib`` books its chunk hold while the lent levels above its cut
        (:meth:`keep_levels`) are still mapped -- they go back before it launches (:func:`before_prefill`), so that part of the hold IS the lend's
        bytes: booked once (formhp_vram_ledger.lend_net) until the give-back unmapped them (:meth:`_book` re-nets what is still to come) or the pass
        launches (:func:`before_prefill`: every way out ends the net). -> the MiB netted."""
        keep = self.keep_levels(need_mib, _kept_pool_mib(), short)
        mib = max(0, self.claimed_levels() - int(keep)) * float(self.level_bytes) / MIB
        self.net_need, self.net_short = None if need_mib is None else float(need_mib), short
        _ledger_net(mib)
        return float(mib)

    # -- give back (S4) -----------------------------------------------------------------------------------------------------------------
    def back_moves(self, drv: Any = None, keep: int = 0) -> List[Tuple[int, int, int, int, int, int]]:
        """The switch of the lent experts at or above the cut of ``keep`` levels back onto their standby rows: (layer, expert, host, its lent row,
        standby tier, standby row). keep 0 = every lent expert."""
        drv_tables = getattr(getattr(drv, "executor", None), "tables", None)
        out = []
        for l, d in sorted(self.standby.items()):
            cut = self.cut_row(int(l), keep)
            for e, (tr, row) in sorted(d.items()):
                cur = int(drv_tables.slot_of[l][e]) if drv_tables is not None else int(self.lent_row.get(l, {}).get(e, -1))
                if keep > 0 and 0 <= cur < cut:
                    continue                                   # in a level that stays
                out.append((int(l), int(e), TIER_HOST, cur, int(tr), int(row)))
        return out

    def give_back_start(self, drv: Any, why: str = "", keep: int = 0) -> bool:
        """Launch the switch (zero-copy) of the lent experts above the cut of ``keep`` levels onto their standbys (Basalt's shrink to ``keep_bytes``,
        expert_cache.cpp:286). -> True when there is nothing more to launch (launched, or no lent expert there); False = the driver is busy.

        nemochonk-1222 (d980a03d27: "GIVE-BACK launched: 1142 lent experts ... (the hold file)" and never done -- ONE switch record carries
        at most the control's capacity (formhp_control DEFAULT_MAX_CELLS 1024 cells, one cell a move); the flip's preflight refused it as "exceeds the
        control capacity" at every boundary (publish_busy 6 -> 17995 a minute), the switch job stood forever, every extend batch waited 2 s): the
        switch goes out in parts of at most the capacity -- the next part at the next step, once this one committed (:func:`_back_step`)."""
        keep = max(0, min(int(keep), self.lent_levels()))
        if self.lent_levels() <= keep or self.back_job is not None:
            return True
        self.draining = True
        self.keep_target = keep
        mv = self.back_moves(drv, keep)
        if not mv:
            return True
        if getattr(drv, "job", None) is not None or getattr(drv, "state", "idle") != getattr(drv, "IDLE", "idle"):
            return False
        cap = switch_cap(drv)
        part = mv[:cap]
        n0 = int(getattr(drv, "next_job", 0) or 0)
        ok = bool(drv.bufswap_flip(part))
        if not ok:
            return False
        self.back_job = n0
        if not self.back_t0:
            self.back_t0 = time.perf_counter()
        self.stats["back_moves"] += len(part)
        if len(part) < len(mv):
            self.stats["back_parts"] = self.stats.get("back_parts", 0) + 1
        logger.info("%s GIVE-BACK launched: %d lent experts onto their standby rows (%s%s%s)", MARK, len(part), why,
                    f"; {keep} of {self.lent_levels()} levels stay" if keep > 0 else "",
                    f"; a part: {len(mv)} to switch, one record carries {cap} cells -- the rest at the next step" if len(part) < len(mv) else "")
        return True

    def next_switch(self) -> bool:
        """At a free boundary of the driver: the switch of the give-back that waits goes out. Nothing is unmapped here. -> it did."""
        drv, keep, why = self.want
        keep = min(int(keep), int(self.keep_target)) if self.draining else int(keep)
        return self.back_job is None and self.standby_above(keep) > 0 and self.give_back_start(drv, why, keep=keep) and self.back_job is not None

    def stand_in_line(self, want: Optional[Tuple[Any, int, str]]) -> None:
        """``want`` = (driver, levels that stay, why): the driver was busy, a prompt waits. None: nobody waits, or the switch is on its way."""
        if want is None and self.want is not None:
            line_up(self.want[0], self.next_switch, False)
        elif want is not None:
            line_up(want[0], self.next_switch)
        self.want = want

    def give_back_done(self, drv: Any) -> bool:
        """The switch's job finished (the driver idle, no job of ours open)."""
        if self.back_job is None:
            return self.standby_above(self.keep_target) == 0
        job = getattr(drv, "job", None)
        return job is None or int(getattr(job, "id", -1)) != int(self.back_job)

    def standby_any(self) -> bool:
        return any(bool(d) for d in self.standby.values())

    def unbacked_any(self) -> int:
        return sum(len(d) for d in self.unbacked.values())

    def table_above(self, drv: Any, keep: int) -> List[Tuple[int, int, int]]:
        """k48 (9f22f5027f): (layer, expert, row) of every expert the DRIVER'S tables place on the 5090 at or above the cut of ``keep`` levels --
        the ground truth the books (``standby`` / ``lent_row``, fed by the committed moves) must agree with before a level is unmapped. [] without
        tables. Never raises."""
        try:
            import numpy as np

            tb = getattr(getattr(drv, "executor", None), "tables", None)
            if tb is None:
                return []
            T, S = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
            out: List[Tuple[int, int, int]] = []
            for l in range(int(T.shape[0])):
                cut = self.cut_row(l, keep)
                for e in np.nonzero((T[l] == TIER_HOST) & (S[l] >= cut))[0].tolist():
                    out.append((int(l), int(e), int(S[l, e])))
            return out
        except Exception:  # noqa: BLE001 -- unreadable tables: the books decide (named once)
            if not self.stats.get("table_unread"):
                logger.warning("%s the driver's tables could not be read for the give-back check -- the books decide", MARK)
            self.stats["table_unread"] = self.stats.get("table_unread", 0) + 1
            return []

    def give_back_finish(self, why: str = "", drv: Any = None) -> int:
        """Unmap the lent levels above the cut of ``keep_target`` once no expert there is referenced (every one switched back) -- by the books AND by the
        driver's tables (``drv``). -> rc."""
        keep = max(0, int(self.keep_target))
        if self.standby_above(keep):
            return -2   # a lent expert still sits above the cut: never unmap under it
        if drv is not None:
            above = [t for t in self.table_above(drv, keep) if t[1] not in self.standby.get(t[0], {})]
            if above:
                self.stats["table_refusals"] = self.stats.get("table_refusals", 0) + 1
                if self.stats["table_refusals"] <= 8 or self.stats["table_refusals"] % 256 == 0:
                    logger.error("%s GIVE-BACK refused: the tables place %d expert(s) at or above the cut of %d levels that no book names (first %s) -- "
                                 "those levels stay mapped (%s; never unmap under an expert)", MARK, len(above), keep, above[:6], why)
                for l, e, r in above:
                    self.unbacked.setdefault(l, {})[e] = r
                    self.lent_row.setdefault(l, {})[e] = r
                return -4
        if self.occupied_above(keep):
            self.stats["unbacked_refusals"] += 1
            if self.stats["unbacked_refusals"] <= 8:
                logger.error("%s GIVE-BACK refused: expert(s) sit in lent rows above the cut of %d levels without a standby (%s) -- those levels stay "
                             "mapped (%s)", MARK, keep, {l: sorted(d) for l, d in self.unbacked.items() if d}, why)
            return -3   # never unmap under an expert
        return self._unmap_to(keep, why)

    def _unmap_to(self, keep: int, why: str) -> int:
        if self.lent_levels() <= keep:
            self.back_job = None
            self.draining = False
            self.keep_target = 0
            self.clock.clear()
            return 0
        self.clock.stop()
        t0 = time.perf_counter()
        try:
            rc = int(self.arena.set_rows(self.k_boot + keep))
            if rc == 0:
                self.arena.set_k_cap(self.k_boot + keep)
        except Exception as exc:  # noqa: BLE001
            self.disabled = f"give-back unmap raised {type(exc).__name__}: {exc}"
            logger.error("%s DISABLED: %s", MARK, self.disabled)
            return -1
        self.cut_gen += 1
        self.cuts.append((self.cut_gen, int(keep)))              # (also after a failed one: some of the rows may be gone)
        ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            logger.error("%s GIVE-BACK unmap rc=%d: the lent levels stay mapped (%s)", MARK, rc, why)
            return rc
        tot = (time.perf_counter() - self.back_t0) * 1e3 if self.back_t0 else ms
        self.back_job = None
        self.back_t0 = 0.0
        self.draining = False
        self.keep_target = 0
        self.back_t_end = _mono()
        self.stats["backs"] += 1
        self.stats["partial_backs"] += 1 if keep > 0 else 0
        self.stats["back_ms"] += tot
        self._book()
        logger.info("%s GIVE-BACK done: the lent levels unmapped in %.1f ms (switch + unmap %.1f ms since the launch, %s%s)%s", MARK, ms, tot, why,
                    f"; {keep} levels stay lent" if keep > 0 else "", self.clock.text(getattr(self.arena, "last_back", None)))
        self.clock.clear()
        return 0


# -- module API (the hooks) ----------------------------------------------------------------------------------------------------------------
def build(arena: Any, *, pass_post_mib: float = 0.0) -> Optional[LendRows]:
    """The arena-only lend over ``arena`` (a relatticed ``ArenaRows``); None (named) when no field took the lattice. Never raises."""
    try:
        if arena is None or not bool(getattr(arena, "elastic", False)):
            census = ""
            try:
                census = str(arena.census()) if arena is not None else "no arena"
            except Exception:  # noqa: BLE001
                census = str(getattr(arena, "reason", "") or "")
            logger.warning("%s OFF: the host arena took no row lattice (%s) -- the decode-idle posts stay empty", MARK, census[:400])
            _INSTALLED["lend"] = None
            return None
        lend = LendRows(arena, pass_post_mib=pass_post_mib)
        _INSTALLED["lend"] = lend
        logger.info("%s", lend.line())
        return lend
    except Exception as exc:  # noqa: BLE001 -- the lend stays off, the boot goes on
        logger.warning("%s OFF: build failed: %s: %s", MARK, type(exc).__name__, exc)
        _INSTALLED["lend"] = None
        return None


def installed() -> Optional[LendRows]:
    return _INSTALLED["lend"]


def cut_gen() -> int:
    """The number of the last unmap of lent levels (0 = no lend): a copy into a 5090 row remembers it at its launch."""
    lend = _INSTALLED["lend"]
    return int(getattr(lend, "cut_gen", 0) or 0) if lend is not None else 0


def lost_since(gen: int, layer: int, row: int) -> bool:
    """:meth:`LendRows.lost_since` of the installed lend; False without one. An unreadable book counts as lost: the move is planned again, nothing wrong is ever switched to."""
    lend = _INSTALLED["lend"]
    if lend is None:
        return False
    try:
        return bool(lend.lost_since(gen, layer, row))
    except Exception:  # noqa: BLE001
        return True


def standby_rows() -> Dict[Tuple[int, int], Set[int]]:
    """The exchange's reserved rows add these (formhp_bufswap_exec.reserved): a standby row is no spare."""
    lend = _INSTALLED["lend"]
    return lend.standby_rows() if lend is not None else {}


def lent_mask_rows(layer: int) -> Optional[int]:
    """The first lent row of ``layer`` while lent levels are mapped (rows at or above it are LENT), else None."""
    lend = _INSTALLED["lend"]
    if lend is None or lend.lent_levels() <= 0:
        return None
    return lend.boot_rows(int(layer))


#: nemochonk-422b-1223 (device 23.12.: a switch sent into the idle was acked only with the next round, the pass behind it waited 2 s for the levels,
#: launched beside them and ended in "CUDA out of memory", 3 863 MiB needed beside 3 132 lent): a switch job older than STUCK_S is no way back for the levels
#: (:func:`returnable_bytes`); a pass that does not fit without them waits up to BACK_WAIT_MAX_S, the cards woken again every REWAKE_S
STUCK_S, BACK_WAIT_MAX_S, REWAKE_S = 0.5, 10.0, 0.05


def _exchange_driver() -> Any:
    sc = sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    try:
        ref = getattr(sc, "_EXCHANGE", [None])[0] if sc is not None else None
        return ref() if ref is not None else None
    except Exception:  # noqa: BLE001 -- no driver to ask
        return None


def job_stuck_s(drv: Any) -> float:
    """Seconds the exchange's open job has been under way; 0.0 = none open, or its start is not known."""
    job = getattr(drv, "job", None)
    t = getattr(job, "t_plan", None)
    return max(0.0, time.monotonic() - float(t)) if job is not None and isinstance(t, (int, float)) and t > 0 else 0.0


def _wake_again(drv: Any, n: int) -> None:
    """The cards that owe the ack of the open record are woken once more (no round is in flight here), the parities in turn. Never raises."""
    try:
        ctl = getattr(drv, "control", None)
        wake = getattr(ctl, "_wake_idle_peers", None)
        if wake is None or getattr(drv, "job", None) is None:
            return
        wake(n % 2)
        fc = sys.modules.get("flliper.srt.layers.moe.formhp_control")      # (loaded with the control it belongs to; no import inside a wait)
        if fc is not None:
            fc._ring_ctrl()
    except Exception as exc:  # noqa: BLE001 -- the wait goes on without it
        if n == 0:
            logger.warning("%s the cards could not be woken again: %s: %s", MARK, type(exc).__name__, exc)


def _owed(drv: Any) -> str:
    """Whose ack the open record lacks (for the defect line)."""
    try:
        fc, ctl, job = sys.modules.get("flliper.srt.layers.moe.formhp_control"), drv.control, drv.job
        if job is None or fc is None:
            return ""
        lack = [f"seat {s} (rank {p})" for s, p in enumerate(sorted(ctl.ex.geometry.peers))
                if not fc.seq_not_older(ctl.ex._read_u32(ctl.layout.ack_flag(s)), ctl.want)]
        return f"; job {getattr(job, 'id', '?')} open {job_stuck_s(drv):.1f} s in state {getattr(drv, 'state', '?')}, no ack from {', '.join(lack) or 'nobody'}"
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def _lent_back_bytes() -> int:
    """nemochonk-422b-1222: the lent levels' bytes an extend batch gets back before it launches (:func:`before_prefill`): part of the card's free room for the
    decision about its width -- without them the first chunk of a prompt behind a decode was priced against a full card. 0 without a lend. Never raises."""
    lend = _INSTALLED["lend"]
    try:
        if lend is None or lend.disabled or lend.unbacked_any():
            return 0
        if lend.late is not None:
            if lend.lent_levels() >= lend.late:
                return 0
            lend.late = None
        if job_stuck_s(_exchange_driver()) >= STUCK_S:
            lend.stats["stuck_not_counted"] = lend.stats.get("stuck_not_counted", 0) + 1
            return 0                                         # nemochonk-422b-1223: a switch nobody answers -- its levels do not come back before this pass: a narrower one
        return int(lend.lent_levels() * lend.level_bytes)
    except Exception:  # noqa: BLE001
        return 0


def returnable_bytes() -> int:
    """What the driver gets before an extend batch launches: the lent levels (:func:`_lent_back_bytes`) and the pages of conversations that are over (formhp_kv_index_vmm.room_bytes). Never raises."""
    return _lent_back_bytes() + _kv_room(0)


def _pages_first(need_mib: Optional[float]) -> None:
    """What the driver is short of for the pass comes from the pages of conversations that are over, as far as they go: they cost nobody an expert. (Counted in :func:`returnable_bytes`, so also where no lend is.)"""
    free = driver_free_mib() if need_mib is not None and _kv_room(0) > 0 else None
    if free is not None:
        _kv_room((float(need_mib) + PLAN_LINE_MIB - free) * MIB)


def _kv_room(give: float) -> int:
    try:
        from flliper.srt import formhp_kv_index_vmm as _kiv

        return _kiv.room_bytes(int(give))
    except Exception:  # noqa: BLE001
        return 0


def note_moves(moves: Any) -> None:
    lend = _INSTALLED["lend"]
    if lend is not None and moves:
        try:
            lend.note_moves(moves)
        except Exception:  # noqa: BLE001 -- the book is an annotation of a committed job; a failure disables the lend (named)
            lend.disabled = "note_moves raised"
            logger.exception("%s note_moves failed: the lend stops growing (give-backs go on)", MARK)


def _kv_index_idle_mib() -> float:
    """k48 (iii): MiB of K/V index rows the cap released and the controller does not want back (formhp_kv_index_vmm.idle_mib_for_lend) -- room the lend
    fills beside the pass post; it shrinks first when the K/V grows (the K/V first, the expert tail yields). 0 without the elastic index. Never raises."""
    try:
        from flliper.srt import formhp_kv_index_vmm as _kiv

        idle = float(_kiv.idle_mib_for_lend())
    except Exception:  # noqa: BLE001
        idle = 0.0
    sp = sys.modules.get("flliper.srt.formhp_seat_pages")            # (FORMHP-SEAT-PAGES: the pages of seats nobody sits on)
    try:
        return idle + (0.0 if sp is None else float(sp.idle_mib_for_lend()))
    except Exception:  # noqa: BLE001
        return idle


def _most_levels() -> Optional[int]:
    """The levels that may stand at the most while somebody waits who would otherwise take what the owner of the card keeps free (formhp_seat_pages.OwnersPart), whatever the passes would leave standing; None = nobody does."""
    told = [m.most_levels() for m in (sys.modules.get(f"flliper.srt.{n}") for n in ("formhp_seat_pages", "formhp_keys_rest", "formhp_kv_index_vmm")) if m is not None and hasattr(m, "most_levels")]
    told = [int(n) for n in told if n is not None]
    return min(told) if told else None


def _kv_owed_mib() -> float:
    """MiB that are free by the driver's word and already the K/V tables' (formhp_kv_index_vmm.owed_bytes). Never raises."""
    try:
        from flliper.srt import formhp_kv_index_vmm as _kiv

        return _kiv.owed_bytes() / MIB
    except Exception:  # noqa: BLE001
        return 0.0


def _kv_parked_mib() -> float:
    """MiB the driver does not call free and a lent row gets all the same while somebody decodes (formhp_kv_index_vmm.parked_bytes). Never raises."""
    try:
        from flliper.srt import formhp_kv_index_vmm as _kiv

        return _kiv.parked_bytes() / MIB
    except Exception:  # noqa: BLE001
        return 0.0


NOW_BOUND_ENV = "FLLIPER_FORMHP_LEND_ROWS_NOW_BOUND"


def pause_on() -> bool:
    """``FLLIPER_FORMHP_LEND_PAUSE`` (default ON, read at every tick of a pause): the levels the next prompt is likely to need go back while nobody writes; 0 = in front of its first pass, which waits for them."""
    return str(os.environ.get(PAUSE_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def rest_on() -> bool:
    """``FLLIPER_FORMHP_LEND_ROWS_REST`` (default ON, read at every question): what stays free beside lent rows is measured; 0 = the plan line."""
    return str(os.environ.get(REST_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _beside_a_pass_mib() -> float:
    """MiB booked to run beside a prompt's pass (a copy-down, the state check, the exchange's staging): the plan line held them before."""
    cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
    try:
        return float(sum(cf.side_transient_bytes())) / MIB if cf is not None else STAGING_MIB
    except Exception:  # noqa: BLE001 -- unreadable: the staging room
        return STAGING_MIB


def now_bound_on() -> bool:
    """``FLLIPER_FORMHP_LEND_ROWS_NOW_BOUND`` (default ON): the levels beside a pass follow the driver's free bytes of this moment too; 0 = the post alone."""
    return str(os.environ.get(NOW_BOUND_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def driver_free_mib() -> Optional[float]:
    """The driver's free MiB on this card now, less what the K/V tables are about to take of them; None off a card. torch's own cache is NOT counted: a block of another stream or beside a live one serves nobody."""
    try:
        import torch

        return float(torch.cuda.mem_get_info()[0]) / MIB - _kv_owed_mib() if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 -- unreadable: the post decides alone, as before
        return None


def _seats_coming_mib() -> float:
    """MiB of the pages a request is about to sit on (formhp_seat_pages.SeatPages.coming_bytes): free by the driver's word, no part of what is idle any more, and laid at one of the next turns, whatever is lent. Never raises."""
    sp = sys.modules.get("flliper.srt.formhp_seat_pages")
    try:
        return 0.0 if sp is None else float(sp.coming_mib_for_lend())
    except Exception:  # noqa: BLE001
        return 0.0


def _keys_coming_mib() -> float:
    """MiB of the index keys at rest a request waits for, and of the rows the pool is to grow by (formhp_kv_index_vmm.coming_mib_for_lend). Never raises."""
    try:
        from flliper.srt import formhp_kv_index_vmm as _kiv

        return float(_kiv.coming_mib_for_lend())
    except Exception:  # noqa: BLE001
        return 0.0


def decode_needs_mib() -> Optional[float]:
    """What the answers under way may still take of the card's free memory (:attr:`LendRows.bare`: the most such a decode has taken, less what this one has already, and what gets no second try); None = nobody has seen one long
    enough, or there is no lend. For who takes memory beside them (formhp_keys_rest)."""
    lend = _INSTALLED["lend"]
    return None if lend is None or lend.bare is None else max(0.0, float(lend.bare))


def free_for_rows_mib() -> Optional[float]:
    """What lent rows may reckon with of :func:`driver_free_mib`: a seat's pages that are on their way are off as well, and so are the index keys a request waits for. (Not in :func:`driver_free_mib` itself: who brings
    the keys back asks that one, and would count them twice.)

    WHY. The 422B, 720 MiB free beside 22 lent levels, two requests waited for 640 MiB of pages. The seats let the lend go first, for a tenth of a second; the pass of 64 rows that began in it was looked at with all 720 free
    (68 for it, 400 beside it: every level stays), and behind it the pages were laid: 205 MiB were left on the card."""
    coming = _seats_coming_mib() + _keys_coming_mib()          # (in front of the card: what is laid between the two looks is off twice, not free)
    free = driver_free_mib()
    return None if free is None else free - coming


def _kept_pool_mib() -> float:
    try:
        from flliper.srt import formhp_pfpool as _pp
        from flliper.srt import formhp_vram_ledger as _fvl

        led = _fvl._CARD["ledger"]
        return float((led.scopes.get(_pp.LEDGER_KEPT, 0.0) if led is not None else 0.0) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


_HOLD: Dict[str, Any] = {"t": 0.0, "on": False, "said": None}


def held(now: Optional[float] = None) -> bool:
    """The hold file exists (looked at once per HOLD_CHECK_S; the change is logged once). Never raises."""
    t = _mono() if now is None else float(now)
    if t - float(_HOLD["t"]) < HOLD_CHECK_S and _HOLD["said"] is not None:
        return bool(_HOLD["on"])
    _HOLD["t"] = t
    path = os.environ.get(HOLD_ENV, HOLD_DEFAULT)
    try:
        on = bool(path) and os.path.exists(path)
    except Exception:  # noqa: BLE001
        on = False
    if on != _HOLD["said"]:
        logger.info("%s HOLD %s (%s)", MARK, "ON: no level grows, the lent levels go back" if on else "off: the lend runs", path or "no hold file")
        _HOLD["said"] = on
    _HOLD["on"] = on
    return on


def line_up(drv: Any, who: Callable[[], bool], on: bool = True) -> None:
    """A prompt waits for a switch and the driver has another job: ``who`` (-> True when its switch went out) is asked at the driver's next free boundary, in front of the exchange
    (``CascadeSwapDriver._first_in_line``). ``on`` False: not any more."""
    line = drv.__dict__.setdefault("in_line", [])
    if on and who not in line:
        line.append(who)
    elif not on and who in line:
        line.remove(who)


def _back_step(lend: LendRows, drv: Any, keep: int, why: str) -> str:
    """One step of the give-back down to ``keep`` levels. -> 'launched' (a switch job went out), 'busy' (the driver is busy: asked again), 'wait' (the
    switch job runs), 'done' (the levels above the cut are unmapped, or none stood), 'refused:<rc>' (an expert stays above the cut: those levels stay
    mapped). A drain under way never keeps MORE than it set out to; a lent expert that arrived above the cut while the switch ran is switched by the
    next step (the books took it at its commit) -- the unmap waits for the books AND the driver's tables (k48, 9f22f5027f)."""
    lend.clock.look(lend, drv)
    if lend.draining:
        keep = min(int(keep), int(lend.keep_target))
    if lend.back_job is not None:
        if not lend.give_back_done(drv):
            return "wait"
        lend.clock.switched(drv, lend.back_job)
        lend.back_job = None                                 # the job ended: its moves are in the books (note_moves at the commit)
    if lend.lent_levels() <= keep and not lend.draining:
        lend.clock.clear()
        return "done"
    if lend.standby_above(keep) > 0:
        if not lend.give_back_start(drv, why, keep=keep):
            return "busy"
        if lend.back_job is not None:
            return "launched"
        if lend.standby_above(keep) > 0:
            lend.stats["back_unswitchable"] = lend.stats.get("back_unswitchable", 0) + 1
            if lend.stats["back_unswitchable"] <= 8:
                logger.error("%s GIVE-BACK: %d lent expert(s) above the cut of %d levels by the books, none by the driver's tables -- the books and the "
                             "tables disagree; the levels stay mapped (%s)", MARK, lend.standby_above(keep), keep, why)
            lend.clock.clear()
            return "refused:-5"
    lend.keep_target = int(keep)
    lend.draining = True
    if lend.job_above(drv, keep) > 0:
        # nemochonk-422b-1225 (levels switched on and unmapped within a second, "done" without a "launched"; the answer behind it was off by five times the usual spread): a move on
        # its way into these rows is in no book yet. It commits first, then its expert is switched back like any other
        lend.stats["back_waits_for_job"] = lend.stats.get("back_waits_for_job", 0) + 1
        return "busy"
    if lend.copies_above(drv, keep) > 0:
        lend.stats["back_waits_for_copy"] = lend.stats.get("back_waits_for_copy", 0) + 1
        return "busy"
    rc = lend.give_back_finish(why, drv)
    if rc != 0:
        lend.clock.clear()
    return "done" if rc == 0 else f"refused:{rc}"


_STAND_T = [-1e9]


def _say_stand(lend: "LendRows", keep: int, free: Optional[float], held_mib: float, decoded: bool) -> None:
    """Once a minute in a decode: what stands, what may stand and the terms of it (without this line nobody sees which of them holds the lend back)."""
    now = _mono()
    if now - _STAND_T[0] < 60.0:
        return
    _STAND_T[0] = now
    logger.info("%s STAND in a decode: %d levels stand, %d may; driver free %s MiB, line %.0f + staging %.0f, a level %.0f MiB; chunk hold still booked %.0f MiB%s", MARK, lend.lent_levels(), keep,
                "-" if free is None else f"{free:.0f}", decode_line_mib(), STAGING_MIB, lend.level_bytes / MIB, held_mib, " (its pass is over: the last batch was a decode)" if decoded and held_mib > 0.0 else "")


def tick(drv: Any, *, prefill_waits: bool, need_mib: Optional[float] = None, seats: int = 0, short: Optional[Any] = None, decoded: bool = False, pause: bool = False) -> Optional[str]:
    """One round tick (scheduler thread). The levels that may stand: all the pass post holds beyond the kept pass pool in a decode with nothing
    waiting; beside a waiting prefill (k48 (i)) what the post holds beyond the kept pool AND the pass's priced need ``need_mib`` (None = not priced:
    none); none under the hold file. Above that a give-back (only the levels above the cut, :func:`_back_step`), below it a grow -- up to the HEIGHT
    the last prefills left standing (:meth:`LendRows.height`), never above what the pass still in flight leaves, in steps beside a waiting prefill.
    ``decoded``: the scheduler's last batch was a decode round -- with nothing waiting no pass is in flight, whatever the chunk hold in the books still says (422B: ~850 MiB of it
    stood through every decode, 2 200 MiB free beside 3 - 8 levels).
    ``short``: the waiting pass is a short one (:meth:`LendRows.keep_levels`); it bounds what goes back, a grow keeps to the plan line.
    ``pause``: nobody writes, nobody waits, no pass is out (:data:`PAUSE_ENV`). -> what it did. Never raises."""
    lend = _INSTALLED["lend"]
    if lend is None or drv is None:
        return None
    try:
        hold = held() or lend.stopped is not None
        if lend.stopped is not None and lend.guard is not None:
            lend.guard.bring_home(lend.broken)
        kept = _kept_pool_mib()
        if kept > 0.0 and not prefill_waits and not hold:
            kept = _drop_kept_pool(kept)
        now = _mono()
        if lend.claimed_levels() != lend.booked_levels:
            lend._book()                     # the page thread ended short of its target (no room), or was stopped
        if prefill_waits:
            lend.prefill_t = now
        else:
            lend.take_open = False           # the decode runs with nothing waiting: the prefill behind the last extends is over, what it took may grow back
        rest = False                         # (the last prompts set the height, not the memory)
        booked = _running_pass_mib()
        run = 0.0 if decoded and not prefill_waits else booked      # (a hold that stands although the last batch was a decode round is nobody's pass)
        lend.seats, decode = int(seats), not (hold or prefill_waits or kept > 0.0 or run > 0.0)
        if not decode:
            lend.room_free, lend.blind = None, False      # main-1224: what a pass holds is not what a decode takes beside the rows
        if hold:
            keep, why = 0, lend.stopped or "the hold file"
        elif prefill_waits:
            keep, why = lend.keep_levels(need_mib, kept, short), ("a prefill waits" if need_mib is None else f"a prefill waits, priced {need_mib:.0f} MiB")
        else:
            if lend.lent_levels() == 0 and kept <= 0.0:
                lend.measure_room()
            keep, why = lend.keep_levels(0.0, kept, decode=decode if rest_on() else run <= 0.0), "decode, no prefill waiting"
            if decoded:
                _say_stand(lend, keep, driver_free_mib(), booked, decoded)
            if not lend.draining and lend.back_job is None:
                keep = lend.settled(keep, free_for_rows_mib(), now)
            p = lend.pause_levels() if pause and pause_on() else None
            if p is not None and p < keep:
                keep, why, rest = p, f"nobody writes; the last {len(lend.left)} prompt(s) left {', '.join(str(k) for k in lend.left)}", True
        if lend.draining or lend.back_job is not None or lend.lent_levels() > keep:
            st = _back_step(lend, drv, keep, why)
            if lend.clock.runs:
                lend.clock.to("prompt")
            lend.stand_in_line((drv, keep, why) if st == "busy" and (prefill_waits or rest) else None)
            return {"launched": "back_start", "done": "back_done", "wait": None, "busy": None}.get(st, st)
        lend.stand_in_line(None)
        if rest and lend.claimed_levels() > keep and callable(getattr(lend.arena, "trim", None)):
            # an answer that was over before the page thread was through: what it has on the card above the line, and what it was still to bring, nobody switches on now, and the next pass counts it as taken
            n = int(lend.arena.trim(lend.k_boot + keep))
            lend._book()
            logger.info("%s TRIM %d prepared level(s) given back (%s)", MARK, n, why)
        if hold or lend.disabled:
            return None
        if prefill_waits and short is not None:
            keep = min(keep, lend.keep_levels(need_mib, kept))
        full = keep
        if run > 0.0:
            # the extend batch launched before this tick still runs (its chunk hold stands until the decode starts, formhp_chunk_fit.decode_started): a
            # level beyond what it leaves would take the bytes under its forward
            keep = min(keep, lend.keep_levels(run, kept))
        h = lend.height(now)
        if h is not None and h < keep:
            if h - lend.lent_levels() < GROW_MIN_LEVELS:
                lend._say_height(h, full, now)
            keep, why = h, f"{why}; height {h} of {full}: what the last prefills left standing"
        # nemochonk-422b-1222: the second of quiet behind a give-back belongs to the lend WITHOUT the height rule (d253a94fc1's three red tests: it also held
        # whenever the height simply did not bind, so the first regrow behind a prefill came a second late)
        quiet = height_settings()[0] <= 0.0 and now - float(lend.back_t_end or 0.0) < GROW_QUIET_S
        lent = lend.lent_levels()
        # GROW_MIN_LEVELS keeps the page thread from being sent for a single level; a level it has backed already, or is backing, is on the card and waits for nothing but this (:func:`grow_in_run` does the
        # same). The last one of every order lay there unused through the decode: 424 MiB on DeepSeek-V4.1, and it was unmapped again before each prompt
        if quiet or (keep - lent < GROW_MIN_LEVELS and min(keep, lend.claimed_levels()) <= lent):
            return None
        regrow_s = regrow_decode_s()
        p_t = float(lend.prefill_t or 0.0)
        if regrow_s > 0.0 and p_t > 0.0:
            ran = now - p_t
            if ran < regrow_s:
                # nemochonk-1222: the lend grows again only after regrow_s of decode without a prefill -- named once per prefill episode
                lend.stats["grow_deferred"] = lend.stats.get("grow_deferred", 0) + 1
                if lend.defer_said != p_t:
                    lend.defer_said = p_t
                    logger.info("%s GROW deferred: %d level(s) wait -- the decode has run %.1f s without a prefill, a lend grows again after %.1f s "
                                "(%s; it gave levels back at the last extend batch and would refill them for nothing if the next prefill comes soon)",
                                MARK, keep - lend.lent_levels(), max(0.0, ran), regrow_s, REGROW_DECODE_ENV)
                return None
            why = f"{why}; the decode ran {ran:.1f} s without a prefill (>= {regrow_s:.1f} s)"
        to = keep if not prefill_waits else min(keep, lend.lent_levels() + GROW_STEP_WAITING)
        lend.grow(to, why)
        return "grow"
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s tick failed: %s: %s", MARK, type(exc).__name__, exc)
        return None


#: nemochonk-422b-1225: consumed rounds of a C++ RUN between two looks at the room
RUN_LOOK_ROUNDS = 8
#: s after which another program's memory is certainly seen; levels that have to go before a RUN is ended for them
OTHERS_LATE_S, GIVE_LEVELS = 2.5, 2
#: so long the 5090 is short of room, or has some, before lent rows go or come for it where the user keeps a part of the card for others: what a program takes WITHIN that part is gone from the free bytes at once and
#: taken off the reserve a third of a second later, and in between rows would go and come back for nothing. Not where it would be short with nothing kept for others as well (:meth:`LendRows.settled`); HARD_MIB says
#: so while nobody knows yet what a decode takes
SHORT_S, HARD_MIB = 0.5, 400.0
_RUN_LOOK = {"n": 0, "failed": 0}


def grow_in_run() -> bool:
    """nemochonk-422b-1225 (NVML once a second: 2 321 MiB free through twelve seconds of decode, one level more in all of them): :func:`tick` is called at the scheduler's own
    rounds, and a decode runs in the C++ RUN, where there are none -- the lend grew in the few rounds between a prompt and its RUN and then stood. The RUN's consumer (scheduler thread) calls this
    every round. GROW only: a RUN is a decode with nothing waiting (a prefill ends it, then :func:`tick` / :func:`before_prefill` take back what it needs), and more rows change nothing a round in
    flight reads. -> a level was switched on. Never raises."""
    lend = _INSTALLED["lend"]
    if lend is None:
        return False
    _RUN_LOOK["n"] += 1
    if _RUN_LOOK["n"] % RUN_LOOK_ROUNDS and not lend.look_soon:
        return False
    try:
        lend.look_soon = lend.must_go = False
        if (lend.draining or lend.back_job is not None) and _rest.others_held_mib() > 0.0:
            lend.look_soon = lend.must_go = True         # (the RUN began again before the rows were gone: they go at a round of the scheduler's own)
        if lend.disabled or lend.draining or lend.back_job is not None or driver_free_mib() is None or not now_bound_on() or held():
            return False
        keep = lend.settled(lend.keep_levels(0.0, decode=True), free_for_rows_mib(), _mono())
        lend.look_soon = lend.look_soon or lend.way < 0 and _rest.reserve_set_mib() > 0
        h = lend.height(_mono())
        keep = keep if h is None else min(keep, h)
        lv0 = lend.lent_levels()
        if lv0 - keep >= GIVE_LEVELS:
            lend.look_soon, lend.must_go = True, _rest.others_held_mib() > 0.0
            if not lend.must_go:
                _rest.nudge_others()                     # (somebody else's? a decode alone takes no such room back in a RUN)
        if lend.claimed_levels() != lend.booked_levels:
            lend._book()
        if keep - lv0 < GROW_MIN_LEVELS and lend.claimed_levels() <= lv0:
            return False
        lend.grow(max(keep, lv0), "decode in a RUN")
        return lend.lent_levels() > lv0
    except Exception as exc:  # noqa: BLE001 -- the lend stands as it is, the round goes on
        _RUN_LOOK["failed"] += 1
        if _RUN_LOOK["failed"] == 1:
            logger.warning("%s no growth in a RUN: %s: %s (named once)", MARK, type(exc).__name__, exc)
        return False


def rows_must_go() -> bool:
    """(The RUN's consumer, behind :func:`grow_in_run`.) Another program needs memory that lent experts have, and only a round of the scheduler's own gives rows back: does the RUN have to end for it? Once an answer
    of a few thousand tokens held them until its end. Asked once: the next look says it again.

    Today NemoChonk 95B and 422B decode without RUNs: their rows go behind every round anyway (:func:`tick`). For a model that gets RUNs later: a RUN's end costs its start again, so the need has to last first
    (:meth:`LendRows.settled`), and a program that takes and gives back within its part of the card must not end one."""
    lend = _INSTALLED["lend"]
    if lend is None or not lend.must_go:
        return False
    lend.must_go = False
    lend.stats["run_ended_for_others"] = lend.stats.get("run_ended_for_others", 0) + 1
    return True


def _drop_kept_pool(kept: float) -> float:
    """nemochonk-422b-1222 (nacht2: 3 630 MiB kept from the boot's first wide pass through every decode, "kept pass pool 3361 (largest block 3201)" free): the
    prefill's pool goes back when a decode runs with nothing waiting -- the K/V ladder's give-back did that ("prefill-done"), a boot without the ladder had
    nobody. The next wide pass cuts its segments again (Basalt: the prompt's buffers are borrowed while prompts are read). -> MiB still kept.

    ``empty_cache`` waits until the card is empty: not while a kernel there waits for a word this thread owes it (``formhp_blocking_sync.nothing_owed`` hands it over first; else the pool stays until the next tick)."""
    try:
        import torch

        from flliper.srt import formhp_pfpool as _pp

        from flliper.srt.formhp_blocking_sync import nothing_owed

        if callable(getattr(_pp, "active", None)) and bool(_pp.active()):
            return kept
        t0 = time.perf_counter()
        if not nothing_owed():
            _DROPS["later"] = _DROPS.get("later", 0) + 1
            return kept
        _pp.release("prefill-done")
        torch.cuda.empty_cache()
        left = _kept_pool_mib()
        if left < kept:
            cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
            if cf is not None:
                cf.forget_low_free("the kept pass pool was dropped")
        _DROPS["n"] += 1
        if _DROPS["n"] <= 4 or _DROPS["n"] % 64 == 0:
            logger.info("%s KEPT POOL dropped: %.0f -> %.0f MiB in %.1f ms (a decode with nothing waiting; #%d, put off %d times)", MARK, kept, left,
                        (time.perf_counter() - t0) * 1e3, _DROPS["n"], _DROPS.get("later", 0))
        return left
    except Exception as exc:  # noqa: BLE001 -- the pool stays, the lend fills what is left beside it
        if not _DROPS.get("said"):
            _DROPS["said"] = 1
            logger.warning("%s the kept pass pool could not be dropped: %s: %s", MARK, type(exc).__name__, exc)
        return kept


_DROPS: Dict[str, int] = {"n": 0}


def _running_pass_mib() -> float:
    """nemochonk-1222: MiB of the chunk hold that stands right now -- the decided need of the pass in flight (formhp_chunk_fit books it at the decision and
    releases it when the decode starts). 0 without one. Never raises."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf
        from flliper.srt import formhp_vram_ledger as _fvl

        return max(0.0, float(_fvl.held_mib(_cf.CHUNK_HOLD_NAME) or 0.0))
    except Exception:  # noqa: BLE001 -- no ledger: no pass known
        return 0.0


def note_extend(need_mib: Optional[float], short: Optional[Any] = None) -> Optional[int]:
    """nemochonk-1222: :meth:`LendRows.note_extend` of the installed lend -- the scheduler calls it before EVERY extend batch, also with no level standing
    (the height must know what the prefills need, not only what they took). Never raises."""
    lend = _INSTALLED["lend"]
    if lend is None:
        return None
    try:
        return lend.note_extend(need_mib) if short is None else lend.note_extend(need_mib, short=short)
    except Exception as exc:  # noqa: BLE001 -- the height keeps the window it has
        if not lend.stats.get("note_extend_failed"):
            logger.warning("%s note_extend failed (%s: %s): the height does not see this prefill (named once)", MARK, type(exc).__name__, exc)
        lend.stats["note_extend_failed"] = lend.stats.get("note_extend_failed", 0) + 1
        return None


def ledger_net_for_pass(need_mib: Optional[float], short: Optional[Any] = None) -> float:
    """nemochonk-1222: :meth:`LendRows.net_for_pass` of the installed lend -- called by the chunk fit's decision BEFORE it books its hold. -> the MiB
    netted (0 without a lend / nothing to give back). Never raises."""
    lend = _INSTALLED["lend"]
    if lend is None:
        return 0.0
    try:
        return lend.net_for_pass(need_mib, short)
    except Exception:  # noqa: BLE001 -- an instrument
        return 0.0


def pass_net_off() -> None:
    """nemochonk-1222: the extend batch launches -- what is still lent stands beside its chunk, in the books as on the card (no net). Never raises."""
    lend = _INSTALLED["lend"]
    if lend is not None:
        lend.net_need = lend.net_short = None
    _ledger_net(0.0)


def _ledger_net(mib: float) -> None:
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.lend_net(float(mib), LEDGER_NAME if float(mib) > 0.0 else "")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def before_prefill(drv: Any, *, wait_s: float = 2.0, poll: Optional[Any] = None, need_mib: Optional[float] = None, short: Optional[Any] = None, most: Optional[int] = None) -> Optional[str]:
    """Right before an extend batch launches (no round in flight): the lent levels above what the pass leaves (``need_mib``: the chunk fit's DECIDED
    need of this pass; None = only the K/V index room stays) go back -- :func:`_back_step` until done, the driver advanced by ``poll`` between the
    looks, bounded by ``wait_s``. ``most`` = so many may stay at the most, whatever room there is (ds41-1229: 0 in front of a prompt through all cards). -> what it did. Never raises."""
    lend = _INSTALLED["lend"]
    if lend is None:
        _pages_first(need_mib)
        return None
    try:
        return _before_prefill(lend, drv, wait_s, poll, need_mib, short, most)
    finally:
        pass_net_off()      # nemochonk-1222: given back or not -- the pass launches with what is still lent, the books show both


def _before_prefill(lend: LendRows, drv: Any, wait_s: float, poll: Optional[Any], need_mib: Optional[float], short: Optional[Any] = None, most: Optional[int] = None) -> Optional[str]:
    lend.prefill_t = _mono()        # nemochonk-1222: an extend batch launches -- the regrow waits regrow_decode_s() of decode beyond it
    lend.clock.to("thread")
    stop = getattr(lend.arena, "stop_prepare", None)
    if callable(stop):                  # main-1224: first the thread, then the card -- a level that ends between the free bytes and the levels counted beside them would be there twice
        stop()
    lend.clock.to("launch")
    if lend.stopped is not None and lend.guard is not None and drv is not None:      # v100-1225: the next prompt asks for the same experts -- they are home before it runs, or it ends like the one before
        t_home = time.perf_counter()
        while lend.guard.owed(lend.broken) and time.perf_counter() - t_home < wait_s:
            lend.guard.bring_home(lend.broken)
            if callable(poll):
                poll()
            time.sleep(0.001)
    _pages_first(need_mib)
    keep = lend.keep_levels(need_mib, _kept_pool_mib(), short)
    keep = keep if most is None else min(keep, max(0, int(most)))
    if short is not None:
        from flliper.srt import formhp_short_room as _sr

        _sr.launch(short, keep, lend.keep_levels(need_mib, _kept_pool_mib()), lend.lent_levels())
    trim = getattr(lend.arena, "trim", None)
    if callable(trim):                  # nemochonk-422b-1223: the page thread stops at what the pass leaves, also when no lent level has to go
        lend.clock.to("trim")
        t_trim = time.perf_counter()
        try:
            n = int(trim(lend.k_boot + keep))
            if lend.claimed_levels() != lend.booked_levels:
                lend._book()
            if n > 0:
                logger.info("%s TRIM %d prepared level(s) given back before a pass of %s MiB (%d may stay) in %.1f ms", MARK, n, "?" if need_mib is None else f"{need_mib:.0f}", keep,
                            (time.perf_counter() - t_trim) * 1e3)
        except Exception as exc:  # noqa: BLE001 -- named; the pass runs beside what is mapped
            logger.error("%s TRIM failed: %s: %s", MARK, type(exc).__name__, exc)
    if drv is None or (lend.lent_levels() <= keep and lend.back_job is None and not lend.draining):      # nemochonk-422b-1224: without a driver no expert can move, the page thread is stopped above
        lend.clock.clear()
        return None
    t0 = time.perf_counter()
    woken, longer = 0, False
    try:
        while True:
            st = _back_step(lend, drv, keep, "an extend batch launches")
            lend.stand_in_line((drv, keep, "an extend batch launches") if st == "busy" else None)
            if st == "done":
                lend.stats["back_wait_ms"] += (time.perf_counter() - t0) * 1e3
                return "back_done"
            if st.startswith("refused"):
                lend.stats["back_wait_ms"] += (time.perf_counter() - t0) * 1e3
                _defect(lend, f"refused (rc={st.split(':', 1)[1]})", t0)
                return "rc=" + st.split(":", 1)[1]
            if time.perf_counter() - t0 > REWAKE_S * (woken + 1):
                _wake_again(drv, woken)
                woken += 1
            if not longer and time.perf_counter() - t0 > wait_s:
                free = driver_free_mib()
                if need_mib is not None and free is not None and float(need_mib) > float(free):
                    longer, wait_s = True, max(float(wait_s), BACK_WAIT_MAX_S)      # without the levels the pass cannot run at all
                    logger.warning("%s the pass needs %.0f MiB, the card has %.0f beside the lent levels: the wait goes on up to %.0f s%s", MARK, float(need_mib), float(free),
                                   wait_s, _owed(drv))
                    continue
            if time.perf_counter() - t0 > wait_s:
                _defect(lend, ("not launched (the exchange stays busy)" if st == "busy" else "not acked") + _owed(drv), t0)
                return "busy" if st == "busy" else "unacked"
            if callable(poll):
                lend.clock.step(lend, drv, poll)
            time.sleep(0.001)
    except Exception as exc:  # noqa: BLE001
        from flliper.srt.formhp_scheduler_hooks import tables_torn

        if tables_torn(exc):                                 # (``poll`` is a step of the exchange: the server ends)
            raise
        _defect(lend, f"raised {type(exc).__name__}: {exc}", t0)
        return None
    finally:
        if lend.clock.runs:                                  # (levels still mapped: the pass launches beside them, a later look ends it)
            lend.clock.to("prompt")
        lend.stand_in_line(None)


def _defect(lend: LendRows, what: str, t0: float) -> None:
    """nemochonk-1222:
    Basalt's prompt begins only after the tier settled
    (mistral5/session_state.cpp: shrink / lend, ``tier->settle()``, then ``prompt_begin``). An extend batch that launches beside lent levels the pass
    needed back -- the switch not acked within the bound, not launched, refused, or raised -- is named ``GIVE-BACK DEFECT`` every time and counted
    (``back_defects``; pd-v100's census_delta.py counts the lines, Soll 0). Never raises."""
    try:
        lend.stats["back_defects"] = lend.stats.get("back_defects", 0) + 1
        logger.error("%s %s %s after %.0f ms (Basalt: prompt waits for settle): the extend batch runs with the lent levels mapped -- a defect, "
                     "never the normal way (defects=%d)", MARK, DEFECT_MARK, what, (time.perf_counter() - t0) * 1e3, lend.stats["back_defects"])
    except Exception:  # noqa: BLE001
        pass


def reset_for_tests() -> None:
    _INSTALLED["lend"] = None
    _HOLD.update({"t": 0.0, "on": False, "said": None})
