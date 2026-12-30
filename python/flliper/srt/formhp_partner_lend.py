# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-PARTNER-LEND): the room a partner card's prefill staging needs holds experts until a prompt takes it.

MEASURED (nacht60): a 3080 stood with 1 170 MiB free in a decode, a V100 with 961 to 985. A wide prefill pass took 574 MiB of a 3080 for the length of the pass, 522 of them its staging: two buffers of 33 whole
experts out of the RAM. A V100 took 404 to 560, two buffers of 16 experts and a third they are copied into (its kernels want every field in one piece).

WHAT. The arena is born larger by these buffers (:func:`plan_tails`: the last rows of two layers on a 3080, of three on a V100, in the layers where the card holds most). They are no places of the boot.

  decode          the rows hold experts out of the RAM, the most used ones of their layer. The RAM row an expert came from stays his (:meth:`PartnerLend.reserved`): nobody writes it, no copy is made
  wide prompt     ONE table flip sends all of them home, no byte moves; waited for in front of the prompt's first pass. The card then stages in the rows (layers/moe/formhp_lent_stage)
  end of prompt   filled again, once; nothing in between the passes of one prompt
  short prompt    nothing goes back (:data:`ENV_ROWS`): it streams one expert a window or less over a partner (nacht60: 1 to 10 in 36 windows up to 200 tokens), a small ring in the free memory carries it

WHO MAY WRITE A ROW is decided on the card, by its own table: it stages there only when no expert of its table lives in the rows, no load into them is under way, and the rounds before the flip are
through. It says on the board which ring it can take (ST_CAP), the host's split hands it no more. A card that has not taken the flip over when the pass starts runs it with the small ring.

WHY NOT the two ways that existed: formhp_peer_rows lends rows to an allocator, acked by a record each way, which the V100s of this model refuse (their arenas are bound by every other card); the 5090's lend
(formhp_lend_rows) unmaps its rows, which nobody may do here for the same reason. Its book, its standby and its flip are what this one does as well.

Fremdprojekte: Basalt v0.10.0 (MIT), expert_cache.cpp: the elastic tail that a prompt takes and a decode fills; the idea, no code (its cards own their tails alone and free them). Tideway 7c24923 (Apache-2.0),
offload/runtime.py begin_prefill: two layers of slots of its one card become the prefill's buffers, behind a synchronize of the whole card, at every prompt; Strata 464a7bd (MIT), --prefill-head-alias: the same with
the output head, refused with more than one card. No code: neither has cards that confirm a table, nor loads that run beside a pass."""

from __future__ import annotations

import collections
import logging
import math
import os
import statistics
import time
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PARTNER-LEND"
#: at the boot: 0 = the arenas as before
ENV = "FLLIPER_FORMHP_PARTNER_LEND"
#: "peer:36,v100:16" = the experts a window stages in the lent rows, a kind of card each (peer = a 3080). At the boot the rows are lent for it; unset = what the host's own cold stream takes at a time, never
#: more than the card's wave. While the server runs (the switch file) a smaller ring of the same rows, to measure what the partners' share of a prefill is worth
ENV_RING = "FLLIPER_FORMHP_PARTNER_LEND_RING"
#: while the server runs (the switch file): 0 = the rows go back and stay empty in a decode, the prefill keeps them
ENV_FILL = "FLLIPER_FORMHP_PARTNER_LEND_FILL"
#: while the server runs: a prompt of more rows takes the lent rows back
ENV_ROWS = "FLLIPER_FORMHP_PARTNER_LEND_FROM_ROWS"
#: 200 to 400 rows stream 128 experts over a 3080 (3.6 a window, nacht60), 400 to 1 000 streamed 212 and up to 1 144: from there on the small ring costs more than the way home (a flip and the cards' word
#: for it: 48 ms in the middle of the 5090's 127 give-backs of nacht62, 92 for the slowest tenth)
FROM_ROWS = 400
TIER_HOST, TIER_CPU = 0, 3
#: a pass waits so long for the rows, the cards are woken again every REWAKE_S; a card that was late so many times running is not waited for any more, until it is in time by itself
WAIT_S, REWAKE_S, LATE_MAX = 0.3, 0.05, 3
#: so long behind a prompt the rows are filled; the scheduler thread's share of one tick; the next look where nothing could be sent; between two lines of the state
QUIET_S, FILL_S, AGAIN_S, SAY_S = 0.1, 0.002, 0.05, 60.0


def _off(env: str) -> bool:
    return str(os.environ.get(env, "1") or "1").strip().lower() in ("0", "false", "off", "no")


def on() -> bool:
    return not _off(ENV)


def fill_on() -> bool:
    return not _off(ENV_FILL)


def from_rows() -> int:
    try:
        return max(0, int(os.environ.get(ENV_ROWS, "") or FROM_ROWS))
    except ValueError:
        return FROM_ROWS


# -- the plan ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def ring_asked(sm70: bool) -> Optional[int]:
    """The ring :data:`ENV_RING` names for a kind of card now, None = none."""
    kind = "v100" if sm70 else "peer"
    for part in str(os.environ.get(ENV_RING, "") or "").split(","):
        k, _, v = part.partition(":")
        if k.strip() == kind:
            try:
                return max(0, int(v))
            except ValueError:
                return None
    return None


def rings() -> Dict[bool, Tuple[int, int]]:
    """{a V100?: (experts a window may stage in the lent rows, buffers of so many the card holds at a time)} -- one answer on every rank."""
    from flliper.srt.layers.moe import formhp_peer_cold as pc
    from flliper.srt.layers.moe import formhp_v100_experts_exl3 as vx

    host = pc.host_wave()
    out = {}
    for sm70, wave, bufs in ((False, pc.peer_wave(), pc.peer_ring_blobs()), (True, min(pc.peer_wave(), vx.cold_wave()), pc.peer_ring_blobs() if _v100_gguf() else 3)):      # (GGUF experts are computed where they were staged)
        asked = ring_asked(sm70)
        out[sm70] = (min(wave, host if asked is None else asked), bufs)
    return out


def why_none(model_dir: str = "") -> str:
    """"" = the partner cards of this boot can stage in lent rows, else why not."""
    if not on():
        return f"{ENV}=0"
    try:
        from flliper.srt import formhp_expert_format as ef
        from flliper.srt.layers.moe import formhp_peer_cold as pc

        if not pc.staged_as_it_lies(ef.current()):
            return "a staged expert of this format is not the arena's row"
        if not pc.peer_cold_enabled():
            return "the partner cards stage nothing (FLLIPER_FORMHP_PEER_COLD=0)"
    except Exception as exc:  # noqa: BLE001 -- no format yet (a bare plan): the arenas as before
        return f"{type(exc).__name__}: {exc}"
    return ""


def lends(sm70: bool, model_dir: str = "") -> bool:
    """May the cards of this kind lend rows in this start? (Whether one has layers enough for it, says the plan: :func:`plan_tails`.)"""
    return not why_none(model_dir) and (not sm70 or _v100_takes_rows(model_dir))


def _v100_gguf() -> bool:
    """GGUF experts, and the V100s compute streamed ones."""
    try:
        from flliper.srt.layers.moe import formhp_v100_gguf_cold as vgc

        return vgc.takes()
    except Exception:  # noqa: BLE001 -- no format yet
        return False


def _v100_takes_rows(model_dir: str) -> bool:
    """A V100's library is born with free rows only where it exchanges with the RAM (formhp_construct.v100_buffer_rows asks the same)."""
    try:
        from flliper.srt import formhp_v100_room as vr
        from flliper.srt.layers.moe import formhp_onecat_tier as ot
        from flliper.srt.layers.moe import formhp_ram_rule as rr
        from flliper.srt.layers.moe import formhp_v100_experts_exl3 as vx

        from flliper.srt import formhp_expert_format as ef

        # (a V100 stages where it has a kernel for streamed experts, EXL3's and GGUF's: formhp_construct.cards_without_cold_kernel)
        return bool((ef.current().name == "exl3" and vx.cold_on() or _v100_gguf()) and rr.xchg_v100_on() and vr.switch_on() and ot.member_swaps_for(model_dir))
    except Exception:  # noqa: BLE001
        return False


def plan_tails(sm70: Mapping[int, bool], places: Mapping[int, Sequence[int]], *, model_dir: str = "", ring: Optional[Mapping[bool, Tuple[int, int]]] = None,
               row_bytes: Optional[Sequence[int]] = None) -> Tuple[Dict[int, List[int]], str]:
    """({tier: [L] rows at the end of the card's arena that hold no expert at the boot}, a line for the log). ``sm70[tier]`` = is it a V100, ``places`` = the experts a layer the plan would put there. The rows
    of a buffer lie in ONE layer (one piece of memory a field); the layers are the ones where the card holds most, no two cards the same while there are enough. One row more than the ring: a staged expert
    is 0.4 % longer than the arena's row (its scales ride beside the codes). ``row_bytes`` [L] = where the layers' rows differ in size (GGUF): the largest ones are lent first, any layer's expert is staged in them."""
    ring = rings() if ring is None else ring
    out: Dict[int, List[int]] = {}
    said, used = [], set()
    for t in sorted(sm70, key=lambda t: (bool(sm70[t]), t)):
        r, bufs = ring[bool(sm70[t])]
        have = [int(x) for x in places.get(t, ())]
        if r <= 0 or (sm70[t] and not _v100_takes_rows(model_dir)):
            continue
        at = sorted((l for l, n in enumerate(have) if n > r + 1), key=lambda l: (0 if row_bytes is None else -int(row_bytes[l]), l in used, -have[l], l))[:bufs]
        if len(at) < bufs:
            said.append(f"tier {t}: no {bufs} layers with more than {r + 1} experts")
            continue
        used.update(at)
        out[int(t)] = [r + 1 if l in at else 0 for l in range(len(have))]
        said.append(f"tier {t}: {bufs} x {r + 1} rows (layers {', '.join(str(l) for l in sorted(at))}), a ring of {r}")
    return out, "; ".join(said)


#: the post of a prompt's staging on a card that lends no rows for it
STAGE_ITEM = "peer cold staging in free memory (the card lends no rows)"


def _beside_lent_rows(kind: str) -> bool:
    """Was the start's measured post for this kind of card (``formhp_plan.PEER_SIDE_ENV``) taken with the staging in lent rows? Nothing or less than nothing beyond the runtime posts is only possible with them."""
    from flliper.srt.formhp_plan import peer_side_measured_mib

    m = peer_side_measured_mib(kind)
    return m is not None and m <= 0


def stage_post_mib(sm70: bool) -> Dict[str, int]:
    """{item: MiB} a partner card books beside such a measured post when the lend is switched off: the bytes of the rows it would have lent -- the same staging, now in free memory. {} = nothing to book."""
    if on() or not _beside_lent_rows("v100" if sm70 else "peer"):
        return {}
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.formhp_plan import expert_layer_bytes
    from flliper.srt.layers.moe import formhp_peer_cold as pc

    if not pc.staged_as_it_lies(ef.current()) or not pc.peer_cold_enabled() or sm70 and ef.current().name != "exl3":
        return {}
    r, bufs = rings()[bool(sm70)]
    return {STAGE_ITEM: int(math.ceil(bufs * (r + 1) * float(expert_layer_bytes()) / 2**20))} if r > 0 else {}


def _v100_stages() -> bool:
    """Do the V100s stage a prompt's experts at all? Not GGUF ones where that is switched off: they miss no memory for it."""
    try:
        from flliper.srt import formhp_expert_format as ef

        return ef.current().name != "gguf" or _v100_gguf()
    except Exception:  # noqa: BLE001
        return True


def bare_posts(sm70: Mapping[int, bool], lent: Mapping[int, Any]) -> str:
    """"" = every card whose measured post was taken beside lent rows has them (or books its staging, :func:`stage_post_mib`), else the start's two values do not belong together: the experts took the memory the
    staging then looks for."""
    from flliper.srt.formhp_plan import PEER_SIDE_ENV

    stages = lambda v: not v or _v100_stages()  # noqa: E731
    bare = [int(t) for t, v in sorted(sm70.items()) if on() and _beside_lent_rows("v100" if v else "peer") and int(t) not in lent and stages(v)]
    return "" if not bare else (f"; WRONG START VALUES: {PEER_SIDE_ENV} was measured beside lent rows for the cards of tier {', '.join(str(t) for t in bare)}, which lend none -- their prefill has next to no memory to "
                                f"stage in; without the lend that value is the one measured without it")


# -- the host's book ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class PartnerLend:
    """``tails`` = {tier: {layer: (first lent row, rows)}}."""

    def __init__(self, drv: Any, tails: Mapping[int, Mapping[int, Tuple[int, int]]], stats: Optional[Callable[[int], Any]] = None):
        self.drv = drv
        self.rows: Dict[Tuple[int, int], range] = {(int(t), int(l)): range(int(a), int(a) + int(n)) for t, by in tails.items() for l, (a, n) in by.items()}
        self.tiers = sorted(int(t) for t in tails)
        by = {t: sorted(k for k in self.rows if k[0] == t) for t in self.tiers}
        #: one cell of every card, then the next one of every card: their links load at a time
        self.cells = [by[t][i] for i in range(max((len(v) for v in by.values()), default=0)) for t in self.tiers if i < len(by[t])]
        #: {(tier, layer): {expert: (its lent row, its RAM row)}}
        self.book: Dict[Tuple[int, int], Dict[int, Tuple[int, int]]] = {c: {} for c in self.cells}
        #: experts that came into a lent row from elsewhere than the RAM: no flip sends them home (nobody may do that; named, the card then stages in the small ring)
        self.stray: Dict[Tuple[int, int], Dict[int, int]] = {}
        #: {cell: its rows a load was ordered into, and nobody was switched to them since}: the groups under way, and long after them the rows of one that left without a switch (its order broke off, a load of it failed).
        #: To the card whoever landed there waits for his switch, and no pass stages beside him (``formhp_lent_stage.LentStage._why_not``)
        self.sent: Dict[Tuple[int, int], Set[int]] = {}
        #: the board row of a tier's card (tests; None = the shared one)
        self._stats = stats
        self._res: Optional[Dict[Tuple[int, int], Set[int]]] = None
        self._fix: Tuple[np.ndarray, np.ndarray] = (np.zeros(0, np.int64), np.zeros(0, np.int64))
        self.job: Optional[int] = None
        #: the cards that said since their experts went home that the rows are their own: only those are filled (one that never says so is left as it is). ``due`` = sent home, not said yet
        self.open: Set[int] = set()
        self.due: Set[int] = set()
        #: {tier: (ring, MiB)} the card had on the board when its rows were its own last: what a wide pass is planned with while experts live there (it runs behind the give-back)
        self.own: Dict[int, Tuple[float, float]] = {}
        self.missed: collections.Counter = collections.Counter()
        self.going = 0                          # the experts of the flips behind the last word on them
        self.next_t = -1e9
        self.prompt = False                     # a prompt waits or its pass has just run
        self.quiet_t = -1e9                     # when the last one was through
        self.at = 0
        self.n: collections.Counter = collections.Counter()
        self.wait_ms: Deque[float] = collections.deque(maxlen=256)
        self.fill_ms: Deque[float] = collections.deque(maxlen=256)
        self.sched_ms = 0.0
        self.fill_t0: Optional[float] = None
        self.back_t0: Optional[float] = None    # when the way home began for the prompt that waits, and the experts that were on their way into the rows then
        self.back_fly = 0
        self.said_t = -1e9
        self.off = ""
        self.stopped = ""                       # :meth:`stop`
        #: the cards that are out of the running server, or on their way (FORMHP-CARDS): their rows go back and stay empty
        self.away: Set[int] = set()
        #: .. those of them somebody still lives with: he goes home in front of the exchange's next switch, he alone (:meth:`tick`)
        self.leaving: Set[int] = set()
        #: {board row: ring} of the cards that do not stage in their lent rows in the pass that goes out (:meth:`note_pass`)
        self.small: Dict[int, int] = {}

    # -- what the exchange asks ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def _changed(self) -> None:
        self._res = None
        cells = [(l, e) for (_t, l), b in list(self.book.items()) + list(self.stray.items()) for e in b]
        self._fix = (np.array([c[0] for c in cells], np.int64), np.array([c[1] for c in cells], np.int64))

    def reserved(self) -> Dict[Tuple[int, int], Set[int]]:
        """{(tier, layer): rows nobody else takes}: the lent rows no expert lives in, and the RAM rows of those who live in the others."""
        if self._res is None:
            out: Dict[Tuple[int, int], Set[int]] = {}
            for c, rows in self.rows.items():
                out[c] = set(rows) - {r for r, _h in self.book[c].values()} - set(self.stray.get(c, {}).values())
                if self.book[c]:
                    out.setdefault((TIER_CPU, c[1]), set()).update(h for _r, h in self.book[c].values())
            self._res = out
        return self._res

    def fix(self, movable: np.ndarray) -> None:
        """The exchange moves nobody out of a lent row: he goes home, by the flip."""
        if self._fix[0].size:
            movable[self._fix] = False

    def note_moves(self, moves: Any) -> None:
        """A committed job's moves (layer, expert, tier, row, new tier, new row)."""
        hit = False
        for m in moves:
            l, e, st, sa, dt, da = (int(x) for x in m[:6])
            src, dst = (st, l), (dt, l)
            if src in self.rows and sa in self.rows[src]:
                hit = self.book[src].pop(e, None) is not None or self.stray.get(src, {}).pop(e, None) is not None or hit
            if dst in self.rows and da in self.rows[dst]:
                hit = True
                self.sent.get(dst, set()).discard(da)
                if dt not in self.open:
                    self.n["unasked"] += 1
                    if self.n["unasked"] <= 8:
                        logger.error("%s layer %d expert %d was switched to the lent row %d of tier %d, whose rows were its own to stage in (this must not happen: a prompt passed a move)", MARK, l, e, da, dt)
                if st == TIER_CPU and sa >= 0:
                    self.book[dst][e] = (da, sa)
                    self.n["filled"] += 1
                else:
                    self.stray.setdefault(dst, {})[e] = da
                    self.n["strays"] += 1
                    if self.n["strays"] <= 8:
                        logger.error("%s layer %d expert %d came into the lent row %d of tier %d from tier %d, not from the RAM: no flip sends him home, that card stages in its small ring", MARK, l, e, da, dt, st)
            if dt == TIER_CPU:
                for c, b in self.book.items():
                    if c[1] == l:
                        for e2 in [x for x, (_r, h) in b.items() if h == da and x != e]:
                            self.stray.setdefault(c, {})[e2] = b.pop(e2)[0]
                            self.n["overwritten"] += 1
                            hit = True
                            logger.error("%s layer %d: expert %d took the RAM row %d of expert %d, who lives in a lent row of tier %d", MARK, l, e, da, e2, c[0])
        if hit:
            self._changed()

    # -- the state ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    @property
    def bx(self) -> Any:
        return self.drv.__dict__.get("_bufswap") if hasattr(self.drv, "__dict__") else None

    def experts(self) -> int:
        return sum(len(b) for b in self.book.values())

    def ways_home(self, tier: int) -> Dict[int, List[int]]:
        """{layer: that card's lent rows}: whoever lives in one of them has his row in RAM still and goes home to it, so he needs no other when the card is emptied. Without the rows of the strays, who have none. By the rows and
        not by :attr:`book`, which is written behind the tables. Any thread."""
        return {l: sorted(set(rows) - set(list(self.stray.get((t, l), {}).values()))) for (t, l), rows in self.rows.items() if t == int(tier)}

    def flying(self) -> List[Any]:
        """The exchange's groups on their way into lent rows."""
        from flliper.srt.layers.moe import formhp_buffer_swap as BS

        bx = self.bx
        return [] if bx is None else [f for f in BS.booked(bx) if any((int(t), int(l)) in self.rows and int(r) in self.rows[(int(t), int(l))] for t, l, r in f.rows)]

    def _board(self, tier: int) -> Any:
        if self._stats is not None:
            return self._stats(tier)
        from flliper.srt.layers.moe.formhp_peer_cold import SHARE

        sh, seat = SHARE["share"], self.drv.seat_of_tier.get(int(tier))
        return None if sh is None or seat is None else sh.stats[1 + int(seat)]

    def _mib(self, tier: int, col: str) -> float:
        from flliper.srt.layers.moe import formhp_peer_cold as pc

        row = self._board(tier)
        return -1.0 if row is None else float(row[getattr(pc, col)])

    def staged_over(self, f: Any, board: Any) -> bool:
        """Has a card staged in one of its lent rows since an expert of the group ``f`` came into it? With its answer the card says how many rounds had staged there when his copy began (``LentStage.tie``), and
        its line on the other board how many have by now. (A number the host reads there with its order is one too few when the card has looked at its lane, found nothing and not said yet that it stages: the
        load waits behind the pass and comes in whole.)"""
        into = {(int(m[0]), int(m[1])): int(m[4]) for m in f.moves if int(m[5]) in self.rows.get((int(m[4]), int(m[0])), ())}
        if not into:
            return False
        said = {ld.key: board.status(ld.seat, ld.seq)[1] for ld in f.loads if ld.kind != "host" and into.get(ld.key) is not None and int(ld.seat) == int(self.drv.seat_of_tier[into[ld.key]])}
        return any(said.get(k) != int(self._mib(t, "ST_PV_LENT_N")) for k, t in into.items())

    def look(self) -> Set[int]:
        """The cards that have not taken over yet that nobody lives in their lent rows any more (they say so on the board with the flip itself)."""
        for t in self.tiers:
            if t not in self.open and t not in self.away and self._mib(t, "ST_PV_POOL") > 0.0:
                self.open.add(t)
                self.due.discard(t)
                self.own[t] = (self._mib(t, "ST_CAP"), self._mib(t, "ST_PV_POOL"))
        return self.due

    # -- what a pass finds --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def _coming(self, t: int) -> bool:
        """Is somebody on his way into a lent row of tier ``t``: in a group that flies or has landed, in an open job?"""
        def into(tier: Any, l: Any, r: Any) -> bool:
            return int(tier) == t and int(r) in self.rows.get((t, int(l)), ())

        return (any(into(*at) for f in self.flying() for at in f.rows)
                or any(into(m[4], m[0], m[5]) for m in getattr(getattr(self.drv, "job", None), "moves", None) or ()))

    def theirs(self, t: int) -> bool:
        """Will the card of tier ``t`` stage in its lent rows in a pass that goes out now? The card answers at the pass's first window, by its own table and its lane (``formhp_lent_stage.LentStage.enter``);
        the host hands out the experts before that. The board alone does not say it: it changes when an expert is switched to, and one that is being loaded or has landed is no less in the way (9e40ed63da:
        a ring of 36 on the board, 27 experts a window for a card that then staged them in 536 MiB of free memory). Every one of them was sent by the host, so the host knows (:attr:`sent`)."""
        return t in self.open and self._mib(t, "ST_PV_POOL") > 0.0 and not any(self.book[c] or self.stray.get(c) or self.sent.get(c) for c in self.cells if c[0] == t) and not self._coming(t)

    def of_pass(self, card: int, rows: int) -> Optional[Tuple[float, float]]:
        """(ring, MiB of lent rows its staging lies in) of board row ``card`` in a pass of ``rows``, None = a card without lent rows: they are its own; or the pass runs behind their give-back; or the card
        stages in its small ring, in the free memory."""
        t = next((t for t in self.tiers if self.drv.seat_of_tier.get(t) == int(card) - 1), None)
        if t is None:
            return None
        self.look()
        if self.theirs(t):
            return self._mib(t, "ST_CAP"), self._mib(t, "ST_PV_POOL")
        if rows > from_rows() and t in self.own and self.missed[t] < LATE_MAX:
            return self.own[t]
        return float(self._small(card)), 0.0

    def _small(self, card: int) -> int:
        from flliper.srt.formhp_peer_vram import small_ring

        return small_ring(int(card))

    def note_pass(self) -> None:
        """A pass goes out: the cards that will not stage in their lent rows get no more experts a window than their small ring holds (``formhp_peer_cold.RateModel.table``)."""
        self.look()
        seats = {t: self.drv.seat_of_tier.get(t) for t in self.tiers}
        self.small = {1 + int(s): self._small(1 + int(s)) for t, s in seats.items() if s is not None and not self.theirs(t)}
        self.n["small_rings"] += len(self.small)

    # -- home ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def back_step(self) -> str:
        """One step of the way home: 'wait' (a job or a load is under way), 'busy' (the driver has another job), 'launched', 'done' (no expert lives there by the host's book)."""
        drv = self.drv
        if self.back_t0 is None:
            self.back_t0, self.back_fly = time.perf_counter(), sum(len(f.moves) for f in self.flying())
        if self.job is not None:
            j = getattr(drv, "job", None)
            if j is not None and int(getattr(j, "id", -1)) == self.job:
                return "wait"
            self.job = None
        if self.flying():
            return "wait"                       # a landed expert is switched first and goes home with the others: his copy on the card is never written over unseen
        if any(int(m[5]) in self.rows.get((int(m[4]), int(m[0])), ()) for m in getattr(getattr(drv, "job", None), "moves", None) or ()):
            return "wait"                       # (an open job that brings somebody there: in no book before its commit)
        moves = [(l, e, t, r, TIER_CPU, h) for (t, l), b in sorted(self.book.items()) if not self.leaving or t in self.leaving for e, (r, h) in sorted(b.items())]
        if not moves:
            return "done"
        if getattr(drv, "job", None) is not None or getattr(drv, "state", "idle") != getattr(drv, "IDLE", "idle"):
            return "busy"
        from flliper.srt.formhp_lend_rows import switch_cap

        n0 = int(getattr(drv, "next_job", 0) or 0)
        if not drv.bufswap_flip(moves[: switch_cap(drv)]):
            self.n["refused"] += 1
            return "busy"
        self.job = n0
        self.n["flips"] += 1
        self.going += len(moves[: switch_cap(drv)])
        out = {m[2] for m in moves}
        self.due |= out
        self.open -= out
        return "launched"

    def next_switch(self) -> bool:
        """At a free boundary of the driver (``CascadeSwapDriver._first_in_line``): the flip home goes out, in front of the exchange's next one. -> it did."""
        return self.back_step() == "launched"

    def stand_in_line(self, on: bool) -> None:
        from flliper.srt.formhp_lend_rows import line_up

        line_up(self.drv, self.next_switch, on)

    def give_back(self, rows: int, poll: Callable[[], None]) -> str:
        """In front of a wide pass, no round in flight: the rows are the cards' own, or :data:`WAIT_S` is over -- then the pass runs with the small rings of the cards that are not through."""
        self.stand_in_line(True)
        try:
            return self._give_back(rows, poll)
        finally:
            self.stand_in_line(False)

    def _give_back(self, rows: int, poll: Callable[[], None]) -> str:
        t0, woken, st, began = time.perf_counter(), 0, "wait", self.back_t0
        while True:
            st = self.back_step()
            late = sorted(self.look())
            took = time.perf_counter() - t0
            if (st == "done" and not any(self.missed[t] < LATE_MAX for t in late)) or took > WAIT_S:
                break
            if took > REWAKE_S * (woken + 1):
                from flliper.srt import formhp_peerwake
                from flliper.srt.formhp_lend_rows import _wake_again

                _wake_again(self.drv, woken)            # (an open record's cards)
                formhp_peerwake.ring_ctrl()             # (the card whose answer no record waits for: the x4 V100)
                woken += 1
            poll()
            time.sleep(0.0005)
        ms = took * 1e3
        self.wait_ms.append(ms)
        self.n["backs"] += 1
        late = late or (sorted({t for t, _l in self.cells if self.book[(t, _l)]}) if st != "done" else [])
        for t in self.tiers:
            self.missed[t] = self.missed[t] + 1 if t in late else 0
        if late:
            self.n["late"] += 1
            logger.warning("%s BACK a prompt of %d rows did not get every lent row within %.0f ms (%s): the card(s) of tier %s stage in their small ring in this pass (#%d)", MARK, rows, WAIT_S * 1e3,
                           {"done": "a card has not taken the flip over", "busy": "the exchange has another job", "launched": "the flip has just gone out"}.get(st, "the flip or a load is under way"), late, self.n["late"])
        else:
            logger.info("%s BACK %d experts are home, a prompt of %d rows waited %.1f ms for it (a flip, no bytes%s); %d of them were still on their way there when it came; their rows are the staging until the "
                        "prompt is read", MARK, self.going, rows, ms, "" if began is None else f"; begun {(t0 - began) * 1e3:.0f} ms before", self.back_fly)
        self.n["backs_in_a_fill"] += self.back_fly > 0
        self.back_t0, self.going = None, 0
        return "late" if late else "back"

    # -- fill ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def _rank(self, T: np.ndarray) -> Optional[np.ndarray]:
        """[L, E] how much every expert was used lately -- the rank the exchange with the RAM goes by (formhp_ram_rule)."""
        from flliper.srt.layers.moe import formhp_bufswap_exec as bs
        from flliper.srt.layers.moe import formhp_ram_rule as rr

        ex = self.drv.executor
        heat = np.asarray(getattr(ex, "heat", None), np.float64)
        if heat.shape != T.shape:
            return None
        r = rr.rank(ex, self.bx._ram_looks(heat.shape), heat, bs.RAM_MARGIN_LOOKS) if rr.recent_on() else None
        return heat if r is None else np.asarray(r.score)

    def fill(self) -> int:
        """The free lent rows of the next cells take the experts of the RAM their layer uses most: one group a cell, loaded by the card itself out of the RAM row, switched by the exchange. -> experts on their
        way."""
        from flliper.srt.layers.moe import formhp_buffer_swap as bsw
        from flliper.srt.layers.moe.formhp_later_rows import passing

        bx, tb = self.bx, self.drv.executor.tables
        T, cr = np.asarray(tb.tier_of), np.asarray(tb.cpu_row)
        t0, sent, score = time.perf_counter(), 0, None
        flying = {(int(t), int(l), int(r)) for f in self.flying() for t, l, r in f.rows}
        for i in range(len(self.cells)):
            c = self.cells[(self.at + i) % len(self.cells)]
            t, l = c
            if t not in self.open:
                continue
            here = {r for r, _h in self.book[c].values()} | set(self.stray.get(c, {}).values())
            free = [r for r in self.rows[c] if r not in here and (t, l, r) not in flying]
            if not free:
                continue
            if score is None:
                score = self._rank(T)
                if score is None:
                    return 0
                busy = bx.busy()
                mv = getattr(bx, "_ram_movable", None)
                can = (T == TIER_CPU) & (cr >= 0) & (mv if mv is not None and np.shape(mv) == T.shape else True)
                gone = passing(self.drv, T, cr, TIER_CPU)
                if gone is not None:                # (another card is out of the running server: who comes keeps his row in RAM, and that has to be one that stays)
                    can &= ~gone
            ok = can[l].copy()
            ok[[int(e) for e in busy.get(l, ())]] = False
            es = np.flatnonzero(ok)
            es = es[np.argsort(-score[l][es], kind="stable")][: len(free)]
            if not es.size:
                continue
            had = self.sent.get(c, set())
            self.sent[c] = had.union(int(r) for _e, r in zip(es, free))         # (in front of the order: however it ends, the card may have been told)
            f = bx._launch(bsw.Group(layer=l, moves=[bsw.Move(l, int(e), -1, bsw.NO_ROW, 0, int(r)) for e, r in zip(es, free)], heat=float(score[l, es[0]])), [t], cr)
            if f is None:
                self.sent[c] = had
                self.n["held_" + str(bx._launch_miss or "-")] += 1
                continue                        # the row is not given up by that card yet, its lane is full: the next tick
            f.xchg = f.own = True               # (its layer stays open for the exchange between the cards)
            bx.flights.append(f)
            sent += int(es.size)
            self.n["fills"] += 1
            for e in es:
                busy.setdefault(l, set()).add(int(e))
            if time.perf_counter() - t0 > FILL_S:
                self.at = (self.at + i + 1) % len(self.cells)
                break
        return sent

    def stop(self, why: str) -> None:
        """v100-1225 (formhp_answer_guard): an answer was computed with something that is no expert. The lent rows go home and stay empty until the next start, as the 5090's do; a prompt goes on staging there."""
        if not self.stopped:
            self.stopped = str(why)
            logger.error("%s OFF until the next start (%s): %d experts go home, the rows stay empty in a decode", MARK, why, self.experts())

    def _lives(self, t: int) -> bool:
        """Does somebody live in a lent row of that card, or is on his way there?"""
        return any(self.book[c] or self.stray.get(c) for c in self.cells if c[0] == t) or self._coming(t)

    def leaves(self, tier: int) -> bool:
        """That card is to leave the running server: its lent rows are filled no more, and whoever lives there goes home with the next flip (:meth:`tick`). -> are they empty?"""
        t = int(tier)
        if t not in self.tiers:
            return True
        self.away.add(t)
        self.open.discard(t)
        return not self._lives(t)

    def returns(self, tier: int) -> None:
        """It is back, or stays: its rows are filled again once it says that they are its own (:meth:`look`)."""
        self.away.discard(int(tier))
        if self.leaving and not self.prompt:
            self.leaving = set()
            self.stand_in_line(False)

    # -- a tick of the scheduler ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def tick(self, prompt_waits: bool, rows: int) -> Optional[str]:
        """``prompt_waits``: a prompt waits or is being read, ``rows`` = what its next pass reads (0 = not known)."""
        now = time.monotonic()
        if prompt_waits:
            self.prompt, self.leaving = True, set()          # (everybody goes)
            if rows > from_rows() and (self.job is not None or self.experts() or self.flying()):
                self.stand_in_line(True)
                return self.back_step()         # begun as soon as it is there, the pass waits for the rest
            return None
        if self.prompt:
            self.stand_in_line(False)
            self.prompt, self.quiet_t, self.back_t0, self.going = False, now, None, 0
        if self.off:
            return None
        leaving = {t for t in self.away if self._lives(t)} if self.away and not self.stopped and fill_on() else set()
        if leaving != self.leaving:
            self.leaving = leaving
            self.stand_in_line(bool(leaving))
        if self.stopped or not fill_on() or self.job is not None or leaving:
            busy = bool(self.experts() or self.flying() or self.job is not None)
            st = self.back_step() if busy else None
            self.back_t0, self.going = None, 0                  # (no prompt waits for it)
            return st
        bx = self.bx
        if bx is None or now - self.quiet_t < QUIET_S or bx._in_prefill() or bx.__dict__.get("pf2b_hold") is not None:
            return None
        self.look()
        if self.experts() >= sum(len(r) for c, r in self.rows.items() if c[0] in self.open):
            if self.fill_t0 is not None:
                self.fill_ms.append((now - self.fill_t0) * 1e3)
                self.fill_t0 = None
            return None
        if now < self.next_t:
            return None
        t0 = time.perf_counter()
        sent = self.fill()
        self.sched_ms += (time.perf_counter() - t0) * 1e3
        if not sent:
            self.next_t = now + AGAIN_S
        elif self.fill_t0 is None:
            self.fill_t0 = now
        return "fill" if sent else None

    def say(self, decoded: bool) -> None:
        """Once a minute beside a decode: who lives there, what is free, what the way there and back took."""
        now = time.monotonic()
        if not decoded or now - self.said_t < SAY_S:
            return
        self.said_t = now
        mid = lambda v: f"{statistics.median(v):.0f}" if v else "-"  # noqa: E731
        cards = "; ".join(f"tier {t}: {sum(len(self.book[c]) for c in self.cells if c[0] == t)} of {sum(len(self.rows[c]) for c in self.cells if c[0] == t)} rows hold experts, driver free "
                          f"{self._mib(t, 'ST_PV_FREE'):.0f} MiB, ring now {self._mib(t, 'ST_CAP'):.0f}, {self._mib(t, 'ST_PV_LENT_N'):.0f} prefill rounds staged there" for t in self.tiers)
        rest = {k: v for k, v in sorted(self.n.items()) if k not in ("backs", "late", "fills", "filled", "flips")}
        logger.info("%s STAND %s | %d time(s) home before a prompt of more than %d rows, waited %s ms in the middle, %s at most, %d not in time | filled %d times with %d experts, full after %s ms, %.1f ms of the "
                    "scheduler's thread | %s%s", MARK, cards, self.n["backs"], from_rows(), mid(self.wait_ms), f"{max(self.wait_ms):.0f}" if self.wait_ms else "-", self.n["late"], self.n["fills"],
                    self.n["filled"], mid(self.fill_ms), self.sched_ms, f"{ENV_FILL}={'1' if fill_on() else '0: the rows stay empty in a decode'}", f" | {rest}" if rest else "")


# -- the module's ends (scheduler hooks, exchange, construction) -----------------------------------------------------------------------------------------------------------------------------------------
_ST: Dict[str, Any] = {"lend": None}


def installed() -> Optional[PartnerLend]:
    return _ST["lend"]


def install(drv: Any, boot: Any) -> Optional[PartnerLend]:
    """HOST, once the driver knows its rows: the lend over the tails of the plan (``BootPlan.lent_rows``). None = none, named. Never raises."""
    _ST["lend"] = None
    try:
        tails = tails_of(boot, lambda t, l: int(drv._cap(l, t)))
        if tails:
            _ST["lend"] = PartnerLend(drv, tails)
            logger.info("%s ON: %s; a prompt of more than %d rows takes them back (%s, %s: in the switch file)", MARK,
                        "; ".join(f"tier {t}: {sum(n for _a, n in by.values())} rows in layers {', '.join(str(l) for l in sorted(by))}" for t, by in sorted(tails.items())), from_rows(), ENV_ROWS, ENV_FILL)
    except Exception as exc:  # noqa: BLE001 -- the rows stay empty in a decode, the cards stage in them all the same
        logger.error("%s OFF on the host (%s: %s): the lent rows stay empty in a decode", MARK, type(exc).__name__, exc)
    return _ST["lend"]


def tails_of(boot: Any, rows_there: Callable[[int, int], int], only: Optional[int] = None) -> Dict[int, Dict[int, Tuple[int, int]]]:
    """{tier: {layer: (first, rows)}} of the plan, for the cards whose arena really has them (``rows_there(tier, layer)``): the host asks its driver's book, a card (``only`` = its tier) its own arena."""
    out: Dict[int, Dict[int, Tuple[int, int]]] = {}
    for t, per in (getattr(boot, "lent_rows", None) or {}).items():
        if only is not None and int(t) != int(only):
            continue
        by = {l: (int(boot.arena_rows[t][l]) - int(n), int(n)) for l, n in enumerate(per) if int(n) > 0}
        short = [l for l in by if rows_there(int(t), l) != int(boot.arena_rows[t][l])]
        if short:
            logger.error("%s tier %d: the arena has other rows than the plan on layers %s -- nothing is lent there", MARK, t, short[:4])
        elif by:
            out[int(t)] = by
    return out


def staged_over(f: Any, board: Any) -> bool:
    """:meth:`PartnerLend.staged_over` for the exchange's switch; a board nobody can read counts as staged over: the expert is loaded again, nothing wrong is ever switched to."""
    lend = _ST["lend"]
    if lend is None:
        return False
    try:
        return lend.staged_over(f, board)
    except Exception:  # noqa: BLE001
        return True


def of_pass(card: int, rows: int) -> Optional[Tuple[float, float]]:
    """:meth:`PartnerLend.of_pass`; None without a lend."""
    lend = _ST["lend"]
    return None if lend is None else lend.of_pass(card, rows)


def small_rings() -> Dict[int, int]:
    """{board row: ring} for the pass that goes out (:meth:`PartnerLend.note_pass`)."""
    lend = _ST["lend"]
    return {} if lend is None else lend.small


def reserved() -> Dict[Tuple[int, int], Set[int]]:
    lend = _ST["lend"]
    return {} if lend is None else lend.reserved()


def fix(movable: np.ndarray) -> None:
    lend = _ST["lend"]
    if lend is not None:
        lend.fix(movable)


def note_moves(moves: Any) -> None:
    lend = _ST["lend"]
    if lend is not None and moves:
        try:
            lend.note_moves(moves)
        except Exception:  # noqa: BLE001 -- nothing is filled any more, what is there still goes home by the book it has
            lend.off = "note_moves raised"
            logger.exception("%s the book could not follow a job: no lent row is filled any more", MARK)


def tick(prompt_waits: bool, rows: Callable[[], int], decoded: bool) -> Optional[str]:
    """The scheduler's tick; ``rows()`` is asked only while a prompt waits and experts live in lent rows. Never raises."""
    lend = _ST["lend"]
    if lend is None:
        return None
    try:
        lend.say(decoded)
        return lend.tick(prompt_waits, int(rows()) if prompt_waits and (lend.experts() or lend.job is not None or lend.flying()) else 0)
    except Exception as exc:  # noqa: BLE001 -- named (once a kind); the rows stay as they are
        lend.n["raised"] += 1
        if lend.n["raised"] <= 4:
            logger.warning("%s tick: %s: %s", MARK, type(exc).__name__, exc, exc_info=lend.n["raised"] == 1)
        return None


def before_prefill(rows: int, poll: Callable[[], None]) -> Optional[str]:
    """Right before the pass of a prompt goes out (no round in flight). Never raises, never keeps a pass from running."""
    lend = _ST["lend"]
    if lend is None:
        return None
    out = None
    try:
        lend.prompt = True
        if (rows > from_rows() or lend.job is not None) and (lend.experts() or lend.job is not None or lend.look() or lend.flying()):
            out = lend.give_back(int(rows), poll)
        lend.note_pass()
    except Exception as exc:  # noqa: BLE001 -- the cards look for themselves; until this is asked again they are handed one expert a window
        from flliper.srt.formhp_scheduler_hooks import tables_torn

        if tables_torn(exc):                                 # (``poll`` is a step of the exchange: the server ends)
            raise
        lend.small = {1 + int(s): 1 for s in (lend.drv.seat_of_tier.get(t) for t in lend.tiers) if s is not None}
        logger.warning("%s before a pass: %s: %s -- the cards stage in what is theirs, one expert a window", MARK, type(exc).__name__, exc)
    return out
