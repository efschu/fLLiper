# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-PASS-PRICE): what a wide pass of a prompt takes of the card, from all the wide passes of the run that began a pool of their own.

WHY. The NemoChonk 422B streams its cold experts once a pass, whatever the pass's rows: 127 wide passes of one evening took 1 697 ms and 239 ms a thousand rows, and 290 ms lay between two of
them. So a long prompt costs what its passes cost, and their width is what the free memory carries at the price of the width. That price was wrong twice:

* a pass of few rows streams what its rows ask for and takes 0.7 to 1.0 GiB, one of more rows (formhp_cold_stream.StreamAllPolicy, from about 1 800) streams everything and takes 1.5 GiB and
  0.33 MiB a row. One line through both (formhp_pfpool.line_mib, widen_line) rose with 0.5 to 1.1 MiB a row, through neither kind;
* it stood on the last passes alone. Narrow ones made it steeper, the steeper price made the next ones narrow.

2 310 rows were priced 2 659 MiB and took 2 323, 3 248 rows 3 014 and took 2 554 (the prompt's K/V staging apart): 16 396 rows were read in eight passes instead of five or six.

WHAT. One line over the passes that streamed everything and began a pool of their own, all of the boot: the slope is the median of the slopes between any two of them (Theil and Sen), the height is
that of the dearest of the last :data:`NEWEST`. So the price goes up with a dear pass and comes down again when the later ones are cheap, at every width at once -- a width nobody has run since does not
keep an old price. A pass inside a pool that stands tells nothing (the pool was cut for another one, and it may hold the prompt's cells), and what the prompt's keys and values take on the card is
priced by formhp_kvstream and taken off here. Widths that stream what they ask for keep their price, never above this line.

WHERE IT HOLDS. Across a gap between two widths beyond :data:`REACH` with the most a row ever took (:func:`_across`). Up to :data:`REACH` times the widest such pass; beyond, the line goes on from there with the start's slope (:data:`START_SLOPE`), or the old price counts if that is less. Downwards as far as
one width is no more than :data:`REACH` times the next one: the warm-up's 1 024 random tokens lie under the line, and through them it was 400 MiB short at 1 949 rows. Below that, and while the passes do not
say the slope (:data:`PAIRS`), a width costs what the next wider ones took: a narrower pass never takes more. It is only asked where the model says that a pass costs its distinct experts, not its rows (plan
profile ``pass_saturates``).

A pass above the scheduler's size (formhp_piece) lies on the line however wide it is (ds41-1228, :func:`_edge`). What a pass takes is a part of its own (the ring, the work buffers), a part a row, and a part a row of its
longest range; such a pass has as many ranges as keep each as short as the old passes' are, so only the second part goes on growing, and the measured slope holds at least that. With the start's slope beyond 12 031 rows
a DeepSeek-V4.1 pass of 16 384 rows was priced 9 193 MiB where its line says 7 772 (start 49). The first one that runs is on the line itself.

WHAT A PASS HOLDS IS A SWITCH'S MATTER TOO (:data:`WAYS`; :data:`RING`): with each of them off a pass of 3 000 rows takes 300 to 800 MiB more. So the passes are kept apart by the switches they ran under; after one was
turned in the running server the first width is priced by the passes that ran that way before, and while none did, never below what a pass took with all of them off (:data:`DEAR`). Nothing is kept from one start
to the next.

AGAINST THE LOGS of three evenings (79 passes, each priced before it ran): in the middle 85 to 130 MiB above what the pass took, at most 183 MiB short (5 093 rows that ran as one range), where the plan leaves
a gigabyte free. With the free memory of then two of the evenings' long prompts take 62 passes instead of 74 and 23 instead of 28.

``FLLIPER_FORMHP_PASS_PRICE`` = 0: the price as before (switch file, read at every decision).

Fremdprojekte: the line is Theil (1950) and Sen (1968); PyTorch's allocator statistics name the bytes. vLLM and SGLang size a prompt's piece by a fixed token budget, Basalt (serve/loans.cpp) by
two fixed sizes; none of them prices a width by what the passes took."""
from __future__ import annotations

import collections
import logging
import os
import statistics
from typing import Any, Deque, Dict, List, Mapping, NamedTuple, Optional, Tuple

from flliper.srt import formhp_piece as _PIECE

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-PASS-PRICE", "FLLIPER_FORMHP_PASS_PRICE"
MIB = 1 << 20
#: passes kept, and how many of the last ones say how high the line lies
KEEP, NEWEST = 64, 12
#: two passes say something about the slope when one is so many times as wide as the other, and so many such pairs it takes
APART, PAIRS = 1.25, 3
#: the line holds up to so many times the widest pass
REACH = 1.5
#: MiB a row beyond that, and while the passes do not say the slope (formhp_pfpool.SATURATED_MIB_PER_ROW: random tokens, the most a row took)
START_SLOPE = 0.7
#: the switches that change what a pass holds of the card: the ring once or twice, a row's streams once or three times, the packed rows of a window or of all of them
WAYS = ("FLLIPER_FORMHP_COLD_VIEWS", "FLLIPER_ML5_PASS_LOWPEAK", "FLLIPER_FORMHP_STAGED_KEEP")
RING = ("FLLIPER_FORMHP_COLD_STREAM_RING", "FLLIPER_FORMHP_COLD_STREAM_RING_DEEP")
#: MiB, and MiB a row, that no pass went beyond with all of them off (335 passes of eight starts: the dearest took 2 013 + 0.33 a row, the one in the middle 1 759)
DEAR = (2050.0, 0.33)
#: the slots of the ring in those passes
DEAR_SLOTS = 96


class Pass(NamedTuple):
    rows: int
    mib: float


PASSES: Deque[Pass] = collections.deque(maxlen=KEEP)
STATE: Dict[str, Any] = {"n": 0, "said": None, "line": None, "of": None, "ways": None, "routed": False, "by": ()}
#: the passes that ran under other switches
OTHERS: Dict[Tuple[Any, ...], Deque[Pass]] = {}


def _set(name: str, env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(name, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def on(env: Optional[Mapping[str, str]] = None) -> bool:
    return _set(ENV, env)


def _profile() -> Mapping[str, Any]:
    try:
        from flliper.srt import formhp_plan as _fp

        prof = getattr(_fp, "model_profile", None)
        return (prof() if callable(prof) else {}) or {}
    except Exception:  # noqa: BLE001 -- no plan: nothing is known of the model
        return {}


def seen_before() -> List[Pass]:
    """What passes of this model took in an earlier start on this card (plan profile ``passes_seen``: (rows, MiB) ...): the line until this start's own passes say it -- without it
    the first long prompts are read at the start's slope, four times too steep for the DeepSeek-V4.1 (27.12.: 0.189 MiB a row against 0.7), in pieces half as wide as the card carries.

    422b-1228: the table is part of the source, so it stands in the first start of a machine, too -- and that one may be set up otherwise. Where the profile says how many slots the ring had (``passes_seen_slots``), a
    start with more of them adds theirs, and one that has any of :data:`WAYS` off gets no table but the dear price (:func:`price`)."""
    prof = _profile()
    more, slots = 0.0, int(prof.get("passes_seen_slots") or 0)
    if slots:
        if not all(_set(n) for n in WAYS):
            return []
        more = _slots_beyond(slots)
    return [Pass(int(r), float(m) + more) for r, m in (prof.get("passes_seen") or ())]


def as_seen() -> bool:
    """422b-1229: is this start set up as those behind the profile's tables? Where the profile says how many slots their ring had (``passes_seen_slots``): :data:`WAYS` on, as there, and no more slots. A price that is a table's alone
    would be too low otherwise, by 300 to 800 MiB with a switch off. True for a profile that says nothing of it."""
    slots = int(_profile().get("passes_seen_slots") or 0)
    return not slots or all(_set(n) for n in WAYS) and _slots_beyond(slots) <= 0


def _slots_beyond(slots: int) -> float:
    """MiB of the ring's slots of this start beyond ``slots``; 0.0 = no more, or nobody can say (no plan: a test)."""
    try:
        from flliper.srt import formhp_plan as _fp
        from flliper.srt.environ import envs
        from flliper.srt.layers.moe import formhp_cold_stream as _cs

        return max(0, max(_cs.ring_slots_now(max(1, int(envs.FLLIPER_FORMHP_COLD_STREAM_WAVE.get())))) - int(slots)) * int(_fp.expert_layer_bytes()) / MIB
    except Exception:  # noqa: BLE001
        return 0.0


def ways() -> Tuple[Any, ...]:
    """The switches as they are now, and the slots of the ring (formhp_cold_stream.ring_slots_now), which a pass holds from its first layer to its last."""
    return tuple(_set(n) for n in WAYS) + tuple(str(os.environ.get(n, "") or "").strip() for n in RING)


def _turn(now: Tuple[Any, ...]) -> None:
    """The passes that count are the ones that ran under the switches as they are ``now``."""
    global PASSES
    was = STATE["ways"]
    if was == now:
        return
    if was is not None:
        OTHERS[was] = PASSES
        PASSES = OTHERS.pop(now, None) or collections.deque(maxlen=KEEP)
        STATE["n"] += 1
    STATE["ways"] = now


def wanted() -> bool:
    """Is it asked at all: switched on, and a model whose pass costs its distinct experts."""
    if not on():
        return False
    try:
        from flliper.srt import formhp_plan as _fp

        prof = getattr(_fp, "model_profile", None)
        return bool((prof() if callable(prof) else {}).get("pass_saturates"))
    except Exception:  # noqa: BLE001 -- no plan: the price as before
        return False


def _mode(rows: int, ran: bool) -> Optional[str]:
    """``stream_all`` or ``routed``: how the pass of ``rows`` rows that just ended ran, or how one would run now; None = unknown."""
    try:
        from flliper.srt.layers.moe import formhp_cold_stream as _cs

        return _cs.round_mode_for(int(rows)) if ran else _cs.mode_for_rows(int(rows))
    except Exception:  # noqa: BLE001
        return None


# -- what the passes say ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def note(rows: int, pool_start: int, pool_after: int, beside: int, staged: int, mode: Optional[str] = None) -> bool:
    """A pass ended: its rows, the bytes of the pass pool before and after it, what it took beside the pool, and what of the pool are the prompt's keys and values. -> True where it counts here."""
    rows, mode = int(rows), mode or _mode(int(rows), ran=True)
    if rows > 0 and mode == "routed":
        STATE["routed"] = True
    if rows <= 0 or int(pool_start) > 0 or int(pool_after) <= 0 or mode != "stream_all":
        return False
    now = ways()
    if STATE["ways"] not in (None, now):                   # turned between its price and its end: it ran partly one way, partly the other
        return False
    _turn(now)
    took = max(0, int(pool_after) - max(0, int(staged))) + max(0, int(beside))
    if took <= 0:
        return False
    PASSES.append(Pass(rows, took / MIB))
    STATE["n"] += 1
    STATE["of"] = None
    _say()
    return True


def slope(passes: List[Pass]) -> Optional[float]:
    """MiB a row: the median of the slopes between two passes that lie :data:`APART`; None = fewer than :data:`PAIRS` pairs do."""
    s = [(b.mib - a.mib) / (b.rows - a.rows) for i, a in enumerate(passes) for b in passes[i + 1:] if max(a.rows, b.rows) >= APART * min(a.rows, b.rows)]
    return max(0.0, statistics.median(s)) if len(s) >= PAIRS else None


def _passes() -> List[Pass]:
    """The passes that count now: this start's, with those of an earlier one before them while this start's do not say the line themselves."""
    ps = list(PASSES)
    seen = seen_before() if ps or not OTHERS else []
    if not seen:
        return ps
    own = _line_of(ps) if ps else None
    return ps if own is not None and own.known else seen + ps


class Gap(NamedTuple):
    """No pass lies between two widths that are more than :data:`REACH` apart (:func:`_across`)."""
    edge: int               # the widest pass below it, MiB the line through those says of that width, and MiB a row of that line
    at: float
    per: float
    top: int                # the narrowest pass above it, and MiB a pass of that width takes at most
    mib: float


class Line(NamedTuple):
    high: float             # MiB at 0 rows
    per: float              # MiB a row
    low: int                # the narrowest and the widest pass it runs through
    widest: int
    known: bool             # the passes say the slope
    gap: Optional[Gap] = None      # (then ``high`` and ``per`` hold above it)


def line() -> Optional[Line]:
    """The line through the passes, None while none counts."""
    of = (STATE["n"], ways())                              # (the table of earlier starts follows the ring as it is now)
    if STATE["of"] != of:
        ps = STATE["by"] = _passes()
        STATE["line"] = _line_of(ps) if ps else None
        STATE["of"] = of
    return STATE["line"]


def _line_of(ps: List[Pass]) -> Line:
    """The line through the passes ``ps`` (at least one)."""
    widths = sorted({p.rows for p in ps}, reverse=True)
    low = widths[0]
    for w in widths[1:]:
        if low > REACH * w:
            break
        low = w
    on_it = [p for p in ps if p.rows >= low]
    s = slope(on_it)
    if s is None:
        ln = _across(ps, low)
        if ln is not None:
            return ln
    per = START_SLOPE if s is None else s
    return Line(max(p.mib - per * p.rows for p in on_it[-NEWEST:]), per, low, widths[0], s is not None)


def _across(ps: List[Pass], top: int) -> Optional[Line]:
    """ds41-1227: the passes from ``top`` rows on say no slope, and the next narrower ones lie further below than :data:`REACH`. Where those do say one, the price goes on from the widest of them with the most a row ever
    took (:data:`START_SLOPE`), up to what the passes above the gap took -- a narrower one never takes more --, and beyond those with the steeper of the two slopes known. None = nobody says a slope.

    Starts 42 and 43 of the DeepSeek-V4.1: an earlier start had passes up to 3 990 rows, this one's began at 7 088 and 6 871 instead of 5 985, a hair beyond 1.5 times. The line was gone for the whole start, the price
    before it counted again (0.86 MiB a row, 5 314 rows where 6 200 had room), and 100 962 tokens went in pieces of 3 940."""
    below, up = [p for p in ps if p.rows < top], [p for p in ps if p.rows >= top][-NEWEST:]
    if not below or not up:
        return None
    edge = low = max(p.rows for p in below)
    for w in sorted({p.rows for p in below}, reverse=True):
        if low > REACH * w:
            break
        low = w
    on_it = [p for p in below if p.rows >= low]
    s = slope(on_it)
    if s is None:
        return None
    at = max(p.mib - s * p.rows for p in on_it[-NEWEST:]) + s * edge
    per = max([s] + [(p.mib - at) / (p.rows - edge) for p in up])
    most = max([at] + [p.mib - per * (p.rows - top) for p in up])
    return Line(most - per * top, per, low, max(p.rows for p in ps), True, Gap(edge, at, s, top, most))


def _steps(rows: int) -> float:
    """What the passes took without a line through them: the next wider ones, never less than a narrower one; beyond the widest the most a row ever took."""
    ps, rows = _passes(), int(rows)
    below = max((p.mib for p in ps if p.rows <= rows), default=0.0)
    wider = min((p.rows for p in ps if p.rows >= rows), default=None)
    if wider is None:
        return below + START_SLOPE * (rows - max(p.rows for p in ps))
    return max(below, max(p.mib for p in ps if wider <= p.rows <= APART * wider))


def narrower_mib(rows: int) -> float:
    """ds41-1229: what a pass of ``rows`` rows takes at the least: the most one of no more rows took, and across a gap in the passes what the line says of its near edge. 0.0 = no pass has said anything."""
    ln, rows = line(), int(rows)
    if ln is None:
        return 0.0
    took = max((p.mib for p in STATE["by"] if p.rows <= rows), default=0.0)
    return max(took, ln.gap.at) if ln.gap is not None and rows > ln.gap.edge else took


def mib(rows: int) -> Optional[float]:
    """MiB a pass of ``rows`` rows takes that streams everything (its keys and values apart); None = no pass has said anything yet. Never falls with the rows."""
    ln, rows = line(), int(rows)
    if ln is None:
        return None
    if not ln.known:
        return _steps(rows)
    g = ln.gap
    if g is not None and rows < g.top:
        got = min(g.mib, g.at + (START_SLOPE if rows > g.edge else g.per) * (max(rows, ln.low) - g.edge))
        return got if rows >= ln.low else min(got, _steps(rows))
    if rows < ln.low:
        return min(ln.high + ln.per * ln.low, _steps(rows))
    edge = _edge(ln, rows)
    return ln.high + ln.per * min(float(rows), edge) + max(ln.per, START_SLOPE) * max(0.0, rows - edge)


def _edge(ln: Line, rows: int) -> float:
    """The width up to which the line speaks for ``rows`` rows: :data:`REACH` times the widest pass, for a pass in ranges above the scheduler's size its own -- once passes near that size are on the line."""
    base = _PIECE.over(int(rows))
    return float(rows) if base and REACH * ln.widest >= base else REACH * ln.widest


# -- what a width costs --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _ring_beyond(rows: int) -> int:
    """Bytes of the ring of a pass of ``rows`` rows beyond the one :data:`DEAR` was seen with."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf
        from flliper.srt import formhp_plan as _fp

        return max(0, int(_cf._ring_geometry_uncapped(int(rows))) - DEAR_SLOTS * int(_fp.expert_layer_bytes()))
    except Exception:  # noqa: BLE001 -- no plan: the ring as it was
        return 0


def streams_all(rows: int) -> bool:
    """ds41-1229: would a pass of ``rows`` rows stream every cold expert, by the threshold in force?"""
    return _mode(int(rows), ran=False) == "stream_all"


def price(rows: int, before: int) -> int:
    """Bytes a pass of ``rows`` rows takes, ``before`` = the price as it was. A width that streams everything: this line's, up or down; one that does not, or lies beyond what the passes reach: the less of
    the two."""
    if not wanted():
        return int(before)
    now = ways()
    _turn(now)
    if line() is None:                                     # no pass yet, or none that ran this way
        routed = bool(STATE["routed"]) and _mode(int(rows), ran=False) != "routed"      # 422b-1228: ``before`` is what the routed passes took, this one streams everything
        if all(now[:len(WAYS)]) and not OTHERS and not routed:            # (nothing was turned: the start's own price)
            return int(before)
        return max(int(before), int((DEAR[0] + DEAR[1] * int(rows)) * MIB) + _ring_beyond(int(rows)))
    mode = _mode(int(rows), ran=False)
    if mode is None:                                       # nobody can say how such a pass would run
        return int(before)
    ln, mine = line(), int(mib(int(rows)) * MIB)
    if mode == "routed" or not ln.known or int(rows) < ln.low or (ln.gap is not None and ln.gap.edge < int(rows) < ln.gap.top):
        return min(int(before), mine)
    if int(rows) > _edge(ln, int(rows)):                   # (never less than at the edge: the search for the width halves its way through the prices)
        return max(int(mib(int(REACH * ln.widest)) * MIB), min(int(before), mine))
    return mine


def sig() -> Tuple[Any, ...]:
    """What :func:`price` reads besides its arguments (the price memo's key)."""
    try:
        from flliper.srt.layers.moe import formhp_cold_stream as _cs

        pol = _cs.ACTIVE_POLICY[0]
        edge = None if pol is None else int(getattr(pol, "threshold", 0) or 0)      # (from how many rows on a pass streams everything)
    except Exception:  # noqa: BLE001
        edge = None
    return (int(STATE["n"]), wanted(), edge, ways(), bool(STATE["routed"]))


def words(rows: int, before: Optional[int] = None) -> str:
    """For the width's log line; "" = the price as before counts."""
    ln = line()
    if not wanted() or ln is None:
        return ""
    was = "" if before is None else f", {int(before) // MIB} before"
    how = f"{ln.high:.0f} + {ln.per:.3f} a row from {ln.low if ln.gap is None else ln.gap.top} rows on" if ln.known else "no slope yet"
    if ln.gap is not None:
        how += f", no pass between {ln.gap.edge} and {ln.gap.top}: there {ln.gap.at:.0f} and {START_SLOPE} a row more, at most {ln.gap.mib:.0f}"
    return f" pass-price={int(mib(int(rows)) or 0)} MiB{was} ({how}, {len(PASSES)} passes up to {ln.widest} rows; {ENV}=0 = as before)"


def _say() -> None:
    ln, n = line(), int(STATE["n"])
    if ln is None:
        return
    was: Optional[Line] = STATE["said"]
    if was is None or was.known != ln.known or n % 32 == 0 or abs((ln.high + ln.per * ln.widest) - (was.high + was.per * ln.widest)) >= 100.0:
        STATE["said"] = ln
        logger.info("%s a pass that streams every cold expert and begins a pool of its own: %s, %d such passes so far, the last %d rows %.0f MiB (the prompt's keys and values apart; %s=0 = the price as before)",
                    MARK, f"no pass lies between {ln.gap.edge} and {ln.gap.top} rows: there {ln.gap.at:.0f} MiB and the most a row ever took, {START_SLOPE}, at most {ln.gap.mib:.0f}; beyond {ln.per:.3f} a row" if ln.gap is not None
                    else f"{ln.high:.0f} MiB + {ln.per:.3f} a row between {ln.low} and {ln.widest} rows" if ln.known else f"no slope yet, the widest {ln.widest} rows", n, PASSES[-1].rows, PASSES[-1].mib, ENV)


def reset() -> None:
    """Tests."""
    PASSES.clear()
    OTHERS.clear()
    STATE.update(n=0, said=None, line=None, of=None, ways=None, routed=False)
