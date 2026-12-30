# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100): in a recorded decode round a block's experts run BESIDE its mixer, not after it.

The router and the experts of Mistral Large 5 read the residual streams as they stand at the block's START (the shortcut read); only the shared expert needs the
mixer's result. The block still ran everything in a row: mixer, router, request to the 3080s, the 5090's own experts, their results, shared expert. Kernel by
kernel in the trace of 22.12.2026 (a9024c2749, one session, 4 rows, median of 119 rounds): mixers + shared experts 2.65 ms, windows 2.69 ms of a 9.30 ms round.

With the fork the router and the request go out first; the mixer and the shared expert then run on the window's side stream (formhp_graph_window, the way
FORMHP-SHARED-SIDE has run Qwen's shared expert since October) while the main stream computes the card's own experts. Both meet before the partners' results
are collected. The order is Basalt's (v0.10.0, MIT; models/mistral5/session_forward.cpp:238 and :359-387, "the card's own experts beside the mixer"); its code is not
copied, the window, its side stream and its join are this tree's.

What stays on the main stream: the router, the request, the tier tables, every read of an expert row, the collect. So the swap sees what it saw before
(the first request of a round stays in the replay on the main stream, one open request a partner), and an event behind the replay covers both branches.
The kernels and their inputs are the same ones; only their order in time changes.

``FLLIPER_ML5_WINDOW_FORK`` = 1 (default) | 0 (the block in a row) | ab (both orders are recorded, one set of graphs each: a comparison in ONE boot; the runtime
switch file's ``FLLIPER_ML5_WINDOW_FORK_ARM`` = 0 replays the old order from the next round on, 1 or no entry the fork). After a change of the arm the C++ round engine records the
round's end anew, once a width and once more for rounds with a temperature: 0.4 - 1.7 s each. Measured there, both orders in one boot, 59k: one session
8.92 -> 7.77 ms a round, eight 21.19 -> 19.06.

WHO GOES FIRST ON THE CARD (qwen-v100-1223). The graphs are recorded at the greatest stream priority and the side stream had the least, so the mixer's eight or so kernels, each waiting for
the one before, got onto the card behind the experts' two large grids. By the clock the mixer's side then ended last: c21 and c22, 23.12., ``beside_ms`` 3.35 / 3.55 against ``own_ms`` 2.99 / 3.19 a round
with one session, 8.18 / 8.22 against 6.58 / 6.93 with eight -- the round waits for it. ``FLLIPER_ML5_WINDOW_RANK`` = 1 (default): the mixer's side goes first (formhp_pdconc.branch_stream, the chain one
below), the experts fill what it leaves; 0 = as before; ab = both ranks are recorded, a comparison in ONE boot by the same arm (1 = the mixer first). Basalt ranks its experts first here
(mistral5/session.cpp:293-298 and session_forward.cpp:366-374: ``decode_own`` on the stream at the greatest priority); there one card holds most of them and they are the longer side.

THE DRAFTER'S BLOCK (:data:`DRAFT`). The MTP block has the same shape -- router and experts read the layer input, the shared expert the attention's
result -- and no 3080s in it. Three such passes a round: 58 us of router and experts each, after 75 - 100 us of attention and shared expert (one row, trace of 22.12.). There the experts
go to the side stream and the attention stays (Basalt's session_mtp.cpp:165-178): :meth:`Fork.beside`. ``FLLIPER_ML5_DRAFT_FORK`` = 1 (default) | 0; no second order in one boot, the round
engine holds the draft graphs it was given.

THE GUARD. A kernel of the mixer that lands on the main stream (a library that keeps its own stream handle) would lose its order behind the mixer's earlier
kernels: a race, not an error. While a graph is recorded the main stream must not gain a node between fork and join except the window's own, so its last nodes are read
before and after the mixer's part (:func:`tail`). A difference is a stray: the recording ends normally, its graph is dropped and the width is recorded again in the old
order, the fork is off for the boot and the BOOT-SELFTESTS line names it."""
from __future__ import annotations

import contextlib
import logging
import os
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: the graph key's variant of the old order when both are recorded
INLINE = "inline"
_TAIL_SAID: List[str] = []


def _side_stream_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SHARED_SIDE.get())
    except Exception:  # noqa: BLE001 -- default on
        return True


class Fork:
    """One place where a recorded pass may run a block's experts beside its mixer: its switch, what its recordings showed, which order the last replay ran."""

    def __init__(self, mark: str, env: str, arm_env: Optional[str], unit: str, rank_env: Optional[str] = None):
        self.mark, self.env, self.arm_env, self.unit, self.rank_env = mark, env, arm_env, unit, rank_env
        self.reset()

    def reset(self) -> None:
        self._off: Optional[str] = None
        self._inline = 0
        #: qwen-v100-1223: > 0 = what is recorded now keeps the old ranks; what the second set of graphs differs in ("order" | "rank" | "launches"); the rank the last replay ran, 1 = the mixer's side first
        self._ranked_off = 0
        self._second = "order"
        self._last_rank: Optional[int] = None
        self._first: Optional[int] = None         # did the first set's mixers get the card's stream for branches that go first
        self._first_before: Optional[int] = None  # .. and those of a second set that differs in the launches: what begins early runs on the window's own side stream, the other order on the one that goes first
        self._strays: List[str] = []
        #: the order of the replay launched last, 1 = fork, 0 = the old one -- what a clock sample taken around it measured. None = a model without a fork (Qwen's window has a
        #: side stream too, for its shared expert alone: its clocks and prices stay as they are)
        self._last_arm: Optional[int] = None
        self._forked = 0
        self._guarded = 0
        self._streams: Dict[str, Any] = {}
        #: ds41-1228: the model has a second form of the launches around its experts and asks for a set of graphs with it (:meth:`compare_launches`); > 0 = what is recorded now is that set; the set the last
        #: replay ran, 1 = the launches as they are, 0 = as they were, None = there is one set, or its two differ in something else
        self._launches, self._as_before, self._last_set = False, 0, None

    def mode(self) -> str:
        """``"1"`` / ``"0"`` / ``"ab"`` (only where an arm can be picked at run time); an unknown word is the default."""
        v = str(os.environ.get(self.env, "1") or "1").strip().lower()
        if v in ("0", "off", "false", "no"):
            return "0"
        return "ab" if v in ("ab", "both", "2") and self.arm_env else "1"

    def on(self) -> bool:
        """What is recorded (or warmed up) now runs the mixer's part beside the experts. Without the side stream there is no beside: the old order."""
        return self._off is None and self._inline == 0 and self.mode() != "0" and _side_stream_on()

    def rank_mode(self) -> str:
        """``"1"`` = what runs beside the experts goes first on the card, ``"0"`` = the experts do, ``"ab"`` = both are recorded; an unknown word is the default."""
        v = str(os.environ.get(self.rank_env or "", "1") or "1").strip().lower() if self.rank_env else "0"
        if v in ("0", "off", "false", "no"):
            return "0"
        return "ab" if v in ("ab", "both", "2") and self.arm_env else "1"

    def beside_first(self) -> bool:
        """What is recorded (or warmed up) now ranks the mixer's side in front of the experts."""
        return self._ranked_off == 0 and self.rank_mode() != "0"

    def both(self) -> bool:
        """Two sets of graphs are recorded in this boot: both orders, or the fork in both ranks."""
        return self._off is None and (self.mode() == "ab" or (self.mode() == "1" and self.rank_mode() == "ab"))

    def compare_launches(self) -> None:
        """ds41-1228: called by a model before its first recording: record a second set of graphs in which :meth:`as_before` is true. The window forks in both; which of its
        branches goes first on the card may differ with the launches, and the clock's line says it of the set it is about."""
        self._launches = True

    def two_sets(self) -> bool:
        """Is every width recorded twice, whatever the two differ in? One comparison a boot: the fork's own (:meth:`both`) goes first."""
        return self.both() or (self._launches and self._off is None and self.mode() == "1")

    def as_before(self) -> bool:
        """What is recorded (or warmed up) now takes the launches as they were (the second set of :meth:`compare_launches`)."""
        return self._as_before > 0

    def off(self, why: str) -> None:
        self._off = str(why)
        logger.error("%s SELFTEST OFF: %s -- every width is recorded in the old order (the mixer, then the experts)", self.mark, why)

    def off_why(self) -> Optional[str]:
        return self._off

    @contextlib.contextmanager
    def inline_scope(self) -> Iterator[None]:
        """What is recorded in here keeps the old order (the second set of graphs of ``ab``, the repeat after a stray)."""
        self._inline += 1
        try:
            yield
        finally:
            self._inline -= 1

    @contextlib.contextmanager
    def second_scope(self) -> Iterator[None]:
        """What is recorded in here is the second set of graphs of an ``ab``: the old order, or the fork in the old ranks (the order's comparison goes first where both are asked for)."""
        if self.mode() == "ab":
            self._second = "order"
            with self.inline_scope():
                yield
            return
        if not self.both():
            self._second = "launches"
            self._as_before += 1
            try:
                yield
            finally:
                self._as_before -= 1
            return
        self._second = "rank"
        self._ranked_off += 1
        try:
            yield
        finally:
            self._ranked_off -= 1

    def arm(self) -> int:
        """The set the next round replays when two are recorded: 1 = fork (the mixer's side first), 0 = the old order (the old ranks)."""
        return 0 if str(os.environ.get(self.arm_env or "", "1") or "1").strip().lower() in ("0", "off", "false", "no") else 1

    def note_replay(self, a: int, two: bool = False) -> None:
        """The set launched now; ``two`` = this width has both. Two ranks of the fork are both a fork: the clocks and the prices read the order."""
        self._last_set = int(a) if two and self._second == "launches" else None
        if self._last_set is not None:
            self._last_arm, self._last_rank = 1, self._first if a else self._first_before
        elif two and self._second == "rank":
            self._last_arm, self._last_rank = 1, int(bool(a and self._first))
        else:
            self._last_arm, self._last_rank = int(a), self._first if a else None

    def replay_set(self) -> Optional[int]:
        return self._last_set

    def replay_rank(self) -> Optional[int]:
        return self._last_rank

    def replay_arm(self) -> Optional[int]:
        return self._last_arm

    def note_forked(self, first: bool = False) -> None:
        self._forked += 1
        if self._as_before:
            self._first_before = int(first)
        elif self._ranked_off == 0:
            self._first = int(first)

    def forked(self) -> int:
        """Blocks whose mixer part ran beside the experts since the last call of :meth:`take_strays` (recorded and warmed up)."""
        return self._forked

    def guard(self, layer: int, before: Optional[Tuple[int, ...]], after: Optional[Tuple[int, ...]]) -> None:
        """The main stream's last nodes before and after the mixer's part of block ``layer``: equal = nothing was launched there."""
        if before is None or after is None:
            return
        self._guarded += 1
        if before != after:
            self._strays.append(f"{self.unit} {int(layer)}")

    def take_strays(self) -> str:
        """The strays since the last call as one text ("" = none); both counters start over."""
        s, self._strays, self._forked = self._strays, [], 0
        return "" if not s else f"a kernel of the mixer's part went to the main stream in {len(s)} {self.unit}(s): {', '.join(s[:6])}"

    def say(self, orders: Dict[int, Tuple[int, ...]], who: str = "") -> str:
        """The boot's line once every width of a runner (``who``) is recorded: the widths by order, and how many blocks the guard saw."""
        forks = sorted(k for k, v in orders.items() if 1 in v)
        twice = sorted(k for k, v in orders.items() if len(v) == 2)
        old = sorted(k for k, v in orders.items() if 1 not in v)
        verdict = "OFF" if self._off is not None else ("OK" if self._guarded else "UNCHECKED (guard blind)")
        rank = "" if not self.rank_env else f"; {'the mixer' if self._first else 'the experts'} first on the card{', the second set the experts' if twice and self._second == 'rank' else ''} ({self.rank_env})"
        line = (f"{self.mark} SELFTEST {verdict}: experts beside the mixer in the recorded widths {_csv(forks)}, both {dict(rank='ranks', launches='sets of launches').get(self._second, 'orders')} in {_csv(twice)}, the old order alone in {_csv(old)}"
                f"{' of ' + who if who else ''}; the guard read {self._guarded} {self.unit}{'es' if self.unit.endswith('s') else 's'} ({self.env}=0 = the mixer first"
                + (f", ab = both orders, {self.arm_env}=0 in the switch file = the old one's graphs)" if self.arm_env else ")") + rank)
        logger.log(logging.INFO if verdict == "OK" else logging.WARNING, line)
        return line

    def side_stream(self, device: Any, capturing: bool) -> Optional[Any]:
        """This fork's own side stream on ``device``, made by the first warm-up pass and never inside a recording (None there: the old order)."""
        key = str(device)
        if key not in self._streams and not capturing:
            from flliper.srt.layers.attention.formhp_commit_graph import private_capture_stream

            self._streams[key] = private_capture_stream(device)
        return self._streams.get(key)

    def beside(self, part: Callable[[], Any], own: Callable[[], Any], device: Any, capturing: bool, layer: int = 0) -> Tuple[Any, Any]:
        """``part`` on the side stream while ``own`` runs on the current one -> (what each returned), both done in stream order. For a block without a window of its own; the
        Form B window forks and joins in formhp_graph_window."""
        import torch

        cur, side = torch.cuda.current_stream(device), self.side_stream(device, capturing)
        if side is None:
            return part(), own()
        self.note_forked()
        side.wait_stream(cur)
        nodes = tail(cur) if capturing else None
        with torch.cuda.stream(side):
            a = part()
        if nodes is not None:
            self.guard(layer, nodes, tail(cur))
        b = own()
        cur.wait_stream(side)
        return a, b


#: the Form B window's: the 28 MoE blocks of a recorded verify round. Its arm is named by the runtime switch file (formhp_pf2b_switches.NAMES)
WINDOW = Fork("ML5-WINDOW-FORK", "FLLIPER_ML5_WINDOW_FORK", "FLLIPER_ML5_WINDOW_FORK_ARM", "window", rank_env="FLLIPER_ML5_WINDOW_RANK")
#: the drafter's one block (three draft steps a round, all its experts on this card). No second order in one boot: the C++ round holds the draft graphs it was given
DRAFT = Fork("ML5-DRAFT-FORK", "FLLIPER_ML5_DRAFT_FORK", None, "draft pass")
FORKS = (WINDOW, DRAFT)



def recorded() -> Tuple[Optional[Fork], int, str]:
    """(the fork whose blocks ran since the last call, how many, their strays or "") -- all counters start over. A runner's recording holds one kind of block: nobody's = (None, 0, "")."""
    seen = [(f, f.forked(), f.take_strays()) for f in FORKS]
    return next((r for r in seen if r[1]), (None, 0, ""))


#: the window's own names, as its callers (the window's program, the clocks, the prices) use them
MARK, ENV, ARM_ENV = WINDOW.mark, WINDOW.env, WINDOW.arm_env
mode, on, both, off, off_why, inline_scope = WINDOW.mode, WINDOW.on, WINDOW.both, WINDOW.off, WINDOW.off_why, WINDOW.inline_scope
arm, note_replay, replay_arm, note_forked, forked = WINDOW.arm, WINDOW.note_replay, WINDOW.replay_arm, WINDOW.note_forked, WINDOW.forked
guard, take_strays, say = WINDOW.guard, WINDOW.take_strays, WINDOW.say
beside_first, second_scope, replay_rank = WINDOW.beside_first, WINDOW.second_scope, WINDOW.replay_rank
compare_launches, two_sets, as_before, replay_set = WINDOW.compare_launches, WINDOW.two_sets, WINDOW.as_before, WINDOW.replay_set


# -- the guard ----------------------------------------------------------------------------------------------------------------------
def tail(stream: Any) -> Optional[Tuple[int, ...]]:
    """The nodes the next node of ``stream`` would wait for while a graph is recorded on it, or None (no recording, no CUDA binding). A launch on the
    stream replaces them, so two equal readings mean: nothing was launched there in between."""
    try:
        from cuda.bindings import runtime as rt

        res = rt.cudaStreamGetCaptureInfo(int(stream.cuda_stream))
        if int(res[0]) != 0 or int(res[1]) != int(rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive):
            return None
        return tuple(sorted(int(n) for n in (res[4] or ())))
    except Exception as exc:  # noqa: BLE001 -- the guard cannot read: named once, the recording goes on
        if not _TAIL_SAID:
            _TAIL_SAID.append(type(exc).__name__)
            logger.warning("%s guard blind: the recording's last nodes cannot be read (%s: %s) -- a stray launch would not be seen", WINDOW.mark, type(exc).__name__, exc)
        return None


def _csv(v: List[int]) -> str:
    return ",".join(str(x) for x in v) or "-"


# -- what the clocks read of a forked window (pure: the stamp tables as lists) -------------------------------------------------------
def _rows(t: Any) -> List[List[int]]:
    return t.tolist() if hasattr(t, "tolist") else t


#: a stamp of the side stream may lie this far (ns) in front of the request's: what began in front of the router (:class:`Begun`) can be through before the request is out. Further back it is another replay's
BEGUN_NS = 1_000_000


class Begun:
    """ds41-1229: work beside a window that began before the window did (``FormhpGraphWindow.begin``): it runs on ``stream`` since the rows of the experts stood, next to the router and the request. The
    window takes it in the place of the ``beside`` it would have launched: it launches nothing and waits for ``stream`` where it waited before. ``nodes`` = the main stream's last nodes in front of that work
    and behind it, for the guard."""

    beside = True

    def __init__(self, stream: Any, nodes: Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]):
        self.stream, self.nodes = stream, nodes
        #: what the work left, for whoever began it
        self.got: List[Any] = []

    def __call__(self) -> None:
        return None


def window_terms(xchg: Any, door: Any, host: Any, stamped: Sequence[int], layers: int, put_door_fused: bool) -> Optional[Dict[str, float]]:
    """One forked round (ns, summed over the stamped windows and scaled to all of them): ``beside`` = request out -> the mixer and the shared expert done, ``own`` = request out
    -> the card's own experts done, ``overlap`` = the part both ran at once, i.e. what the old order would have added on top. None = a torn sample."""
    X, D, H = _rows(xchg), _rows(door), _rows(host)
    out = {"beside": 0, "own": 0, "overlap": 0}
    n = 0
    for l in stamped:
        if not 0 <= l < min(len(X), len(D), len(H)):
            return None
        s = max(int(X[l][1]), int(D[l][1])) if put_door_fused else int(D[l][1])
        side, own, end = int(H[l][0]), int(H[l][1]), int(X[l][2])
        if s <= 0 or not (s - BEGUN_NS <= side <= end and s <= own <= end):
            return None
        out["beside"] += max(0, side - s)
        out["own"] += own - s
        out["overlap"] += max(0, min(side, own) - s)
        n += 1
    return {k: v * float(layers) / n for k, v in out.items()} if n else None


def waited_legs(xchg: Any, layers: int, seen: Sequence[int], stamped_word: int, words: Tuple[int, int, int], waited_ns: int, there: bool = False) -> List[Tuple[int, int, int]]:
    """(window, seat, request stored -> its answer seen, ns) of the seat that answered last, only where this card had begun to wait for it: there the stamp is the arrival.
    ``words`` = the slots of request stored / wait entered / wait over. ``there`` (v100-1225, formhp_graphclock.seen_there_on): the stamp says itself whether the answer lay there."""
    out = []
    stored, enter, ok = words
    for l, row in enumerate(_rows(xchg)[:layers]):
        x = [int(v) for v in row]
        if len(x) <= stamped_word or x[stamped_word] != 1 or min(x[stored], x[enter], x[ok]) <= 0:
            continue
        t, seat = max((x[w], i) for i, w in enumerate(seen))
        if x[stored] <= t <= x[ok] and ((t & 1) == 0 if there else t - x[enter] > waited_ns):
            out.append((l, seat, t - x[stored]))
    return out


def undealt(r: Dict[str, Any], key: str = "peer_rtt_l") -> List[float]:
    """The partners' (or, ``cpu_rtt_l``, the processor's) answers of a round, layer by layer; none (nan) where a partner took experts in host RAM off the processor (FORMHP-RAM-SHARE): neither had the work there
    that its price is for."""
    to = r.get("dealt")
    return r[key] if to is None else [float("nan") if s >= 0 else v for v, s in zip(r[key], to)]


def prices(recs: Sequence[Dict[str, Any]], turns: Any, layers: int) -> Dict[str, Any]:
    """What one clock line may add to the tier prices (formhp_tier_cost, the swap's threshold and the next boot's plan read them). ``peer`` = per sample the 3080s' time a
    window, ``host`` = the 5090's own tier a sample, ``held`` = what keeps its last price, and why.

    A forked window's request stored -> collected holds the mixer, so neither of this card's two clocks is a price there:
      * a 3080 stamps its own time (request seen -> answer sent) in the same sampled rounds and hands it over (``turns``, formhp_peer_turn). Its price is that time of
        the slower seat plus the line's share, for BOTH orders, so a comparison of the orders does not move it. The line's share is measured where this card waited: the round
        trip less the seat's own time, same window and round. (Rounds with waiting are not used as prices themselves: they are the slow ones.)
      * the 5090's experts share the card with the mixer there. Nothing replaces that clock: the price stays as the old order last measured it.
    A model without a fork (arm None) is priced as ever."""
    if not recs or recs[-1].get("arm") is None:
        return {"peer": [undealt(r) for r in recs], "host": [r["host_tier"] for r in recs], "held": "", "src": "seen", "line_ns": None, "n": 0}
    seen = {}
    for i, r in enumerate(recs):
        t = turns.get(r["rno"]) if turns is not None and r.get("rno") is not None else None
        if t:
            seen[i] = t
            turns.note_line([rtt - t[seat][l] for l, seat, rtt in r.get("waited", ()) if seat in t])
    held = []
    line = turns.line_ns() if turns is not None else None
    if seen and line is not None:
        peer = []
        for i, t in seen.items():
            to = recs[i].get("dealt")                 # nemochonk-422b-1225 (FORMHP-RAM-SHARE): a partner that took experts out of host RAM in this layer has no price for its own there
            peer.append([max((t[s][l] for s in t if to is None or to[l] != s), default=float("nan")) + line for l in range(layers)])
    else:
        peer = [undealt(r) for r in recs if not r.get("fork")]
        if not peer:
            held.append("peer:" + ("no_turns_of_the_3080s" if not seen else "line_share_unmeasured"))
    host = [r["host_tier"] for r in recs if not r.get("fork")]
    if not host:
        held.append("host:window_fork")
    return {"peer": peer, "host": host, "held": ",".join(held), "src": "turn" if seen and line is not None else ("seen" if peer else "-"), "line_ns": line, "n": len(seen)}


def line_part(recs: Sequence[Dict[str, Any]]) -> str:
    """The clock line's fields: which order the samples ran, and the three terms of a forked round (ms, median / largest)."""
    def mm(k: str) -> str:
        v = sorted(r["beside"][k] / 1e6 for r in recs if r.get("beside"))
        return f"{v[len(v) // 2]:.2f}/{v[-1]:.2f}" if v else "-"

    word = lambda k: "-" if not recs or recs[-1].get(k) is None else recs[-1][k]  # noqa: E731
    sets = "" if not recs or recs[-1].get("set") is None else f"launches={'new' if recs[-1]['set'] else 'old'} "          # (ds41-1228, compare_launches: the clock begins a line with every change)
    return f"{sets}fork={word('arm')} mixer_first={word('first')} beside_ms={mm('beside')} own_ms={mm('own')} overlap_ms={mm('overlap')}"


def reset_for_tests() -> None:
    for f in FORKS:
        f.reset()
    _TAIL_SAID.clear()
