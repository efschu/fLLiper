# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the line: a long prompt goes through all cards one behind the other, each of them computes blocks of its own, and the host's card leads.

``formhp_pd_plan`` says who computes which blocks (a :class:`~flliper.srt.formhp_pd_plan.Segment` each), ``formhp_pd_stage`` is what the partner cards do with that, ``formhp_pd_link`` carries a piece from card to card, a
model's own part is its home stage (``models/deepseek_v41_stage.Home``). Here is what the host does with a prompt: it cuts it into pieces, has the cards open, feeds the pieces in, computes its own segments, moves the
conversation's state on behind every piece that is through, and has everything given back.

THE ORDER of its segments is fixed before the prompt begins (``formhp_pd_stage.turns``, the same rule on every card), so nobody asks who is next and nobody waits in a circle, with one place for a piece a card. While the
host waits, for a piece or for a place, it looks at the cards (``Stages.check``): one that has failed ends the wait.

WHAT CAN GO WRONG. The state moves on behind whole pieces only, one behind the other. Whatever fails, a card, a copy, a sum, the host's own part: the pieces under way count for nothing, every card gives back what it had, and
the state stands behind the last piece that was through. From there the prompt goes on another way (:class:`LineFailed`); nothing is computed twice that counts, nothing wrong is kept.

THE HOST'S MEMORY. A piece is computed in the memory it was fetched into; what the next card gets of it stays there until it is over. So beside the piece in hand there are at most :attr:`Line.hold` on their way out.

Nothing here knows a model or a number format."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_pd_plan import Segment
from flliper.srt.formhp_pd_stage import PIECE_S, StageFailed, StageOrder, Stages, _Watched, passes, shapes, turns

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD LINE"
#: s the host waits for a piece or a place before it looks at the cards again, and for all cards to give back what they had (they read gigabytes of experts from a drive; without them no round can follow)
LOOK_S, BACK_S = 0.05, 120.0
#: s between two questions whether anybody still waits for the answer
ASK_S = 0.25
#: what is for the state at home travels with the piece under this name (``formhp_pd_stage.handed_on``)
HOMEWARD = "home."


class LineFailed(RuntimeError):
    """The pipeline did not take the prompt to its end; its state stands behind the last piece that was through. ``oom`` = for want of memory, ``again`` = the next prompt may be tried."""

    def __init__(self, why: str, oom: bool = False, again: bool = True):
        super().__init__(why)
        self.oom, self.again = bool(oom), bool(again)


class AskerGone(LineFailed):
    """Whoever asked does not wait for the answer any more: no defect."""


class NotNow(LineFailed):
    """Something else has to end first (experts on their way between the cards): no defect, the prompt's next tokens may be asked again."""


class CardLost(RuntimeError):
    """A partner card has not given back what it took for a prompt: where its tables name experts, other bytes stand. Nobody may compute with it any more, whatever that costs: whoever calls this server's model lets it end."""


#: how wide a prompt's first and last pieces are against those between them where they are narrower: while the first ones run through the cards behind home, and while the last ones do, most cards have nothing to compute
FRONT, BACK = (0.4, 0.7), (0.4, 0.6, 0.8)


def split(first: int, whole: int, width: int, unit: int = 1, tail: int = 0, ramp: bool = False) -> Tuple[Tuple[int, int, int], ...]:
    """[(tokens in front, tokens, how many of them are the prompt's end)] of the tokens ``first`` .. ``whole`` - 1: as few pieces as ``width`` allows, one about as long as the other (``ramp``: the ones at both ends narrower,
    :data:`FRONT`, :data:`BACK`), every one but the last a multiple of ``unit``; the last ``tail`` tokens lie in one piece. () = that cannot be."""
    todo, width = int(whole) - int(first), int(width) // unit * unit
    if todo <= 0 or width < max(unit, tail):
        return ()
    for k in range(-(-todo // width), todo // unit + 2):
        wide = [1.0] * k
        for i, f in enumerate(FRONT[:k] if ramp else ()):
            wide[i] = min(wide[i], f)
        for i, f in enumerate(BACK[:k] if ramp else ()):
            wide[k - 1 - i] = min(wide[k - 1 - i], f)
        upto, at = 0.0, []
        for w in wide:
            at.append(int(todo // unit * upto / sum(wide) + 1e-9) * unit)
            upto += w
        at.append(todo)
        long = [b - a for a, b in zip(at, at[1:])]
        if max(long) <= width and min(long) > 0:
            break
    else:
        return ()
    if long[-1] < tail:                                      # (a piece shorter than the prompt's end: the last one takes what it lacks from those in front of it)
        return ()
    return tuple((int(first) + a, n, int(tail) if i == k - 1 else 0) for i, (a, n) in enumerate(zip(at, long)))


class _Out(NamedTuple):
    """A piece on its way to the next card."""
    link: Any
    piece: int
    segment: int
    parts: Any                                               # (its memory)


class Turn(NamedTuple):
    """What one of the host's own turns took."""
    piece: int
    segment: int
    waited: float                                            # ms the host stood until the piece was there
    room: float                                              # ... until memory for it was free again
    host: float                                              # ms the host launched the segment
    came: float                                              # ms of these it stood for experts
    out: float                                               # ms until the next card's link had taken it over
    began: float                                             # ms, when the piece was there, on the clock all processes of the machine share
    card: Dict[str, float]                                   # the card's ms by the clock's names


class Line:
    """``home`` = the model's stage on this card, ``stages`` the partner cards', ``links(order)`` -> {segment: the link into it} as far as this card hangs on them, ``supply`` = the experts' supply of this card, ``card`` = the
    device it computes on (None = no card, everything is done when a call comes back)."""

    def __init__(self, home: Any, stages: Stages, links: Callable[[StageOrder], Mapping[int, Any]], supply: Any, card: Any = None, rank: int = 0, hold: int = 1, seconds: float = PIECE_S,
                 packet: Optional[Callable[..., Any]] = None):
        self.home, self.stages, self._links, self.supply, self.card, self.rank = home, stages, links, supply, card, int(rank)
        if packet is None:
            from flliper.srt.formhp_pd_link import Packet as packet
        self.packet = packet
        self.hold, self.seconds = int(hold), float(seconds)
        #: a context: what is allocated in it is a piece's and goes when the prompt is through (a pool of memory of its own). The state moves on outside of it
        self.inside: Callable[[], Any] = contextlib.nullcontext
        self.order: Optional[StageOrder] = None
        self.cut: Tuple[Segment, ...] = ()
        self.links: Dict[int, Any] = {}
        self.hung: Any = None                                # (the links as their maker gave them)
        self.out: List[_Out] = []
        self.turns: List[Turn] = []
        self._kept: List[Tuple[Tuple[Any, ...], List[Any]]] = []                              # (turns whose marks the card has not passed yet)
        self.report: Any = None
        self.began = 0.0                                     # (ms, the prompt's beginning on the clock all processes of the machine share)
        self.count = {"prompts": 0, "pieces": 0, "tokens": 0, "given up": 0}

    # -- a prompt
    def prompt(self, order: StageOrder, st: Any, feed: Callable[[Any], Sequence[Any]], before: Callable[[Any], None] = lambda _p: None, behind: Callable[[Any], None] = lambda _p: None,
               gone: Callable[[], bool] = lambda: False) -> Any:
        """All pieces of ``order`` behind the state ``st``. ``feed(p)`` = what the home stage's ``feed`` takes of the piece ``p`` besides it; ``before(p)`` and ``behind(p)`` = around the moment the state moves on behind it;
        ``gone()``, asked every now and then: does nobody wait for the answer any more (:class:`AskerGone`)?
        -> what the last segment left of the prompt's end, in the pieces' memory (None = the prompt does not end with these pieces). Raises :class:`LineFailed`, and
        :class:`CardLost`."""
        self.order, self.cut, self.links, self.out, self.turns, self._kept, self.report = order, tuple(order.plan.cut), {}, [], [], [], None
        self.gone, self._asked = gone, time.monotonic()
        self.count["prompts"] += 1
        failed, left, t0 = None, None, time.perf_counter()
        self.began = 1e3 * t0
        try:
            self.stages.open(order, wait=False)              # (the first piece is computed here while they open)
            self.hung = self._links(order)
            self.links = dict(self.hung)
            mine = turns(self.cut, len(order.pieces), self.rank, lag=int(order.plan.parts.get("lag", 0)))
            with self.inside():
                self.home.begin(st, self.cut)
                self.supply.begin([b for _k, s in mine for b in range(self.cut[s].first, self.cut[s].end)])           # (once: what the next segment asks for comes while this one is computed)
            for k, s in mine:
                on = self._turn(k, s, st, feed, before, behind)
                left, on = on if on is not None else left, None
            self._empty(0)
        except BaseException as exc:  # noqa: BLE001 -- whatever it is: the cards have to be told, and the prompt goes on another way
            failed, left = self._why(exc), None
            if not isinstance(exc, Exception):
                self._end(str(failed))
                raise
        if failed is not None:                               # (out here: the exception held the piece's tensors, and with them their memory)
            self.count["given up"] += 1
        self._end("" if failed is None else str(failed))
        lost = sorted({*getattr(self.report, "silent", ()), *getattr(self.report, "lost", ())})
        if lost:
            raise CardLost(f"{MARK}: card(s) {lost} have not given back what they took for prompt {order.prompt}: {getattr(self.report, 'failed', '') or 'no word from them'}")
        wrong = getattr(self.report, "failed", "")
        if failed is None and wrong:                         # (a card that could not give back what it had: the pieces are through, the state is right, and it is not asked again)
            logger.warning("%s prompt %d is through, but %s", MARK, order.prompt, wrong)
        took, n = time.perf_counter() - t0, sum(p[1] for p in order.pieces)
        if failed is not None:
            left = None
            logger.log(logging.WARNING if failed.again else logging.ERROR, "%s GIVEN UP at %d of %d tokens after %.2f s, the prompt goes on another way: %s", MARK, getattr(st, "pos", -1), order.pieces[0][0] + n, took, failed)
            raise failed
        logger.info("%s %d + %d tokens in %.2f s (%.0f a second), %d pieces of up to %d through %s%s", MARK, order.pieces[0][0], n, took, n / max(took, 1e-9), len(order.pieces), order.width, order.plan.text(), self.text())
        return left

    def _check(self) -> None:
        """Between two steps of this card's own and in every loop in which it waits. Raises where the prompt does not go through any more."""
        self.stages.check()
        now = time.monotonic()
        if now - self._asked >= ASK_S:
            self._asked = now
            if self.gone():
                raise AskerGone("whoever asked does not wait for the answer any more")

    def _why(self, exc: BaseException) -> LineFailed:
        if isinstance(exc, AskerGone):
            return exc.with_traceback(None)                  # (it goes on up: without the frames of the turn, and their tensors)
        try:                                                 # (what a card says of itself is the reason, not what the host saw of it)
            self.stages.check()
        except StageFailed as said:
            exc = said.with_traceback(None)                  # (its traceback holds this frame, which holds it: with it every frame of the turn that broke off, and their tensors)
        except Exception:  # noqa: BLE001 -- nothing is open
            pass
        if isinstance(exc, StageFailed):
            return LineFailed(str(exc), "out of memory" in str(exc).lower(), exc.again)
        from flliper.srt.formhp_vram_ledger import is_oom

        oom = is_oom(exc)
        if not oom:
            logger.exception("%s the host's own part of prompt %d", MARK, self.order.prompt)
        return LineFailed(f"{type(exc).__name__}: {str(exc)[:300]}", oom, passes(exc))

    def _end(self, why: str) -> None:
        """Nobody writes into anybody's memory any more, and every card has given back what it had."""
        if why:
            self.stages.halt(why)
            for link in self.links.values():
                self._quietly(link.drop, why)
        self._quietly(self.supply.end)                       # (in front of the cards' leave: nobody is asked for an expert behind it)
        self.report = self.stages.close(self._quiet, seconds=BACK_S)
        self.home.drop()
        self.out = []
        self._quietly(self._read, True)
        self._quietly(lambda: logger.info("%s prompt %d, s from its beginning: %s", MARK, self.order.prompt, self.beat()))

    def _quiet(self) -> None:
        wrong = None
        for link in self.links.values():
            try:
                link.close()
            except Exception as exc:  # noqa: BLE001 -- the others are closed all the same
                wrong = wrong or exc
        self.links, self.hung = {}, None
        if wrong is not None:
            raise wrong

    @staticmethod
    def _quietly(call: Callable[..., Any], *a: Any) -> None:
        try:
            call(*a)
        except Exception:  # noqa: BLE001 -- the prompt is over or off, and why has been said
            logger.exception("%s at the end of a prompt", MARK)

    # -- one of this card's turns
    def _turn(self, k: int, s: int, st: Any, feed: Any, before: Any, behind: Any) -> Any:
        seg, (first, n, tail), now, clock = self.cut[s], self.order.pieces[k], time.perf_counter, self.supply.clock
        t0 = now()
        self._empty(self.hold)
        t1 = now()
        with self.inside():
            if s == 0:
                self._check()
                clock.marks, clock.inside = [], ["dense"]
                clock.mark("")
                p = self.packet(k, 0, first, n, tail, ())
                with clock.part("beginning"):
                    parts = self.home.feed(p, *feed(p))
                t2 = t1
            else:
                p, parts = self._come(k, s)
                t2 = now()
            total, was = self.supply.total, float(self.supply.total.get("wait_ms", 0.0))
            on, _mine = self.home.run(seg, p, parts, _Watched(self.supply, lambda _b: self._check()))
            parts = _mine = None
            clock.mark("dense")
            t3 = now()
            if s + 1 < len(self.cut):
                self._hand_on(p._replace(segment=s + 1, parts=shapes(on)), on)
                on = None
        if s + 1 == len(self.cut):                           # (out of the pieces' memory: what the state keeps, and whoever writes of it, outlives them)
            self._sound(k)
            before(p)
            self.home.commit(st, p)
            behind(p)
            self.count["pieces"] += 1
            self.count["tokens"] += n
        t4 = now()
        self._kept.append(((k, s, 1e3 * (t2 - t1), 1e3 * (t1 - t0), 1e3 * (t3 - t2), float(total.get("wait_ms", 0.0)) - was, 1e3 * (t4 - t3), 1e3 * t2), clock.marks))
        self._read(wait=False)
        return on if tail and s + 1 == len(self.cut) else None

    def _sound(self, k: int) -> None:
        """In front of the moment the state moves on: this card has computed the piece to its end, the bytes it came in have been compared with the sender's (a link hands a piece out while its copies are still under way), and
        this card has counted the rows of every expert as the host did (the kernel raises otherwise). What other cards computed of it they have looked at before they handed it on."""
        end, hung = self._event(), self.hung
        self._until(lambda: (end is None or end.query()) and not getattr(hung, "unsure", 0), f"piece {k} on this card")
        if getattr(hung, "off", ""):
            raise RuntimeError(f"the links: {hung.off}")
        settle = getattr(self.supply.kernel, "settle", None)
        if callable(settle):
            settle()

    def _until(self, done: Callable[[], bool], what: str) -> None:
        t0 = time.monotonic()
        while not done():
            self._check()
            if time.monotonic() - t0 > self.seconds:
                raise TimeoutError(f"{what}: not after {self.seconds:.0f} s")
            time.sleep(1e-4)

    def _tried(self, call: Callable[[], Any], what: str) -> Any:
        """``call()`` until it does not raise :class:`TimeoutError` any more; the cards are looked at in between."""
        t0 = time.monotonic()
        while True:
            self._check()
            self._gone()
            try:
                return call()
            except TimeoutError:
                if time.monotonic() - t0 > self.seconds:
                    raise TimeoutError(f"{what}: not after {self.seconds:.0f} s") from None

    def _come(self, k: int, s: int) -> Tuple[Any, Dict[str, torch.Tensor]]:
        """The piece ``k`` in front of segment ``s``, in memory of this card's own; the place it lay in on the card before is given back."""
        link, clock, want = self.links[s], self.supply.clock, self.order.pieces[k]
        p, parts, there = self._tried(lambda: link.get(k, s, LOOK_S, into=self._into), f"piece {k} for segment {s}")
        got = (int(p.piece), int(p.segment), int(p.first), int(p.n), int(p.tail))
        if got != (k, s, *want):
            raise RuntimeError(f"piece {k} for segment {s} should be {(k, s, *want)}, {got} came")
        clock.marks, clock.inside = [], ["dense"]
        clock.mark("")
        if there is not None:
            rows = link.rows(k, s) if callable(getattr(link, "rows", None)) and hasattr(self.home, "comes") else [(int(p.n), there)]
            torch.cuda.current_stream(self.card).wait_event(rows[0][1] or there)              # (the small parts and the first rows; the model's first block waits for the others range by range)
            self.home.comes = rows[1:]
        clock.mark("received")
        home = {name[len(HOMEWARD):]: t for name, t in parts.items() if name.startswith(HOMEWARD)}
        if home:
            self.home.arrived(k, home)
        link.done(k, s, after=[] if there is None else [there])                               # (it lies here now)
        return p, {name: t for name, t in parts.items() if not name.startswith(HOMEWARD)}

    def _into(self, p: Any) -> Dict[str, torch.Tensor]:
        return {name: torch.empty(shape, dtype=getattr(torch, dtype), device=self.card or "cpu") for name, shape, dtype in p.parts}

    def _hand_on(self, p: Any, parts: Dict[str, torch.Tensor]) -> None:
        link, done = self.links[p.segment], self._event()
        self._tried(lambda: link.put(p, parts, done, seconds=LOOK_S), f"a place for piece {p.piece} in front of segment {p.segment}")
        self.out.append(_Out(link, p.piece, p.segment, parts))

    def _event(self) -> Any:
        return None if self.card is None else torch.cuda.current_stream(self.card).record_event()

    def _gone(self) -> int:
        """-> how many pieces are still on their way to the next cards. A link whose last one is over there is closed at once: a card it only passes through (a window) gives its room back when nobody comes any more."""
        left = [o for o in self.out if not o.link.sent(o.piece, o.segment)]
        for o in self.out:
            if o not in left and o.piece == len(self.order.pieces) - 1:
                o.link.close()
        self.out = left
        return len(left)

    def _empty(self, most: int) -> None:
        """At most ``most`` pieces are still on their way to the next cards."""
        self._until(lambda: self._gone() <= most, "a piece on its way to the next card")

    # -- times
    def _read(self, wait: bool) -> None:
        clock = self.supply.clock
        while self._kept:
            told, marks = self._kept[0]
            if marks and not marks[-1][1].query():
                if not wait:
                    return
                marks[-1][1].synchronize()
            self._kept.pop(0)
            clock.marks, clock.inside = marks, ["dense"]
            self.turns.append(Turn(*told, clock.read()))

    def beat(self) -> str:
        """When every card computed which piece: from when the piece was there until its host had launched the last of it (a host is ahead of its card by the ring's length)."""
        spans: Dict[int, List[Tuple[float, float, int, int]]] = {}
        for t in self.turns:
            spans.setdefault(self.rank, []).append((t.began, t.began + t.host, t.piece, t.segment))
        for r, ms in getattr(self.report, "ms", {}).items():
            for (k, s), row in zip(turns(self.cut, len(self.order.pieces), r), ms):
                if row[-1] > 0:
                    spans.setdefault(r, []).append((float(row[-1]), float(row[-1] + row[-2]), k, s))
        said = lambda a, b, k, s: f"{k}[{self.cut[s].first}, {self.cut[s].end}) {(a - self.began) / 1e3:.2f}-{(b - self.began) / 1e3:.2f}"                                 # noqa: E731
        return "; ".join(f"card {r}: " + ", ".join(said(*x) for x in sorted(some)) for r, some in sorted(spans.items()))

    def text(self) -> str:
        """This card's ms a turn, by its segments."""
        out = []
        for s, seg in enumerate(self.cut):
            mine = [t for t in self.turns if t.segment == s]
            if not mine:
                continue
            mean = lambda f: sum(f(t) for t in mine) / len(mine)                               # noqa: E731
            names = list(dict.fromkeys(n for t in mine for n in t.card))
            out.append(f"[{seg.first}, {seg.end}): waited {mean(lambda t: t.waited):.0f}, for memory {mean(lambda t: t.room):.0f}, launched {mean(lambda t: t.host):.0f} (experts not there {mean(lambda t: t.came):.0f}), "
                       f"handed on {mean(lambda t: t.out):.0f}" + "".join(f", {n} {mean(lambda t, n=n: t.card.get(n, 0.0)):.0f}" for n in names))
        return "; this card's ms a turn: " + " | ".join(out) if out else ""
