# SPDX-License-Identifier: Apache-2.0
"""ds41-1227 (FORMHP-STREAM-LEARN): what a prompt's window takes either way -- its experts of host RAM loaded by the routes, or all of them ahead -- learned from the windows of ordinary prompts and kept over a restart.

WHY. ``StreamAllPolicy`` had two ways to choose. The share of a layer's cold experts that a window routes (FRAC) says nothing about time: the DeepSeek-V4.1 streamed windows of 1 900 to 2 549 rows for that share, 125 ms
each instead of 65. The measured price of a pass needs passes of both ways in every width: up to twelve requests a start went the slow way to find out (27.12.: 296 to 481 rows in 2.6 to 2.8 s, routed 1.8), at every start anew.

WHAT IS LEARNED. The time of a window on the card, from its start to the start of the next one, wherever it follows a window of its own kind (the first one behind another kind has no copies ahead, or drops them). Three
curves over the rows: ``routed``, ``stream_all`` one window after the other, ``wave`` = stream-all with two ranges of the piece side by side. A long prompt brings both sides, nobody tries anything out on a request: its
pieces run as waves, and behind the last source of compressed rows every block needs 127 rows less than the one before (``V41Text.spared``), so its last piece walks down through all widths from 2 549 rows.

THE CHOICE for a width. A curve never falls with the rows, and a window never takes more a row than a narrower one; what was measured is put right by both, so a disturbed prompt does not stand for good. Between two measured
widths: the line. Wider than any: the line goes on for :data:`REACH`, further out it is as much a row as at the widest (it is no more). Narrower than any streamed one: as much as the narrowest (it is no more) -- and where
routing wins there, it wins below, for it loses rows and the streamed one's copies stay. More than :data:`MARGIN` apart: the cheaper way. Everywhere else FRAC decides, as before. What was chosen is measured by the next
prompt: a line that promised too much is put right by it.

THE WAY THAT LOST is not measured by anybody, so a wrong figure would keep it out for good. One streamed pass of 3 500 rows took 94 ms a window instead of 77; it was the only one, its line said 126 ms for 5 883 rows, and
every later piece was routed in 104 where streaming takes 85. Two rules against it. A way has no say before :data:`SURE` passes went it. And the way that lost is looked at again (:meth:`Windows.look_every`): one pass in
:data:`AGAIN` of about that width goes it if it lost by :data:`AGAIN_LOSS` or less, one in twice as many if by twice that, so it costs 0.4 % of the time however far behind it is; four times as often until :data:`SURE`
passes went it near that width, and the first one at once where none did and it would win if its line went on so far. What a look measures puts the older figures of narrower windows right (they cannot take longer), for
nobody else would. Never tried are streaming in widths narrower than any that was streamed (there it loses rows and keeps its copies) and routing from the policy's cap on (there it loads about as much as streaming, later).
The file carries figures over a restart, no verdict: the rules hold for what is read from it as well.

WHOSE. The windows of the models whose pass costs its distinct experts (plan profile ``pass_saturates``: DeepSeek-V4.1, the 422B). The others keep choosing by the price of whole passes; theirs lies in the file too. What one start has
tried out the next one does not try out anew, but it looks once a width at the way that lost there (``StreamAllPolicy._once_more``): two disturbed passes would keep it out for good.

THE DENSE LAYERS between two windows are measured by the same events (EXL3-UNPACK-ROWS): their packed weights are multiplied straight from the bits, or unpacked first, which costs a fixed time a block and little a row. From
how many rows on that pays differs by model and card (DeepSeek-V4.1 some 150, the 422B some 400, 512 for all until then). Below the limit in force every pass shows the one way, above it the other; that one is a line and
goes on below what was measured, where the two meet is the limit. Nothing is launched for it, no partner card waits, and it is the whole of what lies between two windows that counts, not the products alone: the 422B's
mixers change their kernels at the same limit. A figure in ``FLLIPER_EXL3_DENSE_UNPACK_ROWS`` stands over it.

THE FILE ``formhp-stream-price.json`` lies beside the heat, under the key of the tier costs (model and expert format, the cards with their MiB, the CPU). An entry holds for one build: the links as this start measured them
(:data:`LINK_NEAR`) and the partner cards' share (``FLLIPER_FORMHP_PARTNER_LEND_RING``). Another build learns anew. ``FLLIPER_FORMHP_STREAM_LEARN=0`` = nothing is read, kept or learned. The server runs with any folder and any
file: no folder or no file = nothing learned yet, both are made with the first write; a file or an entry of another form = the same, and it is written anew; a folder that cannot be written = this start learns for itself,
said once.

Third-party projects: Basalt (MIT) has the two ways and one fixed width between them (``g_stream_all_min`` 6 144); llama.cpp, vLLM and ExLlamaV3 have one way. Pool-adjacent-violators is textbook, twelve lines."""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import statistics
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-STREAM-LEARN"
ENV = "FLLIPER_FORMHP_STREAM_LEARN"
ROUTED, STREAMED, WAVE = KINDS = ("routed", "stream_all", "wave")
PACKED, UNPACKED = DENSE = ("dense_packed", "dense_unpacked")
#: widths an octave that are told apart, passes kept of each
CELLS, KEEP = 4, 8
#: narrower windows are routed whatever this says (the policy's floor is 256)
LEAST_ROWS = 192
#: a line holds this far beyond the measured widths; two ways closer than this are equal
REACH, MARGIN = 2.0, 0.03
#: the limit of the dense layers: never below what a decode round or a bundled launch has, the widest that is asked, a change smaller than this is none
UNPACK_LEAST, UNPACK_MOST, UNPACK_STEP = 64, 2048, 0.12
#: layers of a width that are asked for before it counts there
DENSE_SURE = 3
#: passes that went a way before it has a say
SURE = 3
#: the way that lost by this share goes one pass in so many of about that width (half an octave)
AGAIN, AGAIN_LOSS = 64, 0.25
#: links that differ by less are the same build (13.1 or 13.3 GB/s from one start to the next); builds kept a key
LINK_NEAR, BUILDS = 0.2, 4
#: seconds between a prompt and the file
SAVE_S = 3.0
#: what a value of another form in the file raises where a number is made of it
_ODD = (TypeError, ValueError, OverflowError)


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _middle(v: Sequence[Tuple[float, float]]) -> float:
    """The weighted median of ``(value, weight)``."""
    v, half = sorted(v), sum(w for _x, w in v) / 2.0
    for x, w in v:
        half -= w
        if half <= 0:
            return x
    return v[-1][0]


def _between(p: Sequence[Tuple[float, float]], x: float) -> float:
    """The line between the two points of ``p`` around ``x`` (inside its range)."""
    return next((ya + (yb - ya) * (x - xa) / (xb - xa) for (xa, ya), (xb, yb) in zip(p, p[1:]) if x <= xb), p[-1][1])


def _slope(pts: Sequence[Tuple[float, float]], end: Tuple[float, float]) -> float:
    """ms a row at the end ``end`` of a curve: the line through its points within two octaves; 0 = flat .. as much a row as there at most. One point: the middle of the two."""
    x, y = end
    near = [p for p in pts if x / 4.0 <= p[0] <= 4.0 * x]
    mx, my = sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near)
    var = sum((p[0] - mx) ** 2 for p in near)
    k = sum((p[0] - mx) * (p[1] - my) for p in near) / var if var > 0 else 0.5 * y / x
    return min(y / x, max(0.0, k))


class Windows:
    """The measured windows: (prefix class, kind, width) -> the last :data:`KEEP` passes, each ``[rows, ms, windows]``."""

    def __init__(self) -> None:
        self.seen: Dict[Tuple[int, str, int], List[List[float]]] = {}
        self._n: Dict[Tuple[int, str], int] = {}
        self._pts: Dict[Tuple[int, str], List[Tuple[float, float]]] = {}
        self._ends: Dict[Tuple[int, str], float] = {}

    @staticmethod
    def cell(rows: float) -> int:
        return int(round(CELLS * math.log2(max(1.0, float(rows)))))

    def note(self, cls: int, kind: str, rows: float, ms: float, n: int = 1, look: bool = False) -> None:
        """``look``: the pass was a look at the way that lost."""
        if look:
            for (c, k, cell), old in self.seen.items():
                if k == kind and c <= int(cls) and cell <= self.cell(rows):          # (behind a shorter prefix a window takes no longer either)
                    for p in old:
                        p[1] = min(p[1], round(float(ms), 3))
                    for kept in (self._pts, self._ends):
                        kept.pop((c, k), None)
        v = self.seen.setdefault((int(cls), kind, self.cell(rows)), [])
        v.append([round(float(rows), 1), round(float(ms), 3), int(n)])
        del v[:-KEEP]
        for kept in (self._n, self._pts, self._ends):
            kept.pop((int(cls), kind), None)

    def sure(self, cls: int, kind: str) -> bool:
        """Enough passes went this way to say what it takes."""
        key = (int(cls), kind)
        if key not in self._n:
            self._n[key] = sum(len(v) for k, v in self.seen.items() if k[:2] == key)
        return self._n[key] >= SURE

    def near(self, kind: str, rows: float) -> int:
        """The kept passes that went this way within half an octave of ``rows``, behind any prefix."""
        at = self.cell(rows)
        return sum(len(v) for (_c, k, x), v in self.seen.items() if k == kind and abs(x - at) <= CELLS // 2)

    def walk(self, cls: int, wins: Sequence[Tuple[int, Optional[str], Optional[float]]], look: str = "") -> int:
        """The windows of one pass in their order, ``(rows, kind, ms until the next one began)``; None = no window to learn from. ``look``: the way that lost, if the pass was to look at it. -> how many counted."""
        got: Dict[Tuple[str, int], List[Tuple[int, float]]] = {}
        for (_r, before, _ms), (rows, kind, ms) in zip(wins, wins[1:]):
            if kind in KINDS and kind == before and ms is not None and ms > 0.0 and int(rows) >= LEAST_ROWS:
                got.setdefault((kind, self.cell(rows)), []).append((int(rows), float(ms)))
        for (kind, _cell), v in got.items():
            self.note(cls, kind, sum(r for r, _ in v) / len(v), _middle([(m, 1.0) for _, m in v]), len(v), look=bool(look) and (kind == ROUTED) == (look == ROUTED))
        return sum(len(v) for v in got.values())

    def points(self, cls: int, kind: str) -> List[Tuple[float, float]]:
        """The curve: a point a width, never falling (pool adjacent violators), never more a row than at a narrower width."""
        key = (int(cls), kind)
        if key not in self._pts:
            pool: List[List[Any]] = []
            for (_c, _k, _cell), v in sorted((k, v) for k, v in self.seen.items() if k[:2] == key and v):
                n = float(sum(s[2] for s in v))
                if kind in DENSE and n < DENSE_SURE:
                    continue                             # (one disturbed layer would set the limit, and a limit too low shows no packed layer any more)
                pool.append([_middle([(s[1], s[2]) for s in v]), n, [sum(s[0] * s[2] for s in v) / n]])
                while len(pool) > 1 and pool[-2][0] > pool[-1][0]:
                    (y1, n1, x1), (y0, n0, x0) = pool.pop(), pool.pop()
                    pool.append([(y0 * n0 + y1 * n1) / (n0 + n1), n0 + n1, x0 + x1])
            pts, most = [], math.inf                     # (most: ms a row)
            for x, y in ((x, y) for y, _n, xs in pool for x in xs):
                y = min(y, most * x) if kind in KINDS else y      # (a packed kernel takes more a row from some width on)
                pts.append((x, y))
                most = min(most, y / x)
            self._pts[key] = pts
        return self._pts[key]

    def ms(self, cls: int, kind: str, rows: float) -> Optional[float]:
        """What a window of ``rows`` rows takes that way; None = no window of it was measured."""
        p, x = self.points(cls, kind), float(rows)
        if not p:
            return None
        (x0, y0), (x1, y1) = p[0], p[-1]
        if x <= x0:
            return y0
        if x > x1:
            most = y1 * x / x1
            return min(most, y1 + self._end(cls, kind, p) * (x - x1)) if x <= REACH * x1 else most
        return _between(p, x)

    def _end(self, cls: int, kind: str, p: Sequence[Tuple[float, float]]) -> float:
        key = (int(cls), kind)
        if key not in self._ends:
            self._ends[key] = _slope(p, p[-1])
        return self._ends[key]

    def cheaper(self, rows: int, cls: int, wave: bool) -> Optional[Tuple[str, float]]:
        """``("stream_all" | "routed", streamed / routed)`` for a window of ``rows`` rows (``wave``: streamed, it would run in two ranges); None = not known, or the same. Of the prefix classes the
        pass's own first: a longer prefix makes both ways dearer by the same."""
        kind = WAVE if wave else STREAMED
        c = self._known(cls, kind)
        if c is None:
            return None
        r, s = self.ms(c, ROUTED, rows), self.ms(c, kind, rows)
        if s < (1.0 - MARGIN) * r:
            return STREAMED, s / r
        at = max(float(rows), self.points(c, kind)[0][0])            # (from where on a streamed window was measured)
        return (ROUTED, s / r) if self.ms(c, ROUTED, at) < (1.0 - MARGIN) * self.ms(c, kind, at) else None

    def _known(self, cls: int, kind: str) -> Optional[int]:
        """The prefix class nearest to ``cls`` in which routing and ``kind`` both have a say."""
        return next((c for c in sorted({k[0] for k in self.seen}, key=lambda c: (abs(c - int(cls)), c)) if self.sure(c, ROUTED) and self.sure(c, kind)), None)

    def both(self) -> bool:
        kinds = {k[1] for k in self.seen if self.sure(k[0], k[1])}
        return ROUTED in kinds and bool(kinds & {STREAMED, WAVE})

    def look_every(self, rows: int, cls: int, wave: bool, says: Tuple[str, float]) -> Tuple[Optional[int], bool, int]:
        """How the way that lost (``says``: :meth:`cheaper`) is looked at again at ``rows`` rows: (one pass in so many goes it, None = never; the first one at once; how many kept passes went it near this width)."""
        won, ratio = says
        streamed = WAVE if wave else STREAMED
        kind, other = (ROUTED, streamed) if won == STREAMED else (streamed, ROUTED)
        there, loss = self.near(kind, rows), (1.0 / ratio if won == STREAMED else ratio) - 1.0
        if kind != ROUTED and self.cell(rows) < min(x for (_c, k, x) in self.seen if k == kind):
            return None, False, there
        c = self._known(cls, streamed)
        p = self.points(c, kind)
        at_once = not there and rows > p[-1][0] and p[-1][1] + self._end(c, kind, p) * (rows - p[-1][0]) < self.ms(c, other, rows)
        return int(AGAIN * max(1.0, loss / AGAIN_LOSS)) // (1 if there >= SURE else 4), at_once, there

    def say(self, kinds: Sequence[str] = KINDS) -> str:
        return " | ".join(f"{kind}{'' if not c else f' (prefix class {c})'} " + " ".join(f"{x:.0f}:{y:.{0 if kind in KINDS else 1}f}" for x, y in self.points(c, kind))
                          for c, kind in sorted({k[:2] for k in self.seen if k[1] in kinds})) or "-"

    # -- the dense layers
    def note_dense(self, cls: int, gaps: Sequence[Tuple[int, float]], least: int) -> int:
        """``(rows, ms)`` of the dense layers of one pass; from ``least`` rows on their weights were unpacked (0 = never)."""
        got: Dict[Tuple[str, int], List[Tuple[int, float]]] = {}
        for rows, ms in gaps:
            if int(rows) >= UNPACK_LEAST and ms > 0.0:
                got.setdefault((UNPACKED if least and int(rows) >= least else PACKED, self.cell(rows)), []).append((int(rows), float(ms)))
        for (kind, _cell), v in got.items():
            ms = sorted(m for _, m in v)
            ms = ms[: len(ms) - len(ms) // 4] if len(ms) >= 4 else [_middle([(m, 1.0) for m in ms])]     # (layers of more than one kind: their mean, less the quarter in which something else was waited for)
            self.note(cls, kind, sum(r for r, _ in v) / len(v), sum(ms) / len(ms), len(v))
        return len(got)

    def unpack_rows(self) -> Optional[int]:
        """The width from which on the dense layers take less time through their unpacked weights; None = not both ways are known."""
        for c in sorted({k[0] for k in self.seen}):
            p, u = self.points(c, PACKED), self.points(c, UNPACKED)
            if not p or not u:
                continue
            near = [q for q in u if q[0] <= 4.0 * u[0][0]]       # (its line by the middle slope of all pairs, Theil-Sen: one disturbed width does not turn it)
            per = max(0.0, statistics.median([(b[1] - a[1]) / (b[0] - a[0]) for i, a in enumerate(near) for b in near[i + 1:] if b[0] > a[0]] or [0.0]))
            at0, up = max(0.0, statistics.median([y - per * x for x, y in near])), _slope(p, p[-1])

            def packed(x: float) -> float:
                return p[0][1] * min(1.0, x / p[0][0]) if x < p[0][0] else p[-1][1] + up * (x - p[-1][0]) if x > p[-1][0] else _between(p, x)

            def unpacked(x: float) -> float:
                return at0 + per * x if x < u[0][0] or x > u[-1][0] else _between(u, x)

            best = None
            for x in range(UNPACK_MOST, UNPACK_LEAST - 1, -8):
                if unpacked(x) >= packed(x):
                    break
                best = x
            return best if best is not None else UNPACK_MOST
        return None

    # -- the file's form
    def rows(self) -> List[List[Any]]:
        return [[c, kind, *s] for (c, kind, _cell), v in sorted(self.seen.items()) for s in v]

    def read(self, rows: Any) -> int:
        """-> how many of them are windows (a line of another form is none)."""
        n = 0
        for row in rows if isinstance(rows, list) else ():
            try:
                c, kind, x, ms, k = row
                if (LEAST_ROWS if kind in KINDS else UNPACK_LEAST) <= float(x) < 1e7 and kind in KINDS + DENSE and 0.0 < float(ms) < 1e5 and int(k) > 0 and 0 <= int(c) < 64:
                    self.note(int(c), kind, float(x), float(ms), int(k))
                    n += 1
            except _ODD:
                continue
        return n


def settle_unpack(windows: Any, emit: Any = None) -> Optional[int]:
    """Between two passes: the limit of the dense layers as the windows have it now. -> the measured one."""
    from flliper.srt.layers.quantization import exl3

    want, now = windows.unpack_rows(), exl3.MEASURED_ROWS[0]
    if want is None or (now is not None and abs(want - now) <= UNPACK_STEP * now):
        return now
    exl3.MEASURED_ROWS[0] = want
    fixed = str(os.environ.get(exl3.ENV_UNPACK_ROWS, "") or "").strip()
    (emit or logger.info)(f"EXL3-UNPACK-ROWS {now or exl3.UNPACK_ROWS} -> {want}: from so many rows on a prompt's dense layers are multiplied through the unpacked weight{f' ({exl3.ENV_UNPACK_ROWS}={fixed} stands over it)' if fixed else ''}; "
                          f"ms a block by its rows: {windows.say(DENSE)}")
    return want


def passes(rows: Any) -> Dict[Tuple[int, int, str], List[Tuple[int, float]]]:
    """The kept passes of a policy that chooses by their price: (width bucket, prefix class, way) -> [(rows, ms)]."""
    out: Dict[Tuple[int, int, str], List[Tuple[int, float]]] = {}
    for row in rows if isinstance(rows, list) else ():
        try:
            b, c, way, x, ms = row
            if way in (ROUTED, STREAMED) and 0 < float(x) < 1e7 and 0.0 < float(ms) < 1e7 and 0 <= int(b) < 64 and 0 <= int(c) < 64:
                out.setdefault((int(b), int(c), way), []).append((int(x), float(ms)))
        except _ODD:
            continue
    return out


def shares(d: Any) -> Dict[int, float]:
    """The kept shares of a layer's cold experts that windows of 2^b rows routed."""
    try:
        return {int(b): min(0.999999, max(0.0, float(f))) for b, f in d.items()} if isinstance(d, dict) else {}
    except _ODD:
        return {}


def _written(e: Mapping[str, Any]) -> float:
    """When an entry was written; 0 = it does not say."""
    try:
        t = float(e.get("t", 0) or 0)
        return t if math.isfinite(t) else 0.0
    except _ODD:
        return 0.0


class Shelf:
    """This build's entry of the file."""

    _disk = threading.Lock()                     # one writer of the file at a time; whoever hands something in never waits for it

    def __init__(self, key: str, links: Sequence[float] = (), ring: str = "", path: Optional[str] = None):
        self.key, self.links, self.ring, self.path = str(key), [round(float(v), 2) for v in links], str(ring), path or store_path()
        self._lock = threading.Lock()
        self._next: Optional[Mapping[str, Any]] = None
        self._timer: Optional[threading.Timer] = None
        self._failed: Any = None                 # why the last write failed, None = it did not

    def _mine(self, e: Any) -> bool:
        if not isinstance(e, dict) or str(e.get("ring", "")) != self.ring:
            return False
        try:
            theirs = [float(v) for v in e.get("links") or ()]
        except _ODD:                             # (another form: nobody's)
            return False
        return len(theirs) == len(self.links) and all(abs(a - b) <= LINK_NEAR * max(a, b) for a, b in zip(theirs, self.links))

    def _load(self, say: bool = False) -> Dict[str, Any]:
        """The file; {} = there is none, or it is not one of ours (``say``: with a line). OSError: it is there and cannot be read."""
        try:
            with open(self.path, "rb") as fh:
                got = json.loads(fh.read())
            if isinstance(got, dict):
                return got
            odd = f"it holds a {type(got).__name__}"
        except FileNotFoundError:
            return {}
        except (ValueError, RecursionError) as exc:
            odd = f"{type(exc).__name__}: {exc}"
        if say:
            logger.warning("%s: %s is no file of this server and is written anew, this start begins without what earlier ones learned: %s", MARK, self.path, odd)
        return {}

    def read(self) -> Optional[Dict[str, Any]]:
        try:
            return next((e for e in self._load(say=True).get(self.key) or () if self._mine(e)), None)
        except Exception as exc:  # noqa: BLE001 -- nothing learned
            logger.warning("%s: %s is not read, this start begins without what earlier ones learned: %s: %s", MARK, self.path, type(exc).__name__, exc)
            return None

    def put(self, what: Mapping[str, Any]) -> None:
        """Into the file, :data:`SAVE_S` from now: what is put meanwhile goes with it, nobody waits for a disk."""
        with self._lock:
            self._next = what
            if self._timer is None:
                self._timer = threading.Timer(SAVE_S, self.write)
                self._timer.daemon = True
                self._timer.start()

    def write(self) -> bool:
        with self._lock:
            what, self._next, self._timer = self._next, None, None
        if what is None:
            return False
        with self._disk:
            tmp = None
            try:
                data = self._load()              # (a file that is there and cannot be read is left alone: others' entries are in it)
                old = data.get(self.key)
                old = [e for e in old if isinstance(e, dict) and not self._mine(e)] if isinstance(old, list) else []
                data[self.key] = [{"links": self.links, "ring": self.ring, "t": int(time.time()), **what}] + sorted(old, key=_written, reverse=True)[: BUILDS - 1]
                d = os.path.dirname(self.path) or "."
                os.makedirs(d, exist_ok=True)
                fd, tmp = tempfile.mkstemp(prefix=".formhp-stream-price-", dir=d)
                with os.fdopen(fd, "w") as fh:
                    json.dump(data, fh)
                os.chmod(tmp, 0o644)
                os.replace(tmp, self.path)
                tmp = self._failed = None
                return True
            except Exception as exc:  # noqa: BLE001 -- the next start learns again
                why = (type(exc).__name__, getattr(exc, "errno", None))
                if why != self._failed:          # (it is tried again with every prompt, and said once)
                    logger.warning("%s: %s cannot be written, the server goes on and the next start begins without what this one learns: %s: %s", MARK, self.path, type(exc).__name__, exc)
                self._failed = why
                return False
            finally:
                if tmp is not None:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp)


def store_path() -> str:
    from flliper.srt.formhp_tier_cost import store_path_info

    return store_path_info(name="formhp-stream-price.json", file_env="")[0]


def shelf_of(boot: Any) -> Optional[Shelf]:
    """The shelf of this start: its tier-cost key, the partner cards' links, their share. None = no checkpoint to name."""
    from flliper.srt import formhp_partner_lend as pl
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt import formhp_topology as topo

    inputs = boot.inputs
    key = getattr(getattr(getattr(boot, "layer_plan", None), "costs", None), "key", "") or tc.plan_key(inputs.model_dir, inputs.budgets_mib)
    n = len(tuple(inputs.budgets_mib)) - 1
    links = [float(c.link_gbs) for c in topo.peer_cards_from_env(n)] if n > 0 and str(os.environ.get(topo.PEER_CARDS_ENV, "") or "").strip() else []
    return Shelf(key, links, str(os.environ.get(pl.ENV_RING, "") or "").replace(" ", "")) if key else None


def attach(policy: Any, boot: Any, *, windows: bool, waves: Any = None) -> str:
    """At the start, behind the policy's making: what an earlier start of this build has learned. ``windows`` = this model learns from its windows, ``waves(rows)`` = a streamed piece of so many rows runs in ranges.
    Never raises; -> the line it said."""
    try:
        if policy is None or not on():
            return ""
        shelf = shelf_of(boot)
        said = policy.learn(Windows() if windows else None, waves, shelf)
        line = (f"{MARK} on: {said}; {'learns from the windows of every prompt, no request is tried out on' if windows else 'the price of whole passes, tried out once'} "
                f"({'no checkpoint key: nothing is kept' if shelf is None else f'{shelf.path}, key {shelf.key}, links {shelf.links}, ring {shelf.ring or None}'}; {ENV}=0 = as before)")
        logger.info(line)
        return line
    except Exception as exc:  # noqa: BLE001 -- the policy chooses as before
        logger.warning("%s off: %s: %s (the way of a window is chosen as before)", MARK, type(exc).__name__, exc)
        return ""
