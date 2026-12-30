# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 FORMHP-COPY-GATE: what is small gets in between the experts that come over the same link.

WHY. A card's copy engine takes copies in the order they were queued, whatever their stream (Basalt, src/core/expert_tier_lookup.cpp:594, MIT, found on a 5090). A wide pass of a prompt queues the experts
it streams a wave of up to 32 at a time; on the 422B that is 265 MB, 20 to 27 ms. Whatever needs the engine meanwhile stands behind it, however small. Read out of two runs of the
422B:

* a 3080's answer to one sub-chunk (6.3 MB, 0.3 ms on a free link, FORMHP-PFPULL) took the 5090 4 ms in a long prompt and 7 in an agent's (up to 13), and every card answers 72 sub-chunks a pass; the figure
  is the one a queue gives: the share of the time a wave is on its way x half a wave (155 passes in two parts: 3.4 to 8.7 ms measured, 3.7 to 6.9 so reckoned);
* the requests to both 3080s and to the V100 behind the x4 link reached them at the same instant, up to 17 ms after the other V100 had its own of the same rows (12.8 against 21.3 ms, medians);
* a V100's rows come over ITS link, behind the 13 to 16 experts it brings ahead for the next layer: 1 180 and 1 570 ms of a pass of 2 767 the two threads stood in that one copy.

A model of the pass with one queue a card (nothing else) gives 2 500 / 3 340 / 3 080 ms for the three kinds of passes measured at 2 330 to 2 600 / 3 418 / 3 109, and 21 / 28 / 24 % less with the gate; with
all five cards' copies behind one host connection of 24 to 30 GB/s it says 20 / 14 / 21 %. Every 0.1 ms a piece loses costs up to 1 % of the pass, 1 ms would make it slower than before. The bound below it:
47 to 55 GB a pass, 1.8 to 2.1 s at 26 GB/s.

WHAT. The experts go out in pieces of about ``FLLIPER_FORMHP_COPY_GATE_MS`` (0.7) ms of the card's own measured link (on the 5090 one expert of the 422B), and in front of every piece stands something the
piece has to wait for and the engine has not: a copy that was queued meanwhile goes first, after one piece at most. Two ways to do that:

* ``event``: the pieces go over two streams in turn, each waits for the other's event. Only the link's own engine works for it, so nothing the card computes meanwhile holds the experts up;
* ``word``: the piece's own first four bytes are set to zero on the copy stream and the piece overwrites them -- Basalt's way, one expert a piece as well (their decode beside promotions on a 5090:
  36.0-36.5 -> 34.8 ms, changelog 0.3.3). Another engine does the four bytes, and beside a prompt's long kernels it may have to wait for them (their prompts read over a high-priority stream instead).

``FLLIPER_FORMHP_COPY_GATE`` = ``1`` (default): a partner card goes by ``event``; the 5090 asks (:meth:`Gate._probed`): the first wave of at least 96 MiB is timed in one go, in turn and with the word, a copy of
another stream queued behind it each time -- once a process, 60 to 80 ms. The line FORMHP-COPY-GATE PROBE names the six figures, so the first wide pass of a run says whether the engine's queue is what this
module takes it for. ``event`` / ``word`` = that way on every card, without a probe, ``0`` = a wave in one go, as before; any other text = the probe again.

WHY A PARTNER IS NOT ASKED (28.12.). One wave on a link four other cards use at the same moment is no measurement, and its answer held for the whole run: on the second 3080 of the 422B (nacht74) seven experts, 55
MiB, were through after 2.8 ms in one go, 3.6 in turn and 7.0 with the word -- "in one go, as before". From then on its first answer of every layer lay finished for 41 to 50 ms, until the next layer's experts
were in; on the other 3080, where the probe had said ``event``, 0.6 to 0.7. A partner loses nothing by turns, its experts come a layer ahead.

A LANE'S COPIES (ds41-1227). A V100 whose process did not register the experts brings them through a ring of 16 MiB (formhp_peer_cold._by_lane), and what was small stood behind up to all of it, the header, the
flag and the fence of an answer one after the other each time: 20 to 23 ms for the first answer of a layer, 0.3 where nothing was loading (DeepSeek-V4.1, start 42). The lane takes turns as in ``event``
(FORMHP_SWAP_F_GATE), without a probe, its pieces by the card's own measured link (:meth:`Gate.lane_piece`). ``FLLIPER_FORMHP_COPY_GATE_ANSWERS=0`` = as before, there and on the 3080s.

WHERE. The 5090's ring of a stream-all pass (``GpuStreamColdWave._copy_wave``; the experts a layer turns out to need beside it, a side call, are awaited themselves and go in one go) and the staging of a
partner card (``PeerColdExecutor.stage_copy``): one whose requests come over its own link (``rows_from_host``, seen at the first request), and since 27.12. the 3080s, whose rows land in their memory by
themselves, for the sake of their answers (``PeerColdExecutor._in_pieces``, FLLIPER_FORMHP_COPY_GATE_ANSWERS). Where the driver refuses the
calls on a partner whose requests come over its own link, it brings the next layer's experts ahead behind the window's last rows instead of behind its first (``PeerColdExecutor.rows_first``).

The bytes, their places and the order every reader waits in are the ones of the ungated copy. A call the driver refuses is named once, the wave goes out again the old way and the gate stays shut.

If no way does it on the 5090: smaller waves queue less at a time (FLLIPER_FORMHP_COLD_STREAM_WAVE=8 and _INFLIGHT=8 at the start; the same model: 10 to 14 % less, five launches a layer instead of two).
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from flliper.srt.environ import envs

logger = logging.getLogger(__name__)

MARK = "FORMHP-COPY-GATE"
ENV = "FLLIPER_FORMHP_COPY_GATE"
#: a piece is never cut smaller than this
LEAST_BYTES = 2 << 20
#: bytes a ms until this card's link has been measured (8 GB/s), and the bounds of a measured one
SEED_RATE, LEAST_RATE, MOST_RATE = 8.0e6, 2.0e5, 1.0e8
#: in the order they are taken: the first one that does it on this card
WAYS = ("event", "word")
#: the probe takes a wave of at least this much (a smaller one tells nothing of a queue and goes the first way), looks at most this long at one of its three rounds and gives up after so many without an answer
PROBE_BYTES, PROBE_S, PROBE_TRIES = 96 << 20, 0.5, 3

Seg = Tuple[int, int, int]


def setting() -> str:
    """"" = off, ``word`` / ``event`` = that way, any other text = the probe's choice, one probe a text: read at every wave, the switch file turns it in the running server."""
    v = str(envs.FLLIPER_FORMHP_COPY_GATE.get() or "1").strip().lower()
    return "" if v in ("0", "false", "off", "no") else v


def piece_ms() -> float:
    """``FLLIPER_FORMHP_COPY_GATE_MS``: a piece's time on the link."""
    return min(50.0, max(0.05, float(envs.FLLIPER_FORMHP_COPY_GATE_MS.get())))


def cut(segs: Sequence[Seg], piece: int) -> List[Tuple[int, int, int, bool]]:
    """``(dst, src, bytes)`` runs in their order -> ``(dst, src, bytes, gate)``: ``gate`` = a new piece begins here. A piece holds whole runs up to ``piece`` bytes (a quarter more rather than a crumb left
    over); a longer run is cut into even parts, each a piece."""
    piece = max(1, int(piece))
    most = piece + piece // 4
    out: List[Tuple[int, int, int, bool]] = []
    have = 0
    for d, s, n in segs:
        if n > most:
            step = (-(-n // -(-n // piece)) + 4095) // 4096 * 4096
            for at in range(0, n, step):
                out.append((d + at, s + at, min(step, n - at), True))
            have = piece
            continue
        if have + n > most:
            have = 0
        out.append((d, s, n, have == 0))
        have += n
    return out


def choose(seen: Dict[str, Tuple[float, float]]) -> str:
    """``{way: (ms until the other stream's copy was through, ms the experts took)}`` with "" = in one go -> the first way that costs at most half as much as in one go, "" = none does. A way's cost: that
    copy's wait and what the experts take longer than in one go."""
    cost = {w: t[0] + max(0.0, t[1] - seen[""][1]) for w, t in seen.items()}
    return next((w for w in WAYS if 2.0 * cost[w] <= cost[""]), "")


class Pace:
    """What this card's link carries while a pass runs, from the passes themselves: bytes a ms."""

    def __init__(self) -> None:
        self.rate, self.rounds = SEED_RATE, 0

    def note(self, nbytes: float, ms: float) -> None:
        if nbytes < (16 << 20) or ms <= 1.0:
            return
        v = min(MOST_RATE, max(LEAST_RATE, float(nbytes) / float(ms)))
        self.rate = v if self.rounds == 0 else 0.7 * self.rate + 0.3 * v
        self.rounds += 1

    def piece(self) -> int:
        return int(max(LEAST_BYTES, self.rate * piece_ms()))


class Refused(RuntimeError):
    """The driver did not take one of the raw calls."""


class Driver:
    """The raw calls, from libcuda (one driver a process: torch's own context, stream and memory handles). They let go of the GIL: a source that is not pinned is copied while the call lasts."""

    def __init__(self) -> None:
        cu = ctypes.CDLL("libcuda.so.1")
        vp, u64, sz = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
        self._ctx, self._htod, self._word = cu.cuCtxGetCurrent, cu.cuMemcpyHtoDAsync_v2, cu.cuMemsetD8Async
        self._ctx.argtypes, self._htod.argtypes, self._word.argtypes = [ctypes.POINTER(vp)], [u64, vp, sz, vp], [u64, ctypes.c_ubyte, sz, vp]
        self._attr = cu.cuPointerGetAttribute
        self._attr.argtypes = [vp, ctypes.c_int, u64]
        self._make, self._rec, self._wait = cu.cuEventCreate, cu.cuEventRecord, cu.cuStreamWaitEvent
        self._make.argtypes, self._rec.argtypes, self._wait.argtypes = [ctypes.POINTER(vp), ctypes.c_uint], [vp, vp], [vp, vp, ctypes.c_uint]
        self._ev = 0

    @staticmethod
    def _ok(rc: int, what: str) -> None:
        if rc != 0:
            raise Refused(f"{what}: CUDA error {rc}")

    def here(self) -> bool:
        """This thread has the card's context (one that never touched the card has none: its wave goes the old way)."""
        ctx = ctypes.c_void_p(0)
        return self._ctx(ctypes.byref(ctx)) == 0 and bool(ctx.value)

    def locked(self, src: int) -> bool:
        """Page-locked memory this process knows. The driver takes any other through a buffer of its own WHILE THE CALL LASTS: nothing of it stands in the engine's queue."""
        kind = ctypes.c_uint(0)
        return self._attr(ctypes.byref(kind), 2, src) == 0          # CU_POINTER_ATTRIBUTE_MEMORY_TYPE: an address the driver does not know is an error

    def htod(self, dst: int, src: int, n: int, stream: int) -> None:
        self._ok(self._htod(dst, src, n, stream), f"cuMemcpyHtoDAsync({n})")

    def word(self, dst: int, n: int, stream: int) -> None:
        self._ok(self._word(dst, 0, n, stream), "cuMemsetD8Async")

    def after(self, stream: int, other: int) -> None:
        """``stream`` goes on once all that is queued on ``other`` now is done (a wait takes the event as it stands at its call: one event serves them all)."""
        if not self._ev:
            h = ctypes.c_void_p(0)
            self._ok(self._make(ctypes.byref(h), 2), "cuEventCreate")      # CU_EVENT_DISABLE_TIMING
            self._ev = int(h.value or 0)
        self._ok(self._rec(self._ev, other), "cuEventRecord")
        self._ok(self._wait(stream, self._ev, 0), "cuStreamWaitEvent")


def _step(buf: torch.Tensor, row_bytes: int) -> Optional[int]:
    """Bytes from one slot of a staging stack to the next where every slot is one run of ``row_bytes``; None else (formhp_peer_cold._slot_step, the same rule)."""
    if buf.dtype != torch.uint8 or buf.dim() < 2 or int(buf[0].numel()) != int(row_bytes) or not buf[0].is_contiguous():
        return None
    step = int(buf.stride(0))
    return step if step >= int(row_bytes) else None


def segments(w13b: torch.Tensor, w2b: torch.Tensor, gu: Sequence[torch.Tensor], dn: Sequence[torch.Tensor]) -> Optional[List[Seg]]:
    """The wave as plain runs, expert by expert (up rows, down rows), slot ``j`` of the buffers for the ``j``-th expert. None = a form the raw copies do not take (another dtype, a row in pieces, a source
    that already lies on a card): the caller's own copy runs."""
    n = len(gu)
    if n == 0 or n != len(dn) or n > int(w13b.shape[0]) or n > int(w2b.shape[0]):
        return None
    out: List[Seg] = []
    for buf, rows in ((w13b, gu), (w2b, dn)):
        nb = int(rows[0].numel())
        step = _step(buf, nb)
        if step is None or nb <= 0:
            return None
        base = int(buf.data_ptr())
        for j, t in enumerate(rows):
            if t.dtype != torch.uint8 or t.device.type != "cpu" or int(t.numel()) != nb or not t.is_contiguous():
                return None
            out.append((base + j * step, int(t.data_ptr()), nb))
    return [x for j in range(n) for x in (out[j], out[n + j])]


def _mib(segs: Sequence[Seg]) -> float:
    return sum(s[2] for s in segs) / float(1 << 20)


class Gate:
    """One card's expert copies in pieces. ``drv`` / ``other`` / ``timed`` (tests): stand-ins for the driver, the second stream and one round of the probe."""

    def __init__(self, device: Any, *, drv: Any = None, other: Any = None, timed: Optional[Callable[..., Any]] = None) -> None:
        self.device = torch.device(device)
        self.pace = Pace()
        self.off = ""                                        # why the raw calls are not used any more
        self.asks = True                                     # may the probe choose the way? (False on a partner card, PeerColdExecutor: the first one, always)
        self.picks: Dict[str, str] = {}                      # setting -> what the probe chose ("" = in one go)
        self._drv, self._test, self._others, self._timed = drv, drv is not None, ([other] if other is not None else []), timed or self._time
        self._misses = 0
        self._no: Dict[str, Tuple[int, int]] = {}            # setting -> how many probes found no way, the round of the last one
        self._said = ""
        self.waves = self.pieces = 0

    @property
    def stuck(self) -> bool:
        """Switched on, but on this card nothing gets in between: the probe found no way, or the driver refused the calls. (Whoever queues experts beside something small then queues them behind it.)"""
        want = setting()
        return bool(want) and (bool(self.off) or (want not in WAYS and self.picks.get(want) == ""))

    def lane_piece(self) -> int:
        """ds41-1227: the bytes after which an answer may go in between the experts a lane of the swap engine brings (``submit_async``, ``piece``), 0 = behind all it has queued. Read at every window."""
        return self.pace.piece() if setting() and bool(envs.FLLIPER_FORMHP_COPY_GATE_ANSWERS.get()) else 0

    # -- the copies ----------------------------------------------------------------------------------------------
    def wave(self, w13b: torch.Tensor, w2b: torch.Tensor, gu: Sequence[torch.Tensor], dn: Sequence[torch.Tensor], stream: Any) -> bool:
        """Queue the wave on ``stream`` in pieces. False = nothing of it stands for good (switched off, a form the raw calls do not take, a call refused): the caller's own copy runs, over all of it."""
        want = setting()
        if not want or self.off or stream is None or not (self._test or w13b.device.type == "cuda"):
            return False
        segs = segments(w13b, w2b, gu, dn)
        if segs is None:
            return False
        try:
            d = self._drv
            if d is None:
                d = self._drv = Driver()
            if not d.here():
                return False
            how = want if want in WAYS else self._probed(want, d, segs, stream) if self.asks else WAYS[0]
            if not how:
                return False
            n = self._issue(d, how, segs, stream)
        except Exception as exc:  # noqa: BLE001 -- named once; the caller's copy writes every byte again
            for o in self._others:                           # what did go out on another stream lands before the copies that follow
                stream.wait_stream(o)
            self.off = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("%s SHUT on %s: %s -- the experts come a wave at a time, as before, for the rest of this process", MARK, self.device, self.off)
            return False
        self.waves += 1
        self.pieces += n
        if how != self._said:
            self._said = how
            logger.info("%s on %s how=%s: the experts of a wide pass come in pieces of %.1f MiB (%.2f ms at %.1f GB/s; this wave %.0f MiB in %d), a copy of another stream goes in between; "
                        "%s=0 = a wave in one go (switch file)", MARK, self.device, how, self.pace.piece() / float(1 << 20), piece_ms(), self.pace.rate / 1.0e6, _mib(segs), n, ENV)
        return True

    def _issue(self, d: Any, how: str, segs: Sequence[Seg], stream: Any) -> int:
        """The runs on ``stream`` (``event``: and on the second one), -> pieces. Whoever waits for ``stream`` afterwards waits for all of them."""
        a = int(stream.cuda_stream)
        if not how:
            for dst, src, n in segs:
                d.htod(dst, src, n, a)
            return 1
        runs = cut(segs, self.pace.piece())
        b = int(self._other(0).cuda_stream) if how == "event" else a
        cur = a
        for dst, src, n, gate in runs:
            if gate and how == "event":
                to = b if cur == a else a
                d.after(to, cur)
                cur = to
            elif gate:
                d.word(dst, min(4, n), a)
            d.htod(dst, src, n, cur)
        if cur != a:
            d.after(a, cur)
        return sum(1 for r in runs if r[3])

    def _other(self, i: int) -> Any:
        """A stream of the driver's own (torch's pool hands a stream out twice): 0 = the second one of ``event``, 1 = the probe's."""
        while len(self._others) <= i:
            from flliper.srt.formhp_devorder import own_stream

            self._others.append(own_stream(self.device))
        return self._others[i]

    # -- the probe -----------------------------------------------------------------------------------------------
    def _probed(self, want: str, d: Any, segs: Sequence[Seg], stream: Any) -> str:
        """What this card does with a copy that another stream queues behind a wave, seen on the first large wave: all but its last expert go out in one go, in turn and with the word, the last expert's up
        rows behind them on a stream of their own -- into the slots the wave writes anew right after. -> the way (:func:`choose`), "" = in one go."""
        got = self.picks.get(want)
        if got is not None:
            return got
        noes, when = self._no.get(want, (0, -1))
        if noes and when == self.pace.rounds:
            return ""                                        # (the pass that found no way ends as it began)
        # ds41-1227: only what the driver queues at once tells anything of the queue. Start 47: some of the wave's 30 experts were not registered, the thread stood in those calls until the others were through,
        # every way "let the copy in" after 23 to 37 ms -- and the 5090 went without a gate for the whole run (it had found one in the five starts before)
        known = getattr(d, "locked", None)
        if known is not None:
            segs = [s for up, down in zip(segs[0::2], segs[1::2]) if known(up[1]) and known(down[1]) for s in (up, down)]
        if sum(s[2] for s in segs) < PROBE_BYTES or len(segs) < 4:
            return WAYS[0]                                   # too little to tell a wait by
        experts, small = segs[:-2], segs[-2]
        seen: Dict[str, Tuple[float, float]] = {}
        for how in ("", *WAYS):
            t = self._timed(d, how, experts, small, stream)
            if t is None:
                self._misses += 1
                if self._misses < PROBE_TRIES:
                    return ""
                self.picks[want] = WAYS[0]
                logger.warning("%s PROBE on %s gave no answer within %.1f s, %d times (way %r): how=%s without it", MARK, self.device, PROBE_S, self._misses, how, WAYS[0])
                return self.picks[want]
            seen[how] = t
            if not how and self.pace.rounds == 0:            # (until a pass has measured the link beside everything else on it)
                self.pace.rate = min(MOST_RATE, max(LEAST_RATE, sum(s[2] for s in experts) / max(1e-3, t[1])))
        got = choose(seen)
        noes += not got
        last = bool(got) or noes >= PROBE_TRIES
        if last:
            self.picks[want] = got
        else:
            self._no[want] = (noes, self.pace.rounds)        # (one look at a busy link is no answer: the next pass asks again)
        logger.info("%s PROBE on %s: a copy of %.1f MiB that another stream queues behind %d experts (%.0f MiB) is through after %.1f ms | event (two streams in turn, pieces of %.1f MiB) %.1f | word %.1f; the "
                    "experts took %.1f | %.1f | %.1f ms -> %s", MARK, self.device, _mib([small]), len(experts) // 2, _mib(experts), seen[""][0], self.pace.piece() / float(1 << 20), seen["event"][0],
                    seen["word"][0], seen[""][1], seen["event"][1], seen["word"][1],
                    got or "in one go, as before (no way does it at half the cost)" + ("" if last else f"; asked again in the next pass, {noes} of {PROBE_TRIES}"))
        return got

    def _time(self, d: Any, how: str, experts: Sequence[Seg], small: Seg, stream: Any) -> Optional[Tuple[float, float]]:
        """One round of the probe -> (ms until ``small`` was through, ms ``experts`` took); None = not within :data:`PROBE_S`. This thread looks at two events meanwhile."""
        aside = self._other(1)
        end = time.perf_counter() + PROBE_S
        while not (stream.query() and aside.query()):        # what stands in front of the wave is not measured
            if time.perf_counter() > end:
                return None
        marks = (torch.cuda.Event(), torch.cuda.Event())
        t0 = time.perf_counter()
        self._issue(d, how, experts, stream)
        marks[1].record(stream)
        d.htod(*small, int(aside.cuda_stream))
        marks[0].record(aside)
        at: List[Optional[float]] = [None, None]
        while None in at:
            now = time.perf_counter()
            for i in (0, 1):
                if at[i] is None and marks[i].query():
                    at[i] = (now - t0) * 1e3
            if now > t0 + PROBE_S:
                stream.wait_stream(aside)                    # the wave that follows writes the same slot
                return None
        return at[0], at[1]

    # -- the round -----------------------------------------------------------------------------------------------
    def note_round(self, nbytes: float, ms: float) -> None:
        """A pass is over: ``ms`` its copies took for ``nbytes`` -> the next one's pieces."""
        self.pace.note(nbytes, ms)

    def take(self) -> str:
        """The round's figures as one word of a log line ("" = no wave went this way); counts from zero again."""
        w, p = self.waves, self.pieces
        self.waves = self.pieces = 0
        if self.off:
            return "gate=shut"
        return f"gate={self._said},waves:{w},pieces:{p},piece_mib:{self.pace.piece() / float(1 << 20):.1f},link_gbps:{self.pace.rate / 1.0e6:.1f}" if w else ""


# ------------------------------------------------------------------------------------------------------------------------ the exchange's experts
#: ds41-1229 FORMHP-LOAD-TURNS (default on, also in the switch file, read at every expert): 0 = a partner card has all experts of a step of the exchange in its engine's queue at once
TURNS_ENV = "FLLIPER_FORMHP_LOAD_TURNS"
TURNS_MARK = "FORMHP-LOAD-TURNS"


def turns_on() -> bool:
    return str(os.environ.get(TURNS_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class Turns:
    """``event`` (above) for the experts a partner card copies for the exchange while the server decodes, an expert a turn: the card's engine has one of them in its queue at a time, and what is small goes in between.

    WHY. A round of a partner card begins with two copies of some bytes and one back, and ends with one. The lane had given the engine all experts of a step by then, up to 64: 40 of DeepSeek-V4.1's are 13 ms of a 3080's
    link and 27 of a V100's. Six of its starts, 4 493 rounds looked at: the 5090 waited for more than a millisecond for a partner in the first layer of 508, up to 30 ms, and in none of the other 39 layers once. Where V100s
    alone were late the begin of their round had been launched long before and stood in the card's queue for as long as the 5090 waited, in 74 cases of 82.

    HOW. Every second expert goes over a stream of its own, behind all that the lane's stream has been given so far, and that one waits for him at once: whoever uses it next, this loader or somebody else, stands behind all
    that was ordered before, as if there were no other. One expert goes over one stream whole, and the lane's event for him is recorded on it behind his last byte (``ld.stream`` is that stream inside :meth:`of`): he is
    there when it says so, whatever the other stream does. The order of the copies is the one it was, none begins later than behind the one before it. One stream of the driver's own more a card (torch's pool of 32 hands a
    stream out twice), made at the first turn: one more that can stand at an event, where 32 of them would hold up everything on the card; a partner card has some ten.

    Whatever is refused: named once, and this card's experts go over the lane's stream from then on, as before."""

    def __init__(self, other: Any = None, event: Any = None):
        self._second, self._event = other, event
        self.last: Any = None                    # behind the last expert's copies, on the stream they went over
        self.away = False                        # .. which was the second one
        self.inside, self.off = False, ""
        self.stats = {"experts": 0, "turns": 0}

    @contextlib.contextmanager
    def of(self, ld: Any, stays: bool = False) -> Iterator[None]:
        """One expert's copies: ``ld.stream`` is the stream they go over, the lane's again behind them; he ``stays`` = it is the lane's own, whoever is under way. (Inside of another one: a part of that.) Called under the
        lane's lock."""
        home = ld.stream
        if home is None or self.inside or self.off or not turns_on():
            yield
            return
        over = None if stays else self._over(home)
        self.inside, ld.stream = True, home if over is None else over
        try:
            yield
        finally:
            self.inside, ld.stream = False, home
            self._behind(home, over)

    def _over(self, home: Any) -> Any:
        """The second stream, behind the lane's as it stands now; None = the lane's own: nobody is under way, or the last one went over the other and this one waits for him already."""
        self.stats["experts"] += 1
        try:
            if self.away or self.last is None or bool(self.last.query()):
                return None
            if self._second is None:
                from flliper.srt.formhp_devorder import own_stream

                self._second = own_stream(home.device)
                logger.info("%s on %s: the exchange's experts go into this card's copy engine one behind the other, over two streams in turn; what is small goes in between (%s=0 = all of a step at once, switch file)",
                            TURNS_MARK, home.device, TURNS_ENV)
            self._second.wait_event(self._mark(home))
        except Exception as exc:  # noqa: BLE001 -- nothing of this expert has gone out: he goes over the lane's stream, which is behind all the others
            self._stop(exc)
            return None
        self.stats["turns"] += 1
        return self._second

    def _mark(self, stream: Any) -> Any:
        ev = torch.cuda.Event() if self._event is None else self._event()
        ev.record(stream)
        return ev

    def _behind(self, home: Any, over: Any) -> None:
        if self.off and over is None:
            return
        try:
            ev = self._mark(home if over is None else over)
            if over is not None:
                home.wait_event(ev)
            self.last, self.away = ev, over is not None
        except Exception as exc:  # noqa: BLE001
            self._stop(exc)
            if over is not None:                 # (the lane's stream does not stand behind him: this thread waits, and where that fails, too, his row is nobody's)
                from flliper.srt.layers.moe.formhp_bufswap_lanes import wait_through

                wait_through(over, "an expert on the second stream")

    def _stop(self, exc: BaseException) -> None:
        self.off = f"{type(exc).__name__}: {str(exc)[:200]}"
        logger.warning("%s OFF: %s -- this card's copy engine has all experts of a step in its queue from here on, as before", TURNS_MARK, self.off)
