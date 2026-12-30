# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RAM-SHARE: in a decode round two partner cards take some of the experts that lie in host RAM off the processor.

WHY. A round of a model whose experts do not all fit on the cards waits for the processor: in most layers it is the last one done, by far, while the partner cards have answered long before. A partner can read an
expert out of host RAM over its own link and compute it (the zero-copy assist, formhp_zc). There, the partners own FIXED experts, the hottest, chosen anew every few rounds; a round asks for others. Here every
layer of every round is dealt by itself.

HOW. The first card knows a layer's lookups before anybody computes: right before the request goes out one small kernel (:func:`deal`) counts the distinct experts the layer needs from RAM, looks up in a table
how many of them a partner takes, and takes those out of the processor's request. The order to the partner travels IN the request: the weight of a lookup it shall take has its sign set, and the partner's number
in the last two bits (a router's weight is never negative; the bits are 4e-7 of it). The partner's recorded round picks them up (:func:`take`), copies the rows into its stage buffer, computes them with the format's
own kernel and adds them to the sum it sends back anyway.

One place decides and the decision arrives with the numbers it is about: no lookup can be computed twice or by nobody because two cards were of two minds. A partner without an expert of its own in the layer gets
none: it is not asked at all then, and the exchange stays as it is. One partner a layer, in turn (they share the way to the RAM). It needs the ROW, too, and may have no expert of its own in that one: where this is
to be dealt the seats that can be ordered from get every row (formhp_seat_rows.may_be_ordered), whatever FORMHP-SEATROWS leaves out for others.

HOW MANY. From times this server measures while it runs (:class:`Costs`): what the processor takes for m experts, what a partner takes for k, when the cards are done without them. The table gives the k that ends
the layer first. Nothing is dealt before the processor's time is known. Whether it is worth it at all is asked besides: :class:`Ways`.

CHECKED, round by round: the first card writes what it dealt, the partner what it computed (partner, experts, lookups, a sum over which expert in which place), each one word a layer into host memory. The scheduler
compares them when it comes by, two rounds later at the earliest; the words of 64 rounds stand. A difference is an ERROR with round and layer.

THE FIRST CARD TAKES SOME, TOO (:class:`OwnShare`; ``FLLIPER_FORMHP_RAM_SHARE_OWN``, the most a layer, default 2, 0 = not built). It waits for the processor anyway, and its way to an expert in RAM is shorter than a
partner's: no request, no answer, its own experts done after some 0.1 ms. What the partner leaves is divided once more, by the same kind of table. DeepSeek-V4.1, 27.12.: 64 experts out of RAM a round in some 28 layers,
the processor 111 + 395 us an expert, a partner 1 250 us for the first: two experts of a layer take the processor 0.9 ms, one there and one here some 0.5.

``FLLIPER_FORMHP_RAM_SHARE`` (default 1; also in the switch file, read at every tick: 0 = the processor keeps them all). A START with 0 is built the same and deals nothing for as long as it runs, whatever the switch file
says later: its partner cards get only the rows of their own experts. The two kernels and the partners' empty windows stay in its recorded round, and the processor's time is measured (formhp_heat_order goes by it).
``FLLIPER_FORMHP_RAM_SHARE_LOOK`` (default 1; also in the switch file, read at every tick): 0 = the table decides alone, whatever comes of it, as before. ``FLLIPER_FORMHP_RAM_SHARE_MAX`` (default 4): the most experts a layer a partner may take; its stage buffer holds that many; 0 = not built, the
round is recorded as without it. The old assist (``FLLIPER_FORMHP_ZC=1``) goes first where it is on. Only for a format whose row in host RAM is all there is to an expert (``zc_row_whole``): rows get other experts
while the server runs, and nobody tells a partner about factors beside them.

Third-party: Basalt (MIT) divides a window's missing experts between processor and card by the same kind of comparison (``verify.cpp`` staged share, formhp_zc FORMHP-ZC-STAGE); new here is that the partner cards take
them and that the order travels in the request."""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # a world without a card's compiler: the twins below
    triton = None

logger = logging.getLogger(__name__)

MARK, ENV, ENV_MAX, ENV_LOOK = "FORMHP-RAM-SHARE", "FLLIPER_FORMHP_RAM_SHARE", "FLLIPER_FORMHP_RAM_SHARE_MAX", "FLLIPER_FORMHP_RAM_SHARE_LOOK"
#: partner cards that can take a share: the two whose arena kernel reads host rows as they are (seat 0, seat 1)
SEATS = 2
#: rounds a word of the check stays before it is written over; distinct experts a layer the table is made for (more: its last entry)
RING, MOST = 64, 63
#: words a seat of the board: ready, experts its stage holds, ns of one more expert (measured at the start), ns of its own part of a layer (0 = not known yet)
CTL = 8
C_READY, C_MAX, C_EACH_NS, C_OWN_NS = 0, 1, 2, 3
READY = 0x52414D31
SIGN = -(1 << 31)
KEEP = 0x7FFFFFFC


# ---- the words of the check ---------------------------------------------------------------------------------------------------------------------------
#: a word: round (16 bits) | distinct experts in RAM (8; the partner writes 0) | partner + 1 (4) | experts dealt (4) | lookups (8) | sum over (place, expert) (24)
def word(round_no: int, n: int, seat: int, k: int, lanes: int, mix: int) -> int:
    v = ((int(round_no) & 0xFFFF) << 48) | ((int(n) & 0xFF) << 40) | (((int(seat) + 1) & 0xF) << 36) | ((int(k) & 0xF) << 32) | ((int(lanes) & 0xFF) << 24) | (int(mix) & 0xFFFFFF)
    return v - (1 << 64) if v >= 1 << 63 else v


def unpack(words: np.ndarray) -> Dict[str, np.ndarray]:
    w = np.asarray(words).astype(np.int64).view(np.uint64)
    f = lambda at, bits: ((w >> np.uint64(at)) & np.uint64((1 << bits) - 1)).astype(np.int64)  # noqa: E731
    return {"round": f(48, 16), "n": f(40, 8), "seat": f(36, 4) - 1, "k": f(32, 4), "lanes": f(24, 8), "mix": f(0, 24)}


def mix_of(lanes: Sequence[int], rows: Sequence[int]) -> int:
    return sum((int(i) + 1) * ((int(r) + 1) * 30011 + 7) for i, r in zip(lanes, rows)) & 0xFFFFFF


# ---- the two kernels ------------------------------------------------------------------------------------------------------------------------------------
if triton is not None:
    # (one compiled form for every layer and number of rows: the layer's number and the tables that begin at any byte are not specialised on)
    @triton.jit(do_not_specialize=["N", "NT", "LAYER", "LAYERS"], do_not_specialize_on_alignment=["TIERS", "OK", "TAKE", "SEAT"])
    def _deal_kernel(SLOT, WB, IDS, N, NT, TIERS, OK, TAKE, SEAT, FLAG, DOOR, WOUT, ROUND, GIVEN, LAYER, LAYERS, NP: tl.constexpr, NTP: tl.constexpr, MOST: tl.constexpr, Z: tl.constexpr, RING: tl.constexpr):
        """ONE program, a layer: of the distinct rows ``SLOT`` names, the TAKE[n] with the most lookups (then the lower row) go to partner SEAT, as far as it can read them (OK) and has an expert of its own here."""
        r = tl.arange(0, NTP)
        rin = r < NT
        tl.store(FLAG + r, tl.zeros((NTP,), dtype=tl.int32), mask=rin)
        tl.debug_barrier()
        i = tl.arange(0, NP)
        iin = i < N
        s = tl.load(SLOT + i, mask=iin, other=-1)
        b = tl.load(WB + i, mask=iin, other=0)
        e = tl.load(IDS + i, mask=iin, other=-1)
        there = (s >= 0) & (s < NT)
        seat = tl.load(SEAT)
        own = tl.load(TIERS + e, mask=e >= 0, other=0).to(tl.int32) == seat + 1       # (tier code of seat 0 / 1 = 1 / 2; a layer without a partner has seat -1: nobody's code)
        mine = tl.sum(tl.where((e >= 0) & own, 1, 0), axis=0)
        tl.atomic_add(FLAG + s, 1, mask=there)
        tl.debug_barrier()
        c = tl.load(FLAG + r, mask=rin, other=0)
        n = tl.sum(tl.where(c > 0, 1, 0), axis=0)
        ok = tl.load(OK + r, mask=rin, other=0).to(tl.int32)
        key = tl.where((c > 0) & (ok != 0), c * 4096 + (4095 - r), 0)
        k = tl.minimum(tl.load(TAKE + tl.minimum(n, MOST)), Z)
        k = tl.where((seat >= 0) & (mine > 0), k, 0)
        got = tl.zeros((NTP,), dtype=tl.int32)
        for q in tl.static_range(0, Z):
            m = tl.max(key, axis=0)
            hit = (r == 4095 - (m & 4095)) & (m > 0) & (q < k)
            got = tl.where(hit, 1, got)
            key = tl.where(hit, 0, key)
        tl.store(FLAG + r, got, mask=rin)
        tl.debug_barrier()
        g = there & (tl.load(FLAG + s, mask=there, other=0) > 0)
        tl.store(DOOR + i, tl.where(g, -1, s), mask=iin)
        tl.store(WOUT + i, tl.where(g, (b & 0x7FFFFFFC) + seat - 0x7FFFFFFF - 1, b), mask=iin)
        h = tl.where(g, (i + 1).to(tl.int64) * ((s + 1).to(tl.int64) * 30011 + 7), 0)
        mix = tl.sum(h, axis=0) & 0xFFFFFF
        lanes = tl.sum(tl.where(g, 1, 0), axis=0)
        kk = tl.sum(got, axis=0)
        rnd = tl.load(ROUND).to(tl.int64)
        who = tl.where(kk > 0, seat + 1, 0)
        w = ((rnd & 0xFFFF) << 48) | ((n.to(tl.int64) & 0xFF) << 40) | ((who.to(tl.int64) & 0xF) << 36) | ((kk.to(tl.int64) & 0xF) << 32) | ((lanes.to(tl.int64) & 0xFF) << 24) | mix
        tl.store(GIVEN + (rnd % RING) * LAYERS + LAYER, w)

    @triton.jit(do_not_specialize=["N", "NT", "ME", "LAYER", "LAYERS"])
    def _take_kernel(SLOT, WB, N, NT, ME, FLAG, MINE, WOUT, ROUND, TAKEN, LAYER, LAYERS, NP: tl.constexpr, NTP: tl.constexpr, Z: tl.constexpr, RING: tl.constexpr):
        """ONE program, a layer, on a partner: the lookups the request orders from it (sign and number in the weight): their rows (-1 elsewhere), the weights as they were, the word of the check. What its stage has
        no place for is not counted: the check names it."""
        r = tl.arange(0, NTP)
        rin = r < NT
        tl.store(FLAG + r, tl.zeros((NTP,), dtype=tl.int32), mask=rin)
        tl.debug_barrier()
        i = tl.arange(0, NP)
        iin = i < N
        s = tl.load(SLOT + i, mask=iin, other=-1)
        b = tl.load(WB + i, mask=iin, other=0)
        me = (s >= 0) & (s < NT) & (b < 0) & ((b & 3) == ME)
        tl.store(FLAG + s, tl.full((NP,), 1, tl.int32), mask=me)
        tl.debug_barrier()
        f = tl.load(FLAG + r, mask=rin, other=0)
        c = tl.cumsum(f, axis=0)
        cnt = tl.sum(f, axis=0)
        tl.store(FLAG + r, c, mask=rin & (f > 0))
        tl.debug_barrier()
        at = tl.load(FLAG + s, mask=me, other=0)
        live = me & (at <= Z)
        tl.store(MINE + i, tl.where(me, s, -1), mask=iin)
        tl.store(WOUT + i, b & 0x7FFFFFFC, mask=iin)
        h = tl.where(live, (i + 1).to(tl.int64) * ((s + 1).to(tl.int64) * 30011 + 7), 0)
        mix = tl.sum(h, axis=0) & 0xFFFFFF
        lanes = tl.sum(tl.where(live, 1, 0), axis=0)
        rnd = tl.load(ROUND).to(tl.int64)
        who = tl.where(cnt > 0, ME + 1, 0)
        w = ((rnd & 0xFFFF) << 48) | ((who.to(tl.int64) & 0xF) << 36) | ((cnt.to(tl.int64) & 0xF) << 32) | ((lanes.to(tl.int64) & 0xFF) << 24) | mix
        tl.store(TAKEN + (rnd % RING) * LAYERS + LAYER, w)


if triton is not None:
    @triton.jit(do_not_specialize=["N", "NT", "LAYER", "LAYERS"], do_not_specialize_on_alignment=["OK", "TAKE"])
    def _own_kernel(SLOT, N, NT, OK, TAKE, FLAG, DOOR, MINE, ROUND, WORDS, LAYER, LAYERS, NP: tl.constexpr, NTP: tl.constexpr, MOST: tl.constexpr, Z: tl.constexpr, RING: tl.constexpr):
        """ONE program, a layer: of the distinct rows ``SLOT`` names, the TAKE[n] with the most lookups (then the lower row) this card can read (OK) are its own: MINE; the others stay in DOOR."""
        r = tl.arange(0, NTP)
        rin = r < NT
        tl.store(FLAG + r, tl.zeros((NTP,), dtype=tl.int32), mask=rin)
        tl.debug_barrier()
        i = tl.arange(0, NP)
        iin = i < N
        s = tl.load(SLOT + i, mask=iin, other=-1)
        there = (s >= 0) & (s < NT)
        tl.atomic_add(FLAG + s, 1, mask=there)
        tl.debug_barrier()
        c = tl.load(FLAG + r, mask=rin, other=0)
        n = tl.sum(tl.where(c > 0, 1, 0), axis=0)
        ok = tl.load(OK + r, mask=rin, other=0).to(tl.int32)
        key = tl.where((c > 0) & (ok != 0), c * 4096 + (4095 - r), 0)
        k = tl.minimum(tl.load(TAKE + tl.minimum(n, MOST)), Z)
        got = tl.zeros((NTP,), dtype=tl.int32)
        for q in tl.static_range(0, Z):
            m = tl.max(key, axis=0)
            hit = (r == 4095 - (m & 4095)) & (m > 0) & (q < k)
            got = tl.where(hit, 1, got)
            key = tl.where(hit, 0, key)
        tl.store(FLAG + r, got, mask=rin)
        tl.debug_barrier()
        g = there & (tl.load(FLAG + s, mask=there, other=0) > 0)
        tl.store(DOOR + i, tl.where(g, -1, s), mask=iin)
        tl.store(MINE + i, tl.where(g, s, -1), mask=iin)
        rnd = tl.load(ROUND).to(tl.int64)
        w = ((rnd & 0xFFFF) << 48) | ((n.to(tl.int64) & 0xFF) << 40) | ((tl.sum(got, axis=0).to(tl.int64) & 0xF) << 32)
        tl.store(WORDS + (rnd % RING) * LAYERS + LAYER, w)


def own_reference(slots: Any, ok: Any, take: Any, z: int, round_no: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """:func:`_own_kernel` in plain steps: (the processor's rows, this card's, the word)."""
    s, ok = np.asarray(slots).astype(np.int64), np.asarray(ok)
    rows, cnt = np.unique(s[s >= 0], return_counts=True)
    k = min(int(np.asarray(take)[min(len(rows), MOST)]), int(z))
    order = [r for _c, r in sorted((-int(c), int(r)) for r, c in zip(rows, cnt) if ok[r])][:k]
    g = np.isin(s, order) & (s >= 0)
    return np.where(g, -1, s).astype(np.int32), np.where(g, s, -1).astype(np.int32), word(round_no, len(rows), -1, len(order), 0, 0)


def _pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _bits(w: torch.Tensor) -> torch.Tensor:
    return w.to(torch.float32).contiguous().view(torch.int32)


def deal_reference(slots: Any, weights: Any, ids: Any, tiers: Any, ok: Any, take: Any, seat: int, z: int, round_no: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """:func:`_deal_kernel` in plain steps: (the processor's rows, the weights as sent, the word)."""
    s, w, e = np.asarray(slots).astype(np.int64), np.asarray(weights, dtype=np.float32).copy(), np.asarray(ids).astype(np.int64)
    ok, tiers = np.asarray(ok), np.asarray(tiers)
    flat = s.reshape(-1)
    rows, cnt = np.unique(flat[flat >= 0], return_counts=True)
    n = len(rows)
    own = seat >= 0 and bool((tiers[e[e >= 0]] == seat + 1).any())
    k = min(int(np.asarray(take)[min(n, MOST)]), int(z)) if own else 0
    order = sorted((r for r in rows.tolist() if ok[r]), key=lambda r: (-int(cnt[rows.tolist().index(r)]), r))[:k]
    g = np.isin(s, order) & (s >= 0)
    b = w.view(np.int32)
    b[g] = (b[g] & KEEP) + seat + SIGN
    at = np.flatnonzero(g.reshape(-1))
    return np.where(g, -1, s).astype(np.int32), w, word(round_no, n, seat if order else -1, len(order), len(at), mix_of(at, flat[at]))


def take_reference(slots: Any, weights: Any, me: int, z: int, round_no: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """:func:`_take_kernel` in plain steps: (this partner's rows, the weights as they were, the word)."""
    s = np.asarray(slots).astype(np.int64)
    b = np.asarray(weights, dtype=np.float32).view(np.int32)
    m = (s >= 0) & (b < 0) & ((b & 3) == me)
    rows = np.unique(s[m])
    live = m & np.isin(s, rows[: int(z)])
    at = np.flatnonzero(live.reshape(-1))
    return np.where(m, s, -1).astype(np.int32), (b & KEEP).view(np.float32).copy(), word(round_no, 0, me if len(rows) else -1, len(rows), len(at), mix_of(at, s.reshape(-1)[at]))


# ---- how many -----------------------------------------------------------------------------------------------------------------------------------------------
class Fit:
    """``y = a + b x`` over what was measured lately (every sample weighs a little less than the next)."""

    def __init__(self, fade: float = 0.995):
        self.s, self.fade = np.zeros(5), float(fade)                       # n, x, xx, y, xy

    def add(self, x: float, y: float) -> None:
        self.s = self.s * self.fade + np.array([1.0, x, x * x, y, x * y])

    def line(self) -> Optional[Tuple[float, float]]:
        n, x, xx, y, xy = self.s
        d = n * xx - x * x
        if n < 8 or d < 0.05 * n * n:                                       # too few, or all at one x
            return None
        b = (n * xy - x * y) / d
        return ((y - b * x) / n, b) if b > 0 else None


class Mean:
    def __init__(self, fade: float = 0.98):
        self.n, self.y, self.fade = 0.0, 0.0, float(fade)

    def add(self, y: float) -> None:
        self.n, self.y = self.n * self.fade + 1.0, self.y * self.fade + float(y)

    def value(self, least: float = 4.0) -> Optional[float]:
        return self.y / self.n if self.n >= least else None


class Costs:
    """Microseconds from a layer's request to an answer, as the first card's own stamps give them: ``cpu`` for the processor with m experts, ``partner[seat][k]`` for a partner with its own and k from RAM, ``floor``: the
    cards are done without any of that."""

    def __init__(self, seats: int = SEATS, most: int = 4):
        self.cpu, self.floor = Fit(), Mean()
        self.partner = [{k: Mean() for k in range(1, most + 1)} for _ in range(seats)]
        self.own: List[Optional[float]] = [None] * seats                    # a partner's own part, from itself
        self.each: List[Optional[float]] = [None] * seats                   # one more expert from RAM, measured at its start
        self.first: Optional[Tuple[float, float]] = None                    # the first card's own share: us from the request to its first expert's sum, and for each one more
        self.own_most = 0
        #: the same out of the rounds themselves, by the number it took. Start 29: 1 ms said the start's own measurement, with nobody else on the way to host RAM; while experts change places over the
        #: same PCIe uplink it took 4 to 5 ms an expert, and the first card stood 36 to 52 ms a round over 11 of them
        self.first_seen: Dict[int, Mean] = {}

    def own_us(self, k: int) -> float:
        if k <= 0:
            return 0.0
        if self.first is None or k > self.own_most:
            return np.inf
        start = lambda j: self.first[0] + self.first[1] * (j - 1)  # noqa: E731
        got = {j: v for j, m in self.first_seen.items() for v in (m.value(),) if v is not None}
        if k in got:
            return got[k]
        if not got:
            return start(k)
        j = min(got, key=lambda x: abs(x - k))
        return start(k) * got[j] / max(start(j), 1.0)

    def note_first(self, took: Sequence[int], us: Sequence[float]) -> None:
        """A sampled round: how many experts out of RAM the first card took, layer by layer, and how long its own part of the layer was. A round without any lets what was seen grow old: some 50 of them, and
        the start's figure is tried again (a price that keeps it away for good would never be seen to fall)."""
        any_ = False
        for k, t in zip(took, us):
            if 0 < int(k) <= self.own_most and t > 0.0:
                self.first_seen.setdefault(int(k), Mean(0.95)).add(float(t))
                any_ = True
        if not any_:
            for m in self.first_seen.values():
                m.n, m.y = m.n * 0.97, m.y * 0.97

    def nobody_asked(self) -> None:
        """A sampled round in which no partner took any: what was seen of them grows old as :meth:`note_first` has it, is forgotten when it counts no more, and asked for again."""
        for means in self.partner:
            for k, m in means.items():
                m.n, m.y = m.n * 0.97, m.y * 0.97
                if m.value() is None:
                    means[k] = Mean()

    def rest(self, m: int) -> Tuple[float, int]:
        """(us until the ``m`` experts a partner leaves are done, how many of them the first card takes): the processor and the first card side by side, of equal ends the one with the fewest."""
        a, b = self.cpu.line()
        return min((max(self.own_us(k), a + b * (m - k) if m > k else 0.0), k) for k in range(0, min(m, self.own_most) + 1)) if m > 0 else (0.0, 0)

    def partner_us(self, seat: int, k: int) -> Optional[float]:
        got = {j: m.value() for j, m in self.partner[seat].items()}
        got = {j: v for j, v in got.items() if v is not None}
        if k in got:
            return got[k]
        each = self.each[seat]
        if len(got) > 1:
            a, b = min(got), max(got)
            each = max((got[b] - got[a]) / (b - a), 0.0) or each
        if each is None:
            return None
        if got:
            j = min(got, key=lambda x: abs(x - k))
            return max(got[j] + (k - j) * each, 0.0)
        return None if self.own[seat] is None else self.own[seat] + k * each

    def layers_us(self, seat: int, most: int) -> Optional[np.ndarray]:
        """``[n, k]``: how long a layer takes that needs n experts from RAM when the partner takes k of them: it ends when the last one has answered. inf = not possible, or not known; None = nothing is known yet."""
        floor, line = self.floor.value(), self.cpu.line()
        if floor is None or line is None:
            return None
        n = np.arange(MOST + 1)[:, None]
        k = np.arange(most + 1)[None, :]
        partner = np.array([0.0] + [np.inf if p is None else p for p in (self.partner_us(seat, j) for j in range(1, most + 1))])[None, :]
        rest = np.array([self.rest(m)[0] for m in range(MOST + 1)])
        t = np.maximum(np.maximum(floor, partner), rest[np.maximum(n - k, 0)])
        return np.where(k <= n, t, np.inf)

    def table(self, seat: int, most: int) -> Optional[Tuple[List[int], np.ndarray]]:
        """(``k`` for n = 0 .. MOST experts in RAM, ``[n, k]`` the microseconds a layer ends earlier that way); None = not enough is known."""
        t = self.layers_us(seat, most)
        if t is None or not np.isfinite(t[1:, 1:]).any():
            return None
        return np.argmin(t, axis=1).tolist(), np.where(np.isfinite(t), t[:, :1] - t, 0.0)       # (of equal ends the one with the fewest)


class Ways:
    """How long a layer with n experts in host RAM took until it had all its answers, a time for each of them, held apart: the processor computed them all, or cards took some. Only from rounds that went both ways, half of
    their layers each (what else reads the RAM meanwhile, experts that change places, a prompt, weighs on both alike), and only for an n at which the table gives any away. Nothing is reckoned here: what is in use is what
    ended the layers earlier.

    IS IT WORTH IT AT ALL. Everybody reads the same host RAM. The table goes by the processor's time as the rounds show it, and that is longer while cards read beside it: the more was given away the more seemed worth
    giving. DeepSeek-V4.1 with EXL3 experts, eight conversations: 23 of 100 experts went to the cards, the processor took 570 to 650 us for one of the others where it takes 345 with nobody beside it, and the round was no
    shorter. So both ways are held against each other in the same rounds: now and then one the clock samples keeps every second layer to the processor and gives away in the others what the table says, and what counts is
    when such a layer ended. By the number of its experts in RAM, some are given away only where that ended it earlier, and nothing before both have been seen."""

    #: the last so many rounds that went both ways count, none before them; until there are as many every sampled round goes both ways, then one out of EVERY: what is not in use is looked at as long as the server runs
    LAST, EVERY = 24, 4
    #: layers with as many experts in RAM are held against each other: from .. on
    FROM = (1, 3, 5, 7, 10)
    #: what is in use is left when the other way is ahead by more than chance (so many standard errors, from LEAST layers of each); to give some away it has to be ahead by so much of the time, too: two that cost the same
    #: do not take turns. An n too rare to be known goes as the next smaller one that is; where none is known nothing is given away
    LEAST, SURE, BETTER = 10, 3.0, 0.03

    def __init__(self) -> None:
        from collections import deque      # (here and not above: a kernel's first line is part of Triton's key, one line more in front of the two would have every stock of kernels build them anew)

        self.last: deque = deque(maxlen=self.LAST)
        self.rounds, self.gives = 0, [False] * len(self.FROM)
        self.use = [False] * (MOST + 1)                                      # by n: some are given away
        self.seen: List[Tuple[Tuple[int, float, float], ...]] = [((0, 0.0, 0.0), (0, 0.0, 0.0))] * len(self.FROM)      # (the processor alone, cards beside it): layers, their mean, the square of its standard error

    def of(self, n: int) -> int:
        return sum(1 for a in self.FROM[1:] if n >= a)

    def due(self, i: int) -> bool:
        """Does the ``i``-th sampled round go both ways?"""
        return len(self.last) < self.LAST or i % self.EVERY == 0

    def add(self, alone: Sequence[Tuple[int, float]], shared: Sequence[Tuple[int, float]]) -> None:
        """One round that went both ways: (experts in RAM, us) of its layers."""
        self.last.append([(self.of(n), way, us / n) for way, of in enumerate((alone, shared)) for n, us in of])
        self.rounds += 1
        x = np.array([y for r in self.last for y in r])
        for b in range(len(self.FROM)):
            of = [x[(x[:, 0] == b) & (x[:, 1] == way), 2] for way in (0, 1)]
            self.seen[b] = tuple((len(y), float(y.mean()), float(y.var(ddof=1)) / len(y)) if len(y) > 1 else (len(y), 0.0, 0.0) for y in of)
            (n, ta, ea), (m, tc, ec) = self.seen[b]
            if min(n, m) < self.LEAST:
                self.gives[b] = b > 0 and self.gives[b - 1]
                continue
            sure = self.SURE * (ea + ec) ** 0.5
            self.gives[b] = tc - ta <= sure if self.gives[b] else ta - tc > max(sure, self.BETTER * ta)
        self.use = [n > 0 and self.gives[self.of(n)] for n in range(MOST + 1)]

    def told(self) -> str:
        num = lambda x: f"{x[1]:.0f}" if x[0] >= self.LEAST else "-"  # noqa: E731
        name = [f"{a}-{b - 1}" for a, b in zip(self.FROM, self.FROM[1:])] + [f"{self.FROM[-1]}+"]
        at = [x for x, g in zip(name, self.gives) if g]
        return (f"{self.rounds} rounds went both ways: us an expert in RAM until the layer had ended, the processor alone/cards beside it, by their number: " + " ".join(f"{x}:{num(a)}/{num(c)}" for x, (a, c) in zip(name, self.seen))
                + (f" -> given away at n={','.join(at)}" if at else " -> nothing is given away"))


# ---- the board: what both sides see ------------------------------------------------------------------------------------------------------------------------
def board_bytes(layers: int) -> int:
    return SEATS * (RING * int(layers) * 8 + CTL * 8)


def why_not() -> str:
    """Why this server does not build the share, "" = it does: room for an expert, the old assist off, and a format that computes a row in host RAM as it lies there and keeps nothing beside it."""
    from flliper.srt import formhp_expert_format as _ef
    from flliper.srt.layers.moe import formhp_zc as Z

    if most() < 1:
        return f"{ENV_MAX}=0"
    if Z._env_on("FLLIPER_FORMHP_ZC", True):
        return "the old assist is on (FLLIPER_FORMHP_ZC)"
    try:
        if Z.zc_wfmt() >= 0:
            return "the expert format has its own kernel for rows in host RAM"
        return "" if getattr(_ef.current().ops, "zc_row_whole", False) else "the expert format keeps factors beside its rows in host RAM, which a partner would not learn when a row gets another expert"
    except Exception as exc:  # noqa: BLE001 -- the format has no kernel for it
        return f"the expert format has no kernel for rows in host RAM ({type(exc).__name__})"


def wanted() -> bool:
    return not why_not()


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def look_on() -> bool:
    return str(os.environ.get(ENV_LOOK, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def most() -> int:
    try:
        return max(0, min(int(str(os.environ.get(ENV_MAX, "") or "4").strip()), 8))
    except ValueError:
        return 4


def _host_words(shape: Tuple[int, ...], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """int64 words the card writes and the host reads: (as the host sees them, as the card does)."""
    if device.type != "cuda":
        t = torch.zeros(shape, dtype=torch.int64)
        return t, t
    from flliper.srt.formhp_capture_gate import gated_pin

    h = gated_pin(torch.zeros, shape, dtype=torch.int64, what="formhp_ram_share.words")
    if not h.is_pinned():                                                   # (the pool for pinned memory is used up: the card must not write there)
        raise RuntimeError("no pinned memory for the words of the check")
    return h, _card_view(int(h.data_ptr()), shape, device)


def _push(to: torch.Tensor, what: Any) -> None:
    """Host numbers into a table on the card, behind the work that is queued; the caller does not wait."""
    if to.device.type != "cuda":
        to.copy_(torch.as_tensor(what, dtype=to.dtype))
        return
    from flliper.srt.formhp_capture_gate import gated_pin

    x = torch.as_tensor(what, dtype=to.dtype)
    h = gated_pin(torch.empty, tuple(x.shape), dtype=to.dtype, what="formhp_ram_share.table")      # (torch.tensor(..., pin_memory=True) refuses a numpy array)
    h.copy_(x)
    to.copy_(h, non_blocking=True)


def _card_view(ptr: int, shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    from flliper.srt.layers.moe.formhp_zc import mapped_view

    n = int(np.prod(shape))
    return mapped_view(int(ptr), (n * 8,), (1,), device).view(torch.int64).view(shape)


# ---- the first card ------------------------------------------------------------------------------------------------------------------------------------------
class HostShare:
    """The first card's side: the kernel in its recorded round, the table, the check. Stands where the old assist does (``FormhpGraphWindow.zc``)."""

    deals = True                                                             # formhp_graph_window asks for it
    enabled = True

    def __init__(self, share: Any, *, device: Any, layers: int, top_k: int, max_rows: int, experts: int, tier_of: torch.Tensor, round_word: torch.Tensor, cursor: Callable[[], int], cpu_ok: bool = False,
                 every: Callable[[], int] = lambda: 0):
        self.share, self.device, self.L, self.K, self.max_rows = share, torch.device(device), int(layers), int(top_k), int(max_rows)
        self.cpu_ok = bool(cpu_ok)
        self.R = int(share.R)
        if self.R > 4096 or int(share.L) < self.L:
            raise ValueError(f"{self.R} rows of host RAM a layer (at most 4096), {share.L} of {self.L} layers on the board")
        self.tier_of, self.round_word, self.cursor = tier_of, round_word, cursor
        if tuple(tier_of.shape) != (self.L, int(experts)) or tier_of.dtype != torch.uint8:
            raise ValueError(f"the tier table is {tuple(tier_of.shape)} {tier_of.dtype}, not uint8 {(self.L, int(experts))}")
        d = self.device
        self.ok = torch.zeros((self.L, self.R), dtype=torch.int8, device=d)
        self.take = torch.zeros((SEATS, MOST + 1), dtype=torch.int32, device=d)
        self.seat = torch.full((self.L,), -1, dtype=torch.int32, device=d)
        self.flag = torch.zeros(self.R, dtype=torch.int32, device=d)
        self.given, self._given = _host_words((RING, self.L), d)
        self.z = most()
        self.costs = Costs(SEATS, self.z)
        self.split_captured = False
        #: this start began with it switched on; :meth:`live` else never
        self.from_start, self._told = on(), False
        self.ready: Tuple[bool, ...] = (False,) * SEATS
        self._seat: List[int] = [-1] * self.L
        self._sent: Optional[Tuple[Any, ...]] = None
        self._checked: Optional[int] = None
        self._late: Dict[int, int] = {}
        self._planned: Optional[Tuple[Any, ...]] = None
        self.tables: List[Optional[List[int]]] = [None] * SEATS
        self.worth: List[Optional[np.ndarray]] = [None] * SEATS             # what a layer is worth, [n, k]
        self.own: Optional[OwnShare] = None
        #: ``every()``: the clock samples one round out of so many (0 = none: then nobody can look what came of it, and the table decides alone)
        self.every, self.ways = every, Ways()
        #: (the partners' tables, the first card's), each for the even and the odd layers: of an ordinary round, and of the two that go both ways (the even layers are the processor's, or the odd ones)
        self._plans: List[Tuple[List[List[int]], List[List[int]]]] = [([[0] * (MOST + 1)] * 2, [[0] * (MOST + 1)] * 2)] * 3
        self._way, self._looked, self._way_told = 0, {}, False
        self.count = {"rounds": 0, "ram": 0, "cpu": 0, "own": 0, **{f"seat{s}": 0 for s in range(SEATS)}, "layers": 0, "words": 0, "wrong": 0, "missed": 0, "saved_us": 0.0}
        self._said = dict(self.count)
        self.samples = 0

    # -- in the recorded round
    def deal(self, layer: int, ids: torch.Tensor, w: torch.Tensor, cpu_slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """-> (the processor's rows, the weights for the partners' request) of one window."""
        l = int(layer)
        return self._deal(l, ids, w, cpu_slots, self.tier_of[l], self.ok[l], self._take_of(l), self.seat[l], self.round_word)

    def _deal(self, l: int, ids: torch.Tensor, w: torch.Tensor, cpu_slots: torch.Tensor, tiers: torch.Tensor, ok: torch.Tensor, take: torch.Tensor, seat: torch.Tensor, rnd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s, e, b = cpu_slots.to(torch.int32).contiguous(), ids.to(torch.int32).contiguous(), _bits(w)
        door, out = torch.empty_like(s), torch.empty_like(b)
        _deal_kernel[(1,)](s, b, e, int(s.numel()), self.R, tiers, ok, take, seat, self.flag, door, out, rnd, self._given, l, self.L, NP=_pow2(self.max_rows * self.K), NTP=_pow2(self.R), MOST=MOST, Z=self.z, RING=RING)
        return door, out.view(torch.float32)

    def selftest(self, windows: int = 32) -> str:
        """Before anything is recorded: the kernel against its twin over windows drawn at random. What it leaves to the processor, what it orders from whom, the weights and the word: all the same, or no share is built."""
        g, d, dealt = np.random.default_rng(1225), self.device, 0
        put = lambda x, t: torch.from_numpy(np.ascontiguousarray(x)).to(t).to(d)  # noqa: E731
        E, rnd = int(self.tier_of.shape[1]), torch.zeros_like(self.round_word)
        for i in range(int(windows)):
            shape, l, seat, r = (1 + i % self.max_rows, self.K), int(g.integers(self.L)), int(g.integers(-1, SEATS)), 1000 + i
            s = np.where(g.random(shape) < 0.6, g.choice(g.integers(0, self.R, 7), shape), -1)              # (few rows: several lookups of one)
            e, w, tiers = g.integers(-1, E, shape), g.random(shape, dtype=np.float32), g.integers(0, 4, E)
            ok, take = (g.random(self.R) < 0.8).astype(np.int8), np.minimum(g.integers(0, self.z + 1, MOST + 1), np.arange(MOST + 1))
            rnd.fill_(r)
            door, out = self._deal(l, put(e, torch.int32), put(w, torch.float32), put(s, torch.int32), put(tiers, torch.uint8), put(ok, torch.int8), put(take, torch.int32), put(np.array([seat]), torch.int32), rnd)
            if d.type == "cuda":
                torch.cuda.synchronize(d)
            want = deal_reference(s, w, e, tiers, ok, take, seat, self.z, r)
            got = (door.cpu().numpy(), out.cpu().numpy(), int(self.given[r % RING, l]))
            if not (np.array_equal(got[0], want[0]) and np.array_equal(got[1].view(np.int32), want[1].view(np.int32)) and got[2] == want[2]):
                raise RuntimeError(f"the deal of a test window ({shape[0]} rows, partner {seat}) is not its twin's")
            dealt += int(unpack(np.array([got[2]]))["k"][0])
        self.given.zero_()
        if not dealt:
            raise RuntimeError("the test windows dealt nothing")
        return f"passed ({windows} windows, {dealt} experts dealt)"

    def own_slots(self, layer: int, door: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """What :meth:`deal` left to the processor -> (what stays there, the rows this card computes itself); None = it takes none in this start."""
        return None if self.own is None else self.own.split(int(layer), door, self.ok[int(layer)], self.round_word)

    def compute(self, layer: int, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor) -> None:
        self.own.compute(int(layer), h, slots, w)

    def add(self, layer: int, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor, total: torch.Tensor) -> None:
        self.own.add(int(layer), total)

    def _take_of(self, layer: int) -> torch.Tensor:
        return self.take[layer % SEATS]

    def announce(self, round_no: int, *, live: bool = False) -> None:
        """In front of every recorded round: the tables of the way it goes. (The old assist tells the partners here which table a round has; now the round's requests say it.)"""
        way = 0 if live else self._way_of(int(round_no))
        if way:
            self._looked = {r: w for r, w in self._looked.items() if r > int(round_no) - RING}
            self._looked[int(round_no)] = way
        if way != self._way:
            self._way = way
            try:
                self._put()
            except Exception as exc:  # noqa: BLE001 -- (whatever stands in the tables is a number of experts a layer may give away: the round is right)
                if not self._way_told:
                    self._way_told = True
                    logger.warning("%s the tables of a round that goes both ways did not reach the card: %s: %s", MARK, type(exc).__name__, str(exc)[:200])

    def compares(self) -> bool:
        """Is what was given away held against the processor alone? (Not where that is switched off, and not where nobody samples a round.)"""
        return self.live() and look_on() and int(self.every()) > 0

    def _way_of(self, round_no: int) -> int:
        """0 = an ordinary round; 1 / 2 = one the clock samples in which the even / the odd layers are the processor's and the others give away what the table says."""
        every = int(self.every())
        if every <= 0 or round_no % every or not self.compares():
            return 0
        if not self.ways.due(round_no // every) or not any(map(any, self._plans[1][0] + self._plans[1][1] + self._plans[2][0] + self._plans[2][1])):
            return 0
        return 1 + self.ways.rounds % 2

    # -- between rounds
    def _look_for_partners(self) -> None:
        sh = self.share
        if not getattr(sh, "active", False) or all(self.ready):
            return
        now = tuple(int(sh.ram_ctl[s, C_READY]) == READY for s in range(SEATS))
        if now == self.ready:
            return
        offs = np.asarray(sh.offs)[: self.L, : self.R]
        good = (offs[..., 0] >= 0) & (offs[..., 1] >= 0) & sh.rows_here()[: self.L, : self.R]
        _push(self.ok, good.astype(np.int8))
        for s in range(SEATS):
            if now[s]:
                self.z = min(self.z, int(sh.ram_ctl[s, C_MAX]))
                self.costs.each[s] = int(sh.ram_ctl[s, C_EACH_NS]) / 1e3
        self.ready = now
        logger.info("%s partners ready: %s; %d of %d rows in host RAM can go to them, at most %d a layer", MARK, ", ".join(f"seat {s} ({self.costs.each[s]:.0f} us an expert from RAM)" for s in range(SEATS) if now[s]),
                    int(good.sum()), good.size, self.z)

    def live(self) -> bool:
        """Does it deal now? Never in a start that began with 0: the partners get only the rows of their own experts there, and an order may go to a card for any row."""
        if on() and not self.from_start and not self._told:
            self._told = True
            logger.warning("%s stays off: this start began with %s=0, and its partner cards get only the rows of their own experts; 1 acts from the next start on", MARK, ENV)
        return self.from_start and on()

    def _send(self) -> None:
        """What the table says, for an ordinary round and for one that goes both ways; the one that is due onto the card."""
        live = [s for s in range(SEATS) if self.ready[s] and self.tables[s] is not None] if self.live() else []
        self._seat = [live[l % len(live)] if live else -1 for l in range(self.L)]
        none = [0] * (MOST + 1)
        take = [self.tables[s] if s >= 0 else none for s in (self._seat[0], self._seat[1] if self.L > 1 else self._seat[0])]
        own = [self.costs.rest(m)[1] for m in range(MOST + 1)] if self.own is not None and self.live() and self.costs.cpu.line() is not None else none
        use = self.ways.use if self.compares() else [True] * (MOST + 1)
        only = lambda t: [k if u else 0 for k, u in zip(t, use)]  # noqa: E731
        self._plans = [([only(t) for t in take], [only(own)] * 2), ([none, take[1]], [none, own]), ([take[0], none], [own, none])]
        self._put()

    def _put(self) -> None:
        """The tables onto the card, behind the round that runs. Whatever the kernels read meanwhile is a number of experts they may deal."""
        seat, (take, own) = self._seat, self._plans[self._way]
        if self.own is not None:
            self.own.send(own)
        key = (tuple(seat), tuple(tuple(t) for t in take))
        if key == self._sent:
            return
        _push(self.seat, seat)
        _push(self.take, take)
        first = any(s >= 0 for s in seat) and (self._sent is None or not any(s >= 0 for s in self._sent[0]))
        self._sent = key
        if first:
            logger.info("%s deals from now on: %s", MARK, self.line(keep=True))

    def tick(self) -> None:
        """Every pass of the scheduler: compare what was dealt with what was computed; a new table when there is something new to know."""
        self._look_for_partners()
        if self.own is not None and self.own.off is None and getattr(self.share, "active", False):
            _start_own(self)
        self.check()
        now = (self.samples, self.live(), self.compares(), self.ready, None if self.own is None else self.own.off)
        if now != self._planned:
            self._planned = now
            for s in range(SEATS):
                ns = int(self.share.ram_ctl[s, C_OWN_NS]) if self.ready[s] else 0
                self.costs.own[s] = ns / 1e3 if ns > 0 else self.costs.own[s]
                t = self.costs.table(s, self.z) if self.ready[s] else None
                if t is not None:
                    self.tables[s], self.worth[s] = t
            self._send()
        if self.count["rounds"] - self._said["rounds"] >= 512:
            logger.info(self.line())

    def check(self) -> None:
        """Every round that is over, once: layer by layer the words of both sides. The newest one may be under way: it counts when both sides agree, anything else about it is looked at later."""
        newest = int(self.cursor()) - 1
        if self._checked is None:
            self._checked = newest
        if newest - self._checked > RING - 4:                                # (nobody came by for so long that words were written over)
            self.count["missed"] += newest - (RING - 4) - self._checked
            self._checked = newest - (RING - 4)
        given, taken = self.given.numpy(), self.share.ram_taken
        while self._checked < newest:
            r = self._checked + 1
            g = unpack(given[r % RING])
            if (g["round"] != (r & 0xFFFF)).any():                           # a prompt's pass, or a round the first card did not record: nothing was dealt
                if r == newest:
                    return
                self._checked = r
                continue
            at = np.flatnonzero(g["k"] > 0)
            t = taken[g["seat"][at], r % RING, at]
            off = np.flatnonzero(t != (given[r % RING][at] & ~(0xFF << 40)))      # the partner's word is the first card's without the number of experts in RAM
            bad = [(int(at[i]), int(g["seat"][at[i]]), int(t[i])) for i in off]
            if bad and r == newest:
                return
            if bad and self._late.get(r, 0) < 3 and all(int(unpack(np.array([t]))["round"][0]) != (r & 0xFFFF) for _l, _s, t in bad):
                self._late[r] = self._late.get(r, 0) + 1                     # nothing of this round from there yet: looked at again at the next pass
                return
            self._late.pop(r, None)
            c = self.count
            for l, s, t in bad[:3]:
                x = {k: int(v[0]) for k, v in unpack(np.array([t])).items()}
                logger.error("%s WRONG round=%d layer=%d: seat %d was given %d expert(s) in %d lookups, it computed %s", MARK, r, l, s, int(g["k"][l]), int(g["lanes"][l]),
                             f"{x['k']} in {x['lanes']} (other places or experts)" if x["round"] == (r & 0xFFFF) else f"none (its last word is of round {x['round']})")
            c["wrong"] += len(bad)
            c["rounds"] += 1
            c["words"] += len(at)
            c["layers"] += len(at)
            c["ram"] += int(g["n"].sum())
            mine = int(self.own.taken(r).sum()) if self.own is not None else 0
            c["own"] += mine
            c["cpu"] += int((g["n"] - g["k"]).sum()) - mine
            for s in range(SEATS):
                c[f"seat{s}"] += int(g["k"][g["seat"] == s].sum())
            c["saved_us"] += self.saved(g)
            self._checked = r

    def saved(self, g: Dict[str, np.ndarray]) -> float:
        """Microseconds of a round the share is worth, by the measured times."""
        t = 0.0
        for s, w in enumerate(self.worth):
            at = (g["k"] > 0) & (g["seat"] == s)
            if w is not None and at.any():
                t += float(w[np.minimum(g["n"][at], MOST), np.minimum(g["k"][at], w.shape[1] - 1)].sum())
        return t

    def observe(self, seg: Dict[str, Any], round_no: int) -> None:
        """One round the clock of the recorded graph sampled (FORMHP-GRAPHCLOCK): the layers' times against what was dealt in them."""
        r = int(round_no)
        g = unpack(self.given.numpy()[r % RING])
        rtt, wait = seg.get("cpu_rtt_l"), seg.get("door_wait_l")
        if (g["round"] != (r & 0xFFFF)).any() or not rtt or not wait or len(rtt) != self.L:
            return
        legs = seg.get("legs") or {}
        seen = {int(l): (v, c) for l, v, c in zip(legs.get("seat_n_layers") or [], legs.get("seat_n") or [], legs.get("seat_c") or [])}
        line = self.costs.cpu.line()
        mine = self.own.taken(r) if self.own is not None else np.zeros(self.L, dtype=np.int64)
        tier = seg.get("host_tier_l")
        if self.own is not None and tier and len(tier) == self.L:
            self.costs.note_first(mine.tolist(), [float(t) / 1e3 for t in tier])
        way, ends = self._looked.pop(r, 0), ([], [])                         # (the processor alone, cards beside it)
        for l in range(self.L):
            m, k, us, w = int(g["n"][l] - g["k"][l] - mine[l]), int(g["k"][l]), float(rtt[l]) / 1e3, float(wait[l]) / 1e3
            if way and g["n"][l] > 0:                                        # (``us``: this card had every answer of the layer, whoever was the last one)
                n, gave, kept = int(g["n"][l]), k + int(mine[l]) > 0, l % 2 == way - 1
                if gave != kept and self._gives(l, n) and (line is None or us < 5.0 * (line[0] + line[1] * n)):
                    ends[gave].append((n, us))
            if m > 0 and w > 0.5 and (line is None or us < 5.0 * (line[0] + line[1] * m)):      # the processor was the last one: its time (a stall of it is no price)
                self.costs.cpu.add(m, us)
            if k == 0 and m > 0 and mine[l] == 0:
                self.costs.floor.add(us - w)                                 # when the first card had all cards' parts together
            if k > 0:
                s = int(g["seat"][l])
                v, since = seen.get(l, ((), None))
                if s < len(v) and v[s] is not None and (since is None or v[s] > since + 1.0):      # (an answer that was there before this card looked has no time)
                    self.costs.partner[s][min(k, self.z)].add(float(v[s]))
        if not (g["k"] > 0).any():
            self.costs.nobody_asked()
        if ends[0] and ends[1]:
            self.ways.add(*ends)
        self.samples += 1

    def _gives(self, layer: int, n: int) -> bool:
        """Does the table give any of n experts away in this layer?"""
        take, own = self._plans[2 - layer % 2]                               # (the round in which this half of the layers is not the processor's)
        return bool(take[layer % 2][min(n, MOST)] or own[layer % 2][min(n, MOST)])

    def line(self, keep: bool = False) -> str:
        c, p = self.count, self._said
        d = {k: c[k] - p[k] for k in c}
        if not keep:
            self._said = dict(c)
        n = max(1, d["rounds"])
        cost = self.costs
        f, ln = cost.floor.value(), cost.cpu.line()
        num = lambda x: "-" if x is None else f"{x:.0f}"  # noqa: E731
        own = " ".join(f"seat{s}=" + "/".join(num(cost.partner_us(s, k)) for k in range(1, self.z + 1)) for s in range(SEATS) if self.ready[s]) or "no partner"
        tab = next((t for t in self.tables if t is not None), None)
        return (f"{MARK} rounds={d['rounds']} experts_in_ram={d['ram'] / n:.1f} a round: cpu={d['cpu'] / n:.1f} first={d['own'] / n:.1f} " + " ".join(f"seat{s}={d[f'seat{s}'] / n:.1f}" for s in range(SEATS))
                + f" layers_shared={d['layers'] / n:.1f}/{self.L} saved_ms={d['saved_us'] / n / 1e3:.2f} (by the times below) | take(n=1..8)={','.join(map(str, tab[1:9])) if tab else 'none'}"
                f"{'' if self.live() else ' (switched off)'} | us from the request: cards_done={num(f)} cpu={'-' if ln is None else f'{ln[0]:.0f}+{ln[1]:.0f}/expert'} {own}{'' if cost.first is None else f' first={cost.first[0]:.0f}+{cost.first[1]:.0f}/expert more at the start, now ' + '/'.join(num(cost.own_us(k)) for k in range(1, cost.own_most + 1)) + ', take(m=1..6)=' + ','.join(str(cost.rest(m)[1]) for m in range(1, 7)) if ln is not None else ''} | {self.ways.told() if self.compares() else 'not held against the processor alone: by the table'} | checked words={c['words']} wrong={c['wrong']} rounds_not_looked_at={c['missed']}")


class OwnShare:
    """The first card as a taker: the rows, the stage buffer and the kernel are a partner's (``PeerZc``, format path) on this card; nobody has to be told, so nothing goes over the board. Its place in the window is
    the old assist's: behind this card's own experts, before the answers are waited for."""

    #: us between the request and this kernel's start (this card's own experts of the layer), and what the copies beside the processor's and the partners' reads take longer than alone
    LEAD_US, BESIDE = 120.0, 1.15

    def __init__(self, share: Any, *, device: Any, layers: int, hidden: int, top_k: int, max_rows: int, z: int, lib_obj: Any = None, base: Any = None):
        self.share, self.device, self.z, self.L, self.R = share, torch.device(device), int(z), int(layers), int(share.R)
        self.rows = base if base is not None else _partner_base()(share, device=device, seat=0, hidden=hidden, top_k=top_k, max_rows=max_rows, z_max=self.z, lib_obj=lib_obj)
        self.K, self.max_rows, d = int(top_k), int(max_rows), self.device
        self.take = torch.zeros((2, MOST + 1), dtype=torch.int32, device=d)  # (the even and the odd layers')
        self.flag = torch.zeros(self.R, dtype=torch.int32, device=d)
        self.words_h, self.words = _host_words((RING, self.L), d)
        self._sent: Optional[List[List[int]]] = None
        self._part: Dict[int, torch.Tensor] = {}
        #: None = the store is not laid out yet; "" = this card takes some; else why it does not
        self.off: Optional[str] = None

    # -- in the recorded round
    def split(self, l: int, door: torch.Tensor, ok: torch.Tensor, rnd: torch.Tensor, take: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        s = door.to(torch.int32).contiguous()
        left, mine = torch.empty_like(s), torch.empty_like(s)
        _own_kernel[(1,)](s, int(s.numel()), self.R, ok, self.take[l % 2] if take is None else take, self.flag, left, mine, rnd, self.words, int(l), self.L, NP=_pow2(self.max_rows * self.K), NTP=_pow2(self.R), MOST=MOST, Z=self.z,
                          RING=RING)
        return left, mine

    def compute(self, l: int, h: torch.Tensor, mine: torch.Tensor, w: torch.Tensor) -> None:
        self._part[l] = self.rows._fmt_compute(l, h, mine, w)

    def add(self, l: int, total: torch.Tensor) -> None:
        total.add_(self._part.pop(l))

    # -- between rounds
    def send(self, tables: List[List[int]]) -> None:
        if tables != self._sent:
            self._sent = [list(t) for t in tables]
            _push(self.take, tables)

    def taken(self, round_no: int) -> np.ndarray:
        """Experts this card took, layer by layer, in a round that is over (zeros: nothing is known of it)."""
        g = unpack(self.words_h.numpy()[int(round_no) % RING])
        return np.where(g["round"] == (int(round_no) & 0xFFFF), g["k"], 0)

    # -- before anything is recorded
    def test_split(self, windows: int = 24) -> str:
        """The kernel against its twin over windows drawn at random."""
        g, d = np.random.default_rng(1227), self.device
        rnd, sync = torch.zeros(1, dtype=torch.int64, device=d), (lambda: torch.cuda.synchronize(d)) if d.type == "cuda" else (lambda: None)
        for i in range(int(windows)):
            shape, l, r = (1 + i % self.max_rows, self.K), int(g.integers(self.L)), 2000 + i
            s = np.where(g.random(shape) < 0.6, g.choice(g.integers(0, self.R, 7), shape), -1).astype(np.int32)
            ok, take = (g.random(self.R) < 0.8).astype(np.int8), np.minimum(g.integers(0, self.z + 1, MOST + 1), np.arange(MOST + 1)).astype(np.int32)
            rnd.fill_(r)
            left, mine = self.split(l, torch.from_numpy(s).to(d), torch.from_numpy(ok).to(d), rnd, torch.from_numpy(take).to(d))
            sync()
            want = own_reference(s, ok, take, self.z, r)
            if not (np.array_equal(left.cpu().numpy(), want[0]) and np.array_equal(mine.cpu().numpy(), want[1]) and int(self.words_h[r % RING, l]) == want[2]):
                raise RuntimeError(f"the split of a test window ({shape[0]} rows) is not its twin's")
        self.words_h.zero_()
        return f"{windows} windows"

    def test_rows(self, ok_h: np.ndarray) -> str:
        """Once the store is laid out: a layer's experts out of host RAM against the same ones out of this card's memory."""
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.layers.moe.formhp_zc import FMT_TOL, _compare, forget_zc_blocks

        d = self.device
        l = next((x for x in range(self.L) if int(ok_h[x].sum()) >= self.z), None)
        if l is None:
            raise RuntimeError("no layer has enough experts in host RAM this card can read")
        rows, T, gen = np.flatnonzero(ok_h[l])[: self.z].tolist(), min(4, self.max_rows), torch.Generator().manual_seed(1227)
        s = np.full((T, self.K), -1, dtype=np.int32)
        for t in range(T):
            s[t, t % self.K] = rows[t % len(rows)]
        near = np.where(s >= 0, np.searchsorted(rows, np.maximum(s, 0)), -1).astype(np.int32)
        x, w = (torch.randn((T, self.rows.H), generator=gen) * 0.5).to(torch.bfloat16).to(d), (torch.rand((T, self.K), generator=gen) * 0.5 + 0.01).to(d)
        out = self.rows._fmt_compute(l, x, torch.from_numpy(s).to(d), w)
        views = [self.share.expert_view(l, r) for r in rows]
        gu, dn, one = torch.stack([v.gu for v in views]).to(d), torch.stack([v.down for v in views]).to(d), torch.ones(len(views), dtype=torch.float32, device=d)
        ref = _ef.current().ops.zc_row_moe(l, gu, dn, x, torch.from_numpy(near).to(d), w, one, one, one)
        if d.type == "cuda":
            torch.cuda.synchronize(d)
        eq, rel = _compare(out.cpu(), ref.cpu())
        forget_zc_blocks(gu, dn)
        if not (eq == 1.0 or rel <= FMT_TOL) or not float(ref.abs().max()) > 0:
            raise RuntimeError(f"layer {l}: the sum is {rel:.1e} off")
        self.at = (l, rows)
        return f"layer {l}, {len(rows)} experts, off by {rel:.1e}"

    def measure(self, reps: int = 16) -> Tuple[float, float]:
        """(us from a request to the sum of one expert out of host RAM, us for each one more), the faster quarter's end of windows with one and with the most."""
        l, rows = self.at
        T, t, d = min(3, self.max_rows), {}, self.device
        x, w = torch.zeros((T, self.rows.H), dtype=torch.bfloat16, device=d), torch.full((T, self.K), 0.25, dtype=torch.float32, device=d)
        for k in sorted({1, len(rows)}):
            s = np.full((T, self.K), -1, dtype=np.int32)
            for j in range(k):
                s[j % T, j // T] = rows[j]
            sd, us = torch.from_numpy(s).to(d), []
            for _ in range(reps):
                a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                self.rows._fmt_compute(l, x, sd, w)
                e.record()
                e.synchronize()
                us.append(a.elapsed_time(e) * 1e3)
            t[k] = sorted(us)[len(us) // 4]
        more = (t[len(rows)] - t[1]) / (len(rows) - 1) if len(rows) > 1 else t[1]
        return self.LEAD_US + self.BESIDE * t[1], self.BESIDE * more


def own_most() -> int:
    try:
        return max(0, min(int(str(os.environ.get("FLLIPER_FORMHP_RAM_SHARE_OWN", "") or "2").strip()), 4))
    except ValueError:
        return 2


def _map_rows(sh: Any) -> None:
    """The store in host RAM page-locked and mapped for this card, unless it is: its cold stream registers the same ranges, before or after this. Rows the driver did not take are read by nobody here (``rows_here``)."""
    from flliper.srt.layers.moe import formhp_peer_cold as _pc

    if not _pc.register_share(sh):
        raise RuntimeError("the driver refused the store")


def _attach_own(x: HostShare, sh: Any, *, device: Any, geometry: Any, max_rows: int) -> None:
    """The first card's own share; whatever is in its way is named, the processor and the partners go on without it."""
    from flliper.srt.layers.moe.formhp_zc import lib

    if own_most() < 1:
        logger.info("%s first card: takes none itself (FLLIPER_FORMHP_RAM_SHARE_OWN=0)", MARK)
        return
    try:
        if x.device.type == "cuda":
            _map_rows(sh)
        own = OwnShare(sh, device=device, layers=x.L, hidden=geometry.hidden_size, top_k=geometry.top_k, max_rows=max_rows, z=own_most(), lib_obj=lib())
        warm = own.rows.warm_fmt(tokens=range(1, max_rows + 1))[1]           # (nothing compiles while the round is recorded; what the rows hold by then does not matter)
        why = own.test_split()
        x.own = own
        logger.info("%s built (first card takes, too): at most %d a layer, once the store in host RAM is laid out; the split passed %s; %s", MARK, own.z, why, warm)
    except Exception as exc:  # noqa: BLE001
        logger.error("%s first card: takes none itself (%s: %s)", MARK, type(exc).__name__, str(exc)[:300])


def _start_own(x: HostShare) -> None:
    """Between two rounds, the store laid out: the rows checked, their time measured, then the table may deal them (it held nothing until now)."""
    own, sh = x.own, x.share
    try:
        offs = np.asarray(sh.offs)[: x.L, : x.R]
        good = (offs[..., 0] >= 0) & (offs[..., 1] >= 0) & sh.rows_here()[: x.L, : x.R]
        why = own.test_rows(good)
        first = own.measure()
        _push(x.ok, good.astype(np.int8))
        x.costs.first, x.costs.own_most, own.off = first, own.z, ""
        logger.info("%s ON (first card takes, too): the first one done some %.0f us behind the request, each one more %.0f; %s", MARK, *first, why)
    except Exception as exc:  # noqa: BLE001 -- the table stays empty: the processor and the partners go on without it
        own.off = f"{type(exc).__name__}: {str(exc)[:300]}"
        logger.error("%s first card: takes none itself (%s)", MARK, own.off)


# ---- a partner ---------------------------------------------------------------------------------------------------------------------------------------------------
def _partner_base():
    from flliper.srt.layers.moe.formhp_zc import PeerZc

    return PeerZc


class PeerShare:
    """A partner's side, in its recorded round behind its own experts. The rows, the stage buffer and the kernel are the old assist's (``PeerZc``, format path)."""

    fold_ok, fold_why, fmt_path = True, "one add", True

    def __init__(self, share: Any, *, device: Any, seat: int, hidden: int, top_k: int, max_rows: int, z: Optional[int] = None, lib_obj: Any = None, base: Any = None):
        if not 0 <= int(seat) < SEATS:
            raise ValueError(f"seat {seat}: only the seats 0 and 1 take a share")
        self.share, self.device, self.seat, self.z = share, torch.device(device), int(seat), int(z or most())
        self.rows = base if base is not None else _partner_base()(share, device=device, seat=seat, hidden=hidden, top_k=top_k, max_rows=max_rows, z_max=self.z, lib_obj=lib_obj)
        self.L, self.R, self.K, self.max_rows = int(share.L), int(share.R), int(top_k), int(max_rows)
        d, n = self.device, self.max_rows * self.K
        self.flag = torch.zeros(self.R, dtype=torch.int32, device=d)
        self.mine_buf = torch.full((n,), -1, dtype=torch.int32, device=d)
        self.w_buf = torch.zeros(n, dtype=torch.int32, device=d)
        self.round_t = torch.zeros(1, dtype=torch.int64, device=d)
        at = share.ram_taken[self.seat]
        self.taken = torch.from_numpy(at) if d.type != "cuda" else _card_view(self.rows._board_ptr(self.rows.base_dev, at), at.shape, d)
        self.ready, self.failed, self.windows = False, None, 0  # type: bool, Optional[str], int

    def warm(self) -> str:
        """Before the round is recorded: both kernels and the format's, once at every size (nothing compiles while a graph is recorded)."""
        d = self.device
        for T in range(1, self.max_rows + 1):
            s, w = torch.full((T, self.K), -1, dtype=torch.int32, device=d), torch.ones((T, self.K), dtype=torch.float32, device=d)
            self._mine(0, s, w, self.round_t)
        return self.rows.warm_fmt()[1]

    # -- in the recorded round
    def _mine(self, layer: int, cpu_slots: torch.Tensor, w: torch.Tensor, round_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s, b = cpu_slots.to(torch.int32).contiguous(), _bits(w)
        n = int(s.numel())
        mine, out = self.mine_buf[:n], self.w_buf[:n]
        _take_kernel[(1,)](s, b, n, self.R, self.seat, self.flag, mine, out, round_t, self.taken, int(layer), self.L, NP=_pow2(self.max_rows * self.K), NTP=_pow2(self.R), Z=self.z, RING=RING)
        return mine.view(s.shape), out.view(torch.float32).view(s.shape)

    def layer(self, layer: int, h: torch.Tensor, cpu_slots: torch.Tensor, w: torch.Tensor, partial: torch.Tensor, round_t: torch.Tensor) -> None:
        mine, ww = self._mine(layer, cpu_slots, w, round_t)
        partial.add_(self.rows._fmt_compute(int(layer), h, mine, ww))

    layer_bf16 = layer

    def counted(self, layer: int, rows: int) -> Tuple[torch.Tensor]:
        """FORMHP-ROUND-TALLY: the places of the layer that was computed last, ``[rows, k]`` (-1 = not this card's) -- until the next one's. The first card counts what is left to the processor and the weights as
        they were sent, sign and number in them, so the partner's sum of the same words fits."""
        return (self.mine_buf[: int(rows) * self.K].view(int(rows), self.K),)

    def fold_selftest(self) -> Tuple[bool, str]:
        return True, "the share goes into the sum with one add"

    def apply_eager(self, layer: int, round_no: int, h: torch.Tensor, cpu_slots: torch.Tensor, w: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
        """A decode round the recorded graph did not take: the same orders."""
        if not self.ready:
            return partial
        part = partial if (partial.dtype == torch.float32 and partial.is_contiguous()) else partial.float().contiguous()
        self.round_t.fill_(int(round_no))
        self.layer(layer, h, cpu_slots, w, part, self.round_t)
        self.windows += 1
        return part

    # -- once the host has laid out the store
    def activate(self) -> bool:
        if self.ready or self.failed is not None:
            return self.ready
        if not getattr(self.share, "active", False):
            return False
        try:
            if not self.rows.activate():
                raise RuntimeError(f"the rows in host RAM: {self.rows.failed}")
            why = self.selftest()
            each = self.measure()
            ctl = self.share.ram_ctl[self.seat]
            ctl[C_MAX], ctl[C_EACH_NS] = self.z, int(each * 1e3)
            ctl[C_READY] = READY
            self.ready = True
            logger.info("%s ON seat %d: takes experts out of host RAM off the processor, at most %d a layer; self-test %s; one more expert %.0f us", MARK, self.seat, self.z, why, each)
        except Exception as exc:  # noqa: BLE001 -- named; the processor keeps them
            self.failed = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.error("%s OFF seat %d: %s -- the processor keeps every expert in host RAM", MARK, self.seat, self.failed)
        return self.ready

    def _some(self, k: int, rows: int = 4) -> Tuple[int, List[int]]:
        l = next((x for x in range(self.L) if int(self.rows.ok_h[x].sum()) >= k), None)
        if l is None:
            raise RuntimeError(f"no layer has {k} experts in host RAM this card can read")
        return l, np.flatnonzero(self.rows.ok_h[l])[:k].tolist()

    def selftest(self) -> str:
        """A window with orders for this card, for the other one, and none: exactly the first are computed, with the numbers the same experts give out of the card's own memory."""
        from flliper.srt import formhp_expert_format as _ef

        K, T = self.K, min(4, self.max_rows)
        l, rows = self._some(min(3, int(max(self.rows.ok_h[x].sum() for x in range(self.L)))))
        g = torch.Generator().manual_seed(1225)
        s = np.full((T, K), -1, dtype=np.int32)
        for t in range(T):
            for j, r in enumerate(rows[: K - 1]):
                s[t, (j + t) % K] = r if (t + j) % 2 == 0 or t == 0 else -1
        w = (torch.rand((T, K), generator=g) * 0.5 + 0.01).numpy().astype(np.float32)
        b = w.view(np.int32)
        me = np.isin(s, rows[:2]) & (s >= 0)
        b[me] = (b[me] & KEEP) + self.seat + SIGN
        rest = (s >= 0) & ~me
        b[rest] = (b[rest] & KEEP) + (1 - self.seat) + SIGN                  # the other partner's
        x = (torch.randn((T, self.rows.H), generator=g) * 0.5).to(torch.bfloat16).to(self.device)
        self.round_t.fill_(5)
        out = torch.zeros((T, self.rows.H), dtype=torch.float32, device=self.device)
        self.layer(l, x, torch.from_numpy(s).to(self.device), torch.from_numpy(w).to(self.device), out, self.round_t)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        want_slots, want_w, want_word = take_reference(s, w, self.seat, self.z, 5)
        got = int(self.share.ram_taken[self.seat, 5 % RING, l])
        if got != want_word:
            raise RuntimeError(f"the check word is {got:#x}, not {want_word:#x}")
        views = [self.share.expert_view(l, r) for r in rows[:2]]
        gu, dn = torch.stack([v.gu for v in views]).to(self.device), torch.stack([v.down for v in views]).to(self.device)
        pos = {r: i for i, r in enumerate(rows[:2])}
        near = torch.from_numpy(np.vectorize(lambda v: pos.get(int(v), -1))(want_slots).astype(np.int32)).to(self.device)
        one = torch.ones(len(views), dtype=torch.float32, device=self.device)
        ref = _ef.current().ops.zc_row_moe(l, gu, dn, x, near, torch.from_numpy(want_w).to(self.device), one, one, one)
        from flliper.srt.layers.moe.formhp_zc import FMT_TOL, _compare, forget_zc_blocks

        eq, rel = _compare(out.cpu(), ref.cpu())
        forget_zc_blocks(gu, dn)
        if not (eq == 1.0 or rel <= FMT_TOL) or not float(ref.abs().max()) > 0:
            raise RuntimeError(f"layer {l}: the sum is {rel:.1e} off")
        self.share.ram_taken[self.seat, 5 % RING, l] = 0
        return f"passed (layer {l}, {len(rows)} experts, {T} rows, off by {rel:.1e})"

    def measure(self, reps: int = 12) -> float:
        """Microseconds one more expert costs this card: windows with one and with the most it takes, the faster half of each."""
        if self.device.type != "cuda":
            return 0.0
        l, rows = self._some(self.z)
        T = min(4, self.max_rows)
        x, t = torch.zeros((T, self.rows.H), dtype=torch.bfloat16, device=self.device), {}
        for k in (1, len(rows)):
            s, w = np.full((T, self.K), -1, dtype=np.int32), np.full((T, self.K), 0.25, dtype=np.float32)
            for j in range(k):
                s[j % T, j // T] = rows[j]
            b = w.view(np.int32)
            b[s >= 0] = (b[s >= 0] & KEEP) + self.seat + SIGN
            sd, wd, out, us = torch.from_numpy(s).to(self.device), torch.from_numpy(w).to(self.device), torch.zeros((T, self.rows.H), dtype=torch.float32, device=self.device), []
            for _ in range(reps):
                a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                self.layer(l, x, sd, wd, out, self.round_t)
                e.record()
                e.synchronize()
                us.append(a.elapsed_time(e) * 1e3)
            t[k] = sorted(us)[len(us) // 4]
        self.share.ram_taken[self.seat, int(self.round_t[0]) % RING, l] = 0
        return (t[len(rows)] - t[1]) / (len(rows) - 1) if len(rows) > 1 else t[1]


# ---- the server's hooks -------------------------------------------------------------------------------------------------------------------------------------------
_HOST: Dict[str, Any] = {"share": None}


def installed() -> Optional[HostShare]:
    return _HOST["share"]


def install(x: Optional[HostShare]) -> None:
    _HOST["share"] = x


def attach_host(graph: Any, *, device: Any, geometry: Any, experts: int, tier_of: torch.Tensor) -> Optional[HostShare]:
    """The first card, before its round is recorded. None = named in the log: the processor computes every expert in host RAM."""
    install(None)
    if not wanted():
        logger.info("%s not built in this start: %s -- %s changes nothing before the next one", MARK, why_not(), ENV)
        return None
    from flliper.srt.formhp_graph_window import ST_ROUND
    from flliper.srt.layers.moe.formhp_zc import get_share

    sh = get_share()
    try:
        if triton is None:
            raise RuntimeError("triton is not importable")
        if sh is None or not hasattr(sh, "ram_ctl"):
            raise RuntimeError("no shared board (the partners' way to the experts in host RAM did not open)")
        rt = graph.rt
        x = HostShare(sh, device=device, layers=geometry.layers_per_round, top_k=geometry.top_k, max_rows=graph.max_rows, experts=experts, tier_of=tier_of,
                      round_word=graph.state.d_state[ST_ROUND:ST_ROUND + 1], cursor=lambda: rt.round_no,
                      every=lambda: int(getattr(getattr(graph, "clock", None), "every", 0) or 0))
        why = x.selftest()                                                    # (compiled with it, before anything is recorded)
        if x.from_start:                                                      # (from here on the switch file may turn it off and on again)
            from flliper.srt.layers.moe import formhp_seat_rows

            formhp_seat_rows.may_be_ordered(range(SEATS))
    except Exception as exc:  # noqa: BLE001 -- named, never a dead start
        logger.error("%s OFF: %s: %s -- the processor computes every expert in host RAM", MARK, type(exc).__name__, str(exc)[:300])
        return None
    _attach_own(x, sh, device=device, geometry=geometry, max_rows=int(graph.max_rows))
    install(x)
    if not x.from_start:
        logger.info("%s built (first card), switched off for this start: the processor keeps every expert in host RAM, the partner cards get only the rows of their own experts; %s=1 acts from the next start on, not in the "
                    "switch file; self-test %s", MARK, ENV, why)
        return x
    logger.info("%s ON (first card): every layer of a decode round deals its experts in host RAM between the processor and one partner card, at most %d to the partner, by the times measured while it runs; "
                "it starts when a partner is ready and the processor's time is known; self-test %s (%s=0 = the processor keeps them all, also while the server runs)", MARK, x.z, why, ENV)
    return x


def attach_peer(peer: Any, *, device: Any) -> Optional[PeerShare]:
    """A partner, before its round is recorded."""
    from flliper.srt.layers.moe.formhp_zc import get_share, lib

    ex, d, sh = peer.exchange, torch.device(device), get_share()
    g = ex.geometry
    seat = g.seat_of(ex.rank)
    try:
        if seat >= SEATS:
            return None
        if triton is None or d.type != "cuda":
            raise RuntimeError("triton is not importable" if triton is None else "not a CUDA card")
        if sh is None or not hasattr(sh, "ram_ctl"):
            raise RuntimeError("no shared board")
        x = PeerShare(sh, device=d, seat=seat, hidden=g.hidden_size, top_k=g.top_k, max_rows=g.max_decode_rows, lib_obj=lib())
        warm = x.warm()
    except Exception as exc:  # noqa: BLE001 -- named; the processor keeps them
        logger.error("%s OFF seat %d: %s: %s -- the processor keeps every expert in host RAM", MARK, seat, type(exc).__name__, str(exc)[:300])
        return None
    peer.zc = x
    logger.info("%s attached seat %d (%s): ready after its self-test, once the host has laid out the store", MARK, seat, warm)
    return x


def tick() -> None:
    x = _HOST["share"]
    if x is not None:
        try:
            x.tick()
        except Exception as exc:  # noqa: BLE001 -- the table on the card stays: every number in it is right
            now = time.monotonic()
            if now - _HOST.get("told", -1e9) > 60.0:
                _HOST["told"] = now
                logger.warning("%s tick failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])


def observe(seg: Dict[str, Any], round_no: Optional[int]) -> None:
    x = _HOST["share"]
    if x is not None and round_no is not None:
        x.observe(seg, int(round_no))


def leave_out(seg: Dict[str, Any]) -> None:
    """The prices of the cards (FORMHP-TIER-COST) are those of their OWN experts: a sample's layers in which a partner was dealt a share are named in ``seg["dealt"]`` (its seat, -1 = none) and lose that seat's leg."""
    x, r = _HOST["share"], seg.get("rno")
    if x is None or r is None:
        return
    g = unpack(x.given.numpy()[int(r) % RING])
    if (g["round"] != (int(r) & 0xFFFF)).any():
        return
    to = seg["dealt"] = [int(s) if k > 0 else -1 for s, k in zip(g["seat"], g["k"])]
    legs = seg.get("legs") or {}
    for l, v in zip(legs.get("seat_n_layers") or [], legs.get("seat_n") or []):
        if 0 <= to[int(l)] < len(v):
            v[to[int(l)]] = None


_LOCK = threading.Lock()


def note_own(seat: int, us: Optional[float]) -> None:
    """A partner's own part of a layer, from its clock (FORMHP-PEERGRAPH), for the first table."""
    from flliper.srt.layers.moe.formhp_zc import get_share

    sh = get_share()
    if us and sh is not None and hasattr(sh, "ram_ctl") and 0 <= int(seat) < SEATS:
        with _LOCK:
            if int(sh.ram_ctl[int(seat), C_OWN_NS]) == 0:
                sh.ram_ctl[int(seat), C_OWN_NS] = int(float(us) * 1e3)
