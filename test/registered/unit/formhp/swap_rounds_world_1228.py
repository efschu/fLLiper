# SPDX-License-Identifier: Apache-2.0
"""A server that computes round after round and exchanges experts meanwhile: five cards in five processes, every expert with bytes of his own and a checksum. Not a test file: ``test_formhp_swap_rounds_1228`` is.

WHAT IS REAL. The driver and its ticks, the exchange, the book of the 5090's lent rows with its give-back, the orders for the copies out of the RAM and into it, the control channel with a window for every card, the
lanes' board; in a process of its own for every partner card its control, its books, its loader and the swap engine's lane out of RAM it did not register, for a V100 its arena too, whose rows lose their memory with their
experts, and what it does with a record. All of them share one file: the RAM's rows, every card's rows, the windows, the board.

WHAT IS PLAYED. The 5090's streams (:class:`Line`): what a stream is given stands in its line until the world lets it go on. A round that is launched is work at the end of the line of the rounds, so the exchange goes on
while one or two of them have not begun. A round: every partner's boundary with the records that are due, then, layer after layer, EVERY expert is read by whoever's table names him, out of the row it names, and his
checksum is taken. One that is read by nobody or twice, or whose bytes are not his, is a wrong sum of the model, and :attr:`Server.bad` names it. The tables the 5090's kernels read change where the edit stands in the
line, a partner's when it takes over the record. A V100's loader has such a line of its own (:class:`Deck`), and a copy into or out of a row without memory is named as well.

HALTS. The server's loop comes past the same places in every round (:meth:`Server.halt`). There, and nowhere else, the lines move: ``copies first`` = every copy goes as far as what it waits for allows, the rounds stand
(whoever writes too early writes under a round that has not read yet), ``rounds first`` = the rounds run out, the copies stand (whoever uses an expert too early finds the row as it was), ``by lot`` = pieces of both, a
field of an expert at a time. Whoever waits for an event moves the line it stands in and the lines that one waits for, and no other. There a test does what it has to do, too. Nothing here waits for a time to pass."""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import ctypes
import functools
import itertools
import multiprocessing
import os
import sys
import threading
import time
import traceback
import zlib
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_expert_format as EF  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe.formhp_transport import FabricTransport  # noqa: E402

H, P1, P2, C, V1, V2 = range(6)
CARDS, PARTNERS = (H, P1, P2, V1, V2), (P1, P2, V1, V2)
SEAT = {P1: 0, P2: 1, V1: 2, V2: 3}
L, E, K = 3, 48, 4
#: the 5090's own rows a layer (one of them the buffer row) and the levels it lends; what every card holds at the start and its rows
OWN, LENT = 4, 4
HOLDS = {H: OWN - 1 + LENT, P1: 5, P2: 5, V1: 4, V2: 4}
CAP = {H: OWN + LENT, P1: 6, P2: 6, V1: 5, V2: 5}
IN_RAM = E - sum(HOLDS.values())
RAM_ROWS = IN_RAM + LENT + 3
#: {form of the experts: a row's fields, layer by layer}: field -> (which part of the RAM's row, place in it, bytes). GGUF has as many sizes as its layers have mixtures of types, and fewer fields
FORMS = {"exl3": [{"w13": ("gu", 0, 48), "su13": ("gu", 48, 16), "sv13": ("gu", 64, 8), "w2": ("down", 0, 32), "su2": ("down", 32, 8), "sv2": ("down", 40, 16)}] * L,
         "gguf": [{"w13": ("gu", 0, 40), "w2": ("down", 0, 24)}, {"w13": ("gu", 0, 40), "w2": ("down", 0, 56)}, {"w13": ("gu", 0, 72), "w2": ("down", 0, 56)}]}
#: of the form in use, by layer (:func:`use`); a row of the RAM and a place have room for the largest
FIELDS, GU, DN = [], [], []
STRIDE = 72 + 56
CELLS, LANE, DEEP, PLACES = 64, 64, 8, 8
#: what lies in a row whose memory is gone, and in one nobody has written yet
GONE, NEVER = 0xEE, 0xA5


def bytes_of(l, e):
    return np.random.default_rng((int(l) << 16) | int(e)).integers(0, 256, GU[l] + DN[l], np.uint8)


SUM = np.zeros((L, E), np.int64)


def use(form):
    """The experts of every world from now on have this form. (A partner's process is told at its start.)"""
    FIELDS[:] = FORMS[form]
    for part, out in (("gu", GU), ("down", DN)):
        out[:] = [sum(nb for p, _a, nb in f.values() if p == part) for f in FIELDS]
    SUM[:] = [[zlib.crc32(bytes_of(l, e).tobytes()) for e in range(E)] for l in range(L)]
    use.form = form


use("exl3")


def geometry():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=L, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FC.geometry_with_control(FormhpExchangeGeometry(**base), CELLS)


class Shared:
    """The one file all processes map."""

    def __init__(self, path, make=False):
        self.geo, self.at, n = geometry(), {}, 0
        parts = [("ram", L * (RAM_ROWS + 1) * STRIDE), ("places", PLACES * STRIDE)] + [(f"{t}.{l}.{f}", CAP[t] * nb) for t in CARDS for l in range(L) for f, (_p, _a, nb) in FIELDS[l].items()]
        parts += [(f"window{r}", int(self.geo.window_bytes)) for r in range(5)] + [("board", LN.bytes_needed(4, LANE)), ("words", 4 * 8 * 8), ("seen", 5 * DEEP * L * E), ("tables", 3 * L * E * 4)]
        for name, nb in parts:
            self.at[name] = (n, nb)
            n += -(-nb // 4096) * 4096
        if make:
            with open(path, "wb") as fh:
                fh.truncate(n)
        self.all = torch.from_file(str(path), shared=True, size=n, dtype=torch.uint8)
        self.ram = self.part("ram")
        self.blocks = {t: {l: {f: self.part(f"{t}.{l}.{f}").view(CAP[t], nb) for f, (_p, _a, nb) in FIELDS[l].items()} for l in range(L)} for t in CARDS}
        self.words = self.part("words").numpy().view(np.int64).reshape(4, 8)
        self.seen = self.part("seen").numpy().reshape(5, DEEP, L, E)
        self.tables = self.part("tables").numpy().view(np.int32).reshape(3, L, E)

    def part(self, name):
        a, n = self.at[name]
        return self.all[a:a + n]

    @property
    def board(self):
        return self.part("board").numpy().view(np.int64)

    def ram_row(self, l, r):
        """(One more a layer than the host's books know: whoever is copied there is nobody's.)"""
        a = (l * (RAM_ROWS + 1) + r) * STRIDE
        return self.ram[a:a + GU[l] + DN[l]]

    def ram_offs(self):
        at = np.arange(L * (RAM_ROWS + 1), dtype=np.int64).reshape(L, RAM_ROWS + 1) * STRIDE
        return np.stack([at, at + np.array(GU)[:, None]], 2)

    def place(self, k):
        """A place for one expert outside of every arena: the host's landing memory, or a V100's landing area."""
        return self.part("places")[k * STRIDE:(k + 1) * STRIDE]

    def sum_in(self, t, l, r):
        """The checksum of what lies in row ``r`` of card ``t`` (``C``: the RAM's row)."""
        if t == C:
            return zlib.crc32(self.ram_row(l, r).numpy())
        s = 0
        for f in FIELDS[l]:
            s = zlib.crc32(self.blocks[t][l][f][r].numpy(), s)
        return s

    def put(self, t, l, r, what):
        """Straight into the row: an expert's bytes, or one byte all over it."""
        row = torch.from_numpy(bytes_of(l, what[1])) if isinstance(what, tuple) else torch.full((GU[l] + DN[l],), int(what), dtype=torch.uint8)
        if t == C:
            self.ram_row(l, r).copy_(row)
            return
        at = 0
        for f, (_p, _a, nb) in FIELDS[l].items():
            self.blocks[t][l][f][r].copy_(row[at:at + nb])
            at += nb


class Wire(FabricTransport):
    """The windows in the shared file. ``line``: whatever this rank writes into another one's window leaves on its card's current stream."""

    def __init__(self, sh, rank, line=None):
        self.fabric = NS(windows={r: sh.part(f"window{r}") for r in range(5)}, puts=[], _lock=threading.Lock())
        self.rank, self._pending, self.line = rank, None, line

    def local_window(self, nbytes):
        self.fabric.windows[self.rank][:] = 0
        return self.fabric.windows[self.rank][:nbytes]

    def put(self, dst, source_ptr, nbytes, offset=0):
        if self.line is None:
            return super().put(dst, source_ptr, nbytes, offset)
        what, to = self._pending.clone(), self.fabric.windows[dst]
        assert source_ptr == self._pending.data_ptr() and nbytes == what.numel()
        self.line().put(f"a record's bytes to rank {dst}", lambda: to[offset:offset + nbytes].copy_(what))

    def set_flag(self, dst, offset, value):
        if self.line is None:
            return super().set_flag(dst, offset, value)
        self.line().put(f"a flag to rank {dst}", functools.partial(FabricTransport.set_flag, self, dst, offset, value))


# ------------------------------------------------------------------------------------------------------------------------------------------ a card's streams
class Mark:
    """An event of the card: through when its line has come to it."""

    def __init__(self, card):
        self.card, self.done, self.at, self.line = card, True, 0, None

    def record(self, line=None):
        self.done, self.line = False, line or self.card.current()
        self.line.q.append(("mark", self))

    def query(self):
        return self.done

    def synchronize(self):
        self.card.until(lambda: self.done, "an event", self.line)

    def elapsed_time(self, other):
        return float(other.at - self.at)


class Line:
    """A stream of the card: its work, one piece behind the other."""

    _n = itertools.count(0x200)

    def __init__(self, card, name=""):
        self.card, self.cuda_stream, self.q, self.device = card, next(Line._n), collections.deque(), torch.device("cpu")
        self.name = name or f"the copies' stream {len(card.lines)}"
        card.lines.append(self)

    def put(self, what, fn):
        self.q.append((what, fn))

    def wait_event(self, ev):
        self.q.append(("wait", ev))

    def wait_stream(self, other):
        ev = Mark(self.card)
        ev.record(other)
        self.wait_event(ev)

    def record_event(self, ev=None):
        ev = ev or Mark(self.card)
        ev.record(self)
        return ev

    def query(self):
        return not self.q

    def synchronize(self):
        self.card.until(lambda: not self.q, f"the end of {self.name}", self)


class OnCard(torch.Tensor):
    """Rows of this process's card: a copy from or into them is work for the current stream, done when its line comes to it."""

    is_cuda = True
    card = None

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.Tensor.copy_:
            OnCard.card.copy(args[0], args[1])
            return args[0]
        return super().__torch_function__(func, types, args, kwargs or {})


class Streams:
    """A card's lines and the clock they move by."""

    def __init__(self):
        self.lines, self.cur, self.now, self.bad = [], threading.local(), 0, []
        self.rounds = Line(self, "the rounds")

    # -- torch.cuda as the code asks for it
    def current(self, *_a):
        return getattr(self.cur, "line", None) or self.rounds

    @contextlib.contextmanager
    def on(self, line):
        was = getattr(self.cur, "line", None)
        self.cur.line = line or was
        try:
            yield line
        finally:
            self.cur.line = was

    # -- time
    def step(self, line):
        """The next piece of a line's work. -> done; False = there is none, or it waits for another line."""
        if not line.q or line.q[0][0] == "wait" and not line.q[0][1].done:
            return False
        what, fn = line.q.popleft()
        self.now += 1
        if what == "mark":
            fn.done, fn.at = True, self.now
        elif what != "wait":
            fn()
        return True

    def more(self):
        """What else could go on when every line stands."""
        return False

    def until(self, cond, what, line):
        """The host waits for something on this line. The line goes on, or the one it waits for; no other line does, for nobody has said that it would be through by then."""
        while not cond():
            x = line
            while x.q and x.q[0][0] == "wait" and not x.q[0][1].done:
                x = x.q[0][1].line
            if not self.step(x):
                assert self.more(), f"the host waits for {what} for ever: {[(x.name, [w for w, _f in x.q][:4]) for x in self.lines if x.q]}"

    def copies(self, n=None):
        """The copies' lines as far as they go (``n`` = pieces at the most); the rounds stand."""
        lines = [x for x in self.lines if x is not self.rounds]
        while n is None or n > 0:
            if not any([self.step(x) for x in lines]):
                return
            n = None if n is None else n - 1


# ------------------------------------------------------------------------------------------------------------------------------------------ a partner card
#: its process begins anew; the boundary in front of round a; layer b of round a; a look of its lane (a: until nothing is under way); its copies go on (a = 0), stand (STAND), or it does not even look at its lane
#: (DEAF); its next a loads out of the RAM break in the middle; the RAM is registered with its driver (a = 1); the end
NEW, BOUNDARY, LAYER, POLL, HOLD, BREAK, LOCKED, STOP = range(1, 9)
STAND, DEAF = 1, 2
#: how the partners' processes begin
START = "spawn"


class Library:
    """A V100's expert library as its arena asks it (``V100RawIngest``). A row has memory while somebody lives in it: his bytes go with him."""

    def __init__(self, deck, blocks, T, S, tier):
        self.deck, self.dev, self.H, self.I, self.E, self.fmt, self.selection, self.ckpt = deck, torch.device("cuda", 0), 1, 1, E, "small", None, None
        self.layers, self.li, self.cap = list(range(L)), {l: l for l in range(L)}, {l: CAP[tier] for l in range(L)}
        self.rows = {l: {f: t.as_subclass(OnCard) for f, t in b.items()} for l, b in blocks.items()}
        self.at = {(l, r): [(int(blocks[l][f][r].data_ptr()), nb) for f, (_p, _a, nb) in FIELDS[l].items()] for l in self.layers for r in range(CAP[tier])}
        self.experts, self.g2l, self.gone = {}, torch.full((L, E), -1, dtype=torch.int32), set()
        for l in self.layers:
            who = {int(S[l, e]): int(e) for e in np.flatnonzero(T[l] == tier)}
            self.experts[l] = [who.get(r, -1) for r in range(max(who) + 1)]
            for r, e in who.items():
                self.g2l[l, e] = r
            for r in set(range(CAP[tier])) - set(who):
                self.release_slot(l, r)

    def read_slot(self, l, r):
        return {f: t[int(r)] for f, t in self.rows[int(l)].items()}

    def write_slot(self, l, r, rec, where=""):
        for f, t in self.read_slot(l, r).items():
            t.copy_(rec[f])

    def _fill(self, l, r, byte):
        for at, nb in self.at[(int(l), int(r))]:
            ctypes.memset(at, byte, nb)

    def claim_slot(self, l, r):
        self.gone.discard((int(l), int(r)))
        self._fill(l, r, NEVER)

    def release_slot(self, l, r):
        self.gone.add((int(l), int(r)))
        self._fill(l, r, GONE)

    def release_slots(self, l, slots, fence=None):
        if fence is not None:
            fence.synchronize()
        for r in slots:
            self.release_slot(l, r)

    def lies(self, at):
        """(layer, row) whose bytes begin at this address, or None."""
        return next((k for k, parts in self.at.items() if any(a == at for a, _nb in parts)), None)


class Deck(Streams):
    """A V100 in its own process: what it computes it computes when it is told to; its loader's stream moves when the world comes past, or when somebody waits for it."""

    def __init__(self):
        super().__init__()
        self.loads, self.lib = Line(self, "the loader's stream"), None
        self.loads.cuda_stream = 0                                    # (the engine's CPU build orders by nobody's stream)

    def copy(self, dst, src):
        a, b = (x.as_subclass(torch.Tensor) for x in (dst, src))

        def go():
            for x, word in ((a, "into"), (b, "out of")):
                k = self.lib.lies(int(x.data_ptr()))
                if k in self.lib.gone:
                    self.bad.append(f"a copy {word} row {k[1]} of layer {k[0]}, whose memory is gone")
            ctypes.memmove(int(a.data_ptr()), int(b.data_ptr()), a.numel() * a.element_size())

        self.current().put("a copy", go)


class Ways:
    """A card's ways into the others (``formhp_card_paths.CardPaths``), and the landing area of a V100: places of the shared file."""

    def __init__(self, sh):
        def lay(at, fields):
            n = 0
            for t in fields.values():
                at[n:n + t.numel()].copy_(t, non_blocking=True)
                n += t.numel()

        self.sh = sh
        self.station = NS(ref=None, put=lambda _seat, _l, k, fields: lay(sh.place(k), fields))

    def push(self, seat, l, there, fields):
        to = self.sh.blocks[{s: t for t, s in SEAT.items()}[int(seat)]][int(l)]
        for f, t in fields.items():
            to[f][int(there)].copy_(t, non_blocking=True)


class Partner:
    def __init__(self, path, tier):
        from flliper.srt import formhp_capture_gate as CG
        from flliper.srt.layers.moe import formhp_swap_engine as se

        self.sh, self.tier, self.rank, self.held, self.broken = Shared(path), tier, SEAT[tier] + 1, False, 0
        EF.current = lambda: NS(ops=NS(cpu_row_fields=lambda l: FIELDS[int(l)]))
        self.share = PC.SHARE["share"] = NS(flat=self.sh.ram, offs=self.sh.ram_offs(), base_ptr=lambda: int(self.sh.ram.data_ptr()), pinned=False, geometry_of=lambda l: ((GU[int(l)],), (DN[int(l)],)))
        CG.pinned_empty = lambda size, dtype, what="": torch.zeros(size, dtype=dtype)
        se.prepare(["cpu"], wait=True)
        assert se.staged_ring(torch.device("cpu"), PC.lane_ring_mib() << 20)
        self.jobs, submit, done, wait = {}, se.submit_async, se.async_done, se.async_wait

        def order(dev, host, ops, *a, **k):
            hd = submit(dev, host, ops, *a, **k)
            self.jobs[hd] = [(int(o["dst"]), int(o["width"])) for o in ops]
            return hd

        def ends(hd, well):
            """One that is to break has brought the first half of its fields."""
            if well and self.broken > 0 and self.jobs.get(hd):
                self.broken -= 1
                for at, nb in self.jobs[hd][len(self.jobs[hd]) // 2:]:
                    ctypes.memset(at, GONE, nb)
                self.jobs[hd] = None
            return bool(well) and self.jobs.get(hd, ()) is not None

        def asked(hd):
            got = None if self.held else done(hd)
            return got if got is None else ends(hd, got)

        se.submit_async, se.async_done, se.async_wait = order, asked, lambda hd: ends(hd, wait(hd))

    def new(self):
        from flliper.srt.layers.moe import formhp_bufswap_peer as BP
        from flliper.srt.layers.moe import formhp_swap_cascade as SC
        from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
        from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

        SC._lent_host_row = lambda _l, row: int(row) >= OWN           # (the plan of the start says it)
        T, S, R = self.sh.tables
        self.held, self.broken, self.round = False, 0, 0
        self.map = ExpertTierMap(torch.from_numpy(T.astype(np.uint8)), torch.from_numpy(S.astype(np.int16)), torch.from_numpy(R.copy()), device="cpu")
        blocks, here, self.lib = self.sh.blocks[self.tier], self.tier in (V1, V2), None
        deck = self.deck = OnCard.card = Deck()
        for name, fn in {"current_stream": deck.current, "Event": lambda **_k: Mark(deck), "stream": deck.on}.items():
            setattr(torch.cuda, name, fn)
        ing, io = self._arena(blocks, T, S) if here else (None, None)
        paths = Ways(self.sh)
        self.data = SC.PeerSwapData(NS(codec=None, bar=NS(paths=paths), stride=0, index=lambda *_a: {}), NS(blocks={l: NS(**b) for l, b in blocks.items()}), self.tier, SEAT[self.tier], self.map, arena_io=io)
        self.ctl = FC.PeerControl(FormhpExchangeV2(Wire(self.sh, self.rank), self.sh.geo, self.rank, dtype=torch.bfloat16), self.map, CELLS, data=self.data)
        self.ctl.round_fn = lambda: self.round
        if here:
            from flliper.srt.layers.moe.formhp_onecat_tier import OneCatCommitHooks

            self.ctl.commit_hooks = OneCatCommitHooks(self.data, NS(refresh_ids=lambda *_a: None), self.map, self.tier, log=lambda _s: None)
        self.share.pinned = False
        board, none = LN.LaneBoard(self.sh.board, 4, LANE, create=False), torch.zeros(8, dtype=torch.uint8)
        self.ld = BP.V100PayloadLoader(ing, board, SEAT[self.tier], none, stream=deck.loads, data=self.data) if here else BP.PeerBufferLoader(self.data, board, SEAT[self.tier], none, stream=deck.loads)
        self.ld.loader.rings[LN.RING_LANDING] = self.sh.part("places")
        self.lock = BP._PEER_LOCK
        return 0

    def _arena(self, blocks, T, S):
        from flliper.srt.layers.moe import formhp_arena_1cat as A1
        from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW

        write = self.__dict__.setdefault("_write_rows", RAW.write_rows)

        def write_rows(ing, *a):                                     # (the card's table of rows lies in the host's memory here)
            ing.dev, dev = torch.device("cpu"), ing.dev
            try:
                write(ing, *a)
            finally:
                ing.dev = dev

        RAW.make_codec, RAW.write_rows = (lambda *_a: NS(nbytes=STRIDE)), write_rows
        self.lib = self.deck.lib = Library(self.deck, blocks, T, S, self.tier)
        ing = RAW.V100RawIngest(self.lib, log=lambda _s: None)
        io = NS(ing=ing, stream=self.deck.loads, on_freed=None, form=None, landing_device=lambda _l: torch.device("cpu"))
        for name in ("discard", "_freed"):
            setattr(io, name, getattr(A1.OneCatArenaIO, name).__get__(io))
        return ing, io

    def boundary(self, r):
        self.round = self.ctl.serving_round = r
        with self.lock:
            return self.ctl.apply_pending()

    def layer(self, r, l):
        T, S = self.map.tier_of.numpy()[l], self.map.slot_of.numpy()[l]
        if self.lib is not None:                                     # (a V100's passes go by the table on the card: who stands in none of its rows is nobody there)
            S = self.lib.g2l[l].numpy()
        out = self.sh.seen[self.rank][r % DEEP][l]
        out[:] = 0
        for e in np.flatnonzero((T == self.tier) & (S >= 0)).tolist():
            out[e] = 1 if self.sh.sum_in(self.tier, l, int(S[e])) == SUM[l, e] else 2
        return int((T == self.tier).sum())

    def poll(self, to_the_end):
        lo = self.ld.loader
        while self.held != DEAF:
            if not self.held:
                self.deck.copies()
            with self.lock:
                self.ld.at_round()
            if not to_the_end or self.held or not lo.inflight and lo.next_seq > lo.board.head(lo.seat):
                return len(lo.inflight)
            time.sleep(2e-5)
        return 0

    def do(self, op, a, b):
        if op == NEW:                                                # (a switch of the partner's own process)
            os.environ["FLLIPER_FORMHP_PEER_RAM_LANE"] = str(int(a))
        if op == HOLD:
            self.held = int(a)
        elif op == LOCKED:
            self.share.pinned = bool(a)
        elif op == BREAK:
            self.broken = a
        else:
            return {NEW: self.new, BOUNDARY: lambda: self.boundary(a), LAYER: lambda: self.layer(a, b), POLL: lambda: self.poll(a)}[op]()
        return 0


def partner(path, tier, form="exl3"):
    """The process of a partner card: one word after the other from the host's process, each answered."""
    use(form)
    w = Shared(path).words[SEAT[tier]]
    torch.set_num_threads(1)
    up, me, n = os.getppid(), None, 0
    while True:
        if w[0] == w[4]:
            n += 1
            if n > 400:
                time.sleep(1e-4)
                if n % 1024 == 0 and os.getppid() != up:
                    return
            continue
        n = 0
        if w[1] == STOP:
            w[4] = w[0]
            return
        try:
            me = me or Partner(path, tier)
            got = me.do(int(w[1]), int(w[2]), int(w[3]))
            assert not me.deck.bad, "; ".join(me.deck.bad[:4])
            w[5] = got
        except BaseException:  # noqa: BLE001 -- said to the host's process, which names it
            with open(f"{path}.{tier}", "w") as fh:
                fh.write(traceback.format_exc())
            w[5] = -1
        w[4] = w[0]


class Partners:
    """The four processes, seen from the host's. They live as long as the module's tests: every world begins with :data:`NEW`."""

    def __init__(self, path):
        self.path, self.sh = str(path), Shared(path, make=True)
        ctx = multiprocessing.get_context(START)
        self.procs = {t: ctx.Process(target=partner, args=(self.path, t, use.form), daemon=True) for t in PARTNERS}
        for p in self.procs.values():
            p.start()

    def ask(self, t, op, a=0, b=0):
        w = self.sh.words[SEAT[t]]
        w[1], w[2], w[3] = op, a, b
        w[0] += 1

    def answer(self, t, seconds=240.0):
        w, n, end = self.sh.words[SEAT[t]], 0, time.monotonic() + seconds
        while w[4] != w[0]:
            n += 1
            if n > 400:
                time.sleep(5e-5)
                assert n % 1024 or self.procs[t].is_alive() and time.monotonic() < end, f"card {t}'s process does not answer"
        if w[5] < 0:
            with open(f"{self.path}.{t}") as fh:
                raise AssertionError(f"card {t}'s process:\n{fh.read()}")
        return int(w[5])

    def all(self, op, a=0, b=0):
        for t in PARTNERS:
            self.ask(t, op, a, b)
        return {t: self.answer(t) for t in PARTNERS}

    def close(self):
        for t in PARTNERS:
            if self.procs[t].is_alive():
                self.ask(t, STOP)
        for p in self.procs.values():
            p.join(20)


# ------------------------------------------------------------------------------------------------------------------------------------------ the 5090
class Hand(concurrent.futures.Executor):
    """The thread that issues the 5090's copies, turned by hand: a job is done when somebody waits for its end or the world comes past (not while it is ``held``)."""

    class Job(concurrent.futures.Future):
        def result(self, timeout=None):
            self.hand.until(self)
            return super().result(0)

        def exception(self, timeout=None):
            self.hand.until(self)
            return super().exception(0)

    def __init__(self):
        self.jobs, self.held = collections.deque(), False

    def submit(self, fn, /, *a, **k):
        f = Hand.Job()
        f.hand = self
        self.jobs.append((f, fn, a, k))
        return f

    def until(self, f):
        while not f.done():
            self.one()

    def one(self):
        f, fn, a, k = self.jobs.popleft()
        try:
            f.set_result(fn(*a, **k))
        except BaseException as exc:  # noqa: BLE001 -- the job's own, for whoever asks
            f.set_exception(exc)

    def run(self):
        while self.jobs and not self.held:
            self.one()


class Card(Streams):
    """The 5090: its lines, what its kernels' tables say, which of its rows have memory."""

    def __init__(self, sh, tables):
        super().__init__()
        self.sh, self.mapped, self.records = sh, CAP[H], Line(self, "the records")
        self.T, self.S, self.R = (np.array(x, np.int64) for x in tables)
        self.hand, self.under = Hand(), collections.deque()
        #: the swap engine's lanes, one for the stream of whoever orders, and its jobs: number -> (their end, the row whose copy was refused)
        self.lanes, self.jobs = {}, {}
        #: faults: so many copies into its rows are taken until one is refused; the engine stops in the middle of a plan behind so many copies
        self.refuses, self.engine_stops, self.plans = None, None, 0
        #: (layer, row) a refused copy was for; copies into rows of the 5090, and those of them that were done while a round that is launched had not come to an end
        self.broken, self.n_into, self.n_under = [], 0, 0
        self.base = {(l, f): (int(sh.part(f"{H}.{l}.{f}").data_ptr()), nb) for l in range(L) for f, (_p, _a, nb) in FIELDS[l].items()}

    # -- work
    def _row(self, at):
        """(layer, row) of the 5090 an address lies in, None = in none of them."""
        for (l, _f), (base, nb) in self.base.items():
            if base <= at < base + CAP[H] * nb:
                return l, (at - base) // nb
        return None

    def move(self, dst, src, n, _keep=None):
        for at, word in ((dst, "into"), (src, "out of")):
            lr = self._row(at)
            if lr is not None and lr[1] >= self.mapped:
                self.bad.append(f"a copy {word} row {lr[1]} of layer {lr[0]} of the 5090, whose memory is gone")
        ctypes.memmove(dst, src, n)
        if self._row(dst) is not None:
            self.n_into, self.n_under = self.n_into + 1, self.n_under + bool(self.rounds.q)

    def copy(self, dst, src):
        if self.refuses is not None and self._row(int(dst.data_ptr())) is not None:
            self.refuses -= 1
            if self.refuses < 0:
                self.refuses = None
                self.broken.append(self._row(int(dst.data_ptr())))
                raise RuntimeError("the card does not take this copy")
        a, b = (x.as_subclass(torch.Tensor) for x in (dst, src))
        assert a.is_contiguous() and b.is_contiguous() and a.numel() == b.numel()
        self.current().put("a copy", functools.partial(self.move, int(a.data_ptr()), int(b.data_ptr()), a.numel(), (a, b)))

    def plan(self, _dev, _host, ops, _what, **_k):
        """``formhp_swap_engine.submit_copies``: the whole plan onto the current stream, or a part of it and then None."""
        self.plans += 1
        n, stops = int(ops.shape[0]), self.engine_stops
        if stops is not None:
            n, self.engine_stops = min(n, stops), None
        for dst, src, w in zip(ops["dst"][:n].tolist(), ops["src"][:n].tolist(), ops["width"][:n].tolist()):
            self.current().put("a copy", functools.partial(self.move, dst, src, w))
        return None if stops is not None else True

    def lane(self, _dev, _host, ops, _what, stream=None, **_k):
        """``formhp_swap_engine.submit_async``: the plan onto a line of the engine's own, behind what the stream of whoever orders has been given. A copy the card does not take ends the job, and that is known at once; those in
        front of it still stand in the line."""
        line = self.lanes.get(stream)
        if line is None:
            line = self.lanes[stream] = Line(self, f"the engine's lane {len(self.lanes)}")
        line.wait_event(next(x for x in self.lines if x.cuda_stream == stream).record_event())
        broke = None
        for dst, src, w in zip(ops["dst"].tolist(), ops["src"].tolist(), ops["width"].tolist()):
            if self.refuses is not None and self._row(dst) is not None:
                self.refuses -= 1
                if self.refuses < 0:
                    self.refuses, broke = None, self._row(dst)
                    break
            line.put("a copy", functools.partial(self.move, dst, src, w))
        self.jobs[10_000 + len(self.jobs)] = line.record_event(), broke
        return 9_999 + len(self.jobs)

    def asked(self, hd):
        end, broke = self.jobs[hd]
        return False if broke is not None else True if end.done else None

    def waited(self, hd):
        """(``formhp_swap_wait``: of a job that has failed the copies that had begun are through when it comes back)"""
        end, broke = self.jobs[hd]
        end.synchronize()
        if broke is not None:
            self.broken.append(broke)
        return broke is None

    def more(self):
        if not self.hand.jobs:
            return False
        self.hand.one()
        return True

    def standing(self):
        """Rounds that are launched and not over."""
        while self.under and self.under[0][1].done:
            self.under.popleft()
        return len(self.under)


class Direct:
    """The 5090's way straight into a 3080's rows and out of them: a line of its own, behind what the rounds' line had been given when the job was ordered."""

    def __init__(self, card):
        self.card, self.line, self.jobs = card, Line(card, "the way from card to card"), {}

    def has_seat(self, seat):
        return int(seat) in (SEAT[P1], SEAT[P2])

    def cross_async(self, seat, items, _blocks, *, down):
        c, there = self.card, {s: t for t, s in SEAT.items()}[int(seat)]
        self.line.wait_stream(c.current())
        for l, _e, s, _l, d in np.asarray(items, np.int64).reshape(-1, 5).tolist():
            for f, (_p, _a, nb) in FIELDS[l].items():
                here, far = c.sh.blocks[H][l][f], c.sh.blocks[there][l][f]
                a, b = (far[d], here[s]) if down else (here[d], far[s])
                self.line.put("a copy", functools.partial(c.move, int(a.data_ptr()), int(b.data_ptr()), nb))
        self.jobs[len(self.jobs) + 1] = self.line.record_event()
        return len(self.jobs)

    def cross_note(self, *_a):
        return 1


class Rows:
    """The 5090's arena as the book of the lent rows asks it. What loses its memory loses its bytes, once the card is through with everything it was given."""

    def __init__(self, world):
        self.w, self.rows_on, self.slots_boot, self.k_max, self.tensors = world, OWN + LENT, OWN, OWN + LENT, []

    def rows_of(self, _l, k):
        return int(k)

    def mapped_rows(self, _l):
        return self.rows_on

    def set_k_cap(self, _k):
        pass

    def set_rows(self, k):
        from flliper.srt.layers.moe import formhp_ram_refill as RF

        w, k = self.w, int(k)
        if k < self.rows_on:
            assert RF.copies_out(30.0)
            for x in w.card.lines:
                x.synchronize()
            T, S = np.asarray(w.tabs.tier_of), np.asarray(w.tabs.slot_of)
            if ((T == H) & (S >= k)).any() or ((w.card.T == H) & (w.card.S >= k)).any():
                w.bad.append(f"rows {k} and up lose their memory under an expert")
        for l in range(L):
            for r in range(min(k, self.rows_on), max(k, self.rows_on)):
                w.sh.put(H, l, r, GONE)
        self.rows_on = w.card.mapped = k
        return 0


class Store:
    """The RAM's rows as the driver knows them, with the window a write into one opens."""

    def __init__(self, sh, blocks):
        self.host, self.open, self.bar = NS(blocks=blocks), {l: set() for l in range(L)}, None
        self.mover = NS(device=None, convert_label="", d2h_pinned=0, d2h_pageable=0, d2h_calls=0)
        self.cpu = {l: [NS(gu=sh.ram_row(l, r)[:GU[l]], down=sh.ram_row(l, r)[GU[l]:], sg=1.0, su=1.0, sd=1.0) for r in range(RAM_ROWS)] for l in range(L)}

    def open_rows(self, l):
        return self.open[int(l)]

    def _row_seq_open(self, keys):
        for l, r in keys:
            self.open[int(l)].add(int(r))

    def write_cpu_finish(self, l, r, _scales):
        self.open[int(l)].discard(int(r))


def start_tables(seed=0):
    """Who lives where at the start: by lot. The lent rows' experts have their standbys in RAM, behind everybody who is at home there."""
    rng = np.random.default_rng(seed)
    T, S, R = np.full((L, E), C), np.full((L, E), -1), np.full((L, E), -1)
    for l in range(L):
        ids, at = rng.permutation(E), 0
        for t in CARDS:
            who = ids[at:at + HOLDS[t]]
            at += HOLDS[t]
            rows = np.arange(who.size)
            if t == H:                                               # (the buffer row is one of its own)
                rows = np.where(rows < OWN - 1, rows, rows + 1)
            T[l, who], S[l, who] = t, rows
        R[l, ids[at:]] = np.arange(IN_RAM)
    return T, S, R


class Server:
    """``order``: what the lines do at a halt. ``ahead``: how many rounds may stand on the card when the next one is launched. ``late``: a switch goes out in the round that loaded it (a model that waits for every
    round), else at the next boundary."""

    HALTS = ("before the tick", "behind the tick", "behind the launch", "behind the scan", "behind the late look")

    def __init__(self, mp, cards, *, order="copies first", ahead=2, late=True, seed=0):
        from flliper.srt import formhp_chunk_fit as CF
        from flliper.srt import formhp_devorder as DO
        from flliper.srt import formhp_graph_window as GW
        from flliper.srt import formhp_lend_rows as LR
        from flliper.srt import formhp_table_gate as TG
        from flliper.srt.layers.moe import formhp_bufswap_exec as BX
        from flliper.srt.layers.moe import formhp_promo as PM
        from flliper.srt.layers.moe import formhp_ram_refill as RF
        from flliper.srt.layers.moe import formhp_swap_cascade as SC
        from flliper.srt.layers.moe import formhp_swap_engine as se
        from flliper.srt.layers.moe.expert_heat_migration import tier_class_table
        from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
        from flliper.srt.layers.moe.formhp_swaps import TierTables
        from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

        self.mp, self.cards, self.sh, self.order, self.ahead, self.late, self.blind = mp, cards, cards.sh, order, ahead, late, False
        self.used = 0                                                # (the last round whose result the host has taken over)
        self.rng, self.watch, self.n, self.said, self.TG, self.BX, self.LR, self.RF = np.random.default_rng(seed), [], 0, collections.Counter(), TG, BX, LR, RF
        for k, v in {"FLLIPER_FORMHP": "1", PM.TRACE_ENV: "0", PM.RULE_ENV: "looks", "FLLIPER_FORMHP_BUFSWAP_GAIN_GATE": "0", "FLLIPER_FORMHP_BUFSWAP_TAKE_MS": "0"}.items():
            mp.setenv(k, v)
        for k, v in list(BX.STATS.items()):
            BX.STATS[k] = type(v)() if isinstance(v, (int, float)) else v
        mp.setattr(CF, "saturating_model", lambda: True)
        mp.setattr(GW, "tick_beside", lambda: late)
        form = _With(EF.current(), ops=NS(cpu_row_fields=lambda l: FIELDS[int(l)]))
        mp.setattr(EF, "current", lambda: form)
        # -- the bytes
        T, S, R = start_tables(seed)
        sh = self.sh
        sh.ram[:] = NEVER
        for part in sh.at:
            if part.count(".") == 2:
                sh.part(part)[:] = NEVER
        for l in range(L):
            for e in range(E):
                sh.put(int(T[l, e]), l, int(R[l, e] if T[l, e] == C else S[l, e]), (l, e))
        sh.seen[:], sh.tables[:] = 0, np.stack([T, S, R])
        # -- the 5090
        card = self.card = OnCard.card = Card(sh, (T, S, R))
        self.bad = card.bad
        cuda = NS(is_available=lambda: True, current_stream=card.current, Event=lambda **_k: Mark(card), Stream=lambda device=None, **_k: Line(card), stream=card.on)
        for name in ("current_stream", "Event", "Stream", "stream"):
            mp.setattr(torch.cuda, name, getattr(cuda, name))
        mp.setattr(SC, "torch", _With(torch, cuda=cuda))
        mp.setattr(DO, "own_stream", lambda _dev, priority="default": card.records)
        mp.setattr(se, "submit_copies", card.plan)
        mp.setattr(se, "submit_async", card.lane)
        mp.setattr(RF, "OPEN", set())
        mp.setitem(RF._COPIER, "pool", card.hand)
        try:                                                         # (RAM rows no process registered: every second one)
            from flliper.srt.layers.moe import formhp_ram_far as FAR
        except ImportError:
            FAR = None
        if FAR is not None:
            ram0 = int(sh.ram.data_ptr())
            far = FAR.Far(lambda at: ((int(at) - ram0) // STRIDE) % 2 == 0,  # noqa: B023
                           make=lambda n: NS(t=torch.zeros(int(n), dtype=torch.uint8), pinned=True), move=lambda to, frm, n: ctypes.memmove(to, frm, n))
            far._pool = card.hand
            mp.setitem(FAR._MINE, "far", far)
        blocks = {l: NS(**{f: t.as_subclass(OnCard) for f, t in sh.blocks[H][l].items()}) for l in range(L)}
        mp.setitem(PC.SHARE, "share", NS(flat=sh.ram, offs=sh.ram_offs(), base_ptr=lambda: int(sh.ram.data_ptr()), pinned=True))
        # -- the driver, its control, its exchange
        tabs = self.tabs = TierTables(T.astype(np.uint8), S.astype(np.int16), R.astype(np.int32))
        s = SC.CascadeSettings.from_env()
        self.ex = SC.CascadeExecutor(tabs, s.executor_config(s.class_pairs(), tier_class=tier_class_table(4, ranks=(0, 0, 1, 2))), s, top_k=K)
        self.live = ExpertTierMap(torch.from_numpy(T.astype(np.uint8)), torch.from_numpy(S.astype(np.int16)), torch.from_numpy(R.astype(np.int32)), device="cpu")
        self.host = NS(next_layer=0, round_no=1, replay_done_event=None)
        sh.board[:] = 0
        self.board = LN.LaneBoard(sh.board, 4, LANE, create=True)
        self.ctl = FC.HostControl(FormhpExchangeV2(Wire(sh, 0, card.current), sh.geo, 0, dtype=torch.bfloat16), CELLS)
        self.ctl.lazy_seats = self.ctl.member_seats = frozenset((SEAT[V1], SEAT[V2]))
        self.ctl.round_fn = lambda: self.host.round_no
        self.ctl.attach_map(self.live)
        TG.install(self.ctl, lambda: self.host.round_no)
        cards.all(NEW, int(os.environ.get("FLLIPER_FORMHP_PEER_RAM_LANE", "0")))
        way, self.ring_line = Direct(card), Line(card, "the ring's stream")
        for name, fn in {"async_done": lambda hd: card.asked(hd) if hd in card.jobs else True if way.jobs[hd].done else None, "async_wait": lambda hd: card.waited(hd) if hd in card.jobs else way.jobs[hd].synchronize() or True, "async_info": lambda _hd: {}, "async_release": lambda _hd: None}.items():
            mp.setattr(se, name, fn)
        mb = NS(slots=64, codec=NS(nbytes=64), xfer=collections.Counter(), bar=way, vlanes={}, n_seats=4, path="")
        self.store = Store(sh, blocks)
        d = self.d = SC.CascadeSwapDriver(self.ex, self.host, self.ctl, self.live, mb, self.store, seat_of_tier=dict(SEAT), settings=s, device=None)
        d.live_map = NS(tier_of=NS(device=NS(type="cuda")))
        mp.setattr(SC, "apply_cells", self._edit)
        mp.setattr(SC, "tier_map_digest", lambda _m, **_k: FC.tier_map_digest(self.live))
        for l in range(L):
            for t in PARTNERS:
                d._caps[(l, t)] = CAP[t]
        d.external_seats, d.v100_buffer_rows, d.holder = frozenset((SEAT[V1], SEAT[V2])), (V1, V2), {}
        chain = NS(t3080=(P1, P2), v100=())
        mp.setattr(SC.CascadeSwapDriver, "lend_chain", lambda _d, drv_order=True: chain)
        mp.setattr(SC.CascadeSwapDriver, "central_chain", lambda _d: chain)
        no_record = NS(lease=lambda ks: [None] * len(ks), hold=lambda *_a: None)
        self.bx = d._bufswap = BX.BufSwapHost(d, self.board, {LN.RING_MARLIN: no_record, LN.RING_ONECAT: None}, v100_tiers=None, host_land=self._record, v100_ring=LN.RING_MARLIN)
        self.bx.probe_rows = 0
        rf = self.bx.__dict__["_ram_rf"] = RF.RamRefill(d, read=lambda l, e, row: self._checkpoint(l, e, row), out=RF.CardOut(d))
        rf.pool = card.hand
        # -- the lent rows, their experts' standbys in the RAM's last rows
        self.arena = Rows(self)
        x = self.lend = LR.LendRows(self.arena)
        x.k_boot, x._boot_rows = OWN, {}
        mp.setattr(LR.LendRows, "_book", lambda _x: None)
        mp.setitem(LR._INSTALLED, "lend", x)
        d.slot_bound = lambda l: x.bound(l)
        for l in range(L):
            for i, e in enumerate(np.flatnonzero((T[l] == H) & (S[l] >= OWN)).tolist()):
                r = IN_RAM + i
                sh.put(C, l, r, (l, e))
                d.holder.setdefault(l, {})[r] = e
                x.standby.setdefault(l, {})[e], x.lent_row.setdefault(l, {})[e] = (C, r), int(S[l, e])

    # -- what the driver's calls end in
    def _record(self, l, e, r):
        """A record of the ring onto the 5090 (an expert of a V100, which has no way to the 5090 here): behind what the rounds' line has been given, as ``land_records`` does it."""
        self.said["records of the ring"] += 1
        line, row = self.ring_line, torch.from_numpy(bytes_of(l, e))
        line.wait_stream(self.card.current())
        at = 0
        with self.card.on(line):
            try:
                for f, (_p, _a, nb) in FIELDS[int(l)].items():
                    self.d.store.host.blocks[int(l)].__dict__[f][int(r)].copy_(row[at:at + nb])
                    at += nb
            except RuntimeError:                                              # (the fields in front of it are waited for before anybody hears of it: ``form_land_rows``)
                line.synchronize()
                raise
        return line.record_event()

    def _checkpoint(self, l, e, row):
        self.said["read from the checkpoint"] += 1
        b = torch.from_numpy(bytes_of(l, e))
        row.gu.copy_(b[:GU[l]]), row.down.copy_(b[GU[l]:])

    def _edit(self, _map, cells, non_blocking=False):
        """The switch's own table edit: the host's books now, the tables the 5090's kernels read where it stands in the line."""
        cells = np.asarray(cells, np.int64).reshape(-1, 5).copy()
        FC.apply_cells(self.live, cells.astype(np.int32))

        def on_card():
            for l, e, t, s, r in cells.tolist():
                self.card.T[l, e], self.card.S[l, e], self.card.R[l, e] = t, s, r

        self.card.current().put("the tables", on_card)

    # -- a round on the cards
    def _begin(self, r):
        self.cards.all(BOUNDARY, r)

    def _layer(self, r, l):
        for t in PARTNERS:
            self.cards.ask(t, LAYER, r, l)
        out, c = self.sh.seen[0][r % DEEP][l], self.card
        out[:] = 0
        for e in range(E):
            t = int(c.T[l, e])
            if t in (H, C):
                row = int(c.S[l, e] if t == H else c.R[l, e])
                out[e] = 1 if self.sh.sum_in(t, l, row) == SUM[l, e] else 2
                if out[e] == 2:
                    self.bad.append(f"round {r} layer {l} expert {e}: row {row} of {'the 5090' if t == H else 'the RAM'} does not hold his bytes")
        for t in PARTNERS:
            self.cards.answer(t)
        seen = self.sh.seen[:, r % DEEP, l]
        for e in np.flatnonzero((seen > 0).sum(0) != 1).tolist():
            self.bad.append(f"round {r} layer {l} expert {e}: computed by {[CARDS[i] for i in np.flatnonzero(seen[:, e])] or 'nobody'}")
        for i, e in zip(*np.nonzero(seen[1:] == 2)):
            self.bad.append(f"round {r} layer {l} expert {e}: his row on card {PARTNERS[i]} does not hold his bytes")
        self.said["layers read"] += 1

    def launch(self):
        r, q = self.host.round_no, self.card.rounds
        q.put(f"round {r}", functools.partial(self._begin, r))
        for l in range(L):
            q.put(f"round {r}, layer {l}", functools.partial(self._layer, r, l))
        over = q.record_event()
        res = NS(round=r)
        self.TG.launched(res)
        self.card.under.append((res, over))
        self.host.round_no, self.host.replay_done_event = r + 1, over

    # -- the server's loop
    def halt(self, where):
        for x in [x for x in self.watch if x.where in (where, "") and x.when()]:
            self.watch.remove(x)
            x.fn()
        if self.order == "copies first":
            self.card.hand.run()
            self.cards.all(POLL, 1)
            self.card.copies()
        elif self.order == "rounds first":
            self.card.hand.run()
            while self.card.step(self.card.rounds) or self.card.rounds.q and self.card.step(self.card.records):
                pass
            if where == "before the tick" and self.n % 3 == 0:                 # (once in a while they have to come)
                self.cards.all(POLL, 1)
                self.card.copies()
        else:
            if self.rng.random() < 0.7:
                self.card.hand.run()
            for t in PARTNERS:
                if self.rng.random() < 0.5:
                    self.cards.ask(t, POLL, int(self.rng.integers(2)))
                    self.cards.answer(t)
            for _ in range(int(self.rng.integers(0, 40))):
                line = self.card.rounds if self.rng.random() < 0.15 else self.card.lines[int(self.rng.integers(1, len(self.card.lines)))]
                self.card.step(line)

    def once(self, where, when, fn):
        """``fn`` once, in front of what the lines do at the halt ``where`` ("" = at any), the first time ``when()`` is true there."""
        self.watch.append(NS(where=where, when=when, fn=fn))

    def round(self, asked):
        """One decode round as the scheduler drives it. ``asked`` [L, E] = how often every expert was looked up."""
        while self.card.standing() >= self.ahead:
            res, over = self.card.under[0]
            over.synchronize()
            self.ctl.verify(block=False)
            self.TG.accept(res)
            self.used = res.round
        self.halt("before the tick")
        self.d.tick_deferred()
        self.halt("behind the tick")
        self.launch()
        self.halt("behind the launch")
        self.ex._take_windows = 1
        self.ex.observe_rows(np.asarray(asked, np.float64))
        self.d.after_launch()
        self.halt("behind the scan")
        if self.late:
            self.d.late_switch(0.0, None)
            self.halt("behind the late look")
        self.n += 1
        self.look()

    def run(self, asked, rounds):
        for i in range(rounds):
            self.round(asked(i))
        return self

    def idle(self):
        """The step the driver takes while a prompt waits: nothing is launched, what stands on the cards runs out, and a partner that has nothing to compute looks at its inbox."""
        self.d.idle_tick(running=False, safe=True)
        self.halt("in an idle step")
        for _ in range(3):
            self.card.step(self.card.rounds)
        if not self.card.rounds.q:
            self.cards.all(BOUNDARY, self.host.round_no)

    def pass_(self):
        """A prompt's pass: no replay, no scan."""
        self.bx._in_prefill = lambda: True
        self.d.tick()
        self.halt("behind the tick")
        self.launch()
        self.halt("behind the launch")
        del self.bx._in_prefill

    # -- out of a V100
    def one_on(self, tiers=(V1, V2), but=()):
        """(layer, expert) of somebody at home on one of these cards whom nothing of the exchange has in hand, or None."""
        rf, busy = self.bx.__dict__["_ram_rf"], self.bx.busy()
        taken = {(k[0], int(x[0])) for k, x in rf.run.items()} | {(k[0], int(e)) for k, e in rf.done.items()} | {(l, e) for l, es in busy.items() for e in es} | set(but)
        T = np.asarray(self.tabs.tier_of)
        return next(((int(l), int(e)) for l, e in zip(*np.nonzero(np.isin(T, tiers))) if (l, e) not in taken), None)

    def order_out(self, way, l, e):
        """A V100 is told to copy the expert out of his row, as the exchange tells it, and the exchange has dropped the group: what is left of it holds the rows it writes into until the card has answered. -> ([(seat, command)],
        the bytes that come)"""
        from flliper.srt.layers.moe import formhp_card_push as PUSH
        from flliper.srt.layers.moe import formhp_card_station as ST

        t, row, b, sh = int(np.asarray(self.tabs.tier_of)[l, e]), int(np.asarray(self.tabs.slot_of)[l, e]), self.board, self.sh
        seat, rest = SEAT[t], self.BX._Flight(gid=0, moves=[], t0=time.monotonic())
        if way in ("the RAM", "the RAM, registered"):
            cmds, came = [(seat, LN.RING_RAM_OUT, row, int(sh.ram_offs()[l, RAM_ROWS, 0]), GU[l])], lambda: zlib.crc32(sh.ram_row(l, RAM_ROWS).numpy())
        elif way == "a landing place":
            cmds, came = [(seat, LN.RING_LANDING, row, 0, GU[l] + DN[l])], lambda: zlib.crc32(sh.place(0)[:GU[l] + DN[l]].numpy())
        elif way == "a landing area":
            cmds, came = [(seat, LN.RING_STATION_GIVE, row, ST.pack(seat, 1, raw=True), 0)], lambda: zlib.crc32(sh.place(1)[:GU[l] + DN[l]].numpy())
        else:
            p, there = next((p, r) for p in (P1, P2) for r in self.d._spares(l, p, set()) if r not in self.bx.reserved().get((p, l), ()))
            take, out = b.next_seq(SEAT[p]), b.next_seq(seat)
            cmds, came = [(SEAT[p], LN.RING_P2P_TAKE, there, PUSH.pack(seat, row, out), 0), (seat, LN.RING_P2P_OUT, row, PUSH.pack(SEAT[p], there, take), 0)], lambda: sh.sum_in(p, l, there)
            rest.rows.append((p, l, there))
        got = []
        for to, ring, r, off, n in cmds:
            got.append((to, b.post(to, [(l, e, r, ring, off, n, 0)])[0]))
            rest.loads.append(self.BX._Load("peer", seat=to, seq=got[-1][1], ring_id=ring, key=(l, e)))
        self.bx.flights.append(rest)
        return got, came

    def goes_another_way(self, l, e):
        """Another group of the exchange takes him off his card, into the RAM, where a copy of his lies: a switch without a copy."""
        t, row, rf = int(np.asarray(self.tabs.tier_of)[l, e]), int(np.asarray(self.tabs.slot_of)[l, e]), self.bx.__dict__["_ram_rf"]
        used = set(self.bx.reserved().get((C, l), ())) | {x[1] for k, x in rf.run.items() if k[0] == l} | self.store.open_rows(l)
        used |= {int(m[i + 1]) for f in self.bx.flights + self.bx.switched + list(getattr(self.bx, "leaving", ())) for m in f.moves for i in (2, 4) if int(m[0]) == l and int(m[i]) == C}
        r = next(r for r in self.d._spares(l, C, set()) if r not in used)
        self.sh.put(C, l, r, (l, e))
        self.d.holder.setdefault(l, {})[r] = e
        self.bx.flights.append(self.bx._leave([(l, e, t, row, C, r)]))

    # -- whoever takes rows
    def prompt(self):
        """A prompt: the lent rows go back, whatever is under way there, its passes run, the rows are lent again."""
        got = self.LR.before_prefill(self.d, wait_s=120.0, poll=self.idle)
        assert got == "back_done" and self.arena.rows_on == OWN, (got, self.arena.rows_on)
        self.pass_(), self.pass_()
        self.lend.grow(LENT, "a decode")
        assert self.arena.rows_on == OWN + LENT

    def kv_grows(self, asked, keep=1):
        """The K/V grows beside the rounds: a step a round, until the levels above ``keep`` are gone."""
        for i in range(200):
            got = self.LR._back_step(self.lend, self.d, keep, "the K/V grows")
            if got == "done":
                assert self.arena.rows_on == OWN + keep
                return i
            assert not got.startswith("refused"), (got, self.lend.disabled)
            self.round(asked)
        raise AssertionError("the levels do not come back")

    def _nobodys(self):
        """Every row of a card that no table names: its new owner writes there at once. (A 3080's row that is the home of somebody in a lent row is none: the card's own book has him there, ``formhp_pd_room.Card.busy``.)"""
        T, S, kept = np.asarray(self.tabs.tier_of), np.asarray(self.tabs.slot_of), self.lend.standby_rows()
        self.card.rounds.synchronize()
        for t in CARDS:
            for l in range(L):
                for r in set(range(CAP[t] if t != H else self.arena.rows_on)) - set(S[l][T[l] == t].tolist()) - kept.get((t, l), set()):
                    self.sh.put(t, l, r, GONE)
                    self.said["rows somebody else has written"] += 1

    def pf2b(self, asked):
        """A place swap: the exchange holds still, the rounds go on until nothing of it is under way, and every row nobody lives in is written over."""
        self.bx.hold_for_pf2b(True, "a place swap")
        for _ in range(200):
            if self.bx.idle_for_pf2b() and self.d.job is None:
                break
            self.round(asked)
        assert self.bx.idle_for_pf2b() and self.d.job is None
        self._nobodys()
        self.bx.hold_for_pf2b(False)

    def pipeline(self):
        """A prompt through all cards: the exchange is brought to rest between two rounds, the cards' empty rows take whoever has to make room."""
        from flliper.srt import formhp_pd_room as RM

        tick, d = self.d.idle_tick, self.d

        def step(**k):
            tick(**k)
            d.idle_tick = tick
            try:
                self.idle()
            finally:
                d.idle_tick = step

        d.idle_tick = step
        try:
            why, _ms = RM.host_rest(d, 120.0)
        finally:
            del d.idle_tick
        assert why == "", why
        self._nobodys()
        self.pass_()
        self.bx.hold_for_pf2b(False)

    def quiet(self, rounds=12):
        """Nothing new begins, what is under way comes to its end; then every table and every row is looked at."""
        self.bx._xchg_measure_hold = lambda: True
        self.order = "copies first"
        for _ in range(rounds):
            self.card.rounds.synchronize()
            self.cards.all(POLL, 1)
            self.round(np.zeros((L, E)))
        for x in self.card.lines:
            x.synchronize()
        self.cards.all(BOUNDARY, self.host.round_no)
        assert not self.bx.flights and not self.bx.switched and self.d.job is None, (self.bx.flights, self.bx.switched, self.d.job)
        for a, b in ((self.card.T, self.tabs.tier_of), (self.card.S, self.tabs.slot_of), (self.card.R, self.tabs.cpu_row)):
            assert np.array_equal(a, np.asarray(b).astype(np.int64))
        self.look()

    def look(self):
        """The host's own books, once a round."""
        assert not self.bad, "\n".join(self.bad[:6])
        assert self.d.disabled is None, self.d.disabled
        T, S, R = (np.asarray(x).astype(np.int64) for x in (self.tabs.tier_of, self.tabs.slot_of, self.tabs.cpu_row))
        for l in range(L):
            for t in CARDS + (C,):
                rows = (R if t == C else S)[l][T[l] == t]
                assert len(set(rows.tolist())) == rows.size and (rows >= 0).all(), f"layer {l}, card {t}: two experts in one row, or one in none: {sorted(rows.tolist())}"
            for e, (t, r) in self.lend.standby.get(l, {}).items() if not self.blind else ():
                if t == C and not self.at_home(l, e, r):                       # (somebody has taken it, and the RAM's book says so: nobody goes back there)
                    continue
                assert self.sh.sum_in(t, l, r) == SUM[l, e], f"layer {l} expert {e}: his standby, row {r} of {'the RAM' if t == C else t}, does not hold his bytes"

    def at_home(self, l, e, r):
        """The RAM's book: row ``r`` holds the bytes of ``e``."""
        return self.d.holder.get(l, {}).get(r) == e and r not in self.store.open_rows(l)

    def take_home(self, l, e):
        """Somebody takes the RAM row ``e`` would go back to, as whoever writes RAM rows does it: the book's word goes first, the row is open while he writes, then it is somebody else's."""
        r = self.lend.standby[l][e][1]
        self.d.holder[l].pop(r)
        self.store._row_seq_open(((l, r),))
        self.sh.put(C, l, r, GONE)
        return r

    def nobody_in(self, l, r):
        """No table of any rank names row ``r`` of the 5090's layer ``l``."""
        return not ((np.asarray(self.tabs.tier_of)[l] == H) & (np.asarray(self.tabs.slot_of)[l] == r)).any() and not ((self.card.T[l] == H) & (self.card.S[l] == r)).any()


class _With:
    """A module with some of its names replaced."""

    def __init__(self, mod, **names):
        self.__dict__.update(names, _mod=mod)

    def __getattr__(self, name):
        return getattr(self._mod, name)


#: the ways an expert is copied out of a V100's row on its loader's stream
WAYS_OUT = ("the RAM", "the RAM, registered", "a landing place", "a landing area", "another card")


def asked(rng, topic, n=8, others=1):
    """A round's lookups: ``n`` of the topic's experts a layer, now and then somebody else."""
    R = np.zeros((L, E))
    for l in range(L):
        R[l, rng.choice(topic, min(n, len(topic)), replace=False)] = 1.0
        R[l, rng.integers(0, E, others)] += 1.0
    return R
