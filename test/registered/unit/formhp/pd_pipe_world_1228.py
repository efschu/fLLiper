# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the pipeline as a whole on the CPU: five real processes. The host is the toy server of the keep test (a real request, the real tree, prompt, decode, next question); every partner card is a process of its own
that serves stages (``formhp_pd_stage.Service``) with the small DeepSeek-V4.1 (``deepseek_v41_stage.Stage``) and experts of its own supply. Between them lies a file every process maps.

What is played is the memory of a card, and it is played hard: a place that is given back is spoilt at once, by its card's own hand, and whoever writes into one that is not his leaves a mark that is found
(:meth:`Lane.whole`). ``Script`` = what goes wrong, where and when; it is read anew for every prompt, by every process.

Not a test file: ``test_formhp_pd_pipe_1228`` is."""

import contextlib
import gc
import json
import mmap
import os
import random
import sys
import time
from typing import NamedTuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from torch.multiprocessing.reductions import StorageWeakRef  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes  # noqa: E402
from torch.utils._pytree import tree_leaves  # noqa: E402

from flliper.srt import formhp_pd_stage as S  # noqa: E402
from flliper.srt.formhp_pd_plan import Plan, Segment  # noqa: E402

#: like the checkpoint: two window blocks, three sources with readers behind them, the last source; the blocks above it read a prompt's end alone. Engram rows in front of a window block and of a source
SHAPE = dict(layers=15, ratios=(0, 0) + (2,) * 9 + (1,) * 4, kv_sources=(2, 5, 8, 11), index_sources=(2, 5, 8, 11, 13), candidate_layer=11)
LAST, BLOCKS, BACK, RANGE = 11, (1, 8), 8, 16
#: who computes the lower blocks. The leader's cut in small: every source with its search, both Engram blocks and the prompt's end at home, readers on four cards, V100s 3 and 4 with one block each
CUT = "00031042000"
#: ... and the one for two places a card: from V100 to V100 and from 3080 to 3080, home behind each pair (``cut_in`` sets which one holds)
TWICE = "00034012000"
HEAD, PLACE, LIVES = 8192, 6 << 20, 0x5A
#: a lane's words: the piece that lies there + 1; the last prompt that was dropped; who has the place (the prompt whose room it is, 0 = experts live there); copies into it that are under way
HOLDS, DROP, ROOM, UNDER = 0, 1, 2, 3


def cut_of(owner=None):
    out = []
    for b, r in enumerate(int(o) for o in owner or CUT):
        if out and out[-1].rank == r:
            out[-1] = Segment(r, out[-1].first, b + 1)
        else:
            out.append(Segment(r, b, b + 1))
    return tuple(out)


def cut_in(owner):
    """-> the one that has held until now."""
    global CUT
    was, CUT = CUT, owner
    return was


def plan_of(owner=None, width=64):
    return Plan(cut_of(owner), width, 0.0, {})


class Packet(NamedTuple):
    piece: int
    segment: int
    first: int
    n: int
    tail: int
    parts: tuple


class Dropped(RuntimeError):
    """(``formhp_pd_link.LinkDropped`` where there is one.)"""


def _dropped():
    try:
        from flliper.srt.formhp_pd_link import LinkDropped
        return LinkDropped
    except ImportError:
        return Dropped


# ---- the memory between the cards -----------------------------------------------------------------------------------------------------------------------
class Lane:
    """The file: of every segment one place, in the memory of the card that computes it, and its words; behind them as many again, for a card that is asked for two (:meth:`places`)."""

    def __init__(self, path, segments=0):
        self.path = str(path)
        if segments:
            with open(self.path, "wb") as f:
                f.truncate((2 * segments + 1) * (HEAD + PLACE))
        with open(self.path, "r+b") as f:
            self.m = mmap.mmap(f.fileno(), 0)
        a = np.frombuffer(self.m, np.uint8)
        k = len(a) // (HEAD + PLACE)
        part = [a[s * (HEAD + PLACE): (s + 1) * (HEAD + PLACE)] for s in range(k)]
        self.words, self.names, self.at = [p[:512].view(np.int64) for p in part], [p[512:HEAD] for p in part], [p[HEAD:] for p in part]
        if segments:
            for p in self.at:
                p[:] = LIVES

    def places(self, segment, n):
        """The numbers of the segment's ``n`` places."""
        return [segment + i * (len(self.at) // 2) for i in range(n)]

    def whole(self):
        """[places whose place memory somebody has written into since its card has given it back]"""
        return [s for s, p in enumerate(self.at) if int(self.words[s][ROOM]) == 0 and not bool((p == LIVES).all())]


class Script:
    """What goes wrong: the file holds [[where, rank, prompt, which, what, seconds], ..]; rank, prompt and which may be null = any."""

    def __init__(self, path, rank, slow=0.0, seed=0):
        self.path, self.rank, self.slow, self.rng, self.lines, self.prompt = str(path), int(rank), slow, random.Random(1000 * seed + rank), [], 0

    def read(self, prompt):
        self.prompt = int(prompt)
        try:
            with open(self.path) as f:
                self.lines = json.load(f)
        except FileNotFoundError:
            self.lines = []

    def says(self, where):
        """Is there a line for this card and prompt? (Of what is not a delay and no error.)"""
        return any(w == where and r in (None, self.rank) and p in (None, self.prompt) for w, r, p, _k, _what, _s in self.lines)

    def happens(self, where, which=None):
        if self.slow:
            time.sleep(self.slow * self.rng.random())
        for w, r, p, k, what, seconds in self.lines:
            if w != where or any(a is not None and b is not None and a != b for a, b in ((r, self.rank), (p, self.prompt), (k, which))):
                continue
            if what == "sleep":
                time.sleep(seconds)
            elif what == "meet":
                self.meet({line[1] for line in self.lines if line[4] == "meet"}, seconds)
            elif what == "die":
                os._exit(7)
            elif what == "no room":
                raise S.StageRefused("the experts have it")
            elif what == "oom":
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
            else:
                raise RuntimeError(what)

    def meet(self, ranks, seconds):
        """Stays here until every card of ``ranks`` has come to its own line of this prompt: they are in the middle of something at one time, however fast each of them is."""
        def here(r):
            return f"{self.path}.met-{self.prompt}-{r}"

        open(here(self.rank), "w").close()
        until = time.monotonic() + seconds
        while missing := sorted(r for r in ranks if not os.path.exists(here(r))):
            if time.monotonic() > until:
                raise RuntimeError(f"cards {missing} have not come within {seconds:.0f} s")
            time.sleep(1e-3)


class Link:
    """One end of a lane, as ``formhp_pd_link.Link`` is described; every copy is through when its call comes back. ``fetched`` = the segment behind it is the host's: that card has no place of its own for what comes, the
    piece stands where it was computed until the host has it."""

    def __init__(self, lane, s, prompt, script, fetched=False):
        self.lane, self.s, self.w, self.prompt, self.script, self.why, self.fetched = lane, int(s), lane.words[s], int(prompt), script, "", fetched

    def _until(self, true, seconds, what):
        t0 = time.monotonic()
        while not true():
            if self.why or int(self.w[DROP]) >= self.prompt:
                raise _dropped()(self.why or "by the other side")
            if time.monotonic() - t0 > seconds:
                raise TimeoutError(what)
            time.sleep(1e-4)

    def put(self, p, parts, after=None, seconds=30.0):
        assert int(p.segment) == self.s, (p, self.s)
        assert tuple(p.parts) == S.shapes(parts), "the packet says something else than what comes"
        self._until(lambda: int(self.w[ROOM]) == self.prompt and int(self.w[HOLDS]) == 0, seconds, f"no place for piece {p.piece} in front of segment {self.s}")
        self.w[UNDER] += 1
        try:
            at, to, head = 0, self.lane.at[self.s], []
            for name, t in parts.items():
                raw = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
                assert at + len(raw) <= PLACE, f"piece {p.piece} does not fit"
                half = len(raw) // 2
                to[at: at + half] = raw[:half]
                self.script.happens("copy", p.piece)          # (a copy takes its time)
                to[at + half: at + len(raw)] = raw[half:]
                head.append((name, [int(x) for x in t.shape], str(t.dtype).replace("torch.", ""), at))
                at += len(raw) + -len(raw) % 64
            text = json.dumps([[int(x) for x in p[:5]], head]).encode() + b"\0"
            assert len(text) <= HEAD - 512
            self.lane.names[self.s][: len(text)] = np.frombuffer(text, np.uint8)
            self.w[HOLDS] = int(p.piece) + 1
        finally:
            self.w[UNDER] -= 1
        if self.fetched:
            self._until(lambda: int(self.w[HOLDS]) != int(p.piece) + 1, seconds, f"the host has not fetched piece {p.piece} for segment {self.s}")
        return None

    def sent(self, _piece, _segment):
        return True

    def get(self, piece, segment, seconds, into=None):
        assert int(segment) == self.s
        self._until(lambda: int(self.w[HOLDS]) == int(piece) + 1, seconds, f"piece {piece} has not come to segment {segment}")
        head, parts = json.loads(bytes(self.lane.names[self.s]).split(b"\0")[0])
        out = {}
        for name, shape, dtype, at in parts:
            dt = getattr(torch, dtype)
            n = int(np.prod(shape)) * dt.itemsize
            out[name] = torch.from_numpy(self.lane.at[self.s][at: at + n]).view(dt).view(shape)
        p = Packet(*head, S.shapes(out))
        if into is not None:
            own = into(p)
            for name, t in out.items():
                own[name].copy_(t)
            out = own
        return p, out, None

    def done(self, piece, segment, after=()):
        assert int(segment) == self.s and int(self.w[HOLDS]) == int(piece) + 1, "done with a piece that is not there"
        self.lane.at[self.s][:] = 0x77                       # (whoever reads it from here on reads nonsense)
        self.w[HOLDS] = 0

    def drop(self, why):
        self.why = self.why or str(why) or "dropped"
        self.w[DROP] = self.prompt

    def close(self, _seconds=30.0):
        assert int(self.w[UNDER]) == 0 or self.why, "closed with a copy under way"


#: the real links' sizes here: bytes of a copy, places of the ring in the memory all processes map
CUT_BYTES, RING_PLACES, CARDS_, HAND_OVERS = 4096, 48, 5, 8


def station(path, rank, script, make=False):
    """This process's end of the real links (``formhp_pd_link``) over a file, every way through the ring in it: no card sees another one's memory here."""
    import ctypes

    from flliper.srt import formhp_pd_link as L

    L.CUT = CUT_BYTES
    dims = (CARDS_, HAND_OVERS, RING_PLACES)
    if make:
        with open(path, "wb") as f:
            f.truncate(L.Board.nbytes(*dims) + 4096)
    with open(path, "r+b") as f:
        m = mmap.mmap(f.fileno(), 0)
    board = L.Board(torch.frombuffer(m, dtype=torch.uint8), dims if make else None)
    word = ctypes.c_int32()

    ring = ctypes.addressof(ctypes.c_char.from_buffer(m))

    def copy(to, at, n):
        """A script's delay comes once a part, as with the played links ("copy"), "looked" with the number of a hand-over: the event behind the last look at a piece comes later, as a card's does; "spoil" turns the last byte of a part on its way out."""
        end = L.SEAM < n != CUT_BYTES
        if end:
            script.happens("copy")
        ctypes.memmove(int(to), int(at), int(n))
        if end and ring <= int(to) < ring + len(m) and script.says("spoil"):
            ctypes.c_uint8.from_address(int(to) + int(n) - 1).value ^= 0xFF

    class Late(NamedTuple):
        there: float

        def query(self):
            return time.monotonic() >= self.there

        def synchronize(self):
            time.sleep(max(0.0, self.there - time.monotonic()))

    class Streams(L.Streams):
        """Done at once; what has been copied is right there, only the event a piece is compared behind may come late."""
        number = None

        def do(self, which, launch):
            look = getattr(launch, "func", None)
            if getattr(look, "__name__", "") == "_look":     # (the last look at a piece: ``_Arrival.turn`` compares behind the event it asks for next)
                self.number = look.__self__.link.number
            super().do(which, launch)

        def event(self, _which):
            number, self.number = self.number, None
            for w, r, p, k, _what, seconds in script.lines:
                if number is not None and w == "looked" and r == rank and p in (None, script.prompt) and k == number:
                    return Late(time.monotonic() + seconds)
            return None

        def wait(self, _which, _ev):
            pass

    streams = Streams(None)
    st = L.Station(board, rank, L.Reach(), L.Ways(), streams, copy, ctypes.addressof(word))
    st.keep = (m, word)
    return st


# ---- the model, in every process the same -----------------------------------------------------------------------------------------------------------------
def patched(mp):
    """The sizes of the small model; ``mp.setattr``-like. A partner's process has them for good."""
    import test_deepseek_v41_ahead_1227 as AH
    from test_deepseek_v41_step_1227 import small

    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_pd as PD

    mp(AH, "small", lambda kw: small({**SHAPE, **kw}))
    mp(D, "MIN_ROWS", 8), mp(PD, "RANGE", RANGE)
    import test_deepseek_v41_step_1227 as T

    make = getattr(T.Weights.make, "plain", T.Weights.make)

    def outside(self, name):
        """The toy makes a weight when it is first asked for, and keeps it: no part of a prompt's memory."""
        with _disable_current_modes():
            return make(self, name)

    outside.plain = make
    mp(T.Weights, "make", outside)


def streams_in(mp, half):
    """fp16, as on the cards: a value in some hundred of the tables' three bits falls the other way, and in so small a model one of six experts gives way to another behind it. In fp32 nothing is lost on the way (the scales
    are powers of two), so whatever differs then is a defect."""
    from flliper.srt.models import deepseek_v41_stage as ST

    mp(ST, "HALF", getattr(torch, half))
    if half == "float32":
        mp(ST, "widened", lambda h, scale: h * scale[..., None])                                # (the copy that ``float()`` is of an fp16 one)


def in_this_process(half="float16"):
    """What the fixtures do in the host's: the first of equal scores, the torch forms of the kernels. ``half`` = what the streams between the cards (and in their places) are made of."""
    import test_deepseek_v41_step_1227 as T

    def topk(self, k, dim=-1, **_kw):
        got = self.sort(dim=dim, descending=True, stable=True)
        return torch.return_types.topk((got.values.narrow(dim, 0, k), got.indices.narrow(dim, 0, k)))

    torch.Tensor.topk = topk
    T.K.on = lambda t: False
    patched(setattr)
    streams_in(setattr, half)


def experts_of(c, seed, ways=None):
    """The toy's experts (six matrices, the same in every block), spread anew for every card."""
    from test_deepseek_v41_step_1227 import HID
    from test_formhp_pd_supply_1228 import Toy

    store = Toy(LAST, c.experts, seed, **({} if ways is None else {"ways": ways}))
    ex = torch.randn((c.experts, HID, HID), generator=torch.Generator().manual_seed(3)) / HID ** 0.5
    store.w = {k: ex[k[1]] for k in store.w}
    return store


class Pool(TorchDispatchMode):
    """A pool of a prompt's own, as far as it takes no card to find out who would hold it: what this thread allocates inside, and what of it is still there when the pool is to go back (one with a tensor in it cannot:
    its memory is lost to the card)."""

    def __init__(self):
        super().__init__()
        self.born = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        had = {t.untyped_storage()._cdata for t in tree_leaves((args, kwargs or {})) if isinstance(t, torch.Tensor)}
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage()._cdata not in had and t.untyped_storage().nbytes():
                self.born.append((StorageWeakRef(t.untyped_storage()), f"{func} {tuple(t.shape)} {t.dtype}"))
        if len(self.born) > 4096:
            self.born = [x for x in self.born if not x[0].expired()]
        return out

    def stands(self):
        self.born = [x for x in self.born if not x[0].expired()]
        return [name for _ref, name in self.born]

    def left(self):
        """... and from here on it is another prompt's."""
        some, self.born = self.stands(), []
        return some


def standing():
    """Bytes of all tensors of this process that somebody holds."""
    gc.collect()
    some = {}
    for o in gc.get_objects():
        if issubclass(type(o), torch.Tensor) and o.device.type == "cpu":
            some[o.untyped_storage()._cdata] = o.untyped_storage().nbytes()
    return sum(some.values())


# ---- a card ------------------------------------------------------------------------------------------------------------------------------------------------
class Tools:
    """What a partner's service computes a stage with (``formhp_pd_stage.Tools``)."""
    stream = device = None

    def __init__(self, text, lane, rank, script, slow=0.0, seed=0, links=None):
        from flliper.srt.formhp_pd_supply import Supply
        from flliper.srt.models import deepseek_v41_stage as ST

        self.text, self.lane, self.rank, self.script = text, Lane(lane), int(rank), Script(script, rank, slow, seed)
        c = text.cfg
        self.store = experts_of(c, 100 * seed + rank)
        self.store.fails = lambda x: self.script.happens("expert", x.block)
        self.supply_ = Supply(self.store, self._kernel, lambda _b: c.experts, 4, 2)
        self.stage = ST.Stage(c, self._bring)
        self.moved = random.Random(seed)
        self.station = station(links, rank, self.script) if links else None
        self.pool, self.stands = Pool(), None                # (``stands``: where a line a prompt says how many bytes of tensors this process has behind it)

    def _bring(self, blocks, *_a):
        from flliper.srt.models import deepseek_v41 as D

        mine = set(blocks)

        def get(name):
            l = int(name.split(".")[1])
            assert l in mine or l == LAST and LAST - 1 in mine, f"{name} is not on card {self.rank}"
            return self.text.get(name)

        own = D.V41Text(self.text.cfg, self.text.lin, get, None, "cpu", None)
        own.back = BACK
        return own

    def _kernel(self, out, x, block, where, lanes):
        self.script.happens("kernel")
        self.store.kernel(out, x, block, where, lanes)

    def room(self, order, blocks, *_alone):
        self.script.read(order.prompt)
        self.order, self.blocks = order, list(blocks)
        self.script.happens("room")
        mine = [k for s, seg in enumerate(order.plan.cut) if seg.rank == self.rank for k in self.lane.places(s, int(order.plan.parts.get("places", 1)))]
        for s in mine:                                       # (the experts that lived there are gone)
            assert int(self.lane.words[s][ROOM]) == 0 and int(self.lane.words[s][UNDER]) == 0
            self.lane.at[s][:] = 0x77
            self.lane.words[s][HOLDS] = 0
            self.lane.words[s][ROOM] = order.prompt
        return mine

    def give_back(self, room):
        self.script.happens("give back")
        left = self.pool.left()
        if left:
            raise RuntimeError(f"{len(left)} tensors still stand in the room: {left[:4]}")
        for s in room:
            self.lane.words[s][ROOM] = 0
            self.lane.at[s][:] = LIVES                       # (experts live there again: a copy that comes later leaves a mark)

    def inside(self, _room):
        return self.pool

    def leave(self):
        if self.stands:
            with open(self.stands, "a") as f:
                f.write(f"{standing()}\n")

    def weights(self, *a):
        blocks = a[-2]                                       # (.. blocks, room)
        self.script.happens("weights")
        self.stage.open(blocks, "cpu")
        return self

    # -- the model as the service sees it
    def run(self, seg, p, parts, supply):
        self.script.happens("piece", p.piece)
        real = self.stage.run(seg, p, parts, supply)
        self.script.happens("computed", p.piece)
        return real

    def close(self):
        self.stage.close()

    def probes(self):
        return self.stage.probes()

    def sample(self, seg, n, device):
        return self.stage.sample(seg, n, device)

    def supply(self, order, blocks, *_a):
        for k in self.store.way:                             # (somebody has moved experts between two prompts)
            self.store.way[k] = self.moved.choice(("own", "ram", "card", "push"))
        with torch.inference_mode(False):                    # (the supply's own thread writes into it, as the card's copies do)
            stay = sum(self.store.way[(b, e)] != "own" for b in blocks for e in range(self.store.experts)) if order.plan.parts.get("stay") else 0
            stay = max(0, stay - self.moved.randrange(3))    # (a card may be some places short)
            self.store.open_ring(4 + stay)
            self.store.stays_from = 4
            self.supply_.keep(4, stay)
        ring = _Ring(self.supply_, self.store)
        if self.script.says("nobody goes home"):             # (``formhp_pd_store.Here.done``, which closes the supply's ring: it raises once, the second time there is nothing left to do)
            shut = ring.close

            def close():
                shut()
                raise type("NotBack", (RuntimeError,), {})("those who lived here for the prompt are not where they were")

            ring.close = close
        return ring

    def links(self, order, room):
        self.script.happens("links")
        cut = order.plan.cut
        if self.station is not None:
            from flliper.srt import formhp_pd_link as L

            return L.links(order.plan, self.rank, [torch.from_numpy(self.lane.at[s]) for s in room], self.station, run=order.prompt, pieces=len(order.pieces))
        return {i: Link(self.lane, i, order.prompt, self.script, i < len(cut) and cut[i].rank == 0) for s in room for i in (s, s + 1)}


class _Ring:
    """The supply with a ring that goes back when it is closed."""

    def __init__(self, supply, store):
        self._supply, self._store = supply, store

    def __getattr__(self, name):
        return getattr(self._supply, name)

    def close(self):
        assert self._supply.thread is None
        self._store.close_ring()


def card(board, lane, script, rank, slow, seed, aside, limits, said, half, links):
    """Target of a process: serves until its parent is gone or it is killed. ``said``: a line a piece it computes, [from, to] in ns: the two V100s' must not touch."""
    torch.set_num_threads(1)
    in_this_process(half)
    for name, value in limits.items():
        setattr(S, name, value)
    import test_deepseek_v41_ahead_1227 as AH

    text = AH.make_toy(BLOCKS)[0]
    text.back = BACK
    tools = Tools(text, lane, rank, script, slow, seed, links)
    if said:
        tools.stands = f"{said}-stands-{rank}"
        run, f = tools.run, open(f"{said}-{rank}", "a", buffering=1)

        def noted(*a):
            t0 = time.monotonic_ns()
            out = run(*a)
            f.write(f"{t0} {time.monotonic_ns()}\n")
            return out

        tools.run = noted
    s = S.Service(str(board), rank, tools, aside=S.Aside(str(aside), rank) if aside else None).start()
    parent = os.getppid()
    try:
        while os.getppid() == parent and not os.path.exists(f"{script}.end-{rank}"):
            time.sleep(0.02)
    finally:
        s.end(S.CLOSE_S)


class Cards:
    """The four processes, from the first prompt on for as long as they live; whoever has died is begun anew by :meth:`stand`. ``v100`` = the cards of which one at a time computes (:class:`S.Aside`), () = all at once."""

    def __init__(self, where, slow=0.0, seed=0, limits=None, ranks=(1, 2, 3, 4), v100=(), said=False, half="float32", real_links=False):
        import multiprocessing as mp

        self.where, self.ranks, self.half = str(where), ranks, half
        self.path = {k: os.path.join(self.where, k) for k in ("board", "lane", "script", "alone", "said", "links")}
        self.lane, self.board = Lane(self.path["lane"], len(cut_of())), S.Board.create(self.path["board"], 1 + max(ranks))
        self.kw = dict(slow=slow, seed=seed, limits=dict(limits or {}), v100=set(v100), said=said)
        self.script_of_home = Script(self.path["script"], 0)
        self.station = station(self.path["links"], 0, self.script_of_home, True) if real_links else None
        self.mp, self.procs = mp.get_context("spawn"), {}
        self.stand()

    def stand(self):
        k = self.kw
        for r in self.ranks:
            p = self.procs.get(r)
            if p is None or not p.is_alive():
                for s, seg in enumerate(cut_of()):           # (a process that starts loads its experts anew: nothing of the one before is left on its card)
                    if seg.rank == r:
                        for i in self.lane.places(s, 2):
                            self.lane.words[i][:] = 0
                            self.lane.at[i][:] = LIVES
                self.procs[r] = self.mp.Process(target=card, args=(self.path["board"], self.path["lane"], self.path["script"], r, k["slow"], k["seed"], self.path["alone"] if r in k["v100"] else None,
                                                                  k["limits"], self.path["said"] if k["said"] else None, self.half,
                                                                  self.path["links"] if self.station is not None else None), daemon=True)
                self.procs[r].start()
        t0 = time.monotonic()
        while not all(self.board.there(r) for r in self.ranks):
            dead = [r for r, p in self.procs.items() if not p.is_alive()]
            assert not dead, f"the processes of cards {dead} have ended while they came up"
            assert time.monotonic() - t0 < 400, f"cards {[r for r in self.ranks if not self.board.there(r)]} are not up after {time.monotonic() - t0:.0f} s"
            time.sleep(0.01)

    def script(self, *lines):
        with open(self.path["script"] + ".new", "w") as f:
            json.dump([list(x) + [0.0] * (6 - len(x)) for x in lines], f)
        os.replace(self.path["script"] + ".new", self.path["script"])

    def as_before(self, but=()):
        """Every card has given back what it had, and nobody has written there since."""
        b = self.board
        for r in self.ranks:
            if r not in but:
                assert int(b.words[r][S.STATE]) == S.FREE, (r, int(b.words[r][S.STATE]), b.said(r, S.WHY))
        rooms = {k: int(self.lane.words[k][ROOM]) for s, seg in enumerate(cut_of()) if seg.rank not in (0, *but) for k in self.lane.places(s, 2)}
        assert not any(rooms.values()), rooms
        assert not [s for s in self.lane.whole() if s in rooms], "somebody has written into a room that was given back"

    def end(self):
        for p in self.procs.values():
            if p.is_alive():
                p.terminate()
        for p in self.procs.values():
            p.join(5)


# ---- the host ------------------------------------------------------------------------------------------------------------------------------------------------
class Kernel:
    """The host card's, over the toy's experts: what the pipeline asks of ``formhp_pd_exl3.Together``."""
    bytes = 0

    def __init__(self, store, script):
        self.store, self.script, self.is_open = store, script, False

    def __call__(self, out, x, block, where, lanes):
        self.script.happens("kernel")
        self.store.kernel(out, x, block, where, lanes)

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False

    def know(self, _block): ...

    def forget(self, _block): ...


class Exchange:
    """The cards' exchange of experts as a prompt finds it behind an answer: the host's driver and his executor in one (``formhp_swap_cascade``, ``formhp_bufswap_exec.BufSwapHost``). Whatever is under way ends only by
    :meth:`idle_tick`, as on the device: the switch that is out first (three of them), then the groups, two each. Nobody holds it: every step of the server's orders more. ``never`` = it does not come to rest."""

    def __init__(self, never=False):
        self._bufswap, self.never, self.flights, self.switched, self.job, self.pf2b_hold = self, never, [], [], None, None
        self.ordered, self.ticks, self.holds, self.disabled = 0, 0, 0, None

    def step(self):
        """A round, or a pass over a prompt."""
        if self.pf2b_hold is None:
            self.ordered += 1
            self.flights.append([2])
            if self.job is None:
                self.job, self.switched = [3], [[0]]

    def poll(self): ...

    def hold_for_pf2b(self, on, why=""):
        self.holds += bool(on and self.pf2b_hold is None)
        self.pf2b_hold = str(why or "pf2b") if on else None

    def idle_for_pf2b(self):
        return not self.flights and not self.switched

    def busy(self):
        return {} if self.idle_for_pf2b() else {0: {1}}

    def collect(self):
        return [f for f in self.flights if f[0] <= 0]

    def idle_tick(self, running=False, safe=False, device_busy=False):
        if running or self.never:
            return not running
        self.ticks += 1
        if self.job is not None:
            self.job[0] -= 1
            if self.job[0] <= 0:
                self.job, self.switched = None, []
        else:
            self.tick()
        self.step()
        return not self.idle_for_pf2b()

    def tick(self):
        """The executor's own turn: what has landed goes."""
        for f in self.flights if not self.never else ():
            f[0] -= 1
        self.flights = [f for f in self.flights if f[0] > 0]


class _There:
    """A link whose copies are there when it says so: here is no stream that could wait for a late event. (Around it: a link that knew this would hold itself, and its tensors, until somebody collects circles.)"""

    def __init__(self, link):
        self._link = link

    def __getattr__(self, name):
        return getattr(self._link, name)

    def get(self, *a, **k):
        return (*self._link.get(*a, **k)[:2], None)


class _All(dict):
    """The links of a prompt, each :class:`_There`; whatever else is asked of them (what is not yet compared, why they are off) their maker's object says."""

    def __init__(self, links):
        super().__init__({s: _There(link) for s, link in links.items()})
        self._links = links

    def __getattr__(self, name):
        return getattr(self._links, name)


class Host:
    """The toy server with the server's own way into the pipeline (``DeepseekV41ForCausalLM._wide_pieces``, ``deepseek_v41_pd.Middle`` and its ``Lead``, ``formhp_pd_line.Line``). Played are the experts' store, the room and
    the links; whatever the prompt does not find in the pipeline it finds in this card's own wide pieces, as on the device."""

    def __init__(self, chat, cards, mp, width=76, hold=1, exchange=None):
        import types

        from flliper.srt import formhp_pd_line as LINE
        from flliper.srt import formhp_pd_room as R
        from flliper.srt import formhp_pd_tools as T
        from flliper.srt import formhp_pf2b_boot as boot
        from flliper.srt.formhp_pd_supply import Supply
        from flliper.srt.models import deepseek_v41_pd as PD
        from flliper.srt.models import deepseek_v41_stage as ST

        self.x, self.cards, c = chat, cards, chat.text.cfg
        self.script, self.store, self.own = Script(cards.path["script"], 0), experts_of(c, 0), experts_of(c, 50)
        self.store.bytes, self.kernel = (1, 1), Kernel(self.store, self.script)
        self.leaves_at, self.lag = None, None                # (when whoever asked goes; the lag of home's segments, None = as it is planned)
        self.guests, self.stays = False, 0                   # (experts that live on this card for the prompt; how often some did)
        self.rest, self.pieces, self.failed, self.reports, self.depot, self.room = [], [], [], [], [], []
        mp.setenv(PD.ENV, "2"), mp.setenv(PD.ENV_HELP, "0"), mp.setenv(PD.ENV_RING, "4"), mp.setenv(PD.ENV_ROWS, str(width))
        mp.setenv(T.ENV, "2"), mp.setenv(T.ENV_ROWS, str(width)), mp.setenv(T.ENV_CUT, T.cut_text(cut_of()))
        for name, v in (("LEAST", 8), ("MOST", 128), ("STEP", 2), ("RING", 4), ("RING_MOST", 4), ("WAVE", 2), ("LINE_ROWS", 128)):
            mp.setattr(PD, name, v)
        self.exchange = exchange
        mp.setattr(boot, "host_cascade", lambda: exchange or types.SimpleNamespace(poll=lambda: None))
        if exchange is not None:                             # (the scheduler's part: the exchange has its turn at every round and pass, and in front of a pass the model is told that it comes)
            read, token = chat._read, chat.ahead.token

            def reads(req, *a):
                exchange.step()
                ready = getattr(chat.s, "pass_ready", None)
                if callable(ready):
                    ready([req])
                return read(req, *a)

            chat._read, chat.ahead.token = reads, lambda *a: (exchange.step(), token(*a))[1]
        from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST

        tier = torch.full((len(c.ratios), int(c.experts)), TIER_CPU)
        tier[:, 0] = TIER_HOST
        mp.setattr(PD, "store_tables", lambda: (tier, torch.zeros_like(tier), torch.zeros_like(tier)))
        mp.setattr(R, "host_open", lambda *_a: (self.room.append(True), "")[1]), mp.setattr(R, "host_close", lambda: self.room.append(False) if self.room[-1:] == [True] else None)  # (closing what is not open does nothing)
        self.stages = S.Stages(cards.board, self.rest.append)
        self.line = LINE.Line(ST.Home(chat.text), self.stages, self.links, Supply(self.store, self.kernel, lambda _b: c.experts, 4, 2), hold=hold)
        prompt, self.line.prompt = self.line.prompt, self._prompt
        self._really = prompt
        host = types.SimpleNamespace(line=self.line, depot=types.SimpleNamespace(open=lambda n, _t: self.depot.append(n), shut=lambda: self.depot.append(0)), stages=self.stages,
                                     here=types.SimpleNamespace(store=self.store, stay=self._stay, done=self._done), kernel=self.kernel, checkpoint="")
        s = chat.s
        self.middle = s.middle = chat.middle = PD.Middle(chat.text, lambda: self.own, lambda: (lambda *a: self.own.kernel(*a)), None, None, lambda: host)
        s._no_pass, self.lead = (lambda: None), self.middle.lead
        #: what still stood in the middle's own pool whenever it went back (``early``), and of that behind a prompt, when circles have been looked for (``held``; ``Middle.nothing_left`` does if a pool was kept)
        self.early, self.held, self.pool = [], [], Pool()
        back, run = self.middle.give_back, self.middle.lead.run

        def give_back():
            back()
            self.early.append(self.pool.stands())

        def through(*a, **k):
            done, had = run(*a, **k), len(self.early)
            if had and self.early[-1]:
                gc.collect()
            self.held.append(self.pool.left())
            return done

        self.middle.lead.run = through
        self.middle.own_memory, self.middle.give_back = lambda: self.pool, give_back
        self.lead.prompts = self.stages.last = int(max(cards.board.head[S.SEQ], cards.board.words[:, S.PROMPT].max()))

    def _stay(self, _supply, _tables, pieces, _checkpoint):
        assert not self.guests and self.store.ring is not None and pieces >= 3
        self.guests, self.stays = True, self.stays + 1

    def _done(self):
        """(Twice is once.) Through the ring: it still stands."""
        was, self.guests = self.guests, False
        assert not was or self.store.ring is not None
        if was and self.script.says("nobody goes home"):
            from flliper.srt.formhp_pd_place import NotBack

            raise NotBack("those who lived here for the prompt are not where they were")

    def _prompt(self, order, st, feed, before, behind, gone):
        self.store.stays_from = self.line.supply.places[0] if self.line.supply.places[1] else 1 << 30
        if self.lag is not None:
            order = order._replace(plan=Plan(order.plan.cut, order.plan.width, order.plan.seconds, {**order.plan.parts, "lag": float(self.lag)}))
        from flliper.srt import formhp_pd_line as LINE

        self.script.read(order.prompt)
        self.pieces.append(order.pieces)

        def fed(p):
            self.script.happens("feed", p.piece)
            return feed(p)

        def over(p):
            self.script.happens("behind", p.piece)
            behind(p)

        try:
            return self._really(order, st, fed, before, over, lambda: self.leaves_at is not None and time.monotonic() > self.leaves_at or gone())
        except LINE.LineFailed as exc:
            self.failed.append(str(exc))
            raise
        finally:
            self.reports.append(self.line.report)
            for s, seg in enumerate(order.plan.cut):
                if seg.rank == 0:
                    self.cards.lane.words[s][ROOM] = 0
                    self.cards.lane.at[s][:] = LIVES

    def links(self, order):
        lane, cut = self.cards.lane, order.plan.cut
        if self.cards.station is not None:
            from flliper.srt import formhp_pd_link as L

            self.cards.script_of_home.read(order.prompt)
            out = L.links(order.plan, 0, (), self.cards.station, run=order.prompt, pieces=len(order.pieces))
            return _All(out)
        mine = [s for s, seg in enumerate(cut) if seg.rank == 0]
        for s in mine[1:]:                                   # (what comes to this card stands in the place it was computed in until it is fetched: here in one of its own that nobody waits for)
            lane.words[s][HOLDS], lane.words[s][ROOM] = 0, order.prompt
        return {i: Link(lane, i, order.prompt, self.script) for s in mine for i in (s, s + 1) if 0 < i < len(cut)}

    def as_before(self):
        """Nothing of a prompt is left on this card."""
        assert self.exchange is None or self.exchange.pf2b_hold is None, "the exchange between the cards is still held"
        assert not any(self.held), ("this stands in the prompt's own pool, which cannot go back then", self.held)
        assert not self.guests and self.store.ring is None and self.own.ring is None and not self.kernel.is_open and self.line.supply.thread is None and not self.line.out and not self.line.links
        assert (self.middle.supply is None or self.middle.supply.thread is None) and self.room.count(True) == self.room.count(False) and (not self.depot or self.depot[-1] == 0)
        assert self.line.home.state is None and not self.line.home.came and not self.line.home.asked and self.rest.count(True) == self.rest.count(False) and (not self.rest or self.rest[-1] is False)
