# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD: a pipeline without cards. Tools of a stage (``formhp_pd_stage.Tools``) whose links are places in a file every process maps, whose blocks are whole numbers, so a prompt's answer is right or wrong and nothing in
between, and which fail when they are told to. For threads and for processes alike.

A card's room is the place its pieces come to. Whoever gives it back writes a pattern there, as an expert that lives there again would: a copy that comes later leaves a trace (:meth:`Places.whole`)."""

import contextlib
import json
import mmap
import os
import random
import threading
import time

import numpy as np
import torch

from flliper.srt import formhp_pd_stage as S
from flliper.srt.formhp_pd_plan import Plan, Segment

HEAD, PLACE, MOD = 4096, 1 << 18, 2**31 - 1
HOLDS, DROP, GONE = 0, 1, 2                                  # a link's words: the piece that is there + 1; the prompt that is dropped; the last prompt of which the sender is through with writing
LIVES = 0x5A


class LinkDropped(RuntimeError):
    pass


class Places:
    """The file: of every segment its link's words and its place."""

    def __init__(self, path, segments=None):
        self.path = str(path)
        if segments:
            with open(self.path, "wb") as f:
                f.truncate((segments + 1) * (HEAD + PLACE))
        with open(self.path, "r+b") as f:
            self.m = mmap.mmap(f.fileno(), 0)
        a = np.frombuffer(self.m, np.uint8)
        self.words = [a[s * (HEAD + PLACE):][:512].view(np.int64) for s in range(len(a) // (HEAD + PLACE))]
        self.names = [a[s * (HEAD + PLACE) + 512:][: HEAD - 512] for s in range(len(self.words))]
        self.at = [a[s * (HEAD + PLACE) + HEAD:][:PLACE] for s in range(len(self.words))]
        if segments:                                         # (experts live there before any prompt: a card that is called off in front of its room has not touched it)
            for at in self.at:
                at[:] = LIVES

    def whole(self, s):
        """Has nobody written into the place since its card has given it back?"""
        return bool((self.at[s] == LIVES).all())


class Link:
    #: places in front of every segment: the piece k lies in the place k % ``per``
    per = 1

    def __init__(self, places, s, prompt, script, rank, src=None):
        self.src = src
        self.p, self.s, self.w, self.prompt, self.script, self.rank = places, s, places.words[s], prompt, script, rank
        self.why, self.writes = "", False

    @classmethod
    def held(cls, piece):
        """The word that says who lies in the piece's place."""
        return HOLDS if piece % cls.per == 0 else 8 + piece % cls.per

    def _mine(self, piece):
        j, n, m = piece % self.per, PLACE // self.per // 64 * 64, (HEAD - 512) // self.per
        return self.p.at[self.s][j * n: (j + 1) * n], self.p.names[self.s][j * m: (j + 1) * m]

    def _until(self, true, seconds, what):
        t0 = time.monotonic()
        while not true():
            if self.why or int(self.w[DROP]) >= self.prompt:
                raise LinkDropped(self.why or "by the other side")
            if time.monotonic() - t0 > seconds:
                raise TimeoutError(what)
            time.sleep(1e-4)

    def put(self, p, parts, after=None, seconds=30.0):
        assert p.segment == self.s and after is None and p.parts == S.shapes(parts)
        self._until(lambda: int(self.w[self.held(p.piece)]) == 0, seconds, f"no place for piece {p.piece} at segment {self.s}")
        self.writes = True
        try:
            at, (to, names), head = 0, self._mine(p.piece), []
            for name, t in parts.items():
                raw = t.contiguous().view(torch.uint8).numpy().reshape(-1)
                half = len(raw) // 2
                to[at: at + half] = raw[:half]
                self.script.happens("put", self.rank, self.prompt, p.piece)                      # (a copy takes its time: the place may be another's before it is over)
                to[at + half: at + len(raw)] = raw[half:]
                head.append((name, list(t.shape), str(t.dtype).split(".")[1], at))
                at += len(raw) + -len(raw) % 64
            text = json.dumps([list(p[:5]), head]).encode() + b"\0"
            names[: len(text)] = np.frombuffer(text, np.uint8)
            self.w[self.held(p.piece)] = p.piece + 1
        finally:
            self.writes = False

    def get(self, piece, segment, seconds):
        assert segment == self.s
        self._until(lambda: int(self.w[self.held(piece)]) == piece + 1, seconds, f"piece {piece} has not come to segment {segment}")
        place, names = self._mine(piece)
        head, parts = json.loads(bytes(names).split(b"\0")[0])
        out = {}
        for name, shape, dtype, at in parts:
            n = int(np.prod(shape)) * getattr(torch, dtype).itemsize
            out[name] = torch.from_numpy(place[at: at + n]).view(getattr(torch, dtype)).view(shape)
        return S._Packet(*head, S.shapes(out)), out, None

    def done(self, piece, segment, after=()):
        assert int(self.w[self.held(piece)]) == piece + 1 and list(after) == []
        self.w[self.held(piece)] = 0

    def drop(self, why):
        self.why = self.why or why
        self.w[DROP] = self.prompt

    def close(self, seconds=30.0):
        assert not self.writes
        if not self.why and self.rank == self.src:           # (what was sent has been taken)
            self._until(lambda: not any(int(self.w[self.held(j)]) for j in range(self.per)), seconds, f"the last piece still lies in front of segment {self.s}")


class Script:
    """What goes wrong: ``<path>`` holds [[where, rank, prompt, piece or block, what, seconds], ..]. Read anew for every prompt."""

    def __init__(self, path, slow=0.0, seed=0):
        self.path, self.slow, self.rng, self.lines = str(path), slow, random.Random(seed), []

    def read(self):
        try:
            with open(self.path) as f:
                self.lines = json.load(f)
        except FileNotFoundError:
            self.lines = []

    def happens(self, where, rank, prompt, which):
        if self.slow:
            time.sleep(self.slow * self.rng.random())
        for w, r, p, k, what, seconds in self.lines:
            if (w, r, p, k) == (where, rank, prompt, which):
                self.lines = [l for l in self.lines if l[:4] != [where, rank, prompt, which]]    # (once)
                if what == "sleep":
                    time.sleep(seconds)
                elif what == "die":
                    os._exit(7)
                elif what == "no room":
                    raise S.StageRefused("the experts have it")
                elif what == "lost":
                    raise type("RoomLost", (RuntimeError,), {})("2 expert(s) did not come home")
                elif what == "oom":
                    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")
                else:
                    raise RuntimeError(what)


class Model:
    """A block: every number of the streams times 31, plus the block's own and the row's position; what goes home of it: the sum of the piece. It computes where the piece has come."""

    def __init__(self, tools, prompt):
        self.t, self.prompt, self.piece = tools, prompt, None

    def run(self, seg, p, parts, supply):
        h, home = parts["h"], {}
        for b in range(seg.first, seg.end):
            self.t.script.happens("block", self.t.rank, self.prompt, (p.piece * 100 + b))
            supply.lay(b)
            h.mul_(31).add_(b + torch.arange(p.first, p.first + p.n)[:, None])
            supply.add(b, h)
            home[f"sum.{b}"] = h.sum()[None] % MOD
        return {"h": h}, home

    def close(self):
        self.t.script.happens("close", self.t.rank, self.prompt, 0)
        self.t.log.append("weights back")


class Supply:
    def __init__(self, tools):
        self.t, self.todo, self.total, self.on = tools, None, {"wait_ms": 0.0}, []
        self.store = self

    def begin(self, blocks):
        assert self.todo is None
        self.todo = list(blocks)
        self.t.begins and self.t.begins()

    def lay(self, _b): ...

    def add(self, b, h):
        assert self.todo.pop(0) == b
        h.remainder_(MOD)

    def end(self):
        self.todo = None
        self.over()

    def over(self):
        self.t.ends and self.t.ends()

    def close(self):
        self.t.log.append("ring back")


class Tools:
    """``rank``'s; ``slow`` = everything takes up to so many s more."""
    stream = device = None
    prompt = 0
    begins = ends = None

    def __init__(self, places, rank, script, slow=0.0, seed=0):
        self.places, self.rank, self.script, self.log = Places(places), rank, Script(script, slow, 100 * seed + rank), []

    def inside(self, room):
        return contextlib.nullcontext()

    def leave(self):
        self.log.append("left")

    def room(self, order, blocks, alone=None):
        self.script.read()
        self.script.happens("room", self.rank, order.prompt, 0)
        mine = [s for s, seg in enumerate(order.plan.cut) if seg.rank == self.rank]
        for s in mine:
            for j in range(Link.per):
                self.places.words[s][Link.held(j)] = 0
        self.log.append("room")
        return mine

    def give_back(self, room):
        self.script.happens("give back", self.rank, self.prompt, 0)
        for s in room:
            self.places.at[s][:] = LIVES
        self.log.append("room back")

    def weights(self, order, blocks, room):
        self.script.happens("weights", self.rank, self.prompt, 0)
        return Model(self, self.prompt)

    def supply(self, order, blocks, room):
        return Supply(self)

    def links(self, order, room):
        self.prompt = order.prompt
        return {i: Link(self.places, i, order.prompt, self.script, self.rank, order.plan.cut[i - 1].rank if i else 0) for s in room for i in (s, s + 1)}

    def probes(self):
        return [(3, 4), (8, 10)]


Model.sample = lambda self, seg, n, device: {"h": torch.zeros((n, 4), dtype=torch.int64)}


def plan(cut):
    """[(rank, blocks)] -> Plan."""
    out, a = [], 0
    for r, n in cut:
        out.append(Segment(r, a, a + n))
        a += n
    return Plan(tuple(out), 1000, 0.0, {})


#: the leader's cut: 5090, V100, 3080, 5090, V100, 3080, 5090
CUT = plan([(0, 3), (3, 1), (1, 4), (0, 1), (4, 1), (2, 4), (0, 6)])


def order(prompt, pieces=6, n=40, p=CUT, tail=8):
    return S.StageOrder(p, n, 8, prompt, tuple((n * k, n, tail if k == pieces - 1 else 0) for k in range(pieces)))


def streams(o, k):
    first, n, _tail = o.pieces[k]
    return torch.arange(4 * first, 4 * (first + n), dtype=torch.int64).view(n, 4) * o.prompt % MOD


def answer(o):
    """What the prompt should come to: of every piece (the streams, {block: sum})."""
    out = []
    for k, (first, n, _tail) in enumerate(o.pieces):
        h, sums = streams(o, k), {}
        for b in range(o.plan.cut[-1].end):
            h = (h * 31 + b + torch.arange(first, first + n)[:, None]) % MOD
            sums[b] = int(h.sum() * 1 % MOD)
        out.append((h, sums))
    return out


def line(stages, tools, o, broken_off=None, stop_at=None):
    """The host's part, as a line does it: open, its own segments in their turns, close. -> ([(streams, sums)] or None, Report)."""
    got, why, links, room = [None] * len(o.pieces), None, {}, None
    try:
        stages.open(o, wait=False)
        room = tools.room(o, ())
        links = tools.links(o, room) if room else {}
        model = tools.weights(o, (), room)
        while not stages.stands():
            time.sleep(1e-3)
        supply = Supply(tools)
        for k, s in S.turns(o.plan.cut, len(o.pieces), 0):
            seg = o.plan.cut[s]
            if stop_at == (k, s):
                raise KeyboardInterrupt(broken_off)
            parts = {"h": streams(o, k)}
            if s:
                while int(links[s].w[HOLDS]) != k + 1:
                    stages.check()
                    time.sleep(1e-4)
                p, parts, _ev = links[s].get(k, s, 1.0)
            else:
                p = S._Packet(k, 0, *o.pieces[k], ())
            stages.check()
            supply.begin(range(seg.first, seg.end))
            on, home = model.run(seg, p, parts, supply)
            supply.end()
            out = S.handed_on(parts, on, home)
            if s + 1 < len(o.plan.cut):
                while int(links[s + 1].w[HOLDS]):
                    stages.check()
                    time.sleep(1e-4)
                links[s + 1].put(p._replace(segment=s + 1, parts=S.shapes(out)), out)
            else:
                sums = {int(n.rsplit(".", 1)[1]): int(t) for n, t in out.items() if n != "h"}
                got[k] = out["h"].clone(), sums
            if s:
                links[s].done(k, s)
    except (S.StageFailed, KeyboardInterrupt, LinkDropped) as exc:
        why = str(exc)
        stages.halt(why)

    def quiet():
        for link in links.values():
            if why:
                link.drop(why)
            link.close()

    report = stages.close(quiet)
    if room is not None and not report.silent:
        tools.give_back(room)
    return (None if why or report.failed else got), report


def right(o, got):
    return all(torch.equal(h, g[0]) and sums == g[1] for (h, sums), g in zip(answer(o), got))


# ---- a card as a process, or as threads --------------------------------------------------------------------------------------------------------------------
def card(board, places, script, rank, slow=0.0, aside=None, seed=0, free=None):
    tools = Tools(places, rank, script, slow, seed)
    return S.Service(str(board), rank, tools, free or (lambda _s: None), aside=S.Aside(aside, rank) if aside else None).start()


def card_process(board, places, script, rank, slow, aside, log, limits, seed):
    """Target of a process: serves until its parent is gone or it is killed. ``log``: a line a piece it computes, [from, to] in ns."""
    for name, value in limits.items():
        setattr(S, name, value)
    s = card(board, places, script, rank, slow, aside, seed)
    if log:
        run, f = Model.run, open(f"{log}-{rank}", "a", buffering=1)

        def noted(self, seg, p, parts, supply):
            t0 = time.monotonic_ns()
            out = run(self, seg, p, parts, supply)
            f.write(f"{t0} {time.monotonic_ns()}\n")
            return out

        Model.run = noted
    parent = os.getppid()
    while os.getppid() == parent:
        time.sleep(0.05)
    s.end(2.0)


def threads_of(name):
    return [t for t in threading.enumerate() if t.name.startswith(name)]
