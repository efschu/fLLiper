# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash, one card's part of a long prompt's pipeline: whole blocks over a wide piece, and what goes from card to card.

A piece of the prompt's lower blocks (``deepseek_v41_pd``) is cut into segments, runs of blocks a card computes alone (``formhp_pd_plan.Plan.cut``). :class:`Stage` computes a segment on any card, with the very
arithmetic of ``deepseek_v41_pd.Piece``; :class:`Home` is the stage of the card that feeds the pieces and on which the conversation's state ends. A card may have several segments, sources of compressed rows may stand
on any card: what a segment needs of the ones before it comes with the piece, never from a place somebody would have to know.

THE STREAMS stay where a piece has arrived: four a token in fp16, each with a power of two of its own (``scale``): no value can leave fp16's range, and all but those 2^29 times smaller than the row's largest keep
eleven bits. A range of rows is widened to
fp32 for a sublayer and written back behind it; a second whole copy (80 KiB a token) has no room on a partner card. ``wide`` = a card with room computes in fp32 and packs what it hands on.

WHAT A PIECE HANDS ON (``parts``; numbers a token for the checkpoint's sizes). Only what the blocks behind the segment read:
  h [n, 4, hidden] fp16 40 KiB, scale [n, 4] fp32, pre [n, 4] fp32 (the weights the next sublayer reads the streams with)
  pick [n, k] int32 2 KiB, -1 = none: the last search's answer, if a block behind reads it without searching itself
  rows.<s> uint8 [m, 288] 144 B: compressed rows of source s, if a block behind reads them; they end at row (first + n) // ratio. A prompt's first piece brings all there are, so a card keeps a table of its own
  keys.<s> uint8, likewise, where a block behind searches a source's keys without being that source
  strength fp32 [1], only if the request asks for a projection (``flliper.srt.projection``)
and in the prompt's first piece, if it goes on behind known tokens, for the segments up to the home card's next one: window.<l>, past.rows.<s>, past.keys.<s> (tables of a source computed there, up to ``first``).
Every piece begins at the edge of a group, so no open one is ever handed on. Behind the last block nothing goes on but the prompt's last ``tail`` rows, with its last piece.

WHAT COMES HOME of a piece: window.<l> of every block (270 KiB each); of a source computed away its new rows.<s> and keys.<s> and its open group open.<s>.v / .g. :meth:`Home.commit` puts a piece's into the state once all
of it is there, one piece behind the other: until then the state is what it was, whatever became of the pieces under way. (The tables of sources at home are written ahead of it, behind the state's position, where
nobody reads.)

Third-party projects: none beside those ``deepseek_v41`` names."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import torch

from flliper.srt import projection as _projection
from flliper.srt.formhp_pd_plan import Block, Segment
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_pd as PD
from flliper.srt.models import deepseek_v41_router
from flliper.srt.models.deepseek_v41_kernels import streams

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD"
_DTYPES = {"I16": torch.int16, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}
Parts = Dict[str, torch.Tensor]
HALF = torch.float16
#: rows of a piece the dense part of a block computes at once on a partner card (it has less room than the host's, :data:`deepseek_v41_pd.RANGE`; a multiple of :data:`deepseek_v41.PIECE_ROWS`)
RANGE = 2048
#: a plain tensor of up to so many values stands in fp32, as the arithmetic reads it (``deepseek_v41_server.WIDEN``)
WIDEN = 1 << 22
#: threads that read the dense weights of a prompt's blocks
READERS = 8
#: a tensor of the dense weights begins at a multiple of it
ALIGN = 256


# ---- the streams in fp16 -------------------------------------------------------------------------------------------------------------------------------
def narrow(h: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """fp32 [T, n, D] into ``out``, fp16; -> what it was divided by, [T, n]: powers of two that bring every row's largest value to 2^14 .. 2^15. (Two passes over the rows, nothing as large as they are beside them.)"""
    lo, hi = torch.aminmax(h, dim=-1)
    s = torch.ldexp(D._pow2_up(torch.maximum(hi, -lo).clamp_(1e-30)), torch.tensor(-15, device=h.device))
    torch.mul(h, (1.0 / s)[..., None], out=out)
    return s


def widened(h: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return h * scale[..., None]


def packed(h: torch.Tensor, step: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(fp16, scale) of the streams ``h`` fp32, which are given up: the fp16 ones take the first half of their memory. (Rows a..e go to where rows a/2..e/2 stood, and these have been read.)"""
    T = int(h.shape[0])
    if not h.is_contiguous():
        h = h.contiguous()
    out, scale = h.view(-1).view(HALF)[: h.numel()].view(h.shape), torch.empty(h.shape[:2], dtype=torch.float32, device=h.device)
    for a in range(0, T, step):
        scale[a: a + step] = narrow(h[a: a + step].clone(), out[a: a + step])
    return out, scale


def spread_out(x: torch.Tensor, n: int, step: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(fp16, scale) of a prompt's streams at its beginning, [T, ``n``, D] and [T, ``n``]: every one of them is the token's embedding ``x`` [T, D]. ``step`` rows at a time stand beside them in fp32."""
    T, d = (int(v) for v in x.shape)
    h, scale = torch.empty((T, n, d), dtype=HALF, device=x.device), torch.empty((T, n), dtype=torch.float32, device=x.device)
    for a in range(0, T, step):
        scale[a: a + step] = narrow(x[a: a + step].float()[:, None].expand(-1, n, -1), h[a: a + step])
    return h, scale


# ---- who reads what of whom ----------------------------------------------------------------------------------------------------------------------------
class Reads(NamedTuple):
    rows: Set[int]                                           # sources whose compressed rows are read
    keys: Set[int]                                           # ... whose keys are searched
    pick: bool                                               # an answer of a search in front


def reads(cfg: D.V41Config, first: int, end: int) -> Reads:
    """What the blocks ``first`` .. ``end`` - 1 read of blocks in front of ``first``."""
    far = [(l, cfg.source_of(l)) for l in range(first, end) if cfg.ratios[l]]
    return Reads({s for _l, s in far if 0 <= s < first}, {s for l, s in far if 0 <= s < first and l in cfg.index_sources}, any(0 <= cfg.index_of(l) < first for l, _s in far))


class _Shared(dict):
    """What the blocks of a range share. A search's answer is kept in 32 bits a row number and read in 64."""

    def __setitem__(self, k: str, v: Any) -> None:
        super().__setitem__(k, v.to(torch.int32) if k == "pick" else v)

    def __getitem__(self, k: str) -> Any:
        v = super().__getitem__(k)
        return v.to(torch.int64) if k == "pick" else v


def joined(picks: Sequence[Optional[torch.Tensor]], rows: Sequence[int], device: Any) -> torch.Tensor:
    """int32 [n, k] of the ranges' picks: at a prompt's beginning a range has fewer than the one behind it, the places left over name none."""
    k = max([1] + [int(p.shape[1]) for p in picks if p is not None])
    if all(p is not None and int(p.shape[1]) == k for p in picks):
        return picks[0] if len(picks) == 1 else torch.cat(list(picks))
    out, a = torch.full((sum(rows), k), -1, dtype=torch.int32, device=device), 0
    for p, n in zip(picks, rows):
        if p is not None:
            out[a: a + n, : int(p.shape[1])] = p
        a += n
    return out


# ---- a piece in a segment ------------------------------------------------------------------------------------------------------------------------------
class Part(PD.Piece):
    """:class:`deepseek_v41_pd.Piece` over streams that have come from somewhere: ``h`` fp16 with ``scale``, computed where they lie, or fp32 (``scale`` None). ``first`` = tokens in front of the piece, ``tail`` = its
    last rows that go on behind the lower blocks, ``asked`` = its Engram rows a block, None = none are applied here. ``most`` = rows of a range. ``comes`` = [(rows of ``h`` that are there, behind which event)] as far as they
    are still on their way. ``whole`` = so many of the last rows lie in one range."""

    def __init__(self, text: D.V41Text, supply: Any, st: D.V41State, first: int, tail: int, h: torch.Tensor, scale: Optional[torch.Tensor], pre: torch.Tensor, pick: Optional[torch.Tensor], asked: Any = None,
                 most: int = 0, comes: Sequence[Tuple[int, Any]] = (), whole: int = 0):
        c, n = text.cfg, int(h.shape[0])
        self.text, self.supply, self.st, self.n = text, supply, st, n
        self.h, self.scale, self.pre, self.ends, self.rows = h, scale, pre, min(int(tail), n), asked
        self.asked, self.tail = None, 0                      # (the Engram rows and the taps are this class's: they read streams of either kind)
        self.image = None                                    # (:meth:`Home.feed` takes no image)
        self.comes, self.here = list(comes), 0
        self.at = PD.edges(n, max(c.ratios), most or PD.rows_a_range(), min(int(whole), n))       # (the prompt's end need not lie in one range here: the last piece takes no more memory than the others)
        self.views = [dataclasses.replace(st, pos=int(first) + a) for a in self.at[:-1]]
        self.shared: List[Dict[str, Any]] = [_Shared() for _ in self.views]
        if pick is not None:
            for k, (a, e) in self._ranges():
                self.shared[k]["pick"] = pick[a:e]

    def arrived(self, e: int) -> None:
        """Whoever computes a range waits for its rows, not for the piece."""
        while self.comes and self.here < e:
            self.here, ev = self.comes.pop(0)
            if ev is not None:
                torch.cuda.current_stream(self.h.device).wait_event(ev)

    def wide(self, a: int, e: int) -> torch.Tensor:
        """fp32 [e - a, n, D]: the streams of these rows, themselves or a copy (:meth:`back`)."""
        self.arrived(e)
        return self.h[a:e] if self.scale is None else widened(self.h[a:e], self.scale[a:e])

    def stream(self, a: int, e: int, c: int) -> torch.Tensor:
        """fp32 [e - a, D]: :meth:`wide` of one of the streams."""
        return self.h[a:e, c].float() if self.scale is None else widened(self.h[a:e, c], self.scale[a:e, c])

    def back(self, a: int, e: int, h: torch.Tensor) -> None:
        """The rows of :meth:`wide` with their new values."""
        if self.scale is None:
            if h.data_ptr() != self.h[a:e].data_ptr():
                self.h[a:e] = h
            return
        self.scale[a:e] = narrow(h, self.h[a:e])

    def _read(self, l: int, site: str, a: int, e: int):
        t, c, p, part = self.text, self.text.cfg, f"layers.{l}.", self.supply.clock.part
        small = None if self.scale is None else streams(self.h.device)
        if small is not None and small.takes(self.h):        # (the kernels take the streams as they lie: no copy in fp32, and what is read comes back normed, in fp16)
            with part("streams"):
                self.arrived(e)
                x, own, post, comb = small.read(self.h[a:e], self.scale[a:e], self.pre[a:e], *(t.get(f"{p}hc_{site}_{n}") for n in ("fn", "scale", "base")), t.get(f"{p}{site}_norm.weight"), c)
                self.pre[a:e] = own
                if site == "attn" and (l in c.kv_sources or l in c.index_sources):       # (their plain matrices multiply in fp32)
                    x = x.float()
            D.dense_mark(f"hc_{site}")

            def write_small(y: torch.Tensor) -> None:
                with part("streams"):
                    small.write(self.h[a:e], self.scale[a:e], y, post, comb)

            return x, write_small
        with part("streams"):
            h, pre = self.wide(a, e), self.pre[a:e]
            hyper = t.hyper(h)
            if hyper is not None:
                x, own, post, comb = hyper.mix(h, pre, *(t.get(f"{p}hc_{site}_{n}") for n in ("fn", "scale", "base")), c)
            else:
                own, post, comb = t.mixes(h, f"{p}hc_{site}")
                x = t.collapse(h, pre)
            h = None                                         # (80 KiB a row: gone before the norm takes its own)
            x = D.rms(x, t.get(f"{p}{site}_norm.weight"), c.eps)
            self.pre[a:e] = own
        D.dense_mark(f"hc_{site}")

        def write(y: torch.Tensor) -> None:                  # (it holds no copy of the streams: the experts' updates of all ranges wait for the last expert)
            with part("streams"):
                h = self.wide(a, e)
                if hyper is not None:
                    hyper.write(h, y, post, comb)
                else:
                    h = t.spread(y, h, post, comb)
                self.back(a, e, h)

        return x, write

    def block(self, l: int) -> None:
        t, c = self.text, self.text.cfg
        if l in c.engram_layers and t.engram is not None and self.rows is not None:
            with self.supply.clock.part("Engram"):
                got = t.engram.table[l].load(self.rows[c.engram_layers.index(l)], self.h.device)
                if t.engram.pack is not None:
                    self.arrived(self.n)
                    t.engram.pack.many(l, self.n, got, self.stream, lambda a, e, gate, value: self.back(a, e, self.wide(a, e) + gate * value), self.image)
                else:
                    for a in range(0, self.n, D.PIECE_ROWS):
                        e = min(a + D.PIECE_ROWS, self.n)
                        self.back(a, e, t.engram.mix(t, l, self.wide(a, e), got(a, e), None if self.image is None else self.image[a:e]))
                got = None
        if self.ends and l in t.taps:
            a = max(0, self.n - c.window - t.back)
            self.st.tapped[l] = self.wide(a, self.n).mean(1)
        super().block(l)

    def sources(self, l: int) -> None:
        for k, (a, e) in self._ranges():
            e = min(e, self.n - self.ends)
            if e > a:
                self.text._sources_only(l, self.wide(a, e), self.pre[a:e], self.views[k])

    def picks(self) -> torch.Tensor:
        return joined([dict.get(s, "pick") for s in self.shared], [e - a for _k, (a, e) in self._ranges()], self.h.device)


class Fed(Part):
    """A prompt's piece on the one card that computes all of it (:class:`deepseek_v41_pd.Piece`: what goes in and what comes out are the same), its streams in fp16 from the embeddings on: half the memory, and a sublayer reads and
    writes them in one launch each."""

    def __init__(self, text: D.V41Text, supply: Any, ids: torch.Tensor, st: D.V41State, embeds: Callable[[], torch.Tensor], coming: Optional[torch.Tensor] = None, tail: int = 0):
        c, n = text.cfg, int(ids.shape[0])
        asked, image = PD.engram_asked(text, ids, st, coming)
        x = embeds()
        h, scale = spread_out(x, c.hc, D.PIECE_ROWS)
        pre = torch.zeros((n, c.hc), dtype=torch.float32, device=x.device)
        pre[:, 0] = 1.0
        x = None
        super().__init__(text, supply, st, st.pos, tail, h, scale, pre, None, asked, whole=tail)
        self.image = image
        if image is not None:
            for k, (a, e) in self._ranges():
                self.shared[k][D.IMAGE] = image[a:e]

    def end(self) -> Any:
        self.st.pos += self.n
        n, h, scale, pre = self.ends, self.h, self.scale, self.pre
        self.h = self.scale = self.pre = None
        if not n:
            return None
        h = widened(h[-n:], scale[-n:])                      # (a copy: nothing of the piece's streams outlives it)
        return [h, pre[-n:]], {k: self.shared[-1][k][-n:] for k in self.shared[-1]}


# ---- a card's stage --------------------------------------------------------------------------------------------------------------------------------------
class Stage:
    """``bring(blocks, device, place)`` -> the text model of these blocks on that card (:meth:`Dense.text`). One prompt at a time: :meth:`open`, a :meth:`run` a segment and piece, :meth:`close`. Nothing stays on the card
    between two prompts, neither weights nor tables: their memory is somebody else's then."""

    home = False

    def __init__(self, cfg: D.V41Config, bring: Optional[Callable[..., D.V41Text]] = None, dense: Any = None):
        self.cfg, self.bring, self.dense, self.last = cfg, bring or (None if dense is None else dense.text), dense, max(cfg.kv_sources)
        #: compute in fp32 what arrives in fp16 (80 KiB a token more, some copies less)
        self.wide = False
        #: of the next piece :meth:`run` gets: [(rows of its streams that are there, behind which event)], () = all are
        self.comes: Sequence[Tuple[int, Any]] = ()
        self.text: Optional[D.V41Text] = None
        self.blocks: Tuple[int, ...] = ()
        self.state: Optional[D.V41State] = None
        self.strength: Optional[torch.Tensor] = None

    def range(self) -> int:
        """Rows of a piece the dense part computes at once."""
        return min(RANGE, PD.rows_a_range())

    # -- a prompt
    def open(self, blocks: Sequence[int], device: Any, room: Any = None, tokens: int = 0) -> None:
        """The dense weights of ``blocks`` come onto the card, for one prompt. ``room`` = where: ``room["weights"]`` and ``room["tables"]``, uint8, as large as :meth:`bytes` says (None, or a region that is not there = memory of
        their own). ``tokens`` = the prompt's length: the tables of the compressed rows are made for all of it (0 = they grow, and stand twice while they do)."""
        c, blocks = self.cfg, tuple(sorted(set(int(b) for b in blocks)))
        lost = [b for b in blocks if b in c.engram_layers]
        if lost:                                             # (300 MiB of weights and 6 KiB of table rows a token: the home card has them)
            raise ValueError(f"{MARK}: blocks {lost} read Engram rows, which the home card alone applies")
        self.close()
        place = lambda name: room[name] if room is not None and name in room else None  # noqa: E731
        self.text, self.blocks = self.bring(blocks, device, place("weights")), blocks
        if self.dense is not None:
            self.text.projected = self._projected
            self.dense.open()
        self.state = D.V41State.new(c)
        self._tables(int(tokens), place("tables"))

    def close(self) -> None:
        """The prompt is over or given up."""
        self.state = self.strength = self.text = None
        self.blocks = ()
        if callable(getattr(self.dense, "close", None)):
            self.dense.close()

    def _tables(self, tokens: int, place: Optional[torch.Tensor]) -> None:
        at = 0
        for kind, s, n, width in tables_of(self.cfg, self.blocks, tokens):
            size = n * width
            t = torch.empty(size, dtype=torch.uint8, device=self.text.device) if place is None else place[at: at + size]
            if int(t.numel()) < size:
                raise RuntimeError(f"{MARK}: tables of {tokens} tokens for blocks {list(self.blocks)} do not fit into {int(place.numel())} bytes")
            t = t.view(n, width)
            getattr(self.state, kind)[s] = t if kind == "rows" else t.view(D.KEY_DTYPE)
            at += -(-size // ALIGN) * ALIGN

    def _projected(self, l: int, upd: torch.Tensor, site: str = "mixer") -> torch.Tensor:
        """:meth:`V41Text.projected` on a card without the runtime of the projection: the strength comes with the piece."""
        if self.strength is None:
            return upd
        ent = self.dense.directions().get((l, site))
        if ent is None:
            return upd
        from flliper.srt.projection.kernel import project_rows_

        return project_rows_(upd, ent[0], self.strength, ent[1], _projection.ALL_ROWS)

    # -- a piece
    def run(self, seg: Segment, p: Any, parts: Parts, supply: Any) -> Tuple[Parts, Parts]:
        """The segment's blocks over the piece ``p``: (what goes on, what goes home). ``supply`` has been begun for these blocks and is ended by the caller; every block is added once, whatever it raises goes through.
        Nothing here waits for the card. What goes on lies in the memory ``parts`` came in: that is free when what goes on has been read."""
        c, st, text = self.cfg, self.state, self.text
        if st is None:
            raise RuntimeError(f"{MARK}: a piece without a prompt")
        self._take(seg, p, parts)
        h, scale, pre = parts["h"], parts.get("scale"), parts["pre"]
        comes, self.comes = self.comes, ()
        if self.wide and scale is not None:
            for _rows, ev in comes:
                if ev is not None:
                    torch.cuda.current_stream(h.device).wait_event(ev)
            comes = ()
            h, scale = widened(h, scale), None
        part = Part(text, supply, st, p.first, p.tail, h, scale, pre, parts.get("pick"), self._rows(p), self.range(), comes)
        h = scale = pre = None
        clock = supply.clock
        backs = PD.timed(clock, text) if getattr(clock, "card", None) is not None else []
        try:
            for l in range(seg.first, seg.end):
                part.block(l)
            if seg.end == self.last:
                part.sources(self.last)
        finally:
            for back in backs:
                back()
        clock.mark("dense")
        return self._on(seg, p, parts, part), self._home(seg, p)

    def _rows(self, p: Any) -> Any:
        """The piece's Engram rows (:class:`Home`)."""
        return None

    def _take(self, seg: Segment, p: Any, parts: Parts) -> None:
        """What has come for this card's tables and windows. (A window is read by this very piece, and what the piece leaves takes its place: no copy.)"""
        c, st = self.cfg, self.state
        self.strength = parts.get("strength")
        for name, t in parts.items():
            kind, _, l = name.rpartition(".")
            if kind in ("rows", "keys"):
                l, at = int(l), (p.first + p.n) // c.ratios[int(l)] - int(t.shape[0])
                known = max(0, p.first // c.ratios[l] - at) if self.home else 0                   # (at home the tables are the state's: what it stands behind nobody writes again)
                self._put(kind, l, at + known, t[known:])
            elif kind in ("past.rows", "past.keys") and seg.first <= int(l) < seg.end:
                self._put(kind[5:], int(l), 0, t)
            elif kind == "window" and seg.first <= int(l) < seg.end:
                st.window[int(l)] = t

    def _put(self, kind: str, s: int, at: int, t: torch.Tensor) -> None:
        if int(t.shape[0]):
            self.state.put(getattr(self.state, kind), s, at, t if kind == "rows" else t.view(D.KEY_DTYPE))

    def _table(self, kind: str, s: int, a: int, e: int) -> torch.Tensor:
        t = getattr(self.state, kind)[s][a:e]
        return t if kind == "rows" else t.view(torch.uint8)

    def _on(self, seg: Segment, p: Any, parts: Parts, part: Part) -> Parts:
        c, behind = self.cfg, seg.end < self.last
        if not behind and not part.ends:
            return {}
        h, scale, pre = part.h, part.scale, part.pre
        if not behind:
            h, scale, pre = h[-part.ends:], None if scale is None else scale[-part.ends:], pre[-part.ends:]
        if scale is None and (behind or not self.home):
            h, scale = packed(h, self.range())
        on = {"h": h, "pre": pre}
        if scale is not None:                                # (the prompt's end of a card that has them in fp32 stays there)
            on["scale"] = scale
        need = reads(c, seg.end, self.last if behind else c.layers)
        if need.pick:
            on["pick"] = part.picks()[-int(h.shape[0]):]
        if not behind:
            return on
        for kind, sources in (("rows", need.rows), ("keys", need.keys)):
            for s in sorted(sources):
                a, e = 0 if p.piece == 0 else p.first // c.ratios[s], (p.first + p.n) // c.ratios[s]
                if e > a:
                    on[f"{kind}.{s}"] = self._table(kind, s, a, e)
        for name, t in parts.items():                        # (what segments further on have to know)
            kind, _, l = name.rpartition(".")
            if name == "strength" or kind in ("window", "past.rows", "past.keys") and int(l) >= seg.end:
                on[name] = t
        return on

    def _home(self, seg: Segment, p: Any) -> Parts:
        c, st = self.cfg, self.state
        out = {f"window.{l}": st.window[l] for l in range(seg.first, seg.end)}
        for s in c.kv_sources:
            if not (seg.first <= s < seg.end or s == seg.end == self.last):
                continue
            a, e = p.first // c.ratios[s], (p.first + p.n - (p.tail if s == self.last else 0)) // c.ratios[s]
            if e > a and not self.home:
                out[f"rows.{s}"], out[f"keys.{s}"] = (self._table(k, s, a, e) for k in ("rows", "keys"))
            if st.open[s] is not None:
                out[f"open.{s}.v"], out[f"open.{s}.g"] = st.open[s]
        out.update((f"tapped.{l}", t) for l, t in st.tapped.items() if p.tail and seg.first <= l < seg.end)
        return out

    # -- for the plan, the books and the rehearsal
    def bytes(self, blocks: Sequence[int], width: int, tokens: int = 0) -> Dict[str, int]:
        """What a partner card has to have room for, for ``blocks``, pieces of ``width`` tokens and a prompt of ``tokens`` (0 = one piece), beside its experts' ring and kernel:
        weights and tables (of all the prompt's tokens), as :meth:`open` wants them;
        link = the place a piece comes to and is computed in, and table = a token more in front of the prompt's first piece, which brings the compressed rows of these, too;
        home = what goes home of a piece (it travels with it through the cards behind);
        work = what stands at the most of what is allocated meanwhile: the experts' rows, sums and routes; of one range a launch's queries and answers in the attention with what stands beside them, or the streams in fp32
        with what a sublayer reads and what the one before has read (:meth:`_small`: not where they are read as they lie; a search takes as much); the unpacked weights; the windows. (What test_deepseek_v41_stage_bytes_1228 finds by running the code. An allocator needs some more room for it, and a sample's own bytes come on top.)"""
        c, n, blocks = self.cfg, int(width), sorted(set(int(b) for b in blocks))
        needs, step = [reads(c, b, self.last) for b in blocks if b - 1 not in blocks] or [Reads(set(), set(), False)], min(n, self.range())
        rows = max(sum(row_bytes(c, s) for s in need.rows) + sum(key_bytes(c, s) for s in need.keys) for need in needs)
        found = 2 * 4 * c.index_topk if any(b in c.index_sources for b in blocks) else 0                       # (the picks of a search here, a range each, and joined for the next card)
        home = len(blocks) * 4 * c.head_dim * (c.window - 1 + (8 if self.dense is None else self.dense.back)) + n * sum(row_bytes(c, s) + key_bytes(c, s) for s in c.kv_sources if s in blocks)
        attends = 4 * c.heads * c.head_dim * min(step, D.ATTEND_ROWS) + 9 * c.hidden * step
        dense = attends if self._small() and not found else max(attends, step * (4 * c.hidden * (c.hc + 2) + 1024))
        return {"weights": 0 if self.dense is None else self.dense.bytes(blocks), "tables": sum(-(-m * w // ALIGN) * ALIGN for _k, _s, m, w in tables_of(c, blocks, max(n, int(tokens)))),
                "link": n * (token_bytes(c, any(need.pick for need in needs)) + rows), "table": rows, "home": home,
                "work": n * (6 * c.hidden + 40 * c.top_k + found + 4 * c.hc * (c.hc + 1) + (4 * c.hc * c.hidden if self.wide else 0)) + dense + 2 * home
                + (0 if self.dense is None else self.dense.scratch_bytes())}

    def _small(self) -> bool:
        """Are the streams read and written in fp16, where they lie? Once the card is known (:meth:`Dense.ready`); until then, and where it has no such launches, there is a copy of a range in fp32 to pay for."""
        dev = self.text.device if self.home else getattr(self.dense, "device", None)
        return dev is not None and dev.type == "cuda" and not self.wide and streams(dev) is not None

    def probes(self) -> List[Tuple[int, int]]:
        """The shortest runs of blocks that launch every kernel a card may meet here, sources and their search only where this card has some."""
        c = self.cfg
        mine = self.blocks or tuple(b for b in range(self.last) if b not in c.engram_layers)
        seen: Dict[str, int] = {}
        for b in sorted(mine, key=lambda b: (b != self.last - 1, b)):                       # (the last block has the last source's rows behind it)
            seen.setdefault(kind(c, b), b)
        return [(b, b + 1) for b in sorted(seen.values())]

    def sample(self, seg: Segment, n: int, device: Any) -> Parts:
        """What ``n`` tokens at a prompt's beginning would bring for a segment."""
        c, need = self.cfg, reads(self.cfg, seg.first, self.last)
        out = {"h": torch.zeros((n, c.hc, c.hidden), dtype=HALF, device=device), "scale": torch.ones((n, c.hc), dtype=torch.float32, device=device),
               "pre": torch.zeros((n, c.hc), dtype=torch.float32, device=device)}
        out["pre"][:, 0] = 1.0
        rows = {s: n // c.ratios[s] for s in need.rows}
        if need.pick:
            k = max(1, min(c.index_topk, *rows.values()))
            out["pick"] = torch.arange(k, dtype=torch.int32, device=device).expand(n, -1).contiguous()
            seen = (torch.arange(n, device=device) + 1) // min(c.ratios[s] for s in need.rows)
            out["pick"].masked_fill_(out["pick"] >= seen[:, None], -1)
        out.update((f"rows.{s}", torch.zeros((m, D.row_bytes(c.head_dim)), dtype=torch.uint8, device=device)) for s, m in rows.items() if m)
        out.update((f"keys.{s}", torch.zeros((rows[s], c.index_dim), dtype=torch.uint8, device=device)) for s in need.keys if rows[s])
        if _projection.manifest() is not None:               # (a server that may be asked for the projection: its directions are read and its launch is made here, not in the first prompt that wants it)
            out["strength"] = torch.zeros(1, dtype=torch.float32, device=device)
        return out


class Home(Stage):
    """The card the prompt is fed on and whose state goes on behind it. ``text`` = its text model, whole."""

    home = True

    def __init__(self, text: D.V41Text, rank: int = 0):
        super().__init__(text.cfg, lambda _blocks, _device, _room: text)
        self.text, self.rank, self.blocks = text, int(rank), tuple(range(text.cfg.layers))
        self.cut: Tuple[Segment, ...] = ()
        self.asked: Dict[int, Any] = {}                      # (a piece: its Engram rows, a block; of every table once)
        self.grams: Dict[int, Any] = {}
        self.came: Dict[int, Parts] = {}

    def range(self) -> int:
        return PD.rows_a_range()

    def begin(self, st: D.V41State, cut: Sequence[Segment]) -> None:
        """A prompt goes on behind ``st`` in the segments ``cut``. The stage's windows and open groups are its own, a piece or more ahead of the state's; the tables are the state's."""
        self.drop()
        if st.pos % max(self.cfg.ratios):
            raise ValueError(f"{MARK}: a prompt goes on at {st.pos}, in the middle of a group")
        if [b for s in cut for b in range(s.first, s.end)] != list(range(self.last)):
            raise ValueError(f"{MARK}: {[tuple(s) if isinstance(s, tuple) else (s.rank, s.first, s.end) for s in cut]} are not the blocks 0..{self.last - 1} in their order")
        away = [b for s in cut if s.rank != self.rank for b in range(s.first, s.end) if b in self.text.taps]
        if away:                                             # (DeepSeek-V4.1-Flash's drafter reads the streams in front of blocks 37 to 39, a pipeline ends with block 19)
            raise ValueError(f"{MARK}: the drafter reads blocks {away} of a prompt's end, which no other card keeps for it")
        self.cut = tuple(cut)
        self.state = dataclasses.replace(st, window=list(st.window), open=dict(st.open), tapped={}, place=None)
        self.state.ahead, st.ahead = st.ahead, None

    def drop(self) -> None:
        """Nothing more comes: what is under way counts for nothing."""
        table = {} if self.text.engram is None else getattr(self.text.engram, "table", {})
        for asked in self.asked.values():
            for t, rows in zip((table[l] for l in self.cfg.engram_layers), asked):
                getattr(t, "under_way", {}).pop(id(rows), None)
        self.state = self.strength = None
        self.asked, self.grams, self.came, self.cut = {}, {}, {}, ()

    close = drop

    def _stretch(self, segment: int) -> Tuple[int, int]:
        """The blocks of other cards from ``segment`` on, up to the next one at home."""
        own = next((s.first for s in self.cut[segment:] if s.rank == self.rank), self.last)
        return (self.cut[segment].first if segment < len(self.cut) else self.last), own

    def _past(self, segment: int) -> Parts:
        """What the cards from ``segment`` on have to know of the tokens in front of the prompt's first piece."""
        c, st, (a, e) = self.cfg, self.state, self._stretch(segment)
        out: Parts = {f"window.{l}": st.window[l] for l in range(a, e) if st.window[l] is not None}
        for s in c.kv_sources:
            if a <= s < e and st.pos // c.ratios[s]:
                out[f"past.rows.{s}"], out[f"past.keys.{s}"] = (self._table(k, s, 0, st.pos // c.ratios[s]) for k in ("rows", "keys"))
        return out

    def feed(self, p: Any, ids: torch.Tensor, embeds: Callable[[], torch.Tensor], coming: Optional[torch.Tensor] = None) -> Parts:
        """What the first segment gets of the piece ``p`` with the tokens ``ids``, one piece behind the other. ``coming`` = the tokens behind it, whose Engram rows are read meanwhile, or who reads the
        whole prompt's (``deepseek_v41_rows.Rows``). (The rows of a piece stand in the
        host's memory until it is through the last block that reads some, 6 KiB a token and block.)"""
        c, st, text, n = self.cfg, self.state, self.text, int(ids.shape[0])
        if p.first + n > c.max_positions:
            raise ValueError(f"{p.first} + {n} tokens exceed the model's {c.max_positions} positions")
        if text.pictured(ids) is not None:                   # (nobody tells the other cards which tokens they are, and their routers have the text's bias alone)
            raise ValueError(f"{MARK}: an image among the tokens {p.first} .. {p.first + n - 1}: the pipeline reads text")
        if coming is not None and not isinstance(coming, torch.Tensor):                       # (who reads the whole prompt's rows, in the order this card needs them)
            self.asked[p.piece], st.ngram = coming.take(p.piece)
        elif text.engram is not None:
            hashes, ahead, st.ahead = text.engram.hashes(ids, st), st.ahead, None
            self.asked[p.piece] = text.engram.ask_all([hashes], ahead)[0]
            text._ahead(coming, st)
        self.grams[p.piece] = st.ngram
        x, step = embeds(), self.range()
        pre = torch.zeros((n, c.hc), dtype=torch.float32, device=x.device)
        pre[:, 0] = 1.0
        if self.wide:
            out = {"h": x.float()[:, None].repeat(1, c.hc, 1), "pre": pre}
            if self.cut[0].rank != self.rank:
                out["h"], out["scale"] = packed(out["h"], step)
        else:
            out = {**dict(zip(("h", "scale"), spread_out(x, c.hc, step))), "pre": pre}
        s = self._asks()
        if s:
            out["strength"] = torch.tensor([s], dtype=torch.float32, device=x.device)
        if p.piece == 0 and self.cut[0].rank != self.rank:
            out.update(self._past(0))
        return out

    def _asks(self) -> float:
        """The strength of the projection the request asks for (this card's own text applies it by its batch)."""
        reqs = getattr(self.text.batch, "reqs", None) or ()
        return _projection.scale_of(reqs[0]) if _projection.runtime() is not None and len(reqs) else 0.0

    def _rows(self, p: Any) -> Any:
        return self.asked.get(p.piece)

    def run(self, seg: Segment, p: Any, parts: Parts, supply: Any) -> Tuple[Parts, Parts]:
        on, home = super().run(seg, p, parts, supply)
        if p.piece == 0 and seg.end < self.last:
            on.update(self._past(self.cut.index(seg) + 1))
        self.came.setdefault(p.piece, {}).update(home)       # (its own: they stand in no place that anybody else takes)
        if not any(l >= seg.end for l in self.cfg.engram_layers):
            self.asked.pop(p.piece, None)
        return on, home

    def arrived(self, piece: int, home: Mapping[str, torch.Tensor]) -> None:
        """What another card's stage gave for the state, whenever it comes; copied out of where it came."""
        self.came.setdefault(int(piece), {}).update((k, t.clone()) for k, t in home.items())

    def commit(self, st: D.V41State, p: Any) -> None:
        """The piece ``p`` is through all segments and everything of it is here: ``st`` moves on behind it, as if this card had computed it alone. Whole, or not at all: whatever may fail (what is not here, memory that is
        asked for) comes first, and until then neither ``st`` nor what it refers to has changed. Its windows stand in places of their own (:attr:`V41State.place`), and whoever remembers the state as it was
        remembers these places, not what was in them."""
        c, got = self.cfg, self.came.get(p.piece, {})
        lack = [f"window.{l}" for l in range(self.last) if f"window.{l}" not in got]
        opens = {s: (p.first + p.n - (p.tail if s == self.last else 0)) % c.ratios[s] for s in c.kv_sources}
        lack += [f"open.{s}" for s, n in opens.items() if (n and f"open.{s}.v" not in got)]
        lack += [f"rows.{s}" for i in self.cut for s in c.kv_sources if i.rank != self.rank and (i.first <= s < i.end or s == i.end == self.last) and f"rows.{s}" not in got
                 and (p.first + p.n - (p.tail if s == self.last else 0)) // c.ratios[s] > p.first // c.ratios[s]]
        if lack or st.pos != p.first:
            raise RuntimeError(f"{MARK}: piece {p.piece} at {p.first} cannot end: the state is at {st.pos}, not here: {', '.join(lack[:4]) or 'nothing'}")
        for s in c.kv_sources:                               # (behind the state's position, where nobody reads yet; a table that grows is another one with the same rows)
            if f"rows.{s}" in got:
                a = p.first // c.ratios[s]
                st.put(st.rows, s, a, got[f"rows.{s}"])
                st.put(st.keys, s, a, got[f"keys.{s}"].view(D.KEY_DTYPE))
        new = dataclasses.replace(st, pos=p.first + p.n, ngram=self.grams[p.piece], open={s: (got[f"open.{s}.v"], got[f"open.{s}.g"]) if n else None for s, n in opens.items()},
                                  window=[got[f"window.{l}"] if l < self.last else None for l in range(c.layers)],               # (behind the lower blocks no row is read again: the prompt's end holds every one that counts)
                                  tapped={**st.tapped, **{int(k[7:]): t for k, t in got.items() if k.startswith("tapped.")}})
        new.keep()                                           # (the places are written over last, and nothing below asks for memory)
        st.__dict__.update(vars(new))
        self.grams.pop(p.piece), self.came.pop(p.piece)

    def tail(self, on: Parts) -> Tuple[List[torch.Tensor], Dict[str, torch.Tensor]]:
        """What :meth:`V41Text.rest` reads, out of what the last segment handed on of the prompt's last piece: copies, that memory goes back behind the prompt."""
        return [widened(on["h"], on["scale"]) if "scale" in on else on["h"].clone(), on["pre"].clone()], ({"pick": on["pick"].to(torch.int64, copy=True)} if "pick" in on else {})


# ---- sizes ---------------------------------------------------------------------------------------------------------------------------------------------
def kind(c: D.V41Config, b: int) -> str:
    """What a block's dense part costs goes by this (``formhp_pd_plan.Block.kind``)."""
    return "window" if not c.ratios[b] else "source" if b in c.kv_sources else "search" if b in c.index_sources else "reads"


def token_bytes(c: D.V41Config, picks: bool = True) -> int:
    """Of a token from card to card beside the compressed rows: the streams with their scales, the weights they are read with, the picks."""
    return c.hc * (2 * c.hidden + 4 + 4) + (4 * c.index_topk if picks else 0)


def row_bytes(c: D.V41Config, s: int) -> int:
    """A token's share of a compressed row of source ``s``."""
    return D.row_bytes(c.head_dim) // c.ratios[s]


def key_bytes(c: D.V41Config, s: int) -> int:
    return c.index_dim // c.ratios[s]


def tables_of(c: D.V41Config, blocks: Sequence[int], tokens: int) -> List[Tuple[str, int, int, int]]:
    """(rows or keys, source, rows, bytes a row) of every table a card with ``blocks`` keeps for a prompt of ``tokens`` tokens."""
    rows = sorted({c.source_of(b) for b in blocks if c.ratios[b]} - {-1})
    keys = sorted({c.source_of(b) for b in blocks if c.ratios[b] and b in c.index_sources} | {s for s in rows if s in blocks})
    return [(kind, s, int(tokens) // c.ratios[s], w) for kind, some, w in (("rows", rows, D.row_bytes(c.head_dim)), ("keys", keys, c.index_dim)) for s in some if int(tokens) // c.ratios[s]]


def carry(c: D.V41Config, block: int, at: int, last: Optional[int] = None) -> int:
    """Bytes beside a piece's own that a hand-over in front of ``block`` holds in a prompt's first piece, ``at`` tokens in front of it (``formhp_pd_plan.Model.carry``)."""
    need = reads(c, block, max(c.kv_sources) if last is None else last)
    return int(at) * (sum(row_bytes(c, s) for s in need.rows) + sum(key_bytes(c, s) for s in need.keys))


def blocks_of(c: D.V41Config, dense: Any = None, home: int = 0, sources_at_home: bool = True) -> Tuple[Block, ...]:
    """The lower blocks for ``formhp_pd_plan.Model``: those with Engram rows on the home card alone, sources of compressed rows too unless the plan may give them away."""
    return tuple(Block(experts=c.experts, per_token=c.top_k, kind=kind(c, b), dense_bytes=0 if dense is None else dense.bytes([b]),
                       only=(home,) if b in c.engram_layers or sources_at_home and b in c.kv_sources else ()) for b in range(max(c.kv_sources)))


# ---- the dense weights ---------------------------------------------------------------------------------------------------------------------------------
class Dense:
    """The weights of a block beside its routed experts on a partner card, read out of the checkpoint's files when a prompt opens the stage: 104 MiB a block there, 118 where it is a source, and some more on the card, where the
    small ones stand in fp32 (:meth:`bytes`). The host's RAM holds nothing of them but the system's own cache of the files. ``back`` = :attr:`V41Text.back` of the home card's text: its windows are as long as these."""

    def __init__(self, cfg: D.V41Config, model_dir: str, back: int = 0):
        self.cfg, self.dir, self.back = cfg, str(model_dir), int(back)
        #: the packed matrices and what multiplies by them (``expfmt/kernel_impl/exl3_dense.PackedDense``), and the plain tensors, while a prompt runs
        self.packed: Any = None
        self.plain: Dict[str, torch.Tensor] = {}
        self.device: Any = None
        self._names: Optional[Dict[str, Dict[str, Any]]] = None
        self._dirs: Any = None

    # -- what there is
    def names(self) -> Dict[str, Dict[str, Any]]:
        """{tensor: its file, dtype, shape, bytes and where they begin} of all dense tensors of the blocks, out of the files' headers."""
        if self._names is None:
            with open(os.path.join(self.dir, "model.safetensors.index.json")) as f:
                where = json.load(f)["weight_map"]
            mine: Dict[str, List[str]] = {}
            for n, f in where.items():
                if n.startswith("layers.") and ".ffn.experts." not in n and not n.endswith((".mul1", ".mcg", ".bias_vl", ".compressor.ape")):
                    mine.setdefault(f, []).append(n)
            got = {}
            for name, ns in mine.items():
                with open(os.path.join(self.dir, name), "rb") as f:
                    size = struct.unpack("<Q", f.read(8))[0]
                    head = json.loads(f.read(size))
                for n in ns:
                    a, e = head[n]["data_offsets"]
                    got[n] = {"file": name, "dtype": _DTYPES[head[n]["dtype"]], "shape": tuple(head[n]["shape"]), "bytes": e - a, "at": 8 + size + a}
            self._names = got
        return self._names

    def needed(self, blocks: Sequence[int]) -> List[str]:
        """Of the block behind the lower ones what writes its compressed rows, if the last lower one is among ``blocks``: whoever computes that one writes them, too."""
        last, mine = max(self.cfg.kv_sources), set(blocks)
        tail = (f"layers.{last}.attn_norm.", f"layers.{last}.attn.compressor.", f"layers.{last}.attn.indexer.wk.", f"layers.{last}.attn.indexer.k_norm.") if last - 1 in mine else ()
        return [n for n in self.names() if int(n.split(".", 2)[1]) in mine or n.startswith(tail or ("-",))]

    @staticmethod
    def _stands(name: str, e: Mapping[str, Any]) -> int:
        """Bytes on the card: what a block's arithmetic reads in fp32 stands so."""
        from flliper.srt.expfmt.kernel_impl.exl3_dense import PARTS

        n = 1
        for k in e["shape"]:
            n *= int(k)
        return 4 * n if name.rpartition(".")[2] not in PARTS and n <= WIDEN else int(e["bytes"])

    def bytes(self, blocks: Sequence[int]) -> int:
        """Of ``blocks``' weights as they lie on the card."""
        names = self.names()
        return sum(-(-self._stands(n, names[n]) // ALIGN) * ALIGN for n in self.needed(blocks))

    def scratch_bytes(self) -> int:
        """The places of unpacked matrices: the widest one's and the output groups' (:meth:`open`)."""
        some = {n: e["shape"] for n, e in self.names().items() if n.startswith(f"layers.{max(self.cfg.kv_sources) - 1}.") and n.endswith(".trellis")}
        wide = max((s[0] * s[1] * 256 for n, s in some.items() if ".attn.wo_a.slice." not in n), default=0)
        return 2 * (wide + sum(s[0] * s[1] * 256 for n, s in some.items() if ".attn.wo_a.slice." in n))

    # -- on the card
    def ready(self, device: Any) -> None:
        """At the start of the server: what is found out or built once, and what stays on the card for good (a few KiB, outside any prompt's memory)."""
        from flliper.srt.models import deepseek_v41_prompt_attn as attn
        from flliper.srt.models import deepseek_v41_streams

        self.names()
        dev = torch.device(device)
        self.device = dev = torch.device("cuda", torch.cuda.current_device()) if dev.type == "cuda" and dev.index is None else dev
        if dev.type == "cuda":
            D._lut(dev)
            attn.prepare(dev)
            deepseek_v41_streams.of(dev, wait=True)          # (its look at itself takes memory: here, not in a prompt's room)
        if _projection.manifest() is not None:
            self._projects(dev)

    def _projects(self, dev: Any, rows: int = 1024) -> None:
        """The projection's launch on this card against the plain formula, for as many rows as a range has at the least (fewer are another kernel): the host's card has looked at itself (``projection.Runtime.selftest``),
        the others have no such runtime. Raises where they differ: a card that would compute another model is no stage. (Type and device are said at every tensor: while a server loads a model torch's default type is the
        model's own.)"""
        from flliper.srt.projection.kernel import project_rows_, project_rows_reference

        g, some = torch.Generator("cpu").manual_seed(6), 8
        made = lambda *shape: torch.randn(shape, generator=g, dtype=torch.float32, device="cpu")   # noqa: E731
        y = made(some, self.cfg.hidden).to(dev).repeat(rows // some, 1)
        d, strength = torch.nn.functional.normalize(made(self.cfg.hidden), dim=0).to(dev), torch.full((1,), 0.75, dtype=torch.float32, device=dev)
        want = project_rows_reference(y[-some:].clone(), d, strength, 0.9, _projection.ALL_ROWS)
        got = project_rows_(y, d, strength, 0.9, _projection.ALL_ROWS)[-some:]
        off = float((got - want).norm() / want.norm())
        if not off < 2e-3:
            raise RuntimeError(f"{MARK}: the projection on {dev} is {off:.2e} off its formula")
        logger.info("%s: the projection is right on %s (%.1e from its formula)", MARK, dev, off)

    def text(self, blocks: Sequence[int], device: Any, room: Any = None) -> D.V41Text:
        """``room`` = uint8 of the card these weights shall lie in (:meth:`bytes`), or None = memory of their own."""
        from flliper.srt.expfmt.kernel_impl.exl3_dense import PackedDense
        from flliper.srt.models.deepseek_v41_kernels import equip

        dev, names, need, t0 = torch.device(device), self.names(), self.needed(blocks), time.perf_counter()
        self.device = torch.device("cuda", torch.cuda.current_device()) if dev.type == "cuda" and dev.index is None else dev
        total, packed, plain, jobs, at = self.bytes(blocks), PackedDense(self.device), {}, [], 0
        if room is None:
            room = torch.empty(total, dtype=torch.uint8, device=self.device)
        if int(room.numel()) < total:
            raise RuntimeError(f"{MARK}: {total} bytes of dense weights for blocks {list(blocks)}, a place of {int(room.numel())}")
        for n in need:
            jobs.append((n, at, self._stands(n, names[n])))
            at += -(-jobs[-1][2] // ALIGN) * ALIGN
        host = self._read(jobs, total)
        t1 = time.perf_counter()
        room[:total].copy_(host)
        for n, a, size in jobs:
            e = names[n]
            own = room[a: a + size].view(e["dtype"] if size == e["bytes"] else torch.float32).view(e["shape"])
            if not packed.put(n, own):
                plain[n] = own
        self.packed, self.plain, host = packed, plain, None
        t2 = time.perf_counter()
        text = D.V41Text(self.cfg, packed.lin, self._get, _nobody, self.device, None)
        text.raw, text.back = plain.__getitem__, self.back   # (no ``taps``: the drafter reads none of a pipeline's blocks, :meth:`Home.begin` sees to it)
        if self.device.type == "cuda":
            equip(text, packed)
        logger.info("%s: the dense weights of blocks %s on %s, %.0f MiB: read in %.0f ms, copied in %.0f", MARK, ", ".join(str(b) for b in blocks), self.device, total / 2**20, 1e3 * (t1 - t0), 1e3 * (t2 - t1))
        return text

    def _get(self, name: str) -> torch.Tensor:
        t = self.plain[name]
        return t if t.dtype == torch.float32 else t.float()

    def _read(self, jobs: Sequence[Tuple[str, int, int]], total: int) -> torch.Tensor:
        """The tensors ``jobs`` = [(name, where, bytes)] as they will lie on the card, in the host's memory for the moment."""
        out, names, files = torch.empty(total, dtype=torch.uint8), self.names(), {}

        def one(job: Tuple[str, int, int]) -> None:
            n, a, size = job
            e = names[n]
            to = out[a: a + size] if size == e["bytes"] else torch.empty(e["bytes"], dtype=torch.uint8)
            view, got = memoryview(to.numpy()), 0
            while got < e["bytes"]:
                k = os.preadv(files[e["file"]], [view[got:]], e["at"] + got)
                if k <= 0:
                    raise OSError(f"{e['file']}: {n} ends after {got} of {e['bytes']} bytes")
                got += k
            if size != e["bytes"]:
                out[a: a + size].view(torch.float32).copy_(deepseek_v41_router.exact(n, to.view(e["dtype"])))

        try:
            for n, _a, _size in jobs:
                f = names[n]["file"]
                if f not in files:
                    files[f] = os.open(os.path.join(self.dir, f), os.O_RDONLY)
            with ThreadPoolExecutor(READERS, thread_name_prefix="ds41-dense") as pool:
                list(pool.map(one, sorted(jobs, key=lambda j: -j[2])))
        finally:
            for fd in files.values():
                os.close(fd)
        return out

    def open(self) -> None:
        """The places of unpacked matrices, in the memory that is current, until :meth:`close`."""
        block = min(int(n.split(".", 2)[1]) for n in self.packed.packed)
        self.packed.open([f"layers.{block}.attn.wo_a.slice.{g}" for g in range(self.cfg.groups)])

    def close(self) -> None:
        if self.packed is not None:
            self.packed.close()
        self.packed, self.plain, self._dirs = None, {}, None

    def directions(self) -> Dict[Tuple[int, str], Tuple[torch.Tensor, float]]:
        """The projection's directions (``flliper.srt.projection``) of the blocks on this card."""
        if self._dirs is None:
            from flliper.srt.projection.artifact import read_directions

            m = _projection.manifest()
            all_ = {} if m is None else read_directions(m)
            mine = set() if self.packed is None else {int(n.split(".", 2)[1]) for n in self.packed.packed}
            if m is None:
                raise RuntimeError(f"{MARK}: a strength of the projection without its directions")
            self._dirs = {(x.layer, x.site): (all_[(x.layer, x.site)].to(self.device, torch.float32), float(x.strength)) for x in m.layers if x.layer in mine and (x.layer, x.site) in all_}
        return self._dirs


def _nobody(*_a: Any) -> torch.Tensor:
    raise RuntimeError(f"{MARK}: a stage's experts come from its supply")
