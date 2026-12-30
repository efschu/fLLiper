# SPDX-License-Identifier: Apache-2.0
"""A round of DeepSeek-V4.1 tokens with fixed shapes and fixed addresses: what a decode graph records.

The arithmetic is ``deepseek_v41.V41Text``'s; only the state is addressed differently. The raw rows of the last ``window`` tokens stand in a ring
(row = position mod ring), the compressed rows and index keys in tables as long as the context (one spare row behind them takes the write of a
group that is not finished yet), and the position is a tensor. A step computes ``wide`` tokens at once -- the known one and drafts behind it; which of
them stood is said by the position the next step starts at: the ring is longer than the window by the drafts of TWO rounds, so a dropped token's rows are
written over before anybody reads them and no row in reach was lost to it, also where a whole round is dropped (one launched ahead of the scheduler,
:mod:`deepseek_v41_ahead`). No shape depends on a value. The tables are the ones the prompt passes write into (:meth:`Fixed.state`), so entering a decode
copies the windows and the open groups only.

``width`` = how many tokens of context a recorded step scores. A graph is recorded per rung; the caller replays the smallest that covers the position."""

from __future__ import annotations

import functools
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from flliper.srt.formhp_talks import Part
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_index as index
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models.deepseek_v41_round_turn import Owed

#: compressed rows scored at once (fp32 copies of the keys: 32 MiB)
SCORE_ROWS = 65536


#: looks of the DRAFTER's gate: half a second (4 000 000 take 3.6 to 3.8 s on a 5090, 0.92 us each). A net only: what the drafter does not get costs its proposals, not a wrong token, and whoever stands because it
#: stands goes on then. In ordinary work the card stands 40 ms between two rounds at the most, that wait in it. How often the drafter gave up is in the rounds' line and has to be 0 (DS41 rounds)
DRAFT_LOOKS = 550_000


class Gate:
    """Rows a recording reads may come behind its launch. In front of the first kernel that reads them it waits for the host's word (one warp), then takes them from the host's memory: a round goes out
    as soon as its tokens are known, their Engram rows are read from the file while it computes the block before, those of the embedding likewise if they are not at hand (deepseek_v41_embed).

    WHOSE ROWS. There is one place in the host's memory for them, and the host lays the next round's there. It may do that when the card is through with this one's: it has waited for a word that lies behind the
    reading. If that wait ever goes missing the round reads rows of a later one, whole or in part, and nothing it computes says so. So the host names the round whose rows it begins to lay, in front of the first
    byte (:meth:`begin`), and the card looks at that name behind the reading of the last one: a later round's = some of the rows may be its, and the round is worth as much as one that never got any.

    ``card`` = the rows' place on the card, the first of them come from the host every time; ``expect`` [1] on the card = the number of the round that is launched, written in front of it. The kernel is
    the one that has held Qwen's rounds for their table rows since September (models/qwen4_exp_ple_decode_pread, fnFL2 H69)."""

    #: looks at the host's word before it goes on without the rows: 4 to 8 s (32 000 took 30 to 60 ms), a partner card gives a round up after 10. :attr:`count` says it, what is computed from
    #: them is worth nothing then
    LOOKS = 4_000_000

    def __init__(self, card: torch.Tensor, expect: torch.Tensor, looks: Optional[int] = None):
        if looks is not None:
            self.LOOKS = int(looks)
        from flliper.srt.formhp_capture_gate import gated_pin_if

        raw, cuda = {2: torch.int16, 4: torch.int32}[card.element_size()], bool(card.is_cuda)
        self.card, self.expect, self._to = card, expect, card.view(raw)
        self.host, self.word = (gated_pin_if(cuda, torch.zeros, s, dtype=t, what="deepseek_v41_step.Gate") for s, t in ((tuple(card.shape), raw), ((2,), torch.int64)))
        #: the host's side (numpy has no bf16: its bits, int16); its words: the round whose rows are all there, the one whose rows it has begun to lay
        self.rows, self._word = (self.host if card.dtype == torch.bfloat16 else self.host.view(card.dtype)).numpy(), self.word.numpy()
        #: by the kernels: rounds that were let through; that did not get their rows, for whichever reason; that found a later one's begun
        self.count, self.go = (torch.zeros(k, dtype=torch.int32, device=card.device) for k in (3, 1))
        self._from, self.at = self.host, torch.tensor([int(self.word.data_ptr())], dtype=torch.int64, device=card.device)
        if cuda:
            if not (self.host.is_pinned() and self.word.is_pinned()):
                raise RuntimeError("no pinned memory for the rows of a round")
            from flliper.srt.layers.moe.formhp_zc import mapped_view

            self._from = mapped_view(int(self.host.data_ptr()), (self.host.numel() * self.host.element_size(),), (1,), card.device).view(raw).view(card.shape)

    # -- the host
    def begin(self, number: int) -> None:
        """What is laid from here on is round ``number``'s."""
        self._word[1] = number

    def lay(self, first: int, rows: Any) -> None:
        """``rows`` [k, ...] (numpy) from place ``first`` on, behind :meth:`begin`."""
        self.rows[first: first + len(rows)] = rows

    def open(self, number: int) -> None:
        """The rows of round ``number`` are all there."""
        if int(self._word[1]) != number:
            raise RuntimeError(f"DeepSeek-V4.1: the rows of round {number} are said to be there, those begun last are round {int(self._word[1])}'s")
        self._word[0] = number

    def opens(self, number: int) -> int:
        """Somebody else lays the rest of round ``number``'s rows and says so by himself, with that number at this address."""
        if int(self._word[1]) != number:
            raise RuntimeError(f"DeepSeek-V4.1: the rows of round {number} are on their way, those begun last are round {int(self._word[1])}'s")
        return int(self.word.data_ptr())

    # -- the recorded part
    def hold(self) -> None:
        from flliper.srt.models import qwen4_exp_ple_decode_pread as P

        P._ple_stage_gate_kernel[(1,)](self.expect, self.at, self.go, self.count, MAX_SPINS=self.LOOKS, num_warps=1)

    def wait(self, T: int) -> torch.Tensor:
        """The first ``T`` rows on the card."""
        if self.card.is_cuda:
            self.hold()
        elif int(self._word[0]) < int(self.expect):
            raise RuntimeError(f"the rows of round {int(self.expect)} are not there, those of round {int(self._word[0])} are")
        torch.add(self._from[:T], 0, out=self._to[:T])                            # (a kernel over the bits: it reads the host's memory where it lies)
        self.whose()
        return self.card[:T]

    def whose(self) -> None:
        """Behind the reading, a launch of its own: only then is all of it over."""
        if self.card.is_cuda:
            K.later(self.expect, self.at, self.count)
        elif int(self._word[1]) > int(self.expect):
            self.count[1:] += 1


def abreast(rows: List[torch.Tensor]) -> Any:
    """The Engram rows of some tokens, a tensor a block, as a gate holds them [tokens, blocks, ...] (numpy)."""
    import numpy as np

    return np.stack([r.numpy() for r in rows], 1)


def standing_rows(window: int, wide: int, back: int = 0, spare: int = 0, reads: int = 0) -> Tuple[int, int, int]:
    """Raw K rows a block in the places that stand from the start on: the rounds' ring, the windows between two pieces of a prompt, the drafter's ring (a stage). The allocations read this, and so does
    the plan's post for them (formhp_construct).

    A decode may go on from the first token of a step's first round with two more launched behind it (deepseek_v41_ahead.Ahead._settle): three rounds are written then, and it sees the ``window`` - 1 rows in front of them.

    ``reads`` = rows of the widest round that reads a prompt (deepseek_v41_read), 0 = there is none. It writes all of its rows before the first of them looks back, and those behind the prompt's end are rows as well: as many may
    be written over as there are, and what the prompt's end has in front of it stands still (the ``window`` - 1 rows, ``back`` of them more for the drafter where conversations are kept)."""
    return max(window + 3 * wide - 1 + spare, window - 1 + back + spare + reads if reads else 0), window - 1 + back, window + 3 * wide + back


#: of the tokens of an open group: the value and its score
OPEN = ("wkv", "wgate")


def open_rows(wide: int, reads: int = 0) -> int:
    """Tokens of open groups that are held: those of three rounds. A decode may go on from inside the first of a step's two (deepseek_v41_ahead.Ahead._settle), with a third one launched and dropped behind them. Or those of one
    round that reads a prompt (``reads`` rows), and the one its first token's group began with."""
    return max(3 * (int(wide) + 1), int(reads) + 2 if reads else 0)


#: tokens a search takes at once in a round that reads a prompt: as many as an answer's round of one conversation has, so that its scores (4 bytes a token and row of the table) take no more of the recordings' one pool
SEARCHED = 16


class Places:
    """Where the tokens of a round at ``pos`` [T] stand in the static buffers. Every block asks for the same, so each of these is worked out once, when it is first asked for. ``talk`` int64 [T] = the conversation
    each of them is of; an int = they are all of that one, and nothing is looked up by it; None = the buffers know one only."""

    def __init__(self, pos: torch.Tensor, ring: int, talk: Any = None):
        self.one = talk if isinstance(talk, int) else 0
        self.pos, self._rows, self._ring, self.talk = pos, ring, None, talk if torch.is_tensor(talk) else None
        self._away: Dict[int, torch.Tensor] = {}
        self._of: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._joins: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._turned: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def ring(self) -> torch.Tensor:
        """Their rows of the ring."""
        if self._ring is None:
            self._ring = self.pos % self._rows
        return self._ring

    def of(self, r: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """At compression ``r``: a token's group, and the groups that are closed behind it."""
        if r not in self._of:
            self._of[r] = self.pos // r, (self.pos + 1) // r
        return self._of[r]

    def joins(self, r: int, held: int, spare: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Of the ``held`` rows of open groups a token's own and [2 T] its group's; the table row its group is written to, ``spare`` while it is open."""
        k = (r, held, spare)
        if k not in self._joins:
            pos, group = self.pos, self.of(r)[0]
            self._joins[k] = (pos % held, (group[:, None] * r + torch.arange(r, device=pos.device)).flatten() % held, torch.where((pos + 1) % r == 0, group, spare))
        return self._joins[k]

    def away(self, all: torch.Tensor) -> Optional[torch.Tensor]:
        """Bytes from the first conversation's part of ``all`` [conversations, ...] to a token's own."""
        if self.talk is None:
            return None
        step = int(all.stride(0)) * all.element_size()
        if step not in self._away:
            self._away[step] = self.talk * step
        return self._away[step]

    def put(self, all: torch.Tensor, at: torch.Tensor, x: torch.Tensor) -> None:
        """The rows ``x`` into ``all`` [conversations, rows, ..], each into its own one's row ``at``."""
        if self.talk is None:
            all[self.one].index_copy_(0, at, x)
        else:
            all.index_put_((self.talk, at), x)

    def got(self, all: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
        """The rows ``at`` [T x k] (k a token, one behind the other) of the tokens' own conversations."""
        return all[self.one].index_select(0, at) if self.talk is None else all[self.talk.repeat_interleave(int(at.shape[0]) // int(self.pos.shape[0]), output_size=int(at.shape[0])), at]

    def turned(self, r: int, rope: D.Rope) -> Tuple[torch.Tensor, torch.Tensor]:
        """The angles of the groups' first tokens (every compressed row is turned by the one ``rope``)."""
        if r not in self._turned:
            self._turned[r] = rope.at(self.of(r)[0] * r)
        return self._turned[r]


class Stands:
    """What stands in the rings of one conversation: the state whose windows they are, None = nobody's; the positions whose raw rows are there run from ``since`` to ``top``, as far back as a ring reaches."""

    __slots__ = ("owner", "since", "top")

    def __init__(self) -> None:
        self.owner, self.since, self.top = None, 0, -1


class Fixed:
    """The static buffers of the rounds. :attr:`window`, :attr:`rows`, :attr:`keys` and :attr:`open` are those of ONE conversation, the one everything outside a recording is about; what is recorded reads and
    writes ``_all``, the same of every conversation there may be ([conversations, ...], as far apart as they lie): a token's own is one of the round's words, and one recording serves all of them."""

    #: blocks before which the drafter reads the mean of the streams (dspark_target_layer_ids); () = nothing is kept
    taps: Tuple[int, ...] = ()
    #: None = a round's Engram rows stand in :attr:`engram` before it is launched
    gate: Optional[Gate] = None
    #: where a round's hyper-connections run beside their sublayers (deepseek_v41_beside); None = in front of them
    beside: Any = None
    #: a round's attention in two launches (deepseek_v41_round_attn); None = in eight
    joined: Any = None
    #: the raw rows of a round written straight into the ring (deepseek_v41_round_row); None = made and then copied
    ring_row: Any = None
    #: a sublayer's update into the streams together with what the next one reads of them (deepseek_v41_round_turn); None = one behind the other
    turn: Any = None
    #: a round's compression and its search's queries in a few launches (deepseek_v41_small); None = as torch wrote them
    small: Any = None
    #: deepseek_v41_choice.Choice: the router's choice and the window's tables in one launch; None = one behind the other
    choice: Any = None
    #: of the round that was launched last (or is about to be): what its gates wait for
    number: int = 0

    def __init__(self, text: D.V41Text, ctx: int, wide: int = 1, spare: int = 0, tables: Optional[Callable[..., Any]] = None, most: Optional[int] = None, reads: int = 0):
        """``spare`` = positions more in the ring than the rounds need: how far a conversation can be taken back when its answer is over (deepseek_v41_keep). ``tables(device, parts, positions)`` -> who gives the compressed
        rows and keys memory as the conversation grows (deepseek_v41_tables.build), or None = they are whole from the start on."""
        c, dev = text.cfg, text.device
        #: ``wide`` = tokens of a round one conversation has at the most, ``most`` = all of them together (None = the same)
        self.text, self.ctx, self.wide, self.most = text, int(ctx), int(wide), int(most or wide)
        #: rows of the widest round that reads a prompt (:func:`standing_rows`), 0 = there is none
        self.reads = int(reads)
        if any(c.ratios[s] not in (1, 2) for s in c.kv_sources):
            raise ValueError(f"the fixed decode step knows compression 1 and 2, got {[c.ratios[s] for s in c.kv_sources]}")
        d = c.head_dim
        ring, between, _drafts = standing_rows(c.window, self.wide, text.back, int(spare), self.reads)
        #: rows the ring has beside those a token sees and those an answer that is over may be taken back by
        self.slack = ring - (c.window - 1) - int(spare)
        self.window, self.between = (torch.zeros((c.layers, n, d), dtype=torch.float32, device=dev) for n in (ring, between))
        self.rows: Dict[int, torch.Tensor] = {}
        self.keys: Dict[int, torch.Tensor] = {}
        #: per source with groups of two: (value, score) of the last tokens, row = position mod its length; and of an open group between two pieces
        self.open: Dict[int, List[torch.Tensor]] = {}
        self.half: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        shapes = []
        for s in c.kv_sources:
            n, p = (self.ctx + self.wide) // c.ratios[s] + 1, f"layers.{s}.attn."           # (the drafts of the last tokens stand behind the context)
            shapes += [Part(("rows", s), n, D.row_bytes(int(text.get(p + "compressor.wkv.weight").shape[0])), c.ratios[s], torch.uint8), Part(("keys", s), n, int(text.get(p + "indexer.wk.weight").shape[0]), c.ratios[s], D.KEY_DTYPE)]
            if c.ratios[s] > 1:
                self.open[s], self.half[s] = ([torch.zeros((k, int(text.get(p + f"compressor.{w}.weight").shape[0])), dtype=torch.float32, device=dev) for w in OPEN]
                                              for k in (open_rows(self.wide, self.reads), c.ratios[s] - 1))
        #: who gives them memory; None = all of it is there
        self.tables = None if tables is None else tables(dev, shapes, self.ctx + self.wide)
        for part in shapes:
            kind, s = part.name
            getattr(self, kind)[s] = torch.zeros((part.rows, part.width), dtype=part.dtype, device=dev) if self.tables is None else self.tables.of(0, part.name)
        e = text.engram
        self.engram = None if e is None else torch.zeros((max(self.most, self.reads), len(c.engram_layers), (e.n - 1) * e.heads, e.dim), dtype=torch.float32, device=dev)
        if dev.type == "cuda":
            D._lut(self.window.device)                                          # (made here, not inside a prompt's memory pool)
        #: which of :attr:`talks` conversations' buffers these are
        self.talk, self.talks = 0, 1
        self._stands = [Stands()]
        self._lies: Optional[D.V41State] = None
        self._each = [self._mine()]                                             # (of every conversation: its own buffers, always the same tensors)
        self._all: Dict[Any, torch.Tensor] = {name: t[None] for name, t in self._each[0].items()}

    owner, since, top = (property(lambda self, n=n: getattr(self._stands[self.talk], n), lambda self, v, n=n: setattr(self._stands[self.talk], n, v)) for n in Stands.__slots__)

    def _mine(self) -> Dict[Any, torch.Tensor]:
        """What a round reads and writes of a conversation, by name."""
        return {"window": self.window, **{("rows", s): t for s, t in self.rows.items()}, **{("keys", s): t for s, t in self.keys.items()},
                **{("open", s, w): t for s, held in self.open.items() for w, t in zip(OPEN, held)}}

    def share(self, talks: int, all: Callable[[Any], torch.Tensor]) -> None:
        """There may be ``talks`` conversations at once, ``all(name)`` = [talks, rows, values a row] of a buffer (the windows' rows block by block). In front of the first recording."""
        if not index.serves(self.text.cfg) or not index.on():
            raise ValueError("DeepSeek-V4.1: rounds of several conversations search their keys through deepseek_v41_index alone, and that is off or does not serve this model")
        mine, self.talks = self._mine(), int(talks)
        self._all = {name: all(name).view(self.talks, *t.shape) if name == "window" else all(name) for name, t in mine.items()}
        for name, t in mine.items():
            if self._all[name].shape != (self.talks, *t.shape) or self._all[name].dtype != t.dtype:
                raise ValueError(f"DeepSeek-V4.1: {name} of {self.talks} conversations is {tuple(self._all[name].shape)} {self._all[name].dtype}, of one {tuple(t.shape)} {t.dtype}")
        self._each = [{name: t[k] for name, t in self._all.items()} for k in range(self.talks)]
        self._stands = [Stands() for _ in range(self.talks)]
        self.turn_to(self.talk)

    def turn_to(self, talk: int) -> None:
        """Everything outside a recording is about conversation ``talk`` from here on. What stands in the others' buffers stays there."""
        self.talk, mine = int(talk), self._each[talk]
        self.window = mine["window"]
        self.rows, self.keys = ({s: mine[kind, s] for s in had} for kind, had in (("rows", self.rows), ("keys", self.keys)))
        self.open = {s: [mine["open", s, w] for w in OPEN] for s in self.open}

    def nbytes(self) -> int:
        ts = [self.window, self.between, *self.rows.values(), *self.keys.values(), *(t for h in self.half.values() for t in h)] + ([] if self.engram is None else [self.engram])
        return sum(t.numel() * t.element_size() for t in ts)

    def reach(self, tokens: int) -> None:
        """Somebody is about to write the rows of a conversation's first ``tokens`` positions."""
        if self.tables is not None:
            self.tables.open(self.talk, tokens)

    def fits(self, tokens: int) -> None:
        """The conversation on the card has so many tokens, and what stood behind them is in host RAM or nobody's."""
        if self.tables is not None:
            self.tables.shrink(self.talk, tokens)

    def comes(self, at: int, n: int) -> int:
        """A round of ``n`` tokens from ``at`` on is about to be launched, by whomever: it gets its number here, and its rows their memory."""
        return self.come(((self.talk, at, n),))

    def come(self, parts: Sequence[Tuple[int, int, int]]) -> int:
        """... of several conversations: (which, its first token's position, how many)."""
        for talk, at, n in parts:
            if self.tables is not None:
                self.tables.grow(talk, at + n)
            s = self._stands[talk]
            s.top = max(s.top, at + n - 1)
        self.number += 1
        return self.number

    def lies(self, st: Optional[D.V41State]) -> None:
        """The windows of ``st`` lie between two pieces of a prompt from here on (:attr:`between`: one place, for one prompt is read at a time). Whose lay there last and has not come to a round yet goes into its
        rings first: the answers that wait while another prompt is read."""
        last, self._lies = self._lies, st
        if last is None or last is st or last.gone or self._stands[last.talk].owner is last:
            return
        here = self.talk
        self.turn_to(last.talk)
        self.enter(last)
        self.turn_to(here)

    def state(self) -> D.V41State:
        """A new conversation whose prompt passes write into these tables."""
        st = D.V41State.new(self.text.cfg)
        if self._lies is not None and self._lies.talk == self.talk:
            self._lies = None                                                   # (its place is this one's now)
        st.rows, st.keys, st.place, st.talk = dict(self.rows), dict(self.keys), (self.between, self.half), self.talk
        self.owner = None
        return st

    def enter(self, st: D.V41State) -> None:
        """The windows and open groups of ``st`` into the static buffers (between two rounds, never recorded)."""
        if self.owner is st:
            return
        if any(st.rows[s] is not self.rows[s] or st.keys[s] is not self.keys[s] for s in self.rows):
            raise RuntimeError("DeepSeek-V4.1 decode: the conversation's rows do not stand in the static tables")
        for l, w in enumerate(st.window):
            if w is not None:
                n = int(w.shape[0])
                self.window[l].index_copy_(0, torch.arange(st.pos - n, st.pos, device=w.device) % self.window.shape[1], w.float())
        for s, held in self.open.items():
            if st.open[s] is not None:
                for t, x in zip(held, st.open[s]):
                    t[(st.pos - 1) % int(t.shape[0])].copy_(x[0])
        self.owner = st
        self.since, self.top = st.pos - min((0 if w is None else int(w.shape[0]) for w in st.window), default=0), st.pos - 1

    def windows_of(self, st: D.V41State) -> bool:
        """The windows of ``st`` stand in its rings: a round can go on from them."""
        return self._stands[st.talk].owner is st

    def over(self, talk: int) -> None:
        """Conversation ``talk`` is over: nobody's windows stand in its buffers, and what lies between two pieces of a prompt goes there no more. (In front of its memory's going back.)"""
        self._stands[talk] = Stands()
        if self._lies is not None and self._lies.talk == talk:
            self._lies = None

    def low(self, talk: Optional[int] = None) -> int:
        """The first position whose raw rows the ring of conversation ``talk`` (None = :attr:`talk`) still has."""
        s = self._stands[self.talk if talk is None else talk]
        return max(s.since, s.top - int(self.window.shape[1]) + 1)

    def leave(self) -> None:
        """Back into the form the prompt passes read (a pass of another shape follows a recorded round)."""
        st, self.owner = self.owner, None
        if st is None:
            return
        n = min(st.pos, self.text.cfg.window - 1)
        at = torch.arange(st.pos - n, st.pos, device=self.window.device) % self.window.shape[1]
        for l in range(len(st.window)):
            st.window[l] = self.between[l, :n].copy_(self.window[l][at]) if n else None
        for s, held in self.open.items():
            st.open[s] = tuple(p.copy_(t[(st.pos - 1) % int(t.shape[0])][None]) for p, t in zip(self.half[s], held)) if st.pos % self.text.cfg.ratios[s] else None

    def look_up(self, before: Optional[torch.Tensor], tokens: torch.Tensor) -> List[torch.Tensor]:
        """The Engram rows of ``tokens`` behind the mapped tokens ``before``, a tensor a block, read from the files."""
        import types

        e, read = self.text.engram, self.reader()
        if read is not None:
            return read.read(before, tokens)
        h = e.hashes(tokens, types.SimpleNamespace(ngram=before))
        e.ask(h)
        return [e.table[l].read(h[:, i]) for i, l in enumerate(self.text.cfg.engram_layers)]

    def reader(self) -> Any:
        """Who reads a round's Engram rows in one call (deepseek_v41_engram_rows.Rows); None = nobody does, or it is switched off."""
        from flliper.srt.models import deepseek_v41_engram_rows as R

        read = None if self.text.engram is None else self.text.engram.rounds
        return read if read is not None and R.on() else None

    def gram(self, before: Optional[torch.Tensor], tokens: Any) -> Optional[torch.Tensor]:
        """The mapped tokens the Engram rows of ``tokens`` (a tensor, or a list) hang on: the n - 1 in front of them (None: the text begins with ``tokens``), then their own. (numpy: see ``_Fp8Table.read``)"""
        import numpy as np

        e = self.text.engram
        if e is None:
            return None
        k = e.n - 1
        out = np.empty(k + len(tokens), np.int64)                               # (the card waits while this is made: no array more than it takes)
        out[:k] = e.pad if before is None else before.numpy()
        out[k:] = e.mapped(tokens if isinstance(tokens, list) else tokens.numpy())
        return torch.from_numpy(out)

    def feed(self, st: D.V41State, tokens: torch.Tensor, rows: Optional[List[torch.Tensor]] = None) -> None:
        """Before a round: the Engram rows of ``tokens`` [at most wide] (the known one, then drafts) out of the file into the static buffer, or behind the gate, which is open then (``rows`` =
        :meth:`look_up` of them or of more behind them); ``st`` moves on by the known token -- :meth:`stood` says how many of the others stood."""
        self.enter(st)
        self.comes(st.pos, int(tokens.shape[0]))
        e, T = self.text.engram, int(tokens.shape[0])
        if e is not None:
            before = st.ngram
            self._gram = self.gram(before, tokens)
            st.ngram = self._gram[1: e.n].clone()
            rows = [got[:T] for got in (self.look_up(before, tokens) if rows is None else rows)]
            if self.gate is not None:
                self.gate.begin(self.number), self.gate.lay(0, abreast(rows)), self.gate.open(self.number)
            else:
                for i, got in enumerate(rows):
                    self.engram[:T, i].copy_(got)
        st.pos += 1

    def stood(self, st: D.V41State, k: int) -> None:
        """``k`` tokens of the last round stand (the known one counts): the state is behind them now."""
        st.pos += int(k) - 1
        if self.text.engram is not None:
            st.ngram = self._gram[int(k): int(k) + self.text.engram.n - 1].clone()

    # -- the recorded part
    def _pick(self, c: Any, l: int, q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, seen: torch.Tensor, blocks: Any, fused: bool, talk: Any) -> Tuple[torch.Tensor, Any]:
        """``index.pick``, of a round that reads a prompt :data:`SEARCHED` tokens at a time."""
        T = int(q.shape[0])
        if not self.reads or T <= max(self.most, SEARCHED):
            return index.pick(c, l, q, w, keys, seen, blocks, fused, talk=talk)
        some = lambda t, a: None if t is None else t[a: a + SEARCHED]  # noqa: E731
        got = [index.pick(c, l, q[a: a + SEARCHED], w[a: a + SEARCHED], keys, seen[a: a + SEARCHED], some(blocks, a), fused, talk=some(talk, a)) for a in range(0, T, SEARCHED)]
        return torch.cat([g for g, _named in got]), None if got[0][1] is None else torch.cat([named for _g, named in got])

    def _select(self, l: int, x: torch.Tensor, qr: torch.Tensor, cs, seen: torch.Tensor, n: int, shared: Dict[str, Any]) -> torch.Tensor:
        """int64 [T, k] compressed rows (>= the token's ``seen`` = none), of the first ``n`` rows of the source's table, its own conversation's (``shared["places"]``)."""
        t, c, T = self.text, self.text.cfg, int(x.shape[0])
        p, keys, B = f"layers.{l}.attn.indexer.", self._all["keys", c.source_of(l)], c.candidate_size
        places = shared.get("places")
        talk, one = (None, 0) if places is None else (places.talk, places.one)
        raw, scale = t.lin(p + "wq_b", qr), c.index_dim ** -0.5 * c.index_heads ** -0.5
        if self.small is not None and D.small(x):
            q, w = self.small.ask(raw, cs, c.index_heads).flatten(0, 1), self.small.dots(x, t.raw(p + "weights_proj.weight"), scale=scale)
        else:
            q = D.quant_e2m1(t.rope[True].turn(raw.float().unflatten(-1, (c.index_heads, c.index_dim)), cs), 32, False).flatten(0, 1)
            w = (x @ t.get(p + "weights_proj.weight").T) * scale                                         # [T, heads]
        if talk is not None or ((index.on() and index.serves(c)) if l <= c.candidate_layer else "cand" not in shared):
            got, named = self._pick(c, l, q.unflatten(0, (T, -1)), w, keys[one, :n] if talk is None else keys[:, :n], seen, shared.get("blocks") if l > c.candidate_layer else None, D.small(x), talk)
            if named is not None:
                shared["blocks"] = named
            return got
        keys = keys[one]
        s = torch.cat([(w[:, None] @ (q.float() @ keys[a: min(a + SCORE_ROWS, n)].float().T).relu().unflatten(0, (T, -1)))[:, 0] for a in range(0, n, SCORE_ROWS)], -1)
        ln = seen[:, None]
        s = torch.where(torch.arange(n, device=x.device) < ln, s, -torch.inf)
        if l == c.candidate_layer:
            b = F.pad(s, (0, -n % B), value=-torch.inf).unflatten(-1, (-1, B)).amax(-1)
            b = torch.where(torch.arange(int(b.shape[1]), device=x.device) == (ln - 1) // B, torch.inf, b)
            top = b.topk(min(c.candidate_blocks, int(b.shape[1])))
            shared["cand"] = torch.zeros(b.shape, dtype=torch.float32, device=x.device).scatter(1, top.indices, (top.values > -torch.inf).float())
        elif l > c.candidate_layer:
            s = torch.where(shared["cand"].repeat_interleave(B, -1)[:, :n] > 0, s, -torch.inf)
        return s.topk(min(c.index_topk, n), sorted=False).indices

    def attention(self, l: int, x: torch.Tensor, x16: torch.Tensor, pos: torch.Tensor, width: int, shared: Dict[str, Any]) -> torch.Tensor:
        t, c, p = self.text, self.text.cfg, f"layers.{l}.attn."
        r = c.ratios[l]
        if "places" not in shared:
            shared["places"] = Places(pos, int(self.window.shape[1]))
        places = shared["places"]
        rope = t.rope[bool(r)]
        if bool(r) not in shared:
            shared[bool(r)] = rope.at(pos)                                       # (one of two tables of angles: the same for every block of its kind)
        cs = shared[bool(r)]
        few = D.small(x)
        two = self.joined if few else None
        W, talk = self._all["window"][:, l], places.talk
        put = self.ring_row if few else None
        q, new, qr = queries(t, p, x16, rope, cs, turned=two is None, into=None if put is None else (put, W[places.one], pos, *(() if talk is None else (places.away(W),))))
        if new is not None:
            places.put(W, places.ring, new)
        own = pick = seen = None
        if r:
            src, seen = c.source_of(l), places.of(r)[1]
            if l == src:
                self._compress(l, x, places, rope)
                shared.pop("own", None)
            if l in c.index_sources:
                shared["pick"] = self._select(l, x, qr, cs, seen, width // r, shared)
                shared.pop("own", None)
            pick = shared["pick"]
            if two is None and "own" not in shared:                              # the blocks up to the next source or index read the same rows
                table, at = self._all["rows", src], pick.minimum(seen[:, None] - 1).clamp_min(0)          # (behind what a token sees there may be no memory)
                shared["own"] = K.take(table[places.one], at, D.ROW_BLOCK) if talk is None and D.small(x) else D.unpack_rows(places.got(table, at.flatten())).unflatten(0, pick.shape)
            own = shared.get("own")
        if two is not None:
            table = self._all["rows", src] if r else None
            o = two(q, cs, W[places.one], pos, t.get(p + "attn_sink"), c.head_dim ** -0.5, c.window, c.groups, None if table is None else table[places.one], pick, seen,
                    **({} if talk is None else {"ring_from": places.away(W), "table_from": None if table is None else places.away(table)}))
            return grouped(t, p, o)
        return attend(t, p, q, W[places.one] if talk is None else W[talk], pos, own, pick, seen, rope, cs)

    def _compress(self, l: int, x: torch.Tensor, places: Places, rope: D.Rope) -> None:
        t, c, p = self.text, self.text.cfg, f"layers.{l}.attn."
        r = c.ratios[l]
        if self.small is not None and D.small(x):
            mine = (lambda name: self._all[name]) if places.talk is not None else (lambda name: self._all[name][places.one])
            raw = self.small.dots(x, *(t.raw(p + f"compressor.{w}.weight") for w in (OPEN if r > 1 else OPEN[:1])))
            self.small.squeeze(raw, t.get(p + "compressor.norm.weight"), t.get(p + "indexer.wk.weight"), t.get(p + "indexer.k_norm.weight"), rope.freq, places.pos, places.talk,
                               tuple(mine(("open", l, w)) for w in OPEN) if r > 1 else None, mine(("rows", l)), mine(("keys", l)), c.eps)
            return
        at = places.of(r)[0]
        lat = x @ t.get(p + "compressor.wkv.weight").T
        if r > 1:
            v, g = (self._all["open", l, w] for w in OPEN)
            mine, two, at = places.joins(r, int(v.shape[1]), int(self._all["rows", l].shape[1]) - 1)      # (an open group writes the spare row)
            places.put(v, mine, lat)
            places.put(g, mine, x @ t.get(p + "compressor.wgate.weight").T)
            lat = (places.got(v, two).unflatten(0, (-1, 2)) * places.got(g, two).unflatten(0, (-1, 2)).softmax(1)).sum(1)
        lat = D.rms(lat, t.get(p + "compressor.norm.weight"), c.eps)
        gcs = places.turned(r, rope)
        key = D.rms(lat @ t.get(p + "indexer.wk.weight").T, t.get(p + "indexer.k_norm.weight"), c.eps)
        places.put(self._all["keys", l].view(torch.uint8), at, D.quant_e2m1(rope.turn(key, gcs), 32, False).to(D.KEY_DTYPE).view(torch.uint8))
        places.put(self._all["rows", l], at, D.pack_rows(rope.turn(lat, gcs)))

    def step(self, embeds: torch.Tensor, pos: torch.Tensor, width: int, talk: Any = None) -> torch.Tensor:
        """fp32 [T, hidden], normed for the head, of the tokens at ``pos`` [T] (a conversation's are neighbours); :attr:`tapped` = what the drafter reads of them. ``talk`` int64 [T] = the conversation each is of,
        where there may be several (None = :attr:`talk`); an int = they are all of that one, as it is recorded: 0.4 to 1.3 ms less a round (5090, 40 blocks), for nothing is looked up by it."""
        t, c = self.text, self.text.cfg
        h = embeds.float()[:, None].repeat(1, c.hc, 1)
        pre = F.one_hot(torch.zeros(int(h.shape[0]), dtype=torch.int64, device=h.device), c.hc).float()
        if self.talks > 1 and talk is None:
            talk = torch.full_like(pos, self.talk)
        shared: Dict[str, Any] = {"places": Places(pos, int(self.window.shape[1]), talk if self.talks > 1 else None)}
        tapped, x = [], None
        owes = self.turn is not None and getattr(self.turn, "closes", False) and D.small(h)          # (updates go to the launch that writes them in the parts they come in)
        owe = Owed if owes else lambda y: y
        for l in range(c.layers):
            if self.engram is not None and l in c.engram_layers:
                if self.gate is not None and l == c.engram_layers[0]:
                    self.gate.wait(int(h.shape[0]))
                h = t.engram.mix(t, l, h, self.engram[: int(h.shape[0]), c.engram_layers.index(l)])
            if l in self.taps:
                tapped.append(h.mean(1))
            h, pre, x = block(t, f"layers.{l}.", h, pre, lambda x, y, l=l: t.projected(l, owe(self.attention(l, x, y, pos, width, shared))),
                           lambda x, y, xb=None, l=l: t.projected(l, moe(t, f"layers.{l}.ffn.", x, y, c.top_k, lambda *a, l=l: t.mixture(l, *a, **({"owe": Owed, "xb": xb} if owes else {})), t.begin, None if self.choice is None else functools.partial(self.choice, l)), "ffn"), self.beside, self.turn, x, self._behind(l))
        self.tapped = torch.cat(tapped, -1) if tapped else None
        return (read(t, "norm.weight", h, pre) if x is None else x)[0]

    def _behind(self, l: int) -> Optional[str]:
        """The norm that reads the streams next as block ``l`` leaves them; None = something changes them first."""
        c = self.text.cfg
        if l + 1 == c.layers:
            return "norm.weight"
        return None if self.engram is not None and l + 1 in c.engram_layers else f"layers.{l + 1}.attn_norm.weight"


# ---- what the text blocks and the drafter's share ------------------------------------------------------------------------------------------------
def read(t: D.V41Text, name: str, h: torch.Tensor, pre: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """What a sublayer reads of the streams, normed: (fp32, as the packed products want it)."""
    if D.small(h):
        return K.read_rms(h, pre, t.get(name), t.cfg.eps)
    x = D.rms(t.collapse(h, pre), t.get(name), t.cfg.eps)
    return x, x


def norm(t: D.V41Text, name: str, x: torch.Tensor) -> torch.Tensor:
    return K.rms16(x, t.get(name), t.cfg.eps) if D.small(x) else D.rms(x, t.get(name), t.cfg.eps)


def block(t: D.V41Text, p: str, h: torch.Tensor, pre: torch.Tensor, attention, ffn, beside=None, turn=None, x=None, behind: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    """``attention(x, x16)`` / ``ffn(x, x16)`` = the sublayers of the normed rows in fp32 and in the form the packed products read; -> (the streams, the next block's read weights, what it reads of them or None).
    ``beside`` = the coefficients run there while the sublayer does (deepseek_v41_beside); the streams they are read from stay until both have met. ``turn`` = an update is written together with what is read
    next (deepseek_v41_round_turn): by the experts, and by whoever norms with ``behind`` (None = the streams change first). ``x`` = what the attention reads, if the block before has made it."""
    few = D.small(h)
    write, beside, turn = K.write if few else t.spread, beside if few else None, turn if few else None
    for site, sublayer, after in (("attn", attention, p + "ffn_norm.weight"), ("ffn", ffn, behind)):
        mixes = t.mixes(h, f"{p}hc_{site}") if beside is None else None
        x = read(t, f"{p}{site}_norm.weight", h, pre) if x is None else x
        started = None if beside is None else beside.start(t, h, f"{p}hc_{site}")          # (behind the read: that one is waited for)
        y = sublayer(*x)
        pre, post, comb = mixes if started is None else started.join()
        if turn is None or after is None:
            h, x = write(y if torch.is_tensor(y) else y.paid(), h, post, comb), None
        elif not torch.is_tensor(y):
            h, x = turn.whole(y, h, post, comb, pre, t.get(after), t.cfg.eps, bf16=site == "attn")
        else:
            h, x = turn(y, h, post, comb, pre, t.get(after), t.cfg.eps)
    return h, pre, x


def moe(t: D.V41Text, p: str, x: torch.Tensor, x16: torch.Tensor, k: int, mixture, begin=None, choice=None) -> torch.Tensor:
    """``mixture(x, ids, w, shared)`` as :meth:`V41Text.mixture`; ``begin`` as :attr:`V41Text.begin`: the shared expert reads the router's rows and nothing the router makes. ``choice`` = deepseek_v41_choice.Choice of this block."""
    c, shared = t.cfg, lambda: t.gated(p + "shared_experts.", x16)
    shared = (None if begin is None or not D.small(x) else begin(x16, shared)) or shared
    s = K.score(x, t.raw(p + "gate.weight")) if D.small(x) else x @ t.get(p + "gate.weight").T
    if D.small(x):
        ids, w = (None if choice is None else choice(s, t.get(p + "gate.bias"), k, c.route_scale)) or K.route(s, t.get(p + "gate.bias"), k, c.route_scale)
    else:
        s = F.softplus(s).sqrt()
        ids = (s + t.get(p + "gate.bias")).topk(k, -1).indices
        w = s.gather(1, ids)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * c.route_scale
    return mixture(x, ids, w, shared)


def raw_rows(t: D.V41Text, p: str, y: torch.Tensor, rope: D.Rope, cs) -> torch.Tensor:
    """The window's K = V rows [T, head_dim] of ``y`` = the product ``wkv`` of the tokens' rows."""
    c = t.cfg
    if K.on(y):
        return K.rows(y, t.get(p + "kv_norm.weight"), c.eps, cs, c.rope_dim, quant=True)
    return D.quant_e4m3(rope.turn(D.rms(y, t.get(p + "kv_norm.weight"), c.eps), cs))


def queries(t: D.V41Text, p: str, x: torch.Tensor, rope: D.Rope, cs, turned: bool = True, into=None) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """(q [T, heads, head_dim], the window's rows of the same tokens, the normed narrow rows the queries come from). ``turned`` = False: q as the product made it. ``into`` = (deepseek_v41_round_row's launch, the ring, the
    tokens' positions, and where there are several conversations the bytes from the first one's ring to a token's own): the window's rows are written there, and None stands for them."""
    c = t.cfg
    a, kv = t.many((p + "wq_a", p + "wkv"), x)
    qr = norm(t, p + "q_norm.weight", a)
    y = t.lin(p + "wq_b", qr)
    if not turned:
        q = y.view(-1, c.heads, c.head_dim)
    elif K.on(x):
        q = K.rows(y.reshape(-1, c.head_dim), turn=cs, rope_dim=c.rope_dim, per=c.heads).view(-1, c.heads, c.head_dim)
    else:
        q = rope.turn(y.float().unflatten(-1, (c.heads, c.head_dim)), cs)
    if into is None:
        return q, raw_rows(t, p, kv, rope, cs), qr
    put, *place = into
    put(kv, t.get(p + "kv_norm.weight"), c.eps, cs, *place)
    return q, None, qr


def attended(t: D.V41Text, p: str, q: torch.Tensor, near: torch.Tensor, at: torch.Tensor, own: Optional[torch.Tensor], pick: Optional[torch.Tensor],
             seen: Optional[torch.Tensor], rope: D.Rope, cs, tail: int = 0, fused: Optional[bool] = None) -> torch.Tensor:
    """Attention of ``q`` [T, H, D] over rows every token shares -- ``near`` [n, D] (or [T, n, D], where the tokens are of several conversations): a ring by position, looked at from ``at`` ([T], or [1] = all from there), then
    ``tail`` rows everybody sees -- and rows of its own ([T, k, D]; ``pick`` [T, k] >= ``seen`` [T] = none) -> [groups, T, heads a group x D] for the products behind it."""
    c, T, n = t.cfg, int(q.shape[0]), int(near.shape[-2])
    few = D.small(q)
    a, b = q @ near.mT, None if own is None else K.match(q, own) if few else q @ own.transpose(1, 2)          # [T, H, n], [T, H, k]
    sink, scale = t.get(p + "attn_sink"), c.head_dim ** -0.5
    if D.small(q) if fused is None else fused:
        K.probs(a, b, at, pick, seen, sink, scale, c.window, tail, one_pos=int(at.shape[0]) == 1)
    else:
        age = (at[:, None] - torch.arange(n - tail, device=q.device)) % (n - tail)
        free = F.pad((age >= c.window) | (age > at[:, None]), (0, tail), value=False)                 # outside the window (a later token of this round, too) / before the start
        s = [torch.where(free[:, None], -torch.inf, a * scale)]
        if own is not None:
            s.append(torch.where((pick >= seen[:, None])[:, None], -torch.inf, b * scale))
        s = torch.cat(s + [sink[None, :, None].expand(T, c.heads, 1)], -1).softmax(-1)
        a, b = s[..., :n], s[..., n:-1]
    o = a @ near if own is None else K.gather(a @ near, b, own) if few else torch.baddbmm(a @ near, b, own)
    if K.on(q):
        o = K.rows(o.reshape(-1, c.head_dim), turn=cs, rope_dim=c.rope_dim, per=c.heads, back=True, quant=True)
    else:
        o = D.quant_e4m3(rope.turn(o, cs, back=True))
    return o.reshape(T, c.groups, -1).transpose(0, 1).to(torch.float16 if K.on(q) else torch.float32).contiguous()


def attend(t: D.V41Text, p: str, *args, tail: int = 0) -> torch.Tensor:
    """:func:`attended` and the products behind it: [T, hidden]."""
    return grouped(t, p, attended(t, p, *args, tail=tail))


def grouped(t: D.V41Text, p: str, o: torch.Tensor) -> torch.Tensor:
    """The products behind the heads' sums ``o`` [groups, T, heads a group x D]: [T, hidden]."""
    return t.lin(p + "wo_b", torch.cat(t.each(tuple(f"{p}wo_a.slice.{g}" for g in range(t.cfg.groups)), o), -1)).float()
