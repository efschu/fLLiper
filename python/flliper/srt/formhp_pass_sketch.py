# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PASS-SKETCH: a few numbers a row of what a prompt pass computed, step by step and card by card, one file a pass and card -- where two passes over the same prompt part first.

WHY. The same prompt read afresh does not always answer alike: now and then the log prob of the next token lies far outside what the other passes give. Such a number says THAT something was computed wrongly,
not where. FORMHP-PASS-TALLY sees an expert that is missing or counted twice; bytes that are wrong it does not see.

WHAT. The counted pass (formhp_pass_tally, its tallies are in the file, too) with the sums over four quarters of a row's channels, in FP32: of the rows as they were read (``in``: on the host what is sent, on
a partner what has arrived), of every part before it is added (``own``, ``cold``, ``rescued``, ``cpu``, on a partner ``own``, ``cold``, ``relief``), of the shared expert (``shared``), of the total behind the
partners' answers (``mid``) and at the end (``out``; on a partner what it sends). Sums can be added: the parts have to give the whole, what arrived has to be what was sent, and what a card without a file of
its own gave is what is left over. Equal passes agree in them up to the step that went wrong. Besides the experts every row chose, how near its last choice was (formhp_route_edge), where each lay and who took over
which, and of a sparse layer the blocks a row chose, as counts over five fixed halves of all blocks; for the pass's last row the blocks themselves and every block's number, and that number once more from a question to the blocks that is
rounded nowhere (``scores32``: the question is a BF16 behind its projection and once more behind norm and rotation): whether a block near the last place belongs in. Nothing of the prompt is kept. What lies between ``out`` of one layer and ``in`` of the next is the dense part: attention or linear attention, per-layer
embeddings, hyper connections.

A piece of a prompt no longer than a decode round is seen on the host, step by step but for the partners' parts, which run from recorded bodies there; so do the V100s' pieces of a wide pass.

THE STATES. In front of the pass's layers (the prefix's states copied into the request's slot) and behind its last window: 64 sums a layer of every state a request carries from one piece of its prompt to the
next (recurrent, convolution, the per-layer embeddings'), ``state0`` and ``state1``. What the second piece begins with has to be what the first one left.

COST. Some twenty small kernels and six copies into pinned memory a window behind the step they belong to, four a layer for the states; nothing waits for the card, so what goes wrong by timing can still go
wrong. ~6 KB a row in host RAM until the file is written, by a thread, once the pass is through.

``FLLIPER_FORMHP_PASS_SKETCH=<rows>`` (also in the switch file, read at every pass, on every card): the prompt passes of at least so many rows, one of several pieces always; 0 (default) = none. ``.._FILES``:
at most so many files a process (default 200). They lie beside the switch file: ``pass-sketch/<round>_r<rank>_<pid>.tly`` (:func:`formhp_pass_tally.read`).

The number probe of the pipeline prefill (formhp_pf2b_meta.fprint_row) is the pattern; torch's and SGLang's dumpers keep whole tensors and wait for each of them: ~1 GB for such a pass, and a race does not
survive the waiting."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from flliper.srt import formhp_pass_tally as T
from flliper.srt import formhp_route_edge as _edge

logger = logging.getLogger(__name__)

MARK, ENV, FILES_ENV, FILES = "FORMHP-PASS-SKETCH", "FLLIPER_FORMHP_PASS_SKETCH", "FLLIPER_FORMHP_PASS_SKETCH_FILES", 200
QUARTERS = 4
#: halves of all blocks a row's choice is counted over, the bits of one count (a row chooses at most 2 048), the blocks there can be (a context of 1 Mi tokens, four a block), rows looked up at once
HALVES, BITS, BLOCKS, SET_ROWS = 5, 12, 1 << 18, 2048

_TABLE: Dict[Any, torch.Tensor] = {}
_STATE: Dict[str, int] = {"files": 0}


def _home() -> str:
    from flliper.srt import formhp_pf2b_switches as switches

    d = os.path.dirname(switches.path() or "")
    return os.path.join(d, "pass-sketch") if d else ""


def quarters(x: torch.Tensor) -> torch.Tensor:
    """fp32 ``[rows, 4]``: the sums over four quarters of a row's channels."""
    q = int(x.shape[-1]) // QUARTERS
    return x[:, :q * QUARTERS].reshape(x.shape[0], QUARTERS, q).sum(-1, dtype=torch.float32)


def halves(device: Any) -> torch.Tensor:
    """int64 a block (the first entry: no block): bit ``BITS * j`` says whether the block belongs to half ``j`` -- the sum over a row's blocks holds the ``HALVES`` counts side by side."""
    t = _TABLE.get(device)
    if t is None:
        bits = torch.randint(0, 2, (BLOCKS + 1, HALVES), generator=torch.Generator().manual_seed(11), dtype=torch.int64)
        bits[0] = 0
        t = _TABLE[device] = T.to_stay((bits << (torch.arange(HALVES) * BITS)).sum(-1), device)
    return t


@torch.no_grad()
def question32(indexer: Any, x: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """fp32 ``[1, heads, dim]``: what a sparse layer asks the blocks for the row ``x`` ([1, hidden]) at ``at``, in FP32 from the projection to the rotation (:class:`QSAIndexer` rounds behind the projection and behind
    the rotation). The rotation is the layer's own; what it leaves in the module for others is put back."""
    n, d, w, norm, rope = indexer.index_n_heads, indexer.index_head_dim, indexer.index_qk_proj.weight, indexer.q_layernorm, indexer.rotary_emb
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"the questions' projection lies in {w.dtype}")
    y = torch.cat([F.linear(x.float(), w[a:a + 4 * d].float()) for a in range(0, n * d, 4 * d)], -1)[:, :n * d].view(n, d)
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + norm.variance_epsilon) * (1.0 + norm.weight.float())
    left = {k: getattr(rope, k) for k in ("position_cos", "position_sin") if hasattr(rope, k)}
    try:
        return indexer.apply_rope(at, y[None])
    finally:
        for k, v in left.items():
            setattr(rope, k, v)


def scores32(q: torch.Tensor, keys: torch.Tensor, step: int = 16384) -> torch.Tensor:
    """fp32 ``[blocks]``: every block's number for the question ``q`` ([heads, dim]), as the scoring kernels have it (the heads' products, those below zero left out, over the root of ``dim``)."""
    out = [torch.relu(keys[a:a + step, 0].float() @ q.T).sum(-1) for a in range(0, int(keys.shape[0]), step)]
    return torch.cat(out) / float(q.shape[-1]) ** 0.5


def state_sums(pool: Any, slots: torch.Tensor, parts: int = 64) -> List[Tuple[str, int, torch.Tensor]]:
    """(name, layer, fp32 ``[requests, parts]``): sums over ``parts`` stretches of every state the slots hold."""
    mp = getattr(pool, "mamba_pool", None)
    cache = getattr(mp, "mamba_cache", None)
    if cache is None:
        return []
    kinds = [(f"conv{i}", t) for i, t in enumerate(cache.conv or ())] + [("recurrent", cache.temporal)]
    kinds += [(f"side{i}", s.conv_state) for i, s in enumerate(getattr(mp, "_slot_siblings", ()) or ()) if torch.is_tensor(getattr(s, "conv_state", None))]
    out = []
    for name, t in kinds:
        for layer in range(int(t.shape[0]) if torch.is_tensor(t) else 0):
            x = t[layer].index_select(0, slots).flatten(1)
            q = int(x.shape[1]) // parts
            out.append((name, layer, x[:, :q * parts].reshape(x.shape[0], parts, q).sum(-1, dtype=torch.float32) if q else x.float()))
    return out


def batch(runner: Any, fb: Any) -> None:
    """Called by the runner in front of a pass's layers, the states of its requests in their slots: whose pass it is and what it begins with, for the sketch its first window may begin."""
    T._HERE.batch = None
    least = T._number(ENV, 0)
    if least <= 0:
        return
    try:
        if not fb.forward_mode.is_plain_prefill() or int(fb.input_ids.shape[0]) < least or not _home():
            return
        ints = lambda x: [int(v) for v in (x if x is not None else ())]  # noqa: E731
        got = dict(head=dict(rids=[str(r) for r in fb.rids or ()], prefix_lens=ints(fb.extend_prefix_lens_cpu), extend_lens=ints(fb.extend_seq_lens_cpu)), states=[], pool=runner.req_to_token_pool,
                   slots=None)
        if getattr(got["pool"], "mamba_pool", None) is not None:
            got["slots"] = got["pool"].translate_mamba_indices(got["pool"].get_mamba_indices(fb.req_pool_indices.long())).long()
            got["states"] = state_sums(got["pool"], got["slots"])
        T._HERE.batch = got
    except Exception as exc:  # noqa: BLE001 -- an instrument
        T._say_once(f"{MARK}: a pass without its requests and states: {type(exc).__name__}: {str(exc)[:200]}")


class Sketch(T.Pass):
    """A counted pass with its sums."""

    def __init__(self, host: bool, rank: int, round_no: int, rows: int, chunks: int, short: bool = False):
        super().__init__(host, rank, round_no, rows, chunks)
        self.short = bool(short)            # a piece no longer than a decode round: the partners' counts do not exist, nothing is judged
        self.sums: Dict[str, List[Tuple[int, torch.Tensor]]] = {}
        self.last_rows = False              # the rows a sparse layer chooses blocks for at the moment are the pass's last ones
        self.question: Optional[Tuple[Any, torch.Tensor, torch.Tensor]] = None     # (indexer, the pass's last row, its position) of the sparse layer that is about to ask
        self.head["short"] = int(self.short)
        self.batch = getattr(T._HERE, "batch", None) if host else None
        if self.batch is not None:
            self.head.update(self.batch["head"])
            for name, layer, x in self.batch["states"]:
                self._keep("state0." + name, layer, 0, x)
            self.batch["states"] = []
        try:
            from flliper.srt import formhp_pfpool as pool

            self.head["prefix"] = int(pool.pass_prefix() or 0)
        except Exception:  # noqa: BLE001 -- a figure of the file's head
            self.head["prefix"] = -1

    def _open(self, layer: int, chunk: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, dense: Optional[int]) -> None:
        super()._open(layer, chunk, h, ids, w, dense)
        self.sums = {}
        self._keep("in.sums", layer, chunk, quarters(h))
        edge = _edge.take(h.shape[0]) if self.host else None
        if edge is not None:
            self._keep("edge.ids", layer, chunk, edge[0]), self._keep("edge.logits", layer, chunk, edge[1])

    def _part(self, who: str, h: Optional[torch.Tensor], slots: torch.Tensor, w: torch.Tensor, y: Optional[torch.Tensor]) -> None:
        super()._part(who, h, slots, w, y)
        if self.open_ is not None and y is not None:
            at = self.open_.parts[who][-1][0]
            self.sums.setdefault(who, []).append((at, quarters(y)))

    def _rows_of(self, who: str, tok: torch.Tensor, slots: torch.Tensor, w: torch.Tensor, y: Optional[torch.Tensor], layer: int, at: int = 0) -> None:
        super()._rows_of(who, tok, slots, w, y, layer, at)
        if y is not None:
            self._keep(who + ".some_sums", layer, at, quarters(y))

    def note(self, name: str, x: Optional[torch.Tensor]) -> None:
        if x is not None and self.open_ is not None:
            self._try(lambda: self._keep(name + ".sums", self.open_.layer, self.open_.chunk, quarters(x)))

    def _shut(self, out: torch.Tensor) -> None:
        win = self.open_
        super()._shut(out)
        if win is None:
            return
        for who, calls in self.sums.items():
            at, x = calls[0]
            if len(calls) > 1 or int(x.shape[0]) != win.rows:
                whole = torch.zeros((win.rows, QUARTERS), dtype=torch.float32, device=x.device)
                for at, x in calls:
                    whole[at:at + int(x.shape[0])] += x
                x = whole
            self._keep(who + ".sums", win.layer, win.chunk, x)
        self.sums = {}
        self._keep("out.sums", win.layer, win.chunk, quarters(out))

    def asks(self, indexer: Any, x: torch.Tensor, positions: torch.Tensor) -> None:
        self._try(self._asks, indexer, x, positions)

    def _asks(self, indexer: Any, x: torch.Tensor, positions: torch.Tensor) -> None:
        self.question = (indexer, x[-1:].detach().clone(), positions[..., -1:].detach().clone())

    def asked(self, layer: int, q: torch.Tensor, keys: torch.Tensor, first: int, rows: int) -> None:
        self._try(self._asked, layer, q, keys, first, rows)

    def _asked(self, layer: int, q: torch.Tensor, keys: torch.Tensor, first: int, rows: int) -> None:
        if self.question is None or int(first) + int(q.shape[0]) != int(rows):
            return
        (indexer, x, at), self.question = self.question, None
        exact = question32(indexer, x, at)
        self._keep("question", layer, 0, q[-1:].float().flatten(1))
        self._keep("question32", layer, 0, exact.flatten(1))
        self._keep("scores32", layer, 0, scores32(exact[0], keys)[None])

    def scored(self, layer: int, scores: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, first: int, rows: int, k: int) -> None:
        self._try(self._scored, layer, scores, starts, ends, first, rows, k)

    def _scored(self, layer: int, scores: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, first: int, rows: int, k: int) -> None:
        _edge.turn_block(layer, scores, starts, ends, first, rows, k, self.head.get("rids", ()))
        self.last_rows = int(first) + int(scores.shape[0]) == int(rows)
        if self.last_rows:
            self._keep("scores", layer, 0, scores[-1:].to(torch.float32))
            self._keep("scores.span", layer, 0, torch.stack([starts[-1], ends[-1]]).to(torch.int32)[None])

    def chosen(self, layer: int, blocks: torch.Tensor) -> None:
        self._try(self._chosen, layer, blocks)

    def _chosen(self, layer: int, blocks: torch.Tensor) -> None:
        if self.last_rows:
            self._keep("blocks", layer, 0, blocks[-1:].to(torch.int32))
            self.last_rows = False
        table = halves(blocks.device)
        for a in range(0, int(blocks.shape[0]), SET_ROWS):
            part = blocks[a:a + SET_ROWS]
            self._keep("set", layer, a, table.index_select(0, part.reshape(-1).long().clamp(-1, BLOCKS - 1) + 1).view(part.shape).sum(-1))

    def tables(self) -> Dict[str, Any]:
        """Where the experts lay and who took over which, as the file holds it."""
        ints = lambda x: [int(v) for v in x]  # noqa: E731
        shares = []
        for layer, (plan, cold, dropped) in self.shares.items():
            names = [] if plan is None else T.taken_over(plan)
            shares.append([layer, [names and ints(names), names and ints(plan.owners or ())], {str(card): ints(rows) for card, rows in (cold or {}).items()}, ints(dropped)])
        return dict(tiers=[[first, *(x.tolist() for x in tables)] for first, _sign, tables in self.tiers], shares=shares, peers=list(self.peers), codes={str(r): ints(c) for r, c in self.codes.items()})

    def end(self) -> None:
        if self.batch is not None:
            self._try(lambda: [self._keep("state1." + name, layer, 0, x) for name, layer, x in state_sums(self.batch["pool"], self.batch["slots"])])
            self.batch = T._HERE.batch = None
        super().end()

    def done(self) -> None:
        home = _home()
        os.makedirs(home, exist_ok=True)
        path = os.path.join(home, f"{self.round:08d}_r{self.rank}_{os.getpid()}.tly")
        size = T.write(path, self, more=self.tables())
        logger.info("%s round=%d rank=%d rows=%d behind=%s of %s: %s, the thread of the pass spent %.2f ms on it, %.0f MiB: %s", MARK, self.round, self.rank, self.head["rows"], self.head.get("prefix_lens", "-"),
                    ",".join(self.head.get("rids", ())) or "-", self.failed or "whole", self.ms, size / (1 << 20), path)
        if not self.short:
            super().done()


def make(host: bool, rank: int, round_no: int, rows: int, chunks: int, short: bool) -> Optional[Sketch]:
    """Asked at every prompt pass's first window: a sketch of it, or None."""
    least = T._number(ENV, 0)
    if least <= 0 or (int(chunks) == 1 and int(rows) < least) or not _home():
        return None
    if _STATE["files"] >= T._number(FILES_ENV, FILES):
        T._say_once(f"{MARK}: {_STATE['files']} files written, {FILES_ENV} asks for no more")
        return None
    _STATE["files"] += 1
    return Sketch(host, rank, round_no, rows, chunks, short)


T.MAKERS.append(make)
