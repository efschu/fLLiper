"""formhp-pf2b-runner-1108 S1g (part 5): the COMPOSITION of one stage on its own process -- hand-off in, the segment's layers (a graph per width),
hand-off out -- from the pieces built before: formhp_pf2b_link (FlagHandoffSender / FlagHandoffReceiver on S-E5's flag words, StageGraphs),
formhp_pf2b_episode (the shells filled from the place swap), the argument block (formhp_pf2b_program.ArgBlock).

``layer_fn(layer, x, block)`` is the stage's layer: on the cards the materialized decoder layer of the real model, whose attention / GDN
metadata comes from STATIC buffers (formhp_pf2b_meta.StageMeta) that ``meta_refresh(block)`` rewrites from the argument block BEFORE the replay
-- a captured graph froze the first block, so a layer reads its per-block metadata ONLY from those buffers, never from ``block``. The MoE
window goes through the exchange with the cursor's stage range.

MULTI-PASS (formhp_pf2b_passes): an episode spans several scheduler passes; ``begin()`` enters the stage episode once, ``run_blocks(blocks)``
runs one pass's micro-batches (the links, graphs and the mirror state persist across passes), ``end()`` leaves it. Every link has its own use
counter (the n-th put / take on it), so a link that carries only some blocks (the OUTPUT link: only the logit rows of requests whose prefill ends
in the pass) stays consistent on both sides: ``out_select(block)`` (sender) and ``in_rows(block)`` (receiver) are computed from the same
argument blocks on every rank -- a block they answer with no rows is skipped by both.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_pf2b_link import FlagHandoffReceiver, FlagHandoffSender, StageGraphs
from flliper.srt.formhp_pf2b_program import ArgBlock


class StageWorker:
    def __init__(self, layers: Tuple[int, int], *, layer_fn: Optional[Callable[[int, torch.Tensor, ArgBlock], torch.Tensor]] = None,
                 hc_cols: int, dtype: torch.dtype, device: Any = "cpu", receiver: Optional[FlagHandoffReceiver] = None,
                 sender: Optional[FlagHandoffSender] = None, graphs: Optional[StageGraphs] = None, episode: Any = None,
                 episode_weights: Optional[Dict[str, Dict[str, Any]]] = None,
                 meta_refresh: Optional[Callable[[ArgBlock], None]] = None,
                 out_select: Optional[Callable[[ArgBlock], Optional[Sequence[int]]]] = None,
                 in_rows: Optional[Callable[[ArgBlock], int]] = None, scratch_block: Optional[ArgBlock] = None,
                 segment_fn: Optional[Callable[[Optional[torch.Tensor], ArgBlock], torch.Tensor]] = None,
                 first_ids: Optional[Callable[[ArgBlock], torch.Tensor]] = None):
        self.l0, self.l1 = int(layers[0]), int(layers[1])
        self.layer_fn, self.hc_cols, self.dtype, self.device = layer_fn, int(hc_cols), dtype, device
        self.receiver, self.sender, self.graphs = receiver, sender, graphs
        self.episode, self.episode_weights = episode, episode_weights
        self.meta_refresh, self.out_select, self.in_rows = meta_refresh, out_select, in_rows
        self.scratch_block = scratch_block      # metadata of the graph capture: every row on the scratch state slot
        self.segment_fn = segment_fn            # the whole range in ONE call (a real stage: formhp_pf2b_meta.run_stage); else layer_fn per layer
        self.first_ids = first_ids              # the first stage: the block's token ids (the host's batch); later stages land them
        self.ids: Optional[torch.Tensor] = None # the current block's token ids (PLE) -- read by layer_fn / segment_fn, sent on
        self.clock = {"wait_ms": 0.0, "compute_ms": 0.0, "send_ms": 0.0, "mbs": 0, "passes": 0}
        self.n_take = 0
        self.n_put = 0
        self.active = False

    def _segment(self, x: torch.Tensor, blk: ArgBlock) -> torch.Tensor:
        if self.segment_fn is not None:
            return self.segment_fn(x, blk)
        for l in range(self.l0, self.l1):
            x = self.layer_fn(l, x, blk)
        return x

    def begin(self) -> None:
        if self.episode is not None:
            self.episode.enter(self.episode_weights or {})
        self.active = True

    def end(self) -> None:
        try:
            if self.episode is not None:
                self.episode.leave()
        finally:
            self.active = False

    def run_blocks(self, blocks: Sequence[ArgBlock], first_input: Optional[Callable[[ArgBlock], torch.Tensor]] = None) -> Dict[int, torch.Tensor]:
        """One pass: every micro-batch through this stage; returns ``{seq: rows}`` when this is the last stage (no sender)."""
        out: Dict[int, torch.Tensor] = {}
        for blk in blocks:
            t0 = time.perf_counter()
            if self.receiver is None:
                x = first_input(blk) if first_input is not None else None
                self.ids = self.first_ids(blk) if self.first_ids is not None else None
            else:
                rows = int(self.in_rows(blk)) if self.in_rows is not None else blk.rows
                if rows <= 0:
                    continue
                x = torch.empty(rows, self.hc_cols, dtype=self.dtype, device=self.device)
                self.ids = torch.empty(rows, dtype=torch.int32, device=self.device)
                self.receiver.take(self.n_take, rows, x, out_ids=self.ids)
                self.n_take += 1
            t1 = time.perf_counter()
            if self.meta_refresh is not None:
                self.meta_refresh(blk)
            if self.l1 <= self.l0:
                y = x
            elif self.graphs is not None:
                prime = refresh = None
                if self.meta_refresh is not None and self.scratch_block is not None:
                    prime = lambda: self.meta_refresh(self.scratch_block)   # noqa: E731
                    refresh = lambda blk=blk: self.meta_refresh(blk)        # noqa: E731
                y = self.graphs.run(("seg", self.l0, self.l1), x, lambda t, blk=blk: self._segment(t, blk), prime=prime, refresh=refresh)
                y = y.clone() if isinstance(y, torch.Tensor) else y
            else:
                y = self._segment(x, blk)
            t2 = time.perf_counter()
            if self.out_select is not None:
                sel = self.out_select(blk)
                if not sel:
                    y = None
                else:
                    idx = torch.as_tensor(list(sel), dtype=torch.long, device=y.device)
                    y = y[idx]
                    ids_out = self.ids[idx.to(self.ids.device)] if self.ids is not None else None
            else:
                ids_out = self.ids
            if y is not None:
                if self.sender is not None:
                    self.sender.put(self.n_put, blk.pack(), y, ids=ids_out)
                    self.n_put += 1
                else:
                    out[blk.seq] = y
            t3 = time.perf_counter()
            self.clock["wait_ms"] += (t1 - t0) * 1e3
            self.clock["compute_ms"] += (t2 - t1) * 1e3
            self.clock["send_ms"] += (t3 - t2) * 1e3
            self.clock["mbs"] += 1
        self.clock["passes"] += 1
        self._frame_check()
        return out

    def _frame_check(self) -> None:
        """Fix A on the card: the framed receiver's counters live in device memory (no host read per hand-off); ONE read per pass here. A
        tile that never matched ends the episode NAMED (its rows are wrong) -- never silently."""
        st = getattr(self.receiver, "frame_stats", None) if self.receiver is not None else None
        chk = getattr(st, "check", None)
        if chk is None:
            return
        status = int(chk())
        import logging

        logging.getLogger(__name__).info(st.line())
        if status != 0 or int(st.c.get("final_bad", 0)) > 0:
            raise RuntimeError(f"PF2B-FRAME: {st.c.get('final_bad', 0)} tile(s) never matched their trailer on {st.link} (status {status}) "
                               f"-- the episode ends here")

    def run(self, blocks: Sequence[ArgBlock], first_input: Optional[Callable[[ArgBlock], torch.Tensor]] = None) -> Dict[int, torch.Tensor]:
        """A whole one-pass episode: begin, the blocks, end."""
        self.begin()
        try:
            return self.run_blocks(blocks, first_input)
        finally:
            self.end()

