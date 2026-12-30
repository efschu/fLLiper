# SPDX-License-Identifier: Apache-2.0
"""FORMHP-WIDE-ROUND (nemochonk-1223, stage 2 of FORMHP-SHORT-READ): one more recorded verify round, of ONE request and as many rows as the widest recorded round has (the Qwen: 8 requests
x 8 rows = 64; the 95B: 8 x 4 = 32) -- the short rest of a prompt goes through it in one launch.

WHY. A rest of 45 tokens is six rounds of eight rows (~96 ms on the Qwen) or a prompt pass (130-180 ms); a recorded round of 64 rows takes ~35 ms (8 requests, start 11 of 23.12.).

WHAT IT IS. For the model a verify round with 64 "drafts": the same graph runner, buffers, attention metadata and expert windows (every partner card has the 64-row window recorded already: eight seats use it).
What is laid out for eight steps is read as one request with many: the per-step records are scratch between a round's launch and its commit, and a short read runs alone, so the records of all requests' rows are
taken as one row (:func:`one_row`: the ring of the recurrent layers 9 x 16 steps on the Qwen, the conv windows, the per-layer embeddings' conv and token history). Every request
index leads to that one row (stride 0), so no index changes. The 95B keeps a full state behind every step (24 MiB each), and a row of the check is one request's, with pages while he is there (FORMHP-SEAT-PAGES): it reads and
writes the first row alone. A prompt's rest is known to its end, so all that is ever asked for is the state behind its last token and one on the way that the prefix tree keeps: the round is told which (:class:`Places`) and
writes those two, with their conv windows, and no others: less memory by seven rows, and less to write. Only the sparse attention's ring of keys not yet pooled keeps what other requests still need: the round has a ring of its own (:func:`carry` moves the
few open keys in and out).

THE ROWS BEHIND THE PROMPT'S END are refused drafts: their entries of the cell table lead to the padding cell while the round runs (:func:`cells_behind`), their experts are masked out
(speculative/formhp_verify_rowmask), the commit keeps the prompt's rows.

COST. One more graph beside those of the recorded widths (5-10 MiB on the 5090), the ring of its own (~2 MiB). ``FLLIPER_FORMHP_WIDE_ROUND`` = its rows (default and 1: as above; 0 = none is recorded). A capture that
fails is named and leaves the server as it was: the short read then uses the round's own width.

Fremdprojekte: the second verify shape of a runner is the dual-group lane's (DecodeCudaGraphRunner.lane_verify_shape, this tree); Basalt has one width per read (qwen4exp/serve/slots.cpp read_windows)."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK, ENV, LABEL = "FORMHP-WIDE-ROUND", "FLLIPER_FORMHP_WIDE_ROUND", "wide"
ATTR = "_formhp_wide"                                          # on the target's graph runner: the round's :class:`Wide`


# -- records laid out for (rows, steps), read as one row of rows x steps ----------------------------------------------------------------------------------------------------------------------------
def one_row(t: torch.Tensor, row: int, step: int, need: int) -> torch.Tensor:
    """``t`` (dense) with dimension ``row`` read as one row and dimension ``step`` as ``need`` steps, in the same memory: scratch, no value keeps its place. Every row index is that row (stride 0)."""
    if not t.is_contiguous() or not row < step < t.dim():
        raise ValueError(f"{MARK}: records of shape {tuple(t.shape)} with strides {tuple(t.stride())} are not dense")
    if int(need) > int(t.shape[row]) * int(t.shape[step]):
        raise ValueError(f"{MARK}: {int(need)} steps do not fit into {int(t.shape[row])} rows of {int(t.shape[step])}")
    size = [int(x) for x in t.shape]
    size[step] = int(need)
    stride, n = [0] * len(size), 1
    for d in range(len(size) - 1, row, -1):
        stride[d], n = n, n * size[d]
    for d in range(row):
        stride[d] = int(t.stride(d))
    return t.as_strided(size, stride, t.storage_offset())


def whole_rows(t: torch.Tensor, row: int, need: int) -> torch.Tensor:
    """``t`` [.., rows, steps, ..] as ONE row of all their steps, [.., 1, rows x steps, ..]: dense, as the copy of a state behind an accepted step wants its source (fused_mamba_state_scatter_with_mask). For
    records that are filed by a request's place in the round -- 0 here --, not by its row in the pool."""
    if not t.is_contiguous() or int(need) > int(t.shape[row]) * int(t.shape[row + 1]):
        raise ValueError(f"{MARK}: {int(need)} steps do not fit into {int(t.shape[row])} rows of {int(t.shape[row + 1])}, or the records are not dense")
    return t.flatten(row, row + 1).unsqueeze(row)


#: states behind a step a wide round can keep: the one behind the last row that belongs to the prompt, and one more
STATES = 2


class Places:
    """Which of a wide round's states are written, and where: ``table`` int32 [W], read by the recorded round, the place in the row of the state behind step t, -1 = nobody asks for it.

    What is not written does not exist, and nobody may take what lies there from a round before: who commits says on the host which steps he will read (:meth:`check`, an error if they were not asked for in front of the launch),
    and :meth:`of` answers nobody who has not."""

    def __init__(self, W: int, device: Any):
        self.table = torch.full((int(W),), -1, dtype=torch.int32, device=device)
        self.asked: Tuple[int, ...] = ()
        self._said = False

    def ask(self, steps: Sequence[int]) -> None:
        """In front of the launch: the states behind these steps are wanted."""
        steps = sorted({int(s) for s in steps})
        if len(steps) > STATES or any(not 0 <= s < int(self.table.numel()) for s in steps):
            raise ValueError(f"{MARK}: states behind the steps {steps} of a round of {int(self.table.numel())}, it can keep {STATES}")
        self.asked, self._said = tuple(steps), False
        self.table.copy_(torch.tensor([steps.index(s) if s in steps else -1 for s in range(int(self.table.numel()))], dtype=torch.int32), non_blocking=True)

    def check(self, steps: Sequence[int]) -> None:
        """In front of a commit that reads the states behind these steps (negative ones: of nobody)."""
        away = sorted({int(s) for s in steps if int(s) >= 0} - set(self.asked))
        if away:
            raise RuntimeError(f"{MARK}: a commit wants the states behind the steps {away} of the round, which has written those behind {list(self.asked)} alone")
        self._said = True

    def of(self, steps: torch.Tensor) -> torch.Tensor:
        """The places of the states behind ``steps`` (negative ones stay)."""
        if not self._said:
            raise RuntimeError(f"{MARK}: a commit out of a wide round that has not said which states it reads: only those behind {list(self.asked)} were written")
        at = self.table.index_select(0, steps.clamp(min=0).to(torch.long)).to(steps.dtype)
        return torch.where(steps < 0, steps, at)


def wide_states(pool: Any, W: int) -> Dict[str, Any]:
    """The state pool's cache with its per-step records read as one request's (MambaPool.SpeculativeState), and the conv records' own form."""
    c = pool.mamba_cache
    new: Dict[str, Any] = {}
    if getattr(c, "intermediate_ssm", None) is not None:       # [layers, rows, steps, ..]
        return _in_one_row(pool, W)
    for name in ("replayssm_d", "replayssm_k", "replayssm_g", "replayssm_rawv", "replayssm_rawk"):      # [layers, rows, heads, steps(, ..)]
        if getattr(c, name, None) is not None and getattr(c, "intermediate_ssm", None) is None:
            new[name] = one_row(getattr(c, name), 1, 3, W)
    phys, views = [], []
    for p, (_dim, win) in zip(pool._intermediate_conv_window_phys, pool.cache_params.shape.conv):
        if p.dim() != 4:
            raise ValueError(f"{MARK}: the conv windows are kept one by one (a tree of drafts), not overlapped")
        q = one_row(p, 1, 3, W + int(win) - 1)                 # [layers, rows, dim, steps + win - 1]; step t's window starts at column t
        phys.append(q)
        views.append(q.as_strided((q.shape[0], q.shape[1], W, q.shape[2], int(win)), (q.stride(0), 0, 1, q.stride(2), 1), q.storage_offset()))
    new["intermediate_conv_window"] = views
    return {"mamba_cache": dataclasses.replace(c, **new), "_intermediate_conv_window_phys": phys}


def _in_one_row(pool: Any, W: int) -> Dict[str, Any]:
    """The same where a step's record is a full state: everything in the first row, whatever lies between the rows. It holds the states that are asked for (:class:`Places`), and the window behind each of them where a round of
    the drafter's keeps the overlapped ones of its steps."""
    c, phys, views = pool.mamba_cache, [], []
    row = c.intermediate_ssm[:, :1, :STATES]
    if int(row.shape[2]) != STATES or not row[0, 0].is_contiguous():
        raise ValueError(f"{MARK}: a row of the check of shape {tuple(row.shape)} with strides {tuple(row.stride())} does not hold {STATES} states in one piece")
    for p, (dim, win) in zip(pool._intermediate_conv_window_phys, pool.cache_params.shape.conv):
        if p.dim() != 4 or int(p.shape[3]) < STATES * int(win):
            raise ValueError(f"{MARK}: the conv windows of shape {tuple(p.shape)} are kept one by one (a tree of drafts), or a row has no room for {STATES}")
        q = p[:, :1, :, : STATES * int(win)]
        phys.append(p[:, :1])                                  # [layers, 1, dim, steps + win - 1]; the window of place k in the columns k win ..
        views.append(q.as_strided((q.shape[0], 1, STATES, int(dim), int(win)), (q.stride(0), 0, int(win), q.stride(2), 1), q.storage_offset()))
    return {"mamba_cache": dataclasses.replace(c, intermediate_ssm=row, intermediate_conv_window=views), "_intermediate_conv_window_phys": phys, "verify_places": Places(W, row.device)}


class Wide:
    """What a round of ``W`` rows of one request changes on the runner, the pools and the backend for as long as it is captured or launched (:meth:`shape`)."""

    def __init__(self, graphs: Any, W: int):
        from flliper.srt import formhp_seats

        self.graphs, self.W, self.ready, self.runner = graphs, int(W), False, graphs.model_runner
        self.asks = 1 << 30                                    # places of the K/V ring one call of its recording may need (:func:`capture`); not recorded: nobody knows
        rtp = self.runner.req_to_token_pool
        self.put: List[Tuple[Any, str, Any]] = []
        states = getattr(rtp, "mamba_pool", None)
        #: None = the pool keeps every step's record
        self.places: Optional[Places] = None
        if states is not None:
            new = wide_states(states, self.W)
            self.places = new.get("verify_places")
            self.put += [(states, k, v) for k, v in new.items()]
        conv, words = getattr(rtp, "short_conv_pool", None), getattr(rtp, "ngram_pool", None)
        if getattr(conv, "intermediate_conv_state", None) is not None:
            self.put.append((conv, "intermediate_conv_state", whole_rows(conv.intermediate_conv_state, 1, self.W)))
        if getattr(words, "intermediate_context", None) is not None:
            self.put.append((words, "intermediate_context", whole_rows(words.intermediate_context, 0, self.W)))
        self.kv = kv = self.runner.token_to_kv_pool
        self.ring = bool(getattr(kv, "qsa_key_state_buffer_pool", None))
        if self.ring:
            from flliper.srt.layers.attention.qsa.metadata import qsa_ring_depth_for

            self.ratio = int(kv.qsa_compress_ratio)
            depth, rows = qsa_ring_depth_for(self.ratio, self.W), int(kv.qsa_num_request_slots)
            self.keys = [torch.zeros((rows * depth, *b.shape[1:]), dtype=b.dtype, device=b.device) for b in kv.qsa_key_state_buffer_pool]
            self.rope = torch.zeros((rows * depth, *kv.qsa_rope_position_buffer.shape[1:]), dtype=kv.qsa_rope_position_buffer.dtype, device=kv.qsa_rope_position_buffer.device)
            self.depth = depth
            self.put += [(kv, "qsa_ring_depth", depth), (kv, "qsa_key_state_buffer_pool", self.keys), (kv, "qsa_rope_position_buffer", self.rope)]
        from flliper.srt.speculative import formhp_verify_rowmask as rowmask

        masks = [m for m in rowmask.window_masks() if int(m.numel()) >= self.W]
        self.mask = rowmask.RowMaskArm(self.W, masks) if masks else None      # (all ones at rest: a round of the drafter's narrows its own)
        # (a mixer that scores its queries step by step -- the 95B's sparse attention, 8 MiB of scores a row: in steps of the round's own rows, the calls and buffers of a round with every seat in use)
        self.put += [(m, "query_chunk", int(graphs.num_tokens_per_bs)) for m in self._modules() if isinstance(getattr(m, "query_chunk", None), int)]
        back = self.runner.attn_backend
        full = getattr(back, "full_attn_backend", back)
        if hasattr(full, "_cuda_graph_metadata"):              # (keyed by mode and requests: the narrow round of one request has the same key)
            self.put.append((full, "_cuda_graph_metadata", {}))
        seats = formhp_seats.ring_floor_seats() if formhp_seats.ring_armed() else None
        if seats and isinstance(getattr(full, "query_chunk", None), int):
            # (the Qwen's sparse attention: a step's cells have to lie in the K/V ring together, and that is mapped for the seats in use -- as many rows a step as the fewest seats have)
            self.put.append((full, "query_chunk", int(seats) * int(graphs.num_tokens_per_bs)))
        if "_formhp_commit_graph" in getattr(back, "__dict__", {}) or hasattr(back, "_formhp_commit_graph_run"):
            self.put.append((back, "_formhp_commit_graph", _NoCommitGraph()))      # (its commits run launch by launch: a recording of its own would be made in the running server)
        self.put += [(graphs, "num_tokens_per_bs", self.W), (graphs, "speculative_num_draft_tokens", self.W), (graphs, "speculative_num_steps", self.W - 1), (graphs, "_wide_active", self.W)]

    def _modules(self) -> Any:
        mods = getattr(getattr(self.runner, "model", None), "modules", None)
        return list(mods()) if callable(mods) else []

    def warm_commit(self) -> None:
        """The commit behind such a round, once with nothing accepted, in both forms (with and without a slot the prefix tree keeps): its kernels are made for the ring's length, and the first follow-up question
        shall not wait for the compiler. A step of -1 moves nothing (the masked scatter's rule, HybridLinearAttnBackend._commit_replayssm_spec_after_verify)."""
        r = self.runner
        if getattr(r, "mambaish_config", None) is None:
            return
        none = torch.full((1,), -1, dtype=torch.int64, device=r.device)
        if self.places is not None:
            self.places.check(())
        with self.shape():
            for tracks in (None, none.clone()):
                r.attn_backend.update_mamba_state_after_mtp_verify(last_correct_step_indices=none, mamba_track_indices=tracks, mamba_steps_to_track=None if tracks is None else none, model=r.model)

    @contextlib.contextmanager
    def shape(self, *more: Tuple[Any, str, Any]) -> Iterator[None]:
        """The round's shape for the duration (``more`` = the worker's own numbers); everything stands as before afterwards, also after an error."""
        none = object()
        held = []
        try:
            for obj, name, value in (*self.put, *more):
                held.append((obj, name, obj.__dict__.get(name, none)))
                setattr(obj, name, value)
            yield
        finally:
            for obj, name, value in reversed(held):
                delattr(obj, name) if value is none else setattr(obj, name, value)

    def table_rows(self) -> int:
        return int(self.runner.req_to_token_pool.req_to_token.shape[1])

    def fits(self, end: int) -> bool:
        """Has the K/V ring a place for every block one call can name, for a request whose rows end in front of ``end``? The ring follows the seats (formhp_seats.SeatRing) and holds eight rows' blocks for each, and
        what finds no place is left out of the attention. A call names at most what the recording asked for, and no block but the request's own."""
        from flliper.srt import formhp_kvstream as kvs

        sp = kvs.pool_streams(self.kv)
        if sp is None:
            return True                                        # (the K/V lie on the card)
        own = int(end) // kvs.CELLS_PER_BLOCK + 2 if int(getattr(sp, "page_size", 1)) % kvs.CELLS_PER_BLOCK == 0 else int(end)
        return min(self.asks, own) <= min(int(ls.live_slots) for ls in sp.layer_streams)

    @contextlib.contextmanager
    def around(self, slot: int, start: int, rows: int, end: int, numbers: Sequence[tuple], keep: Sequence[int] = ()) -> Iterator[None]:
        """One launch and its commit: ``rows`` rows of request row ``slot`` behind ``start``, the prompt ends at ``end``; ``keep``: steps whose states are kept beside the one behind the last of them. The rows behind that are nobody's: their entries of the cell table lead to the padding cell
        (the next admission writes the real ones), their experts are not asked."""
        stop = int(start) + self.W
        if stop > int(end):
            self.runner.req_to_token_pool.req_to_token[int(slot), int(end):stop] = 0
        if self.places is not None:
            self.places.ask((int(rows) - 1, *keep))
        self.carry(slot, start, back=False)
        masked = self.mask is not None and stop > int(end) and self.mask.arm([int(end) - int(start)], 1)
        try:
            with self.shape(*numbers):
                yield
        finally:
            if masked:
                self.mask.reset()
        self.carry(slot, int(start) + int(rows), back=True)

    # -- the sparse attention's keys that wait for their group -----------------------------------------------------------------------------------------------------------------------------------
    def carry(self, slot: int, end: int, back: bool) -> None:
        """The keys of the group that is open behind ``end`` rows of request row ``slot``: into the round's ring (before it) or from it into the request's (``back``, behind it)."""
        if not self.ring or int(end) % self.ratio == 0:
            return
        at = range(int(end) // self.ratio * self.ratio, int(end))
        dev = self.rope.device
        mine = torch.tensor([int(slot) * self.depth + p % self.depth for p in at], dtype=torch.long).to(dev, non_blocking=True)
        its = torch.tensor([int(slot) * int(self.kv.qsa_ring_depth) + p % int(self.kv.qsa_ring_depth) for p in at], dtype=torch.long).to(dev, non_blocking=True)
        for a, b in zip([*self.keys, self.rope], [*self.kv.qsa_key_state_buffer_pool, self.kv.qsa_rope_position_buffer]):
            if back:
                b.index_copy_(0, its, a.index_select(0, mine))
            else:
                a.index_copy_(0, mine, b.index_select(0, its))


class _NoCommitGraph:
    def run(self, *_a: Any, **_k: Any) -> bool:
        return False


#: what it adds to the host card (formhp_plan.wide_round_mib): a verify graph beside the recorded ones 5 - 10 MiB (start 13 of 23.12.: avail 3.28 -> 3.25 GB over seven more widths), its ring 2 MiB
BOOK_MIB = 16


def booking_mib() -> int:
    """MiB the plan books for it; 0 = switched off."""
    try:
        return BOOK_MIB if int(str(os.environ.get(ENV, "") or "1").strip()) > 0 else 0
    except ValueError:
        return BOOK_MIB


# -- boot -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def rows_for(graphs: Any) -> int:
    """The rows this runner's wide round gets; 0 = none (switched off, no Form B host's target, nothing wider than its own round)."""
    from flliper.srt import formhp_worker_forward as wf

    raw = str(os.environ.get(ENV, "") or "").strip()
    most, own = int(graphs.max_bs) * int(graphs.num_tokens_per_bs), int(graphs.num_tokens_per_bs)
    try:
        want = int(raw) if raw else most
    except ValueError:
        want = most
    runner = graphs.model_runner
    hook = wf.formhp_graph_hooks(runner)
    if want <= 0 or hook is None or getattr(runner, "is_draft_model_runner", False) or not runner.spec_algorithm.is_speculative():
        return 0
    want = min(most if want == 1 else want, most, int(hook.max_rows))      # (1 = on, as everywhere: it recorded nothing without a word; the buffers, the logits and the experts' window are cut for that many)
    return want if want >= 2 * own else 0


def capture(graphs: Any, stream_idx: Optional[int]) -> None:
    """Called once, behind the recordings of the round's own widths (largest first: this one shares their memory)."""
    from flliper.srt import formhp_kvstream as kvs
    from flliper.srt.model_executor.runner.decode_cuda_graph_runner import torch_compile_decoration

    W = rows_for(graphs)
    if not W:
        return
    try:
        w = Wide(graphs, W)
        rings = getattr(kvs.pool_streams(w.kv), "layer_streams", None) or ()
        for ls in rings:
            ls.asked = 0
        with w.shape(), torch_compile_decoration.patch_model(graphs.model_runner.model, False, num_tokens=W, tp_group=graphs.model_runner.tp_group) as forward:
            graphs.capture_one_shape(1, forward, stream_idx, f"{LABEL}{W}")
            stray = getattr(graphs, "_fork_stray", None)       # (the 95B's state: blocks that run their mixer beside the experts)
            if stray is not None and stray("the wide round"):
                graphs.capture_one_shape(1, forward, stream_idx, f"{LABEL}{W}")
        w.asks = max((int(ls.asked) for ls in rings), default=0) or w.asks
        w.warm_commit()
        w.ready = True
        setattr(graphs, ATTR, w)
        logger.info("%s recorded: one request, %d rows (a round of its own has %d), beside the graphs of the round's widths (%s; 0 = none)", MARK, W, int(graphs.num_tokens_per_bs), ENV)
    except Exception as exc:  # noqa: BLE001 -- the server goes on without it
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise                                              # (a stream that still records cannot be used: the boot has to say so)
        logger.error("%s NOT recorded (%s: %s): a short rest is read in the round's own width, a follow-up question of a few words begins its answer later", MARK, type(exc).__name__, str(exc)[:300])


def of(runner: Any) -> Optional[Wide]:
    """The target's wide round, or None."""
    w = getattr(getattr(runner, "decode_cuda_graph_runner", None), ATTR, None)
    return w if w is not None and w.ready else None
