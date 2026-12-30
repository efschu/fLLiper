# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DRAFT-CELLS (v100-1224): the DFlash draft's attention over its int8 cells (srt/formhp_draft_cells.py), one launch a layer (jit_kernel/draft_window.py), in FlashInfer's place.

The kernel finds the cells of a session through the draft's own page table on the card, with the lengths on the card: nothing is planned on the host, no index list is made, there is no work buffer for the
split of the window beyond a few MiB, and the block's own K and V never go into the pool (the accepted rows' features write their cells later, as they always did). A position without a cell (slot 0) is
not attended to.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Union

import torch

logger = logging.getLogger(__name__)

#: of what an output adds up: its own BF16 rounding is 2^-9, the probabilities are FP16
TOLERANCE = 2.0 ** -7


def sessions_of(runner: Any) -> int:
    """The most sessions a round of this server has: its seats, or the widest graph its rounds are padded to."""
    sa = runner.server_args
    return max(1, int(getattr(sa, "max_running_requests", None) or 0), *(int(n) for n in (getattr(sa, "cuda_graph_bs_decode", None) or ())))


def checked(runner: Any, device: Any) -> Union["DraftWindow", str]:
    """The attention of this runner's draft once ``device`` wrote and read int8 cells right, else what did not hold. It needs no pool: the start asks before it makes one (formhp_draft_cells.settle)."""
    from flliper.srt.formhp_draft_cells import shape_of
    from flliper.jit_kernel.draft_window import unfit_card

    try:
        device = torch.device(device)
        why = unfit_card(device)
        if why is None:
            got = DraftWindow(runner, shape_of(runner), sessions_of(runner), device)
            why = got.selftest()
    except Exception as exc:  # noqa: BLE001 -- a kernel that does not build is an answer, too
        why = f"{type(exc).__name__}: {exc}"
    return got if why is None else why


def of(runner: Any) -> Optional["DraftWindow"]:
    """The attention of this runner's draft, checked, if its cells are int8 (None: any other runner, any other cells). One a runner, however many backends it gets."""
    from flliper.srt.formhp_draft_cells import INT8, MARK, refusal

    if not getattr(runner, "is_draft_worker", False) or getattr(runner, "draft_kv_cells", None) != INT8 or getattr(runner, "token_to_kv_pool", None) is None:
        return None
    got = runner.__dict__.get("_draft_window")
    if got is not None and got.pool is runner.token_to_kv_pool:
        return got
    if got is None or got.pool is not None:                                                           # (no pool: the start has checked it, the pool was made since)
        got = checked(runner, runner.token_to_kv_pool.k_buffer[0].device)
        if isinstance(got, str):
            raise RuntimeError(refusal(got))
    got.pool = runner.token_to_kv_pool
    runner.__dict__["_draft_window"] = got
    logger.info("%s attention ON: one launch a layer over %d cells and the block's own %d rows, %s parts a window at 1..%d sessions, %.1f MiB of its own; self-test off by at most %.2e of what an output "
                "adds up (%.2e allowed)", MARK, got.shape.window, got.shape.rows, "/".join(str(got.parts(s)) for s in range(1, got.sessions + 1)), got.sessions, got.bytes() / 2 ** 20, got.off_by,
                TOLERANCE)
    return got


def serving(runner: Any) -> Optional["DraftWindow"]:
    """What :func:`of` made for this runner, None = FlashInfer serves its draft."""
    return getattr(runner, "__dict__", {}).get("_draft_window")


class DraftWindow:
    #: blocks a launch aims at; a (session, pair of K/V heads) takes its share of them as parts of its window
    BLOCKS, MOST = 160, 12

    def __init__(self, runner: Any, shape: Any, sessions: int, device: torch.device):
        from flliper.jit_kernel import draft_window as dw

        self.runner, self.pool, self.shape, self.sessions, self.device = runner, getattr(runner, "token_to_kv_pool", None), shape, max(1, int(sessions)), device
        self.room = dw.scratch(self.sessions, shape.heads, shape.kv_heads, max(s * self.parts(s) for s in range(1, self.sessions + 1)), device)
        self.off_by = 0.0
        #: what the C++ round's recording asks of a draft's plan (formhp_cxx_tail: the plan it was recorded with still stands): there is none, lengths and lines are read on the card
        self._formhp_plan_sig = ("draft window", int(shape.window), self.sessions)

    def parts(self, sessions: int) -> int:
        return max(1, min(self.MOST, self.BLOCKS // (max(1, int(sessions)) * (self.shape.kv_heads // 2))))

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.room)

    def begin(self) -> None:
        """In the place of FlashInfer's plan, before a replay. A recording of the round learns that its draft has none to keep."""
        from flliper.srt.speculative.formhp_round_record import active

        rec = active()
        if rec is not None:
            rec.plan_sigs.append((self, self._formhp_plan_sig))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer: Any, forward_batch: Any) -> torch.Tensor:
        """A layer's draft rows (their Q, K, V in BF16, Q and K turned to their positions) over their sessions' windows and over each other."""
        from flliper.srt.layers.radix_attention import AttentionType

        if not forward_batch.forward_mode.is_target_verify():
            raise RuntimeError(f"the draft's int8 cells are read by its block's attention only, not in {forward_batch.forward_mode}")
        s = self.shape
        q, k, v = (x.reshape(-1, h, s.head_dim).to(torch.bfloat16) for x, h in ((q, s.heads), (k, s.kv_heads), (v, s.kv_heads)))
        n = int(q.shape[0]) // s.rows
        if n > self.sessions or n * s.rows != int(q.shape[0]):
            raise RuntimeError(f"{int(q.shape[0])} draft rows: the draft's attention has room for {self.sessions} sessions of {s.rows}")
        left = int(layer.sliding_window_size) if layer.sliding_window_size is not None else -1
        at = self.pool.local_slot(layer.layer_id)
        return self.attend(q.contiguous(), k, v, self.pool.k_buffer[at], self.pool.v_buffer[at], self.runner.req_to_token_pool.req_to_token, forward_batch.req_pool_indices[:n], forward_batch.seq_lens[:n],
                           left if left >= 0 else s.window + s.rows, float(layer.scaling), layer.attn_type != AttentionType.ENCODER_ONLY).view(-1, s.heads * s.head_dim)

    def attend(self, q, k, v, k_pool, v_pool, table, lines, lens, left: int, scale: float, causal: bool) -> torch.Tensor:
        from flliper.jit_kernel import draft_window as dw

        return dw.attend(q, k, v, k_pool, v_pool, table, lines, lens, width=self.shape.window, window_left=left, scale=scale, parts=self.parts(int(q.shape[0]) // self.shape.rows), room=self.room,
                         causal=causal)

    def selftest(self) -> Optional[str]:
        """The writer and the reader on this card, on a small pool of their own: a full window, a short one with holes, an empty one, beside each other. None = both hold, else what does not."""
        from flliper.jit_kernel import draft_window as dw
        from flliper.srt import formhp_kvint8 as ki

        s, dev = self.shape, self.device
        g = torch.Generator().manual_seed(1224)
        lens = [s.window, 300, 0, 1, 17, 2][: self.sessions]
        n, slots = len(lens), sum(lens) + 8
        make = lambda rows, h, size: (torch.randn((rows, h, s.head_dim), generator=g) * size).to(torch.bfloat16)  # noqa: E731
        q, k_own, v_own = make(n * s.rows, s.heads, 2.0), make(n * s.rows, s.kv_heads, 1.0), make(n * s.rows, s.kv_heads, 0.7)
        cells = [make(slots, s.kv_heads, size) for size in (1.0, 0.7)]
        order, table, at = torch.randperm(slots - 1, generator=g).int() + 1, torch.zeros((n + 1, s.window), dtype=torch.int32), 0
        for i, m in enumerate(lens):
            table[n - i, :m] = order[at: at + m]
            at += m
        if n > 1:
            table[n - 1, 5:9] = 0
        # the writer, as a round uses it: four sessions' blocks of eight rows in two layers, a block's last rows not accepted
        blocks, took = torch.arange(32).view(4, 8), torch.tensor([5, 8, 0, 8], dtype=torch.int32)
        row = ki.geometry(s.kv_heads, s.head_dim).row_bytes
        want = [ki.quantize_rows(c) for c in cells]
        bufs = [[torch.full((slots, 1, row), 7, dtype=torch.uint8, device=dev) for _layer in range(2)] for _half in cells]
        ki.quant_store_committed(*(torch.stack((torch.zeros_like(c), c))[:, : blocks.numel()].to(dev) for c in cells), *bufs, blocks.to(dev), took.to(dev), s.kv_heads, s.head_dim, bound=slots)
        written = (torch.arange(8)[None] < took[:, None]).reshape(-1)
        for half, w in zip(bufs, want):
            got = half[1].cpu().view(slots, row)
            if not bool((got[: blocks.numel()][~written] == 7).all()) or not bool((got[blocks.numel():] == 7).all()):
                return "the writer touched a row that was not accepted"
            a, b = (ki.dequantize_rows(x[: blocks.numel()][written], s.kv_heads, s.head_dim) for x in (got, w))
            if float(((a - b).abs().amax(-1) / b.abs().amax(-1).clamp_min(1e-6)).max()) > 1.01 / 127:
                return "the writer's codes are more than one step off formhp_kvint8's"
        k_pool, v_pool = (w.view(slots, 1, row) for w in want)
        scale = s.head_dim ** -0.5
        lines, lens_t = torch.arange(n, 0, -1), torch.tensor(lens, dtype=torch.int32)
        out = self.attend(*(t.to(dev) for t in (q, k_own, v_own, k_pool, v_pool, table, lines, lens_t)), s.window - 1, scale, False).cpu()
        ref, size = dw.reference(q, k_own, v_own, k_pool, v_pool, table, lines, lens_t, width=s.window, window_left=s.window - 1, scale=scale, dtype=torch.float32)
        off = ((out.float() - ref).abs() / size.clamp_min(1e-30)).amax()
        self.off_by = float(off)
        if bool(torch.isnan(out.float()).any()) or not self.off_by <= TOLERANCE:
            return f"its attention is off by {self.off_by:.2e} of what an output adds up ({TOLERANCE:.2e} allowed)"
        return None
