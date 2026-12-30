# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the experts' kernel of the format ``gguf`` for a supply, over ggml rows. An RTX card whose start has shown GGUF-TILES right (``gguf_tiles``: the blocks are read as they lie, fp16 activations) computes a wave with it.
A V100 whose start has shown GGUF-FUSED right has them unpacked in front of its tensor cores (``gguf_fused_sm70``). Any other card has the experts unpacked to fp16 (``gguf_unpack``) and multiplied the way ``formhp_pd_exl3`` has EXL3 experts
multiplied.

All 384 experts of a block of DeepSeek-V4.1 in one call, 16 384 rows: a 5090 43 ms (66 unpacked), a 3080 131 (210).

Everybody goes the same way, also an expert of few rows. llama.cpp's MMQ in steps of 2048 lanes takes a 5090 152 ms for those 16 384 rows and a 3080 497, and even with 64 rows an expert it is no faster than unpacking (44 ms
against 43, 147 against 113); with all lanes at once it is, and takes 5 GiB."""

from __future__ import annotations

import os
from typing import Any, List, Sequence, Tuple

import torch

from flliper.srt import formhp_pd_exl3 as E
from flliper.srt.formhp_pd_supply import Lanes

#: 0 = long prompts with GGUF experts go through passes with the partner cards, as before they had a kernel here. Read at the boot
ENV = "FLLIPER_FORMHP_PD_GGUF"


def on() -> bool:
    return str(os.environ.get(ENV, "") or "1").strip().lower() not in ("0", "false", "off", "no")


class Together(E.Together):
    """... over ``GgufArenaBlock``. ``bytes`` is what the buffers of the unpacked way take, on every card: GGUF-TILES' area is made for as many lanes a call as fit there, so that it can be switched off in the middle of a prompt."""

    def __init__(self, device: Any, hidden: int, inter: int, shards: int = 2):
        from flliper.srt.expfmt.formats import gguf as F
        from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70 as S
        from flliper.srt.expfmt.kernel_impl import gguf_tiles as T
        from flliper.srt.expfmt.kernel_impl import gguf_unpack as U

        super().__init__(device, hidden, inter, shards)
        self.U, self.T, self.S = U, T, S
        U._library(self.device)                              # (raises: this card has no launches for it)
        for t1, t2 in sorted({(tg, td) for tg, tu, td in F.boot_types().values() if tg == tu}):
            T.prepare(self.device, t1, t2, self.limit, int(hidden), self.inter)              # (known since the start; a V100 has it not ..)
            S.prepare(self.device, t1, t2, self.limit, int(hidden), self.inter)              # (.. and nobody else has this one)

    def learn(self, block: Any) -> int:
        return 0

    def few_rows(self) -> int:
        return 0

    def open(self) -> None:
        """Nothing: the area of a call is the call's, and the other way's buffers are made when it is gone."""

    def lanes_at_once(self, rows: int, top_k: int, places: int) -> int:
        """Lanes of one call of GGUF-TILES in :attr:`bytes`."""
        need = lambda n: self.T.work_bytes(rows, top_k, places, self.size[0], self.inter, lanes=n, fp16=True)  # noqa: E731
        n = min(rows * top_k, self.bytes // (2 * self.inter))
        while n > 1024 and need(n) > self.bytes:
            n -= 1024
        return n

    def __call__(self, out: torch.Tensor, x: torch.Tensor, block: Any, where: Sequence[Tuple[int, int]], lanes: Lanes) -> None:
        where = [(e, s) for e, s in where if lanes.count[e]]
        if not where:
            return
        if torch.is_tensor(out) and self.S.ready(self.device, int(block.t1), int(block.t2)):
            return self.fused(out, x, block, where, lanes)
        if not torch.is_tensor(out) or not self.T.takes(x, block.w13, block.w2, block.t1, block.t3, block.t2, lanes.ids):
            super().open()                                   # (a partner card that helps adds into places of its own: that way's products do)
            return self.unpacked(out, x, block, where, lanes)
        T, k = (int(v) for v in lanes.ids.shape)
        most = self.lanes_at_once(T, k, int(block.w13.shape[0]))
        w = torch.where(lanes.weights != 0, lanes.given.to(torch.float32), 0.0)              # (as the router wrote them; whom fp16 makes 0 is no lane of the count, and one more than that makes no number of a row)
        for some in self._calls(where, lanes, most):
            place = torch.full((len(lanes.count),), -1, dtype=torch.int32)
            for e, s in some:
                place[e] = s
            ids, n = place.to(x.device, non_blocking=True)[lanes.ids], sum(lanes.count[e] for e, _s in some)
            for a in range(0, T, T if n <= most else most):          # (one expert alone has more: his rows in several calls)
                at = slice(a, min(T, a + (T if n <= most else most)))
                self.T.run(x[at], block.w13, block.w2, block.t1, block.t2, ids[at], w[at], self.limit, add=out[at], out=out[at], lanes=min(n, most))

    def fused(self, out: torch.Tensor, x: torch.Tensor, block: Any, where: Sequence[Tuple[int, int]], lanes: Lanes) -> None:
        """A V100: the lanes lie in the order of their experts since the block's first wave and the host knows how many each has, so a wave is two launches for every 4 096 of its lanes; 18 MiB between them."""
        tok, w, start = lanes.by_expert()
        gate, up, down = self.tables[id(block)][0:7:3]
        self.S.sorted_lanes(x, tok, w.to(torch.float32), (gate, up, down), self.inter, int(block.t1), int(block.t2), [(s, start[e], lanes.count[e]) for e, s in where], self.limit, out)

    @staticmethod
    def _calls(where: Sequence[Tuple[int, int]], lanes: Lanes, most: int) -> List[List[Tuple[int, int]]]:
        """These experts in as few calls as their lanes allow, in their order."""
        out: List[List[Tuple[int, int]]] = [[]]
        n = 0
        for e, s in where:
            if out[-1] and n + lanes.count[e] > most:
                out.append([])
                n = 0
            out[-1].append((e, s))
            n += lanes.count[e]
        return out

    def know(self, block: Any) -> None:
        self.tables[id(block)] = self.U.tables(block.w13, block.w2)

    def unpacked(self, out: torch.Tensor, x: torch.Tensor, block: Any, where: Sequence[Tuple[int, int]], lanes: Lanes) -> None:
        experts, slots = (torch.tensor(v, dtype=torch.int64) for v in zip(*where))
        place = torch.full((len(lanes.count),), -1, dtype=torch.int64)
        place[experts] = torch.arange(len(where))
        place, slots = place.to(x.device, non_blocking=True), slots.to(x.device, non_blocking=True)
        tables = [t.index_select(0, slots) for t in self.tables[id(block)]]
        self.R.add_experts(self.U.Ext(self.ext), x, place[lanes.ids], lanes.weights, len(where), self.inter, tables, float(block.t1), float(block.t2), bool(self.gated), self.limit, [lanes.count[e] for e, _s in where], out)
