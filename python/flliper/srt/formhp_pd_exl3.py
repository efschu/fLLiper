# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the experts' kernel of the format ``exl3`` for a supply (``formhp_pd_supply``): ``expfmt/kernel_impl/exl3_recon.add_experts`` (ExLlamaV3's joint unpacking, MIT; an expert is unpacked once and
multiplied with all of its rows). Here is only what a supply has to say to it: which experts of a block these are, at which addresses they stand, and how many rows each has.

An expert with few rows can be computed packed, by the grouped kernel of every other window (ExLlamaV3's ``exl3_moe`` with its wide tiles, ``exl3_cuda``): of a block's 384 experts of DeepSeek the 217 that stand
in RAM get an eighth of the lanes. Nobody is, by default: that kernel has an expert computed by 8 of a 5090's 170 shader arrays, 21 experts at once, and lasts as long as its longest. With 16 experts of 64
rows it takes 65 us an expert against 135 unpacked, with a wave as uneven as they come (11 to 444 rows) the two ways together 7 % longer than unpacking everybody."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_pd_supply import Lanes

logger = logging.getLogger(__name__)
#: an expert with fewer rows is computed packed; 0, the default = nobody is
ENV_FEW = "FLLIPER_FORMHP_PD_FEW_ROWS"
#: the most rows the grouped kernel takes of an expert; the rows it is measured with, and how many experts at a time
MOST, PROBE, SOME = 256, (32, 224), 16
_SAID: set = set()                                               # cards that have said that the switch does nothing there


class Together:
    """``kernel(out, x, block, where, lanes)``: ``out`` fp32 [T, hidden], ``x`` fp16 [T, hidden], ``block`` an ``Exl3ArenaBlock``. Its buffers (``bytes``, 246 MiB for experts of
    5120 x 2304) stand from :meth:`open` to :meth:`close`, out of the pool that is current: beside a decode they would keep 23 experts from the card."""

    def __init__(self, device: Any, hidden: int, inter: int, shards: int = 2):
        from flliper.srt.expfmt.kernel_impl import exl3_cuda as G
        from flliper.srt.expfmt.kernel_impl import exl3_recon as R

        dev = torch.device(device)
        self.device = torch.device("cuda", torch.cuda.current_device()) if dev.type == "cuda" and dev.index is None else dev            # (the buffers are found by the device's full name)
        self.G, self.R, self.inter = G, R, int(inter)
        self.ext = G.ext()
        lack = [n for n in R._NEEDS if not callable(getattr(self.ext, n, None))]
        if lack:
            raise RuntimeError(f"FORMHP-PD: the installed exllamav3_ext has no {', '.join(lack)}")
        self.gated, _act, self.act, limit = G.kind_words(int(shards), self.ext)
        self.limit = float(limit)
        self.size, self.bytes, self.mine = (int(hidden), self.inter, bool(self.gated)), int(R.work_bytes(hidden, inter, bool(self.gated))), False
        self.tables: Dict[int, Tuple[torch.Tensor, ...]] = {}
        #: ... where the switch says nothing (:meth:`learn` measures it)
        self.few = 0

    def few_rows(self) -> int:
        """... 0 on a card whose module has no packed kernel (a V100's, ``exl3_sm70``), whatever the switch says: there everybody is unpacked, and that is said once."""
        try:
            few = max(0, min(MOST + 1, int(os.environ[ENV_FEW])))
        except (KeyError, ValueError):
            few = self.few
        if few and not callable(getattr(self.ext, "exl3_moe", None)):
            if str(self.device) not in _SAID:
                _SAID.add(str(self.device))
                logger.warning("FORMHP-PD %s=%d has no effect on %s: its module has no kernel for packed experts, every expert is unpacked", ENV_FEW, few, self.device)
            return 0
        return few

    def learn(self, block: Any) -> int:
        """From how many rows of an expert on unpacking pays here, by experts of ``block`` (whose tables are known): both ways take a time an expert and one a row, so two numbers of rows say it. Some 20 ms, once, while
        the card has nothing else to do. A card that cannot say it unpacks everybody."""
        n, self.few = min(SOME, int(block.num_experts)), 0
        try:
            self.buffers(), self.open()
            t = {way: [min(self._ms(way, block, n, r) for _ in range(4)) / n for r in PROBE] for way in ("packed", "unpacked")}
            (p0, p1), (u0, u1) = ((a - (b - a) / (PROBE[1] - PROBE[0]) * PROBE[0], (b - a) / (PROBE[1] - PROBE[0])) for a, b in (t["packed"], t["unpacked"]))
            self.few = 0 if p0 >= u0 else MOST + 1 if p1 <= u1 else max(0, min(MOST + 1, int((u0 - p0) / (p1 - u1))))
            logger.info("FORMHP-PD an expert with fewer than %d rows is computed packed (%s): %s us an expert packed, %s unpacked, for %d and %d rows, %d experts at a time", self.few, ENV_FEW,
                        *(" / ".join(f"{1e3 * v:.0f}" for v in t[way]) for way in ("packed", "unpacked")), *PROBE, n)
        except Exception as exc:  # noqa: BLE001 -- slower by some percent, not wrong
            logger.warning("FORMHP-PD every expert is unpacked: %s: %s", type(exc).__name__, str(exc)[:300])
        finally:
            self.close()
        return self.few

    def _ms(self, way: str, block: Any, n: int, rows: int) -> float:
        """The card's ms for the first ``n`` experts of the block with ``rows`` rows each."""
        lanes = Lanes(torch.arange(n, device=self.device).expand(rows, n), torch.ones((rows, n), device=self.device), n)
        x, out = torch.zeros((rows, self.size[0]), dtype=torch.float16, device=self.device), torch.zeros((rows, self.size[0]), device=self.device)
        lanes.by_expert()                                    # (once a block, whoever asks)
        card = torch.cuda.current_stream(self.device)
        card.synchronize()
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record(card)
        getattr(self, way)(out, x, block, [(e, e) for e in range(n)], lanes)
        b.record(card)
        b.synchronize()
        return a.elapsed_time(b)

    def open(self) -> None:
        self.mine = self.mine or (str(self.device), *self.size) not in self.R._BUF             # (another caller's stay where they are)
        self.R._buffers(self.device, *self.size)

    def open_in(self, runs: Sequence[torch.Tensor]) -> None:
        """:meth:`open`, with the buffers laid into these runs of bytes (a partner card's lent rows): as many experts and rows a group as fit."""
        key, (h, i, gated) = (str(self.device), *self.size), self.size
        if key in self.R._BUF:
            return                                           # (another caller's, or these)
        for group, rows in ((4, 4096), (4, 2048), (4, 1024), (2, 1024)):
            want = [("w", 2 * group * h * i), ("y", 4 * rows * h), ("x", 2 * rows * h), ("u", 2 * rows * i)] + ([("g", 2 * rows * i)] if gated else [])
            left, at, got = [int(r.numel()) for r in runs], [0] * len(runs), {}
            for name, n in want:
                k = next((k for k in range(len(runs)) if left[k] >= n + -n % 256), None)
                if k is None:
                    break
                got[name] = runs[k][at[k]: at[k] + n].view(torch.float32 if name == "y" else torch.float16)
                at[k], left[k] = at[k] + n + -n % 256, left[k] - n - -n % 256
            else:
                self.R._BUF[key], self.mine = {"group": group, "rows": rows, "g": None, **got}, True
                return
        raise RuntimeError(f"FORMHP-PD: the kernel's buffers do not fit into {[int(r.numel()) >> 20 for r in runs]} MiB")

    def close(self) -> None:
        if self.mine:
            self.R._BUF.pop((str(self.device), *self.size), None)
            self.mine = False

    def know(self, block: Any) -> None:
        """Where the slots of ``block`` are. Asked in front of the first piece that reads it, outside the piece's memory pool: the tables are kept."""
        self.tables[id(block)] = self.G.pointer_tables(block)

    def forget(self, block: Any) -> None:
        self.tables.pop(id(block), None)

    def __call__(self, out: torch.Tensor, x: torch.Tensor, block: Any, where: Sequence[Tuple[int, int]], lanes: Lanes) -> None:
        where = [(e, s) for e, s in where if lanes.count[e]]                 # (nobody of the block goes to the others: they are not unpacked)
        few = self.few_rows() if torch.is_tensor(out) else 0                 # (a partner card adds into places of its own, one behind the other: the packed kernel writes at a row's number)
        packed = [(e, s) for e, s in where if lanes.count[e] < few]
        if packed:
            self.packed(out, x, block, [(e, s) for e, s in packed if lanes.count[e]], lanes)
            where = [(e, s) for e, s in where if lanes.count[e] >= few]
        if where:
            self.unpacked(out, x, block, where, lanes)

    def packed(self, out: torch.Tensor, x: torch.Tensor, block: Any, where: Sequence[Tuple[int, int]], lanes: Lanes) -> None:
        """One launch a width of tiles over all of them; ``out`` fp32 [T, hidden]."""
        if not where:
            return
        G, dev, count = self.G, x.device, [lanes.count[e] for e, _s in where]
        tok, w, start = lanes.by_expert()
        n = sum(count)
        first, counts, slots = torch.tensor([[start[e] for e, _s in where] + [0], count + [0], [s for _e, s in where] + [0]], dtype=torch.int64).to(dev, non_blocking=True)
        at = torch.arange(n, device=dev) + torch.repeat_interleave(first - (torch.cumsum(counts, 0) - counts), counts, output_size=n)
        tok, w, t = tok[at], w[at], [a.index_select(0, slots[:-1]) for a in self.tables[id(block)]]
        b, lim2 = self.buffers(), (0.0,) if G.has_act_limit2(self.ext) else ()
        for lo, hi, tile in G.row_tiles(dev, True):
            if any(lo <= c <= hi for c in count):
                self.ext.exl3_moe(x, out, counts, tok, w, b["sg"], b["su"], b["ig"], b["iu"], self.act, float(block.k13), float(block.k13), float(block.k2), *t, False, True, False, True, False, True, self.limit,
                                  *lim2, -1, None, None, lo, hi, tile, *((None,) if lim2 else ()))

    def buffers(self) -> Dict[str, torch.Tensor]:
        """The grouped kernel's own, which this card's tier calls have had since the boot (whatever their number of routes: these four do not depend on it)."""
        key = (str(self.device), *self.size[:2])
        return next((b for k, b in self.G._FUSED.items() if k[:3] == key), None) or self.G._fused_buffers(self.device, *self.size[:2], 1)

    def unpacked(self, out: torch.Tensor, x: torch.Tensor, block: Any, where: Sequence[Tuple[int, int]], lanes: Lanes) -> None:
        experts, slots = (torch.tensor(v, dtype=torch.int64) for v in zip(*where))
        place = torch.full((len(lanes.count),), -1, dtype=torch.int64)
        place[experts] = torch.arange(len(where))
        place, slots = place.to(x.device, non_blocking=True), slots.to(x.device, non_blocking=True)
        self.R.add_experts(self.ext, x, place[lanes.ids], lanes.weights, len(where), self.inter, [t.index_select(0, slots) for t in self.tables[id(block)]], float(block.k13), float(block.k2),
                           bool(self.gated), self.limit, [lanes.count[e] for e, _s in where], out)

    def settle(self) -> None:
        """Behind a piece: the card has counted what the host said (it raises otherwise)."""
        self.R.settle()
