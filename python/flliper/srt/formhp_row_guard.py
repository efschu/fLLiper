# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MAP-BOUND and FORMHP-MAP-READGUARD for a server that lends rows of the 5090 without the K/V ladder (formhp_lend_rows: the Mistral models).

WHY. Lent rows get memory and lose it again beside a table that names, for every expert, the row he lies in. Where the table still names a row that has lost its memory, the kernels read the replacement page, or, once the
row has memory again, zeros. Of an EXL3 expert only the packed weights go: his scales are so small that they share a page with rows that stay. The sum is finite then and wrong, and nobody hears of it.

Two guards against exactly this were there already. The writers' one refuses a change of the table that names a row without memory (``formhp_control.bound_violations``: the exchange drops the job by name, nothing is
changed). The readers' one is a number a layer that every kernel compares a row with before it reads (``ExpertTierMap.host_slot_rows``): the lookup is left out and counted. Both learn the rows from the K/V ladder's arena,
and the lend has an arena of its own that told nobody.

THE ORDER, which is all there is to it:
  rows go:    the card has finished everything -> the number goes down, waited for -> the memory goes
  rows come:  the memory is there and zero -> nobody's entry names one of them -> the number goes up, waited for -> the exchange may use them

The step in the middle of the second line is :meth:`RowGuard.still_named`: an entry that outlived its row would become readable again with the row, and what it reads then is zeros. With one, the rows are not switched on.
The kernels go on leaving that expert out and counting it, and whoever asked for him gets an error instead of an answer (formhp_answer_guard)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-MAP-BOUND"
HOST, CPU = 0, 3


class RowGuard:
    """The rows of the 5090 that have memory, a layer: for the writers of the table as an array of the host's, for the kernels as the map's own tensor."""

    def __init__(self, arena: Any, drv: Any, modules: Sequence[Tuple[int, Any]] = ()):
        import torch

        from flliper.srt.layers.moe.formhp_control import register_row_bound

        self.arena, self.drv, self.map = arena, drv, drv.live_map
        self.rows = np.array([int(arena.mapped_rows(l)) for l in range(int(self.map.num_layers))], np.int32)
        self.stats = {"refused": 0, "home": 0}
        self.modules = [(int(l), m) for l, m in modules]
        self.said: Set[Tuple[int, int]] = set()
        dev = self.map.host_slot_rows.device
        self._pinned = self._stream = None
        if dev.type == "cuda":
            from flliper.srt.formhp_capture_gate import gated_pin
            from flliper.srt.formhp_devorder import own_stream

            self._pinned, self._stream = gated_pin(torch.zeros, (len(self.rows),), dtype=torch.int32, what="row_guard"), own_stream(dev)
        self._write()
        register_row_bound(self.map, arena.mapped_rows, self.rows)
        arena.on_rows = self.set

    def set(self, rows: Mapping[int, int]) -> None:
        """The arena's word (``on_rows``): so many rows of these layers have memory from now on -- called in front of an unmap, behind a map. Raises when the card could not be told: the rows stay as they are then."""
        for l, n in rows.items():
            if 0 <= int(l) < len(self.rows):
                self.rows[int(l)] = int(n)
        self._write()

    def _write(self) -> None:
        """On a stream of its own and waited for: some microseconds, whatever the compute stream has in front of it. A round that runs meanwhile may see either number: it asks for nobody in the rows between the two."""
        import torch

        t = self.map.host_slot_rows
        if self._stream is None:
            t.copy_(torch.from_numpy(self.rows))
            return
        from flliper.srt.formhp_blocking_sync import wait_stream
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE

        with CAPTURE_GATE.foreign("row_guard"), torch.cuda.stream(self._stream):
            self._pinned.numpy()[:] = self.rows
            t.copy_(self._pinned, non_blocking=True)
            wait_stream(self._stream, site="row_guard")          # (what the card waits for from this thread meanwhile comes: formhp_blocking_sync.owe)

    def still_named(self) -> List[Tuple[int, int, int, str]]:
        """(layer, expert, row, whose word) of everything that names a 5090 row without memory: the exchange's table, the map the kernels read, a switch that has begun. Asked before more rows are switched on."""
        drv, out, tabs = self.drv, [], []
        tb = getattr(getattr(drv, "executor", None), "tables", None)
        if tb is not None:
            tabs.append(("the exchange's table", np.asarray(tb.tier_of), np.asarray(tb.slot_of)))
        ht = getattr(self.map, "_host_tabs", None)
        if ht is not None:
            tabs.append(("the kernels' map", ht[0].numpy(), ht[1].numpy()))
        for who, T, S in tabs:
            hit = (T == HOST) & (S >= self.rows[:, None])
            if hit.any():
                out += [(int(l), int(e), int(S[l, e]), who) for l, e in zip(*np.nonzero(hit))]
        job = getattr(drv, "job", None)
        for m in getattr(job, "moves", None) or ():
            if int(m[4]) == HOST and int(m[5]) >= int(self.rows[int(m[0])]):
                out.append((int(m[0]), int(m[1]), int(m[5]), f"switch job {getattr(job, 'id', '?')}"))
        return out

    def broken(self) -> List[Tuple[int, int, int]]:
        """(layer, row, expert) of the rows with memory whose scales hold a number that is none, and an expert the table has there. One look at every such field of the 5090: for a hit, never in the everyday."""
        import torch

        marks, at = [], []
        for l, m in self.modules:
            n = int(self.rows[l])
            for _name, p in m.named_parameters(recurse=False):
                if p.is_floating_point() and p.dim() > 1 and int(p.shape[0]) >= n:
                    marks.append(torch.isfinite(p.data[:n].flatten(1)).all(1).logical_not_())
                    at.append(l)
        if not marks:
            return []
        bad = torch.cat(marks).cpu().numpy()
        tb, out, i = self.drv.executor.tables, set(), 0
        T, S = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
        for l, x in zip(at, marks):
            for r in np.flatnonzero(bad[i:i + len(x)]).tolist():
                out.update((l, int(r), int(e)) for e in np.flatnonzero((T[l] == HOST) & (S[l] == r)))
            i += len(x)
        return sorted(out)

    def owed(self, broken: Sequence[Tuple[int, int, int]] = ()) -> Dict[Tuple[int, int], int]:
        """{(layer, expert): row} of the experts :meth:`bring_home` still has to move: in a row without memory, or in a broken one. Without those who have no row in the RAM."""
        tb = self.drv.executor.tables
        out = {(l, e): r for l, e, r, who in self.still_named() if not who.startswith("switch job")}
        out.update({(l, e): r for l, r, e in broken if int(tb.tier_of[l][e]) == HOST and int(tb.slot_of[l][e]) == r})
        return {k: r for k, r in out.items() if k not in self.said}

    def bring_home(self, broken: Sequence[Tuple[int, int, int]] = ()) -> int:
        """Experts in a row without memory, or in a broken one, go back onto the row of the RAM that holds their bytes: the switch without a copy with which the exchange lets an expert go. -> how many went out with a
        switch now; the driver is asked again at the next tick while it is busy. An expert with no such row is named once: whoever asks for him gets an error until the next start."""
        drv = self.drv
        bx, want = getattr(drv, "_bufswap", None), self.owed(broken)
        if not want or bx is None or getattr(drv, "job", None) is not None or getattr(drv, "state", "idle") != getattr(drv, "IDLE", "idle"):
            return 0
        moves = []
        for (l, e), r in sorted(want.items()):
            row: Optional[int] = bx._demote_target(l, e, HOST)
            if row is not None:
                moves.append((l, e, HOST, r, CPU, int(row)))
            else:
                self.said.add((l, e))
                logger.error("%s layer %d expert %d is named in 5090 row %d, which does not hold him, and the RAM has no row with his bytes: every answer that asks for him ends with an error until the next start", MARK, l, e, r)
        if not moves or not drv.bufswap_flip(moves[:64]):
            return 0
        self.stats["home"] += len(moves[:64])
        logger.error("%s %d expert(s) go back onto the RAM rows that hold their bytes: %s", MARK, len(moves[:64]), ", ".join(f"layer {l} expert {e} row {r}" for l, e, _t, r, _c, _d in moves[:6]))
        return len(moves[:64])

    def refuse(self, named: List[Tuple[int, int, int, str]], why: str) -> None:
        """The line for it: the first eight times, then every 256th."""
        n = self.stats["refused"] = self.stats["refused"] + 1
        if n <= 8 or n % 256 == 0:
            logger.error("%s NO MORE ROWS: %d entr%s still name%s a 5090 row without memory (%s%s) -- with memory again the row would be read as zeros. The levels are not switched on (%s; %d times so far)", MARK, len(named),
                         "y" if len(named) == 1 else "ies", "s" if len(named) == 1 else "", ", ".join(f"layer {l} expert {e} row {r}, {w}" for l, e, r, w in named[:6]), " ..." if len(named) > 6 else "", why, n)


def attach(arena: Any, drv: Any, modules: Sequence[Tuple[int, Any]] = ()) -> Any:
    """The guard of a lend's arena, or None where the driver has no map with the readers' number (a stand-in of a test)."""
    if getattr(getattr(drv, "live_map", None), "host_slot_rows", None) is None:
        return None
    g = RowGuard(arena, drv, modules)
    logger.info("%s on: the lent rows of the 5090 are known to the writers of the table and to the kernels (%d layers, %d..%d rows with memory)", MARK, len(g.rows), int(g.rows.min(initial=0)), int(g.rows.max(initial=0)))
    return g
