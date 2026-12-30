# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-MTP-PROBE): what the MTP head's 512 experts are used for, and rows to try other weights of them on.

Two questions (the head's experts take 5.6 GiB of the 5090, MXFP4): how unevenly are they used (a part of them on the card would do), and how often would 3 or 2 bits propose the same token?
* counts: one add a pass on the card, inside the captured graph too: ``count[e]`` = rows that asked for expert ``e``;
* rows: behind a prompt pass (never in a decode round) up to :data:`ROWS` rows of it -- the layer's input ``x0``, the residual ``res`` behind the attention, the token that really came -- as the file
  ``mtp-probe-<pid>-<n>.pt`` with the counts so far. :data:`MAX_ROWS` in all. From these the MoE, the norm and the lm_head are computed again elsewhere, with any weights.
* fewer experts, tried while the server runs (``FLLIPER_FORMHP_MTP_KEEP=<n>``, 0 = all): the head proposes with its ``n`` most used experts only. ``FLLIPER_FORMHP_MTP_KEEP_MODE=drop``: a row's other
  experts add nothing; ``reroute``: the row takes the best of the kept ones. Two tables on the card, read by the captured graph too, written behind a prompt pass. The weights stay where they are: this
  measures what fewer would cost, the target checks every token as ever.
An instrument: OFF unless ``FLLIPER_FORMHP_MTP_PROBE=1`` at the start; it holds hidden states of the prompts, so its files stay on this machine and go when the comparison is done. Never raises."""
from __future__ import annotations

import logging
import os
import queue
import threading
from typing import Any, Optional, Tuple

import torch

logger = logging.getLogger(__name__)
MARK, ENV, DIR_ENV = "FORMHP-MTP-PROBE", "FLLIPER_FORMHP_MTP_PROBE", "FLLIPER_FORMHP_MTP_PROBE_DIR"
ROWS, MAX_ROWS = 256, 40000
KEEP_ENV, MODE_ENV = "FLLIPER_FORMHP_MTP_KEEP", "FLLIPER_FORMHP_MTP_KEEP_MODE"
#: rows of the widest decode round (2 seats x 4 rows); a prompt's last piece this short counts as one, too
DECODE_ROWS = 8
#: uses below which the ranking says nothing yet
MIN_USES = 20000


def asked() -> Tuple[int, str]:
    try:
        n = max(0, int(os.environ.get(KEEP_ENV, "") or 0))
    except ValueError:
        n = 0
    return n, "reroute" if str(os.environ.get(MODE_ENV, "") or "drop").strip().lower() == "reroute" else "drop"


def on() -> bool:
    return str(os.environ.get(ENV, "0") or "0").strip().lower() in ("1", "true", "on", "yes")


class Probe:
    def __init__(self, experts: int, device: Any, directory: Optional[str] = None):
        self.count = torch.zeros(int(experts), dtype=torch.int64, device=device)
        #: the same for the rows of decode rounds alone: only they propose tokens, and prompt rows outnumber them by far
        self.count_decode = torch.zeros(int(experts), dtype=torch.int64, device=device)
        self.one = torch.ones((), dtype=torch.int64, device=device)
        #: added to the router's logits (0 or -inf) and multiplied onto the routed weights (1 or 0)
        self.bar = torch.zeros(int(experts), dtype=torch.float32, device=device)
        self.mul = torch.ones(int(experts), dtype=torch.float32, device=device)
        self.kept: Tuple[int, str] = (0, "drop")
        self.dir = directory or os.environ.get(DIR_ENV, "") or "/var/lib/htsglang/evidence/mtp-probe"
        self.rows, self.files, self.dead = 0, 0, False
        self.q: "queue.Queue[Any]" = queue.Queue(maxsize=8)
        os.makedirs(self.dir, exist_ok=True)
        threading.Thread(target=self._write, name="formhp-mtp-probe", daemon=True).start()
        logger.info("%s ON: counts of %d experts on %s, up to %d rows a prompt pass (%d in all) into %s", MARK, int(experts), device, ROWS, MAX_ROWS, self.dir)

    def routed(self, ids: torch.Tensor) -> None:
        """In every pass of the head, captured ones too: no host work, no branch on a value."""
        i = ids.reshape(-1).long()
        self.count.scatter_add_(0, i, self.one.expand(i.shape[0]))
        if int(ids.shape[0]) <= DECODE_ROWS:                 # (a pass's row count is fixed where it is captured)
            self.count_decode.scatter_add_(0, i, self.one.expand(i.shape[0]))

    def weigh(self, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return w * self.mul[ids.long()].to(w.dtype)

    def keep(self) -> bool:
        """Behind a prompt pass: the tables follow the switch. -> True where they changed. The set is the counts' at that moment and stays until the switch changes (the counts of a rerouted head name only
        what is kept, so a new number is ranked by the uses counted while ALL were open)."""
        want = asked()
        if want == self.kept or self.dead:
            return False
        try:
            n = int(self.count.shape[0])
            if self.kept[0] == 0:
                self.open_count = self.count.clone()
            if 0 < want[0] < n and int(self.open_count.sum()) < MIN_USES:
                return False
            out = torch.zeros(n, dtype=torch.bool, device=self.count.device)
            if 0 < want[0] < n:
                out[self.open_count.argsort(descending=True)[want[0]:]] = True
            self.bar.copy_(torch.where(out & (want[1] == "reroute"), float("-inf"), 0.0))
            self.mul.copy_(torch.where(out & (want[1] == "drop"), 0.0, 1.0))
            self.kept = want
            logger.info("%s KEEP %s experts, %s: they took %.1f %% of the uses", MARK, want[0] or "all", want[1], 100.0 * float(self.open_count[~out].sum()) / max(1, int(self.open_count.sum())))
            return True
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.dead = True
            logger.warning("%s off: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
            return False

    def sample(self, input_ids: torch.Tensor, lens: Any, x0: torch.Tensor, res: torch.Tensor) -> int:
        """Behind a prompt pass. Row i of a request holds the token after position i, so the head's guess there is judged by row i + 1's token; a request's last row has none. -> rows taken."""
        if self.dead or self.rows >= MAX_ROWS or self.q.full():
            return 0
        try:
            keep, off = [], 0
            for n in lens:
                keep.append(torch.arange(off, off + max(0, int(n) - 1)))
                off += int(n)
            at = torch.cat(keep) if keep else torch.empty(0, dtype=torch.int64)
            if at.numel() == 0 or off != int(x0.shape[0]):
                return 0
            at = at[:: -(-at.numel() // ROWS)]
            i = at.to(x0.device)
            self.q.put_nowait(dict(x0=x0[i].cpu(), res=res[i].cpu(), next=input_ids.reshape(-1)[i + 1].cpu(), at=at, count=self.count.cpu(), count_decode=self.count_decode.cpu()))
            self.rows += int(at.numel())
            return int(at.numel())
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.dead = True
            logger.warning("%s off: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
            return 0

    def _write(self) -> None:
        while True:
            d = self.q.get()
            try:
                p = os.path.join(self.dir, f"mtp-probe-{os.getpid()}-{self.files:04d}.pt")
                torch.save(d, p)
                self.files += 1
                if self.files in (1, 2) or self.files % 32 == 0:
                    c = d["count"].double().sort(descending=True).values
                    s = c.cumsum(0) / max(1.0, float(c.sum()))
                    logger.info("%s files=%d rows=%d uses=%d: the most used 128 / 256 / 384 experts take %.1f / %.1f / %.1f %% of them, %d never used", MARK, self.files, self.rows, int(c.sum()),
                                *(100.0 * float(s[min(k, len(s)) - 1]) for k in (128, 256, 384)), int((c == 0).sum()))
            except Exception as exc:  # noqa: BLE001
                self.dead = True
                logger.warning("%s off: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
