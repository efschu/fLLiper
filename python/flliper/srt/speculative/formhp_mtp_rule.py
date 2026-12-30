# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MTP-RULE (qwen-mtp-1224): how many drafts of a chain a round of the MTP drafter may use, by the drafts' own probabilities.

WHAT WAS THERE. A fixed chain: every round drafts and verifies the same number of rows. FORMHP-ADAPTIVE-K narrows the DFlash block by what earlier rounds accepted;
SGLang's adaptive_chain picks one chain length for a whole batch. Neither looks at the drafts of THIS round, and neither runs under the MTP drafter of Form B.

WHAT BASALT DOES (MIT, include/basalt/core/draft_cum.hpp, src/models/qwen4exp/decode/mtp/draft.cpp, window 8): draft j stays while the estimated chance that drafts
0 .. j are ALL accepted is at least a threshold -- the product of an acceptance rate looked up for each draft's probability. The table below is Basalt's for its MTP
chain. The rule only decides what is proposed: the target's verify decides every token.

HERE, all of it on the card (a recorded round and a round of Python read the same words):
* ``p`` [rows, steps]: the drafter's probability of each draft, written where the draft is picked (:meth:`write`);
* ``keep`` [rows]: how many drafts of the row's chain count -- the rule's answer (:meth:`decide`, behind the chain), at most the cap;
* the accept ends at ``keep`` (:meth:`cut`: the chain's pointer to its next node ends there, greedy and sampled accepts walk that pointer);
* the verify's rows behind it touch no expert (the window's row mask of FORMHP-ADAPTIVE-K, :meth:`mask`): the window gets cheaper, not only shorter;
* ``table`` [steps, bins, tested | accepted]: every tested draft by its place and its probability (:meth:`count`) -- what the bins are worth for THIS drafter and THIS
  text, the ground for another table or another threshold.
The chain itself still runs all its steps: ending it early needs the loop that launches step by step (the RUN, later).

SWITCHES, all in the switch file: ``FLLIPER_FORMHP_MTP_CAP`` = at most so many drafts a round (0 = the chain's length), ``FLLIPER_FORMHP_MTP_RULE`` = the threshold of the
rule (0 = no rule: every draft up to the cap), ``FLLIPER_FORMHP_MTP_CALIB`` = 1: the table is written to the log at the end of every request (a read of the card: for
measurements).

WHAT IT COSTS AND WHO PAYS. A recorded round holds the probabilities, the rule and the counts as some sixty small kernels: 0.10 ms of a round of 7.8 ms on a 5090 (3 drafts, 65 792 ids), with one session as with
eight, whether the switches ask for anything or not. So they are recorded only where the start asks: one of the three switches is set, or ``FLLIPER_FORMHP_MTP_RULE_NODES=1`` (:func:`asked_at_the_start`). A round
of any other start is the round without the rule; the switch file cannot bring it into a recording that has no place for it, and says so (:func:`request_done`).
"""

from __future__ import annotations

import copy
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-MTP-RULE"
CAP_ENV, RULE_ENV, CALIB_ENV = "FLLIPER_FORMHP_MTP_CAP", "FLLIPER_FORMHP_MTP_RULE", "FLLIPER_FORMHP_MTP_CALIB"
NODES_ENV = "FLLIPER_FORMHP_MTP_RULE_NODES"
#: Basalt's bins of a draft's probability and the acceptance it assigns them for its MTP chain (draft_cum_acc, DraftCumTable::Mtp)
EDGES: Tuple[float, ...] = (0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.99)
ACCEPT: Tuple[float, ...] = (0.12, 0.26, 0.43, 0.51, 0.59, 0.66, 0.79, 0.96)
#: Basalt's base threshold (kDraftCumBase0)
THRESHOLD = 0.35


def _number(env: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, env).get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        try:
            return float(os.environ.get(env, "") or default)
        except ValueError:
            return float(default)


def calib_on() -> bool:
    return _number(CALIB_ENV, 0.0) > 0


def switches_ask() -> bool:
    """Does one of the three switches ask for anything now?"""
    return _number(CAP_ENV, 0.0) > 0 or _number(RULE_ENV, 0.0) > 0 or calib_on()


def asked_at_the_start() -> bool:
    """In front of the recordings: do they get the rule? ``FLLIPER_FORMHP_MTP_RULE_NODES``: ``auto`` (default) = when a switch asks for it at the start, 1 = in any case, so that the switch file can turn it on and
    off in the run (a measurement), 0 = never."""
    try:
        from flliper.srt.environ import envs

        how = str(getattr(envs, NODES_ENV).get() or "auto").strip().lower()
    except Exception:  # noqa: BLE001 -- a bare unit context
        how = os.environ.get(NODES_ENV, "auto").strip().lower() or "auto"
    if how in ("0", "off", "false", "no"):
        return False
    return how in ("1", "on", "true", "yes") or switches_ask()


class MtpRule:
    """The words of one MTP worker. ``rows`` = the largest batch, ``steps`` = drafts of the chain (the verify has steps + 1 rows a request)."""

    def __init__(self, rows: int, steps: int, device: Any, masks: Optional[Sequence[torch.Tensor]] = None):
        self.rows, self.steps, self.device = int(rows), int(steps), torch.device(device)
        kw = dict(device=self.device)
        self.keep = torch.full((self.rows,), self.steps, dtype=torch.int32, **kw)
        self.cap = torch.full((1,), self.steps, dtype=torch.int32, **kw)
        self.threshold = torch.zeros(1, dtype=torch.float32, **kw)
        self.p = torch.zeros((self.rows, self.steps), dtype=torch.float32, **kw)
        self.table = torch.zeros((self.steps * (len(EDGES) + 1), 2), dtype=torch.int64, **kw)
        self.edges = torch.tensor(EDGES, dtype=torch.float32, **kw)
        self.accept = torch.tensor(ACCEPT, dtype=torch.float32, **kw)
        self.cols = torch.arange(self.steps + 1, dtype=torch.int32, **kw)
        self.base = (torch.arange(self.steps, **kw) * (len(EDGES) + 1)).to(torch.int64)
        #: the row masks of the captured verify window (formhp_verify_rowmask); None = looked up at the first chain, i.e. while the draft graphs are captured, behind the verify's
        self.masks: Optional[List[torch.Tensor]] = None if masks is None else list(masks)
        self._cap, self._threshold = self.steps, 0.0
        #: a chain has narrowed the window's mask and no accept has given it back yet
        self.open = False

    # -- the round's start, on the host -------------------------------------------------------------------------------------------------------------------------------
    def begin(self) -> bool:
        """The switches, once a round in front of everything recorded: a changed one is written on the stream the round runs on (a fill, no copy from the host).
        -> does a round cut anything at all (else ``keep`` stands at the chain's length)."""
        cap = int(_number(CAP_ENV, 0.0))
        cap = self.steps if cap <= 0 else min(cap, self.steps)
        th = max(0.0, _number(RULE_ENV, 0.0))
        if cap != self._cap or th != self._threshold:
            logger.info("%s at most %d of %d drafts a round, %s", MARK, cap, self.steps, f"a draft stays while the chance that all up to it are accepted is >= {th:g}" if th
                        else "no rule: every draft up to that counts")
            self.cap.fill_(cap)
            self.threshold.fill_(th)
            self._cap, self._threshold = cap, th
        self.settle()
        return cap < self.steps or th > 0

    def settle(self) -> None:
        """In front of any forward that is not this round's verify: a round that died between its chain and its accept must not leave rows without experts behind."""
        if self.open:
            self.release()
            self.open = False

    # -- on the card ------------------------------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def chance(logits: torch.Tensor, pick: torch.Tensor) -> torch.Tensor:
        """The drafter's probability [bs, 1] of the token it picked (``pick`` [bs, 1], a column of ``logits``). A head that computes only its near-best rows has -inf elsewhere."""
        x = logits.float()
        return torch.exp(x.gather(-1, pick.to(torch.int64).reshape(-1, 1)) - torch.logsumexp(x, dim=-1, keepdim=True))

    def write(self, step: int, p: torch.Tensor) -> None:
        """The probability [bs, 1] of draft ``step`` (the first one comes with the round's draft input, by its request's seat)."""
        if 0 <= int(step) < self.steps:
            self.p[: p.shape[0], int(step)] = p.reshape(-1).to(torch.float32)

    def bins(self, bs: int) -> torch.Tensor:
        return torch.bucketize(self.p[:bs], self.edges, right=True)              # p < 0.30 -> 0 .. p >= 0.99 -> 7

    def decide(self, bs: int) -> None:
        """Behind the chain: ``keep`` of the round's rows, and the verify's rows behind it out of the experts. The first draft that falls under the threshold ends the chain."""
        chance = torch.cumprod(self.accept[self.bins(bs)], dim=1)
        kept = torch.cumprod((chance >= self.threshold).to(torch.int32), dim=1).sum(dim=1).to(torch.int32)
        self.keep[:bs] = torch.minimum(kept, self.cap)
        if self.masks is None:
            from flliper.srt.speculative import formhp_verify_rowmask as rowmask

            self.masks = [m for m in rowmask.window_masks() if int(m.numel()) >= self.rows * (self.steps + 1)] if rowmask.enabled() else []
        live = (self.cols[None, :] <= self.keep[:bs, None]).to(torch.int8).reshape(-1)
        for m in self.masks:
            m[: live.numel()] = live

    def release(self) -> None:
        """Behind the accept: the window's row mask is all ones again, no other forward meets a masked row."""
        for m in self.masks or ():
            m.fill_(1)

    def cut(self, retrieve_next_token: torch.Tensor) -> torch.Tensor:
        """The chain's pointers [bs, steps + 1] (node i -> i + 1, -1 = none), ending at node ``keep``: what both accepts walk along."""
        bs, w = retrieve_next_token.shape
        return torch.where(self.cols[None, :w] < self.keep[:bs, None], retrieve_next_token, torch.full_like(retrieve_next_token, -1))

    def count(self, accept_lens: torch.Tensor) -> None:
        """The accepted lengths [bs] (drafts + the bonus) of the round into the table: a draft is tested when every one before it was accepted."""
        bs = int(accept_lens.shape[0])
        right = (accept_lens.to(torch.int32) - 1)[:, None]
        cols = self.cols[None, : self.steps]
        tested = (cols <= right) & (cols < self.keep[:bs, None])
        at = (self.base[None, :] + self.bins(bs)).reshape(-1)
        self.table.index_add_(0, at, torch.stack([tested, tested & (cols < right)], dim=-1).to(torch.int64).reshape(-1, 2))

    def limited(self, verify_input: Any) -> Any:
        """``verify_input`` for the accept alone: the same tree, its chain ending where the rule ends it."""
        out = copy.copy(verify_input)
        out.retrieve_next_token = self.cut(verify_input.retrieve_next_token)
        return out

    def buffers(self) -> Dict[str, torch.Tensor]:
        """What a recorded round holds the addresses of (made once, never again)."""
        return {"keep": self.keep, "p": self.p, "table": self.table, **{f"mask{i}": m for i, m in enumerate(self.masks or ())}}

    # -- the instrument --------------------------------------------------------------------------------------------------------------------------------------------------
    def line(self, what: str = "") -> str:
        """The table so far, place by place: ``tested/accepted`` for each bin. Reads the card."""
        t = self.table.reshape(self.steps, len(EDGES) + 1, 2).tolist()
        return (f"{MARK} TABLE {what} steps={self.steps} cap={self._cap} threshold={self._threshold:g} edges={','.join(f'{e:g}' for e in EDGES)} "
                + " ".join(f"{j + 1}:{'|'.join(f'{a}/{b}' for a, b in row)}" for j, row in enumerate(t)))


_CURRENT: Dict[str, Optional[MtpRule]] = {"rule": None}
#: this start's MTP chain could have the rule and has not recorded it: "" = said nothing yet about a switch that asks for it all the same, None = there is no such chain
_UNRECORDED: Dict[str, Optional[str]] = {"said": None}


def current() -> Optional[MtpRule]:
    return _CURRENT["rule"]


def for_draft_worker(w: Any) -> Optional[MtpRule]:
    """The rule of the Form B host's MTP drafter, made before its graphs are captured; None = another drafter, a tree instead of a chain, rejection sampling (it needs the
    drafter's whole distribution), SGLang's own chain probe, a rank that drafts nothing."""
    try:
        from flliper.srt.environ import envs

        if not envs.FLLIPER_FORMHP.get() or not str(envs.FLLIPER_FORMHP_DRAFTER.get() or "").strip().lower().startswith("mtp"):
            return None
        if int(w.topk) != 1 or int(w.speculative_num_steps) < 2 or w.server_args.speculative_use_rejection_sampling or getattr(w, "survival_probe", None) is not None:
            return None
        if getattr(w, "draft_kv_only", False) or (w._spec_solo_active and not w._spec_solo_is_host):
            return None
        if not asked_at_the_start():
            _CURRENT["rule"], _UNRECORDED["said"] = None, ""
            logger.info("%s not recorded: no switch asks for it at this start, and a round pays nothing for it (%s=1 at the start: it can be turned on in the run)", MARK, NODES_ENV)
            return None
        _UNRECORDED["said"] = None
        r = _CURRENT["rule"] = MtpRule(w._max_chain_bs(), int(w.speculative_num_steps), w.device)
    except Exception as exc:  # noqa: BLE001 -- a chain without the rule is the chain as before
        logger.warning("%s OFF (%s: %s): every draft of the chain counts, as before", MARK, type(exc).__name__, exc)
        return None
    logger.info("%s ON chains of %d drafts, up to %d requests: the drafts' own probabilities and the accepted ones are counted on the card; %s (at most n drafts) and %s (threshold, "
                "Basalt's is %g) act from the switch file", MARK, r.steps, r.rows, CAP_ENV, RULE_ENV, THRESHOLD)
    return r


def request_done(rid: Any) -> Optional[str]:
    """At a request's end, for a measurement only (:func:`calib_on`): the table so far. Waits for the card once. Where the rule is not recorded and a switch asks for it now, the log says once that nothing comes of it."""
    r = _CURRENT["rule"]
    if r is None:
        if _UNRECORDED["said"] == "" and switches_ask():
            _UNRECORDED["said"] = "yes"
            logger.warning("%s the switch file asks for the rule, and this start has not recorded it: every draft counts, as before (%s=1 at the start)", MARK, NODES_ENV)
        return None
    if not calib_on():
        return None
    line = r.line(f"rid={rid}")
    logger.info("%s", line)
    return line


def expected(table: Sequence[Sequence[Sequence[int]]]) -> List[float]:
    """Acceptance by place: accepted / tested of each step over all bins (a step nobody tested: 0)."""
    out = []
    for row in table:
        n = sum(a for a, _b in row)
        out.append(sum(b for _a, b in row) / n if n else 0.0)
    return out
