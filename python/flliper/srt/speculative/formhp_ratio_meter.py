# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RATIO-METER -- nemochonk-1224: would a DRAWN draft be accepted more often than the likeliest one? An instrument for a running server, off unless it is asked for.

THE QUESTION. The MTP chain proposes the likeliest token x* of its own distribution q. A round with a temperature accepts it exactly when the target row's draw hits it (formhp_row_sampler): with
probability p(x*). A draft that is itself drawn from q and accepted with probability min(1, p(x) / q(x)), the last token behind a refusal drawn from what is left of p after q, comes through with
the sum over x of min(p(x), q(x)), and the text has the distribution p both ways (speculative sampling: Leviathan et al. 2023, Chen et al. 2023; SGLang's ``--speculative-use-rejection-sampling``;
in this tree the DFlash2 selector's accept, formhp_selector_accept). Which of the two is larger depends on how close the drafter's distribution lies to the target's: that is measured here.

WHAT IS MEASURED, draft by draft of the chain, in rounds of requests with a temperature, on the text the server writes anyway:
  q   the drafter's logits row that made the draft, its 64 likeliest tokens (formhp_mtp_draft_vocab's screen leaves as many finite ones, with a long list more). The FIRST draft's row is the draft extend's of the round before, kept here by the request's
      seat; the later ones' are written aside while the chain runs (:func:`keep_step`, two gathers and two copies a step inside the recorded chain, with a long list the choice of the 64 before them) -- only in a server that was started with
      ``FLLIPER_FORMHP_RATIO_METER_STEPS=1``; without it nothing is added to the chain and the first draft alone is measured
  p   the target row that decides on the draft, as the accept saw it: penalties, bias and grammar applied, the request's temperature, top-k, top-p, min-p (row_sampler.facts)
Draft j counts where the drafts in front of it were accepted (else its row stands behind text nobody wrote) and where it IS the likeliest token of the row that is held against it (a request that came,
went or changed its seat in between does not). The chance of draft 2 and 3 is therefore measured behind drafts that were the likeliest AND right; behind drawn ones, which come through where the text is
less certain, it is lower. So the tokens a round are computed twice: from the three chances as they are (the upper end), and as a chain in which the next draft's chance depends on how likely the TARGET
held the one in front of it (five classes, :data:`EDGES`): a drawn draft counts in the class of its own probability, and behind it stands what was measured behind drafts of that class. The same chain
over today's rule has to give the tokens a round that were written; how far it is off says how good the reckoning is. Nothing is read from the card before the last asked round.

``FLLIPER_FORMHP_RATIO_METER`` in the switch file (formhp_pf2b_switches), read once a round: ``<rounds>`` or ``<rounds>:<any name>``; every new value measures that many rounds once and writes one line
a temperature and draft and one a temperature. 0 = off, the default: one comparison of two strings a round."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-RATIO-METER"
ENV = "FLLIPER_FORMHP_RATIO_METER"
STEPS_ENV = "FLLIPER_FORMHP_RATIO_METER_STEPS"
#: on the drafter's pick (formhp_mtp_draft_vocab.DVOCAB_PICK_ATTR): (the screen's block winners, which of them were rescored) of the same rows
CANDIDATES_ATTR = "_dvocab_candidates"
#: logits of a draft row that are kept (the screen's likeliest candidates)
KEEP = 64
#: the proposal cut to its so many likeliest tokens
WIDTHS = (64, 16, 8, 4)
#: the proposal at the request's temperature times this (all KEEP tokens)
HEATS = (0.7, 1.4)
#: rounds one value of the switch may ask for
ROUNDS_MAX = 20000
#: classes of a draft by the target's probability of its token
EDGES = (0.1, 0.3, 0.6, 0.9)
#: of every request and draft: does it count, the chance as it is, the chances drawn, the target's mass on the kept tokens; and the chance drawn (all KEEP) class by class
COLUMNS = ("counts", "today", *(f"drawn{k}" for k in WIDTHS), *(f"drawn{KEEP}@{t}" for t in HEATS), "covered")
WIDE = len(COLUMNS) + len(EDGES) + 1


def parse(want: str) -> Tuple[int, str]:
    """(rounds, name) of the switch's text; anything that is no number of rounds is 0."""
    n, _sep, name = str(want or "").strip().partition(":")
    try:
        return max(0, min(ROUNDS_MAX, int(n))), name.strip()
    except ValueError:
        return 0, name.strip()


def proposal(vals: torch.Tensor, temps: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor, min_ps: torch.Tensor, width: int, heat: float = 1.0) -> torch.Tensor:
    """q [rows, width]: the drafter's distribution over its ``width`` likeliest tokens. ``vals`` [rows, KEEP] sorted down (-inf where there are fewer); the request's own filters on what is kept, so that
    no mass goes to a token the target's filters cut anyway."""
    v = vals[:, :width]
    w = torch.exp((v - vals[:, :1]) / (temps[:, None] * heat))
    w = torch.where(torch.isfinite(v), w, torch.zeros_like(w))
    at = torch.arange(v.shape[1], device=v.device)[None, :]
    k = torch.where(top_ks > 0, top_ks, torch.full_like(top_ks, 1 << 30))[:, None]
    w = torch.where(at < k, w, torch.zeros_like(w))
    w = torch.where(torch.cumsum(w, 1) - w < top_ps[:, None] * w.sum(1, keepdim=True), w, torch.zeros_like(w))
    w = torch.where(w >= min_ps[:, None], w, torch.zeros_like(w))
    return w / w.sum(1, keepdim=True)


def chain(data: torch.Tensor, drafts: int) -> Tuple[float, float]:
    """(tokens a round of today's rule, of drawing) as a chain over the classes. ``data`` [requests, drafts * WIDE], the columns of :meth:`Meter._draft`; the first draft counts in every row of it."""
    edges, n_k = torch.tensor(EDGES, dtype=torch.float64), len(EDGES) + 1
    today = drawn = None
    total = [1.0, 1.0]
    before = torch.zeros(data.shape[0], dtype=torch.int64)
    for j in range(drafts):
        c = data[:, j * WIDE: (j + 1) * WIDE].double()
        ok = c[:, 0] > 0.0
        cls = torch.bucketize(c[:, 1].contiguous(), edges)
        a = torch.zeros((n_k, n_k), dtype=torch.float64)                        # from the class of the draft in front to this one's: the chance to be accepted in it, today's rule
        b = torch.zeros((n_k, n_k), dtype=torch.float64)                        # .. and drawn
        have = torch.zeros(n_k, dtype=torch.bool)
        for k in range(n_k):
            rows = ok if j == 0 else ok & (before == k)
            if int(rows.sum()):
                have[k] = True
                a[k] = torch.zeros(n_k, dtype=torch.float64).scatter_add_(0, cls[rows], c[rows, 1]) / int(rows.sum())
                b[k] = c[rows, len(COLUMNS):].mean(0)
        if not bool(have.any()):
            break
        seen = torch.nonzero(have)[:, 0]
        for k in torch.nonzero(~have)[:, 0].tolist():                           # a class nothing was seen behind: the nearest one's
            near = int(seen[int(torch.argmin((seen - k).abs()))])
            a[k], b[k] = a[near], b[near]
        today = a[0] if today is None else today @ a
        drawn = b[0] if drawn is None else drawn @ b
        total[0] += float(today.sum())
        total[1] += float(drawn.sum())
        before = cls
    return total[0], total[1]


def steps_on() -> bool:
    """Was this server started to write the later drafts' rows aside? Read when the drafter's graphs are recorded."""
    return str(os.environ.get(STEPS_ENV, "0") or "0").strip() not in ("0", "", "off", "false", "no")


def prepare(draft_worker: Any) -> None:
    """In front of the recording of the drafter's chain: the places its rows are written to, [drafts, requests, KEEP] tokens and logits. Without the switch there are none and :func:`keep_step` returns at once."""
    if not steps_on():
        return
    draft_worker._ratio_rows = None
    steps, rows = int(getattr(draft_worker, "speculative_num_steps", 0) or 0), int(getattr(getattr(draft_worker, "server_args", None), "max_running_requests", 0) or 64)
    if steps > 1:
        shape, device = (steps, rows, KEEP), getattr(draft_worker, "device", "cuda")
        draft_worker._ratio_rows = (torch.zeros(shape, dtype=torch.int64, device=device), torch.full(shape, float("nan"), dtype=torch.float32, device=device))
        logger.info("%s the chain's rows are written aside: %d drafts, %d requests, %d tokens each (%s=1)", MARK, *shape, STEPS_ENV)


def keep_step(draft_worker: Any, step: int, logits: torch.Tensor) -> None:
    """The row behind draft ``step`` (0 = the first; the chain makes 1 and up) of every request, written aside. Runs inside the recording: launches only."""
    held = getattr(draft_worker, "_ratio_rows", None)
    if held is None or not 0 < step < int(held[0].shape[0]) or int(logits.shape[0]) > int(held[0].shape[1]):
        return
    cand = getattr(getattr(logits, "_dvocab_pick", None), CANDIDATES_ATTR, None)
    if cand is None:
        at = torch.topk(logits.float(), min(KEEP, int(logits.shape[1])), dim=-1).indices
    else:
        at = cand[0].gather(1, cand[1])
        if int(at.shape[1]) > KEEP:                     # a long list keeps more candidates than are written aside here, and in no order: the likeliest of them
            at = at.gather(1, torch.topk(logits.gather(1, at).float(), KEEP, dim=-1).indices)
    n, k = int(at.shape[0]), min(KEEP, int(at.shape[1]))
    held[0][step, :n, :k].copy_(at[:, :k])
    held[1][step, :n, :k].copy_(logits.gather(1, at[:, :k]))


class Meter:
    """The rounds one value of the switch asked for, on one worker."""

    def __init__(self, want: str):
        self.want = want
        self.left, self.name = parse(want)
        self.rows, self.asked = 0, self.left
        self.ids: Optional[torch.Tensor] = None         # [seats, KEEP] the drafter's kept tokens, as ids of the target's vocabulary
        self.vals: Optional[torch.Tensor] = None        # their logits, sorted down; NaN = nothing kept for this seat
        self.rec: Optional[torch.Tensor] = None

    def _tables(self, seats: int, rows: int, drafts: int, dev: torch.device) -> None:
        if self.ids is None:
            self.ids = torch.zeros((seats, KEEP), dtype=torch.int64, device=dev)
            self.vals = torch.full((seats, KEEP), float("nan"), dtype=torch.float32, device=dev)
            self.rec = torch.zeros((rows, 2 + drafts * WIDE), dtype=torch.float32, device=dev)

    @staticmethod
    def _draft(row: torch.Tensor, draft: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, right: Optional[torch.Tensor], si: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """(temperatures, :data:`COLUMNS` and the classes [bs, WIDE]) of one draft of every request: ``row`` [bs, V] the target rows that decide on it, ``ids`` / ``vals`` [bs, KEEP] the drafter's row, sorted down."""
        from flliper.kernels.ops.sampling import row_sampler as K

        top, cut, mass, temps, top_ks = K.facts(row, si.temperatures, si.top_ks, si.top_ps, si.min_ps, 1)
        x = (top[:, None] - row.gather(1, ids).float()) / temps[:, None]
        p = torch.where(x <= cut[:, None], torch.exp(-x), torch.zeros_like(x)) / mass.sum(1, keepdim=True)
        p = torch.where(torch.isfinite(vals), p, torch.zeros_like(p))           # (a place without a token holds token 0)
        topp, minp = si.top_ps.reshape(-1).float(), si.min_ps.reshape(-1).float()
        counts = torch.isfinite(vals[:, 0]) & (draft.to(torch.int64) == ids[:, 0]) & (top_ks != 1)
        if right is not None:
            counts = counts & right
        drawn = [torch.minimum(p[:, :k], proposal(vals, temps, top_ks, topp, minp, k)).sum(1) for k in WIDTHS]
        drawn += [torch.minimum(p, proposal(vals, temps, top_ks, topp, minp, KEEP, t)).sum(1) for t in HEATS]
        through = torch.minimum(p, proposal(vals, temps, top_ks, topp, minp, KEEP))
        classes = torch.zeros((p.shape[0], len(EDGES) + 1), dtype=torch.float32, device=p.device)
        classes.scatter_add_(1, sum((p > e).to(torch.int64) for e in EDGES), torch.nan_to_num(through, nan=0.0))
        return temps, torch.nan_to_num(torch.cat([torch.stack([counts.float(), p[:, 0], *drawn, p.sum(1)], 1), classes], 1), nan=0.0)

    def compare(self, logits: torch.Tensor, width: int, drafts: torch.Tensor, seats: torch.Tensor, si: Any, accepted: torch.Tensor, chain: Optional[Tuple[torch.Tensor, torch.Tensor]],
                id_map: Optional[torch.Tensor]) -> None:
        """This round's target rows against the rows of its drafts. ``logits`` [bs * width, V], ``drafts`` [bs, width] the anchor and the drafts, ``chain`` the rows the chain wrote aside."""
        bs = int(seats.shape[0])
        if self.rows + bs > int(self.rec.shape[0]):
            return
        parts = []
        temps = None
        for j in range(1, 1 + (int(self.rec.shape[1]) - 2) // WIDE):
            if j == 1:
                ids, vals, right = self.ids[seats], self.vals[seats], None
            else:
                vals, order = torch.sort(torch.nan_to_num(chain[1][j - 1, :bs], nan=float("-inf")), dim=1, descending=True)
                ids, right = chain[0][j - 1, :bs].gather(1, order), accepted.reshape(-1)[:bs] >= j
                ids = id_map[ids] if id_map is not None else ids
            temps, part = self._draft(logits[j - 1:: width], drafts[:, j], ids, vals, right, si)
            parts.append(part)
        self.rec[self.rows: self.rows + bs].copy_(torch.cat([temps[:, None], accepted.reshape(-1)[:bs, None].float(), *parts], 1))
        self.rows += bs

    def keep(self, draft_logits: torch.Tensor, at: torch.Tensor, seats: torch.Tensor, id_map: Optional[torch.Tensor]) -> None:
        """The rows ``at`` of the draft extend's logits made the next round's first drafts: their largest values and tokens, by the request's seat."""
        lg = draft_logits[at].float()
        k = min(KEEP, int(lg.shape[1]))
        v, i = torch.topk(lg, k, dim=-1)
        self.vals.index_fill_(0, seats, float("-inf"))
        self.vals[seats, :k] = v
        self.ids[seats, :k] = id_map[i] if id_map is not None else i

    def close(self) -> List[str]:
        """Read what was measured (this waits for the card, once) and say it."""
        out: List[str] = []
        n_c = len(COLUMNS)
        data = self.rec[: self.rows].cpu() if self.rec is not None else torch.zeros((0, 2 + WIDE))
        self.ids = self.vals = self.rec = None
        head = f"{MARK} name={self.name or '-'} rounds={self.asked}"
        drafts = (int(data.shape[1]) - 2) // WIDE
        used = data[data[:, 2] > 0.0]                                           # requests whose first draft counts: the later ones stand behind it
        for t in sorted(set(round(float(v), 4) for v in used[:, 0])):
            d = used[(used[:, 0] - t).abs() < 1e-3]
            means = []
            for j in range(drafts):
                c = d[:, 2 + j * WIDE: 2 + j * WIDE + n_c]
                c = c[c[:, 0] > 0.0]
                n = int(c.shape[0])
                if not n:
                    break
                m = c.mean(0)
                err = float((c[:, 2] - c[:, 1]).std()) / n ** 0.5 if n > 1 else 0.0
                means.append((float(m[1]), float(m[2])))
                out.append(f"{head} temperature={t:g} draft={j + 1} n={n} accepted_today={float(m[1]):.4f} " + " ".join(f"{COLUMNS[i]}={float(m[i]):.4f}" for i in range(2, n_c - 1))
                           + f" gain{WIDTHS[0]}={float(m[2] - m[1]):+.4f}+-{err:.4f} target_mass_on_the_candidates={float(m[n_c - 1]):.4f} (chance that this draft is accepted where those in front of it were: "
                             "today = the likeliest token against the target's draw; drawnK = a draft drawn from the drafter's K likeliest and accepted by the ratio of the probabilities; @t = at t times "
                             "the request's temperature)")
            today, drawn, a, b = 1.0, 1.0, 1.0, 1.0
            for x, y in means:
                a, b = a * x, b * y
                today, drawn = today + a, drawn + b
            c_today, c_drawn = chain(d[:, 2:], drafts)
            out.append(f"{head} temperature={t:g} TOKENS A ROUND over {len(means)} of {drafts} measured draft(s): written={float(d[:, 1].mean()):.3f} from_the_chances_today={today:.3f} "
                       f"from_the_chances_drawn={drawn:.3f} as_a_chain_today={c_today:.3f} as_a_chain_drawn={c_drawn:.3f} (from the chances: the upper end; as a chain: the next draft's chance by how "
                       "likely the target held the one in front of it)")
        if not out:
            out.append(f"{head}: no draft of a request with a temperature was seen together with the row that made it")
        for z in out:
            logger.info("%s", z)
        return out


_METERS: Dict[int, Meter] = {}


def _of(worker: Any) -> Optional[Meter]:
    want = str(os.environ.get(ENV, "") or "").strip()
    m = _METERS.get(id(worker))
    if m is None or m.want != want:
        if m is None and parse(want)[0] == 0:
            return None
        if m is not None and m.left > 0 and m.rows > 0:
            m.close()                                   # asked for something else before it was through: what there is
        m = _METERS[id(worker)] = Meter(want)
        if m.left:
            logger.info("%s ON name=%s rounds=%d (%s)", MARK, m.name or "-", m.left, ENV)
    return m if m.left > 0 else None


def after_round(worker: Any, batch: Any, fwd: Any, out: Any) -> None:
    """Behind a decode round's end (accept, publish, draft extend) on the round's own stream, engine or Python. Never raises: an instrument."""
    try:
        m = _of(worker)
        if m is None:
            return
        _measure(m, worker, batch, fwd, out)
    except Exception as exc:  # noqa: BLE001
        old = _METERS.get(id(worker))
        if old is not None:
            old.left = 0
            old.ids = old.vals = old.rec = None
        logger.warning("%s stopped: %s: %s", MARK, type(exc).__name__, str(exc)[:300])


def _measure(m: Meter, worker: Any, batch: Any, fwd: Any, out: Any) -> None:
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    from flliper.kernels.ops.sampling import row_sampler as K

    vi, si, logits = fwd.verify_input, batch.sampling_info, fwd.logits_output.next_token_logits
    width, bs = int(getattr(vi, "draft_token_num", 0) or 0), int(fwd.bs)
    dw = worker.draft_worker
    buf = getattr(getattr(getattr(dw, "cuda_graph_runner_for_draft_extend", None), "buffers", None), "next_token_logits_buffer", None)
    if width < 2 or int(getattr(vi, "topk", 1) or 1) != 1 or buf is None or bs < 1 or int(logits.shape[0]) != bs * width or bs * width > int(buf.shape[0]):
        return                                          # not a chain's round of the recorded widths: nothing is kept from it, nothing counts
    seats = batch.req_pool_indices.reshape(-1)[:bs].to(torch.int64)
    chain, id_map = getattr(dw, "_ratio_rows", None), getattr(dw, "hot_token_id", None)
    drafts = 1 if chain is None or bs > int(chain[0].shape[1]) else min(width - 1, int(chain[0].shape[0]))
    m._tables(int(worker.target_worker.model_runner.req_to_token_pool.req_to_token.shape[0]), m.asked * max(1, int(buf.shape[0]) // width), drafts, logits.device)
    accepted = out.accept_lens.reshape(-1)[:bs]
    if not bool(getattr(si, "is_all_greedy", False)) and K.fits(logits) is None:
        m.compare(logits[: bs * width], width, vi.draft_token.reshape(-1)[: bs * width].view(bs, width), seats, si, accepted, chain, id_map)
        m.left -= 1
    m.keep(buf, torch.arange(0, bs * width, width, device=logits.device) + accepted.to(torch.int64) - 1, seats, id_map)
    if m.left == 0:
        m.close()


def reset_for_tests() -> None:
    _METERS.clear()
