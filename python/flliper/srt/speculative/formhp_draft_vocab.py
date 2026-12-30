# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DRAFT-VOCAB (v100-1224): the DFlash draft looks for its candidates among the tokens our texts are made of, not in the target's whole head -- unless an answer is written in others.

WHY. The draft has no head of its own: it multiplies its rows with the target's, 248,320 x 2,560 BF16, 1.27 GB a round. 0.75 to 0.80 ms at any number of sessions, of a draft of 1.87 (one session) and a round
of 14.55 (FORMHP-DRAFTCLOCK). That is the memory's bandwidth: only fewer rows are faster, and the weights stay the target's BF16.

WHICH ROWS. The list that ships with the tree for the model's tokenizer (``draft_vocab/``, formhp_mtp_draft_vocab_build: counted from public texts; the json beside it says from which). A token outside it is
never PROPOSED; the target still verifies with its whole head, so an answer stays what it was and a miss ends that round's run of accepted tokens. What that costs: with p correct tokens in a row a share m
of missing ones takes about 2.5 m of the accepted length (4.4 a round here), so 1 % missing would eat the whole gain. Counted before this was built: Basalt's own list for this model misses 27 % of a German
story the model wrote and 4 % of our code (two thirds of it are Chinese, Cyrillic, Arabic ..); ours 0.00 and 0.02 %.

WHO WRITES IN OTHER TOKENS gets the whole head: of the last WINDOW accepted tokens (before the first one: of the prompt's last) MANY or more were outside -> this session's rows are multiplied with every row
of the head, until none of the last WINDOW was. The kernel (jit_kernel/bf16_rows_picked) reads a byte a row on the card, so the same recorded round does both: no second recording, no memory but the order of
the rows (1 MiB, booked: ``BOOK_MIB``) and the bytes. The host counts where it takes over a round's tokens (:meth:`DraftVocab.note`).

THE BOOT DECIDES (:func:`arm`, before the draft is recorded): the kernel against today's product, columns and candidates, with and without rows that ask for the whole head; then today's way and the built
shapes behind a hold on the card's clock (formhp_card_timer) for every number of rows a round can have. A number of rows without a faster shape keeps today's way. A failure keeps it for all, with an ERROR
line. ``FLLIPER_FORMHP_DRAFT_VOCAB``: 1 = as said | 0 = the whole head. In the switch file 0 / 1 turns a server that armed it: 0 = every row asks for the whole head from the next round on.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.jit_kernel import bf16_rows_picked as K

logger = logging.getLogger(__name__)

MARK = "FORMHP-DRAFT-VOCAB"
ENV = "FLLIPER_FORMHP_DRAFT_VOCAB"
ENV_FILE = "FLLIPER_FORMHP_DRAFT_VOCAB_FILE"
WINDOW, MANY = 64, 3
#: the request's own counts: (its last WINDOW tokens' misses as bits, the newest lowest; tokens; misses; rounds with the whole head)
REQ_ATTR = "_draft_vocab"
_BITS = (1 << WINDOW) - 1
#: what the memory plan books on the 5090 (formhp_plan.draft_vocab_mib): the order of the head's rows (0.95 MiB) and the sessions' bytes, in the allocator's smallest piece
BOOK_MIB = 2
#: |difference| of two right products to the largest value of the row: both are fp32 sums in another order, rounded to BF16 once (half a step each)
TOL = 2.0 ** -6


class Found(NamedTuple):
    """One number of draft rows: the microseconds of product and top-k, today's way and every right shape; ``whole_us``: the best shape's when every row asks for the whole head."""
    rows: int
    today_us: Optional[float]
    us: Dict[K.Config, Optional[float]]
    whole_us: Optional[float] = None

    @property
    def best(self) -> Optional[K.Config]:
        there = {c: v for c, v in self.us.items() if v is not None and self.today_us is not None and v < self.today_us}
        return min(there, key=there.get) if there else None                                         # (a way without a time wins nothing and loses nothing: today's stays)


class Unfit(ValueError):
    """The model or the card is not one this can serve: nothing is broken."""


#: the armed one of this process (the solo host's draft), None = the whole head
ACTIVE: Optional["DraftVocab"] = None


def way() -> str:
    try:
        from flliper.srt.environ import envs

        v = str(envs.FLLIPER_FORMHP_DRAFT_VOCAB.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(ENV, "1")
    return "1" if v.strip().lower() in ("1", "on", "true", "yes", "auto") else "0"


def booking_mib() -> int:
    """For the memory plan, before anything is made: 0 = the switch is off."""
    return 0 if way() == "0" else BOOK_MIB


def _topk(y: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    from flliper.srt.models.dflash import _radix_topk

    return _radix_topk(y, k)


class DraftVocab:
    """The list on the card and the sessions that ask for more."""

    def __init__(self, ids: np.ndarray, weight: torch.Tensor, num_org: int, max_rows: int, rows_a_session: int, name: str = ""):
        self.weight, self.n, self.gamma, self.name = weight, int(num_org), int(rows_a_session), name
        listed = np.unique(np.asarray(ids, dtype=np.int64))
        if not listed.size or listed.size % K.TILE or self.n % K.TILE or int(listed[0]) < 0 or int(listed[-1]) >= self.n:
            raise ValueError(f"{listed.size} ids [{listed[:1]} .. {listed[-1:]}] for a head of {self.n} rows (both in multiples of {K.TILE})")
        self.inside = np.zeros(self.n, dtype=bool)
        self.inside[listed] = True
        self.listed = int(listed.size)
        self.order = torch.from_numpy(np.concatenate((listed, np.flatnonzero(~self.inside))).astype(np.int32)).to(weight.device)
        self.whole = torch.zeros(max(int(max_rows), 1), dtype=torch.uint8, device=weight.device)
        self.found: Dict[int, Found] = {}
        self.said: List[bool] = [False] * (self.whole.numel() // self.gamma)                       # what the card's bytes say, a session each
        self.want: List[bool] = list(self.said)
        self.all_whole = False
        self.unraced: set = set()

    # -- the draft ------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def logits(self, x: torch.Tensor, cfg: K.Config, whole: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[rows, all]: column i belongs to the token ``order[i]``; -inf where nobody asked."""
        return K.mm(x, self.weight, self.order, self.whole if whole is None else whole, self.listed, cfg)

    def ids(self, at: torch.Tensor) -> torch.Tensor:
        """The tokens of columns of :meth:`logits`."""
        return self.order[at.reshape(-1).long()].view(at.shape)

    def serve(self, hidden: torch.Tensor) -> Optional[torch.Tensor]:
        """:meth:`logits` of the draft's rows by the shape the boot chose, or None: today's way takes the call."""
        rows = int(hidden.shape[0])
        f = self.found.get(rows)
        if f is None:
            if rows not in self.unraced:
                self.unraced.add(rows)
                logger.warning("%s %d rows: no shape was timed for them at the boot (it takes %d at most) -> the whole head", MARK, rows, K.ROWS_MAX)
            return None
        cfg = f.best
        if cfg is None:
            return None
        x = hidden.to(torch.bfloat16)
        x = x if x.is_contiguous() else x.contiguous()
        return self.logits(x, cfg) if K.fits(x, self.weight[: self.n], self.order, self.listed) else None

    # -- who asks for more --------------------------------------------------------------------------------------------------------------------------------------------------------
    def _begin(self, req: Any) -> List[int]:
        """Before a request's first answer token its prompt speaks for it."""
        bits, prompt = 0, getattr(req, "origin_input_ids", None)
        for t in prompt[-WINDOW:] if prompt is not None else ():                                    # (cut first: a prompt may have a million tokens)
            bits = bits << 1 | (not (0 <= int(t) < self.n and self.inside[int(t)]))
        got = [bits, 0, 0, 0, 0]                                                                    # (the last: 1 = it has the whole head now)
        setattr(req, REQ_ATTR, got)
        return got

    def note(self, i: int, req: Any, tokens: Sequence[int]) -> None:
        """Session ``i`` of the running batch took over ``tokens`` from a round."""
        s = getattr(req, REQ_ATTR, None) or self._begin(req)
        bits = s[0]
        for t in tokens:
            miss = not (0 <= int(t) < self.n and self.inside[int(t)])
            bits = (bits << 1 | miss) & _BITS
            s[2] += miss
        s[0] = bits
        s[1] += len(tokens)
        s[4] = 1 if bits.bit_count() >= MANY or (s[4] and bits) else 0
        s[3] += s[4]
        if i < len(self.want):
            self.want[i] = bool(s[4])

    def settle(self, sessions: int) -> bool:
        """Behind the last :meth:`note` of a round: the card's bytes follow, where they have to. True = they were written."""
        n = min(int(sessions), len(self.want))
        off = way() == "0"
        now = [off or self.want[i] for i in range(n)] + [off] * (len(self.want) - n)
        if now == self.said:
            return False
        if off != self.all_whole:
            self.all_whole = off
            logger.info("%s from the next round on %s", MARK, "every session gets the whole head (the switch file)" if off else "the list again")
        rows = np.repeat(np.asarray(now, dtype=np.uint8), self.gamma)
        self.whole[: rows.size].copy_(torch.from_numpy(rows), non_blocking=True)
        self.said = now
        return True

    def line(self, req: Any) -> Optional[str]:
        """What a finished answer was made of."""
        s = getattr(req, REQ_ATTR, None)
        if not s or not s[1]:
            return None
        return (f"{MARK} rid={getattr(req, 'rid', '?')} tokens={s[1]} outside={s[2]} ({100.0 * s[2] / s[1]:.2f} %) whole_head_rounds={s[3]} of {getattr(req, 'spec_verify_ct', '?')} "
                f"(outside = accepted tokens the list of {self.listed} does not hold; from {MANY} of the last {WINDOW} on a session's draft reads the whole head)")


def note_round(reqs: Sequence[Any], tokens: Sequence[Sequence[int]]) -> None:
    """The result processor's call, once a consumed round. Never raises."""
    global ACTIVE
    dv = ACTIVE
    if dv is None:
        return
    try:
        for i, (req, got) in enumerate(zip(reqs, tokens)):
            if got and not getattr(req, "is_retracted", False):
                dv.note(i, req, got)
        dv.settle(len(reqs))
    except Exception as exc:  # noqa: BLE001 -- a count never ends a round: the card goes on with the bytes it has
        ACTIVE = None
        logger.error("%s the count of tokens outside the list stopped (%s: %s): no session changes its head any more", MARK, type(exc).__name__, exc)


def log_finished(req: Any) -> None:
    dv = ACTIVE
    line = dv.line(req) if dv is not None else None
    if line:
        logger.info("%s", line)


# ------------------------------------------------------------------------------------------------------------------------------------------- the boot's decision
def _rows(dv: DraftVocab, m: int, seed: int) -> torch.Tensor:
    """Draft rows that never were: half near a row of the head (a sure next token), half at random, of the size the head's own rows have."""
    dev = dv.weight.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    size = float(dv.weight[:64].float().pow(2).mean().sqrt()) or 1.0
    x = torch.randn((m, int(dv.weight.shape[1])), generator=g).to(dev) * size
    near = dv.weight[torch.randint(0, dv.n, (m,), generator=g).to(dev)].float()
    return torch.where((torch.arange(m, device=dev) % 2 == 0)[:, None], near + 0.3 * x, x).to(torch.bfloat16)


def _differs(dv: DraftVocab, y: torch.Tensor, ref: torch.Tensor, whole: torch.Tensor, k: int) -> Optional[str]:
    """What is wrong with the picked product ``y`` against today's ``ref`` [rows, vocabulary], or None. Eight rows at a time: the check may hold little beside the products."""
    vals, at = _topk(y, k)
    ids = dv.ids(at).long()
    for a in range(0, int(y.shape[0]), 8):
        want = ref[a: a + 8].index_select(1, dv.order.long()).float()
        size = want.abs().amax(dim=1, keepdim=True)                                               # of each row: a sure row's values are fifty times an unsure one's
        want[:, dv.listed:].masked_fill_((whole[a: a + 8][: want.shape[0]] == 0)[:, None], float("-inf"))
        got = y[a: a + 8].float()
        none = torch.isinf(want)
        if not torch.equal(torch.isinf(got), none):
            return "a column is computed that nobody asked for, or one is missing"
        off = float((torch.where(none, 0.0, got - want).abs() / size).max())
        if not off <= TOL:
            return f"off by {off:.3g} of the row's largest value"
        # both orders of near-equal candidates are right: the k best VALUES must be the reference's, and every id must carry the value it stands for
        v = vals[a: a + 8].float()
        best, stands = torch.topk(want, k, dim=-1).values, torch.gather(ref[a: a + 8], 1, ids[a: a + 8]).float()
        if not (float(((v - best).abs() / size).max()) <= TOL and float(((stands - v).abs() / size).max()) <= TOL):
            return "other candidates"
    return None


def check(dv: DraftVocab, today: Any, k: int, rows: Sequence[int], wrong: Optional[Dict[K.Config, str]] = None) -> Tuple[bool, str]:
    """Every shape a race may choose against today's product (``today(x)`` -> [rows, vocabulary]): the list's columns, nothing behind them, the whole head for the rows that ask, and the candidates. A shape
    that is off goes into ``wrong`` and never serves; False = none is right."""
    wrong = {} if wrong is None else wrong
    seen: set = set()
    for m in rows:
        x = _rows(dv, m, m)
        ref = today(x)
        nobody = torch.zeros_like(dv.whole)
        some, all_ = nobody.clone(), torch.ones_like(nobody)
        some[: m: 3] = 1
        for cfg in K.candidates(m, int(x.shape[1])):
            seen.add(cfg)
            for whole in (nobody, some, all_):
                why = None if cfg in wrong else _differs(dv, dv.logits(x, cfg, whole), ref, whole, k)
                if why:
                    wrong[cfg] = f"{m} rows: {why}"
    good = [c for c in seen if c not in wrong]
    said = f"{len(good)} shapes at {len(rows)} numbers of rows: the list's columns, the whole head where a row asks, the candidates"
    return bool(good), said + (f"; not right and out: {wrong}" if wrong else "")


def race(dv: DraftVocab, today: Any, k: int, rows: int, wrong: Dict[K.Config, str], card: Any = None) -> Found:
    """Today's way and the right shapes for so many rows, product and top-k, behind a hold on the card's clock."""
    from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us

    card = TorchCard(dv.weight.device) if card is None else card
    x = _rows(dv, rows, 7)

    def picked(cfg: K.Config, whole: torch.Tensor) -> None:
        dv.ids(_topk(dv.logits(x, cfg, whole), k)[1])

    nobody = torch.zeros_like(dv.whole)
    got = Found(rows, launch_us(lambda: _topk(today(x), k), card, reps=9, warmup=2),
                {c: launch_us(lambda c=c: picked(c, nobody), card, reps=9, warmup=2) for c in K.candidates(rows, int(x.shape[1])) if c not in wrong})
    if got.best is None:
        return got
    return got._replace(whole_us=launch_us(lambda: picked(got.best, torch.ones_like(nobody)), card, reps=9, warmup=2))


def ids_for(vocab: int, model_dir: str) -> Tuple[np.ndarray, str]:
    """The operator's list (``FLLIPER_FORMHP_DRAFT_VOCAB_FILE``) or the one that ships for the model's tokenizer. Raises by name."""
    from flliper.srt.speculative import formhp_mtp_draft_vocab as M

    named = str(os.environ.get(ENV_FILE, "") or "").strip()
    path, facts = (named, {}) if named else M.shipped_for(vocab, model_dir)
    ids = M.load_ids(path, vocab, verify=not named, sha256=None if named else facts.get("list_sha256"))
    return ids, f"{os.path.basename(path)}: {ids.size} of {vocab} tokens" + (f", {100 * (1 - float(facts['coverage_held_out'])):.3f} % of held-out text outside" if "coverage_held_out" in facts else "")


def arm(draft_model: Any, lm_head: Any, *, sessions: Sequence[int], block_size: int, model_dir: str) -> Optional[DraftVocab]:
    """Before the draft is recorded: ``draft_model.draft_vocab``, or None = today's way. Never raises."""
    global ACTIVE
    ACTIVE = None
    draft_model.draft_vocab = None
    if way() == "0":
        logger.info("%s OFF: %s=0 -> the draft reads the target's whole head", MARK, ENV)
        return None
    try:
        weight, n = getattr(lm_head, "weight", None), int(getattr(lm_head, "org_vocab_size", 0) or 0)
        if weight is None or weight.dtype != torch.bfloat16 or weight.dim() != 2 or int(weight.shape[0]) < n or not n:
            raise Unfit(f"no BF16 head [vocabulary, hidden] on this rank ({None if weight is None else (tuple(weight.shape), str(weight.dtype))}, {n} tokens)")
        why = K.unfit_device(weight.device)
        if why is not None:
            raise Unfit(why)
        gamma, k = int(block_size) - 1, int(draft_model.candidate_selector.top_k)
        rows = sorted({int(s) * gamma for s in sessions if int(s) * gamma <= K.ROWS_MAX})
        ids, name = ids_for(n, model_dir)
        dv = DraftVocab(ids, weight.data, n, max(max(int(s) for s in sessions) * gamma, K.ROWS_MAX), gamma, name)
        today = lambda x: torch.matmul(x, weight.data[:n].T)  # noqa: E731
        wrong: Dict[K.Config, str] = {}
        from flliper.srt.utils.jit_cold_build import cold_build_window

        with cold_build_window(f"{MARK} kernel"):                                                  # a first build takes a minute: the peers' deadlines know it
            K._jit_module()
        with torch.no_grad():
            ok, said = check(dv, today, k, rows, wrong)
            if not ok:
                raise ValueError(f"self-test FAILED: {said}")
            for m in rows:
                dv.found[m] = race(dv, today, k, m, wrong)
        took = [f for f in dv.found.values() if f.best is not None]
        f = lambda v: "?" if v is None else f"{v:.0f}"  # noqa: E731
        times = "; ".join(f"{r.rows} rows {f(r.today_us)} -> " + (f"{f(r.us[r.best])} {r.best}, every row asking {f(r.whole_us)}" if r.best else f"no gain ({', '.join(f(v) for v in r.us.values())})") for r in dv.found.values())
        if not took:
            raise Unfit(f"no gain at any number of rows: {times}")
        logger.info("%s ON, self-test PASSED (%s): %s; us of product and top-k, the whole head -> the list: %s; a session with %d or more of its last %d tokens outside reads the whole head (%s=0 = always)", MARK,
                    said, name, times, MANY, WINDOW, ENV)
        draft_model.draft_vocab = ACTIVE = dv
        return dv
    except (FileNotFoundError, Unfit) as exc:
        logger.warning("%s OFF: %s -> the target's whole head", MARK, exc)
    except Exception as exc:  # noqa: BLE001 -- the whole head is always right
        logger.error("%s OFF (%s: %s) -> the target's whole head", MARK, type(exc).__name__, exc)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                                                              # the check's products go back before the draft is recorded
    return None
