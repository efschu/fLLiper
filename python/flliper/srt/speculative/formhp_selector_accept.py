# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SELECTOR-ACCEPT -- qwen-uebertrag-1223 (q8): a DFlash2 round of requests with a temperature and a top-k accepts on the few tokens that can come out.

On the 95B's token selection (nemochonk-1223, speculative/formhp_row_sampler: 1.10 -> 0.60 ms a round): it belongs to the Qwen too. The Qwen's rounds are another case:
its drafts carry their own probabilities (the selector's q over 16 candidates), the accept is ``u * q(x) < p(x)`` with a draw from max(p - q, 0) behind a refusal, so drawing one token a row first
would accept less. What is the same is the waste: the filtered distribution of every row as [rows, 248320] float32, q as a second matrix of that size, both read twice from end to end by one
thread block a request. With a top-k in force (the model's own default: top_k 20, top_p 0.95) a row has 20 tokens. kernels/ops/sampling/selector_accept does it on those.

Same distribution as before (formhp_sampler_parity's rule, the q guard's rule for invalid proposals), other tokens for the same random numbers: the last draw walks the kept tokens from the
likeliest down, not by their ids.

WHO TAKES IT: every sampled round of the selector whose batch has a top-k of at most 64 in every request. The others keep the kernels before (no top-k in a request: a row may keep thousands).
``FLLIPER_FORMHP_SELECTOR_ACCEPT`` = 1 (default) | 0. Decided once a process at the first eager round, before a graph records one, by a self-test at the serving vocabulary against a float64
reference on the host; a failure turns it off, says so, and the kernels before serve."""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

TAG = "FORMHP-SELECTOR-ACCEPT"
ENV = "FLLIPER_FORMHP_SELECTOR_ACCEPT"
#: a decision this close to its border (relative) may fall on either side: float32 against the float64 reference
CLOSE = 3e-5

_lock = threading.Lock()
_decided: Dict[Tuple[str, int], bool] = {}


def switch_on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def reset_for_tests() -> None:
    _decided.clear()


def _joint(need_m: bool) -> bool:
    """The filters' order of this batch (formhp_sampler_parity.filter_mode): top-p on the whole vocabulary's mass, or on what the top-k left."""
    from flliper.srt.speculative import formhp_sampler_parity as _sp

    return bool(_sp.switch_on()) and _sp.filter_mode(need_m) == _sp.MODE_JOINT


def _top(draft_input: Any) -> Optional[int]:
    v = getattr(draft_input, "max_top_k", None)
    return None if v is None else int(v)


def takes(logits: torch.Tensor, candidate_ids: torch.Tensor, q_rows: torch.Tensor, sampling_info: Any, draft_input: Any) -> bool:
    """Does this round accept here? Host values only: the same answer for every round of one recorded variant."""
    from flliper.kernels.ops.sampling import selector_accept as K

    if not switch_on() or not bool(getattr(sampling_info, "need_top_k_sampling", False)):
        return False
    if K.fits(logits, candidate_ids, q_rows, _top(draft_input)) is not None:
        return False
    return _decided.get((logits.device.type, int(logits.shape[-1]))) is True


def _largest(logits: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The rows' k largest logits and their ids, sorted down: the drafter's own radix top-k on a card, torch's elsewhere."""
    lg = logits if logits.dtype == torch.float32 else logits.float()
    if not lg.is_cuda:
        return torch.topk(lg, int(k), dim=-1)
    from flliper.srt.models.dflash import _radix_topk

    return _radix_topk(lg, int(k))


def run(*, candidates: torch.Tensor, logits: torch.Tensor, candidate_ids: torch.Tensor, q_rows: torch.Tensor, sampling_info: Any, draft_input: Any, verify_lens: Optional[torch.Tensor],
        stats: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """(accepted drafts int32 [bs], the token behind them int64 [bs]) -- what the accept over the dense matrices returned."""
    from flliper.kernels.ops.sampling import selector_accept as K
    from flliper.srt.speculative import formhp_round_rng as _rrng

    bs, gamma, dev = int(candidates.shape[0]), int(candidates.shape[1]) - 1, logits.device
    rng = _rrng.for_device(dev)
    if rng is not None:
        coins, last = _rrng.split_accept_final(rng, bs, gamma)
    else:
        coins, last = torch.rand((bs, gamma), dtype=torch.float32, device=dev), torch.rand((bs,), dtype=torch.float32, device=dev)
    need_p, need_m = bool(getattr(sampling_info, "need_top_p_sampling", False)), bool(getattr(sampling_info, "need_min_p_sampling", False))
    vals, ids = _largest(logits, _top(draft_input))
    return K.accept(logits=logits, vals=vals, ids=ids, candidates=candidates, candidate_ids=candidate_ids, q_rows=q_rows, temperatures=sampling_info.temperatures, top_ks=sampling_info.top_ks,
                    top_ps=getattr(sampling_info, "top_ps", None) if need_p else None, min_ps=getattr(sampling_info, "min_ps", None) if need_m else None, need_p=need_p, need_m=need_m,
                    joint=_joint(need_m), coins=coins, coins_last=last, verify_lens=verify_lens, stats=stats)


# ------------------------------------------------------------------------------------------------------------------------------------------------------ the rule, on the host
def kept(row: torch.Tensor, temp: float, top_k: int, top_p: float, min_p: float, joint: bool) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """(ids, p in float64) of one row's kept tokens from the likeliest down, and how far its cut lies from the next border (relative to the mass the cut looks at)."""
    l = row.double().cpu()
    v, order = torch.sort(l, descending=True, stable=True)
    w = torch.exp((v - v[0]) / float(temp))
    k = max(1, min(int(top_k), w.numel()))
    near = 1.0 if k >= w.numel() or bool(v[k - 1] > v[k]) else 0.0                       # a tie at the top-k's edge: either token is right
    whole = float(w.sum())
    w, order = w[:k], order[:k]
    if top_p < 1.0:
        if not joint:
            whole = float(w.sum())
        prev = torch.cumsum(w, 0) - w
        near = min(near, float((prev - float(top_p) * whole).abs().min()) / whole)
        n = int((prev < float(top_p) * whole).sum())
        w, order = w[:n], order[:n]
    if min_p > 0.0:
        near = min(near, float((w - float(min_p)).abs().min()))
        n = int((w >= float(min_p)).sum())
        w, order = w[:n], order[:n]
    return order, w / w.sum(), near


def reference(*, logits, candidates, candidate_ids, q_rows, temps, top_ks, top_ps, min_ps, joint, coins, coins_last, lens=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The round in float64, request by request, slot by slot: (accepted drafts, last token, the smallest distance of any of its decisions from its border)."""
    bs, w = int(candidates.shape[0]), int(candidates.shape[1])
    acc, last, close = [], [], []

    def proposal(b: int, g: int, x: int) -> Dict[int, float]:
        c, q = [int(t) for t in candidate_ids[b, g]], q_rows[b, g].double()
        good = bool(torch.isfinite(q).all()) and bool((q >= 0).all()) and abs(float(q.sum()) - 1.0) <= 1e-3 and c.count(x) == 1 and len(set(c)) == len(c) and float(q[c.index(x)]) > 0.0
        return dict(zip(c, q.tolist())) if good else {x: 1.0}

    for b in range(bs):
        n = w if lens is None else min(max(int(lens[b]), 1), w)
        s, near, refused = 1, 1.0, None
        while s < n and refused is None:
            x = int(candidates[b, s])
            ids, p, d = kept(logits[b * w + s - 1], float(temps[b]), int(top_ks[b]), float(top_ps[b]), float(min_ps[b]), joint)
            q = proposal(b, s - 1, x)
            px = float(p[ids == x].sum())
            uq = float(coins[b, s - 1]) * q[x]
            near = min(near, d, abs(uq - px) / max(uq, px, 1e-300) if px > 0.0 else 1.0)
            if uq < px:
                s += 1
            else:
                refused = q
        ids, p, d = kept(logits[b * w + s - 1], float(temps[b]), int(top_ks[b]), float(top_ps[b]), float(min_ps[b]), joint)
        near = min(near, d)
        if refused is not None:
            left = (p - torch.tensor([refused.get(int(t), 0.0) for t in ids], dtype=torch.float64)).clamp_min(0.0)
            if float(left.sum()) > 0.0:
                near = min(near, float(left.sum()))
                p = left
        run_ = torch.cumsum(p, 0)
        goal = float(coins_last[b]) * float(run_[-1])
        over = torch.nonzero((run_ > goal) & (p > 0.0))
        j = int(over[0, 0]) if over.numel() else int(torch.nonzero(p > 0.0)[-1, 0])
        lower = float(run_[j - 1]) if j else 0.0
        near = min(near, (float(run_[j]) - goal) / float(run_[-1]), (goal - lower) / float(run_[-1]) if goal > 0.0 else 1.0)
        acc.append(s - 1), last.append(int(ids[j])), close.append(near)
    return torch.tensor(acc, dtype=torch.int32), torch.tensor(last, dtype=torch.int64), torch.tensor(close, dtype=torch.float64)


#: the self-test's requests: (temperature, top_k, top_p, min_p); the model's own default first, a temperature-0 request as it travels in a mixed batch (top_k 1)
CASES = ((1.0, 20, 0.95, 0.0), (0.7, 20, 0.8, 0.0), (1.0, 40, 1.0, 0.0), (1.3, 5, 0.6, 0.0), (1.0, 1, 1.0, 0.0), (0.9, 64, 0.99, 0.0), (1.0, 20, 0.95, 0.05), (1.5, 33, 0.9, 0.02))


def world(vocab: int, block: int, kq: int, seed: int, requests: int = len(CASES)) -> Dict[str, torch.Tensor]:
    """Verify rows as a language model's and drafts that are accepted, refused and invalid: a broad floor with 24 tokens far above it, the candidates mostly from those."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rows, gamma = requests * block, block - 1
    lg = torch.randn(rows, vocab, generator=g, dtype=torch.float32) * 2.0
    peaks = torch.stack([torch.randperm(vocab, generator=g)[:24] for _ in range(rows)])
    lg.scatter_(1, peaks, 9.0 + 5.0 * torch.rand(rows, 24, generator=g))
    cid = torch.empty(requests, gamma, kq, dtype=torch.int64)
    cand = torch.randint(0, vocab, (requests, block), generator=g)
    q = torch.empty(requests, gamma, kq)
    for b in range(requests):
        for s in range(gamma):
            r = b * block + s
            pool = torch.cat([peaks[r][torch.randperm(24, generator=g)[: kq - 2]], torch.randperm(vocab, generator=g)[: kq + 2]])
            seen: Dict[int, None] = {}
            for t in pool.tolist():
                seen.setdefault(int(t), None)
            c = torch.tensor(list(seen)[:kq], dtype=torch.int64)
            cid[b, s] = c
            q[b, s] = torch.softmax(lg[r, c] * (0.6 + 0.8 * torch.rand((), generator=g)) + 0.5 * torch.randn(kq, generator=g), -1)
            cand[b, s + 1] = c[int(torch.multinomial(q[b, s], 1, generator=g))]
    # proposals the guard has to refuse: not finite, off 1, the draft not among them, a duplicate, q(x) = 0
    bad = [(b, s) for b in range(requests) for s in range(gamma) if (b * gamma + s) % 7 == 3]
    for n, (b, s) in enumerate(bad):
        i = int((cid[b, s] == cand[b, s + 1]).nonzero()[0, 0])
        o = (i + 1) % kq
        if n % 5 == 0:
            q[b, s, o] = float("nan") if n % 2 else float("inf")
        elif n % 5 == 1:
            q[b, s] *= 1.01
        elif n % 5 == 2:
            cand[b, s + 1] = peaks[b * block + s][0] if int(peaks[b * block + s][0]) not in cid[b, s].tolist() else (int(cid[b, s].max()) + 1) % vocab
        elif n % 5 == 3:
            cid[b, s, o] = cid[b, s, (i + 2) % kq]
        else:
            q[b, s, o] += q[b, s, i]
            q[b, s, i] = 0.0
    return dict(logits=lg, candidates=cand, candidate_ids=cid, q_rows=q, coins=torch.rand(requests, gamma, generator=g), coins_last=torch.rand(requests, generator=g))


def selftest(device: Any, vocab: int, block: int = 8, kq: int = 16, seeds: int = 3) -> Tuple[bool, str]:
    """The kernels at the serving vocabulary against :func:`reference`, both filter orders, with and without verify widths; exchanged random numbers have to be seen."""
    from flliper.kernels.ops.sampling import selector_accept as K

    dev, n = torch.device(device), len(CASES)
    par = [torch.tensor([c[i] for c in CASES], dtype=t) for i, t in ((0, torch.float32), (1, torch.int32), (2, torch.float32), (3, torch.float32))]
    top = int(par[1].max())
    seen = near_n = 0
    for s in range(seeds):
        h = world(vocab, block, kq, 1223 + s)
        d = {k: v.to(dev) for k, v in h.items()}
        lens = None if s % 2 == 0 else torch.tensor([1 + (i * 3) % block for i in range(n)], dtype=torch.int32)
        joint = s != 1
        vals, ids = _largest(d["logits"], top)
        kw = dict(logits=d["logits"], vals=vals, ids=ids, candidates=d["candidates"], candidate_ids=d["candidate_ids"], q_rows=d["q_rows"], temperatures=par[0].to(dev), top_ks=par[1].to(dev),
                  top_ps=par[2].to(dev), min_ps=par[3].to(dev), need_p=True, need_m=True, joint=joint, verify_lens=None if lens is None else lens.to(dev))
        a, t = (x.cpu() for x in K.accept(coins=d["coins"], coins_last=d["coins_last"], **kw))
        wa, wt, near = reference(logits=h["logits"], candidates=h["candidates"], candidate_ids=h["candidate_ids"], q_rows=h["q_rows"], temps=par[0], top_ks=par[1], top_ps=par[2], min_ps=par[3],
                                 joint=joint, coins=h["coins"], coins_last=h["coins_last"], lens=lens)
        off = ((a != wa) | (t != wt)) & (near >= CLOSE)
        near_n += int((near < CLOSE).sum())
        if bool(off.any()):
            i = int(off.nonzero()[0, 0])
            return False, f"seed {s}, request {CASES[i]}, {'joint' if joint else 'top-k first'}: {int(a[i])} drafts and token {int(t[i])}, the reference {int(wa[i])} and {int(wt[i])}"
        a2, t2 = (x.cpu() for x in K.accept(coins=(1.0 - d["coins"]).clamp_max(1.0 - 2.0 ** -24), coins_last=(1.0 - d["coins_last"]).clamp_max(1.0 - 2.0 ** -24), **kw))
        seen += int(((a2 != wa) | (t2 != wt)).sum())
    if seen == 0:
        return False, "exchanged random numbers gave the same rounds: the comparison proves nothing"
    return True, f"{seeds * n} requests over {vocab} tokens, {near_n} on a border, both filter orders, invalid proposals and verify widths included"


def ensure_selftest(device: Any, vocab: int) -> bool:
    """Once a process and vocabulary, eager: True = the rounds accept here."""
    dev = torch.device(device)
    key = (dev.type, int(vocab))
    with _lock:
        if key in _decided:
            return _decided[key]
        if not switch_on():
            _decided[key] = False
            logger.info("%s OFF: %s=0 (the accept over the dense matrices)", TAG, ENV)
            return False
        try:
            ok, why = selftest(dev, int(vocab))
        except Exception as exc:  # noqa: BLE001 -- the kernels before serve
            ok, why = False, f"{type(exc).__name__}: {exc}"
        _decided[key] = ok
        (logger.info if ok else logger.error)("%s SELFTEST %s: %s%s", TAG, "PASSED" if ok else "FAILED", why,
                                              " -- rounds with a top-k accept on the kept tokens alone" if ok else " -- off, the accept over the dense matrices serves")
        return ok
