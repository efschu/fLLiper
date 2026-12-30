# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROW-SAMPLER -- nemochonk-1223 (v100): the verify round of requests with a temperature draws ONE token a target row and then accepts like a temperature-0 round.

THE RULE. Target-only verification accepts the draft t at a row with probability p(t) and, when it does not, draws from p without t. Drawing y ~ p first and accepting t exactly when
y = t is the same thing: t comes out with p(t), every other token with its own p, and the first row whose y is not its draft ends the round with y. So a round is one draw a row
(kernels/ops/sampling/row_sampler.draw: temperature, top-k, top-p, min-p on the card, no [rows, vocabulary] buffer) followed by the accept kernel of the greedy rounds
(``verify_tree_greedy_func``, chains and trees alike). Before, the round computed the filtered distribution of every row in full -- softmax, top-k, top-p, min-p, one [rows, 131072]
float32 set after the other -- and the accept kernel read one of its rows per request.

Same distribution, other tokens for the same random numbers: one uniform a row (the accept coins of ``_verify_coins``; the final coin is not needed any more).

WHO TAKES IT: every sampling round on a card, unless the draft's own distribution is part of the accept (rejection sampling) or an accept threshold other than 1 is set.
``FLLIPER_FORMHP_ROW_SAMPLER`` = 1 (default) | 0 (the kernels before). Decided once a process at the first eager sampling round, before the C++ round engine records one, by the self-test:
random rows at the serving vocabulary under every kind of parameter, against a float64 reference on the host. A failure turns it off, says so, and the round before serves."""
from __future__ import annotations

import logging
import os
import statistics
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

TAG = "FORMHP-ROW-SAMPLER"
ENV = "FLLIPER_FORMHP_ROW_SAMPLER"
#: a draw this close (in units of the row's mass) to the border between two tokens may fall on either side: float32 sums against the float64 reference
CLOSE = 2e-5

_lock = threading.Lock()
_decided: Dict[Tuple[str, int, int], bool] = {}


def switch_on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def reset_for_tests() -> None:
    _decided.clear()


def kept(l: torch.Tensor, temp: float, k: int, p: float, m: float) -> Tuple[torch.Tensor, float]:
    """(exp((l - l_max) / temp) of the tokens a request's filters leave, 0 for the others; how far the nucleus itself lies from its border, in units of the row's mass) of one row ``l`` fp64."""
    w = torch.exp((l - l.max()) / float(temp))
    keep = torch.ones_like(w, dtype=torch.bool)
    slack = 1.0
    if 1 < k < w.numel():
        keep = w >= torch.topk(w, k).values[-1]
    if p < 1.0:
        some = torch.where(keep, w, torch.zeros_like(w))
        order = torch.argsort(some, descending=True)
        run = torch.cumsum(some[order], 0)
        values, group = torch.unique_consecutive(some[order], return_inverse=True)
        first = torch.searchsorted(group, torch.arange(values.numel()))
        above = torch.where(first > 0, run[(first - 1).clamp_min(0)], torch.zeros((), dtype=torch.float64))     # the mass of all strictly likelier tokens, a tie group at a time
        slack = float(((above - p * run[-1]).abs() / run[-1]).min())                                # the nucleus itself on the border: either cut is right
        keep &= torch.zeros_like(keep).scatter_(0, order, (above < p * run[-1])[group])
    if m > 0.0:
        keep &= w >= m
    return torch.where(keep, w, torch.zeros_like(w)), slack


def reference(logits: torch.Tensor, temps, top_ks, top_ps, min_ps, uniforms: torch.Tensor, rows_a_request: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The rule in float64 on the host, row by row, with none of the kernels' steps: (tokens, how far each draw lies from the border to the neighbouring token, in units of the row's mass)."""
    toks, near = [], []
    for r in range(int(logits.shape[0])):
        b = r // rows_a_request
        l, u = logits[r].double().cpu(), float(uniforms[r])
        k, p, m = int(top_ks[b]), float(top_ps[b]), float(min_ps[b])
        if k == 1:
            toks.append(int(torch.nonzero(l == l.max())[0, 0])), near.append(1.0)
            continue
        w, slack = kept(l, float(temps[b]), k, p, m)
        cdf = torch.cumsum(w, 0)
        goal = u * cdf[-1]
        t = int(torch.nonzero(cdf > goal)[0, 0]) if bool((cdf > goal).any()) else int(torch.nonzero(w)[-1, 0])
        lower = float(cdf[t - 1]) if t else 0.0
        toks.append(t)
        near.append(min(abs(float(cdf[t]) - float(goal)), abs(float(goal) - lower), slack * float(cdf[-1])) / float(cdf[-1]) if u > 0.0 else slack)
    return torch.tensor(toks, dtype=torch.int64), torch.tensor(near, dtype=torch.float64)


#: the self-test's requests: (temperature, top_k, top_p, min_p) -- the operation's default first, each filter alone, all of them, a temperature-0 request as it travels in a mixed batch.
#: Every filter cuts mass in the rows of :func:`_rows` (24 tokens far above the floor): a filter that is not read shows
CASES = ((1.0, 1 << 30, 1.0, 0.005), (1.0, 1 << 30, 1.0, 0.0), (1.5, 6, 1.0, 0.0), (1.0, 1 << 30, 0.7, 0.0), (0.9, 14, 0.9, 0.05), (1.0, 1, 1.0, 0.0), (1.6, -1, 0.5, 0.0),
         (1.2, 1 << 30, 1.0, 0.3))


def _rows(vocab: int, rows: int, seed: int) -> torch.Tensor:
    """Rows as a language model's: a broad floor and a few tokens far above it. (Every number names its type: a start asks while the model is loaded, and torch's default type is the model's then.)"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    l = torch.randn(rows, vocab, generator=g, dtype=torch.float32) * 2.0
    peaks = torch.randint(0, vocab, (rows, 24), generator=g)
    return l.scatter_(1, peaks, 9.0 + 5.0 * torch.rand(rows, 24, generator=g, dtype=torch.float32))


def verdict(got: torch.Tensor, want: torch.Tensor, near: torch.Tensor) -> Tuple[int, int]:
    """(rows drawn wrongly, rows whose draw lies on a border and may differ)."""
    off = got.cpu() != want
    close = near < CLOSE
    return int((off & ~close).sum()), int((off & close).sum())


def _recorded(dev: torch.device, body: Callable[[], Any], pool: Any = None) -> Tuple[Any, Any]:
    """(graph, what ``body`` returned while it was recorded). On a private stream and for this thread alone: the server's other threads go on launching (formhp_round_rng.selftest)."""
    from flliper.srt.layers.attention.formhp_commit_graph import private_capture_stream

    side, here, g = private_capture_stream(dev), torch.cuda.current_stream(dev), torch.cuda.CUDAGraph()
    side.wait_stream(here)
    with torch.cuda.stream(side):
        g.capture_begin(pool=pool, capture_error_mode="thread_local")
        try:
            out = body()
        finally:
            g.capture_end()
    here.wait_stream(side)
    return g, out


def selftest(device: Any, vocab: int, rows_a_request: int = 4, seeds: int = 2) -> Tuple[bool, str]:
    """The kernels at the serving vocabulary against :func:`reference`: all requests of :data:`CASES` in one batch, ``seeds`` batches. Drawing with exchanged random numbers has to be
    seen, else the comparison proves nothing. On a card a recorded pass has to give what the eager one gave."""
    from flliper.kernels.ops.sampling import row_sampler as K

    dev, w, n = torch.device(device), int(rows_a_request), len(CASES)
    temps, ks = torch.tensor([c[0] for c in CASES], dtype=torch.float32), torch.tensor([c[1] for c in CASES], dtype=torch.int32)
    ps, ms = torch.tensor([c[2] for c in CASES], dtype=torch.float32), torch.tensor([c[3] for c in CASES], dtype=torch.float32)
    params = [t.to(dev) for t in (temps, ks, ps, ms)]
    wrong = border = seen = total = 0
    for s in range(seeds):
        lg = _rows(vocab, n * w, 1223 + s)
        u = torch.rand(n * w, generator=torch.Generator(device="cpu").manual_seed(77 + s), dtype=torch.float32)
        u[0], u[1] = 0.0, 1.0 - 2.0 ** -24
        want, near = reference(lg, temps, ks, ps, ms, u, w)
        card = lg.to(dev)
        got = K.draw(card, *params, u.to(dev), w).cpu()
        a, b = verdict(got, want, near)
        wrong, border, total = wrong + a, border + b, total + n * w
        seen += verdict(K.draw(card, *params, (1.0 - u).clamp_max(1.0 - 2.0 ** -24).to(dev), w).cpu(), want, near)[0]
        if a:
            r = int(torch.nonzero((got != want) & (near >= CLOSE))[0, 0])
            return False, f"{a} of {n * w} rows drew another token than the reference, first row {r}: {int(got[r])} for {int(want[r])}, request {CASES[r // w]}"
        if dev.type == "cuda" and s == 0:
            uc = u.to(dev)
            g, rec = _recorded(dev, lambda: K.draw(card, *params, uc, w))
            g.replay()
            if not torch.equal(rec.cpu(), got):
                return False, "a recorded pass drew other tokens than the eager one"
            del g
    if seen < total // 4:
        return False, f"exchanged random numbers changed only {seen} of {total} rows -- the comparison proves nothing"
    return True, f"{total} rows of {vocab} over {n} kinds of request = the float64 reference ({border} on a border between two tokens)"


def card_us(device: Any, vocab: int, rows: int, calls: int = 8, turns: int = 5) -> float:
    """The card's time of one draw over ``rows`` rows inside a recording, us (no launch time of the host in it)."""
    from flliper.kernels.ops.sampling import row_sampler as K

    dev = torch.device(device)
    lg = _rows(vocab, rows, 5).to(dev)
    n = max(1, rows // 4)
    one = [torch.full((n,), v, dtype=d).to(dev) for v, d in ((1.0, torch.float32), (1 << 30, torch.int32), (1.0, torch.float32), (0.005, torch.float32))]
    u = torch.full((rows,), 0.4, dtype=torch.float32).to(dev)
    K.draw(lg, *one, u, rows // n)
    g, _last = _recorded(dev, lambda: [K.draw(lg, *one, u, rows // n) for _ in range(calls)][-1])
    a, b, out = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []  # type: Any, Any, List[float]
    for _ in range(turns + 1):
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1000.0 / calls)
    return statistics.median(out[1:])


def decided(device: Any, vocab: int) -> Optional[bool]:
    """True / False once the self-test of this card and vocabulary ran, None before."""
    dev = torch.device(device)
    return _decided.get((dev.type, int(dev.index or 0), int(vocab)))


def _decide(device: torch.device, vocab: int) -> bool:
    key = (device.type, int(device.index or 0), int(vocab))
    with _lock:
        if key in _decided:
            return _decided[key]
        try:
            ok, why = selftest(device, vocab)
            if ok and device.type == "cuda":
                why += f"; {card_us(device, vocab, 4):.1f} / {card_us(device, vocab, 32):.1f} us on the card for 4 / 32 rows"
        except Exception as exc:  # noqa: BLE001 -- the round before serves
            ok, why = False, f"raised {type(exc).__name__}: {str(exc)[:300]}"
        _decided[key] = ok
        (logger.info if ok else logger.error)(
            "%s SELFTEST %s on %s: %s (%s=0 = softmax, top-k, top-p, min-p over [rows, vocabulary] and the coin accept, as before)", TAG, "OK" if ok else "FAILED", device, why, ENV)
        return ok


def takes(logits: torch.Tensor, sampling_info: Any, server_args: Any) -> bool:
    """Does this sampling round draw its rows here? The first eager call decides (the self-test); inside a recording nothing is decided: the round before."""
    if not switch_on() or bool(getattr(server_args, "speculative_use_rejection_sampling", False)):
        return False
    if float(getattr(server_args, "speculative_accept_threshold_single", 1.0)) != 1.0 or float(getattr(server_args, "speculative_accept_threshold_acc", 1.0)) != 1.0:
        return False
    if not all(isinstance(getattr(sampling_info, a, None), torch.Tensor) for a in ("temperatures", "top_ks", "top_ps", "min_ps")):
        return False
    from flliper.kernels.ops.sampling import row_sampler as K

    if K.fits(logits) is not None:
        return False
    dev, vocab = logits.device, int(logits.shape[-1])
    known = decided(dev, vocab)
    if known is not None:
        return known
    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return False
    return _decide(dev, vocab)


def draw(logits: torch.Tensor, sampling_info: Any, coins: torch.Tensor, rows_a_request: int) -> torch.Tensor:
    """int64 [rows]: the round's token of every target row; ``coins`` [requests, rows_a_request] uniforms, one a row."""
    from flliper.kernels.ops.sampling import row_sampler as K

    si = sampling_info
    return K.draw(logits, si.temperatures, si.top_ks, si.top_ps, si.min_ps, coins, rows_a_request)
