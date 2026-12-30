# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SHORT-READ, row by row (nemochonk-1224): does a rest read in recorded rounds say the same as the prompt pass -- measured by how far the pass lies from itself.

WHY. The first comparison on the device (c28) gave one number a part: hidden rows off by 0.1 to 0.9, growing with the rows, rounds of 4 and of 32 alike. Such a number says neither whether that is much -- two
equal runs of this model name another first token in 13 to 16 rows of 100 -- nor where it comes from: a few rows, a few channels, or everything behind a border.

WHAT. For every row of the rest the tokens a way holds for the best, and the log prob it gives the token that really follows. Four ways from the same start state: the rounds, the pass in two pieces, the pass once
more, the pass (its values answer). Each of the others against the pass: :func:`against`, and the hidden rows one by one (:func:`profile`). The pass's own two are the measure. The rounds may be further from the pass
than the pass from itself by the factor ``.._CHECK_LIMIT`` (:class:`Verdict`); beyond it this way is wrong, not noisy: an ERROR, and off until the next start. A number nobody reads protects nobody.

Asked by ``FLLIPER_FORMHP_SHORT_READ_CHECK=n`` (formhp_short_read.check), also while the way itself is off. It costs four readings instead of one and the output head over every row, a few at a time."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import os
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch

#: tokens kept a row; rows whose logits are held at once (a few MiB)
TOP, CHUNK = 8, 16
#: a lead of the pass's first choice over its second (log probs) that noise seldom turns round
FIRM = 2.0
#: how many times further than the pass from itself the rounds may lie from it: in one reading, and half of that in all together. Measured on the 95B on 24.12. (c30, behind 2 560 .. 182 637 tokens, some 15 000 rows): one
#: reading of 64 rows and more at most 2.0 times (the pass against itself up to 4.7), a series 0.9 to 1.14
LIMIT_ENV, LIMIT = "FLLIPER_FORMHP_SHORT_READ_CHECK_LIMIT", 3.0
#: rows compared before a verdict counts: of one reading, of all since the start
ENOUGH = (64, 200)


def follows(ids: torch.Tensor, lens: List[int]) -> torch.Tensor:
    """Per row of a pass the token behind it; -1 = its prompt ends there."""
    out = torch.full_like(ids, -1)
    out[:-1] = ids[1:]
    at = 0
    for n in lens:
        at += int(n)
        out[at - 1] = -1
    return out


class Gap(RuntimeError):
    """A way did not read every row once."""


class Rows:
    """What one way says behind every row: its TOP tokens with their log probs, the log prob of the token that follows, the hidden row."""

    def __init__(self, nxt: torch.Tensor):
        self.nxt, self._lp, self._hid, self.failed = nxt, [], [], None
        self.top = self.lp = self.next = self.hidden = None

    def put(self, at: int, logits: torch.Tensor, whole: Optional[Callable[[torch.Tensor], torch.Tensor]] = None) -> None:
        """The logits behind the rows from ``at`` on; ``whole`` makes them ones over the full vocabulary. (Called amid the rounds: its own error is the comparison's, not theirs -- :meth:`close` raises it.)"""
        try:
            for k in range(0, int(logits.shape[0]), CHUNK):
                part = logits[k:k + CHUNK]
                lp = (part if whole is None else whole(part)).float().log_softmax(-1)
                best, ids = lp.topk(min(TOP, int(lp.shape[-1])), -1)
                nxt = self.nxt[at + k:at + k + int(lp.shape[0])].to(lp.device).long().clamp_min(0)
                self._lp.append((int(at + k), ids, best, lp.gather(-1, nxt[:, None])[:, 0]))
        except Exception as exc:  # noqa: BLE001
            self.failed = self.failed or exc

    def keep(self, at: int, hidden: Optional[torch.Tensor]) -> None:
        if hidden is not None:
            self._hid.append((int(at), hidden.detach().cpu()))

    def close(self) -> "Rows":
        """All of it on the host, in the order of the rows; every row once."""
        if self.failed is not None:
            raise self.failed
        if self.top is not None:
            return self
        self._lp.sort(key=lambda p: p[0])
        at = 0
        for a, ids, _best, _next in self._lp:
            if a != at:
                raise Gap(f"row {a} is read where row {at} was due")
            at += int(ids.shape[0])
        if at != int(self.nxt.shape[0]):
            raise Gap(f"{at} of {int(self.nxt.shape[0])} rows were read")
        self.top, self.lp, self.next = (torch.cat([p[k].cpu() for p in self._lp]) for k in (1, 2, 3))
        self.hidden = torch.cat([h for _a, h in sorted(self._hid, key=lambda p: p[0])]) if self._hid else None
        self._lp, self._hid = [], []
        return self


@contextlib.contextmanager
def head_of(model: Any) -> Iterator[List[tuple]]:
    """What the output head is handed inside: a prompt pass puts only its last rows through it."""
    seen: List[tuple] = []
    hook = model.logits_processor.register_forward_pre_hook(lambda _m, args, kw: seen.append((args, kw)), with_kwargs=True)
    try:
        yield seen
    finally:
        hook.remove()


def rows_of(rows: Rows, at: int, model: Any, seen: List[tuple], res: Any) -> None:
    """The rows of the pass that has just run, from ``at`` on: through the output head as the model itself does it with the last ones."""
    from flliper.srt.layers.logits_processor import LogitsMetadata
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch

    if len(seen) != 1:
        raise RuntimeError(f"the output head was called {len(seen)} times in one pass")
    (args, kw), = seen
    hidden, lm_head, meta = (args[k] if len(args) > k else kw[name] for k, name in ((1, "hidden_states"), (2, "lm_head"), (3, "logits_metadata")))
    if isinstance(meta, ForwardBatch):
        meta = LogitsMetadata.from_forward_batch(meta)
    meta = dataclasses.replace(meta, next_token_logits_buffer=None)            # (a buffer of the pass's own logits is not written again)
    for k in range(0, int(hidden.shape[0]), CHUNK):
        rows.put(at + k, model.logits_processor._get_logits(hidden[k:k + CHUNK], lm_head, meta))
    rows.keep(at, getattr(res.logits_output, "hidden_states", None))


def is_its_own(p: Rows, lens: List[int], res: Any) -> None:
    """The comparison looks at what the pass answers with: the log prob of each prompt's last row, from the head's own call and from this one."""
    last = torch.tensor(lens).cumsum(0) - 1
    said = res.logits_output.next_token_logits.detach().float().log_softmax(-1).gather(-1, p.top[last, :1].to(res.logits_output.next_token_logits.device).long())[:, 0].cpu()
    if not bool(((said - p.lp[last, 0]).abs() < 0.5).all()):
        raise RuntimeError(f"the pass gives its first choice a log prob of {said.tolist()}, the comparison sees {p.lp[last, 0].tolist()}")


def against(x: Rows, p: Rows) -> Dict[str, float]:
    """``x`` against the pass ``p``: rows whose first choice is another (``firm``: of those where the pass's own leads by FIRM), how far that choice lies under the pass's best by the pass's own log probs (outside
    its TOP: at least as far as the last of them), how far the log probs of the token that really follows lie apart."""
    hit, lead = p.top == x.top[:, :1], p.lp[:, 0] - p.lp[:, 1]
    other = x.top[:, 0] != p.top[:, 0]
    under = p.lp[:, 0] - torch.where(hit.any(1), (p.lp * hit).sum(1), p.lp[:, -1])
    has = p.nxt.cpu() >= 0
    d = (x.next - p.next).abs()[has]
    d = d if d.numel() else torch.zeros(1)
    return dict(rows=int(other.numel()), other=int(other.sum()), firm=int((other & (lead >= FIRM)).sum()), firm_rows=int((lead >= FIRM).sum()), under=float(under.mean()), under_max=float(under.max()),
                follow=int(has.sum()), dlp=float(d.sum()), dlp_mid=float(d.median()), dlp_max=float(d.max()))


def by_row(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """The relative difference of every row of ``x`` from ``p``'s."""
    x, p = x.float().flatten(1), p.float().flatten(1)
    return (((x - p) ** 2).sum(1) / (p ** 2).sum(1).clamp_min(1e-30)).sqrt()


def profile(x: torch.Tensor, p: torch.Tensor, block: int = 8) -> Dict[str, Any]:
    """The hidden rows one by one: relative difference of the middle row, of the ninth of ten, the worst and which; the middle one of every ``block`` rows; how much of the squared difference sits in the worst 1 % of
    the channels (few large values can make a norm by themselves)."""
    r, c = by_row(x, p), ((x.float().flatten(1) - p.float().flatten(1)) ** 2).sum(0).sort(descending=True).values
    return dict(mid=float(r.median()), nine=float(r.quantile(0.9)), worst=float(r.max()), at=int(r.argmax()), blocks=[float(r[k:k + block].median()) for k in range(0, int(r.numel()), block)],
                few=float(c[:max(1, int(c.numel()) // 100)].sum() / c.sum().clamp_min(1e-30)))


def limit() -> float:
    try:
        return float(os.environ.get(LIMIT_ENV, "") or LIMIT)
    except ValueError:
        return LIMIT


class Verdict:
    """How many times further the rounds lie from the pass than the pass from itself: in other first choices, and in the log prob of the token that really follows."""

    def __init__(self) -> None:
        self.sums: Dict[str, List[float]] = {}

    @staticmethod
    def ratio(sums: Dict[str, List[float]]) -> Optional[Tuple[float, float]]:
        """The rounds' over the larger one of the pass's own two; None = nothing to measure by. (A hundredth of the rows, a thousandth of a log prob: less than that is no distance.)"""
        own = [sums[k] for k in ("again", "pieces") if k in sums]
        if "rounds" not in sums or not own:
            return None
        far = lambda s: (s[1] / max(1.0, s[0]), s[3] / max(1.0, s[2]))  # noqa: E731
        (a, b), (c, d) = far(sums["rounds"]), (max(far(s)[k] for s in own) for k in (0, 1))
        return (a + 1e-2) / (c + 1e-2), (b + 1e-3) / (d + 1e-3)

    def add(self, found: Dict[str, Dict[str, float]]) -> Tuple[str, Optional[str]]:
        """One reading's :func:`against` by way. -> (what is said of it and of all so far, why the rounds are wrong or None)"""
        one = {name: [float(a[k]) for k in ("rows", "other", "follow", "dlp")] for name, a in found.items()}
        for name, s in one.items():
            self.sums[name] = [x + y for x, y in zip(self.sums.get(name, [0.0] * 4), s)]
        most, said, wrong = limit(), [], None
        for what, sums, enough, share in (("this reading", one, ENOUGH[0], 1.0), ("all so far", self.sums, ENOUGH[1], 0.5)):
            r = self.ratio(sums)
            if r is None:
                said.append(f"{what}: nothing to measure by")
                continue
            n = int(sums["rounds"][0])
            text = f"{what} ({n} rows): {r[0]:.2f} times as many other first choices, log probs {r[1]:.2f} times as far apart"
            said.append(text)
            if most > 0 and n >= enough and not all(x <= most * share for x in r):    # (a value that is no number is no agreement)
                wrong = wrong or text
        return "; ".join(said) + f" as the pass and itself (limit {most:g}, together {most / 2:g})", wrong


VERDICT = Verdict()


def cut(n: int) -> int:
    """Where a rest is cut in two: near its middle, at a multiple of 8 (a group of the sparse attention's keys stays whole); 0 = too short."""
    a = int(n) // 2 // 8 * 8
    return a if 0 < a < n else 0


def piece(batch: Any, a: int, b: int) -> Any:
    """Rows ``a`` .. ``b`` of a pass of one request as a pass of their own, the way a long prompt is cut: the first one takes the start state's copy with it; no state is kept."""
    w, pre = copy.copy(batch), int(batch.prefix_lens[0])
    w.input_ids, w.out_cache_loc = batch.input_ids[a:b], batch.out_cache_loc[a:b]
    w.prefix_lens, w.extend_lens, w.extend_num_tokens, w.extend_logprob_start_lens = [pre + a], [b - a], b - a, [0]
    for name in ("seq_lens", "orig_seq_lens", "seq_lens_cpu"):
        if getattr(batch, name, None) is not None:
            setattr(w, name, torch.full_like(getattr(batch, name), pre + b))
    w.seq_lens_sum, w.seq_lens_cpu_cache = pre + b, None
    none = ("mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens", "mamba_track_mask_cpu", "mamba_track_seqlens_cpu", "pdflip_turn_tracks")
    for name in none + (("mamba_cow_src_indices", "mamba_cow_dst_indices", "mamba_clear_indices") if a else ()):
        if hasattr(w, name):
            setattr(w, name, None)
    return w


def record(head: Dict[str, Any], ways: Dict[str, Tuple[Rows, tuple]], p: Rows, left: tuple) -> Optional[str]:
    """The numbers of one comparison, row by row, in a file beside the runtime switch file (``short-read-check/``) -> its path. Distances only: no token, nothing of the prompt. The K/V and the index keys a layer's
    tensor at a time -- where two ways part first is a layer and a row. None = there is no switch file."""
    import json

    from flliper.srt import formhp_pf2b_switches as switches

    home = os.path.dirname(switches.path() or "")
    if not home:
        return None
    say = lambda t: [float("%.3g" % v) for v in t.tolist()]  # noqa: E731
    out = dict(head, lead=say(p.lp[:, 0] - p.lp[:, 1]), next=say(p.next), ways={})
    for name, (x, mine) in ways.items():
        hit = p.top == x.top[:, :1]
        out["ways"][name] = dict(other=(x.top[:, 0] != p.top[:, 0]).int().tolist(), under=say(p.lp[:, 0] - torch.where(hit.any(1), (p.lp * hit).sum(1), p.lp[:, -1])), dlp=say(x.next - p.next),
                                 hidden=None if x.hidden is None or p.hidden is None else say(by_row(x.hidden, p.hidden)), kv=[say(by_row(a, b)) for a, b in zip(mine[2], left[2])],
                                 keys=[say(by_row(a, b)) for a, b in zip(mine[3], left[3])], states=[say(by_row(a, b)) for a, b in zip(mine[0][0], left[0][0])])
    home = os.path.join(home, "short-read-check")
    os.makedirs(home, exist_ok=True)
    path = os.path.join(home, f"{os.getpid()}_{len(os.listdir(home)):04d}_{'-'.join(map(str, head['rows']))}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return path


def line(a: Dict[str, float], x: Rows, p: Rows) -> str:
    s = (f"another first choice in {a['other']} of {a['rows']} rows ({a['firm']} of the {a['firm_rows']} where the pass's leads by {FIRM:g}), under the pass's best by {a['under']:.3f} (most {a['under_max']:.2f}); the "
         f"following token's log prob off by {a['dlp'] / max(1, a['follow']):.3f} (middle {a['dlp_mid']:.3f}, most {a['dlp_max']:.2f})")
    if x.hidden is None or p.hidden is None:
        return s + "; hidden rows not given"
    h = profile(x.hidden, p.hidden)
    return s + (f"; hidden rows off by {h['mid']:.3g} (nine of ten {h['nine']:.3g}, worst {h['worst']:.3g} in row {h['at']}), by eights {' '.join('%.2g' % b for b in h['blocks'])}, {100 * h['few']:.0f} % of it in "
                "1 % of the channels")
