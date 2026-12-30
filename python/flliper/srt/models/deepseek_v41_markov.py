# SPDX-License-Identifier: Apache-2.0
"""One step of the drafter's head of DeepSeek-V4.1 in one launch (layers/moe/formhp_csrc/formhp_ds41_markov.cuh): the likeliest token behind one that is known.

WHY. The drafter proposes five tokens one after the other: to what its head says of a place comes what the token in front of it has to say, a row of ``markov_w1`` times all of ``markov_w2`` (129 280 x 256 in 16 bits, 66 MB), and the
largest sum is the draft. By torch that is a product (47 us on an RTX 5090, as fast as the table can be read), a sum, and a search of 129 280 values (19 us): 72 us a step, 0.36 ms of the 2 that lie between two rounds.

WHAT. One launch reads the table once, adds up and keeps the largest: nothing is written and read again. The sums are made in fp32 where torch rounds each product to 16 bits before the head's value comes on top, so of two tokens
that are as good as each other it may now and then name the other one. No answer depends on that: a round computes whatever is proposed.

A short list of tokens (deepseek_v41_dspark.GROUP) was as quick and lost drafts: what the token in front favours is often nothing the head by itself had liked.

DRAWN. A round whose request has a temperature takes a draft x that was drawn from the drafter's own distribution q = softmax(sums / T) with min(1, p(x) / q(x)), and what it names instead comes out of max(p - q, 0): the text has the
distribution p (Leviathan et al. 2023, Chen et al. 2023), and such a draft stands more often than the likeliest one does. 567 of 1,000 against 513 in prose at temperature 1, 855 against 836 in code, by the meter
(deepseek_v41_meter). :class:`Draws` holds what the round has to know: the sums a draft was drawn from, and with which temperature. 0 = the likeliest token, as ever.

``FLLIPER_DS41_DRAW`` = 1 (default) | 0: every draft is the likeliest token. Read when a request begins (the switch file reaches the running server); a start with 0 has no memory for it, and it stays off.

``FLLIPER_DS41_DRAFT_STEP`` = 1 (default) | 0: torch's three launches a step, as before. Read when the drafter is made. Without the library, or where its answer to made-up rows is another one (:func:`_wrong`), those stay, and a
line says so."""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Optional, Tuple

import torch

from flliper.srt.models import deepseek_v41_small as S

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-DRAFT-STEP", "FLLIPER_DS41_DRAFT_STEP"
MARK_DRAW, ENV_DRAW = "DS41-DRAW", "FLLIPER_DS41_DRAW"
MAKEFILE = "formhp_ds41_markov.mk"
#: as deepseek_v41_small.KINDS
KINDS = {"cuda": ("libformhp_ds41_markov", "DM_SO", "formhp_ds41_markov.cu", "formhp_ds41_markov"), "sim": ("libformhp_ds41_markov_sim", "DM_SIM_SO", "formhp_ds41_markov_sim.cpp", "formhp_ds41_markov_sim")}
#: values of a table's row; rows a block takes; conversations a launch
RANK, ROWS, MOST = 256, 128, 4
HALVES = (torch.float16, torch.bfloat16)


class _Step(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("front", "table", "head", "prev", "out", "best", "done", "want", "rows", "heat", "whose", "count")), ("step", ctypes.c_int64), ("seed", ctypes.c_int64),
                *((n, ctypes.c_int32) for n in ("V", "n", "front_bf16", "table_bf16", "block", "place"))]


class Draws:
    """What the drafts are drawn with and from, by conversation. ``want`` fp32 [conversations] = the temperature of the next ones. Written by the drafter's own launches, so they are always of the drafts that lie ready: ``heat``
    fp32 [conversations x block] = the one draft i of conversation c was drawn with (c x block + i), 0 = it is the likeliest token; ``rows`` fp32 [conversations x block, vocabulary] = the sums it came from, before the temperature."""

    def __init__(self, talks: int, block: int, vocab: int, device: Any, seed: Optional[int] = None):
        self.block, self.vocab = int(block), int(vocab)
        self.want, self.heat = (torch.zeros(n, dtype=torch.float32, device=device) for n in (int(talks), int(talks) * self.block))
        self.rows = torch.zeros((int(talks) * self.block, self.vocab), dtype=torch.float32, device=device)
        #: goes up by one behind every run of the drafter, and the digits of this start: no two drafts have the same numbers
        self.count = torch.zeros(1, dtype=torch.int64, device=device)
        self.seed = int.from_bytes(os.urandom(8), "little", signed=True) if seed is None else int(seed)

    def of(self, talk: int, heat: float) -> float:
        """The drafts of conversation ``talk`` come with this temperature from the drafter's next run on, 0 = the likeliest tokens; -> the temperature. By a launch of the current stream, which the drafter waits for."""
        heat = float(heat) if drawing() else 0.0
        self.want.narrow(0, int(talk), 1).fill_(heat)            # (nothing comes from the host: that would wait for the round that is out)
        return heat

    def none(self, whose: torch.Tensor) -> None:
        """The drafts of the conversations ``whose`` int64 [n] are the likeliest tokens, whatever was wanted."""
        self.heat.index_fill_(0, (whose[:, None] * self.block + torch.arange(self.block, device=whose.device)).flatten(), 0.0)

    def noisy(self, row: torch.Tensor, whose: torch.Tensor, place: int, count: torch.Tensor) -> torch.Tensor:
        """fp32 [n, vocabulary]: the sums ``row`` with the noise of draft ``place`` in run ``count``: the largest is drawn from softmax(row / T) (Gumbel)."""
        heat = self.want.index_select(0, whose)[:, None]
        noise = gumbel(squares(torch.arange(self.vocab, dtype=torch.int64, device=row.device)[None], key_of(self.seed, count, whose * self.block + place)[:, None]))
        return torch.where(heat > 0.0, row + heat * noise, row)

    def pick(self, row: torch.Tensor, whose: torch.Tensor, place: int) -> torch.Tensor:
        """int64 [n]: draft ``place`` of the conversations ``whose`` int64 [n] out of the sums ``row`` fp32 [n, vocabulary], and all that is noted of it: by launches of torch what the kernel does in one, the same tokens."""
        draft = whose * self.block + place
        self.rows.index_copy_(0, draft, row), self.heat.index_copy_(0, draft, self.want.index_select(0, whose))
        out = self.noisy(row, whose, place, self.count).argmax(-1)
        if place == self.block - 1:
            self.count.add_(1)
        return out


def _signed(v: int) -> int:
    return v - (1 << 64) if v >> 63 else v


def squares(ctr: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """``formhp_ds41_markov::squares`` in int64 (products and sums go round as those of uint64 do) -> [0, 2^32)."""
    turned = lambda v: ((v >> 32) & 0xFFFFFFFF) | (v << 32)  # noqa: E731
    x = ctr * key
    y, z = x, x + key
    for add in (y, z, y):
        x = turned(x * x + add)
    return ((x * x + z) >> 32) & 0xFFFFFFFF


def key_of(seed: int, count: torch.Tensor, draft: torch.Tensor) -> torch.Tensor:
    down = lambda v, n: (v >> n) & ((1 << (64 - n)) - 1)  # noqa: E731
    z = seed + count * _signed(0x9E3779B97F4A7C15) + draft * _signed(0xD1342543DE82EF95)
    z = (z ^ down(z, 30)) * _signed(0xBF58476D1CE4E5B9)
    z = (z ^ down(z, 27)) * _signed(0x94D049BB133111EB)
    return (z ^ down(z, 31)) | 1


def gumbel(r: torch.Tensor) -> torch.Tensor:
    return -torch.log(-torch.log1p(-((r.float() + 0.5) * 2.0 ** -32).clamp_max(1.0 - 2.0 ** -24)))


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def drawing() -> bool:
    return os.environ.get(ENV_DRAW, "1").strip().lower() not in ("0", "false", "off", "no")


def mib(talks: int, block: int, vocab: int) -> float:
    """MiB of :class:`Draws`, for the ledger."""
    return talks * block * vocab * 4 / 2**20 if drawing() else 0.0


def build_library(kind: str = "cuda", extra: str = "") -> str:
    """What ``flliper.srt.prebuild`` calls."""
    return S.build_library(kind, extra, MAKEFILE, KINDS)


class Step:
    """The launch of one card (a test: of the host simulation, ``kind`` = "sim"), and the two words it finds at 0 and leaves so."""

    def __init__(self, device: Any, kind: str = "cuda"):
        lib, name = ctypes.CDLL(build_library(kind)), KINDS[kind][3]
        self.lib, self._launch = lib, getattr(lib, name + "_step")
        if getattr(lib, name + "_abi")() != ctypes.sizeof(_Step):
            raise RuntimeError(f"ABI drift: {getattr(lib, name + '_abi')()} bytes in the library, {ctypes.sizeof(_Step)} here")
        self._launch.argtypes, self._launch.restype = [ctypes.POINTER(_Step), ctypes.c_void_p], ctypes.c_int
        self.best, self.done = torch.zeros(MOST, dtype=torch.int64, device=device), torch.zeros(1, dtype=torch.int32, device=device)

    @staticmethod
    def takes(w1: torch.Tensor, w2: torch.Tensor) -> bool:
        return all(w.dtype in HALVES and w.dim() == 2 and int(w.shape[1]) == RANK and w.is_contiguous() and w.data_ptr() % 16 == 0 for w in (w1, w2)) and w1.shape == w2.shape and int(w2.shape[0]) % ROWS == 0

    def __call__(self, head: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, prev: torch.Tensor, out: torch.Tensor, draws: Optional[Draws] = None, whose: Any = None, place: int = 0) -> None:
        """``out`` int64 [n] = the token of the largest ``head`` fp32 [n, vocabulary] + ``w1``[``prev``] @ ``w2``.T, for each of n conversations; of two alike the first. With ``draws``: draft ``place`` of the conversations ``whose``
        int64 [n], drawn as :meth:`Draws.pick` does."""
        n, V = int(prev.shape[0]), int(w2.shape[0])
        if not (1 <= n <= MOST and self.takes(w1, w2) and head.dtype == torch.float32 and tuple(head.shape) == (n, V) and head.stride(1) == 1 and prev.dtype == out.dtype == torch.int64 and out.shape == prev.shape
                and prev.is_contiguous() and out.is_contiguous()):
            raise ValueError(f"{MARK}: {tuple(head.shape)} {head.dtype}, tables {tuple(w1.shape)} {w1.dtype} and {tuple(w2.shape)} {w2.dtype}, {tuple(prev.shape)} {prev.dtype} into {tuple(out.shape)} {out.dtype}")
        a = _Step(front=w1.data_ptr(), table=w2.data_ptr(), head=head.data_ptr(), prev=prev.data_ptr(), out=out.data_ptr(), best=self.best.data_ptr(), done=self.done.data_ptr(), step=int(head.stride(0)) if n > 1 else 0,
                  V=V, n=n, front_bf16=int(w1.dtype == torch.bfloat16), table_bf16=int(w2.dtype == torch.bfloat16))
        if draws is not None:
            if whose.dtype != torch.int64 or whose.shape != prev.shape or not whose.is_contiguous() or not 0 <= place < draws.block or draws.vocab != V:
                raise ValueError(f"{MARK}: draft {place} of {draws.block} for {tuple(whose.shape)} {whose.dtype}, sums of {draws.vocab} for {V}")
            a.want, a.rows, a.heat, a.whose, a.count = (t.data_ptr() for t in (draws.want, draws.rows, draws.heat, whose, draws.count))
            a.seed, a.block, a.place = draws.seed, draws.block, int(place)
        code = self._launch(ctypes.byref(a), torch.cuda.current_stream(head.device).cuda_stream if head.is_cuda else None)
        if code:
            raise RuntimeError(f"{MARK}: {'the kernel does not take its arguments' if code == -1 else f'the launch failed, CUDA error {code}'}")


def _wrong(step: Step, device: torch.device, rows: int = 4096, own: Tuple[torch.dtype, torch.dtype] = (torch.bfloat16, torch.float16)) -> str:
    """"" or why not: made-up tables and heads, one to :data:`MOST` conversations, twice each (a launch has to leave its words as it found them), against torch. The largest sum stands apart from the others by more than rounding; it
    is once in the first row and once in the last, all values are below zero once, and once two tokens are alike. ``own`` = what the tables it will read are made of: there is a kernel for every pair."""
    g = torch.Generator("cpu").manual_seed(3)
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(device)  # noqa: E731
    for t1, t2 in dict.fromkeys((own, (torch.bfloat16, torch.float16), (torch.float16, torch.bfloat16))):
        w1, w2 = made(rows, RANK).to(t1), made(rows, RANK).to(t2)
        for n in range(1, MOST + 1):
            prev = torch.arange(n, dtype=torch.int64, device=device) * (rows // MOST) + 5
            head, want = made(n, 5, rows) * 3 - 200.0 * (n == 2), torch.arange(n, dtype=torch.int64, device=device) * 7 % rows
            want[0], want[-1] = (0 if n % 2 else rows - 1), rows - 1
            term = w1[prev].float() @ w2.float().T
            top = (head[:, 2] + term).amax(-1) + 9.0
            head[:, 2].scatter_(1, want[:, None], (top - term.gather(1, want[:, None])[:, 0])[:, None])
            for again in range(2):
                out = torch.full((n,), -1, dtype=torch.int64, device=device)
                step(head[:, 2], w1, w2, prev, out)
                if not torch.equal(out, want):
                    return f"for {n} conversation(s) it names {out.tolist()} where torch has {want.tolist()} (time {again + 1})"
    same = torch.zeros((1, rows), dtype=torch.float32, device=device)
    same[0, 100] = same[0, rows - 100] = 1e4
    w1, w2, out = torch.zeros((rows, RANK), dtype=torch.float16, device=device), torch.zeros((rows, RANK), dtype=torch.float16, device=device), torch.full((1,), -1, dtype=torch.int64, device=device)
    step(same, w1, w2, torch.zeros(1, dtype=torch.int64, device=device), out)
    if int(out) != 100:
        return f"of two tokens that are alike it names {int(out)}, not the first"
    if int(step.best.abs().sum()) or int(step.done):
        return "it leaves its words behind it"
    return ""


def _wrong_drawn(step: Step, device: torch.device, rows: int = 4096, own: Tuple[torch.dtype, torch.dtype] = (torch.bfloat16, torch.float16)) -> str:
    """"" or why not: made-up tables and heads, one to :data:`MOST` conversations of which one wants the likeliest token, two drafts each, twice. What the launch has written down of the sums is what they are, and out of these
    torch draws the same tokens with the same numbers (or one whose sum and noise are as large but for rounding); the count went up by one a run, and nobody else's rows were touched."""
    g, block = torch.Generator("cpu").manual_seed(5), 2
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(device)  # noqa: E731
    w1, w2 = made(rows, RANK).to(own[0]) / 8, made(rows, RANK).to(own[1]) / 8
    for n in range(1, MOST + 1):
        ours, torchs = (Draws(MOST, block, rows, device, seed=12345 + n) for _ in range(2))
        whose = torch.arange(MOST - 1, MOST - 1 - n, -1, dtype=torch.int64, device=device)
        for d in (ours, torchs):
            d.want.copy_(torch.tensor([1.5, 0.0, 0.3, 1.0][:MOST], dtype=torch.float32, device=device)), d.rows.fill_(-7.0), d.heat.fill_(-7.0)
        for again in range(2):
            tokens = torch.arange(n, dtype=torch.int64, device=device) * (rows // MOST) + 5
            for place in range(block):
                head, out = made(n, rows) * 3, torch.full((n,), -1, dtype=torch.int64, device=device)
                step(head, w1, w2, tokens, out, ours, whose, place)
                kept, sums = ours.rows[whose * block + place], head + w1[tokens].float() @ w2.float().T
                if not float((kept - sums).abs().max()) <= 1e-3 * float(sums.abs().max()):
                    return f"for {n} conversation(s) the sums it writes down are off by up to {float((kept - sums).abs().max()):.3g} of {float(sums.abs().max()):.3g}"
                want = torchs.pick(kept, whose, place)
                if not torch.equal(out, want):
                    noisy = torchs.noisy(kept, whose, place, torchs.count - int(place == block - 1))
                    if not bool((out >= 0).all()) or float((noisy.gather(1, want[:, None]) - noisy.gather(1, out.clamp_min(0)[:, None])).abs().max()) > 1e-3:
                        return f"for {n} conversation(s) it draws {out.tolist()} where torch draws {want.tolist()} (time {again + 1})"
                tokens = want
            if int(ours.count) != again + 1 or not torch.equal(ours.heat, torchs.heat) or not torch.equal(ours.rows, torchs.rows):
                return f"it counts {int(ours.count)} runs of {again + 1}, or writes where it should not"
    if int(step.best.abs().sum()) or int(step.done):
        return "it leaves its words behind it"
    return ""


def draws_of(step: Optional[Step], talks: int, block: int, vocab: int, device: Any, own: Tuple[torch.dtype, torch.dtype]) -> Optional[Draws]:
    """For the drafter of ``talks`` conversations; None = its drafts are the likeliest tokens. ``own`` as in :func:`_wrong`; never inside a recording."""
    if not drawing():
        logger.info("%s off (%s=0): every draft is the likeliest token", MARK_DRAW, ENV_DRAW)
        return None
    why, dev = "", torch.device(device)
    if step is not None and dev.type == "cuda":
        try:
            why = _wrong_drawn(step, dev, own=own)
        except Exception as exc:  # noqa: BLE001 -- a start does not end for better drafts
            why = f"{type(exc).__name__}: {str(exc).strip()[:300]}"
    if why:
        logger.warning("%s NOT IN USE: %s. Every draft is the likeliest token", MARK_DRAW, why)
        return None
    logger.info("%s right: the drafts of a request with a temperature may be drawn from the drafter's own distribution, whose sums stay in %.1f MiB (%s=0: the likeliest tokens)", MARK_DRAW, mib(talks, block, vocab), ENV_DRAW)
    return Draws(talks, block, vocab, dev)


def _took(step: Step, w1: torch.Tensor, w2: torch.Tensor, times: int = 40) -> Tuple[float, float]:
    """us a step of one conversation over these tables, in one launch and in torch's three, one behind the other as in a round."""
    head, ids, us = torch.zeros((1, int(w2.shape[0])), dtype=torch.float32, device=w2.device), torch.zeros((times + 1, 1), dtype=torch.int64, device=w2.device), []

    def torchs(i: int) -> None:
        ids[i + 1] = (head + (w1.index_select(0, ids[i]).to(w2.dtype) @ w2.T).float()).argmax(-1)

    for one in (lambda i: step(head, w1, w2, ids[i], ids[i + 1]), torchs):
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for i in range(times):
            if i == times // 4:                                  # (the first ones wake the card up)
                ends[0].record()
            one(i)
        ends[1].record(), ends[1].synchronize()
        us.append(ends[0].elapsed_time(ends[1]) * 1e3 / (times - times // 4))
    return us[0], us[1]


def of(w1: torch.Tensor, w2: torch.Tensor) -> Optional[Step]:
    """For a drafter with these two tables; None = torch's launches. Never inside a recording."""
    if not on():
        logger.info("%s off (%s=0): the drafter's token is found by three launches of torch a step", MARK, ENV)
        return None
    why = ""
    if not Step.takes(w1, w2):
        why = f"tables of {tuple(w1.shape)} {w1.dtype} and {tuple(w2.shape)} {w2.dtype}"
    elif w2.is_cuda and torch.cuda.get_device_capability(w2.device) < (8, 6):
        why = "there is no code for a card this old"
    elif w2.is_cuda:
        try:
            step = Step(w2.device)
            why = _wrong(step, w2.device, own=(w1.dtype, w2.dtype))
        except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way
            why = f"{type(exc).__name__}: {str(exc).strip()[:300]}"
        if not why:
            logger.info("%s right: the drafter's token in one launch a step, %.1f us, where torch's three take %.1f (%s=0: those)", MARK, *_took(step, w1, w2), ENV)
            return step
    else:
        return None
    logger.warning("%s NOT IN USE: %s. The drafter's token is found by three launches of torch a step", MARK, why)
    return None
