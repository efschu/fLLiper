# SPDX-License-Identifier: Apache-2.0
"""What a round of DeepSeek-V4.1 did in torch, launch by launch, in a few kernels (layers/moe/formhp_csrc/formhp_ds41_small.cuh): the compression of the four source blocks and the search's queries of eight.

WHY. A recorded round had some 110 launches in each of the blocks 2, 8, 14 and 20 to make a compressed row and its key (norms, angles, roundings, packing: an op of torch each), and some 35 in each of the eight blocks
that search to turn and round a query: about 700 a round of ordinary blocks with twenty each. These blocks cost 2.2 ms a round more than the others would (FORMHP-GRAPHCLOCK, answers of 2 to 6 tokens a round).
And the coefficients of the hyper-connections, which run beside the attention, read their 24 rows anew for every token: 13 us, and the attention's next large product began 6 us late in nearly every block (a trace).

    before                                              now
    _compress   110 launches                            two: the products with both matrices, then a token a block: group, norm, key, angles, rounding, both tables
    _select     35 launches in front of the scores      two behind the packed product: the heads' weights, the queries turned and rounded
    the router  its scores a token and an expert at a   the matrix read once for all tokens, in the checkpoint's 16 bits, three of its rows a block; the choice in a warp a token's registers, no memory in between
                time, the choice over 512 places        (deepseek_v41_kernels.score, .route; as many launches as before, less in them)
    q_norm      a token's row read twice                once (deepseek_v41_kernels.rms16)
    the mixes   a (token, row) a block of 20 480        the rows read once for all tokens, a stream a part (deepseek_v41_kernels.mixes); as many launches as before
                values, each read for itself

A token that closes no group writes no row any more; it used to write one nobody reads.

Third-party projects: Basalt (MIT), see the header of the kernels. The loader is this tree's (deepseek_v41_prompt_attn): the library is kept by the hash of its sources, ``python -m flliper.srt.prebuild`` builds it.

``FLLIPER_DS41_SMALL`` = 1 (default) | 0: as torch wrote it. Read once, when a conversation's buffers are made. A library that cannot be had, another model's widths, and answers that are not the torch form's
(:func:`_wrong`) leave the round as it was, and a line says so."""

from __future__ import annotations

import ctypes
import fcntl
import functools
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

from flliper.srt.models import deepseek_v41 as D

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-SMALL", "FLLIPER_DS41_SMALL"
CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "layers", "moe", "formhp_csrc")
MAKEFILE = "formhp_ds41_small.mk"
#: kind -> (library, the Makefile's name for it, the file it is compiled from, what its functions are called)
KINDS = {"cuda": ("libformhp_ds41_small", "DS_SO", "formhp_ds41_small.cu", "formhp_ds41_small_"), "sim": ("libformhp_ds41_small_sim", "DS_SIM_SO", "formhp_ds41_small_sim.cpp", "formhp_ds41_small_sim_")}
#: a compressed row, its key, how many of either's last values turn; tokens of one launch of the products
ROW, KEY, TURN, TOKENS = 512, 128, 64, 8
#: streams of a hyper-connection, and values a token that stand between its two launches
STREAMS, PART = 4, 4 * 25
#: values of a row the products and the norm take at the most, experts the choice does
WIDEST, EXPERTS = 8192, 512
#: how far a product may be off the torch form's, and how many of the rounded values may stand on the neighbouring step: a sum in another order falls on the other side of a tie now and then
APART, OTHER = 1e-5, 2e-3
_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.M)


class Dots(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("x", "w", "w2", "out")), *((n, ctypes.c_int32) for n in ("T", "R", "D", "ld")), ("scale", ctypes.c_float), ("half", ctypes.c_int32)]


class Squeeze(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("raw", "norm", "wk", "key_norm", "freq", "pos", "talk", "open_v", "open_g", "rows", "keys")),
                *((n, ctypes.c_int64) for n in ("open_step", "rows_step", "keys_step")), *((n, ctypes.c_int32) for n in ("T", "ratio", "held")), ("eps", ctypes.c_float)]


class Ask(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("q", "c", "s", "out")), *((n, ctypes.c_int32) for n in ("T", "heads", "half"))]


class Pick(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("s", "bias", "ids", "w")), *((n, ctypes.c_int32) for n in ("T", "E", "K")), ("scale", ctypes.c_float)]


class Choose(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("s", "bias", "tier", "slot", "row", "ids", "w", "ids32", "w32", "host", "host_w", "cpu", "cpu_w", "cold", "heat", "counts", "bound", "beyond")),
                *((n, ctypes.c_int32) for n in ("T", "E", "K", "on_host", "on_cpu", "early")), ("scale", ctypes.c_float)]


class Norm(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("x", "w", "out")), *((n, ctypes.c_int32) for n in ("T", "D", "half")), ("eps", ctypes.c_float)]


class Six(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("w", "x", "part")), *((n, ctypes.c_int32) for n in ("R", "D", "T"))]


class SixWide(ctypes.Structure):
    _fields_ = Six._fields_                                      # (its rows in fp16)


class Mix(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("h", "part", "gate", "out")), *((n, ctypes.c_int32) for n in ("T", "n", "D", "parts")), ("eps", ctypes.c_float)]


class Open(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("w", "out")), *((n, ctypes.c_int32) for n in ("R", "D"))]


class Fold(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("h", "fn", "part")), *((n, ctypes.c_int32) for n in ("T", "D"))]


class Settle(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("part", "scale", "base", "pre", "post", "comb")), *((n, ctypes.c_int32) for n in ("T", "D", "rounds")), *((n, ctypes.c_float) for n in ("eps", "floor"))]


#: tokens of a round one launch chooses for, and the numbers of experts it is compiled for
CHOICES, LISTS = 24, (384, 512)
#: what one launch of products can take besides up to eight tokens
WIDE = (16, 12)


def pieces(tokens: int, wide: Sequence[int] = ()) -> List[int]:
    """Tokens of each launch of :meth:`Small.dots`, one behind the other."""
    out = []
    while tokens:
        n = next((v for v in wide if tokens >= v), min(tokens, TOKENS))
        out.append(n)
        tokens -= n
    return out


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def sources(kind: str = "cuda", makefile: str = MAKEFILE, kinds: Any = KINDS) -> Tuple[str, ...]:
    """The Makefile, the file it compiles and what that includes of ours, however deep. (``makefile`` and ``kinds`` = another library's, laid out as this one's: deepseek_v41_exl3_rows.)"""
    found, todo = [makefile], [kinds[kind][2]]
    while todo:
        name = todo.pop()
        if name not in found:
            found.append(name)
            with open(os.path.join(CSRC, name), encoding="utf-8") as f:
                todo += [n for n in _INCLUDE.findall(f.read()) if os.path.exists(os.path.join(CSRC, n))]
    return tuple(found)


def library_path(kind: str = "cuda", makefile: str = MAKEFILE, kinds: Any = KINDS) -> str:
    folder = os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR", "") or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")
    h = hashlib.sha256()
    for n in sorted(sources(kind, makefile, kinds)):
        with open(os.path.join(CSRC, n), "rb") as f:
            text = f.read()
        h.update(f"{n} {len(text)}\n".encode() + text)
    return os.path.join(folder, f"{kinds[kind][0]}_{h.hexdigest()[:16]}.so")


def build_library(kind: str = "cuda", extra: str = "", makefile: str = MAKEFILE, kinds: Any = KINDS) -> str:
    """Made once a hash of its sources, one process at a time; -> its path (what ``flliper.srt.prebuild`` calls)."""
    so, (stem, var, _file, _names) = library_path(kind, makefile, kinds), kinds[kind]
    if os.path.exists(so) and not extra:
        return so
    os.makedirs(os.path.dirname(so), exist_ok=True)
    with open(os.path.join(os.path.dirname(so), f".{stem}.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(so) and not extra:
            return so
        nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
        if shutil.which("make") is None or (kind == "cuda" and nvcc is None):
            raise RuntimeError("make or nvcc not found")
        tmp = f"{so}.{os.getpid()}.tmp"
        r = subprocess.run(["make", "-C", CSRC, "-f", makefile, f"{var}={tmp}", *([f"NVCC={nvcc}"] if kind == "cuda" else []), *([f"{var[:2]}_EXTRA={extra}"] if extra else []), tmp], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"build failed: {(r.stdout + r.stderr)[-1500:]}")
        if extra:
            logger.info("%s", r.stdout + r.stderr)
        os.replace(tmp, so)
    return so


class Small:
    """The launches of one card (a test: of the host simulation, ``kind`` = "sim")."""

    #: matrices in fp16 are read as they lie; False = widened for every launch, as a check at the start has found other experts (:func:`_other_experts`)
    halves = True
    #: products of so many tokens go in one launch, too: those of :data:`WIDE` the start has found faster (deepseek_v41_choice.settle)
    wide: Tuple[int, ...] = ()

    def __init__(self, kind: str = "cuda"):
        self.lib, names = ctypes.CDLL(build_library(kind)), KINDS[kind][3]
        abi = getattr(self.lib, names + "abi")
        for i, (name, args) in enumerate((("dots", Dots), ("squeeze", Squeeze), ("ask", Ask), ("pick", Pick), ("norm", Norm), ("six", Six), ("mix", Mix), ("open_rows", Open), ("fold", Fold), ("settle", Settle), ("choose", Choose), ("six_wide", SixWide))):
            if abi(i) != ctypes.sizeof(args):
                raise RuntimeError(f"ABI drift: {name} has {abi(i)} bytes in the library, {ctypes.sizeof(args)} here")
            f = getattr(self.lib, names + name)
            f.argtypes, f.restype = [ctypes.POINTER(args), ctypes.c_void_p], ctypes.c_int
            setattr(self, "_" + name, f)

    @staticmethod
    def _go(f: Any, a: Any, like: torch.Tensor) -> None:
        code = f(ctypes.byref(a), torch.cuda.current_stream(like.device).cuda_stream if like.is_cuda else None)
        if code:
            raise RuntimeError(f"{MARK}: {'a kernel does not take its arguments' if code == -1 else f'a launch failed, CUDA error {code}'}")

    def dots(self, x: torch.Tensor, w: torch.Tensor, w2: Optional[torch.Tensor] = None, scale: float = 1.0) -> torch.Tensor:
        """``x @ w^T * scale`` fp32 [T, R] of the rows [T, D], or [T, 2 R] with the products of ``w2`` behind them; the matrices in fp32, or both in fp16, which is widened as it is read."""
        T, R, D_ = int(x.shape[0]), int(w.shape[0]), int(x.shape[1])
        if w.dtype == torch.float16 and not self.halves:
            w, w2 = w.float(), None if w2 is None else w2.float()
        if x.dtype != torch.float32 or w.dtype not in (torch.float32, torch.float16) or any(v is not None and (v.dtype != w.dtype or not v.is_contiguous()) for v in (w, w2)) or not x.is_contiguous() or int(w.shape[1]) != D_ or (w2 is not None and w2.shape != w.shape):
            raise ValueError(f"{MARK}: products of {tuple(x.shape)} {x.dtype} with {tuple(w.shape)} {w.dtype}")
        n, t = R * (1 if w2 is None else 2), 0
        out = torch.empty((T, n), dtype=torch.float32, device=x.device)
        for some in pieces(T, self.wide):
            self._go(self._dots, Dots(x.data_ptr() + 4 * t * D_, w.data_ptr(), None if w2 is None else w2.data_ptr(), out.data_ptr() + 4 * t * n, some, R, D_, n, float(scale), int(w.dtype == torch.float16)), x)
            t += some
        return out

    def squeeze(self, raw: torch.Tensor, norm: torch.Tensor, wk: torch.Tensor, key_norm: torch.Tensor, freq: torch.Tensor, pos: torch.Tensor, talk: Optional[torch.Tensor], open_: Any, rows: torch.Tensor,
                keys: torch.Tensor, eps: float) -> None:
        """The compressed rows of the tokens at ``pos`` [T], as many of their groups as they close, into ``rows`` and ``keys`` [n, bytes] (``talk`` int64 [T]: [conversations, n, bytes], a token's own). ``raw`` =
        :meth:`dots` of the tokens with the value matrix (and the gate's behind it); ``open_`` = the rings of the open groups' (values, gates) [held, 512] ([conversations, held, 512]), None = every token is a group."""
        T, ratio = int(raw.shape[0]), int(raw.shape[1]) // ROW
        step = lambda v: 0 if talk is None else int(v.stride(0)) * v.element_size()  # noqa: E731
        v, g = open_ or (None, None)
        self._go(self._squeeze, Squeeze(raw.data_ptr(), norm.data_ptr(), wk.data_ptr(), key_norm.data_ptr(), freq.data_ptr(), pos.data_ptr(), None if talk is None else talk.data_ptr(), None if v is None else v.data_ptr(),
                                        None if g is None else g.data_ptr(), rows.data_ptr(), keys.data_ptr(), 0 if v is None else step(v), step(rows), step(keys), T, ratio, 0 if v is None else int(v.shape[-2]), float(eps)), raw)

    def ask(self, q: torch.Tensor, turn: Tuple[torch.Tensor, torch.Tensor], heads: int) -> torch.Tensor:
        """fp16 [T, heads, 128]: ``quant_e2m1(rope.turn(q), 32, False)`` of the packed product's queries [T, heads x 128]."""
        T, (c, s) = int(q.shape[0]), (v.contiguous() for v in turn)
        q = q.contiguous()
        out = torch.empty((T, heads, KEY), dtype=torch.float16, device=q.device)
        self._go(self._ask, Ask(q.data_ptr(), c.data_ptr(), s.data_ptr(), out.data_ptr(), T, int(heads), int(q.dtype == torch.float16)), q)
        return out


    def scores(self, x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
        """:meth:`dots`, or None: rows it does not take."""
        if x.dtype != torch.float32 or w.dtype not in (torch.float32, torch.float16) or not (x.is_contiguous() and w.is_contiguous()) or int(x.shape[1]) % 4 or int(x.shape[1]) > WIDEST or (x.data_ptr() | w.data_ptr()) & 15:
            return None
        return self.dots(x, w)

    def pick(self, scores: torch.Tensor, bias: torch.Tensor, k: int, scale: float) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The ``k`` experts of ``scores`` fp32 [T, E] that are best by sqrt(softplus) + ``bias`` (int64 [T, k], the best first) and their weights without it; None = more than it takes."""
        T, E = int(scores.shape[0]), int(scores.shape[1])
        if not k <= E <= EXPERTS or k > 32 or scores.dtype != torch.float32 or bias.dtype != torch.float32:
            return None
        scores, bias = scores.contiguous(), bias.contiguous()
        ids, w = torch.empty((T, k), dtype=torch.int64, device=scores.device), torch.empty((T, k), dtype=torch.float32, device=scores.device)
        self._go(self._pick, Pick(scores.data_ptr(), bias.data_ptr(), ids.data_ptr(), w.data_ptr(), T, E, int(k), float(scale)), scores)
        return ids, w

    def choose(self, scores: torch.Tensor, bias: torch.Tensor, k: int, scale: float, at: Any) -> Optional[Tuple[torch.Tensor, ...]]:
        """:meth:`pick` and the window's preparation (layers/moe/formhp_window_prep.window_prep) in one launch: (ids int64, w; ids int32, w, the processor's rows and weights, this card's places and weights), all [T, k]. ``at`` =
        the window's tables and counters (formhp_window_prep.Tables). None = more than it takes, nothing was launched."""
        T, E = int(scores.shape[0]), int(scores.shape[1])
        if T > CHOICES or E not in LISTS or not 0 < k <= 32 or scores.dtype != torch.float32 or bias.dtype != torch.float32 or not all(v.is_contiguous() for v in (scores, bias, at.tier, at.slot, at.row)):
            return None
        dev, p = scores.device, lambda v: None if v is None else v.data_ptr()  # noqa: E731
        ids, ids32, cpu, host = (torch.empty((T, k), dtype=d, device=dev) for d in (torch.int64, torch.int32, torch.int32, torch.int32))
        w, w32, cpu_w, host_w = (torch.empty((T, k), dtype=torch.float32, device=dev) for _ in range(4))
        self._go(self._choose, Choose(p(scores), p(bias), p(at.tier), p(at.slot), p(at.row), p(ids), p(w), p(ids32), p(w32), p(host), p(host_w), p(cpu), p(cpu_w), p(at.cold), p(at.heat), p(at.counts), p(at.bound), p(at.beyond),
                                      T, E, int(k), int(at.on_host), int(at.on_cpu), int(self.early and self.overlaps(dev)), float(scale)), scores)
        return ids, w, ids32, w32, cpu, cpu_w, host, host_w

    #: may :meth:`choose` begin while the products end, where the card can do that? (deepseek_v41_choice.settle, for its recorded rounds)
    early = True

    @staticmethod
    def overlaps(device: Any) -> bool:
        """May a launch begin while the one ahead of it ends (compute capability 9.0 and up)?"""
        return torch.device(device).type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9

    def mixes(self, h: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, rounds: int, eps: float, floor: float, part: torch.Tensor, out: Tuple[torch.Tensor, ...]) -> bool:
        """A hyper-connection's (read weights [T, 4], write weights [T, 4], mixing matrix [T, 4, 4]) of the flat streams ``h`` fp32 [T, 4 D] into ``out``; ``part`` = room for :data:`PART` values a token. False = not what
        they take, nothing was launched."""
        T, wide = int(h.shape[0]), int(h.shape[1])
        if not self.folds(h, fn) or part.numel() < PART * T or any(not v.is_contiguous() or v.dtype != torch.float32 for v in (scale, base, part, *out)):
            return False
        for a in range(0, T, TOKENS):
            t = min(TOKENS, T - a)
            self._go(self._fold, Fold(h[a:].data_ptr(), fn.data_ptr(), part.data_ptr(), t, wide // STREAMS), h)
            self._go(self._settle, Settle(part.data_ptr(), scale.data_ptr(), base.data_ptr(), *(v[a:].data_ptr() for v in out), t, wide // STREAMS, int(rounds), float(eps), float(floor)), h)
        return True

    @staticmethod
    def folds(h: torch.Tensor, fn: torch.Tensor) -> bool:
        """Are these a round's streams and a hyper-connection's rows as the kernels want them?"""
        wide = int(h.shape[1])
        return 0 < int(h.shape[0]) <= 3 * TOKENS and wide % (4 * STREAMS) == 0 and tuple(fn.shape) == (STREAMS * (STREAMS + 2), wide) and all(v.dtype == torch.float32 and v.is_contiguous() and not v.data_ptr() & 15 for v in (h, fn))

    def norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> Optional[torch.Tensor]:
        """``rms(x) * weight`` fp16 of rows [T, D] in fp32 or fp16; None = rows it does not take."""
        T, d = int(x.shape[0]), int(x.shape[1])
        if x.dtype not in (torch.float32, torch.float16) or weight.dtype != torch.float32 or d % 4 or d > WIDEST or not (x.is_contiguous() and weight.is_contiguous()) or (x.data_ptr() | weight.data_ptr()) & 15:
            return None
        out = torch.empty((T, d), dtype=torch.float16, device=x.device)
        self._go(self._norm, Norm(x.data_ptr(), weight.data_ptr(), out.data_ptr(), T, d, int(x.dtype == torch.float16), float(eps)), x)
        return out


#: products of 1 024 x 1 024 in front of a clock's first reading, some 30 us each on a 5090, and how many of them at the most: a card has room for some thousand launches, behind that the host waits with the next one
AHEAD, AHEAD_MOST = 64, 512
#: the numbers :func:`held` adds up in one launch
HELD = 2 ** 30


def held(device: Any) -> Callable[[], Any]:
    """A call that keeps the card busy with ONE launch: the sum of a number that is read :data:`HELD` times. The host is through with it in some 10 us whatever the card needs, and it takes 8 bytes. In fp64, of which a GeForce has
    one adder for 64 of fp32: by the adders alone 1.3 ms on a 5090, 4 on a 3080, 0.3 on a V100. (In the number's own type: another one would be made out of all of them, 8 GiB.)"""
    return torch.zeros((1,), dtype=torch.float64, device=device).expand(HELD).sum


def card_times(ways: Sequence[Callable[[], Any]], device: Any, turns: int = 3, ahead: Optional[Callable[[], Any]] = None) -> List[float]:
    """us each of ``ways`` (calls that launch) takes the card, the middle one of ``turns`` in turn (its clock moves). The card has other work in front of each of them, so the host is through with the launches before the card
    comes to the first. Without it the card waits for the host between two launches, and the clock reads the host: 43 us for a product of 9, and a kernel that is called with eight matrices three times as long as one that
    is called with their table. In a recording nobody waits for the host. If the first mark has been passed when the host is through, there was too little work: twice as much, again.
    ``ahead``: a call that launches such work, for a card where nobody multiplies through cuBLAS (its memory would be nobody's there); once, and as often as it needs.
    WORK THAT THE HOST NEEDS LONGER FOR THAN THE CARD never puts the card behind, however much of it there is (the five launches of a layer's experts: no card had a time). Behind :data:`AHEAD_MOST` of them the
    card is :func:`held` instead."""
    n = 1
    if ahead is None:
        work, n = torch.zeros((1024, 1024), dtype=torch.float32, device=device), AHEAD
        ahead = functools.partial(torch.mm, work, work, out=torch.empty_like(work))
    marks: List[List[Tuple[Any, Any]]] = [[] for _ in ways]
    last = False
    for _ in range(turns):
        for way, got in zip(ways, marks):
            while True:
                a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for _ in range(n):
                    ahead()
                a.record()
                way()
                e.record()
                early = a.query()
                torch.cuda.synchronize(device)               # (what is launched next does not wait behind this)
                if not early:
                    got.append((a, e))
                    break
                n *= 2
                if n > AHEAD_MOST and last:
                    raise RuntimeError(f"the card is through with {n // 2} pieces of other work before the host is with its launches: no time can be read")
                if n > AHEAD_MOST:
                    ahead, n, last = held(device), 1, True
    return [sorted(a.elapsed_time(e) * 1e3 for a, e in got)[turns // 2] for got in marks]


def fits(t: Any) -> str:
    """"" or why the kernels are not this model's."""
    c = t.cfg
    if c.rope_dim != TURN or c.index_dim != KEY or c.head_dim != ROW or c.hidden % 4 or c.hidden > 8192 or any(c.ratios[s] not in (1, 2) for s in c.kv_sources):
        return f"it is written for compressed rows of {ROW} values and keys of {KEY}, {TURN} of either turned, and groups of one or two tokens"
    return ""


#: the matrices :meth:`Small.dots` multiplies by: they stand in the checkpoint's fp16 on the card, and only what has another kernel for them widens them, at every use
HALVES = (".ffn.gate.weight", ".compressor.wkv.weight", ".compressor.wgate.weight", ".indexer.weights_proj.weight")
ENV_HALVES = "FLLIPER_DS41_MATRICES_16"


def stays_half(name: str, dtype: torch.dtype) -> bool:
    """Is this tensor of the checkpoint left in fp16 (deepseek_v41_server.stands_wide)? ``FLLIPER_DS41_MATRICES_16`` = 1 (default) | 0: widened once, as before."""
    return dtype == torch.float16 and name.endswith(HALVES) and os.environ.get(ENV_HALVES, "1").strip().lower() not in ("0", "false", "off", "no")


def _other_experts(k: Small, t: Any) -> str:
    """"" or the block whose router chooses otherwise by its matrix in fp16 than by the same one widened: made-up rows, every block's own matrix and bias. (The widening is exact, so the scores have to be the same bits.)"""
    c, g = t.cfg, torch.Generator("cpu").manual_seed(2)
    for l in range(c.layers):
        p = f"layers.{l}.ffn.gate."
        w = t.raw(p + "weight")
        if w.dtype != torch.float16:
            continue
        x = torch.randn((TOKENS, int(w.shape[1])), generator=g, dtype=torch.float32, device="cpu").to(w.device)
        a, b, bias = k.dots(x, w), k.dots(x, w.float()), t.get(p + "bias")
        if not torch.equal(a, b) or not torch.equal(*(k.pick(s, bias, c.top_k, c.route_scale)[0] for s in (a, b))):
            return f"block {l}'s router scores and chooses otherwise by its matrix in 16 bits"
    return ""


def _weights(t: Any) -> str:
    """"" or which of the model's own weights the kernels do not take: a round is recorded behind this, and a refusal there would end the start."""
    c, H = t.cfg, t.cfg.hidden
    for s in c.kv_sources:
        p = f"layers.{s}.attn."
        want = {"compressor.wkv": (ROW, H), **({"compressor.wgate": (ROW, H)} if c.ratios[s] > 1 else {}), "compressor.norm": (ROW,), "indexer.wk": (KEY, ROW), "indexer.k_norm": (KEY,)}
        for name, shape in want.items():
            if (why := _unfit((t.raw if name.startswith("compressor.w") else t.get)(f"{p}{name}.weight"), shape, name.startswith("compressor.w"))):
                return f"{p}{name}.weight {why}"
    for l in c.index_sources:
        if (why := _unfit(t.raw(f"layers.{l}.attn.indexer.weights_proj.weight"), (c.index_heads, H), True)):
            return f"layers.{l}.attn.indexer.weights_proj.weight {why}"
    return ""


def _unfit(w: torch.Tensor, shape: Tuple[int, ...], half: bool = False) -> str:
    if tuple(w.shape) != shape or not (w.dtype == torch.float32 or half and w.dtype == torch.float16) or not w.is_contiguous() or w.data_ptr() & 15:
        return f"is {tuple(w.shape)} {w.dtype}{'' if w.is_contiguous() else ', not in one piece'}, not {shape} in fp32"
    return ""


def _off(got: torch.Tensor, want: torch.Tensor) -> float:
    far = float((got.float() - want.float()).norm() / want.float().norm())
    return far if far == far else float("inf")


def _wrong(k: Small, hidden: int, freq: torch.Tensor, eps: float, device: torch.device) -> str:
    """"" or why not: made-up tokens of two conversations against the torch forms, part by part."""
    g = torch.Generator("cpu").manual_seed(1)
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(device)  # noqa: E731
    rope = type("Turn", (), {"dim": TURN})()
    T, held, n = 5, 14, 64
    x, wv, wg, norm, wk, kn = made(T, hidden), made(ROW, hidden) * 0.02, made(ROW, hidden) * 0.02, 1 + 0.1 * made(ROW), made(KEY, ROW) * 0.05, 1 + 0.1 * made(KEY)
    raw = k.dots(x, wv, wg)
    if not _off(raw, torch.cat([x @ wv.T, x @ wg.T], -1)) <= APART:
        return "its products are not the torch form's"
    for ratio in (2, 1):
        pos, talk = torch.tensor([40, 41, 42, 43, 44], device=device), torch.tensor([1, 1, 1, 0, 0], device=device)          # (43 stands behind 42 of the other conversation: its group's first token is its own one's)
        v, gate = made(2, held, ROW), made(2, held, ROW)
        rows, keys = (torch.zeros((2, n, w), dtype=torch.uint8, device=device) for w in (D.row_bytes(ROW), KEY))
        a = raw if ratio == 2 else raw[:, :ROW].contiguous()
        was = v.clone(), gate.clone()
        k.squeeze(a, norm, wk, kn, freq, pos, talk, (v, gate) if ratio == 2 else None, rows, keys, eps)
        want_rows, want_keys = torch.zeros_like(rows), torch.zeros_like(keys)
        for t in range(T):
            p, who = int(pos[t]), int(talk[t])
            if ratio == 2:
                was[0][who, p % held], was[1][who, p % held] = a[t, :ROW], a[t, ROW:]
            if (p + 1) % ratio:
                continue
            both = [(p - 1) % held, p % held]
            lat = a[t, :ROW] if ratio == 1 else (was[0][who, both] * was[1][who, both].softmax(0)).sum(0)
            lat = D.rms(lat[None], norm, eps)
            angle = float(p + 1 - ratio) * freq[None]
            cs = angle.cos(), angle.sin()
            want_rows[who, p // ratio] = D.pack_rows(D.Rope.turn(rope, lat, cs))[0]
            want_keys[who, p // ratio] = D.quant_e2m1(D.Rope.turn(rope, D.rms(lat @ wk.T, kn, eps), cs), 32, False).to(D.KEY_DTYPE).view(torch.uint8)[0]
        if ratio == 2 and not (torch.equal(v, was[0]) and torch.equal(gate, was[1])):
            return "it leaves something else in the open groups"
        if not torch.equal((rows != 0).any(-1), (want_rows != 0).any(-1)):
            return "it writes other rows"
        at = (want_rows != 0).any(-1)
        for what, got, want in (("rows", D.unpack_rows(rows[at]), D.unpack_rows(want_rows[at])), ("keys", keys[at].view(D.KEY_DTYPE).float(), want_keys[at].view(D.KEY_DTYPE).float())):
            other = float((got != want).float().mean())
            if not (other <= OTHER and _off(got, want) <= 2e-2):
                return f"{100 * other:.2f} % of its {what}' values are others at {ratio} token(s) a row"
    q, angle = made(T, 32 * KEY), made(T, TURN // 2)
    cs = angle.cos(), angle.sin()
    want = D.quant_e2m1(D.Rope.turn(rope, q.unflatten(-1, (32, KEY)), cs), 32, False).half()
    for name, given in (("fp32", q), ("fp16", q.half())):
        got = k.ask(given, cs, 32)
        if not float((got != want).float().mean()) <= (OTHER if name == "fp32" else 10 * OTHER):
            return f"its queries from {name} are not the torch form's"
    s, bias = made(T, 384) * 4, made(384) * 0.1
    p = torch.nn.functional.softplus(s).sqrt()
    want = (p + bias).topk(6, -1).indices
    ids, w = k.pick(s, bias, 6, 1.5)
    weights = p.gather(1, want)
    if not torch.equal(ids, want) or not _off(w, weights / (weights.sum(-1, keepdim=True) + 1e-20) * 1.5) <= APART:
        return "it chooses other experts"
    if not _off(k.scores(x, wv), x @ wv.T) <= APART:
        return "its scores are not the torch form's"
    c = type("C", (), {"hc": STREAMS, "hc_iters": 3, "hc_eps": eps})()
    for t in (1, T, TOKENS):
        h, fn, scale, base = made(t, STREAMS * hidden), made(STREAMS * (STREAMS + 2), STREAMS * hidden), made(3), made(STREAMS * (STREAMS + 2))
        out = tuple(torch.empty(s, dtype=torch.float32, device=device) for s in ((t, STREAMS), (t, STREAMS), (t, STREAMS, STREAMS)))
        if not k.mixes(h, fn, scale, base, 3, eps, eps, torch.empty(PART * t, dtype=torch.float32, device=device), out):
            return "it does not take a hyper-connection's streams"
        want = D.V41Text.balance(type("T", (), {"cfg": c})(), (h @ fn.T) * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps), scale, base)
        if not all(_off(a, b) <= 1e-3 for a, b in zip(out, want)):
            return f"its hyper-connections' coefficients of {t} token(s) are not the torch form's"
    narrow, by = made(T, 1280), 1 + 0.1 * made(1280)
    for given in (narrow, narrow.half()):
        if not _off(k.norm(given, by, eps), D.rms(given, by, eps)) <= 1e-3:
            return "its norm is not the torch form's"
    return ""


def of(t: Any) -> Optional[Small]:
    """For the rounds of the text ``t``; None = as torch wrote it. Never inside a recording. The router and the norm take them wherever they are asked for (``deepseek_v41_kernels.SMALL``), the drafter's blocks too."""
    from flliper.srt.models import deepseek_v41_kernels as K

    K.SMALL = None
    if t.device.type != "cuda":
        return None
    without = "A round's compression and queries go through torch, some 700 launches, and its router through Triton, as before"
    if not on():
        logger.info("%s off (%s=0). %s", MARK, ENV, without)
        return None
    t0, k = time.perf_counter(), None
    try:
        why = fits(t) or _weights(t)
        if not why:
            k = Small()
            why = _wrong(k, t.cfg.hidden, t.rope[True].freq, t.cfg.eps, t.device)
            other = "" if why else _other_experts(k, t)
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster kernel: said, and torch goes on
        why = f"{type(exc).__name__}: {str(exc).strip()[:600]}"
    if why:
        logger.error("%s NOT IN USE: %s. %s", MARK, why, without)
        return None
    if other:
        k.halves = False
        logger.error("%s: %s. Matrices in 16 bits are widened for every launch (%s=0: once, for good)", MARK, other, ENV_HALVES)
    logger.info("%s right after %.1f s: a compressed row in two launches, a search's queries in two, the router's matrix read once a round%s (%s=0: as before)", MARK, time.perf_counter() - t0,
                "" if other or not any(t.raw(f"layers.{l}.ffn.gate.weight").dtype == torch.float16 for l in range(t.cfg.layers)) else f", in the checkpoint's 16 bits, and every block chooses the same experts ({ENV_HALVES}=0: in 32)", ENV)
    K.SMALL = k
    return k
