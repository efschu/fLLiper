# SPDX-License-Identifier: Apache-2.0
"""Which compressed rows a token of DeepSeek-V4.1 reads: the search of the blocks that pick (2, 8, 14, 20, 24, 28, 32, 36), for a prompt's pieces and for a recorded round.

WHAT THE MODEL ASKS (inference/model.py of the checkpoint, MIT, ``Indexer`` and ``select_candidate_blocks``). A row's score = sum over 32 heads of weight x relu(query . key); a token picks the 512 best
of the rows it can see. Blocks 2 to 20 look at EVERY row. Block 20 names the 2 048 best blocks of 8 neighbouring rows by their best row, the newest one always among them, and the blocks 24 to 36 pick among
those 16 384 alone.

WHAT IT COST. Every score of every head was written down, [tokens, 32, rows] in fp32, passed over by the relu and read again; and the blocks behind 20 scored every row and threw all but the candidates
away. The attention of a prompt piece grew by 0.035 ms a thousand rows, layer and thousand tokens of context (415 ms of a piece of 7 768 tokens at 80 000), a round scored the whole width of
its recording, 6.8 million rows a token from 262 144 tokens of context on.

WHAT IS DONE HERE. (1) One launch scores: the heads' products stay in the program's registers, only the sums are written, and a tile no token can see is not computed. (2) Behind block 20 only the
candidates' rows are scored, a table of row numbers a token; it has the same length at every width, so a recording takes it. (3) A prompt's pick reads a token's scores once instead of several times
(:func:`best`). (4) A prompt's scores come from the FP4 tensor cores of a 5090 (``deepseek_v41_index_fp4``), for the blocks that look at every row.

THE SAME ROWS. A tie at the last place goes to the lower row number: that is what ``topk`` does on a card (aten/native/cuda/TensorTopK.cu, both of its paths: what is above the k-th value in the order of the
input, then the equal ones in that order). The candidates stand in ascending order here, so the same rule picks the same row. The heads' products are sums of 4-bit values times powers of two, fp32 holds them
as they are in whatever order they are added; the weighted sum of the 32 rounds in its last bit by the order, as the prompt's and the round's sums always did against each other. Two rows whose scores agree to
that bit at the 512th place are the one thing that can come out the other way.

``FLLIPER_DS41_SEARCH=0`` = as before (a prompt piece asks at every block, also through the switch file; a round when it is recorded). ``FLLIPER_DS41_TOPK=0`` = every pick is torch's ``topk``,
``FLLIPER_DS41_SEARCH_FP4=0`` = every score comes from the Triton launch.

Third-party projects: ExLlamaV3 1.7.5 (MIT, turboderp), modules/attention_fn/dsa_triton.py ``_dsa_indexer_kernel`` and ``_dsa_indexer_fewq_kernel`` -- taken over: tiles of tokens x rows with the heads one after
the other in the loop, a head's products through the tensor cores, relu, weight and sum in place, tiles behind the last visible row left out; the heads as the product's rows where every token has rows of its
own. Ours: the keys come out of this model's fp8 table, how far a token sees is read on the card (a recording's position is a tensor), the candidates. SGLang 38944 (Apache-2.0) scores the candidates alone,
too, through a DeepGEMM kernel that does not exist for a 5090; the idea, no code. Basalt v0.10.0 (MIT) kernels/attn_index_score.cuh: the same split in CUDA for keys of 4 bits, taken over for prompts (``deepseek_v41_index_fp4``). The pick: this
tree's jit_kernel/csrc/elementwise/fast_topk.cuh (SGLang's, Apache-2.0; the sample after Liu et al. 2026, arXiv 2609.08450). ``dsa_topk`` of ExLlamaV3's extension (MIT) and Basalt's attn_index_topk.cuh
(MIT) read every score twice, not taken."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)
MARK, ENV, TOPK_ENV = "DS41-TOPK", "FLLIPER_DS41_SEARCH", "FLLIPER_DS41_TOPK"
#: tokens, rows of one tile and warps: a prompt's (ExLlamaV3's own), a round's (its tokens are six at the most; a product through the tensor cores wants 16). For the 5090 Triton and ptxas make of them
#: 49 KiB of shared memory and 254 registers with 40 bytes spilled once, and 37 KiB, 156 and none
TILE, TILE_ROUND = (64, 128, 8), (16, 128, 4)
#: what the tensor cores read: a query's 4-bit values times a power of two, which this holds as they are (the packed product they come from writes fp16 itself), and the keys' fp8
HALF = torch.float16


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


#: a token's scores from which on fast_topk.cuh picks (below, torch's ``topk``), and from which on it takes the candidates by a sample and one scan. The 5090 for 2 048 tokens x 512 picks, ms, torch / two scans /
#: sample: 4 096 scores 0.12 / 0.12 / 0.13, 8 192 0.18 / 0.13 / 0.14, 16 384 0.61 / 0.19 / 0.19, 32 768 1.03 / 0.27 / 0.25; 64 tokens x 524 288 0.60 / 0.22 / 0.13
TOPK_FROM, SAMPLED_FROM = 8192, 16384
#: what the kernel is compiled for
TOPK_OF = (512, 2048)
#: a prompt's piece has more tokens than this, a round at the most so many (deepseek_v41_server.ROUND_ROWS). A round's picks are torch's but for those :func:`settle` has found the kernel faster at (it was said to take 94 to 122 us for six rows and torch 60 to 78: read by a clock on an empty
#: card, which waits for the host between the launches)
PROMPT = 24
#: (tokens, scores a token, how many of them, does a token see only the first ones) -> True: a round's picks by the kernel
ROUNDS: Dict[Tuple[int, int, int, bool], bool] = {}
ROUNDS_ENV = "FLLIPER_DS41_TOPK_ROUNDS"
#: rows from which on a prompt's scores come from the FP4 tensor cores. The 5090, ps a token and row, fp16 / FP4: 16 384 rows 42 / 37, 44 000 45 / 25, 178 500 46 / 21, 524 288 45 / 20 (128 blocks a tile of tokens;
#: since then the launch takes fewer where there are many tokens, not timed)
FP4_FROM = 8192
#: two sums of a token's 32 heads in another order are nearer to each other than this, as a part of its best score
APART = 2e-6
#: scores a token from which on a prompt's pick is held against torch's once at every doubling of them, for its last token (:func:`_look`)
LOOK_FROM = 16384

_KERNELS = None
_LOCK = threading.Lock()


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        from flliper.srt.models import deepseek_v41_index_kernels as k

        _KERNELS = k
    return _KERNELS


def scored(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, seen: torch.Tensor, tile: Optional[Tuple[int, int, int]] = None, talk: Optional[torch.Tensor] = None) -> torch.Tensor:
    """fp32 [T, n]: ``sum_h w[t, h] relu(q[t, h] . keys[r])`` of the rows ``r`` < ``seen`` [T], -inf behind them. ``q`` [T, H, D], ``w`` fp32 [T, H], ``keys`` fp8 e5m2 [n, D].

    ``talk`` int64 [T] = which conversation a token is of: ``keys`` [conversations, n, D] then, however far from one to the next; what lies there of one without a token here is not touched."""
    T, H, D, n = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(keys.shape[-2])
    if talk is not None:
        BM, BN, warps = TILE_ROUND
        out, q, w, seen, talk = torch.empty((T, n), dtype=torch.float32, device=q.device), q.to(HALF).contiguous(), w.contiguous(), seen.contiguous(), talk.contiguous()
        for a in range(0, T, BM):                                # (a program holds all tokens of its launch)
            e = min(T, a + BM)
            _kernels().every_of[(int(keys.shape[0]), -(-n // BN))](q[a:e], w[a:e], keys[0].view(torch.uint8), seen[a:e], talk[a:e], out[a:e], e - a, n, _step(keys), H=H, D=D, BM=BM, BN=BN, num_warps=warps, num_stages=2)
        return out
    BM, BN, warps = tile or (TILE_ROUND if T <= 16 else TILE)
    out = torch.empty((T, n), dtype=torch.float32, device=q.device)
    _kernels().every[(-(-T // BM), -(-n // BN))](q.to(HALF).contiguous(), w.contiguous(), keys.view(torch.uint8), seen.contiguous(), out, T, n, H=H, D=D, BM=BM, BN=BN,
                                                 num_warps=warps, num_stages=2)
    return out


def _step(keys: torch.Tensor) -> int:
    """Bytes from one conversation's keys to the next one's."""
    return int(keys.stride(0)) * keys.element_size()


def scored_among(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, seen: torch.Tensor, blocks: torch.Tensor, size: int, talk: Optional[torch.Tensor] = None) -> torch.Tensor:
    """fp32 [T, C x ``size``]: the scores of every token's own ``blocks`` int32 [T, C] of ``size`` neighbouring rows, -inf where the token does not see the row. ``talk``: as in :func:`scored`."""
    T, H, D, C = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(blocks.shape[1])
    BB = max(1, 128 // size)
    out = torch.empty((T, C * size), dtype=torch.float32, device=q.device)
    if talk is not None:
        _kernels().among_of[(T, -(-C // BB))](q.to(HALF).contiguous(), w.contiguous(), keys[0].view(torch.uint8), seen.contiguous(), talk.contiguous(), blocks.contiguous(), out, C, _step(keys), H=H, D=D,
                                              B=size, BB=BB, BH=32 if H > 16 else 16, num_warps=4, num_stages=2)
        return out
    _kernels().among[(T, -(-C // BB))](q.to(HALF).contiguous(), w.contiguous(), keys.view(torch.uint8), seen.contiguous(), blocks.contiguous(), out, C, H=H, D=D, B=size, BB=BB,
                                       BH=32 if H > 16 else 16, num_warps=4, num_stages=2)
    return out


# -- the torch forms (the CPU, and what the kernels are held against)
def _each_its_own(f: Callable[[torch.Tensor], torch.Tensor], talk: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """``f`` of every conversation's keys, a token's row from its own one's. (It reads the keys of all of them: they have memory.)"""
    return torch.stack([f(k) for k in keys.unbind(0)])[talk, torch.arange(int(talk.shape[0]), device=talk.device)]


def scored_torch(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, seen: torch.Tensor, talk: Optional[torch.Tensor] = None) -> torch.Tensor:
    if talk is not None:
        return _each_its_own(lambda k: scored_torch(q, w, k, seen), talk, keys)
    s = torch.einsum("sht,sh->st", (q @ keys.float().T).relu_(), w)
    return s.masked_fill_(torch.arange(int(keys.shape[0]), device=q.device)[None] >= seen[:, None], -torch.inf)


def scored_among_torch(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, seen: torch.Tensor, blocks: torch.Tensor, size: int, talk: Optional[torch.Tensor] = None) -> torch.Tensor:
    if talk is not None:
        return _each_its_own(lambda k: scored_among_torch(q, w, k, seen, blocks, size), talk, keys)
    at = rows_of(blocks, size)
    k = keys.view(torch.uint8).index_select(0, at.flatten().clamp_max(int(keys.shape[0]) - 1)).view(keys.dtype).float().unflatten(0, at.shape)
    return torch.einsum("sht,sh->st", (q @ k.transpose(1, 2)).relu_(), w).masked_fill_(at >= seen[:, None], -torch.inf)


def rows_of(blocks: torch.Tensor, size: int) -> torch.Tensor:
    """int64 [T, C x size]: the numbers of the rows in ``blocks``, a block's one behind the other."""
    return (blocks.to(torch.int64)[..., None] * size + torch.arange(size, device=blocks.device)).flatten(1)


def candidates(s: torch.Tensor, seen: torch.Tensor, blocks: int, size: int, fused: bool = False) -> torch.Tensor:
    """int32 [T, ``blocks``], ascending: the blocks of ``size`` rows with the best row by the scores ``s`` [T, n], the one of the newest visible row always among them. Where a token sees fewer blocks, the
    places left over name blocks it does not see: none of their rows can be picked."""
    b = F.pad(s, (0, -int(s.shape[1]) % size), value=-torch.inf).unflatten(-1, (-1, size)).amax(-1)
    b = torch.where(torch.arange(int(b.shape[1]), device=s.device)[None] == (seen[:, None] - 1) // size, torch.inf, b)
    return best(b, None, blocks, fused)[0].sort(-1).values.to(torch.int32)


# -- the pick
class Kernel:
    """A kernel on one card that another way can stand in for: brought beside the start, asked for made-up input before its first use, given up for good and out loud when it cannot be had or answers wrong."""

    def __init__(self, mark: str, build: Callable[[torch.device], None], wrong: Callable[[torch.device], str], instead: str) -> None:
        self.mark, self.build, self.wrong, self.instead = mark, build, wrong, instead
        self.off: str = ""                                  # why the other way serves
        self.ready: bool = False
        self.thread: Optional[threading.Thread] = None

    def give_up(self, why: str) -> None:
        if not self.off:
            self.off = why
            logger.error("%s OFF: %s. From here on: %s", self.mark, why, self.instead)

    def run(self, f: Callable[[], torch.Tensor]) -> Optional[torch.Tensor]:
        """What the launch ``f`` () gives, or None: it failed, which is said, the kernel is given up for good and the caller goes the other way at once -- a prompt that is read again for the error would meet the
        same one. No room on the card is not the kernel's fault and goes through to who gives room."""
        if self.off:
            return None
        try:
            return f()
        except torch.OutOfMemoryError:
            raise
        except Exception as e:  # noqa: BLE001
            from flliper.srt.utils.cuda_tolerated import clear_last_error

            clear_last_error()                              # (torch asks for it behind its next launch and would end with it)
            self.give_up(f"a launch failed in operation ({type(e).__name__}: {str(e).strip()[-400:]})")
            return None

    def _bring(self, device: torch.device) -> None:
        try:
            t0 = time.perf_counter()
            with torch.cuda.device(device):
                self.build(device)
            logger.info("%s built or found after %.1f s", self.mark, time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001 -- said, and the other way serves
            self.give_up(f"the kernel cannot be had ({type(e).__name__}: {str(e).strip()[-600:]})")

    def prepare(self, device: torch.device, wait: bool = False) -> None:
        """The thread runs a compiler (once a version of the source) and a dlopen, nothing on the card."""
        if self.thread is None:
            self.thread = threading.Thread(target=self._bring, args=(device,), name=f"{self.mark.lower()}-build", daemon=True)
            self.thread.start()
        if wait:
            self.thread.join()

    def serves(self, device: torch.device) -> bool:
        if not (self.off or self.ready):
            self.prepare(device)
            if self.thread.is_alive():                      # (the other way serves as long as it is being compiled)
                return False
            if not self.off:
                try:
                    why = self.wrong(device)
                except Exception as e:  # noqa: BLE001
                    why = f"{type(e).__name__}: {str(e).strip()[-400:]}"
                if why:
                    self.give_up(f"the check on made-up input: {why}")
                self.ready = not why
        return not self.off


def _number(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else int(device.index)


_TOPK: Dict[int, Kernel] = {}
_FP4: Dict[int, Kernel] = {}


def topk_on() -> bool:
    return os.environ.get(TOPK_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _build(device: torch.device) -> None:
    from flliper.kernels.ops.elementwise.fast_topk import _jit_fast_topk_module

    for k in TOPK_OF:
        _jit_fast_topk_module(k, True)


def _topk_of(device: torch.device) -> Optional[Kernel]:
    """The kernel of the picks on this card; None = switched off, or no card it was timed on."""
    if not topk_on() or device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    return _TOPK.setdefault(_number(device), Kernel(MARK, _build, _wrong, "torch's topk picks, the answers are the same and a long prompt takes longer"))


def _fp4_of(device: torch.device) -> Optional[Kernel]:
    """The kernel of the scores on this card; None = switched off, or a card without FP4 tensor cores."""
    from flliper.srt.models import deepseek_v41_index_fp4 as P

    if not P.on() or device.type != "cuda" or not P.served(device):
        return None
    return _FP4.setdefault(_number(device), Kernel(P.MARK, P.ready, P.wrong, "the Triton launch scores, the answers are as good and a long prompt takes longer"))


def _each(device: torch.device) -> List[Kernel]:
    return [k for k in (_topk_of(torch.device(device)), _fp4_of(torch.device(device))) if k is not None]


def prepare(device: torch.device, wait: bool = False) -> None:
    """Beside the start: what a prompt's search is made of is built and loaded."""
    for k in _each(device):
        k.prepare(device, wait)


def warm(device: torch.device) -> None:
    """At the start's end: it answers for made-up input if it is there by then, else at the first prompt that is long enough."""
    for k in _each(device):
        k.serves(device)


def _kernel(s: torch.Tensor, seen: Optional[torch.Tensor], k: int, sampled_from: int) -> torch.Tensor:
    """int64 [T, k]: fast_topk.cuh's picks among a token's first ``seen`` scores (None = all of them); where there are fewer than ``k``, the last place of the row, which the token does not see, stands for none."""
    from flliper.kernels.ops.elementwise.fast_topk import fast_topk

    T, n = int(s.shape[0]), int(s.shape[1])
    of = torch.full((T,), n, dtype=torch.int32, device=s.device) if seen is None else seen.to(torch.int32)
    got = fast_topk(s, of, k, first_of_equal=True, sampled_from=sampled_from)
    return (got if seen is None else got.masked_fill_(got < 0, n - 1)).to(torch.int64)


def _same(s: torch.Tensor, seen: Optional[torch.Tensor], got: torch.Tensor, want: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(tokens whose rows are others, tokens whose picked scores are others) of two picks; places a token does not see count as none."""
    a, b = (p.sort(-1).values for p in (got, want))
    if seen is not None:
        a, b = (torch.where(p < seen[:, None], p, -1) for p in (a, b))
    of = lambda p: s.gather(1, p.clamp_min(0)).masked_fill(p < 0, -torch.inf).sort(-1).values  # noqa: E731
    return (a != b).any(-1).sum(), (of(a) != of(b)).any(-1).sum()


def _wrong(device: torch.device, select=None) -> str:
    """"" or why not: made-up scores of every kind, both widths of a pick, with and without the sample, against torch's ``topk``."""
    t0, g, cases = time.perf_counter(), torch.Generator("cpu").manual_seed(1228), 0
    plain = dict(dtype=torch.float32, device="cpu")         # (said at every tensor: while the server loads a model torch's default is the model's own type, bfloat16)
    for n in (3000, 16384, 70001):
        z = torch.randn((12, n), generator=g, **plain)
        z[1] = (z[1] * 8).round() / 8                       # (every value many times)
        z[2] = 1.0                                          # (one value)
        z[3] = 10.0 + 1e-3 * z[3]                           # (close together)
        z[4, torch.rand((n,), generator=g, **plain) < 0.9] = -torch.inf
        z[5] = torch.linspace(-4, 4, n, **plain)
        z[6] = torch.linspace(4, -4, n, **plain)
        z[7, ::64] += 9.0
        seen = torch.full((12,), n, dtype=torch.int64, device="cpu")
        seen[8:] = torch.tensor([0, 511, 513, n - 1], dtype=torch.int64, device="cpu")
        for k in TOPK_OF:
            for full in (True, False):
                s, of = z.to(device), None if full else seen.to(device)
                if not full:
                    s = s.masked_fill_(torch.arange(n, device=device)[None] >= of[:, None], -torch.inf)
                want = s.topk(k, -1, sorted=False).indices
                for sampled in (0, 4096):
                    rows, scores = (int(v) for v in _same(s, of, (select or _kernel)(s, of, k, sampled), want))
                    cases += 1
                    if rows:
                        return f"{rows} of 12 tokens pick other rows than torch.topk ({scores} other scores): {k} of {n}, {'all' if full else 'the first ones'} seen, the sample {'on' if sampled else 'off'}"
    logger.info("%s right on %s: the picks of torch.topk in %d cases, %.0f ms", MARK, device, cases, 1e3 * (time.perf_counter() - t0))
    return ""


def apart(s: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """How many tokens have other scores ``s`` [T, n] than ``want``, by more than the order of a sum makes, or see other rows."""
    a, b = torch.isinf(s), torch.isinf(want)
    x, y = s.masked_fill(a, 0.0), want.masked_fill(b, 0.0)
    return (~((a == b).all(-1) & ((x - y).abs().amax(-1) <= APART * y.abs().amax(-1)))).sum()


# -- in operation
class _Watch:
    """A prompt's last token of a piece is searched once more the other way; the card compares, and nobody waits for it. Once a block at every doubling of the rows, so every long prompt is looked at several
    times."""

    def __init__(self) -> None:
        self.rows: Dict[int, int] = {}                      # block -> the rows there were when it was last looked at
        self.host = self.event = self.what = None           # where the card writes its answer, when it has, (block, rows, what is given up if a figure is not 0)
        self.looks: int = 0

    def due(self, l: int, n: int) -> bool:
        last = self.rows.get(l, 0)
        if n < last:                                        # (another prompt)
            last = self.rows[l] = 0
        return n >= max(LOOK_FROM, 2 * last)

    def ask(self, l: int, n: int, seen: torch.Tensor, asked: List[Tuple[Kernel, str, Callable[[], torch.Tensor]]]) -> None:
        """``asked``: (whose answer it is, what is wrong with it if the figure is not 0, the figure as the card works it out)."""
        with _LOCK:
            if self.what is not None:                       # (the last one is not answered yet)
                return
            self.what = (l, n, [(k, why) for k, why, _f in asked])
        self.rows[l] = n
        try:
            if self.host is None:
                from flliper.srt.formhp_capture_gate import gated_pin

                with torch.inference_mode(False):           # (a tensor made inside could not be written to outside)
                    self.host = gated_pin(torch.empty, (8,), dtype=torch.int64, device="cpu", what="ds41_search")
            self.host[: 1 + len(asked)].copy_(torch.stack([seen.to(torch.int64), *(f().to(torch.int64) for _k, _why, f in asked)]), non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        except Exception as e:  # noqa: BLE001 -- the prompt goes on without a look
            self.what = None
            logger.warning("%s no look at block %d, %d rows: %s: %s", MARK, l, n, type(e).__name__, str(e).strip()[:300])
            return
        self.event = event
        self.later()

    def later(self) -> None:
        t = threading.Timer(1.0, lambda: self.answered() or self.later())
        t.daemon = True
        t.start()

    def answered(self) -> bool:
        if self.event is None:
            return True
        if not self.event.query():
            return False
        (l, n, whose), (seen, *found) = self.what, self.host.tolist()
        self.looks, self.event = self.looks + 1, None
        self.what = None                                    # (from here on the next one may write)
        for (k, why), figure in zip(whose, found):
            if figure:
                k.give_up(f"look {self.looks}, block {l}, a token that sees {seen} of {n} rows: {why}")
        if not any(found[: len(whose)]):
            logger.info("%s look %d: block %d, a token that sees %d rows is searched as before (%s)", MARK, self.looks, l, seen, ", ".join(k.mark for k, _why in whose))
        return True


_WATCH: Dict[int, _Watch] = {}


def best(s: torch.Tensor, seen: Optional[torch.Tensor], k: int, fused: bool) -> Tuple[torch.Tensor, Optional[Kernel]]:
    """(int64 [T, k], in no order: the places of the ``k`` best of a token's scores ``s`` [T, n], of equal ones at the last place the first; whose picks they are, None = torch's). ``seen`` [T]: behind its first
    ``seen`` scores a token has -inf, a place there = none; None = every place counts.

    torch's ``topk`` reads a row of scores five times: once for every byte, once to collect. fast_topk.cuh takes from a sample of them the line that some 1 800 reach, collects those in one scan and picks among
    them; how many it collected says whether the line was right, if not it scans again."""
    T, n = int(s.shape[0]), int(s.shape[1])
    if fused and T <= PROMPT and ROUNDS.get((T, n, k, seen is not None)):          # (nobody looks at it behind the start: it stands in a recording)
        kernel = _topk_of(s.device)
        got = None if kernel is None or kernel.off else kernel.run(lambda: _kernel(s, seen, k, SAMPLED_FROM))
        if got is not None:
            return got, None
    if fused and T > PROMPT and n >= max(TOPK_FROM, k + 1) and k in TOPK_OF and s.is_cuda:
        kernel = _topk_of(s.device)
        got = kernel.run(lambda: _kernel(s, seen, k, SAMPLED_FROM)) if kernel is not None and kernel.serves(s.device) else None
        if got is not None:
            return got, kernel
    return s.topk(k, -1, sorted=False).indices, None


def asked_in_rounds(c: Any, widths: Sequence[int]) -> List[Tuple[int, int, bool]]:
    """(scores a token, how many of them, does a token see only the first ones) of every pick of a round whose text has up to ``widths`` tokens (:func:`pick`, :func:`candidates`)."""
    out = set()
    for l in c.index_sources:
        if l > c.candidate_layer:
            out.add((c.candidate_blocks * c.candidate_size, c.index_topk, False))
            continue
        for w in widths:
            n = int(w) // c.ratios[l]
            if n > c.index_topk:
                out.add((n, c.index_topk, True))
            if l == c.candidate_layer and restricts(c, n):
                out.add((-(-n // c.candidate_size), c.candidate_blocks, False))
    return sorted(k for k in out if k[1] in TOPK_OF and k[0] > k[1])


def settle(c: Any, device: torch.device, tokens: Sequence[int], widths: Sequence[int], times: Optional[Callable[..., List[float]]] = None) -> None:
    """:data:`ROUNDS`: every pick of a round goes both ways on the card, which has other work in front of them (deepseek_v41_small.card_times), and the faster one is recorded. Before anything is recorded. ``tokens`` = the
    rounds' numbers of them. ``FLLIPER_DS41_TOPK_ROUNDS`` = 1 (default) | 0: torch's, as before."""
    ROUNDS.clear()
    device = torch.device(device)
    without = "a round's picks are torch's topk, as before"
    if os.environ.get(ROUNDS_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        logger.info("%s rounds off (%s=0): %s", MARK, ROUNDS_ENV, without)
        return
    kernel = _topk_of(device)
    if kernel is None:
        return
    try:
        from flliper.srt.models.deepseek_v41_small import card_times

        kernel.prepare(device, wait=True)
        if not kernel.serves(device):
            return logger.warning("%s rounds: %s (%s)", MARK, without, kernel.off)
        t0, said, table, g = time.perf_counter(), {}, {}, torch.Generator("cpu").manual_seed(1229)
        for n, k, part in asked_in_rounds(c, widths):
            one = torch.randn((1, min(n, 1 << 16)), generator=g, dtype=torch.float32, device="cpu").to(device).relu_()          # (weighted sums of what is above 0: many of them are 0)
            for T in tokens:
                s = one.repeat(1, -(-n // int(one.shape[1])))[:, :n].repeat(T, 1)
                seen = torch.full((T,), n - 1, dtype=torch.int64, device=device) if part else None
                if part:
                    s[:, n - 1:] = -torch.inf
                slow, fast = (times or card_times)([lambda: s.topk(k, -1, sorted=False).indices, lambda: _kernel(s, seen, k, SAMPLED_FROM)], device)
                table[T, n, k, part] = fast < slow
                said.setdefault((n, k), []).append(f"{T}: {slow:.0f} -> {fast:.0f}{'' if fast < slow else ' (stays)'}")
                s = seen = None
        ROUNDS.update(table)
        logger.info("%s rounds, us on the card by the number of tokens, torch's topk -> fast_topk.cuh: %s | %d of %d take the second, %.1f s (%s=0: none)", MARK, " | ".join(f"{k} of {n} {', '.join(v)}" for (n, k), v in said.items()),
                    sum(table.values()), len(table), time.perf_counter() - t0, ROUNDS_ENV)
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster way
        ROUNDS.clear()
        logger.error("%s rounds: %s (%s: %s)", MARK, without, type(exc).__name__, str(exc).strip()[:300])


def _due(l: int, n: int, device: torch.device, *whose: Optional[Kernel]) -> bool:
    return any(k is not None for k in whose) and _WATCH.setdefault(_number(device), _Watch()).due(l, n)


def _look(l: int, s: torch.Tensor, seen: torch.Tensor, got: torch.Tensor, picks: Optional[Kernel], products: Optional[Kernel] = None, again: Optional[Callable[[], torch.Tensor]] = None) -> None:
    """Of the scores ``s`` [T, n] and the picks ``got`` of block ``l``, what is not the Triton launch's or torch's own work is looked at for the last token, if it is time for it; ``again`` () = that token's scores
    by the Triton launch."""
    n = int(s.shape[1])
    if not _due(l, n, s.device, picks, products):
        return
    watch = _WATCH[_number(s.device)]
    s, seen, got = s[-1:], seen[-1:], got[-1:]
    asked = [] if picks is None else [(picks, "it picks other rows than torch.topk", lambda: _same(s, seen, got, s.topk(int(got.shape[1]), -1, sorted=False).indices)[0])]
    if products is not None:
        asked.append((products, "its scores are others than the Triton launch's", lambda: apart(s, again())))
    watch.ask(l, n, seen[0], asked)


def serves(c: Any) -> bool:
    """A model whose candidates could be fewer than its picks is not searched this way: the reference fills its places with rows that are none."""
    return (c.candidate_blocks - 1) * c.candidate_size + 1 >= c.index_topk


def restricts(c: Any, n: int) -> bool:
    """Does the block that names candidates leave rows out at ``n`` rows? If not, every visible row is one, and a token's rows are the rows."""
    return -(-n // c.candidate_size) > c.candidate_blocks


def width(c: Any, n: int, named: bool) -> int:
    """Scores a token that stand at once."""
    return c.candidate_blocks * c.candidate_size if named else n


def packed(c: Any, keys: torch.Tensor, T: int, named: bool, fused: bool) -> Optional[torch.Tensor]:
    """``keys`` as the FP4 tensor cores read them, 80 bytes a row, once for all parts of a piece of ``T`` tokens; None = this piece's scores come from the Triton launch."""
    if named or not fused or T <= PROMPT or int(keys.shape[0]) < FP4_FROM or (c.index_heads, c.index_dim) != (32, 128):
        return None
    kernel = _fp4_of(keys.device)
    if kernel is None or not kernel.serves(keys.device):
        return None
    from flliper.srt.models import deepseek_v41_index_fp4 as P

    return kernel.run(lambda: P.packed(keys))


def pick(c: Any, l: int, q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, seen: torch.Tensor, named: Optional[torch.Tensor], fused: bool,
         rows: Optional[torch.Tensor] = None, talk: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(int64 [T, k], in no order: the rows block ``l`` picks for the queries ``q`` [T, H, D] with the heads' weights ``w`` [T, H] among the first n = len(``keys``) rows, a number >= the token's
    ``seen`` = none; the candidates it names for the blocks behind it, None = it names none or they are all the rows). ``named`` int32 [T, blocks] = the candidates of these tokens, ``rows`` = the
    keys :func:`packed` for the FP4 tensor cores. ``talk`` int64 [T]: a round's tokens are of several conversations, ``keys`` [conversations, n, D] (:func:`scored`)."""
    n, B, of = int(keys.shape[-2]), c.candidate_size, {} if talk is None else {"talk": talk}
    k = min(c.index_topk, n)
    if named is not None:
        at = best((scored_among if fused else scored_among_torch)(q, w, keys, seen, named, B, **of), None, k, fused)[0]
        return named.gather(1, at // B).to(torch.int64) * B + at % B, None
    s, products = None, None if rows is None else _fp4_of(keys.device)
    if products is not None:
        from flliper.srt.models import deepseek_v41_index_fp4 as P

        s = products.run(lambda: P.scored(q, w, rows, seen))
    if s is None:                                           # (also the rest of a piece in which that launch failed)
        s, products = (scored if fused else scored_torch)(q, w, keys, seen, **of), None
    got, picks = best(s, seen, k, fused)
    named = candidates(s, seen, c.candidate_blocks, B, fused) if l == c.candidate_layer and restricts(c, n) else None
    if _due(l, n, s.device, picks, products):
        s, seen = s[-1:].clone(), seen[-1:].clone()         # (the scores of the others go back first, the look takes no room of its own. A pointer off its 16 bytes would be another kernel for Triton, too)
        _look(l, s, seen, got[-1:], picks, products, lambda: scored(q[-1:], w[-1:], keys, seen))
    return got, named
