# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100): flashinfer's exact top-k kernels for the SDSA indexer -- called in the library the server image already carries, nothing copied.

WHOSE. flashinfer 0.7.0 (https://github.com/flashinfer-ai/flashinfer, Apache-2.0, Copyright (c) 2026 by FlashInfer team): csrc/topk.cu, its radix kernel in groups of blocks, and
csrc/cub_topk.cu, which runs NVIDIA's cub::DeviceBatchedTopK (CCCL 3.6, Apache-2.0 WITH LLVM-exception, Copyright (c) 2026, NVIDIA CORPORATION). A finished
kernel before an own one. Both take what ``sdsa_topk`` takes -- a causal length a row, the runtime's page table read in place, -1 behind a short row -- and give the same SET of picks; the
order inside a row is theirs (nobody reads it: the staging marks cells, the attention sums over them; until 21.12. it was the order of the scores).

WHERE (the empty 5090, 23.12.2026, karte/pdv100/kand_1223_070516_vor_boot.out; us a layer):

  * a RECORDED pass: a request's few rows, scores over the page table's whole width, the length read on the card at every replay. CUB 2.5 / 28.5 / 36.0 / 43.7 at 1.6k / 161k / 372k / 531k
    tokens, ours 3.4 / 47.5 / 52.5 / 56.0. (The radix kernel would be 38.4 at 531k; on a card without 128 KiB of shared memory a block flashinfer has no graph-safe form of it.)
  * a PREFILL STEP: hundreds of rows, eager. The radix kernel, above 8192 keys: 4096 rows 27.5 -> 21.6 ms at 400k, 58.5 -> 44.5 at 800k, 416 rows at 161k 923 -> 836 us with their scores.
    Its groups walk the rows, so a step with fewer rows than the card has SMs fills it; ours gives a row one block. Below 8192 keys both take the same time.

WIDTHS THE RADIX KERNEL DOES NOT START AT. It cuts a row into blocks and gives each as many keys as fit into a block's shared memory, to the last byte: the word of its own it has there in
groups of several blocks, 16 bytes as it is rounded up, it takes off only in its deterministic form (0.7.0, topk.cuh; from 0.7.3 on in every form, flashinfer's pull request 6311). At a width a
little below a multiple of that many keys the card refuses the launch ("invalid argument"); on 101376 bytes a block these are 0.35 % of all widths up to 1048576, in 41 ranges from 49641 on.
There the tree's kernel takes the step (:func:`radix_need`), and a launch that is refused all the same is computed again by it.

THE LIBRARY IS NEVER BUILT HERE. flashinfer names its cache directory after the cards the process SEES: the 5090's rank sees the 3080s too, gets ``86_120f`` where nothing is built, and would
compile ten minutes and several GiB inside the boot. :func:`library` takes the directory of THIS card's architecture; without one the ways stay off, named (BOOT-SELFTESTS counts it).

MEMORY, booked with the score buffer (``dsa_index_score.index_score_buffer_plan``) and made at load: the radix kernel's row states, which belong to whoever holds the persistent score buffer
(one prefill at a time, handed over behind an event); CUB's work bytes, a slice a stream -- its cluster backend answers the size query with 1 byte (dispatch_batched_topk.cuh:717), but with no
buffer it would allocate its own."""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

#: the switch (default ON); 0 = the tree's SDSA kernel takes every top-k
ENV = "FLLIPER_ML5_TOPK_FLASHINFER"
#: the name of the boot's check
NAME = "ML5-TOPK-FLASHINFER"

#: a prefill step takes the radix kernel above this many keys a row (up to it ours reads a row's scores once, in one block: 206 against 207 us for 4096 rows)
MIN_KEYS = 8192
#: CUB's limit of a segment
MAX_KEYS = 1 << 21
#: the size flashinfer gives the radix kernel's row states (topk.py; zeroed once, a group leaves its entry as it found it). It needs SMs x 3104 bytes: 515 KiB on 170 SMs
RADIX_STATE_BYTES = 1 << 20
#: what the radix kernel has in a block's shared memory beside its keys: two histograms and five counters, rounded up to 16 bytes ..
RADIX_FIXED_BYTES = 2080
#: .. and, where a row takes several blocks, one word more (s_is_last_cta), rounded up to 16 bytes, that its launch does not count (.nv.shared of the built kernel: 0x410, with one block 0x400)
RADIX_OWN_BYTES = 16
#: the threads of its blocks
RADIX_THREADS = 1024
#: the rows a prefill step can have (a pass's): the ragged form adds an offset a row, all of them 0
MAX_ROWS = 8192
#: CUB's work bytes of a stream, and the streams that can have their own (the target's and the drafter's recordings share one)
CUB_WORK_BYTES = 256
CUB_STREAMS = 8

#: the rows of the check's step at the last width the radix kernel starts at, and at the first it does not
EDGE_ROWS = 96

#: keys a row from which a prefill step finds its candidates by a sample and ONE scan of the row (fast_topk.cuh ``Room``: Liu et al. 2026, arXiv 2609.08450) instead of the radix kernel's
#: several; exact either way, the row itself counts whether the sample served it. 0 = never
#: Timed on the 5090 (ms for 6 000 rows, the radix kernel / this): 30 000 keys 1.3 / 0.8, 100 000 3.9 / 2.2, 400 000 14.8 / 7.9, 600 000 24.0 / 11.5, 1 040 000 39.1 / 19.5; scores drawn at random
#: and in clusters along the row, not one of 80 000 rows the sample did not serve. At 12 000 keys both are level
SAMPLE_ENV, SAMPLE_FROM = "FLLIPER_ML5_TOPK_SAMPLE_FROM", 16384

_OFF: List[Optional[str]] = [None]
_LOCK = threading.Lock()
_SAID: List[int] = []


def radix_need(n: int, room: int) -> int:
    """The bytes of shared memory a block of the radix kernel takes for ``n`` float32 keys a row on a card that allows ``room``: flashinfer 0.7.0's own arithmetic
    (RadixTopKRaggedTransformMultiCTA, not deterministic) and the bytes it leaves out. More than ``room`` = the launch is refused."""
    vec = math.gcd(4, n)
    most = max((room - RADIX_FIXED_BYTES) // 4 // vec * vec, vec * RADIX_THREADS)
    blocks = -(-n // most)
    keys = min(-(-(-(-n // blocks)) // vec) * vec, most)
    return RADIX_FIXED_BYTES + 4 * keys + (RADIX_OWN_BYTES if blocks > 1 else 0)


def _room(device) -> int:
    """What this card allows a block (cudaDevAttrMaxSharedMemoryPerBlockOptin, the figure flashinfer asks for as well); 0 off a card: no limit."""
    return int(torch.cuda.get_device_properties(device).shared_memory_per_block_optin) if torch.device(device).type == "cuda" else 0


class _Armed:
    """One card's library and buffers."""

    __slots__ = ("mod", "states", "zeros", "cub", "streams", "room", "refused", "said", "sample_off")

    def __init__(self, mod: Any, device) -> None:
        self.mod = mod
        self.room = _room(device)
        self.refused: Dict[int, str] = {}                                                    # widths a launch was refused at although radix_need had seen nothing against it
        self.said: List[str] = []
        self.sample_off = ""                                                                 # why the sample's way is not taken on this card (its part of the boot's check)
        self.states = torch.zeros(RADIX_STATE_BYTES, dtype=torch.uint8, device=device)
        self.zeros = torch.zeros(MAX_ROWS, dtype=torch.int32, device=device)
        self.cub = torch.empty(CUB_STREAMS * CUB_WORK_BYTES, dtype=torch.uint8, device=device)
        self.streams: Dict[int, int] = {}


_ARMED: Dict[int, _Armed] = {}


def wanted() -> bool:
    """``FLLIPER_ML5_TOPK_FLASHINFER`` (default on)."""
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def off_why() -> Optional[str]:
    return _OFF[0]


def off(why: str) -> None:
    """The boot's check failed: the tree's kernel takes every top-k, the buffers are given back."""
    _OFF[0] = str(why)
    _ARMED.clear()


def work_mib() -> int:
    """MiB the planner books beside the score buffer (0 = switched off). One reading for the booking and for :func:`arm`."""
    if not wanted():
        return 0
    return -(-(RADIX_STATE_BYTES + 4 * MAX_ROWS + CUB_STREAMS * CUB_WORK_BYTES) // (1 << 20))


def library(device, root: Optional[Path] = None) -> Path:
    """flashinfer's built ``topk.so`` for the architecture of THIS card, whatever other cards the process sees (``root``: the version's cache directory). Never builds: without one it raises, and
    the message is the boot check's."""
    major, minor = torch.cuda.get_device_capability(device)
    if root is None:
        from flashinfer.jit import env as _fenv

        root = Path(_fenv.FLASHINFER_JIT_DIR).parents[1]                                    # <cache>/<version>/<archs>/cached_ops
    found = []
    for so in Path(root).glob("*/cached_ops/topk/topk.so"):
        archs = [re.sub(r"[a-z]+$", "", a) for a in so.parents[2].name.split("_")]            # "120f", "86_120f"
        if f"{major}{minor}" in archs:
            found.append((len(archs), str(so)))
    if not found:
        raise RuntimeError(f"{NAME} SELFTEST no built topk library for compute capability {major}.{minor} under {root} (nothing is compiled in a boot; build it once with "
                           f"flashinfer.jit.topk.gen_topk_module().build() on a process that sees this card alone)")
    return Path(min(found)[1])


def _load(path: Path) -> Any:
    import tvm_ffi

    return tvm_ffi.load_module(str(path))


def _index(device) -> int:
    return int(torch.device(device).index or 0)


def _stream_key(device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _cub_work(a: _Armed, device) -> Optional[torch.Tensor]:
    """The current stream's own work bytes; None once every slice has a stream (that caller keeps the tree's kernel)."""
    key = _stream_key(device)
    with _LOCK:
        i = a.streams.get(key)
        if i is None:
            if len(a.streams) >= CUB_STREAMS:
                if not _SAID:
                    _SAID.append(key)
                    logger.warning("%s: %d streams have their work bytes, stream %#x gets none: it keeps the SDSA kernel for its recorded passes", NAME, CUB_STREAMS, key)
                return None
            i = a.streams[key] = len(a.streams)
    return a.cub[i * CUB_WORK_BYTES: (i + 1) * CUB_WORK_BYTES]


def _radix_step(a: _Armed, n: int, k: int) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """One step on the radix kernel. A launch the card refuses has touched nothing: the tree's kernel computes the same step, and the width stays with it. The refusal's code is taken off this thread
    first -- torch and every kernel of ours ask for the last error behind their next launch and would end with this one."""

    def run(scores: torch.Tensor, lens: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        try:
            a.mod.radix_topk_ragged_transform(scores, out, a.zeros[: int(scores.shape[0])], lens, a.states, int(k), False, 0, False, None)
            return out
        except Exception as exc:  # noqa: BLE001 -- whatever the library says; an error of the card itself comes back at once from the kernel below
            why = f"{type(exc).__name__}: {str(exc).strip()[-200:]}"
        from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots
        from flliper.srt.utils.cuda_tolerated import clear_last_error

        clear_last_error()
        a.refused[int(n)] = why
        if "refused" not in a.said:
            a.said.append("refused")
            logger.warning("%s the radix kernel's launch over %d keys a row was refused (%s): the SDSA kernel computed this step and keeps that width; a block needs %d bytes of shared memory by "
                           "flashinfer 0.7.0's arithmetic, the card allows %d (said once)", NAME, n, why, radix_need(int(n), a.room), a.room)
        return sdsa_topk_slots(scores, lens - 1, None, int(k), out=out)

    return run


def sample_from() -> int:
    """``FLLIPER_ML5_TOPK_SAMPLE_FROM`` = <keys> (also in the switch file; :data:`SAMPLE_FROM`), 0 = never."""
    try:
        return max(0, int(float(str(os.environ.get(SAMPLE_ENV, "") or SAMPLE_FROM))))
    except ValueError:
        return SAMPLE_FROM


def _sample_step(k: int) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    from flliper.kernels.ops.elementwise.fast_topk import fast_topk

    return lambda scores, lens, out: fast_topk(scores, lens, int(k), out=out)


def prefill_topk(device, n: int, k: int) -> Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]]:
    """The top-k of a prefill's steps over ``n`` keys a row: f(scores [R, n], lengths int32 [R], out int32 [R, k]) -> out, the picked POSITIONS -- or None: the tree's kernel, also at the few widths
    the radix kernel does not start at. Only for the caller that HOLDS the persistent score buffer: the row states go with it from one stream to the next."""
    a = _ARMED.get(_index(device))
    if a is None or not MIN_KEYS < int(n) <= MAX_KEYS:
        return None
    if int(k) == 2048 and not a.sample_off and 0 < sample_from() <= int(n):
        return _sample_step(k)
    if int(n) in a.refused:
        return None
    if a.room > 0 and radix_need(int(n), a.room) > a.room:
        if "width" not in a.said:
            a.said.append("width")
            logger.info("%s the SDSA kernel takes the top-k over %d keys a row: a block of the radix kernel would need %d bytes of shared memory there, the card allows %d (said once)", NAME, int(n),
                        radix_need(int(n), a.room), a.room)
        return None
    return _radix_step(a, int(n), int(k))


def decode_topk(device, n: int, k: int) -> Optional[Callable[..., torch.Tensor]]:
    """The top-k of a pass that may be recorded (scores over the table's width ``n``): f(scores [R, n], lengths int32 [R], page table int32 [rows, >= n], each row's row of it int32 [R]) ->
    the picked SLOTS int32 [R, k] -- or None: the tree's kernel. Lengths and table rows are read on the card at every replay."""
    a = _ARMED.get(_index(device))
    if a is None or not MIN_KEYS < int(n) <= MAX_KEYS:
        return None
    work = _cub_work(a, device)
    if work is None:
        return None

    def run(scores: torch.Tensor, lens: torch.Tensor, table: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        out = torch.empty((int(scores.shape[0]), int(k)), dtype=torch.int32, device=scores.device)
        a.mod.cub_topk_page_table_transform(scores, out, table, lens, None, work, int(k), 0, 1, batch, None, None)
        return out

    return run


def cub_once(scores: torch.Tensor, lens: torch.Tensor, width: int, k: int) -> Optional[torch.Tensor]:
    """The recorded passes' kernel on rows of a running prefill, as it runs there: over the page table's ``width``, with work bytes of its own. -> positions [R, k] (-1 = none), None
    without the library. For the measuring mode ``srt.ml5_topk_shadow`` alone: it allocates."""
    a = _ARMED.get(_index(scores.device))
    if a is None or not MIN_KEYS < int(width) <= MAX_KEYS:
        return None
    r, n, dev = int(scores.shape[0]), int(scores.shape[1]), scores.device
    wide = torch.full((r, max(int(width), n)), float("-inf"), dtype=torch.float32, device=dev)
    wide[:, :n] = scores
    out, work = torch.empty((r, int(k)), dtype=torch.int32, device=dev), torch.empty(CUB_WORK_BYTES, dtype=torch.uint8, device=dev)
    slots = torch.arange(wide.shape[1], dtype=torch.int32, device=dev)[None]
    a.mod.cub_topk_page_table_transform(wide, out, slots, lens, None, work, int(k), 0, 1, torch.zeros(r, dtype=torch.int32, device=dev), None, None)
    return out


# ---- the boot's check ----------------------------------------------------------------------------------------------------------------

#: (keys, rows) of the prefill steps the check runs: just above the threshold, the depths of real conversations, fewer rows than SMs at the deepest
PREFILL_SHAPES = ((8193, 512), (60000, 256), (161000, 96), (400000, 40))
#: seats of a recorded pass, and its rows a seat (a verify pass)
DECODE_SEATS = 8
DECODE_ROWS = 4
#: scores in steps of 2^-10: the k-th one is tied in every deep row, as the FP8 index can tie it
TIE_STEP = 1024.0


def selftest_floats(width: int, shapes: Sequence[Tuple[int, int]] = PREFILL_SHAPES, seats: int = DECODE_SEATS) -> int:
    """The float32 the check needs in the buffer it is given: the widest step's scores, or a request's four rows over the table's width with the page table behind them."""
    return max([int(n) * int(r) for n, r in shapes] + [(DECODE_ROWS + int(seats)) * int(width)])


def selftest_bytes(k: int = 2048) -> int:
    """Card bytes of :func:`selftest` beside that buffer: the picks of both kernels, their sorted copies and scores (the widest shape), our kernel's candidates, the recording's output."""
    rows = max(r for _, r in PREFILL_SHAPES)
    return rows * int(k) * (4 * 4 + 6 * 8) + 8 * 40 * int(k) * 8 + (8 << 20)


def verdict(scores: torch.Tensor, lens: torch.Tensor, ref: torch.Tensor, got: torch.Tensor) -> Tuple[Optional[str], int]:
    """(why not, rows whose set differs) of the picks ``got`` against ``ref`` (positions, -1 = none) by the TOLERANCE contract: as many as the row's length allows, none twice, none behind the
    row -- and the picked SCORES, sorted, the reference's within tol_pair. So another pick is allowed exactly where it ties the row's last one."""
    from flliper.srt.layers.formhp_tolerance import tol_pair

    n, k = int(scores.shape[1]), int(got.shape[1])
    g, r = got.to(torch.int64).sort(dim=1).values, ref.to(torch.int64).sort(dim=1).values
    want = lens.to(torch.int64).clamp(0, min(n, k))
    if bool(((g >= 0).sum(1) != want).any()):
        return "another number of picks than the row's length allows", 0
    if bool((g >= lens.to(torch.int64)[:, None]).any()) or bool((g < -1).any()):
        return "a pick behind the row's length", 0
    if bool(((g[:, 1:] == g[:, :-1]) & (g[:, 1:] >= 0)).any()):
        return "a position picked twice", 0
    of = lambda p: scores.gather(1, p.clamp_min(0)).masked_fill(p < 0, float("-inf")).sort(dim=1, descending=True).values  # noqa: E731
    ok, why, _w = tol_pair(of(r), of(g))
    return (None if ok else f"the picked scores differ: {why}"), int((g != r).any(1).sum())


def _spoiled(scores: torch.Tensor, lens: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
    """``picks`` with the best pick of the deepest row exchanged for its worst key: the verdict has to see it."""
    t = int(lens.argmax())
    bad, p = picks.clone(), picks[t]
    row = scores[t, : int(lens[t])]
    bad[t, int(scores[t].gather(0, p.clamp_min(0).to(torch.int64)).masked_fill(p < 0, float("-inf")).argmax())] = int(row.argmin())
    return bad


def _recorder(device) -> Any:
    """``capture(fn) -> (replay, output)`` and ``close()``: the harness of the lean kernels' self-test (a private pool and ONE stream, no gc, no empty_cache)."""
    from flliper.srt.layers.moe.formhp_marlin_grouped import _CudaCapture

    return _CudaCapture(device)


def _ties(t: torch.Tensor, gen) -> torch.Tensor:
    return t.normal_(generator=gen).mul_(TIE_STEP).round_().div_(TIE_STEP)


def _started(n: int, room: int) -> int:
    """``n``, or the next smaller width the radix kernel starts at."""
    while room > 0 and radix_need(n, room) > room:
        n -= 1
    return n


def _edge_check(a: _Armed, buf: torch.Tensor, k: int, drawn: Callable, held: Callable) -> str:
    """The arithmetic of :func:`radix_need` against this card and this library, where it matters: the last width of two blocks a row that starts, and the next one. That one has to be refused; the step's
    way back computes it and leaves no error on the thread (the comparison behind it launches a dozen kernels of torch's)."""
    dev, last = a.states.device, _started(2 * ((a.room - RADIX_FIXED_BYTES) // 4), a.room)
    rows = max(4, min(EDGE_ROWS, int(buf.numel()) // (last + 1)))
    a.said.append("refused")                                                                # (asked for: no warning)
    try:
        for n in (last, last + 1):
            sc, lens = drawn(n, rows)
            held(f"radix, {rows} rows of {n} keys, {'the last width before' if n == last else 'the first width'} the card refuses", sc, lens,
                 _radix_step(a, n, k)(sc, lens, torch.empty((rows, k), dtype=torch.int32, device=dev)))
            if (n in a.refused) != (n > last):
                raise RuntimeError(f"{NAME} SELFTEST {n} keys a row need {radix_need(n, a.room)} bytes a block by the arithmetic, the card allows {a.room}, and the launch was "
                                   f"{'refused: ' + a.refused[n] if n in a.refused else 'not refused'} -- this flashinfer computes its blocks another way than 0.7.0")
    except RuntimeError as exc:
        if f"{NAME} SELFTEST" in str(exc) or "CUDA error" not in str(exc):
            raise
        raise RuntimeError(f"{NAME} SELFTEST a refused launch left its error behind: {str(exc)[:200]}") from exc
    finally:
        a.refused.clear()
        a.said.clear()
    return f"{rows} x {last} (the last width before {a.room} bytes a block are too few) and {rows} x {last + 1} (refused, computed by the SDSA kernel)"


def selftest(device, buf: torch.Tensor, width: int, k: int = 2048, shapes: Sequence[Tuple[int, int]] = PREFILL_SHAPES, seats: int = DECODE_SEATS, record: Optional[Callable] = None,
             seed: int = 1223) -> str:
    """On the card, both kernels against the tree's SDSA kernel (which its own check holds against the exact reference), scores with ties in ``buf`` (float32, :func:`selftest_floats`):

      * every prefill shape twice in a row -- the second run finds the row states the first one left -- with rows of 1, k and k + 1 keys among the full ones, NaN behind them;
      * the last width the radix kernel starts at with two blocks a row, and the next one: refused by the card, computed by the tree's kernel, and nothing left of it on this thread;
      * a recorded pass of 1 to ``seats`` requests with DIFFERENT lengths at once, four rows each, every request with its own row of the page table; then the same recording replayed with other
        lengths and other table rows, which it has to read again;
      * CUB's size query within the bytes a stream was given.

    -> the line's text; raises "<NAME> SELFTEST ..." on a violation, and when an exchanged pick is not seen. The streams of the check give their work bytes back."""
    from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots

    dev = torch.device(device)
    a = _ARMED[_index(dev)]
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    k, width, s_n, w = int(k), int(width), int(seats), DECODE_ROWS
    moved, cases, need = 0, 0, 0

    def held(what: str, scores, lens, got) -> None:
        nonlocal moved, cases
        ref = sdsa_topk_slots(scores, lens - 1, None, k)
        why, m = verdict(scores, lens, ref, got)
        if why is not None:
            raise RuntimeError(f"{NAME} SELFTEST {what}: {why}")
        if verdict(scores, lens, ref, _spoiled(scores, lens, got))[0] is None:
            raise RuntimeError(f"{NAME} SELFTEST {what}: an exchanged pick passes too -- the comparison proves nothing")
        moved, cases = moved + m, cases + 1

    def drawn(n: int, rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sc, short = _ties(buf[: rows * n].view(rows, n), gen), (1, k, k + 1)
        for t, m in enumerate(short):
            sc[t, m:] = float("nan")
        return sc, torch.tensor(list(short) + [n] * (rows - len(short)), dtype=torch.int32).to(dev)

    for n, rows in shapes:
        n, rows = _started(int(n), a.room), int(rows)
        sc, lens = drawn(n, rows)
        for again in ("", ", once more"):
            held(f"radix, {rows} rows of {n} keys{again}", sc, lens, _radix_step(a, n, k)(sc, lens, torch.empty((rows, k), dtype=torch.int32, device=dev)))
            if a.refused:
                raise RuntimeError(f"{NAME} SELFTEST radix, {rows} rows of {n} keys: the launch was refused: {a.refused}")
    sampled = []
    if k == 2048 and dev.type == "cuda":                                                     # (its own verdict: without it the radix kernel serves every width)
        try:
            for n, rows in ((int(n), int(rows)) for n, rows in shapes if n >= 4 * 8192):
                sc, lens = drawn(n, rows)                                                     # (scores full of ties: rows the sample cannot serve, too)
                held(f"by a sample, {rows} rows of {n} keys", sc, lens, _sample_step(k)(sc, lens, torch.empty((rows, k), dtype=torch.int32, device=dev)))
                torch.rand((rows, n), out=sc, generator=gen)
                held(f"by a sample, {rows} rows of {n} keys, no ties", sc, torch.full_like(lens, n), _sample_step(k)(sc, torch.full_like(lens, n), torch.empty((rows, k), dtype=torch.int32, device=dev)))
                sampled.append(f"{rows} x {n}")
        except Exception as exc:  # noqa: BLE001
            a.sample_off = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.error("%s the candidates by a sample are OFF on this card: %s -- the radix kernel serves every width", NAME, a.sample_off)
    edge = _edge_check(a, buf, k, drawn, held) if a.room > 0 else "no limit of a card to look at"
    # The recorded pass. All requests are scored one after the other in the same buffer, as the decode scores them. Slot = seats x position + the table's row: a pick names the row it came from.
    one, table = buf[: w * width].view(w, width), buf[w * width: (w + s_n) * width].view(torch.int32).view(s_n, width)
    for r in range(s_n):
        torch.arange(r, r + s_n * width, s_n, dtype=torch.int32, device=dev, out=table[r])
    rec = (record or _recorder)(dev)
    try:
        for bs in range(1, s_n + 1):
            _ties(one, gen)
            lens, batch = (torch.empty(bs * w, dtype=torch.int32, device=dev) for _ in range(2))

            def body(bs=bs, lens=lens, batch=batch):
                run_ = decode_topk(dev, width, k)
                if run_ is None:
                    raise RuntimeError(f"{NAME} SELFTEST no work bytes left for this stream ({len(a.streams)} streams have theirs)")
                return torch.cat([run_(one, lens[b * w: (b + 1) * w], table, batch[b * w: (b + 1) * w]) for b in range(bs)])

            def setup(turn: int) -> None:
                last = torch.linspace(0.003, 1.0, s_n) if turn == 0 else torch.linspace(1.0, 0.001, s_n)
                deep = [max(w, min(width, int(width * f))) for f in last.tolist()][:bs]
                lens.copy_(torch.tensor([x - w + 1 + i for x in deep for i in range(w)], dtype=torch.int32).to(dev))
                batch.copy_(torch.tensor([(b if turn == 0 else s_n - 1 - b) for b in range(bs) for _ in range(w)], dtype=torch.int32).to(dev))

            setup(0)
            need = max(need, int(a.mod.cub_topk_page_table_transform_workspace_size(one, lens[:w], k, 0, False, False)))
            if need > CUB_WORK_BYTES:
                raise RuntimeError(f"{NAME} SELFTEST CUB asks for {need} work bytes, a stream has {CUB_WORK_BYTES}")
            replay, out = rec.capture(body)
            for turn, how in enumerate(("recorded", "replayed with other lengths")):
                setup(turn)
                replay()
                got = out.clone()
                if bool(((got >= 0) & ((got - batch[:, None]) % s_n != 0)).any()):
                    raise RuntimeError(f"{NAME} SELFTEST CUB, {bs} request(s), {how}: slots of another request's row of the page table")
                pos = torch.where(got < 0, got, torch.div(got - batch[:, None], s_n, rounding_mode="floor"))
                for b in range(bs):
                    held(f"CUB, request {b + 1} of {bs}, {how}", one, lens[b * w: (b + 1) * w], pos[b * w: (b + 1) * w])
    finally:
        rec.close()
        with _LOCK:
            a.streams.clear()
    return (f"{cases} cases: the radix kernel at {', '.join(f'{r} x {n}' for n, r in shapes)} (rows x keys), by a sample at {', '.join(sampled) or 'none'}, {edge}, CUB recorded over {width} keys and replayed with other lengths and table rows, 1 to "
            f"{s_n} requests of {w} rows at once: the picks the SDSA kernel's by the tolerance contract, {moved} row(s) with another pick at a tie; an exchanged pick is seen; CUB asks for "
            f"{need} work byte(s)")


def arm(device, buf: torch.Tensor, width: int, k: int = 2048, path: Optional[Path] = None, record: Optional[Callable] = None, **shape) -> str:
    """At load: this card's library, its buffers (booked by :func:`work_mib`) and :func:`selftest`. -> the line's text; from here on :func:`prefill_topk` and :func:`decode_topk` answer. Whatever
    does not work with the library is the check's verdict ("<NAME> SELFTEST ..."): the caller then calls :func:`off`. The card's own errors stay what they are."""
    try:
        so = path if path is not None else library(device)
        _ARMED[_index(device)] = _Armed(_load(so), device)
        txt = selftest(device, buf, width, k, record=record, **shape)
    except Exception as exc:
        if f"{NAME} SELFTEST" in str(exc) or isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA error" in str(exc):
            raise
        raise RuntimeError(f"{NAME} SELFTEST {type(exc).__name__}: {str(exc)[:300]}") from exc
    return f"{so.parents[2].name}/{so.name}, {txt}; {work_mib()} MiB booked"


__all__ = ["ENV", "MAX_KEYS", "MIN_KEYS", "NAME", "arm", "decode_topk", "library", "off", "off_why", "prefill_topk", "radix_need", "selftest", "selftest_bytes", "selftest_floats", "verdict", "wanted",
           "work_mib"]
