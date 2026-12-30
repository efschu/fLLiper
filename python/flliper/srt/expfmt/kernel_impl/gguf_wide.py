# SPDX-License-Identifier: Apache-2.0
"""The routed experts of a decode round once more, for a 5090 and rounds in which several rows ask for the same expert (layers/moe/formhp_csrc/formhp_gguf_wide.cuh, whose head says what is different).

WHY. Several conversations give the 5090 27 to 33 different experts a block, for which it takes 290 to 350 us, while the cards beside it are through in half of that (a server's own clock). A row that asks for an
expert costs :mod:`gguf_routed`'s launches 2.3 us, and most of that is the loading of the row's own activations, four bytes at a time.

HOW IT COMES INTO USE. Nobody has to believe that: the start asks both, with the server's own experts, in the shapes its rounds have (:data:`SHAPES`), behind other work of the card (models/deepseek_v41_small.card_times).
For every length of a round and every pair of types the faster launches are named in ``gguf_routed.INSTEAD`` before anything is recorded; where the new ones are not faster the old ones stay. Before that their answers
are held against the exact result of made-up experts and against the old launches' answers, which they have to repeat; with two experts exchanged they would be refused.

Third-party projects: llama.cpp (MIT) -- the scales apart from the codes, its float8; Basalt v0.10.0 (MIT) -- as gguf_routed. Looked at and not taken: Basalt's and llama.cpp's products on the int8 tensor cores, which take
eight rows or more at once; a round has one to four rows an expert.

``FLLIPER_FORMHP_GGUF_WIDE`` = 1 (default) | 0: gguf_routed's launches alone. Read once, at the start."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.expfmt.kernel_impl import gguf_routed as gr

logger = logging.getLogger(__name__)
MARK, ENV = "GGUF-WIDE", "FLLIPER_FORMHP_GGUF_WIDE"
SOURCES = ("formhp_gguf_wide.mk", "formhp_gguf_wide.cu", "formhp_gguf_wide.cuh", "formhp_gguf_card.cuh", *gr.SOURCES[2:4], gr.SOURCES[-1])
#: up to four rows of an expert a pass of the first product, two blocks a multiprocessor; up to two, three blocks
WAYS = (1, 2)
#: how far their answers may be from the old launches', whose sums they add up in the same order
APART = 1e-5
#: rows of a round -> (experts of a block that are here, rows that ask for one of them), about what a server's rounds have
SHAPES = {1: (4, 4), 2: (7, 9), 3: (10, 13), 4: (12, 17), 6: (16, 21), 8: (20, 32), 12: (27, 49), 16: (33, 71), 20: (38, 90), 24: (42, 108),
          gr.ROWS: (52, 135)}                                    # (a short piece of a prompt goes through them so many rows at a time: gguf_routed.rounds)
#: experts a clocked call goes through at the least, block after block: more than the card's L2 (96 MiB) holds
ENOUGH = 33
#: for the line that says what a row costs: experts, and rows of each of them
CELLS = tuple((e, r) for e in (10, 20, 33) for r in (1, 2, 4, 8))

#: (first matrix [places, 2 I, bytes], second [places, H, bytes], their types, the places that hold an expert) of a block
Field = Tuple[torch.Tensor, torch.Tensor, int, int, Sequence[int]]
_LIB: Dict[str, Any] = {}


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def library_path(kind: str = "cuda", out_dir: Optional[str] = None) -> str:
    h = hashlib.sha256()
    for n in SOURCES + (("formhp_gguf_wide_sim.cpp", "formhp_gguf_routed_sim.cpp") if kind == "sim" else ()):
        with open(os.path.join(gr.CSRC, n), "rb") as f:
            text = f.read()
        h.update(f"{os.path.basename(n)} {len(text)}\n".encode() + text)
    folder = out_dir or os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR", "") or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")
    return os.path.join(folder, f"libformhp_gguf_wide{'_sim' if kind == 'sim' else ''}_{h.hexdigest()[:16]}.so")


def build(kind: str = "cuda", out_dir: Optional[str] = None) -> str:
    """The library's path; built if it is not there yet, one process at a time."""
    so = library_path(kind, out_dir)
    if os.path.exists(so):
        return so
    os.makedirs(os.path.dirname(so), exist_ok=True)
    with open(os.path.join(os.path.dirname(so), ".libformhp_gguf_wide.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(so):
            return so
        nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
        if shutil.which("make") is None or (kind == "cuda" and nvcc is None):
            raise RuntimeError("make or nvcc not found")
        tmp = f"{so}.{os.getpid()}.tmp"
        r = subprocess.run(["make", "-C", gr.CSRC, "-f", SOURCES[0], f"{'GW_SIM_SO' if kind == 'sim' else 'GW_SO'}={tmp}", *([f"NVCC={nvcc}"] if kind == "cuda" else []), tmp], capture_output=True, text=True, timeout=600)
        if r.returncode:
            raise RuntimeError(f"build failed: {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


def load(kind: str) -> Any:
    if kind not in _LIB:
        lib = ctypes.CDLL(build(kind))
        if lib.formhp_gguf_wide_abi() != ctypes.sizeof(gr.Args):
            raise RuntimeError(f"ABI drift: library {lib.formhp_gguf_wide_abi()} bytes, python {ctypes.sizeof(gr.Args)}")
        lib.formhp_gguf_wide_run.argtypes, lib.formhp_gguf_wide_run.restype = [ctypes.POINTER(gr.Args), ctypes.c_int, ctypes.c_void_p], ctypes.c_int
        lib.formhp_gguf_wide_work.argtypes, lib.formhp_gguf_wide_work.restype = [ctypes.c_int] * 4, ctypes.c_longlong
        _LIB[kind] = lib
    return _LIB[kind]


def asked(experts: int, entries: int, rows: int, top_k: int, even: bool = False) -> torch.Tensor:
    """int32 [rows, top_k]: numbers 0 .. experts - 1, each at least once, ``entries`` in all, no row with one twice, the first ones asked for by more rows than the last (``even``: all by as many); -1 = an expert that is
    not here."""
    experts = min(experts, entries)
    if entries > min(rows * top_k, experts * rows):
        raise ValueError(f"{entries} rows that ask do not fit {rows} rows of {top_k} for {experts} experts")
    n, left, upto = [entries // experts if even else 1] * experts, 0 if even else entries - experts, experts
    while left:
        for e in range(upto):
            if left and n[e] < rows:
                n[e], left = n[e] + 1, left - 1
        upto = max(1, upto // 2) if any(v < rows for v in n[:max(1, upto // 2)]) else experts
    ids, has = torch.full((rows, top_k), -1, dtype=torch.int32), [0] * rows
    for e in range(experts):
        for r in sorted(range(rows), key=lambda r: (has[r], (r + e) % rows))[: n[e]]:
            ids[r, has[r]] = e
            has[r] += 1
    return ids


def _launches(way: int, kind: str) -> Callable[[Any, Optional[int]], int]:
    lib = load(kind)
    return lambda args, stream: lib.formhp_gguf_wide_run(args, way, stream)


def _by(way: int, kind: str, at: int, t1: int, t2: int, rows: int) -> None:
    """From here on ``gguf_routed.run`` takes these launches for such a round; way 0 = its own."""
    key = (at, t1, t2, rows)
    if way:
        gr.INSTEAD[key] = _launches(way, kind)
    else:
        gr.INSTEAD.pop(key, None)


def settle(fields: Sequence[Field], tokens: Sequence[int], top_k: int, limit: float, times: Optional[Callable[..., List[float]]] = None, sizes: Tuple[int, int] = (gr.HIDDEN, gr.INTER)) -> Dict[Tuple[int, int, int], int]:
    """(types of the two matrices, rows of a round) -> which launches it takes, 0 = gguf_routed's; ``fields`` = the blocks' experts on this card. Before anything is recorded."""
    chosen: Dict[Tuple[int, int, int], int] = {}
    if not fields:
        return chosen
    device = fields[0][0].device
    at = 0 if device.type != "cuda" else torch.cuda.current_device() if device.index is None else device.index
    why = f"{ENV}=0" if not on() else f"{gr.ENV}=0" if not gr.on() else ""
    if not why and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] != 12:
        why = f"its library has no code for {device}"
    if why:
        logger.info("%s off (%s): a round's experts by the launches of %s", MARK, why, gr.MARK)
        return chosen
    if times is None:
        from flliper.srt.models.deepseek_v41_small import card_times as times
    t0, kind, said, cells = time.perf_counter(), "sim" if device.type != "cuda" else "cuda", [], []
    pairs = sorted({(int(t1), int(t2)) for _gu, _down, t1, t2, _held in fields if int(t1) in gr.TYPES and int(t2) in gr.TYPES}, reverse=True)
    try:
        for t1, t2 in pairs:
            _right(device, kind, at, t1, t2, limit, sizes)
            mine = [f for f in fields if (int(f[2]), int(f[3])) == (t1, t2)]
            line = []
            for T in tokens:
                e, n = SHAPES.get(T) or SHAPES[max(k for k in SHAPES if k <= T)]
                got = _clock(mine, at, kind, T, e, n, top_k, limit, times)
                best = min(range(len(got)), key=got.__getitem__)     # (the old launches come first: they win where the new ones are only as fast)
                chosen[t1, t2, T] = best
                line.append(f"{T}: {' / '.join(f'{v:.0f}' for v in got)}{f' -> {best}' if best else ' (stays)'}")
            said.append(f"types {t1} / {t2} {', '.join(line)}")
            if not cells:
                for e, r in CELLS:
                    e = min(e, gr.LANES // r, *(len(f[4]) for f in _some(mine, e)))
                    T = max(r, -(-e * r // top_k))
                    if T * top_k > gr.LANES:
                        T, e = gr.LANES // top_k, gr.LANES // top_k * top_k // r
                    cells.append(f"{e} x {r}: {' / '.join(f'{v:.0f}' for v in _clock(mine, at, kind, T, e, e * r, top_k, limit, times, even=True))}")
                cells.append(f"(types {t1} / {t2})")
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster kernel
        gr.INSTEAD.clear()
        logger.error("%s NOT IN USE: %s: %s; a round's experts go through the launches of %s, as before", MARK, type(exc).__name__, str(exc).strip()[:400], gr.MARK)
        return {}
    for (t1, t2, T), way in chosen.items():
        _by(way, kind, at, t1, t2, T)
    logger.info("%s right on %s; us a block on the card by the rows of a round, the launches of %s / four rows of an expert a pass / two: %s | %d of %d rounds take the new ones, %.1f s (%s=0: none)", MARK, device, gr.MARK,
                " | ".join(said), sum(map(bool, chosen.values())), len(chosen), time.perf_counter() - t0, ENV)
    logger.info("%s us a block, experts x rows that ask for each: %s", MARK, ", ".join(cells))
    return chosen


def _call(way: int, kind: str, at: int, x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, t1: int, t2: int, ids: torch.Tensor, w: torch.Tensor, limit: float) -> torch.Tensor:
    _by(way, kind, at, t1, t2, int(x.shape[0]))
    return gr.run(x, gu, down, t1, t2, ids, w, limit)


def _right(device: torch.device, kind: str, at: int, t1: int, t2: int, limit: float, sizes: Tuple[int, int]) -> None:
    """Every way against the exact result of made-up experts, as gguf_routed is held against it, and against gguf_routed's own answers; an error if it is another one."""
    made, rows = gr.case(t1, t2, *sizes, limit), gr.CASE_ROWS[0]
    x, gu, down, ids, w = (v.to(device) for v in (made[0][:rows], made[1], made[2], made[3][:rows], made[4][:rows]))
    old = _call(0, kind, at, x, gu, down, t1, t2, ids, w, limit)

    def ask(way: int, *a: torch.Tensor) -> torch.Tensor:
        _call(0, kind, at, a[0].flip(-1), a[1], a[2], t1, t2, a[3], a[4], limit)          # (the work area is likely the one of the call before: it holds other sums now, so none that is left out can pass)
        return _call(way, kind, at, a[0], a[1], a[2], t1, t2, a[3], a[4], limit)

    for way in WAYS:
        far, wrong = gr.distances(lambda *a, way=way: ask(way, *a), device, rows, *made)
        off = float((ask(way, x, gu, down, ids, w) - old).norm() / old.norm())
        if not (far < 3e-2 < wrong and off <= APART):
            raise ValueError(f"way {way}, types {t1} / {t2}: {far:.1e} from the exact result of made-up experts ({wrong:.1e} with two of them exchanged), {off:.1e} from the answers of {gr.MARK}")
    _by(0, kind, at, t1, t2, rows)


def _some(fields: Sequence[Field], experts: int) -> List[Field]:
    """The blocks a clocked call of so many experts goes through: those with the most, and as many as hold :data:`ENOUGH` together."""
    return sorted(fields, key=lambda f: -len(f[4]))[: max(1, -(-ENOUGH // max(1, experts)))]


@torch.no_grad()
def _clock(fields: Sequence[Field], at: int, kind: str, rows: int, experts: int, entries: int, top_k: int, limit: float, times: Callable[..., List[float]], even: bool = False) -> List[float]:
    """us a block by gguf_routed's launches and by each of :data:`WAYS`, over as many blocks as hold :data:`ENOUGH` experts together."""
    device, g = fields[0][0].device, torch.Generator("cpu").manual_seed(rows)
    some = _some(fields, experts)
    each = entries // experts
    experts = min(experts, *(len(f[4]) for f in some))
    entries = experts * each if even else min(entries, experts * rows)
    x = torch.randn((rows, int(fields[0][1].shape[1])), generator=g, dtype=torch.float32).to(device, torch.bfloat16)
    w, place = torch.rand((rows, top_k), generator=g, dtype=torch.float32).to(device), asked(experts, entries, rows, top_k, even)
    calls = []
    for gu, down, t1, t2, held in some:
        at_ = torch.tensor([*(int(held[i]) for i in torch.randperm(len(held), generator=g)[:experts].tolist()), -1], dtype=torch.int32)
        calls.append((gu, down, int(t1), int(t2), at_[place.long()].to(device)))          # (-1 picks the last one)

    def way(n: int) -> None:
        for gu, down, t1, t2, ids in calls:
            _call(n, kind, at, x, gu, down, t1, t2, ids, w, limit)

    us = [t / len(calls) for t in times([lambda n=n: way(n) for n in (0, *WAYS)], device)]
    _by(0, kind, at, calls[0][2], calls[0][3], rows)
    return us
