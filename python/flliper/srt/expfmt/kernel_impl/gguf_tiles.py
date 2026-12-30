# SPDX-License-Identifier: Apache-2.0
"""The routed experts of a prompt's call from IQ1_S / IQ2_XXS blocks on the fp16 tensor cores of a 5090 and a 3080 (layers/moe/formhp_csrc/formhp_gguf_tiles.cuh).

WHY. llama.cpp's MMQ rounds the activations to 8 bits: 1 % from the exact result, and a difference of 1e-3 in a row that comes in is one of 9e-3 in what goes out (1.7e-3 with fp16), so two readings of one text drift apart that
differ in nothing but which card had which expert. It also starts every expert that is asked for at 46 us on the 5090 and 128 on the 3080. Unpacking whole matrices to fp16 (``gguf_unpack``) has the arithmetic, and takes 90 us an
expert to write them out. Here a tile's weights are unpacked in registers, in front of the product.

WHAT IT COMPUTES. fp32 ``[T, H]``: over the lanes with a place in ``ids`` the sum of ``w * down(silu(min(gate x, c)) * clip(up x, -c, c))``, weights and activations in fp16, sums in fp32. An expert is read for up to 64 of its rows at a
time; one that nobody asks for, and a lane without an expert here, cost nothing. Launches only: how many lanes there are only the card knows, and the host does not wait.

RECORDED ROUNDS. A decode round is ``gguf_routed``'s: it has one to four rows an expert, and a tile costs nearly as much with one row as with 64. A round that reads 128 rows of a prompt goes through those launches 32 rows at a time, and an
expert asked for in all four pieces is unpacked four times (the 5090's: 204 in the place of 69 a block, by the recorded popularity). From how many rows on these kernels are the faster way is the card's to say: the start asks both, with
its own experts (:func:`settle`), before anything is recorded. A recording keeps what was launched: the addresses of the fields and of the area, and grids for as many lanes as the call has. Whose place is where, how many lanes count
and how many tiles there are the launches find out on the card in every round, so experts may move between two of them; the start shows that too, on a recording (:func:`_moved`). ``FLLIPER_FORMHP_GGUF_TILES_ROUNDS`` = 0: no recorded
round (read at the start alone, as a recording cannot change its launches). A V100 has no such kernel, and little to gain: its 22 rows that ask do so for 17 experts, 21 with 32 rows at a time.

Third-party projects: Basalt v0.10.0 (MIT) -- the tile (``expert_tile.cuh``); llama.cpp (MIT) -- formats and grids; looked at and not taken: llama.cpp's ``mmq-few.cu`` (8-bit activations, neither of the two types).

The library is kept and built as ``gguf_routed``'s is. Where it cannot be had, or its answers to made-up experts are wrong on a card, the MMQ serves: said once, with the reason. ``FLLIPER_FORMHP_GGUF_TILES`` = 0 switches it off (read
at every call)."""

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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch

from flliper.srt.expfmt.kernel_impl import gguf_routed as gr

logger = logging.getLogger(__name__)
MARK, ENV, ENV_ROUNDS = "GGUF-TILES", "FLLIPER_FORMHP_GGUF_TILES", "FLLIPER_FORMHP_GGUF_TILES_ROUNDS"
SOURCES = ("formhp_gguf_tiles.mk", "formhp_gguf_tiles.cu", "formhp_gguf_tiles.cuh", gr.SOURCES[-1])
#: lanes of one expert a tile has (kTile); blocks a multiprocessor runs at once
TILE, BLOCKS = 64, 2
#: rows of a call that are computed at once: a longer one goes in pieces, so that its memory ends here (:func:`work_bytes`), unless the caller knows how many of its lanes count
ROWS = 4096
#: what an answer to made-up experts may be from the exact one: the MMQ's 1e-2 would not pass
APART = 3e-3
#: rows without an expert in every call of the start's question whether sums that stand there are added to rightly
NOBODYS = 3

_LIB: Dict[str, Any] = {}                                        # "cuda" / "sim" -> the library, None = it cannot be had
_CHECKED: Dict[Tuple[int, int, int], bool] = {}                  # (card, t1, t2) -> its answers are the exact ones
_ADDS: Dict[Tuple[int, int, int], bool] = {}                     # .. and those it adds to sums that stand there already (:func:`_adding`)
_SAID: set = set()
#: (card, t1, t2) -> the rows of the recorded rounds these kernels have there (:func:`settle`)
_ROUNDS: Dict[Tuple[int, int, int], Set[int]] = {}
#: how far the answers for a card's own experts may be from those of the 8-bit launches (1e-2, as those are from the exact result); blocks a clocked call goes through
NEAR, BLOCKS_CLOCKED = 5e-2, 3
#: a block's experts on this card: its two fields, their types, the place every expert of the model has there (-1 = none), and how often every one is asked for
Block = Tuple[torch.Tensor, torch.Tensor, int, int, torch.Tensor, torch.Tensor]


class Args(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("x", "ids", "w", "gu", "down", "add", "out", "work")), ("gu_step", ctypes.c_int64), ("down_step", ctypes.c_int64),
                *((n, ctypes.c_int32) for n in ("T", "K", "H", "I", "slots", "t1", "t2", "kind")), ("limit", ctypes.c_float), ("scale", ctypes.c_float), ("blocks", ctypes.c_int32), ("early", ctypes.c_int32), ("most", ctypes.c_int64)]


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _without(why: str) -> None:
    if why not in _SAID:
        _SAID.add(why)
        logger.warning("%s NOT IN USE: %s. A prompt's experts go through the kernels with 8-bit activations", MARK, why)


def kind_of(device: torch.device) -> Optional[str]:
    kind = gr.kind_of(device)
    return None if kind == "sm70" else kind                      # (a V100 has its own: formhp_gguf_fused_sm70)


def library_path(kind: str = "cuda", out_dir: Optional[str] = None) -> str:
    h = hashlib.sha256()
    for n in SOURCES + (("formhp_gguf_tiles_sim.cpp",) if kind == "sim" else ()):
        with open(os.path.join(gr.CSRC, n), "rb") as f:
            text = f.read()
        h.update(f"{os.path.basename(n)} {len(text)}\n".encode() + text)
    folder = out_dir or os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR", "") or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")
    return os.path.join(folder, f"libformhp_gguf_tiles{'_sim' if kind == 'sim' else ''}_{h.hexdigest()[:16]}.so")


def build(kind: str = "cuda", out_dir: Optional[str] = None) -> str:
    """The library's path; built if it is not there yet, one process at a time."""
    so = library_path(kind, out_dir)
    if os.path.exists(so):
        return so
    os.makedirs(os.path.dirname(so), exist_ok=True)
    with open(os.path.join(os.path.dirname(so), ".libformhp_gguf_tiles.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(so):
            return so
        nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
        if shutil.which("make") is None or (kind == "cuda" and nvcc is None):
            raise RuntimeError("make or nvcc not found")
        tmp = f"{so}.{os.getpid()}.tmp"
        r = subprocess.run(["make", "-C", gr.CSRC, "-f", SOURCES[0], f"{'GT_SIM_SO' if kind == 'sim' else 'GT_SO'}={tmp}", *([f"NVCC={nvcc}"] if kind == "cuda" else []), tmp], capture_output=True, text=True, timeout=600)
        if r.returncode:
            raise RuntimeError(f"build failed: {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


def load(kind: str) -> Any:
    """The library (kept), or None: said why."""
    if kind not in _LIB:
        try:
            lib = ctypes.CDLL(build(kind))
            if lib.formhp_gguf_tiles_abi() != ctypes.sizeof(Args):
                raise RuntimeError(f"ABI drift: library {lib.formhp_gguf_tiles_abi()} bytes, python {ctypes.sizeof(Args)}")
            lib.formhp_gguf_tiles_run.argtypes, lib.formhp_gguf_tiles_run.restype = [ctypes.POINTER(Args), ctypes.c_void_p], ctypes.c_int
            lib.formhp_gguf_tiles_work.argtypes, lib.formhp_gguf_tiles_work.restype = [ctypes.POINTER(Args)], ctypes.c_longlong
            _LIB[kind] = lib
        except Exception as e:  # noqa: BLE001 -- said, and the call that was there before goes on
            _LIB[kind] = None
            _without(f"its library cannot be had ({type(e).__name__}: {str(e).strip()[:600]})")
    return _LIB[kind]


def work_bytes(rows: int, top_k: int, places: int, hidden: int = gr.HIDDEN, inter: int = gr.INTER, lanes: Optional[int] = None, fp16: bool = False) -> int:
    """Bytes a call takes beside its result (the same sum as the kernel's ``work_of``), for whoever books it: 4.5 KiB a lane, whether its expert is here or not, and the rows in fp16; no more from :data:`ROWS` rows on. With ``lanes``, where
    the caller knows how many have one, 4.5 KiB for as many of them, whatever the rows are -- which then have to come in fp16 (``fp16``), or they take 10 KiB each."""
    rows = int(rows) if lanes is not None else min(int(rows), ROWS)
    everyone, r = rows * top_k, lambda v: -(-v // 256) * 256  # noqa: E731
    n = everyone if lanes is None else min(int(lanes), everyone)
    return 256 + 2 * r(places * 4) + r(min(n, n // TILE + places) * 16) + r(everyone * 4) + 2 * r(n * 4) + (0 if fp16 else r(rows * hidden * 2)) + r(n * inter * 2) + 256


def rows_without(top_k: int, places: int, hidden: int, inter: int) -> int:
    """Rows of a call the MMQ may have at once in the memory of :data:`ROWS` rows here, with the chain around it that serves on this card."""
    from flliper.srt.expfmt.formats.gguf import GGUF

    need = lambda rows: GGUF.ops.mmq_transient_bytes(GGUF, rows, hidden, inter, top_k)  # noqa: E731
    room, each = work_bytes(ROWS, top_k, places, hidden, inter), (need(2048) - need(1024)) / 1024
    return max(128, int((room - (need(1024) - 1024 * each)) / each) // 32 * 32)


def in_pieces(x: torch.Tensor, places: int, inter: int, t1: int, t2: int, ids: torch.Tensor) -> int:
    """0, or how many rows of this call the MMQ is to have at a time. A card's room is booked for these kernels, before anybody knows whether they are right on it; where they do not serve -- not right, not to be had, switched off before the
    start or while the server runs -- the MMQ has to do with it."""
    if int(t1) not in gr.TYPES or int(t2) not in gr.TYPES or not x.is_cuda or gr._ASIDE or gr._capturing():
        return 0
    rows = rows_without(int(ids.shape[1]), places, int(x.shape[1]), inter)
    return rows if int(x.shape[0]) > rows else 0


def run(x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, t1: int, t2: int, ids: torch.Tensor, w: torch.Tensor, limit: float, scale: float = 1.0, add: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None, lanes: Optional[int] = None) -> torch.Tensor:
    """fp32 ``[T, H]``. ``gu`` [places, 2 I, row bytes] (gate rows, then up), ``down`` [places, H, row bytes]: ggml blocks as the checkpoint has them. ``out``: the result goes there (fp32, contiguous) instead of into memory of its own;
    it may be ``add`` itself. ``lanes``: how many of them have an expert here, where the host knows it (the area is made for as many; with more, the sums of every row that has one are no numbers)."""
    T, H = (int(v) for v in x.shape)
    if T > ROWS and lanes is None:
        out = torch.empty((T, H), dtype=torch.float32, device=x.device) if out is None else out
        for i in range(0, T, ROWS):
            at = slice(i, i + ROWS)
            run(x[at], gu, down, t1, t2, ids[at], w[at], limit, scale, None if add is None else add[at], out[at])
        return out
    lib, K, I, dev = load(kind_of(x.device)), int(ids.shape[1]), int(gu.shape[1]) // 2, x.device
    x, ids, w = x.contiguous(), ids.to(torch.int32).contiguous(), w.to(torch.float32).contiguous()
    add = add.to(torch.float32).contiguous() if add is not None else None
    if out is None:
        out = torch.empty((T, H), dtype=torch.float32, device=dev)
    elif out.dtype != torch.float32 or tuple(out.shape) != (T, H) or not out.is_contiguous():
        raise ValueError(f"{MARK}: a result of {T} x {H} cannot go into {out.dtype} {tuple(out.shape)}")
    p, most = torch.cuda.get_device_properties(dev) if x.is_cuda else None, max(1, T * K if lanes is None else min(int(lanes), T * K))
    a = Args(x.data_ptr(), ids.data_ptr(), w.data_ptr(), gu.data_ptr(), down.data_ptr(), add.data_ptr() if add is not None else None, out.data_ptr(), None, int(gu.stride(0)), int(down.stride(0)),
             T, K, H, I, int(gu.shape[0]), int(t1), int(t2), gr.KINDS[x.dtype], float(limit), float(scale), BLOCKS * p.multi_processor_count if p else 3, int(bool(p) and p.major >= 9), most)
    need = int(lib.formhp_gguf_tiles_work(ctypes.byref(a))) + 256
    work = gr.area(dev, need)                                    # (a recorded round's: the launches before it are over when count begins)
    if work is None:
        work = torch.empty(need, dtype=torch.uint8, device=dev)
    a.work = (work.data_ptr() + 255) & ~255
    if x.is_cuda:
        with torch.cuda.device(dev):
            code = lib.formhp_gguf_tiles_run(ctypes.byref(a), gr._stream(dev))
    else:
        code = lib.formhp_gguf_tiles_run(ctypes.byref(a), None)
    if code:
        raise RuntimeError(f"{MARK}: the launch failed ({'arguments it does not take' if code == -1 else f'CUDA error {code}'})")
    return out


def takes(x: torch.Tensor, gu: Optional[torch.Tensor], down: torch.Tensor, t1: int, t3: int, t2: int, ids: torch.Tensor) -> bool:
    """Is this call this kernel's: one of the two types, on a card that has shown it right (:func:`prepare`); a recorded one (``gguf_routed``'s else) if it has as many rows as :func:`settle` has found it faster with, in the card's
    one work area: memory of its own a recording would keep for good, and nobody has booked it."""
    if gu is None or not on() or t1 != t3 or t1 not in gr.TYPES or t2 not in gr.TYPES or x.dtype not in gr.KINDS or not x.is_cuda or gr._ASIDE or int(ids.numel()) < 1:
        return False
    at = torch.cuda.current_device() if x.device.index is None else x.device.index
    if not _CHECKED.get((at, t1, t2), False):
        return False
    return not gr._capturing() or (int(ids.shape[0]) in _ROUNDS.get((at, t1, t2), ()) and gr.area(x.device, _need(x, gu, ids)) is not None)


def _need(x: torch.Tensor, gu: torch.Tensor, ids: torch.Tensor) -> int:
    return work_bytes(int(ids.shape[0]), int(ids.shape[1]), int(gu.shape[0]), int(x.shape[1]), int(gu.shape[1]) // 2)


def serves() -> bool:
    """On the current card, now, for every pair of types it was asked for?"""
    at = torch.cuda.current_device() if torch.cuda.is_available() else 0
    mine = [right for (card, *_types), right in _CHECKED.items() if card == at]
    return on() and bool(mine) and all(mine)


#: 0 = a prompt's experts out of host RAM have sums of a call's own on the 5090 again, for a measurement beside the other way in one start (default 1). ``formhp_cold_stream`` asks once a pass, at its begin; a partner card's
#: part has nothing to do with it (FLLIPER_FORMHP_PEER_SUMS). Where the start has seen a card add wrongly (:func:`adds`) it turns nothing on.
#: ONLY AS LONG AS NOBODY LIVES IN THE MEMORY OF THOSE SUMS, some 160 MiB for 8 192 rows. From the day experts are planned into it this may be read at the start alone (and leave ``formhp_pf2b_switches.NAMES``): turned in the
#: running server it would ask for memory that is not there, in the middle of a prompt.
ENV_ADD = "FLLIPER_FORMHP_GGUF_TILES_ADD"


def add_on() -> bool:
    return os.environ.get(ENV_ADD, "1").strip().lower() not in ("0", "false", "off", "no")


def adds(x: torch.Tensor, t1: int, t2: int) -> bool:
    """May a call add to the sums that stand in the window? Not where the start has seen this card do it wrong. (Whether the kernel serves at all is :func:`takes`'s.)"""
    at = 0 if not x.is_cuda else torch.cuda.current_device() if x.device.index is None else x.device.index
    return _ADDS.get((at, int(t1), int(t2)), True)


def _adding(device: torch.device, t1: int, t2: int, limit: float, made_up: Tuple[torch.Tensor, ...]) -> bool:
    """At load time: the made-up experts once more, added to sums that stand there, as a prompt's experts out of host RAM are; and as they are where the kernel may not: a call's own sums, rounded to the rows' bf16, added by torch.
    Taken if it is as near to the exact result as that is, and rows without an expert keep every bit they had (:data:`NOBODYS` more in every call: the made-up ones need not have any). Else the calls go on with sums of their own, and a
    line says so."""
    said, right, kept = [], True, []

    def direct(x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        nonlocal right
        n = int(x.shape[0])
        x, ids, w = torch.cat([x, x[:NOBODYS]]), torch.cat([ids, torch.full_like(ids[:NOBODYS], -1)]), torch.cat([w, w[:NOBODYS]])
        out, before, none = gr.standing(x, made_up), gr.standing(x, made_up), (ids < 0).all(1)
        back = run(x, gu, down, t1, t2, ids, w, limit, add=out, out=out)
        same = torch.equal(out[none], before[none])
        kept.append(f"{int(none.sum())} rows without an expert {'kept every bit' if same else 'CHANGED'}")
        right &= back is out and same and bool(none.any())       # (nobody looked at such a row: not right)
        return (out - before)[:n]

    def beside(x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = gr.standing(x, made_up)
        out += run(x, gu, down, t1, t2, ids, w, limit).to(torch.bfloat16).to(torch.float32)
        return out - gr.standing(x, made_up)

    try:
        for rows in (gr.CASE_ROWS[0], gr.CASE_ROWS[-1]):
            far, wrong = gr.distances(direct, device, rows, *made_up)
            old, _wrong = gr.distances(beside, device, rows, *made_up)
            right &= far < APART and far <= 1.25 * old and wrong > 5e-2
            said.append(f"{rows} rows {far:.1e} ({old:.1e} with sums of a call's own, {wrong:.1e} with two experts exchanged), {kept[-1]}")
        what = "from the exact result: " + ", ".join(said)
    except Exception as e:  # noqa: BLE001 -- a start does not end for a faster way
        right, what = False, f"{type(e).__name__}: {str(e).strip()[:600]}"
    (logger.info if right else logger.error)("%s-ADD %s on %s, types %d / %d: added to the sums that stand in a window; %s", MARK, "right" if right else "WRONG", device, t1, t2, what)
    if not right and "add" not in _SAID:
        _SAID.add("add")
        logger.warning("%s-ADD NOT IN USE: this card does not add a prompt's experts out of host RAM rightly where the sums stand. Every call has sums of its own, as before", MARK)
    return right


def prepare(device: torch.device, t1: int, t2: int, limit: float = 10.0, hidden: int = gr.HIDDEN, inter: int = gr.INTER) -> bool:
    """At load time, once a card and pair of types: the library, and this card's answer to made-up experts, eight rows and 130 of them (``gguf_routed.case``: every lane without an expert, place 0 full of bytes that are no numbers).
    Switched off, too: a server that is told to use it later has it."""
    if not on() and "off" not in _SAID:
        _SAID.add("off")
        logger.warning("%s off (%s=0): a prompt's experts go through the kernels with 8-bit activations, in small pieces", MARK, ENV)
    if t1 not in gr.TYPES or t2 not in gr.TYPES:
        return False
    at = 0 if device.type != "cuda" else torch.cuda.current_device() if device.index is None else device.index
    if (at, t1, t2) not in _CHECKED:
        ok, kind = False, kind_of(device)
        if kind is not None and load(kind) is not None:
            try:
                made_up, said = gr.case(t1, t2, hidden, inter, limit), []
                for rows in (gr.CASE_ROWS[0], gr.CASE_ROWS[-1]):
                    far, wrong = gr.distances(lambda x, gu, down, ids, w: run(x, gu, down, t1, t2, ids, w, limit), device, rows, *made_up)
                    said.append((far, wrong))
                ok = all(far < APART and wrong > 5e-2 for far, wrong in said)
                (logger.info if ok else logger.error)("%s %s on %s, types %d / %d; from the exact result: %s", MARK, "right" if ok else "WRONG", device, t1, t2,
                                                      ", ".join(f"{rows} rows {far:.1e} ({wrong:.1e} with two experts exchanged)" for rows, (far, wrong) in zip((gr.CASE_ROWS[0], gr.CASE_ROWS[-1]), said)))
                if not ok:
                    _without(f"its answers to made-up experts are wrong on {device}")
                else:
                    _ADDS[(at, t1, t2)] = _adding(device, t1, t2, limit, made_up)
            except Exception as e:  # noqa: BLE001 -- a start does not end for a faster kernel
                logger.error("%s FAILED on %s at its first launch: %s: %s", MARK, device, type(e).__name__, str(e).strip()[:600])
                _without(f"its first launch on {device} failed ({type(e).__name__})")
        _CHECKED[(at, t1, t2)] = ok
    return _CHECKED[(at, t1, t2)]


def drawn(often: torch.Tensor, rows: int, top_k: int, seed: int) -> torch.Tensor:
    """int64 [rows, top_k]: whom the rows of a round ask for, everyone as often as ``often`` says, no row for one twice. (Neighbouring rows of a text ask for the same experts more often than these: that speaks for the tiles.)"""
    return torch.multinomial((often.double().cpu() + 0.5).expand(rows, -1), top_k, generator=torch.Generator().manual_seed(seed))


def _tape(call: Callable[[], Any]) -> Callable[[], None]:
    """``call`` recorded -> what plays it."""
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        call()
    return g.replay


@torch.no_grad()
def _moved(device: torch.device, t1: int, t2: int, limit: float, sizes: Tuple[int, int], tape: Callable[..., Callable[[], None]]) -> Tuple[float, float, float]:
    """A round of made-up experts, recorded when no row asked for anybody, played behind that: its distance from the exact result; the same when two experts have changed places and the rows' numbers with them; and
    when the numbers are still the old ones, which has to be seen."""
    x, gu, down, asked, w, want = gr.case(t1, t2, *sizes, limit)
    gr._CASES.pop((t1, t2, *sizes, limit), None)                 # (nobody asks for it after this)
    x, gu, down, w = (v.to(device, copy=True) for v in (x, gu, down, w))
    ids, out = torch.full(tuple(asked.shape), -1, dtype=torch.int32, device=device), torch.empty(tuple(x.shape), dtype=torch.float32, device=device)
    play = tape(lambda: run(x, gu, down, t1, t2, ids, w, limit, out=out))

    def off() -> float:
        out.fill_(float("nan"))
        play()
        far = float((out.cpu().double() - want).norm() / want.norm())
        return far if far == far else float("inf")

    ids.copy_(asked)
    first = off()
    for field in (gu, down):
        field[[1, 2]] = field[[2, 1]]
    stale = off()
    ids.copy_(torch.where(asked == 1, 2, torch.where(asked == 2, 1, asked)))
    return first, off(), stale


@torch.no_grad()
def settle(blocks: Sequence[Block], rows: Sequence[int], top_k: int, limit: float, times: Optional[Callable[..., List[float]]] = None, sizes: Tuple[int, int] = (gr.HIDDEN, gr.INTER),
           tape: Callable[..., Callable[[], None]] = _tape) -> Dict[Tuple[int, int, int], bool]:
    """(types of the two fields, rows of a recorded round) -> do these kernels have it on this card? Asked from the widest round down to the first that stays: the fewer rows, the fewer of them share an expert. Before anything
    is recorded, behind ``gguf_wide.settle``: the other way is the one that serves by then."""
    chosen: Dict[Tuple[int, int, int], bool] = {}
    blocks = [b for b in blocks if (int(b[1].shape[1]), int(b[0].shape[1])) == (sizes[0], 2 * sizes[1])]          # (the other way is compiled for these alone)
    if not blocks or not rows:
        return chosen
    device = blocks[0][0].device
    at = 0 if device.type != "cuda" else torch.cuda.current_device() if device.index is None else device.index
    pairs = sorted({(int(b[2]), int(b[3])) for b in blocks}, reverse=True)
    for pair in pairs:
        _ROUNDS.pop((at, *pair), None)
    off = os.environ.get(ENV_ROUNDS, "1").strip().lower() in ("0", "false", "off", "no")
    why = f"{ENV_ROUNDS}=0" if off else f"{ENV}=0" if not on() else f"{gr.ENV}=0" if not gr.on() else ""
    pairs = [p for p in pairs if _CHECKED.get((at, *p), False) and gr._CHECKED.get((at, *p), False)]
    if why or not pairs:
        logger.info("%s no recorded round on %s (%s): all by the launches of %s, %d rows at a time", MARK, device, why or "not both ways serve there", gr.MARK, gr.ROWS)
        return chosen
    if times is None:
        from flliper.srt.models.deepseek_v41_small import card_times as times
    t0, said, area, owner = time.perf_counter(), [], gr.area_bytes(), dict(gr._OWNER)
    try:
        for t1, t2 in pairs:
            first, after, stale = _moved(device, t1, t2, limit, sizes, tape)
            if not (max(first, after) < APART and stale > 5e-2):
                raise ValueError(f"types {t1} / {t2}: a recording is {first:.1e} from the exact result of made-up experts, {after:.1e} when two of them have changed places ({stale:.1e} by their old numbers)")
            said.append(f"types {t1} / {t2} (a recording {first:.1e} from the exact result, {after:.1e} when two experts have moved)")
            mine = [b for b in blocks if (int(b[2]), int(b[3])) == (t1, t2)]
            most = max(int(b[0].shape[0]) for b in mine)
            mine = mine[:: -(-len(mine) // BLOCKS_CLOCKED)]
            for T in sorted(set(rows), reverse=True):
                need = work_bytes(T, top_k, most, *sizes)
                if need > area:                                  # (a recording has no other)
                    said.append(f"{T}: stays, it would work in {need} bytes and the area has {area}")
                    chosen[t1, t2, T] = False
                    continue
                old, new, experts, entries = _clock(mine, T, top_k, limit, times)
                chosen[t1, t2, T] = new < old
                said.append(f"{T}: {old:.0f} / {new:.0f}{' -> tiles' if new < old else ' (stays, and so do shorter ones)'} ({experts:.0f} experts, {entries:.0f} rows that ask)")
                if not new < old:
                    break
    except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster kernel
        logger.error("%s NO RECORDED ROUND on %s: %s: %s; all by the launches of %s, as before", MARK, device, type(exc).__name__, str(exc).strip()[:400], gr.MARK)
        return {}
    finally:
        gr._OWNER.clear(), gr._OWNER.update(owner)               # (the area is for the stream of the first round, not for this one's)
    for (t1, t2, T), faster in chosen.items():
        if faster:
            _ROUNDS.setdefault((at, t1, t2), set()).add(T)
    logger.info("%s recorded rounds on %s, us a block by their rows, the launches of %s / these: %s | %d of %d are these kernels', %.1f s (%s=0: none)", MARK, device, gr.MARK, ", ".join(said), sum(chosen.values()), len(chosen),
                time.perf_counter() - t0, ENV_ROUNDS)
    return chosen


def _clock(blocks: Sequence[Block], rows: int, top_k: int, limit: float, times: Callable[..., List[float]]) -> Tuple[float, float, float, float]:
    """(us a block by ``gguf_routed``'s launches, by these, experts a block and rows that ask for them), a round of ``rows`` rows with these blocks' experts. An error if the two answers are not the same but for the 8 bits."""
    g, device = torch.Generator().manual_seed(rows), blocks[0][0].device
    x = torch.randn((rows, int(blocks[0][1].shape[1])), generator=g, dtype=torch.float32).to(device, torch.bfloat16)
    w = (torch.rand((rows, top_k), generator=g, dtype=torch.float32) + 0.1).to(device)          # (by name: a loader may have set the model's own type for all of torch, and the clock would time the way back to fp32)
    calls, experts, entries = [], 0, 0
    for i, (gu, down, t1, t2, places, often) in enumerate(blocks):
        ids = places.cpu().to(torch.int32)[drawn(often, rows, top_k, 1000 * rows + i)]
        experts, entries = experts + int(ids[ids >= 0].unique().numel()), entries + int((ids >= 0).sum())
        calls.append((x, gu, down, int(t1), int(t2), ids.to(device), w, limit))
    for c in calls:
        a, b = gr.rounds(*c).double(), run(*c).double()
        far = float((a - b).norm() / a.norm().clamp_min(1e-30))
        if not far < NEAR:
            raise ValueError(f"types {c[3]} / {c[4]}, {rows} rows: {far:.1e} from the answers of {gr.MARK}")
    old, new = times([lambda: [gr.rounds(*c) for c in calls], lambda: [run(*c) for c in calls]], device, ahead=lambda: gr.rounds(*calls[0]))
    n = len(calls)
    return old / n, new / n, experts / n, entries / n


def at_construction(arenas: Mapping[int, Any], places: Callable[[int], Any], often: Any, rows: Optional[Sequence[int]], top_k: int) -> Dict[Tuple[int, int, int], bool]:
    """formhp_construct.construct_rank's one line, on every card with fields of its own, when they are full and nothing is recorded: :func:`settle` for them. ``places``: a layer -> the place of every expert of the model here, -1 = none;
    ``often`` [layers, experts of the model]: how often the recorded popularity has them asked for, None = all alike; ``rows``: those of the rounds that will be recorded. Nothing for other formats than this one's. Never raises."""
    try:
        mine = {l: a for l, a in arenas.items() if getattr(a, "w13", None) is not None and getattr(a, "t1", None) in gr.TYPES and getattr(a, "t2", None) in gr.TYPES and a.t1 == getattr(a, "t3", None)}
        if not mine or not rows:
            return {}
        from flliper.srt.expfmt.kernel_impl.gguf_arena import activation_limit

        blocks = []
        for l in sorted(mine):
            a, at = mine[l], torch.as_tensor(places(l)).to(torch.int32)
            blocks.append((a.w13, a.w2, int(a.t1), int(a.t2), at, torch.ones(len(at), dtype=torch.float64) if often is None else torch.as_tensor(often[l], dtype=torch.float64)))
        if often is None:
            logger.info("%s: there is no list of how often the experts are asked for; the recorded rounds are clocked as if all were alike", MARK)
        return settle(blocks, [int(r) for r in rows], int(top_k), activation_limit())
    except Exception as exc:  # noqa: BLE001 -- the launches before are always there
        logger.error("%s: the recorded rounds could not be looked at (%s: %s); all by the launches of %s, as before", MARK, type(exc).__name__, str(exc).strip()[:400], gr.MARK)
        return {}
