# SPDX-License-Identifier: Apache-2.0
"""A DeepSeek-V4.1 prompt's attention through Basalt's fused kernel (layers/moe/formhp_csrc/formhp_ds41_attn.cuh), on the 5090 and the 3080, and through the same launch laid out for the tensor cores of a Tesla
V100 (formhp_ds41_attn_sm70.cuh), which the V100's own compiler builds (``formhp_v100_launch``).

WHY. ``deepseek_v41_attend`` (ExLlamaV3's, through Triton) runs a program for every 16 of a token's 64 heads, and each of the four loads and unpacks the token's 512 picked rows anew: 61 % of what the loop
over them executes. Of the 23 ms a block's attention and its three products took for 8 192 tokens on the 5090 12.1 were this launch, 3.7 times what its products need. Basalt's runs two blocks a
token, reads a row twice, keeps all sixteen warps at the products and wants half the registers: 268 000 instructions a token as it stands here where the other one has 977 000 (both compiled for the 5090 and
counted, window and 512 picks). What its products need at the least on that card is then what is left: 3.3 ms for 8 192 tokens with sums in fp32, 1.6 in fp16.

Third-party projects: Basalt v0.10.0 (MIT), src/models/deepseek41/kernels/prefill_attn.cu, mqa_tc_helpers.cuh, cache_rows.cuh -- taken over, with its licence in the header; what is ours is named there. The loader
follows formhp_round_tail.py: the library is kept by the hash of its sources (:func:`sources`), ``python -m flliper.srt.prebuild`` builds it ahead of the first start, and one that is missing is built on a thread of its own.
No pass waits for it: the Triton launch serves until it is there, and for good where it cannot be had. That is said once, with the reason and the price (:func:`_without`).

``FLLIPER_DS41_PROMPT_KERNEL`` (read at every call, also from the switch file): 1, the default = this kernel, its products adding up in fp32 as Triton's do: as far from fp64 as that launch (0.7 to 1.0 % of
the values another step of e4m3, both). 16 = adding up in fp16, 32 values at a time, as Basalt has it: 1.2 to 2.4 %; a V100 adds up in fp32 all the same. 0 = the Triton launch, as before."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-ATTN", "FLLIPER_DS41_PROMPT_KERNEL"
CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "layers", "moe", "formhp_csrc")
MAKEFILE = "formhp_ds41_attn.mk"
#: kind -> (library, the Makefile's name for it, the file it is compiled from)
KINDS = {"cuda": ("libformhp_ds41_attn", "DA_SO", "formhp_ds41_attn.cu"), "sim": ("libformhp_ds41_attn_sim", "DA_SIM_SO", "formhp_ds41_attn_sim.cpp")}
#: the V100's: the file, what it includes, the library, the word that names a prebuilt one
SM70 = ("formhp_ds41_attn_sm70.cu", ("formhp_ds41_attn_sm70.cuh", "formhp_ds41_attn.cuh", "formhp_ds41_streams.cuh"), "libformhp_ds41_attn_sm70", "FLLIPER_DS41_ATTN_SM70_SO")
#: what a prompt pays where the Triton launch has to serve
PRICE = "the wide pieces of a long prompt take about 7 % longer"
#: what the kernel is written for: heads, their width, how many of its values turn, values under a scale of a compressed row
HEADS, DIM, TURN, BLOCK = 64, 512, 64, 16
#: a library here stands for the card's: the tests' host simulation takes tensors in RAM
SIM: Optional[Any] = None

_LOCK = threading.Lock()
_LIB: Dict[str, Any] = {}                                        # "cuda" / "sm70" -> the library, or None = it cannot be had (said once)
_THREAD: Optional[threading.Thread] = None
_CHECKED: Dict[int, bool] = {}                                   # card -> its answers on made-up tokens are the torch form's
_SAID: set = set()                                               # what has been said once
_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.M)


class Args(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("q", "c", "s", "near", "table", "pick", "seen", "sink", "out")), ("first", ctypes.c_int64),
                *((n, ctypes.c_int32) for n in ("T", "own", "window", "G")), ("scale", ctypes.c_float), ("acc", ctypes.c_int32)]


def adds_up_in() -> int:
    """32 or 16 = the bits the products add up in, 0 = the Triton launch."""
    said = os.environ.get(ENV, "1").strip().lower()
    return 0 if said in ("0", "false", "off", "no") else 16 if said == "16" else 32


def kind_of(device: torch.device) -> Optional[str]:
    """The library that has code for the card: ``cuda`` from sm_86 and from sm_120 on, ``sm70`` for a V100; None = none has."""
    major, minor = torch.cuda.get_device_capability(device)
    return "cuda" if major == 12 or (major == 8 and minor >= 6) else "sm70" if (major, minor) == (7, 0) else None


def served(device: torch.device) -> bool:
    return kind_of(device) is not None


def _without(why: str) -> None:
    """The Triton launch serves in this kernel's place: said once a reason, with what it costs."""
    if why not in _SAID:
        _SAID.add(why)
        logger.warning("%s NOT IN USE: %s. A prompt's attention goes through the Triton launch instead: the answers are as good, but %s", MARK, why, PRICE)


def apart(got: torch.Tensor, want: torch.Tensor) -> float:
    """The distance of ``got`` from ``want`` as a part of it; where there is no number, as far as can be: ``max(0.0, nan)`` is 0.0, and the largest of several distances would say that all is well."""
    far = float((got.float() - want).norm() / want.norm())
    return far if far == far else float("inf")


def sources(kind: str = "cuda") -> Tuple[str, ...]:
    """What the library is made of: the Makefile, the file it compiles, and every file of ours that is included from there, however deep. Read from the files themselves, for a list kept by hand forgets one: a library
    of other sources has another name and is never taken for this one."""
    found: List[str] = [MAKEFILE]
    todo = [KINDS[kind][2]]
    while todo:
        name = todo.pop()
        if name in found:
            continue
        found.append(name)
        with open(os.path.join(CSRC, name), encoding="utf-8") as f:
            beside = [os.path.normpath(os.path.join(os.path.dirname(name), n)) for n in _INCLUDE.findall(f.read())]
        todo += [n for n in beside if os.path.exists(os.path.join(CSRC, n))]
    return tuple(found)


def library_path(kind: str = "cuda", out_dir: Optional[str] = None) -> str:
    """Where the library of the sources as they are now lies, or would lie."""
    folder = out_dir or os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR", "") or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")
    h = hashlib.sha256()
    for n in sorted(sources(kind)):
        with open(os.path.join(CSRC, n), "rb") as f:
            text = f.read()
        h.update(f"{n} {len(text)}\n".encode() + text)
    return os.path.join(folder, f"{KINDS[kind][0]}_{h.hexdigest()[:16]}.so")


def build(kind: str = "cuda", extra: str = "", out_dir: Optional[str] = None) -> Tuple[str, str]:
    """(the library's path, what the compiler said) -- made once a hash of its sources, one process at a time."""
    stem, var, _file = KINDS[kind]
    so = library_path(kind, out_dir)
    folder = os.path.dirname(so)
    os.makedirs(folder, exist_ok=True)
    if os.path.exists(so) and not extra:
        return so, ""
    with open(os.path.join(folder, f".{stem}.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(so) and not extra:
            return so, ""
        nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
        if shutil.which("make") is None or (kind == "cuda" and nvcc is None):
            raise RuntimeError("make or nvcc not found")
        tmp = f"{so}.{os.getpid()}.tmp"
        r = subprocess.run(["make", "-C", CSRC, "-f", MAKEFILE, f"{var}={tmp}", *([f"NVCC={nvcc}"] if kind == "cuda" else []), *([f"DA_EXTRA={extra}"] if extra else []), tmp], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"build failed: {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
        return so, r.stdout + r.stderr


def build_library(kind: str = "cuda") -> str:
    """The library, built if it is not there yet; -> its path (what ``flliper.srt.prebuild`` calls)."""
    return build(kind)[0]


def build_sm70(log: Any = None) -> str:
    """The V100's library through its own compiler and cache (``formhp_v100_launch``)."""
    from flliper.srt.layers.moe import formhp_v100_launch as VL

    cu, beside, stem, env = SM70
    return VL._build_so(os.path.join(CSRC, cu), [os.path.join(CSRC, n) for n in beside], stem, env, "a DeepSeek-V4.1 prompt's attention", log)


def load(kind: str = "cuda") -> Any:
    """``sim`` / ``sim70``: the host simulation of either launch."""
    lib = ctypes.CDLL(build_sm70() if kind == "sm70" else build("sim" if kind == "sim70" else kind)[0])
    name = "formhp_ds41_attn_sim" if kind in ("sim", "sim70") else "formhp_ds41_attn"
    abi, run = getattr(lib, name + "_abi"), getattr(lib, name + ("_sm70_run" if kind == "sim70" else "_run"))
    if abi() != ctypes.sizeof(Args):
        raise RuntimeError(f"ABI drift: library {abi()} bytes, python {ctypes.sizeof(Args)}")
    run.argtypes, run.restype = [ctypes.POINTER(Args), ctypes.c_void_p], ctypes.c_int
    run.lib = lib                                                # (deepseek_v41_streams: its launches stand in the same library)
    return run


def _bring(kind: str = "cuda") -> None:
    t0, got = time.perf_counter(), None
    try:
        got = load() if kind == "cuda" else load(kind)
        logger.info("%s ready after %.1f s: a prompt's attention through Basalt's kernel (%s=0 = the Triton launch)", MARK, time.perf_counter() - t0, ENV)
    except Exception as e:  # noqa: BLE001 -- said, and the Triton launch goes on
        _without(f"its library cannot be had ({type(e).__name__}: {str(e).strip()[:600]}); python -m flliper.srt.prebuild builds it before a start")
    _LIB[kind] = got


def prepare(device: torch.device, wait: bool = False) -> None:
    """Build (some 5 s, once a version of the sources) and load beside the start. The thread runs a compiler and a dlopen, no call of CUDA's: it disturbs no recording."""
    global _THREAD
    if not served(device):
        _without(f"the library has code for compute capability 7.0, 8.6 and up and 12.0 and up, {device} has {'.'.join(str(v) for v in torch.cuda.get_device_capability(device))}")
        return
    kind = kind_of(device)
    with _LOCK:
        if kind not in _LIB and (_THREAD is None or not _THREAD.is_alive()):
            _THREAD = threading.Thread(target=_bring, args=(kind,), name="ds41-attn-build", daemon=True)
            _THREAD.start()
    if wait and _THREAD is not None:
        _THREAD.join()


def warm(device: torch.device) -> None:
    """At the start's end: the card loads the kernels and answers for made-up tokens, if the library is there by then (else at its first call)."""
    if served(device) and _LIB.get(kind_of(device)) is not None:
        _right(device)


def _right(device: torch.device) -> bool:
    """Once a card: three made-up tokens, against the torch form. A card whose answers are others, or that refuses the launch, keeps to Triton."""
    at = torch.cuda.current_device() if device.index is None else device.index
    if at not in _CHECKED:
        try:
            _CHECKED[at] = _probe(device)
        except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster kernel: said, and the Triton launch goes on
            _CHECKED[at] = False
            logger.error("%s FAILED on %s at its first launch: %s: %s", MARK, device, type(exc).__name__, str(exc).strip()[:600])
            _without(f"its first launch on {device} failed ({type(exc).__name__})")
    return _CHECKED[at]


def _probe(device: torch.device) -> bool:
    from flliper.srt.models import deepseek_v41 as D

    t0, g = time.perf_counter(), torch.Generator("cpu").manual_seed(1)
    made = lambda *shape: torch.randn(shape, generator=g, device="cpu", dtype=torch.float32).to(device)  # noqa: E731
    T, first, sink, a = 3, 131, made(HEADS), made(3, TURN // 2)
    q, near, table = made(T, HEADS, DIM).half(), D.quant_e4m3(made(first + T, DIM)).half(), D.pack_rows(made(700, DIM))
    pick, seen = torch.arange(1, 513, device=device).expand(T, -1).contiguous(), torch.tensor([700, 300, 0], device=device)
    rope = type("Turn", (), {"dim": TURN})()
    rows = torch.cat([near.float().unfold(0, 128, 1)[first + torch.arange(T, device=device) - 127].transpose(1, 2), D.unpack_rows(table[pick.flatten()]).view(T, 512, DIM)], 1)
    s = D.Rope.turn(rope, q.float(), (a.cos(), a.sin())) @ rows.transpose(1, 2) * DIM ** -0.5
    s[..., 128:].masked_fill_((pick >= seen[:, None])[:, None], -torch.inf)
    s = torch.cat([s, sink[None, :, None].expand(T, -1, 1)], -1).softmax(-1)[..., :-1]
    want, off = D.quant_e4m3(D.Rope.turn(rope, s @ rows, (a.cos(), a.sin()), back=True).reshape(T, 8, -1)).transpose(0, 1), []
    for acc in (32, 16):
        got = _launch(_LIB[kind_of(device) if device.type == "cuda" else "cuda"], acc, q, (a.cos(), a.sin()), near, first, sink, DIM ** -0.5, 128, 8, table, pick, seen)
        off.append(apart(got, want) if got is not None else torch.inf)
    right = all(v < 2e-2 for v in off)
    (logger.info if right else logger.error)("%s %s on %s: %.1e and %.1e from the torch form (sums in fp32, fp16), %.0f ms", MARK, "right" if right else "WRONG", device, *off,
                                                    1e3 * (time.perf_counter() - t0))
    if not right:
        _without(f"its answers to made-up tokens are wrong on {device}")
    return right


def _launch(run: Any, acc: int, q, turn, near, first, sink, scale, window, groups, table, pick, seen) -> Optional[torch.Tensor]:
    T, own = int(q.shape[0]), 0 if pick is None else int(pick.shape[1])
    q, near, sink, (c, s) = q.to(torch.float16).contiguous(), near.to(torch.float16).contiguous(), sink.float().contiguous(), (v.float().contiguous() for v in turn)
    if own:
        pick, seen = pick.long().contiguous(), seen.long().contiguous()
    out = torch.empty((groups, T, HEADS // groups * DIM), dtype=torch.float16, device=q.device)
    ptr = lambda v: v.data_ptr() if own else None  # noqa: E731
    a = Args(q.data_ptr(), c.data_ptr(), s.data_ptr(), near.data_ptr(), ptr(table), ptr(pick), ptr(seen), sink.data_ptr(), out.data_ptr(), int(first), T, own, int(window), HEADS // groups, float(scale), acc)
    if q.is_cuda:
        with torch.cuda.device(q.device):
            code = run(ctypes.byref(a), torch.cuda.current_stream(q.device).cuda_stream)
    else:
        code = run(ctypes.byref(a), None)
    if code == -1:
        return None
    if code:
        raise RuntimeError(f"{MARK}: the launch failed, CUDA error {code}")
    return out


def attend(q: torch.Tensor, turn, rope_dim: int, near: torch.Tensor, first: int, sink: torch.Tensor, scale: float, window: int, groups: int, table=None, pick=None, seen=None,
           block: int = BLOCK) -> Optional[torch.Tensor]:
    """``deepseek_v41_kernels.attend``'s answer, or None: not this kernel's tokens, switched off, or not there (yet). Nothing has been launched then."""
    acc = adds_up_in()
    if not acc:
        return None
    if tuple(q.shape[1:]) != (HEADS, DIM) or rope_dim != TURN or HEADS % groups or (pick is not None and (block != BLOCK or int(table.shape[1]) != DIM // 2 + DIM // BLOCK or not table.is_contiguous())):
        _without(f"it is written for {HEADS} heads x {DIM} values, {TURN} of them turned, and was asked for {tuple(q.shape[1:])}, {rope_dim}, {groups} output groups"
                 + ("" if pick is None else f", compressed rows of {int(table.shape[1])} bytes with a scale a {block} values{'' if table.is_contiguous() else ', not in one piece'}"))
        return None
    if not q.is_cuda:
        return None if SIM is None else _launch(SIM, acc, q, turn, near, first, sink, scale, window, groups, table, pick, seen)
    kind = kind_of(q.device)
    run = _LIB.get(kind)
    if run is None:
        if kind not in _LIB:
            prepare(q.device)
            if _THREAD is not None:
                _without("its library is still being built; it serves as soon as it is there")
        return None
    if not served(q.device) or not _right(q.device):
        return None
    got = _launch(run, acc, q, turn, near, first, sink, scale, window, groups, table, pick, seen)
    if got is None:
        _without(f"the launch does not take a window of {window} rows with {0 if pick is None else int(pick.shape[1])} picks a token")
    return got
