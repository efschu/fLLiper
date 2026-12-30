# SPDX-License-Identifier: Apache-2.0
"""The routed experts of a decode round from IQ1_S / IQ2_XXS blocks in five launches a layer (layers/moe/formhp_csrc/formhp_gguf_routed.cuh), on the 5090, the 3080 and the V100.

WHY. The tier call of ``gguf_arena`` runs llama.cpp's products one by one: a routing, three small launches of ours, two or three products that quantise their input by themselves -- about ten launches a layer, and the mmvq form
computes a lane whose expert is on another card on place 0. A round of DeepSeek-V4.1 is 40 layers of one to six rows; there the launches cost as much as the experts. This kernel plans the round on the card: every expert held here
once, with the rows that ask for it, two rows of the first matrix a warp. A lane without an expert here is never read.

WHAT IT GIVES (made-up experts of the real size, more than any cache holds; us a layer of three rows with six experts each, all of them on the card; IQ1_S alone / with an IQ2_XXS down / IQ2_XXS alone):

                    5090                3080
    this            108 / 117 / 133     277 / 295 / 367
    one by one      151 / 165 / 187     420 / 454 / 458
    EXL3 2.5 bit    214                 641

and on a V100 with one of the six experts there 83 / 86 / 100, where the one-by-one call takes 411 / 431 / 485 (it computes all six) and EXL3 273.

The numbers are llama.cpp's: activations in 8 bits, 32 to a scale, exact integer products, sums in fp32; the activation with the boot's limit (``ExpertKind.clamp``).

A short piece of a prompt goes through it ``ROWS`` rows at a time (:func:`rounds`): the MMQ starts all 384 experts whatever the piece has, 14 ms a layer on the 5090 and 47 on the 3080. From ``FLLIPER_FORMHP_GGUF_ROUTED_ROWS`` (384) rows on
that is spread over enough of them, and the MMQ takes the call.

Third-party projects: Basalt v0.10.0 (MIT) -- the two product kernels taken over; ExTV/basalt-deepseek-5090-4070 (MIT) -- two blocks a multiprocessor on older cards; llama.cpp (MIT) -- formats and grids. What is ours stands in the
kernel's head.

The library is kept by the hash of its sources, built by nvcc at load time (some 15 s, once) or found prebuilt in ``FLLIPER_FORMHP_GRAPH_LIB_DIR``; a V100 takes its own compiler's (``formhp_v100_launch``). Where it cannot be had, or
its answers to made-up experts are wrong on a card, the old call serves: said once, with the reason. ``FLLIPER_FORMHP_GGUF_ROUTED`` = 0 switches it off (read at every call)."""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import functools
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)
MARK, ENV, ENV_ROWS = "GGUF-ROUTED", "FLLIPER_FORMHP_GGUF_ROUTED", "FLLIPER_FORMHP_GGUF_ROUTED_ROWS"
CSRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "layers", "moe", "formhp_csrc"))
SOURCES = ("formhp_gguf_routed.mk", "formhp_gguf_routed.cu", "formhp_gguf_routed.cuh", "formhp_gguf_routed_steps.cuh", "formhp_gguf_unpack.cuh", "../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h")
#: 0: a start computes the exact results its cards are held against anew (:func:`exact_kept`)
ENV_KEPT = "FLLIPER_FORMHP_GGUF_EXACT_KEPT"
#: names a prebuilt library for the V100
ENV_SM70 = "FLLIPER_GGUF_ROUTED_SM70_SO"
#: the types it reads -> (values, bytes) of a block; the widths it is compiled for; the most rows / lanes a call has
TYPES, HIDDEN, INTER, ROWS, LANES = {19: (256, 50), 16: (256, 66)}, 5120, 2304, 32, 256
#: experts side by side in the grid. Every one of them has 448 blocks, whether he is there or not, and a block that finds nobody has unpacked its table before it knows; with more experts than places a block has several of
#: them one behind the other. So this many where nobody has asked the card (:mod:`gguf_side` does, for the rounds that are recorded: :data:`SIDE`)
GROUPS = 8
#: (card, t1, t2, rows of a round) -> how many instead
SIDE: Dict[Tuple[int, int, int, int], int] = {}
_AS_BEFORE = [0]

_LIB: Dict[str, Any] = {}                                        # "cuda" / "sm70" / "sim" -> the library, None = it cannot be had
_CHECKED: Dict[Tuple[int, int, int], bool] = {}                  # (card, t1, t2) -> its answers are the exact ones
#: one work area a card, for the widest call (:func:`area_bytes`), made in :func:`prepare`. The recorded rounds share it: they run one behind the other on one stream, and a layer is over before the next begins. A call that is not
#: recorded takes memory of its own from the allocator, so it can disturb no round, whatever stream it is on; so does one recorded on another stream than the first (:data:`_OWNER`)
_WORK: Dict[torch.device, torch.Tensor] = {}
#: card -> the stream whose recordings have the area
_OWNER: Dict[torch.device, int] = {}
#: (card, types of the two matrices, rows of the round) -> other launches for that call, of the same arguments (:mod:`gguf_wide`, which found them faster at the start)
INSTEAD: Dict[Tuple[int, int, int, int], Any] = {}
_SAID: set = set()
_ASIDE = False                                                   # the start asks the products of a long call with a short one


class Args(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("x", "ids", "w", "gu", "down", "add", "out", "work")), ("gu_step", ctypes.c_int64), ("down_step", ctypes.c_int64),
                *((n, ctypes.c_int32) for n in ("T", "K", "H", "I", "slots", "t1", "t2", "kind")), ("limit", ctypes.c_float), ("scale", ctypes.c_float), ("groups", ctypes.c_int32), ("early", ctypes.c_int32)]


KINDS = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def most_rows() -> int:
    """The longest call :func:`takes`; none beyond a round's while :func:`check_prompt` asks the products behind it."""
    return ROWS if _ASIDE else max(ROWS, int(os.environ.get(ENV_ROWS, "") or 384))


def _without(why: str) -> None:
    if why not in _SAID:
        _SAID.add(why)
        logger.warning("%s NOT IN USE: %s. A decode round's experts go through llama.cpp's products one by one: as good, but slower", MARK, why)


def kind_of(device: torch.device) -> Optional[str]:
    """The library that has code for the card: ``cuda`` from sm_86 and from sm_120 on, ``sm70`` for a V100."""
    if device.type != "cuda":
        return "sim"
    major, minor = torch.cuda.get_device_capability(device)
    return "cuda" if major == 12 or (major == 8 and minor >= 6) else "sm70" if (major, minor) == (7, 0) else None


def _folder() -> str:
    return os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR", "") or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")


def library_path(kind: str = "cuda", out_dir: Optional[str] = None) -> str:
    h = hashlib.sha256()
    for n in SOURCES + (("formhp_gguf_routed_sim.cpp",) if kind == "sim" else ()):
        with open(os.path.join(CSRC, n), "rb") as f:
            text = f.read()
        h.update(f"{os.path.basename(n)} {len(text)}\n".encode() + text)
    return os.path.join(out_dir or _folder(), f"libformhp_gguf_routed{'_sim' if kind == 'sim' else ''}_{h.hexdigest()[:16]}.so")


def build(kind: str = "cuda", out_dir: Optional[str] = None) -> str:
    """The library's path; built if it is not there yet, one process at a time."""
    if kind == "sm70":
        from flliper.srt.layers.moe import formhp_v100_launch as VL

        return VL._build_so(os.path.join(CSRC, SOURCES[1]), [os.path.join(CSRC, n) for n in SOURCES[2:]], "libformhp_gguf_routed_sm70", ENV_SM70, "the GGUF experts of a decode round", None)
    so = library_path(kind, out_dir)
    if os.path.exists(so):
        return so
    os.makedirs(os.path.dirname(so), exist_ok=True)
    with open(os.path.join(os.path.dirname(so), ".libformhp_gguf_routed.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(so):
            return so
        nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
        if shutil.which("make") is None or (kind == "cuda" and nvcc is None):
            raise RuntimeError("make or nvcc not found")
        tmp = f"{so}.{os.getpid()}.tmp"
        r = subprocess.run(["make", "-C", CSRC, "-f", SOURCES[0], f"{'GR_SIM_SO' if kind == 'sim' else 'GR_SO'}={tmp}", *([f"NVCC={nvcc}"] if kind == "cuda" else []), tmp], capture_output=True, text=True, timeout=600)
        if r.returncode:
            raise RuntimeError(f"build failed: {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


def load(kind: str) -> Any:
    """The library (kept), or None: said why."""
    if kind not in _LIB:
        try:
            lib = ctypes.CDLL(build(kind))
            if lib.formhp_gguf_routed_abi() != ctypes.sizeof(Args):
                raise RuntimeError(f"ABI drift: library {lib.formhp_gguf_routed_abi()} bytes, python {ctypes.sizeof(Args)}")
            lib.formhp_gguf_routed_run.argtypes, lib.formhp_gguf_routed_run.restype = [ctypes.POINTER(Args), ctypes.c_void_p], ctypes.c_int
            lib.formhp_gguf_routed_work.argtypes, lib.formhp_gguf_routed_work.restype = [ctypes.c_int] * 4, ctypes.c_longlong
            _LIB[kind] = lib
        except Exception as e:  # noqa: BLE001 -- said, and the old call goes on
            _LIB[kind] = None
            _without(f"its library cannot be had ({type(e).__name__}: {str(e).strip()[:600]})")
    return _LIB[kind]


def side_by_side(at: int, t1: int, t2: int, rows: int) -> int:
    return GROUPS if _AS_BEFORE[0] else SIDE.get((int(at), int(t1), int(t2), int(rows)), GROUPS)


@contextlib.contextmanager
def side_aside():
    """Inside: :data:`GROUPS` everywhere. For the second recording of a round (formhp_peer_graph.peer_both_rows)."""
    _AS_BEFORE[0] += 1
    try:
        yield
    finally:
        _AS_BEFORE[0] -= 1


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _stream(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream) if device.type == "cuda" else 0


def work_bytes(rows: int, top_k: int, hidden: int = HIDDEN, inter: int = INTER) -> int:
    """Bytes of the work area of a round of ``rows`` rows (the same sum as the kernel's ``work_of``), for whoever books it."""
    n, r = rows * top_k, lambda v: -(-v // 256) * 256  # noqa: E731
    return r(8 + 4 * (4 * LANES + 1)) + r(rows * hidden // 32 * 36) + r(n * 8 * inter) + r(n * inter // 32 * 36) + r(n * 4 * hidden)


def area_bytes() -> int:
    """Bytes of the one work area of a card: ``ROWS`` rows, ``LANES`` lanes."""
    return work_bytes(ROWS, LANES // ROWS) + 256


def area(device: torch.device, n: int) -> Optional[torch.Tensor]:
    """In a recording: the card's one work area, if it has ``n`` bytes and is this stream's (:data:`_WORK`). None: there is none for this call."""
    work = _WORK.get(device) if _capturing() and _OWNER.setdefault(device, _stream(device)) == _stream(device) else None
    return work if work is not None and int(work.numel()) >= n else None


def run(x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, t1: int, t2: int, ids: torch.Tensor, w: torch.Tensor, limit: float, scale: float = 1.0, add: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """fp32 ``[T, H]``: over the lanes with a place in ``ids`` the sum of ``w * expert(x)``. ``gu`` [places, 2 I, row bytes] (gate rows, then up), ``down`` [places, H, row bytes]: ggml blocks as the checkpoint has them. Launches only,
    nothing is waited for: it may be recorded. ``out``: the result goes there (fp32, contiguous) instead of into memory of its own."""
    kind = kind_of(x.device)
    lib = load(kind)
    (T, H), K, I = x.shape, int(ids.shape[1]), int(gu.shape[1]) // 2
    x, ids, w = x.contiguous(), ids.to(torch.int32).contiguous(), w.to(torch.float32).contiguous()
    add = add.to(torch.float32).contiguous() if add is not None else None
    n = int(lib.formhp_gguf_routed_work(T, K, H, I))
    work = area(x.device, n + 256)
    if work is None:                                             # (in a recording nobody prepared: memory that belongs to that recording)
        work = torch.empty(n + 256, dtype=torch.uint8, device=x.device)
    if out is None:
        out = torch.empty((T, H), dtype=torch.float32, device=x.device)
    elif out.dtype != torch.float32 or tuple(out.shape) != (T, H) or not out.is_contiguous():
        raise ValueError(f"{MARK}: a result of {T} x {H} cannot go into {out.dtype} {tuple(out.shape)}")
    early = kind == "cuda" and torch.cuda.get_device_capability(x.device)[0] >= 9
    at = 0 if not x.is_cuda else torch.cuda.current_device() if x.device.index is None else x.device.index
    a = Args(x.data_ptr(), ids.data_ptr(), w.data_ptr(), gu.data_ptr(), down.data_ptr(), add.data_ptr() if add is not None else None, out.data_ptr(), (work.data_ptr() + 255) & ~255, int(gu.stride(0)), int(down.stride(0)),
             T, K, H, I, int(gu.shape[0]), int(t1), int(t2), KINDS[x.dtype], float(limit), float(scale), side_by_side(at, t1, t2, T), int(early))
    if x.is_cuda:
        with torch.cuda.device(x.device):
            launch = INSTEAD.get((torch.cuda.current_device(), int(t1), int(t2), T), lib.formhp_gguf_routed_run)
            code = launch(ctypes.byref(a), torch.cuda.current_stream(x.device).cuda_stream)
    else:
        code = INSTEAD.get((0, int(t1), int(t2), T), lib.formhp_gguf_routed_run)(ctypes.byref(a), None)
    if code:
        raise RuntimeError(f"{MARK}: the launch failed ({'arguments it does not take' if code == -1 else f'CUDA error {code}'})")
    return out


def rounds(x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, t1: int, t2: int, ids: torch.Tensor, w: torch.Tensor, limit: float, scale: float = 1.0, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """:func:`run`, for a call of more rows than one round has: one round behind the other."""
    T, step = int(x.shape[0]), min(ROWS, LANES // int(ids.shape[1]))
    if T <= step:
        return run(x, gu, down, t1, t2, ids, w, limit, scale, out=out)
    if out is None:
        out = torch.empty((T, int(x.shape[1])), dtype=torch.float32, device=x.device)
    for i in range(0, T, step):
        run(x[i:i + step], gu, down, t1, t2, ids[i:i + step], w[i:i + step], limit, scale, out=out[i:i + step])
    return out


def takes(x: torch.Tensor, gu: Optional[torch.Tensor], down: torch.Tensor, t1: int, t3: int, t2: int, ids: torch.Tensor) -> bool:
    """Is this call this kernel's: a decode round, or a prompt's short piece, over the widths and types it is compiled for, on a card that has shown it right (:func:`prepare`)?"""
    if gu is None or not on() or t1 != t3 or t1 not in TYPES or t2 not in TYPES or x.dtype not in KINDS or not x.is_cuda:
        return False
    if int(x.shape[1]) != HIDDEN or int(gu.shape[1]) != 2 * INTER or not 0 < int(x.shape[0]) <= most_rows() or int(ids.shape[1]) > LANES // ROWS:
        return False
    at = torch.cuda.current_device() if x.device.index is None else x.device.index
    return _CHECKED.get((at, t1, t2), False)


def prepare(device: torch.device, t1: int, t2: int, limit: float = 10.0) -> bool:
    """At load time, never in a recording: the library, and this card's answer to made-up experts (:func:`probe`)."""
    if not on() or t1 not in TYPES or t2 not in TYPES:
        return False
    at = torch.cuda.current_device() if device.index is None else device.index
    if (at, t1, t2) not in _CHECKED:
        kind = kind_of(device)
        if kind is None:
            _without(f"it has no code for {device}")
        ok = False
        if kind is not None and load(kind) is not None:
            try:
                far, wrong = probe(device, t1, t2, limit=limit)
                ok = far < 3e-2 < wrong
                (logger.info if ok else logger.error)("%s %s on %s, types %d / %d: %.1e from the exact result, %.1e with two experts exchanged", MARK, "right" if ok else "WRONG", device, t1, t2, far, wrong)
                if not ok:
                    _without(f"its answers to made-up experts are wrong on {device}")
            except Exception as e:  # noqa: BLE001 -- a start does not end for a faster kernel
                logger.error("%s FAILED on %s at its first launch: %s: %s", MARK, device, type(e).__name__, str(e).strip()[:600])
                _without(f"its first launch on {device} failed ({type(e).__name__})")
        _CHECKED[(at, t1, t2)] = ok
        home = torch.device(device.type, at)
        if ok and home not in _WORK:
            _WORK[home] = torch.empty(area_bytes(), dtype=torch.uint8, device=home)
    return _CHECKED[(at, t1, t2)]


def made(t: int, places: int, rows: int, cols: int, scale: float, g: torch.Generator) -> torch.Tensor:
    """Random blocks of ggml type ``t`` with finite scales, uint8 [places, rows, bytes]."""
    b = torch.randint(0, 256, (places, rows, cols // 256, TYPES[t][1]), dtype=torch.uint8, generator=g)
    b[..., :2] = ((torch.rand(b.shape[:3], generator=g, dtype=torch.float32) + 0.5) * scale).to(torch.float16).unsqueeze(-1).view(torch.uint8).view(*b.shape[:3], 2)
    return b.view(places, rows, -1)


def unpack(b: torch.Tensor, t: int) -> torch.Tensor:
    """fp32 [rows, cols] of the blocks ``b`` [rows, bytes], by the formats' definition (ggml-quants.c, dequantize_row_iq1_s / _iq2_xxs) -- none of the kernel's code."""
    import numpy as np

    rows = int(b.shape[0])
    n = b.contiguous().cpu().numpy().reshape(rows, -1, TYPES[t][1])
    d = n[..., :2].copy().view(np.float16).astype(np.float32)
    grids = _grids()
    if t == 19:
        qs, qh = n[..., 2:34].reshape(rows, -1, 8, 4).astype(np.int64), n[..., 34:50].copy().view(np.uint16).astype(np.int64)
        delta = np.where(qh & 0x8000, -0.125, 0.125).astype(np.float32)
        ls = (2 * ((qh >> 12) & 7) + 1).astype(np.float32)
        at = qs | (((qh[..., None] >> (3 * np.arange(4))) & 7) << 8)
        v = (d * ls)[..., None, None] * (grids[19][at] + delta[..., None, None])
    else:
        w = n[..., 2:].copy().view(np.uint32).reshape(rows, -1, 8, 2).astype(np.int64)
        scale = d * (0.5 + (w[..., 1] >> 28).astype(np.float32)) * 0.25
        seven = (w[..., 1, None] >> (7 * np.arange(4))) & 127
        sign = np.stack([(seven >> j) & 1 for j in range(7)], -1)
        sign = np.concatenate([sign, sign.sum(-1, keepdims=True) & 1], -1)
        v = scale[..., None, None] * grids[16][(w[..., 0, None] >> (8 * np.arange(4))) & 255] * (1 - 2 * sign)
    return torch.from_numpy(v.astype(np.float32).reshape(rows, -1))


_GRIDS: Dict[int, Any] = {}


def _grids() -> Dict[int, Any]:
    """The two formats' grids as fp32 [entries, 8], read from ggml's own table file."""
    if not _GRIDS:
        import re

        import numpy as np

        with open(os.path.join(CSRC, SOURCES[-1]), encoding="utf-8") as f:
            text = f.read()
        for t, name in ((16, "iq2xxs_grid"), (19, "iq1s_grid")):
            body = re.search(r"GGML_TABLE_BEGIN\(uint64_t, " + name + r", \w+\)(.*?)GGML_TABLE_END", text, re.S)[1]
            _GRIDS[t] = np.array([int(v, 16) for v in re.findall(r"0x[0-9a-f]{16}", body)], dtype=np.uint64).view(np.int8).reshape(-1, 8).astype(np.float32)
    return _GRIDS


def exact(x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, t1: int, t2: int, ids: torch.Tensor, w: torch.Tensor, limit: float) -> torch.Tensor:
    """What :func:`run` has to come to, in fp64 from the unpacked experts."""
    y, half, ids = torch.zeros((x.shape[0], down.shape[1]), dtype=torch.float64), int(gu.shape[1]) // 2, ids.cpu()
    xd = x.detach().cpu().double()
    for e in sorted(set(ids[(ids >= 0) & (ids < gu.shape[0])].tolist())):                    # (one expert unpacked at a time)
        rows, lanes = torch.nonzero(ids == e, as_tuple=True)
        first = unpack(gu[e], t1).double() @ xd[rows].T
        g, u = first[:half], first[half:]
        if limit > 0.0:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        y.index_add_(0, rows, ((unpack(down[e], t2).double() @ (g * torch.sigmoid(g) * u)) * w.cpu()[rows, lanes].double()).T)
    return y


def _computed_with() -> str:
    """What computes an exact result here: torch, its mathematics library and the processor's instructions it takes, the threads, numpy. Processes of one start can differ in it."""
    import numpy as np

    return repr((torch.__version__, torch.__config__.show(), torch.get_num_threads(), np.__version__))


def _case_key(given: Tuple[torch.Tensor, ...], *asked: Any) -> bytes:
    """Over all that could change the exact result of ``given``: how it is computed, from which tables and for which kernels (this file, :data:`SOURCES`), :func:`_computed_with` what, for which types, sizes and limit, and every byte
    of the input with its number types."""
    h = hashlib.sha256(repr((asked, _computed_with())).encode())
    for path in (os.path.abspath(__file__), *(os.path.join(CSRC, n) for n in SOURCES)):
        with open(path, "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    for v in given:
        h.update(f"{v.dtype} {tuple(v.shape)}".encode())
        h.update(v.contiguous().view(-1).view(torch.uint8).numpy())
    return h.digest()


def exact_kept(given: Tuple[torch.Tensor, ...], t1: int, t2: int, limit: float) -> torch.Tensor:
    """:func:`exact` for ``given`` = (x, gu, down, ids, w), computed at the first start and read from a file at the next ones. It takes 2 to 4 s a pair of types, nearly all of it the unpacking on the host, and each of a start's five
    processes asked for three pairs. The cards are asked at every start, as before: what is kept is what they are held against, not what they said.

    One file a pair of types and :func:`_computed_with`, beside the libraries: 32 bytes :func:`_case_key`, 32 bytes checksum, the numbers. Another key, a file cut short, one wrong bit: computed and written again. Where a card's
    answer is far from a result, its file goes, and one that was read is computed before the card is judged (:func:`distances`): a wrong file costs a start some seconds and never the start. ``ENV_KEPT`` = 0: neither read nor
    written."""
    x, gu, down, ids, w = given
    if os.environ.get(ENV_KEPT, "1").strip().lower() in ("0", "false", "off", "no"):
        return exact(x, gu, down, t1, t2, ids, w, limit)
    rows, hidden = int(x.shape[0]), int(down.shape[1])
    key = _case_key(given, t1, t2, limit)
    path = os.path.join(_folder(), f"gguf_exact_{t1}_{t2}_{rows}x{hidden}_{hashlib.sha256(_computed_with().encode()).hexdigest()[:8]}.bin")
    y = None
    try:
        with open(path, "rb") as f:
            kept = f.read()
        if len(kept) == 64 + 8 * rows * hidden and kept[:32] == key and kept[32:64] == hashlib.sha256(key + kept[64:]).digest():
            y = torch.frombuffer(bytearray(kept[64:]), dtype=torch.float64).view(rows, hidden)
    except OSError:
        pass
    if y is None:
        y = exact(x, gu, down, t1, t2, ids, w, limit)
        body, tmp = y.numpy().tobytes(), f"{path}.{os.getpid()}.tmp"
        try:
            os.makedirs(_folder(), exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(key + hashlib.sha256(key + body).digest() + body)
            os.replace(tmp, path)
        except OSError as e:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            if ENV_KEPT not in _SAID:
                _SAID.add(ENV_KEPT)
                logger.warning("%s the exact results of the start's questions cannot be kept (%s): every start computes them again, 2 to 4 s a pair of types", MARK, e)
    else:
        y.anew = functools.partial(exact, x, gu, down, t1, t2, ids, w, limit)
    y.kept_at = path
    return y


_CASES: Dict[Tuple[int, int, int, int, float], Tuple[torch.Tensor, ...]] = {}
#: rows of the made-up decode round, of a call between a round and a prompt, of a prompt
CASE_ROWS = (8, 40, 130)


def case(t1: int, t2: int, hidden: int, inter: int, limit: float) -> Tuple[torch.Tensor, ...]:
    """(x, gu, down, ids, w, exact result) of made-up experts on the host: a prompt's 130 rows, the first eight of them the decode round's -- one expert is asked for by seven rows, one by five, one by two, so that every
    width the two product kernels are compiled for has its turn (3 / 2 / 1 and 4 / 2 / 1 rows at once); lanes without an expert; products beyond the limit; place 0, which no lane asks for, full of 0xFF bytes (its scales are no numbers)."""
    key = (t1, t2, hidden, inter, limit)
    if key not in _CASES:
        g = torch.Generator("cpu").manual_seed(19)
        size = {19: 0.066, 16: 0.0085}                           # (gate and up spread to about 8)
        gu, down = made(t1, 4, 2 * inter, hidden, size[t1] * 16 * hidden ** -0.5, g), made(t2, 4, hidden, inter, size[t2], g)
        gu[0], down[0] = 255, 255
        x, w = torch.randn((130, hidden), generator=g, dtype=torch.float32).to(torch.bfloat16), torch.rand((130, 3), generator=g, dtype=torch.float32) + 0.1
        ids = torch.stack([torch.randperm(3, generator=g) for _ in range(130)]).to(torch.int32) + 1
        ids[torch.rand(ids.shape, generator=g, dtype=torch.float32) < 0.3] = -1
        ids[:8] = torch.tensor([[1, -1, 2], [2, 3, 1], [-1, 1, -1], [1, 2, -1], [3, -1, 1], [2, 1, -1], [-1, -1, 1], [-1, 2, -1]], dtype=torch.int32)
        _CASES[key] = x, gu, down, ids, w, exact_kept((x, gu, down, ids, w), t1, t2, limit)
    return _CASES[key]


def standing(x: torch.Tensor, made_up: Tuple[torch.Tensor, ...]) -> torch.Tensor:
    """fp32 [rows, hidden]: sums that stand there before a call adds to them, for the question whether it does: as large as the result of :func:`case`'s experts, which is some 800 times as large as their rows. Left out or added twice they are
    then as far from the result as it is long; the rows themselves would have been 1.3e-3 of it, within what a card is allowed. Taking them off again costs fp32 less than 1e-7 of the result."""
    return x.to(torch.float32).flip(0) * float(made_up[-1].norm() / made_up[0].double().norm())


def distances(call: Any, device: torch.device, rows: int, x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, want: torch.Tensor) -> Tuple[float, float]:
    """(distance of ``call(x, gu, down, ids, w)`` from the exact result over the first ``rows`` rows, its distance with two experts exchanged on purpose)."""
    x, gu, down, ids, w = (v.to(device) for v in (x[:rows], gu, down, ids[:rows], w[:rows]))
    swapped = torch.where(ids == 1, 2, torch.where(ids == 2, 1, ids))
    said = [call(x, gu, down, i, w).cpu().double() for i in (ids, swapped)]
    far, wrong = (float((y - want[:rows]).norm() / want[:rows].norm()) for y in said)
    if not far < 5e-2 and hasattr(want, "kept_at"):              # (one of the two is wrong: the next start computes this one again)
        with contextlib.suppress(OSError):
            os.unlink(want.kept_at)
        if hasattr(want, "anew"):                                # (.. and this one before it says so of the card: for everybody who asks with these experts)
            want.copy_(want.anew())
            del want.anew
            far, wrong = (float((y - want[:rows]).norm() / want[:rows].norm()) for y in said)
    return (far if far == far else float("inf")), (wrong if wrong == wrong else 0.0)


def probe(device: torch.device, t1: int, t2: int, hidden: int = HIDDEN, inter: int = INTER, limit: float = 10.0) -> Tuple[float, float]:
    """This kernel's :func:`distances` for a decode round."""
    return distances(lambda x, gu, down, ids, w: run(x, gu, down, t1, t2, ids, w, limit), device, CASE_ROWS[0], *case(t1, t2, hidden, inter, limit))


def check_prompt(call: Any, device: torch.device, t1: int, t2: int, limit: float, hidden: int = HIDDEN, inter: int = INTER, rows: Optional[Tuple[int, ...]] = None) -> None:
    """At load time, once a card and pair of types: the whole tier call of more rows than :func:`run` takes -- 40 rows as they are served, and llama.cpp's products (its decode kernels with 40 rows, its MMQ with 130); or the calls
    of ``rows``, for a card that has one way alone --, the activation, the sums, against the exact result. Nothing stands behind that call: one that is wrong ends the start."""
    global _ASIDE
    key = ("prompt", str(device), t1, t2)
    if t1 not in TYPES or t2 not in TYPES or key in _SAID:
        return
    made_up, said = case(t1, t2, hidden, inter, limit), []
    _CASES.pop((t1, t2, hidden, inter, limit), None)
    for n, aside in [(n, False) for n in rows] if rows else ((CASE_ROWS[1], False), (CASE_ROWS[1], True), (CASE_ROWS[2], True)):
        _ASIDE = aside
        try:
            far, wrong = distances(call, device, n, *made_up)
        finally:
            _ASIDE = False
        if not far < 5e-2 < wrong:
            raise RuntimeError(f"{MARK}: the experts of ggml types {t1} / {t2} are wrong on {device} in a call of {n} rows: {far:.1e} from the exact result of made-up experts ({wrong:.1e} with two of them exchanged)")
        said.append(f"{n} rows{' by the products one by one' if aside else ''} {far:.1e} ({wrong:.1e} with two experts exchanged)")
    _SAID.add(key)
    logger.info("%s the call behind these launches is right on %s, types %d / %d; from the exact result: %s", MARK, device, t1, t2, ", ".join(said))
