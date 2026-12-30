# SPDX-License-Identifier: Apache-2.0
"""DS41-FP4: the search of DeepSeek-V4.1's compressed rows (``deepseek_v41_index``) scores a prompt's tokens on the FP4 tensor cores of a 5090.

Queries and keys are 4-bit values (e2m1) times a power of two a 32 values, as the model rounds them itself: in the cards' own format for that, MXFP4, they stand without loss, and a product of 4-bit values costs a
quarter of one in fp16. The rows are packed for it once a piece, 80 bytes instead of 128 (:func:`packed`).

Third-party projects: Basalt v0.10.0 (MIT), kernels/attn_index_score.cuh ``idx_score_tc_kernel`` -- taken over, see formhp_csrc/formhp_ds41_search.cuh, which has its licence and says what is ours."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict

import torch

MARK, ENV = "DS41-FP4", "FLLIPER_DS41_SEARCH_FP4"
CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "layers", "moe", "formhp_csrc")
SOURCES = ("formhp_ds41_search.cu", "formhp_ds41_search.cuh")
FLAGS = ("-std=c++17", "-gencode", "arch=compute_120a,code=sm_120a", "-O3", "-Xptxas", "-Werror", "-Werror", "all-warnings", "-Xcompiler", "-Wall,-Wextra,-Werror", "-shared", "-Xcompiler", "-fPIC")
HEADS, DIM, ROW_BYTES = 32, 128, 80


class Args(ctypes.Structure):
    _fields_ = [("q", ctypes.c_void_p), ("w", ctypes.c_void_p), ("seen", ctypes.c_void_p), ("rows", ctypes.c_void_p), ("out", ctypes.c_void_p), ("n", ctypes.c_int64), ("T", ctypes.c_int32),
                ("across", ctypes.c_int32)]


class PackArgs(ctypes.Structure):
    _fields_ = [("keys", ctypes.c_void_p), ("rows", ctypes.c_void_p), ("first", ctypes.c_int64), ("n", ctypes.c_int64)]


ABI = ctypes.sizeof(Args) * 1000 + ctypes.sizeof(PackArgs)
#: tokens and rows of a tile (formhp_ds41_search.cuh); blocks a launch is made of at least, as far as there are tiles: some four for every one a 5090 runs at once
TOK, ROWS, BLOCKS = 8, 64, 1408
_LIB: Dict[str, Any] = {}


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def served(device: torch.device) -> bool:
    """A card with FP4 tensor cores the library has code for."""
    return torch.cuda.get_device_capability(device) == (12, 0)


def ready(device: torch.device) -> None:
    """The library, built if need be, stands in this process."""
    _LIB["cuda"] = load()


def library_path(out_dir: str = "") -> str:
    folder = out_dir or os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR", "") or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")
    h = hashlib.sha256(" ".join(FLAGS).encode())
    for name in SOURCES:
        with open(os.path.join(CSRC, name), "rb") as f:
            h.update(f.read())
    return os.path.join(folder, f"libformhp_ds41_search_{h.hexdigest()[:16]}.so")


def build_library(out_dir: str = "") -> str:
    """The library, compiled once a version of its sources, one process at a time; -> its path (what ``flliper.srt.prebuild`` calls)."""
    so = library_path(out_dir)
    os.makedirs(os.path.dirname(so), exist_ok=True)
    if os.path.exists(so):
        return so
    with open(os.path.join(os.path.dirname(so), ".libformhp_ds41_search.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(so):
            return so
        nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
        if nvcc is None:
            raise RuntimeError("no nvcc")
        tmp = f"{so}.{os.getpid()}.tmp.so"
        r = subprocess.run([nvcc, *FLAGS, os.path.join(CSRC, SOURCES[0]), "-o", tmp], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"build failed: {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


def load(path: str = "") -> Any:
    lib = ctypes.CDLL(path or build_library())
    if lib.formhp_ds41_search_abi() != ABI:
        raise RuntimeError(f"ABI drift: library {lib.formhp_ds41_search_abi()}, python {ABI}")
    for f, kind in ((lib.formhp_ds41_search_every, Args), (lib.formhp_ds41_search_pack, PackArgs)):
        f.argtypes, f.restype = [ctypes.POINTER(kind), ctypes.c_void_p], ctypes.c_int
    return lib


def _run(f: Any, a: ctypes.Structure, like: torch.Tensor) -> None:
    if like.is_cuda:
        with torch.cuda.device(like.device):
            code = f(ctypes.byref(a), torch.cuda.current_stream(like.device).cuda_stream)
    else:
        code = f(ctypes.byref(a), None)
    if code:
        raise RuntimeError(f"{MARK}: the launch failed ({'arguments it does not take' if code == -1 else f'CUDA error {code}'})")


def packed(keys: torch.Tensor, lib: Any = None) -> torch.Tensor:
    """uint8 [n, 80] of the keys, fp8 e5m2 [n, 128]."""
    keys = keys.contiguous()
    rows = torch.empty((int(keys.shape[0]), ROW_BYTES), dtype=torch.uint8, device=keys.device)
    _run((lib or _LIB["cuda"]).formhp_ds41_search_pack, PackArgs(keys.data_ptr(), rows.data_ptr(), 0, int(keys.shape[0])), keys)
    return rows


def _across(tiles: int, down: int) -> int:
    """Blocks that share ``tiles`` tiles of rows, ``down`` = tiles of tokens: as few as fill the card, for each packs its queries anew."""
    return max(1, min(tiles, -(-BLOCKS // down)))


def scored(q: torch.Tensor, w: torch.Tensor, rows: torch.Tensor, seen: torch.Tensor, lib: Any = None, across: int = 0) -> torch.Tensor:
    """``deepseek_v41_index.scored`` of :func:`packed` rows: fp32 [T, n]."""
    T, n = int(q.shape[0]), int(rows.shape[0])
    q, w, seen = q.float().contiguous(), w.float().contiguous(), seen.to(torch.int64).contiguous()
    out = torch.empty((T, n), dtype=torch.float32, device=q.device)
    _run((lib or _LIB["cuda"]).formhp_ds41_search_every, Args(q.data_ptr(), w.data_ptr(), seen.data_ptr(), rows.data_ptr(), out.data_ptr(), n, T,
                                                               min(across, -(-n // ROWS)) or _across(-(-n // ROWS), -(-T // TOK))), q)
    return out


def wrong(device: torch.device, lib: Any = None, T: int = 37, n: int = 3001) -> str:
    """"" or why not: made-up tokens and keys, some of which see nothing or a part, against the torch form and against the launch that stands in for this one and looks at it in operation."""
    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_index as I

    g, plain = torch.Generator("cpu").manual_seed(1228), dict(dtype=torch.float32, device="cpu")      # (said at every tensor: while the server loads a model torch's default is the model's own type, bfloat16)
    made = lambda *shape: torch.randn(shape, generator=g, **plain)  # noqa: E731
    q = D.quant_e2m1(made(T, HEADS, DIM) * torch.logspace(-1, 1, T, **plain)[:, None, None], 32, False).to(device)
    keys = D.quant_e2m1(made(n, DIM) * torch.logspace(-1, 1, n, **plain)[:, None], 32, False).to(D.KEY_DTYPE).to(device)
    w, seen = (made(T, HEADS) * 0.02).to(device), torch.arange(n - T, n, dtype=torch.int64, device="cpu") + 1
    seen[:3] = torch.tensor([0, 1, n // 4], dtype=torch.int64, device="cpu")
    seen = seen.to(device)
    got = scored(q, w, packed(keys, lib), seen, lib)
    far = [int(I.apart(got, I.scored_torch(q.clone(), w, keys, seen))), int(I.apart(got[-1:], I.scored(q[-1:], w[-1:], keys, seen[-1:].clone())))]
    return f"{far[0]} of {T} tokens have other scores than the torch form gives them, {far[1]} of 1 others than the Triton launch does" if any(far) else ""
