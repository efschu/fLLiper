# SPDX-License-Identifier: Apache-2.0
"""formhp-pkgb-1027: the Form B DFLASH decode round's tail in C++/CUDA instead of eager torch op chains.

FORMHP-DSTEP (bs6, rows 48) priced the round's post-verify host stretch at 11-20 ms of scheduler-thread CPU: ``a_acc`` 4.4-7.8,
``x_kv`` 3.2-4.8, ``d_prep``+``d_build`` 3.2-4.0, ``a_mamba`` 2.1-3.1. None of it waits for the card (no host read in these
stretches); it is the DISPATCH of ~150 small eager ops per round, each a Python call + an ATen dispatch + a launch, all of them
slowed by the GIL competition of the swap cascade's staging thread. This module replaces three op chains with ONE launch each
(``formhp_round_tail.cu``; the CPU build ``formhp_round_tail_sim.cpp`` runs the same per-entry bodies, contract
``formhp_round_tail_common.h``):

* ``translate`` -- ``DraftKVSlotMapper._translate_write_sync_free`` (~40 ops) incl. the x_kv writer's prefix-valid mask (an
  arange + compare). It runs TWICE per round (the draft prep's block translate, the x_kv commit), so it is the biggest item.
  Up to 4096 entries one block; formhp-pkgh-1028: more entries (the live x_kv commit: 9472, boot e0772cbe50 1028_020911 fell
  back to eager 36-42x per detector run) run the grid path -- four stream-ordered launches (need flags, CUB exclusive scan =
  the chain's cumsum, the pops at rank, re-read + epoch) on a per-call device scratch (``formhp_rt_translate_scratch``).
  The mapper's HOST bookkeeping (pending drain, free-count bound, snapshot poll, allocation upper bound) stays in Python and
  is the same calls in the same order; only the device math is one launch.
* ``tail`` -- ``_commit_accept`` + ``new_seq_lens`` + the GDN commit's step math (``last_correct_step_indices``,
  ``mamba_steps_to_track``): ~20 ops -> one launch.
* ``compact`` -- ``_compute_compact_draft_seq_lens`` + ``suffix_start`` + ``block_end`` of the draft prep: ~7 ops -> one launch.
* ``accept`` -- formhp-accepttail-1028: the greedy accept of the round (``a_acc`` + ``a_mamba``): ``torch.argmax`` over the
  verify logits (or the vocab-parallel argmax's ids), the Triton accept/bonus kernel (accept_len, commit_lens, bonus int32,
  out_tokens, new_seq_lens) and the GDN commit's step math in ONE host call (argmax rows + accept rows, two stream-ordered
  launches), straight into the slot of the fused accept flat buffer. The call holds the GIL (``ctypes.PyDLL``): a
  few-microsecond launch is cheaper than handing the GIL to the swap cascade's staging thread and waiting for it back.
* ``tailgather`` -- formhp-tailgather-1028: the window pool's per-round draft prep, ``DraftKVSlotMapper.clear_window_tail_for_rows``
  (per-request window-tail clear with lookback) + ``rebuild_window_rows_sync_free`` (target row gather, ``translate_read_rows``,
  masked draft-row write, optional hole block): 42 eager ops per round (44 with the hole block; counted by dispatch, views
  excluded) -> ONE launch. The halves write disjoint mapper buffers, so every (request, column) entry is independent. Host
  steps of the mapper (pending drain, snapshot poll) stay in Python, in the eager order. Switch
  ``FLLIPER_FORMHP_ROUNDTAIL_TAILGATHER`` (default on).

Bit-identical by construction (integer arithmetic of the chains, the same pop order of the free stack, the same re-read of the
map after its writes) and checked twice: the CPU tests hold every part against the eager chains, and on a CUDA device the first
use runs a SELF-TEST (kernel against the eager chain on synthetic state, a private stream, once, inline: ~0.1-0.3 s) before
any round takes the part; a mismatch switches that part off by name (``FORMHP-ROUNDTAIL SELFTEST FAIL``).

Every function returns ``None`` when it does not take the call (switched off, library not loaded yet / failed, self-test not
passed, an input it does not take) BEFORE anything was written, and the caller runs its eager chain -- named once per reason.
One exception (formhp-rtpartial-1028): the translate GRID path can fail after its Phase C launch was enqueued
(``RT_E_PARTIAL``: free stack popped / map + slot_* written, counters[0] maybe not decremented). Running the eager chain on
top of that would pop the same slots a second time (two globals on one draft slot = foreign KV), so ``translate_write``
raises ``RoundTailPartialWrite`` instead -- loud, never wrong. (An exact restore would need a pre-launch copy of the whole
mapper state per call; not done.)

Switches (default ON): ``FLLIPER_FORMHP_ROUNDTAIL_CPP`` (0 = every part the eager chain), per part
``FLLIPER_FORMHP_ROUNDTAIL_TRANSLATE`` / ``_TAIL`` / ``_COMPACT`` / ``_ACCEPT`` / ``_TAILGATHER`` (0 = that part the eager chain).

Fremdprojekte: Basalt (Basalt @31aacda2, MIT) -- src/core/verify.cpp:4833 ``commit_slots_begin``, :4551
``capture_commit_batch``, :4085 ``commit``: the commit's per-row control words derived once and handed to ONE device launch
(the shape, not code). The loader follows the in-tree formhp_pfcpp.py (cache dir keyed by source hash, background build).
formhp-tailgather-1028: the row shape of the in-tree #31468 Triton rebuild (``cache_locs.rebuild_compact_draft_req_to_token``,
sglang, Apache-2.0: one program row per request, no host read) -- shape only; it has no mapper translate / hole count / epoch
/ tail clear, so it could not be called as is.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-ROUNDTAIL"
CSRC_DIR = os.path.dirname(os.path.abspath(__file__))
ABI_VERSION = 6  # formhp-cxxloop-1029: + epoch_dev (5: formhp-tailgather-1028: + RtTailGatherArgs (4: formhp-accepttail-1028: + RtAcceptArgs (3: formhp-rtpartial-1028 RT_E_PARTIAL; 2: formhp-pkgh-1028 scratch)
MAKEFILE = "formhp_round_tail.mk"
PARTS = ("translate", "tail", "compact", "accept", "tailgather")

RT_I32, RT_I64 = 0, 1
TAIL_COMMIT, TAIL_NSL, TAIL_MAMBA, TAIL_TRACK = 1, 2, 4, 8
ACC_ARGMAX, ACC_MAMBA, ACC_TRACK = 1, 2, 4
RT_F32, RT_BF16 = 0, 1
TG_CLEAR, TG_GATHER = 1, 2
TG_MAX_BS = 65535  # RT_TG_MAX_BS (CUDA grid.y)
TR_MAX_N = 1024 * 4  # the one-block launch; more entries -> the grid path (formhp-pkgh-1028)
TR_GRID_MAX_N = 1 << 30  # RT_TR_GRID_MAX_N (int32 scan ranks); more -> the eager chain
# return codes (formhp_round_tail_common.h); every one but RT_E_PARTIAL means "nothing written"
RT_OK, RT_E_ARGS, RT_E_TOO_MANY, RT_E_LAUNCH, RT_E_PARTIAL = 0, -1, -2, -3, -4


class RoundTailPartialWrite(RuntimeError):
    """formhp-rtpartial-1028: the translate grid path failed after its Phase C launch (``RT_E_PARTIAL``): the draft-slot
    mapper may be partly written, so neither the eager chain nor any further round may run on it -- the rank must stop."""

i32, i64, vp = ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p

KINDS = {
    "cuda": ("libformhp_round_tail", "RT_SO", ("formhp_round_tail.cu", "formhp_round_tail_common.h", MAKEFILE)),
    "cpu": ("libformhp_round_tail_sim", "RT_SIM_SO", ("formhp_round_tail_sim.cpp", "formhp_round_tail_common.h", MAKEFILE)),
}


class RtTranslateC(ctypes.Structure):
    _fields_ = [
        ("g", vp), ("commit_lens", vp), ("d_out", vp), ("map", vp), ("free_stack", vp), ("slot_global", vp),
        ("slot_tail", vp), ("slot_epoch", vp), ("counters", vp),
        ("n", i64), ("width", i64), ("map_len", i64), ("epoch", i64), ("cl_kind", i32), ("pad_", i32),
        ("scratch", vp), ("scratch_bytes", i64), ("epoch_dev", vp),
    ]


class RtTailC(ctypes.Structure):
    _fields_ = [
        ("cand", vp), ("accept_len", vp), ("bonus", vp), ("prefix_lens", vp), ("seq_pre", vp), ("commit_in", vp),
        ("nsl_in", vp), ("out_tokens", vp), ("commit_out", vp), ("nsl_out", vp), ("last_correct", vp), ("steps", vp),
        ("bs", i64), ("block", i64), ("interval", i64),
        ("cand_kind", i32), ("acc_kind", i32), ("pre_kind", i32), ("sp_kind", i32), ("nsl_kind", i32), ("flags", i32),
    ]


class RtCompactC(ctypes.Structure):
    _fields_ = [
        ("seq_lens", vp), ("draft_lens", vp), ("suffix_start", vp), ("block_end", vp),
        ("bs", i64), ("window", i64), ("page", i64), ("block", i64), ("sl_kind", i32), ("pad_", i32),
    ]


class RtAcceptC(ctypes.Structure):
    _fields_ = [
        ("logits", vp), ("target_in", vp), ("target_out", vp), ("cand", vp), ("prefix_lens", vp), ("seq_pre", vp),
        ("accept_len", vp), ("commit_out", vp), ("bonus", vp), ("out_tokens", vp), ("nsl_out", vp), ("last_correct", vp),
        ("steps", vp),
        ("bs", i64), ("block", i64), ("vocab", i64), ("ld", i64), ("interval", i64),
        ("log_kind", i32), ("tgt_kind", i32), ("cand_kind", i32), ("pre_kind", i32), ("sp_kind", i32), ("mode", i32),
    ]


class RtTailGatherC(ctypes.Structure):
    _fields_ = [
        ("target", vp), ("draft", vp), ("rows", vp), ("start", vp), ("lengths", vp), ("map", vp), ("slot_tail", vp),
        ("slot_epoch", vp), ("counters", vp), ("holes_out", vp),
        ("bs", i64), ("max_len", i64), ("lookback", i64), ("epoch", i64), ("map_len", i64), ("n_slots", i64),
        ("target_rows", i64), ("target_cols", i64), ("target_ld", i64), ("draft_rows", i64), ("draft_cols", i64),
        ("draft_ld", i64),
        ("tgt_kind", i32), ("drf_kind", i32), ("row_kind", i32), ("st_kind", i32), ("len_kind", i32), ("flags", i32),
        ("epoch_dev", vp),
    ]


# ---------------------------------------------------------------------------------------------------------------------------
# switches + named fallback
# ---------------------------------------------------------------------------------------------------------------------------
_LOCK = threading.Lock()
_LIBS: Dict[str, Any] = {}
_FAILED: Dict[str, str] = {}
_BUILDING: Dict[str, threading.Thread] = {}
#: (device key, part) -> True (self-test passed) / False (failed) / absent (not run yet)
_SELFTEST: Dict[Tuple[str, str], bool] = {}
_NAMED: set = set()
#: the self-test thread runs the parts before their verdict exists (every other thread waits for the verdict)
_TL = threading.local()
stats = {"translate": 0, "translate_grid": 0, "tail": 0, "compact": 0, "accept": 0, "tailgather": 0, "fallbacks": 0}


def _env_on(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() not in ("0", "false", "off", "no", "")


def enabled(part: Optional[str] = None) -> bool:
    if not _env_on("FLLIPER_FORMHP_ROUNDTAIL_CPP"):
        return False
    if part is None:
        return True
    return _env_on(f"FLLIPER_FORMHP_ROUNDTAIL_{part.upper()}")


def fallback(reason: str) -> None:
    """Name a reason the eager chain runs instead (once per reason)."""
    stats["fallbacks"] += 1
    if reason not in _NAMED:
        _NAMED.add(reason)
        logger.warning("%s FALLBACK eager: %s (this part of the decode round tail runs the torch op chain; "
                       "FLLIPER_FORMHP_ROUNDTAIL_CPP=0 switches every part off)", MARK, reason)


# ---------------------------------------------------------------------------------------------------------------------------
# build + load
# ---------------------------------------------------------------------------------------------------------------------------
def _cache_dir() -> str:
    d = os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR", "") or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")
    os.makedirs(d, exist_ok=True)
    return d


def _tag(kind: str) -> str:
    h = hashlib.sha256()
    for n in KINDS[kind][2]:
        with open(os.path.join(CSRC_DIR, n), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def build_library(kind: str, force: bool = False) -> str:
    stem, var, _src = KINDS[kind]
    out_dir = _cache_dir()
    so = os.path.join(out_dir, f"{stem}_{_tag(kind)}.so")
    if os.path.exists(so) and not force:
        return so
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        if shutil.which("make") is None:
            raise RuntimeError("make not found")
        args = ["make", "-C", CSRC_DIR, "-f", MAKEFILE]
        if kind == "cuda":
            nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc")
                                              else shutil.which("nvcc"))
            if nvcc is None:
                raise RuntimeError("nvcc not found")
            args.append(f"NVCC={nvcc}")
        tmp = f"{so}.{os.getpid()}.tmp"
        args += [f"{var}={tmp}", tmp]
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"build failed ({' '.join(args)}): {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


def _cached_path(kind: str) -> Optional[str]:
    try:
        so = os.path.join(_cache_dir(), f"{KINDS[kind][0]}_{_tag(kind)}.so")
    except Exception:  # noqa: BLE001
        return None
    return so if os.path.exists(so) else None


def _load(kind: str) -> None:
    try:
        path = build_library(kind)
        L = ctypes.CDLL(path)
        L.formhp_rt_abi.argtypes = []
        L.formhp_rt_abi.restype = ctypes.c_int
        L.formhp_rt_layout.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
        L.formhp_rt_layout.restype = ctypes.c_int
        L.formhp_rt_build_is_cuda.argtypes = []
        L.formhp_rt_build_is_cuda.restype = ctypes.c_int
        buf = (ctypes.c_int64 * 10)()
        n = L.formhp_rt_layout(buf, 10)
        want = (ctypes.sizeof(RtTranslateC), RtTranslateC.scratch_bytes.offset, ctypes.sizeof(RtTailC), RtTailC.flags.offset,
                ctypes.sizeof(RtCompactC), RtCompactC.sl_kind.offset, ctypes.sizeof(RtAcceptC), RtAcceptC.mode.offset,
                ctypes.sizeof(RtTailGatherC), RtTailGatherC.flags.offset)
        if L.formhp_rt_abi() != ABI_VERSION or n != 10 or tuple(buf) != want:
            raise RuntimeError(f"ABI drift: library abi={L.formhp_rt_abi()} layout={tuple(buf)} python {want}")
        if L.formhp_rt_build_is_cuda() != (1 if kind == "cuda" else 0):
            raise RuntimeError("the library is the wrong build")
        L.formhp_rt_translate_scratch.argtypes = [ctypes.c_int64]
        L.formhp_rt_translate_scratch.restype = ctypes.c_int64
        L.formhp_rt_translate.argtypes = [ctypes.POINTER(RtTranslateC), vp]
        L.formhp_rt_translate.restype = ctypes.c_int
        L.formhp_rt_tail.argtypes = [ctypes.POINTER(RtTailC), vp]
        L.formhp_rt_tail.restype = ctypes.c_int
        L.formhp_rt_compact.argtypes = [ctypes.POINTER(RtCompactC), vp]
        L.formhp_rt_compact.restype = ctypes.c_int
        # formhp-accepttail-1028: the accept call through a PyDLL handle of the same library (dlopen refcount, one copy):
        # it keeps the GIL for its few-microsecond launch instead of releasing it to the staging thread (a CDLL call
        # releases, and getting the GIL back can cost up to the 5 ms switch interval under the swap cascade's load)
        P = ctypes.PyDLL(path)
        acc_fn = P.formhp_rt_accept
        acc_fn.argtypes = [ctypes.POINTER(RtAcceptC), vp]
        acc_fn.restype = ctypes.c_int
        L.formhp_rt_accept = acc_fn
        # formhp-tailgather-1028: the draft prep's one launch, also through the PyDLL handle (same reason as the accept)
        tg_fn = P.formhp_rt_tailgather
        tg_fn.argtypes = [ctypes.POINTER(RtTailGatherC), vp]
        tg_fn.restype = ctypes.c_int
        L.formhp_rt_tailgather = tg_fn
        L._formhp_pydll = P
    except Exception as exc:  # noqa: BLE001 -- named, the eager chain runs
        with _LOCK:
            _FAILED[kind] = f"{type(exc).__name__}: {exc}"[:600]
            _BUILDING.pop(kind, None)
        fallback(f"the {kind} library is unavailable ({_FAILED[kind]})")
        return
    with _LOCK:
        _LIBS[kind] = L
        _BUILDING.pop(kind, None)
    logger.info("%s on: build=%s lib=%s abi=%d (decode round tail: draft-slot translate, commit/accept tail, compact draft "
                "lengths, window-tail clear + row gather as one launch each; FLLIPER_FORMHP_ROUNDTAIL_CPP=0 = the torch op chains)", MARK, kind, path,
                ABI_VERSION)


def prepare(kinds: Tuple[str, ...] = ("cuda",), wait: bool = False) -> None:
    """Build/load WITHOUT stalling a round (nvcc takes seconds): a cached library loads at once, a missing one builds on a
    background thread (a subprocess + a dlopen: no CUDA API call, so it cannot disturb a graph capture running meanwhile).
    The eager chains run until it is loaded."""
    if not enabled():
        return
    for kind in kinds:
        if kind == "cuda" and not torch.cuda.is_available():
            continue
        with _LOCK:
            if kind in _LIBS or kind in _FAILED:
                continue
            th = _BUILDING.get(kind)
            if th is None:
                th = threading.Thread(target=_load, args=(kind,), name=f"formhp-roundtail-build-{kind}", daemon=True)
                _BUILDING[kind] = th
                th.start()
        if wait:
            th.join()


def lib(kind: str) -> Optional[Any]:
    return _LIBS.get(kind)


def _dev_key(device) -> str:
    d = torch.device(device)
    if d.type == "cuda":
        return f"cuda:{d.index if d.index is not None else torch.cuda.current_device()}"
    return d.type


def _ready(part: str, t: torch.Tensor) -> Optional[Any]:
    """The library for ``t``'s device when ``part`` may run there, else None (named)."""
    if not enabled(part):
        return None
    dev = t.device
    if dev.type == "cuda":
        L = _LIBS.get("cuda")
        if L is None:
            if "cuda" in _FAILED:
                return None
            prepare(("cuda",))
            return None
        if getattr(_TL, "selftest", False):
            return L
        key = _dev_key(dev)
        ok = _SELFTEST.get((key, part))
        if ok is None:
            # The device self-test, ONCE, inline on this thread (never a background thread: a CUDA call from another
            # thread can invalidate a graph capture of this one), never inside a capture.
            if torch.cuda.is_current_stream_capturing():
                return None
            run_selftest(dev)
            ok = _SELFTEST.get((key, part))
        return L if ok else None
    if dev.type == "cpu":
        L = _LIBS.get("cpu")
        if L is None and "cpu" not in _FAILED:
            _load("cpu")  # the CPU build is the tests' path (g++, < 1 s)
            L = _LIBS.get("cpu")
        return L
    return None


def _kind(t: torch.Tensor) -> Optional[int]:
    if t.dtype is torch.int64:
        return RT_I64
    if t.dtype is torch.int32:
        return RT_I32
    return None


def _stream(t: torch.Tensor) -> Optional[int]:
    if t.device.type != "cuda":
        return None
    return torch.cuda.current_stream(t.device).cuda_stream


# ---------------------------------------------------------------------------------------------------------------------------
# translate
# ---------------------------------------------------------------------------------------------------------------------------
_MAPPER_DTYPES = (("map", torch.int32), ("_free", torch.int32), ("_slot_global", torch.int64), ("_slot_tail", torch.bool),
                  ("_slot_epoch", torch.int64), ("_counters", torch.int64))


def _mapper_ok(m) -> bool:
    for name, dt in _MAPPER_DTYPES:
        t = getattr(m, name, None)
        if t is None or t.dtype is not dt or not t.is_contiguous():
            return False
    return True


def _valid_mask(global_locs: torch.Tensor, commit_lens: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """The x_kv writer's prefix-valid mask, the same ops (the eager chain's input)."""
    if commit_lens is None:
        return None
    width = int(global_locs.shape[1])
    return torch.arange(width, device=global_locs.device).unsqueeze(0) < commit_lens.unsqueeze(1)


def _recording():
    """formhp-cxxloop-1029: the C++ round engine's recorder of this thread (speculative/formhp_round_record.py), or None. While
    recording, the mapper's HOST bookkeeping (drain, free bound, snapshot poll, the upper-bound counters) is not done here -- the
    engine round's runner repeats it per replayed round -- and the epoch is read from the recorder's per-round device word."""
    try:
        from flliper.srt.speculative.formhp_round_record import active
    except Exception:  # noqa: BLE001 -- bare build of this module
        return None
    return active()


def translate_write(mapper, global_locs: torch.Tensor, commit_lens: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """``mapper.translate_write(global_locs, valid=<prefix-valid mask of commit_lens>)`` (``commit_lens`` given: global_locs is
    [rows, width]) as ONE launch. ``None`` = not taken, nothing touched: the caller runs ``mapper.translate_write`` itself.
    Raises ``RoundTailPartialWrite`` when the grid path failed after its Phase C launch (the mapper may be partly written)."""
    L = _ready("translate", global_locs)
    if L is None:
        return None
    m = mapper
    if not getattr(m, "sync_free", False) or getattr(m, "_in_exact", True):
        return None
    if global_locs.dtype is not torch.int64 or not global_locs.is_contiguous() or global_locs.device != m.map.device:
        fallback("translate: global locs not contiguous int64 on the mapper's device")
        return None
    n_max = int(global_locs.numel())
    if n_max > TR_GRID_MAX_N:
        fallback(f"translate: {n_max} entries > {TR_GRID_MAX_N} (the grid path's int32 ranks)")
        return None
    if (n_max > TR_MAX_N and global_locs.device.type == "cuda" and not getattr(_TL, "selftest", False)
            and not _SELFTEST.get((_dev_key(global_locs.device), "translate_grid"), False)):
        # its own verdict: a failing grid path leaves the one-block path (<= TR_MAX_N entries) on
        fallback(f"translate: the grid path (> {TR_MAX_N} entries) did not pass its self-test")
        return None
    cl_kind = 0
    width = 1
    if commit_lens is not None:
        cl_kind = _kind(commit_lens)
        if (global_locs.ndim != 2 or cl_kind is None or commit_lens.ndim != 1 or not commit_lens.is_contiguous()
                or int(commit_lens.shape[0]) != int(global_locs.shape[0]) or commit_lens.device != global_locs.device):
            fallback("translate: commit lens not a contiguous int32/int64 row vector")
            return None
        width = int(global_locs.shape[1])
    if not _mapper_ok(m):
        fallback("translate: the mapper's state tensors are not the dtypes this build takes")
        return None
    if not m._on_owner_stream():
        return None  # the mapper's exact section (foreign stream): its own path
    rec = _recording()  # formhp-cxxloop-1029: the C++ engine's recording (no host bookkeeping, device epoch)
    if rec is not None and n_max > TR_MAX_N:
        raise RuntimeError(f"{MARK} translate: the grid path ({n_max} entries) is not recorded")
    # --- from here: the sync-free body's host steps, in its order ---------------------------------------------------------
    if rec is None:
        m._drain_pending()
    if n_max == 0:
        return global_locs.to(torch.int64)
    if rec is None and n_max > m._host_free_lb:
        m._poll_snapshot()
        if n_max > m._host_free_lb:
            return m._exact_section(m._translate_write_legacy, global_locs, _valid_mask(global_locs, commit_lens))
    # formhp-pkgh-1028: > TR_MAX_N entries = the grid path, its phase buffers + the CUB scan's temp in one device scratch
    # (torch's caching allocator: capture-safe, a few hundred KB for the live 9472 entries); the CPU build needs none
    sb = int(L.formhp_rt_translate_scratch(n_max)) if n_max > TR_MAX_N else 0
    if sb < 0:
        fallback(f"translate: the grid path does not take {n_max} entries (scratch query {sb})")
        return m._translate_write_sync_free(global_locs, _valid_mask(global_locs, commit_lens))
    scratch = torch.empty(sb, dtype=torch.uint8, device=global_locs.device) if sb > 0 else None
    d = torch.empty(global_locs.shape, dtype=torch.int64, device=global_locs.device)
    a = RtTranslateC(
        global_locs.data_ptr(), commit_lens.data_ptr() if commit_lens is not None else None, d.data_ptr(),
        m.map.data_ptr(), m._free.data_ptr(), m._slot_global.data_ptr(), m._slot_tail.data_ptr(),
        m._slot_epoch.data_ptr(), m._counters.data_ptr(),
        n_max, width, int(m.map.numel()), int(m._epoch), cl_kind, 0,
        scratch.data_ptr() if scratch is not None else None, sb,
        rec.epoch_word(int(m._epoch)).data_ptr() if rec is not None else None,
    )
    rc = L.formhp_rt_translate(ctypes.byref(a), _stream(global_locs))
    if rc == RT_E_PARTIAL:
        # formhp-rtpartial-1028: the grid path failed AFTER its Phase C launch -- the free stack may be popped and map /
        # slot_* written while counters[0] is not decremented. The eager chain on top would pop the same slots again
        # (double slots = foreign KV): no fallback, no further round on this mapper.
        msg = (f"{MARK} PARTIAL WRITE: translate grid path ({n_max} entries) failed after its Phase C launch (rc={rc}); "
               f"the draft-slot mapper (map, free stack, slot_*, counters) may be partly written -- no eager fallback "
               f"(it would hand out the same slots twice), this rank must stop")
        logger.error(msg)
        raise RoundTailPartialWrite(msg)
    if rc != RT_OK:
        if rec is not None:
            raise RuntimeError(f"{MARK} translate: launch returned {rc} while recording")
        fallback(f"translate: launch returned {rc}")
        # nothing was written: every code but RT_E_PARTIAL is returned before Phase C (the one-block path is ONE launch,
        # the grid path's Phases A/B write the scratch only); the sync-free body (its drain is a no-op now, its bound check
        # passes as above)
        return m._translate_write_sync_free(global_locs, _valid_mask(global_locs, commit_lens))
    if rec is None:
        m._alloc_ub_total += n_max
        m._host_free_lb -= n_max
        m._poll_snapshot()
    stats["translate"] += 1
    if n_max > TR_MAX_N:
        stats["translate_grid"] += 1
        if stats["translate_grid"] in (1, 1024) or stats["translate_grid"] % 16384 == 0:
            logger.info("%s translate grid path: calls=%d (this one %d entries > %d, scratch %d B; all translates=%d "
                        "fallbacks=%d)", MARK, stats["translate_grid"], n_max, TR_MAX_N, sb, stats["translate"],
                        stats["fallbacks"])
    return d


# ---------------------------------------------------------------------------------------------------------------------------
# tailgather (formhp-tailgather-1028)
# ---------------------------------------------------------------------------------------------------------------------------
_TG_MAPPER_DTYPES = (("map", torch.int32), ("_slot_tail", torch.bool), ("_slot_epoch", torch.int64), ("_counters", torch.int64))
_TG_LIVE_NOTED: list = []  # the first live (non-self-test) call is named once


def _tg_vec(t: torch.Tensor, bs: int, dev) -> Optional[int]:
    if t is None or t.ndim != 1 or int(t.shape[0]) != bs or not t.is_contiguous() or t.device != dev:
        return None
    return _kind(t)


def _tg_table(t: torch.Tensor, dev) -> Optional[int]:
    if t is None or t.ndim != 2 or t.device != dev or t.stride(1) != 1 or int(t.shape[0]) < 1 or int(t.shape[1]) < 1:
        return None
    return _kind(t)


def _tg_overlap(x: torch.Tensor, y: torch.Tensor) -> bool:
    """One storage under both tables: the halves' disjointness (gather writes the draft, both read the target) is void."""
    return x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()


def tail_gather(
    mapper,
    target_req_to_token: torch.Tensor,
    draft_req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    start: torch.Tensor,
    lengths: torch.Tensor,
    max_len: int,
    *,
    lookback: int = 0,
    return_holes: bool = False,
) -> Optional[Tuple[Optional[torch.Tensor]]]:
    """``mapper.clear_window_tail_for_rows(target, rows, start, lengths, max_len, lookback=lookback)`` followed by
    ``rebuild_window_rows_sync_free(mapper=mapper, target..., draft..., rows, start, lengths, max_len, return_holes)`` as ONE
    launch. Returns ``(holes,)`` (``holes`` = what the rebuild returns: the bool hole block or None) when taken, ``None`` when
    not taken -- nothing touched, the caller runs the two eager calls itself. The caller's ``mapper.begin_round()`` comes
    first, as for the eager calls."""
    dev = target_req_to_token.device
    L = _ready("tailgather", target_req_to_token)
    if L is None:
        return None
    m = mapper
    if not getattr(m, "sync_free", False) or getattr(m, "_in_exact", True):
        return None
    bs = int(req_pool_indices.shape[0]) if req_pool_indices.ndim == 1 else -1
    max_len = int(max_len)
    lookback = int(lookback)
    if bs < 0 or lookback < 0:
        fallback("tailgather: request rows not a vector / negative lookback")
        return None
    if bs > TG_MAX_BS:
        fallback(f"tailgather: {bs} requests > {TG_MAX_BS} (the grid's y axis)")
        return None
    tk, dk = _tg_table(target_req_to_token, dev), _tg_table(draft_req_to_token, dev)
    rk, sk, lk = _tg_vec(req_pool_indices, bs, dev), _tg_vec(start, bs, dev), _tg_vec(lengths, bs, dev)
    if None in (tk, dk, rk, sk, lk):
        fallback("tailgather: an input is not a contiguous int32/int64 row vector / inner-contiguous table on one device")
        return None
    if _tg_overlap(target_req_to_token, draft_req_to_token):
        fallback("tailgather: the target and draft req_to_token share storage")
        return None
    for name, dt in _TG_MAPPER_DTYPES:
        t = getattr(m, name, None)
        if t is None or t.dtype is not dt or not t.is_contiguous() or t.device != dev:
            fallback("tailgather: the mapper's state tensors are not the dtypes / device this build takes")
            return None
    if not m._on_owner_stream():
        return None  # the mapper's exact section (foreign stream): the eager calls
    # the eager rebuild raises before writing a row when the host bound exceeds the draft table: let it (the clear runs first)
    if bs > 0 and max_len > int(draft_req_to_token.shape[1]):
        return None
    # --- from here: the eager calls' host steps, in their order --------------------------------------------------------
    if bs == 0 or max_len <= 0:
        return (None,)  # both eager calls return before their drain
    rec = _recording()  # formhp-cxxloop-1029 (see translate_write)
    if rec is None:
        m._drain_pending()
    holes = torch.empty((bs, max_len), dtype=torch.bool, device=dev) if return_holes else None
    a = RtTailGatherC(
        target_req_to_token.data_ptr(), draft_req_to_token.data_ptr(), req_pool_indices.data_ptr(), start.data_ptr(),
        lengths.data_ptr(), m.map.data_ptr(), m._slot_tail.data_ptr(), m._slot_epoch.data_ptr(), m._counters.data_ptr(),
        holes.data_ptr() if holes is not None else None,
        bs, max_len, lookback, int(m._epoch), int(m.map.numel()), int(m._slot_tail.numel()),
        int(target_req_to_token.shape[0]), int(target_req_to_token.shape[1]), int(target_req_to_token.stride(0)),
        int(draft_req_to_token.shape[0]), int(draft_req_to_token.shape[1]), int(draft_req_to_token.stride(0)),
        tk, dk, rk, sk, lk, TG_CLEAR | TG_GATHER,
        rec.epoch_word(int(m._epoch)).data_ptr() if rec is not None else None,
    )
    rc = L.formhp_rt_tailgather(ctypes.byref(a), _stream(target_req_to_token))
    if rc != RT_OK:
        if rec is not None:
            raise RuntimeError(f"{MARK} tailgather: launch returned {rc} while recording")
        fallback(f"tailgather: launch returned {rc}")
        return None  # nothing written (formhp_rt_tailgather); the caller's eager calls (their drain is a no-op now)
    if rec is None:
        m._poll_snapshot()  # translate_read_rows' last host step
    stats["tailgather"] += 1
    if not _TG_LIVE_NOTED and not getattr(_TL, "selftest", False):
        _TG_LIVE_NOTED.append(True)
        logger.info("%s tailgather on: window-tail clear + draft row rebuild as ONE native launch per round (was 42 torch "
                    "ops; FLLIPER_FORMHP_ROUNDTAIL_TAILGATHER=0 = the eager calls)", MARK)
    return (holes,)


# ---------------------------------------------------------------------------------------------------------------------------
# tail
# ---------------------------------------------------------------------------------------------------------------------------
def commit_tail(
    candidates: torch.Tensor,
    accept_len: torch.Tensor,
    bonus: torch.Tensor,
    prefix_lens: torch.Tensor,
    *,
    mamba: bool = False,
    seq_pre: Optional[torch.Tensor] = None,
    interval: int = 0,
):
    """``_commit_accept`` + ``new_seq_lens = prefix_lens + commit_lens`` (+ with ``mamba`` the GDN commit's
    ``last_correct_step_indices`` and, with ``seq_pre``/``interval``, ``mamba_steps_to_track``) in one launch.

    Returns ``(out_tokens, commit_lens, new_seq_lens, last_correct | None, steps | None)`` or ``None`` (not taken)."""
    L = _ready("tail", candidates)
    if L is None:
        return None
    if candidates.ndim != 2 or accept_len.ndim != 1 or bonus.ndim != 1 or prefix_lens.ndim != 1:
        return None
    bs, block = int(candidates.shape[0]), int(candidates.shape[1])
    ck, ak, pk = _kind(candidates), _kind(accept_len), _kind(prefix_lens)
    sk = _kind(seq_pre) if seq_pre is not None else RT_I64
    dev = candidates.device
    ins = (candidates, accept_len, bonus, prefix_lens) + ((seq_pre,) if seq_pre is not None else ())
    if (None in (ck, ak, pk, sk) or bonus.dtype is not torch.int64 or block < 1
            or any(t.device != dev or not t.is_contiguous() or (t.ndim == 1 and int(t.shape[0]) != bs) for t in ins)):
        fallback("tail: inputs not contiguous int32/int64 [bs]/[bs, block] on one device")
        return None
    track = seq_pre is not None and int(interval) > 0
    flags = TAIL_COMMIT | TAIL_NSL | (TAIL_MAMBA if mamba else 0) | (TAIL_TRACK if (mamba and track) else 0)
    # one int64 allocation, carved: out_tokens | new_seq_lens (int64) | last_correct | steps | commit (int32 pairs)
    nsl64 = pk == RT_I64
    n_nsl = bs if nsl64 else 0
    n_m = bs if mamba else 0
    n_s = bs if (mamba and track) else 0
    n_c = (bs + 1) // 2
    off = bs * block
    flat = torch.empty(off + n_nsl + n_m + n_s + n_c, dtype=torch.int64, device=dev)
    out_tokens = flat[:off].view(bs, block)
    if nsl64:
        nsl = flat[off:off + bs]
    else:
        nsl = torch.empty(bs, dtype=prefix_lens.dtype, device=dev)
    o = off + n_nsl
    last_correct = flat[o:o + bs] if mamba else None
    o += n_m
    steps = flat[o:o + bs] if (mamba and track) else None
    o += n_s
    commit = flat[o:o + n_c].view(torch.int32)[:bs]
    a = RtTailC(
        candidates.data_ptr(), accept_len.data_ptr(), bonus.data_ptr(), prefix_lens.data_ptr(),
        seq_pre.data_ptr() if seq_pre is not None else None, None, None,
        out_tokens.data_ptr(), commit.data_ptr(), nsl.data_ptr(),
        last_correct.data_ptr() if last_correct is not None else None, steps.data_ptr() if steps is not None else None,
        bs, block, int(interval) if track else 0, ck, ak, pk, sk, pk, flags,
    )
    rc = L.formhp_rt_tail(ctypes.byref(a), _stream(candidates))
    if rc != 0:
        fallback(f"tail: launch returned {rc}")
        return None
    stats["tail"] += 1
    return out_tokens, commit, nsl, last_correct, steps


def mamba_steps(
    commit_lens: torch.Tensor,
    new_seq_lens: torch.Tensor,
    *,
    seq_pre: Optional[torch.Tensor] = None,
    interval: int = 0,
):
    """The GDN commit's step math alone (the greedy Triton accept already produced commit_lens / new_seq_lens):
    ``(last_correct, steps | None)`` or ``None``."""
    L = _ready("tail", commit_lens)
    if L is None:
        return None
    bs = int(commit_lens.shape[0]) if commit_lens.ndim == 1 else -1
    nk = _kind(new_seq_lens)
    sk = _kind(seq_pre) if seq_pre is not None else RT_I64
    dev = commit_lens.device
    ins = (commit_lens, new_seq_lens) + ((seq_pre,) if seq_pre is not None else ())
    if (bs < 0 or commit_lens.dtype is not torch.int32 or None in (nk, sk)
            or any(t.device != dev or not t.is_contiguous() or t.ndim != 1 or int(t.shape[0]) != bs for t in ins)):
        fallback("tail: mamba step inputs not contiguous int32/int64 [bs] on one device")
        return None
    track = seq_pre is not None and int(interval) > 0
    flat = torch.empty(2 * bs if track else bs, dtype=torch.int64, device=dev)
    last_correct = flat[:bs]
    steps = flat[bs:] if track else None
    a = RtTailC(
        None, None, None, None, seq_pre.data_ptr() if seq_pre is not None else None, commit_lens.data_ptr(),
        new_seq_lens.data_ptr(), None, None, None, last_correct.data_ptr(), steps.data_ptr() if steps is not None else None,
        bs, 1, int(interval) if track else 0, RT_I64, RT_I64, RT_I64, sk, nk,
        TAIL_MAMBA | (TAIL_TRACK if track else 0),
    )
    rc = L.formhp_rt_tail(ctypes.byref(a), _stream(commit_lens))
    if rc != 0:
        fallback(f"tail: mamba step launch returned {rc}")
        return None
    stats["tail"] += 1
    return last_correct, steps


# ---------------------------------------------------------------------------------------------------------------------------
# compact
# ---------------------------------------------------------------------------------------------------------------------------
def compact_lens(
    seq_lens: torch.Tensor,
    *,
    window: int,
    page: int,
    block: int = 0,
    block_end_out: Optional[torch.Tensor] = None,
):
    """``_compute_compact_draft_seq_lens(seq_lens)`` + ``suffix_start = seq_lens.to(int64) - draft_lens.to(int64)`` (+ into
    ``block_end_out`` ``draft_lens + block``) in one launch: ``(draft_lens int32, suffix_start int64)`` or ``None``."""
    L = _ready("compact", seq_lens)
    if L is None:
        return None
    sk = _kind(seq_lens)
    if sk is None or seq_lens.ndim != 1 or not seq_lens.is_contiguous():
        fallback("compact: seq lens not a contiguous int32/int64 vector")
        return None
    bs = int(seq_lens.shape[0])
    dev = seq_lens.device
    if block_end_out is not None and (block_end_out.dtype is not torch.int32 or not block_end_out.is_contiguous()
                                      or block_end_out.device != dev or block_end_out.numel() != bs):
        fallback("compact: block_end buffer not a contiguous int32 [bs] on the device")
        return None
    flat = torch.empty(bs + (bs + 1) // 2, dtype=torch.int64, device=dev)
    suffix = flat[:bs]
    draft = flat[bs:].view(torch.int32)[:bs]
    a = RtCompactC(
        seq_lens.data_ptr(), draft.data_ptr(), suffix.data_ptr(),
        block_end_out.data_ptr() if block_end_out is not None else None,
        bs, int(window), int(page), int(block), sk, 0,
    )
    rc = L.formhp_rt_compact(ctypes.byref(a), _stream(seq_lens))
    if rc != 0:
        fallback(f"compact: launch returned {rc}")
        return None
    stats["compact"] += 1
    return draft, suffix


# ---------------------------------------------------------------------------------------------------------------------------
# accept (formhp-accepttail-1028)
# ---------------------------------------------------------------------------------------------------------------------------
_LOGIT_KINDS = {torch.float32: RT_F32, torch.bfloat16: RT_BF16}
_ACCEPT_LIVE_NOTED: list = []  # the first live (non-self-test) accept call is named once


def _vec_ok(t: Optional[torch.Tensor], dtype, n: int, dev) -> bool:
    return (t is not None and t.dtype is dtype and t.ndim == 1 and int(t.shape[0]) == n and t.is_contiguous()
            and t.device == dev)


def accept_tail(
    candidates: torch.Tensor,
    prefix_lens: torch.Tensor,
    accept_len: torch.Tensor,
    commit_lens: torch.Tensor,
    bonus: torch.Tensor,
    out_tokens: torch.Tensor,
    new_seq_lens: torch.Tensor,
    *,
    logits: Optional[torch.Tensor] = None,
    target_in: Optional[torch.Tensor] = None,
    target_out: Optional[torch.Tensor] = None,
    last_correct: Optional[torch.Tensor] = None,
    steps: Optional[torch.Tensor] = None,
    seq_pre: Optional[torch.Tensor] = None,
    interval: int = 0,
) -> Optional[bool]:
    """The greedy accept of one DFLASH round as ONE native call, into the given outputs (the views of the fused accept
    slot, the Triton accept's dtypes: accept_len / commit_lens / bonus int32 [bs], out_tokens int64 [bs, block],
    new_seq_lens int64 [bs]):

    * target ids: ``torch.argmax(logits, dim=-1)`` into ``target_out`` (int64 [bs * block]) when ``logits`` is given, else
      ``target_in`` (the vocab-parallel argmax's ids, [bs, block] int32/int64);
    * ``_compute_dflash_accept_bonus_triton_unchecked`` on them, bit for bit;
    * with ``last_correct`` the GDN commit's ``commit_lens.to(int64) - 1``, with ``steps`` / ``seq_pre`` / ``interval``
      its ``mamba_steps_to_track`` (``_update_target_mamba_state_after_verify``'s chain).

    ``True`` = taken; ``None`` = not taken and NOTHING written (named once): the caller runs its old chain."""
    L = _ready("accept", candidates)
    if L is None:
        return None
    dev = candidates.device
    if candidates.ndim != 2 or not candidates.is_contiguous():
        fallback("accept: candidates not a contiguous [bs, block] tensor")
        return None
    bs, block = int(candidates.shape[0]), int(candidates.shape[1])
    ck, pk = _kind(candidates), _kind(prefix_lens)
    if (ck is None or pk is None or block < 1 or not _vec_ok(prefix_lens, prefix_lens.dtype, bs, dev)
            or not _vec_ok(accept_len, torch.int32, bs, dev) or not _vec_ok(commit_lens, torch.int32, bs, dev)
            or not _vec_ok(bonus, torch.int32, bs, dev) or not _vec_ok(new_seq_lens, torch.int64, bs, dev)
            or out_tokens.dtype is not torch.int64 or tuple(out_tokens.shape) != (bs, block)
            or not out_tokens.is_contiguous() or out_tokens.device != dev):
        fallback("accept: candidates / prefix lens / outputs not the Triton accept's contiguous dtypes on one device")
        return None
    mode = 0
    lk = tk = 0
    vocab = ld = 0
    rows = bs * block
    if logits is not None:
        lk = _LOGIT_KINDS.get(logits.dtype)
        if (lk is None or logits.ndim != 2 or int(logits.shape[0]) != rows or int(logits.shape[1]) < 1
                or logits.stride(1) != 1 or logits.device != dev or not _vec_ok(target_out, torch.int64, rows, dev)):
            fallback("accept: verify logits not fp32/bf16 [bs * block, vocab] rows with unit column stride "
                     "(or no int64 argmax scratch)")
            return None
        vocab, ld = int(logits.shape[1]), int(logits.stride(0))
        mode |= ACC_ARGMAX
    else:
        tk = _kind(target_in) if target_in is not None else None
        if (tk is None or target_in.numel() != rows or not target_in.is_contiguous() or target_in.device != dev):
            fallback("accept: target ids not a contiguous int32/int64 [bs, block] tensor")
            return None
    track = steps is not None and seq_pre is not None and int(interval) > 0
    sk = RT_I64
    if last_correct is not None:
        if not _vec_ok(last_correct, torch.int64, bs, dev):
            fallback("accept: last_correct not a contiguous int64 [bs]")
            return None
        mode |= ACC_MAMBA
        if track:
            sk = _kind(seq_pre)
            if sk is None or not _vec_ok(steps, torch.int64, bs, dev) or not _vec_ok(seq_pre, seq_pre.dtype, bs, dev):
                fallback("accept: GDN step inputs not contiguous int32/int64 [bs]")
                return None
            mode |= ACC_TRACK
    elif steps is not None:
        fallback("accept: track steps without last_correct")
        return None
    a = RtAcceptC(
        logits.data_ptr() if logits is not None else None,
        target_in.data_ptr() if target_in is not None else None,
        target_out.data_ptr() if (logits is not None) else None,
        candidates.data_ptr(), prefix_lens.data_ptr(), seq_pre.data_ptr() if track else None,
        accept_len.data_ptr(), commit_lens.data_ptr(), bonus.data_ptr(), out_tokens.data_ptr(), new_seq_lens.data_ptr(),
        last_correct.data_ptr() if last_correct is not None else None, steps.data_ptr() if track else None,
        bs, block, vocab, ld, int(interval) if track else 0,
        lk, tk or 0, ck, pk, sk, mode,
    )
    rc = L.formhp_rt_accept(ctypes.byref(a), _stream(candidates))
    if rc != RT_OK:
        # every code is returned before an output is written (formhp_round_tail.cu formhp_rt_accept)
        fallback(f"accept: launch returned {rc}")
        return None
    stats["accept"] += 1
    if not _ACCEPT_LIVE_NOTED and not getattr(_TL, "selftest", False):
        _ACCEPT_LIVE_NOTED.append(1)
        logger.info("%s accept on: argmax%s + accept/bonus + GDN steps as ONE native call into the fused accept slot "
                    "(bs=%d block=%d; FLLIPER_FORMHP_ROUNDTAIL_ACCEPT=0 = the torch/Triton chain)", MARK,
                    "" if logits is not None else " (vocab-parallel ids)", bs, block)
    return True


# ---------------------------------------------------------------------------------------------------------------------------
# eager references (the chains of dflash_worker_v2.py, verbatim) + the device self-test
# ---------------------------------------------------------------------------------------------------------------------------
def ref_commit_accept(candidates, accept_len, bonus_tokens):
    out_tokens = torch.empty_like(candidates, dtype=torch.int64)
    out_tokens[:, :-1].copy_(candidates[:, 1:])
    out_tokens[:, -1].fill_(0)
    out_tokens.scatter_(1, accept_len.to(torch.int64)[:, None], bonus_tokens[:, None])
    return out_tokens, accept_len.to(torch.int32) + 1


def ref_mamba_steps(seq_pre, seq_post, commit_lens, interval):
    last = commit_lens.to(torch.int64) - 1
    if seq_pre is None or not interval:
        return last, None
    to_track_mask = seq_pre // interval != seq_post // interval
    tracking_point = seq_post // interval * interval
    to_track_ith = torch.clamp(tracking_point - seq_pre - 1, min=0)
    can_track_mask = to_track_mask & (to_track_ith < commit_lens.to(to_track_ith.dtype))
    steps = torch.where(can_track_mask, to_track_ith.to(torch.int64),
                        torch.full_like(to_track_ith, -1, dtype=torch.int64))
    return last, steps


def ref_compact_lens(seq_lens, window, page):
    visible_lens = torch.clamp(seq_lens.to(dtype=torch.int32), max=int(window))
    if page <= 1:
        return visible_lens
    seq_lens_i64 = seq_lens.to(torch.int64)
    visible_start = seq_lens_i64 - visible_lens.to(torch.int64)
    aligned_start = visible_start - torch.remainder(visible_start, page)
    return (seq_lens_i64 - aligned_start).to(torch.int32)


def ref_accept(candidates, target_predict, prefix_lens):
    """The Triton accept's outputs (``_dflash_accept_bonus_contig_kernel``) by the eager chain of the worker:
    ``compute_dflash_correct_drafts_and_bonus`` + ``_commit_accept`` + ``prefix_lens + commit_lens`` in the Triton buffers'
    dtypes (bonus int32, new_seq_lens int64). Returns (accept_len, commit_lens, bonus, out_tokens, new_seq_lens)."""
    bs = int(candidates.shape[0])
    matches = candidates[:, 1:] == target_predict[:, :-1]
    acc = matches.to(torch.int32).cumprod(dim=1).sum(dim=1).to(torch.int32)
    bon = target_predict[torch.arange(bs, device=target_predict.device), acc].to(torch.int64)
    out, com = ref_commit_accept(candidates, acc, bon)
    nsl = (prefix_lens + com.to(prefix_lens.dtype)).to(torch.int64)
    return acc, com, bon.to(torch.int32), out, nsl


def _mapper_state(m) -> Tuple[torch.Tensor, ...]:
    return tuple(getattr(m, n).clone() for n, _ in _MAPPER_DTYPES)


def _selftest_translate(device, gen) -> str:
    from flliper.srt.speculative.dflash_solo_pool import DraftKVSlotMapper

    G, S = 4096, 640
    a = DraftKVSlotMapper(G, S, ctx_cap=S, device=device, sync_free=True)
    b = DraftKVSlotMapper(G, S, ctx_cap=S, device=device, sync_free=True)
    a.bind_owner_stream()
    b.bind_owner_stream()
    for rnd in range(24):
        # one decode round's two calls: the draft prep's block translate (allocating), then the x_kv commit's
        # prefix-valid translate of the same globals in the same epoch
        a.begin_round()
        b.begin_round()
        rows, width = int(torch.randint(1, 7, (1,), generator=gen)), 8
        g = (torch.randperm(G, generator=gen)[: rows * width] + 1).to(torch.int64).view(rows, width).to(device)
        cl = torch.randint(0, width + 1, (rows,), generator=gen, dtype=torch.int32).to(device)
        for step in (0, 1):
            if step == 0:
                want = a.translate_write(g.reshape(-1))
                got = translate_write(b, g.reshape(-1))
            else:
                want = a.translate_write(g, valid=_valid_mask(g, cl))
                got = translate_write(b, g, cl)
            if got is None:
                return f"round {rnd}.{step}: not taken"
            if not torch.equal(want, got):
                return f"round {rnd}.{step}: draft slots differ"
            for (n, _), x, y in zip(_MAPPER_DTYPES, _mapper_state(a), _mapper_state(b)):
                if not torch.equal(x, y):
                    return f"round {rnd}.{step}: mapper.{n} differs"
            if a._host_free_lb != b._host_free_lb or a._alloc_ub_total != b._alloc_ub_total:
                return f"round {rnd}.{step}: host bookkeeping differs"
        if rnd % 4 == 3:  # frees between rounds (the allocator listener's queue)
            fr = (torch.randperm(G, generator=gen)[:40] + 1).to(torch.int64).to(device)
            a.on_global_free(fr)
            b.on_global_free(fr)
    return ""


def _selftest_translate_grid(device, gen) -> str:
    """formhp-pkgh-1028: the grid path (> TR_MAX_N entries) against the chain -- the live x_kv shape (74 x 128 = 9472
    entries, prefix-valid), the edges 4097 / 8193 flat, globals already mapped (the second call of a round) and global 0
    (the hole) inside the batch; every call must be the grid launch (counted), not the exact section."""
    from flliper.srt.speculative.dflash_solo_pool import DraftKVSlotMapper

    G, S = 131072, 65536  # the six calls bound 43524 allocations: never the exact section, even without a snapshot refresh
    a = DraftKVSlotMapper(G, S, ctx_cap=S, device=device, sync_free=True)
    b = DraftKVSlotMapper(G, S, ctx_cap=S, device=device, sync_free=True)
    a.bind_owner_stream()
    b.bind_owner_stream()
    shapes = ((74, 128), (4097,), (8193,))
    for rnd, shp in enumerate(shapes):
        a.begin_round()
        b.begin_round()
        n = 1
        for x in shp:
            n *= x
        g = (torch.randperm(G - 1, generator=gen)[:n] + 1).to(torch.int64)
        g[n // 3] = 0  # the padded dummy global (maps to the hole) inside the batch
        g = g.view(shp).to(device)
        cl = torch.randint(0, shp[-1] + 1, (shp[0],), generator=gen, dtype=torch.int32).to(device) if len(shp) == 2 else None
        for step in (0, 1):
            before = stats["translate_grid"]
            if cl is not None and step == 1:
                want = a.translate_write(g, valid=_valid_mask(g, cl))
                got = translate_write(b, g, cl)
            else:
                want = a.translate_write(g.reshape(-1))
                got = translate_write(b, g.reshape(-1))
            if got is None:
                return f"grid round {rnd}.{step} ({n} entries): not taken"
            if stats["translate_grid"] != before + 1:
                return f"grid round {rnd}.{step} ({n} entries): not the grid launch (exact section?)"
            if not torch.equal(want.reshape(-1), got.reshape(-1)):
                return f"grid round {rnd}.{step} ({n} entries): draft slots differ"
            for (nm, _), x, y in zip(_MAPPER_DTYPES, _mapper_state(a), _mapper_state(b)):
                if not torch.equal(x, y):
                    return f"grid round {rnd}.{step} ({n} entries): mapper.{nm} differs"
            if a._host_free_lb != b._host_free_lb or a._alloc_ub_total != b._alloc_ub_total:
                return f"grid round {rnd}.{step} ({n} entries): host bookkeeping differs"
        fr = g.reshape(-1)[: n // 2]
        fr = fr[fr > 0]
        a.on_global_free(fr)
        b.on_global_free(fr)
    return ""


def _selftest_tail(device, gen) -> str:
    for rnd in range(32):
        bs, block = int(torch.randint(1, 9, (1,), generator=gen)), 8
        cand = torch.randint(0, 150000, (bs, block), generator=gen, dtype=torch.int64).to(device)
        acc = torch.randint(0, block, (bs,), generator=gen, dtype=torch.int32).to(device)
        bonus = torch.randint(0, 150000, (bs,), generator=gen, dtype=torch.int64).to(device)
        pre = torch.randint(0, 300000, (bs,), generator=gen, dtype=torch.int64).to(device)
        interval = [0, 1, 64, 256, 1024][rnd % 5]
        got = commit_tail(cand, acc, bonus, pre, mamba=True, seq_pre=pre.clone(), interval=interval)
        if got is None:
            return f"round {rnd}: not taken"
        out, com = ref_commit_accept(cand, acc, bonus)
        nsl = pre + com.to(pre.dtype)
        last, steps = ref_mamba_steps(pre, nsl, com, interval)
        if not (torch.equal(out, got[0]) and torch.equal(com, got[1]) and torch.equal(nsl, got[2])
                and torch.equal(last, got[3]) and ((steps is None and got[4] is None) or torch.equal(steps, got[4]))):
            return f"round {rnd}: commit tail differs"
        ms = mamba_steps(com, nsl, seq_pre=pre, interval=interval)
        if ms is None or not torch.equal(ms[0], last) or not ((steps is None and ms[1] is None) or torch.equal(ms[1], steps)):
            return f"round {rnd}: mamba steps differ"
    return ""


def _selftest_compact(device, gen) -> str:
    for rnd in range(24):
        bs = int(torch.randint(1, 9, (1,), generator=gen))
        sl = torch.randint(0, 300000, (bs,), generator=gen, dtype=torch.int64).to(device)
        window, page = [2048, 4096, 7][rnd % 3], [1, 16, 64, 1][rnd % 4]
        be = torch.empty(bs, dtype=torch.int32, device=device)
        got = compact_lens(sl, window=window, page=page, block=8, block_end_out=be)
        if got is None:
            return f"round {rnd}: not taken"
        dl = ref_compact_lens(sl, window, page)
        if not (torch.equal(dl, got[0]) and torch.equal(sl.to(torch.int64) - dl.to(torch.int64), got[1])
                and torch.equal(dl + 8, be)):
            return f"round {rnd}: compact lengths differ"
    return ""


def _accept_case(gen, device, bs, block, vocab, *, dtype=torch.float32, pad=0, nan=False, pre_dtype=torch.int64,
                 cand_dtype=torch.int64):
    """Synthetic verify logits ([bs * block, vocab], row stride vocab + pad) with forced ties and optional NaN rows, and
    candidates that match the target's argmax for a random prefix of each row (every accept length occurs)."""
    rows = bs * block
    full = torch.randn(rows, vocab + pad, generator=gen) * 4
    lg = full[:, :vocab]
    am = torch.argmax(lg, dim=-1)
    for r in range(0, rows, 3):  # a tie with a later column, and one with an earlier column
        c = int(torch.randint(0, vocab, (1,), generator=gen))
        lg[r, c] = lg[r, am[r]]
    if nan:
        for r in range(1, rows, 5):
            lg[r, int(torch.randint(0, vocab, (1,), generator=gen))] = float("nan")
    lg = lg.to(dtype)
    tgt = torch.argmax(lg, dim=-1).view(bs, block)
    cand = torch.randint(0, vocab, (bs, block), generator=gen, dtype=torch.int64)
    for b in range(bs):
        k = int(torch.randint(0, block, (1,), generator=gen))
        cand[b, 1:1 + k] = tgt[b, :k]
    pre = torch.randint(0, 300000, (bs,), generator=gen).to(pre_dtype)
    full_dev = full.to(dtype).to(device)
    full_dev[:, :vocab].copy_(lg.to(device))
    return full_dev[:, :vocab], cand.to(cand_dtype).to(device), pre.to(device)


def _accept_outs(bs, block, device):
    flat = torch.zeros(bs * (8 + 2 * block) + 2, dtype=torch.int32, device=device)  # one buffer, like the fused slot
    o = 0
    acc = flat[o:o + bs]
    com = flat[o + bs:o + 2 * bs]
    bon = flat[o + 2 * bs:o + 3 * bs]
    o = 3 * bs + (3 * bs) % 2
    nsl = flat[o:o + 2 * bs].view(torch.int64)
    out = flat[o + 2 * bs:o + 2 * bs + 2 * bs * block].view(torch.int64).view(bs, block)
    o2 = o + 2 * bs + 2 * bs * block
    lc = flat[o2:o2 + 2 * bs].view(torch.int64)
    stp = torch.empty(bs, dtype=torch.int64, device=device)
    return acc, com, bon, out, nsl, lc, stp


def _selftest_accept(device, gen) -> str:
    triton_fn = None
    if torch.device(device).type == "cuda":
        try:
            from flliper.kernels.ops.speculative.dflash import _compute_dflash_accept_bonus_triton_unchecked as triton_fn
        except Exception:  # noqa: BLE001 -- the eager chain alone is the reference
            triton_fn = None
    cases = 0
    for rnd in range(24):
        bs = [1, 6, 16, 3][rnd % 4]
        block = [2, 4, 16, 8, 1][rnd % 5]
        vocab = [1000, 4099, 151, 7][rnd % 4]
        dtype = torch.bfloat16 if rnd % 3 == 1 else torch.float32
        logits, cand, pre = _accept_case(gen, device, bs, block, vocab, dtype=dtype, pad=(rnd % 2) * 5, nan=rnd % 6 == 5,
                                         pre_dtype=torch.int32 if rnd % 4 == 3 else torch.int64)
        interval = [0, 1, 64, 256][rnd % 4]
        seq_pre = (pre.to(torch.int64) - torch.randint(0, 40, (bs,), generator=gen).to(device)).clamp(min=0)
        acc, com, bon, out, nsl, lc, stp = _accept_outs(bs, block, device)
        tbuf = torch.empty(bs * block, dtype=torch.int64, device=device)
        ok = accept_tail(cand, pre, acc, com, bon, out, nsl, logits=logits, target_out=tbuf, last_correct=lc,
                         steps=stp if interval else None, seq_pre=seq_pre if interval else None, interval=interval)
        if ok is None:
            return f"round {rnd}: not taken"
        tgt = torch.argmax(logits, dim=-1).view(bs, block)
        if not torch.equal(tbuf.view(bs, block), tgt):
            return f"round {rnd}: argmax differs"
        want = ref_accept(cand, tgt, pre)
        for nm, w, g in zip(("accept_len", "commit_lens", "bonus", "out_tokens", "new_seq_lens"), want,
                            (acc, com, bon, out, nsl)):
            if w.dtype != g.dtype or not torch.equal(w, g):
                return f"round {rnd}: {nm} differs from the eager chain"
        if triton_fn is not None:
            t_out = _accept_outs(bs, block, device)
            triton_fn(candidates=cand, target_top1=tgt, accept_lens_out=t_out[0], commit_lens_out=t_out[1],
                      bonus_ids_out=t_out[2], out_tokens_out=t_out[3], prefix_lens=pre, new_seq_lens_out=t_out[4])
            for nm, w, g in zip(("accept_len", "commit_lens", "bonus", "out_tokens", "new_seq_lens"), t_out[:5],
                                (acc, com, bon, out, nsl)):
                if not torch.equal(w, g):
                    return f"round {rnd}: {nm} differs from the Triton accept"
        last, steps = ref_mamba_steps(seq_pre if interval else None, want[4], want[1], interval)
        if not torch.equal(lc, last) or (steps is not None and not torch.equal(stp, steps)):
            return f"round {rnd}: GDN steps differ"
        # the vocab-parallel argmax's ids (no logits)
        acc2, com2, bon2, out2, nsl2, lc2, _ = _accept_outs(bs, block, device)
        ok = accept_tail(cand, pre, acc2, com2, bon2, out2, nsl2, target_in=tgt.contiguous(), last_correct=lc2)
        if ok is None or not all(torch.equal(x, y) for x, y in zip((acc2, com2, bon2, out2, nsl2, lc2),
                                                                   (acc, com, bon, out, nsl, lc))):
            return f"round {rnd}: target-ids path differs"
        cases += 1
    return "" if cases else "no case ran"


def _tg_case(gen, device, G, rows, width, tgt_dtype):
    """A target req_to_token with every kind of entry the window prep meets: mapped globals, unmapped globals, global 0."""
    return torch.randint(0, G + 1, (rows, width), generator=gen).to(tgt_dtype).to(device)


def _selftest_tailgather(device, gen) -> str:
    """formhp-tailgather-1028: the launch against the two eager calls (clear_window_tail_for_rows + rebuild_window_rows_sync_free)
    on two mappers from the same state: marks set by a prefill, rounds of random batches (distinct rows, lookback 0 / the
    window / larger than start, padded host bound, lengths 0, int32/int64 inputs, hole block on/off), frees between rounds;
    the draft tables, the hole blocks and every mapper buffer must be equal after every round."""
    from flliper.srt.speculative.dflash_solo_pool import DraftKVSlotMapper, rebuild_window_rows_sync_free

    G, S, rows, width, dwidth = 3000, 900, 12, 640, 360
    a = DraftKVSlotMapper(G, S, ctx_cap=S, device=device, sync_free=True)
    b = DraftKVSlotMapper(G, S, ctx_cap=S, device=device, sync_free=True)
    a.bind_owner_stream()
    b.bind_owner_stream()
    mapped = (torch.randperm(G, generator=gen)[:700] + 1).to(torch.int64).to(device)
    for m in (a, b):
        m.translate_write(mapped)
        m.mark_window_tail(mapped[:400])
    ta = torch.full((rows, dwidth), -7, dtype=torch.int32, device=device)
    tb = ta.clone()
    for rnd in range(24):
        tgt = _tg_case(gen, device, G, rows, width, torch.int32 if rnd % 3 else torch.int64)
        bs = int(torch.randint(1, 7, (1,), generator=gen))
        rpi = torch.randperm(rows, generator=gen)[:bs].to(torch.int64 if rnd % 2 else torch.int32).to(device)
        lengths = torch.randint(0, 300, (bs,), generator=gen).to(torch.int32 if rnd % 4 else torch.int64)
        lengths[0] = 0 if rnd % 5 == 4 else lengths[0]
        start = torch.randint(0, 300, (bs,), generator=gen).to(torch.int64 if rnd % 3 else torch.int32)
        max_len = int(lengths.max()) + int(torch.randint(0, 9, (1,), generator=gen))
        lookback = [0, 64, 400][rnd % 3]
        holes_on = rnd % 2 == 0
        lengths, start = lengths.to(device), start.to(device)
        a.begin_round()
        b.begin_round()
        a.clear_window_tail_for_rows(tgt, rpi, start, lengths, max_len, lookback=lookback)
        want = rebuild_window_rows_sync_free(mapper=a, target_req_to_token=tgt, draft_req_to_token=ta, req_pool_indices=rpi,
                                             start=start, lengths=lengths, max_len=max_len, return_holes=holes_on)
        got = tail_gather(b, tgt, tb, rpi, start, lengths, max_len, lookback=lookback, return_holes=holes_on)
        if got is None:
            return f"round {rnd}: not taken"
        if (want is None) != (got[0] is None) or (want is not None and not torch.equal(want, got[0])):
            return f"round {rnd}: hole block differs"
        if not torch.equal(ta, tb):
            return f"round {rnd}: draft req_to_token differs"
        for (n, _), x, y in zip(_MAPPER_DTYPES, _mapper_state(a), _mapper_state(b)):
            if not torch.equal(x, y):
                return f"round {rnd}: mapper.{n} differs"
        if torch.device(device).type != "cuda" and (a._host_free_lb != b._host_free_lb or a.holes_read_total != b.holes_read_total):
            return f"round {rnd}: host bookkeeping differs"
        if rnd % 4 == 3:  # frees + new marks between rounds
            fr = mapped[torch.randperm(700, generator=gen)[:60].to(device)]
            nm = (torch.randperm(G, generator=gen)[:50] + 1).to(torch.int64).to(device)
            for m in (a, b):
                m.on_global_free(fr)
                m.translate_write(nm)
                m.mark_window_tail(nm)
    return ""


_SELFTESTS = {"translate": _selftest_translate, "tail": _selftest_tail, "compact": _selftest_compact,
              "accept": _selftest_accept, "tailgather": _selftest_tailgather}


def run_selftest(device) -> Dict[str, bool]:
    """Kernel against the eager chain on synthetic state, on a private stream (CUDA) -- once per device; the verdict gates
    the part. On CPU the tests call it directly."""
    dev = torch.device(device)
    key = _dev_key(dev)
    res: Dict[str, bool] = {}
    _TL.selftest = True  # this thread only: the parts run while they are tested; the rounds wait for the verdict
    try:
        ctx = torch.cuda.stream(torch.cuda.Stream(dev)) if dev.type == "cuda" else None
        if ctx is not None:
            ctx.__enter__()
        try:
            for part in PARTS:
                gen = torch.Generator().manual_seed(1027)
                try:
                    why = _SELFTESTS[part](dev, gen)
                except Exception as exc:  # noqa: BLE001
                    why = f"{type(exc).__name__}: {exc}"[:400]
                if dev.type == "cuda":
                    torch.cuda.current_stream(dev).synchronize()
                res[part] = not why
                if why:
                    logger.warning("%s SELFTEST FAIL %s on %s: %s -- this part runs the eager chain", MARK, part, key, why)
                else:
                    logger.info("%s SELFTEST ok %s on %s (bit-identical to the eager chain)", MARK, part, key)
            # formhp-pkgh-1028: the translate grid path (> TR_MAX_N entries), its own verdict
            if res.get("translate"):
                try:
                    why = _selftest_translate_grid(dev, torch.Generator().manual_seed(1028))
                except Exception as exc:  # noqa: BLE001
                    why = f"{type(exc).__name__}: {exc}"[:400]
                if dev.type == "cuda":
                    torch.cuda.current_stream(dev).synchronize()
                res["translate_grid"] = not why
                if why:
                    logger.warning("%s SELFTEST FAIL translate_grid on %s: %s -- translates of more than %d entries run "
                                   "the eager chain (the one-block launch stays on)", MARK, key, why, TR_MAX_N)
                else:
                    logger.info("%s SELFTEST ok translate_grid on %s (> %d entries: 9472 x_kv shape, 4097, 8193; "
                                "bit-identical to the eager chain)", MARK, key, TR_MAX_N)
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
    finally:
        _TL.selftest = False
        for part in PARTS + ("translate_grid",):
            _SELFTEST[(key, part)] = bool(res.get(part, False))
    return res


def reset_for_tests() -> None:
    with _LOCK:
        _SELFTEST.clear()
        _NAMED.clear()
        for k in stats:
            stats[k] = 0
