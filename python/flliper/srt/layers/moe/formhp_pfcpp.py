# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcpp-1026: the prefill MoE window's per-layer control in C++ instead of Python.

Basalt's prefill is eager C++ (reference Basalt @31aacda2, ``src/prefill/prefill.cpp``, MIT): its window builds a
layer's grouping tables in one pass and never reads a flag through the compute stream. What this module moves to C++/CUDA
(``formhp_csrc/formhp_pf.cu`` + the CPU build ``formhp_pf_sim.cpp``, contract ``formhp_pf_common.h``) -- the compute kernels
(Marlin, the conversion, the AVX2 engine) and the cold stream (other strands) are untouched:

* **classify** (host, one call per MoE layer): router ids/weights -> wire ids/weights, the host tier's and the CPU tier's slot /
  weight inputs, and into a per-round stats block the layer's out-of-range count, unique cold count and routed counts -- the op
  chain of ``FormhpHostRuntime._classify_device`` + two ``tier_inputs`` (+ the heat bincount) in ONE kernel. The CUDA bincount of
  that chain read ``max()`` per layer (a device->host sync per MoE window); the block is read once at the round end.
* **classify** (peer, one call per request chunk): ids -> its own tier's and the CPU tier's inputs; the range verdict (was one
  ``aminmax`` read per chunk) is counted on the device and checked at the round end, by name.
* **flag spin / header read**: a word of a landing window in DEVICE memory (a 3080's BAR1 window) is read with a 4-byte copy on a
  private non-blocking stream -- the Python ``.item()`` ran on the compute stream, so every poll waited for every kernel queued
  there (the peer could not queue chunk k + 1 before chunk k had computed); a HOST-memory word is an acquire load. One C call per
  spin slice (the GIL is released), deadline and liveness stay in Python.

Every function returns ``None`` when the C++ path is unavailable (switched off, build / load / ABI failure, an input it does not
take) and the caller runs the Python path -- named once per reason (``FORMHP-PFCPP FALLBACK python``). Results are bit-identical
to the Python path (tests: test_formhp_pfcpp_1026.py). ``FLLIPER_FORMHP_PF_CPP`` (default on) switches it.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
import types
from typing import Any, Dict, Optional, Tuple

import torch

from flliper.srt.formhp_placement import TIER_CPU  # noqa: F401 -- the tier code is the placement's (einecode S2 C8)
from flliper.srt import formhp_gilclock

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFCPP"
CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc")
ABI_VERSION = 7  # 7: PfClassifyC.bound / .over (nemochonk-1225); 6: formhp_pf_warm (formhp-pfwarm-1030); 5: formhp_pf_read_try + EBUSY (formhp-pdconcfix-1030)

i32, i64, u32, vp = ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p

#: the library builds: CUDA (CUDA tensors) and the CPU build (host tensors, host-memory words)
KINDS = {
    "cuda": ("libformhp_pf", "PF_SO", ("formhp_pf.cu", "formhp_pf_common.h", "Makefile")),
    "cpu": ("libformhp_pf_sim", "PF_SIM_SO", ("formhp_pf_sim.cpp", "formhp_pf_common.h", "Makefile")),
    # nemochonk-1223 FORMHP-COLLECT-WINDOW: built here, loaded by formhp_collect_window. A kind that ends in "cuda" goes through nvcc; a ".mk" among the sources is its makefile
    "collect_cuda": ("libformhp_collect", "COL_SO", ("formhp_collect.cu", "formhp_collect.h", "formhp_pf_common.h", "formhp_collect.mk")),
    "collect_cpu": ("libformhp_collect_sim", "COL_SIM_SO", ("formhp_collect_sim.cpp", "formhp_collect.h", "formhp_pf_common.h", "formhp_collect.mk")),
    # nemochonk-1224 FORMHP-SEND-WINDOW (formhp_send_window); its scanned seats run the kernels of FORMHP-SEATPUT, compiled in from their one source
    "send_cuda": ("libformhp_send", "SND_SO", ("formhp_send.cu", "formhp_send.h", "formhp_pf_common.h", "formhp_send.mk", "../../../../jit_kernel/csrc/moe/seat_rows_put.cuh")),
    "send_cpu": ("libformhp_send_sim", "SND_SIM_SO", ("formhp_send_sim.cpp", "formhp_send.h", "formhp_pf_common.h", "formhp_send.mk")),
}

FLAG_ZERO, FLAG_COUNTS, FLAG_COLD_UNIQUE = 1, 2, 4
IDS_I32, IDS_I64 = 0, 1
W_F32, W_BF16 = 0, 1


class PfClassifyC(ctypes.Structure):
    _fields_ = [
        ("ids", vp), ("w", vp), ("tier_of", vp), ("slot_of", vp), ("cpu_row", vp),
        ("ids32", vp), ("w32", vp), ("slots_a", vp), ("w_a", vp), ("slots_b", vp), ("w_b", vp), ("stats", vp),
        ("n", i64), ("E", i32), ("ids_kind", i32), ("w_kind", i32), ("tier_a", i32), ("tier_b", i32), ("flags", i32),
        ("bound", vp), ("over", vp),
    ]


class PfWaitC(ctypes.Structure):
    _fields_ = [("addr", vp), ("want", i64), ("budget_ns", i64), ("device", i32), ("cuda_device", i32), ("hdr_addr", vp),
                ("hdr_words", i32), ("pad_", i32)]


class PfWaitOutC(ctypes.Structure):
    _fields_ = [("value", u32), ("ready", i32), ("polls", i64), ("stale", i64), ("cuda_error", i64), ("hdr", u32 * 4),
                ("end_ns", i64)]


class PfReadC(ctypes.Structure):
    _fields_ = [("src", vp), ("dst", vp), ("nbytes", i64), ("device", i32), ("cuda_device", i32)]


MAX_ANY = 8  # formhp_pf_common.h FORMHP_PF_MAX_ANY


class PfWaitAnyC(ctypes.Structure):
    _fields_ = [("addr", vp * MAX_ANY), ("hdr_addr", vp * MAX_ANY), ("want", i64 * MAX_ANY), ("budget_ns", i64), ("block_addr", vp),
                ("n", i32), ("open_mask", i32), ("hdr_words", i32), ("cuda_device", i32), ("word_idx", i32 * MAX_ANY),
                ("block_words", i32), ("pad_", i32)]


class PfWaitAnyOutC(ctypes.Structure):
    _fields_ = [("polls", i64), ("stale", i64), ("end_ns", i64), ("cuda_error", i64), ("ready_mask", i32), ("pad_", i32),
                ("hdr", (u32 * 4) * MAX_ANY)]


ANY_BLOCK_WORDS = 1024  # formhp_pf_common.h FORMHP_PF_ANY_BLOCK_WORDS
#: why the last :func:`wait_any_u32` returned None ('' = it did not) -- the caller names it (a Python scan in a live boot is a defect)
LAST_WHY = ""


MAX_PARTS = 4
FLAG_MODES = {"auto": 0, "memop": 1, "hostfunc": 2}
FLAG_MODE_NAMES = {1: "memop", 2: "hostfunc"}


class PfPutC(ctypes.Structure):
    _fields_ = [("stream", vp), ("dst", vp), ("src", vp * MAX_PARTS), ("nbytes", i64 * MAX_PARTS), ("fence_src", vp),
                ("fence_dst", vp), ("flag_dst", vp), ("header", u32 * 4), ("flag_value", u32), ("n_parts", i32),
                ("has_header", i32), ("cuda_device", i32), ("pad_", i32)]


class PfFlagC(ctypes.Structure):
    _fields_ = [("stream", vp), ("host_ptr", vp), ("value", u32), ("mode", i32), ("cuda_device", i32), ("used", i32),
                ("cuda_error", i64)]


# formhp-se5-1108 (S-E5 stage 2): the stream ops (formhp_pf_common.h FormhpPfStreamOp) -- optional symbols with their own ABI
SE5_ABI_VERSION = 1
SWAIT_MODES = {"auto": 0, "memop": 1, "kernel": 2}
SWAIT_NAMES = {1: "memop", 2: "kernel", 3: "host", 4: "hostfunc"}
SWAIT_DEFAULT_TIMEOUT_S = 10.0


class PfStreamOpC(ctypes.Structure):
    _fields_ = [("stream", vp), ("addr", vp), ("value", u32), ("device", i32), ("mode", i32), ("flush", i32), ("cuda_device", i32),
                ("used", i32), ("cuda_error", i64), ("timeout_ns", i64), ("status", vp), ("flushed", i32), ("pad_", i32)]


# ---------------------------------------------------------------------------------------------------------------------------
# switch + named fallback
# ---------------------------------------------------------------------------------------------------------------------------
_LOCK = threading.Lock()
_LIBS: Dict[str, Any] = {}
_FAILED: Dict[str, str] = {}
_NAMED: set = set()
stats = {"classify_host": 0, "classify_peer": 0, "waits": 0, "reads": 0, "puts": 0, "flags": 0, "stream_flags": 0,
         "fallbacks": 0, "reads_busy": 0, "stream_waits": 0, "stream_writes": 0}


#: formhp-pfcppenv-1105: the switch, decided ONCE per process (None = not decided yet). formhp-pfglue2-1028 had cached the
#: registry's verdict per raw env string, but still read ``os.environ`` on every call -- and every call is every slice of the
#: prefill pass's flag spin (``_wait`` -> ``lib`` -> here) plus every put / flag: 230cq timeline 647 ms a minute in
#: ``os.environ`` (``encode <frozen os>:765``) on the GIL. The variable is a boot switch (no code sets it at run time), like the
#: other once-per-process formhp switches (formhp_embed_host, formhp_lbw); a test that changes it calls :func:`reset_for_tests`.
_ON: Optional[bool] = None


def enabled() -> bool:
    """``FLLIPER_FORMHP_PF_CPP`` (environ.py, default on), read once per process."""
    got = _ON
    if got is None:
        got = _decide()
    return got


def _decide() -> bool:
    global _ON
    try:
        from flliper.srt.environ import envs

        got = bool(envs.FLLIPER_FORMHP_PF_CPP.get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): on
        got = True
    _ON = got
    return got


def reset_for_tests() -> None:
    """Forget the decided switch (a test that changes ``FLLIPER_FORMHP_PF_CPP``); the next :func:`enabled` reads it again."""
    global _ON
    _ON = None


def fallback(reason: str) -> None:
    """Name a reason the Python path runs instead (once per reason)."""
    stats["fallbacks"] += 1
    if reason not in _NAMED:
        _NAMED.add(reason)
        logger.warning("%s FALLBACK python: %s (this part of the prefill window runs the Python path; FLLIPER_FORMHP_PF_CPP=0 "
                       "switches the C++ path off entirely)", MARK, reason)


def _cache_dir() -> str:
    d = ""
    try:
        from flliper.srt.environ import envs

        d = envs.FLLIPER_FORMHP_GRAPH_LIB_DIR.get() or ""
    except Exception:  # noqa: BLE001
        d = ""
    d = d or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")
    os.makedirs(d, exist_ok=True)
    return d


def _tag(kind: str) -> str:
    h = hashlib.sha256()
    for n in KINDS[kind][2]:
        with open(os.path.join(CSRC_DIR, n), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _build_profile() -> Any:
    """The card profile of THIS process's card (formhp_card_profile: nvcc + gencode of the CUDA library) -- None on a box without a CUDA device (the
    Makefile defaults stand)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        from flliper.srt import formhp_card_profile as CP

        return CP.current()
    except Exception:  # noqa: BLE001 -- no profile: the Makefile's own arch list
        return None


def build_library(kind: str, force: bool = False, profile: Any = None) -> str:
    """Build the ``kind`` library through the Makefile into the cache dir, once per source hash (file lock); returns the path. The CUDA library is built
    for THIS card's profile (formhp_card_profile.CardProfile.make_args: nvcc + gencode; a profile with the Makefile's defaults adds nothing and keeps
    the file name)."""
    stem, var, _src = KINDS[kind]
    out_dir = _cache_dir()
    prof = (profile if profile is not None else _build_profile()) if kind.endswith("cuda") else None
    extra = list(prof.make_args()) if prof is not None else []
    suffix = prof.cache_suffix() if prof is not None else ""
    so = os.path.join(out_dir, f"{stem}_{_tag(kind)}{suffix}.so")
    if os.path.exists(so) and not force:
        return so
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        if shutil.which("make") is None:
            raise RuntimeError("make not found")
        args = ["make", "-C", CSRC_DIR]
        for mk in (n for n in _src if n.endswith(".mk")):
            args += ["-f", mk]
        if kind.endswith("cuda"):
            nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc")
                                              else shutil.which("nvcc"))
            if nvcc is None:
                raise RuntimeError("nvcc not found")
            args.append(f"NVCC={nvcc}")
        args += extra
        tmp = f"{so}.{os.getpid()}.tmp"
        args += [f"{var}={tmp}", tmp]
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"build failed ({' '.join(args)}): {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


class Loader:
    """A library beside libformhp_pf, by its stem in :data:`KINDS` ("collect" / "send"): ``make(kind, path)`` binds it. Loaded at once where it is built for these sources already; else built on a
    thread of its own (nvcc takes ten seconds), and until it is there -- or where it cannot be had, named once -- ``without`` is what runs."""

    def __init__(self, stem: str, make: Any, mark: str, without: str):
        self.stem, self.make, self.mark, self.without = stem, make, mark, without
        self.lock = threading.Lock()
        self.libs: Dict[str, Any] = {}
        self.failed: Dict[str, str] = {}
        self.building: Dict[str, threading.Thread] = {}

    def _load(self, kind: str) -> None:
        try:
            path = build_library(f"{self.stem}_{kind}")
            lb = self.make(kind, path)
            if kind == "cuda" and lb.warm(torch.cuda.current_device()) < 0:
                raise RuntimeError("a kernel of the library does not load onto this card")
            with self.lock:
                self.libs[kind] = lb
            logger.info("%s library loaded: build=%s %s", self.mark, kind, path)
        except Exception as exc:  # noqa: BLE001 -- named here, the way before runs
            with self.lock:
                self.failed[kind] = f"{type(exc).__name__}: {exc}"[:600]
            logger.warning("%s the %s library is unavailable (%s): %s", self.mark, kind, self.failed[kind], self.without)
        finally:
            with self.lock:
                self.building.pop(kind, None)

    def prepare(self, kinds: Any = ("cuda",), wait: bool = False) -> None:
        """``wait`` = until done (tests)."""
        for kind in kinds:
            if kind == "cuda" and not torch.cuda.is_available():
                continue
            with self.lock:
                if kind in self.libs or kind in self.failed:
                    continue
                th = self.building.get(kind)
            if th is None and _cached_path(f"{self.stem}_{kind}") is not None:
                self._load(kind)
                continue
            if th is None:
                dev = torch.cuda.current_device() if kind == "cuda" else None

                def run(kind: str = kind, dev: Optional[int] = dev) -> None:
                    if dev is not None:
                        torch.cuda.set_device(dev)
                    self._load(kind)

                th = threading.Thread(target=run, name=f"formhp-{self.stem}-build-{kind}", daemon=True)
                with self.lock:
                    self.building[kind] = th
                logger.info("%s building the %s library on a thread of its own", self.mark, kind)
                th.start()
            if wait:
                th.join()

    def lib(self, kind: str) -> Optional[Any]:
        got = self.libs.get(kind)
        if got is None and kind not in self.failed:
            self.prepare((kind,))
            got = self.libs.get(kind)
        return got


def _cached_path(kind: str) -> Optional[str]:
    try:
        prof = _build_profile() if kind.endswith("cuda") else None
        so = os.path.join(_cache_dir(), f"{KINDS[kind][0]}_{_tag(kind)}{prof.cache_suffix() if prof is not None else ''}.so")
    except Exception:  # noqa: BLE001
        return None
    return so if os.path.exists(so) else None


def _load(kind: str) -> None:
    """Build (if needed) + load + ABI check; the result lands in ``_LIBS`` or ``_FAILED`` (named)."""
    try:
        _load_inner(kind)
    finally:
        with _LOCK:
            _BUILDING.pop(kind, None)  # a finished build is no longer "in progress" (a later prepare may retry / reload)


def _load_inner(kind: str) -> None:
    try:
        path = build_library(kind)
        L = ctypes.CDLL(path)
        L.formhp_pf_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
        L.formhp_pf_abi.restype = ctypes.c_int
        buf = (ctypes.c_uint64 * 10)()
        n = L.formhp_pf_abi(buf, 10)
        want = (ABI_VERSION, ctypes.sizeof(PfClassifyC), PfClassifyC.n.offset, PfClassifyC.flags.offset,
                ctypes.sizeof(PfWaitC), ctypes.sizeof(PfWaitOutC), ctypes.sizeof(PfReadC), 1 if kind == "cuda" else 0,
                ctypes.sizeof(PfPutC), ctypes.sizeof(PfFlagC))
        if n != 10 or tuple(buf) != want:
            raise RuntimeError(f"ABI drift: library {tuple(buf)} python {want}")
        L.formhp_pf_classify.argtypes = [ctypes.POINTER(PfClassifyC), vp]
        L.formhp_pf_classify.restype = ctypes.c_int
        L.formhp_pf_wait_u32.argtypes = [ctypes.POINTER(PfWaitC), ctypes.POINTER(PfWaitOutC)]
        L.formhp_pf_wait_u32.restype = ctypes.c_int
        L.formhp_pf_read.argtypes = [ctypes.POINTER(PfReadC)]
        L.formhp_pf_read.restype = ctypes.c_int
        L.formhp_pf_read_try.argtypes = [ctypes.POINTER(PfReadC), ctypes.c_int64]
        L.formhp_pf_read_try.restype = ctypes.c_int
        L.formhp_pf_put.argtypes = [ctypes.POINTER(PfPutC)]
        L.formhp_pf_put.restype = ctypes.c_int
        L.formhp_pf_stream_flag.argtypes = [ctypes.POINTER(PfFlagC)]
        L.formhp_pf_stream_flag.restype = ctypes.c_int
        L.formhp_pf_warm.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
        L.formhp_pf_warm.restype = ctypes.c_int
        if hasattr(L, "formhp_pf_wait_any_u32"):  # formhp-pfcollect-1107: optional symbol (an older cached library has none: the Python scan runs)
            L.formhp_pf_wait_any_u32.argtypes = [ctypes.POINTER(PfWaitAnyC), ctypes.POINTER(PfWaitAnyOutC)]
            L.formhp_pf_wait_any_u32.restype = ctypes.c_int
        _bind_se5(L, kind)
    except Exception as exc:  # noqa: BLE001 -- named, the Python path runs
        with _LOCK:
            _FAILED[kind] = f"{type(exc).__name__}: {exc}"[:600]
        fallback(f"the {kind} library is unavailable ({_FAILED[kind]})")
        return
    # formhp-pfwarm-1030: a CUDA library is published only WARM (every kernel loaded + launched once) and only while no armed spin
    # can exist yet -- see warm_gate. _WARM_LOCK orders this against the gate: a load that finishes after serving began is refused
    # (named; the next boot loads the cached library at construction), a warm in progress holds the gate until it is done.
    with _WARM_LOCK:
        if kind == "cuda":
            if _GATE["closed"] and warm_enabled():
                late = (f"the cuda library finished loading after serving began ({_GATE['who']}): not loaded in this process -- its "
                        "first kernel launch would be a lazy module load behind an armed spin (formhp-pfwarm-1030); the next boot "
                        "loads the cached library at construction")
                with _LOCK:
                    _FAILED[kind] = late
                fallback(late)
                return
            if not _warm(L, _DEVICE.get(kind, -1), where="load"):
                return
            why = _tested_on_card(L, _DEVICE.get(kind, -1))
            if why:
                with _LOCK:
                    _FAILED[kind] = why
                fallback(f"the cuda library is unavailable ({why})")
                return
        with _LOCK:
            _LIBS[kind] = L
    logger.info("%s on: build=%s lib=%s abi=%d (prefill window: classify in one call per layer, flag spin + header read off the "
                "compute stream; FLLIPER_FORMHP_PF_CPP=0 = the Python path)", MARK, kind, path, ABI_VERSION)


_BUILDING: Dict[str, threading.Thread] = {}

# ---------------------------------------------------------------------------------------------------------------------------
# formhp-pfwarm-1030: warm before any armed spin
# ---------------------------------------------------------------------------------------------------------------------------
WARM_MARK = "FORMHP-PF-WARM"
WARM_WORDS = 6  # formhp_pf_common.h FORMHP_PF_WARM_WORDS
_WARM_LOCK = threading.Lock()
#: the device (CUDA index) a kind is warmed on: the caller's current device at the first prepare (the rank's card)
_DEVICE: Dict[str, int] = {}
#: CUDA device index -> the warm result of the cuda library on it
_WARMED: Dict[int, Dict[str, Any]] = {}
#: closed by warm_gate: serving began -- from here on no CUDA library is loaded into this process
_GATE: Dict[str, Any] = {"closed": False, "who": ""}


def warm_enabled() -> bool:
    """``FLLIPER_FORMHP_PF_WARM`` (environ.py, default on): the Notaus of the warm-up (0 = load without it, the old lazy first launch)."""
    raw = os.environ.get("FLLIPER_FORMHP_PF_WARM")
    if raw is not None and str(raw).strip().lower() in ("0", "off", "no", "false"):
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_WARM.get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): on
        return True


def warm_wait_s() -> float:
    """``FLLIPER_FORMHP_PF_WARM_WAIT_S`` (default 60 s): how long warm_gate waits for a cuda library still building in the background."""
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_PF_WARM_WAIT_S.get()))
    except Exception:  # noqa: BLE001
        return 60.0


def _warm(L: Any, device: int, *, where: str) -> bool:
    """``formhp_pf_warm`` of library ``L`` on CUDA ``device``; one FORMHP-PF-WARM line per (device, rank). False = not usable (named,
    the library is not published: a library whose kernels cannot be loaded at boot would fail -- or hang -- inside a window)."""
    if not warm_enabled():
        if device not in _WARMED:
            _WARMED[device] = {"kernels": 0, "loaded": 0, "launched": 0, "ring": 0, "ms": 0.0, "off": True}
            logger.warning("%s off (FLLIPER_FORMHP_PF_WARM=0): the kernels of libformhp_pf load lazily at their first launch inside "
                           "a window -- behind an idle armed spin a deadlock (formb211 1030_225003)", WARM_MARK)
        return True
    if device in _WARMED and not _WARMED[device].get("off"):
        return True
    out = (ctypes.c_int64 * WARM_WORDS)()
    rc = L.formhp_pf_warm(int(device), out, WARM_WORDS)
    got = {"kernels": int(out[0]), "loaded": int(out[1]), "launched": int(out[2]), "ring": int(out[3]), "cuda_error": int(out[4]),
           "ms": int(out[5]) / 1e6, "where": where}
    if rc != 0 or got["loaded"] != got["kernels"] or got["launched"] != got["kernels"]:
        why = (f"warm-up refused on cuda:{device}: code {rc & 0xFFFF} cuda error {got['cuda_error']} (kernels {got['loaded']}/"
               f"{got['kernels']} loaded, {got['launched']} launched)")
        with _LOCK:
            _FAILED["cuda"] = why
        fallback(f"the cuda library is unavailable ({why})")
        return False
    _WARMED[device] = got
    logger.info("%s device=cuda:%d kernels=%d/%d launched=%d ring=%d ms=%.1f at=%s module_loading=%s (every kernel of libformhp_pf "
                "loaded + launched once, synchronized, before any armed spin: a first launch inside a window is a lazy module load "
                "that may wait for the context to drain -- behind a peer's idle armed spin a deadlock, formb211 1030_225003; "
                "FLLIPER_FORMHP_PF_WARM=0 = off)", WARM_MARK, device, got["loaded"], got["kernels"], got["launched"], got["ring"],
                got["ms"], where, os.environ.get("CUDA_MODULE_LOADING", "-"))
    return True


def warm_gate(device: Any = None, *, who: str = "") -> Dict[str, Any]:
    """formhp-pfwarm-1030: call ONCE before a rank starts serving (before its first armed spin: the peer's ``serve_forever`` before
    lane P starts). Waits (bounded, ``FLLIPER_FORMHP_PF_WARM_WAIT_S``) for a cuda library still building, makes sure it is warm on
    ``device``, then closes the gate: a cuda library that finishes loading later is refused (named) instead of being warmed -- or
    first launched -- next to an armed spin. Returns the state for the caller's line / tests."""
    st: Dict[str, Any] = {"state": "off", "device": None, "warm": None}
    if not enabled():
        _GATE["closed"], _GATE["who"] = True, who
        return st
    dev = _device_index(device)
    st["device"] = dev
    if dev is not None:
        _DEVICE.setdefault("cuda", dev)
    th = _BUILDING.get("cuda")
    if th is not None and th.is_alive():
        th.join(warm_wait_s())
    with _WARM_LOCK:
        L = _LIBS.get("cuda")
        if L is not None and dev is not None and not _warm(L, dev, where="gate"):
            with _LOCK:
                _LIBS.pop("cuda", None)
            L = None
        _GATE["closed"], _GATE["who"] = True, who
        st["warm"] = _WARMED.get(dev) if dev is not None else None
        if L is not None:
            st["state"] = "warm"
        elif "cuda" in _FAILED:
            st["state"] = "failed"
        else:
            st["state"] = "late" if (th is not None and th.is_alive()) else "absent"
    if st["state"] == "late":
        logger.warning("%s gate (%s): the cuda library is still building after %.0f s -- this process serves its prefill windows on "
                       "the Python path (a library loaded now could only be warmed next to an armed spin)", WARM_MARK, who,
                       warm_wait_s())
    return st


def _device_index(device: Any) -> Optional[int]:
    if device is None:
        try:
            return int(torch.cuda.current_device()) if torch.cuda.is_available() else None
        except Exception:  # noqa: BLE001
            return None
    try:
        d = torch.device(device)
    except Exception:  # noqa: BLE001
        return None
    if d.type != "cuda":
        return None
    if d.index is not None:
        return int(d.index)
    try:
        return int(torch.cuda.current_device())
    except Exception:  # noqa: BLE001
        return None


def prepare(kinds: Tuple[str, ...] = ("cpu", "cuda"), wait: bool = False) -> None:
    """Make the libraries ready WITHOUT stalling a window: a library already built for these sources (the cache, keyed by their
    hash) loads at once; a missing one builds on a background thread (nvcc takes seconds -- inside a prefill window that would
    run into the peers' 10 s deadline) and the Python path runs until it is loaded. ``wait`` = block until done (tests, tools).
    The runtimes call this at construction."""
    if not enabled():
        return
    for kind in kinds:
        if kind == "cuda" and not torch.cuda.is_available():
            continue
        if kind == "cuda" and "cuda" not in _DEVICE:
            dev = _device_index(None)  # formhp-pfwarm-1030: the constructing thread's device = the rank's card (warmed at load)
            if dev is not None:
                _DEVICE["cuda"] = dev
        th = None
        with _LOCK:
            if kind in _LIBS or kind in _FAILED:
                continue
            th = _BUILDING.get(kind)
        if th is None:
            if _cached_path(kind) is not None:
                _load(kind)
                continue
            th = threading.Thread(target=_load, args=(kind,), name=f"formhp-pfcpp-build-{kind}", daemon=True)
            with _LOCK:
                if kind in _BUILDING or kind in _LIBS or kind in _FAILED:
                    th = _BUILDING.get(kind)
                else:
                    _BUILDING[kind] = th
                    logger.info("%s building the %s library in the background (the Python path runs until it is loaded)", MARK,
                                kind)
                    th.start()
        if wait and th is not None:
            th.join()


def lib(kind: str) -> Optional[Any]:
    """The loaded library of ``kind`` ("cuda" / "cpu"), or None: switched off, failed (named once), or still building in the
    background (the caller runs the Python path meanwhile)."""
    if not enabled():
        return None
    got = _LIBS.get(kind)
    if got is not None or kind in _FAILED:
        return got
    prepare((kind,), wait=False)
    return _LIBS.get(kind)


def describe() -> str:
    on = ",".join(sorted(_LIBS)) or "-"
    failed = ";".join(f"{k}:{v[:120]}" for k, v in sorted(_FAILED.items())) or "-"
    return f"pfcpp={'on' if enabled() else 'off'} libs={on} failed={failed} fallbacks={stats['fallbacks']}"


# ---------------------------------------------------------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------------------------------------------------------
def _tables_ok(tmap: Any) -> Optional[str]:
    ok = getattr(tmap, "_pf_tables_ok", None)
    if ok is None:
        t, s, r = tmap.tier_of, tmap.slot_of, tmap.cpu_row
        if not (t.dtype == torch.uint8 and s.dtype == torch.int16 and r.dtype == torch.int32):
            ok = f"tier map dtypes {t.dtype}/{s.dtype}/{r.dtype}"
        elif not (t.is_contiguous() and s.is_contiguous() and r.is_contiguous()) or t.dim() != 2:
            ok = "tier map tables not contiguous [L, E]"
        else:
            ok = ""
        try:
            tmap._pf_tables_ok = ok
        except Exception:  # noqa: BLE001
            pass
    return ok or None


def _kinds(ids: torch.Tensor, w: torch.Tensor) -> Optional[Tuple[int, int]]:
    if ids.dtype == torch.int32:
        ik = IDS_I32
    elif ids.dtype == torch.int64:
        ik = IDS_I64
    else:
        return None
    if w.dtype == torch.float32:
        wk = W_F32
    elif w.dtype == torch.bfloat16:
        wk = W_BF16
    else:
        return None
    return ik, wk


def _call_classify(tmap: Any, layer: int, ids: torch.Tensor, w: torch.Tensor, *, tier_a: int, tier_b: int, wire: bool,
                   stats_row: Optional[torch.Tensor], flags: int, who: str, guard: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, library: Any = None):
    dev = ids.device
    L = library if library is not None else lib("cuda" if dev.type == "cuda" else "cpu")
    if L is None:
        return None
    bad = _tables_ok(tmap)
    if bad is not None:
        fallback(f"classify: {bad}")
        return None
    kinds = _kinds(ids, w)
    if kinds is None or w.device != dev or tmap.tier_of.device != dev or ids.shape != w.shape:
        fallback(f"classify ({who}): inputs ids {ids.dtype}@{ids.device} w {w.dtype}@{w.device} tables@{tmap.tier_of.device}")
        return None
    if stats_row is not None and (stats_row.device != dev or stats_row.dtype != torch.int64 or not stats_row.is_contiguous()):
        fallback(f"classify ({who}): stats block {stats_row.dtype}@{stats_row.device}")
        return None
    if guard is not None and (guard[0].dtype != torch.int32 or guard[1].dtype != torch.int64 or guard[0].device != dev or guard[1].device != dev):
        fallback(f"classify ({who}): read guard {guard[0].dtype}@{guard[0].device} {guard[1].dtype}@{guard[1].device}")
        return None
    shape = tuple(ids.shape)
    ids_c = ids.contiguous()
    w_c = w.contiguous()
    n = ids_c.numel()
    E = int(tmap.tier_of.shape[1])
    i32o = torch.empty((3 if wire else 2, n), dtype=torch.int32, device=dev)
    f32o = torch.empty((3 if wire else 2, n), dtype=torch.float32, device=dev)
    a = PfClassifyC()
    a.ids, a.w = ids_c.data_ptr(), w_c.data_ptr()
    a.tier_of = tmap.tier_of.data_ptr() + layer * E
    a.slot_of = tmap.slot_of.data_ptr() + layer * E * 2
    a.cpu_row = tmap.cpu_row.data_ptr() + layer * E * 4
    j = 0
    if wire:
        a.ids32, a.w32 = i32o[0].data_ptr(), f32o[0].data_ptr()
        j = 1
    a.slots_a, a.w_a = i32o[j].data_ptr(), f32o[j].data_ptr()
    a.slots_b, a.w_b = i32o[j + 1].data_ptr(), f32o[j + 1].data_ptr()
    a.stats = stats_row.data_ptr() if stats_row is not None else None
    a.n, a.E = n, E
    a.ids_kind, a.w_kind = kinds
    a.tier_a, a.tier_b, a.flags = int(tier_a), int(tier_b), int(flags)
    if guard is not None:
        a.bound, a.over = guard[0].data_ptr() + layer * 4, guard[1].data_ptr() + layer * 8
    stream = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else None
    rc = L.formhp_pf_classify(ctypes.byref(a), stream)
    if rc != 0:
        fallback(f"classify ({who}) refused: code {rc & 0xFFFF} cuda {rc >> 16}")
        return None
    outs = [t.view(shape) for t in (*i32o, *f32o)]
    if wire:
        ids32, sa, sb, w32, wa, wb = outs
        return ids32, w32, sa, wa, sb, wb
    sa, sb, wa, wb = outs
    return sa, wa, sb, wb


def classify_differs(L: Any, device: Any) -> str:
    """nemochonk-1225: two small windows through ``L``'s classification on ``device`` against its rule written out in Python (ids outside the table, the read guard, the counts). '' = the same,
    else what differs. Asked before the library is published: this kernel runs in every window of a prompt pass, and no pass looks again at what it gave back."""
    n, E, rnd = 96, 24, random.Random(1225)
    tier = [rnd.choice((TIER_CPU, 0, 0, 1, 2)) for _ in range(2 * E)]
    slot = [-1 if t == TIER_CPU else rnd.randrange(12) for t in tier]
    row = [rnd.randrange(1000) if t == TIER_CPU else -1 for t in tier]
    ids, w, bound, layer = [rnd.randrange(-2, E + 2) for _ in range(n)], [rnd.randrange(1, 64) / 64.0 for _ in range(n)], 7, 1
    dev = torch.device(device)
    tab = lambda v, dt: torch.tensor(v, dtype=dt).view(2, E).to(dev)  # noqa: E731
    want = {k: [] for k in ("ids", "w", "host", "host_w", "cpu", "cpu_w")}
    over, bad, cold, counts = 0, 0, set(), [0] * E
    for i, x in zip(ids, w):
        e = min(max(i, 0), E - 1)
        t, s, r = tier[layer * E + e], slot[layer * E + e], row[layer * E + e]
        host, cpu = t == 0 and s < bound, t == TIER_CPU
        over, bad = over + int(t == 0 and s >= bound), bad + int(i != e)
        counts[e] += 1
        cold |= {e} if cpu else set()
        for k, v in zip(want, (i, x, s if host else -1, x if host else 0.0, r if cpu else -1, x if cpu else 0.0)):
            want[k].append(v)
    for ids_dt, w_dt in ((torch.int64, torch.bfloat16), (torch.int32, torch.float32)):
        tmap = types.SimpleNamespace(tier_of=tab(tier, torch.uint8), slot_of=tab(slot, torch.int16), cpu_row=tab(row, torch.int32))
        guard = (torch.tensor([0, bound], dtype=torch.int32).to(dev), torch.tensor([0, 5], dtype=torch.int64).to(dev))
        stats_row = torch.full((stats_words(tmap),), 9, dtype=torch.int64).to(dev)
        got = _call_classify(tmap, layer, torch.tensor(ids, dtype=ids_dt).to(dev), torch.tensor(w, dtype=w_dt).to(dev), tier_a=0, tier_b=TIER_CPU, wire=True, stats_row=stats_row,
                             flags=FLAG_ZERO | FLAG_COLD_UNIQUE | FLAG_COUNTS, who="self-test", guard=guard, library=L)
        if got is None:
            return "the classification refused its self-test"
        st = stats_row.tolist()
        seen = dict(zip(want, (t.tolist() for t in got)))
        wrong = [k for k in want if seen[k] != want[k]] + [k for k, a, b in (("ids outside", st[0], bad), ("cold", st[1], len(cold)), ("counts", st[2:2 + E], counts),
                                                                              ("turned away", guard[1].tolist(), [0, 5 + over])) if a != b]
        if wrong:
            return f"the classification's self-test on {dev} ({ids_dt}, {w_dt}) differs in: {', '.join(wrong)}"
    return ""


def _tested_on_card(L: Any, device: int) -> str:
    """:func:`classify_differs` on the rank's card, on the thread that loads the library. Never raises."""
    if not torch.cuda.is_available():
        return ""
    try:
        index = int(device) if int(device) >= 0 else int(torch.cuda.current_device())
        with torch.cuda.device(index):       # (a launch goes to the calling thread's device, and this may be the thread that built the library)
            return classify_differs(L, torch.device("cuda", index))
    except Exception as exc:  # noqa: BLE001 -- a card that cannot run the test does not run the kernel either
        return f"the classification's self-test failed ({type(exc).__name__}: {exc})"[:600]


def stats_words(tmap: Any) -> int:
    return 2 + 2 * int(tmap.tier_of.shape[1])


def host_classify(tmap: Any, layer: int, ids: torch.Tensor, weights: torch.Tensor, stats_row: torch.Tensor, *, counts: bool):
    """The host's prefill window: ``(ids32, w32, host_slots, host_w, cpu_slots, cpu_w)`` (all ``ids``-shaped) and, written into
    ``stats_row`` (int64 [2 + 2E], zeroed here): [0] out-of-range ids, [1] unique cold experts, [2 .. 2+E) the routed counts of the
    clamped ids (with ``counts``). None = run the Python path.

    nemochonk-1225: FORMHP-MAP-READGUARD is part of the same kernel -- the host slots come back with it, ``readguard_slots`` has nothing left to do. It was nine launches of its own behind
    this one, 0.1 ms of the thread in each window (the Qwen, 48 layers: 5.1 ms of every pass, ``tiers_ms`` of FORMHP-PFPY)."""
    from flliper.srt.layers.moe.formhp_tier_map import TIER_HOST
    from flliper.srt.layers.moe.formhp_window_prep import readguard_tables

    got = _call_classify(tmap, layer, ids, weights, tier_a=TIER_HOST, tier_b=TIER_CPU, wire=True, stats_row=stats_row,
                         flags=FLAG_ZERO | FLAG_COLD_UNIQUE | (FLAG_COUNTS if counts else 0), who="host", guard=readguard_tables(tmap))
    if got is not None:
        stats["classify_host"] += 1
    return got


def peer_classify(tmap: Any, layer: int, ids: torch.Tensor, weights: torch.Tensor, my_tier: int, bad: torch.Tensor):
    """A peer's request chunk: ``(my_slots, my_w, cpu_slots, cpu_w)``; out-of-range ids are ADDED to ``bad[0]`` (int64, the caller
    zeroes it per round and checks it at the round end). None = run the Python path."""
    got = _call_classify(tmap, layer, ids, weights, tier_a=my_tier, tier_b=TIER_CPU, wire=False, stats_row=bad, flags=0,
                         who="peer")
    if got is not None:
        stats["classify_peer"] += 1
    return got


# ---------------------------------------------------------------------------------------------------------------------------
# flag spin / small reads of a landing window
# ---------------------------------------------------------------------------------------------------------------------------
def _lib_for_window(window: torch.Tensor) -> Optional[Any]:
    return lib("cuda" if window.is_cuda else "cpu")


def wait_u32(window: torch.Tensor, offset: int, want: int, budget_s: float) -> Optional[Tuple[bool, int, int, int]]:
    """Spin on the u32 at ``window[offset]`` until it is not older than ``want`` (``seq_not_older``) or ``budget_s`` passed:
    ``(ready, value, polls, stale_polls)``; None = run the Python spin."""
    got = _wait(window, offset, want, budget_s, None)
    return None if got is None else got[:4]


def wait_u32_hdr(window: torch.Tensor, offset: int, want: int, budget_s: float,
                 hdr_offset: int) -> Optional[Tuple[bool, int, int, int, Optional[Tuple[int, int, int, int]]]]:
    """formhp-pfglue-1028: :func:`wait_u32` that, once the flag is in, also reads the 4 header words at ``window[hdr_offset]``
    in the same call (the writer issued payload -> fence -> flag, so the header read after the flag sees the payload's):
    ``(ready, value, polls, stale, header or None)``; None = run the Python spin (and read the header there)."""
    return _wait(window, offset, want, budget_s, hdr_offset)


def _wait(window, offset, want, budget_s, hdr_offset):
    L = _lib_for_window(window)
    if L is None:
        return None
    w = PfWaitC()
    w.addr = window.data_ptr() + int(offset)
    w.want = int(want)
    w.budget_ns = max(0, int(budget_s * 1e9))
    w.device = 1 if window.is_cuda else 0
    w.cuda_device = int(window.device.index) if (window.is_cuda and window.device.index is not None) else -1
    if hdr_offset is not None:
        w.hdr_addr = window.data_ptr() + int(hdr_offset)
        w.hdr_words = 4
    o = PfWaitOutC()
    rc = L.formhp_pf_wait_u32(ctypes.byref(w), ctypes.byref(o))
    if rc != 0:
        fallback(f"flag spin refused: code {rc} cuda {int(o.cuda_error)}")
        return None
    if o.end_ns:  # formhp-pfgil-1028: the GIL re-entry after the GIL-free spin (FORMHP-PFPY gil_ms)
        formhp_gilclock.native_wait(int(o.end_ns))
    stats["waits"] += 1
    hdr = tuple(int(v) for v in o.hdr) if (hdr_offset is not None and o.ready) else None
    return bool(o.ready), int(o.value), int(o.polls), int(o.stale), hdr


def wait_any_u32(window: torch.Tensor, items, budget_s: float, hdr_words: int = 0):
    """formhp-pfcollect-1107: wait for the FIRST of several flag words of a landing window (the prefill collect in ready order).

    ``items`` = ``[(flag_offset, want, hdr_offset or None), ...]`` (1..8, the open ones). Returns ``(ready, polls, stale)`` with ``ready`` =
    ``[(index into items, header words or None), ...]`` of EVERY word not older than its want at the last scan (empty = the budget ended, or a
    header copy that did not land yet: call again), or None = run the Python scan (switched off / no library / a library without the symbol /
    more than 8 words / a flag block longer than ``ANY_BLOCK_WORDS``); the reason is in :data:`LAST_WHY`.
    A HOST window: acquire loads of the words. A DEVICE window (the live host window is a CUDA uint8 tensor that the peers write into): ONE
    device->host copy of the contiguous block [lowest flag, highest flag] per scan on this thread's private read stream (never the compute
    stream), then one small copy per ready seat for its header. The GIL is released for the call (ctypes); the wait ends at the first ready
    word, never later than ``budget_s``."""
    global LAST_WHY
    LAST_WHY = ""
    n = len(items)
    if n < 1 or n > MAX_ANY:
        LAST_WHY = f"{n} flag words (1..{MAX_ANY} supported)"
        return None
    dev = bool(window.is_cuda)
    L = _lib_for_window(window)
    if L is None:
        LAST_WHY = f"no {'cuda' if dev else 'cpu'} library loaded (switched off, failed, or still building)"
        return None
    if not hasattr(L, "formhp_pf_wait_any_u32"):
        LAST_WHY = f"the {'cuda' if dev else 'cpu'} library has no formhp_pf_wait_any_u32 (an older cached build)"
        return None
    w = PfWaitAnyC()
    base = window.data_ptr()
    if dev:
        offs = [int(off) for off, _want, _h in items]
        lo, hi = min(offs), max(offs)
        if any(o % 4 for o in offs) or (hi - lo) // 4 + 1 > ANY_BLOCK_WORDS:
            LAST_WHY = f"flag block of {(hi - lo) // 4 + 1} words (max {ANY_BLOCK_WORDS}) or an unaligned flag"
            return None
        w.block_addr = base + lo
        w.block_words = (hi - lo) // 4 + 1
        w.cuda_device = int(window.device.index) if window.device.index is not None else -1
        for i, off in enumerate(offs):
            w.word_idx[i] = (off - lo) // 4
    for i, (off, want, hdr_off) in enumerate(items):
        if not dev:
            w.addr[i] = base + int(off)
        w.want[i] = int(want)
        if hdr_off is not None and hdr_words > 0:
            w.hdr_addr[i] = base + int(hdr_off)
    w.budget_ns = max(0, int(budget_s * 1e9))
    w.n = n
    w.open_mask = (1 << n) - 1
    w.hdr_words = int(hdr_words) if hdr_words > 0 else 0
    o = PfWaitAnyOutC()
    rc = L.formhp_pf_wait_any_u32(ctypes.byref(w), ctypes.byref(o))
    if rc != 0:
        LAST_WHY = f"multi-flag spin refused: code {rc & 0xFFFF} cuda {int(o.cuda_error)}"
        fallback(LAST_WHY)
        return None
    if o.end_ns:
        formhp_gilclock.native_wait(int(o.end_ns))
    stats["waits"] += 1
    ready = []
    for i in range(n):
        if (o.ready_mask >> i) & 1:
            hdr = tuple(int(v) for v in o.hdr[i][:w.hdr_words]) if (w.hdr_addr[i] and w.hdr_words == 4) else None
            ready.append((i, hdr))
    return ready, int(o.polls), int(o.stale)


def read_words(window: torch.Tensor, offset: int, n_words: int) -> Optional[Tuple[int, ...]]:
    """``n_words`` u32 of ``window`` from ``offset`` (a device window: off the compute stream); None = run the Python read."""
    L = _lib_for_window(window)
    if L is None:
        return None
    buf = (ctypes.c_uint32 * int(n_words))()
    r = PfReadC()
    r.src = window.data_ptr() + int(offset)
    r.dst = ctypes.addressof(buf)
    r.nbytes = 4 * int(n_words)
    r.device = 1 if window.is_cuda else 0
    r.cuda_device = int(window.device.index) if (window.is_cuda and window.device.index is not None) else -1
    rc = L.formhp_pf_read(ctypes.byref(r))
    if rc != 0:
        fallback(f"window read refused: code {rc & 0xFFFF} cuda {rc >> 16}")
        return None
    stats["reads"] += 1
    return tuple(int(v) for v in buf)


#: :func:`read_words_try`: the device copy did not land within its budget (no failure; the caller decides without the words)
BUSY = "busy"
EBUSY = 1004  # formhp_pf_common.h FORMHP_PF_EBUSY


def read_words_try(window: torch.Tensor, offset: int, n_words: int, budget_s: float):
    """formhp-pdconcfix-1030: :func:`read_words` that waits at most ``budget_s`` for a device copy -- the words, :data:`BUSY` (the
    copy did not land; it stays in flight on this thread's read stream and the thread's next read lands it first), or None (no
    library: the caller has no non-blocking read and must not fall back to a blocking one). For a caller that must stay responsive
    (lane D's ack-release poll inside the armed round, formhp_control.PeerControl.ack_due_nowait)."""
    L = _lib_for_window(window)
    if L is None or not hasattr(L, "formhp_pf_read_try"):
        return None
    buf = (ctypes.c_uint32 * int(n_words))()
    r = PfReadC()
    r.src = window.data_ptr() + int(offset)
    r.dst = ctypes.addressof(buf)
    r.nbytes = 4 * int(n_words)
    r.device = 1 if window.is_cuda else 0
    r.cuda_device = int(window.device.index) if (window.is_cuda and window.device.index is not None) else -1
    rc = L.formhp_pf_read_try(ctypes.byref(r), max(0, int(budget_s * 1e9)))
    if rc == EBUSY:
        stats["reads_busy"] += 1
        return BUSY
    if rc != 0:
        fallback(f"window read refused: code {rc & 0xFFFF} cuda {rc >> 16}")
        return None
    stats["reads"] += 1
    return tuple(int(v) for v in buf)


# ---------------------------------------------------------------------------------------------------------------------------
# etappe 4: the exchange's put / flag sequences
# ---------------------------------------------------------------------------------------------------------------------------
def put(kind: str, *, dst: int, parts=(), header=None, fence_src: int = 0, fence_dst: int = 0, flag_dst: int = 0,
        flag_value: int = 0, stream: Optional[int] = None, cuda_device: int = -1) -> bool:
    """One ``formhp_pf_put``: [header] + parts (``(ptr, nbytes)``, back to back after the 16-byte header) into ``dst``, then the
    read-back fence (when ``fence_src``), then the flag (when ``flag_dst``), all on ``stream`` in this order. False = run Python."""
    L = lib(kind)
    if L is None:
        return False
    if len(parts) > MAX_PARTS:
        fallback(f"put: {len(parts)} parts > {MAX_PARTS}")
        return False
    p = PfPutC()
    p.stream = stream
    p.dst = dst or None
    for i, (ptr, nb) in enumerate(parts):
        p.src[i] = ptr
        p.nbytes[i] = int(nb)
    p.n_parts = len(parts)
    if header is not None:
        p.has_header = 1
        for i, v in enumerate(header):
            p.header[i] = int(v) % (1 << 32)
    p.fence_src = fence_src or None
    p.fence_dst = fence_dst or None
    p.flag_dst = flag_dst or None
    p.flag_value = int(flag_value) % (1 << 32)
    p.cuda_device = int(cuda_device)
    rc = L.formhp_pf_put(ctypes.byref(p))
    if rc != 0:
        fallback(f"put refused: code {rc & 0xFFFF} cuda {rc >> 16}")
        return False
    stats["puts" if (parts or header is not None) else "flags"] += 1
    return True


_FLAG_MODE_LOGGED: set = set()


def flag_mode() -> int:
    try:
        from flliper.srt.environ import envs

        return FLAG_MODES.get(str(envs.FLLIPER_FORMHP_PF_STREAM_FLAG.get()).strip().lower(), -1)
    except Exception:  # noqa: BLE001
        return 0


def stream_flag(host_ptr: int, value: int, stream: int, cuda_device: int = -1, how: Optional[str] = None) -> Optional[str]:
    """A flag word in registered host memory written in stream order WITHOUT blocking this thread (the driver's stream write, else a
    host function on the stream). Returns the mode that ran ("memop" / "hostfunc"), None = run the Python path. ``how`` (ds41-1227) = the one way
    the caller can take, whatever the switch names (the switch's "off" stays off)."""
    mode = flag_mode()
    if mode < 0:
        return None  # FLLIPER_FORMHP_PF_STREAM_FLAG=off
    mode = mode if how is None else FLAG_MODES[how]
    L = lib("cuda")
    if L is None:
        return None
    f = PfFlagC()
    f.stream = stream
    f.host_ptr = host_ptr
    f.value = int(value) % (1 << 32)
    f.mode = mode
    f.cuda_device = int(cuda_device)
    rc = L.formhp_pf_stream_flag(ctypes.byref(f))
    if rc != 0:
        fallback(f"stream flag refused: code {rc & 0xFFFF} cuda error {int(f.cuda_error)}")
        return None
    name = FLAG_MODE_NAMES.get(int(f.used), "?")
    if name not in _FLAG_MODE_LOGGED:
        _FLAG_MODE_LOGGED.add(name)
        logger.info("%s stream flag: %s (a host-window flag written in stream order without blocking the issuing thread%s)", MARK,
                    name, "" if name == "memop" else f"; the driver's stream write was not usable, cuda error {int(f.cuda_error)}")
    stats["stream_flags"] += 1
    return name


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-se5-1108 (S-E5 stage 2): the STREAM waits / writes a flag word -- the shared device-ordered hand-over (collect of today's
# window, PF2b's stage hand-overs). One implementation, used by both: formhp_csrc/formhp_pf.cu formhp_pf_stream_wait_u32 /
# formhp_pf_stream_write_u32 (contract FormhpPfStreamOp in formhp_pf_common.h).
# ---------------------------------------------------------------------------------------------------------------------------
_SE5: Dict[str, bool] = {}
_SE5_LOGGED: set = set()


def _bind_se5(L: Any, kind: str) -> None:
    """Bind the optional stream-op symbols after their own ABI check (an older cached library has none: :func:`se5_available` is False
    and every caller keeps its host path). Called by the loader; a drift is named once and leaves the rest of the library usable."""
    ok = False
    try:
        if hasattr(L, "formhp_pf_se5_abi") and hasattr(L, "formhp_pf_stream_wait_u32") and hasattr(L, "formhp_pf_stream_write_u32"):
            L.formhp_pf_se5_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
            L.formhp_pf_se5_abi.restype = ctypes.c_int
            buf = (ctypes.c_uint64 * 5)()
            n = L.formhp_pf_se5_abi(buf, 5)
            want = (SE5_ABI_VERSION, ctypes.sizeof(PfStreamOpC), PfStreamOpC.timeout_ns.offset, PfStreamOpC.status.offset,
                    1 if kind == "cuda" else 0)
            if n == 5 and tuple(buf) == want:
                for nm in ("formhp_pf_stream_wait_u32", "formhp_pf_stream_write_u32"):
                    fn = getattr(L, nm)
                    fn.argtypes = [ctypes.POINTER(PfStreamOpC)]
                    fn.restype = ctypes.c_int
                ok = True
            else:
                fallback(f"stream ops ABI drift ({kind}): library {tuple(buf)} python {want}")
    except Exception as exc:  # noqa: BLE001 -- named, the host path runs
        fallback(f"stream ops unavailable ({kind}): {type(exc).__name__}: {exc}"[:300])
    _SE5[kind] = ok
    if ok:
        logger.info("FORMHP-SE5 ON stream ops (%s build): formhp_pf_stream_wait_u32 (the STREAM waits for a flag word: cuStreamWaitValue32 GEQ "
                    "+ flush, else a spin kernel with a budget) + formhp_pf_stream_write_u32 (credit / flag on the stream), shared by the "
                    "collect and PF2b's stage hand-overs (formhp_devorder.DevOrderChain); FLLIPER_FORMHP_SE5_STREAM_OPS=0 = the host paths", kind)


def _se5_switch() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SE5_STREAM_OPS.get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): on
        return True


def se5_available(kind: str = "cuda") -> bool:
    """True when the switch is on and the loaded ``kind`` library carries the stream ops (``formhp_pf_stream_wait_u32`` /
    ``formhp_pf_stream_write_u32``)."""
    return _se5_switch() and lib(kind) is not None and bool(_SE5.get(kind))


def _stream_op(fn_name: str, kind: str, addr: int, value: int, stream: Optional[int], *, device: bool, mode: str, flush: bool,
               cuda_device: int, timeout_s: Optional[float], status_addr: int) -> Optional[Tuple[str, bool]]:
    if not se5_available(kind):
        return None
    m = SWAIT_MODES.get(str(mode).strip().lower())
    if m is None:
        raise ValueError(f"stream op mode {mode!r} (auto / memop / kernel)")
    op = PfStreamOpC()
    op.stream = stream
    op.addr = int(addr)
    op.value = int(value) % (1 << 32)  # Python's unreduced want (e.g. -1 = use - 1 of use 0) is the same word mod 2^32
    op.device = 1 if device else 0
    op.mode = m
    op.flush = 1 if flush else 0
    op.cuda_device = int(cuda_device)
    op.timeout_ns = int((SWAIT_DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s) * 1e9)
    op.status = int(status_addr) or None
    rc = getattr(lib(kind), fn_name)(ctypes.byref(op))
    if rc != 0:
        fallback(f"{fn_name} refused: code {rc & 0xFFFF} cuda {int(op.cuda_error)}")
        return None
    name = SWAIT_NAMES.get(int(op.used), "?")
    key = (fn_name, name)
    if key not in _SE5_LOGGED:
        _SE5_LOGGED.add(key)
        logger.info("%s %s: %s%s (formhp-se5-1108: the stream %s the word, the issuing thread does not%s)", MARK, fn_name, name,
                    " + flush of remote writes" if op.flushed else "", "waits for" if "wait" in fn_name else "writes",
                    "" if name in ("memop", "host") else f"; the driver's stream op was not usable, cuda error {int(op.cuda_error)}")
    stats["stream_waits" if "wait" in fn_name else "stream_writes"] = stats.get("stream_waits" if "wait" in fn_name else "stream_writes", 0) + 1
    return name, bool(op.flushed)


def stream_wait_u32(addr: int, want: int, stream: Optional[int], *, device: bool, kind: str = "cuda", mode: str = "auto",
                    flush: bool = True, cuda_device: int = -1, timeout_s: Optional[float] = None,
                    status_addr: int = 0) -> Optional[Tuple[str, bool]]:
    """Queue on ``stream`` a wait until the u32 at ``addr`` is not older than ``want`` (``seq_not_older``; the driver's GEQ). The calling
    thread does NOT wait (CUDA build): everything queued on ``stream`` afterwards runs after the word is in. ``device`` = the word is
    device memory (a peer's BAR1 landing window), else registered + mapped host memory. ``flush`` = CU_STREAM_WAIT_VALUE_FLUSH where
    the device supports it (remote writes landed before the next op). Mode ``auto`` = the driver's stream wait, else the spin kernel;
    the kernel gives up after ``timeout_s`` and writes 1 to ``status_addr`` (the caller checks it). The CPU build waits on the calling
    thread. Returns ``(mode that ran, flushed)`` or None = not available / refused (named): the caller keeps its host wait."""
    return _stream_op("formhp_pf_stream_wait_u32", kind, addr, want, stream, device=device, mode=mode, flush=flush,
                      cuda_device=cuda_device, timeout_s=timeout_s, status_addr=status_addr)


def stream_write_u32(addr: int, value: int, stream: Optional[int], *, device: bool, kind: str = "cuda", mode: str = "auto",
                     cuda_device: int = -1) -> Optional[str]:
    """Queue on ``stream`` the store of ``value`` into the u32 at ``addr`` (host-mapped or device memory, e.g. a credit into a peer's
    BAR1 window), ordered behind everything queued before it; the calling thread does not wait. Returns the mode that ran or None."""
    got = _stream_op("formhp_pf_stream_write_u32", kind, addr, value, stream, device=device, mode=mode, flush=False,
                     cuda_device=cuda_device, timeout_s=None, status_addr=0)
    return None if got is None else got[0]


def release_u32(word: torch.Tensor, value: int, *, stream: Any = None, wait: bool = True, timeout_s: float = 5.0) -> Any:
    """The abort path of a stream wait: write ``value`` into the u32 word ``word`` (a 1-element view: host or device tensor) FROM THE HOST,
    so a stream waiting for a dead peer's flag runs on (the caller then raises -- the round's results are not trusted).

    Host word: a CPU store (no stream). Device word: an H2D copy from a pinned source on ``stream`` -- review se5-fix-1108: the caller's
    DEDICATED stream (formhp_devorder.release_stream: created with the chain, not a torch pool stream -- a fresh ``torch.cuda.Stream()``
    is handed out round robin from a 32-stream pool and can BE the chain stream that waits, the release then queues behind the very wait
    it should free). ``wait`` = block until the copy ran, at most ``timeout_s`` (a poll of the copy's event, never an unbounded sync);
    ``wait=False`` returns that event (None for a host word) so a caller can queue many releases and wait once."""
    v = int(value) % (1 << 32)
    sv = v if v < (1 << 31) else v - (1 << 32)
    if not word.is_cuda:
        word.view(torch.int32).copy_(torch.tensor([sv], dtype=torch.int32))
        return None
    s = stream if stream is not None else torch.cuda.Stream(device=word.device)
    from flliper.srt.formhp_pin_fallback import pin_or_pageable

    src = pin_or_pageable(torch.tensor([sv], dtype=torch.int32), "pfcpp.release")
    with torch.cuda.stream(s):
        word.view(torch.int32).copy_(src, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(s)
    _RELEASE_KEEP.append(src)   # the pinned source lives until its copy ran (bounded ring)
    del _RELEASE_KEEP[:-256]
    if not wait:
        return ev
    t_end = time.monotonic() + float(timeout_s)
    while not ev.query() and time.monotonic() < t_end:
        time.sleep(0.001)
    return ev


_RELEASE_KEEP: list = []
