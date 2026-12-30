# SPDX-License-Identifier: Apache-2.0
"""Form B decode: ZERO-COPY ASSIST -- the GPUs compute part of the CPU tier's experts straight from the pinned host arena
(formhp-zc-1027, ``FORMHP-ZC``).

Finding (formb84 bs6 steady state, …_7b5337f398_1027_080252.D.log): the verify span is 63.6-65.1 ms, of it door_wait
18.8-20.1 ms -- the 5090 waiting for the CPU tier, the last finisher in 47-48 of 48 layers (GRAPHCLOCK last_cpu). The CPU tier
reads ~9.7 experts x 2.64 MiB per layer in 0.62-0.73 ms (cpu_rtt_layer_us): DRAM-bound at ~35 GB/s (door_cost 72-80 us per
expert). The 3080s wait ~36 ms a round for their input (PEERGRAPH wait_layer_us 744-746 x 48), the 5090 ~32 ms.

What this module does (stage A -- the parts that need no GPU to be checked):

* the KERNEL (``formhp_csrc/formhp_zc_kernels.cu``, sm_86 + sm_120): one call = the assisted share of one layer's door request,
  computed from the experts' host-resident ggml NVFP4 rows through their mapped device pointers, with the CPU tier's own arithmetic
  (``formhp_zc_math.cuh``: W4A16 -- fp32 activations, the AVX2 W4A16 lane order -- by default, formhp-cpuw4a16-1029; Q8_0 only
  when the CPU tier runs Q8_0 for an A/B; the ascending-k combine). Its host build (``formhp_zc_sim.cpp``)
  is checked bit-for-bit against the AVX2 door (``test_formhp_zc_1027``); the GPU parity script
  (``test/manual/formhp_zc_gpu_parity.py``) checks the device build on a 5090 and a 3080;
* the SPLIT (:func:`build_split`): producer-side, like the door's own ownership mask (``ids < 0`` is the door's skip,
  formhp_nvfp4_avx2.cpp:2283): per layer an OWNER per CPU row (CPU / 5090 / 3080a / 3080b); the door request keeps the CPU-owned
  ids, every GPU owner gets its items / entries / combine CSR;
* the COST MODEL + PLANNER (:class:`ZcCostModel`, :func:`plan_owners`): per layer the finish time of every stage in ms =
  its existing load in that layer (5090: dense + host tier; a 3080: its resident experts; CPU: the door's fixed part) + the transfer
  of its assisted bytes over the SHARED PCIe (each card's own link AND the common switch uplink, loaded by all cards at once --
  rates are never added) + the compute (per expert and per token, measured per stage). Experts are assigned so that the largest
  finish time is minimal (min-max: minimal waiting on each other); at equal finish time the tier order 5090 > 3080 > CPU decides.
  The model follows the measured waits (door_wait, peer_wait, wait_layer_us, the assist kernels' own times): :meth:`ZcCostModel.observe`;
* the INSTRUMENT (:func:`plan_line`): one ``FORMHP-ZC`` line with the finish time per stage and the remaining wait.

Stage B (wiring into the captured verify window -- the 5090's call after ``door_submit``, the peers' share through their existing
partial return, the peers' own mapping of the shared arena) follows after the GPU parity script passed on both card types.

formhp-peerzc-1031: the 3080s' share exists for the FORMAT path too
(``zc_wfmt() < 0``: GGUF, grouped / AWQ / GPTQ / int8 ...). A ``PeerZc`` of that path reads its CPU rows exactly like the 5090's
``ZcHost``: per layer a mapped strided view over the shared arena (the geometry is planned in the board's layout, ``ColdShare.regions``,
because the captured peer window bakes the view's address BEFORE the host published), the boot format's own kernel
(``ops.zc_row_moe``), the same board protocol (owner tables, announcement ring, READY word, scales), a card self-test against the same
kernel over device copies, and the bf16 fold. NVFP4 / INT4 keep their slot kernels untouched.

Fremdprojekte: Basalt (jesdga95/basalt, MIT): grouped experts read from "a VRAM slot or a mapped host blob read over PCIe"
(src/kernels/cuda/s2_expert_grouped.cu:634), zero-copy staging (src/core/remote_experts.cpp:202-215); the arithmetic is Basalt's
CPU expert path (already ported in the AVX2 door). Nothing new imported.

formhp-zcstage-1103 (package Z, forward-paketplan-v5 rank 1): the owner table follows the HEAT every 32 rounds, but a window's real door misses
are other rows (230bd under load: host_zc 0.3-0.4 ms a round while the door ran cpu_rtt 20-23 ms, last_cpu 38-41 of 48 layers). The
staged share (Basalt ``verify.cpp:742-786`` + ``dec_moe.cuh`` dm_stage_split, MIT, b9f9b125) decides PER WINDOW inside the captured split
kernel: k of the door's m distinct rows go to the 5090 zero-copy, k = argmin max(door DRAM time, 5090 link time) from a per-layer cost
row at a fixed address (measured door fit, measured 5090 load / ZC time, the 3080s' planned bytes on the shared uplink). Differences to
Basalt, by name: Basalt stages only on a card WITHOUT peers (``pdev < 0 && xp.empty()``: its peer ring makes the kinds there) and from
fixed constants (45 / 18 GB/s); here the 3080s' share stays the board's owner table (a staged row is owner 0 on the board, the peers
never see it), their zero-copy bytes are priced on the shared uplink, and the constants are measured. The 5090 computes a staged row
through the SAME slot kernels as an owner row (bit-identical per expert, boot self-test); its partial enters the fp32 total where every
ZC partial does (after the host tier, before the peers / the door), so which rows a window stages changes the sum order of those rows'
contributions -- like an owner re-plan; the staged share is armed by the measured door fit only (no placement hold since 07.11.).
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import ctypes
import dataclasses
import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-ZC"
_HERE = os.path.dirname(os.path.abspath(__file__))
CSRC_DIR = os.path.join(_HERE, "formhp_csrc")
SOURCES = (os.path.join(CSRC_DIR, "formhp_zc_kernels.cu"), os.path.join(CSRC_DIR, "formhp_zc_math.cuh"),
           os.path.join(CSRC_DIR, "formhp_det_exp.h"),  # formhp-zca16-1029: the shared SwiGLU exp (cache key)
           os.path.join(CSRC_DIR, "Makefile"))
SIM_SOURCES = (os.path.join(CSRC_DIR, "formhp_zc_sim.cpp"), os.path.join(CSRC_DIR, "formhp_zc_math.cuh"),
               os.path.join(CSRC_DIR, "formhp_det_exp.h"))
ZC_TOK = 16
#: nemochonk-1219 (e29): the ledger hold of the format path's stage buffer (grouped_gpu.GroupedStage) on a ZC card
FMT_STAGE_HOLD = "zc format stage"
#: formhp-peerzc-1031: window sizes the format path's kernel is warmed at before a peer capture (``PeerZc.warm_fmt``)
WARM_TOKENS = (1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 40, 48)
#: formhp-expfmt-1030: ZcArgs.a16 / ZcSlotArgs.a16 = activation MODE (bits 0..7: 0 Q8_0, 1 W4A16, 2 W4A4) | WEIGHT BLOCK FORMAT << 8
#: (formhp_zc_math.cuh ZC_MODE / ZC_WFMT): the format's ggml block, ``formhp_expert_format.current().zc_wfmt`` -- 0 = ggml NVFP4 (the
#: line, so NVFP4 boots pass the same a16 values as before), 1 = ggml-i4 (INT4 g128, formhp-minachist-1029). Python keeps the mode in
#: ``obj.a16`` and the block format in ``obj.wfmt``; :func:`zc_word` joins them where the struct is filled.
ZC_WFMT_NVFP4, ZC_WFMT_I4 = 0, 1


def zc_wfmt() -> int:
    """The weight block format of this boot's CPU rows (the expert format's ggml block, formhp-expfmt-1030). A format without a
    zero-copy kernel (expfmt kernel library, stage "zc") is refused by name: the assist stays off, the door computes."""
    from flliper.srt import formhp_expert_format as _ef

    f = _ef.current()
    try:
        f.stage_kernel("zc")
    except _ef.FormatStageRefused as exc:
        raise ZcUnavailable(str(exc)) from exc
    return int(f.zc_wfmt)


def check_zc_card(device) -> None:
    """formhp-peerzc-1031: the FORMAT path's zero-copy kernel must have an instance for THIS card (sm_86 / sm_120 ...): the kernel
    library's ``zc`` stage asked with the card's compute capability -- a format without one is refused by name (the assist of that
    card stays off), never a crash at the first launch. A no-op off a CUDA card."""
    from flliper.srt import formhp_expert_format as _ef
    from flliper.srt.expfmt.counters import card_of

    c = card_of(device)
    if not c.startswith("sm"):
        return
    try:
        _ef.current().stage_kernel("zc", int(c[2:]))
    except _ef.FormatStageRefused as exc:
        raise ZcUnavailable(str(exc)) from exc


def device_visible(ptr: int) -> Tuple[bool, str]:
    """formhp-peerzc-1031: (ok, why) -- does the DRIVER know a device address for ``ptr`` in the current context
    (``cuPointerGetAttribute(DEVICE_POINTER)``)? That is the very check Triton's launcher makes on every pointer argument ("Pointer
    argument (at N) cannot be accessed from Triton (cpu tensor?)" = INVALID_VALUE): page-locked, mapped host memory passes, pageable
    memory fails. ``cudaHostGetDevicePointer`` is no proof (formb_awq 31.10.: it returned a pointer for rows of an arena the
    host had not registered yet -- the cold stream pins it a second later -- and the grouped kernel's launch then failed with exactly
    that ValueError)."""
    try:
        from flliper.srt.pdflip.weight_exchange_bounce import _ptr_attrs_binding

        fn = _ptr_attrs_binding()
        out = ctypes.c_ulonglong(0)
        rc = int(fn(ctypes.byref(out), 3, ctypes.c_ulonglong(int(ptr))))   # CU_POINTER_ATTRIBUTE_DEVICE_POINTER = 3
    except Exception as exc:  # noqa: BLE001 -- no driver library (CPU world): unknown, never a verdict of "visible"
        return False, f"{type(exc).__name__}: {exc}"[:120]
    return rc == 0, ("ok" if rc == 0 else f"cuPointerGetAttribute rc={rc}")


def register_arenas(cpu_arenas, *, register=None) -> Dict[str, Any]:
    """formhp-peerzc-1031: page-lock + map (``register_host_range``: Portable | Mapped, idempotent) every distinct arena mapping of the
    CPU tier BEFORE the format path's strided views are built (the cold stream's ``pin_cold_arenas`` runs later in the construction; it
    finds the range registered and counts it pinned). ``register(addr, size) -> bool`` is injectable. Never raises: a mapping that cannot be
    registered is counted, and its layer simply gets no view (:meth:`ZcHost._build_views` asks the driver)."""
    if register is None:
        from flliper.srt.layers.moe.formhp_transport import register_host_range as register
    seen: Dict[int, Any] = {}
    for rows in cpu_arenas.values():
        for e in rows:
            mm = getattr(e, "_arena", None)
            if mm is not None:
                seen.setdefault(id(mm), mm)
    rep: Dict[str, Any] = {"arenas": len(seen), "registered": 0, "failed": 0, "bytes": 0, "keep": [], "error": ""}
    for mm in seen.values():
        try:
            buf = ctypes.c_char.from_buffer(mm)  # the export keeps the mapping from being closed while registered
            addr, size = ctypes.addressof(buf), len(mm)
            ok = bool(register(addr, size))
        except Exception as exc:  # noqa: BLE001
            rep["failed"] += 1
            rep["error"] = rep["error"] or f"{type(exc).__name__}: {exc}"[:160]
            continue
        if ok:
            rep["registered"] += 1
            rep["bytes"] += size
            rep["keep"].append(buf)
        else:
            rep["failed"] += 1
    return rep


def forget_zc_blocks(*tensors) -> None:
    """The GGUF format caches one arena block per (layer, view address); a self-test's reference copies would stay alive in it."""
    try:
        from flliper.srt.expfmt.kernel_impl import exl3_zc as _x

        _x.forget(*tensors)
    except Exception:  # noqa: BLE001 -- another format's boot
        pass
    try:
        from flliper.srt.expfmt.formats import gguf as _g

        ptrs = {int(t.data_ptr()) for t in tensors}
        for k in [k for k in list(_g._ZC_BLOCKS) if int(k[1]) in ptrs or int(k[2]) in ptrs]:
            _g._ZC_BLOCKS.pop(k, None)
    except Exception:  # noqa: BLE001 -- a cache nobody else reads
        pass


def zc_word(mode: int, wfmt: int) -> int:
    """The struct's ``a16`` int32: mode | wfmt << 8 (formhp_zc_math.cuh ZC_MODE / ZC_WFMT)."""
    m, f = int(mode), int(wfmt)
    if not (0 <= m <= 0xFF and 0 <= f <= 0xFF):
        raise ValueError(f"zc_word: mode {m} / wfmt {f} out of range")
    if f != ZC_WFMT_NVFP4 and m == 0:
        raise ZcUnavailable(f"weight block format {f}: no Q8_0 arithmetic for it (the Q8 row dot decodes ggml NVFP4 only)")
    return m | (f << 8)

#: owners of a CPU row (the stage that computes it this round); the tier order 5090 > 3080 > CPU breaks ties
OWNER_CPU, OWNER_HOST, OWNER_PEER1, OWNER_PEER2 = 0, 1, 2, 3
#: formhp-npeer-1104: seats with an owner code in the zero-copy kernels (OWNER_PEER1 / OWNER_PEER2 = seat 0 / 1; int8 codes 0..3). A further
#: seat goes not READY, named once (its share stays with the door / the other cards) until the owner codes are generic -- never a wrong owner.
#: formhp-v100-1106: the ONE knob -- the Python side derives every owner list from it (owner of seat s = OWNER_PEER1 + s); raise it in the
#: commit that makes the kernels' owner codes generic (formhp_topology.PEER_LIMITS names that gap).
#: nemochonk-422b-1223: 4 -- the split kernels compare the code with ``me`` (generic); a V100 seat has its own share (formhp_v100_zc), planned only when READY
ZC_OWNER_SEATS = 4


def owner_of_seat(seat: int) -> int:
    return OWNER_PEER1 + int(seat)


#: the GPU stages that can own a CPU row: the 5090, then the partner seats with an owner code (v2: host, peer1, peer2)
ZC_GPU_OWNERS = (OWNER_HOST,) + tuple(owner_of_seat(s) for s in range(ZC_OWNER_SEATS))
ZC_PEER_OWNERS = ZC_GPU_OWNERS[1:]
#: formhp-v100-1106: the owner code of every partner seat exists (2 + seat, up to formhp_topology's partner limit); only the seats below
#: ZC_OWNER_SEATS (the 3080s' zero-copy kernels) are ever READY for a share -- a V100 seat takes no ZC / CPU-tier share
ZC_MAX_SEATS = 6
OWNER_NAMES = {OWNER_CPU: "cpu", OWNER_HOST: "host", **{owner_of_seat(s): f"peer{s + 1}" for s in range(ZC_OWNER_SEATS)}}


def owner_name(owner: int) -> str:
    """'cpu' / 'host' / 'peer<seat + 1>' for any owner code (the v2 names unchanged)."""
    o = int(owner)
    if o in OWNER_NAMES:
        return OWNER_NAMES[o]
    if OWNER_PEER1 <= o < OWNER_PEER1 + ZC_MAX_SEATS:
        return f"peer{o - OWNER_PEER1 + 1}"
    raise KeyError(o)
TIE_ORDER = (*ZC_GPU_OWNERS, OWNER_CPU)
#: finish times closer than this (ms) are equal: the tier order decides
TIE_MS = 1e-6

__all__ = ["MARK", "ZcArgs", "ZcUnavailable", "build_library", "build_sim", "lib", "sim_lib", "ZcSplit", "build_split",
           "ZcCostModel", "plan_owners", "plan_line", "OWNER_CPU", "OWNER_HOST", "OWNER_PEER1", "OWNER_PEER2"]


class ZcUnavailable(RuntimeError):
    pass


class ZcArgs(ctypes.Structure):
    """Mirror of ``struct FormhpZcArgs`` (checked through formhp_zc_abi)."""

    _fields_ = [
        ("x", ctypes.c_void_p),
        ("n_rows", ctypes.c_int32), ("n_embd", ctypes.c_int32), ("n_ff", ctypes.c_int32), ("n_items", ctypes.c_int32),
        ("n_ent", ctypes.c_int32), ("a16", ctypes.c_int32),   # ZC_ARITH_* (same int32 slot since formhp-cpuw4a16-1029)
        ("gu_ptr", ctypes.c_void_p), ("down_ptr", ctypes.c_void_p), ("sg", ctypes.c_void_p), ("su", ctypes.c_void_p),
        ("sd", ctypes.c_void_p), ("item_start", ctypes.c_void_p), ("item_count", ctypes.c_void_p), ("ent_tok", ctypes.c_void_p),
        ("ent_w", ctypes.c_void_p), ("row_ptr", ctypes.c_void_p), ("row_ent", ctypes.c_void_p),
        ("ws_q", ctypes.c_void_p), ("ws_dq", ctypes.c_void_p), ("ws_h", ctypes.c_void_p), ("ws_hq", ctypes.c_void_p),
        ("ws_hd", ctypes.c_void_p), ("ws_y", ctypes.c_void_p), ("out", ctypes.c_void_p),
        ("ws_xf", ctypes.c_void_p),   # formhp-exprec-1029: mode 2 (w4a4), x rounded to NVFP4 as values
    ]


# =====================================================================================================================
# build / load
# =====================================================================================================================
def _cache_dir() -> str:
    d = os.environ.get("FLLIPER_FORMHP_ZC_LIB_DIR") or os.path.join(tempfile.gettempdir(), "flliper_formhp_zc_lib")
    os.makedirs(d, exist_ok=True)
    return d


def _tag(paths: Sequence[str]) -> str:
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _make(target_var: str, name: str, paths: Sequence[str], force: bool, needs_nvcc: bool) -> str:
    out_dir = _cache_dir()
    so = os.path.join(out_dir, f"{name}_{_tag(paths)}.so")
    if os.path.exists(so) and not force:
        return so
    # formhp-seats-1109 (image build, rule JIT-BUILD=0): a library built into the image (``delta_apply.sh`` -> ``formhp_kvstream.py --prebuild``) lives under the
    # SAME hash name in the prebuilt dir; the boot loads it instead of running nvcc
    pre = os.path.join(os.environ.get("FLLIPER_FORMHP_PREBUILT_DIR", "/opt/flliper/prebuilt"), os.path.basename(so))
    if not force and os.path.exists(pre):
        return pre
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        if shutil.which("make") is None:
            raise ZcUnavailable(f"make not found ({name}.so is built at first use)")
        cmd = ["make", "-C", CSRC_DIR]
        if needs_nvcc:
            nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc")
                                              else shutil.which("nvcc"))
            if nvcc is None:
                raise ZcUnavailable(f"nvcc not found ({name}.so is built at first use)")
            cmd.append(f"NVCC={nvcc}")
        tmp = f"{so}.{os.getpid()}.tmp"
        cmd += [f"{target_var}={tmp}", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise ZcUnavailable(f"build failed ({' '.join(cmd)}): {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


def build_library(force: bool = False) -> str:
    """``libformhp_zc.so`` (nvcc sm_86 + sm_120, --fmad=false, -Werror) once per source hash, serialised on a file lock."""
    return _make("ZC_SO", "libformhp_zc", SOURCES, force, True)


def build_sim(force: bool = False) -> str:
    """``libformhp_zc_sim.so`` (g++ -ffp-contract=off): the same arithmetic on the host (CPU tests)."""
    return _make("ZC_SIM_SO", "libformhp_zc_sim", SIM_SOURCES, force, False)


_LIB: Optional[ctypes.CDLL] = None
_SIM: Optional[ctypes.CDLL] = None
_LOCK = threading.Lock()


def lib() -> ctypes.CDLL:
    """The device library, ABI-checked against :class:`ZcArgs`."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        L = ctypes.CDLL(build_library())
        u64 = ctypes.c_uint64
        L.formhp_zc_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_zc_abi.restype = ctypes.c_int
        buf = (u64 * 6)()
        L.formhp_zc_abi(buf, 6)
        want = (ctypes.sizeof(ZcArgs), ZcArgs.gu_ptr.offset, ZcArgs.row_ent.offset, ZcArgs.ws_q.offset, ZcArgs.out.offset, ZC_TOK)
        if tuple(buf) != want:
            raise ZcUnavailable(f"ABI drift: library {tuple(buf)} python {want}")
        L.formhp_zc_run.argtypes = [ctypes.POINTER(ZcArgs), ctypes.c_void_p]
        L.formhp_zc_run.restype = ctypes.c_int
        L.formhp_zc_device_pointer.argtypes = [ctypes.c_void_p]
        L.formhp_zc_device_pointer.restype = ctypes.c_uint64
        _LIB = L
        return L


def sim_lib() -> ctypes.CDLL:
    global _SIM
    with _LOCK:
        if _SIM is not None:
            return _SIM
        S = ctypes.CDLL(build_sim())
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        S.formhp_zc_sim_run.argtypes = [vp, i32, i32, i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, i32]
        S.formhp_zc_sim_run.restype = ctypes.c_int
        S.formhp_zc_sim_quant_block.argtypes = [vp, vp]
        S.formhp_zc_sim_quant_block.restype = ctypes.c_float
        S.formhp_zc_sim_row_dot.argtypes = [vp, i32, vp, vp]
        S.formhp_zc_sim_row_dot.restype = ctypes.c_float
        S.formhp_zc_sim_row_dot_a16.argtypes = [vp, i32, vp]
        S.formhp_zc_sim_row_dot_a16.restype = ctypes.c_float
        S.formhp_zc_sim_row_dot_a16_i4.argtypes = [vp, i32, vp]   # formhp-minachist-1029
        S.formhp_zc_sim_row_dot_a16_i4.restype = ctypes.c_float
        S.formhp_zc_sim_wfmt_i4.restype = i32
        if S.formhp_zc_sim_wfmt_i4() != ZC_WFMT_I4:
            raise ZcUnavailable("ZC weight-format drift (formhp_zc_math.cuh ZC_WFMT_I4 != formhp_zc.ZC_WFMT_I4)")
        _SIM = S
        return S


# =====================================================================================================================
# the split (producer side)
# =====================================================================================================================
@dataclasses.dataclass
class ZcSplit:
    """One layer's request split by owner. ``door_ids``: the door request's ids with every non-CPU-owned entry -1 (the door's
    skip). Per GPU owner: ``items`` (CPU rows, ascending), ``item_start`` / ``item_count`` (entries contiguous per item),
    ``ent_tok`` / ``ent_w`` / ``ent_k``, ``row_ptr`` / ``row_ent`` (per request row its entries in ascending k)."""

    door_ids: np.ndarray
    parts: Dict[int, Dict[str, np.ndarray]]

    def n_entries(self, owner: int) -> int:
        p = self.parts.get(owner)
        return 0 if p is None else int(p["ent_tok"].shape[0])


def build_split(ids: np.ndarray, w: np.ndarray, owner_of_row: np.ndarray) -> ZcSplit:
    """``ids`` int32 [rows, k] (CPU rows of this layer, -1 = not a CPU expert), ``w`` float32 [rows, k], ``owner_of_row`` int
    [cpu_rows] (OWNER_*). Every CPU lookup lands in exactly one owner; the door keeps the CPU-owned ones in place."""
    ids = np.asarray(ids, dtype=np.int32)
    w = np.asarray(w, dtype=np.float32)
    own = np.asarray(owner_of_row)
    rows, k = ids.shape
    door = ids.copy()
    valid = ids >= 0
    owner = np.full(ids.shape, -1, dtype=np.int64)
    owner[valid] = own[ids[valid]]
    door[valid & (owner != OWNER_CPU)] = -1
    parts: Dict[int, Dict[str, np.ndarray]] = {}
    for o in ZC_GPU_OWNERS:
        sel = owner == o
        if not sel.any():
            continue
        r_idx, k_idx = np.nonzero(sel)
        rws = ids[r_idx, k_idx]
        order = np.lexsort((k_idx, r_idx, rws))  # by item, then row, then k: entries contiguous per item
        rws, r_idx, k_idx = rws[order], r_idx[order], k_idx[order]
        items, start, count = np.unique(rws, return_index=True, return_counts=True)
        ent_tok = r_idx.astype(np.int32)
        ent_w = w[r_idx, k_idx].astype(np.float32)
        # combine order: per row, ascending k
        by_row = np.lexsort((k_idx, r_idx))
        row_ptr = np.zeros(rows + 1, dtype=np.int32)
        np.add.at(row_ptr, r_idx + 1, 1)
        row_ptr = np.cumsum(row_ptr).astype(np.int32)
        parts[o] = {"items": items.astype(np.int32), "item_start": start.astype(np.int32), "item_count": count.astype(np.int32),
                    "ent_tok": ent_tok, "ent_w": ent_w, "ent_k": k_idx.astype(np.int32), "row_ptr": row_ptr,
                    "row_ent": by_row.astype(np.int32)}
    return ZcSplit(door, parts)


# =====================================================================================================================
# cost model + min-max planner
# =====================================================================================================================
@dataclasses.dataclass
class ZcCostModel:
    """Per-stage finish time of one layer in ms. Seeds are from formb84 (named); :meth:`observe` follows the measurements.

    * ``base_ms[stage]``: the stage's existing load in a layer (5090: dense + host tier per layer; a 3080: its resident share; the
      CPU: the door's fixed part) -- GRAPHCLOCK dense 15.6 + host_tier 9.2 ms / 48, PEERGRAPH compute 242.7 us, door fixed ~20-40 us;
    * ``compute_us[stage]``: per assisted expert at the request's token count (CPU: the door's 72-80 us per expert, DRAM-bound;
      a GPU: the assist kernel's measured per-expert time beside its transfer);
    * ``link_gbps[stage]``: each card's own PCIe link; ``uplink_gbps``: the switch uplink ALL GPU reads share (formhp_cold_stream
      UPLINK_GBPS_DEFAULT 25.2 = 31.5 x 0.8; the three cards hang under one Gen4 switch); the CPU reads DRAM (``cpu_gbps``)."""

    expert_bytes: int = 2_764_800
    base_ms: Dict[int, float] = dataclasses.field(default_factory=lambda: {OWNER_CPU: 0.03, OWNER_HOST: 0.52,
                                                                          **{o: 0.24 for o in ZC_PEER_OWNERS}})
    compute_us: Dict[int, float] = dataclasses.field(default_factory=lambda: {OWNER_CPU: 76.0, OWNER_HOST: 4.0,
                                                                             **{o: 9.0 for o in ZC_PEER_OWNERS}})
    link_gbps: Dict[int, float] = dataclasses.field(default_factory=lambda: {OWNER_HOST: 25.2, **{o: 25.2 for o in ZC_PEER_OWNERS}})
    uplink_gbps: float = 25.2
    available: Dict[int, bool] = dataclasses.field(default_factory=lambda: {OWNER_CPU: True, OWNER_HOST: True,
                                                                           **{o: o <= OWNER_PEER2 for o in ZC_PEER_OWNERS}})
    alpha: float = 0.125

    def stages(self) -> Tuple[int, ...]:
        """The GPU stages of this boot: the 5090, the two 3080s' seats, and every further seat that is READY (absent V100s are no stage)."""
        return tuple(s for s in ZC_GPU_OWNERS if s <= OWNER_PEER2 or self.available.get(s, False))

    def finish_ms(self, counts: Dict[int, int]) -> Dict[int, float]:
        """Finish time per stage for ``counts[stage]`` assisted experts in one layer (the CPU's count is its door share)."""
        gpu_bytes = {s: counts.get(s, 0) * self.expert_bytes for s in self.stages()}
        total = float(sum(gpu_bytes.values()))
        up_ms = total / (self.uplink_gbps * 1e9) * 1e3 if total > 0 else 0.0
        out = {OWNER_CPU: self.base_ms[OWNER_CPU] + counts.get(OWNER_CPU, 0) * self.compute_us[OWNER_CPU] * 1e-3}
        for s in gpu_bytes:
            n = counts.get(s, 0)
            if n <= 0:
                out[s] = self.base_ms[s]
                continue
            own_ms = gpu_bytes[s] / (self.link_gbps[s] * 1e9) * 1e3
            # the shared uplink: every GPU's read ends when the uplink has moved ALL assisted bytes (proportional sharing)
            xfer = max(own_ms, up_ms)
            out[s] = self.base_ms[s] + xfer + n * self.compute_us[s] * 1e-3
        return out

    def observe(self, stage: int, field: str, measured: float) -> None:
        """Follow a measurement (EWMA): ``field`` in base_ms / compute_us / link_gbps / uplink_gbps."""
        a = float(self.alpha)
        if field == "uplink_gbps":
            if measured > 0:
                self.uplink_gbps += a * (float(measured) - self.uplink_gbps)
            return
        d = getattr(self, field)
        if measured > 0 or field == "base_ms":
            d[stage] = d[stage] + a * (float(measured) - d[stage])


def plan_owners(n_experts: int, model: ZcCostModel) -> Tuple[Dict[int, int], Dict[int, float]]:
    """How many of a layer's ``n_experts`` expected CPU-tier experts each stage takes: greedy min-max (each expert goes to the
    stage whose finish time after taking it is lowest; ties by the tier order 5090 > 3080 > CPU). Returns (counts, finish_ms).
    A stage marked unavailable never takes one."""
    counts = {s: 0 for s in (OWNER_CPU, *model.stages())}
    for _ in range(max(0, int(n_experts))):
        best, best_t = None, None
        for s in TIE_ORDER:
            if not model.available.get(s, False):
                continue
            trial = dict(counts)
            trial[s] += 1
            t = max(model.finish_ms(trial).values())
            if best_t is None or t < best_t - TIE_MS:
                best, best_t = s, t
        if best is None:
            break
        counts[best] += 1
    return counts, model.finish_ms(counts)


def assign_rows(cpu_rows_by_heat: Sequence[int], counts: Dict[int, int]) -> Dict[int, int]:
    """CPU rows (hottest first) -> owner: the GPUs take the hottest (the ones a round is most likely to touch), in the tier order;
    the CPU keeps the rest."""
    out: Dict[int, int] = {}
    it = iter(cpu_rows_by_heat)
    for s in ZC_GPU_OWNERS:
        for _ in range(int(counts.get(s, 0))):
            r = next(it, None)
            if r is None:
                return out
            out[int(r)] = s
    for r in it:
        out[int(r)] = OWNER_CPU
    return out


def plan_line(round_no: int, layer_counts: Sequence[Dict[int, int]], layer_finish: Sequence[Dict[int, float]]) -> str:
    """``FORMHP-ZC round=N finish_ms cpu=.. host=.. peer1=.. peer2=.. wait_ms=.. assisted cpu/host/peer1/peer2=..`` summed over the
    layers: the finish time per stage, the remaining wait (sum over layers of max - min finish) and the expert counts."""
    tot = {s: 0.0 for s in OWNER_NAMES}
    cnt = {s: 0 for s in OWNER_NAMES}
    wait = 0.0
    for c, f in zip(layer_counts, layer_finish):
        for s in OWNER_NAMES:
            tot[s] += float(f.get(s, 0.0))
            cnt[s] += int(c.get(s, 0))
        if f:
            wait += max(f.values()) - min(f.values())
    here = [s for s in (OWNER_CPU, *ZC_GPU_OWNERS) if s <= OWNER_PEER2 or any(s in c for c in layer_counts)]
    fin = " ".join(f"{OWNER_NAMES[s]}={tot[s]:.2f}" for s in here)
    ass = "/".join(str(cnt[s]) for s in here)
    names = "/".join(OWNER_NAMES[s] for s in here)
    return (f"{MARK} round={int(round_no)} finish_ms {fin} wait_ms={wait:.2f} experts {names}={ass} "
            f"(finish = existing load + transfer over the shared PCIe + compute, per stage summed over the layers; "
            f"wait = sum over layers of the latest minus the earliest stage)")


# =====================================================================================================================
# stage B: the 5090's share inside the captured verify window
# =====================================================================================================================
#: formhp-zc-1027 stage B: measured in the boot gap (formhp_zc_gpu_parity.py, all cards idle): 100 % bit-equal vs the host
#: build and the AVX2 door on 5090 + both 3080s; device pointers for the production pin flag (Portable); rates ALONE 24.7 / 23.5 /
#: 23.6 GB/s, ALL AT ONCE 8.9 / 8.8 / 8.8 = 26.5 GB/s aggregate -- the switch uplink is the limit, so the 3080s add ~7 % of PCIe
#: bandwidth over the 5090 alone: the 5090 takes the GPU share first (the 3080s' share needs their own arena mapping, later)
MEASURED_HOST_GBPS = 24.7
MEASURED_UPLINK_GBPS = 26.5
ZC_RMAX = 2048
ZC_ZMAX_CAP = 64
#: formhp-zc3-1027: the 3080s' own ZC rate ALONE (same parity run: 23.5 /
#: 23.6 GB/s) and their existing load in a decode layer (145f353f3 boot, FORMHP-PEERGRAPH turn_layer_us median 91-98 us at rows=8 while
#: host_turn_us ~250 us: the 3080s idle most of each layer)
MEASURED_PEER_GBPS = 23.5
MEASURED_PEER_BASE_MS = 0.10
#: the shared board's announcement ring (formhp_peer_cold.ZC_RING) and a peer's READY word (zc_ctl[seat]) after its card self-test
ZC_RING = 64
ZC_READY = 0x5A435244  # "ZCRD"


class ZcSlotArgs(ctypes.Structure):
    """Mirror of ``struct FormhpZcSlotArgs`` (checked through formhp_zc_slot_abi)."""

    _fields_ = [
        ("x", ctypes.c_void_p), ("slots", ctypes.c_void_p), ("w", ctypes.c_void_p),
        ("n_rows", ctypes.c_int32), ("k", ctypes.c_int32), ("n_embd", ctypes.c_int32), ("n_ff", ctypes.c_int32),
        ("n_tab", ctypes.c_int32), ("z_max", ctypes.c_int32), ("a16", ctypes.c_int32), ("pad1", ctypes.c_int32),
        ("tab_gu", ctypes.c_void_p), ("tab_dn", ctypes.c_void_p), ("tab_sg", ctypes.c_void_p), ("tab_su", ctypes.c_void_p),
        ("tab_sd", ctypes.c_void_p), ("meta", ctypes.c_void_p), ("ent_slot", ctypes.c_void_p),
        ("ws_q", ctypes.c_void_p), ("ws_dq", ctypes.c_void_p), ("ws_h", ctypes.c_void_p), ("ws_hq", ctypes.c_void_p),
        ("ws_hd", ctypes.c_void_p), ("ws_y", ctypes.c_void_p), ("total", ctypes.c_void_p),
        ("ws_xf", ctypes.c_void_p),   # formhp-exprec-1029: mode 2 (w4a4), x rounded to NVFP4 as values
    ]


def _slot_lib(L: ctypes.CDLL) -> ctypes.CDLL:
    if getattr(L, "_zc_slot_ready", False):
        return L
    u64 = ctypes.c_uint64
    L.formhp_zc_slot_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    L.formhp_zc_slot_abi.restype = ctypes.c_int
    buf = (u64 * 6)()
    L.formhp_zc_slot_abi(buf, 6)
    want = (ctypes.sizeof(ZcSlotArgs), ZcSlotArgs.tab_gu.offset, ZcSlotArgs.meta.offset, ZcSlotArgs.total.offset, ZC_RMAX,
            ZC_ZMAX_CAP)
    if tuple(buf) != want:
        raise ZcUnavailable(f"slot ABI drift: library {tuple(buf)} python {want}")
    for f in ("formhp_zc_slot_compute", "formhp_zc_slot_add"):
        getattr(L, f).argtypes = [ctypes.POINTER(ZcSlotArgs), ctypes.c_void_p]
        getattr(L, f).restype = ctypes.c_int
    vp, i32 = ctypes.c_void_p, ctypes.c_int32
    if getattr(L, "formhp_zc_slot_add_bf16", None) is not None:  # formhp-d2d-1029 (FORMHP-ZC-FOLD); an older library: the three-step add
        L.formhp_zc_slot_add_bf16.argtypes = [ctypes.POINTER(ZcSlotArgs), vp, vp]
        L.formhp_zc_slot_add_bf16.restype = ctypes.c_int
    L.formhp_zc_slot_split.argtypes = [vp, vp, vp, vp, i32, i32, vp, vp]
    L.formhp_zc_slot_split.restype = ctypes.c_int
    if getattr(L, "formhp_zc_slot_split_stage", None) is not None:  # formhp-zcstage-1103 (an older library: the staged share is off by name)
        L.formhp_zc_slot_split_stage.argtypes = [vp, vp, vp, vp, vp, vp, i32, i32, i32, vp, vp, vp]
        L.formhp_zc_slot_split_stage.restype = ctypes.c_int
        L.formhp_zc_stage_abi.argtypes = [ctypes.POINTER(i32), ctypes.c_int]
        L.formhp_zc_stage_abi.restype = ctypes.c_int
    L._zc_slot_ready = True
    return L


def zc_a16() -> bool:
    """formhp-cpuw4a16-1029: the assist computes the arithmetic the CPU tier of this process computes (:func:`formhp_cpu_nvfp4_avx2.
    tier_kernel`, W4A16 by default) -- the door and every GPU owner of a CPU row must give the same bits. Either block format
    (kernel 2 NVFP4 / 3 ggml-i4); under int4g128 a refused CPU tier raises FormhpCpuInt4Unavailable here too (no Q8 assist)."""
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

    return _k.tier_is_w4a16()


#: formhp-exprec-1029: the kernels' mode word (``a16``) by name
ZC_ARITH_NAME = {0: "q8_0(w4a8)", 1: "w4a16", 2: "w4a4"}


def zc_mode(device) -> int:
    """formhp-exprec-1029 (clarification 29.10.): ZC computes the arithmetic of the CARD it runs on -- its decode switch
    FLLIPER_FORMHP_EXP_DECODE_{5090,3080} (0 = Q8_0 = w4a8, 1 = w4a16, 2 = w4a4); the bit identity with the CPU door then holds only
    under w4a16 (the CPU stage stays W4A16), the self-test compares against the host build of the card's own arithmetic. Notaus
    FLLIPER_FORMHP_EXPREC=0: the CPU tier's arithmetic, as before (formhp-cpuw4a16-1029)."""
    try:
        from flliper.srt.layers.moe import formhp_exprec as _xp

        m = _xp.zc_mode_for(device)
    except Exception:  # noqa: BLE001 -- no torch device (unit stubs): the CPU tier's arithmetic
        m = None
    if m is None:
        return 1 if zc_a16() else 0
    return int(m)


def _alloc_workspaces(obj, n: int, d, a16=None) -> None:
    """The assist's device workspaces; the int8 / scale ones exist only for the Q8_0 arithmetic (W4A16 reads x / h directly), the
    fake-quant x only for W4A4 (formhp-exprec-1029). ``a16`` None = the card's own arithmetic (zc_mode, formhp-exprec-1029); an explicit
    value from the caller wins (formhp-zca16-1029 MUSS 3: a 3080 passes the arithmetic it agreed on the board) -- bool True/False = w4a16 /
    q8_0, an int = the mode word 0/1/2 (int197 merge)."""
    import torch

    f32 = torch.float32
    if a16 is None:
        obj.a16 = zc_mode(d)
    elif isinstance(a16, bool):
        obj.a16 = 1 if a16 else 0
    else:
        obj.a16 = int(a16)
    # formhp-expfmt-1030: the CPU rows' block format (the struct gets zc_word(a16, wfmt)); Q8_0 exists for ggml NVFP4 only
    obj.wfmt = zc_wfmt()
    if obj.wfmt < 0:
        # formhp-coldh2d-1031: the format's own kernel computes over the mapped rows (zc_row_moe) -- no slot-kernel workspaces
        for nm in ("ws_xf", "ws_q", "ws_dq", "ws_h", "ws_hq", "ws_hd", "ws_y"):
            setattr(obj, nm, torch.zeros(1, dtype=torch.float32 if nm not in ("ws_q", "ws_hq") else torch.int8, device=d))
        return
    if obj.wfmt != ZC_WFMT_NVFP4 and obj.a16 == 0:
        raise ZcUnavailable(f"expert block format {obj.wfmt} with the Q8_0 assist: no Q8_0 row dot for it (W4A16 / W4A4 only)")
    q = 1 if obj.a16 == 0 else 0
    obj.ws_xf = torch.zeros(max(1, (1 if obj.a16 == 2 else 0) * obj.max_rows * obj.H), dtype=f32, device=d)
    obj.ws_q = torch.zeros(max(1, q * obj.max_rows * obj.H), dtype=torch.int8, device=d)
    obj.ws_dq = torch.zeros(max(1, q * obj.max_rows * obj.H // 32), dtype=f32, device=d)
    obj.ws_h = torch.zeros(n * obj.n_ff, dtype=f32, device=d)
    obj.ws_hq = torch.zeros(max(1, q * n * obj.n_ff), dtype=torch.int8, device=d)
    obj.ws_hd = torch.zeros(max(1, q * n * obj.n_ff // 32), dtype=f32, device=d)
    obj.ws_y = torch.zeros(n * obj.H, dtype=f32, device=d)


def _env_int(name: str, default: int) -> int:
    try:
        from flliper.srt.environ import envs

        return int(getattr(envs, name).get())
    except Exception:  # noqa: BLE001
        v = os.environ.get(name)
        return default if v is None else int(v)


def _env_on(name: str, default: bool = True) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001
        v = os.environ.get(name)
        return default if v is None else v.strip().lower() not in ("0", "false", "no", "off", "")


def _rss_bytes() -> int:
    """Resident set size of this process (/proc/self/statm, pages x page size); 0 when unreadable."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:  # noqa: BLE001
        return 0


def brake_enforced() -> bool:
    """``FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE`` (default off): the host-RSS brake only warns unless this is set (formhp-zcbrake-1102)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE.get())
    except Exception:  # noqa: BLE001 -- the env layer is not up: the variable itself
        return (os.environ.get("FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE", "0") or "0").strip().lower() in ("1", "true", "on", "yes")


def _regions_resident_bytes() -> Optional[int]:
    """formhp-decregress-1027: resident bytes of every host region the Form B host has NAMED (formhp_hostmem.register_region:
    the CPU tier's memfd ``cpu_arena``, the KV elastic's ``kv_reserve`` rows, ...) by ``mincore`` -- booked posts of the host RAM
    ledger, not a leak. None when unreadable (the brake then judges the bare RSS, as before)."""
    try:
        from flliper.srt import formhp_hostmem as fhm

        got = fhm.read_regions_mincore()
        if got is None:
            return None
        return int(sum(int(res) for res, _size in got.values()))
    except Exception:  # noqa: BLE001
        return None


def expected_distinct(heat_row: np.ndarray, cpu_mask: np.ndarray, lookups: float) -> float:
    """Expected distinct CPU-tier experts one window touches: sum over the CPU experts of 1 - exp(-lambda_e), lambda_e = the
    expert's share of the layer's decayed usage x the window's lookups (rows x k). A Poisson reading of the cascade's heat."""
    h = np.asarray(heat_row, dtype=np.float64)
    tot = float(h.sum())
    if tot <= 0 or lookups <= 0:
        return 0.0
    lam = h[np.asarray(cpu_mask, dtype=bool)] / tot * float(lookups)
    return float((1.0 - np.exp(-lam)).sum())


# =====================================================================================================================
# formhp-zcstage-1103 (package Z): the staged share -- per decode window, k of the door's m distinct CPU misses go to the 5090
# =====================================================================================================================
#: the cost row of one layer (int32 ns; ``zc_split_stage_kernel`` in formhp_zc_kernels.cu reads it from a fixed device address)
STAGE_NPAR, STAGE_NSTAT, STAGE_CAND = 8, 4, 256
P_CPU_FIX, P_CPU_E, P_GPU_BASE, P_GPU_E, P_OTHER_UP, P_UP_E, P_MIN_GAIN, P_ON = range(STAGE_NPAR)
STAGE_MARK = "FORMHP-ZC-STAGE"
#: Basalt's own constants (verify.cpp:756: pool 45 GB/s, link 18 GB/s, fixed 15 / 35 us) -- named for the physics bound and the report;
#: the live cost row uses OUR measured values (door fit FORMHP-TIER-COST, GRAPHCLOCK host_zc, the link / uplink rates)
BASALT_POOL_GBPS, BASALT_LINK_GBPS = 45.0, 18.0
#: the host's DRAM read rate the door's per-expert time is bounded by (Basalt kPoolBytesPerUs 45e3, matches 9 x 2.64 MB in ~0.5 ms)
DRAM_GBPS = 45.0


def stage_on() -> bool:
    """FLLIPER_FORMHP_ZC_STAGE (default ON, rule 14.10.)."""
    return _env_on("FLLIPER_FORMHP_ZC_STAGE", True)


def stage_pick(m: int, s: int, n_cand: int, z_max: int, par) -> int:
    """The k of one window (integer twin of ``zc_split_stage_kernel``'s thread 0): the door keeps m - k of its m distinct rows, the 5090
    computes its s owner-table rows plus k staged ones; argmin over k <= min(candidates, z_max - s) of max(door, gpu), ties to the smaller k,
    0 unless the gain reaches par[P_MIN_GAIN] or the row is off (par[P_ON] == 0)."""
    p = [int(x) for x in par]
    if p[P_ON] <= 0 or n_cand <= 0 or n_cand > STAGE_CAND:
        return 0
    room = max(0, min(int(z_max), ZC_ZMAX_CAP) - int(s))
    best = t0 = 0
    kb = 0
    for k in range(0, min(int(n_cand), room) + 1):
        dk = int(m) - k
        door = p[P_CPU_FIX] + dk * p[P_CPU_E] if dk > 0 else 0
        j = int(s) + k
        gpu = p[P_GPU_BASE] + (max(j * p[P_GPU_E], p[P_OTHER_UP] + j * p[P_UP_E]) if j > 0 else 0)
        t = max(door, gpu)
        if k == 0:
            best = t0 = t
        elif t < best:
            best, kb = t, k
    return 0 if t0 - best < p[P_MIN_GAIN] else kb


def split_stage_reference(cpu_slots, owner_row, zc_ok_row, par_row, n_tab: int, z_max: int):
    """Host twin of ``zc_split_stage_kernel``: (door, zc, n_mine, k, m, s) as numpy / ints. The owner table's split as before (a row any
    GPU owns leaves the door; the 5090 computes owner 1), plus the k (:func:`stage_pick`) door rows with the most lookups in this window
    (then the lower row) that are valid on the card."""
    cs = np.asarray(cpu_slots, dtype=np.int64)
    own = np.asarray(owner_row).astype(np.int64)
    ok = np.asarray(zc_ok_row).astype(np.int64)
    R = min(int(n_tab), ZC_RMAX)
    flat = cs.reshape(-1)
    valid_r = (flat >= 0) & (flat < R)
    cnt = np.bincount(flat[valid_r], minlength=R)[:R] if R > 0 else np.zeros(0, dtype=np.int64)
    present = cnt > 0
    s = int((present & (own[:R] == OWNER_HOST)).sum())
    m = int((present & (own[:R] == OWNER_CPU)).sum())
    cand = np.nonzero(present & (own[:R] == OWNER_CPU) & (ok[:R] != 0))[0]
    k = stage_pick(m, s, int(cand.size), z_max, par_row)
    staged = np.zeros(R, dtype=bool)
    if k > 0:
        order = sorted(cand.tolist(), key=lambda r: (-int(cnt[r]), int(r)))
        staged[np.asarray(order[:k], dtype=np.int64)] = True
    valid = (flat >= 0) & (flat < int(n_tab))
    o = np.zeros(flat.shape, dtype=np.int64)
    o[valid] = own[flat[valid]]
    st = np.zeros(flat.shape, dtype=bool)
    if R > 0:
        inr = valid & (flat < R)
        st[inr] = staged[flat[inr]] & (o[inr] == OWNER_CPU)
    mine = (o == OWNER_HOST) | st
    door = np.where((o != OWNER_CPU) | st, -1, flat).reshape(cs.shape).astype(np.int32)
    zc = np.where(mine, flat, -1).reshape(cs.shape).astype(np.int32)
    return door, zc, int(mine.sum()), int(k), m, s


def stage_cost_row(*, cpu_fix_us: float, cpu_e_us: float, gpu_base_us: float, gpu_e_us: float, other_up_us: float, up_e_us: float,
                   min_gain_us: float, on: bool = True) -> np.ndarray:
    """One layer's int32 ns cost row (rounded to the ns; every term >= 0)."""
    v = [cpu_fix_us, cpu_e_us, gpu_base_us, gpu_e_us, other_up_us, up_e_us, min_gain_us]
    out = np.zeros(STAGE_NPAR, dtype=np.int32)
    for i, x in enumerate(v):
        out[i] = int(round(max(0.0, min(float(x), 1e6)) * 1e3))
    out[P_ON] = 1 if on else 0
    return out


def stage_physics_ms(m_mean: float, layers: int, expert_bytes: int, uplink_gbps: float) -> float:
    """The round's lower bound of the door's part with a perfect staged share: per layer min over k of max((m - k) x bytes / DRAM,
    k x bytes / uplink) (both reads at their physical rates, no fixed costs), x layers, in ms."""
    if m_mean <= 0 or layers <= 0:
        return 0.0
    dram_us = expert_bytes / (DRAM_GBPS * 1e3)
    link_us = expert_bytes / (max(1e-3, float(uplink_gbps)) * 1e3)
    best = m_mean * dram_us
    k = 0.0
    while k <= m_mean:
        best = min(best, max((m_mean - k) * dram_us, k * link_us))
        k += 0.25
    return best * layers / 1e3


#: FEATURE-EFFECT name of the staged share (feature_effect.py): hypothesis cpu_rtt -25 % at bs4-6 against the same rounds without it
FE_NAME = "zc-stage"
FE_TARGET_SAVED_PCT = 25.0
#: the 5090 last in more than this share of the layers (GRAPHCLOCK last_host) = the staged share made it the bottleneck -> HARM
FE_HARM_LAST_HOST_FRAC = 0.25
#: review Z-3: the 3080s' peer_wait p50 with staging more than this above the windows without staging = harm to the uplink neighbours
FE_HARM_PEER_WAIT_MS = 0.3


def _stage_effect_register(zc) -> bool:
    """Register FEATURE-EFFECT zc-stage once (idempotent). metric = cpu_rtt_ms per sampled replay; ref = the same replay with the door
    computing the staged rows too (cpu_rtt + staged rows x the door's fitted price -- a model reference; the boot-to-boot A/B with
    FLLIPER_FORMHP_ZC_STAGE=0 is the evaluator's); physics = L x min_k max((m - k) x bytes / DRAM 45 GB/s, k x bytes / uplink)."""
    try:
        from flliper.srt import feature_effect as fe
    except Exception:  # noqa: BLE001
        return False
    L = int(zc.L)
    E = int(zc.model.expert_bytes)

    def physics_fn(f, _win_s):
        m = fe.pct(f.samples.get("door_m", []), 0.5)
        return stage_physics_ms(m, L, E, float(zc.model.uplink_gbps)), "L_x_min_k_max((m-k)xbytes/DRAM45GBps,kxbytes/uplink)"

    def verdict_fn(f, win_s):
        p = lambda k, q=0.5: fe.pct(f.samples.get(k, []), q)  # noqa: E731
        rtt, ref = p("metric"), p("ref")
        k_mean, last_host = p("k_mean"), p("last_host")
        f.hyp.target = ref * (1.0 - FE_TARGET_SAVED_PCT / 100.0) if ref > 0 else 0.0
        saved = 100.0 * (1.0 - rtt / ref) if ref > 0 else 0.0
        pw_on = p("pw_on")
        pw_off_win = f.samples.get("pw_off", [])
        pw_ref = fe.pct(pw_off_win, 0.5) if pw_off_win else getattr(zc, "_pw_off_ref", None)
        rows = sorted({int(k[5:]) for k in f.samples if k.startswith("rtt_r")})
        by_rows = ",".join(f"{r}:{fe.fmt(p(f'rtt_r{r}'))}/{fe.fmt(p(f'k_r{r}'))}" for r in rows) or "-"
        extra = (f"saved_pct={fe.fmt(saved)} ref_ms={fe.fmt(ref)} door_wait_ms={fe.fmt(p('door_wait'))} host_zc_ms={fe.fmt(p('host_zc'))} "
                 f"staged_k={fe.fmt(k_mean)} door_m={fe.fmt(p('door_m'))} last_host={fe.fmt(last_host)}/{L} "
                 f"peer_wait_ms_on={fe.fmt(pw_on) if f.samples.get('pw_on') else '-'} "
                 f"peer_wait_ms_off={'-' if pw_ref is None else fe.fmt(pw_ref)} n_on={len(f.samples.get('pw_on', []))} "
                 f"n_off={len(pw_off_win)} swap_link_mbps={fe.fmt(p('swap_mbps')) if f.samples.get('swap_mbps') else '-'} "
                 f"swap_down_share={fe.fmt(p('swap_down'))} "
                 f"by_rows=rows:cpu_rtt_ms/staged_k={by_rows}")
        phys, _src = fe.physics_of(f, win_s)
        if last_host > FE_HARM_LAST_HOST_FRAC * L:
            return "HARM", f"the 5090 is the last stage in {fe.fmt(last_host)} of {L} layers (uplink / its own load)", extra
        if f.samples.get("pw_on") and pw_ref is not None and pw_on - float(pw_ref) > FE_HARM_PEER_WAIT_MS:
            return "HARM", (f"peer_wait p50 {fe.fmt(pw_on)} ms with staging vs {fe.fmt(float(pw_ref))} ms without "
                            f"(> +{FE_HARM_PEER_WAIT_MS} ms: the 3080s lose uplink)"), extra
        if k_mean <= 0.0:
            return "NO_EFFECT", "no window staged (the cost rows found no gain or no valid door row)", extra
        if saved >= FE_TARGET_SAVED_PCT:
            return "OK", f"cpu_rtt {fe.fmt(saved)}% below its door-only reference", extra
        if phys is not None and rtt <= phys * (1.0 + fe.AT_PHYSICS_TOL):
            return "AT_PHYSICS", f"cpu_rtt {fe.fmt(rtt)} ms sits at the DRAM/uplink bound {fe.fmt(phys)}", extra
        return "IMPL_GAP", f"cpu_rtt only {fe.fmt(saved)}% below its door-only reference (target {fe.fmt(FE_TARGET_SAVED_PCT)}%)", extra

    fe.register(FE_NAME, "cpu_rtt_ms", 0.0, None,
                cost="shared_uplink_bytes_k_x_2.76MB_per_layer_and_5090_SM_time;_no_scheduler_thread_work_per_round",
                lower_is_better=True, physics_src="see_physics_fn", verdict_fn=verdict_fn, physics_fn=physics_fn)
    return True


def _stage_effect_observe(zc, seg: Dict[str, Any], layers: int) -> None:
    """One GRAPHCLOCK sample into FEATURE-EFFECT zc-stage (never raises into the clock)."""
    try:
        from flliper.srt import feature_effect as fe

        if not fe.on():
            return
        if not getattr(zc, "_fe_reg", False):
            zc._fe_reg = _stage_effect_register(zc)
            if not zc._fe_reg:
                return
        cr = seg.get("cpu_rtt")
        if cr is None:
            return
        rtt_ms = float(cr) / 1e6
        last = zc.stage_last or {}
        k_mean = float(last.get("k_mean", 0.0))
        staged_round = float(last.get("staged_per_round", 0.0))
        cpu_e = float((getattr(zc, "stage_cost", None) or {}).get("cpu_e_us", zc.model.compute_us.get(OWNER_CPU, 76.0)))
        fe.observe(FE_NAME, rtt_ms)
        fe.observe(FE_NAME, rtt_ms + staged_round * cpu_e / 1e3, "ref")
        fe.observe(FE_NAME, k_mean, "k_mean")
        fe.observe(FE_NAME, float(last.get("m_mean", 0.0)), "door_m")
        dw = seg.get("door_wait")
        if dw is not None:
            fe.observe(FE_NAME, float(dw) / 1e6, "door_wait")
        hs = seg.get("hsplit") or {}
        if isinstance(hs, dict) and hs.get("zc") is not None:
            fe.observe(FE_NAME, float(hs["zc"]) / 1e6, "host_zc")
        lt = seg.get("last") or {}
        if isinstance(lt, dict):
            fe.observe(FE_NAME, float(lt.get("host", 0.0)), "last_host")
        # review Z-3: the uplink neighbours -- the 3080s' peer_wait split by whether this sample's rounds staged (word on and rows staged
        # since the last plan) or not (same boot: hold / swap DOWN / no gain / FLLIPER_FORMHP_ZC_STAGE=0 A/B); the reference without
        # staging persists across FEATURE-EFFECT windows (EWMA)
        pw = seg.get("peer_wait")
        if pw is not None:
            pw_ms = float(pw) / 1e6
            staging = bool(zc._stage_word()) and k_mean > 0.0
            fe.observe(FE_NAME, pw_ms, "pw_on" if staging else "pw_off")
            if not staging:
                ref = getattr(zc, "_pw_off_ref", None)
                zc._pw_off_ref = pw_ms if ref is None else ref + 0.125 * (pw_ms - ref)
        fe.observe(FE_NAME, 1.0 if getattr(zc, "_stage_swap_down", False) else 0.0, "swap_down")
        try:  # the swap cascade's link bytes (FORMHP-SWAP totals link_bytes, finished jobs) per second since the last sample
            from flliper.srt.layers.moe import formhp_swap_cascade as _sc

            drv = getattr(_sc, "_INSTALLED", None)
            if drv is not None:
                now_b, now_t = float(drv.totals.get("link_bytes", 0)), time.monotonic()
                prev = getattr(zc, "_swap_prev", None)
                zc._swap_prev = (now_b, now_t)
                if prev is not None and now_t > prev[1]:
                    fe.observe(FE_NAME, (now_b - prev[0]) / (now_t - prev[1]) / 1e6, "swap_mbps")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        rows = int(zc.last_rows or 0)
        if rows > 0:
            fe.observe(FE_NAME, rtt_ms, f"rtt_r{rows}")
            fe.observe(FE_NAME, k_mean, f"k_r{rows}")
        fe.set_active(FE_NAME, 1 if zc.stage else 0)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


#: a mapped row and its device copy are the same bytes through the same kernel; ExLlamaV3's kernels may add partial sums in another order (a
#: tolerance, never bit-identity)
FMT_TOL = 1e-4


class _MappedRows:
    """``__cuda_array_interface__`` over device-mapped host rows (formhp-coldh2d-1031): torch.as_tensor makes a CUDA tensor of it
    without a copy (UVA: the registered host bytes are read over the link by whatever kernel reads the tensor)."""

    def __init__(self, ptr: int, shape, strides):
        self.__cuda_array_interface__ = {"shape": tuple(int(x) for x in shape), "typestr": "|u1", "data": (int(ptr), False),
                                         "strides": tuple(int(x) for x in strides), "version": 3}


def mapped_view(ptr: int, shape, strides, device):
    """A uint8 CUDA tensor over ``ptr`` (a mapped host address) with byte ``strides``; ``device`` names the card."""
    import torch

    return torch.as_tensor(_MappedRows(ptr, shape, strides), device=device)


def _inner_strides(shape) -> Tuple[int, ...]:
    st, acc = [], 1
    for n in reversed([int(x) for x in shape]):
        st.append(acc)
        acc *= n
    return tuple(reversed(st))


def affine_rows(ptrs: Dict[int, int], min_stride: int) -> Tuple[Optional[int], Optional[int], int, List[int]]:
    """formhp-coldh2d-1031: the rows whose address is ``base + (r - r0) * stride`` for the most common row step (>= ``min_stride``):
    (r0 = first such row, its address, stride, rows). A single row is its own stack (stride = min_stride). (None, None, 0, []) =
    none."""
    rows = sorted(r for r, p in ptrs.items() if p)
    if not rows:
        return None, None, 0, []
    if len(rows) == 1:
        return rows[0], int(ptrs[rows[0]]), int(min_stride), rows
    steps: Dict[int, int] = {}
    for a, b in zip(rows, rows[1:]):
        d = int(ptrs[b]) - int(ptrs[a])
        if d > 0 and d % (b - a) == 0:
            st = d // (b - a)
            steps[st] = steps.get(st, 0) + 1
    if not steps:
        return rows[0], int(ptrs[rows[0]]), int(min_stride), rows[:1]
    stride = max(steps, key=lambda k: (steps[k], -k))
    if stride < int(min_stride):
        return rows[0], int(ptrs[rows[0]]), int(min_stride), rows[:1]
    # the largest group of rows on that lattice
    groups: Dict[int, List[int]] = {}
    for r in rows:
        groups.setdefault(int(ptrs[r]) - r * stride, []).append(r)
    base0, good = max(groups.items(), key=lambda kv: len(kv[1]))
    r0 = good[0]
    return r0, base0 + r0 * stride, stride, good


class ZcHost:
    """The 5090's zero-copy share inside the captured verify window (``FormhpGraphWindow.zc``).

    Per layer fixed device tables (their addresses are baked into the captured graph): the device pointer of every CPU row's gu /
    down blob (the pinned arena -- ``cudaHostGetDevicePointer``; a row the driver does not map is never owned), its three scales,
    and the OWNER of the row (0 = the CPU door, 1 = the 5090). The window splits its CPU lookups by the owner table before the door
    request (:meth:`split`), runs the slot kernels after the host tier (:meth:`compute`) and adds the partial into the fp32 total
    (:meth:`add`). The owner table changes only at round boundaries (:meth:`plan`, :meth:`row_rewritten`), always stream-ordered
    before the next replay; a row rewritten while the 5090 owns it goes back to the door AT ONCE (the door has its new bytes)."""

    def __init__(self, cpu_arenas: Dict[int, Sequence], *, device, layers: int, hidden: int, top_k: int, max_rows: int,
                 z_max: int = 16, lib_obj: Optional[ctypes.CDLL] = None, ptr_fn=None, plan_every: int = 32,
                 model: Optional[ZcCostModel] = None, share=None):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.L, self.H, self.k = int(layers), int(hidden), int(top_k)
        self.max_rows = int(max_rows)
        self.z_max = max(1, min(int(z_max), ZC_ZMAX_CAP))
        self.arenas = cpu_arenas
        any_e = next((v[0] for v in cpu_arenas.values() if len(v)), None)
        if any_e is None:
            raise ZcUnavailable("the CPU tier holds no expert")
        # nemochonk-1219 (e1): the rows' own intermediate size (a one-matrix expert's gu is the up rows alone, not [gate; up])
        self.n_ff = int(getattr(any_e, "n_ff", int(any_e.gu.shape[0]) // 2))
        self.R = max(len(v) for v in cpu_arenas.values())
        if self.R > ZC_RMAX:
            raise ZcUnavailable(f"{self.R} CPU rows in a layer exceed the setup kernel's row map ({ZC_RMAX})")
        self.lib = lib_obj
        self.ptr_fn = ptr_fn
        self.plan_every = max(1, int(plan_every))
        # the 5090's load in a layer AFTER the door request: host tier + shared expert (formb84 GRAPHCLOCK host_tier_ms 9.2 / 48 layers;
        # the dense part runs BEFORE the request and does not compete); the CPU: the door's fixed part
        # formhp-zc3-1027: the 3080s take a share once their card self-test wrote READY on the shared board (available follows it)
        self.model = model if model is not None else ZcCostModel(
            base_ms={OWNER_CPU: 0.03, OWNER_HOST: 0.19, **{o: MEASURED_PEER_BASE_MS for o in ZC_PEER_OWNERS}},
            link_gbps={OWNER_HOST: MEASURED_HOST_GBPS, **{o: MEASURED_PEER_GBPS for o in ZC_PEER_OWNERS}},
            uplink_gbps=MEASURED_UPLINK_GBPS,
            available={OWNER_CPU: True, OWNER_HOST: True, **{o: False for o in ZC_PEER_OWNERS}},
            expert_bytes=int(any_e.gu.numel() * any_e.gu.element_size() + any_e.down.numel() * any_e.down.element_size()))   # (was Qwen's 2.76 MB for every model)
        d, L, R = self.device, self.L, self.R
        i64, f32 = torch.int64, torch.float32
        self.tab_gu = torch.zeros((L, R), dtype=i64, device=d)
        self.tab_dn = torch.zeros((L, R), dtype=i64, device=d)
        self.tab_sg = torch.zeros((L, R), dtype=f32, device=d)
        self.tab_su = torch.zeros((L, R), dtype=f32, device=d)
        self.tab_sd = torch.zeros((L, R), dtype=f32, device=d)
        self.owner = torch.zeros((L, R), dtype=torch.int8, device=d)
        pin = self.device.type == "cuda"

        def host(shape, dt):  # page-locked mirrors: the table pushes are non_blocking, never a host stall behind a replay
            try:
                return _gated_pin_if(pin, torch.zeros, shape, dtype=dt, what="formhp_zc.host")
            except Exception:  # noqa: BLE001 -- no pinning (CPU world): plain memory
                return torch.zeros(shape, dtype=dt)

        self._owner_t, self._ptr_t, self._sc_t = host((L, R), torch.int8), host((2, L, R), i64), host((3, L, R), f32)
        self.owner_h, self._ptr_h, self._sc_h = self._owner_t.numpy(), self._ptr_t.numpy(), self._sc_t.numpy()
        self.ok_h = np.zeros((L, R), dtype=bool)
        #: nemochonk-1219 (e27): the rows ON a layer's mapped lattice (a view may cover them) -- every ownable row (``ok_h``) plus the
        #: EMPTY pinned reserve rows (in the shared file, page-locked at boot): never owned until a demotion fills them, but inside the view
        #: from the boot on, so the filled row is ``_on_lattice`` without a new view (the capture baked the view's address)
        self._lat_h = np.zeros((L, R), dtype=bool)
        # formhp-zcstage-1103 (package Z): the rows valid ON THE CARD (pointers / scales pushed; a rewrite clears its element at once, like the
        # owner), the per-layer cost row of the staged share (int32 ns, fixed address, pushed stream-ordered at a plan) and the split
        # kernel's counters (int64 [L, windows / door rows m / staged k / owner rows s], read asynchronously at a plan)
        self.zc_ok = torch.zeros((L, R), dtype=torch.int8, device=d)
        self._zcok_t = host((L, R), torch.int8)
        self.stage_par = torch.zeros((L, STAGE_NPAR), dtype=torch.int32, device=d)
        self._spar_t = host((L, STAGE_NPAR), torch.int32)
        self.stage_par_h = self._spar_t.numpy()
        self.stage_stats = torch.zeros((L, STAGE_NSTAT), dtype=torch.int64, device=d)
        self._sstat_h = host((L, STAGE_NSTAT), torch.int64)
        self._sstat_ev = torch.cuda.Event() if pin else None
        self._sstat_pending = False
        self._sstat_prev = np.zeros((L, STAGE_NSTAT), dtype=np.int64)
        self.stage_last: Dict[str, float] = {}
        self.stage = stage_on()
        self.stage_reason = "" if self.stage else "FLLIPER_FORMHP_ZC_STAGE=0"
        #: armed at the first plan with a MEASURED door fit (FORMHP-TIER-COST): before it the cost rows would be seeds, so nothing stages
        self._stage_measured = False
        self.stage_meas: Dict[str, Optional[float]] = {"gpu_base_us": None, "gpu_e_us": None}
        self._dirty_rows: set = set()
        #: the tables' last push: its end on the card, whether it is just being queued, and the rows another thread rewrote before that end (:meth:`settle_rows`)
        self._push_ev: Any = torch.cuda.Event() if pin else None
        self._pushing = False
        self._late: set = set()
        self.meta = torch.zeros((L, 4 + 4 * ZC_ZMAX_CAP), dtype=torch.int32, device=d)
        n = self.max_rows * self.k
        self.ent_slot = torch.zeros(n, dtype=torch.int32, device=d)
        _alloc_workspaces(self, n, d)
        # formhp-zc-1027 stage C2 (formb95 765351ffe: TP0 malloc 3 -> 134 GB in one minute, the host swapped): every host-side buffer
        # of the plan path is allocated HERE, once -- the plan / snapshot path reuses them (test: no allocation over N plans)
        self._touch_d = torch.zeros(L, dtype=torch.int32, device=d)   # contiguous device copy of meta[:, 0]
        self._touch_h = host((L,), torch.int32)                        # page-locked when on a card
        self._touch_ev = torch.cuda.Event() if pin else None
        self._touch_pending = False
        self._touch_ewma = np.zeros(L, dtype=np.float64)
        self._touch_seen = False
        self._rss0 = _rss_bytes()
        # formhp-decregress-1027: the named regions' resident bytes at attach -- the brake judges RSS growth NET of their growth
        self._reg0 = _regions_resident_bytes()
        self._net_at: Optional[float] = None
        self.net_mib: Optional[float] = None

        # formhp-zc3-1027: the shared board (formhp_peer_cold.ColdShare, the CPU arena itself + the zc section) -- None = 5090 only
        self.share = share
        self.peer_ok = np.zeros((L, R), dtype=bool)  # rows inside the shared file (a 3080 maps them), known once the host published
        self._peer_ok_ready = False
        self._sel = 0  # the owner table of the board in force (ring entries carry it)
        self.split_captured = False  # set by the captured window's code (formhp_graph_window.run)
        self.announced = 0
        self.enabled = True
        self.reason = ""
        self.rounds = 0
        self.stats = {"plans": 0, "owned": 0, "rewritten": 0, "unmapped": 0}
        self.last_counts: List[Dict[int, int]] = []
        self.last_finish: List[Dict[int, float]] = []
        self.last_rows = 0
        # formhp-zcpeer-back-1028: the seeds a measured base ages back to, and the measured door binding (GRAPHCLOCK door_binds / L)
        self._seed_base = dict(self.model.base_ms)
        self.door_bind_frac: Optional[float] = None
        self.probes = 0
        for l, rows in cpu_arenas.items():
            for r, e in enumerate(rows):
                self._read_row(int(l), r, e)
        #: formhp-coldh2d-1031: a format without a ggml block word computes through its own kernel over mapped strided views
        self.fmt_path = int(getattr(self, "wfmt", ZC_WFMT_NVFP4)) < 0
        self._views: Dict[int, Tuple[Any, Any, int, int, int, int, int]] = {}
        self._part: Dict[int, Any] = {}
        self.view_fn = mapped_view
        #: formhp-peerzc-1031: a view is only built over memory the driver can address from a kernel (Triton checks it at launch)
        self.visible_fn = device_visible if self.device.type == "cuda" else None
        if self.fmt_path:
            self._build_views()
            self._fmt_stage_make()
        self._fill_stage_rows(None)
        self._push_tables()
        self._stage_selftest()

    # -- formhp-coldh2d-1031: the format path -------------------------------------------------------------------------------
    def _build_views(self) -> None:
        """Per layer: the rows whose gu AND down addresses lie on one lattice each (base + (r - r0) * stride) get a mapped strided view
        (slot = r - r0); every other row is never owned (ok False, named in stats["off_lattice"]).

        nemochonk-1219 (e27): the lattice is taken over the ownable rows (``ok_h``) AND the empty pinned reserve rows of the shared file
        (``_lat_h``) -- so a layer whose rows are all still empty (the CPU tier empty at boot, the ladder demotes later) gets its view at
        the boot, and a row the ladder fills later is on it."""
        self.stats.setdefault("off_lattice", 0)
        lat = self._lat_h
        for l, rows in self.arenas.items():
            l = int(l)
            okr = [r for r in range(len(rows)) if self.ok_h[l, r] or lat[l, r]]
            if not okr:
                continue
            e0 = rows[okr[0]]
            gsh, dsh = tuple(e0.gu.shape), tuple(e0.down.shape)
            gb, db = int(e0.gu.numel()), int(e0.down.numel())
            rg0, pg, sg_, good_g = affine_rows({r: int(self._ptr_h[0, l, r]) for r in okr}, gb)
            rd0, pd, sd_, good_d = affine_rows({r: int(self._ptr_h[1, l, r]) for r in okr}, db)
            good = sorted(set(good_g) & set(good_d)
                          & {r for r in okr if tuple(rows[r].gu.shape) == gsh and tuple(rows[r].down.shape) == dsh})
            for r in okr:
                if r not in good:
                    self.ok_h[l, r] = False
                    lat[l, r] = False
                    self.stats["off_lattice"] += 1
            if not good:
                continue
            r0 = good[0]
            gp0 = pg + (r0 - rg0) * sg_
            dp0 = pd + (r0 - rd0) * sd_
            n = good[-1] - r0 + 1
            if self.visible_fn is not None:
                # formhp-peerzc-1031 (AWQ boot 31.10.: "FORMHP-ZC format path OFF (ValueError: Pointer argument (at 1) cannot be
                # accessed from Triton (cpu tensor?))" -- the arena was not page-locked yet): never a view the driver does not know
                vis = [self.visible_fn(gp0), self.visible_fn(dp0)]
                if not all(v[0] for v in vis):
                    for r in good:
                        self.ok_h[l, r] = False
                        lat[l, r] = False
                    self.stats["unregistered"] = self.stats.get("unregistered", 0) + len(good)
                    self.stats["unregistered_why"] = next(v[1] for v in vis if not v[0])
                    continue
            gv = self.view_fn(gp0, (n,) + gsh, (sg_,) + _inner_strides(gsh), self.device)
            dv = self.view_fn(dp0, (n,) + dsh, (sd_,) + _inner_strides(dsh), self.device)
            self._views[l] = (gv, dv, r0, gp0, sg_, dp0, sd_)

    def _on_lattice(self, l: int, r: int) -> bool:
        v = self._views.get(int(l))
        if v is None:
            return False
        _gv, _dv, r0, gp0, sg_, dp0, sd_ = v
        n = int(_gv.shape[0])
        return (r0 <= r < r0 + n and int(self._ptr_h[0, l, r]) == gp0 + (r - r0) * sg_
                and int(self._ptr_h[1, l, r]) == dp0 + (r - r0) * sd_)

    # -- rows ---------------------------------------------------------------------------------------------------------
    def _dev_ptr(self, host_ptr: int) -> int:
        if self.ptr_fn is not None:
            return int(self.ptr_fn(int(host_ptr)))
        return int(self.lib.formhp_zc_device_pointer(ctypes.c_void_p(int(host_ptr))))

    def _read_row(self, l: int, r: int, e) -> None:
        """Host mirror of row ``r`` of layer ``l``: device pointers (0 = the driver does not map it: never owned) and scales."""
        if getattr(e, "_reserve", False) and not getattr(e, "_filled", True):
            self.ok_h[l, r] = False
            if not getattr(e, "_reserve_pin", False):
                self._lat_h[l, r] = False
                return
            # nemochonk-1219 (e27): an EMPTY pinned reserve row (in the shared file, page-locked at boot) -- its pointers and scales for
            # the layer's lattice, never owned before a demotion fills it (``row_rewritten`` re-reads it then, from the normal path below)
            gp, dp = self._dev_ptr(e.gu.data_ptr()), self._dev_ptr(e.down.data_ptr())
            self._ptr_h[0, l, r], self._ptr_h[1, l, r] = gp, dp
            self._sc_h[0, l, r], self._sc_h[1, l, r], self._sc_h[2, l, r] = float(e.sg), float(e.su), float(e.sd)
            self._lat_h[l, r] = gp != 0 and dp != 0
            e._zc_lr = (l, r)
            return
        gp, dp = self._dev_ptr(e.gu.data_ptr()), self._dev_ptr(e.down.data_ptr())
        self._ptr_h[0, l, r], self._ptr_h[1, l, r] = gp, dp
        self._sc_h[0, l, r], self._sc_h[1, l, r], self._sc_h[2, l, r] = float(e.sg), float(e.su), float(e.sd)
        self.ok_h[l, r] = gp != 0 and dp != 0
        self._lat_h[l, r] = self.ok_h[l, r]
        if self.ok_h[l, r] and getattr(self, "fmt_path", False) and getattr(self, "_views", None) is not None and not self._on_lattice(l, r):
            self.ok_h[l, r] = False  # formhp-coldh2d-1031: a re-read row off its layer's mapped lattice is never owned
        e._zc_lr = (l, r)

    def _ask_owners(self) -> None:
        """FORMHP-RAM-SEATS: ahead of a table that gives a partner experts in host RAM the 5090's put learns to ask that partner in every layer with such a lookup (formhp_graph_ops.ask_ram_seats). On the same
        stream, so the round that runs on the table finds the word. Raises where that cannot be said: the table does not go out."""
        seats = sum(1 << s for s in range(ZC_OWNER_SEATS) if bool((self.owner_h == owner_of_seat(s)).any()))
        if seats:
            from flliper.srt.layers.moe import formhp_graph_ops as _go

            _go.ask_ram_seats(seats, stream=int(self.torch.cuda.current_stream(self.device).cuda_stream) if self.device.type == "cuda" else 0)

    def _can_ask_owners(self) -> bool:
        """Once: does the exchange of this build ask a partner for experts in host RAM? If not, no plan gives a partner one."""
        ok = self.__dict__.get("_asks")
        if ok is None:
            try:
                from flliper.srt.layers.moe import formhp_graph_ops as _go

                ok = self.device.type != "cuda" or bool(_go.can_ask_ram_seats())
            except Exception as exc:  # noqa: BLE001 -- named; the partners get no share
                ok = False
                logger.error("%s the exchange kernels could not be asked for FORMHP-RAM-SEATS (%s: %s)", MARK, type(exc).__name__, exc)
            self._asks = ok
            if not ok:
                logger.error("%s the exchange kernels cannot ask a partner for experts in host RAM (FORMHP-RAM-SEATS): the partners get none, the processor and the 5090 keep them", MARK)
        return bool(ok)

    def _push_tables(self) -> None:
        """Stream-ordered (the replays' stream) non_blocking copies from the page-locked mirrors: the next replay reads the new tables,
        the one in flight still reads the old ones (the mirrors are not touched again before the next plan)."""
        nb = self.device.type == "cuda"
        self._ask_owners()
        self._pushing = True
        self.tab_gu.copy_(self._ptr_t[0], non_blocking=nb)
        self.tab_dn.copy_(self._ptr_t[1], non_blocking=nb)
        self.tab_sg.copy_(self._sc_t[0], non_blocking=nb)
        self.tab_su.copy_(self._sc_t[1], non_blocking=nb)
        self.tab_sd.copy_(self._sc_t[2], non_blocking=nb)
        self.owner.copy_(self._owner_t, non_blocking=nb)
        # formhp-zcstage-1103: the card validity rows and the cost rows ride the same stream-ordered push (the replay in flight still reads
        # the old ones; the mirrors are not touched again before the next plan)
        self._zcok_t.numpy()[:] = self.ok_h
        self.zc_ok.copy_(self._zcok_t, non_blocking=nb)
        self.stage_par.copy_(self._spar_t, non_blocking=nb)
        if self._push_ev is not None:
            self._push_ev.record(self.torch.cuda.current_stream(self.device))
        self._pushing = False

    def _push_on_its_way(self) -> bool:
        ev = self._push_ev
        return self._pushing or (ev is not None and not ev.query())

    def settle_rows(self) -> int:
        """In front of a round, on a stream behind the scheduler's: what another thread rewrote while a push of the tables was still on its way is the door's, whatever that push brought. A push stands behind
        the pass that is on the card, up to a second; a standby copy is taken over on a stream of its own, at once (``RoomRamCopy.side_adopt``) -- then the push arrived and said the row holds the expert of
        before, with his scales, and the 5090 computed the new one with them until the next plan. (Only ever taken away here: what a plan has given since comes with its own push.) -> the rows (as a rule none)"""
        rows = list(self._late)
        self._late.difference_update(rows)
        for l, r in rows:
            if not self._zcok_t[l, r]:
                self.zc_ok[l, r].fill_(0)
            if self.owner_h[l, r] == OWNER_CPU:
                self.owner[l, r].fill_(OWNER_CPU)
        return len(rows)

    def row_rewritten(self, l: int, r: int, e) -> None:
        """``HostSwapStore.write`` (round boundary): the row holds another expert now. If the 5090 owned it, the door takes it back AT
        ONCE (one element, stream-ordered before the next replay; the door registered the new bytes); the tables refresh at the
        next plan."""
        l, r = int(l), int(r)
        if not (0 <= l < self.L and 0 <= r < self.R):
            return
        self.stats["rewritten"] += 1
        # §39: a REAL device fill -- ``t[l, r] = v`` on a CUDA tensor was a pageable H2D of a CPU scalar plus a stream sync per element (230do
        # py-spy: formhp-round-side ``row_rewritten -> THPVariable_setitem -> copy_kernel_cuda -> cudaStreamSynchronize``), up to two per
        # rewritten row on the swap commit / the room adopt; the fill goes to the same stream, the host fence comes once per batch (_dev_fill)
        if self.owner_h[l, r] != OWNER_CPU:
            self.owner_h[l, r] = OWNER_CPU
            _dev_fill(self.owner, l, r, OWNER_CPU)  # stream-ordered before the next replay
            self._owned_lost = getattr(self, "_owned_lost", 0) + 1
        self.ok_h[l, r] = False  # its pointers / scales are read again before the 5090 may own it again
        self._zcok_t[l, r] = 0   # .. and in the mirror, which a push that is still on its way copies when the card gets there
        _dev_fill(self.zc_ok, l, r, 0)  # formhp-zcstage-1103: never staged on stale scales (stream-ordered before the next replay)
        if self._push_on_its_way():
            self._late.add((l, r))   # (it may have read the mirror already)
        self._dirty_rows.add((l, r))
        e._zc_lr = (l, r)
        sh = self.share
        if sh is not None and l < sh.L and r < sh.R:
            # formhp-zc3-1027: the swap writes at the round boundary, fenced behind the last replay (every card is done with the round):
            # BOTH owner tables give the row back to the door from the next round on, and its new scales are on the board
            sh.zc_owner[:, l, r] = OWNER_CPU
            sh.zc_scale[:, l, r] = (float(e.sg), float(e.su), float(e.sd))

    # -- the window -----------------------------------------------------------------------------------------------------
    def split(self, layer: int, cpu_slots):
        """(door_slots, zc_slots): the CPU lookups the 5090 owns leave the door request (-1) and form the ZC slots. On the card ONE
        kernel (formhp_zc_slot_split) that also counts the ZC slots into meta[2] -- 0 makes every later kernel of the call an early
        exit (formb94: bs1 span 18.2 -> 20.0 ms with nothing owned)."""
        t = self.torch
        if self.stage:
            return self._split_stage(int(layer), cpu_slots)
        if self.lib is not None and cpu_slots.is_cuda:
            cs = cpu_slots.to(t.int32).contiguous()
            door, mine = t.empty_like(cs), t.empty_like(cs)
            l = int(layer)
            rc = _slot_lib(self.lib).formhp_zc_slot_split(
                cs.data_ptr(), self.owner[l].data_ptr(), door.data_ptr(), mine.data_ptr(), int(cs.numel()), self.R,
                self.meta[l].data_ptr(), ctypes.c_void_p(t.cuda.current_stream(self.device).cuda_stream))
            if rc != 0:
                raise ZcUnavailable(f"formhp_zc_slot_split rc={rc} (layer {layer})")
            return door, mine
        own = self.owner[int(layer)]
        valid = (cpu_slots >= 0) & (cpu_slots < self.R)
        o = t.where(valid, own[cpu_slots.clamp(0, self.R - 1).long()].to(t.int32), t.zeros_like(cpu_slots, dtype=t.int32))
        neg = t.full_like(cpu_slots, -1)
        # formhp-zc3-1027 (= zc_split_kernel): a row any GPU owns leaves the door request; the 5090 computes its own (owner 1)
        return t.where(o != OWNER_CPU, neg, cpu_slots).contiguous(), t.where(o == OWNER_HOST, cpu_slots, neg).contiguous()

    # -- formhp-zcstage-1103 (package Z): the staged share ------------------------------------------------------------------
    def _split_stage(self, l: int, cpu_slots):
        """:meth:`split` plus the window's staged share (``zc_split_stage_kernel`` / :func:`split_stage_reference`): k of the door's m
        distinct rows (most lookups first) leave the door for the 5090, k from the layer's cost row -- all on the card, inside the captured
        window (the cost row and the validity row are fixed addresses; no host decision per round)."""
        t = self.torch
        if self.lib is not None and cpu_slots.is_cuda:
            cs = cpu_slots.to(t.int32).contiguous()
            door, mine = t.empty_like(cs), t.empty_like(cs)
            rc = _slot_lib(self.lib).formhp_zc_slot_split_stage(
                cs.data_ptr(), self.owner[l].data_ptr(), self.zc_ok[l].data_ptr(), self.stage_par[l].data_ptr(), door.data_ptr(),
                mine.data_ptr(), int(cs.numel()), self.R, int(self.z_max), self.meta[l].data_ptr(), self.stage_stats[l].data_ptr(),
                ctypes.c_void_p(t.cuda.current_stream(self.device).cuda_stream))
            if rc != 0:
                raise ZcUnavailable(f"formhp_zc_slot_split_stage rc={rc} (layer {l})")
            return door, mine
        door, zc, n_mine, k, m, s = split_stage_reference(cpu_slots.cpu().numpy(), self.owner[l].cpu().numpy(), self.zc_ok[l].cpu().numpy(),
                                                          self.stage_par[l].cpu().numpy(), self.R, self.z_max)
        self.meta[l, 2] = int(n_mine)   # as the kernel: ZC slots, staged rows
        self.meta[l, 3] = int(k)
        if int(self.stage_par_h[l][P_ON]) > 0 and int(self.stage_par[l, P_ON]) > 0:  # the kernel counts staging windows only (Z-2)
            st = self.stage_stats[l]
            st += t.tensor([1, m, k, s], dtype=t.int64, device=st.device)
        dev = cpu_slots.device
        return t.from_numpy(door).to(dev), t.from_numpy(zc).to(dev)

    def _fill_stage_rows(self, peer_rows: Optional[Sequence[int]]) -> None:
        """The per-layer cost rows (host mirror; pushed by :meth:`_push_tables`). Door: the door's fitted fixed + per-expert time
        (FORMHP-TIER-COST, ``plan(door=...)``). 5090: its own measured load per layer (GRAPHCLOCK host_tier minus its ZC part, else the
        seed) and its measured ZC time per expert (GRAPHCLOCK host_zc / the split kernel's computed rows), never below the physics of the
        host link (bytes / 24.7 GB/s measured alone). Shared uplink: the 3080s' planned zero-copy rows of the layer (``peer_rows``) occupy
        it for rows x bytes / uplink, the 5090's own rows cost bytes / uplink there each (formb144: the uplink is the shared limit)."""
        md = self.model
        E = float(md.expert_bytes)
        cpu_fix = float(md.base_ms.get(OWNER_CPU, 0.03)) * 1e3
        cpu_e = float(md.compute_us.get(OWNER_CPU, 76.0))
        gb = self.stage_meas.get("gpu_base_us")
        gpu_base = float(gb) if gb is not None else float(getattr(self, "_seed_base", md.base_ms).get(OWNER_HOST, 0.19)) * 1e3
        link_phys = E / (max(1e-3, float(md.link_gbps.get(OWNER_HOST, MEASURED_HOST_GBPS))) * 1e3) + float(md.compute_us.get(OWNER_HOST, 4.0))
        ge = self.stage_meas.get("gpu_e_us")
        gpu_e = max(link_phys, float(ge)) if ge is not None else link_phys
        up_e = E / (max(1e-3, float(md.uplink_gbps)) * 1e3)
        gain = float(max(0, _env_int("FLLIPER_FORMHP_ZC_STAGE_MIN_GAIN_US", 20)))
        # one row for every layer, then the layer's own uplink column (no Python loop over the layers: this runs on the scheduler thread)
        self.stage_par_h[:] = stage_cost_row(cpu_fix_us=cpu_fix, cpu_e_us=cpu_e, gpu_base_us=gpu_base, gpu_e_us=gpu_e, other_up_us=0.0,
                                             up_e_us=up_e, min_gain_us=gain, on=self._stage_word())
        if peer_rows is not None:
            pr = np.zeros(self.L, dtype=np.float64)
            n = min(self.L, len(peer_rows))
            pr[:n] = np.asarray(peer_rows[:n], dtype=np.float64)
            self.stage_par_h[:, P_OTHER_UP] = np.rint(np.clip(pr * up_e, 0.0, 1e6) * 1e3).astype(np.int32)
        self.stage_cost = {"cpu_fix_us": cpu_fix, "cpu_e_us": cpu_e, "gpu_base_us": gpu_base, "gpu_e_us": gpu_e, "up_e_us": up_e,
                           "peer_rows": int(sum(peer_rows)) if peer_rows is not None else 0}

    def stage_sync(self) -> bool:
        """Round boundary: the swap cascade's DOWN staging pauses the staged share (below); one device fill of the cost rows' ON word only
        when the state changes (no host decision per window, nothing per round but this check). Returns whether the word is ON.
        (The placement generation hold that used to switch it off with the flips is removed)"""
        # review Z-3 (pz-review-1104): while the swap cascade stages DOWN (host -> 3080 over the same switch uplink, with a read-back per
        # expert) the staged share pauses -- the existing swap state, one attribute read per round
        down = False
        try:
            from flliper.srt.layers.moe import formhp_swap_cascade as _sc

            drv = getattr(_sc, "_INSTALLED", None)
            down = drv is not None and getattr(drv, "state", None) == getattr(drv, "STAGING_DOWN", "staging_down")
        except Exception:  # noqa: BLE001 -- no cascade = no swap traffic
            down = False
        self._stage_swap_down = bool(down)
        self.stage_rounds = getattr(self, "stage_rounds", 0) + 1
        self.stage_rounds_down = getattr(self, "stage_rounds_down", 0) + (1 if down else 0)
        w = 1 if self._stage_word() else 0
        if int(self.stage_par_h[0, P_ON]) != w:
            self.stage_par_h[:, P_ON] = w
            self.stage_par[:, P_ON] = w  # a device fill, stream-ordered before the next replay (only when the word changes)
        return bool(w)

    def _stage_word(self) -> bool:
        """The cost rows' ON word: switch on, self-tests passed, armed by a measured door fit, no swap DOWN staging."""
        return bool(self.stage and self.live[2] and self._stage_measured and not getattr(self, "_stage_swap_down", False))

    #: what the switches of a running server leave on: a card's share at all, the 3080s', the 5090's staged one (:meth:`follow_switches`)
    live = (True, True, True)

    def follow_switches(self) -> bool:
        """Every tick: ``FLLIPER_FORMHP_ZC``, ``.._ZC_PEERS`` and ``.._ZC_STAGE`` as the switch file has them now (``formhp_pf2b_switches``). Off = no plan gives the cards a row, the CPU door computes
        them; the recorded rounds stay as they are, they read the tables. -> True: a switch moved, the plan is due at once. A path the boot left out has nothing to turn on."""
        on = _env_on("FLLIPER_FORMHP_ZC", True)
        now = (on, on and _env_on("FLLIPER_FORMHP_ZC_PEERS", True), on and _env_on("FLLIPER_FORMHP_ZC_STAGE", True))
        if now == self.live:
            return False
        self.live = now
        return True

    def stage_snapshot(self) -> Optional[Dict[str, float]]:
        """The split kernel's counters since the previous landed copy (asynchronous like :meth:`touched_snapshot`: no sync, no
        allocation). Returns {windows, m_mean, k_mean, s_mean, staged_per_round} or None until a copy landed."""
        t = self.torch
        landed = self._sstat_ev.query() if self._sstat_ev is not None else True
        out = None
        if self._sstat_pending and landed:
            cur = self._sstat_h.numpy().sum(axis=0)
            prev = self._sstat_prev.sum(axis=0)
            d = cur - prev
            self._sstat_prev[:] = self._sstat_h.numpy()
            w = int(d[0])
            if w > 0:
                out = {"windows": float(w), "m_mean": float(d[1]) / w, "k_mean": float(d[2]) / w, "s_mean": float(d[3]) / w,
                       "staged_per_round": float(d[2]) * self.L / w}
                self.stage_last = out
            self._sstat_pending = False
        if not self._sstat_pending:
            if self._sstat_ev is not None:
                self._sstat_h.copy_(self.stage_stats, non_blocking=True)
                self._sstat_ev.record(t.cuda.current_stream(self.device))
            else:
                self._sstat_h.copy_(self.stage_stats)
            self._sstat_pending = True
        return out

    def stage_observe(self, seg: Dict[str, Any], layers: int) -> None:
        """One GRAPHCLOCK sample -> the 5090's measured load and ZC time per row (the next plan's cost rows) and FEATURE-EFFECT zc-stage
        (cpu_rtt / door_wait / host_zc per replay, by window rows)."""
        if not self.stage or layers <= 0:
            return
        ht = seg.get("host_tier")
        hs = seg.get("hsplit") or {}
        zc_ns = hs.get("zc") if isinstance(hs, dict) else None
        last = self.stage_last or {}
        items = float(last.get("k_mean", 0.0)) + float(last.get("s_mean", 0.0))
        a = float(self.model.alpha)
        if ht is not None and float(ht) > 0:
            base = (float(ht) - float(zc_ns or 0.0)) / layers / 1e3   # ns over the window -> us per layer, without the ZC part
            gb = self.stage_meas.get("gpu_base_us")
            self.stage_meas["gpu_base_us"] = base if gb is None else gb + a * (base - gb)
        if zc_ns is not None and items >= 0.25 and not getattr(self, "beside", False):         # (beside its own experts the share has no clock of its own: the price stays what it was)
            pe = float(zc_ns) / layers / 1e3 / items
            ge = self.stage_meas.get("gpu_e_us")
            self.stage_meas["gpu_e_us"] = pe if ge is None else ge + a * (pe - ge)
        _stage_effect_observe(self, seg, layers)

    def _stage_selftest(self) -> None:
        """Boot self-test of the staged share in the real path (this card's library kernel against :func:`split_stage_reference`):
        windows of 1 / 8 / 48 rows x k with owner rows, 3080 rows, invalid rows, the workspace cap and cost rows that stage 0 / some /
        all. A mismatch, a missing symbol or an error turns it off BY NAME (the owner-table split stays). One line either way."""
        if not self.stage:
            logger.info("%s off (%s): the door keeps every CPU row the owner table does not give a GPU", STAGE_MARK, self.stage_reason)
            return
        t = self.torch
        if self.lib is None or self.device.type != "cuda":
            logger.info("%s on (host twin, no card library)", STAGE_MARK)
            return
        why, cases = "", 0
        try:
            L = _slot_lib(self.lib)
            if getattr(L, "formhp_zc_slot_split_stage", None) is None:
                raise ZcUnavailable("the library has no formhp_zc_slot_split_stage (built from an older source)")
            abi = (ctypes.c_int32 * 3)()
            if L.formhp_zc_stage_abi(abi, 3) != 3 or tuple(abi) != (STAGE_NPAR, STAGE_NSTAT, STAGE_CAND):
                raise ZcUnavailable(f"stage ABI drift: library {tuple(abi)} python {(STAGE_NPAR, STAGE_NSTAT, STAGE_CAND)}")
            rng = np.random.default_rng(1103)
            R = int(self.R)
            meta = t.zeros(4 + 4 * ZC_ZMAX_CAP, dtype=t.int32, device=self.device)
            stats = t.zeros(STAGE_NSTAT, dtype=t.int64, device=self.device)
            pars = [stage_cost_row(cpu_fix_us=64, cpu_e_us=80, gpu_base_us=120, gpu_e_us=116, other_up_us=0, up_e_us=104, min_gain_us=0),
                    stage_cost_row(cpu_fix_us=64, cpu_e_us=80, gpu_base_us=120, gpu_e_us=116, other_up_us=208, up_e_us=104, min_gain_us=20),
                    stage_cost_row(cpu_fix_us=100, cpu_e_us=900, gpu_base_us=0, gpu_e_us=1, other_up_us=0, up_e_us=1, min_gain_us=0),
                    stage_cost_row(cpu_fix_us=64, cpu_e_us=80, gpu_base_us=900, gpu_e_us=116, other_up_us=0, up_e_us=104, min_gain_us=0),
                    stage_cost_row(cpu_fix_us=100, cpu_e_us=900, gpu_base_us=0, gpu_e_us=1, other_up_us=0, up_e_us=1, min_gain_us=0,
                                   on=False)]   # review Z-2: the one-pass owner split of the OFF word
            for rows in (1, 8, 48):
                for mode, par in enumerate(pars):
                    T = min(rows, self.max_rows)
                    hot = rng.integers(0, max(1, min(R, 12)), size=(T, self.k))
                    cold = rng.integers(-1, R, size=(T, self.k))
                    cs = np.where(rng.random((T, self.k)) < 0.6, hot, cold).astype(np.int32)
                    own = np.zeros(R, dtype=np.int8)
                    pick = rng.integers(0, R, size=max(1, R // 8))
                    own[pick] = rng.integers(0, 4, size=pick.size).astype(np.int8)
                    ok = (rng.random(R) < (0.9 if mode != 1 else 0.4)).astype(np.int8)
                    zm = (int(self.z_max), 2, ZC_ZMAX_CAP, int(self.z_max), ZC_ZMAX_CAP)[mode]
                    d_cs, d_own, d_ok = (t.from_numpy(x).to(self.device) for x in (cs, own, ok))
                    d_par = t.from_numpy(par).to(self.device)
                    door, mine = t.empty_like(d_cs), t.empty_like(d_cs)
                    meta.zero_()
                    stats.zero_()
                    rc = L.formhp_zc_slot_split_stage(d_cs.data_ptr(), d_own.data_ptr(), d_ok.data_ptr(), d_par.data_ptr(), door.data_ptr(),
                                                      mine.data_ptr(), int(d_cs.numel()), R, zm, meta.data_ptr(), stats.data_ptr(),
                                                      ctypes.c_void_p(t.cuda.current_stream(self.device).cuda_stream))
                    if rc != 0:
                        raise ZcUnavailable(f"rc={rc}")
                    t.cuda.current_stream(self.device).synchronize()
                    r_door, r_zc, r_n, r_k, r_m, r_s = split_stage_reference(cs, own, ok, par, R, zm)
                    mt, sv = meta.cpu().numpy(), stats.cpu().numpy()
                    if not (np.array_equal(door.cpu().numpy(), r_door) and np.array_equal(mine.cpu().numpy(), r_zc)
                            and int(mt[2]) == r_n and int(mt[3]) == r_k
                            and tuple(int(x) for x in sv) == ((1, r_m, r_k, r_s) if int(par[P_ON]) > 0 else (0, 0, 0, 0))):
                        raise ZcUnavailable(f"mismatch at rows={T} mode={mode} (kernel n={int(mt[2])}/k={int(mt[3])}/stats={tuple(sv)}, "
                                            f"reference n={r_n}/k={r_k}/m={r_m}/s={r_s})")
                    cases += 1
            self.stage_kernel_us = self._stage_kernel_clock(L)
        except Exception as e:  # noqa: BLE001 -- named; the owner-table split stays
            why = f"{type(e).__name__}: {e}"
        if why:
            self.stage = False
            self.stage_reason = f"self-test failed: {why}"
            self._fill_stage_rows(None)
            self._push_tables()
            logger.warning("%s self-test FAILED -> OFF (%s); the owner-table split stays", STAGE_MARK, why)
            return
        c = getattr(self, "stage_cost", {})
        ku = getattr(self, "stage_kernel_us", None) or {}
        kus = " ".join(f"{k}={v:.2f}" for k, v in ku.items() if k != "rows") or "-"
        logger.info("%s self-test PASSED (%d cases, rows 1/8/48 x owner / 3080 / invalid rows / workspace cap / cost rows staging none..all / "
                    "off word) -> ON: per decode window k of the door's m distinct CPU misses go to the 5090 zero-copy (Basalt staged share), "
                    "k from the layer's cost row (seeds until the first plan with a measured door fit arms it): door %.0f+%.0f us/expert, 5090 "
                    "base %.0f us + %.0f us/expert, uplink %.0f us/expert, min gain %d us; off inside a placement hold and while the swap "
                    "stages DOWN; split kernel us/launch at %d rows: %s (FLLIPER_FORMHP_ZC_STAGE=0 = off)", STAGE_MARK, cases,
                    c.get("cpu_fix_us", 0.0), c.get("cpu_e_us", 0.0), c.get("gpu_base_us", 0.0), c.get("gpu_e_us", 0.0),
                    c.get("up_e_us", 0.0), _env_int("FLLIPER_FORMHP_ZC_STAGE_MIN_GAIN_US", 20), int(ku.get("rows", 0) or 0) if ku else 0, kus)

    def _stage_kernel_clock(self, L, reps: int = 200) -> Dict[str, float]:
        """Review Z-2: the split kernel's time per launch on this card (CUDA events over ``reps`` back-to-back launches, one decode-size
        window of min(48, max_rows) rows x k, ~10 distinct door rows): the old owner split, the staging kernel with the OFF word (the
        one-pass fast path, k = 0) and with a cost row that stages (k > 0). Boot only, once."""
        t = self.torch
        R, d = int(self.R), self.device
        T = min(48, self.max_rows)
        rng = np.random.default_rng(1104)
        cs = rng.integers(0, max(1, min(R, 10)), size=(T, self.k)).astype(np.int32)
        d_cs = t.from_numpy(cs).to(d)
        own = t.zeros(R, dtype=t.int8, device=d)
        ok = t.ones(R, dtype=t.int8, device=d)
        meta = t.zeros(4 + 4 * ZC_ZMAX_CAP, dtype=t.int32, device=d)
        stats = t.zeros(STAGE_NSTAT, dtype=t.int64, device=d)
        door, mine = t.empty_like(d_cs), t.empty_like(d_cs)
        off = t.from_numpy(stage_cost_row(cpu_fix_us=0, cpu_e_us=0, gpu_base_us=0, gpu_e_us=0, other_up_us=0, up_e_us=0, min_gain_us=0,
                                          on=False)).to(d)
        on = t.from_numpy(stage_cost_row(cpu_fix_us=100, cpu_e_us=900, gpu_base_us=0, gpu_e_us=1, other_up_us=0, up_e_us=1,
                                         min_gain_us=0)).to(d)
        st = t.cuda.current_stream(d)
        sp = ctypes.c_void_p(st.cuda_stream)

        def old():
            L.formhp_zc_slot_split(d_cs.data_ptr(), own.data_ptr(), door.data_ptr(), mine.data_ptr(), int(d_cs.numel()), R,
                                   meta.data_ptr(), sp)

        def stage(par):
            return lambda: L.formhp_zc_slot_split_stage(d_cs.data_ptr(), own.data_ptr(), ok.data_ptr(), par.data_ptr(), door.data_ptr(),
                                                        mine.data_ptr(), int(d_cs.numel()), R, int(self.z_max), meta.data_ptr(),
                                                        stats.data_ptr(), sp)

        out: Dict[str, float] = {"rows": float(T)}
        for name, fn in (("old", old), ("k0", stage(off)), ("kpos", stage(on))):
            for _ in range(10):
                fn()
            a, b = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
            a.record(st)
            for _ in range(reps):
                fn()
            b.record(st)
            b.synchronize()
            out[name] = a.elapsed_time(b) * 1e3 / reps
        return out

    def stage_part(self) -> str:
        """The staged share's fields of the FORMHP-ZC line."""
        if not self.stage:
            return f" stage=off({self.stage_reason})"
        s, c = self.stage_last or {}, getattr(self, "stage_cost", {}) or {}
        f = lambda k, d=s: "-" if k not in d else f"{float(d[k]):.2f}"  # noqa: E731
        rd = int(getattr(self, "stage_rounds_down", 0))
        rn = max(1, int(getattr(self, "stage_rounds", 0)))
        return (f" stage=on armed={int(self._stage_measured)} swap_down_rounds={rd}/{rn} windows={int(s.get('windows', 0))} door_m={f('m_mean')} staged_k={f('k_mean')} owned_s={f('s_mean')}"
                f" staged_per_round={f('staged_per_round')} cost_us door={f('cpu_fix_us', c)}+{f('cpu_e_us', c)}/e"
                f" gpu={f('gpu_base_us', c)}+{f('gpu_e_us', c)}/e up={f('up_e_us', c)}/e peer_rows={int(c.get('peer_rows', 0))}")

    def _args(self, layer: int, h_wire, zc_slots, w, total) -> ZcSlotArgs:
        l = int(layer)
        T = int(h_wire.shape[0])
        return ZcSlotArgs(
            x=h_wire.data_ptr(), slots=zc_slots.data_ptr(), w=w.data_ptr(), n_rows=T, k=int(zc_slots.shape[1]), n_embd=self.H,
            n_ff=self.n_ff, n_tab=self.R, z_max=self.z_max, a16=zc_word(self.a16, getattr(self, "wfmt", ZC_WFMT_NVFP4)), pad1=0, tab_gu=self.tab_gu[l].data_ptr(), tab_dn=self.tab_dn[l].data_ptr(),
            tab_sg=self.tab_sg[l].data_ptr(), tab_su=self.tab_su[l].data_ptr(), tab_sd=self.tab_sd[l].data_ptr(),
            meta=self.meta[l].data_ptr(), ent_slot=self.ent_slot.data_ptr(), ws_q=self.ws_q.data_ptr(), ws_dq=self.ws_dq.data_ptr(),
            ws_h=self.ws_h.data_ptr(), ws_hq=self.ws_hq.data_ptr(), ws_hd=self.ws_hd.data_ptr(), ws_y=self.ws_y.data_ptr(),
            total=0 if total is None else total.data_ptr(), ws_xf=self.ws_xf.data_ptr())

    def compute(self, layer: int, h_wire, zc_slots, w) -> None:
        if int(h_wire.shape[0]) > self.max_rows or int(zc_slots.shape[1]) != self.k:
            raise ZcUnavailable(f"window {tuple(zc_slots.shape)} outside the workspace ({self.max_rows} rows x k {self.k})")
        self.last_rows = int(h_wire.shape[0])
        from flliper.srt.expfmt import counters as _fxc   # formhp-expfmt-1030 4/n: one zc kernel run of the boot format

        _fxc.count("zc", self.device)
        if self.fmt_path:
            self._part[int(layer)] = self._fmt_compute(int(layer), h_wire, zc_slots, w)
            return
        L = _slot_lib(self.lib)
        a = self._args(layer, h_wire, zc_slots, w.contiguous(), None)
        rc = L.formhp_zc_slot_compute(ctypes.byref(a), ctypes.c_void_p(self.torch.cuda.current_stream(self.device).cuda_stream))
        if rc != 0:
            raise ZcUnavailable(f"formhp_zc_slot_compute rc={rc} (layer {layer})")

    def _fmt_compute(self, l: int, h_wire, zc_slots, w):
        """formhp-coldh2d-1031: the owned lanes of layer ``l`` through the format's own kernel over the mapped rows -> fp32 [T, H]
        (zero when the layer has no view: no row of it is owned)."""
        t = self.torch
        v = self._views.get(l)
        if v is None:
            return t.zeros((int(h_wire.shape[0]), self.H), dtype=t.float32, device=h_wire.device)
        gv, dv, r0, *_ = v
        s = t.where(zc_slots >= 0, zc_slots - r0, t.full_like(zc_slots, -1)).to(t.int32)
        from flliper.srt import formhp_expert_format as _ef

        n = int(gv.shape[0])
        st = getattr(self, "_fmt_stage", None)   # nemochonk-1219 (e29): the card's stage buffer (None: the rows are read in place)
        kw = {"stage": st} if st is not None else {}
        return _ef.current().ops.zc_row_moe(l, gv, dv, h_wire, s, w, self.tab_sg[l, r0:r0 + n], self.tab_su[l, r0:r0 + n],
                                             self.tab_sd[l, r0:r0 + n], **kw)

    def _fmt_stage_make(self) -> None:
        """nemochonk-1219 (e29): the format path's stage buffer on this card (``grouped_gpu.GroupedStage``: a call's distinct rows copied
        into VRAM once, in wide loads, before they are computed), sized from the views (the largest matrix of a row, the most rows of a
        layer) and the windows (``max_rows`` x top-k lanes), ``z_max`` items -- BOOKED FIRST (ledger hold ``zc format stage``, the
        distributor decides); refused / switched off / a format without it: the rows are read in place as before, named."""
        self._fmt_stage = None
        self._fmt_stage_why = ""
        if not self._views:
            self._fmt_stage_why = "no layer view"
            return
        if not _env_on("FLLIPER_FORMHP_ZC_FMT_STAGE", True):
            self._fmt_stage_why = "FLLIPER_FORMHP_ZC_FMT_STAGE=0"
            logger.info("%s format stage off (%s): the views are read in place", MARK, self._fmt_stage_why)
            return
        try:
            from flliper.srt import formhp_expert_format as _ef
            from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg

            if not getattr(_ef.current().ops, "zc_stage", False):
                self._fmt_stage_why = "the format's zc_row_moe takes no stage"
                return
            _item = getattr(_ef.current().ops, "zc_stage_item", None)      # EXL3: one launch reads the whole expert -- both runs in one item
            item = max((int(_item(gv, dv)) if _item is not None else max(int(gv[0].numel()), int(dv[0].numel()))) for gv, dv, *_ in self._views.values())
            nt = max(int(gv.shape[0]) for gv, *_ in self._views.values())
            n = int(self.max_rows) * int(self.k)
            z = int(self.z_max)
            mib = gg.GroupedStage.need_mib(z, item, nt, n)
            if self.device.type == "cuda":
                from flliper.srt import formhp_vram_ledger as _vl

                if not _vl.has_entry(_vl.EXL3_ZC_ITEM):          # the plan booked it already (EXL3): never twice
                    _vl.hold(FMT_STAGE_HOLD, mib)
            self._fmt_stage = gg.GroupedStage(z, item, nt, n, self.device)
            logger.info("%s format stage ON: %d items x %d B (the largest matrix of a row), <= %d rows a layer, <= %d lanes a call -- "
                        "%.1f MiB booked (ledger hold %r); a call's distinct rows cross the link once, in wide loads (nemochonk-1219 e29)",
                        MARK, z, self._fmt_stage.item_bytes, nt, n, mib, FMT_STAGE_HOLD)
        except Exception as exc:  # noqa: BLE001 -- named: the views are read in place (the path of before)
            self._fmt_stage = None
            self._fmt_stage_why = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("%s format stage off (%s): the views are read in place", MARK, self._fmt_stage_why)

    def add(self, layer: int, h_wire, zc_slots, w, total) -> None:
        if self.fmt_path:
            part = self._part.pop(int(layer), None)
            if part is None:
                part = self._fmt_compute(int(layer), h_wire, zc_slots, w)
            total.add_(part)
            return
        L = _slot_lib(self.lib)
        a = self._args(layer, h_wire, zc_slots, w.contiguous(), total)
        rc = L.formhp_zc_slot_add(ctypes.byref(a), ctypes.c_void_p(self.torch.cuda.current_stream(self.device).cuda_stream))
        if rc != 0:
            raise ZcUnavailable(f"formhp_zc_slot_add rc={rc} (layer {layer})")

    # -- the plan (round boundary) ------------------------------------------------------------------------------------
    def plan(self, heat: np.ndarray, tier_of: np.ndarray, cpu_row: np.ndarray, *, tier_cpu: int, rows: Optional[int] = None,
             door_us_per_expert: Optional[float] = None, door: Optional[Dict[str, float]] = None,
             touched: Optional[np.ndarray] = None) -> int:
        """New owners: per layer the CPU tier's work of a window in experts, the min-max share of the 5090 (:func:`plan_owners`, at most
        ``z_max``), the HOTTEST mapped CPU rows to it. Returns the rows the 5090 owns now. Pure host work + one table push.

        formhp-zc-1027 (formb94 bs6: the heat's Poisson estimate said 105 CPU experts a ROUND while the door measured door_tier_us
        1803 a LAYER request, ~22 experts at ~80 us -- the heat lags a new load by many rounds): the work is the MEASURED one -- the
        door's mean request time since the last plan in experts ((req_mean - fixed) / per_expert, ``door``) plus what the 5090 itself
        computed in that layer (``touched``: the setup kernel's item count) -- never below the heat's estimate."""
        if door_us_per_expert is not None and door_us_per_expert > 0:
            self.model.observe(OWNER_CPU, "compute_us", float(door_us_per_expert))
        n_door = None
        if door:
            pe, fx, rq = float(door.get("per_expert_us") or 0.0), float(door.get("fixed_us") or 0.0), float(door.get("req_mean_us") or 0.0)
            if pe > 0:
                self.model.observe(OWNER_CPU, "compute_us", pe)
                self.model.base_ms[OWNER_CPU] = max(0.0, fx) * 1e-3
                if not self._stage_measured and self.stage:
                    self._stage_measured = True  # formhp-zcstage-1103: the cost rows carry a measured door from this plan on
                    logger.info("%s armed: the door's measured fit %.1f+%.1f us/expert prices the staged share from this plan on", STAGE_MARK,
                                max(0.0, fx), pe)
                if rq > 0:
                    n_door = max(0.0, (rq - max(0.0, fx)) / pe)
        self.last_door_experts = n_door
        ready = self.peers_ready()
        self._read_links(ready)
        for _s, _o in enumerate(ZC_PEER_OWNERS):  # formhp-v100-1106: every seat with an owner code
            self.model.available[_o] = bool(ready[_s] and self.live[1]) if _s < len(ready) else False
        self.model.available[OWNER_HOST] = bool(self.live[0])
        T = int(rows if rows is not None else (self.last_rows or 1))
        self._age_unshared_base()  # formhp-zcpeer-back-1028: a base no assist share corrects goes back toward its seed
        self._apply_measured_base(T)  # formhp-zcbase-1027: the stages' existing load as MEASURED at these rows
        probe = max(0, _env_int("FLLIPER_FORMHP_ZC_PEER_PROBE_ROWS", 1)) if self._door_binds() else 0
        lookups = float(T * self.k)
        new = np.zeros_like(self.owner_h)
        # rows rewritten since the last plan: pointers / scales read again; an unmapped candidate is asked again lazily below (a
        # reserve row becomes mappable once its background pin finished)
        for (l, r) in list(self._dirty_rows):
            rws = self.arenas.get(l)
            if rws is not None and r < len(rws):
                self._read_row(l, r, rws[r])
        self._dirty_rows.clear()
        counts_all, fin_all = [], []
        owned = 0
        peer_rows = [0] * self.L  # formhp-zcstage-1103: the 3080s' planned zero-copy rows per layer (their share of the shared uplink)
        for l in range(self.L):
            tl = np.asarray(tier_of[l])
            cpu_e = np.nonzero(tl == tier_cpu)[0]
            if cpu_e.size == 0:
                counts_all.append({}), fin_all.append({})
                continue
            hl = np.asarray(heat[l], dtype=np.float64)
            n_exp = expected_distinct(hl, tl == tier_cpu, lookups)
            if n_door is not None:
                n_exp = max(n_exp, n_door + (float(touched[l]) if touched is not None and l < len(touched) else 0.0))
            counts, fin = plan_owners(int(round(n_exp)), self.model)
            if probe:
                counts, fin = self._probe_peers(counts, fin, probe)
            # formhp-zc3-1027: per card at most z_max (each card's slot workspace); the hottest rows to the 5090, the next to the 3080s
            # (tier order 5090 > 3080 > CPU), a 3080 only rows inside the shared file; the coldest stay with the door
            want = {o: min(int(counts[o]), self._z_of(o)) for o in counts if o != OWNER_CPU}
            got = {o: 0 for o in want}
            rows_l = np.asarray(cpu_row[l])[cpu_e]
            order = np.argsort(-hl[cpu_e], kind="stable")
            left = sum(want.values())
            for j in order:
                if left <= 0:
                    break
                r = int(rows_l[j])
                if not 0 <= r < self.R:
                    continue
                if not self.ok_h[l, r]:
                    rws = self.arenas.get(l)
                    if rws is not None and r < len(rws):
                        self._read_row(l, r, rws[r])
                if not self.ok_h[l, r]:
                    continue
                for o in got:
                    if got[o] < want[o] and (o == OWNER_HOST or self.peer_ok[l, r]):
                        new[l, r] = o
                        got[o] += 1
                        left -= 1
                        break
            taken = sum(got.values())
            owned += taken
            peer_rows[l] = sum(int(got.get(o, 0)) for o in ZC_PEER_OWNERS)
            counts_all.append(counts), fin_all.append(fin)
        self.owner_h[:] = new
        self._fill_stage_rows(peer_rows)  # formhp-zcstage-1103: this plan's cost rows ride the same push
        self._push_tables()
        self._switch_board()
        self._owned_lost = 0
        self._last_plan_round = self.rounds
        self.stats["plans"] += 1
        self.stats["owned"] = owned
        self.stats["owned_peer"] = int(np.isin(new, ZC_PEER_OWNERS).sum())
        self.stats["unmapped"] = int((~self.ok_h).sum())
        self.last_counts, self.last_finish = counts_all, fin_all
        self._shared_stages = self._shares()  # the samples until the next plan are judged against THIS plan's shares
        return owned

    def touched_snapshot(self) -> Optional[np.ndarray]:
        """The setup kernel's item count per layer from the PREVIOUS plan's asynchronous copy (no sync: None until it landed), then
        queue the next copy. NO allocation: the device staging, the page-locked host buffer, the event and the EWMA were made in
        ``__init__`` and are reused (a pending copy that has not landed is not overwritten)."""
        t = self.torch
        landed = self._touch_ev.query() if self._touch_ev is not None else True
        if self._touch_pending and landed:
            cur = self._touch_h.numpy()
            if self._touch_seen:
                self._touch_ewma *= 0.5
                self._touch_ewma += 0.5 * cur   # in place (numpy temporaries of 48 floats, freed at once)
            else:
                self._touch_ewma[:] = cur
                self._touch_seen = True
            self._touch_pending = False
        if not self._touch_pending:
            self._touch_d.copy_(self.meta[:, 0])   # device -> device (strided column), into the fixed staging
            if self._touch_ev is not None:
                self._touch_h.copy_(self._touch_d, non_blocking=True)
                self._touch_ev.record(t.cuda.current_stream(self.device))
            else:
                self._touch_h.copy_(self._touch_d)
            self._touch_pending = True
        return self._touch_ewma if self._touch_seen else None

    # -- formhp-zc3-1027: the 3080s' share over the shared board ------------------------------------------------------------
    def _z_of(self, owner: int) -> int:
        """The most rows a layer the plan may give ``owner``: this card's z_max, or what the seat published (a V100's small stage)."""
        return int(self.__dict__.get("_seat_z", {}).get(int(owner), self.z_max))

    def _read_links(self, ready) -> None:
        """nemochonk-422b-1223: a READY seat's own limits from the board (rows a layer, measured read rate). Not published = the seeds."""
        sh = self.share
        if sh is None or int(getattr(sh, "n_cards", 3)) <= 3:
            return
        from flliper.srt.layers.moe import formhp_peer_cold as _pc

        zs = self.__dict__.setdefault("_seat_z", {})
        for s_, o in enumerate(ZC_PEER_OWNERS):
            if s_ < len(ready) and ready[s_] and o not in zs:
                z, mbs = (int(sh.zc_ctl[_seat_word(sh, s_, i)]) for i in (_pc.ZC_SEAT_ZMAX, _pc.ZC_SEAT_LINK))
                zs[o] = min(z, self.z_max) if z > 0 else self.z_max
                if mbs > 0:
                    self.model.link_gbps[o] = mbs / 1000.0

    def peers_ready(self) -> Tuple[bool, ...]:
        """(seat 0, seat 1) READY on the shared board (their card self-test passed) -- and the host published the arena (rows known)."""
        sh = self.share
        if sh is None or not getattr(sh, "active", False) or not self._can_ask_owners():
            return (False,) * 2
        if not self._peer_ok_ready:
            Ls, Rs = min(self.L, sh.L), min(self.R, sh.R)
            offs = np.asarray(sh.offs)
            self.peer_ok[:Ls, :Rs] = (offs[:Ls, :Rs, 0] >= 0) & (offs[:Ls, :Rs, 1] >= 0)
            if self.fmt_path:
                # formhp-peerzc-1031: a 3080 reads the format path's rows through ONE strided view per layer over the planned lattice
                # (its captured window baked the view before the publish); it owns exactly the rows that sit on it -- the same pure
                # function of the board the peer evaluates at its activation
                self.peer_ok[:Ls, :Rs] &= sh.fmt_rows_ok()[:Ls, :Rs]
                self.stats["peer_rows_ok"] = int(self.peer_ok.sum())
            self._peer_ok_ready = True
        return tuple(int(sh.zc_ctl[_seat_word(sh, s_, 0)]) == ZC_READY for s_ in range(min(ZC_OWNER_SEATS, int(getattr(sh, "n_cards", 3)) - 1)))

    def _switch_board(self) -> None:
        """The new owners into the board's INACTIVE table, then it is the one in force: the next announced round (and every later one)
        carries it, the host's device table (pushed stream-ordered just before) switches at the same replay. The inactive table was
        last read by rounds before the previous plan (plans are >= 4 rounds apart, at most one round is in flight)."""
        sh = self.share
        if sh is None or not self._peer_ok_ready:
            return
        nxt = 1 - self._sel
        Ls, Rs = min(self.L, sh.L), min(self.R, sh.R)
        sh.zc_owner[nxt, :Ls, :Rs] = self.owner_h[:Ls, :Rs]
        self._sel = nxt

    def announce(self, round_no: int, *, live: bool = False) -> None:
        """Before a round whose windows split (formhp_graph_window: a replay of a graph whose capture ran the split, or ``live`` = an
        eager round of the same window code): ring[round % ZC_RING] = ((round + 1) << 1) | table. A round never announced (the plain
        eager runtime, ZC off, braked) finds an older entry there: the 3080s add nothing, the door has every lookup."""
        if self._late:
            self.settle_rows()
        sh = self.share
        if sh is None or not self.enabled or not (live or self.split_captured):
            return
        rn = int(round_no)
        sh.zc_ring[rn % ZC_RING] = ((rn + 1) << 1) | int(self._sel)
        self.announced += 1

    def hostmem_mib(self) -> float:
        """formhp-zc-1027 stage C2: this process's resident host memory now minus at attach (MiB) -- in every FORMHP-ZC line, so a host
        leak shows at the next boot within one plan line."""
        return (_rss_bytes() - self._rss0) / 2**20

    def net_hostmem_mib(self) -> Optional[float]:
        """formhp-decregress-1027: :meth:`hostmem_mib` minus the growth of the named host regions since attach (the CPU tier's
        memfd, the KV elastic's RESERVE rows: booked ledger posts that grow with every fill / demotion); None when the regions
        cannot be read. One ``mincore`` over the regions -- called only on the brake's path, at most every BRAKE_NET_EVERY_S."""
        reg = _regions_resident_bytes()
        if reg is None or self._reg0 is None:
            return None
        return self.hostmem_mib() - (reg - int(self._reg0)) / 2**20

    BRAKE_NET_EVERY_S = 30.0

    def brake_if_runaway(self, limit_gib: float, now: Optional[float] = None) -> bool:
        """The named emergency brake: host RSS grew by more than ``limit_gib`` since attach -> the 5090 owns nothing (the captured kernels
        only early-exit, the door computes every CPU lookup), no more plans. True when it braked now.

        formhp-decregress-1027 (formb98 d04fcaf41, boot_..._1027_102247 "BRAKE: host RSS +17969 MiB since attach > 16 GiB"):
        the bare RSS counted the CPU tier's memfd filling after attach (+11405 MiB at round 1 already) and the 13k prefill's
        RESERVE rows (kv_reserve 7847 MiB) -- booked ledger posts, not the plan-path leak the brake is for (formb95: glibc malloc
        +131 GB). ZC was off for the rest of the boot and the CPU door carried every lookup (bs6 door_wait 66 ms, cpu_rtt 95 ms).
        Over the limit, the brake now judges the growth NET of the named regions (``net_hostmem_mib``, fresh ``mincore``, at most
        every BRAKE_NET_EVERY_S); unreadable regions -> the bare RSS, as before."""
        if not self.enabled or limit_gib <= 0 or getattr(self, "_warned_over", False) or self.hostmem_mib() < limit_gib * 1024.0:
            return False
        t = time.monotonic() if now is None else float(now)
        if self._net_at is not None and t - self._net_at < self.BRAKE_NET_EVERY_S:
            return False  # judged net within the interval: below the limit then
        self._net_at = t
        net = self.net_hostmem_mib()
        self.net_mib = net
        if net is not None and net < limit_gib * 1024.0:
            if not getattr(self, "_net_said", False):
                self._net_said = True
                logger.info("%s brake holds: host RSS +%.0f MiB since attach, net of the named host regions +%.0f MiB < %.0f GiB "
                            "(FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_GIB; regions = booked ledger posts: CPU tier memfd, RESERVE rows)",
                            MARK, self.hostmem_mib(), net, limit_gib)
            return False
        if not brake_enforced():
            # formhp-zcbrake-1102 (the launcher / ledger warn only): NF 230t braked at its FIRST plan
            # (host RSS +33904 MiB, net of the named regions +21954 MiB -- the shared memfd pages the process maps count as RSS, the host RAM
            # stayed flat: FORMHP-HOSTMEM grew=flat) and the CPU door carried every cold lookup for the next 3.5 h: door_wait 83 ms of a 111 ms round at
            # cold ~1157 / round. The growth is named, the assist keeps running; FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE=1 is the old brake.
            self._warned_over = True
            logger.warning("%s host RSS +%.0f MiB since attach%s > %.0f GiB (FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_GIB): WARNING ONLY -- host RAM never switches the "
                           "decode assist off; FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE=1 = the old brake", MARK, self.hostmem_mib(),
                           "" if net is None else f" (net of the named host regions +{net:.0f} MiB)", limit_gib)
            return False
        self.owner_h[:] = OWNER_CPU
        self._push_tables()
        self.enabled = False
        self.reason = (f"host RSS +{self.hostmem_mib():.0f} MiB since attach"
                       + ("" if net is None else f" (net of the named host regions +{net:.0f} MiB)")
                       + f" > {limit_gib:.0f} GiB (FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_GIB)")
        logger.error("%s BRAKE: %s -- the CPU door computes every CPU-tier lookup from now on", MARK, self.reason)
        return True

    def replan_due(self) -> bool:
        """formhp-zc-1027 (formb94: rewritten 6263 after ~2400 rounds -- the cascade promotes exactly the hottest CPU rows to the
        3080s): plan again as soon as a quarter of the owned rows went back to the door (at most every 4 rounds), else every plan_every."""
        since = self.rounds - int(getattr(self, "_last_plan_round", -10 ** 9))
        lost = int(getattr(self, "_owned_lost", 0))
        if since >= self.plan_every:
            return True
        return since >= 4 and lost > 0 and lost * 4 >= max(1, int(self.stats.get("owned", 0)))

    # -- formhp-zcbase-1027: the cost model's existing load follows GRAPHCLOCK ------------------------------------------------
    def _assist_ms(self, stage: int) -> float:
        """The model's own assist part of ``stage`` per layer at the LAST plan's mean counts (what a measured layer time holds
        beside the stage's existing load)."""
        lc = [c for c in (self.last_counts or []) if c]
        if not lc:
            return 0.0
        mean = {s: sum(float(c.get(s, 0)) for c in lc) / len(lc) for s in (OWNER_CPU, *ZC_GPU_OWNERS)}
        if mean.get(stage, 0.0) <= 0.0:
            return 0.0
        return max(0.0, float(self.model.finish_ms(mean)[stage]) - float(self.model.base_ms[stage]))

    def observe_clock(self, seg: Dict[str, Any], layers: int) -> None:
        """One FORMHP-GRAPHCLOCK sample (``segments_from_trace`` + ``legs``) -> the measured existing load per layer of the 5090
        (``host_tier`` / layers) and of each 3080 (its seat leg: request stored -> its partial seen, median over the layers),
        minus the model's assist part, EWMA per ``rows`` (the batch's verify rows: a 3080's resident work grows with them).

        formb111 / formb115: the model kept the formb84 / 145f353f3 seeds (5090 0.19, 3080 0.10 ms per layer, the latter measured
        at rows=8) at every batch size -- ``observe`` only ever followed the CPU door -- so at bs6 it handed each 3080 48-52 CPU-tier
        experts a round on a 0.10-ms base while GRAPHCLOCK measured peer_rtt 15.8 ms a round (0.33 per layer)."""
        rows = int(self.last_rows or 0)
        if rows <= 0 or layers <= 0:
            return
        meas: Dict[int, float] = {}
        ht = seg.get("host_tier")
        if ht is not None and float(ht) > 0:
            meas[OWNER_HOST] = float(ht) / layers / 1e6  # ns over the window -> ms per layer
        legs = seg.get("legs") or {}
        s0, s1 = list(legs.get("seat0") or []), list(legs.get("seat1") or [])
        # formhp-zcpeer-1027 (formb120 bs6: the 3080 computed 0.33 ms a layer and WAITED 0.54 ms for the next request
        # (FORMHP-PEERGRAPH compute_layer_us / wait_layer_us), while the plan took the seat leg -- request stored -> partial seen,
        # 0.43 ms, formb121 up to 1.16 ms -- as its existing load against the 5090's host_tier net of its own assist (0.02 ms):
        # every cold expert went to the 5090 / the CPU door, the 3080s got 0 (cpu/host/peer1/peer2 = 806/485/0/0). The 3080's
        # existing load is what it COMPUTES; its own measurement comes over the board, the seat leg only when it has none.
        pc = self._peer_compute_ms() if _peer_compute_base_on() else {}
        if pc:
            meas.update(pc)
        elif s0 and s1:
            meas[OWNER_PEER1] = float(np.median(s0)) / 1e3  # us -> ms (seat 0 = peer1)
            meas[OWNER_PEER2] = float(np.median(s1)) / 1e3
        else:
            pr = list(seg.get("peer_rtt_l") or [])
            if pr:
                meas[OWNER_PEER1] = meas[OWNER_PEER2] = float(np.median(pr)) / 1e6
        if not meas:
            return
        tab = self.__dict__.setdefault("base_by_rows", {})
        cur = tab.setdefault(rows, {})
        a = float(self.model.alpha)
        shared = getattr(self, "_shared_stages", None)
        for st, v in meas.items():
            b = max(0.0, v - (0.0 if st == OWNER_HOST and getattr(self, "beside", False) else self._assist_ms(st)))      # (FORMHP-ZC-BESIDE: its share is not in that time)
            if shared is not None and st != OWNER_CPU and st not in shared:
                # formhp-zcpeer-back-1028 (formb143: a 3080 with no share measured its full compute 0.30-0.33 ms a
                # layer as base, the 5090 net of its assist 0.000 -- the 3080s got 0 for the rest of the boot; formb129 48-241): a
                # stage the last plan gave nothing has no assist the sample could be net of -- it lowers its base, never raises it
                ref = cur.get(st, float(getattr(self, "_seed_base", self.model.base_ms).get(st, b)))
                b = min(b, ref)
            cur[st] = b if st not in cur else cur[st] + a * (b - cur[st])
        self.stats["base_obs"] = int(self.stats.get("base_obs", 0)) + 1
        db = seg.get("door_binds")
        if db is not None and layers > 0:
            f = min(1.0, max(0.0, float(db) / float(layers)))
            prev = getattr(self, "door_bind_frac", None)
            self.door_bind_frac = f if prev is None else prev + 0.5 * (f - prev)

    def _peer_compute_ms(self) -> Dict[int, float]:
        """formhp-zcpeer-1027: {owner: ms per layer} from the board's peer compute words (every owner seat or none; formhp-v100-1106:
        the seats with an owner code, v2: both)."""
        sh = self.share
        try:
            n = min(ZC_OWNER_SEATS, int(getattr(sh, "n_cards", 3)) - 1) if sh is not None else 0
            vs = {s: int(sh.zc_ctl[_seat_word(sh, s, 2)]) for s in range(n) if s < 2 or self.model.available.get(owner_of_seat(s), False)}
        except Exception:  # noqa: BLE001
            return {}
        if not vs or any(v <= 0 for v in vs.values()):
            return {}
        return {owner_of_seat(s): v / 1e6 for s, v in vs.items()}

    def _apply_measured_base(self, rows: int) -> None:
        """The plan's rows: the measured existing load of that batch size, else of the nearest measured one; none = the seeds."""
        tab = getattr(self, "base_by_rows", None) or {}
        if not tab:
            return
        r = min(tab, key=lambda k: (abs(int(k) - int(rows)), k))
        for st, v in tab[r].items():
            self.model.base_ms[st] = float(v)
        self.base_rows = int(r)

    # -- formhp-zcpeer-back-1028: a 3080 that fell out of the plan comes back -------------------------------------------------
    def _shares(self) -> set:
        lc = [c for c in (self.last_counts or []) if c]
        return {s for s in ZC_GPU_OWNERS if any(float(c.get(s, 0)) > 0 for c in lc)}

    def _age_unshared_base(self, rate: float = 0.25) -> None:
        """Every plan: the measured base of a GPU stage the last plan gave NO share goes ``rate`` of the way back to its seed (no
        assist measurement corrects it any more); a stage with a share keeps its EWMA. Also fixes which stages count as shared for
        the next GRAPHCLOCK samples (observe_clock)."""
        self._shared_stages = self._shares() if self.last_counts else None
        tab = getattr(self, "base_by_rows", None) or {}
        if self._shared_stages is None or not tab:
            return
        seed = getattr(self, "_seed_base", self.model.base_ms)
        for cur in tab.values():
            for st in ZC_GPU_OWNERS:
                if st in cur and st not in self._shared_stages and st in seed:
                    cur[st] = cur[st] + rate * (float(seed[st]) - cur[st])

    def _door_binds(self) -> bool:
        """The CPU door is the stage the 5090 waits for last in at least half the layers (GRAPHCLOCK door_binds, EWMA)."""
        f = getattr(self, "door_bind_frac", None)
        return f is not None and f >= 0.5

    def _probe_peers(self, counts: Dict[int, int], fin: Dict[int, float], probe: int):
        """A READY GPU stage (the 5090 or a 3080) the min-max plan gives nothing takes ``probe`` experts of the CPU door's count
        (never of another GPU's), so it measures its compute WITH an assist share again (formb129: 48-241 a round on the 3080s,
        best LANG). Small on purpose
        (formb144: 48 zero-copy rows a layer saturated the uplink / host DRAM)."""
        c = dict(counts)
        took = False
        # formhp-zchost-1028 (formb152 LANG bs6: experts cpu/host/peer1/peer2 242/0/97/97 a round, the 5090 finished
        # its layers at 7.8 ms while the door and the 3080s ran 21-23 ms; base_ms host/peer1/peer2 0.156/0.000/0.039 -- the 5090
        # without a share measured its full host_tier as base, the 3080s net of their assist ~0, so the min-max never picked the
        # 5090 again and nothing gave it a share to measure; formb129 best LANG: host 154 a round): the 5090 is probed back like
        # a 3080, first in the tier order 5090 > 3080 > CPU
        for o in ZC_GPU_OWNERS:
            if self.model.available.get(o, False) and int(c.get(o, 0)) == 0 and int(c.get(OWNER_CPU, 0)) > probe:
                t = dict(c)
                t[o], t[OWNER_CPU] = int(probe), int(t[OWNER_CPU]) - int(probe)
                if self.model.link_gbps.get(o, 0.0) < 0.5 * self.model.uplink_gbps and self.model.finish_ms(t)[o] > max(self.model.finish_ms(c).values()):
                    continue                       # a slow link's probe row would end the layer later than the door does (the x2 V100: 5 ms a row)
                c[o] = int(probe)
                c[OWNER_CPU] = int(c[OWNER_CPU]) - int(probe)
                took = True
        if not took:
            return counts, fin
        self.probes += 1
        return c, self.model.finish_ms(c)

    def line(self) -> str:
        base = plan_line(self.rounds, self.last_counts, self.last_finish)
        bm = self.model.base_ms
        here = self.model.stages()
        base += (f" base_ms {'/'.join(OWNER_NAMES[o] for o in here)}={'/'.join(f'{bm[o]:.3f}' for o in here)}"
                 f"@rows={getattr(self, 'base_rows', 0)} base_obs={self.stats.get('base_obs', 0)}"
                 f" door_bind={'-' if self.door_bind_frac is None else f'{self.door_bind_frac:.2f}'} probes={self.probes}")
        nd = getattr(self, "last_door_experts", None)
        base += f" door_experts_per_layer={'-' if nd is None else f'{nd:.1f}'} hostmem_mib={self.hostmem_mib():+.0f}"
        rd = self.peers_ready()
        base += (f" peers_ready={'/'.join(str(int(v)) for v in rd)} owned_peer={self.stats.get('owned_peer', 0)} announced={self.announced}"
                 if self.share is not None else " peers=no-board")
        return (f"{base} owned={self.stats['owned']} z_max={self.z_max} unmapped_rows={self.stats['unmapped']} "
                f"rewritten={self.stats['rewritten']} plans={self.stats['plans']} enabled={int(self.enabled)}"
                + (f" reason={self.reason}" if self.reason else "") + self.stage_part())


_INSTALLED: Optional[ZcHost] = None


def observe_clock(seg: Dict[str, Any], layers: int) -> None:
    """formhp-zcbase-1027: FORMHP-GRAPHCLOCK's sample -> the installed host's cost model (no-op without one)."""
    zc = _INSTALLED
    if zc is None or not getattr(zc, "enabled", False):
        return
    zc.observe_clock(seg, layers)
    try:  # formhp-zcstage-1103: the staged share's measured costs + FEATURE-EFFECT zc-stage (an instrument: never breaks the clock)
        zc.stage_observe(seg, layers)
    except Exception:  # noqa: BLE001
        pass


def install(zc: Optional[ZcHost]) -> None:
    global _INSTALLED
    _INSTALLED = zc


def installed() -> Optional[ZcHost]:
    return _INSTALLED


#: why a hand-back does not go out beside the rounds of a decode RUN (:func:`partner_rows`, formhp_handback_nopause)
PARTNER_ROWS_WHY = "a partner card computes these experts out of host RAM"


def partner_rows(rows: Sequence[Tuple[int, int]]) -> int:
    """v100-1225: how many of these (layer, CPU row) belong to a partner card by the owner table in force -- the 5090 leaves them out of the request to the CPU, the card computes them by ITS map. 0 without a share."""
    zc = _INSTALLED
    if zc is None or not zc.enabled or zc.share is None:
        return 0
    own = zc.owner_h
    return sum(1 for l, r in rows if 0 <= int(l) < own.shape[0] and 0 <= int(r) < own.shape[1] and int(own[int(l), int(r)]) in ZC_PEER_OWNERS)


def row_rewritten(e) -> None:
    """``HostSwapStore.write`` hook: no-op without an installed ZcHost or for a row it does not know. §39: outside a rewrite batch the fills of
    this row are fenced here (complete on return, as the old element copy was); inside one, once at the batch's end."""
    zc = _INSTALLED
    lr = getattr(e, "_zc_lr", None)
    if zc is not None and lr is not None:
        zc.row_rewritten(lr[0], lr[1], e)
        if not getattr(_TL, "depth", 0):
            _fence()


# -- §39: device fills of the owner / staged tables without a host copy, one host fence per batch ------------------------------------------
_TL = threading.local()
#: rows filled, fences taken (a fence = one synchronize of the stream the fills went to), for the effect line and the tests
REWRITE_STATS = {"fills": 0, "fences": 0, "batches": 0}


def _dev_fill(t, l: int, r: int, v) -> None:
    """``t[l, r] = v`` as a fill of the element's view on the current stream: no CPU scalar tensor, no pageable H2D, no per-element sync.
    The stream is remembered for the fence (the old copy was complete when the setitem returned)."""
    t[l, r].fill_(v)
    REWRITE_STATS["fills"] += 1
    if getattr(t, "is_cuda", False) and getattr(_TL, "pending", None) is None:
        import torch

        _TL.pending = torch.cuda.current_stream(t.device)


def _fence() -> None:
    st = getattr(_TL, "pending", None)
    if st is None:
        return
    _TL.pending = None
    REWRITE_STATS["fences"] += 1
    st.synchronize()


def rewrite_batch_begin() -> None:
    _TL.depth = getattr(_TL, "depth", 0) + 1


def rewrite_batch_end() -> None:
    d = max(0, getattr(_TL, "depth", 0) - 1)
    _TL.depth = d
    if d == 0:
        REWRITE_STATS["batches"] += 1
        _fence()


def batched(fn):
    """§39: ``fn`` rewrites many CPU rows (swap commit, bulk write, room adopt) -- their zc fills are fenced once, when ``fn`` returns
    (or raises): the rows are on the device before the caller goes on, like the per-element copies before, with one sync instead of up to
    two per row."""
    import functools

    if getattr(fn, "_zc_batched", False):
        return fn

    @functools.wraps(fn)
    def _b(*a, **k):
        with _batch_gate(getattr(fn, "__qualname__", "zc.batched")):
            rewrite_batch_begin()
            try:
                return fn(*a, **k)
            finally:
                rewrite_batch_end()

    _b._zc_batched = True
    return _b


_BATCH_GATE_ERR: dict = {}


def _batch_gate(what: str):
    """§52 (230dy: the bs6 selacc recording INVALIDATED twice, the key dead, ~960 bs6 rounds on the Python stretch): a rewrite
    batch's element fills + its stream fence run beside the round path on the side thread (``RoomRamCopy.side_adopt``) -- they take the capture
    gate's shared side (formhp_capture_gate), so they never run inside another thread's recording and a recording that waits for them NAMES them
    (FORMHP-CXXLOOP CAPTURE-GATE ``held off``). The recording thread itself passes through (the writer's own calls); a gate that is off = no lock."""
    try:
        from flliper.srt import formhp_capture_gate as _cg

        if _cg.gate_on():
            return _cg.CAPTURE_GATE.foreign(f"zc.batched:{what}")
    except Exception as _e:  # noqa: BLE001 -- no gate module: the batch as before, but named once (review s51-s54 L3: the guard of the 230dy deaths must not be off silently)
        _BATCH_GATE_ERR["n"] = _BATCH_GATE_ERR.get("n", 0) + 1
        if _BATCH_GATE_ERR["n"] == 1:
            logger.warning("FORMHP-ZC the capture-gate guard of a rewrite batch (%s) is OFF: %s: %s -- the batch runs ungated (counted: formhp_zc._BATCH_GATE_ERR)",
                           what, type(_e).__name__, _e)
    import contextlib

    return contextlib.nullcontext()


def _round_streams(sched) -> list:
    """The streams the round on the card runs on: the forward stream, and the one a recorded round writes its states on."""
    from flliper.srt.speculative.formhp_round_record import beside_streams

    return [st for st in (getattr(sched, "forward_stream", None), *beside_streams()) if st is not None]


def _behind_the_round(zc, sched) -> None:
    """The tables change on the scheduler's stream, and what lies in front of it is only the round's read-done event (``Scheduler._apply_war_barrier``): a recorded decode round sets it BEFORE its
    replay. A plan at the next tick so reached the card while the round was still running -- the layers it had left took the new owners, the 3080s went on serving the table the round had been
    announced with, and a row that changed hands was computed twice or by nobody. The tables wait for the whole round; the next round waits for the scheduler's stream anyway."""
    if zc.device.type != "cuda":
        return
    cuda = zc.torch.cuda
    streams = _round_streams(sched)
    if getattr(sched, "forward_stream", None) is None:      # nobody names the round's stream: the whole card, then
        cuda.synchronize(zc.device)
        return
    here = cuda.current_stream(zc.device)
    for st in streams:
        if st != here:
            here.wait_stream(st)


def scheduler_tick(sched=None) -> None:
    """Round boundary (formhp_scheduler_hooks.round_tick): every ``plan_every`` rounds a new owner plan from the swap cascade's heat,
    and the ``FORMHP-ZC`` line."""
    _rs = sys.modules.get("flliper.srt.layers.moe.formhp_ram_share")       # nemochonk-422b-1225: the partners' share of the experts in host RAM has the same turn
    if _rs is not None:
        _rs.tick()
    zc = _INSTALLED
    if zc is None or not zc.enabled:
        return
    zc.rounds += 1
    turned = zc.follow_switches()
    if zc.stage:
        zc.stage_sync()  # formhp-zcstage-1103: the staged share pauses while the swap cascade stages DOWN
    if not (zc.replan_due() or turned):
        return
    try:
        from flliper.srt.layers.moe import formhp_swap_cascade as sc

        drv = getattr(sc, "_INSTALLED", None)
        ex = getattr(drv, "executor", None)
        if ex is None:
            return
        heat = ex.heat() if callable(getattr(ex, "heat", None)) else ex.heat
        t = ex.tables
        door = None
        try:
            door = getattr(zc, "door_measure_fn", lambda: None)()
        except Exception:  # noqa: BLE001
            door = None
        _behind_the_round(zc, sched)
        touched = zc.touched_snapshot()
        if zc.stage:
            zc.stage_snapshot()  # formhp-zcstage-1103: the split kernel's counters, asynchronous (no sync, no allocation)
        zc.plan(np.asarray(heat), np.asarray(t.tier_of), np.asarray(t.cpu_row), tier_cpu=sc.TIER_CPU, door=door, touched=touched)
        zc.lines = getattr(zc, "lines", 0) + 1
        if zc.lines % 4 == 1:  # the replan can run every 4 rounds: the line every 4th plan
            logger.info(zc.line())
        zc.brake_if_runaway(float(_env_int("FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_GIB", 16)))
    except Exception as exc:  # noqa: BLE001 -- the owner table stays as it is (correct either way), named
        logger.warning("%s plan failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])


def door_measure(hist, sums, fit_fn) -> Optional[Dict[str, float]]:
    """From a delta of the door's cost histogram (counts [n_rows, bins], ns sums [n_rows]): the mean request time in us and the
    mean-fit fixed / per-expert terms (``fit_fn`` = formhp_door_runtime.cost_fit). None without requests or a fit."""
    h = np.asarray(hist, dtype=np.float64)
    sm = np.asarray(sums, dtype=np.float64)
    n_req = float(h.sum())
    if n_req <= 0:
        return None
    fit = fit_fn(hist, sums)
    if not fit:
        return None
    pe = fit.get("per_expert_mean_us") or fit.get("per_expert_med_us")
    fx = fit.get("fixed_mean_us") if fit.get("per_expert_mean_us") else fit.get("fixed_med_us")
    return {"req_mean_us": float(sm.sum()) / n_req / 1e3, "per_expert_us": float(pe or 0.0), "fixed_us": float(fx or 0.0)}


def selftest(zc: ZcHost, *, rows: int = 7, seed: int = 5, sim=None) -> Tuple[bool, str]:
    """The slot path on the card (setup .. combine-add) on up to two REAL mapped CPU rows against the host build of the same arithmetic
    (bit-identical to the AVX2 door): every element bit-equal but rare exp() roundings (>= 99.9 %), max relative error < 1e-5."""
    torch = zc.torch
    l, test_rows, what = selftest_rows_slot(zc)
    if l is None:
        return False, what
    cand = [(l, r) for r in test_rows]
    T = min(int(rows), zc.max_rows)
    g = torch.Generator().manual_seed(int(seed))
    x = (torch.randn(T, zc.H, generator=g) * 0.5).to(torch.bfloat16)
    slots = np.full((T, zc.k), -1, dtype=np.int32)
    for i in range(T):
        slots[i, 0] = cand[i % len(cand)][1]
        if len(cand) > 1 and i % 2 == 0:
            slots[i, min(2, zc.k - 1)] = cand[(i + 1) % len(cand)][1]
    w = (torch.rand(T, zc.k, generator=g) + 0.05).float()
    d = zc.device
    # the window's split too: the owned rows + one row the 5090 does not own in another column (the door keeps it)
    owned_rows = sorted({r for _, r in cand})
    other = next((r for r in range(zc.R) if r not in owned_rows), None)
    full = slots.copy()
    if other is not None and zc.k > 1:
        full[:, zc.k - 1] = other
    saved = zc.owner_h[l].copy()
    zc.owner_h[l, :] = OWNER_CPU
    zc.owner_h[l, owned_rows] = OWNER_HOST
    zc.owner[l].copy_(torch.from_numpy(zc.owner_h[l].copy()))
    xs, cs, ws = x.to(d), torch.from_numpy(full).to(d), w.to(d)
    try:
        stage_saved, zc.stage = zc.stage, False  # formhp-zcstage-1103: this test checks the owner-table split; the staged share has its own
        try:
            door, ss = zc.split(l, cs)
        finally:
            zc.stage = stage_saved
        total = torch.zeros(T, zc.H, dtype=torch.float32, device=d)
        zc.compute(l, xs, ss, ws)
        zc.add(l, xs, ss, ws, total)
        torch.cuda.synchronize(d)
    finally:
        zc.owner_h[l] = saved
        zc.owner[l].copy_(torch.from_numpy(saved.copy()))
    want_door = np.where(np.isin(full, owned_rows), -1, full)
    if not (np.array_equal(ss.cpu().numpy(), slots) and np.array_equal(door.cpu().numpy(), want_door)):
        return False, "the split kernel's door / ZC slots differ from the owner table"
    meta = zc.meta[l].cpu().numpy()
    if int(meta[2]) != int((slots >= 0).sum()):
        return False, f"the split counted {int(meta[2])} ZC slots, the owner table gives {int((slots >= 0).sum())}"
    if int(meta[1]) != 0:
        return False, f"setup overflow {int(meta[1])}"
    # the host build over the same rows
    S = sim if sim is not None else sim_lib()
    ref, rc = _sim_total(S, x, slots, w, zc.arenas[l], zc.R, zc.H, zc.n_ff, zc_word(zc.a16, getattr(zc, "wfmt", 0)))
    if rc != 0:
        return False, f"host build rc={rc}"
    if not bool((ref != 0).any()):
        return False, _NOTHING % (l, [r for _, r in cand])
    eq, rel = _compare(total.cpu(), ref)
    ok = eq == 1.0  # formhp-zca16-1029 (Q1 MUSS 1): one exp everywhere -> every bit (was eq >= 0.999, rel < 1e-5)
    return ok, (f"layer {l} rows {[r for _, r in cand]} x {T} tokens: bit-equal {eq * 100:.3f}% max_rel {rel:.2e} "
                f"arith={ZC_ARITH_NAME.get(int(zc.a16), zc.a16)}{what}")


def selftest_rows_slot(zc: "ZcHost") -> Tuple[Optional[int], List[int], str]:
    """nemochonk-1223: :func:`selftest_rows_fmt` for the slot path -- (layer, up to two rows, what): rows the 5090 may own now, else the row of the pinned reserve that holds the one expert
    written for this test. (Qwen, the CPU tier empty at boot, 23.12.: "selftest=FAILED(no CPU row is mapped for the device ...)" with 5395 mapped, empty rows and the probe expert
    in the first of them: only the format path knew it.)"""
    for l in range(zc.L):
        own = [r for r in range(zc.R) if zc.ok_h[l, r]][:2]
        if own:
            return l, own, ""
    lat = getattr(zc, "_lat_h", None)
    for l in sorted(int(x) for x in zc.arenas):
        rows_of = zc.arenas.get(l) or ()
        pr = [r for r, e in enumerate(rows_of) if getattr(e, "_zc_probe", None) is not None and lat is not None and bool(lat[l, r])][:2]
        if pr:
            return l, pr, f" (probe: expert {rows_of[pr[0]]._zc_probe[1]} of layer {l} in the pinned reserve row(s) {pr})"
    n = int(lat.sum()) if lat is not None else 0
    return None, [], (f"{n} empty pinned reserve row(s) are mapped, none holds an expert to test with" if n else
                      "no CPU row is mapped for the device (cudaHostGetDevicePointer refused every row)")


def selftest_rows_fmt(zc: "ZcHost") -> Tuple[Optional[int], List[int], str]:
    """(layer, rows, what) a format-path self-test runs on: up to two OWNABLE rows of the first layer with a view (as always); else --
    nemochonk-1219 (e27): the CPU tier empty at boot, only the pinned reserve rows of the shared file on the lattice -- the rows the
    construction wrote ONE REAL expert into for exactly this test (``_zc_probe`` = (layer, expert), ``formhp_construct._reserve_pin_probe``:
    a host expert converted the boot's way). (None, [], why) = no row to test."""
    cand_l = [l for l in sorted(zc._views) if any(zc.ok_h[l, r] for r in range(zc.R))]
    if cand_l:
        l = cand_l[0]
        return l, [r for r in range(zc.R) if zc.ok_h[l, r]][:2], ""
    lat = getattr(zc, "_lat_h", None)
    for l in sorted(zc._views):
        rows_of = zc.arenas.get(l)
        if rows_of is None:
            rows_of = zc.arenas.get(str(l), ())
        pr = [r for r, e in enumerate(rows_of) if getattr(e, "_zc_probe", None) is not None and lat is not None and bool(lat[l, r])
              and zc._on_lattice(l, r)]
        if pr:
            pe = getattr(rows_of[pr[0]], "_zc_probe", None)
            return l, pr[:2], f" (probe: expert {pe[1] if isinstance(pe, tuple) else pe} of layer {l} in the pinned reserve row(s) {pr[:2]}, nemochonk-1219 e27)"
    pinned = int(lat.sum()) if lat is not None else 0
    return None, [], ("no layer has rows on a mapped lattice (format path)"
                      + (f" -- {pinned} empty pinned reserve row(s) on the lattice, no probe row to test" if pinned else ""))


def selftest_fmt(zc: "ZcHost", *, rows: int = 7, seed: int = 5) -> Tuple[bool, str]:
    """formhp-coldh2d-1031: the format path on up to two REAL owned rows of one layer -- split (owner table) -> compute over the mapped
    strided views -> add -- against the SAME format kernel over device copies of the same rows (contiguous): every element bit-equal
    (reading the host rows over the link must not change a bit). nemochonk-1219 (e27): without an ownable row the probe rows of the
    pinned reserve (:func:`selftest_rows_fmt`)."""
    torch = zc.torch
    l, owned, what = selftest_rows_fmt(zc)
    if l is None:
        return False, what
    T = min(int(rows), zc.max_rows)
    g = torch.Generator().manual_seed(int(seed))
    x = (torch.randn(T, zc.H, generator=g) * 0.5).to(torch.bfloat16)
    slots = np.full((T, zc.k), -1, dtype=np.int32)
    for i in range(T):
        slots[i, 0] = owned[i % len(owned)]
        if len(owned) > 1 and i % 2 == 0 and zc.k > 2:
            slots[i, 2] = owned[(i + 1) % len(owned)]
    w = (torch.rand(T, zc.k, generator=g) + 0.05).float()
    d = zc.device
    saved = zc.owner_h[l].copy()
    zc.owner_h[l, :] = OWNER_CPU
    zc.owner_h[l, owned] = OWNER_HOST
    zc.owner[l].copy_(torch.from_numpy(zc.owner_h[l].copy()))
    xs, cs, ws = x.to(d), torch.from_numpy(slots).to(d), w.to(d)
    try:
        stage_saved, zc.stage = zc.stage, False  # formhp-zcstage-1103: this test checks the owner-table split; the staged share has its own
        try:
            _door, ss = zc.split(l, cs)
        finally:
            zc.stage = stage_saved
        total = torch.zeros(T, zc.H, dtype=torch.float32, device=d)
        zc.compute(l, xs, ss, ws)
        zc.add(l, xs, ss, ws, total)
        # the reference: the same kernel over contiguous device copies of the owned rows (slot = position in ``owned``)
        rows_of = zc.arenas[l]
        gu = torch.stack([rows_of[r].gu for r in owned]).to(d)
        dn = torch.stack([rows_of[r].down for r in owned]).to(d)
        pos = {r: i for i, r in enumerate(owned)}
        rs = torch.from_numpy(np.vectorize(lambda v: pos.get(int(v), -1))(slots).astype(np.int32)).to(d)
        f = lambda tab: torch.tensor([float(tab[l, r]) for r in owned], dtype=torch.float32, device=d)  # noqa: E731
        from flliper.srt import formhp_expert_format as _ef

        ref = _ef.current().ops.zc_row_moe(l, gu, dn, xs, rs, ws, f(zc._sc_h[0]), f(zc._sc_h[1]), f(zc._sc_h[2]))
        if zc.device.type == "cuda":
            torch.cuda.synchronize(d)
        forget_zc_blocks(gu, dn)   # formhp-peerzc-1031: the reference copies do not stay alive in the GGUF block cache
    finally:
        zc.owner_h[l] = saved
        zc.owner[l].copy_(torch.from_numpy(saved.copy()))
    if not np.array_equal(ss.cpu().numpy(), slots):
        return False, "the split's ZC slots differ from the owner table"
    eq, rel = _compare(total.cpu(), ref.cpu())
    return eq == 1.0 or rel <= FMT_TOL, (f"format path layer {l} rows {owned} x {T} tokens: mapped == device copy bit-equal {eq * 100:.3f}% "
                       f"max_rel {rel:.2e} views={len(zc._views)} off_lattice={zc.stats.get('off_lattice', 0)}{what}")


#: review Z-1: the staged compute self-test's tolerance = the ZC arithmetic tests' (rare exp() roundings allowed; sum order /
#: ulp are not a precision question, nothing is requantised) -- share of bit-equal elements and the largest relative error
STAGE_TEST_MIN_EQ, STAGE_TEST_MAX_REL = 0.999, 1e-5


def selftest_staged(zc: "ZcHost", *, rows: int = 7, seed: int = 11, sim=None) -> Tuple[bool, str]:
    """Review Z-1 (pz-review-1104): the staged share COMPUTED on the card. Up to two REAL mapped CPU rows of one layer with owner 0 (the
    door's rows) and a cost row that forces k = all: the stage split must give every lookup of them to the 5090 (door -1, meta[3] = rows);
    then ``compute`` / ``add`` over the mapped rows against the door's reference (slot path: the host build of the door arithmetic; format
    path: the same format kernel over device copies), tolerance :data:`STAGE_TEST_MIN_EQ` / :data:`STAGE_TEST_MAX_REL`. The layer's owner
    row, cost row and counters are restored. A failure turns ONLY the staged share off, loudly; the owner-table ZC and the server go on."""
    if not getattr(zc, "stage", False):
        return True, f"staged share off ({getattr(zc, 'stage_reason', '')})"
    torch = zc.torch
    why, msg = "", ""
    probe = ""
    try:
        if zc.fmt_path:
            # nemochonk-1219 (e27): the same rows as the owner-table self-test -- the probe rows of the pinned reserve when no row is ownable
            l, staged, probe = selftest_rows_fmt(zc)
            if l is None:
                raise ZcUnavailable(probe)
        else:
            l, staged, probe = selftest_rows_slot(zc)
            if l is None:
                raise ZcUnavailable(probe)
        T = min(int(rows), zc.max_rows)
        g = torch.Generator().manual_seed(int(seed))
        x = (torch.randn(T, zc.H, generator=g) * 0.5).to(torch.bfloat16)
        slots = np.full((T, zc.k), -1, dtype=np.int32)
        for i in range(T):
            slots[i, 0] = staged[i % len(staged)]
            if len(staged) > 1 and i % 2 == 0 and zc.k > 2:
                slots[i, 2] = staged[(i + 1) % len(staged)]
        w = (torch.rand(T, zc.k, generator=g) + 0.05).float()
        d = zc.device
        saved_own = zc.owner_h[l].copy()
        saved_par = zc.stage_par_h[l].copy()
        saved_stat = zc.stage_stats[l].clone()
        saved_ok = zc.zc_ok[l].clone()
        if probe:
            # nemochonk-1219 (e27): a probe row is valid on the card for this test only (it holds an expert, but no CPU expert is mapped to it)
            zc.zc_ok[l, torch.tensor(staged, dtype=torch.long, device=zc.zc_ok.device)] = 1
        zc.owner_h[l, :] = OWNER_CPU
        zc.owner[l].copy_(torch.from_numpy(zc.owner_h[l].copy()))
        zc.stage_par_h[l] = stage_cost_row(cpu_fix_us=100, cpu_e_us=900, gpu_base_us=0, gpu_e_us=1, other_up_us=0, up_e_us=1, min_gain_us=0)
        zc.stage_par[l].copy_(torch.from_numpy(zc.stage_par_h[l].copy()))
        xs, cs, ws = x.to(d), torch.from_numpy(slots).to(d), w.to(d)
        ref = None
        try:
            door, ss = zc.split(l, cs)
            total = torch.zeros(T, zc.H, dtype=torch.float32, device=d)
            zc.compute(l, xs, ss, ws)
            zc.add(l, xs, ss, ws, total)
            if zc.fmt_path:
                rows_of = zc.arenas[l]
                gu = torch.stack([rows_of[r].gu for r in staged]).to(d)
                dn = torch.stack([rows_of[r].down for r in staged]).to(d)
                pos = {r: i for i, r in enumerate(staged)}
                rs = torch.from_numpy(np.vectorize(lambda v: pos.get(int(v), -1))(slots).astype(np.int32)).to(d)
                f = lambda tab: torch.tensor([float(tab[l, r]) for r in staged], dtype=torch.float32, device=d)  # noqa: E731
                from flliper.srt import formhp_expert_format as _ef

                ref = _ef.current().ops.zc_row_moe(l, gu, dn, xs, rs, ws, f(zc._sc_h[0]), f(zc._sc_h[1]), f(zc._sc_h[2])).cpu()
                forget_zc_blocks(gu, dn)
            if d.type == "cuda":
                torch.cuda.synchronize(d)
            meta = zc.meta[l].cpu().numpy()
        finally:
            zc.owner_h[l] = saved_own
            zc.owner[l].copy_(torch.from_numpy(saved_own.copy()))
            zc.stage_par_h[l] = saved_par
            zc.stage_par[l].copy_(torch.from_numpy(saved_par.copy()))
            zc.stage_stats[l].copy_(saved_stat)
            zc.zc_ok[l].copy_(saved_ok)
        if not np.array_equal(ss.cpu().numpy(), slots) or bool((door.cpu().numpy() >= 0).any()):
            raise ZcUnavailable("the stage split with k = all did not give every lookup of the door's rows to the 5090")
        if int(meta[3]) != len(staged) or int(meta[1]) != 0:
            raise ZcUnavailable(f"stage split k={int(meta[3])} (want {len(staged)}), setup overflow {int(meta[1])}")
        if ref is None:
            S = sim if sim is not None else sim_lib()
            ref, rc = _sim_total(S, x, slots, w, zc.arenas[l], zc.R, zc.H, zc.n_ff, zc_word(zc.a16, getattr(zc, "wfmt", 0)))
            if rc != 0:
                raise ZcUnavailable(f"host build rc={rc}")
        eq, rel = _compare(total.cpu(), ref)
        msg = (f"layer {l} door rows {staged} staged (k=all) x {T} tokens vs the door reference: bit-equal {eq * 100:.3f}% "
               f"max_rel {rel:.2e} (tolerance >= {STAGE_TEST_MIN_EQ * 100:.1f}% / < {STAGE_TEST_MAX_REL:.0e}){probe}")
        if not (eq >= STAGE_TEST_MIN_EQ and rel < STAGE_TEST_MAX_REL):
            why = msg
    except Exception as e:  # noqa: BLE001 -- named; only the staged share goes off
        why = f"{type(e).__name__}: {e}"
    if why:
        zc.stage = False
        zc.stage_reason = f"compute self-test failed: {why}"
        zc._fill_stage_rows(None)
        zc._push_tables()
        logger.error("%s COMPUTE SELF-TEST FAILED -> STAGING OFF (%s); the owner-table zero-copy and the server keep running", STAGE_MARK,
                     why)
        return False, why
    logger.info("%s compute self-test PASSED: %s", STAGE_MARK, msg)
    return True, msg


def _sim_total(S, x, slots: np.ndarray, w, rows_of, n_tab: int, H: int, n_ff: int, a16: int = 1):
    """The host build of the slot path (bit-identical to the AVX2 door) over ``slots`` -> (fp32 [T, H], rc); ``a16`` = the
    arithmetic: the mode word, or an already joined zc_word (mode | wfmt << 8, formhp-expfmt-1030)."""
    import torch

    T = int(slots.shape[0])
    sp = build_split(slots, w.numpy(), np.full(n_tab, OWNER_HOST))
    p = sp.parts[OWNER_HOST]
    items = [rows_of[int(r)] for r in p["items"]]
    ref = torch.empty(T, H, dtype=torch.float32)
    arr = lambda ct, v: (ct * len(v))(*v)  # noqa: E731
    ew = torch.from_numpy(p["ent_w"].copy())
    rc = S.formhp_zc_sim_run(x.view(torch.int16).data_ptr(), T, H, n_ff, len(items),
                             arr(ctypes.c_uint64, [e.gu.data_ptr() for e in items]), arr(ctypes.c_uint64, [e.down.data_ptr() for e in items]),
                             arr(ctypes.c_float, [e.sg for e in items]), arr(ctypes.c_float, [e.su for e in items]),
                             arr(ctypes.c_float, [e.sd for e in items]), arr(ctypes.c_int32, p["item_start"].tolist()),
                             arr(ctypes.c_int32, p["item_count"].tolist()), arr(ctypes.c_int32, p["ent_tok"].tolist()), ew.data_ptr(),
                             arr(ctypes.c_int32, p["row_ptr"].tolist()), arr(ctypes.c_int32, p["row_ent"].tolist()), ref.data_ptr(),
                             int(a16))
    return ref, int(rc)


#: nemochonk-1223: two results of nothing are equal on any card -- an empty reserve row, or one without its scales, tests no kernel
_NOTHING = "layer %d row(s) %s compute only zeros: an empty row, or one without its scales -- nothing was tested"


def _compare(out, ref) -> Tuple[float, float]:
    """(share of bit-equal elements, max relative error)."""
    import torch

    eq = float((out.view(torch.int32) == ref.view(torch.int32)).double().mean())
    rel = float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
    return eq, rel


def attach_host_zc(cpu_arenas, *, device, layers: int, hidden: int, top_k: int, max_rows: int, door_runtime=None,
                   share=None) -> Optional[ZcHost]:
    """formhp-zc-1027: build the 5090's ZcHost over the CPU tier's arenas (default ON, ``FLLIPER_FORMHP_ZC``), run :func:`selftest`,
    install it for the store hook and the round tick. None = off (named): the door keeps every CPU lookup."""
    import torch

    if not _env_on("FLLIPER_FORMHP_ZC", True):
        logger.info("%s off (FLLIPER_FORMHP_ZC=0): the CPU door computes every CPU-tier lookup", MARK)
        return None
    dev = torch.device(device)
    if dev.type != "cuda" or not cpu_arenas:
        logger.info("%s off: %s", MARK, "not a CUDA card" if dev.type != "cuda" else "no CPU tier arenas in this process")
        return None
    try:
        fmt_path = zc_wfmt() < 0
    except ZcUnavailable as exc:
        logger.info("%s off: %s", MARK, exc)
        return None
    sh = share if share is not None else (_SHARE if peers_enabled(fmt_path) else None)
    keep = []
    if fmt_path:
        # formhp-peerzc-1031: the format path's views must be device-addressable: page-lock + map the arena mappings first (the cold
        # stream's pin runs a second later and finds them registered). The 3080s share the same board as for the slot kernels.
        try:
            check_zc_card(dev)
            rep = register_arenas(cpu_arenas)
            keep = rep["keep"]
            logger.info("%s format path (the expert format's own kernel over the mapped CPU rows): %d arena mapping(s) page-locked + mapped "
                        "for the views (%.2f GiB, %d refused%s); the 3080s %s", MARK, rep["registered"], rep["bytes"] / 2**30,
                        rep["failed"], f": {rep['error']}" if rep["error"] else "",
                        "share it over the board (their own format path, READY after their card self-test)" if sh is not None else
                        "are off (no shared board)")
        except Exception as exc:  # noqa: BLE001 -- named off, never a dead boot
            logger.error("%s format path OFF (%s: %s): the CPU door computes every CPU-tier lookup", MARK, type(exc).__name__,
                         str(exc)[:300])
            return None
    try:
        zc = ZcHost(cpu_arenas, device=dev, layers=layers, hidden=hidden, top_k=top_k, max_rows=max_rows,
                    z_max=_env_int("FLLIPER_FORMHP_ZC_ZMAX", 16), lib_obj=lib(),
                    plan_every=_env_int("FLLIPER_FORMHP_ZC_PLAN_EVERY", 32), share=sh)
        ok, why = (selftest_fmt(zc) if zc.fmt_path else selftest(zc))
    except Exception as exc:  # noqa: BLE001 -- formhp-coldh2d-1031: the format path is new on the metal: named off, never a dead boot
        if not fmt_path:
            raise
        logger.error("%s format path OFF (%s: %s): the CPU door computes every CPU-tier lookup", MARK, type(exc).__name__,
                     str(exc)[:300])
        return None
    if not ok:
        logger.error("%s selftest=FAILED(%s) -> off: the CPU door computes every CPU-tier lookup", MARK, why)
        return None
    selftest_staged(zc)  # review Z-1: a failure turns only the staged share off (logged inside), never the ZC owner path
    arm_beside(zc)
    if door_runtime is not None and getattr(door_runtime, "tiers", None):
        from flliper.srt.layers.moe.formhp_door_runtime import cost_fit

        tier0 = door_runtime.tiers[0]
        state = {"prev": None}

        def _door_measure():
            """The door since the last plan (delta of its cost histogram): the MEAN fit (what the window pays) and the mean request
            time -- the CPU tier's measured work per layer request."""
            try:
                now = tier0.cost_hist()
                prev, state["prev"] = state["prev"], now
                if prev is None:
                    return None
                return door_measure(now[0] - prev[0], now[1] - prev[1], cost_fit)
            except Exception:  # noqa: BLE001 -- the model keeps its last value
                return None

        zc.door_measure_fn = _door_measure
    zc._reg_keep = keep
    install(zc)
    logger.info("%s selftest=PASSED %s -> ON: rows mapped %d of %d (+ %d empty pinned reserve rows on the lattice: owned once a demotion "
                "fills them, nemochonk-1219 e27), z_max %d per layer, plan every %d rounds (host link %.1f GB/s, "
                "shared uplink %.1f GB/s measured 08:53Z); 3080s %s", MARK, why, int(zc.ok_h.sum()), zc.L * zc.R,
                int((zc._lat_h & ~zc.ok_h).sum()), zc.z_max, zc.plan_every,
                zc.model.link_gbps[OWNER_HOST], zc.model.uplink_gbps,
                "over the shared board once their card self-test writes READY (link %.1f GB/s each, existing load %.2f ms a layer)"
                % (MEASURED_PEER_GBPS, MEASURED_PEER_BASE_MS) if sh is not None else
                "off (no shared board: FLLIPER_FORMHP_ZC_PEERS=0 or (format path) FLLIPER_FORMHP_ZC_PEERS_FMT=0 or the peer cold share did not open)")
    return zc


# =====================================================================================================================
# formhp-zc3-1027: the 3080s' share -- every GPU computes CPU-tier experts zero-copy
# (the door was the bottleneck, door_wait 3-10 ms steady, while the 3080s ran 56-61 % in decode and computed no CPU expert)
# =====================================================================================================================
_SHARE = None


def set_share(share) -> None:
    """formhp_construct: the rank's ColdShare (the CPU arena itself, mapped MAP_SHARED and page-locked in every process) -- the host's
    ZcHost writes its zc board, each peer's PeerZc reads it. None = no board (the 5090 alone)."""
    global _SHARE
    _SHARE = share


def get_share():
    return _SHARE


#: formhp-zcpeer-1027: zc_ctl[ZC_CTL_PEER_COMPUTE + seat] = the 3080's measured COMPUTE per layer (ns, FORMHP-PEERGRAPH
#: compute_layer_us median), written by the peer after each PEERGRAPH line; 0 = not measured yet
ZC_CTL_PEER_COMPUTE = 4

#: formhp-zca16-1029 (Q1 MUSS 3): the ARITHMETIC of each card's
#: zero-copy share, written by the HOST into the board before it goes active -- zc_ctl[ZC_CTL_ARITH_HOST] = the 5090's, zc_ctl[ZC_CTL_ARITH_SEAT
#: + seat] = each 3080's. A 3080 never decides it itself (no CPU self-test there): it captures with the arithmetic its environment names
#: and goes READY only when the host's word for its seat is the same; otherwise it stays OFF (the host never plans a row for it), never
#: READY with another arithmetic. Codes are the activation bit widths, open for more: a16 (W4A16, fp32/bf16 activations), a8 (Q8_0, the
#: explicit A/B only), a4 (W4A4 -- planned on wip/formhp-exprec-1029, not implemented in the assist: a card assigned a4 stays OFF).
ZC_CTL_ARITH_HOST = 6
ZC_CTL_ARITH_SEAT = 7  # 7 = seat 0, 8 = seat 1


def _seat_word(sh: Any, seat: int, word: int) -> int:
    """formhp-npeer-1104: the board index of seat ``seat``'s control word (``formhp_peer_cold.zc_seat_word``): the v2 index on a board of host +
    two peers (unchanged: ready [s], rows [2 + s], ZC_CTL_PEER_COMPUTE + s, ZC_CTL_ARITH_SEAT + s), the seat's own block on a v3 board."""
    from flliper.srt.layers.moe import formhp_peer_cold as _pc

    return _pc.zc_seat_word(int(seat), int(word), int(getattr(sh, "n_cards", _pc.N_CARDS)))


ZC_ARITH_A16, ZC_ARITH_A8, ZC_ARITH_A4 = 16, 8, 4
#: formhp-peerzc-1031: the FORMAT path (wfmt < 0) computes with its format's own kernel on every card -- one activation word for it, whatever
#: this process's CPU tier arithmetic (the GGUF tier's ``a8`` and a 3080's environment default ``a16`` must not differ there)
ZC_ARITH_FMT = 1
ZC_ARITH_NAMES = {ZC_ARITH_A16: "a16", ZC_ARITH_A8: "a8(q8_0)", ZC_ARITH_A4: "a4", ZC_ARITH_FMT: "fmt"}
#: the arithmetics the assist kernels can compute (formhp_zc_kernels.cu: a16 = 1 / 0)
ZC_ARITH_SUPPORTED = (ZC_ARITH_A16, ZC_ARITH_A8)


def arith_code(a16: bool, wfmt: Optional[int] = None) -> int:
    """The board word: activation bits | weight block format << 8 (formhp-expfmt-1030: a 3080 whose CPU rows were built for another
    expert format never goes READY; NVFP4 = wfmt 0 = the words as before). ``wfmt`` None = this process's format."""
    f = zc_wfmt() if wfmt is None else int(wfmt)
    if f < 0:
        # formhp-coldh2d-1031: the format path -- a word no slot kernel computes; formhp-peerzc-1031: the same word on the host and on
        # every 3080 that wired the format path (host and peers READY only with exactly this word, as for the slot kernels)
        return ZC_ARITH_FMT | (0xFF << 8)
    return (ZC_ARITH_A16 if a16 else ZC_ARITH_A8) | (f << 8)


def arith_name(code: int) -> str:
    c = int(code)
    base = c & 0xFF
    nm = ZC_ARITH_NAMES.get(base, f"unset({c})" if c == 0 else f"unknown({c})")
    return nm if (c >> 8) == 0 else f"{nm}/wfmt{c >> 8}"


def env_arith() -> int:
    """The arithmetic the ENVIRONMENT names for the assist (identical in every process): ``FLLIPER_FORMHP_CPU_ARITH`` (w4a16 default /
    q8 by explicit choice; legacy ``FLLIPER_FORMHP_CPU_W4A16=0``) through ``formhp_cpu_nvfp4_avx2.requested_arith``. No self-test, no library -- what a 3080 captures with (the host's tier_kernel decides the same or stops)."""
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

    return ZC_ARITH_A16 if _k.requested_arith()[0] == _k.ARITH_W4A16 else ZC_ARITH_A8  # the activation bits (no format)


def card_arith(seat: Optional[int], host_code: int) -> int:
    """The arithmetic the host assigns to a card (``seat`` None = the 5090). Today every card computes the CPU tier's arithmetic;
    wip/formhp-exprec-1029 fills this per card (5090 w4a4 by default, 3080 w4a16) -- only this function and the codes above change."""
    return int(host_code)


def publish_zc_arith(share, *, host_a16: bool, seats: Optional[Sequence[int]] = None) -> Dict[str, int]:
    """HOST, before the board goes active (``ColdShare.publish``): the arithmetic of the 5090's and of every 3080's share (``seats`` None = every
    peer seat of the board, formhp-npeer-1104; (0, 1) on the v2 board as before)."""
    host = arith_code(bool(host_a16))  # formhp-expfmt-1030: | the host's expert block format << 8
    out = {"host": card_arith(None, host)}
    share.zc_ctl[ZC_CTL_ARITH_HOST] = out["host"]
    if seats is None:
        seats = tuple(range(int(getattr(share, "n_cards", 3)) - 1))
    for s_ in seats:
        out[f"seat{int(s_)}"] = card_arith(int(s_), host)
        share.zc_ctl[_seat_word(share, int(s_), 3)] = out[f"seat{int(s_)}"]
    logger.info("%s arithmetic on the board: %s (the 3080s go READY only with exactly their word)", MARK,
                " ".join(f"{k}={arith_name(v)}" for k, v in out.items()))
    return out


def publish_peer_compute(seat: int, compute_layer_us: Optional[float]) -> bool:
    """Peer side: its compute per layer onto the board (no-op without a board / a value)."""
    sh = _SHARE
    if sh is None or compute_layer_us is None or not (0 <= int(seat) < int(getattr(sh, "n_cards", 3)) - 1):
        return False
    try:
        sh.zc_ctl[_seat_word(sh, int(seat), 2)] = int(max(0.0, float(compute_layer_us)) * 1000.0)
        return True
    except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
        return False


def _peer_compute_base_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_ZC_PEER_COMPUTE_BASE.get())
    except Exception:  # noqa: BLE001
        return True


def host_split_reference(owner_row: np.ndarray, cpu_slots: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """zc_split_kernel on the host: (door, 5090) -- a row any GPU owns leaves the door, the 5090 takes owner 1."""
    v = np.asarray(cpu_slots)
    R = int(owner_row.shape[0])
    valid = (v >= 0) & (v < R)
    o = np.where(valid, owner_row[np.clip(v, 0, R - 1)], OWNER_CPU)
    return np.where(o != OWNER_CPU, -1, v).astype(np.int32), np.where(o == OWNER_HOST, v, -1).astype(np.int32)


def peer_split_reference(ring: np.ndarray, owner_tabs: np.ndarray, round_no: int, layer: int, cpu_slots: np.ndarray,
                         me: int) -> np.ndarray:
    """zc_peer_split_kernel on the host: the rows of ``cpu_slots`` this 3080 (owner ``me``) computes in round ``round_no`` -- only an
    ANNOUNCED round (ring entry ((round + 1) << 1) | table) and only rows the announced table gives to ``me``."""
    v = np.asarray(cpu_slots)
    rn = int(round_no)
    e = int(ring[rn % ZC_RING]) if rn >= 0 else 0
    if rn < 0 or (e >> 1) != rn + 1:
        return np.full(v.shape, -1, dtype=np.int32)
    own = owner_tabs[e & 1, int(layer)]
    R = int(own.shape[0])
    valid = (v >= 0) & (v < R)
    mine = valid & (own[np.clip(v, 0, R - 1)] == me)
    return np.where(mine, v, -1).astype(np.int32)


class PeerZc:
    """A 3080's zero-copy share of the CPU tier in a decode window (formhp-zc3-1027).

    Each 3080 maps the SAME CPU arena (the ColdShare memfd, page-locked in its process by open_cold_share): device pointers per row are
    fixed (the rows' byte offsets never move; a swap writes in place). Per layer, after its resident Marlin pass, the peer's window runs
    the split kernel (the rows the announced owner table gives to THIS card, their scales copied from the board), the slot kernels of
    stage B and the combine-add INTO its fp32 partial -- the share rides the normal partial back to the host (no extra round trip).

    Consistency (no window ever runs on two owner tables): the host switches tables only at a plan (into the inactive one), announces
    every captured round on the ring BEFORE its first request and gives a rewritten row back to the door in both tables at the fenced
    round boundary; the peer reads ring + table + scales live (volatile, mapped) after the request flag. The host's split takes exactly
    the rows of that table out of the door request; an eager host round is never announced -> the peers add nothing, the door has all.
    Activation is lazy (the host publishes the arena after the boot agreement): the first round start after ``share.active`` builds the
    tables, runs the card self-test and writes READY -- only then does the host plan rows for this card.

    formhp-peerzc-1031 -- the FORMAT path (``zc_wfmt() < 0``: GGUF, grouped / AWQ ...): no slot kernels, no row tables. The card computes
    through the boot format's own kernel (``ops.zc_row_moe``) over ONE mapped strided view per layer of the shared arena
    (:meth:`_build_views`); the geometry -- PER LAYER: its own row shapes and pitch (formhp-coldshape-1031) -- comes from the board's layout (``ColdShare.regions`` / ``geometry_of``) because the captured window bakes the view's
    address before the host published; at activation a row counts only if the host's published offsets sit on that lattice
    (``ColdShare.fmt_rows_ok``, the same function the host's plan uses). Everything else -- split kernel, owner tables, ring, scales on the
    board, READY word, the fp32 / bf16 partial -- is the slot path's, unchanged."""

    def __init__(self, share, *, device, seat: int, hidden: int, top_k: int, max_rows: int, z_max: int = 16,
                 lib_obj: Optional[ctypes.CDLL] = None, ptr_fn=None):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.share = share
        self.seat = int(seat)
        if self.seat not in (0, 1):
            raise ZcUnavailable(f"peer seat {seat}: the board has owner codes for seats 0 and 1 only")
        self.me = OWNER_PEER1 + self.seat
        self.L, self.R = int(share.L), int(share.R)
        if self.R > ZC_RMAX:
            raise ZcUnavailable(f"{self.R} CPU rows in a layer exceed the setup kernel's row map ({ZC_RMAX})")
        self.H, self.k, self.max_rows = int(hidden), int(top_k), int(max_rows)
        self.z_max = max(1, min(int(z_max), ZC_ZMAX_CAP))
        # nemochonk-1219 (e1): the intermediate size is the down rows' K ([n_embd, n_ff / 64, B]); a board-only share has no rows
        _dsh = tuple(getattr(share, "down_shape", ()) or ())
        self.n_ff = int(_dsh[1]) * 64 if len(_dsh) >= 2 else int(share.gu_shape[0]) // 2
        self.lib = lib_obj
        self.ptr_fn = ptr_fn
        d, L, R = self.device, self.L, self.R
        i64, f32 = torch.int64, torch.float32
        self.tab_gu = torch.zeros((L, R), dtype=i64, device=d)
        self.tab_dn = torch.zeros((L, R), dtype=i64, device=d)
        self.tab_sg = torch.zeros((L, R), dtype=f32, device=d)
        self.tab_su = torch.zeros((L, R), dtype=f32, device=d)
        self.tab_sd = torch.zeros((L, R), dtype=f32, device=d)
        self.meta = torch.zeros((L, 4 + 4 * ZC_ZMAX_CAP), dtype=torch.int32, device=d)
        n = self.max_rows * self.k
        self.ent_slot = torch.zeros(n, dtype=torch.int32, device=d)
        # formhp-zca16-1029 (Q1 MUSS 3): NOT this process's CPU self-test -- the environment's arithmetic; the host's word decides READY
        self.arith = env_arith()
        _alloc_workspaces(self, n, d, a16=(self.arith == ZC_ARITH_A16))
        #: formhp-peerzc-1031: the format path (formhp-generic-1031 had refused it here BEFORE the capture, so the peer kept its graph; it is
        #: wired now: everything the capture bakes -- the views, the kernels' caches -- exists before it, or the attach is refused by name)
        self.fmt_path = self.wfmt < 0
        self._views: Dict[int, Tuple[Any, Any, int, int, int, int, int]] = {}
        self._part: Dict[int, Any] = {}
        self.view_fn = mapped_view
        if self.fmt_path:
            check_zc_card(d)   # the format's zero-copy kernel for THIS card (sm_86 ...), or refused by name
        self.zc_out = torch.full((n,), -1, dtype=torch.int32, device=d)
        self.round_t = torch.zeros(1, dtype=i64, device=d)  # the eager loop's round (the graph reads its d_state ROUND word)
        self.ok_h = np.zeros((L, R), dtype=bool)
        self.p_ring = self.p_owner = self.p_scale = 0
        self.base_dev = 0
        if self.lib is not None or self.ptr_fn is not None:
            # the board's device addresses NOW (the share is open and page-locked since open_cold_share; its addresses never move):
            # the captured window bakes them -- only the rows' tables wait for the host's publish (fixed-address tensors)
            self.base_dev = self._dev_ptr(int(share.base_ptr()))
            if self.base_dev == 0:
                raise ZcUnavailable("the shared arena is not mapped for this card (cudaHostGetDevicePointer refused: not page-locked?)")
            self.p_ring, self.p_owner, self.p_scale = (self._board_ptr(self.base_dev, share.zc_ring),
                                                       self._board_ptr(self.base_dev, share.zc_owner),
                                                       self._board_ptr(self.base_dev, share.zc_scale))
        if self.fmt_path:
            self._build_views()
            self._fmt_stage_make()
        self.ready = False
        self.failed: Optional[str] = None
        self.rows_mapped = 0
        self.last_rows = 0
        self.windows = 0

    #: formhp-generic-1031: ZcHost.compute / add branch on it (an instance attribute since formhp-peerzc-1031; False for the slot kernels)
    fmt_path = False
    _dev_ptr = ZcHost._dev_ptr
    _args = ZcHost._args
    compute = ZcHost.compute
    add = ZcHost.add
    _fmt_compute = ZcHost._fmt_compute
    _fmt_stage_make = ZcHost._fmt_stage_make

    def _build_views(self) -> None:
        """formhp-peerzc-1031: per planned layer region ONE mapped strided view of the shared arena (gu + down), slot = row of the layer
        (r0 = 0): the very tuple shape ``ZcHost._fmt_compute`` reads. Built at ATTACH (the capture bakes the addresses); refused by name
        when the board's layout carries no region table or the driver cannot address the arena from a kernel."""
        sh = self.share
        reg = sh.regions()
        if not reg:
            raise ZcUnavailable("the shared arena's layout carries no region table: the format path's mapped views cannot be planned "
                                "before the capture")
        if self.base_dev == 0:
            raise ZcUnavailable("the shared arena has no device address (no device pointer function)")
        if self.device.type == "cuda":
            ok, why = device_visible(self.base_dev)
            if not ok:
                raise ZcUnavailable(f"the shared arena is not page-locked + mapped for this card ({why}): the format's kernel cannot "
                                    f"read it in place")
        for l, (start, n) in sorted(reg.items()):
            if not 0 <= l < self.L:
                continue
            gsh, dsh, pitch, doff = sh.geometry_of(l)   # formhp-coldshape-1031: this layer's own row form and pitch (GGUF: per layer)
            n = min(int(n), self.R)
            gp0 = int(self.base_dev) + int(start)
            dp0 = gp0 + int(doff)
            gv = self.view_fn(gp0, (n,) + gsh, (pitch,) + _inner_strides(gsh), self.device)
            dv = self.view_fn(dp0, (n,) + dsh, (pitch,) + _inner_strides(dsh), self.device)
            self._views[l] = (gv, dv, 0, gp0, pitch, dp0, pitch)
        if not self._views:
            raise ZcUnavailable("no layer of the shared arena has a planned region")

    def warm_fmt(self, *, tokens: Sequence[int] = ()) -> Tuple[bool, str]:
        """formhp-peerzc-1031, BEFORE the capture: run the format's kernel once per layer view (one live lane, one dead lane set) at every
        window size the graphs use -- the JIT / Triton compile, the per-layer arena blocks and the kernels' constant tables are built
        outside a captured stream (a capture may not compile, load a module or copy from pageable memory). The arena may hold anything at
        this point (the host may still be relocating): only the launch matters, never the result. Raises ZcUnavailable by name."""
        torch = self.torch
        d = self.device
        tokens = tuple(tokens) or WARM_TOKENS   # the peer graph's row counts (formhp_peer_graph: 1..8, 16, 24, 32, 40, 48)
        sizes = sorted({1, int(self.max_rows)} | {int(t) for t in tokens if 0 < int(t) <= self.max_rows})
        try:
            for l in sorted(self._views):
                for T in sizes:
                    x = torch.zeros(T, self.H, dtype=torch.bfloat16, device=d)
                    slots = torch.full((T, self.k), -1, dtype=torch.int32, device=d)
                    slots[:, 0] = 0
                    w = torch.ones(T, self.k, dtype=torch.float32, device=d)
                    self._fmt_compute(l, x, slots, w)
            if d.type == "cuda":
                torch.cuda.synchronize(d)
        except Exception as exc:  # noqa: BLE001 -- named: this card's assist stays off, the peer keeps its graph without a zc op
            raise ZcUnavailable(f"format path warm-up failed ({type(exc).__name__}: {str(exc)[:200]})") from exc
        return True, f"{len(self._views)} layer views warm at window sizes {sizes}"
    #: formhp-d2d-1029 (FORMHP-ZC-FOLD): the bf16 partial's share in one launch, armed by ``fold_selftest`` (before the peer's capture)
    fold_ok = False
    fold_why = "not tested"

    def add_bf16(self, layer: int, h_wire, zc_slots, w, part) -> None:
        """The combine straight into the bf16 partial [T, H] (contiguous): ``acc.zero_(); add(acc); part.add_(acc)`` in one kernel."""
        if part.dtype != self.torch.bfloat16 or not part.is_contiguous():
            raise ZcUnavailable(f"bf16 fold into a {part.dtype} partial (contiguous={part.is_contiguous()})")
        if self.fmt_path:
            # formhp-peerzc-1031: the format kernel's fp32 share goes into the bf16 partial in ONE op (torch rounds fp32 -> bf16 once, as
            # the three steps' last add_ does; no zero_ + add into a scratch)
            p = self._part.pop(int(layer), None)
            if p is None:
                p = self._fmt_compute(int(layer), h_wire, zc_slots, w)
            part.add_(p)
            return
        L = _slot_lib(self.lib)
        a = self._args(layer, h_wire, zc_slots, w.contiguous(), None)
        rc = L.formhp_zc_slot_add_bf16(ctypes.byref(a), ctypes.c_void_p(part.data_ptr()),
                                       ctypes.c_void_p(self.torch.cuda.current_stream(self.device).cuda_stream))
        if rc != 0:
            raise ZcUnavailable(f"formhp_zc_slot_add_bf16 rc={rc} (layer {layer})")

    def counted(self, layer: int, rows: int):
        """v100-1225 (FORMHP-ROUND-TALLY): the places of the layer that was computed last, ``[rows, k]`` -- until the next one's split."""
        return (self.zc_out[: rows * self.k].view(rows, self.k),)

    def layer_bf16(self, layer: int, h, cpu_slots, w, part, round_t) -> None:
        """:meth:`layer` for a bf16 partial with the fold: split, the slot kernels, ONE combine into ``part``. Capturable."""
        mine = self.split(layer, cpu_slots, round_t)
        ww = w if (w.dtype == self.torch.float32 and w.is_contiguous()) else w.float().contiguous()
        self.compute(layer, h, mine, ww)
        self.add_bf16(layer, h, mine, ww, part)

    def fold_selftest(self, *, seed: int = 1029) -> Tuple[bool, str]:
        """On THIS card, before the capture: the fold against the three steps it replaces on synthetic slot outputs (the layer-0 meta /
        ws_y / slots of this workspace, restored afterwards): rows 1 / max, lanes inside / outside the row map, a window with no ZC lane
        (meta[2] = 0), partials with -0.0 / NaN / inf / denormal bf16 patterns. Every bf16 bit must equal. Sets ``fold_ok``."""
        torch = self.torch
        try:
            if not _fold_enabled():
                self.fold_ok, self.fold_why = False, "off (FLLIPER_FORMHP_ZC_FOLD=0)"
                return False, self.fold_why
            if self.fmt_path:
                return self._fold_selftest_fmt(seed)
            L = _slot_lib(self.lib)
            if getattr(L, "formhp_zc_slot_add_bf16", None) is None:
                self.fold_ok, self.fold_why = False, "library without formhp_zc_slot_add_bf16"
                return False, self.fold_why
            d, H, k = self.device, self.H, self.k
            g = torch.Generator().manual_seed(int(seed))
            saved = (self.meta[0].clone(), self.ws_y.clone())
            cases = 0
            try:
                for T in sorted({1, self.max_rows}):
                    for owned in (1, 0):
                        slots = torch.randint(-1, self.R + 2, (T, k), generator=g, dtype=torch.int32)
                        w = (torch.rand(T, k, generator=g) + 0.01).float()
                        bits = torch.randint(-32768, 32768, (T, H), generator=g, dtype=torch.int32).to(torch.int16)
                        bits.view(-1)[:5] = torch.tensor([-32768, 0x7FC1, 0x7F80, 0x0001, -32767], dtype=torch.int16)
                        part = bits.view(torch.bfloat16).to(d)
                        self.ws_y[: T * k * H].copy_((torch.randn(T * k * H, generator=g) * 0.25).to(d))
                        self.meta[0].zero_()
                        self.meta[0, 2] = owned * 3
                        s_d, w_d, h_d = slots.to(d), w.to(d), torch.zeros(T, H, dtype=torch.bfloat16, device=d)
                        ref = part.clone()
                        acc = torch.zeros(T, H, dtype=torch.float32, device=d)
                        self.add(0, h_d, s_d, w_d, acc)
                        ref.add_(acc)
                        got = part.clone()
                        self.add_bf16(0, h_d, s_d, w_d, got)
                        torch.cuda.synchronize(d)
                        if not tol_pair(ref.cpu(), got.cpu())[0]:   # formhp-p2b-1107: a tolerance, not bits
                            n = int((ref.view(torch.int16) != got.view(torch.int16)).sum())
                            self.fold_ok, self.fold_why = False, f"{n} bf16 words differ at rows {T} owned={owned}"
                            return False, self.fold_why
                        cases += 1
            finally:
                self.meta[0].copy_(saved[0])
                self.ws_y.copy_(saved[1])
                torch.cuda.synchronize(d)
            self.fold_ok, self.fold_why = True, f"{cases} cases bit-identical to zero_ + combine + add_"
            return True, self.fold_why
        except Exception as exc:  # noqa: BLE001 -- the three-step add serves, by name
            self.fold_ok, self.fold_why = False, f"{type(exc).__name__}: {exc}"
            return False, self.fold_why

    def _fold_selftest_fmt(self, seed: int) -> Tuple[bool, str]:
        """formhp-peerzc-1031: the format path's fold (``part.add_(share)``) against the three steps it replaces (``acc = 0; acc += share;
        part += acc``) on partials with every bf16 bit class (-0.0 / NaN / inf / denormal) and shares with NaN / inf / exact zeros: every
        bf16 word equal -- but the SIGN of an exact zero (``-0.0 + 0.0`` vs ``-0.0 + -0.0``; no kernel output of the formats starts below +0.0
        and a sum of a zero partial and a zero share is added on to a fp32 total, where the sign of zero never reaches a bit of a non-zero)."""
        torch = self.torch
        d, H = self.device, self.H
        g = torch.Generator().manual_seed(int(seed))
        cases = 0
        for T in sorted({1, int(self.max_rows)}):
            bits = torch.randint(-32768, 32768, (T, H), generator=g, dtype=torch.int32).to(torch.int16)
            bits.view(-1)[:5] = torch.tensor([-32768, 0x7FC1, 0x7F80, 0x0001, -32767], dtype=torch.int16)
            part = bits.view(torch.bfloat16).to(d)
            share = (torch.randn(T, H, generator=g) * 0.25).to(d)
            share.view(-1)[:4] = torch.tensor([0.0, float("nan"), float("inf"), -float("inf")], device=d)
            ref = part.clone()
            acc = torch.zeros(T, H, dtype=torch.float32, device=d)
            acc.add_(share)
            ref.add_(acc)
            got = part.clone()
            got.add_(share)
            if d.type == "cuda":
                torch.cuda.synchronize(d)
            a, b = ref.view(torch.int16).cpu(), got.view(torch.int16).cpu()
            both_zero = (ref.float().cpu() == 0) & (got.float().cpu() == 0)
            bad = int(((a != b) & ~both_zero).sum())
            if bad:
                self.fold_ok, self.fold_why = False, f"{bad} bf16 words differ at rows {T}"
                return False, self.fold_why
            cases += 1
        self.fold_ok, self.fold_why = True, f"{cases} cases equal to zero_ + add + add_ (format path)"
        return True, self.fold_why

    #: nemochonk-1223: what :meth:`test_before_capture` said when it passed ("" = not run: the activation tests)
    tested = ""

    def test_before_capture(self, probe: Mapping[str, Any], *, sim=None) -> Tuple[bool, str]:
        """nemochonk-1223: the card self-test BEFORE this card's round graphs are recorded, on the rows the host named (:func:`probe_rows`) -> (passed, what).

        Before, it ran at the first round after the host's publication, on the first two rows of the arena. Qwen 92787686a3, the CPU tier empty and its reserve pinned, 23.12.: both
        3080s "card self-test FAILED: layer 0 rows [0, 1] x 7 tokens: bit-equal 85.714%" -- one token of seven, a different error on each card -- while the 5090's first K/V step copied 920
        experts into the reserve in the same second (FORMHP-KVELASTIC grow ... converted=920 ms=655.2), layer 0's first two rows first: the rows changed under the test. And the 64 round graphs
        had been recorded with the zero-copy steps long before (296 MiB a card instead of 150), for a card the host then never gave a row."""
        l = probe.get("layer")
        if l is None:
            return False, str(probe.get("what") or "the host named no row")
        for r, og, od, *_ in probe["rows"]:
            self.tab_gu[int(l), int(r)], self.tab_dn[int(l), int(r)] = int(self.base_dev) + int(og), int(self.base_dev) + int(od)
        try:
            ok, why = peer_selftest_fmt(self, probe=probe) if self.fmt_path else peer_selftest(self, sim=sim, probe=probe)
        finally:                                             # the tables are the publication's
            for r, *_ in probe["rows"]:
                self.tab_gu[int(l), int(r)] = self.tab_dn[int(l), int(r)] = 0
        why = f"{why} ({probe['what']})"
        if ok:
            self.tested = why
        return ok, why

    def _board_ptr(self, base_dev: int, arr: np.ndarray) -> int:
        return int(base_dev) + (int(arr.ctypes.data) - int(self.share.base_ptr()))

    def activate(self, sim=None) -> bool:
        """Once the host published the arena: the row tables, the card self-test, READY on the board. Idempotent; a failure is named
        once and final (the host never plans a row for this card)."""
        if self.ready or self.failed is not None:
            return self.ready
        sh = self.share
        if not getattr(sh, "active", False):
            return False
        try:
            bd = self.base_dev
            if bd == 0:
                raise ZcUnavailable("the shared arena is not mapped for this card")
            offs = np.asarray(sh.offs)
            ok = (offs[..., 0] >= 0) & (offs[..., 1] >= 0)
            t = self.torch
            if self.fmt_path:
                # formhp-peerzc-1031: no row tables -- the views were planned and baked at attach; a row counts only on the planned
                # lattice (the host's plan reads the same function), everything else stays with the door / the other cards
                ok = ok & sh.fmt_rows_ok()
            else:
                gu = np.where(ok, bd + offs[..., 0], 0).astype(np.int64)
                dn = np.where(ok, bd + offs[..., 1], 0).astype(np.int64)
                self.tab_gu.copy_(t.from_numpy(gu))
                self.tab_dn.copy_(t.from_numpy(dn))
            self.ok_h = ok
            self.rows_mapped = int(ok.sum())
            # formhp-zca16-1029 (Q1 MUSS 3): the host's arithmetic for THIS card, or OFF -- never READY with another one
            if int(self.seat) >= ZC_OWNER_SEATS:   # formhp-npeer-1104: no owner code for this seat in the zero-copy kernels
                raise ZcUnavailable(f"seat {self.seat} has no owner code in the zero-copy kernels (OWNER_PEER1 / OWNER_PEER2 = seats 0 / 1 only; "
                                    f"formhp-npeer-1104 gap: generic owner codes) -- this card's CPU-tier share stays with the door")
            want = int(sh.zc_ctl[_seat_word(sh, self.seat, 3)])
            mine = arith_code(bool(self.a16), getattr(self, "wfmt", None))
            if want != mine:
                raise ZcUnavailable(f"arithmetic mismatch: the host assigns {arith_name(want)} to seat {self.seat}, this card's captured "
                                    f"assist computes {arith_name(mine)} (FLLIPER_FORMHP_CPU_W4A16 must be the same in every process)")
            if self.tested:
                why = self.tested        # before the capture, on rows nobody wrote to then; now the K/V ladder may be filling any of them (see test_before_capture)
            else:
                good, why = peer_selftest_fmt(self) if self.fmt_path else peer_selftest(self, sim=sim)
                if not good:
                    raise ZcUnavailable(f"card self-test FAILED: {why}")
            sh.zc_ctl[_seat_word(sh, self.seat, 1)] = self.rows_mapped
            sh.zc_ctl[_seat_word(sh, self.seat, 0)] = ZC_READY
            self.ready = True
            logger.info("%s peer seat %d selftest=PASSED %s -> READY: %d rows of the shared arena mapped, z_max %d per layer -- the host "
                        "plans this card's share from its next plan on", MARK, self.seat, why, self.rows_mapped, self.z_max)
        except Exception as exc:  # noqa: BLE001 -- named once: this card computes no CPU-tier expert, the door keeps them
            self.failed = f"{type(exc).__name__}: {exc}"[:300]
            logger.error("%s peer seat %d OFF: %s -- the host never plans a CPU row for this card", MARK, self.seat, self.failed)
        return self.ready

    def split(self, layer: int, cpu_slots, round_t):
        """This card's ZC slots of the window [T, k] (-1 elsewhere); ``round_t`` = an int64 device word holding the protocol round."""
        t = self.torch
        T, k = int(cpu_slots.shape[0]), int(cpu_slots.shape[1])
        n = T * k
        out = self.zc_out[:n].view(T, k)
        cs = cpu_slots if (cpu_slots.dtype == t.int32 and cpu_slots.is_contiguous()) else cpu_slots.to(t.int32).contiguous()
        l = int(layer)
        if self.lib is not None and cs.is_cuda:
            rc = _peer_lib(self.lib).formhp_zc_peer_split(
                cs.data_ptr(), n, self.R, l, self.L, self.me, self.p_ring, round_t.data_ptr(), self.p_owner, self.p_scale,
                self.tab_sg[l].data_ptr(), self.tab_su[l].data_ptr(), self.tab_sd[l].data_ptr(), out.data_ptr(), self.meta[l].data_ptr(),
                ctypes.c_void_p(t.cuda.current_stream(self.device).cuda_stream))
            if rc != 0:
                raise ZcUnavailable(f"formhp_zc_peer_split rc={rc} (layer {layer})")
            return out
        # the CPU world (tests): the same predicate on the board's host views
        sh = self.share
        mine = peer_split_reference(sh.zc_ring, sh.zc_owner, int(round_t.reshape(-1)[0]), l, cs.cpu().numpy(), self.me)
        out.copy_(t.from_numpy(mine).to(out.device))
        sel = mine[mine >= 0]
        if sel.size:
            r = t.from_numpy(np.unique(sel).astype(np.int64))
            for tab, i in ((self.tab_sg, 0), (self.tab_su, 1), (self.tab_sd, 2)):
                tab[l, r] = t.from_numpy(sh.zc_scale[i, l][r.numpy()].copy()).to(tab.device)
        self.meta[l, 2] = int(sel.size)
        return out

    def layer(self, layer: int, h, cpu_slots, w, partial, round_t) -> None:
        """The window's share: split, the slot kernels, the combine-add into ``partial`` (fp32 [T, H], contiguous). Capturable."""
        if partial.dtype != self.torch.float32 or not partial.is_contiguous():
            # formhp-zc3bf16-1027: the add kernel writes fp32 -- into a bf16 buffer it writes past its end (formb110 ids_buf)
            raise ZcUnavailable(f"zc share into a {partial.dtype} partial (contiguous={partial.is_contiguous()}): the add writes fp32 [T, H]")
        mine = self.split(layer, cpu_slots, round_t)
        ww = w if (w.dtype == self.torch.float32 and w.is_contiguous()) else w.float().contiguous()
        self.compute(layer, h, mine, ww)
        self.add(layer, h, mine, ww, partial)

    def apply_eager(self, layer: int, round_no: int, h, cpu_slots, w, partial):
        """The eager peer loop's decode window (a round the graph declined): the same share, the round from the Python cursor."""
        if not self.ready:
            return partial
        part = partial if (partial.dtype == self.torch.float32 and partial.is_contiguous()) else partial.float().contiguous()
        self.round_t.fill_(int(round_no))
        self.layer(layer, h, cpu_slots, w, part, self.round_t)
        self.windows += 1
        return part


#: v100-1226 (FORMHP-ZC-BESIDE): the host card's share, too, can go into a BF16 update, beside the card's own experts (formhp_graph_window); armed by :func:`arm_beside`
ZcHost.add_bf16, ZcHost.fold_selftest, ZcHost._fold_selftest_fmt = PeerZc.add_bf16, PeerZc.fold_selftest, PeerZc._fold_selftest_fmt
ZcHost.fold_ok, ZcHost.fold_why, ZcHost.beside = False, "not tested", False


def arm_beside(zc: ZcHost) -> bool:
    """``FLLIPER_FORMHP_ZC_BESIDE`` (read once, before the rounds are recorded): the kernels for experts in host RAM run on the stream of the shared expert, not behind this card's own experts. Every round has
    them, also while no expert lies there. The add into a BF16 update is held against the one into the FP32 sum first."""
    from flliper.srt.environ import envs

    if not envs.FLLIPER_FORMHP_ZC_BESIDE.get():
        return False
    ok, why = zc.fold_selftest()
    zc.beside = bool(ok)
    (logger.info if ok else logger.warning)("FORMHP-ZC-BESIDE %s: %s", "ON, the host card's kernels for experts in host RAM run beside its own experts" if ok else "OFF", why)
    return zc.beside


def _peer_lib(L: ctypes.CDLL) -> ctypes.CDLL:
    L = _slot_lib(L)
    if getattr(L, "_zc_peer_ready", False):
        return L
    vp, i32 = ctypes.c_void_p, ctypes.c_int32
    L.formhp_zc_peer_split.argtypes = [vp, i32, i32, i32, i32, i32, ctypes.c_uint64, vp, ctypes.c_uint64, ctypes.c_uint64, vp, vp, vp, vp,
                                       vp, vp]
    L.formhp_zc_peer_split.restype = ctypes.c_int
    L._zc_peer_ready = True
    return L


def _fold_enabled() -> bool:
    """formhp-d2d-1029 ``FLLIPER_FORMHP_ZC_FOLD`` (default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_ZC_FOLD.get())
    except Exception:  # noqa: BLE001
        return os.environ.get("FLLIPER_FORMHP_ZC_FOLD", "1").strip().lower() not in ("0", "false", "off", "no")


# ---- nemochonk-1223: the 3080s test their zero-copy path BEFORE their round graphs are recorded, on rows the host names
#: what the host named (:func:`share_probe`); None = no such exchange in this process (a rig without the boot's collectives): the test waits for the publication, as before
_PROBE: Optional[Dict[str, Any]] = None


def probe_rows(share: Any, cpu_arenas: Optional[Mapping[int, Sequence[Any]]]) -> Dict[str, Any]:
    """Host, once the arena lies in the shared file: up to two rows of one layer that hold an expert -- placed ones, else the one written into a pinned reserve row for these tests
    (``formhp_construct._reserve_pin_probe``) -- by their byte offsets in the file and their scales. The board says both only after the publication, and that comes behind the captures."""
    from flliper.srt.layers.moe import formhp_peer_cold as _pc

    lo, end = int(share.base_ptr()) + int(share.data_off), int(share.base_ptr()) + int(share.size)
    for probe in (False, True):
        for l in sorted(cpu_arenas or {}):
            rows = cpu_arenas[l]
            got = []
            for r, e in enumerate(rows[:_pc.n_shared(rows)]):
                has = getattr(e, "_zc_probe", None) is not None if probe else (not getattr(e, "_reserve", False) or getattr(e, "_filled", False))
                pg, pd = (int(e.gu.data_ptr()), int(e.down.data_ptr())) if has else (0, 0)
                if has and lo <= pg < end and lo <= pd < end:
                    got.append((r, pg - int(share.base_ptr()), pd - int(share.base_ptr()), float(e.sg), float(e.su), float(e.sd)))
                    if len(got) == 2:
                        break
            if got:
                return {"layer": int(l), "rows": got, "what": f"expert {rows[got[0][0]]._zc_probe[1]} written into a reserve row for this test" if probe else "placed experts"}
    return {"layer": None, "rows": [], "what": "no row of the shared file holds an expert"}


def share_probe(rv: Any, mine: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Collective (every rank, behind the shared file's opening): what the host's :func:`probe_rows` named. Its expert is written before the host enters here and nothing moves an expert
    before the server's first round, so every card reads the bytes to the end of its test."""
    global _PROBE
    _PROBE = next((x for x in rv.gather(mine) if x is not None), None)
    return _PROBE


def _probe_scales(sh: Any, probe: Optional[Mapping[str, Any]]) -> np.ndarray:
    """The board's scale table, with the probe rows' own scales (the board has none before the publication)."""
    t = np.array(sh.zc_scale, copy=True)
    for r, _g, _d, sg, su, sd in (probe or {}).get("rows", ()):
        t[:, int(probe["layer"]), int(r)] = (sg, su, sd)
    return t


def _probe_view(sh: Any, probe: Optional[Mapping[str, Any]], l: int, r: int) -> Any:
    """Row ``r`` as views into this process's mapping: by the board's offsets, a probe row by the host's own."""
    for q, og, od, sg, su, sd in (probe or {}).get("rows", ()):
        if int(q) == int(r):
            return sh.view_at(int(l), int(og), int(od), sg, su, sd)
    return sh.expert_view(l, r)


def peer_selftest(pz: PeerZc, *, rows: int = 7, seed: int = 5, sim=None, probe: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """A 3080's card self-test: the peer split on a PRIVATE ring / owner table (an announced round: exactly the owned rows, their board
    scales into the card's tables; a round not announced: nothing), then the slot path over two REAL rows of the shared arena against the
    host build (bit-identical to the AVX2 door): >= 99.9 % bit-equal, max relative error < 1e-5. ``probe`` (:meth:`PeerZc.test_before_capture`): on the rows the host named,
    nothing of it read from the board."""
    torch = pz.torch
    cand = [(l, r) for l in range(pz.L) for r in range(pz.R) if pz.ok_h[l, r]][:2] if probe is None else [(int(probe["layer"]), int(x[0])) for x in probe["rows"]]
    if not cand:
        return False, "no row of the shared arena is mapped"
    l = cand[0][0]
    cand = [(ll, r) for ll, r in cand if ll == l] or cand[:1]
    T = min(int(rows), pz.max_rows)
    g = torch.Generator().manual_seed(int(seed))
    x = (torch.randn(T, pz.H, generator=g) * 0.5).to(torch.bfloat16)
    slots = np.full((T, pz.k), -1, dtype=np.int32)
    for i in range(T):
        slots[i, 0] = cand[i % len(cand)][1]
        if len(cand) > 1 and i % 2 == 0:
            slots[i, min(2, pz.k - 1)] = cand[(i + 1) % len(cand)][1]
    owned_rows = sorted({r for _, r in cand})
    other = next((r for r in range(pz.R) if r not in owned_rows), None)
    full = slots.copy()
    if other is not None and pz.k > 1:
        full[:, pz.k - 1] = other  # a row of this layer the table does not give to this card
    w = (torch.rand(T, pz.k, generator=g) + 0.05).float()
    d = pz.device
    sh = pz.share
    ring = torch.zeros(ZC_RING, dtype=torch.int64, device=d)
    ring[3] = ((3 + 1) << 1) | 1  # round 3 announced with table 1
    owner = torch.zeros((2, pz.L, pz.R), dtype=torch.int8, device=d)
    owner[1, l, owned_rows] = pz.me
    owner[0, l, :] = pz.me  # table 0 would give every row: a wrong table pick shows
    scale_h = _probe_scales(sh, probe)
    scale = torch.from_numpy(scale_h).to(d)
    saved = (pz.p_ring, pz.p_owner, pz.p_scale)
    pz.p_ring, pz.p_owner, pz.p_scale = int(ring.data_ptr()), int(owner.data_ptr()), int(scale.data_ptr())
    xs, cs, ws = x.to(d), torch.from_numpy(full).to(d), w.to(d)
    try:
        rt = torch.full((1,), 4, dtype=torch.int64, device=d)  # round 4: never announced
        none = pz.split(l, cs, rt).clone()
        n0 = int(pz.meta[l, 2])
        rt.fill_(3)
        mine = pz.split(l, cs, rt).clone()
        total = torch.zeros(T, pz.H, dtype=torch.float32, device=d)
        pz.compute(l, xs, mine, ws)
        pz.add(l, xs, mine, ws, total)
        if d.type == "cuda":
            torch.cuda.synchronize(d)
    finally:
        pz.p_ring, pz.p_owner, pz.p_scale = saved
    if bool((none.cpu() >= 0).any()) or n0 != 0:
        return False, "a round that was never announced gave this card rows"
    if not np.array_equal(mine.cpu().numpy(), slots):
        return False, "the split's rows differ from the announced owner table"
    if int(pz.meta[l, 2]) != int((slots >= 0).sum()):
        return False, f"the split counted {int(pz.meta[l, 2])} slots, the table gives {int((slots >= 0).sum())}"
    for i, tab in enumerate((pz.tab_sg, pz.tab_su, pz.tab_sd)):
        if not np.array_equal(tab[l, owned_rows].cpu().numpy(), scale_h[i, l, owned_rows]):
            return False, "the owned rows' scales did not reach the card's tables"
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    def row(r):
        ev = _probe_view(sh, probe, l, r)
        return ExpertGGML(ev.gu, ev.down, float(scale_h[0, l, r]), float(scale_h[1, l, r]), float(scale_h[2, l, r]))

    rows_of = {r: row(r) for r in owned_rows}
    S = sim if sim is not None else sim_lib()
    ref, rc = _sim_total(S, x, slots, w, rows_of, pz.R, pz.H, pz.n_ff, zc_word(pz.a16, getattr(pz, "wfmt", 0)))
    if rc != 0:
        return False, f"host build rc={rc}"
    if not bool((ref != 0).any()):
        return False, _NOTHING % (l, owned_rows)
    eq, rel = _compare(total.cpu(), ref)
    ok = eq == 1.0  # formhp-zca16-1029 (Q1 MUSS 1): one exp everywhere -> every bit (was eq >= 0.999, rel < 1e-5)
    return ok, (f"layer {l} rows {owned_rows} x {T} tokens: bit-equal {eq * 100:.3f}% max_rel {rel:.2e} "
                f"arith={ZC_ARITH_NAME.get(int(pz.a16), pz.a16)}")


def peer_selftest_fmt(pz: PeerZc, *, rows: int = 7, seed: int = 5, probe: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """formhp-peerzc-1031: a 3080's card self-test of the FORMAT path (what ``selftest_fmt`` is for the 5090, plus the board half of
    ``peer_selftest``): on a card the peer split over a PRIVATE ring / owner table / scale board (an announced round: exactly the owned
    rows, their scales into the card's tables; a round never announced: nothing), then compute -> add THROUGH THE MAPPED VIEWS over up to two
    REAL published rows, against the SAME format kernel over device copies of the same rows (each bit equal: reading the host rows over
    the link must not change a bit). Off a card (unit tests, no peer split library) the slots are handed over directly. ``probe``: as for :func:`peer_selftest`."""
    torch = pz.torch
    sh = pz.share
    if probe is None:
        cand_l = [l for l in sorted(pz._views) if bool(pz.ok_h[l].any())]
        if not cand_l:
            return False, "no layer has rows on the planned lattice that the host published (format path)"
        l = cand_l[0]
        owned = [r for r in range(pz.R) if pz.ok_h[l, r]][:2]
    else:
        l, owned = int(probe["layer"]), [int(x[0]) for x in probe["rows"]]
        v = pz._views.get(l)
        off = [r for r, og, od, *_ in probe["rows"] if v is None or not 0 <= int(r) < int(v[0].shape[0]) or int(pz.base_dev) + int(og) != int(v[3]) + int(r) * int(v[4])
               or int(pz.base_dev) + int(od) != int(v[5]) + int(r) * int(v[6])]
        if off:
            return False, f"row(s) {off} of layer {l} lie off this card's planned view"
    scale_h = _probe_scales(sh, probe)
    T = min(int(rows), pz.max_rows)
    g = torch.Generator().manual_seed(int(seed))
    x = (torch.randn(T, pz.H, generator=g) * 0.5).to(torch.bfloat16)
    slots = np.full((T, pz.k), -1, dtype=np.int32)
    for i in range(T):
        slots[i, 0] = owned[i % len(owned)]
        if len(owned) > 1 and i % 2 == 0 and pz.k > 2:
            slots[i, 2] = owned[(i + 1) % len(owned)]
    other = next((r for r in range(pz.R) if r not in owned), None)
    full = slots.copy()
    if other is not None and pz.k > 1:
        full[:, pz.k - 1] = other  # a row of this layer the table does not give to this card
    w = (torch.rand(T, pz.k, generator=g) + 0.05).float()
    d = pz.device
    xs, cs, ws = x.to(d), torch.from_numpy(full).to(d), w.to(d)
    on_card = pz.lib is not None and d.type == "cuda"
    saved = (pz.p_ring, pz.p_owner, pz.p_scale)
    try:
        if on_card:
            ring = torch.zeros(ZC_RING, dtype=torch.int64, device=d)
            ring[3] = ((3 + 1) << 1) | 1  # round 3 announced with table 1
            owner = torch.zeros((2, pz.L, pz.R), dtype=torch.int8, device=d)
            owner[1, l, owned] = pz.me
            owner[0, l, :] = pz.me  # table 0 would give every row: a wrong table pick shows
            scale = torch.from_numpy(scale_h).to(d)
            pz.p_ring, pz.p_owner, pz.p_scale = int(ring.data_ptr()), int(owner.data_ptr()), int(scale.data_ptr())
            rt = torch.full((1,), 4, dtype=torch.int64, device=d)  # round 4: never announced
            none = pz.split(l, cs, rt).clone()
            n0 = int(pz.meta[l, 2])
            rt.fill_(3)
            mine = pz.split(l, cs, rt).clone()
        else:
            mine = torch.from_numpy(slots).to(d)
            for i, tab in enumerate((pz.tab_sg, pz.tab_su, pz.tab_sd)):
                tab[l, owned] = torch.from_numpy(scale_h[i, l, owned].copy()).to(tab.device)
        total = torch.zeros(T, pz.H, dtype=torch.float32, device=d)
        pz.compute(l, xs, mine, ws)
        pz.add(l, xs, mine, ws, total)
        # the reference: the same kernel over contiguous device copies of the owned rows (slot = position in ``owned``)
        views = [_probe_view(sh, probe, l, r) for r in owned]
        if any(v is None for v in views):
            return False, f"a row the host published inside the lattice has no view (layer {l} rows {owned})"
        gu = torch.stack([v.gu for v in views]).to(d)
        dn = torch.stack([v.down for v in views]).to(d)
        pos = {r: i for i, r in enumerate(owned)}
        rs = torch.from_numpy(np.vectorize(lambda v: pos.get(int(v), -1))(slots).astype(np.int32)).to(d)
        f = lambda i: torch.tensor([float(scale_h[i, l, r]) for r in owned], dtype=torch.float32, device=d)  # noqa: E731
        from flliper.srt import formhp_expert_format as _ef

        ref = _ef.current().ops.zc_row_moe(l, gu, dn, xs, rs, ws, f(0), f(1), f(2))
        if d.type == "cuda":
            torch.cuda.synchronize(d)
        forget_zc_blocks(gu, dn)
    finally:
        pz.p_ring, pz.p_owner, pz.p_scale = saved
    if on_card:
        if bool((none.cpu() >= 0).any()) or n0 != 0:
            return False, "a round that was never announced gave this card rows"
        if not np.array_equal(mine.cpu().numpy(), slots):
            return False, "the split's rows differ from the announced owner table"
        if int(pz.meta[l, 2]) != int((slots >= 0).sum()):
            return False, f"the split counted {int(pz.meta[l, 2])} slots, the table gives {int((slots >= 0).sum())}"
        for i, tab in enumerate((pz.tab_sg, pz.tab_su, pz.tab_sd)):
            if not np.array_equal(tab[l, owned].cpu().numpy(), sh.zc_scale[i, l, owned]):
                return False, "the owned rows' scales did not reach the card's tables"
    eq, rel = _compare(total.cpu(), ref.cpu())
    return eq == 1.0 or rel <= FMT_TOL, (f"format path layer {l} rows {owned} x {T} tokens: mapped == device copy bit-equal {eq * 100:.3f}% max_rel "
                       f"{rel:.2e} views={len(pz._views)}")


def peers_enabled(fmt_path: bool) -> bool:
    """The 3080s compute CPU-tier experts zero-copy: ``FLLIPER_FORMHP_ZC_PEERS`` (all formats) and, on the generic format path only,
    ``FLLIPER_FORMHP_ZC_PEERS_FMT`` (formhp-reviewm-1031; both default ON). The host and every peer ask the same, so the board and the
    host's plan agree."""
    return _env_on("FLLIPER_FORMHP_ZC_PEERS", True) and (not fmt_path or _env_on("FLLIPER_FORMHP_ZC_PEERS_FMT", True))


def _note_peer_early(seat: str, no_board: bool = False) -> None:
    """formhp-fewirkung-1108b (7, review B-4): feed the pf-peer-early effect line from this peer's seat setup (never raises).
    Only a missing shared board is a reason for PEEREARLY (``_SHARE`` IS the peer cold share, formhp_construct ``set_share``;
    PEEREARLY hangs on ``cold.share.active``; set_share runs before construct_rank, so ``_SHARE is None`` is that finding on every
    path) -- every other seat-off cause (switches, format, card type, attach error) turns
    only the ZC CPU-tier seat off and goes to the line as the extra field ``zc_seat``, never as the reason."""
    try:
        from flliper.srt import formhp_peer_early as _pe

        _pe.note_zc_seat(seat)
        if no_board:
            _pe.note_inactive("no_shared_board (the peer cold share did not open)")
    except Exception:  # noqa: BLE001 -- an instrument never breaks the seat setup
        pass


def attach_peer_zc(peer, *, device) -> Optional[PeerZc]:
    """formhp_construct (a peer, before its graph capture): the card's PeerZc over the shared board (default ON with FLLIPER_FORMHP_ZC and
    FLLIPER_FORMHP_ZC_PEERS). None = off, named: the host never plans a CPU row for this card."""
    import torch

    from flliper.srt.layers.moe import formhp_ram_share as _rs

    if _rs.wanted():      # nemochonk-422b-1225 (FORMHP-RAM-SHARE): every layer of a round is dealt by itself, the order comes with the request
        return _rs.attach_peer(peer, device=device)
    if not _env_on("FLLIPER_FORMHP_ZC", True) or not _env_on("FLLIPER_FORMHP_ZC_PEERS", True):
        logger.info("%s peer off (FLLIPER_FORMHP_ZC / FLLIPER_FORMHP_ZC_PEERS = 0): this card computes no CPU-tier expert", MARK)
        _note_peer_early("off:zc_peers_switch_0", no_board=_SHARE is None)
        return None
    try:
        _fp = zc_wfmt() < 0
    except ZcUnavailable:
        _fp = False  # refused by name further down (the format has no zero-copy kernel)
    if not peers_enabled(_fp):
        logger.info("%s peer off (FLLIPER_FORMHP_ZC_PEERS_FMT=0, generic format path): this card computes no CPU-tier expert", MARK)
        _note_peer_early("off:zc_peers_fmt_0", no_board=_SHARE is None)
        return None
    dev = torch.device(device)
    sh = _SHARE
    ex = peer.exchange
    g = ex.geometry
    seat = g.seat_of(ex.rank)
    if sh is None or dev.type != "cuda":
        logger.warning("%s peer seat %d off: %s -- the host never plans a CPU row for this card", MARK, seat,
                       "no shared board (the peer cold share did not open)" if sh is None else "not a CUDA card")
        _note_peer_early("off:no_shared_board" if sh is None else "off:not_a_cuda_card", no_board=sh is None)
        return None
    try:
        pz = PeerZc(sh, device=dev, seat=seat, hidden=g.hidden_size, top_k=g.top_k, max_rows=g.max_decode_rows,
                    z_max=_env_int("FLLIPER_FORMHP_ZC_ZMAX", 16), lib_obj=lib())
        warm = ""
        if pz.fmt_path:
            # formhp-peerzc-1031: everything the format's kernel builds lazily (compile, per-layer blocks, tables) before the capture
            _ok, warm = pz.warm_fmt()
        if _PROBE is not None:
            good, why = pz.test_before_capture(_PROBE)
            if not good:
                logger.error("%s peer seat %d self-test before the recording %s: %s -- this card's round graphs are recorded without the zero-copy steps (their memory stays free), the host "
                             "never plans a CPU row for it", MARK, seat, "FAILED" if _PROBE.get("layer") is not None else "not possible", why)
                _note_peer_early("off:self_test_before_capture")
                return None
            logger.info("%s peer seat %d self-test before the recording PASSED: %s", MARK, seat, why)
    except Exception as exc:  # noqa: BLE001 -- named
        logger.error("%s peer seat %d off: %s: %s -- the host never plans a CPU row for this card", MARK, seat, type(exc).__name__, exc)
        _note_peer_early("off:attach_failed:" + type(exc).__name__)
        return None
    peer.zc = pz
    _note_peer_early("attached")
    logger.info("%s peer seat %d attached (rank %d)%s: activates at the first round after the host published the shared arena (%sREADY on the board)", MARK, seat, ex.rank,
                f", format path ({warm})" if pz.fmt_path else "", "" if getattr(pz, "tested", "") else "card self-test, then ")
    return pz
