# SPDX-License-Identifier: Apache-2.0
"""CUDA backend of the captured Form B host window (formhp-v-1025): loader, ctypes mirrors, launches.

``formhp_graph_window.FormhpGraphWindow`` talks to :class:`GraphBackend`; this module is its GPU implementation. Every method is one or
two PLAIN STREAM LAUNCHES of the kernels in ``formhp_csrc`` on the current (capture) stream -- legal inside ``cudaStreamBeginCapture`` --
with no host read and no allocation beyond the response buffer of the door copy (a normal graph-pool tensor).

* ``libformhp_graph_kernels.so`` = ``formhp_door_kernels.cu`` (the WP15a door kernels, measured on the 5090: fused wait+copy 13.6 us/layer)
  + ``formhp_xchg_kernels.cu`` (this package's put / wait+add kernels). Built through the Makefile (``GRAPH_SO``) into a cache dir, once
  per source hash, under a file lock; loaded with ctypes; ``formhp_graph_abi`` is compared against the ctypes mirrors below so a drift
  between the C structs and Python refuses by name instead of corrupting a launch.
* the endpoints are by-value kernel parameters baked at capture: pointers to the peers' windows (BAR1 mapping of the 3080s' landing
  zones, or the pinned host slices of the host-staged fallback), this rank's window (where the peers' partials land), the mailbox of the
  door, ``d_state``. Offsets come from ``FormhpExchangeGeometry`` -- the SAME arithmetic the eager exchange and the peers use.

Not done here (stated): the kernels were never launched on a GPU by this package (no GPU in its slot). ``scripts/formhp/formhp_graph_smoke.py``
is the window item: capture + replay N windows on the 5090 against a fake peer / door and compare with the eager runtime.
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import ctypes
import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_rows as _rows_cap
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe.formhp_exchange import HEADER_BYTES, FormhpExchangeGeometry, FormhpExchangeV2
from flliper.srt.layers.moe.formhp_transport import FormhpTransportUnavailable

logger = logging.getLogger("flliper.formhp.graph")

C = D.C
CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc")
GRAPH_SOURCES = tuple(
    os.path.join(CSRC_DIR, n)
    for n in ("formhp_door_kernels.cu", "formhp_door_kernels.cuh", "formhp_door_device.cuh", "formhp_door_common.h",
              "formhp_xchg_kernels.cu", "formhp_round_tally.cuh", "Makefile")
) + (D.header_path(),)

u32, u64, i32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32
vp = ctypes.c_void_p

__all__ = [
    "GraphLaunchError",
    "GeomC",
    "DoorEndpointC",
    "XchgEndpointC",
    "XchgEndpointNC",
    "NPeerLib",
    "build_graph_library",
    "graph_lib",
    "door_endpoint",
    "xchg_endpoint",
    "CudaGraphBackend",
    "XCHG_UNROLL_MAX",
]

XCHG_UNROLL_MAX = 5  # FORMHP_XCHG_UNROLL_MAX of formhp_xchg_kernels.cu (checked against the library's abi table)


class GraphLaunchError(RuntimeError):
    """A kernel launch of the captured window returned a CUDA error -- by name."""


#: ``formhp_xchg_kernels.cu`` contract codes (enum FORMHP_XC_*, values 1001+): a launcher that refuses its arguments returns one of these
#: instead of a bare cudaErrorInvalidValue, so the failing check is named in the error (a test pins this table against the .cu source).
XCHG_CONTRACT_NAMES: Dict[int, str] = {
    1001: "NULL_PTR: peer_win[0|1], host_win or d_state is null",
    1002: "ZERO_COUNTER: layers_per_round or max_uses_per_window is 0",
    1003: "GEOMETRY: hidden % 8 != 0 or topk == 0",
    1004: "SLOT_OFF_ALIGN: a slot offset (peer request slot / host partial slot seat 0|1) is not 16 B aligned",
    1005: "WINDOW_ALIGN: a window base pointer (peer_win[0|1] / host_win) is not 16 B aligned",
    1006: "FLAG_OFF_ALIGN: a flag offset is not 4 B aligned",
    1007: "PART_BYTES: part_bytes (the wire bytes per element of a decode partial) is not 2 (bf16) or 4 (fp32)",
    1010: "N_ROWS: n_rows <= 0",
    1011: "ARG_NULL: h / ids / w / total pointer argument is null",
    1012: "H_ALIGN: h is not 16 B aligned",
    1013: "TOTAL_ALIGN: total is not 16 B aligned",
    1014: "UNROLL: unroll outside 1..XCHG_UNROLL_MAX",
    1015: "CTL_ALIGN: seat_ctl is not 8 B aligned",
    1008: "N_PEERS: n_peers outside the kernel instances of the N-partner exchange (formhp_xchgn_*: XCHGN_NP_MIN..XCHG_MAX_PEERS)",
}

#: formhp-v100-1106: FORMHP_XCHG_MAX_PEERS / the card build's smallest N-partner instance / FORMHP_XCHGN_SEAT_CTL_WORDS (formhp_xchgn_abi)
XCHG_MAX_PEERS = 6
XCHGN_NP_MIN = 3
SEAT_CTL_WORDS_N = 2 * XCHG_MAX_PEERS


def n_peers_of(ep: Any) -> int:
    """formhp-v100-1106: the partner count of an exchange endpoint -- 2 for the two-partner ``XchgEndpointC``, ``n_peers`` of an
    ``XchgEndpointNC``."""
    return int(ep.n_peers) if isinstance(ep, XchgEndpointNC) else 2


def seat_ctl_words_of(ep: Any) -> int:
    """The u64 control words the skip kernels of this endpoint use (two partners: 4 = [cnt0 cnt1 | pend0 pend1]; N: 2 x XCHG_MAX_PEERS)."""
    return SEAT_CTL_WORDS_N if isinstance(ep, XchgEndpointNC) else SEAT_CTL_WORDS


def xchg_endpoint_violation(ep: Any) -> Optional[Tuple[int, str]]:
    """Python twin of ``check_xep`` / ``check_xepn`` (formhp_xchg_kernels.cu), same order: ``(code, "NAME: what + the offending values")`` or
    None. Run when the backend is built, so a geometry the kernels would refuse is named at construction (before any capture).
    formhp-v100-1106: every seat of the endpoint (2 for ``XchgEndpointC``, ``n_peers`` for ``XchgEndpointNC``)."""
    a16, a4 = 15, 3
    if isinstance(ep, XchgEndpointNC) and not XCHGN_NP_MIN <= int(ep.n_peers) <= XCHG_MAX_PEERS:
        return 1008, f"{XCHG_CONTRACT_NAMES[1008]} (n_peers={ep.n_peers}, instances {XCHGN_NP_MIN}..{XCHG_MAX_PEERS})"
    n = n_peers_of(ep)
    seats = range(n)
    if not (all(ep.peer_win[s] for s in seats) and ep.host_win and ep.d_state):
        return 1001, f"{XCHG_CONTRACT_NAMES[1001]} (peer_win={[hex(ep.peer_win[s] or 0) for s in seats]} host_win={hex(ep.host_win or 0)} d_state={hex(ep.d_state or 0)})"
    if ep.layers_per_round == 0 or ep.max_uses_per_window == 0:
        return 1002, f"{XCHG_CONTRACT_NAMES[1002]} (layers_per_round={ep.layers_per_round} max_uses_per_window={ep.max_uses_per_window})"
    if ep.hidden % 8 != 0 or ep.topk == 0:
        return 1003, f"{XCHG_CONTRACT_NAMES[1003]} (hidden={ep.hidden} topk={ep.topk})"
    offs = (ep.peer_req_slot_off, *(ep.host_part_slot_off[s] for s in seats))
    if any(o & a16 for o in offs):
        return 1004, (f"{XCHG_CONTRACT_NAMES[1004]} (peer_req_slot_off={offs[0]} host_part_slot_off={list(offs[1:])}; "
                      "FormhpExchangeGeometry pads its flag block to 16 B for exactly this)")
    wins = (*(ep.peer_win[s] for s in seats), ep.host_win)
    if any(int(w) & a16 for w in wins):
        return 1005, f"{XCHG_CONTRACT_NAMES[1005]} ({[hex(int(w)) for w in wins]})"
    flags = (ep.peer_req_flag_off, ep.peer_consumed_flag_off, *(ep.host_part_flag_off[s] for s in seats))
    if any(f & a4 for f in flags):
        return 1006, f"{XCHG_CONTRACT_NAMES[1006]} ({list(flags)})"
    if ep.part_bytes not in (2, 4):
        return 1007, f"{XCHG_CONTRACT_NAMES[1007]} (part_bytes={ep.part_bytes})"
    return None


def _xchg_launch_args(**kw: Any) -> str:
    return ", ".join(f"{k}={hex(v) if k.endswith('ptr') else v}" for k, v in kw.items())


# ---------------------------------------------------------------------------------------------------------------------------
# ctypes mirrors (field order == the C structs; formhp_graph_abi checks sizes and two offsets each)
# ---------------------------------------------------------------------------------------------------------------------------
class GeomC(ctypes.Structure):
    _fields_ = [("max_rows", u32), ("hidden", u32), ("topk", u32), ("nslot", u32)]


class DoorEndpointC(ctypes.Structure):  # FormhpDoorEndpoint (formhp_door_device.cuh)
    _fields_ = [
        ("door", vp),
        ("mirrors", vp * C["FORMHP_ABORT_MAX_PARTICIPANTS"]),
        ("d_state", vp),
        ("geom", GeomC),
        ("deadline_ns", u64),
        ("layers_per_round", u64),
        ("self_", i32),
        ("n_mirrors", i32),
        ("probe_mask", u32),
        ("load_mode", u32),
        ("claim_mode", u32),
        ("how", u32),  # v100-1224: DOOR_ASK_LATE (was pad_)
        ("trace", vp),
    ]


class XchgEndpointC(ctypes.Structure):  # FormhpXchgEndpoint (formhp_xchg_kernels.cu)
    _fields_ = [
        ("peer_win", vp * 2),
        ("host_win", vp),
        ("d_state", vp),
        ("trace", vp),
        ("deadline_ns", u64),
        ("layers_per_round", u64),
        ("max_uses_per_window", u64),
        ("peer_req_flag_off", u64),
        ("peer_req_slot_off", u64),
        ("peer_consumed_flag_off", u64),
        ("host_part_flag_off", u64 * 2),
        ("host_part_slot_off", u64 * 2),
        ("counter_base", u32),
        ("hidden", u32),
        ("topk", u32),
        ("readback", u32),
        ("probe_mask", u32),
        ("part_bytes", u32),  # formhp-peerrtt-1026 (G): was pad_
    ]


class XchgEndpointNC(ctypes.Structure):  # FormhpXchgEndpointN (formhp_xchg_kernels.cu, formhp-v100-1106: N partners; checked by formhp_xchgn_abi)
    _fields_ = [
        ("peer_win", vp * XCHG_MAX_PEERS),
        ("host_win", vp),
        ("d_state", vp),
        ("trace", vp),
        ("deadline_ns", u64),
        ("layers_per_round", u64),
        ("max_uses_per_window", u64),
        ("peer_req_flag_off", u64),
        ("peer_req_slot_off", u64),
        ("peer_consumed_flag_off", u64),
        ("host_part_flag_off", u64 * XCHG_MAX_PEERS),
        ("host_part_slot_off", u64 * XCHG_MAX_PEERS),
        ("counter_base", u32),
        ("hidden", u32),
        ("topk", u32),
        ("readback", u32),
        ("probe_mask", u32),
        ("part_bytes", u32),
        ("n_peers", u32),
        ("hdr_flags", u32),  # request header word 1 flags: 0 in production, HDR_PROBE on the order probe's copy (was pad_)
        ("seat_trace", vp),  # formhp-roundclock-1107: per-seat seen stamps [L, XCHG_MAX_PEERS] (FORMHP-PEERSKEW per seat); null = off
    ]


def xchgn_abi_want(np_min: int = XCHGN_NP_MIN) -> Tuple[int, ...]:
    """formhp_xchgn_abi as the ctypes mirror says it must read (``np_min`` = 1 for the CPU simulation build)."""
    return (ctypes.sizeof(XchgEndpointNC), XchgEndpointNC.deadline_ns.offset, XchgEndpointNC.host_part_flag_off.offset,
            XchgEndpointNC.counter_base.offset, XchgEndpointNC.n_peers.offset, XCHG_MAX_PEERS, int(np_min), SEAT_CTL_WORDS_N)


#: formhp_xchg_kernels.cu FORMHP_XCHG_HDR_PROBE / _PROBE_END: request header word 1 flags of the order probe (N-partner endpoints only)
HDR_PROBE, HDR_PROBE_END = 0x80000000, 0x40000000

#: formhp-v100-1106: legacy launcher name -> its N-partner twin (same arguments, the endpoint is an XchgEndpointNC)
NPEER_LAUNCHERS = {
    "formhp_xchg_launch_put": "formhp_xchgn_launch_put",
    "formhp_xchg_launch_wait_add": "formhp_xchgn_launch_wait_add",
    "formhp_xchg_launch_put_skip": "formhp_xchgn_launch_put_skip",
    "formhp_xchg_launch_wait_add_skip": "formhp_xchgn_launch_wait_add_skip",
    "formhp_xchg_seat_ctl_words": "formhp_xchgn_seat_ctl_words",
    "formhp_putdoor_launch_skip": "formhp_putdoorn_launch_skip",
    "formhp_putgrid_launch": "formhp_putgridn_launch",
    "formhp_tail_launch": "formhp_tailn_launch",
}
#: v100-1224 (FORMHP-TAIL-SHARED): the same, where the library has them (an older build, a test's stand-in: the window's tail then takes no shared expert)
NPEER_LAUNCHERS_MAYBE = {"formhp_tailx_launch": "formhp_tailnx_launch", "formhp_xchg_far_seats": "formhp_xchgn_far_seats"}


def set_npeer_argtypes(L: Any) -> bool:
    """argtypes of the N-partner launchers (formhp-v100-1106) + their ABI check; False = a library without them (an older build)."""
    try:
        abi = L.formhp_xchgn_abi
    except AttributeError:
        return False
    abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    abi.restype = ctypes.c_int
    buf = (u64 * 8)()
    if int(abi(buf, 8)) != 8 or tuple(int(v) for v in buf) != xchgn_abi_want(int(buf[6])):
        raise FormhpTransportUnavailable(f"N-partner exchange ABI drift: library {tuple(int(v) for v in buf)} python {xchgn_abi_want(int(buf[6]))}")
    cs = ctypes.c_void_p
    N = XchgEndpointNC
    L.formhp_xchgn_launch_put.argtypes = [N, vp, vp, vp, i32, i32, cs]
    L.formhp_xchgn_launch_wait_add.argtypes = [N, vp, i32, i32, i32, cs]
    L.formhp_xchgn_launch_put_skip.argtypes = [N, vp, vp, vp, i32, i32, vp, u32, vp, cs]
    L.formhp_xchgn_launch_wait_add_skip.argtypes = [N, vp, i32, i32, i32, vp, cs]
    L.formhp_xchgn_launch_count_selftest.argtypes = [vp, u32, vp, u32, vp, i32, i32, cs]
    L.formhp_putdoorn_launch_skip.argtypes = [N, DoorEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, cs]
    L.formhp_putgridn_launch.argtypes = [N, DoorEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, cs]
    L.formhp_tailn_launch.argtypes = [N, DoorEndpointC, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, cs]
    more = getattr(L, "formhp_tailnx_launch", None)
    if more is not None:
        more.argtypes, more.restype = [N, DoorEndpointC, vp, vp, vp, i32, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, cs], ctypes.c_int
    far = getattr(L, "formhp_xchgn_far_seats", None)  # v100-1226 (FORMHP-TAIL-QUICK)
    if far is not None:
        far.argtypes, far.restype = [N], u32
    for name in (*NPEER_LAUNCHERS.values(), "formhp_xchgn_launch_count_selftest"):
        getattr(L, name).restype = ctypes.c_int
    return True


class NPeerLib:
    """formhp-v100-1106: the kernel library as the window sees it for N != 2 partners -- every legacy exchange launcher name answers with its
    N-partner twin (:data:`NPEER_LAUNCHERS`; the count self-test with the partner count bound), everything else (door launchers, ABI
    tables) is the library itself. The backend code is thereby the same for every partner count; two partners never get this wrapper
    (their launches, captured and replayed by the C++ round engine, keep their arguments byte for byte)."""

    #: set_skip / set_putdoor / set_grid argtypes read this: the endpoint struct of THIS library view
    XCHG_EP_TYPE = XchgEndpointNC

    def __init__(self, lib: Any, n_peers: int):
        self._lib = lib
        self.n_peers = int(n_peers)
        for old, new in NPEER_LAUNCHERS.items():
            setattr(self, old, getattr(lib, new))
        for old, new in NPEER_LAUNCHERS_MAYBE.items():
            setattr(self, old, getattr(lib, new, None))
        cnt = lib.formhp_xchgn_launch_count_selftest
        n = self.n_peers

        def count_selftest(ids, n_ids, tier, experts, out, threads, stream):
            return cnt(ids, n_ids, tier, experts, out, threads, n, stream)

        self.formhp_xchg_launch_count_selftest = count_selftest

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lib, name)


def _ep_type(L: Any) -> Any:
    """The exchange endpoint struct a library view launches with (``NPeerLib``: XchgEndpointNC; the plain library: XchgEndpointC)."""
    t = XchgEndpointNC if isinstance(L, NPeerLib) else XchgEndpointC
    return t


# ---------------------------------------------------------------------------------------------------------------------------
# build + load
# ---------------------------------------------------------------------------------------------------------------------------
def _cache_dir(create: bool = True) -> str:
    from flliper.srt.environ import envs

    d = envs.FLLIPER_FORMHP_GRAPH_LIB_DIR.get() or os.path.join(tempfile.gettempdir(), "flliper_formhp_graph_lib")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def door_rows_max_def() -> str:
    """The ``make`` argument that hands the one row cap to the kernels' build (``DOOR_ROWS_MAX=<n>`` -> ``-DFORMHP_DOOR_ROWS_MAX=<n>``)."""
    return f"DOOR_ROWS_MAX={int(DOOR_ROWS_MAX)}"


def _profile_build(profile: Any) -> Tuple[str, str, str]:
    """R1 (Ein Code, decision 12.11.): the card profile's part of the kernel build -- ``(key, nvcc, gencode)``. The kernel SOURCES are one code for every card; only the compiler and
    the ``-gencode`` list come from the profile. A-R1 (review): they come from ``CardProfile.make_args()`` / ``cache_suffix()`` -- the ONE source of a card's build arguments
    (formhp_pfcpp reads the same) -- parsed here, never restated. A profile that carries neither (sm86 / sm120: the Makefile's own sm_86 + sm_120 build with the box's nvcc) or ``None`` is the
    DEFAULT build, key ``""`` -- byte-for-byte the build of before. ``profile`` may be the CardProfile or its name."""
    if profile is None:
        return "", "", ""
    if isinstance(profile, str):
        from flliper.srt import formhp_card_profile as _cp

        profile = _cp.by_name(profile)
    if not profile.cache_suffix():
        return "", "", ""
    args = list(profile.make_args())
    nvcc = next((a[len("NVCC="):] for a in args if a.startswith("NVCC=")), "")
    gen = next((a[len("ARCH="):] for a in args if a.startswith("ARCH=")), "")
    return str(getattr(profile, "name", "") or "custom"), nvcc, gen


def _sources_tag(profile_key: str = "", nvcc: str = "", gencode: str = "") -> str:
    h = hashlib.sha256(door_rows_max_def().encode())   # the cap is part of the build: a changed cap is another library, never a stale cache hit
    if profile_key or nvcc or gencode:
        h.update(f"|profile={profile_key}|nvcc={nvcc}|gencode={gencode}".encode())   # another card generation = another library, never a stale cache hit
    for p in GRAPH_SOURCES:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def graph_library_path(profile: Any = None) -> str:
    """formhp-einecode B1 (review 12.11.): where ``build_graph_library(profile=...)`` keeps its library for the CURRENT sources, WITHOUT building it and without creating the cache
    directory. The name carries the profile key and the source hash (+ the profile's nvcc / gencode, the row cap): a library built from other sources is another file, never a stale hit."""
    key, p_nvcc, p_gen = _profile_build(profile)
    return os.path.join(_cache_dir(create=False), f"libformhp_graph_kernels_{key + '_' if key else ''}{_sources_tag(key, p_nvcc, p_gen)}.so")


def build_graph_library(force: bool = False, profile: Any = None, build: bool = True) -> str:
    """Build ``libformhp_graph_kernels.so`` (nvcc, sm_86 + sm_120, ``-Xptxas -Werror``) through the Makefile, once per source hash;
    concurrent builders serialise on a file lock. Returns the path. A missing nvcc is a named refusal.
    R1 (Ein Code): ``profile`` = the card profile (or its name) whose ``nvcc`` / ``gencode`` the build takes (sm70: CUDA 12.8 + compute_70); the library is
    cached under its own name per profile, ``None`` / a profile without own compiler settings is the default build, unchanged.
    B1 (review 12.11.): ``build=False`` = LOOK ONLY (the pre-boot check of a prebuilt cache, ``formhp_v100_graphlib check``): a library that is not in the cache directory for the
    current sources / profile is a NAMED refusal, nothing is compiled, no lock is taken, no directory is created. ``force`` and ``build=False`` exclude each other."""
    key, p_nvcc, p_gen = _profile_build(profile)
    if not build:
        if force:
            raise FormhpTransportUnavailable("build_graph_library: force=True and build=False contradict each other")
        so = graph_library_path(profile)
        if not os.path.exists(so):
            raise FormhpTransportUnavailable(
                f"no prebuilt graph kernel library for profile {key or 'default'} at {so} (cache dir {_cache_dir(create=False)}; sources hash {_sources_tag(key, p_nvcc, p_gen)}): "
                "the JIT build is refused in this mode -- build it on the box that has the compiler (formhp_v100_container/v100_graphlib.sh) from THIS source tree")
        return so
    out_dir = _cache_dir()
    so = os.path.join(out_dir, f"libformhp_graph_kernels_{key + '_' if key else ''}{_sources_tag(key, p_nvcc, p_gen)}.so")
    if os.path.exists(so) and not force:
        return so
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        if shutil.which("make") is None:
            raise FormhpTransportUnavailable("the captured Form B window needs `make` + nvcc to build libformhp_graph_kernels.so; make not found")
        # B2 (review 12.11.): a profile WITH its own compiler is built with that compiler or not at all -- the generic NVCC environment variable (the box's CUDA 13, no sm_70) is never
        # a fallback for it: a missing profile nvcc is a named refusal. Only a profile without an nvcc (the default build) takes the box's NVCC / cuda / PATH chain.
        if p_nvcc:
            if not os.path.exists(p_nvcc):
                raise FormhpTransportUnavailable(f"the {key} kernels need {p_nvcc} (the profile's nvcc); not found on this box -- build where it is (CUDA 12.8), or name a prebuilt library's folder with FLLIPER_FORMHP_GRAPH_LIB_DIR; "
                                                 "the generic NVCC variable is no substitute for a profile with its own compiler")
            nvcc = p_nvcc
        else:
            nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
        if nvcc is None:
            raise FormhpTransportUnavailable("the captured Form B window needs nvcc to build libformhp_graph_kernels.so; nvcc not found")
        tmp = f"{so}.{os.getpid()}.tmp"
        cmd = ["make", "-C", CSRC_DIR, f"NVCC={nvcc}", door_rows_max_def(), f"GRAPH_SO={tmp}"] + ([f"ARCH={p_gen}"] if p_gen else []) + [tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise FormhpTransportUnavailable(f"graph kernel build failed ({' '.join(cmd)}):\n{r.stdout}\n{r.stderr}")
        os.replace(tmp, so)
    return so


_LIB: Optional[ctypes.CDLL] = None
_LIBS: Dict[str, ctypes.CDLL] = {}          # R1: the loaded library per card profile key ("" = the default build, mirrored by _LIB)
_LIB_LOCK = threading.Lock()


def graph_lib(profile: Any = None, build: bool = True) -> ctypes.CDLL:
    """The loaded kernel library (built on first use), argtypes set, ABI verified against the ctypes mirrors. R1 (Ein Code): ``profile`` = the card profile
    (or its name) the library is built FOR (sm70: the V100's kernels, from the SAME sources); ``None`` = the profile of THIS process (LA12e: a V100 member
    process -> its sm_70 library; any other process -> the default sm_86 + sm_120 build, as before).
    B1: ``build=False`` = load a PREBUILT library only (see :func:`build_graph_library`)."""
    global _LIB
    if profile is None:
        # formhp-einecode LA12e (boot LA12B5d: formhp_order_peer_run returned 209 = cudaErrorNoKernelImageForDevice on both V100 member ranks): a caller that does
        # not name a profile (the order probe, the read-back timing, CudaGraphKernels) asks for THIS PROCESS's kernels. A V100 member process gets its sm_70
        # library (the same sources, the profile's nvcc / gencode, cached by source hash -- no nvcc at boot when the cache holds it); every other process
        # (3080 / 5090 / no CUDA) gets None back = the default sm_86 + sm_120 build, byte for byte as before.
        from flliper.srt.formhp_peer_graph import process_build_profile

        profile = process_build_profile()
    key = _profile_build(profile)[0]
    with _LIB_LOCK:
        if not key and _LIB is not None:
            return _LIB
        if key and key in _LIBS:
            return _LIBS[key]
        so_path = build_graph_library(profile=profile, build=build)
        L = ctypes.CDLL(so_path)
        # formhp-einecode LA12e (review A3): ONE line per process and library -- which kernel library this process resolved (profile + the .so), so a card without SASS in it is read off the log
        logger.info("FORMHP-GRAPH-LIB pid=%d profile=%s so=%s (%s)", os.getpid(), key or "default(sm_86+sm_120)", os.path.basename(so_path),
                    "named profile" if _profile_build(profile)[0] else "default build")
        L.formhp_graph_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_graph_abi.restype = ctypes.c_int
        buf = (u64 * 8)()
        n = L.formhp_graph_abi(buf, 8)
        want = (
            ctypes.sizeof(DoorEndpointC), ctypes.sizeof(XchgEndpointC), XchgEndpointC.deadline_ns.offset, XchgEndpointC.counter_base.offset,
            DoorEndpointC.deadline_ns.offset, DoorEndpointC.trace.offset, XCHG_UNROLL_MAX, 512,
        )
        if n != 8 or tuple(buf) != want:
            raise FormhpTransportUnavailable(
                f"graph kernel ABI drift: library (door sz, xchg sz, xchg deadline off, xchg counter off, door deadline off, door trace off, "
                f"unroll max, wait threads)={tuple(buf)} python={want}")
        cs = ctypes.c_void_p
        L.formhp_door_launch_store.argtypes = [DoorEndpointC, vp, vp, vp, i32, i32, cs]
        L.formhp_door_launch_wait_copy.argtypes = [DoorEndpointC, i32, i32, vp, i32, i32, i32, cs]
        L.formhp_door_launch_round_advance.argtypes = [vp, cs]
        L.formhp_xchg_launch_put.argtypes = [XchgEndpointC, vp, vp, vp, i32, i32, cs]
        L.formhp_xchg_launch_wait_add.argtypes = [XchgEndpointC, vp, i32, i32, i32, cs]
        for name in ("formhp_door_launch_store", "formhp_door_launch_wait_copy", "formhp_door_launch_round_advance", "formhp_xchg_launch_put",
                     "formhp_xchg_launch_wait_add"):
            getattr(L, name).restype = ctypes.c_int
        set_skip_argtypes(L)
        set_door_rows_argtypes(L)
        set_grid_argtypes(L)
        set_npeer_argtypes(L)
        if key:
            _LIBS[key] = L
        else:
            _LIB = L
        return L


def set_skip_argtypes(L: Any) -> None:
    """formhp-peerpipe-1026 (D2a): argtypes of the tier-skip launchers (formhp_xchg_kernels.cu / formhp_door_kernels.cu)."""
    cs = ctypes.c_void_p
    X = _ep_type(L)
    L.formhp_xchg_launch_put_skip.argtypes = [X, vp, vp, vp, i32, i32, vp, u32, vp, cs]
    L.formhp_xchg_launch_wait_add_skip.argtypes = [X, vp, i32, i32, i32, vp, cs]
    L.formhp_xchg_launch_count_selftest.argtypes = [vp, u32, vp, u32, vp, i32, cs]
    L.formhp_door_launch_store_credit.argtypes = [DoorEndpointC, vp, vp, vp, i32, i32, vp, cs]
    L.formhp_door_launch_wait_copy_skip.argtypes = [DoorEndpointC, i32, i32, vp, i32, i32, i32, vp, vp, cs]
    for name in ("formhp_xchg_launch_put_skip", "formhp_xchg_launch_wait_add_skip", "formhp_xchg_launch_count_selftest",
                 "formhp_door_launch_store_credit", "formhp_door_launch_wait_copy_skip", "formhp_xchg_seat_ctl_words", "formhp_door_ctl_words"):
        getattr(L, name).restype = ctypes.c_int


def set_door_rows_argtypes(L: Any) -> bool:
    """formhp-fenster-1027 (DOOR-ROWS): argtypes of the fused door tail (formhp_door_kernels.cu); False = the library has none (an older
    build or a test's fake library): the window keeps the wait+copy kernel, total.add_ and the cast."""
    if not all(hasattr(L, n) for n in ("formhp_door_launch_wait_add_rows", "formhp_door_launch_add_rows_selftest", "formhp_door_rows_max")):
        return False
    cs = ctypes.c_void_p
    L.formhp_door_launch_wait_add_rows.argtypes = [DoorEndpointC, i32, i32, vp, vp, vp, i32, i32, i32, i32, vp, vp, cs]
    L.formhp_door_launch_add_rows_selftest.argtypes = [vp, vp, vp, vp, i32, i32, u32, i32, i32, cs]
    for name in ("formhp_door_launch_wait_add_rows", "formhp_door_launch_add_rows_selftest", "formhp_door_rows_max"):
        getattr(L, name).restype = ctypes.c_int
    return True


DOOR_ROWS_TAG = "FORMHP-DOOR-ROWS"


def door_rows_enabled() -> bool:
    """``FLLIPER_FORMHP_DOOR_ROWS`` (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_DOOR_ROWS.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def door_rows_selftest(lib: Any, device: Any, *, hidden: int, topk: int, max_rows: int, stream_fn: Callable[[], int] = None,
                       seed: int = 1027) -> Tuple[bool, str]:
    """Boot self-test of the fused door tail's arithmetic (formhp_door_add_rows_body): a device buffer stands in for the CPU response,
    random router slots with rows WITHOUT a CPU-tier lookup (all -1), rows with one, signed zeros in total, every block / unroll shape the
    launcher allows at the production rows -- against torch: ``total + where(row has a CPU id, response, 0)`` and its ``.to(bfloat16)``,
    bit for bit. The response of a row without a CPU id is filled with garbage on purpose: the kernel must not read it (the CPU tier wrote
    +0.0f there, the old copy added that zero). ``(ok, why)``."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    stream = stream_fn() if stream_fn is not None else (_default_stream() if dev.type == "cuda" else 0)
    rmax = min(int(max_rows), int(lib.formhp_door_rows_max()))
    n_cases = 0
    for rows in sorted({1, 3, min(16, rmax), rmax}):
        for threads, unroll in ((512, 10), (96, 3), (32, 1)):
            slots_c = torch.randint(-1, 5, (rows, topk), generator=g, dtype=torch.int32)
            slots_c[slots_c > 0] = -1  # most entries are not CPU-tier ...
            slots_c[0] = -1  # ... row 0 has none
            if rows > 1:
                slots_c[1, 0] = 3  # ... row 1 has one
            total_c = torch.randn((rows, hidden), generator=g, dtype=torch.float32)
            total_c[:, :8] = -0.0  # -0.0 + (+0.0) = +0.0: the zero rows must be ADDED, not skipped
            src_c = torch.randn((rows, hidden), generator=g, dtype=torch.float32)
            has = (slots_c >= 0).any(dim=1)
            want = total_c + torch.where(has.unsqueeze(1), src_c, torch.zeros_like(src_c))
            src_c[~has] = float("nan")  # never read
            src, total, slots = src_c.to(dev), total_c.to(dev), slots_c.to(dev)
            out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
            rc = lib.formhp_door_launch_add_rows_selftest(src.data_ptr(), total.data_ptr(), out.data_ptr(), slots.data_ptr(), topk, rows,
                                                          hidden, threads, unroll, stream)
            if rc != 0:
                return False, f"launch returned {rc} (rows {rows}, threads {threads}, unroll {unroll})"
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            want_d = want.to(dev)
            if not tol_pair(want_d, total)[0]:   # formhp-p2b-1107: a tolerance, not bits (the kernel's summation order is free)
                bad = int((total.view(torch.int32) != want_d.view(torch.int32)).sum())
                return False, f"total differs from torch beyond the tolerance in {bad} elements (rows {rows}, threads {threads}, unroll {unroll})"
            if not tol_pair(want_d.to(torch.bfloat16), out)[0]:
                return False, f"bf16 output differs from total.to(bfloat16) (rows {rows}, threads {threads}, unroll {unroll})"
            n_cases += 1
    return True, f"{n_cases} cases within the tolerance (total and bf16 out), blocks 512/96/32"


PUTDOOR_TAG = "FORMHP-PUTDOOR"
PUTDOOR_ENV = "FLLIPER_FORMHP_PUTDOOR"


def putdoor_enabled() -> bool:
    """formhp-devdraft-c-1028: ``FLLIPER_FORMHP_PUTDOOR`` (default on; 0/false/no/off = put and door store as two launches). Read per
    call, like the other FORMHP switches."""
    return str(os.environ.get(PUTDOOR_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def set_putdoor_argtypes(L: Any) -> bool:
    """formhp-devdraft-c-1028: argtypes of the fused put+door launcher (formhp_xchg_kernels.cu); False = an older library without it."""
    try:
        fn = L.formhp_putdoor_launch_skip
        abi = L.formhp_putdoor_abi
    except AttributeError:
        return False
    cs = ctypes.c_void_p
    fn.argtypes = [_ep_type(L), DoorEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, cs]
    fn.restype = ctypes.c_int
    abi.restype = ctypes.c_int
    return int(abi()) == 1


#: qwen-uebertrag-1223 (q16): (host_win, seat) -> (the seat's partial slot offset as :func:`xchg_endpoint` moved it, the distance it added to the seat's two offsets because its answers land
#: in another region than ``host_win``)
_NEAR_DELTA: Dict[Tuple[int, int], Tuple[int, int]] = {}


def move_answers(xep: Any, seat: int, near: int) -> None:
    """The answers of ``seat`` lie ``near`` bytes (either sign) from where the endpoint's two offsets say: both offsets move, and :func:`window_offsets` knows by how much. 0 = they do not."""
    key = (int(xep.host_win or 0), int(seat))
    if not near:
        _NEAR_DELTA.pop(key, None)
        return
    xep.host_part_flag_off[seat] = (int(xep.host_part_flag_off[seat]) + int(near)) % (1 << 64)
    xep.host_part_slot_off[seat] = (int(xep.host_part_slot_off[seat]) + int(near)) % (1 << 64)
    _NEAR_DELTA[key] = (int(xep.host_part_slot_off[seat]), int(near) % (1 << 64))


def window_offsets(xep: Any) -> Any:
    """A copy of a host endpoint whose per-seat offsets are the window's own again (q16). The kernels only ever add them to ``host_win``; a self-test sizes its scratch window by them.

    An endpoint whose offsets ARE the window's own comes back as it is: a self-test hands its corrected copy to the scratch classes, which correct theirs. (9a82c284cd, 23.12.2026:
    the distance was taken off twice, FORMHP-SEATROWS asked for 137 TB and the row rule stayed off for the boot.)"""
    n = n_peers_of(xep)
    delta = {}
    for s in range(n):
        moved, d = _NEAR_DELTA.get((int(xep.host_win or 0), s), (None, 0))
        if d and int(xep.host_part_slot_off[s]) == moved:
            delta[s] = d
    if not delta:
        return xep
    out = type(xep).from_buffer_copy(xep)
    for s, d in delta.items():
        out.host_part_flag_off[s] = (int(xep.host_part_flag_off[s]) - d) % (1 << 64)
        out.host_part_slot_off[s] = (int(xep.host_part_slot_off[s]) - d) % (1 << 64)
    return out


def _scratch_lo(*offs: int) -> int:
    """formhp-pdconc1b-lane-1029: the lowest window offset a self-test scratch window must cover, rounded down to 256 B. The scratch
    endpoint's window pointer is ``buffer - lo``, so ``window + off`` lands in the buffer with the alignment of ``off`` kept -- lane D's
    offsets (behind the ~80 MiB of lane P, ``formhp_lane.FormhpLaneGeometry``) then need a scratch of their own span, not of their
    absolute offset. Lane P's offsets start at 0 / 8: ``lo`` = 0 there, the scratch is the one before."""
    lo = min(int(o) for o in offs)
    return lo - lo % 256


class _PutDoorScratch:
    """One private copy of everything the put / door store writes: two peer windows, a host window, a door, the state words and the
    two control word arrays, plus endpoint clones pointing at them (no trace, no abort mirrors)."""

    def __init__(self, xep: Any, dep: DoorEndpointC, alloc: Callable[[int], torch.Tensor], rows: int, round_no: int):
        xep = window_offsets(xep)
        hidden, topk = int(xep.hidden), int(xep.topk)
        n = n_peers_of(xep)  # formhp-v100-1106: one scratch window per seat
        payload = HEADER_BYTES + rows * hidden * 2 + rows * topk * 8
        self.peer_lo = _scratch_lo(xep.peer_req_flag_off, xep.peer_consumed_flag_off, xep.peer_req_slot_off)
        self.host_lo = _scratch_lo(*(xep.host_part_flag_off[s_] for s_ in range(n)))
        p_bytes = max(int(xep.peer_req_flag_off) + 64, int(xep.peer_consumed_flag_off) + 64,
                      int(xep.peer_req_slot_off) + payload + 64) - self.peer_lo
        p_bytes = (p_bytes + 255) // 256 * 256
        g = dep.geom
        d_bytes = D.MailboxLayout(max_rows=int(g.max_rows), hidden=int(g.hidden), topk=int(g.topk), nslot=int(g.nslot)).total_bytes
        self.peer = [alloc(p_bytes) for _ in range(n)]
        self.host = alloc(4096)
        self.door = alloc((d_bytes + 255) // 256 * 256)
        self.state = alloc(8 * int(C["FORMHP_DSTATE_WORDS"])).view(torch.int64)
        self.state[int(C["FORMHP_DSTATE_ROUND"])] = int(round_no)
        self.seat_ctl = alloc(8 * seat_ctl_words_of(xep)).view(torch.int64)
        self.door_ctl = alloc(8 * DOOR_CTL_WORDS).view(torch.int64)
        self.xep = type(xep).from_buffer_copy(xep)
        for s_ in range(n):
            self.xep.peer_win[s_] = self.peer[s_].data_ptr() - self.peer_lo
        self.xep.host_win, self.xep.d_state, self.xep.trace = self.host.data_ptr() - self.host_lo, self.state.data_ptr(), None
        if isinstance(self.xep, XchgEndpointNC):  # formhp-roundclock-1107: a self-test's scratch writes no clock table
            self.xep.seat_trace = None
        self.dep = DoorEndpointC.from_buffer_copy(dep)
        self.dep.door, self.dep.d_state, self.dep.trace = self.door.data_ptr(), self.state.data_ptr(), None
        for i in range(C["FORMHP_ABORT_MAX_PARTICIPANTS"]):
            self.dep.mirrors[i] = None
        self.dep.n_mirrors = 0

    def tensors(self) -> List[torch.Tensor]:
        return [*self.peer, self.door, self.state, self.seat_ctl, self.door_ctl]

    def names(self) -> Tuple[str, ...]:
        return (*(f"peer{s_}" for s_ in range(len(self.peer))), "door", "state", "seat_ctl", "door_ctl")


def putdoor_selftest(serial: Callable[..., None], fused: Callable[..., None], *, xep: Any, dep: DoorEndpointC, experts: int,
                     max_rows: int, device: Any, sync: Callable[[], None] = lambda: None, seed: int = 1028,
                     rows_set: Optional[Sequence[int]] = None, door_keep: int = -1) -> Tuple[bool, str]:
    """formhp-devdraft-c-1028 boot self-test FORMHP-PUTDOOR: the fused put+door launch against put_skip + store_credit, byte for byte,
    on private scratch copies of the real endpoints (peer windows, door, state, control words), rows 1 / max_rows, the first and the
    last layer of a round (the last one always copies h to both seats), random routing. ``serial`` / ``fused`` take
    (xep, dep, h, ids, w, rows, layer, tier_row, experts, seat_ctl, door_ids, door_w, door_ctl). Returns (ok, why)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    hidden, topk = int(xep.hidden), int(xep.topk)
    last = int(xep.layers_per_round) - 1
    cases = 0
    # formhp-v100-1106: the routed tier codes -- two partners: host / peer1 / peer2 (as before); N: every code up to the last seat's
    from flliper.srt.formhp_placement import peer_tier

    tier_hi = 3 if n_peers_of(xep) == 2 else peer_tier(n_peers_of(xep) - 1) + 1

    def alloc(n: int) -> torch.Tensor:
        return torch.zeros(int(n), dtype=torch.uint8, device=device)

    rows_all = sorted({int(r) for r in (rows_set if rows_set is not None else (1, int(max_rows))) if 0 < int(r) <= int(max_rows)})
    sparse = 0
    for rows in rows_all:
        for layer in sorted({0, last}):
            h = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16).to(device)
            ids = torch.randint(0, experts, (rows, topk), generator=gen, dtype=torch.int32).to(device)
            w = torch.rand(rows, topk, generator=gen).to(device)
            tier = torch.randint(0, tier_hi, (experts,), generator=gen, dtype=torch.uint8).to(device)
            door_ids_c = torch.randint(-1, experts, (rows, topk), generator=gen, dtype=torch.int32)
            door_ids_c[1::3] = -1  # rows without a CPU-tier lookup (the usual case): the CPU never reads their h
            door_ids = door_ids_c.to(device)
            door_w = torch.rand(rows, topk, generator=gen).to(device)
            a = _PutDoorScratch(xep, dep, alloc, rows, round_no=3)
            b = _PutDoorScratch(xep, dep, alloc, rows, round_no=3)
            serial(a.xep, a.dep, h, ids, w, rows, layer, tier, experts, a.seat_ctl, door_ids, door_w, a.door_ctl)
            fused(b.xep, b.dep, h, ids, w, rows, layer, tier, experts, b.seat_ctl, door_ids, door_w, b.door_ctl)
            sync()
            names = a.names()
            skipped = 0
            if door_keep >= 0:
                # formhp-barput-1029 (FORMHP-PUTGRID door_keep): the h of a door row the CPU never reads (row >= door_keep without a CPU-tier
                # id) is not stored -- it says so in its first 16 bytes, must be untouched behind them, and is left out of the byte comparison
                g = dep.geom
                lay = D.MailboxLayout(max_rows=int(g.max_rows), hidden=int(g.hidden), topk=int(g.topk), nslot=int(g.nslot))
                slot = lay.req_slot_off(D.door_seq(3, layer, int(dep.layers_per_round)))
                rb = int(g.hidden) * 2
                for r in range(int(door_keep), rows):
                    if bool((door_ids_c[r] >= 0).any()):
                        continue
                    lo, hi = slot + r * rb, slot + (r + 1) * rb
                    if bool(b.door[lo + 16:hi].ne(0).any()):
                        return False, f"rows {rows} layer {layer}: door row {r} (no CPU-tier id, >= door_keep {door_keep}) was stored"
                    if b.door[lo:lo + 16].cpu().view(torch.int32).tolist() != [NO_H] * 4:
                        return False, f"rows {rows} layer {layer}: door row {r} was not stored and does not say so"
                    b.door[lo:lo + 16] = 0
                    a.door[lo:hi] = 0
                    skipped += 1
            for name, x, y in zip(names, a.tensors(), b.tensors()):
                if not (tol_pair(x, y)[0] if x.is_floating_point() else torch.equal(x, y)):   # formhp-p2b-1107: floats by the tolerance; integer / flag words exact
                    n = int((x.view(torch.uint8) != y.view(torch.uint8)).sum())
                    return False, f"rows {rows} layer {layer}: {name} differs in {n} bytes"
            if not bool(a.door.ne(0).any()) or not bool(a.peer[0].ne(0).any()):
                return False, f"rows {rows} layer {layer}: the reference wrote nothing (vacuous comparison)"
            if int(a.state[int(C["FORMHP_DSTATE_ABORT"])]) != 0:
                return False, f"rows {rows} layer {layer}: the reference aborted (state word {int(a.state[int(C['FORMHP_DSTATE_ABORT'])]):#x})"
            cases += 1
            sparse += skipped
    tail = f", {sparse} unread door rows not stored (door_keep {door_keep})" if door_keep >= 0 else ""
    return True, (f"{cases} cases (rows {'/'.join(map(str, rows_all))}, layers 0/{last}): peer slots, door slot, state and control words "
                  f"byte-identical{tail}")


DOOR_EARLY_TAG = "FORMHP-DOOR-EARLY"
DOOR_ASK_LATE = 1  # FORMHP_DOOR_HOW_ASK_LATE (formhp_door_device.cuh)


def door_early_enabled() -> bool:
    """``FLLIPER_FORMHP_DOOR_EARLY`` (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_DOOR_EARLY.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def door_early_selftest(serial: Callable[..., None], fused: Callable[..., None], *, xep: Any, dep: DoorEndpointC, experts: int, rows: int, device: Any,
                        sync: Callable[[], None] = lambda: None, timed: int = 24, seed: int = 1224) -> Tuple[bool, str]:
    """v100-1224 (FORMHP-DOOR-EARLY): the put that asks for the answer of the layer before at its first step, on a scratch door in the HOST's memory as the real one is. An answer that is there is taken
    from what was asked (the state word for the wait stays 0) and everything the put writes is what put_skip + store_credit write; somebody else's stamp ends as it did, in an abort; an answer that comes
    late is waited for. Then the put's lead up to the settled door, asked early and asked late by turns, off the kernel's own stamps. ``(ok, why)``."""
    import threading
    import time

    from flliper.srt.formhp_graphclock import STORE_ENTER, TRACE_STRIDE

    pin = torch.device(device).type == "cuda"
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    hidden, topk, layer, turn = int(xep.hidden), int(xep.topk), 1, 3
    h = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16).to(device)
    ids = torch.randint(0, experts, (rows, topk), generator=gen, dtype=torch.int32).to(device)
    w = torch.rand(rows, topk, generator=gen).to(device)
    tier = torch.randint(0, 3, (experts,), generator=gen, dtype=torch.uint8).to(device)
    door_ids = torch.randint(-1, experts, (rows, topk), generator=gen, dtype=torch.int32).to(device)
    seq = D.door_seq(turn, layer - 1, int(dep.layers_per_round))
    g = dep.geom
    lay = D.MailboxLayout(max_rows=int(g.max_rows), hidden=hidden, topk=topk, nslot=int(g.nslot))
    at = lay.resp_slot_off(seq) + lay.resp_trailer_off
    wns, abort, code = (int(C[n]) for n in ("FORMHP_DSTATE_WAIT_NS", "FORMHP_DSTATE_ABORT", "FORMHP_DSTATE_LAST_CODE"))

    def scratch(late: bool, trace: Optional[torch.Tensor] = None) -> _PutDoorScratch:
        s = _PutDoorScratch(xep, dep, lambda n: torch.zeros(int(n), dtype=torch.uint8, device=device), rows, round_no=turn)
        s.door = torch.zeros(s.door.numel() + 4096, dtype=torch.uint8, pin_memory=pin)                 # the host's memory, on a page of its own as the server's door
        s.off = -s.door.data_ptr() % 4096
        s.dep.door, s.dep.how = s.door.data_ptr() + s.off, DOOR_ASK_LATE if late else 0
        s.door_ctl[0], s.door_ctl[1] = layer, rows                                                   # the layer before put its wait off
        if trace is not None:
            s.xep.trace, s.dep.trace = trace[0].data_ptr(), trace[1].data_ptr()
        return s

    def word(s: _PutDoorScratch, o: int) -> torch.Tensor:
        return s.door[s.off + o: s.off + o + 8].view(torch.int64)

    def answer(s: _PutDoorScratch, stamp: int) -> None:
        word(s, at)[0], word(s, at + 8)[0] = rows, stamp
        word(s, D.OFF_DONE)[0] = seq

    def put(fn: Callable[..., None], s: _PutDoorScratch) -> None:
        fn(s.xep, s.dep, h, ids, w, rows, layer, tier, experts, s.seat_ctl, door_ids, w, s.door_ctl)

    def start(s: _PutDoorScratch) -> Callable[[], None]:
        """The put on its way, and what waits for it (the CPU's form of the kernel returns only when it is through: a thread of its own)."""
        if pin:
            put(fused, s)
            return sync
        th = threading.Thread(target=put, args=(fused, s))
        th.start()
        return th.join

    for what, stamp in (("an answer that is there", seq), ("somebody else's stamp", seq - 1)):
        a, b = scratch(True), scratch(False)
        for fn, s in ((serial, a), (fused, b)):
            answer(s, stamp)
            put(fn, s)
        sync()
        took = int(b.state[wns])
        a.state[wns] = b.state[wns] = 0
        for name, x, y in zip(a.names(), a.tensors(), b.tensors()) if stamp == seq else ():           # (an abort: what the partners still get depends on who was first)
            if name == "door":
                x, y = (t[s.off: s.off + lay.total_bytes] for t, s in ((x, a), (y, b)))
            if not torch.equal(x, y):
                return False, f"{what}: {name} differs in {int((x.view(torch.uint8) != y.view(torch.uint8)).sum())} bytes"
        if int(a.state[abort]) != int(b.state[abort]) or bool(int(b.state[abort])) != (stamp != seq) or int(b.door_ctl[0]) or (stamp == seq) != (took == 0):
            return False, f"{what}: abort {int(b.state[abort]):#x} ({int(a.state[abort]):#x} without), {took} ns waited, deferred {int(b.door_ctl[0])}"
    for after in (0.02, 0.2, 1.0):                                                                   # (a busy host may answer before the put has begun: then it had nothing to wait for, and is asked again)
        late = scratch(False)
        t = threading.Timer(after, answer, (late, seq))
        t.start()
        put(fused, late)
        t.join()
        sync()
        if int(late.state[abort]) or int(late.state[code]) != int(C["FORMHP_WAIT_OK"]) or int(late.door_ctl[0]):
            return False, f"an answer that comes late: abort {int(late.state[abort]):#x}, code {int(late.state[code])}, {int(late.state[wns])} ns waited, deferred {int(late.door_ctl[0])}"
        if int(late.state[wns]):
            break
    else:
        return False, "an answer that comes late: never waited for"
    # the consumer writes while the put runs, each time a little later: whatever the put's early look finds, it goes on only behind the flag. Where both layers share a slot the consumer still finds its
    # request there when it writes the flag
    same = lay.req_slot_off(seq) == lay.req_slot_off(seq + 1)
    for i in range(timed and 64):
        s = scratch(False)
        word(s, at)[0], word(s, at + 8)[0], word(s, D.OFF_DONE)[0] = rows + (i & 1), seq - int(g.nslot), seq - 1
        req = s.door[s.off + lay.req_slot_off(seq): s.off + lay.req_slot_off(seq) + 64]
        req.fill_(0x5A)
        through = start(s)
        until = time.perf_counter() + i * 0.5e-6
        while time.perf_counter() < until:
            pass
        word(s, at)[0] = rows
        word(s, at + 8)[0] = seq
        whole = bool((req == 0x5A).all())
        word(s, D.OFF_DONE)[0] = seq
        through()
        if int(s.state[abort]) or int(s.door_ctl[0]) or same and not whole:
            return False, f"an answer written while the put runs ({i}): abort {int(s.state[abort]):#x}, deferred {int(s.door_ctl[0])}" + ("" if whole else ", the request overwritten before the flag")
    lead: Dict[bool, List[float]] = {True: [], False: []}
    trace = [torch.zeros((int(dep.layers_per_round), TRACE_STRIDE), dtype=torch.int64, device=device) for _ in range(2)]
    both = {k: scratch(k, trace) for k in lead}
    for s in both.values():
        answer(s, seq)
    for i in range(timed):
        for k, s in both.items():
            s.door_ctl[0] = layer
            put(fused, s)
            sync()
            if i >= 4:
                lead[k].append((int(trace[1][layer, STORE_ENTER]) - int(trace[0][layer, STORE_ENTER])) / 1e3)
            time.sleep(0)
    us = {k: sorted(v)[len(v) // 2] if v else float("nan") for k, v in lead.items()}
    if timed > 4 and not us[False] < us[True]:
        return False, f"no gain: the put's lead {us[True]:.1f} us asked late, {us[False]:.1f} asked early ({rows} rows)"
    return True, f"an answer that is there, one that comes late, 64 that come while the put runs, somebody else's stamp; the put's lead up to the settled door {us[True]:.1f} -> {us[False]:.1f} us ({rows} rows)"


SEAT_CTL_WORDS = 4  # FORMHP_XCHG_SEAT_CTL_WORDS (checked against the library at bind time)
DOOR_CTL_WORDS = 2  # FORMHP_DOOR_CTL_WORDS
TIERSKIP_TAG = "FORMHP-TIERSKIP"


def tier_skip_enabled() -> bool:
    """``FLLIPER_FORMHP_TIER_SKIP`` (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_TIER_SKIP.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


RAM_SEATS_TAG = "FORMHP-RAM-SEATS"
#: the seats this process's puts ask in every layer with a lookup in host RAM (formhp_xchg_kernels.cu g_formhp_ram_seats); it only grows
_RAM_SEATS = 0
#: cudaErrorNoDevice; cudaErrorInsufficientDriver, where there is no driver either
NO_DEVICE = (100, 35)


def _ram_seats_fn(lib: Any) -> Any:
    f = getattr(lib, "formhp_xchg_ram_seats", None)
    if f is not None:
        try:
            f.argtypes, f.restype = [u32, vp], ctypes.c_int
        except Exception:  # noqa: BLE001 -- a test's stand-in
            pass
    return f


def can_ask_ram_seats(lib: Any = None) -> bool:
    return _ram_seats_fn(graph_lib() if lib is None else lib) is not None


def ask_ram_seats(seats: int, *, lib: Any = None, stream: Optional[int] = None) -> int:
    """Ahead of an owner table that gives partners experts in host RAM (formhp_zc.ZcHost._push_tables), on the same stream: from the next round on the 5090's put sends each of these seats its rows, and its tail
    waits for the answer, in every layer with a lookup in host RAM -- not only where the seat has an expert of its own (FORMHP-TIERSKIP counted only those, and the owned expert was in nobody's sum). A seat
    stays once it was asked: a round that is under way may still run on the table before. Raises where the kernels cannot do it: no such table may go out then."""
    global _RAM_SEATS
    new = _RAM_SEATS | int(seats)
    if new != _RAM_SEATS:
        L = graph_lib() if lib is None else lib
        f = _ram_seats_fn(L)
        from flliper.srt.layers.moe import formhp_seat_rows

        formhp_seat_rows.owns_ram_experts(new, stream)
        rc = -1 if f is None else int(f(new, _default_stream() if stream is None else stream))
        if rc in NO_DEVICE:
            return new                                                                              # (a plan without a card, in a test: no round runs that could read the word)
        if rc != 0:
            raise RuntimeError(f"{RAM_SEATS_TAG}: the exchange cannot be told that seats {new:#b} own experts in host RAM (rc {rc}): their share would be missing in the sum")
        _RAM_SEATS = new
        logger.info("%s seats %s are asked in every layer with a lookup in host RAM from here on", RAM_SEATS_TAG, ",".join(str(s) for s in range(32) if new >> s & 1))
    return new


def count_selftest(lib: Any, device: Any, *, experts: int, stream_fn: Callable[[], int] = None, seed: int = 1026,
                   n_peers: int = 2) -> Tuple[bool, str]:
    """Boot self-test of the device seat count the skip decision rests on: random router ids (with out-of-range ones) against a random tier
    row, every decode lookup count up to 48 x 10 and beyond, a power-of-two block (the production 256) and two odd ones (the serial
    reduction), compared with torch. FORMHP-RAM-SEATS: the same with seats that may own experts in host RAM, for whom a lookup there counts, too; and a layer in which such a seat has nothing else.
    ``(ok, why)``; a raise is a failure with its name."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    from flliper.srt.formhp_placement import TIER_CPU, peer_tier

    n = int(n_peers)
    codes = [peer_tier(s_) for s_ in range(n)]
    hi = 4 if n == 2 else max(codes) + 1  # every code of the map: host, partners, cpu
    out = torch.zeros(n, dtype=torch.int32, device=dev)
    n_cases = 0
    stream = (stream_fn or _default_stream)()
    ask = _ram_seats_fn(lib)

    def case(n_ids: int, threads: int, ram: int, alone: bool = False) -> Optional[str]:
        ids_c = torch.randint(-3, experts + 3, (n_ids,), generator=g, dtype=torch.int32)
        tier_c = torch.randint(0, hi, (experts,), generator=g, dtype=torch.uint8)
        if alone:                                                                                  # nobody but the processor's tier has a lookup: exactly the layer that went wrong
            tier_c.fill_(TIER_CPU)
            ids_c.clamp_(0, experts - 1)
        ids, tier = ids_c.to(dev), tier_c.to(dev)
        out.fill_(-1)
        rc = lib.formhp_xchg_launch_count_selftest(ids.data_ptr(), n_ids, tier.data_ptr(), experts, out.data_ptr(), threads, stream)
        if rc != 0:
            return f"launch returned {rc} (n_ids {n_ids}, threads {threads})"
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        valid = (ids_c >= 0) & (ids_c < experts)
        t = tier_c.long()[ids_c.clamp(0, experts - 1).long()]
        shared = int(((t == TIER_CPU) & valid).sum())
        want = [int(((t == c_) & valid).sum()) + (shared if ram >> s_ & 1 else 0) for s_, c_ in enumerate(codes)]
        got = [int(v) for v in out.cpu().tolist()]
        return None if got == want else f"seat counts {got} != torch {want} (n_ids {n_ids}, threads {threads}, seats that own experts in host RAM {ram:#b})"

    if ask is not None and int(ask(0, stream)) != 0:
        return False, "the word of the seats that own experts in host RAM could not be written"
    try:
        for n_ids in (1, 7, 10, 80, 333, 480, 1000):
            for threads in (256, 96, 1):
                why = case(n_ids, threads, 0)
                if why is not None:
                    return False, why
                n_cases += 1
        said = ""
        if ask is not None:
            some = 0
            for ram in sorted({1, 1 << (n - 1), (1 << n) - 1}):
                if int(ask(ram, stream)) != 0:
                    return False, f"the word of the seats that own experts in host RAM could not be written ({ram:#b})"
                for n_ids, threads, alone in ((1, 256, True), (80, 256, True), (80, 256, False), (480, 96, False), (10, 1, True)):
                    why = case(n_ids, threads, ram, alone)
                    if why is not None:
                        return False, why
                    some += 1
            said = f", {some} with experts in host RAM a partner owns"
    finally:
        if ask is not None:
            ask(_RAM_SEATS, stream)                                                                 # what this process has said so far (0 at the start)
    return True, f"{n_cases} cases bit-equal, blocks 256/96/1{said}"


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-barput-1029: FORMHP-PUTGRID / FORMHP-TAIL -- the put and the add of the MoE window as grid launches (formhp_xchg_kernels.cu)
# ---------------------------------------------------------------------------------------------------------------------------
PUTGRID_TAG = "FORMHP-PUTGRID"
TAIL_TAG = "FORMHP-TAIL"
#: FORMHP_GRID_CTL_WORDS, FORMHP_PUTGRID_THREADS / _UNROLL_MAX / _BLOCKS_MAX, FORMHP_TAIL_THREADS / _UNROLL_MAX / _BLOCKS_MAX (formhp_grid_abi)
GRID_ABI = (16, 256, 8, 64, 256, 4, 256)
GRID_CTL_WORDS = GRID_ABI[0]
#: h vectors in flight per thread of the put grid (8 x 256 x 16 B = 32 KiB a block a step) and element groups per thread of the tail
PUTGRID_UNROLL = 4
TAIL_UNROLL = 2
#: door rows whose h the grid put always stores (the CPU's warm predictor reads the first kWarmMaxTok = 16 rows of every request,
#: formhp_nvfp4_avx2.cpp; a test pins the two); every further row only with a CPU-tier id (tier_run reads no other row). -1 = every row.
PUTGRID_DOOR_KEEP = 16
#: what a row that is not stored begins with, as int32 (formhp_xchg_kernels.cu FORMHP_NO_H; tier_run looks for it in the rows it computes with)
NO_H = 0x80010001 - (1 << 32)


def put_grid_door_keep(predictor: bool = True) -> int:
    """``FLLIPER_FORMHP_PUT_GRID_DOOR_SPARSE`` (default on): :data:`PUTGRID_DOOR_KEEP` where the processor's tier has the ``predictor`` that reads those rows (FORMHP-CPU-WARM), 0 where it has none; off = -1 (every door
    row, the byte-identical slot)."""
    return (PUTGRID_DOOR_KEEP if predictor else 0) if _env_switch("FLLIPER_FORMHP_PUT_GRID_DOOR_SPARSE") else -1


def _env_switch(name: str) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default (on)
        return str(os.environ.get(name, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def put_grid_enabled() -> bool:
    """``FLLIPER_FORMHP_PUT_GRID`` (environ.py, default on)."""
    return _env_switch("FLLIPER_FORMHP_PUT_GRID")


TAIL_SHARED_TAG = "FORMHP-TAIL-SHARED"
#: v100-1224: the tail that asks for everything it needs at once (formhp_tail_quick); ``how`` of the tailx launchers. From bit TAIL_HOW_FAR on: the seats whose answers do not lie in this card's memory
TAIL_QUICK_TAG = "FORMHP-TAIL-QUICK"
TAIL_HOW_QUICK, TAIL_HOW_FAR = 1, 8
#: row counts of the race: one session, four, the widest round. What a tail costs may grow with its blocks (the quick one did, 1.2 us a block, while every block looked into the host's memory itself)
RACE_ROWS = (8, 32)
#: CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER: this card takes other cards' writes in the order they were made (formhp_tail_quick, "FLAG FIRST, NUMBERS AT ONCE")
ORDER_OWNER = 100


def tail_shared_enabled() -> bool:
    """``FLLIPER_FORMHP_TAIL_SHARED`` (environ.py, default on)."""
    return _env_switch("FLLIPER_FORMHP_TAIL_SHARED")


def tail_shared_pair(serial: Callable[..., None], tailx: Callable[..., None], seed: int = 1224) -> Tuple[Callable[..., None], Callable[..., None]]:
    """v100-1224 (FORMHP-TAIL-SHARED): (the reference, the kernel) for :func:`tail_selftest` with a shared expert's update on top. The reference adds it as the host's tier did, in a step of its own ahead
    of the unfused pair; ``tailx`` takes it as an operand behind ``out``. Random values with signed zeros; the same tensor for both."""
    made: Dict[Tuple[int, ...], torch.Tensor] = {}

    def more(total: torch.Tensor) -> torch.Tensor:
        t = made.get(tuple(total.shape))
        if t is None:
            t = torch.randn(tuple(total.shape), generator=torch.Generator(device="cpu").manual_seed(int(seed))).mul_(3.0).to(torch.bfloat16)
            t[:, :2] = torch.tensor([0.0, -0.0], dtype=torch.bfloat16)
            t = made[tuple(total.shape)] = t.contiguous().to(total.device)
        return t

    def reference(x, d, total, *rest):
        total += more(total)
        serial(x, d, total, *rest)

    def kernel(x, d, total, out, *rest):
        tailx(x, d, total, out, more(total), *rest)
    return reference, kernel


def tail_quick_enabled() -> bool:
    """``FLLIPER_FORMHP_TAIL_QUICK`` (environ.py, default on)."""
    return _env_switch("FLLIPER_FORMHP_TAIL_QUICK")


def tail_quick_race(way: Callable[[bool], Callable[..., None]], *, xep: Any, dep: DoorEndpointC, max_rows: int, device: Any, launches: int = 24, turns: int = 7, far: int = 0,
                    card: Optional[Callable[[Any], Any]] = None, events: Optional[Callable[[], Any]] = None) -> List[Tuple[int, float, float]]:
    """v100-1224 (FORMHP-TAIL-QUICK): [(rows, us a launch today, us a launch asking at once)] with every partner's answer there and nothing for the CPU -- what a tail costs that has nothing to wait for.
    ``far``: the seats whose answers lie in the host's memory lie there here too. With all of them on the card the race said 7.2 -> 4.7 us where the rounds then took 11.7 at 8 rows and 95 at 64.
    ``way(quick)`` = the launch, with :func:`tail_selftest`'s arguments. Both ways in recorded graphs of ``launches`` tails that take turns: launched one by one from Python the card waits for the host, and
    both came out at the 8.4 us of a launch call (card probe; recorded 7.1 and 4.4). ``card`` / ``events`` = the recorder and the timing event (tests)."""
    from flliper.srt.layers.moe.formhp_marlin_grouped import _CudaCapture

    card, events = card or _CudaCapture, events or (lambda: torch.cuda.Event(enable_timing=True))
    n, gen, out = n_peers_of(xep), torch.Generator(device="cpu").manual_seed(7), []
    for rows in sorted({min(r, int(max_rows)) for r in (*RACE_ROWS, int(max_rows))}):
        held, replays, took = [], [], [[], []]
        for quick in (False, True):
            s = _TailScratch(xep, dep, device, rows=rows, layer=0, want=(1,) * n, cpu=False, gen=gen, far=far)
            launch, args = way(quick), s.args()
            launch(*args)
            g = card(device)
            replay, _none = g.capture(lambda launch=launch, args=args: [launch(*args) for _ in range(int(launches))])
            held.append((g, s))
            replays.append(replay)
        for replay in replays:
            replay()
        for _ in range(int(turns)):
            for i, replay in enumerate(replays):
                a, b = events(), events()
                a.record()
                replay()
                b.record()
                b.synchronize()
                took[i].append(a.elapsed_time(b) * 1e3 / int(launches))
        out.append((rows, sorted(took[0])[len(took[0]) // 2], sorted(took[1])[len(took[1]) // 2]))
        del replays
        for g, _s in held:
            g.close()
    return out


def tail_grid_enabled() -> bool:
    """``FLLIPER_FORMHP_TAIL_GRID`` (environ.py, default on)."""
    return _env_switch("FLLIPER_FORMHP_TAIL_GRID")


def set_grid_argtypes(L: Any) -> bool:
    """argtypes of the grid launchers; False = a library without them (older build, a test's fake) or an ABI table that differs from
    :data:`GRID_ABI` -- the window keeps the two-block put+door and the wait_add_skip + wait_add_rows pair."""
    try:
        put, tail, abi = L.formhp_putgrid_launch, L.formhp_tail_launch, L.formhp_grid_abi
    except AttributeError:
        return False
    cs = ctypes.c_void_p
    X = _ep_type(L)
    put.argtypes = [X, DoorEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, cs]
    tail.argtypes = [X, DoorEndpointC, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, cs]
    put.restype = tail.restype = ctypes.c_int
    more = getattr(L, "formhp_tailx_launch", None)  # v100-1224 (FORMHP-TAIL-SHARED)
    if more is not None:
        more.argtypes, more.restype = [X, DoorEndpointC, vp, vp, vp, i32, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, cs], ctypes.c_int
    far = getattr(L, "formhp_xchg_far_seats", None)  # v100-1226 (FORMHP-TAIL-QUICK)
    if far is not None:
        far.argtypes, far.restype = [X], u32
    abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    abi.restype = ctypes.c_int
    buf = (u64 * 8)()
    return int(abi(buf, 8)) == len(GRID_ABI) and tuple(int(v) for v in buf[: len(GRID_ABI)]) == GRID_ABI


def _i32(v: int) -> int:
    """A u32 value as the int32 with the same bits."""
    v = int(v) & 0xFFFFFFFF
    return v - (1 << 32) if v >= (1 << 31) else v


def _xchg_ids(xep: XchgEndpointC, round_no: int, layer: int) -> Tuple[int, int]:
    """Python twin of formhp_xchg_ids_raw: (seq32, use32) of (round, layer)."""
    window = int(round_no) * int(xep.layers_per_round) + int(layer)
    return window & 0xFFFFFFFF, (int(xep.counter_base) + window * int(xep.max_uses_per_window) + 1) & 0xFFFFFFFF


class _TailScratch:
    """Everything the tail (and the unfused pair it replaces) reads or writes for ONE layer, as private tensors: the host window with the
    peers' partials and their arrival flags, two peer windows (consumed flags), a door with the CPU tier's answer, the state words, the
    control words, total / cpu_slots / out -- plus endpoint clones pointing at them (no trace, no abort mirrors). ``clone()`` = the same
    contents in fresh tensors (the second run). ``far`` (v100-1226): the seats (bits) whose answers lie as a V100's do, in the host's memory (page-locked for a card), out of the window: the caller keeps
    the scratch until the kernel is through (the allocator of page-locked memory knows of no launch)."""

    def __init__(self, xep: Any, dep: DoorEndpointC, device: Any, *, rows: int, layer: int, want: Sequence[int], cpu: bool,
                 gen: torch.Generator, round_no: int = 3, src: Optional["_TailScratch"] = None, far: int = 0):
        xep = window_offsets(xep)
        self.rows, self.layer = int(rows), int(layer)
        dev = torch.device(device)
        # formhp-pdconc1b-lane-1029: the scratch windows cover the endpoint's offsets from their lowest one (``_scratch_lo``)
        self.n = n_peers_of(xep)  # formhp-v100-1106: one peer window per seat
        self.host_lo = _scratch_lo(*(xep.host_part_slot_off[s_] for s_ in range(self.n)), *(xep.host_part_flag_off[s_] for s_ in range(self.n)))
        self.peer_lo = _scratch_lo(xep.peer_consumed_flag_off, xep.peer_req_flag_off)
        if src is not None:
            self.t = {k: self._locked(v.clone(), dev) if k.startswith("far") else v.clone() for k, v in src.t.items()}
        else:
            self.t = self._fill(xep, dep, dev, want, cpu, gen, round_no)
        t = self.t
        for s_ in range(self.n):
            if (int(far) >> s_) & 1 and f"far{s_}" not in t:
                self._away(s_, xep, dev)
        self.xep = type(xep).from_buffer_copy(xep)
        for s_ in range(self.n):
            self.xep.peer_win[s_] = t[f"peer{s_}"].data_ptr() - self.peer_lo
        self.xep.host_win, self.xep.d_state, self.xep.trace = t["host"].data_ptr() - self.host_lo, t["state"].data_ptr(), None
        if isinstance(self.xep, XchgEndpointNC):  # formhp-roundclock-1107: no per-seat table either (a self-test writes no clock)
            self.xep.seat_trace = None
        for s_ in range(self.n):  # (the kernels add the offsets to the window's address, over the end of 64 bits: move_answers)
            if f"far{s_}" in t:
                at = t[f"far{s_}"].data_ptr() - int(self.xep.host_win)
                self.xep.host_part_flag_off[s_], self.xep.host_part_slot_off[s_] = at % (1 << 64), (at + self.FAR_SLOT) % (1 << 64)
        self.dep = DoorEndpointC.from_buffer_copy(dep)
        self.dep.door, self.dep.d_state, self.dep.trace = t["door"].data_ptr(), t["state"].data_ptr(), None
        for i in range(C["FORMHP_ABORT_MAX_PARTICIPANTS"]):
            self.dep.mirrors[i] = None
        self.dep.n_mirrors = 0

    #: a far seat's answer: its flag on a line of its own, then the slot
    FAR_SLOT = 128

    @staticmethod
    def _locked(t: torch.Tensor, dev: torch.device) -> torch.Tensor:
        return t.pin_memory() if dev.type == "cuda" else t

    def _away(self, seat: int, xep: Any, dev: torch.device) -> None:
        """The seat's answer goes to the host's memory; what stays behind in the window is nobody's."""
        slot, flag = int(xep.host_part_slot_off[seat]) - self.host_lo, int(xep.host_part_flag_off[seat]) - self.host_lo
        size, host = HEADER_BYTES + self.rows * int(xep.hidden) * int(xep.part_bytes), self.t["host"]
        buf = torch.zeros((self.FAR_SLOT + size + 255) // 256 * 256, dtype=torch.uint8)
        buf[self.FAR_SLOT: self.FAR_SLOT + size] = host[slot: slot + size].cpu()
        buf[:4] = host[flag: flag + 4].cpu()
        host[slot: slot + size] = host[flag: flag + 4] = 0x5A
        self.t[f"far{seat}"] = self._locked(buf, dev)

    def _fill(self, xep, dep, dev, want, cpu, gen, round_no) -> Dict[str, torch.Tensor]:
        rows, layer = self.rows, self.layer
        hidden, topk, pb = int(xep.hidden), int(dep.geom.topk), int(xep.part_bytes)
        hlo, plo = self.host_lo, self.peer_lo
        n = self.n
        hb = max(int(xep.host_part_slot_off[s_]) for s_ in range(n)) + HEADER_BYTES + rows * hidden * 4
        hb = max(hb, *(int(xep.host_part_flag_off[s_]) + 64 for s_ in range(n))) - hlo
        pbytes = max(int(xep.peer_consumed_flag_off), int(xep.peer_req_flag_off)) + 64 - plo
        g = dep.geom
        lay = D.MailboxLayout(max_rows=int(g.max_rows), hidden=int(g.hidden), topk=int(g.topk), nslot=int(g.nslot))
        host = torch.zeros((hb + 255) // 256 * 256, dtype=torch.uint8)
        peers = [torch.zeros((pbytes + 255) // 256 * 256, dtype=torch.uint8) for _ in range(n)]
        door = torch.zeros((lay.total_bytes + 255) // 256 * 256, dtype=torch.uint8)
        state = torch.zeros(int(C["FORMHP_DSTATE_WORDS"]), dtype=torch.int64)
        state[int(C["FORMHP_DSTATE_ROUND"])] = int(round_no)
        seq, use = _xchg_ids(xep, round_no, layer)
        last = layer + 1 >= int(xep.layers_per_round)
        for seat in range(n):
            if not (want[seat] or last):
                continue  # a seat without entries in this layer: nothing arrives, it is not waited on (its flag stays stale)
            base = int(xep.host_part_slot_off[seat]) - hlo
            host[base: base + 16].view(torch.int32).copy_(torch.tensor([_i32(seq), 0, 1, rows], dtype=torch.int32))
            part = torch.randn((rows, hidden), generator=gen) * 4
            part[0, :2] = torch.tensor([0.0, -0.0])
            n = rows * hidden * pb
            pdt = torch.bfloat16 if pb == 2 else torch.float32
            host[base + 16: base + 16 + n].view(pdt).copy_(part.to(pdt).reshape(-1))
            f = int(xep.host_part_flag_off[seat]) - hlo
            host[f: f + 4].view(torch.int32)[0] = _i32(use)
        slots = torch.full((rows, topk), -1, dtype=torch.int32)
        n_cold = torch.zeros(1, dtype=torch.int64)
        if cpu:
            flagged = [r for r in range(rows) if r % 3 == 1] or [0]
            for r in flagged:
                slots[r, r % topk] = 5 + r
            n_cold[0] = len(flagged)
        if cpu or last:
            dseq = D.door_seq(round_no, layer, int(dep.layers_per_round))
            ans = torch.randn((rows, hidden), generator=gen)
            has = (slots >= 0).any(dim=1)
            ans[~has] = float("nan")  # never read: the CPU tier wrote +0.0f there, the kernels add +0.0f without reading
            rb = lay.resp_slot_off(dseq)
            door[rb: rb + rows * hidden * 4].view(torch.float32).copy_(ans.reshape(-1))
            tr = door[rb + lay.resp_trailer_off: rb + lay.resp_trailer_off + 16].view(torch.int64)
            tr[0], tr[1] = rows, dseq
            door[D.OFF_DONE: D.OFF_DONE + 8].view(torch.int64)[0] = dseq
        seat_ctl = torch.zeros(seat_ctl_words_of(xep), dtype=torch.int64)
        for s_ in range(self.n):
            seat_ctl[s_] = int(want[s_])
        total = torch.randn((rows, hidden), generator=gen)
        total[:, :3] = -0.0  # -0.0 + (+0.0) = +0.0: a zero contribution must still be ADDED
        out = torch.zeros((rows, hidden), dtype=torch.bfloat16)
        t = dict(host=host, **{f"peer{s_}": peers[s_] for s_ in range(self.n)}, door=door, state=state, seat_ctl=seat_ctl,
                 door_ctl=torch.zeros(DOOR_CTL_WORDS, dtype=torch.int64), n_cold=n_cold, slots=slots, total=total, out=out,
                 grid_ctl=torch.zeros(GRID_CTL_WORDS, dtype=torch.int64))
        return {k: v.to(dev) for k, v in t.items()}

    def args(self) -> Tuple[Any, ...]:
        t = self.t
        return (self.xep, self.dep, t["total"], t["out"], t["slots"], self.rows, self.layer, t["seat_ctl"], t["n_cold"], t["door_ctl"],
                t["grid_ctl"])


#: compared after a tail case (WAIT_NS of the state words is the door wait's elapsed time: masked)
_TAIL_COMPARED = ("total", "out", "host", "peer0", "peer1", "door", "state", "seat_ctl", "door_ctl")


def _bits(x: torch.Tensor) -> torch.Tensor:
    """The bit pattern of a float tensor (torch.equal on floats says -0.0 == +0.0 and NaN != NaN)."""
    if x.dtype == torch.bfloat16:
        return x.view(torch.int16)
    if x.dtype == torch.float32:
        return x.view(torch.int32)
    return x


#: FORMHP_DOOR_ROWS_MAX of the kernels (formhp_door_kernels.cuh) -- ONE source, the host's row cap (formhp-sitze16-1110, review A2: it was a literal 64 here and in the .cuh, so at 16 seats
#: = 128 rows the DOOR-ROWS / TAIL / PUTGRID self-tests failed and every bucket ran unfused). Every build passes this number as -DFORMHP_DOOR_ROWS_MAX (:func:`door_rows_max_def`);
#: the backend still compares the library's own ``formhp_door_rows_max()``.
DOOR_ROWS_MAX = _rows_cap.DOOR_ADAPTER_MAX_ROWS


def tail_selftest(serial: Callable[..., None], tail: Callable[..., None], *, xep: Any, dep: DoorEndpointC, max_rows: int, device: Any,
                  sync: Callable[[], None] = lambda: None, seed: int = 1029, rows_set: Optional[Sequence[int]] = None,
                  launches: int = 1, far: int = 0) -> Tuple[bool, str]:
    """formhp-barput-1029 boot self-test FORMHP-TAIL: the grid tail against the unfused pair (wait_add_skip, then wait_add_rows), bit for bit,
    on private scratch copies of the real endpoints: rows 1 / 8 / max_rows, stage combinations host only (no peer entries, empty CPU
    layer: deferred), host + both peers, host + seat 0 + CPU, host + both peers + CPU, the round's last layer (both seats and the door
    always waited), random partials with signed zeros, NaN in the CPU rows the kernels must not read. ``serial`` / ``tail`` take
    (xep, dep, total, out, cpu_slots, rows, layer, seat_ctl, n_cold, door_ctl, grid_ctl); ``launches`` > 1 runs the tail that often on the
    same fresh contents with the SAME grid control words (the counters must come back to zero after every launch). ``far`` (v100-1226): the seats whose answers lie in the host's memory. Returns (ok, why)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    last = int(xep.layers_per_round) - 1
    rmax = min(int(max_rows), int(dep.geom.max_rows), DOOR_ROWS_MAX)
    rows_all = sorted({int(r) for r in (rows_set if rows_set is not None else (1, 8, rmax)) if 0 < int(r) <= rmax})
    n = n_peers_of(xep)
    none, every, seat0 = (0,) * n, (1,) * n, (1,) + (0,) * (n - 1)
    combos = (("host", 0, none, False), ("host+peers", 0, every, False), ("host+seat0+cpu", 0, seat0, True),
              ("host+peers+cpu", 0, every, True), ("last", last, none, False))
    if n > 2:  # formhp-v100-1106: a mixed set -- every other seat waited on, the sum skips the others in seat order
        combos += (("host+odd+cpu", 0, tuple(s_ % 2 for s_ in range(n)), True),)
    compared = ("total", "out", "host", *(f"peer{s_}" for s_ in range(n)), "door", "state", "seat_ctl", "door_ctl")
    n_launch = max(1, int(launches))
    wns, abort = int(C["FORMHP_DSTATE_WAIT_NS"]), int(C["FORMHP_DSTATE_ABORT"])
    cases = 0
    for rows in rows_all:
        for name, layer, want, cpu in combos:
            p = _TailScratch(xep, dep, device, rows=rows, layer=layer, want=want, cpu=cpu, gen=gen, far=far)  # pristine contents
            a = _TailScratch(xep, dep, device, rows=rows, layer=layer, want=want, cpu=cpu, gen=gen, src=p, far=far)
            serial(*a.args())
            grid_ctl, held = torch.zeros(GRID_CTL_WORDS, dtype=torch.int64, device=device), []
            for _ in range(n_launch):
                b = _TailScratch(xep, dep, device, rows=rows, layer=layer, want=want, cpu=cpu, gen=gen, src=p, far=far)
                b.t["grid_ctl"] = grid_ctl
                held.append(b)
                tail(*b.args())
            sync()
            for key in compared:
                x, y = a.t[key], b.t[key]
                if key == "state":
                    x, y = x.clone(), y.clone()
                    x[wns] = y[wns] = 0
                xv, yv = _bits(x), _bits(y)
                if not (tol_pair(x, y)[0] if x.is_floating_point() else torch.equal(xv, yv)):   # formhp-p2b-1107: floats by the tolerance; integer / flag words exact
                    return False, f"rows {rows} {name}: {key} differs in {int((xv != yv).sum())} elements"
            if int(a.t["state"][abort]) != 0:
                return False, f"rows {rows} {name}: the reference aborted (state word {int(a.t['state'][abort]):#x})"
            if torch.isnan(b.t["total"]).any():
                return False, f"rows {rows} {name}: a CPU row without a CPU-tier lookup was read (NaN in total)"
            g = grid_ctl.cpu()
            if int(g[8]) != 0 or int(g[9]) != 0 or int(g[10]) != n_launch:
                return False, f"rows {rows} {name}: tail grid control words not reset (ticket/done/launch = {g[8:11].tolist()})"
            cases += 1
    return True, (f"{cases} cases (rows {'/'.join(map(str, rows_all))} x host / +peers / +seat0+cpu / +peers+cpu / last layer, {n_launch} "
                  "launch(es)): total, bf16 out, windows, door, state and control words within the tolerance (flags / integer words exact)")


# ---------------------------------------------------------------------------------------------------------------------------
# endpoints
# ---------------------------------------------------------------------------------------------------------------------------
def door_endpoint(spec: Dict[str, Any], d_state_ptr: int, *, trace: int = 0) -> DoorEndpointC:
    """``FormhpDoorEndpoint`` from ``formhp_door_runtime.LayerDoor.endpoint_spec`` (device-visible addresses) + the state array."""
    ep = DoorEndpointC()
    ep.door = spec["door"]
    for i in range(C["FORMHP_ABORT_MAX_PARTICIPANTS"]):
        ep.mirrors[i] = spec["mirrors"][i] if i < len(spec["mirrors"]) else None
    ep.d_state = d_state_ptr
    g = spec["geom"]
    ep.geom = GeomC(g["max_rows"], g["hidden"], g["topk"], g["nslot"])
    ep.deadline_ns = int(spec["deadline_ns"])
    ep.layers_per_round = int(spec["layers_per_round"])
    ep.self_ = int(spec["self"])
    ep.n_mirrors = int(spec["n_mirrors"])
    ep.probe_mask = int(spec["probe_mask"])
    ep.load_mode = int(spec["load_mode"])
    ep.claim_mode = int(spec["claim_mode"])
    ep.trace = trace or None
    return ep


def _window_ptr(transport: Any, dst: int) -> int:
    fn = getattr(transport, "graph_window_ptr", None)
    if fn is None:
        raise FormhpTransportUnavailable(
            f"{type(transport).__name__} exposes no device-visible window pointer (graph_window_ptr): the captured exchange kernels "
            "write the peers' windows directly; only the BAR1 and the pinned host-staged transports can")
    return int(fn(dst))


#: formhp-d2d-1029: the bits of the endpoints' ``readback`` word (formhp_xchg_kernels.cu FORMHP_READBACK_ON / FORMHP_FENCE_ONCE /
#: FORMHP_READBACK_SEAT0 / FORMHP_READBACK_SEAT1 -- the last two: the read-back for ONE request edge of the host's put, FORMHP-PEER-ORDER)
READBACK_ON, FENCE_ONCE, READBACK_SEAT0, READBACK_SEAT1 = 1, 2, 4, 8


def kernel_fence_once_on() -> bool:
    """formhp-d2d-1029 ``FLLIPER_FORMHP_KERNEL_FENCE_ONCE`` (default on): the captured put kernels (host request put / grid put, the peer's
    partial put / grid put) order their payload before the flag / done count by the block barrier + ONE system fence of thread 0 instead of
    a membar.sys per thread. formb192 (1029_142758, peer grid put at 48 rows: 240 warps fencing): payload_us 29-43 vs 12-15 one-block;
    peer_wait bs6 7.4-10.3 vs 2.2-3.0 ms. Bytes unchanged. 0 = a fence per thread (as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_KERNEL_FENCE_ONCE.get())
    except Exception:  # noqa: BLE001 -- bare unit test: default on
        return os.environ.get("FLLIPER_FORMHP_KERNEL_FENCE_ONCE", "1").strip().lower() not in ("0", "false", "off", "no")


def readback_word(readback: bool, seats: Sequence[bool] = (False, False)) -> int:
    """The endpoints' ``readback`` word: bit 0 = the non-posted read-back on every put, bit 1 = FENCE_ONCE (from the switch), bits 2 / 3 =
    the read-back for the host's request to seat 0 / seat 1 only (formhp-d2d-1029 FORMHP-PEER-ORDER: that edge failed the boot probe);
    formhp-v100-1106: seat s = READBACK_SEAT0 << s for every seat given."""
    w = (READBACK_ON if readback else 0) | (FENCE_ONCE if kernel_fence_once_on() else 0)
    for s_, on in enumerate(seats):
        if on:
            w |= READBACK_SEAT0 << s_
    return w


def readback_fields(word: int, n_peers: int = 2) -> str:
    """formhp-d2d-1029 (Q1 SOLL 3): the ``readback`` word as named fields for the ON / boot lines (never a bare bit word); one
    ``readback_seat<s>`` field per seat (formhp-v100-1106: ``n_peers`` seats, two by default)."""
    w = int(word)
    seats = " ".join(f"readback_seat{s_}={int(bool(w & (READBACK_SEAT0 << s_)))}" for s_ in range(max(2, int(n_peers))))
    return f"readback={int(bool(w & READBACK_ON))} fence_once={int(bool(w & FENCE_ONCE))} {seats}"


def kernel_no_readback_on() -> bool:
    """formhp-d2d-1029 ``FLLIPER_FORMHP_KERNEL_NO_READBACK`` (default on): the CAPTURED decode kernels' puts (host request put / grid put, the
    peer's partial put) order payload before flag with the system fence + the release.sys flag store ALONE -- the non-posted 4-B read-back
    between them (one PCIe round trip across the switch per put, ~1-2 us; PEERGRAPH readback_us 1-2) is dropped. The prefill / copy-engine
    path keeps its read-back fence (FLLIPER_FORMHP_BAR1_FENCE: CE writes are outside the GPU memory model). 0 = the read-back as before.

    What carries it (Q1 review 29.10., corrected): (a) visibility on this topology is established --
    section 9: 98 tries with RO on (DevCtl 293f), both directions, the whole slot complete at the first scan right after the flag; the older
    "flag before payload" signature was a geometry bug (sorted sg entries in _bind_region / connect_peer, fix a3b96b9376), not ordering;
    (b) the D2D bench of 29.10. 13:32 (d2d_bench_1029_133200) is a SMOKE result only: 16 000 valid rounds (the 5090<->3080B 64-B cell is
    invalid: start offset, e4a1a05c5), a stand-in kernel (one Triton program of 4 warps, st.release.sys by EVERY thread = a fence per warp,
    not FENCE_ONCE), payload <= 64 KiB, only the last word checked, no parallel load, RO state not recorded; (c) the per-boot insurance is
    FORMHP-PEER-ORDER (formhp_peer_order.py): the real put kernels, every word, all four edges at once, 41 KB / 250 KB; an edge that fails
    gets its read-back back (bits READBACK_SEAT0/1 here, READBACK_ON in that peer's endpoint), named."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_KERNEL_NO_READBACK.get())
    except Exception:  # noqa: BLE001 -- bare unit test: default on
        return os.environ.get("FLLIPER_FORMHP_KERNEL_NO_READBACK", "1").strip().lower() not in ("0", "false", "off", "no")


def xchg_endpoint(exchange: FormhpExchangeV2, d_state_ptr: int, *, deadline_ns: int = C["FORMHP_DOOR_DEADLINE_DONE_NS"],
                  readback: Optional[bool] = None, trace: int = 0, seat_trace: int = 0) -> Any:
    """``FormhpXchgEndpoint`` of the HOST exchange: the peers' windows (seat order), this rank's window, the offsets of slot 0.
    formhp-v100-1106: two partners = ``XchgEndpointC`` (the captured kernels of today, byte for byte); any other partner count =
    ``XchgEndpointNC`` (the N-partner kernels, ``n_peers`` seats; the backend then launches through :class:`NPeerLib`)."""
    g: FormhpExchangeGeometry = exchange.geometry
    if not exchange.is_host:
        raise FormhpTransportUnavailable(f"rank {exchange.rank} is not the host of this exchange")
    if exchange.exchange_mode != "put":
        raise FormhpTransportUnavailable(
            f"the captured exchange needs the put + out-of-band flag mode, this exchange is {exchange.exchange_mode!r}")
    if exchange.window.dtype != torch.uint8:
        raise FormhpTransportUnavailable("the host window must be a uint8 tensor")
    peers = sorted(g.peers)
    n = len(peers)
    if n == 2:
        ep = XchgEndpointC()
    elif XCHGN_NP_MIN <= n <= XCHG_MAX_PEERS:
        ep = XchgEndpointNC()
        ep.n_peers = n
    else:
        raise FormhpTransportUnavailable(
            f"the captured exchange carries 2 partners (legacy kernels) or {XCHGN_NP_MIN}..{XCHG_MAX_PEERS} (formhp_xchgn_*), this world has {n}")
    for seat, p in enumerate(peers):
        ep.peer_win[seat] = _window_ptr(exchange.transport, p)
    ep.host_win = int(exchange.window.data_ptr())
    ep.d_state = d_state_ptr
    ep.trace = trace or None
    if isinstance(ep, XchgEndpointNC):  # formhp-roundclock-1107: the per-seat table exists only in the N-partner endpoint
        ep.seat_trace = seat_trace or None
    ep.deadline_ns = int(deadline_ns)
    ep.layers_per_round = g.layers_per_round
    ep.max_uses_per_window = g.max_uses_per_window
    ep.peer_req_flag_off = g.peer_req_arrive_flag(0)
    ep.peer_req_slot_off = g.peer_req_slot(0)
    ep.peer_consumed_flag_off = g.peer_part_consumed_flag(0)
    for seat in range(n):
        # qwen-uebertrag-1223 (q16): a seat that answers into a region of this card (while the others answer into the staged window) lies at another base. The kernels add a seat's offset to
        # ``host_win``, 64 bits wide: the distance between the two regions goes into the offset, the endpoint and the kernels stay what they are
        ep.host_part_flag_off[seat] = g.host_part_arrive_flag(seat, 0)
        ep.host_part_slot_off[seat] = g.host_part_slot(seat, 0)
        move_answers(ep, seat, int(exchange.inbox_ptr(seat)) - int(ep.host_win) if getattr(exchange, "near_seats", ()) else 0)
    ep.counter_base = exchange._counter_base % (1 << 32)
    ep.hidden = g.hidden_size
    ep.topk = g.top_k
    seats: Sequence[bool] = (False, False)
    if readback is None:
        routes = getattr(exchange.transport, "route_names", None)
        names = routes().values() if callable(routes) else ("bar1",)
        readback = any(n == "bar1" for n in names) and os.environ.get("FLLIPER_FORMHP_BAR1_FENCE", "1") != "0"
        if readback and kernel_no_readback_on():  # formhp-d2d-1029: fence.sc.sys + release.sys flag order the stores; no extra read-back
            readback = False
            # ... except on a request edge the boot order probe did not pass (FORMHP-PEER-ORDER; no verdict in this process = none)
            from flliper.srt.layers.moe.formhp_peer_order import host_seat_readback

            seats = host_seat_readback()
    ep.readback = readback_word(bool(readback), seats)
    ep.part_bytes = int(g.partial_dtype(1, 1).itemsize)  # a decode-size window: bf16 (2) when the geometry says so, else fp32 (4)
    if g.dtype_bytes != 2:
        raise FormhpTransportUnavailable("the exchange kernels carry bf16 rows (dtype_bytes 2)")
    if HEADER_BYTES != 16:
        raise FormhpTransportUnavailable("the exchange kernels assume a 16-byte header")
    return ep


def _default_stream() -> int:
    return int(torch.cuda.current_stream().cuda_stream)


# ---------------------------------------------------------------------------------------------------------------------------
# the backend
# ---------------------------------------------------------------------------------------------------------------------------
class CudaGraphBackend:
    """:class:`~flliper.srt.formhp_graph_window.GraphBackend` on the cards. ``lib`` / ``stream_fn`` are injectable (a CPU test records the
    launches of a fake library: arguments, order and the absence of host reads)."""

    #: formhp-peerpipe-1026: class defaults, so a backend built without __init__ (tests) is the always-wait backend
    tier_skip = False
    tier_skip_why = "not bound"
    #: formhp-fenster-1027: the fused door tail (wait + row-masked add + bf16 cast), armed by bind_window after its self-test
    door_rows = False
    door_rows_why = "not bound"
    #: formhp-devdraft-c-1028: put + door store as one launch, armed by bind_window after its self-test (needs the tier-skip control words)
    put_door = False
    put_door_why = "not bound"
    #: formhp-barput-1029: the put+door as a grid (FORMHP-PUTGRID) and the peer+door tail as one grid launch (FORMHP-TAIL), each armed after
    #: its boot self-test; grid_ctl = their VRAM control words (u64[GRID_CTL_WORDS], zeroed once at the first bind)
    put_grid = False
    put_grid_why = "not bound"
    put_grid_keep = -1
    tail = False
    tail_why = "not bound"
    grid_ctl: Optional[torch.Tensor] = None
    #: qwen-v100-1223 (FORMHP-SEATROWS): formhp_seat_rows.HostRows once the seats behind a slow link get only their rows; None = every row travels
    seat_rows: Optional[Any] = None
    #: formhp-v100-1106: the partner count of the endpoint and the skip kernels' control words (two partners: 4, as before)
    n_peers = 2
    seat_ctl_words = SEAT_CTL_WORDS

    def __init__(self, exchange: FormhpExchangeV2, door_spec: Dict[str, Any], state_ptr: int, *, deadline_ns: int = C["FORMHP_DOOR_DEADLINE_DONE_NS"],
                 copy_threads: int = C["FORMHP_DOOR_COPY_THREADS"], copy_unroll: int = C["FORMHP_DOOR_COPY_UNROLL"],
                 xchg_unroll: int = XCHG_UNROLL_MAX, lib: Any = None, stream_fn: Callable[[], int] = _default_stream,
                 xchg_ep: Optional[XchgEndpointC] = None, xchg_trace: int = 0, door_trace: int = 0, seat_trace: int = 0):
        self.lib = lib if lib is not None else graph_lib()
        self.stream_fn = stream_fn
        g = exchange.geometry
        self.hidden = g.hidden_size
        # formhp-window-1026: the kernels' %globaltimer trace tables (FORMHP-GRAPHCLOCK); 0 = off. By-value endpoint fields, so they
        # are baked into the capture: set them here, before any launch.
        self.door_ep = door_endpoint(door_spec, state_ptr, trace=int(door_trace))
        self.xchg_ep = xchg_ep if xchg_ep is not None else xchg_endpoint(exchange, state_ptr, deadline_ns=deadline_ns,
                                                                         trace=int(xchg_trace), seat_trace=int(seat_trace))
        self.state_ptr = state_ptr
        # formhp-v100-1106: N != 2 partners launch the formhp_xchgn_* twins under the legacy names (NPeerLib); two partners: the library as is
        self.n_peers = n_peers_of(self.xchg_ep)
        self.seat_ctl_words = seat_ctl_words_of(self.xchg_ep)
        if isinstance(self.xchg_ep, XchgEndpointNC) and not isinstance(self.lib, NPeerLib):
            if lib is None and not hasattr(self.lib, "formhp_xchgn_launch_put"):
                raise FormhpTransportUnavailable("the kernel library carries no N-partner exchange launchers (formhp_xchgn_*)")
            self.lib = NPeerLib(self.lib, self.n_peers)
        bad = xchg_endpoint_violation(self.xchg_ep) if xchg_ep is None else None  # an injected endpoint (a test's recording lib) is its own
        if bad is not None:  # the kernels would refuse every launch: name it NOW (construction falls back to the eager window)
            raise FormhpTransportUnavailable(f"the captured exchange endpoint violates the kernel contract: {bad[1]}")
        door_rows = int(door_spec["geom"]["max_rows"])
        self.max_rows = min(door_rows, int(g.max_decode_rows))
        if int(door_spec["geom"]["hidden"]) != g.hidden_size or int(door_spec["geom"]["topk"]) != g.top_k:
            raise FormhpTransportUnavailable(
                f"door geometry (hidden {door_spec['geom']['hidden']}, topk {door_spec['geom']['topk']}) does not match the exchange "
                f"({g.hidden_size}, {g.top_k})")
        self.copy_threads, self.copy_unroll, self.xchg_unroll = int(copy_threads), int(copy_unroll), int(xchg_unroll)
        self.launches = 0
        # formhp-peerpipe-1026 (D2a): the tier-skip launchers, armed by bind_window after the boot self-test; off = the always-wait kernels
        self.tier_skip = False
        self.tier_skip_why = "not bound"
        self._tier_of: Optional[torch.Tensor] = None
        self._cold: Optional[torch.Tensor] = None
        self.seat_ctl: Optional[torch.Tensor] = None
        self.door_ctl: Optional[torch.Tensor] = None

    def bind_window(self, *, tier_of: torch.Tensor, cold: torch.Tensor, selftest: Optional[Callable[[], Tuple[bool, str]]] = None) -> bool:
        """formhp-peerpipe-1026 (D2a): wire the host tier map (uint8 [L, E], updated in place by the swaps) and the window's per-layer cold
        count (GraphStats.cold, int64 [L]) into the skip launchers, after the device count passed its self-test. Called by
        FormhpGraphRuntime before any capture. One named line either way; any failure = the always-wait kernels (correct, slower)."""
        rank = getattr(self, "rank", 0)
        if not tier_skip_enabled():
            self.tier_skip_why = "FLLIPER_FORMHP_TIER_SKIP=0"
            logger.info("%s OFF (%s): every layer waits on both peers and the CPU door", TIERSKIP_TAG, self.tier_skip_why)
            return False
        if tier_of.device.type != "cuda":
            self.tier_skip_why = f"the tier map is on {tier_of.device}, the skip kernels read it on the card"
            logger.info("%s OFF (%s): every layer waits on both peers and the CPU door", TIERSKIP_TAG, self.tier_skip_why)
            return False
        try:
            if tier_of.dtype != torch.uint8 or tier_of.dim() != 2 or not tier_of.is_contiguous():
                raise ValueError(f"tier_of must be a contiguous uint8 [L, E] tensor (is {tier_of.dtype} {tuple(tier_of.shape)})")
            if cold.dtype != torch.int64 or not cold.is_contiguous() or cold.device != tier_of.device:
                raise ValueError(f"cold must be a contiguous int64 tensor on {tier_of.device} (is {cold.dtype} on {cold.device})")
            if int(self.lib.formhp_xchg_seat_ctl_words()) != self.seat_ctl_words or int(self.lib.formhp_door_ctl_words()) != DOOR_CTL_WORDS:
                raise ValueError("control word counts of the library differ from the Python mirror")
            ok, why = (selftest or (lambda: count_selftest(self.lib, tier_of.device, experts=int(tier_of.shape[1]),
                                                           stream_fn=self.stream_fn, n_peers=self.n_peers)))()
        except Exception as exc:  # noqa: BLE001 -- the always-wait kernels are always correct
            ok, why = False, f"{type(exc).__name__}: {exc}"
        if not ok:
            self.tier_skip_why = why
            logger.error("%s self-test FAILED -> always-wait kernels (%s)", TIERSKIP_TAG, why)
            return False
        self._tier_of, self._cold = tier_of, cold
        self.seat_ctl = torch.zeros(self.seat_ctl_words, dtype=torch.int64, device=tier_of.device)
        self.door_ctl = torch.zeros(DOOR_CTL_WORDS, dtype=torch.int64, device=tier_of.device)
        self.tier_skip, self.tier_skip_why = True, why
        logger.info("%s self-test PASSED (%s): a peer seat / the CPU door is waited on only in layers with lookups in its tier "
                    "(rank %s, layers %d, experts %d)", TIERSKIP_TAG, why, rank, int(tier_of.shape[0]), int(tier_of.shape[1]))
        from flliper.srt.layers.moe import formhp_seat_rows as _seatrows

        _seatrows.clear(self.lib, self.stream_fn())
        self.bind_door_rows(tier_of.device)
        self.bind_put_door(tier_of.device, experts=int(tier_of.shape[1]))
        self.bind_put_grid(tier_of.device, experts=int(tier_of.shape[1]))
        self.bind_tail(tier_of.device)
        self.seat_rows = _seatrows.arm_host(self, tier_of.device, experts=int(tier_of.shape[1]))
        from flliper.srt.layers.moe import formhp_ways as _ways

        self.ways = _ways.arm(self)
        from flliper.srt.layers.moe import formhp_seats_gone as _gone

        self.gone = _gone.arm(self, tier_of.device, experts=int(tier_of.shape[1]))
        return True

    #: v100-1224 (FORMHP-WAYS): what the switch file turns off while recorded rounds run
    ways: Any = None
    #: FORMHP-SEATS-GONE: which partners are out of the rounds; None = this server's rounds have every partner in them
    gone: Any = None

    def _grid_ctl(self, device: Any) -> torch.Tensor:
        if self.grid_ctl is None:
            self.grid_ctl = torch.zeros(GRID_CTL_WORDS, dtype=torch.int64, device=device)
        return self.grid_ctl

    #: the processor's tiers behind the door (formhp_door_runtime.DoorTier); None = not known here
    door_tiers: Optional[Sequence[Any]] = None

    def predictor(self) -> bool:
        """Does the processor read the first rows of every request, whoever they ask for (FORMHP-CPU-WARM)? Asked before the rounds are recorded: they send it those rows or not. Where it has no predictor by now it gets none
        later (``DoorTier.warm_install``)."""
        if self.door_tiers is None or any(getattr(t, "warm", None) is not None or not hasattr(t, "only_its_rows") for t in self.door_tiers):
            return True
        for t in self.door_tiers:
            t.only_its_rows = True
        return False

    def bind_put_grid(self, device: Any, *, experts: int, selftest: Optional[Callable[[], Tuple[bool, str]]] = None) -> bool:
        """formhp-barput-1029 (FORMHP-PUTGRID): arm the grid put+door after its boot self-test (byte for byte against put_skip +
        store_credit, rows 1 / 8 / max_rows). One named line either way; off = the two-block put+door launch (correct, slower)."""
        rank = getattr(self, "rank", 0)
        self.put_grid = False
        if not put_grid_enabled():
            self.put_grid_why = "FLLIPER_FORMHP_PUT_GRID=0"
        elif not self.put_door:
            self.put_grid_why = f"FORMHP-PUTDOOR is not armed ({self.put_door_why})"
        elif not set_grid_argtypes(self.lib):
            self.put_grid_why = "the kernel library carries no grid launchers (or their ABI table differs)"
        else:
            _serial = _grid = None
            try:
                if selftest is None:
                    lib, stream_fn = self.lib, self.stream_fn
                    keep = put_grid_door_keep(self.predictor())
                    scratch_ctl = torch.zeros(GRID_CTL_WORDS, dtype=torch.int64, device=device)  # reused across the cases: the resets are tested too

                    def _serial(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
                        self._rc(lib.formhp_xchg_launch_put_skip(x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(),
                                                                 e, seat.data_ptr(), stream_fn()), "selftest put_skip", layer)
                        self._rc(lib.formhp_door_launch_store_credit(d, h.data_ptr(), dids.data_ptr(), dw.data_ptr(), rows, layer,
                                                                     dctl.data_ptr(), stream_fn()), "selftest store_credit", layer)

                    def _grid(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
                        self._rc(lib.formhp_putgrid_launch(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e,
                                                           seat.data_ptr(), dids.data_ptr(), dw.data_ptr(), dctl.data_ptr(), scratch_ctl.data_ptr(),
                                                           0, PUTGRID_UNROLL, keep, stream_fn()), "selftest putgrid", layer)

                    selftest = lambda: putdoor_selftest(_serial, _grid, xep=self.xchg_ep, dep=self.door_ep, experts=int(experts),  # noqa: E731
                                                        max_rows=int(self.max_rows), device=device, rows_set=(1, 8, int(self.max_rows)),
                                                        sync=lambda: torch.cuda.synchronize(device), door_keep=keep)
                ok, why = selftest()
            except Exception as exc:  # noqa: BLE001 -- the two-block launch is always correct
                ok, why = False, f"{type(exc).__name__}: {exc}"
            if ok:
                self._grid_ctl(device)
                self.put_grid_keep = put_grid_door_keep(self.predictor())
                self.put_grid, self.put_grid_why = True, why
                logger.info("%s self-test PASSED (%s): put (both peers) + door store as ONE grid launch, h read once and stored to every "
                            "destination from many SMs (rank %s, rows %d, unroll %d, door_keep %d)", PUTGRID_TAG, why, rank, int(self.max_rows),
                            PUTGRID_UNROLL, self.put_grid_keep)
                if _serial is not None:
                    self.bind_door_early(device, experts=int(experts), selftest=lambda: door_early_selftest(
                        _serial, _grid, xep=self.xchg_ep, dep=self.door_ep, experts=int(experts), rows=min(8, int(self.max_rows)), device=device, sync=lambda: torch.cuda.synchronize(device)))
                return True
            self.put_grid_why = why
            logger.error("%s self-test FAILED -> the two-block put+door launch (%s)", PUTGRID_TAG, why)
            return False
        logger.info("%s OFF (%s): the two-block put+door launch", PUTGRID_TAG, self.put_grid_why)
        return False

    def bind_door_early(self, device: Any, *, experts: int, selftest: Callable[[], Tuple[bool, str]]) -> bool:
        """v100-1224 (FORMHP-DOOR-EARLY): the grid put asks for the host's answer to the layer before at its first step, where the boot found that right and quicker. The word travels with the door's
        endpoint into every recorded put. One named line either way; off = the put asks when it settles the door, as before."""
        ok, why = False, "FLLIPER_FORMHP_DOOR_EARLY=0"
        if door_early_enabled():
            try:
                ok, why = selftest()
            except Exception as exc:  # noqa: BLE001 -- asking late is always correct
                why = f"{type(exc).__name__}: {exc}"
        self.door_early, self.door_early_why = ok, why
        self.door_ep.how = 0 if ok else DOOR_ASK_LATE
        if ok:
            logger.info("%s ON, self-test PASSED (%s): behind a layer without CPU lookups the put no longer waits for two trips over the bus one after the other (GRAPHCLOCK put_confirm; "
                        "FLLIPER_FORMHP_DOOR_EARLY=0 = as before)", DOOR_EARLY_TAG, why)
        else:
            (logger.info if why.startswith("FLLIPER_") or why.startswith("no gain") else logger.error)("%s OFF (%s): the put asks when it settles the door", DOOR_EARLY_TAG, why)
        return ok

    def bind_tail(self, device: Any, selftest: Optional[Callable[[], Tuple[bool, str]]] = None) -> bool:
        """formhp-barput-1029 (FORMHP-TAIL): arm the grid tail (peer wait + door wait + one add pass + bf16 cast) after its boot self-test
        (bit for bit against wait_add_skip + wait_add_rows). Needs DOOR-ROWS armed (the same deferred-wait protocol and row mask). One named
        line either way; off = the two one-block kernels."""
        rank = getattr(self, "rank", 0)
        self.tail = self.tail_shared = self.tail_quick = False
        if not tail_grid_enabled():
            self.tail_why = "FLLIPER_FORMHP_TAIL_GRID=0"
        elif not self.door_rows or not self.tier_skip or self._cold is None:
            self.tail_why = f"DOOR-ROWS is not armed ({self.door_rows_why})"
        elif not set_grid_argtypes(self.lib):
            self.tail_why = "the kernel library carries no grid launchers (or their ABI table differs)"
        else:
            _serial = None
            try:
                if selftest is None:
                    lib, stream_fn = self.lib, self.stream_fn
                    topk = int(self.door_ep.geom.topk)

                    def _serial(x, d, total, out, slots, rows, layer, seat, cold, dctl, gctl):
                        self._rc(lib.formhp_xchg_launch_wait_add_skip(x, total.data_ptr(), rows, layer, self.xchg_unroll, seat.data_ptr(),
                                                                      stream_fn()), "selftest wait_add_skip", layer)
                        self._rc(lib.formhp_door_launch_wait_add_rows(d, layer, rows, total.data_ptr(), out.data_ptr(), slots.data_ptr(), topk,
                                                                      rows, self.copy_threads, self.copy_unroll, cold.data_ptr(),
                                                                      dctl.data_ptr(), stream_fn()), "selftest wait_add_rows", layer)

                    def _tail(x, d, total, out, slots, rows, layer, seat, cold, dctl, gctl):
                        self._rc(lib.formhp_tail_launch(x, d, total.data_ptr(), out.data_ptr(), slots.data_ptr(), topk, rows, layer, TAIL_UNROLL,
                                                        seat.data_ptr(), cold.data_ptr(), dctl.data_ptr(), gctl.data_ptr(), 0, stream_fn()),
                                 "selftest tail", layer)

                    selftest = lambda: tail_selftest(_serial, _tail, xep=self.xchg_ep, dep=self.door_ep, max_rows=int(self.max_rows),  # noqa: E731
                                                     device=device, launches=2, sync=lambda: torch.cuda.synchronize(device))
                ok, why = selftest()
            except Exception as exc:  # noqa: BLE001 -- the unfused pair is always correct
                ok, why = False, f"{type(exc).__name__}: {exc}"
            if ok:
                self._grid_ctl(device)
                self.tail, self.tail_why = True, why
                logger.info("%s self-test PASSED (%s): peer wait, door wait, ONE add pass (host, seat 0, seat 1, CPU) and the bf16 cast as one "
                            "grid launch (rank %s, rows %d, unroll %d)", TAIL_TAG, why, rank, int(self.max_rows), TAIL_UNROLL)
                if _serial is not None:
                    self.bind_tail_shared(device, _serial)
                    self.bind_tail_quick(device, _serial)
                return True
            self.tail_why = why
            logger.error("%s self-test FAILED -> wait_add_skip + wait_add_rows (%s)", TAIL_TAG, why)
            return False
        logger.info("%s OFF (%s): wait_add_skip + wait_add_rows", TAIL_TAG, self.tail_why)
        return False

    def seat_there(self) -> bool:
        """v100-1225 (FORMHP-SEEN-THERE): the library's seat stamps say in their lowest bit whether an answer lay there at the first look; False = an older one, only the time can tell."""
        fn = getattr(self.lib, "formhp_xchg_seen_there", None)
        return fn is not None and int(fn()) == 1

    #: v100-1224: the window hands the shared expert's update to its tail (FORMHP-TAIL-SHARED); the tail asks for everything it needs at once (FORMHP-TAIL-QUICK)
    tail_shared = tail_quick = False
    tail_shared_why = tail_quick_why = "not bound"
    #: v100-1226: the seats (bits) whose answers do not lie in this card's memory, None = the library cannot say
    far_seats: Optional[int] = None

    def _tail_how(self) -> int:
        """``how`` of the quick tail in this server."""
        return TAIL_HOW_QUICK | int(self.far_seats or 0) << TAIL_HOW_FAR

    def _why_not_quick(self, device: Any) -> Optional[str]:
        """v100-1226: where the answers lie, and whether this card takes the writes of others in their order; the reason the quick tail stays off, or None."""
        from flliper.srt.layers.moe import formhp_peer_order as po

        fn = getattr(self.lib, "formhp_xchg_far_seats", None)
        if fn is None:
            return "the kernel library cannot say which answers lie in the host's memory"
        self.far_seats = int(fn(self.xchg_ep))
        if self.far_seats == (1 << self.n_peers) - 1:
            return None
        said = po.writes_ordering(torch.device(device).index or 0)
        if said is None or int(said) < ORDER_OWNER:
            return f"no gain that would be safe: this card does not promise to take other cards' writes in their order (GPU_DIRECT_RDMA_WRITES_ORDERING={po.WO_NAMES.get(said, said)})"
        return None

    def _tailx(self, how: int, more: Optional[Callable[[torch.Tensor], torch.Tensor]] = None) -> Callable[..., None]:
        """The tail with its two operands more, called with :func:`tail_selftest`'s arguments."""
        fn, topk = self.lib.formhp_tailx_launch, int(self.door_ep.geom.topk)

        def launch(x, d, total, out, *rest):
            m, rest = (rest[0], rest[1:]) if more is not None else (None, rest)
            slots, rows, layer, seat, cold, dctl, gctl = rest
            self._rc(fn(x, d, total.data_ptr(), out.data_ptr(), None if m is None else m.data_ptr(), how, slots.data_ptr(), topk, rows, layer, TAIL_UNROLL, seat.data_ptr(), cold.data_ptr(),
                        dctl.data_ptr(), gctl.data_ptr(), 0, self.stream_fn()), "selftest tailx", layer)
        return launch

    def _tail_part(self, name: str, tag: str, enabled: bool, env: str, check: Callable[[], Tuple[bool, str]], on: str, off: str) -> bool:
        """Arms one of the tail's two parts after its boot self-test; one named line either way."""
        ok, why = False, f"{env}=0"
        if enabled:
            if getattr(self.lib, "formhp_tailx_launch", None) is None:
                why = "the kernel library has no such tail"
            else:
                try:
                    ok, why = check()
                except Exception as exc:  # noqa: BLE001 -- the tail as it was is always correct
                    why = f"{type(exc).__name__}: {exc}"
        setattr(self, name, ok)
        setattr(self, f"{name}_why", why)
        if ok:
            logger.info("%s ON, self-test PASSED (%s): %s (%s=0 = as before)", tag, why, on, env)
        else:
            (logger.info if why.startswith(("FLLIPER_", "no gain")) else logger.error)("%s OFF (%s): %s", tag, why, off)
        return ok

    def bind_tail_shared(self, device: Any, serial: Callable[..., None]) -> bool:
        """v100-1224 (FORMHP-TAIL-SHARED): the grid tail adds the shared expert's update as well, in the pass that adds the partners' partials, instead of a kernel of its own behind the 5090's experts
        (11.7 us of a layer at 8 rows, 23 at 64: GRAPHCLOCK host_add_ms, the Qwen). Its self-test: the same cases with an update on top, against the sum in two steps."""
        def check() -> Tuple[bool, str]:
            a, b = tail_shared_pair(serial, self._tailx(0, more=lambda t: t))
            return tail_selftest(a, b, xep=self.xchg_ep, dep=self.door_ep, max_rows=int(self.max_rows), device=device, launches=2, sync=lambda: torch.cuda.synchronize(device))
        return self._tail_part("tail_shared", TAIL_SHARED_TAG, tail_shared_enabled(), "FLLIPER_FORMHP_TAIL_SHARED", check,
                               "the window's tail adds the shared expert's update with the partners' partials, no kernel of its own behind this card's experts",
                               "the host's tier adds the shared expert's update")

    def bind_tail_quick(self, device: Any, serial: Callable[..., None]) -> bool:
        """v100-1224 (FORMHP-TAIL-QUICK): the tail that asks for everything it needs at once, where the boot found it right (the cases of the tail's own self-test, without and with a shared expert's update)
        and quicker with every answer there."""
        def check() -> Tuple[bool, str]:
            why = self._why_not_quick(device)
            if why is not None:
                return False, why
            how, far = self._tail_how(), int(self.far_seats or 0)
            kw = dict(xep=self.xchg_ep, dep=self.door_ep, max_rows=int(self.max_rows), device=device, launches=2, sync=lambda: torch.cuda.synchronize(device), far=far)
            ok, why = tail_selftest(serial, self._tailx(how), **kw)
            if ok:
                a, b = tail_shared_pair(serial, self._tailx(how, more=lambda t: t))
                ok, why = tail_selftest(a, b, seed=1224, **kw)
            if not ok:
                return False, why
            race = tail_quick_race(lambda quick: self._tailx(how if quick else 0), xep=self.xchg_ep, dep=self.door_ep, max_rows=int(self.max_rows), device=device, far=far)
            said = ", ".join(f"{rows} rows {today:.2f} -> {quick:.2f}" for rows, today, quick in race)
            if sum(quick - today for _rows, today, quick in race) >= 0:
                return False, f"no gain: us a tail with every answer there, today -> asking at once: {said}"
            where = ",".join(str(s) for s in range(int(self.n_peers)) if far >> s & 1) or "none"
            return True, f"{why}; answers in the host's memory: seats {where}; us a tail with every answer there, today -> asking at once: {said}"
        return self._tail_part("tail_quick", TAIL_QUICK_TAG, tail_quick_enabled(), "FLLIPER_FORMHP_TAIL_QUICK", check,
                               "a block of the window's tail reads every word of this card's memory at once and then the partials; one block looks for the answers that lie in the host's",
                               "the tail's first block reads the exchange's words one behind the other and tells the others")

    def bind_put_door(self, device: Any, *, experts: int, selftest: Optional[Callable[[], Tuple[bool, str]]] = None) -> bool:
        """formhp-devdraft-c-1028 (FORMHP-PUTDOOR): arm the fused put+door launch after its boot self-test. One named line either way;
        off = put_skip and store_credit as two launches (correct, one graph node more per layer)."""
        rank = getattr(self, "rank", 0)
        self.put_door = False
        if not putdoor_enabled():
            self.put_door_why = f"{PUTDOOR_ENV}=0"
        elif not self.tier_skip or self.door_ctl is None or self.seat_ctl is None:
            self.put_door_why = "the tier-skip control words are not bound"
        elif not set_putdoor_argtypes(self.lib):
            self.put_door_why = "the kernel library carries no fused put+door launcher"
        else:
            try:
                if selftest is None:
                    lib, stream_fn = self.lib, self.stream_fn

                    def _serial(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
                        self._rc(lib.formhp_xchg_launch_put_skip(x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(),
                                                                 e, seat.data_ptr(), stream_fn()), "selftest put_skip", layer)
                        self._rc(lib.formhp_door_launch_store_credit(d, h.data_ptr(), dids.data_ptr(), dw.data_ptr(), rows, layer,
                                                                     dctl.data_ptr(), stream_fn()), "selftest store_credit", layer)

                    def _fused(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
                        self._rc(lib.formhp_putdoor_launch_skip(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(),
                                                                e, seat.data_ptr(), dids.data_ptr(), dw.data_ptr(), dctl.data_ptr(),
                                                                stream_fn()), "selftest putdoor", layer)

                    selftest = lambda: putdoor_selftest(_serial, _fused, xep=self.xchg_ep, dep=self.door_ep, experts=int(experts),  # noqa: E731
                                                        max_rows=int(self.max_rows), device=device,
                                                        sync=lambda: torch.cuda.synchronize(device))
                ok, why = selftest()
            except Exception as exc:  # noqa: BLE001 -- the two launches are always correct
                ok, why = False, f"{type(exc).__name__}: {exc}"
            if ok:
                self.put_door, self.put_door_why = True, why
                logger.info("%s self-test PASSED (%s): put (both peers) and the door store run as ONE launch of two blocks per layer "
                            "(rank %s, rows %d)", PUTDOOR_TAG, why, rank, int(self.max_rows))
                return True
            self.put_door_why = why
            logger.error("%s self-test FAILED -> put and door store as two launches (%s)", PUTDOOR_TAG, why)
            return False
        logger.info("%s OFF (%s): put and door store as two launches", PUTDOOR_TAG, self.put_door_why)
        return False

    def bind_door_rows(self, device: Any, selftest: Optional[Callable[[], Tuple[bool, str]]] = None) -> bool:
        """formhp-fenster-1027 (DOOR-ROWS): arm the fused door tail after its boot self-test (needs the tier-skip control words: the
        same deferred-wait protocol). One named line either way; off = the wait+copy kernel, total.add_ and the cast (correct, slower)."""
        rank = getattr(self, "rank", 0)
        if not door_rows_enabled():
            self.door_rows_why = "FLLIPER_FORMHP_DOOR_ROWS=0"
        elif not self.tier_skip or self.door_ctl is None or self._cold is None:
            self.door_rows_why = "the tier-skip control words are not bound"
        elif not set_door_rows_argtypes(self.lib):
            self.door_rows_why = "the kernel library carries no fused door tail"
        else:
            topk = int(self.door_ep.geom.topk)
            try:
                ok, why = (selftest or (lambda: door_rows_selftest(self.lib, device, hidden=int(self.hidden), topk=topk,
                                                                   max_rows=int(self.max_rows), stream_fn=self.stream_fn)))()
                if ok and int(self.max_rows) > int(self.lib.formhp_door_rows_max()):
                    ok, why = False, f"decode slot of {self.max_rows} rows above the kernel's row mask ({int(self.lib.formhp_door_rows_max())})"
            except Exception as exc:  # noqa: BLE001 -- the unfused tail is always correct
                ok, why = False, f"{type(exc).__name__}: {exc}"
            if ok:
                self.door_rows, self.door_rows_why = True, why
                logger.info("%s self-test PASSED (%s): after the CPU's DONE only the rows with a CPU-tier lookup are read over PCIe, added "
                            "into the window sum and cast to bf16 in the same kernel (rank %s, rows %d, hidden %d)", DOOR_ROWS_TAG, why, rank,
                            int(self.max_rows), int(self.hidden))
                return True
            self.door_rows_why = why
            logger.error("%s self-test FAILED -> wait+copy, add, cast (%s)", DOOR_ROWS_TAG, why)
            return False
        logger.info("%s OFF (%s): the door copies every response row, then total.add_ and the cast", DOOR_ROWS_TAG, self.door_rows_why)
        return False

    def _rc(self, rc: int, what: str, layer: int, args: str = "") -> None:
        self.launches += 1
        if rc != 0:
            named = XCHG_CONTRACT_NAMES.get(int(rc))
            why = (f"contract check {named}" if named else
                   f"cudaError {rc} ({'cudaErrorInvalidValue: a refused argument or launch configuration' if rc == 1 else 'see the CUDA error table'}; "
                   "a code from the library's contract table would have named the check, so this is the launch itself or a pending error of an earlier call)")
            raise GraphLaunchError(f"{what} (layer {layer}) returned {rc}: {why}" + (f"; args: {args}" if args else ""))

    @staticmethod
    def _check(t: torch.Tensor, dtype: torch.dtype, name: str) -> None:
        if t.dtype != dtype or not t.is_contiguous():
            raise GraphLaunchError(f"{name} must be a contiguous {dtype} tensor, got {t.dtype} contiguous={t.is_contiguous()}")

    def put_request(self, layer, h, ids32, w32):
        self._check(h, torch.bfloat16, "h")
        self._check(ids32, torch.int32, "ids")
        self._check(w32, torch.float32, "weights")
        if self.tier_skip:
            E = int(self._tier_of.shape[1])
            rc = self.lib.formhp_xchg_launch_put_skip(self.xchg_ep, h.data_ptr(), ids32.data_ptr(), w32.data_ptr(), int(h.shape[0]), layer,
                                                      self._tier_of.data_ptr() + layer * E, E, self.seat_ctl.data_ptr(), self.stream_fn())
            self._rc(rc, "formhp_xchg_launch_put_skip", layer, _xchg_launch_args(
                h_ptr=h.data_ptr(), ids_ptr=ids32.data_ptr(), w_ptr=w32.data_ptr(), n_rows=int(h.shape[0]), experts=E))
            return
        rc = self.lib.formhp_xchg_launch_put(self.xchg_ep, h.data_ptr(), ids32.data_ptr(), w32.data_ptr(), int(h.shape[0]), layer, self.stream_fn())
        self._rc(rc, "formhp_xchg_launch_put", layer, _xchg_launch_args(
            h_ptr=h.data_ptr(), ids_ptr=ids32.data_ptr(), w_ptr=w32.data_ptr(), n_rows=int(h.shape[0]), hidden=int(h.shape[1]), topk=int(ids32.shape[-1])))

    def put_door_submit(self, layer, h, ids32, w32, cpu_slots, cpu_w):
        """formhp-devdraft-c-1028 (FORMHP-PUTDOOR): put_request + door_submit as one launch (armed only with the tier-skip kernels)."""
        self._check(h, torch.bfloat16, "h")
        self._check(ids32, torch.int32, "ids")
        self._check(w32, torch.float32, "weights")
        self._check(cpu_slots, torch.int32, "cpu slots")
        self._check(cpu_w, torch.float32, "cpu weights")
        E = int(self._tier_of.shape[1])
        if self.put_grid:  # formhp-barput-1029 (FORMHP-PUTGRID): the same bytes, one grid launch
            rc = self.lib.formhp_putgrid_launch(self.xchg_ep, self.door_ep, h.data_ptr(), ids32.data_ptr(), w32.data_ptr(), int(h.shape[0]), layer,
                                                self._tier_of.data_ptr() + layer * E, E, self.seat_ctl.data_ptr(), cpu_slots.data_ptr(),
                                                cpu_w.data_ptr(), self.door_ctl.data_ptr(), self.grid_ctl.data_ptr(), 0, PUTGRID_UNROLL,
                                                self.put_grid_keep, self.stream_fn())
            self._rc(rc, "formhp_putgrid_launch", layer, _xchg_launch_args(
                h_ptr=h.data_ptr(), ids_ptr=ids32.data_ptr(), w_ptr=w32.data_ptr(), slots_ptr=cpu_slots.data_ptr(), n_rows=int(h.shape[0]),
                experts=E, door_max_rows=self.max_rows, unroll=PUTGRID_UNROLL))
            return
        rc = self.lib.formhp_putdoor_launch_skip(self.xchg_ep, self.door_ep, h.data_ptr(), ids32.data_ptr(), w32.data_ptr(), int(h.shape[0]),
                                                 layer, self._tier_of.data_ptr() + layer * E, E, self.seat_ctl.data_ptr(),
                                                 cpu_slots.data_ptr(), cpu_w.data_ptr(), self.door_ctl.data_ptr(), self.stream_fn())
        self._rc(rc, "formhp_putdoor_launch_skip", layer, _xchg_launch_args(
            h_ptr=h.data_ptr(), ids_ptr=ids32.data_ptr(), w_ptr=w32.data_ptr(), slots_ptr=cpu_slots.data_ptr(), n_rows=int(h.shape[0]),
            experts=E, door_max_rows=self.max_rows))

    def door_submit(self, layer, h, cpu_slots, cpu_w):
        self._check(cpu_slots, torch.int32, "cpu slots")
        self._check(cpu_w, torch.float32, "cpu weights")
        if self.tier_skip:
            rc = self.lib.formhp_door_launch_store_credit(self.door_ep, h.data_ptr(), cpu_slots.data_ptr(), cpu_w.data_ptr(), int(h.shape[0]),
                                                          layer, self.door_ctl.data_ptr(), self.stream_fn())
            self._rc(rc, "formhp_door_launch_store_credit", layer, _xchg_launch_args(
                h_ptr=h.data_ptr(), slots_ptr=cpu_slots.data_ptr(), w_ptr=cpu_w.data_ptr(), n_rows=int(h.shape[0]), door_max_rows=self.max_rows))
            return
        rc = self.lib.formhp_door_launch_store(self.door_ep, h.data_ptr(), cpu_slots.data_ptr(), cpu_w.data_ptr(), int(h.shape[0]), layer,
                                               self.stream_fn())
        self._rc(rc, "formhp_door_launch_store", layer, _xchg_launch_args(
            h_ptr=h.data_ptr(), slots_ptr=cpu_slots.data_ptr(), w_ptr=cpu_w.data_ptr(), n_rows=int(h.shape[0]), door_max_rows=self.max_rows))

    def collect_peers(self, layer, total):
        self._check(total, torch.float32, "total")
        if self.tier_skip:
            rc = self.lib.formhp_xchg_launch_wait_add_skip(self.xchg_ep, total.data_ptr(), int(total.shape[0]), layer, self.xchg_unroll,
                                                           self.seat_ctl.data_ptr(), self.stream_fn())
            self._rc(rc, "formhp_xchg_launch_wait_add_skip", layer, _xchg_launch_args(
                total_ptr=total.data_ptr(), n_rows=int(total.shape[0]), unroll=self.xchg_unroll))
            return
        rc = self.lib.formhp_xchg_launch_wait_add(self.xchg_ep, total.data_ptr(), int(total.shape[0]), layer, self.xchg_unroll, self.stream_fn())
        self._rc(rc, "formhp_xchg_launch_wait_add", layer, _xchg_launch_args(
            total_ptr=total.data_ptr(), n_rows=int(total.shape[0]), unroll=self.xchg_unroll))

    def door_collect(self, layer, total):
        T = int(total.shape[0])
        resp = torch.empty((T, self.hidden), dtype=torch.float32, device=total.device)  # a graph-pool tensor
        if self.tier_skip:
            rc = self.lib.formhp_door_launch_wait_copy_skip(self.door_ep, layer, T, resp.data_ptr(), T, self.copy_threads, self.copy_unroll,
                                                            self._cold.data_ptr() + layer * 8, self.door_ctl.data_ptr(), self.stream_fn())
            self._rc(rc, "formhp_door_launch_wait_copy_skip", layer, _xchg_launch_args(
                dst_ptr=resp.data_ptr(), n_rows=T, copy_threads=self.copy_threads, copy_unroll=self.copy_unroll))
            total.add_(resp)  # the eager order: peers, then the CPU tier (a deferred layer adds exact zeros)
            return
        rc = self.lib.formhp_door_launch_wait_copy(self.door_ep, layer, T, resp.data_ptr(), T, self.copy_threads, self.copy_unroll, self.stream_fn())
        self._rc(rc, "formhp_door_launch_wait_copy", layer, _xchg_launch_args(
            dst_ptr=resp.data_ptr(), n_rows=T, copy_threads=self.copy_threads, copy_unroll=self.copy_unroll))
        total.add_(resp)  # the eager order: peers, then the CPU tier

    def door_collect_rows(self, layer, total, cpu_slots, out) -> bool:
        """formhp-fenster-1027 (DOOR-ROWS): the door's tail in one kernel -- wait (empty layer deferred), the rows with a CPU-tier lookup
        added into ``total`` in place, ``out`` (bf16 [T, H]) = ``total.to(bfloat16)``. False = not armed (the caller runs door_collect and
        the cast)."""
        if not self.door_rows:
            return False
        T = int(total.shape[0])
        self._check(total, torch.float32, "total")
        self._check(cpu_slots, torch.int32, "cpu_slots")
        self._check(out, torch.bfloat16, "out")
        rc = self.lib.formhp_door_launch_wait_add_rows(self.door_ep, layer, T, total.data_ptr(), out.data_ptr(), cpu_slots.data_ptr(),
                                                       int(cpu_slots.shape[1]), T, self.copy_threads, self.copy_unroll,
                                                       self._cold.data_ptr() + layer * 8, self.door_ctl.data_ptr(), self.stream_fn())
        self._rc(rc, "formhp_door_launch_wait_add_rows", layer, _xchg_launch_args(
            total_ptr=total.data_ptr(), out_ptr=out.data_ptr(), n_rows=T, copy_threads=self.copy_threads, copy_unroll=self.copy_unroll))
        return True

    def window_tail(self, layer, total, cpu_slots, out, more=None) -> bool:
        """formhp-barput-1029 (FORMHP-TAIL): collect_peers + door_collect_rows as ONE grid launch -- the peers' partials (seat order) and the
        CPU rows added into ``total`` in place, ``out`` (bf16 [T, H]) = ``total.to(bfloat16)``. False = not armed (the caller runs the pair).
        ``more`` (v100-1224, FORMHP-TAIL-SHARED; bf16 [T, H], ready on the current stream): the shared expert's update, added first."""
        if not self.tail:
            return False
        T = int(total.shape[0])
        self._check(total, torch.float32, "total")
        self._check(cpu_slots, torch.int32, "cpu_slots")
        self._check(out, torch.bfloat16, "out")
        rest = (cpu_slots.data_ptr(), int(cpu_slots.shape[1]), T, layer, TAIL_UNROLL, self.seat_ctl.data_ptr(), self._cold.data_ptr() + layer * 8,
                self.door_ctl.data_ptr(), self.grid_ctl.data_ptr(), 0, self.stream_fn())
        if more is not None:
            self._check(more, torch.bfloat16, "more")
            if not self.tail_shared or tuple(more.shape) != tuple(total.shape):
                raise ValueError(f"window_tail: no tail for a shared expert's update of {tuple(more.shape)} on {tuple(total.shape)} ({self.tail_shared_why})")
        if more is None and not self.tail_quick:
            rc = self.lib.formhp_tail_launch(self.xchg_ep, self.door_ep, total.data_ptr(), out.data_ptr(), *rest)
        else:
            rc = self.lib.formhp_tailx_launch(self.xchg_ep, self.door_ep, total.data_ptr(), out.data_ptr(), None if more is None else more.data_ptr(),
                                              self._tail_how() if self.tail_quick else 0, *rest)
        self._rc(rc, "formhp_tail_launch", layer, _xchg_launch_args(
            total_ptr=total.data_ptr(), out_ptr=out.data_ptr(), n_rows=T, unroll=TAIL_UNROLL))
        return True

    def round_advance(self):
        rc = self.lib.formhp_door_launch_round_advance(self.state_ptr, self.stream_fn())
        self._rc(rc, "formhp_door_launch_round_advance", -1)
