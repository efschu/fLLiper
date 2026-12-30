# SPDX-License-Identifier: Apache-2.0
"""formhp-pkgc-1027: the Form B verify replay's per-round stream work through one native call each (formhp_csrc/formhp_window_launch.cpp).

Why. FORMHP-DSTEP (formb124 7f9d5b71b, bs6 rows=48) prices the verify launch path at v_load 0.2 + v_drain 1.0 + v_replay 0.3 +
v_post 0.3-1.0 ms (wall far above cpu in v_post: the scheduler thread waits for the GIL behind the swap cascade's staging
thread). Around the replay, ~10 torch dispatches per round (two input copies, the device round word, the replay-done event,
four D2H stats copies, the heat ``zero_``, the stats event) each drop and re-take the GIL. :class:`WindowLauncher` resolves the
pointers / buffers / events ONCE and issues the same stream ops in the same order in three native calls per round
(``copies`` in load_batch, ``pre`` in before_replay, ``post`` in after_replay), loaded with ``ctypes.PyDLL`` -- the GIL stays held
(microseconds of driver calls, no hand-over point). The graph launch stays torch's ``CUDAGraph.replay`` (its generator prologue
and the backend's gates are not skipped), so the graph's inputs and the round's results are bit-identical.

Switch ``FLLIPER_FORMHP_WINDOW_CPP`` (default on; ``0`` = the torch path). A build / load / setup failure is
named once (``FORMHP-WINDOW-CPP OFF: ...``) and the torch path runs; a call refused before it issued anything (another CUDA context
current) also falls back for that call; a driver error after the first op raises (CUDA errors are sticky).

Build like formhp_plan_cpp / formhp_cpu_nvfp4_avx2: g++ once per source hash into the CPU-lib cache dir, ctypes, no CUDA headers
(the driver is dlopen'ed). ``sim=True`` runs the same C++ sequence over host memory (CPU tests).

Fremdprojekte: Basalt (MIT, Basalt) src/core/verify.cpp:4618 stage_batch, :4743 run_slot_segs, :4891 batch_launch --
the staging-ring + one-native-call-per-round pattern; no code copied (the source says what was adapted).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
from typing import Any, List, Optional, Sequence, Tuple

from flliper.srt import formhp_cpu_lib_cache as _libs

import torch

logger = logging.getLogger(__name__)

__all__ = ["ENV", "RING_SLOTS", "FormhpWindowCppError", "WindowLauncher", "switch_on", "for_runtime", "build_library"]

ENV = "FLLIPER_FORMHP_WINDOW_CPP"
_MOE_DIR = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(_MOE_DIR, "formhp_csrc", "formhp_window_launch.cpp")
CXXFLAGS = ["-O2", "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra"]
LDFLAGS = ["-ldl"]
#: staging slots of the round word (16 B each); slot i is rewritten RING_SLOTS rounds later -- far beyond any round in flight
RING_SLOTS = 256

_LIB: Optional[ctypes.PyDLL] = None
_BROKEN: Optional[str] = None


class FormhpWindowCppError(RuntimeError):
    """A driver call of the native window launch failed after the round's stream sequence began (named, never swallowed)."""


def switch_on() -> bool:
    """``FLLIPER_FORMHP_WINDOW_CPP`` -- default ON; ``0`` / ``false`` / ``off`` / ``no`` = the torch path."""
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def build_library(force: bool = False) -> str:
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("g++ not found")
    with open(CSRC, "rb") as f:
        src = f.read()
    tag = hashlib.sha256(src + " ".join(CXXFLAGS + LDFLAGS).encode()).hexdigest()[:16]
    so = os.path.join(_libs.lib_dir(cxx), f"libformhp_window_launch_{tag}.so")
    if not _libs.ready(so, force):
        tmp = so + f".{os.getpid()}.tmp"
        subprocess.run([cxx, *CXXFLAGS, CSRC, "-o", tmp, *LDFLAGS], check=True, capture_output=True, text=True)
        _libs.publish(tmp, so)
    return so


def lib() -> ctypes.PyDLL:
    """``PyDLL``: the calls keep the GIL (each is a few driver calls; releasing it would re-open the hand-over the module removes)."""
    global _LIB
    if _LIB is not None:
        return _LIB
    L = _libs.load(build_library, ctypes.PyDLL)
    vp, u64, i64, ci, cp = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64, ctypes.c_int, ctypes.c_char_p
    L.fwl_driver_error.restype = cp
    L.fwl_driver_error.argtypes = []
    L.fwl_last_error.restype = cp
    L.fwl_last_error.argtypes = [vp]
    L.fwl_create.restype = vp
    L.fwl_create.argtypes = [ci, u64, vp, ci, u64, u64]
    L.fwl_destroy.restype = None
    L.fwl_destroy.argtypes = [vp]
    L.fwl_add_snapshot.restype = ci
    L.fwl_add_snapshot.argtypes = [vp, vp, u64, u64]
    L.fwl_set_zero.restype = ci
    L.fwl_set_zero.argtypes = [vp, u64, u64]
    L.fwl_pre.restype = ci
    L.fwl_pre.argtypes = [vp, u64, i64, ci]
    L.fwl_post.restype = ci
    L.fwl_post.argtypes = [vp, u64, ci]
    L.fwl_copies.restype = ci
    L.fwl_copies.argtypes = [vp, u64, ci, vp, vp, vp]
    L.fwl_trace.restype = ci
    L.fwl_trace.argtypes = [vp, vp, vp, ci]
    L.fwl_counts.restype = None
    L.fwl_counts.argtypes = [vp, vp]
    _LIB = L
    return L


def _off(reason: str) -> None:
    global _BROKEN
    if _BROKEN is None:
        _BROKEN = reason
        logger.warning("FORMHP-WINDOW-CPP OFF: %s -- the torch path issues the verify round's stream work (named once)", reason)


_MAX_COPIES = 8


class WindowLauncher:
    """The per-round stream work of one :class:`~flliper.srt.formhp_graph_window.FormhpGraphRuntime`, resolved once.

    ``d_state`` (int64, >= 2 words: ROUND, ABORT); ``snaps`` = ``(host, device)`` pairs in snapshot order; ``zero`` = the buffer
    zeroed behind them (int32 heat) or ``None``. ``replay_event`` / ``stats_event`` = torch CUDA events (materialised here by one
    record) -- on ``sim`` they are ignored and two host counters stand in."""

    def __init__(self, d_state: torch.Tensor, snaps: Sequence[Tuple[torch.Tensor, torch.Tensor]], zero: Optional[torch.Tensor],
                 *, replay_event: Any = None, stats_event: Any = None, sim: bool = False):
        L = lib()
        self.sim = bool(sim)
        self._lib = L
        if d_state.dtype != torch.int64 or not d_state.is_contiguous() or d_state.numel() < 2:
            raise ValueError("d_state must be a contiguous int64 tensor of >= 2 words (ROUND, ABORT)")
        if not self.sim and not d_state.is_cuda:
            raise ValueError("d_state is not on a CUDA device")
        self._keep: List[Any] = [d_state]
        self._d_state = d_state
        self._snaps: List[Tuple[int, int, int]] = []  # (host, dev, bytes) -- formhp-cxxloop-1029: the engine ops of post
        self._zero: Optional[Tuple[int, int]] = None
        self.ring = torch.zeros(RING_SLOTS * 2, dtype=torch.int64, pin_memory=not self.sim)
        if not self.sim and not self.ring.is_pinned():
            raise ValueError("the staging ring did not get pinned memory (an unpinned H2D would block with the GIL held)")
        if self.sim:
            self.sim_events = (ctypes.c_uint64 * 2)()
            ev_replay = ctypes.addressof(self.sim_events)
            ev_stats = ev_replay + 8
            self.replay_event = None
            self.stats_event = None
        else:
            self.replay_event = replay_event if replay_event is not None else torch.cuda.Event()
            self.stats_event = stats_event
            self.replay_event.record()  # materialise the cudaEvent_t (torch creates it lazily)
            ev_replay = int(self.replay_event.cuda_event or 0)
            ev_stats = 0
            if stats_event is not None:
                stats_event.record()
                ev_stats = int(stats_event.cuda_event or 0)
            if ev_replay == 0 or (stats_event is not None and ev_stats == 0):
                raise ValueError("a torch CUDA event has no cudaEvent_t after a record")
        h = L.fwl_create(int(self.sim), int(d_state.data_ptr()), int(self.ring.data_ptr()), RING_SLOTS, ev_replay, ev_stats)
        if not h:
            raise RuntimeError(f"fwl_create: {(L.fwl_driver_error() or b'?').decode()}")
        self._h = ctypes.c_void_p(h)
        self.snap_bytes = 0
        for host, dev in snaps:
            if host.dtype != dev.dtype or host.numel() != dev.numel() or not host.is_contiguous() or not dev.is_contiguous():
                raise ValueError(f"snapshot pair mismatch: host {tuple(host.shape)} {host.dtype} vs device {tuple(dev.shape)} {dev.dtype}")
            if not self.sim and (not host.is_pinned() or not dev.is_cuda):
                raise ValueError("a snapshot host mirror is not pinned (or its source is not on the device)")
            nb = host.numel() * host.element_size()
            if L.fwl_add_snapshot(self._h, int(host.data_ptr()), int(dev.data_ptr()), nb) != 0:
                raise ValueError("fwl_add_snapshot refused a pair")
            self._keep += [host, dev]
            self._snaps.append((int(host.data_ptr()), int(dev.data_ptr()), int(nb)))
            self.snap_bytes += nb
        if zero is not None:
            if zero.element_size() * zero.numel() % 4 or not zero.is_contiguous():
                raise ValueError("the zeroed buffer is not a contiguous whole of 32-bit words")
            L.fwl_set_zero(self._h, int(zero.data_ptr()), zero.numel() * zero.element_size() // 4)
            self._zero = (int(zero.data_ptr()), zero.numel() * zero.element_size() // 4)
            self._keep.append(zero)
        self._dst = (ctypes.c_uint64 * _MAX_COPIES)()
        self._src = (ctypes.c_uint64 * _MAX_COPIES)()
        self._nb = (ctypes.c_uint64 * _MAX_COPIES)()
        self.fallbacks = 0
        self._dev = -1 if self.sim else int(d_state.get_device())
        raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
        self._raw_stream = raw if callable(raw) else None

    # -- per round ------------------------------------------------------------------------------------------------
    def _stream(self) -> int:
        """The current stream's raw handle -- the stream torch's own copy / fill / record would use."""
        if self.sim:
            return 0
        if self._raw_stream is not None:
            return int(self._raw_stream(self._dev))
        return int(torch.cuda.current_stream().cuda_stream)

    def _check(self, rc: int, what: str) -> bool:
        if rc == 0:
            return True
        msg = (self._lib.fwl_last_error(self._h) or b"?").decode()
        if rc == -2:
            self.fallbacks += 1
            logger.warning("FORMHP-WINDOW-CPP %s refused before issuing (torch path for this call): %s", what, msg)
            return False
        raise FormhpWindowCppError(f"FORMHP-WINDOW-CPP {what}: {msg}")

    def pre(self, round_no: int, clear_abort: bool) -> bool:
        """``d_state[ABORT] = 0`` (only when ``clear_abort``) and ``d_state[ROUND] = round_no`` on the current stream."""
        return self._check(self._lib.fwl_pre(self._h, self._stream(), int(round_no), 1 if clear_abort else 0), "pre")

    def post(self, record_replay: bool = True) -> bool:
        """The replay-done event, the stats snapshot (D2H), the heat zero, the stats event -- in that order."""
        return self._check(self._lib.fwl_post(self._h, self._stream(), 1 if record_replay else 0), "post")

    # -- formhp-cxxloop-1029 (U4b, stage VERIFY of the C++ round engine): the same stream work as engine ops ---------------------
    def engine_ops_pre(self, word_host: int, round_base: int, ring: int) -> List[Any]:
        """``pre(round, clear_abort=False)`` as round-engine ops: the ROUND word ``engine round + round_base`` staged into the
        engine's pinned word ring (``word_host``: ``ring`` u64 slots) and one 8-byte H2D into ``d_state[ROUND]`` -- the bytes
        ``fwl_pre`` copies from its own staging ring. ABORT is never cleared by an engine round (only a dry warm-up sets it; an
        engine round requires ``state.dry`` False)."""
        from flliper.srt.speculative import formhp_round_loop as rl

        return [
            rl.Op(rl.OP_STAGE64, a=int(word_host), b=int(round_base) & 0xFFFFFFFFFFFFFFFF, flags=rl.F_RING_A | rl.F_ROUND_VALUE,
                  ring_stride=8, user=int(ring), name="fwl.pre.stage"),
            rl.Op(rl.OP_H2D, a=int(self._d_state.data_ptr()), b=int(word_host), n=8, flags=rl.F_RING_B, ring_stride=8,
                  user=int(ring), name="fwl.pre.round"),
        ]

    def engine_ops_post(self) -> List[Any]:
        """``post(record_replay=True)`` as round-engine ops, in ``fwl_post``'s order: replay-done event, the stats snapshot D2H
        copies, the heat zero (u32 words), the stats event."""
        from flliper.srt.speculative import formhp_round_loop as rl

        if self.sim:
            raise ValueError("engine ops of a simulated launcher")
        ops = [rl.Op(rl.OP_RECORD, a=int(self.replay_event.cuda_event), name="fwl.post.replay_done")]
        for host, dev, nb in self._snaps:
            ops.append(rl.Op(rl.OP_D2H, a=host, b=dev, n=nb, name="fwl.post.stats"))
        if self._zero is not None and self._zero[1] > 0:
            ops.append(rl.Op(rl.OP_MEMSET32, a=self._zero[0], b=0, n=self._zero[1], name="fwl.post.heat_zero"))
        if self.stats_event is not None:
            ops.append(rl.Op(rl.OP_RECORD, a=int(self.stats_event.cuda_event), name="fwl.post.stats_event"))
        return ops

    def copy_inputs(self, pairs: Sequence[Tuple[torch.Tensor, Any]], n: int) -> bool:
        """``buf[:n].copy_(src)`` for every ``(buf, src)`` in one call -- only when every pair is a plain same-dtype 1-D D2D copy of
        exactly ``n`` elements (torch's own same-data early exit kept: ``src`` that IS ``buf[:n]`` is skipped). ``False`` = not
        eligible, NOTHING issued: the caller runs the torch copies."""
        k = len(pairs)
        if k > _MAX_COPIES or n <= 0:
            return False
        dst, src_a, nb = self._dst, self._src, self._nb
        for i, (buf, src) in enumerate(pairs):
            if (not isinstance(src, torch.Tensor) or src.dtype is not buf.dtype or src.dim() != 1 or buf.dim() != 1
                    or src.numel() != n or buf.numel() < n or src.stride(0) != 1 or buf.stride(0) != 1):
                return False
            if not self.sim and (not src.is_cuda or not buf.is_cuda or src.get_device() != buf.get_device()):
                return False
            d, s, b = int(buf.data_ptr()), int(src.data_ptr()), n * src.element_size()
            if d == s:
                b = 0  # torch: copy_ onto the same data returns early
            elif d < s + b and s < d + b:
                return False  # a partial overlap: leave it to torch
            dst[i], src_a[i], nb[i] = d, s, b
        return self._check(self._lib.fwl_copies(self._h, self._stream(), k, dst, src_a, nb), "copies")

    # -- tests / reports ------------------------------------------------------------------------------------------
    def trace(self) -> List[Tuple[str, int]]:
        ops = (ctypes.c_char * 64)()
        nb = (ctypes.c_uint64 * 64)()
        n = self._lib.fwl_trace(self._h, ops, nb, 64)
        return [(ops[i].decode(), int(nb[i])) for i in range(n)]

    def counts(self) -> Tuple[int, int, int]:
        out = (ctypes.c_uint64 * 3)()
        self._lib.fwl_counts(self._h, out)
        return int(out[0]), int(out[1]), int(out[2])

    def sim_event_counts(self) -> Tuple[int, int]:
        return int(self.sim_events[0]), int(self.sim_events[1])

    def close(self) -> None:
        h, self._h = getattr(self, "_h", None), None
        if h:
            self._lib.fwl_destroy(h)

    def __del__(self):  # noqa: D401 -- best effort
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def for_runtime(graph_rt: Any, *, sim: bool = False, stats_event: Any = None) -> Optional[WindowLauncher]:
    """The launcher of a :class:`FormhpGraphRuntime` (its d_state, its stats snapshot, its replay-done event), or ``None`` (switch
    off, or a named build / setup failure -- the torch path runs)."""
    if not switch_on():
        return None
    if _BROKEN is not None:
        return None
    try:
        st = graph_rt.stats
        snaps = [(st._h_err, st.err), (st._h_cold, st.cold), (st._h_state, graph_rt.state.d_state)]
        if st.heat is not None:
            snaps.append((st._h_heat, st.heat))
        snaps += list(getattr(st, "more", ()))     # v100-1225: what else goes with a round's copies (GraphStats.watch: the read guard's count)
        ev = None
        if not sim:
            ev = getattr(graph_rt, "_replay_done_ev", None)
            if ev is None:
                ev = graph_rt._replay_done_ev = torch.cuda.Event()
        # formhp-heatcum-1120: a cumulative heat counter is never zeroed -- no ``fwl_set_zero``, so neither ``fwl_post`` nor the engine's post ops
        # (``engine_ops_post``) carry the heat zero
        zero = None if getattr(st, "heat_cum", False) else st.heat
        # nemochonk-1222: ``stats_event`` = the event behind the copies of every second round (formhp_graph_window.GraphStats.next_event)
        return WindowLauncher(graph_rt.state.d_state, snaps, zero, replay_event=ev,
                              stats_event=None if sim else (stats_event if stats_event is not None else st._event), sim=sim)
    except Exception as exc:  # noqa: BLE001 -- the torch path is exact; C++ is the fast path
        from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

        note_poison("formhp_window_launch.for_runtime", exc)
        _off(f"{type(exc).__name__}: {exc}")
        return None
