# SPDX-License-Identifier: Apache-2.0
"""The device window of a Form B expert PEER (formhp-peerdev-1026): one captured graph per round, the WP15 counterpart of the host's window.

Why. In a Form B decode window (formb15, formhp-window-1026.md) ~150 of ~178 ms are the PEER ROUND TRIP x 48 layers (~3.2 ms per layer):
the host's captured window puts the request into the 3080's BAR1 landing zone in ~3 us and then spins in ``formhp_xchg_wait_add_kernel``,
while the peer serves each layer from a Python flag loop (``FormhpPeerRuntime._serve``: a ``.item()`` spin on the request flag, header
read, clones, classify + tier_inputs, a Marlin launch, header + payload put, flag; 3080 SM 2-8 %). Basalt does the same hand-off in
~14 us. This module removes the Python loop from the round entirely:

    per round (Python)                              per layer (device, captured once per row count)
    ----------------------------------------------  ------------------------------------------------------------------------------
    idle poll until layer 0's request flag is up    formhp_xchg_peer_wait_kernel: spin on the request flag in VRAM (deadline + abort
      (unchanged: FormhpPeerRuntime.serve_round)      mirror), header check (seq, chunk 0, n_chunks 1, rows), copy h / ids / w into
    apply pending tier-table records (unchanged)      static buffers, raise the request-consumed flag
    ONE header read -> rows (picks the graph)       classify_lookups: the WP15 Triton classify kernel (ids_by_tier, one launch)
    d_state[ROUND] = round, abort mirror = 0        masked weights (one where) + the tier's Marlin call (the SAME TierExpertsFn as eager)
    replay; wait for the round's event (liveness    formhp_xchg_peer_put_kernel: header + fp32 partial rows straight into the host's
      every 2 ms -> abort mirror on host death)       pinned partial slot (zero-copy), fence, read-back, flag = use
    read the pinned snapshot (abort word, err)      (+ once per round: reset of the classify accumulators, the snapshot copy)
      -> verdict by name, cursor += 1 round

Wire protocol, sum order, numbers: unchanged. The host (captured or eager) sees the same slots, headers and flags as from the eager peer;
the partial is the same tier function on the same inputs (``by_tier[my_tier]`` == ``tier_inputs(...)[0]`` lane for lane, weights masked
the same way), so the host's seat-order sum is bit-identical. Prefill rounds (several chunks) and rows no graph covers decline the graph
and run the unchanged eager loop of that round.

Abort / deadline semantics (kept): a request that does not arrive within the peer's ``deadline_s`` -> ``FormhpPeerDeadline`` naming the
host; the detach board's liveness says the host is gone -> the driver writes the abort mirror, the device spin leaves within ~0.1 ms, the
round raises ``FormhpPeerGone`` naming the host and the board's reason; a contradicting header -> ``FormhpHeaderMismatch`` (rows-only
mismatch: ``FormhpSequenceDisagreement``, as the eager loop); an out-of-range router id -> ``TierMapError`` after the round (counted on
the device, clamped out of every tier -- the host graph's rule). Any of these poisons the cursor (``FormhpEpochBroken`` afterwards).

Construction (``attach_peer_graph``, called by ``formhp_construct.construct_rank`` on a peer BEFORE the boot agreement, so the host can
never put a request while a peer is still capturing): build/load the kernel library, endpoint, buffers, one DRY warm-up + capture per
row count. Any failure is a NAMED fall-back to the eager loop (``FORMHP-PEERGRAPH FALLBACK eager (<stage>)``), never a dead boot.
Default ON (``FLLIPER_FORMHP_PEER_GRAPH``).

Instrument: ``FORMHP-PEERGRAPH`` (every ``FLLIPER_FORMHP_PEERGRAPH_EVERY`` rounds a sample of the kernels' %globaltimer stamps, one line
per ``FLLIPER_FORMHP_PEERGRAPH_LINE`` samples): ``turn_layer_us`` = the peer's own per-layer cost (wait-OK -> partial flag: copy +
classify + Marlin + put), ``host_turn_us`` = partial flag -> next request seen (the host's side of the layer), ``span_ms`` = layer 0
wait-OK -> layer 47 flag on the device, ``wall_ms`` / ``arm_us`` on the host.

Fremdprojekte: Basalt (jesdga95/basalt, MIT) ``PeerExperts::launch`` "direct" path -- the peer writes its rows straight into the
verifier's pinned host rows with a kernel (no D2H + host memcpy + CPU flag) -- adopted as the put kernel's design; Basalt orchestrates
its peer from a C++ pool thread of ONE process, our peers are separate processes, so the CPU leaves the loop entirely here (device
spin on the request flag, the door's ``formhp_wait_ge`` shape). The kernels reuse this repo's exchange / door primitives
(formhp_xchg_kernels.cu, formhp_door_device.cuh), the classify is the WP15 Triton kernel, the expert pass the existing Marlin call;
torch.cuda.CUDAGraph does the capture. No code copied from outside.

formhp-pkge-1027 (package E, Python out of every path where it brakes): the ROUND DRIVER above runs in C++
(``layers/moe/formhp_csrc/formhp_peer_loop.{h,cpp}``, ``FLLIPER_FORMHP_PEER_LOOP_CPP``, default on; 0 or a load failure = the Python
driver, one named ``FORMHP-PEERLOOP FALLBACK python (<stage>)`` line). Measured before (boot 7f9d5b71b7 1027_224750): arm_us 239-367 us
median / 1.4 ms max per classic round, the pre-arm skipped in 1579 of 1680 rounds (a declined armed graph drained 47 layers). Now every round
is ARMED: a one-kernel arm graph (``PeerArmProgram``: the pre-armable wait + snapshot) and the unchanged round graph with the plain wait at
layer 0 (it re-reads the same unconsumed request -- same buffers, same partials, bit-identical). One engine thread per peer copies the round
words (pinned -> d_state / arm words), launches the arm graph, spins / naps on the mapped started word and launches the round graph the
moment it reads round + 1 (cuGraphLaunch, no Python); a soft ROWS decline is re-armed in C++ with the header's rows; any other decline
ends in the arm graph (nothing drains), Python names it from the snapshot. Python sets up, writes the mirror / started words and watches
liveness while it sleeps in the engine's wait. Fremdprojekte: Basalt PeerExperts::launch (src/core/peer_experts.cpp:219, the pinned plan
copied ahead of the kernel) and ::finish (:289, the spin instead of a late-waking blocking sync) -- adopted, not copied; thread setup from
formhp_door_poller.cpp.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import queue
import sys
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_boot_window as _boot_window   # formhp-bootwindow-1125 (191b)
from flliper.srt import formhp_peer_turn as _peer_turn
from flliper.srt import formhp_peersplit as _ps
from flliper.srt import formhp_peerwake as _peerwake   # formhp-idleloop-1112: the host's BUSY / IDLE / CTRL events
from flliper.srt.formhp_graph_window import DRY_WORD, ST_ABORT, ST_ROUND, GraphState, describe_abort
from flliper.srt.formhp_placement import TIER_CPU, TIER_NAME
from flliper.srt.formhp_worker_forward import (
    FormhpForwardError,
    FormhpPeerRuntime,
    FormhpSequenceDisagreement,
    _check_partial,
)
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe.formhp_moe_lean import stamp_scope as _lean_stamps
from flliper.srt.layers.moe.formhp_exchange import (
    HEADER_BYTES,
    FormhpHeaderMismatch,
    FormhpPeerDeadline,
    FormhpPeerGone,
    seq_not_older,
    seq_of,
)
from flliper.srt.layers.moe.formhp_tier_map import TierMapError
from flliper.srt.layers.moe.formhp_transport import FormhpTransportUnavailable

logger = logging.getLogger("flliper.formhp.peergraph")

__all__ = [
    "PEER_CONTRACT_NAMES",
    "PeerEndpointC",
    "peer_endpoint",
    "peer_endpoint_violation",
    "peer_lib",
    "CudaPeerKernels",
    "PeerRoundProgram",
    "PeerGraphClock",
    "FormhpPeerGraphRuntime",
    "FormhpPeerGraphRefused",
    "attach_peer_graph",
    "peer_graph_enabled",
    "peer_graph_rows",
    "FALLBACK_TAG",
    "ST_HDR",
    "LOOP_FALLBACK_TAG",
    "PeerArmProgram",
    "PeerLoopCpp",
    "CudaLoopDriver",
    "HostSimDriver",
    "peer_loop_enabled",
    "peer_loop_lib",
]

FALLBACK_TAG = "FORMHP-PEERGRAPH FALLBACK eager"
CLS_TAG = "FORMHP-PEERCLS"  # formhp-peerchain-1029: classify + weight mask folded into the peer's wait kernel
PREARM_TAG = "FORMHP-PEERPREARM"
#: formhp-peerpipe-1026 (D2b): the soft-decline word of the pre-armed layer-0 wait (formhp_xchg_kernels.cu FORMHP_PEER_SOFT_*, compared
#: with the library's formhp_peer_soft_codes at load): reason byte, then the code in the `who` byte, the seq in the low 48 bits
SOFT_REASON, SOFT_ROWS, SOFT_CHUNKS, SOFT_CTRL, SOFT_STOP = 0x7D, 1, 2, 3, 4

def ack_release_on() -> bool:
    """formhp-ackrel-1028: FLLIPER_FORMHP_PEER_ACK_RELEASE (default on) -- an idle armed spin is released when a record waits for its ack."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_ACK_RELEASE.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the default
        return os.environ.get("FLLIPER_FORMHP_PEER_ACK_RELEASE", "1") not in ("0", "false", "False")

#: written by Python only (into the mirror): an armed spin left idle for ``idle_release_s`` is released, so an idle server does not keep a
#: resident kernel (and the 3080's clocks) busy; the next round arms classically once, the one after is pre-armed again
SOFT_IDLE = 5
SOFT_NAMES = {SOFT_ROWS: "rows", SOFT_CHUNKS: "chunks", SOFT_CTRL: "ctrl", SOFT_STOP: "stop", SOFT_IDLE: "idle"}
ARM_WORDS = 3  # formhp-bs6r3-1027: ctrl flag offset, wanted record, ctrl header offset (the kernel lets a PREPARE pass)
#: formhp-ackevent-1107: bit of arm[1] that arms the kernel's idle control event (the spin watches the control inbox itself and leaves softly
#: with SOFT CTRL when a COMMIT / LAND is pending), and the HDR-slot value of that exit (formhp_xchg_kernels.cu FORMHP_PEER_ARM_EVENT_SHIFT /
#: FORMHP_PEER_IDLE_CTRL_MAGIC; ``formhp_peer_idle_ctrl_event`` is the capability + drift check)
ARM_EVENT_SHIFT = 32
IDLE_CTRL_MAGIC = 0xC7A1E7E7C7A1E7E7
ACKEVENT_TAG = "FORMHP-ACKEVENT"
STARTED_OFF = 64  # the started word: one line behind the abort mirror word in the same mapped host buffer


def zc_fold_line(ok: bool, why: str, rank: int, seat: int, *, enabled: bool) -> Tuple[str, str]:
    """formhp-d2dnotaus-1029: the FORMHP-ZC-FOLD line of a peer -> (level, text). ``enabled`` = FLLIPER_FORMHP_ZC_FOLD: with the switch off
    ``fold_selftest`` runs nothing (no GPU work) and returns ok=False, which this line printed as "self-test FAILED" (formb198 TP1/TP2
    "FORMHP-ZC-FOLD self-test FAILED -> zero_ + combine + add_ ... off (FLLIPER_FORMHP_ZC_FOLD=0)") -- the switch's own OFF."""
    if not enabled:
        return "info", f"FORMHP-ZC-FOLD OFF rank {rank} seat {seat}: {why} (zero_ + combine + add_)"
    if ok:
        return "info", (f"FORMHP-ZC-FOLD self-test PASSED rank {rank} seat {seat}: {why} -- the peer's ZC share goes into the bf16 partial "
                        "in one launch (2 graph nodes fewer per layer); FLLIPER_FORMHP_ZC_FOLD=0 = the three steps")
    return "warning", f"FORMHP-ZC-FOLD self-test FAILED -> zero_ + combine + add_ rank {rank} seat {seat}: {why}"


def soft_word(code: int, seq: int) -> int:
    return (SOFT_REASON << 56) | ((int(code) & 0xFF) << 48) | (int(seq) & ((1 << 48) - 1))


def soft_code(word: int) -> Optional[int]:
    """The soft-decline code of an abort word, or None when it is not a soft decline."""
    word = int(word) & ((1 << 64) - 1)
    return (word >> 48) & 0xFF if (word >> 56) & 0xFF == SOFT_REASON else None


def prearm_idle_s() -> float:
    """``FLLIPER_FORMHP_PEER_PREARM_IDLE_S`` (environ.py, default 0.5 s; 0 = never release an idle armed spin)."""
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_PEER_PREARM_IDLE_S.get()))
    except Exception:  # noqa: BLE001
        return 0.5


def prearm_enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_PREARM`` (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_PREARM.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True
def prearm_ctrl_max() -> float:
    """``FLLIPER_FORMHP_PEER_PREARM_CTRL_MAX`` (environ.py, default 0.10): the share of rounds with a pending control record above which the
    peer stops arming (formhp-peerrtt-1027; a declined armed round drains the whole graph, see ``FormhpPeerGraphRuntime.note_ctrl``)."""
    try:
        from flliper.srt.environ import envs

        return float(envs.FLLIPER_FORMHP_PEER_PREARM_CTRL_MAX.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return 0.10


#: EWMA weight of one round in the pending-record share (1/8: a record-free stretch of ~20 rounds re-arms after a busy one)
CTRL_ALPHA = 0.125
#: a full pointer check of the captured graphs' tensors (tier map + every arena tensor: ~300 attribute reads, ~100 us of the classic arm) runs
#: every this many rounds and after every record that touched the tables; the three tier-map pointers are checked every round
POINTER_CHECK_EVERY = 64
C = D.C
ST_HDR = 6  # FORMHP_PEER_DSTATE_HDR of formhp_xchg_kernels.cu: chunk << 32 | n_chunks of a refused header
WAIT_THREADS, PUT_THREADS = 256, 512
TRACE_STRIDE = int(C["FORMHP_TRACE_STRIDE"])
T_STORE_ENTER, T_REQ_STORED = int(C["FORMHP_TRACE_STORE_ENTER"]), int(C["FORMHP_TRACE_REQ_STORED"])
T_WAIT_ENTER, T_WAIT_OK, T_COPY_END = int(C["FORMHP_TRACE_WAIT_ENTER"]), int(C["FORMHP_TRACE_WAIT_OK"]), int(C["FORMHP_TRACE_COPY_END"])
#: formhp-peerrtt-1026 (F): the request flag seen / the put kernel's payload + fence done (stamps 5 / 7 of the trace row)
T_FLAG_SEEN, T_FENCED = int(C["FORMHP_TRACE_FLAG_SEEN"]), int(C["FORMHP_TRACE_FENCED"])

u32, u64, i32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32
vp = ctypes.c_void_p

#: ``formhp_xchg_kernels.cu`` peer contract codes (enum FORMHP_PC_*): a test pins this table against the .cu source both ways.
PEER_CONTRACT_NAMES: Dict[int, str] = {
    1021: "NULL_PTR: own_win, host_win or d_state is null",
    1022: "ZERO_COUNTER: layers_per_round or max_uses_per_window is 0",
    1023: "GEOMETRY: hidden % 8 != 0 or topk == 0",
    1024: "SLOT_OFF_ALIGN: req_slot_off or host_part_slot_off is not 16 B aligned",
    1025: "WINDOW_ALIGN: own_win or host_win is not 16 B aligned",
    1026: "FLAG_OFF_ALIGN: a flag offset is not 4 B aligned",
    1027: "MIRROR_ALIGN: abort_mirror is not 8 B aligned",
    1028: "PROBE_MASK: probe_mask + 1 is not a power of two",
    1029: "PART_BYTES: part_bytes is not 2 (bf16) or 4 (fp32), or src_bf16 is not 0 / 1",
    1030: "N_ROWS: n_rows <= 0",
    1031: "ARG_NULL: h_out / ids_out / w_out / partial is null",
    1032: "ARG_ALIGN: h_out or partial is not 16 B aligned",
}


class FormhpPeerGraphRefused(FormhpForwardError):
    """The peer's device window cannot be built or captured -- by name: the stage and the cause."""

    def __init__(self, stage: str, cause: str):
        self.stage, self.cause = stage, cause
        super().__init__(f"Form B peer device window refused in stage {stage!r}: {cause}")


def peer_graph_enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_GRAPH`` (environ.py, default on)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PEER_GRAPH.get())


def _peer_bf16_src_enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_BF16_SRC`` (environ.py, default on)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PEER_BF16_SRC.get())


def _peer_own_precision_enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_OWN_PRECISION`` (environ.py, default on; read when a round is recorded)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PEER_OWN_PRECISION.get())


def peer_graph_rows(max_rows: int, raw: Optional[str] = None) -> Tuple[int, ...]:
    """Row counts to capture: ``FLLIPER_FORMHP_PEER_GRAPH_ROWS`` ("" = every count 1..max_decode_rows, else e.g. "4,8"). Values outside
    1..max_rows are refused by name (a graph for a bucket the slot cannot carry would refuse every launch)."""
    if raw is None:
        from flliper.srt.environ import envs

        raw = str(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS.get() or "")
    raw = raw.strip()
    if not raw:
        return tuple(range(1, int(max_rows) + 1))
    out = sorted({int(x) for x in raw.replace(" ", "").split(",") if x})
    bad = [r for r in out if not 1 <= r <= int(max_rows)]
    if bad or not out:
        raise FormhpPeerGraphRefused("rows", f"FLLIPER_FORMHP_PEER_GRAPH_ROWS={raw!r}: {bad or 'empty'} outside 1..{max_rows}")
    return tuple(out)


#: v100-1224: the live switch (formhp_pf2b_switches.NAMES) between the two recordings of a row count of :func:`peer_both_rows`
ONE_START_ENV = "FLLIPER_FORMHP_PEER_ONE_START"


def peer_both_rows(rows: Sequence[int], raw: Optional[str] = None) -> Tuple[int, ...]:
    """v100-1224: the row counts of ``rows`` a partner card records TWICE, with its experts in one kernel start and in the chain before it (``FLLIPER_FORMHP_PEER_BOTH_ROWS``, "" = none). A recording
    keeps the way it was recorded with, so without a second one a server cannot be measured both ways, and two servers never run the same text on the same places."""
    if raw is None:
        from flliper.srt.environ import envs

        raw = str(envs.FLLIPER_FORMHP_PEER_BOTH_ROWS.get() or "")
    want = {int(x) for x in str(raw).replace(" ", "").split(",") if x}
    return tuple(r for r in rows if int(r) in want)


#: v100-1226 (FORMHP-PLAIN-ROUND): at the boot whether there is a second recording at all, in the switch file whether it is used
PLAIN_ENV = "FLLIPER_FORMHP_PEER_PLAIN_ROUND"


def plain_on() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PEER_PLAIN_ROUND.get())


def peer_plain_rows(rows: Sequence[int], windows: Sequence[int], zc: Any, tier_of: Any) -> Tuple[int, ...]:
    """v100-1226 (FORMHP-PLAIN-ROUND): the row counts a partner card records once more WITHOUT the steps for experts in host RAM (``formhp_zc``: five kernel starts a layer, 8 us of a 3080 in every one of 48
    layers, for nothing in most rounds): the smallest of ``windows`` (the rows of 1, 2, ... answers) it records at all. None where the switch is off, the card has no such steps, or the placement begins
    with experts in host RAM: then nearly every round has some for it."""
    from flliper.srt.formhp_plan import PEER_PLAIN_ROUNDS

    if zc is None or not windows or not plain_on() or bool((tier_of == TIER_CPU).any()):
        return ()
    have = {int(r) for r in rows}
    return tuple(sorted(int(w) for w in set(windows) if int(w) in have))[:PEER_PLAIN_ROUNDS]


@contextlib.contextmanager
def _todays_chain():
    """Inside: a round is recorded with its experts in the chain before the one start: a 3080's (formhp_window_one) and a V100's four starts; GGUF experts with eight side by side (gguf_side). A card has loaded the
    modules of its own kind only."""
    held = []
    for name, scope in (("flliper.srt.layers.moe.formhp_window_one", "aside"), ("flliper.srt.layers.moe.formhp_v100_experts", "one_aside"), ("flliper.srt.expfmt.kernel_impl.gguf_routed", "side_aside")):
        fn = getattr(sys.modules.get(name), scope, None)
        if fn is not None:
            held.append(fn())
    for h in held:
        h.__enter__()
    try:
        yield
    finally:
        for h in reversed(held):
            h.__exit__(None, None, None)


# ---------------------------------------------------------------------------------------------------------------------------
# ctypes mirror + endpoint
# ---------------------------------------------------------------------------------------------------------------------------
class PeerEndpointC(ctypes.Structure):  # FormhpPeerEndpoint (formhp_xchg_kernels.cu); formhp_peer_abi checks size + three offsets
    _fields_ = [
        ("own_win", vp),
        ("host_win", vp),
        ("d_state", vp),
        ("abort_mirror", vp),
        ("trace", vp),
        ("deadline_ns", u64),
        ("layers_per_round", u64),
        ("max_uses_per_window", u64),
        ("req_flag_off", u64),
        ("req_slot_off", u64),
        ("host_consumed_flag_off", u64),
        ("host_part_flag_off", u64),
        ("host_part_slot_off", u64),
        ("counter_base", u32),
        ("hidden", u32),
        ("topk", u32),
        ("readback", u32),
        ("probe_mask", u32),
        ("seat", u32),
        ("part_bytes", u32),  # formhp-peerrtt-1026 (G): wire bytes per element of the partial (2 = bf16, 4 = fp32)
        ("src_bf16", u32),  # 1 = the put kernel reads a bf16 partial (the Marlin output as is), 0 = fp32
    ]


def abi_expected() -> Tuple[int, ...]:
    return (ctypes.sizeof(PeerEndpointC), PeerEndpointC.deadline_ns.offset, PeerEndpointC.counter_base.offset, PeerEndpointC.seat.offset,
            WAIT_THREADS, PUT_THREADS, ST_HDR)


def check_abi(lib: Any) -> None:
    lib.formhp_peer_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    lib.formhp_peer_abi.restype = ctypes.c_int
    buf = (u64 * 7)()
    n = lib.formhp_peer_abi(buf, 7)
    if n != 7 or tuple(buf) != abi_expected():
        raise FormhpTransportUnavailable(
            f"peer kernel ABI drift: library (size, deadline off, counter off, seat off, wait threads, put threads, hdr word)={tuple(buf)} "
            f"python={abi_expected()}")


class PeerClassifyC(ctypes.Structure):  # FormhpPeerClassify (formhp_xchg_kernels.cu, formhp-peerchain-1029); formhp_peer_cls_abi checks it
    _fields_ = [
        ("tier_of", vp),
        ("slot_of", vp),
        ("cpu_row", vp),
        ("tier_out", vp),
        ("slot_out", vp),
        ("row_out", vp),
        ("by_tier", vp),
        ("counts", vp),
        ("err", vp),
        ("wts_out", vp),
        ("num_experts", u32),
        ("num_layers", u32),
        ("my_tier", u32),
        ("n_tiers", u32),   # formhp-einecode LA12g A3 (was ``pad``): the lanes the folded classify writes; 0 = four, as before
    ]


def cls_max_tiers(lib: Any) -> int:
    """formhp-einecode LA12g A3: how many lanes the library's folded classify may write (``formhp_peer_cls_abi`` word 4); a library built before it answers four words = 4 lanes."""
    fn = getattr(lib, "formhp_peer_cls_abi", None)
    if fn is None:
        return 0
    fn.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    fn.restype = ctypes.c_int
    buf = (u64 * 5)()
    n = fn(buf, 5)
    return int(buf[4]) if n == 5 else 4


def cls_abi_expected() -> Tuple[int, ...]:
    return (ctypes.sizeof(PeerClassifyC), PeerClassifyC.wts_out.offset, PeerClassifyC.num_experts.offset, PeerClassifyC.my_tier.offset)


def check_cls_abi(lib: Any) -> None:
    """formhp-peerchain-1029 (FORMHP-PEERCLS): the classify struct's layout in the library against the ctypes mirror (refused by name)."""
    fn = getattr(lib, "formhp_peer_cls_abi", None)
    if fn is None:
        raise FormhpTransportUnavailable("the peer kernel library has no formhp_peer_cls_abi (built before formhp-peerchain-1029)")
    fn.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    fn.restype = ctypes.c_int
    buf = (u64 * 4)()
    n = fn(buf, 4)
    if n != 4 or tuple(buf) != cls_abi_expected():
        raise FormhpTransportUnavailable(f"peer classify ABI drift: library (size, wts off, E off, tier off)={tuple(buf)} "
                                         f"python={cls_abi_expected()}")


def peer_cls_fold_enabled() -> bool:
    """formhp-peerchain-1029 ``FLLIPER_FORMHP_PEER_CLS_FOLD`` (default on): the classify + weight mask folded into the peer's wait kernel."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_CLS_FOLD.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): default on
        return os.environ.get("FLLIPER_FORMHP_PEER_CLS_FOLD", "1").strip().lower() not in ("0", "false", "off", "no")


def _window_ptr(transport: Any, dst: int) -> int:
    fn = getattr(transport, "graph_window_ptr", None)
    if fn is None:
        raise FormhpTransportUnavailable(
            f"{type(transport).__name__} exposes no device-visible window pointer (graph_window_ptr): the peer's put kernel writes the "
            "host's partial slot directly; only the BAR1 and the pinned host-staged transports can")
    return int(fn(dst))


def peer_endpoint(exchange: Any, d_state_ptr: int, *, mirror_ptr: int = 0, deadline_ns: int, readback: Optional[bool] = None,
                  trace: int = 0, probe_mask: int = 255, src_bf16: bool = False) -> PeerEndpointC:
    """``FormhpPeerEndpoint`` of a PEER's exchange: its own window (where the host's requests land), the host's window (where its
    partials go), the slot-0 offsets of its seat -- all from ``FormhpExchangeGeometry``, the arithmetic every rank shares."""
    g = exchange.geometry
    if exchange.is_host:
        raise FormhpTransportUnavailable(f"rank {exchange.rank} is the host of this exchange, not a peer")
    if exchange.exchange_mode != "put":
        raise FormhpTransportUnavailable(
            f"the peer device window needs the put + out-of-band flag mode, this exchange is {exchange.exchange_mode!r}")
    if exchange.window.dtype != torch.uint8:
        raise FormhpTransportUnavailable("the peer window must be a uint8 tensor")
    if g.dtype_bytes != 2 or HEADER_BYTES != 16:
        raise FormhpTransportUnavailable("the peer kernels carry bf16 rows behind a 16-byte header")
    seat = g.seat_of(exchange.rank)
    ep = PeerEndpointC()
    ep.own_win = int(exchange.window.data_ptr())
    ep.host_win = _window_ptr(exchange.transport, g.host_rank)
    ep.d_state = int(d_state_ptr)
    ep.abort_mirror = int(mirror_ptr) or None
    ep.trace = int(trace) or None
    ep.deadline_ns = int(deadline_ns)
    ep.layers_per_round = g.layers_per_round
    ep.max_uses_per_window = g.max_uses_per_window
    ep.req_flag_off = g.peer_req_arrive_flag(0)
    ep.req_slot_off = g.peer_req_slot(0)
    ep.host_consumed_flag_off = g.host_req_consumed_flag(0)
    ep.host_part_flag_off = g.host_part_arrive_flag(seat, 0)
    ep.host_part_slot_off = g.host_part_slot(seat, 0)
    ep.counter_base = exchange._counter_base % (1 << 32)
    ep.hidden = g.hidden_size
    ep.topk = g.top_k
    if readback is None:
        from flliper.srt.layers.moe.formhp_graph_ops import kernel_no_readback_on
        from flliper.srt.layers.moe.formhp_peer_order import peer_readback

        # formhp-d2d-1029: no read-back unless FLLIPER_FORMHP_KERNEL_NO_READBACK=0 or this seat's partial edge did not pass the boot order
        # probe (FORMHP-PEER-ORDER; no verdict in this process = passed)
        readback = os.environ.get("FLLIPER_FORMHP_BAR1_FENCE", "1") != "0" and (not kernel_no_readback_on() or peer_readback(seat))
    from flliper.srt.layers.moe.formhp_graph_ops import readback_word

    ep.readback = readback_word(bool(readback))
    ep.probe_mask = int(probe_mask)
    ep.seat = seat
    ep.part_bytes = int(g.partial_dtype(1, 1).itemsize)  # a decode-size window (the device window serves decode only)
    ep.src_bf16 = 1 if src_bf16 else 0
    return ep


def peer_endpoint_violation(ep: PeerEndpointC) -> Optional[Tuple[int, str]]:
    """Python twin of ``check_pep`` (same order): ``(code, "NAME (values)")`` or None -- named at construction, before any capture."""
    if not (ep.own_win and ep.host_win and ep.d_state):
        return 1021, f"{PEER_CONTRACT_NAMES[1021]} (own_win={hex(ep.own_win or 0)} host_win={hex(ep.host_win or 0)} d_state={hex(ep.d_state or 0)})"
    if ep.layers_per_round == 0 or ep.max_uses_per_window == 0:
        return 1022, f"{PEER_CONTRACT_NAMES[1022]} ({ep.layers_per_round}, {ep.max_uses_per_window})"
    if ep.hidden % 8 or ep.topk == 0:
        return 1023, f"{PEER_CONTRACT_NAMES[1023]} (hidden={ep.hidden} topk={ep.topk})"
    if ep.req_slot_off & 15 or ep.host_part_slot_off & 15:
        return 1024, f"{PEER_CONTRACT_NAMES[1024]} ({ep.req_slot_off}, {ep.host_part_slot_off})"
    if int(ep.own_win) & 15 or int(ep.host_win) & 15:
        return 1025, f"{PEER_CONTRACT_NAMES[1025]} ({hex(int(ep.own_win))}, {hex(int(ep.host_win))})"
    if ep.req_flag_off & 3 or ep.host_consumed_flag_off & 3 or ep.host_part_flag_off & 3:
        return 1026, f"{PEER_CONTRACT_NAMES[1026]} ({ep.req_flag_off}, {ep.host_consumed_flag_off}, {ep.host_part_flag_off})"
    if int(ep.abort_mirror or 0) & 7:
        return 1027, f"{PEER_CONTRACT_NAMES[1027]} ({hex(int(ep.abort_mirror or 0))})"
    if ep.probe_mask & (ep.probe_mask + 1):
        return 1028, f"{PEER_CONTRACT_NAMES[1028]} ({ep.probe_mask})"
    if ep.part_bytes not in (2, 4) or ep.src_bf16 not in (0, 1):
        return 1029, f"{PEER_CONTRACT_NAMES[1029]} (part_bytes={ep.part_bytes} src_bf16={ep.src_bf16})"
    return None


# ---------------------------------------------------------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------------------------------------------------------
_LIB: Optional[ctypes.CDLL] = None
_LIBS: Dict[str, ctypes.CDLL] = {}          # R1: the peer library per card profile key ("" = the default build, mirrored by _LIB)
_LIB_LOCK = threading.Lock()


def process_build_profile() -> Any:
    """formhp-einecode LA11 (plan E14): the card profile of THIS process for the kernel build -- the profile when it carries its own build (``cache_suffix()`` non-empty: sm70 with its
    nvcc / gencode), else ``None`` = the default build, byte for byte as before (a 3080 / 5090 process, a box without CUDA, any failure to ask)."""
    try:
        if not torch.cuda.is_available():
            return None
        from flliper.srt import formhp_card_profile as _cp

        prof = _cp.current()
        return prof if prof.cache_suffix() else None
    except Exception:  # noqa: BLE001 -- no profile: the default build
        return None


def peer_ws_tiers(tier_map: Any, my_tier: int) -> int:
    """formhp-einecode LA12f (boot LA12B5d: ``FORMHP-PEERGRAPH FALLBACK eager (capture) ... classify[0]: IndexError: index 4|5 is out of bounds for dimension 0 with size 4`` on both V100
    members): the lanes of the peer window's classify workspace. A partner of seat 0 / 1 (tiers 1 / 2) and the host side keep the four lanes (host, peer1, peer2, cpu) exactly as before;
    a partner of seat >= 2 (tier code 4, 5, ...) reads ITS lane ``my_tier``, so the workspace carries the tier map's rows (``n_tiers_of``: 6 for four partners) -- the Triton
    classify kernel takes the lane count as a constexpr and writes every lane."""
    from flliper.srt.layers.moe.formhp_classify_kernel import N_TIERS, n_tiers_of

    return N_TIERS if int(my_tier) < N_TIERS else max(n_tiers_of(tier_map), int(my_tier) + 1)


def peer_lib(profile: Any = None) -> ctypes.CDLL:
    """The kernel library of the captured windows (``formhp_graph_ops.graph_lib``: the peer kernels live in the same .so, built once per
    source hash), with the peer launchers' argtypes set and the peer ABI verified. R1 (Ein Code, decision 12.11.): ``profile`` = the card profile (or its
    name) of the process -- an sm70 card gets the SAME sources built for sm_70 by the profile's nvcc / gencode; ``None`` = the default build, as before."""
    global _LIB
    from flliper.srt.layers.moe.formhp_graph_ops import _profile_build, graph_lib

    key = _profile_build(profile)[0]
    with _LIB_LOCK:
        if not key and _LIB is not None:
            return _LIB
        if key and key in _LIBS:
            return _LIBS[key]
        L = graph_lib(profile)
        check_abi(L)
        L.formhp_xchg_launch_peer_wait.argtypes = [PeerEndpointC, vp, vp, vp, i32, i32, vp]
        L.formhp_xchg_launch_peer_put.argtypes = [PeerEndpointC, vp, i32, i32, vp]
        L.formhp_xchg_launch_peer_wait.restype = ctypes.c_int
        L.formhp_xchg_launch_peer_put.restype = ctypes.c_int
        set_prearm_argtypes(L)
        set_cls_argtypes(L)
        set_putgrid_argtypes(L)
        if key:
            _LIBS[key] = L
        else:
            _LIB = L
        return L


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-d2d-1029 (FORMHP-PEERPUTGRID): the partial put as a grid (formhp_xchg_kernels.cu formhp_xchg_peer_putgrid_kernel)
# ---------------------------------------------------------------------------------------------------------------------------
PUTGRID_TAG = "FORMHP-PEERPUTGRID"
#: [threads, blocks max, control words] of formhp_peer_putgrid_abi
PUTGRID_ABI = (256, 32, 8)
#: 16-B stores per thread the block count aims at (2: a bs1 partial of 8 rows = 2560 stores -> 5 blocks, bs6 48 rows -> 30)
PUTGRID_PER_THREAD = 2


def peer_put_grid_enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_PUT_GRID`` (registry default OFF, see environ.py;
    re-arm once peer_wait bs6 <= 3 ms holds in the A/B): the peer's partial put as a grid after its boot self-test; unset = the one-block put."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PEER_PUT_GRID.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): same default as the registry (False)
        return os.environ.get("FLLIPER_FORMHP_PEER_PUT_GRID", "").strip().lower() not in ("", "0", "false", "off", "no")


def putgrid_blocks(rows: int, hidden: int, part_bytes: int, src_bf16: bool) -> int:
    """Blocks of the grid put for ``rows`` (fixed per captured bucket): the payload's 16-B store count / (threads x PUTGRID_PER_THREAD),
    clamped to 1..blocks max. The store count is the payload loop's (formhp_peer_put_payload): rows*hidden/8 for a bf16 wire or a bf16
    input, rows*hidden/4 for the fp32-to-fp32 copy."""
    threads, bmax, _ = PUTGRID_ABI
    units = int(rows) * int(hidden) // (8 if (int(part_bytes) == 2 or src_bf16) else 4)
    return max(1, min(bmax, putgrid_block_cap(), -(-units // (threads * PUTGRID_PER_THREAD))))


def putgrid_block_cap() -> int:
    """``FLLIPER_FORMHP_PEER_PUT_GRID_BLOCKS`` (default 8): the grid put's block cap. The D2D bench (d2d_bench_1029_133200) stores 64 KiB
    from ONE 4-warp program in < 3.7 us (ping-pong half round trip incl. the flag, ~18 GB/s), the one-block put 240 KiB in 12-15 us
    (formb192): a handful of blocks reaches the link (~28.8 GB/s), 30 blocks only add fences / done counts (formb192: payload 29-43 us)."""
    try:
        from flliper.srt.environ import envs

        v = int(envs.FLLIPER_FORMHP_PEER_PUT_GRID_BLOCKS.get())
    except Exception:  # noqa: BLE001 -- bare unit test
        v = int(os.environ.get("FLLIPER_FORMHP_PEER_PUT_GRID_BLOCKS", "8") or 8)
    return max(1, min(PUTGRID_ABI[1], v))


def set_putgrid_argtypes(L: Any) -> bool:
    """The grid put's launcher + ABI, when the library has them (an older library: False, the one-block put serves by name)."""
    fn = getattr(L, "formhp_xchg_launch_peer_putgrid", None)
    abi = getattr(L, "formhp_peer_putgrid_abi", None)
    if fn is None or abi is None:
        return False
    abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    abi.restype = ctypes.c_int
    buf = (u64 * 3)()
    if abi(buf, 3) != 3 or tuple(buf) != PUTGRID_ABI:
        raise FormhpTransportUnavailable(f"peer put grid ABI drift: library {tuple(buf)} python {PUTGRID_ABI}")
    fn.argtypes = [PeerEndpointC, vp, i32, i32, vp, i32, vp]
    fn.restype = ctypes.c_int
    return True


def scratch_endpoint(ep: PeerEndpointC, base_ptr: int, d_state_ptr: int, max_rows: int) -> Tuple[PeerEndpointC, int, int]:
    """A copy of ``ep`` whose host window is a LOCAL buffer (the self-test never touches the host's window or its flag counters):
    returns (endpoint, bytes the buffer needs, lowest used offset rounded down to 256). ``host_win`` = base - that offset, so every
    ``host_win + off`` the kernels form lands in [base, base + bytes) with the alignment of ``off`` kept (base is 256-B aligned)."""
    e = PeerEndpointC.from_buffer_copy(bytes(ep))
    part = int(max_rows) * int(ep.hidden) * int(ep.part_bytes)
    spans = [(int(ep.host_part_slot_off), HEADER_BYTES + part), (int(ep.host_part_flag_off), 4), (int(ep.host_consumed_flag_off), 4)]
    lo = min(o for o, _ in spans)
    lo -= lo % 256
    hi = max(o + n for o, n in spans)
    e.host_win = int(base_ptr) - lo
    e.d_state = int(d_state_ptr)
    e.trace = 0
    return e, hi - lo, lo


def putgrid_selftest(run_one: Callable[..., None], run_grid: Callable[..., None], ep: PeerEndpointC, device: Any, *, max_rows: int,
                     gctl: torch.Tensor, sync: Callable[[], None], seed: int = 1029) -> Tuple[bool, str]:
    """The grid put against the one-block put on THIS card, in a local window (``scratch_endpoint``): rows 1 / 8 / max, the endpoint's own
    wire form (part_bytes, src_bf16), partials with NaN / inf / -0.0 bit patterns; every byte of the window (header, payload, both flags)
    must be equal; then an ABORTED grid launch must store nothing and leave the counters reset (the next launch equal again). ``run_one`` /
    ``run_grid`` = (endpoint, partial tensor, rows, layer[, gctl, blocks]) launchers of the kernel library (or of its host simulation)."""
    dev = torch.device(device)
    d_state = torch.zeros(16, dtype=torch.int64, device=dev)
    d_state[ST_ROUND] = 7
    g = torch.Generator().manual_seed(int(seed))
    H = int(ep.hidden)
    cases = 0
    for rows in sorted({1, min(8, int(max_rows)), int(max_rows)}):
        if ep.src_bf16:
            bits = torch.randint(-32768, 32768, (rows, H), generator=g, dtype=torch.int32).to(torch.int16)
            bits.view(-1)[:4] = torch.tensor([0x7FC0, -32768, 0x7F80, 0x0001], dtype=torch.int16)  # NaN, -0.0, inf, denormal
            part = bits.view(torch.bfloat16).to(dev)
        else:
            part = torch.randn((rows, H), generator=g, dtype=torch.float32)
            part.view(-1)[:4] = torch.tensor([float("nan"), -0.0, float("inf"), 1e-40])
            part = part.to(dev)
        _e, need, _lo = scratch_endpoint(ep, 0, int(d_state.data_ptr()), int(max_rows))
        bufs = [torch.zeros(need + 256, dtype=torch.uint8, device=dev) for _ in range(4)]

        def ep_for(buf: torch.Tensor) -> PeerEndpointC:
            base = (int(buf.data_ptr()) + 255) // 256 * 256
            e, _n, _l = scratch_endpoint(ep, base, int(d_state.data_ptr()), int(max_rows))
            return e

        blocks = putgrid_blocks(rows, H, int(ep.part_bytes), bool(ep.src_bf16))
        layer = 3
        run_one(ep_for(bufs[0]), part, rows, layer)
        run_grid(ep_for(bufs[1]), part, rows, layer, gctl, blocks)
        d_state[ST_ABORT] = 0x0101  # an aborted round: nothing may be stored
        sync()
        run_grid(ep_for(bufs[2]), part, rows, layer, gctl, blocks)
        sync()
        d_state[ST_ABORT] = 0
        sync()
        run_grid(ep_for(bufs[3]), part, rows, layer, gctl, blocks)
        sync()
        def window(buf: torch.Tensor) -> torch.Tensor:  # the scratch window itself (each buffer's 256-B alignment offset differs)
            off = (int(buf.data_ptr()) + 255) // 256 * 256 - int(buf.data_ptr())
            return buf[off:off + need].cpu()

        a, b, c, d = (window(x) for x in bufs)
        if int(a.count_nonzero()) == 0:
            return False, f"rows {rows}: the one-block put stored nothing (scratch window / endpoint wrong)"
        if not torch.equal(a, b):
            return False, f"rows {rows} blocks {blocks}: {int((a != b).sum())} bytes differ from the one-block put"
        if int(c.count_nonzero()) != 0:
            return False, f"rows {rows}: an aborted grid put stored {int(c.count_nonzero())} bytes"
        if not torch.equal(a, d):
            return False, f"rows {rows}: the grid put after an aborted launch differs (counters not reset)"
        if int(gctl[0].item()) != 0 or int(gctl[1].item()) != 0:
            return False, f"rows {rows}: grid counters not reset (ticket {int(gctl[0].item())}, done {int(gctl[1].item())})"
        cases += 1
    return True, f"{cases} row counts byte-identical to the one-block put (header, payload, flags), aborted launch stores nothing"


def set_cls_argtypes(L: Any) -> None:
    """formhp-peerchain-1029 (FORMHP-PEERCLS): the classify-folded wait + the lane-function launcher, when the library has them (an older
    library: none set, the runtime keeps the separate classify by name)."""
    if getattr(L, "formhp_xchg_launch_peer_wait_cls", None) is None:
        return
    L.formhp_xchg_launch_peer_wait_cls.argtypes = [PeerEndpointC, PeerClassifyC, vp, vp, vp, i32, i32, vp]
    L.formhp_xchg_launch_peer_wait_cls.restype = ctypes.c_int
    L.formhp_xchg_launch_peer_classify.argtypes = [PeerClassifyC, vp, vp, i32, i32, vp]
    L.formhp_xchg_launch_peer_classify.restype = ctypes.c_int


def set_prearm_argtypes(L: Any) -> None:
    """formhp-peerpipe-1026 (D2b): the pre-armed wait launcher + the soft-code table check (refuses a drifted library by name)."""
    L.formhp_xchg_launch_peer_arm_wait.argtypes = [PeerEndpointC, vp, vp, vp, i32, i32, vp, vp, vp]
    L.formhp_xchg_launch_peer_arm_wait.restype = ctypes.c_int
    L.formhp_peer_soft_codes.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    L.formhp_peer_soft_codes.restype = ctypes.c_int
    buf = (u64 * 6)()
    want = (SOFT_REASON, SOFT_ROWS, SOFT_CHUNKS, SOFT_CTRL, SOFT_STOP, ARM_WORDS)
    if L.formhp_peer_soft_codes(buf, 6) != 6 or tuple(buf) != want:
        raise FormhpTransportUnavailable(f"peer soft-decline table drift: library {tuple(buf)} python {want}")


def reads_stamp(L: Any) -> bool:
    """nemochonk-1222: the armed wait of this library reads the round a record is for (``formhp_peer_ctrl_held``): one for a later round ends no wait and gives no request up."""
    return getattr(L, "formhp_peer_ctrl_stamp", None) is not None


def idle_ctrl_event_of(L: Any) -> Optional[Tuple[int, int]]:
    """formhp-ackevent-1107: (shift, magic) of the library's idle control event, None when the library has none (an older build: the
    peer's tick release stays); a library whose constants differ from Python's is refused by name."""
    fn = getattr(L, "formhp_peer_idle_ctrl_event", None)
    if fn is None:
        return None
    fn.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    fn.restype = ctypes.c_int
    buf = (u64 * 2)()
    if fn(buf, 2) != 2 or tuple(int(x) for x in buf) != (ARM_EVENT_SHIFT, IDLE_CTRL_MAGIC):
        raise FormhpTransportUnavailable(
            f"peer idle-control-event table drift: library {tuple(int(x) for x in buf)} python {(ARM_EVENT_SHIFT, IDLE_CTRL_MAGIC)}")
    return int(buf[0]), int(buf[1])


def _default_stream() -> int:
    return int(torch.cuda.current_stream().cuda_stream)


class CudaPeerKernels:
    """The two peer kernels as plain launches on the current (capture) stream. ``lib`` / ``stream_fn`` injectable (CPU tests use the host
    simulation of the same kernel bodies, ``formhp_xchg_sim.cpp``)."""

    def __init__(self, ep: PeerEndpointC, *, lib: Any = None, stream_fn: Callable[[], int] = _default_stream):
        self.ep = ep
        self.lib = lib if lib is not None else peer_lib()
        self.stream_fn = stream_fn
        self.launches = 0

    def _rc(self, rc: int, what: str, layer: int) -> None:
        self.launches += 1
        if rc != 0:
            named = PEER_CONTRACT_NAMES.get(int(rc))
            raise FormhpForwardError(f"{what} (layer {layer}) returned {rc}: " + (f"contract check {named}" if named else "cudaError (launch)"))

    def wait(self, layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> None:
        rc = self.lib.formhp_xchg_launch_peer_wait(self.ep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), int(h.shape[0]), int(layer),
                                                   self.stream_fn())
        self._rc(rc, "formhp_xchg_launch_peer_wait", layer)

    #: formhp-d2d-1029 (FORMHP-PEERPUTGRID): the grid put's control words once its self-test passed (None = the one-block put)
    grid_ctl: Optional[torch.Tensor] = None
    #: v100-1223: :meth:`put` takes a partial in BF16 or in FP32, window by window
    puts_both = True

    def ep_of(self, dtype: torch.dtype) -> PeerEndpointC:
        """The endpoint for a partial of ``dtype``: this one, or its copy with the other source (``src_bf16`` is all that differs)."""
        src = int(dtype == torch.bfloat16)
        if int(self.ep.src_bf16) == src:
            return self.ep
        ep = PeerEndpointC.from_buffer_copy(bytes(self.ep))
        ep.src_bf16 = src
        return ep

    def put(self, layer: int, partial: torch.Tensor) -> None:
        ep = self.ep_of(partial.dtype)
        if self.grid_ctl is not None:
            rows = int(partial.shape[0])
            blocks = putgrid_blocks(rows, int(ep.hidden), int(ep.part_bytes), bool(ep.src_bf16))
            rc = self.lib.formhp_xchg_launch_peer_putgrid(ep, partial.data_ptr(), rows, int(layer), int(self.grid_ctl.data_ptr()), blocks,
                                                          self.stream_fn())
            self._rc(rc, "formhp_xchg_launch_peer_putgrid", layer)
            return
        rc = self.lib.formhp_xchg_launch_peer_put(ep, partial.data_ptr(), int(partial.shape[0]), int(layer), self.stream_fn())
        self._rc(rc, "formhp_xchg_launch_peer_put", layer)

    @property
    def has_putgrid(self) -> bool:
        if getattr(self, "_has_putgrid", None) is None:
            try:
                self._has_putgrid = set_putgrid_argtypes(self.lib)
            except Exception:  # noqa: BLE001 -- an ABI drift: the one-block put serves (named by the caller)
                self._has_putgrid = False
        return bool(self._has_putgrid)

    def put_one_ep(self, ep: PeerEndpointC, partial: torch.Tensor, rows: int, layer: int) -> None:
        """The one-block put with another endpoint (the self-test's local window)."""
        self._rc(self.lib.formhp_xchg_launch_peer_put(ep, partial.data_ptr(), int(rows), int(layer), self.stream_fn()),
                 "formhp_xchg_launch_peer_put (self-test)", layer)

    def put_grid_ep(self, ep: PeerEndpointC, partial: torch.Tensor, rows: int, layer: int, gctl: torch.Tensor, blocks: int) -> None:
        self._rc(self.lib.formhp_xchg_launch_peer_putgrid(ep, partial.data_ptr(), int(rows), int(layer), int(gctl.data_ptr()), int(blocks),
                                                          self.stream_fn()), "formhp_xchg_launch_peer_putgrid (self-test)", layer)

    def arm_wait(self, layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, arm: torch.Tensor, started_dev: int) -> None:
        """formhp-peerpipe-1026 (D2b): layer 0's pre-armable wait (idle spin, mirror release, soft declines)."""
        rc = self.lib.formhp_xchg_launch_peer_arm_wait(self.ep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), int(h.shape[0]), int(layer),
                                                       arm.data_ptr(), int(started_dev), self.stream_fn())
        self._rc(rc, "formhp_xchg_launch_peer_arm_wait", layer)

    @property
    def has_cls(self) -> bool:
        """formhp-peerchain-1029: the library carries the classify-folded wait (and its ABI matches)."""
        if getattr(self, "_has_cls", None) is None:
            try:
                check_cls_abi(self.lib)
                set_cls_argtypes(self.lib)
                self._has_cls = getattr(self.lib, "formhp_xchg_launch_peer_wait_cls", None) is not None
            except Exception:  # noqa: BLE001 -- an older library: the separate classify serves
                self._has_cls = False
        return bool(self._has_cls)

    def wait_cls(self, layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, cls: PeerClassifyC) -> None:
        """formhp-peerchain-1029 (FORMHP-PEERCLS): the plain wait + the classify + the weight mask of this card's tier, one kernel."""
        rc = self.lib.formhp_xchg_launch_peer_wait_cls(self.ep, cls, h.data_ptr(), ids.data_ptr(), w.data_ptr(), int(h.shape[0]), int(layer),
                                                       self.stream_fn())
        self._rc(rc, "formhp_xchg_launch_peer_wait_cls", layer)

    def classify_only(self, cls: PeerClassifyC, ids: torch.Tensor, w: torch.Tensor, layer: int) -> None:
        """The folded classify's lane function alone over ``ids`` / ``w`` (the boot self-test)."""
        rc = self.lib.formhp_xchg_launch_peer_classify(cls, ids.data_ptr(), w.data_ptr(), int(ids.numel()), int(layer), self.stream_fn())
        self._rc(rc, "formhp_xchg_launch_peer_classify", layer)


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-pkge-1027 (package E): the round driver in C++ (layers/moe/formhp_csrc/formhp_peer_loop.{h,cpp})
# ---------------------------------------------------------------------------------------------------------------------------
LOOP_FALLBACK_TAG = "FORMHP-PEERLOOP FALLBACK python"
LOOP_ON_TAG = "FORMHP-PEERLOOP ON"
LOOP_SERVED, LOOP_ARM_ENDED, LOOP_ERROR = 1, 2, 3
#: formhp-idleloop-1112: the engine wait of an armed idle round in EVENT mode has no period and no deadline -- an end of the round is an event (the request on the device, the host's IDLE / EOF over the
#: wake, a swap job's completion). 4e9 s is ~126 years in the u64 nanoseconds of ``formhp_peer_loop_wait``; it is a number the call needs, not a net.
LOOP_WAIT_FOREVER_S = 4.0e9
LOOP_OPS = {1: "setup (affinity / cuCtxSetCurrent)", 2: "cuStreamWaitEvent (order)", 3: "cuMemcpyHtoDAsync (round words)",
            4: "cuGraphLaunch (arm graph)", 5: "cuEventRecord (arm)", 6: "cuEventQuery (arm)", 7: "cuGraphLaunch (body graph)",
            8: "cuEventRecord (body)", 9: "cuEventSynchronize (body)", 10: "cuEventSynchronize (arm)"}
LOOP_SUBMIT_ERRORS = {-1: "busy (the previous round's result was not taken)", -2: "no graph registered for these rows", -3: "closed"}
LOOP_STATS = ("commands", "served", "arm_ended", "errors", "fast", "late", "fixes", "spins", "blocks", "setup_errno", "tid", "pinned",
              "handoff_ns_sum", "handoff_ns_max", "plain")
LOOP_MAX_ROWS = 256
LOOP_MAX_CPUS = 16


def _env(name: str, default: str) -> str:
    """A FLLIPER_FORMHP_PEER_LOOP_* switch: the environ registry when it carries the name, else the process environment."""
    try:
        from flliper.srt.environ import envs

        reg = getattr(envs, name, None)
        if reg is not None:
            v = reg.get()
            return default if v is None else str(v)
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test)
        pass
    return os.environ.get(name, default)


def peer_loop_enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_LOOP_CPP`` (default on; 0 = the Python round driver)."""
    return _env("FLLIPER_FORMHP_PEER_LOOP_CPP", "1").strip().lower() not in ("0", "false", "off", "no", "")


def prearm_fullgraph_on() -> bool:
    """``FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH`` (default OFF since formhp-idleloop-1112): restores the OLD Python-driver pre-arm that launches the FULL round
    graph before the host's request exists. The default of the fallback is now the honest order -- graph only over a visible request (the classic path):
    an armed full graph that declines keeps draining its remaining layers over zeros although no window ever arrived (a GEMM chain without a window).
    The C++ driver branch of ``serve_round_prearmed`` is untouched by this switch either way."""
    return _env("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", "").strip().lower() in ("1", "on", "true", "yes")


class LoopOpsC(ctypes.Structure):  # FormhpPeerLoopOps
    _fields_ = [("ctx_set_current", vp), ("graph_launch", vp), ("event_record", vp), ("event_query", vp), ("event_synchronize", vp),
                ("stream_wait_event", vp), ("memcpy_htod_async", vp), ("not_ready", i32), ("pad_", i32)]


class LoopCfgC(ctypes.Structure):  # FormhpPeerLoopCfg
    _fields_ = [("ctx", vp), ("stream", vp), ("order_event", vp), ("arm_event", vp), ("body_event", vp), ("started_addr", u64),
                ("snap_addr", u64), ("pre_host", u64), ("pre_dev", u64), ("arm_host", u64), ("arm_dev", u64), ("spin_ns", u64),
                ("snap_abort_idx", i32), ("snap_value_idx", i32),
                ("n_cpus", i32), ("cpus", i32 * LOOP_MAX_CPUS)]


class LoopResultC(ctypes.Structure):  # FormhpPeerLoopResult
    _fields_ = [("status", i32), ("rows", i32), ("round", u64), ("error_op", i32), ("error_code", i32), ("row_fixes", i32),
                ("handoff", i32), ("t_submit_ns", u64), ("t_armed_ns", u64), ("t_started_ns", u64), ("t_body_ns", u64),
                ("t_done_ns", u64), ("spins", u64), ("blocks", u64)]


def loop_abi_expected() -> Tuple[int, ...]:
    return (1, ctypes.sizeof(LoopCfgC), ctypes.sizeof(LoopOpsC), ctypes.sizeof(LoopResultC), LoopCfgC.spin_ns.offset,
            LoopCfgC.cpus.offset, LoopResultC.t_submit_ns.offset, LOOP_MAX_ROWS)


def _loop_sources() -> Tuple[str, ...]:
    from flliper.srt.layers.moe.formhp_graph_ops import CSRC_DIR

    return (os.path.join(CSRC_DIR, "formhp_peer_loop.cpp"), os.path.join(CSRC_DIR, "formhp_peer_loop.h"))


def build_peer_loop_library(force: bool = False) -> str:
    """``libformhp_peer_loop.so`` with g++ (no CUDA header), once per source hash, into the door library cache dir
    (``FLLIPER_FORMHP_DOOR_LIB_DIR``); concurrent builders (both peers) serialise on the dir's file lock."""
    import fcntl
    import hashlib
    import shutil
    import subprocess

    from flliper.srt.layers.moe.formhp_door_runtime import _lib_cache_dir

    srcs = _loop_sources()
    h = hashlib.sha256()
    for p in srcs:
        with open(p, "rb") as f:
            h.update(f.read())
    out_dir = _lib_cache_dir()
    so = os.path.join(out_dir, f"libformhp_peer_loop_{h.hexdigest()[:16]}.so")
    if os.path.exists(so) and not force:
        return so
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        cxx = os.environ.get("CXX") or shutil.which("g++")
        if cxx is None:
            raise FormhpTransportUnavailable("the C++ peer loop needs g++ to build libformhp_peer_loop.so; g++ not found")
        tmp = f"{so}.{os.getpid()}.tmp"
        cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-fPIC", "-shared", srcs[0], "-o", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise FormhpTransportUnavailable(f"peer loop build failed ({' '.join(cmd)}):\n{r.stdout}\n{r.stderr}")
        os.replace(tmp, so)
    return so


_LOOP_LIB: Optional[ctypes.CDLL] = None


def peer_loop_lib(path: Optional[str] = None) -> ctypes.CDLL:
    """The loaded loop library (built on first use), argtypes set, the ctypes mirrors verified against it."""
    global _LOOP_LIB
    with _LIB_LOCK:
        if _LOOP_LIB is not None and path is None:
            return _LOOP_LIB
        L = ctypes.CDLL(path or build_peer_loop_library())
        L.formhp_peer_loop_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_peer_loop_abi.restype = ctypes.c_int
        buf = (u64 * 8)()
        if L.formhp_peer_loop_abi(buf, 8) != 8 or tuple(buf) != loop_abi_expected():
            raise FormhpTransportUnavailable(f"peer loop ABI drift: library {tuple(buf)} python {loop_abi_expected()}")
        L.formhp_peer_loop_create.argtypes = [ctypes.POINTER(LoopCfgC), ctypes.POINTER(LoopOpsC), ctypes.c_char_p, ctypes.c_int]
        L.formhp_peer_loop_create.restype = vp
        L.formhp_peer_loop_set_graph.argtypes = [vp, i32, vp, vp]
        L.formhp_peer_loop_set_graph.restype = ctypes.c_int
        L.formhp_peer_loop_set_plain.argtypes = [vp, i32, vp]
        L.formhp_peer_loop_set_plain.restype = ctypes.c_int
        L.formhp_peer_loop_set_board.argtypes = [vp, vp, i32, vp, u64, i32]
        L.formhp_peer_loop_set_board.restype = ctypes.c_int
        L.formhp_peer_loop_submit.argtypes = [vp, u64, i32, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        L.formhp_peer_loop_submit.restype = ctypes.c_int
        L.formhp_peer_loop_wait.argtypes = [vp, u64, ctypes.POINTER(LoopResultC)]
        L.formhp_peer_loop_wait.restype = ctypes.c_int
        L.formhp_peer_loop_stats.argtypes = [vp, ctypes.POINTER(u64), ctypes.c_int]
        L.formhp_peer_loop_stats.restype = ctypes.c_int
        L.formhp_peer_loop_destroy.argtypes = [vp]
        L.formhp_peer_loop_destroy.restype = None
        if path is None:
            _LOOP_LIB = L
        return L


def _graph_exec(g: Any) -> int:
    """The cudaGraphExec_t of a captured torch graph (the handle ``replay`` launches); instantiates a lazy one (pdflip/graph_upload.py)."""
    try:
        h = int(g.raw_cuda_graph_exec())
    except RuntimeError:
        g.instantiate()
        h = int(g.raw_cuda_graph_exec())
    if not h:
        raise FormhpTransportUnavailable("torch returned a null cudaGraphExec_t")
    return h


class CudaLoopDriver:
    """The driver entry points of the C++ loop from libcuda (one process-wide driver: the same context as torch's), the loop's stream and
    its three events (torch objects, raw handles handed over)."""

    NOT_READY = 600  # CUDA_ERROR_NOT_READY
    SYMBOLS = (("ctx_set_current", "cuCtxSetCurrent"), ("graph_launch", "cuGraphLaunch"), ("event_record", "cuEventRecord"),
               ("event_query", "cuEventQuery"), ("event_synchronize", "cuEventSynchronize"), ("stream_wait_event", "cuStreamWaitEvent"),
               ("memcpy_htod_async", "cuMemcpyHtoDAsync_v2"))

    def __init__(self, device: Any, stream: Any):
        self.device = torch.device(device)
        cu = ctypes.CDLL("libcuda.so.1")
        self.ops = LoopOpsC()
        for field, sym in self.SYMBOLS:
            setattr(self.ops, field, ctypes.cast(getattr(cu, sym), vp).value)
        self.ops.not_ready = self.NOT_READY
        cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(vp)]
        cu.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)  # the primary context exists and is current on this thread
            ctx, dev = vp(), ctypes.c_int(-1)
            rc = cu.cuCtxGetCurrent(ctypes.byref(ctx))
            rc2 = cu.cuCtxGetDevice(ctypes.byref(dev)) if rc == 0 and ctx.value else -1
        if rc != 0 or not ctx.value or rc2 != 0:
            raise FormhpTransportUnavailable(f"no current CUDA context for {self.device} (cuCtxGetCurrent {rc}, cuCtxGetDevice {rc2})")
        if self.device.index is not None and dev.value != self.device.index:
            raise FormhpTransportUnavailable(f"the current context is device {dev.value}, the peer runs on {self.device}")
        self.ctx = int(ctx.value)
        self.stream_obj = stream
        self.stream = int(stream.cuda_stream)
        self._arm_ev = torch.cuda.Event(blocking=True)  # formhp-idleloop-1112: after the bounded spin the engine sleeps in cuEventSynchronize on the arm event (no nap loop)
        self._body_ev = torch.cuda.Event(blocking=True)  # the engine sleeps in cuEventSynchronize on the body
        self._order_ev = torch.cuda.Event()
        with torch.cuda.stream(stream):
            self._arm_ev.record()
            self._body_ev.record()
        self._order_ev.record(torch.cuda.current_stream(self.device))
        torch.cuda.synchronize(self.device)
        self.arm_event, self.body_event = int(self._arm_ev.cuda_event), int(self._body_ev.cuda_event)
        self.order_event = int(self._order_ev.cuda_event)

    def order(self) -> None:
        """Everything Python enqueued on its stream before this round (tier-map edits of a control record, the trace zeroing) is ordered
        before the engine's copies and launches (cuStreamWaitEvent on this event at the command's start)."""
        self._order_ev.record(torch.cuda.current_stream(self.device))

    def exec_handles(self, arm_graph: Any, body_graph: Any) -> Tuple[int, int]:
        return _graph_exec(arm_graph), _graph_exec(body_graph)

    def take_failed(self) -> Optional[BaseException]:
        return None

    def close(self) -> None:
        pass


_CTX_T = ctypes.CFUNCTYPE(ctypes.c_int, vp)
_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int, vp, vp)
_EVENT_T = ctypes.CFUNCTYPE(ctypes.c_int, vp)
_WAITEV_T = ctypes.CFUNCTYPE(ctypes.c_int, vp, vp, ctypes.c_uint)
_HTOD_T = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_ulonglong, vp, ctypes.c_size_t, vp)


class HostSimDriver:
    """CPU stand-in of the driver for the C++ loop (CPU tests): ONE in-order stream thread; a 'graph exec' is a registered program run
    eagerly on it (the host simulation of the kernels blocks in its spins like the device), an event is set behind the work recorded
    before it, a copy reads its pinned source when the stream reaches it (cuMemcpyHtoDAsync semantics)."""

    NOT_READY = 600

    def __init__(self):
        self._q: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._execs: Dict[int, Callable[[], None]] = {}
        self._events: Dict[int, threading.Event] = {1: threading.Event(), 2: threading.Event()}
        self._failed: List[BaseException] = []
        self._lock = threading.Lock()
        self.launches: List[int] = []
        self.ctx, self.stream, self.order_event = None, 1, None
        self.arm_event, self.body_event = 1, 2
        self._cbs = (_CTX_T(lambda ctx: 0), _LAUNCH_T(self._launch), _LAUNCH_T(self._record), _EVENT_T(self._query), _EVENT_T(self._sync),
                     _WAITEV_T(lambda s, e, f: 0), _HTOD_T(self._htod))
        self.ops = LoopOpsC(*[ctypes.cast(cb, vp).value for cb in self._cbs], self.NOT_READY, 0)
        self._th = threading.Thread(target=self._loop, name="formhp-peerloop-simstream", daemon=True)
        self._th.start()

    def register(self, fn: Callable[[], None]) -> int:
        with self._lock:
            h = len(self._execs) + 101
            self._execs[h] = fn
        return h

    def exec_handles(self, arm_fn: Callable[[], None], body_fn: Callable[[], None]) -> Tuple[int, int]:
        return self.register(arm_fn), self.register(body_fn)

    def _launch(self, ex: Any, _s: Any) -> int:
        fn = self._execs.get(int(ex or 0))
        if fn is None:
            return 400  # CUDA_ERROR_INVALID_HANDLE
        self.launches.append(int(ex))
        self._q.put(("run", fn))
        return 0

    def _record(self, ev: Any, _s: Any) -> int:
        e = self._events.get(int(ev or 0))
        if e is None:
            return 400
        e.clear()
        self._q.put(("set", e))
        return 0

    def _query(self, ev: Any) -> int:
        e = self._events.get(int(ev or 0))
        return 400 if e is None else (0 if e.is_set() else self.NOT_READY)

    def _sync(self, ev: Any) -> int:
        e = self._events.get(int(ev or 0))
        if e is None:
            return 400
        e.wait()
        return 0

    def _htod(self, dst: int, src: Any, n: int, _s: Any) -> int:
        self._q.put(("copy", int(dst), int(src or 0), int(n)))
        return 0

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                if item[0] == "run":
                    item[1]()
                elif item[0] == "set":
                    item[1].set()
                else:
                    ctypes.memmove(item[1], item[2], item[3])
            except BaseException as exc:  # noqa: BLE001 -- re-raised on the driver thread after the round
                with self._lock:
                    self._failed.append(exc)

    def order(self) -> None:
        pass  # one stream, CPU tensors: Python's own work is done when it submits

    def take_failed(self) -> Optional[BaseException]:
        with self._lock:
            f, self._failed = self._failed, []
        return f[0] if f else None

    def close(self) -> None:
        self._q.put(None)


class PeerLoopCpp:
    """The engine of one peer (``formhp_peer_loop_create``) + the driver it calls; ``wait`` sleeps in C++ with the GIL released."""

    def __init__(self, lib: Any, driver: Any, cfg: LoopCfgC):
        self.lib, self.driver, self.cfg = lib, driver, cfg
        err = ctypes.create_string_buffer(256)
        self.h = lib.formhp_peer_loop_create(ctypes.byref(cfg), ctypes.byref(driver.ops), err, 256)
        if not self.h:
            raise FormhpTransportUnavailable(f"formhp_peer_loop_create refused: {err.value.decode(errors='replace')}")
        self._res = LoopResultC()

    def set_graph(self, rows: int, arm_exec: int, body_exec: int) -> None:
        rc = self.lib.formhp_peer_loop_set_graph(self.h, int(rows), int(arm_exec), int(body_exec))
        if rc != 0:
            raise FormhpTransportUnavailable(f"formhp_peer_loop_set_graph(rows {rows}) returned {rc}")

    def set_plain(self, rows: int, body_exec: Optional[int]) -> None:
        rc = self.lib.formhp_peer_loop_set_plain(self.h, int(rows), body_exec)
        if rc != 0:
            raise FormhpTransportUnavailable(f"formhp_peer_loop_set_plain(rows {rows}) returned {rc}")

    def set_board(self, ring: Any, tables: Any, me: int) -> None:
        """The host's announcements (int64 [n]) and its two owner tables (int8 [2, ...]), host memory that stays where it is."""
        if str(ring.dtype) != "int64" or str(tables.dtype) != "int8" or tables.shape[0] != 2 or not (ring.flags.c_contiguous and tables.flags.c_contiguous):
            raise FormhpTransportUnavailable(f"the board's words are {ring.dtype} {ring.shape} and {tables.dtype} {tables.shape}")
        rc = self.lib.formhp_peer_loop_set_board(self.h, ring.ctypes.data, len(ring), tables.ctypes.data, int(tables[0].size), int(me))
        if rc != 0:
            raise FormhpTransportUnavailable(f"formhp_peer_loop_set_board returned {rc}")

    def order(self) -> None:
        self.driver.order()

    def submit(self, round_no: int, rows: int, arm: Tuple[int, int, int]) -> int:
        return int(self.lib.formhp_peer_loop_submit(self.h, int(round_no), int(rows), int(arm[0]), int(arm[1]), int(arm[2])))

    def wait(self, timeout_s: float) -> Optional[LoopResultC]:
        if self.lib.formhp_peer_loop_wait(self.h, max(0, int(timeout_s * 1e9)), ctypes.byref(self._res)) != 1:
            return None
        out = LoopResultC()
        ctypes.memmove(ctypes.byref(out), ctypes.byref(self._res), ctypes.sizeof(LoopResultC))
        return out

    def stats(self) -> Dict[str, int]:
        buf = (u64 * len(LOOP_STATS))()
        n = self.lib.formhp_peer_loop_stats(self.h, buf, len(LOOP_STATS))
        return {LOOP_STATS[i]: int(buf[i]) for i in range(n)}

    def take_failed(self) -> Optional[BaseException]:
        return self.driver.take_failed()

    def close(self) -> None:
        if self.h:
            self.lib.formhp_peer_loop_destroy(self.h)
            self.h = None
        self.driver.close()


def loop_spin_cfg() -> Dict[str, Any]:
    """``FLLIPER_FORMHP_PEER_LOOP_SPIN_US`` (200: the BOUNDED hot spin on the started word after an arm; then the engine sleeps in one blocking cuEventSynchronize on the arm
    event -- formhp-idleloop-1112 removed the nap loop and its ``_NAP_US`` / ``_NAP_MAX_US`` / ``_NAP_GROW_MS``), ``_CPUS`` (cpulist; "" = unpinned)."""
    def num(name: str, default: float) -> float:
        try:
            return float(_env(name, str(default)))
        except ValueError:
            return float(default)

    cpus: List[int] = []
    raw = _env("FLLIPER_FORMHP_PEER_LOOP_CPUS", "").strip()
    if raw:
        from flliper.srt.layers.moe.formhp_cpu_tier import _parse_cpulist

        cpus = list(_parse_cpulist(raw))[:LOOP_MAX_CPUS]
    return {"spin_ns": int(max(0.0, num("FLLIPER_FORMHP_PEER_LOOP_SPIN_US", 200)) * 1e3), "cpus": cpus}


# ---------------------------------------------------------------------------------------------------------------------------
# the per-round program
# ---------------------------------------------------------------------------------------------------------------------------
class PeerRoundProgram:
    """One round of the peer at a fixed row count: ``L`` x (wait kernel, classify, masked weights, tier experts, put kernel) + the round's
    accumulator reset and snapshot copy. No method reads a device value, branches on one or synchronises: this is what gets captured;
    eagerly (CPU tests) the same code runs as is."""

    def __init__(self, gr: "FormhpPeerGraphRuntime", rows: int, *, ram: bool = True):
        self.gr = gr
        self.rows = int(rows)
        self.ram = bool(ram)       # False (FORMHP-PLAIN-ROUND): without the steps for experts in host RAM, for the rounds that have none for this card
        self.h = gr.h_buf[: self.rows]
        self.ids = gr.ids_buf[: self.rows]
        self.w = gr.w_buf[: self.rows]
        self.zeros = torch.zeros_like(self.w)
        wb = getattr(gr, "wts_buf", None)  # formhp-peerchain-1029 (FORMHP-PEERCLS): the folded wait's masked weights
        self.wts = wb[: self.rows] if wb is not None else None
        # formhp-zc3bf16-1027: the fp32 scratch of the zc share when the partial is bf16 (see run)
        acc = getattr(gr, "zc_acc_buf", None)
        self.zc_acc = acc[: self.rows] if acc is not None else None
        self.op = "idle"

    def run(self) -> None:
        gr = self.gr
        rt, kern = gr.peer, gr.kernels
        R, H, L = self.rows, gr.hidden, gr.layers
        zc = gr.zc if self.ram else None
        # formhp-pkge-1027: the arm wait sits in the round graph only without the C++ loop (a stand-in runtime: its prearm_capable)
        arm_in_body = getattr(gr, "arm_in_body", None)
        if arm_in_body is None:
            arm_in_body = bool(getattr(gr, "prearm_capable", False))
        self.op = "reset"
        gr.reset_stats()
        split = self._split(gr)
        # formhp-peerchain-1029 (FORMHP-PEERCLS): classify + weight mask inside the wait kernel (fixed at capture; the arm wait of layer 0
        # without the C++ loop keeps the separate classify)
        fold = bool(getattr(gr, "cls_fold", False)) and self.wts is not None
        n_lanes = R * int(self.ids.shape[1]) if self.ids.dim() == 2 else 0
        for layer in range(L):
            self.op = f"wait[{layer}]"
            folded = fold and not (layer == 0 and arm_in_body)
            if layer == 0 and arm_in_body:  # formhp-peerpipe-1026: the graph can be launched before the request exists
                kern.arm_wait(0, self.h, self.ids, self.w, gr.arm, gr.started_dev)
            elif folded:
                kern.wait_cls(layer, self.h, self.ids, self.w, gr.cls_c)
            else:
                kern.wait(layer, self.h, self.ids, self.w)
            self.op = f"classify[{layer}]"
            if folded:
                by_tier = gr.ws.by_tier[: gr.ws.n_tiers * n_lanes].view(gr.ws.n_tiers, *self.ids.shape)   # LA12g A3: the workspace's lanes (4 for a 3080 seat, as before)
                slots = by_tier[rt.my_tier]
            elif zc is not None:  # formhp-zc3-1027: the CPU lane too (one launch either way)
                by_tier = gr.classify_all(layer, self.ids)
                slots = by_tier[rt.my_tier]
            else:
                slots = gr.classify(layer, self.ids)
            stamped = split is not None and split.stamped(layer)
            if stamped:  # formhp-peerchain-1029 (FORMHP-PEERGRAPH split): after classify
                split.stamp(layer, _ps.CLS)
            self.op = f"experts[{layer}]"
            wts = self.wts if folded else torch.where(slots >= 0, self.w, self.zeros)
            if stamped:  # after the weight mask; MOE-LEAN stamps its stages inside the call
                split.stamp(layer, _ps.WHERE)
            if gr.src_bf16:  # formhp-peerrtt-1026 G: the Marlin output as is (no widening kernel); the put kernel reads bf16 (ep.src_bf16)
                # formhp-moewin-1029 (FORMHP-MOE-LEAN): wts is masked right above, so the lean chain may serve the call (bit-identical)
                # v100-1223: a pass that sums in FP32 hands its sums over as they are where the put kernel reads either (it rounds them once on the way out), without a rounding start of its own
                own = getattr(rt.experts, "call_own_masked", None) if getattr(kern, "puts_both", False) and _peer_own_precision_enabled() else None
                call = own or getattr(rt.experts, "call_bf16_masked", None) or rt.experts.call_bf16
                with _lean_stamps(split.hook(layer) if stamped else None), _xp_decode_scope():
                    part = call(layer, self.h, slots, wts)
                if part.dtype not in ((torch.bfloat16, torch.float32) if own else (torch.bfloat16,)) or tuple(part.shape) != (R, H):
                    raise FormhpForwardError(f"peer device window tier {TIER_NAME[rt.my_tier]}: expert pass returned {part.dtype} "
                                             f"{tuple(part.shape)}, expected bfloat16{' or float32' if own else ''} {(R, H)}")
            else:
                with _lean_stamps(split.hook(layer) if stamped else None), _xp_decode_scope():
                    part = rt.experts(layer, self.h, slots, wts)
                _check_partial(part, R, H, f"peer device window tier {TIER_NAME[rt.my_tier]}")
            part = part.contiguous()
            if zc is not None:
                # formhp-zc3-1027: this card's share of the CPU tier (rows the host's announced owner table gives it, zero-copy from the
                # shared arena) added INTO the partial -- it rides the normal put back; a round not announced adds nothing
                self.op = f"zc[{layer}]"
                if part.dtype == torch.float32:
                    zc.layer(layer, self.h, by_tier[TIER_CPU], self.w, part, gr.round_word)
                else:
                    # formhp-zc3bf16-1027: the zc add kernel writes fp32 [T, H]; with peerrtt G the partial is bf16 (half the bytes) --
                    # formb110: the fp32 add ran past the bf16 partial into ids_buf, both 3080s raised "router id(s) outside
                    # 0..511" at their first zc round. The share is added in an fp32 scratch, then once into the bf16 partial.
                    if bool(getattr(zc, "fold_ok", False)) and part.is_contiguous():
                        # formhp-d2d-1029 (FORMHP-ZC-FOLD): zero_ + combine + add_ as ONE kernel into the bf16 partial (bit-identical,
                        # fold_selftest on this card before the capture); formb194 split_tail 15-18 us a layer, owned or not
                        zc.layer_bf16(layer, self.h, by_tier[TIER_CPU], self.w, part, gr.round_word)
                    else:
                        acc = self.zc_acc
                        acc.zero_()
                        zc.layer(layer, self.h, by_tier[TIER_CPU], self.w, acc, gr.round_word)
                        part.add_(acc)
            self.op = f"put[{layer}]"
            kern.put(layer, part)
            if getattr(gr, "count", None) is not None:      # FORMHP-ROUND-TALLY: behind the answer
                gr.count_layer(layer, slots, self.w, zc)
        self.op = "snapshot"
        gr.snapshot()
        self.op = "idle"

    @staticmethod
    def _split(gr: "FormhpPeerGraphRuntime") -> Optional["_ps.PeerSplit"]:
        """formhp-peerchain-1029: the clock's peer-split table when this run installs stamps (a capture on a card, always on the CPU), else
        None. Decided once per run: the eager DRY warm-up -- which also runs MOE-LEAN's boot self-test with its own captured graphs --
        stamps nothing."""
        clk = getattr(gr, "clock", None)
        sp = getattr(clk, "split", None) if clk is not None else None
        if sp is None:
            return None
        try:
            return sp if sp.active() else None
        except Exception:  # noqa: BLE001 -- an instrument never breaks a round
            return None


class PeerArmProgram:
    """formhp-pkge-1027: the ARM graph of the C++ loop at a fixed row count -- layer 0's pre-armable wait (idle spin, soft declines rows /
    chunks / ctrl, started word on a pass, the request copied into the static buffers) and the d_state snapshot, nothing else. The C++ loop
    launches the body graph (``PeerRoundProgram`` with the plain wait at layer 0, which re-reads the same unconsumed request) behind it the
    moment the started word reads round + 1; a decline ends here, with no other layer queued behind it."""

    def __init__(self, gr: "FormhpPeerGraphRuntime", rows: int):
        self.gr = gr
        self.rows = int(rows)
        self.h = gr.h_buf[: self.rows]
        self.ids = gr.ids_buf[: self.rows]
        self.w = gr.w_buf[: self.rows]
        self.op = "idle"

    def run(self) -> None:
        gr = self.gr
        self.op = "arm_wait"
        # nemochonk-1219 (m1x): this arm is its graph's ONLY wait -- the node behind it is the layer-0 node of the next launch (the engine's re-arm with the header's
        # rows, the classic arm, the body's plain wait), so the kernel must not lower a standing request for a 'next layer' (see formhp_peerwait_drain_next, `solo`)
        with memop_arm_solo(gr.kernels):
            gr.kernels.arm_wait(0, self.h, self.ids, self.w, gr.arm, gr.started_dev)
        self.op = "snapshot"
        gr.snapshot()
        self.op = "idle"


# ---------------------------------------------------------------------------------------------------------------------------
# instrument
# ---------------------------------------------------------------------------------------------------------------------------
def _med_max(xs: Sequence[float], fmt: str = "{:.1f}") -> str:
    if not xs:
        return "-"
    s = sorted(xs)
    return (fmt + "/" + fmt).format(s[len(s) // 2], s[-1])


def _readback_fields(word: int) -> str:
    """formhp-d2d-1029 (Q1 SOLL 3): the endpoint's ``readback`` bit word as named fields (readback / fence_once / ...)."""
    from flliper.srt.layers.moe.formhp_graph_ops import readback_fields

    return readback_fields(int(word))


def peer_segments(trace: Any, layers: int) -> Optional[Dict[str, List[float]]]:
    """Per-layer terms (us) of one sampled round from the peer kernels' stamps, or None when the sample is not one complete ordered round
    (a zero stamp, a stamp running backwards). ``turn`` = wait OK -> partial flag (the peer's own work), ``compute`` = copy end -> put
    start (classify + masked weights + Marlin), ``put`` = put kernel, ``copy`` = wait OK -> copy end, ``host_turn`` = partial flag of layer
    l-1 -> request seen at layer l (the host's side), ``wait`` = wait kernel spin."""
    T = trace.tolist() if hasattr(trace, "tolist") else trace
    if len(T) < layers or layers <= 0:
        return None
    out: Dict[str, List[float]] = {k: [] for k in ("turn", "compute", "put", "copy", "host_turn", "wait", "hdr", "payload", "readback")}
    prev_flag: Optional[int] = None
    for l in range(layers):
        t = [int(T[l][i]) for i in range(5)]
        we, wo, ce, se, rs = t[T_WAIT_ENTER], t[T_WAIT_OK], t[T_COPY_END], t[T_STORE_ENTER], t[T_REQ_STORED]
        if min(we, wo, ce, se, rs) <= 0 or not (we <= wo <= ce <= se <= rs):
            return None
        if prev_flag is not None:
            if wo < prev_flag:
                return None
            out["host_turn"].append((wo - prev_flag) / 1e3)
        out["turn"].append((rs - wo) / 1e3)
        out["compute"].append((se - ce) / 1e3)
        out["put"].append((rs - se) / 1e3)
        out["copy"].append((ce - wo) / 1e3)
        out["wait"].append((wo - we) / 1e3)
        # formhp-peerrtt-1026 (F): the finer stamps are optional (0 = an older library / an aborted layer): a term is kept only when ordered.
        row = T[l]
        fs, fe = (int(row[T_FLAG_SEEN]), int(row[T_FENCED])) if len(row) > T_FENCED else (0, 0)
        if fs > 0 and we <= fs <= wo:
            out["hdr"].append((wo - fs) / 1e3)  # request flag seen -> header checked (the one 16 B read)
        if fe > 0 and se <= fe <= rs:
            out["payload"].append((fe - se) / 1e3)  # put kernel: header + payload stores + system fence
            # FENCED -> REQ_STORED: the non-posted read-back (one PCIe round trip) + the flag store -- WITHOUT the read-back (formhp-d2d-1029
            # FLLIPER_FORMHP_KERNEL_NO_READBACK, the line's readback_on=0) only the flag store: the field keeps its name for the parsers
            out["readback"].append((rs - fe) / 1e3)
        prev_flag = rs
    out["span"] = [(int(T[layers - 1][T_REQ_STORED]) - int(T[0][T_WAIT_OK])) / 1e6]
    return out


def roundclock_terms(seg: Dict[str, List[float]]) -> Dict[str, float]:
    """formhp-roundclock-1107 (B): one sampled round's FORMHP-PEER-ROUNDCLOCK sums (ms) from :func:`peer_segments` (us per layer; span ms)
    -- the same arithmetic as ``formhp_peer_roundclock.trace_terms`` on the raw trace (the test compares both)."""
    w = seg.get("wait") or []
    return {"wait": sum(w[1:]) / 1e3, "idle": (w[0] / 1e3) if w else 0.0, "compute": sum(seg.get("compute") or []) / 1e3,
            "put": sum(seg.get("put") or []) / 1e3, "span": float((seg.get("span") or [0.0])[0])}


class PeerGraphClock:
    """FORMHP-PEERGRAPH: every ``every``-th round the trace table is zeroed before the replay and copied once after the round's event
    (the driver waits for that event anyway: one 3 KiB copy, no extra sync on the other rounds); one line per ``per_line`` samples."""

    #: formhp-d2d-1029 (Q1 SOLL 3): 1 / 0 = this peer's partial put reads back before its flag (set by the runtime from its endpoint); the
    #: line's readback_us is the read-back + flag store with 1, the flag store alone with 0
    readback_on: Any = "?"

    def __init__(self, layers: int, device: Any, *, rank: int, seat: int, every: int = 16, per_line: int = 8,
                 emit: Optional[Callable[[str], None]] = None, split: Optional["_ps.PeerSplit"] = None):
        self.layers, self.rank, self.seat = int(layers), int(rank), int(seat)
        #: formhp-peerchain-1029 (formhp_peersplit.py): the per-kernel stamp table of the round graph, or None (the line without split_*)
        self.split = split
        self.every, self.per_line = max(1, int(every)), max(1, int(per_line))
        self.device = torch.device(device)
        self.trace = torch.zeros((self.layers, TRACE_STRIDE), dtype=torch.int64, device=self.device)
        self.emit = emit if emit is not None else logger.info
        self.rounds = 0
        #: LA13A: the OWNER COUNTER of this rank -- every round it served and the rows
        #: it computed experts for; ``topk`` (set by the runtime from the exchange geometry) x ``layers`` = the expert lookups of one row. On the FORMHP-PEERGRAPH line as
        #: ``rows_served`` / ``expert_lookups`` / ``lookups_per_round`` -- a rank that is only BOOKED shows 0 there.
        self.rows_served = 0
        self.rounds_served = 0
        self.topk = 0
        self.invalid = 0
        self._sampling = False
        self._round_no: Optional[int] = None
        self._drains: List[float] = []  # formhp-peerrtt-1027: drain ms of the sampled DECLINED armed rounds, emitted with the next line
        self._decline_samples = 0
        self.arm_skipped = 0
        self.ctrl_rate = 0.0
        # formhp-pkge-1027: which round driver serves ("py" / "cpp") and the C++ engine's counters (set by the runtime before ``after``)
        self.loop_name = "py"
        self.loop_stats: Dict[str, int] = {}
        self._recs: List[Dict[str, Any]] = []
        self.lines_written = 0
        # formhp-decodeutil-1026: FORMHP-CARDLOAD of this peer card (round start -> next round start = the window period)
        from flliper.srt.formhp_graphclock import _cardload_on

        #: CARDLOAD lines go to the log, not through ``emit`` (the PEERGRAPH line consumer)
        self.cardload_emit: Callable[[str], None] = logger.info
        self._period = None
        if _cardload_on():
            from flliper.srt.formhp_cardload import PeriodMeter

            self._period = PeriodMeter()
        #: nemochonk-1223 (formhp_peer_turn): this card's own time of every window of a sampled round, handed to the host's clock
        self.turns = _peer_turn.Writer(self.seat, self.every) if self.device.type == "cuda" else None
        # formhp-peerskew-1104: FORMHP-PEERSKEW (formhp_peerskew.py) -- this card's OWN per-layer compute med/p90 over a window (the
        # host's rank=0 PEERSKEW line carries the two partners against each other; this is the peer-clock twin). Pure aggregation of
        # the PEERGRAPH compute vector, no stamp, no sync. Logs its own line like CARDLOAD.
        from flliper.srt.formhp_peerskew import skewvec_from_env

        self._skewvec = skewvec_from_env(layers=self.layers, rank=int(rank), seat=int(seat))
        self.skew_emit: Callable[[str], None] = logger.info
        if self._skewvec is not None:
            self._skewvec.emit = lambda s: self.skew_emit(s)
        # formhp-roundclock-1107 (B): FORMHP-PEER-ROUNDCLOCK -- the same line the V100 peer writes (formhp_peer_roundclock.py): wall per
        # round from ``after`` (every round), wait / idle / compute / put from this clock's own sampled trace (no new stamp, no sync)
        self.rclk = None
        try:
            from flliper.srt.layers.moe import formhp_peer_roundclock as _rc

            _dn = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else ""
            self.rclk = _rc.from_env(rank=int(rank), seat=int(seat), kind=_rc.card_kind(_dn), kernel="marlin", layers=self.layers,
                                     emit=lambda s: self.rclk_emit(s))
            if self.rclk is not None:
                logger.info(self.rclk.on_line("3080 peer graph loop: PEERGRAPH wall per round, the sampled PEERGRAPH trace"))
        except Exception:  # noqa: BLE001 -- an instrument never breaks construction
            self.rclk = None
        self.rclk_emit: Callable[[str], None] = logger.info

    @property
    def ptr(self) -> int:
        return int(self.trace.data_ptr())

    def before(self, round_no: Optional[int] = None) -> None:
        """Start of one round ATTEMPT. formhp-peerrtt-1027: sampled by the PROTOCOL round number (``round_no``, the same on the host and on
        both peers, the host's GRAPHCLOCK samples by it too), so a host line and a peer line describe the same rounds and can be joined
        (``sample_rounds=``). Before, the peers sampled their own attempt counter -- which counts every declined armed attempt too -- and
        the host its replay counter: different rounds (and a peer parity bias towards the classic relaunches), which made the two frames
        disagree by ~4 ms per window for no reason but the sampling. ``None`` = the attempt counter (tests / old callers)."""
        if self._period is not None:
            self._period.note()
        try:  # formhp-peerbusy-1102: the peer card's busy time (round starts <= 2 s apart) for the ledger's step-down rule
            from flliper.srt import formhp_vram_ledger as _fvl_b

            _fvl_b.note_load()
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        self.rounds += 1
        self._round_no = None if round_no is None else int(round_no)
        key = self.rounds if round_no is None else int(round_no)
        self._sampling = key % self.every == 0
        if self._sampling:
            self.trace.zero_()
            if self.split is not None:
                self.split.trace.zero_()

    #: v100-1224: which recording the sampled rounds of the next line replayed ("one" | "chain"), "" = there is only one
    recording = ""

    def other_recording(self, name: str) -> None:
        """The rounds from here on replay the other recording: a line holds rounds of one of them only."""
        self.recording, self._recs, self._sampling = str(name), [], False

    def after_decline(self, name: str) -> None:
        """An armed attempt that declined softly (ctrl / rows / chunks): when it was a sampled one, its DRAIN -- layer 0's wait stamp to the
        last layer's wait stamp, i.e. how long the declined graph kept the card busy before the classic relaunch could queue (a lower bound: the
        last layer's own classify / Marlin nodes come after its stamp) -- is kept for the next line (``ctrl_drain_ms``). Every wait kernel stamps
        WAIT_OK after its abort check, so every layer of the drain has one."""
        if not self._sampling:
            return
        self._sampling = False
        try:
            T = self.trace.cpu().tolist()
        except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
            return
        first, last = int(T[0][T_WAIT_OK]), int(T[self.layers - 1][T_WAIT_OK])  # layer 0: the moment the armed wait declined
        if first > 0 and last >= first:
            self._drains.append((last - first) / 1e6)
        self._decline_samples += 1

    def expert_lookups(self) -> int:
        """Expert lookups this rank served so far: rows x top-k x layers (every served row looks up its top-k experts in every layer of the round)."""
        return int(self.rows_served) * int(self.topk) * int(self.layers)

    def owner_fields(self) -> str:
        """``rows_served=.. expert_lookups=.. lookups_per_round=..`` (LA13A owner counter): 0 lookups after served rounds = the rank answered rounds but computed no experts."""
        n = int(self.rounds_served)
        return (f"rows_served={int(self.rows_served)} served_rounds={n} expert_lookups={self.expert_lookups()} "
                f"lookups_per_round={(self.expert_lookups() / n) if n else 0.0:.1f}")

    def after(self, *, rows: int, wall_s: float, arm_s: float, replays: int, eager_rounds: int, prearmed: int = 0,
              soft: Optional[Dict[str, int]] = None, handoff_us: Optional[float] = None,
              lead_ms: Optional[float] = None) -> Optional[str]:
        self._prearmed, self._soft = int(prearmed), dict(soft or {})
        self.rows_served += max(0, int(rows or 0))
        self.rounds_served += 1
        rc = self.rclk
        if rc is not None:  # formhp-roundclock-1107 (B): every round, two appends
            try:
                rc.note_round(rows, wall_s * 1e3)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                pass
        if not self._sampling:
            return None
        from flliper.srt.layers.moe import formhp_seat_rows as _seatrows

        _seatrows.partner_tick()  # qwen-v100-1223 (FORMHP-SEATROWS): the switch for the way there, followed while the card serves
        from flliper.srt.pdflip import gc_instrument as _gci

        _gci.round_tick()  # FORMHP-GC-QUIET: the pass under load, when there is work all the time
        from flliper.srt.layers.moe import formhp_arrived as _arrived

        _arrived.partner_tick()  # FORMHP-ARRIVED: its switch, and what the card counted
        tr = self.trace.cpu()
        seg = peer_segments(tr, self.layers)
        if seg is None:
            self.invalid += 1
            if rc is not None:
                rc.trace_invalid += 1
            return None
        if rc is not None:
            try:
                rc.note_terms(roundclock_terms(seg))
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                pass
        if self.split is not None:  # formhp-peerchain-1029: the per-kernel split of the same sampled round
            try:
                seg["split"] = _ps.peersplit_from_trace(tr, self.split.trace.cpu(), self.layers, sorted(self.split.layer_set),
                                                        t_copy_end=T_COPY_END, t_store_enter=T_STORE_ENTER)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                seg["split"] = None
        seg.update(rows=rows, wall=wall_s * 1e3, arm=arm_s * 1e6, replays=replays, eager=eager_rounds, rno=self._round_no)
        if self.turns is not None:
            try:
                self.turns.put(self._round_no, seg["turn"])
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                self.turns = None
        # formhp-pkge-1027: the C++ hand-off (started word seen -> body graph launched) and the arm lead (arm launched -> request seen)
        seg["handoff"] = [] if handoff_us is None else [float(handoff_us)]
        seg["lead"] = [] if lead_ms is None else [float(lead_ms)]
        self._recs.append(seg)
        if len(self._recs) < self.per_line:
            return None
        recs, self._recs = self._recs, []
        flat = lambda k: [v for r in recs for v in r[k]]  # noqa: E731
        line = (
            f"FORMHP-PEERGRAPH rank={self.rank} seat={self.seat} rounds={self.rounds} replays={recs[-1]['replays']} "
            f"eager_rounds={recs[-1]['eager']} samples={len(recs)} invalid={self.invalid} rows={recs[-1]['rows']} "
            f"wall_ms={_med_max([r['wall'] for r in recs], '{:.2f}')} span_ms={_med_max(flat('span'), '{:.2f}')} "
            f"turn_layer_us={_med_max(flat('turn'))} compute_layer_us={_med_max(flat('compute'))} put_us={_med_max(flat('put'))} "
            f"copy_us={_med_max(flat('copy'))} host_turn_us={_med_max(flat('host_turn'))} wait_layer_us={_med_max(flat('wait'))} "
            f"arm_us={_med_max([r['arm'] for r in recs])} hdr_us={_med_max(flat('hdr'))} payload_us={_med_max(flat('payload'))} "
            f"readback_us={_med_max(flat('readback'))} readback_on={self.readback_on} prearmed={getattr(self, '_prearmed', 0)} "
            f"soft_declines={','.join(f'{k}:{v}' for k, v in sorted(getattr(self, '_soft', {}).items())) or '-'} "
            f"arm_skipped={self.arm_skipped} ctrl_rate={self.ctrl_rate:.2f} ack_busy={getattr(self, 'ack_busy', 0)} blind={'/'.join(str(int(x)) for x in getattr(self, 'blind_polls', (0, 0, 0)))} "
            f"held={'/'.join(str(int(x)) for x in getattr(self, 'held', (0, 0, 0)))} "
            f"ctrl_drain_ms={_med_max(self._drains, '{:.2f}')} drain_n={len(self._drains)} "
            f"sample_rounds={','.join(str(r['rno']) for r in recs if r.get('rno') is not None) or '-'} "
            f"loop={self.loop_name} handoff_us={_med_max(flat('handoff'))} lead_ms={_med_max(flat('lead'), '{:.2f}')} "
            f"loop_fast={self.loop_stats.get('fast', 0)} loop_late={self.loop_stats.get('late', 0)} "
            f"loop_fix={self.loop_stats.get('fixes', 0)} loop_blocks={self.loop_stats.get('blocks', 0)} loop_plain={self.loop_stats.get('plain', 0)} "
            f"{self.owner_fields()}" + (f" recording={self.recording}" if self.recording else "")
        )
        if self.split is not None:
            try:
                line += " " + _ps.split_fields([r.get("split") for r in recs], self.split)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                pass
        self._drains = []
        self.lines_written += 1
        self.emit(line)
        try:  # formhp-p3-1107: FEATURE-EFFECT p3-peer-chain (the partner's turn per layer against the Soll)
            from flliper.srt import formhp_p3_effect as _p3fx

            _ts = sorted(flat("turn"))
            _p3fx.note_peergraph(int(recs[-1]["rows"]), float(_ts[len(_ts) // 2]) if _ts else None)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
            pass
        try:  # formhp-zcpeer-1027: the measured compute per layer onto the zc board (the host's ZC plan base)
            from flliper.srt.layers.moe.formhp_zc import publish_peer_compute

            cs = sorted(flat("compute"))
            publish_peer_compute(self.seat, float(cs[len(cs) // 2]) if cs else None)
            from flliper.srt.layers.moe.formhp_ram_share import note_own   # nemochonk-422b-1225: the first table of FORMHP-RAM-SHARE

            ts = sorted(flat("turn"))
            note_own(self.seat, float(ts[len(ts) // 2]) if ts else None)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
            pass
        if self._period is not None:
            try:
                self._write_cardload(recs, flat)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                pass
        if self._skewvec is not None:  # formhp-peerskew-1104: this card's own per-layer compute med/p90, its own line every N PEERGRAPH
            try:
                self._skewvec.feed(recs, "compute")
                self._skewvec.note_line()
            except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                pass
        return line

    def _write_cardload(self, recs, flat) -> Optional[str]:
        from flliper.srt.formhp_cardload import format_line, peer_load

        med = lambda xs: float(sorted(xs)[len(xs) // 2]) if xs else None  # noqa: E731
        pg = {"wall_ms": med([r["wall"] for r in recs]), "compute_layer_us": med(flat("compute")), "copy_us": med(flat("copy")),
              "put_us": med(flat("put")), "wait_layer_us": med(flat("wait")), "turn_layer_us": med(flat("turn")),
              "rows": recs[-1]["rows"]}
        load = peer_load(pg, self._period.take(), self.layers)
        if load is None:
            return None
        line = format_line(f"peer{self.seat + 1}", self.rank, load)
        self.cardload_emit(line)
        try:  # formhp-vramledger-1029: the peer card's runtime watch (peak-aware, throttled inside)
            from flliper.srt import formhp_vram_ledger as _fvl

            _fvl.watch("serve")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        now = time.monotonic()
        if now - float(getattr(self, "_vram_said", -1e18)) >= 30.0:  # formhp-peerpost-1028: the post's runtime witness
            self._vram_said = now
            try:
                from flliper.srt.formhp_cardload import vram_line

                dev = getattr(self, "device", None)
                free, total = torch.cuda.mem_get_info(dev)
                mib = float(1 << 20)
                self.cardload_emit(vram_line(f"peer{self.seat + 1}", self.rank, free_mib=free / mib, total_mib=total / mib,
                                             allocated_mib=torch.cuda.memory_allocated(dev) / mib,
                                             reserved_mib=torch.cuda.memory_reserved(dev) / mib,
                                             max_reserved_mib=torch.cuda.max_memory_reserved(dev) / mib))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        return line


def capture_trim_on() -> bool:
    """formhp-peercache-1028 ``FLLIPER_FORMHP_PEER_CAPTURE_TRIM`` (default on): after the peer graph capture the eager warm-ups'
    blocks go back to the driver (``torch.cuda.empty_cache``; the graphs' shared private pool stays). formb171
    (8dbf436b00, boot_..._1028_231156) FORMHP-PEER-VRAM: allocated 17512 / 17515 MiB (experts 17231 -> ~281 non-expert) but
    reserved 18422 / 18376 -- 910 / 861 MiB reserved-but-free against 309 / 288 at FORMHP-LOAD-LEDGER, grown over
    the capture (13 row counts up to 48 rows, one eager warm-up each) and no peer site ever gave it back: the
    unbooked peer post (formb170g: 656 / 694 MiB idle free against ~1067 planned). 0 = keep the cache (the old form)."""
    return os.environ.get("FLLIPER_FORMHP_PEER_CAPTURE_TRIM", "1").strip().lower() not in ("0", "false", "off", "no", "")


def trim_after_capture(device: Any, *, stats: Optional[Callable[[], Tuple[float, float]]] = None,
                       empty: Optional[Callable[[], None]] = None) -> str:
    """formhp-peercache-1028: the allocator cache before / after ``empty_cache`` on ``device`` -> the PEERGRAPH ON field
    ``reserved A->B allocated C freed D MiB`` ('off' with the switch off). ``stats`` = (reserved, allocated) MiB, ``empty`` =
    the release (both injectable for tests). Called on the capture thread BEFORE the C++ engine loop starts."""
    mib = float(1 << 20)
    stats = stats or (lambda: (torch.cuda.memory_reserved(device) / mib, torch.cuda.memory_allocated(device) / mib))
    r0, a0 = stats()
    if not capture_trim_on():
        return f"off(reserved={r0:.0f} allocated={a0:.0f})"
    (empty or torch.cuda.empty_cache)()
    r1, a1 = stats()
    return f"reserved={r0:.0f}->{r1:.0f} allocated={a1:.0f} freed={r0 - r1:.0f}MiB graph_pool+live_cache={r1 - a1:.0f}MiB"


def _device_free_bytes(device: Any) -> Optional[int]:
    """formhp-ladder3080-1110: the driver's free bytes of ``device`` (None off a card / on any failure: an instrument never breaks the capture)."""
    try:
        if torch.device(device).type != "cuda":
            return None
        return int(torch.cuda.mem_get_info(device)[0])
    except Exception:  # noqa: BLE001
        return None


def _free_without_cache(device: Any) -> Optional[int]:
    """:func:`_device_free_bytes` once torch's cache has gone back to the driver. ``torch.cuda.graph`` empties it in front of every recording: what stood in it at the first one was taken off the graphs' cost (340 MiB on a
    3080 of DeepSeek-V4.1, whose eight graphs "cost -276 MiB" in one start and 64 in the next)."""
    try:
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 -- an instrument never breaks the capture
        pass
    return _device_free_bytes(device)


LADDER_ITEM = "runtime: peer decode graph ladder"


def graphs_measured_post(ledger: Any = None) -> str:
    """The item of this card's book the decode graphs lie in where the model's posts were measured phase by phase, graphs and all (``formhp_construct``: ``peer_runtime_items``); "" = they have an item of their own, at the
    plan's price a rung, or there is no book. Whether such a phase holds what it was booked at the ledger's self-test says, right behind the capture."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        led = _fvl.current() if ledger is None else ledger
        if led is None or LADDER_ITEM in led.entries:
            return ""
        return next((str(n) for n in led.entries if str(n).startswith("runtime: peer capture (graphs")), "")
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def _ladder_seed_mib() -> Optional[float]:
    """The plan's figure per rung for the FORMHP-PEERGRAPH-POOL line: what a V100 world member's plan was told (``formhp_v100_experts.MEMBER_BOOK``), else ``formhp_plan.PEER_LADDER_GRAPH_SEED_MIB``;
    None when the plan module is not importable."""
    try:
        import sys

        book = getattr(sys.modules.get("flliper.srt.layers.moe.formhp_v100_experts"), "MEMBER_BOOK", None) or {}
        if book.get("graph_decode_mib_per_rung"):
            return float(book["graph_decode_mib_per_rung"])
        from flliper.srt import formhp_plan as _fp

        return float(_fp.PEER_LADDER_GRAPH_SEED_MIB)
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _ladder_steps_mib(rungs: int) -> float:
    """What this card's plan books for the zero-copy steps (its ledger's item; without a ledger the plan's price)."""
    try:
        from flliper.srt import formhp_plan as _fp
        from flliper.srt import formhp_vram_ledger as _fvl

        led = _fvl.current()
        if led is not None:
            e = led.entries.get(_fp.PEER_LADDER_ZC_ITEM)
            return float(e.mib) if e is not None else 0.0
        return float(_fp.peer_ladder_zc_mib(rungs))
    except Exception:  # noqa: BLE001 -- an instrument
        return 0.0


def ladder_over_booking(n_graphs: int, free0: Optional[int], free_end: Optional[int], seed_mib: Optional[float], steps_mib: float = 0.0) -> str:
    """qwen-v100-1223: "" while the decode ladder fits its booking, else the words -- the plan's price per rung stood wrong for five weeks although the line below printed both figures.
    ``steps_mib``: what the plan books beside it for the zero-copy steps in these graphs."""
    if free0 is None or free_end is None or not seed_mib or n_graphs <= 0:
        return ""
    cost, booked = (free0 - free_end) / float(1 << 20), float(seed_mib) * n_graphs + float(steps_mib)
    return "" if cost <= booked else (f"{n_graphs} decode graphs hold {cost:.0f} MiB, the plan booked {booked:.0f} ({seed_mib:g} a rung" + (f" + {steps_mib:.0f} for the zero-copy steps" if steps_mib else "")
                                      + f"): {cost - booked:.0f} MiB of this card are used that no post names (formhp_plan.v100_rank_graph_mib_per_rung / PEER_LADDER_GRAPH_SEED_MIB / PEER_LADDER_ZC_MIB)")


LADDER_REST_ITEM = "runtime: peer decode graphs beyond the plan's price (measured)"


def book_ladder_rest(n_graphs: int, free0: Optional[int], free_end: Optional[int], ledger: Any = None) -> float:
    """What the decode graphs took beyond their posts goes into this card's ledger as soon as it is measured: whoever asks the book from now on reckons with it. -> the MiB booked (0: the posts hold it)."""
    if free0 is None or free_end is None or n_graphs <= 0:
        return 0.0
    try:
        from flliper.srt import formhp_plan as _fp
        from flliper.srt import formhp_vram_ledger as _fvl

        led = _fvl.current() if ledger is None else ledger
        if led is None:
            return 0.0
        names = (LADDER_ITEM, _fp.PEER_LADDER_ZC_ITEM, _fp.V100_RANK_DECODE_ITEM)
        booked = sum(float(led.entries[n].mib) for n in names if n in led.entries)
        rest = (free0 - free_end) / float(1 << 20) - booked
        if booked <= 0.0 or rest <= 0.0:
            return 0.0
        led.book(LADDER_REST_ITEM, rest, "capture", "measured after the capture of the decode graphs")
        return rest
    except Exception as exc:  # noqa: BLE001 -- the card computes on without the entry
        logger.warning("FORMHP-PEERGRAPH-POOL the graphs' rest was not booked: %s: %s", type(exc).__name__, exc)
        return 0.0


def graph_pool_line(rank: int, seat: int, n_graphs: int, free0: Optional[int], free_untrimmed: Optional[int], free_end: Optional[int],
                    per_rung: Optional[Dict[int, int]] = None, free_decode_end: Optional[int] = None, pieces_mib: Optional[float] = None, *,
                    warm_bytes: Optional[int] = None, seed_mib: Optional[float] = None, post: str = "") -> Optional[str]:
    """formhp-ladder3080-1110: ``FORMHP-PEERGRAPH-POOL`` -- what the peer's ladder cost THIS card, MEASURED (driver free memory before the first warm-up / after the last
    capture / after the trim), like the V100's ``V100-GRAPH-POOL``. The torch-visible part is the shared private pool, the rest the graph execs the driver holds
    (nodes: 48 layers x kernels, per rung + its arm graph). The total (``free0 - free_end``) is what the ledger entry ``runtime: peer decode graph ladder``
    (``formhp_plan.PEER_LADDER_GRAPH_SEED_MIB`` per rung, phase capture; formhp-ladder3080b-1110) has to cover -- it replaces that SEED after a boot. The total contains the arm graphs
    and what the warm-ups left behind (lazy-loaded modules, cache), so it is an upper bound of the graphs alone (conservative for a booking).
    formhp-ladder3080b-1110 (N3): ``per_rung`` is the capture of the round graph ALONE (free memory after its warm-up, before the capture -> after it); ``warm_bytes`` is what the
    warm-ups cost in sum (cache + lazy module loads) and is named apart, the arm graphs are in the total only. ``post`` = :func:`graphs_measured_post`. None when nothing was measured."""
    if free0 is None or free_end is None:
        return None
    mib = float(1 << 20)
    # formhp-v100set-1110 (review of pf3080 B2a): with ``free_decode_end`` (measured right before ``self.pf.capture``) the DECODE ladder's cost ends there: the prefill pieces book their
    # own cost (``pieces_mib``, the ledger item of formhp_peer_pfgraph), and the trim after all captures (free_untrimmed -> free_end) is counted ONCE, on its own -- else the pieces would be
    # in this figure AND in their own booking. Without it (a peer without pieces) the total is free0 - free_end as before.
    total = ((free0 - free_decode_end) if free_decode_end is not None else (free0 - free_end)) / mib
    top = ""
    if per_rung:
        keys = sorted(per_rung)[-4:]
        top = "; capture alone (round graph, no warm-up) of the top rungs " + ", ".join(f"{r}: {per_rung[r] / mib:.2f} MiB" for r in keys)
        if warm_bytes is not None:
            top += f"; the warm-ups of all rungs {warm_bytes / mib:.1f} MiB (cache + lazy module loads, apart)"
    raw = f" (untrimmed {(free0 - free_untrimmed) / mib:.1f} MiB incl. the warm-ups' cache)" if (free_untrimmed is not None and free_decode_end is None) else ""
    each = f"{total / n_graphs:.2f} MiB per rung incl. its arm graph" if n_graphs > 0 else "no rung"
    seed = f" against the booked seed {seed_mib:g} MiB per rung" if seed_mib is not None else ""
    if free_decode_end is not None:
        if pieces_mib is not None:
            top += f"; prefill pieces booked apart: {float(pieces_mib):.1f} MiB (their own ledger item, NOT in this figure)"
        if free_untrimmed is not None:
            top += f"; the trim after all captures gave back {(free_end - free_untrimmed) / mib:.1f} MiB (counted here once)"
    # formhp-v100set-1110 (review of ladder3080b A1): the TOTAL contains the one FLAT torch pool (the first, largest rung's capture builds it; the plan gap carries it on), so total / rungs
    # must NOT replace the seed (booked twice, and a flat pool does not scale with the rung count). What replaces the seed is the EXEC per rung alone: the median of ``per_rung`` over the
    # rungs after the first (their captures need no new pool) -- named apart from the pool's share below.
    who = "-- the ledger entry 'runtime: peer decode graph ladder' (formhp_plan.PEER_LADDER_GRAPH_SEED_MIB x rungs) is replaced by the EXEC per rung ALONE, not by this total / rungs"
    if per_rung and len(per_rung) >= 2:
        order = sorted(per_rung, reverse=True)            # the capture order: the largest rung first (formhp-ladder3080b-1110 N2)
        rest_ = sorted(per_rung[r] for r in order[1:])
        med = rest_[len(rest_) // 2] / mib
        first = per_rung[order[0]] / mib
        who = (f"-- ONLY the exec per rung replaces the seed of the ledger entry 'runtime: peer decode graph ladder': {med:.2f} MiB (median of the {len(rest_)} rungs after the first, their captures need no new pool); the first "
               f"(largest) rung's capture {first:.2f} MiB builds the one shared pool, which stays in the plan gap (formhp_plan.PEER_RUNTIME_GAP_1028_MIB) -- not a per-rung cost and "
               "not a seed replacement; the rest of the total (arm graphs, warm-up leftovers) is in neither")
    if post:
        seed, who = "", f"-- booked within '{post}', which was measured on this model with its graphs"
    return (f"FORMHP-PEERGRAPH-POOL rank {rank} seat {seat}: {n_graphs} round graphs cost {total:.1f} MiB of the card = {each}{seed} (driver free memory before the "
            f"warm-ups / after the captures and the trim: graph pool + graph execs + the arm graphs){raw}{top} {who}")


def graph_pool_report(rank: int, seat: int, n_graphs: int, rungs: int, free0: Optional[int], free_untrimmed: Optional[int], free_end: Optional[int], per_rung: Optional[Dict[int, int]] = None,
                      free_decode_end: Optional[int] = None, pieces_mib: Optional[float] = None, warm_bytes: Optional[int] = None) -> Tuple[Optional[str], str]:
    """(:func:`graph_pool_line`, "" or what the graphs take that no post of this card names: booked by then)."""
    post, seed = graphs_measured_post(), _ladder_seed_mib()
    line = graph_pool_line(rank, seat, n_graphs, free0, free_untrimmed, free_end, per_rung, free_decode_end=free_decode_end, pieces_mib=pieces_mib, warm_bytes=warm_bytes, seed_mib=seed, post=post)
    end = free_decode_end if free_decode_end is not None else free_end
    over = "" if post else ladder_over_booking(n_graphs, free0, end, seed, _ladder_steps_mib(rungs))
    return line, over and f"FORMHP-PEERGRAPH-POOL rank {rank} seat {seat}: BOOKED TOO LITTLE: {over}; booked now: {book_ladder_rest(n_graphs, free0, end):.0f} MiB"


def peergraph_clock_from_env(layers: int, device: Any, *, rank: int, seat: int) -> Optional[PeerGraphClock]:
    from flliper.srt.formhp_graphclock import _env_int

    every = _env_int("FLLIPER_FORMHP_PEERGRAPH_EVERY", 16)
    if every <= 0:
        return None
    split = None
    try:  # formhp-peerchain-1029: FLLIPER_FORMHP_PEERSPLIT_CLOCK / _STRIDE (default on, every 12th layer)
        split = _ps.peersplit_from_env(layers, device)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the peer window: the line without split_*
        logger.warning("FORMHP-PEERGRAPH split OFF rank %d: %s: %s", rank, type(exc).__name__, exc)
    return PeerGraphClock(layers, device, rank=rank, seat=seat, every=every, per_line=_env_int("FLLIPER_FORMHP_PEERGRAPH_LINE", 8),
                          split=split)


# ---------------------------------------------------------------------------------------------------------------------------
# the runtime
# ---------------------------------------------------------------------------------------------------------------------------
class _PyMirror:
    """CPU-test stand-in of the mapped pinned abort word: a 64-byte aligned host buffer (the kernels' sim reads it like the device)."""

    def __init__(self):
        self._t = torch.zeros(32, dtype=torch.int64)  # formhp-peerpipe-1026: + the started word at STARTED_OFF
        self.ptr = self.dev_ptr = (int(self._t.data_ptr()) + 63) // 64 * 64
        if self.ptr + STARTED_OFF + 8 > int(self._t.data_ptr()) + self._t.numel() * 8:  # pragma: no cover - 256 B always hold both
            raise RuntimeError("mirror alignment")

    def close(self) -> None:
        pass


class _RoundWaiter:
    """formhp-peersleep-1027: ONE thread per peer that sleeps in ``cudaEventSynchronize`` on a blocking-sync event and then sets the
    round's ``threading.Event``. The driver thread sleeps on that condition (timeout = its liveness period) instead of spinning on
    ``ev.query()`` with ``time.sleep(0)``: that spin held one unpinned host core per 3080 peer at 100 % for every round, next to the CPU
    tier's door workers (one foreign runnable thread on a worker core turns an 84 us door request into 441-592 us). Basalt's host side
    waits the same way -- asleep on a condition, nothing polled. The checks (liveness, guard, stop, mirror) stay on the driver thread."""

    def __init__(self, device: Any, name: str):
        self._device = device
        self._q: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._th = threading.Thread(target=self._loop, name=name, daemon=True)
        self._th.start()

    def post(self, ev: Any, fin: threading.Event, failed: List[BaseException]) -> None:
        self._q.put((ev, fin, failed))

    def _loop(self) -> None:
        try:
            if self._device is not None and self._device.type == "cuda":
                torch.cuda.set_device(self._device)  # the event's context is this thread's current one
        except BaseException:  # noqa: BLE001 -- a failing set_device surfaces at the first synchronize, on the round
            pass
        while True:
            item = self._q.get()
            if item is None:
                return
            ev, fin, failed = item
            try:
                ev.synchronize()  # blocking-sync event: the thread sleeps in the driver until the round's last kernel is done
            except BaseException as exc:  # noqa: BLE001 -- re-raised on the driver thread
                failed.append(exc)
            finally:
                fin.set()

    def close(self) -> None:
        self._q.put(None)


def _mirror_store(ptr: int, value: int) -> None:
    ctypes.c_uint64.from_address(int(ptr)).value = int(value) & ((1 << 64) - 1)
    rel = _RELEASES.get(int(ptr))  # formhp-spinwait-1110 (E2'): a mirror word that ends a round also lets go a pending parity memop
    if rel is not None:
        if value:
            rel.begin(mid_round=mirror_is_mid_round(value))   # same classifier as the V100's HookedWords: HARD abort -> unconditional flip, soft -> layer-0 rule
        else:
            rel.end()


def _lanes_ended(lanes: Any) -> bool:
    """formhp-idleloop-1112 (review of 7208da870d, B'): lane P failed (``p_error``) or lane D is ending (``p_stop``): the state a hook may have missed. ``stop_p`` sets ``p_stop`` BEFORE it
    fires its hooks, so a round that arms in between reads it here instead of waiting for ever."""
    if lanes is None:
        return False
    if getattr(lanes, "p_error", None) is not None:
        return True
    ps = getattr(lanes, "p_stop", None)
    return bool(ps is not None and ps.is_set())


def _mirror_load(ptr: int) -> int:
    return int(ctypes.c_uint64.from_address(int(ptr)).value)


# formhp-spinwait-1110 (E2'): the peers' memop wait + its host-side release are ONE module for every card (formhp_peer_memop.py; the V100 peers load it
# by path). The registry below maps a mirror word to its release: ``_mirror_store`` begins / ends it.
from flliper.srt.layers.moe.formhp_peer_memop import (  # noqa: E402,F401
    PEERWAIT_TAG,
    HookedWords,
    PeerWaitRelease,
    cas_io,
    memop_arm_solo,
    memop_gate_off,
    mirror_is_mid_round,
    peerwait_expect,
    peerwait_expect_for,
    peerwait_memop_setup,
    peerwait_memop_state,
    peerwait_memop_switch,
)

_RELEASES: Dict[int, PeerWaitRelease] = {}
FORMHP_PEERWAIT_DRAIN = 7   # d_state word 7: (1 << 32) | the request flag value a soft decline lowered (formhp_xchg_kernels.cu, FORMHP_PEERWAIT_DRAIN)


IDLE_WD_TAG = "FORMHP-PEER-IDLE-WATCHDOG"


def idle_watchdog_s() -> float:
    """``FLLIPER_FORMHP_PEER_IDLE_WATCHDOG`` / ``_S`` (environ.py, default on / 1.0 s): how long the armed round's poll thread may go
    without an iteration before the watchdog releases the IDLE spin; 0 = off."""
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_PEER_IDLE_WATCHDOG.get()):
            return 0.0
        return max(0.0, float(envs.FLLIPER_FORMHP_PEER_IDLE_WATCHDOG_S.get()))
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return 1.0


class IdleSpinWatchdog:
    """formhp-pfwarm-1030: the CUDA-free second releaser of an IDLE armed spin.

    The armed round's poll thread (``_run_cpp`` / ``_run_prearmed``) is the spin's only releaser: stop / ack / idle are soft words it stores
    into the mapped mirror. formb211 (16e34ba40, 1030_225003 + 230702, py-spy of TP1 and TP2): that thread sat in pthread_rwlock_rdlock under
    cuMemcpyDtoHAsync (its ack-release read) while lane P's first launch of a kernel (fhpf_classify_kernel, a lazy module load) held the
    driver's lock and waited for the context to drain -- which waited for this very spin: nobody could ever store the release. The bounded
    read of formhp-pdconcfix-1030 bounds the COPY, not the driver lock in front of it.

    This thread makes no CUDA call: once the poll thread has not iterated for ``stuck_s`` while the round is armed, IDLE (the device's
    started word is not round + 1: layer 0 consumed nothing) and nobody released it yet, it stores the soft IDLE word (a plain host store,
    the very word of the idle release) -- the spin leaves, the context drains, the load finishes, the poll thread returns and the round
    ends as an idle release (the next round arms classically). A started round is never touched (``check``); a release of the poll thread
    and of the watchdog never both happen (``release`` under one lock, first wins)."""

    def __init__(self, mirror_ptr: int, started_ptr: int, *, stuck_s: float, rank: Any = "-",
                 clock: Callable[[], float] = time.monotonic, start: bool = True):
        self.mirror_ptr, self.started_ptr = int(mirror_ptr), int(started_ptr)
        self.stuck_s = float(stuck_s)
        self.rank = rank
        self.clock = clock
        self._cv = threading.Condition()
        self._armed: Optional[Tuple[int, int, int]] = None  # (round_no, seq0, want = round_no + 1)
        self.beat = 0.0
        self.released_by: Optional[str] = None
        self.fired = 0
        self._event = False
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        if start:
            self._thread = threading.Thread(target=self._run, name=f"formhp-peer-idle-wd-{rank}", daemon=True)
            self._thread.start()

    def arm(self, round_no: int, seq0: int, want: int, event: bool = False) -> None:
        """The poll thread enters an idle armed round (before it can block in anything). ``event=True`` (formhp-idleloop-1112): the round waits in EVENT mode -- the
        poll thread does not iterate (it sleeps in the engine's wait without a period), so there is no beat to go stale and this thread must not fire on one: it sleeps
        without a timeout until the round is disarmed; the releases are the events (the host's IDLE / EOF over the wake, a swap job's completion)."""
        with self._cv:
            self._armed = (int(round_no), int(seq0), int(want))
            self._event = bool(event)
            self.beat = self.clock()
            self.released_by = None
            self._cv.notify_all()

    def beat_now(self) -> None:
        self.beat = self.clock()

    def disarm(self) -> None:
        with self._cv:
            self._armed = None
            self._cv.notify_all()

    def release(self, word: int, who: str = "poll") -> bool:
        """The poll thread's own soft release through the same lock: True = its word went out; False = the watchdog's came first."""
        with self._cv:
            if self.released_by is not None:
                return False
            _mirror_store(self.mirror_ptr, word)
            self.released_by = who
            return True

    def release_ctrl(self, who: str = "event") -> bool:
        """formhp-ackevent-1107 (review R1): the EVENT release of the armed idle spin for a record the kernel cannot see -- a finished asynchronous
        PREPARE / LAND (the swap thread's completion calls it through the control's ``inflight_done_hooks``): soft CTRL, only while an idle armed
        round is armed here (``arm`` .. ``disarm``), nobody released it yet and layer 0 consumed nothing. True = the word went out."""
        with self._cv:
            a = self._armed
            if a is None or self.released_by is not None:
                return False
            _round_no, seq0, want = a
            if _mirror_load(self.started_ptr) == want:
                return False
            _mirror_store(self.mirror_ptr, soft_word(SOFT_CTRL, seq0))
            self.released_by = who
            return True

    def release_idle(self, who: str = "bell") -> bool:
        """formhp-idleloop-1112: the EVENT release of the armed idle spin when the host says IDLE (the peer wake's reader thread calls it, no tick, no CUDA call).
        The same word and the same rules as :meth:`release_ctrl` -- soft IDLE, only while an idle armed round is armed here (``arm`` .. ``disarm``), nobody released it
        yet and layer 0 consumed nothing (a started round is the device's). True = the word went out."""
        with self._cv:
            a = self._armed
            if a is None or self.released_by is not None:
                return False
            _round_no, seq0, want = a
            if _mirror_load(self.started_ptr) == want:
                return False
            _mirror_store(self.mirror_ptr, soft_word(SOFT_IDLE, seq0))
            self.released_by = who
            return True

    def check(self) -> bool:
        """One watchdog decision; True = it released the idle spin now."""
        with self._cv:
            a = self._armed
            if a is None or self.released_by is not None or self._event:
                return False
            stuck = self.clock() - self.beat
            if stuck < self.stuck_s:
                return False
            round_no, seq0, want = a
            if _mirror_load(self.started_ptr) == want:
                return False  # layer 0 consumed a request: a running round is the device's, never released here
            _mirror_store(self.mirror_ptr, soft_word(SOFT_IDLE, seq0))
            self.released_by = "watchdog"
            self.fired += 1
            n = self.fired
        if n <= 5 or n % 100 == 0:
            logger.warning(
                "%s rank %s round %d: the armed round's poll thread did not iterate for %.2f s (inside a CUDA call -- the driver lock held "
                "by another thread's lazy module load that waits for this idle spin to leave); released the idle spin by the mirror "
                "(soft IDLE, no CUDA call; the next round arms classically) -- count=%d. FLLIPER_FORMHP_PEER_IDLE_WATCHDOG=0 = off",
                IDLE_WD_TAG, self.rank, round_no, stuck, n)
        return True

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._closed and (self._armed is None or self.released_by is not None or self._event):
                    self._cv.wait()
                if self._closed:
                    return
                wait = self.beat + self.stuck_s - self.clock()
                if wait <= 0.0:
                    wait = max(0.05, self.stuck_s / 4.0)  # stale beat in a started round: look again later, never a busy loop
                self._cv.wait(wait)
                if self._closed:
                    return
            try:
                self.check()
            except Exception as exc:  # noqa: BLE001 -- the watchdog never takes the process down
                logger.warning("%s rank %s: check failed: %s: %s", IDLE_WD_TAG, self.rank, type(exc).__name__, exc)

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._armed = None
            self._cv.notify_all()


class FormhpPeerPrearmWedged(FormhpForwardError):
    """formhp-peerpipe-1026: the pre-armed layer-0 spin did not leave on the mirror release -- a boot must not go on with it (it would
    consume the host's first request behind the driver's back)."""


class FormhpPeerGraphRuntime:
    """Attached to a :class:`FormhpPeerRuntime` as ``peer.graph``; ``FormhpPeerRuntime.serve_round`` calls :meth:`serve_round` once the
    round's first request is visible and the control records are applied. Returns the row count of a round served on the device, or None
    (declined: prefill / an uncovered row count -> the eager loop serves this round)."""

    #: formhp-pkge-1027: the C++ round driver (``PeerLoopCpp``) or None = the Python driver; class default for bare instances
    loop: Optional["PeerLoopCpp"] = None
    #: formhp-pf3080-1110: the prefill PIECES of this peer (formhp_peer_pfgraph.PeerPfPieces; set by ``attach_peer_graph``) or None. Its capture runs inside
    #: :meth:`capture` behind the decode graphs (their pool is handed on); ``FormhpPeerRuntime._serve_rest`` asks it for a window the decode graph declined.
    pf: Optional[Any] = None
    #: the pool handle of the decode capture (and the pieces after it)
    graph_pool: Any = None
    #: v100-1224: the rounds recorded both ways, row count -> the one in the chain (nothing here for bare instances), and which of the two is replayed
    chain_graphs: Any = MappingProxyType({})
    one_start_now: bool = True
    #: v100-1226 (FORMHP-PLAIN-ROUND): row count -> the round without the steps for experts in host RAM, as a program and recorded; whether the switch lets rounds take them (nothing here for bare instances)
    plain_programs: Any = MappingProxyType({})
    plain_graphs: Any = MappingProxyType({})
    plain_now: bool = False

    def __init__(self, peer: FormhpPeerRuntime, *, kernels_factory: Callable[[PeerEndpointC], Any], device: Any = None,
                 rows: Optional[Sequence[int]] = None, capture: bool = False, deadline_s: Optional[float] = None,
                 mirror: Any = None, clock: Optional[PeerGraphClock] = None, poll_s: float = 0.0,
                 liveness_every_s: float = 0.002, guard_s: Optional[float] = None,
                 clock_fn: Callable[[], float] = time.monotonic, prearm: Optional[bool] = None,
                 peer_loop: Optional[bool] = None, loop_driver: Any = None, windows: Sequence[int] = ()):
        if prearm is None:
            prearm = prearm_enabled()
        ex = peer.exchange
        g = ex.geometry
        self.peer = peer
        self.exchange = ex
        self.device = torch.device(device) if device is not None else peer.device
        self.layers, self.hidden, self.topk = g.layers_per_round, g.hidden_size, g.top_k
        self.seat = g.seat_of(ex.rank)
        self.max_rows = int(g.max_decode_rows)
        self.rows = tuple(rows) if rows is not None else tuple(range(1, self.max_rows + 1))
        if not self.rows or any(not 1 <= r <= self.max_rows for r in self.rows):
            raise FormhpPeerGraphRefused("rows", f"row counts {self.rows} outside 1..{self.max_rows} (the decode slot)")
        self.capture_graphs = bool(capture)
        # formhp-bootwindow-1125 (191b): three figures. ``deadline_s`` / ``guard_s`` (properties below) are this driver's HOST-side waits: the
        # serving figures, the boot's while the host's boot marker stands. ``device_deadline_s`` is what the captured wait kernels carry.
        self._deadline_serving_s = float(peer.deadline_s if deadline_s is None else deadline_s)
        self.device_deadline_s = float(_boot_window.device_deadline(self._deadline_serving_s))
        self.poll_s = float(poll_s)  # formhp-peersleep-1027: no longer a spin period -- the driver sleeps on the round (see _RoundWaiter)
        self.liveness_every_s = float(liveness_every_s)
        # the Python guard behind the device deadline: a round that is not done long after every layer could have timed out on its own
        self._guard_serving_s = float(guard_s) if guard_s is not None else 2.0 * self._deadline_serving_s + 5.0
        self.clock_fn = clock_fn
        tm = peer.tier_map
        for name in ("tier_of", "slot_of", "cpu_row"):
            t = getattr(tm, name)
            if not t.is_contiguous() or t.device != self.device:
                raise FormhpPeerGraphRefused("tier_map", f"tier_map.{name} must be a contiguous tensor on {self.device} (is {t.device})")
        # device state + buffers (static addresses: the capture bakes them)
        self.state = GraphState(self.device)
        self.mirror = mirror if mirror is not None else _PyMirror()
        self.clock = clock
        self.h_buf = torch.zeros((self.max_rows, self.hidden), dtype=ex.dtype, device=self.device)
        self.ids_buf = torch.zeros((self.max_rows, self.topk), dtype=torch.int32, device=self.device)
        self.w_buf = torch.zeros((self.max_rows, self.topk), dtype=torch.float32, device=self.device)
        from flliper.srt.layers.moe.formhp_classify_kernel import ClassifyWorkspace

        self.ws = ClassifyWorkspace(self.max_rows * self.topk, tm.num_experts, self.device, n_tiers=peer_ws_tiers(tm, int(peer.my_tier)))
        # formhp-zc3-1027: the card's zero-copy share (formhp_zc.PeerZc, attached by formhp_construct before this capture); its split
        # reads the protocol round from the state word every replay starts from
        self.zc = getattr(peer, "zc", None)
        # formhp-zc3bf16-1027: one fp32 scratch for the zc share of every bucket (the partial may be bf16, the zc add writes fp32)
        self.zc_acc_buf = torch.zeros((self.max_rows, self.hidden), dtype=torch.float32, device=self.device) if self.zc is not None else None
        self.round_word = self.state.d_state[ST_ROUND:ST_ROUND + 1]
        #: v100-1225 (FORMHP-ROUND-TALLY): counts the tables a layer's calls were handed; set behind the kernels, before the first recording
        self.count: Any = None
        pin = self.device.type == "cuda"
        self._h_state = torch.zeros_like(self.state.d_state, device="cpu").pin_memory() if pin else torch.zeros_like(self.state.d_state)
        self._h_err = torch.zeros(1, dtype=torch.int32, pin_memory=pin)
        # formhp-peerrtt-1026 G: a tier that can hand over its output in bf16 (MarlinTierExperts.call_bf16) skips the widening kernel; the put
        # kernel then reads bf16 (and writes the wire dtype of the geometry). FLLIPER_FORMHP_PEER_BF16_SRC=0 = the fp32 path (A/B only).
        self.src_bf16 = bool(callable(getattr(peer.experts, "call_bf16", None)) and _peer_bf16_src_enabled())
        self.ep = peer_endpoint(ex, self.state.ptr, mirror_ptr=int(self.mirror.dev_ptr), deadline_ns=int(self.device_deadline_s * 1e9),
                                trace=self.clock.ptr if self.clock is not None else 0, src_bf16=self.src_bf16)
        bad = peer_endpoint_violation(self.ep)
        if bad is not None:
            raise FormhpPeerGraphRefused("endpoint", f"the peer endpoint violates the kernel contract: {bad[1]}")
        if self.clock is not None:
            self.clock.readback_on = int(bool(int(self.ep.readback) & 1))
            self.clock.topk = int(self.topk)   # LA13A: the owner counter's lookups per row
        self.kernels = kernels_factory(self.ep)
        from flliper.srt import formhp_round_tally as _round_tally

        self.count = _round_tally.for_partner(ex.rank, getattr(self.kernels, "lib", None), layers=self.layers, max_rows=self.max_rows, topk=self.topk, parts=1 if self.zc is None else 2,
                                              state=self.state.d_state, stream_fn=getattr(self.kernels, "stream_fn", None) or (lambda: 0))
        # formhp-spinwait-1110 (E2'): the memop wait in front of the in-round wait kernels, decided BEFORE the capture; named line either way
        self.memop_release: Optional[PeerWaitRelease] = None
        self.memop_on, self.memop_why = peerwait_memop_setup(self.kernels, self.ep, self.device)
        if self.memop_on:
            try:
                self._flag_cas = cas_io(self.kernels.lib, int(self.device.index or 0), int(ex.window.data_ptr()) + int(self.ep.req_flag_off))
                self.memop_release = PeerWaitRelease(self._flag_cas, int(self.ep.max_uses_per_window), name=f"rank{ex.rank}", on_dead=self._memop_poisoned,
                                                     expect=peerwait_expect(int(self.ep.counter_base), int(self.ep.layers_per_round),
                                                                            int(self.ep.max_uses_per_window)),
                                                     geom=(int(self.ep.counter_base), int(self.ep.layers_per_round), int(self.ep.max_uses_per_window)))
                _RELEASES[int(self.mirror.ptr)] = self.memop_release
            except BaseException as exc:  # noqa: BLE001 -- no release path = no memop: named fallback to the loop
                self.memop_on, self.memop_why = False, f"no release path ({type(exc).__name__}: {exc})"
                _lib = getattr(self.kernels, "lib", None)
                _en = getattr(_lib, "formhp_xchg_peerwait_memop_enable", None)
                if _en is not None:  # switch the library off again
                    _en(0, 0, 0, 0, 0, None, 0)
        logger.info("%s MEMOP %s rank=%s seat=%s why=%s counter_base=%#x L=%s M=%s req_flag_off=%s (in-round peer wait = stream memop on the request "
                    "flag's parity bit + the kernel's loop as net; FLLIPER_FORMHP_PEERWAIT_MEMOP=0 = the loop only)", PEERWAIT_TAG,
                    "on" if self.memop_on else "off", ex.rank, self.seat, self.memop_why, int(self.ep.counter_base), int(self.ep.layers_per_round),
                    int(self.ep.max_uses_per_window), int(self.ep.req_flag_off))
        # formhp-peerchain-1029 (FORMHP-PEERCLS): classify + weight mask folded into the wait kernel; decided BEFORE the capture, used only
        # after the boot self-test (cls_selftest) passed
        self.wts_buf = torch.zeros((self.max_rows, self.topk), dtype=torch.float32, device=self.device)
        self.cls_c: Optional[PeerClassifyC] = None
        self.cls_ok = False
        self.cls_why = self._setup_cls_fold()
        # formhp-d2d-1029 (FORMHP-PEERPUTGRID): the grid put, armed by its boot self-test BEFORE the capture (attach_peer_graph)
        self.putgrid_ok = False
        self.putgrid_why = "off (FLLIPER_FORMHP_PEER_PUT_GRID=0)" if not peer_put_grid_enabled() else (
            "kernels without the grid put (library or stand-in)" if not bool(getattr(self.kernels, "has_putgrid", False)) else "not tested")
        # formhp-peerpipe-1026 (D2b): the pre-armed round. The graphs carry the arm wait at layer 0 when the kernels have it (prearm_capable,
        # fixed at capture); whether rounds are LAUNCHED before their request (prearm_ok) is decided by the boot self-test.
        self.has_arm_kernel = callable(getattr(self.kernels, "arm_wait", None))
        self.prearm_capable = bool(prearm and self.has_arm_kernel)
        # formhp-pkge-1027: the C++ round driver (FLLIPER_FORMHP_PEER_LOOP_CPP, default on for a capturing peer; a CPU world only when asked
        # or handed a driver -- the tests). Decided BEFORE the capture: with it, layer 0 of the round graph is the plain wait and the arm is
        # its own graph (PeerArmProgram); without it, the round graph carries the arm wait (D2b) as before.
        if peer_loop is None:
            want_loop = (self.capture_graphs or loop_driver is not None) and peer_loop_enabled()
        else:
            want_loop = bool(peer_loop)
        self.loop: Optional[PeerLoopCpp] = None
        self.loop_why = "off" if not want_loop else "not opened"
        self.arm_in_body = self.prearm_capable  # final once the loop is open (below)
        self.prearm_ok = False
        self.prearm_why = "off" if not prearm else ("kernels without arm_wait" if not self.prearm_capable else "not tested")
        self.arm = torch.full((ARM_WORDS,), -1, dtype=torch.int64, device=self.device)
        self._h_arm = torch.full((ARM_WORDS,), -1, dtype=torch.int64, pin_memory=pin)
        self.started_ptr = int(self.mirror.ptr) + STARTED_OFF
        self.started_dev = int(self.mirror.dev_ptr) + STARTED_OFF
        self.rows_pred: Optional[int] = None
        self.prearmed = 0
        # formhp-peerrtt-1027: the pre-arm only while it pays (see note_ctrl)
        self.ctrl_max = prearm_ctrl_max()
        self.ctrl_rate = 0.0
        self.arm_skipped = 0
        self._ctrl_noted = False
        self._idleload_noted = False   # formhp-idleload-1112: the named fallback line of serve_round_prearmed is written once per runtime
        self._ptr_checks = 0
        self.soft_declines: Dict[str, int] = {n: 0 for n in SOFT_NAMES.values()}
        self._arm_stream = torch.cuda.Stream(self.device) if (self.device.type == "cuda" and (self.prearm_capable or want_loop)) else None
        self.idle_poll_s = float(getattr(peer, "idle_poll_s", 2e-4))
        self.idle_release_s = prearm_idle_s()
        ctl_h = getattr(self.peer, "control", None)  # formhp-ackevent-1107 (review R1): the swap thread's completion releases the idle spin
        if ctl_h is not None and hasattr(ctl_h, "inflight_done_hooks"):
            ctl_h.inflight_done_hooks.append(self._on_inflight_done)
        self.idle_ctrl_event: Optional[Tuple[int, int]] = None  # formhp-ackevent-1107: set by attach_peer_graph from the library
        #: v100-1225 (FORMHP-HELD-RECORD): set by attach_peer_graph from the library (:func:`reads_stamp`); rounds armed beside a record for a later round, and how those ended whose record was made due meanwhile:
        #: the idle wait let go (``idle``), or a request had come already and was given up unconsumed (``request``: each of them was a round summed with two tables before)
        self.reads_stamp = False
        self._armed_held = False
        self.held: Dict[str, int] = {"arms": 0, "idle": 0, "request": 0}
        self.programs: Dict[int, PeerRoundProgram] = {r: PeerRoundProgram(self, r) for r in self.rows}
        self._round_waiter: Optional[_RoundWaiter] = None
        self.graphs: Dict[int, Any] = {}
        self._ptrs = self._pointers()
        self.replays = 0
        self.declined = 0
        #: formhp-v100set-1110: the name of the LAST soft decline of the decode graph (rows / chunks / ctrl / ...; ``no_row_count`` = no program for the request's rows) --
        #: what the live eager line names when the eager loop then serves the round (FormhpPeerRuntime._serve_rest); a plain string store at a decline
        self.last_decline = ""
        self.errors: List[BaseException] = []
        self.capture_ms = 0.0
        self._last_end: Optional[float] = None
        # formhp-pkge-1027: the C++ round driver
        self.arm_programs: Dict[int, PeerArmProgram] = {r: PeerArmProgram(self, r) for r in self.rows}
        self.arm_graphs: Dict[int, Any] = {}
        #: v100-1224: the rounds of ``both_rows`` once more, in the chain before the one start; which of the two is replayed (the switch file, :meth:`_follow_one_start`)
        self.both_rows = peer_both_rows(self.rows) if capture else ()
        self.chain_graphs: Dict[int, Any] = {}
        self.one_start_now = True
        self.plain_programs = {r: PeerRoundProgram(self, r, ram=False) for r in peer_plain_rows(self.rows, windows, self.zc, tm.tier_of)}
        self.plain_graphs: Dict[int, Any] = {}
        self.plain_now = bool(self.plain_programs)
        self._pre = torch.zeros(2, dtype=torch.int64, pin_memory=pin)  # round, abort: the engine copies it to d_state[ROUND:ABORT+1]
        self._cpp_decline: Optional[Tuple[int, int]] = None
        self.loop_cfg: Dict[str, Any] = {}
        if want_loop:
            self._open_loop(loop_driver)
        self.arm_in_body = self.prearm_capable and self.loop is None
        if self.loop is not None and not self.capture_graphs:
            self._register_loop()  # a CPU world: the programs themselves are the 'graph execs' of the host-simulated stream

    # -- formhp-peerchain-1029 (FORMHP-PEERCLS) ------------------------------------------------------------------------------------
    def _cls_struct(self, ws: Any, wts: torch.Tensor) -> PeerClassifyC:
        tm = self.peer.tier_map
        c = PeerClassifyC()
        c.tier_of, c.slot_of, c.cpu_row = int(tm.tier_of.data_ptr()), int(tm.slot_of.data_ptr()), int(tm.cpu_row.data_ptr())
        c.tier_out, c.slot_out, c.row_out = int(ws.tier.data_ptr()), int(ws.slot.data_ptr()), int(ws.row.data_ptr())
        c.by_tier, c.counts, c.err, c.wts_out = int(ws.by_tier.data_ptr()), int(ws.counts.data_ptr()), int(ws.err.data_ptr()), int(wts.data_ptr())
        nt = int(ws.n_tiers)
        c.num_experts, c.num_layers, c.my_tier, c.n_tiers = int(tm.num_experts), int(tm.num_layers), int(self.peer.my_tier), (0 if nt == 4 else nt)   # LA12g A3: 0 = the four lanes (a 3080 seat, as before)
        return c

    def _setup_cls_fold(self) -> str:
        """The classify-folded wait is possible here (switch, kernels, table dtypes): build its struct. Returns the reason by name."""
        if not peer_cls_fold_enabled():
            return "off (FLLIPER_FORMHP_PEER_CLS_FOLD=0)"
        if not callable(getattr(self.kernels, "wait_cls", None)) or not bool(getattr(self.kernels, "has_cls", False)):
            return "kernels without wait_cls (library or stand-in)"
        tm = self.peer.tier_map
        want = {"tier_of": torch.uint8, "slot_of": torch.int16, "cpu_row": torch.int32}
        for name, dt in want.items():
            t = getattr(tm, name)
            if t.dtype != dt:
                return f"tier_map.{name} is {t.dtype}, the folded classify reads {dt}"
        nt = int(self.ws.n_tiers)
        if not 0 <= int(self.peer.my_tier) < nt:
            return f"my_tier {self.peer.my_tier} outside 0..{nt - 1}"
        if nt > 4:   # LA12g A3: more than the four lanes needs a library that knows them (a prebuilt one from before names its limit: 4)
            mx = cls_max_tiers(getattr(self.kernels, "lib", None))
            if mx < nt:
                return f"the library's folded classify writes {mx} lanes, this tier map has {nt} (a library built before formhp-einecode LA12g: the separate Triton classify serves)"
        self.cls_c = self._cls_struct(self.ws, self.wts_buf)
        return "built (not self-tested)"

    def putgrid_selftest(self) -> Tuple[bool, str]:
        """Arm the grid put when its self-test passes on this card (``putgrid_selftest``); the kernels' ``grid_ctl`` then makes every put of
        the round programs captured afterwards a grid launch. Any failure: the one-block put, named."""
        if self.putgrid_why != "not tested":
            return False, self.putgrid_why
        k = self.kernels
        gctl = torch.zeros(PUTGRID_ABI[2], dtype=torch.int64, device=self.device)
        sync = (lambda: torch.cuda.synchronize(self.device)) if self.device.type == "cuda" else (lambda: None)
        try:
            both = getattr(k, "puts_both", False) and callable(getattr(self.peer.experts, "call_own_masked", None)) and _peer_own_precision_enabled()
            for dtype in ((torch.bfloat16, torch.float32) if both else (torch.bfloat16 if self.ep.src_bf16 else torch.float32,)):   # v100-1223: every source a window may hand it
                ok, why = putgrid_selftest(k.put_one_ep, k.put_grid_ep, k.ep_of(dtype) if both else self.ep, self.device, max_rows=self.max_rows, gctl=gctl, sync=sync)
                if not ok:
                    why = f"{'bf16' if dtype == torch.bfloat16 else 'fp32'} partials: {why}"
                    break
        except Exception as exc:  # noqa: BLE001 -- the one-block put serves, by name
            ok, why = False, f"{type(exc).__name__}: {exc}"
        if ok:
            gctl.zero_()
            sync()
            k.grid_ctl = gctl
        self.putgrid_ok = bool(ok)
        self.putgrid_why = ("PASSED: " if ok else "FAILED -> one-block put: ") + why
        return bool(ok), why

    @property
    def cls_fold(self) -> bool:
        """The round programs use the folded wait (struct built AND the boot self-test passed)."""
        return self.cls_c is not None and bool(self.cls_ok)

    def cls_selftest(self, *, seed: int = 1029) -> Tuple[bool, str]:
        """The folded classify's lane function (``formhp_xchg_peer_classify_kernel``, the same device code the folded wait runs) against
        the separate path the round used before -- ``classify_lookups`` (the Triton kernel) + ``torch.where(slots >= 0, w, 0)`` -- on
        synthetic lanes of EVERY layer at 1 and at ``max_rows`` rows: ids in -2..E+2 (masked -1 lanes, out-of-range ids), weights with
        -0.0 / NaN / inf / a denormal. Compared: by_tier, tier / slot / row, counts, err (integers) and the weights' bit patterns. Own
        scratch workspaces (the round's are untouched). Sets ``cls_ok``."""
        from flliper.srt.layers.moe.formhp_classify_kernel import ClassifyWorkspace, classify_lookups

        if self.cls_c is None:
            self.cls_ok = False
            return False, self.cls_why
        tm, dev, k, E = self.peer.tier_map, self.device, self.topk, int(self.peer.tier_map.num_experts)
        ws_a = ClassifyWorkspace(self.max_rows * k, E, dev, n_tiers=self.ws.n_tiers)   # LA12g A3: the same lanes as the capture's workspace
        ws_b = ClassifyWorkspace(self.max_rows * k, E, dev, n_tiers=self.ws.n_tiers)
        wts_a = torch.zeros(self.max_rows * k, dtype=torch.float32, device=dev)
        ca = self._cls_struct(ws_a, wts_a)
        g = torch.Generator().manual_seed(int(seed))
        specials = torch.tensor([-0.0, float("nan"), float("inf"), 1e-40, -1.5], dtype=torch.float32)
        checked = 0
        try:
            for rows in sorted({1, self.max_rows}):
                n = rows * k
                for layer in range(int(tm.num_layers)):
                    ids_c = torch.randint(-2, E + 3, (rows, k), generator=g, dtype=torch.int32)
                    w_c = torch.randn((rows, k), generator=g, dtype=torch.float32)
                    w_c.view(-1)[: min(n, specials.numel())] = specials[: min(n, specials.numel())]
                    ids, w = ids_c.to(dev), w_c.to(dev)
                    for ws in (ws_a, ws_b):
                        ws.counts.zero_()
                        ws.err.zero_()
                    self.kernels.classify_only(ca, ids, w, layer)
                    ref = classify_lookups(tm, layer, ids, ws_b)
                    ref_w = torch.where(ref[self.peer.my_tier] >= 0, w, torch.zeros_like(w))
                    got = ws_a.by_tier[: self.ws.n_tiers * n].view(self.ws.n_tiers, rows, k)
                    pairs = (("by_tier", got, ref), ("tier", ws_a.tier[:n], ws_b.tier[:n]), ("slot", ws_a.slot[:n], ws_b.slot[:n]),
                             ("row", ws_a.row[:n], ws_b.row[:n]), ("counts", ws_a.counts, ws_b.counts), ("err", ws_a.err, ws_b.err),
                             ("wts_bits", wts_a[:n].view(torch.int32), ref_w.reshape(-1).view(torch.int32)))
                    for name, a, b in pairs:
                        if not torch.equal(a.cpu(), b.cpu()):
                            self.cls_ok = False
                            return False, f"{name} differs at rows {rows} layer {layer}"
                    checked += 1
        except Exception as exc:  # noqa: BLE001 -- a refused self-test keeps the separate classify, by name
            self.cls_ok = False
            return False, f"{type(exc).__name__}: {exc}"
        self.cls_ok = True
        return True, f"{checked} (rows, layer) cases bit-identical (by_tier, tier/slot/row, counts, err, weight bits)"

    # -- device program pieces (called from PeerRoundProgram.run: capturable) ---------------------------------------------------------
    def reset_stats(self) -> None:
        from flliper.srt.layers.moe.formhp_classify_kernel import reset_lookup_stats

        reset_lookup_stats(self.ws)

    def count_layer(self, layer: int, slots: torch.Tensor, w: torch.Tensor, zc: Any = None) -> None:
        """v100-1225 (FORMHP-ROUND-TALLY): what this layer's calls were handed -- this card's own experts, and the rows in host RAM it reads itself (their table stands until the next layer's; ``zc`` None: the
        round has no steps for them). ``w``: the weights as they came, not those the calls had: a row that was not sent (FORMHP-SEATROWS) says so in its first one, and where that lane is another card's the calls
        were given a 0 in its place -- an expert of this card in such a row would count as computed, and it is in nobody's sum."""
        try:
            tables = [(slots, w)]
            if zc is not None:
                places, *lut = zc.counted(layer, int(slots.shape[0])) or (None,)
                tables.append((places, w, *lut))
            self.count.launch(layer, [tables])
        except Exception as exc:  # noqa: BLE001 -- an instrument: nothing was launched, the round goes on without it
            from flliper.srt import formhp_round_tally as _round_tally

            self.count = None
            _round_tally.broke(self.exchange.rank, f"layer {layer}: {type(exc).__name__}: {exc}")

    def classify(self, layer: int, ids: torch.Tensor) -> torch.Tensor:
        return self.classify_all(layer, ids)[self.peer.my_tier]

    def classify_all(self, layer: int, ids: torch.Tensor) -> torch.Tensor:
        """``ids_by_tier`` int32 [4, T, k] (tier-local id or -1; the CPU lane holds the CPU row) -- one launch."""
        from flliper.srt.layers.moe.formhp_classify_kernel import classify_lookups

        return classify_lookups(self.peer.tier_map, layer, ids, self.ws)

    def snapshot(self) -> None:
        self._h_state.copy_(self.state.d_state, non_blocking=True)
        self._h_err.copy_(self.ws.err, non_blocking=True)

    # -- formhp-pkge-1027: the C++ round driver ---------------------------------------------------------------------------------
    def _open_loop(self, driver: Any = None) -> None:
        """Load the library, resolve the driver, start the engine thread. Any failure: ONE named line, the Python round driver."""
        rank = self.exchange.rank
        stage = "kernels"
        made = None
        try:
            if not self.has_arm_kernel:
                raise FormhpPeerGraphRefused("loop", "the kernels have no arm_wait (the C++ loop arms every round with it)")
            if ST_ROUND != 0 or ST_ABORT != 1:
                raise FormhpPeerGraphRefused("loop", f"d_state ROUND / ABORT at words {ST_ROUND} / {ST_ABORT}, the engine copies words 0..1")
            stage = "library"
            lib = peer_loop_lib()
            stage = "driver"
            if driver is None:
                if self.device.type == "cuda":
                    if self.capture_graphs and not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph_exec"):
                        raise FormhpTransportUnavailable("torch.cuda.CUDAGraph has no raw_cuda_graph_exec (the engine launches the execs)")
                    driver = made = CudaLoopDriver(self.device, self._arm_stream)
                else:
                    driver = made = HostSimDriver()
            stage = "engine"
            sc = loop_spin_cfg()
            cfg = LoopCfgC()
            cfg.ctx, cfg.stream, cfg.order_event = driver.ctx, driver.stream, driver.order_event
            cfg.arm_event, cfg.body_event = driver.arm_event, driver.body_event
            cfg.started_addr = int(self.started_ptr)
            cfg.snap_addr = int(self._h_state.data_ptr())
            cfg.pre_host, cfg.pre_dev = int(self._pre.data_ptr()), int(self.state.d_state.data_ptr())
            cfg.arm_host, cfg.arm_dev = int(self._h_arm.data_ptr()), int(self.arm.data_ptr())
            cfg.spin_ns = sc["spin_ns"]
            cfg.snap_abort_idx, cfg.snap_value_idx = ST_ABORT, int(C["FORMHP_DSTATE_LAST_VALUE"])
            cfg.n_cpus = len(sc["cpus"])
            for i, c in enumerate(sc["cpus"]):
                cfg.cpus[i] = int(c)
            self.loop = PeerLoopCpp(lib, driver, cfg)
            self.loop_cfg = sc
            self.loop_why = "on"
        except BaseException as exc:  # noqa: BLE001 -- the Python round driver always works; the reason by name
            from flliper.srt.formhp_swallowed import note_poison

            note_poison("formhp_peer_graph, opening the C++ loop", exc)
            if made is not None:
                try:
                    made.close()
                except Exception:  # noqa: BLE001
                    pass
            self.loop = None
            self.loop_why = f"{stage}: {type(exc).__name__}: {exc}"
            logger.warning("%s (%s): peer rank %d keeps the Python round driver: %s", LOOP_FALLBACK_TAG, stage, rank,
                           f"{type(exc).__name__}: {exc}")

    def _register_loop(self) -> None:
        """Hand the engine the two execs of every row count (captured graphs; in a CPU world the programs). A failure here (after the
        capture) is named; the Python driver then serves classic rounds only -- the round graphs carry no arm wait."""
        try:
            for r in self.rows:
                if self.capture_graphs:
                    ax, bx = self.loop.driver.exec_handles(self.arm_graphs[r], self._round_graph(r))
                else:
                    ax, bx = self.loop.driver.exec_handles(self.arm_programs[r].run, self.programs[r].run)
                self.loop.set_graph(r, ax, bx)
            if getattr(self, "plain_programs", None):
                self._register_plain()
        except BaseException as exc:  # noqa: BLE001
            why = f"{type(exc).__name__}: {exc}"
            self.close_loop()
            self.loop_why = f"register: {why}"
            if self.capture_graphs:
                self.prearm_capable = False
                self.prearm_why = "the C++ loop failed after the capture (the round graphs carry no arm wait)"
            self.arm_in_body = self.prearm_capable
            logger.warning("%s (register): peer rank %d keeps the Python round driver: %s", LOOP_FALLBACK_TAG, self.exchange.rank, why)

    def _round_graph(self, rows: int) -> Any:
        """The recording a round of ``rows`` rows replays."""
        return self.graphs[rows] if self.one_start_now or rows not in self.chain_graphs else self.chain_graphs[rows]

    # -- v100-1226 (FORMHP-PLAIN-ROUND): the same round without the steps for experts in host RAM ------------------------------------------------------------------------------------------------------
    def _plain_of(self, rows: int) -> Any:
        """The second recording of ``rows`` rows (in a CPU world its program), None where there is none or it is not to be used now."""
        if not self.plain_now or not (self.one_start_now or rows not in self.chain_graphs):
            return None
        return self.plain_graphs.get(rows) if self.capture_graphs else self.plain_programs.get(rows)

    def _nothing_in_ram(self, round_no: int) -> bool:
        """formhp_peer_loop.cpp ``nothing_in_ram`` for Python's own driver: the host announced this round, and the owner table it named gives this card nothing."""
        sh = self.zc.share
        e = int(sh.zc_ring[int(round_no) % len(sh.zc_ring)])
        return (e >> 1) == int(round_no) + 1 and not bool((sh.zc_owner[e & 1] == self.zc.me).any())

    def _register_plain(self) -> None:
        """Hand the engine the second bodies and the board that says which rounds take them. What fails here takes only them down: the engine keeps the recordings with the steps."""
        if self.loop is None:
            return
        try:
            self.loop.set_board(self.zc.share.zc_ring, self.zc.share.zc_owner, self.zc.me)
            for r in self.plain_programs:
                arm, g = self.arm_graphs[r] if self.capture_graphs else self.arm_programs[r].run, self._plain_of(r)
                self.loop.set_plain(r, None if g is None else self.loop.driver.exec_handles(arm, g if self.capture_graphs else g.run)[1])
        except Exception as exc:  # noqa: BLE001
            logger.error("FORMHP-PLAIN-ROUND OFF rank %d: the round driver did not take them: %s: %s", self.exchange.rank, type(exc).__name__, exc)
            for r in self.plain_programs:
                self.loop.set_plain(r, None)
            self.plain_programs, self.plain_graphs, self.plain_now = {}, {}, False

    def _follow_plain(self) -> None:
        """Before a round is handed over: the switch file takes the second recordings out of use, and back."""
        if self.plain_programs and plain_on() != self.plain_now:
            self.plain_now = not self.plain_now
            self._register_plain()
            logger.info("FORMHP-PLAIN-ROUND rank %d: from this round on a round without an expert in host RAM for this card %s (%s=%d)", self.exchange.rank,
                        "is replayed without the steps for them" if self.plain_now else "is replayed with the steps for them", PLAIN_ENV, int(self.plain_now))

    def _follow_one_start(self) -> None:
        """v100-1224: before a round is handed over (nothing replays then): the recording the switch file asks for. Only where row counts were recorded both ways."""
        if not self.chain_graphs:
            return
        want = str(os.environ.get(ONE_START_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")
        if want == self.one_start_now:
            return
        self.one_start_now = want
        if self.loop is not None:
            for r in self.chain_graphs:
                self.loop.set_graph(r, *self.loop.driver.exec_handles(self.arm_graphs[r], self._round_graph(r)))
            if getattr(self, "plain_programs", None):
                self._register_plain()       # (a round recorded in the chain has no second one)
        if self.clock is not None:
            self.clock.other_recording("one" if want else "chain")
        logger.info("FORMHP-PEERGRAPH BOTH rank %d: from this round on rounds of %s rows run the experts %s (%s)", self.exchange.rank, ",".join(map(str, sorted(self.chain_graphs))),
                    "in one start" if want else "in the chain before it", f"{ONE_START_ENV}={int(want)}")

    def _memop_poisoned(self, exc: BaseException) -> None:
        """formhp-spinwait-1110 (re-review (c)): the release's CAS timed out or the device's CAS is dead (the CAS stream shares a hardware queue with a parked node, or the card is
        wedged). ONE ERROR line per boot, and the memop is switched OFF for every further capture (the loop only) -- never a silent half state."""
        if getattr(self, "_memop_poison_logged", False):
            return
        self._memop_poison_logged = True
        logger.error("%s POISON rank=%s: the release's compare-and-swap is dead (%s: %s) -- the memop is switched OFF for the captures from now on; graphs already captured keep "
                     "their nodes, a parked node is then ended by the guard / the deadline, not by the release", PEERWAIT_TAG, self.exchange.rank, type(exc).__name__, exc)
        en = getattr(getattr(self.kernels, "lib", None), "formhp_xchg_peerwait_memop_enable", None)
        if en is not None:
            try:
                en(int(self.device.index or 0), None, 0, 0, 0, 0, None, 0)
            except BaseException:  # noqa: BLE001
                pass
        self.memop_on = False

    def _restore_declined_flag(self, st: List[int]) -> None:
        """formhp-spinwait-1110 (re-review of 6806418da7, (a)): the arm kernel's SOFT decline saw its request on purpose and the device drain lowered U_0 (U_0 - k*M) so the
        parked nodes of later layers go; it left ``(1 << 32) | U_0`` in d_state[FORMHP_PEERWAIT_DRAIN]. Where the round body follows in the same graph its LAST layer puts
        U_0 back; where it does not (the C++ loop runs the arm as its own graph) THIS does, by compare-and-swap, before the eager loop waits for use >= U_0. Only a word that
        is still U_0 minus a multiple of M (at most L of them) is put back; a newer word stays."""
        rec = int(st[FORMHP_PEERWAIT_DRAIN]) & ((1 << 64) - 1) if len(st) > FORMHP_PEERWAIT_DRAIN else 0
        # gate ONLY on the record: the device drain keeps lowering U while g_formhp_peerwait_on stands, and a poison (B1) may have cleared the HOST flag
        # without touching that device word -- the restore still belongs to every recorded decline, memop_on or not (the CAS itself is bounded and named).
        if (rec >> 32) != 1:
            return
        orig, M = rec & 0xFFFFFFFF, int(self.ep.max_uses_per_window)
        try:
            cur = int(self._flag_cas(0, 0, 0.5))
            d = (orig - cur) & 0xFFFFFFFF
            if cur != orig and M and d % M == 0 and d // M <= int(self.layers):
                found = int(self._flag_cas(cur, orig, 0.5))
                if found != cur:
                    logger.warning("%s RESTORE rank=%s: the flag moved on (%#x) while U_0=%#x was put back -- the request stands", PEERWAIT_TAG, self.exchange.rank, found, orig)
        except BaseException as exc:  # noqa: BLE001 -- named; the eager loop's deadline names a lost request
            logger.error("%s RESTORE rank=%s failed (%s: %s): the declined request may stay lowered", PEERWAIT_TAG, self.exchange.rank, type(exc).__name__, exc)

    def _flag_now(self) -> int:
        try:
            return int(self._flag_cas(0, 0, 0.5))   # an atomic read (a CAS of 0 over 0), bounded
        except BaseException:  # noqa: BLE001 -- an instrument
            return -1

    def _memop_report(self) -> None:
        """formhp-spinwait-1110: after the capture, name what the library did (nodes queued, or the driver's refusal that switched it off)."""
        if not self.memop_on:
            return
        st = peerwait_memop_state(self.kernels)
        if st is None:
            return
        on, nodes, err = st
        if err != 0 or not on:
            self.memop_on, self.memop_why = False, f"the driver refused cuStreamWaitValue32 (code {err}) at capture: loop only"
            logger.warning("%s MEMOP off rank=%s why=%s", PEERWAIT_TAG, self.exchange.rank, self.memop_why)
        else:
            logger.info("%s MEMOP nodes rank=%s: %d memop node(s) queued in front of the in-round wait kernels", PEERWAIT_TAG, self.exchange.rank, nodes)

    def close_loop(self) -> None:
        """Stop the engine (only between rounds: it waits for a running command)."""
        rel = getattr(self, "memop_release", None)
        if rel is not None:  # formhp-spinwait-1110
            _RELEASES.pop(int(self.mirror.ptr), None)
            rel.close()
        lp, self.loop = self.loop, None
        if lp is not None:
            lp.close()
        wd = getattr(self, "_idle_wd", None)
        if wd is not None:  # formhp-pfwarm-1030
            wd.close()

    def _arm_words(self) -> Tuple[int, int, int]:
        """formhp-peerpipe-1026 / bs6r3: the control inbox flag offset, the next record this peer wants, the inbox header offset.
        formhp-round-stamp-1111 (review A1): arm[0] comes from ``PeerControl.ctl_off`` -- while a STAMPED record holds (stamp ahead
        of this peer's round) the arm goes blind (-1 = "no control", the kernel's own idle convention): the request path would
        otherwise decline EVERY round below R on a record it cannot date (the kernel reads flag + kind word only) and the eager
        fallback slows the decode. The boundary applies due records before this next arming (``FormhpPeerRuntime.serve_round`` runs
        ``apply_control`` ahead of ``serve_round_prearmed`` and the classic path), so round R arms with the plain flag again."""
        ctl = getattr(self.peer, "control", None)
        if ctl is None:
            return -1, 0, -1
        want = int(ctl.next_want)
        if (getattr(self, "idle_ctrl_event", None) is not None and ack_release_on()
                and want != getattr(self, "_ev_suppress_want", None)):
            want |= 1 << ARM_EVENT_SHIFT  # formhp-ackevent-1107: the idle spin watches the inbox itself (the request path casts to u32)
        off = ctl.ctl_off() if callable(getattr(ctl, "ctl_off", None)) else int(ctl.layout.inbox_flag)
        self._armed_held = int(off) == -1
        if self._armed_held and getattr(self, "reads_stamp", False):
            # v100-1225 (FORMHP-HELD-RECORD): never blind where the kernel reads the stamp itself. The host can make this very record due at once (``HostControl.restamp_now``: its RUN ended or paused before the record's
            # round) and send the next round right behind it: an armed wait that was told not to look took that request with the OLD table, the host had turned over to the new one -- an expert that had moved counted
            # nowhere or twice in that round, and nobody said so (test_formhp_blind_arm_1225: the sums). The Python tick that looks every 2 ms came too late for it. Watching, the kernel holds the record as long
            # as its round is a later one, lets go of the idle wait the moment it is due, and gives a request up that comes with it.
            off = int(ctl.layout.inbox_flag)
            self.held["arms"] += 1
        # formhp-nohalt-1120: armed BLIND (a stamped record holds, a library that cannot read the stamp) -- the kernel does not watch the inbox for this round; ``_ack_release_due`` looks itself
        self._armed_blind = int(off) == -1
        return int(off), want, int(ctl.layout.inbox_header)

    # -- construction ------------------------------------------------------------------------------------------------------------
    def _pointers(self) -> Tuple[int, ...]:
        tm = self.peer.tier_map
        ptrs = [int(tm.tier_of.data_ptr()), int(tm.slot_of.data_ptr()), int(tm.cpu_row.data_ptr())]
        arenas = getattr(self.peer.experts, "arenas", None)
        blocks = getattr(arenas, "blocks", None)
        if isinstance(blocks, dict):
            for layer in sorted(blocks):
                blk = blocks[layer]
                for name in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
                    t = getattr(blk, name, None)
                    if isinstance(t, torch.Tensor):
                        ptrs.append(int(t.data_ptr()))
        return tuple(ptrs)

    def check_unmoved(self, *, full: bool = False) -> None:
        """The captured graphs baked the addresses of the tier map and the Marlin arenas: swaps must write IN PLACE (they do: the
        control's ``apply_cells`` index-assigns, the cascade's commit ``copy_``s into the arena rows). A re-bound tensor is refused.

        formhp-peerrtt-1027: the full check walks every arena tensor (48 layers x 6, ~100 us of the ~240 us classic arm that sits on the host's
        layer-0 wait); a round checks the three tier-map pointers only, the full walk runs every ``POINTER_CHECK_EVERY``-th round, after a
        round that applied a record (``full=True``) and when asked."""
        if not self.capture_graphs:
            return
        self._ptr_checks += 1
        if not full and self._ptr_checks % POINTER_CHECK_EVERY != 1:
            tm = self.peer.tier_map
            if (int(tm.tier_of.data_ptr()), int(tm.slot_of.data_ptr()), int(tm.cpu_row.data_ptr())) == self._ptrs[:3]:
                return
        if self._pointers() != self._ptrs:
            raise FormhpPeerGraphRefused(
                "tier_map", "a tier-map or arena tensor was re-bound after capture (the graph reads the old address): update in place")

    # -- formhp-pfwarm-1030: the CUDA-free second releaser of an idle armed spin -------------------------------------------------------
    def _idle_watchdog(self) -> Optional[IdleSpinWatchdog]:
        """The runtime's :class:`IdleSpinWatchdog` (made at the first idle armed round), None when off."""
        wd = getattr(self, "_idle_wd", None)
        if wd is None and not getattr(self, "_idle_wd_off", False):
            stuck = idle_watchdog_s()
            if stuck <= 0.0:
                self._idle_wd_off = True
                return None
            wd = IdleSpinWatchdog(int(self.mirror.ptr), int(self.started_ptr), stuck_s=stuck, rank=self.exchange.rank)
            self._idle_wd = wd
        if wd is not None:
            pw = _peerwake.peer_wake()   # formhp-idleloop-1112: the host's IDLE releases the armed spin through this very watchdog, from the wake's reader thread
            if pw is not None:
                pw.hook("idle", id(self), lambda _wd=wd: _wd.release_idle("bell"))   # keyed: lane D's and lane P's runtimes each keep their own watchdog released
        return wd

    def _soft_release(self, wd: Optional[IdleSpinWatchdog], word: int) -> bool:
        """The poll thread's soft release: through the watchdog's lock when there is one (False = the watchdog released first)."""
        if wd is None:
            _mirror_store(self.mirror.ptr, word)
            return True
        return wd.release(word, "poll")

    # -- formhp-peerrtt-1027: the pre-arm only while it pays ----------------------------------------------------------------------
    def _ack_release_due(self) -> bool:
        """formhp-ackrel-1028 (FLLIPER_FORMHP_PEER_ACK_RELEASE): an IDLE armed spin (layer 0 not started) is released when this peer
        has a record to ack -- a COMMIT / LAND pending or a finished asynchronous copy (``PeerControl.ack_due``). formb168:
        6 of 8 chunk rooms were refused "the last table record is not acked by both peers yet": the hand-back's
        fill COMMIT waited in the armed peers until the NEXT request arrived, so every long request ran one or two small passes
        (~0.85-0.95 s each) before its room stood. A pending COMMIT declines the armed round anyway when the request comes; released
        early, the classic boundary applies and acks it while the host is idle."""
        if not ack_release_on():
            return False
        ctl = getattr(self.peer, "control", None)
        if ctl is None or not hasattr(ctl, "ack_due"):
            return False
        if getattr(self, "idle_ctrl_event", None) is not None and not getattr(self, "_armed_blind", False):
            # formhp-nohalt-1120 (P2B93 1a8532fc66: 16 of ~40 prefill rooms refused once "the buffer-swap switch is published for a round
            # head", granted ~500 ms later): a round armed BLIND for a held stamped record is NOT watched by the kernel -- when the host makes that
            # record due at once (``HostControl.restamp_now``: the RUN ended before the stamped head) nothing saw it until the next request. Armed
            # blind, the tick below asks the inbox itself (``ack_due_nowait`` reads the stamp at every look): not due = no release, as before.
            # formhp-ackevent-1107: a PENDING record is the kernel's idle spin's own exit. What the kernel cannot see -- a FINISHED asynchronous
            # PREPARE / LAND -- is released by the swap thread's completion (``_on_inflight_done`` -> ``IdleSpinWatchdog.release_ctrl``); this
            # tick looks at that one only when there is no watchdog to carry the event (review R1: it must never go unreleased)
            if getattr(self, "_idle_wd", None) is not None:
                return False
            inf = getattr(ctl, "_inflight", None)
            return inf is not None and inf[2].done.is_set()
        try:
            # formhp-pdconcfix-1030: the bounded read -- this thread is the armed round's only release (mirror idle / stop words,
            # liveness); a read stalled behind the card's work stalled it for good (boot 2eab684f82 1030_071049, TP1 py-spy:
            # cudaStreamSynchronize in PeerControl.ack_due while lane P waited for the read lock -> host FormhpPeerDeadline)
            nowait = getattr(ctl, "ack_due_nowait", None)
            if nowait is None:
                return bool(ctl.ack_due())
            got = nowait()
            if getattr(self, "_armed_blind", False):
                # formhp-nohalt-1120 instrument (P2B94 / P2B95: 33 of 38 prefill rooms that met a published switch still waited the whole 30 ms for
                # the cards' ack -- no STAMP-RELEASE on a V100, nothing countable on a 3080): the blind arm's own polls, by verdict; the
                # FORMHP-PEERGRAPH line carries them (blind=polls/busy/due)
                bp = self.__dict__.setdefault("blind_polls", [0, 0, 0])
                bp[0] += 1
                bp[1] += int(got is None)
                bp[2] += int(bool(got))
            if got is None:
                self.ack_polls_busy = getattr(self, "ack_polls_busy", 0) + 1
                return False
            return bool(got)
        except Exception:  # noqa: BLE001 -- a read failure never releases a round; the request path still applies it
            return False

    def _note_kernel_ctrl_exit(self) -> None:
        """formhp-ackevent-1107: the idle armed spin left on a pending COMMIT / LAND by itself (device exit, ``FORMHP_PEER_IDLE_CTRL_MAGIC``): the
        boundary applies + acks it now. Counted as an early release (not a ctrl_rate observation: no request met the record) and named."""
        self._ack_released = True
        ctl = getattr(self.peer, "control", None)
        w = int(ctl.next_want) if ctl is not None else None
        if w is not None and w == getattr(self, "_ev_last_exit_want", None):
            # review R2: the same wanted record twice in a row -- the boundary did not apply it (a lane gate, a record it cannot take): armed again
            # it would exit again at once, a relaunch loop. The bit stays off for this record (the request path / the classic idle loop apply it).
            self._ev_suppress_want = w
            logger.warning("%s LOOP rank %d seat %d: the armed kernel left its idle spin twice on the same pending record (next wanted %d) and the "
                           "boundary did not apply it -- the event bit stays off for this record (the classic path applies it)",
                           ACKEVENT_TAG, self.peer.exchange.rank, self.seat, w)
        self._ev_last_exit_want = w
        n = self.idle_ctrl_events = getattr(self, "idle_ctrl_events", 0) + 1
        if n <= 4 or n % 256 == 0:
            logger.info("%s #%d rank %d seat %d: the armed kernel left its idle spin on the pending table record itself (device exit, no host "
                        "tick); applied + acked at the boundary", ACKEVENT_TAG, n, self.peer.exchange.rank, self.seat)

    def _note_held(self, idle: bool) -> None:
        """v100-1225 (FORMHP-HELD-RECORD): this round was armed beside a record for a later one, and the host made the record due meanwhile. ``idle``: the wait let go before a request came. Else the request was there first
        and was given up unconsumed: a blind wait would have summed that round with the old table."""
        k = "idle" if idle else "request"
        n = self.held[k] = self.held[k] + 1
        if not idle and (n <= 4 or n % 64 == 0):
            logger.info("FORMHP-HELD-RECORD rank %d seat %d: a round's first request came right behind the record the host had just made due: given up, served on the new table (%d so far, %d times the record was seen first, "
                        "%d rounds armed beside one)", self.peer.exchange.rank, self.seat, n, self.held["idle"], self.held["arms"])

    def _on_inflight_done(self) -> None:
        """formhp-ackevent-1107 (review R1): called by the control's waiter when an asynchronous PREPARE / LAND finished -- the idle armed spin is
        released by the EVENT (the swap thread's completion), the boundary acks the job. Never raises."""
        try:
            ctl = getattr(self.peer, "control", None)
            if ctl is not None and getattr(ctl, "_inflight", None) is None:
                return   # review-relocev-s0s3-1109 B5: the waiter's early ack already went out -- no peer boundary is needed to ack it (no needless release + re-arm)
            wd = getattr(self, "_idle_wd", None)
            if wd is not None and ack_release_on() and wd.release_ctrl("inflight"):
                self._ack_released = True
        except Exception:  # noqa: BLE001 -- the classic boundary acks it with the next request
            pass

    def _release_if_inflight_done(self, wd: Optional["IdleSpinWatchdog"]) -> None:
        """Right after an idle round is armed: a job that finished before the arm (between the boundary and here) has no completion left to
        call the hook -- one condition check closes that window (not a poll)."""
        ctl = getattr(self.peer, "control", None)
        inf = getattr(ctl, "_inflight", None) if ctl is not None else None
        if wd is not None and inf is not None and inf[2].done.is_set() and ack_release_on() and wd.release_ctrl("inflight"):
            self._ack_released = True

    def _idle_release_due(self, now: float, t0: float) -> bool:
        """The idle release of an armed round (C++ driver). With the host's wake connected and complete (``armed``) there is NO timer: the host's IDLE event releases the
        spin (``IdleSpinWatchdog.release_idle`` from the wake's reader thread), and while the host is BUSY the spin stays. Without it -- switch off, no ringer yet, the
        ringer lost (EOF) -- the old rule holds: ``prearm_idle_s`` of quiet."""
        pw = _peerwake.peer_wake()
        if pw is not None and pw.armed and getattr(self, "_idle_wd", None) is not None:   # no watchdog = no event hook: the timer stays the only release
            return False
        return self.idle_release_s > 0.0 and now - t0 > self.idle_release_s

    def _release_if_idle_signalled(self, wd: Optional["IdleSpinWatchdog"]) -> None:
        """Right after an idle round is armed: an IDLE that came BEFORE the arm found no armed round to release (``release_idle`` is a no-op then) -- one state check
        closes that window, the same shape as :meth:`_release_if_inflight_done` (a condition, not a poll)."""
        pw = _peerwake.peer_wake()
        if wd is not None and pw is not None and pw.idle_signalled():
            wd.release_idle("bell")

    def _take_ack_release(self) -> bool:
        """The decline was this peer's own early release (not a record seen with a request): True once, and it is not a ctrl_rate
        observation (the pre-arm's worth is about records that arrive WITH requests)."""
        if getattr(self, "_ack_released", False):
            self._ack_released = False
            self.ack_releases = getattr(self, "ack_releases", 0) + 1
            self._ctrl_noted = True  # the classic wait loop that applies the record counts nothing either
            return True
        return False

    def note_ctrl(self, pending: bool) -> None:
        """One round's observation: was a control record pending at the round start? Feeds the EWMA ``ctrl_rate``.

        Why. A pre-armed round that meets a pending record DECLINES softly (the record must be applied before layer 0 classifies); but the
        armed graph cannot be cancelled: the other 47 layers still run their classify / Marlin nodes in the abort state, and the classic
        relaunch queues behind them -- ~3 ms (47 layers x ~70 us) on the host's layer-0 peer wait, plus the decline's Python round trip. The
        host's cascade publishes a record in ~77 % of the rounds (formb69 soft_declines ctrl 3859 of 5034 replays; formb66 8655 of 11486), so
        the pre-arm that D2b built to save ~0.3 ms made the layer-0 wait ~2.5 ms WORSE: peer_wait 1.7 ms (12:37, no pre-arm) -> 3.6 / 4.2 / 4.8
        ms (17:09 / 19:27 / 21:51, each with 68-80 % declines)."""
        self.ctrl_rate += CTRL_ALPHA * ((1.0 if pending else 0.0) - self.ctrl_rate)
        if pending:  # a record touched the tables: the next arm walks every captured pointer once
            self._ptr_checks = 0

    def arm_worthwhile(self) -> bool:
        """Arm the next round before its request only while the recent share of rounds with a pending record is below ``ctrl_max``
        (break-even ~9 %: decline ~3 ms vs ~0.3 ms saved). Classic rounds feed the same EWMA (``note_ctrl`` from the peer's wait loop).
        formhp-pkge-1027: with the C++ loop a decline costs no drain (the arm is its own one-kernel graph): always worthwhile."""
        if self.loop is not None:
            return True
        return self.ctrl_rate < self.ctrl_max

    def note_ctrl_classic(self, pending: bool) -> None:
        """The classic path's observation (the peer's idle loop applied a record, or none): skipped when this round's pre-armed attempt
        already counted the decline itself."""
        if self._ctrl_noted:
            self._ctrl_noted = False
            return
        self.note_ctrl(pending)

    capture_trim: str = ""

    def capture(self) -> None:
        """One DRY warm-up per row count (abort word preset: the communication kernels drain, classify / Marlin / Triton run for real and
        compile), then the capture into one shared pool. Nothing is put or spun on."""
        if not self.capture_graphs:
            return
        t0 = time.perf_counter()
        pool = None
        free0 = free_prev = _free_without_cache(self.device)   # formhp-ladder3080-1110: the ladder's cost on this card, measured (FORMHP-PEERGRAPH-POOL)
        per_rung: Dict[int, int] = {}   # formhp-ladder3080b-1110 (N3): the CAPTURE alone (graph pool + graph execs); the warm-up's cache + lazy module loads are kept apart
        warm_bytes = 0
        self.state.arm_dry()
        try:
            # formhp-ladder3080b-1110 (N2): the LARGEST rung first, like vLLM's capture_model / SGLang's cuda_graph_runner and the V100 PrefillGraphs: the shared private pool then
            # grows to the largest rung once and every smaller rung's intermediates fit its blocks (ascending, each larger rung may need a new segment and the old ones stay).
            # Pool sharing is unchanged (the first capture creates the pool, every later one passes it) and each rung still gets its own eager warm-up right before its capture.
            for r in sorted(self.rows, reverse=True):
                prog = self.programs[r]
                try:
                    with memop_gate_off(self.kernels):   # formhp-spinwait-1110: the eager warm-up (lean self-test: int(ids.max()) syncs the host) queues NO memop node
                        prog.run()
                    torch.cuda.synchronize(self.device)
                    _free_cap = _free_without_cache(self.device) if free_prev is not None else None   # after the warm-up, before the capture
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, capture_error_mode="thread_local"):
                        prog.run()
                    pool = g.pool() if pool is None else pool
                    self.graphs[r] = g
                    if free_prev is not None:
                        _free = _device_free_bytes(self.device)
                        if _free is not None:
                            if _free_cap is not None:
                                per_rung[int(r)] = int(_free_cap - _free)
                                warm_bytes += int(free_prev - _free_cap)
                            free_prev = _free
                except BaseException as exc:
                    raise FormhpPeerGraphRefused("capture", f"rows {r}, op {prog.op}: {type(exc).__name__}: {exc}") from exc
            free_both = _device_free_bytes(self.device) if getattr(self, "both_rows", ()) else None
            for r in sorted(getattr(self, "both_rows", ()), reverse=True):   # v100-1224: the same rounds once more, their experts in the chain before the one start
                prog = self.programs[r]
                try:
                    with _todays_chain():
                        with memop_gate_off(self.kernels):
                            prog.run()
                        torch.cuda.synchronize(self.device)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool, capture_error_mode="thread_local"):
                            prog.run()
                    self.chain_graphs[r] = g
                except BaseException as exc:
                    raise FormhpPeerGraphRefused("capture", f"rows {r} once more, op {prog.op}: {type(exc).__name__}: {exc}") from exc
            if free_both is not None:
                if getattr(self, "clock", None) is not None:
                    self.clock.recording = "one"
                logger.info("FORMHP-PEERGRAPH BOTH rank %d: rounds of %s rows recorded twice, in one start and in the chain before it: %.1f MiB for the second ones, booked with the others (%s=0 in "
                            "the switch file = the chain from the next round on)", self.exchange.rank, ",".join(map(str, sorted(self.chain_graphs))),
                            (free_both - (_device_free_bytes(self.device) or free_both)) / 2**20, ONE_START_ENV)
            if getattr(self, "plain_programs", None):
                self._capture_plain(pool)
            if self.loop is not None:  # formhp-pkge-1027: the arm graphs (one kernel + the snapshot each), same pool
                for r in sorted(self.rows, reverse=True):
                    ap = self.arm_programs[r]
                    try:
                        with memop_gate_off(self.kernels):
                            ap.run()
                        torch.cuda.synchronize(self.device)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool, capture_error_mode="thread_local"):
                            ap.run()
                        self.arm_graphs[r] = g
                    except BaseException as exc:
                        raise FormhpPeerGraphRefused("capture", f"arm rows {r}, op {ap.op}: {type(exc).__name__}: {exc}") from exc
            self.graph_pool = pool
            torch.cuda.synchronize(self.device)
            free_decode_end = _device_free_bytes(self.device)   # formhp-v100set-1110 (pf3080 B2a): the decode ladder's cost ends HERE, the prefill pieces book their own
            if self.pf is not None:   # formhp-pf3080-1110: the prefill pieces into the SAME pool; never raises into the decode capture (a failure = off by name)
                pool = self.pf.capture(pool)
        finally:
            self.state.clear_dry()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self._memop_report()
        # formhp-peercache-1028: BEFORE the engine loop exists (a spinning kernel + cudaFree's device sync = a hang)
        if self.device.type == "cuda":
            free_untrimmed = _device_free_bytes(self.device)
            self.capture_trim = trim_after_capture(self.device)
            try:  # formhp-ladder3080-1110: FORMHP-PEERGRAPH-POOL (an instrument never breaks the capture)
                _pcs = getattr(getattr(self.pf, "pfg", None), "pool_mib", None) if self.pf is not None else None
                _n_graphs = len(self.graphs) + len(getattr(self, "chain_graphs", ()))   # v100-1224: a round recorded both ways is two, here and in the plan
                line, over = graph_pool_report(self.exchange.rank, self.seat, _n_graphs, len(self.graphs), free0, free_untrimmed, _device_free_bytes(self.device), per_rung,
                                               free_decode_end=free_decode_end, pieces_mib=_pcs, warm_bytes=warm_bytes if per_rung else None)
                if line:
                    logger.info("%s", line)
                if over:
                    logger.error("%s", over)
            except Exception:  # noqa: BLE001
                pass
            try:  # formhp-vramledger-1029: the peer card's self-test after its capture
                from flliper.srt import formhp_vram_ledger as _fvl

                _fvl.phase("capture")
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        self._ptrs = self._pointers()
        if self.loop is not None:
            self._register_loop()
        self.capture_ms = (time.perf_counter() - t0) * 1e3

    def _capture_plain(self, pool: Any) -> None:
        """v100-1226 (FORMHP-PLAIN-ROUND): the second recordings, into the same pool. One that fails takes only them down."""
        free = _device_free_bytes(self.device)
        prog = None
        try:
            for r in sorted(self.plain_programs, reverse=True):
                prog = self.plain_programs[r]
                with memop_gate_off(self.kernels):
                    prog.run()
                torch.cuda.synchronize(self.device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, capture_error_mode="thread_local"):
                    prog.run()
                self.plain_graphs[r] = g
        except Exception as exc:  # noqa: BLE001 -- every round then replays the recording with the steps, as before
            logger.error("FORMHP-PLAIN-ROUND OFF rank %d: rows %s, op %s: %s: %s", self.exchange.rank, prog and prog.rows, prog and prog.op, type(exc).__name__, exc)
            self.plain_programs, self.plain_graphs, self.plain_now = {}, {}, False
            return
        logger.info("FORMHP-PLAIN-ROUND ON rank %d: rounds of %s rows are recorded once more without the steps for experts in host RAM, %.1f MiB (booked with the steps); a round the host has announced with "
                    "none for this card replays them (loop_plain= counts these; %s=0 in the switch file = the steps in every round)", self.exchange.rank, ",".join(map(str, sorted(self.plain_graphs))),
                    ((free or 0) - (_device_free_bytes(self.device) or 0)) / 2**20, PLAIN_ENV)

    # -- the deadlines (formhp-bootwindow-1125 (191b)) ----------------------------------------------------------------------------
    @property
    def deadline_s(self) -> float:
        """The host-side request deadline of this driver: serving, or the boot's while the host's boot marker stands."""
        return _boot_window.deadline(self._deadline_serving_s, rank=getattr(self.exchange, "rank", "?"))

    @deadline_s.setter
    def deadline_s(self, v: float) -> None:
        self._deadline_serving_s = float(v)

    @property
    def guard_s(self) -> float:
        return _boot_window.guard(self._guard_serving_s, rank=getattr(self.exchange, "rank", "?"))

    @guard_s.setter
    def guard_s(self, v: float) -> None:
        self._guard_serving_s = float(v)

    # -- the round ---------------------------------------------------------------------------------------------------------------
    def _rows_of_request(self, round_no: int) -> Optional[int]:
        """ONE host read of layer 0's request header. A header that is not this round's single-chunk decode request at a captured row
        count declines (the eager loop then serves -- or refuses by name -- this round)."""
        ex, g = self.exchange, self.exchange.geometry
        h_seq, h_chunk, h_n, h_rows = ex._read_header(g.peer_req_slot(0))
        if h_seq != seq_of(round_no, 0, g.layers_per_round) or h_chunk != 0 or h_n != 1 or h_rows not in self.programs:
            return None
        return int(h_rows)

    def _arm_state(self, round_no: int) -> None:
        """The per-round device / host words every replay starts from (classic and pre-armed): round, abort word, mirror, started word, and
        (formhp-peerpipe-1026) the arm words of layer 0's wait: the control inbox flag offset + the next record this peer wants."""
        self.check_unmoved()
        self.state.clear_dry()
        if self.loop is None:  # formhp-pkge-1027: with the C++ loop the engine copies round / abort / arm words itself (pinned -> device)
            self.state.set_round(round_no)
            self.state.d_state[ST_ABORT].fill_(0)
        _mirror_store(self.mirror.ptr, 0)
        _mirror_store(self.started_ptr, 0)
        if self.loop is None and self.prearm_capable:
            off, want, hdr = self._arm_words()
            self._h_arm[0], self._h_arm[1], self._h_arm[2] = off, want, hdr
            self.arm.copy_(self._h_arm, non_blocking=True)

    def serve_round(self) -> Optional[int]:
        if self.loop is not None:  # formhp-pkge-1027: the request is visible; the engine arms (passes at once) and hands off in C++
            return self._serve_cpp(prearmed=False, stop=None)
        rt = self.peer
        cur = rt._cursor
        if cur.next_layer != 0 or cur.broken is not None:
            return None
        round_no = cur.round
        t_arm0 = time.perf_counter()
        rows = self._rows_of_request(round_no)
        if rows is None:
            self.declined += 1
            self.last_decline = "no_row_count"
            return None
        try:
            self._arm_state(round_no)
            if self.clock is not None:
                self.clock.before(round_no)
            arm_s = time.perf_counter() - t_arm0
            t0 = self.clock_fn()
            tw0 = time.perf_counter()
            gone = self._run(rows, round_no, t0)
            wall_s = time.perf_counter() - tw0
            soft = self._verdict(rows, round_no, gone, self.clock_fn() - t0)
        except BaseException as exc:
            cur.broken = exc
            self.errors.append(exc)
            raise
        if soft is not None:  # the request was visible and checked, yet layer 0 declined it (not consumed): the eager loop serves it
            self.soft_declines[SOFT_NAMES.get(soft, str(soft))] = self.soft_declines.get(SOFT_NAMES.get(soft, str(soft)), 0) + 1
            self.last_decline = SOFT_NAMES.get(soft, str(soft))
            self.declined += 1
            return None
        cur.advance_round()
        self.replays += 1
        self.rows_pred = rows
        if self.clock is not None:
            self.clock.arm_skipped, self.clock.ctrl_rate = self.arm_skipped, self.ctrl_rate
            self.clock.ack_busy = getattr(self, "ack_polls_busy", 0)  # formhp-pdconcfix-1030
            self.clock.blind_polls = tuple(self.__dict__.get("blind_polls", (0, 0, 0)))   # formhp-nohalt-1120 instrument
            self.clock.held = tuple(self.held.values())
            self.clock.after(rows=rows, wall_s=wall_s, arm_s=arm_s, replays=self.replays, eager_rounds=self.declined,
                             prearmed=self.prearmed, soft=self.soft_declines)
        return rows

    # -- formhp-peerpipe-1026 (D2b): the pre-armed round -----------------------------------------------------------------------
    def serve_round_prearmed(self, stop: Optional[Callable[[], bool]]) -> Any:
        """Launch the round graph of the predicted row count BEFORE the host's request exists (Basalt's peer kernel started ahead of the
        host graph); layer 0 spins on the device. Returns the rows of a served round, ``"stop"`` (released while idle: stop()), ``"declined"``
        (the request needs another program -- rows / prefill / a pending control record: not consumed, the classic path serves it) or
        ``"classic"`` (not armed: no prediction yet, self-test failed, mid-round)."""
        rt = self.peer
        cur = rt._cursor
        if self.loop is not None:
            # formhp-pkge-1027: armed EVERY round -- a decline ends in the one-kernel arm graph (nothing drains), so the record share no
            # longer decides; the first guess of the rows is corrected inside the engine (soft ROWS -> re-arm with the header's rows)
            if not self.prearm_ok or cur.next_layer != 0 or cur.broken is not None:
                return "classic"
            pw = _peerwake.peer_wake()
            if pw is not None and pw.idle_signalled():
                # formhp-idleloop-1112: the host said IDLE (and no BUSY since): arming now would put a spin on the card for nothing. The classic wait BLOCKS on the
                # wake; the host's BUSY (or a control record) brings the peer back here.
                self.idle_blocked = getattr(self, "idle_blocked", 0) + 1
                return "classic"
            return self._serve_cpp(prearmed=True, stop=stop)
        # formhp-idleloop-1112: the Python-driver fallback arms a graph ONLY over a visible request now (serve_round -> _serve_rest starts the round
        # once the host's request is in the window). An armed full graph that DECLINES leaves its remaining layers draining over zeros -- a GEMM chain
        # with no window -- which is exactly what the idle round must not do. FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH=1 restores the old pre-arm. The
        # C++ branch above is byte-equivalent either way: its arm graph is one kernel and the body graph already waits for the started word.
        if not prearm_fullgraph_on():
            if not getattr(self, "_idleload_noted", False):
                self._idleload_noted = True
                logger.info("FORMHP-PEERGRAPH IDLELOAD python fallback: full-graph pre-arm OFF (an armed graph that declines drains the GEMM chain "
                            "over zeros with no window; FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH=1 = the old pre-arm)")
            return "classic"
        rows = self.rows_pred
        if not self.prearm_ok or cur.next_layer != 0 or cur.broken is not None or rows not in self.programs or (
                self.capture_graphs and rows not in self.graphs):
            return "classic"
        if not self.arm_worthwhile():  # formhp-peerrtt-1027: records come with most rounds -- an armed decline costs more than arming saves
            self.arm_skipped += 1
            return "classic"
        round_no = cur.round
        try:
            self._arm_state(round_no)
            if self.clock is not None:
                self.clock.before(round_no)
            t0 = self.clock_fn()
            tw0 = time.perf_counter()
            gone = self._run_prearmed(rows, round_no, t0, stop)
            wall_s = time.perf_counter() - tw0
            soft = self._verdict(rows, round_no, gone, self.clock_fn() - t0)
        except BaseException as exc:
            cur.broken = exc
            self.errors.append(exc)
            raise
        if soft is not None:
            name = SOFT_NAMES.get(soft, str(soft))
            self.soft_declines[name] = self.soft_declines.get(name, 0) + 1
            self.last_decline = name
            if soft == SOFT_CTRL and not self._take_ack_release():
                self.note_ctrl(True)
                self._ctrl_noted = True  # the classic wait loop that follows applies this very record: one observation, not two
            if self.clock is not None:
                self.clock.after_decline(name)
            return {SOFT_STOP: "stop", SOFT_IDLE: "classic"}.get(soft, "declined")
        self.note_ctrl(False)
        cur.advance_round()
        self.replays += 1
        self.prearmed += 1
        if self.clock is not None:
            self.clock.arm_skipped, self.clock.ctrl_rate = self.arm_skipped, self.ctrl_rate
            self.clock.ack_busy = getattr(self, "ack_polls_busy", 0)  # formhp-pdconcfix-1030
            self.clock.blind_polls = tuple(self.__dict__.get("blind_polls", (0, 0, 0)))   # formhp-nohalt-1120 instrument
            self.clock.held = tuple(self.held.values())
            self.clock.after(rows=rows, wall_s=wall_s, arm_s=0.0, replays=self.replays, eager_rounds=self.declined,
                             prearmed=self.prearmed, soft=self.soft_declines)
        return rows

    def _waiter(self) -> _RoundWaiter:
        if self._round_waiter is None:
            self._round_waiter = _RoundWaiter(self.device, f"formhp-peerwait-{self.exchange.rank}")
        return self._round_waiter

    def _launch(self, rows: int, *, side: bool, failed: List[BaseException]) -> Tuple[threading.Event, Any]:
        """Launch the round: a replay (on the arm stream when ``side``: nothing the driver enqueues later may queue behind an idle spin), or
        the eager program on a worker thread in a CPU world. Returns (fin, event or None): ``fin`` is set once the round has ended (a
        failure is in ``failed`` by then) -- the driver sleeps on it (formhp-peersleep-1027)."""
        fin = threading.Event()
        self._follow_plain()
        plain = None if side else self._plain_of(rows)       # (``side``: launched before the request, the host has not announced the round yet)
        if plain is not None and not self._nothing_in_ram(self.peer._cursor.round):
            plain = None
        if self.clock is not None and plain is not None:
            self.clock.loop_stats["plain"] = self.clock.loop_stats.get("plain", 0) + 1
        if self.capture_graphs:
            self._follow_one_start()
            if side and self._arm_stream is not None:
                cur_s = torch.cuda.current_stream(self.device)
                self._arm_stream.wait_stream(cur_s)  # the arm words / state fills / tier-map edits are in before layer 0 reads them
                with torch.cuda.stream(self._arm_stream):
                    self._round_graph(rows).replay()
                    ev = torch.cuda.Event(blocking=True)
                    ev.record()
                self._waiter().post(ev, fin, failed)
                return fin, ev
            (plain or self._round_graph(rows)).replay()
            ev = torch.cuda.Event(blocking=True)
            ev.record()
            self._waiter().post(ev, fin, failed)
            return fin, None

        def body() -> None:
            try:
                (plain or self.programs[rows]).run()
            except BaseException as exc:  # noqa: BLE001 -- re-raised on the driver thread
                failed.append(exc)
            finally:
                fin.set()

        th = threading.Thread(target=body, name=f"formhp-peergraph-{self.exchange.rank}", daemon=True)
        th.start()
        return fin, None

    def _run_prearmed(self, rows: int, round_no: int, t0: float, stop: Optional[Callable[[], bool]]) -> Optional[str]:
        """Wait for a pre-armed round, asleep on its end (formhp-peersleep-1027: woken every ``liveness_every_s`` for the checks).
        Idle (layer 0 not passed, the device's started word not yet round + 1): every ``liveness_every_s`` ask the board (host gone -> PEER_GONE into the mirror) and ``stop()`` (-> the soft STOP word: the idle spin
        leaves, nothing consumed). In-round: as ``_run`` (liveness, the guard counted from the start of the round)."""
        failed: List[BaseException] = []
        fin, ev = self._launch(rows, side=True, failed=failed)
        live = getattr(self.exchange, "liveness", None)
        host = self.exchange.geometry.host_rank
        seq0 = seq_of(round_no, 0, self.layers)
        want = round_no + 1
        next_check = t0
        gone: Optional[str] = None
        released = guarded = False
        t_started: Optional[float] = None
        t_mirror: Optional[float] = None    # B2: EVERY release stamps this (the _run_cpp_wait pattern) -- a node that parks after a soft release / gone has no started word, and the old guarded/t_guard chain (which needs t_started) would wait without end
        wd = self._idle_watchdog()  # formhp-pfwarm-1030: the second, CUDA-free releaser of this idle spin
        if wd is not None:
            wd.arm(round_no, seq0, want)
            self._release_if_inflight_done(wd)
        try:
            while not fin.is_set():
                now = self.clock_fn()
                if wd is not None:
                    wd.beat_now()
                    if not released and wd.released_by in ("watchdog", "event", "inflight", "bell"):
                        released = True     # the watchdog's soft IDLE went out while this thread was stuck: the guard counts from here
                        t_mirror = t_mirror or now
                if t_started is None and _mirror_load(self.started_ptr) == want:
                    t_started = now
                if now >= next_check:
                    next_check = now + self.liveness_every_s
                    if gone is None and live is not None:
                        why = live(host)
                        if why is not None:
                            gone = why
                            t_mirror = t_mirror or now
                            _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_PEER_GONE"], C["FORMHP_PARTICIPANT_HOST"], seq0))
                    if not released and gone is None and t_started is None:
                        if stop is not None and stop():
                            released = True
                            t_mirror = t_mirror or now
                            self._soft_release(wd, soft_word(SOFT_STOP, seq0))
                        elif self._ack_release_due():
                            released = True  # formhp-ackrel-1028: the record's ack goes out now, not with the next request
                            t_mirror = t_mirror or now
                            if self._soft_release(wd, soft_word(SOFT_CTRL, seq0)):
                                self._ack_released = True
                        elif self.idle_release_s > 0.0 and now - t0 > self.idle_release_s:
                            released = True  # an idle server: give the card back its idle state (the next round arms classically)
                            t_mirror = t_mirror or now
                            self._soft_release(wd, soft_word(SOFT_IDLE, seq0))
                if t_started is not None and not guarded and now - t_started > self.guard_s:
                    guarded = True
                    t_mirror = t_mirror or now
                    _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_HOST_RELEASE"], C["FORMHP_WHO_WATCHDOG"], seq0))
                if t_mirror is not None and now - t_mirror > self.guard_s:   # formhp-spinwait-1110 (B2): every release stamps t_mirror, so a parked node is bounded WITHOUT a started word; then a named raise
                    raise FormhpPeerDeadline(host, "arrival", f"the python round driver (pre-armed): round {round_no} did not end within {self.guard_s:.1f} s of the "
                                             "mirror release (a parked memop node or a wedged kernel; FORMHP-PEERWAIT lines name the release)", now - (t_started or t0))
                fin.wait(self.liveness_every_s)
        finally:
            if wd is not None:
                wd.disarm()
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)  # later driver work (control records) is ordered behind the round
        if failed:
            raise failed[0]
        return gone

    def prearm_selftest(self, *, settle_s: float = 0.02, timeout_s: float = 2.0) -> Tuple[bool, str]:
        """Boot self-test of the pre-armed round (before the boot agreement: no request can exist): arm the smallest graph, let layer 0
        spin, release it through the mirror with the soft STOP word, and require: it did not end by itself, it left within ``timeout_s``,
        the verdict is the soft STOP, nothing was consumed (started word 0). A spin that does not leave is a wedged kernel that would later
        consume a real request: :class:`FormhpPeerPrearmWedged` (the boot stops by name)."""
        if not self.prearm_capable:
            return False, self.prearm_why
        if self.loop is not None:
            return self._prearm_selftest_cpp(settle_s=settle_s, timeout_s=timeout_s)
        rows = min(self.rows)
        round_no = self.peer._cursor.round
        self._arm_state(round_no)
        failed: List[BaseException] = []
        t0 = time.perf_counter()
        fin, ev = self._launch(rows, side=True, failed=failed)
        ended_early = fin.wait(max(0.0, settle_s - (time.perf_counter() - t0)))
        t_rel = time.perf_counter()
        _mirror_store(self.mirror.ptr, soft_word(SOFT_STOP, seq_of(round_no, 0, self.layers)))
        if not fin.wait(timeout_s):
            raise FormhpPeerPrearmWedged(
                f"peer rank {self.exchange.rank}: the pre-armed layer-0 spin did not leave within {timeout_s:.1f} s of the mirror release "
                "(the device does not see the mapped abort word): a pre-armed or classic round could not be released either. "
                "FLLIPER_FORMHP_PEER_PREARM=0 keeps the classic arm; the abort-mirror visibility must be fixed first.")
        release_us = (time.perf_counter() - t_rel) * 1e6
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)
            torch.cuda.synchronize(self.device)
        if failed:
            return False, f"{type(failed[0]).__name__}: {failed[0]}"
        st = [int(v) for v in self._h_state.tolist()]
        code = soft_code(st[ST_ABORT])
        started = _mirror_load(self.started_ptr)
        self.state.d_state[ST_ABORT].fill_(0)
        _mirror_store(self.mirror.ptr, 0)
        _mirror_store(self.started_ptr, 0)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if ended_early:
            return False, f"the armed round ended before the release (abort word {describe_abort(st[ST_ABORT])})"
        if code != SOFT_STOP or started != 0:
            return False, f"verdict {describe_abort(st[ST_ABORT])} started={started}, expected the soft STOP with nothing consumed"
        return True, f"idle spin released by the mirror in {release_us:.0f} us, rows {rows}"

    def _run(self, rows: int, round_no: int, t0: float) -> Optional[str]:
        """Launch the round (replay, or the eager program in a CPU world) and wait for it with the liveness check; returns the board's
        reason when the host was declared gone during the round (the mirror was written, the device spin left)."""
        failed: List[BaseException] = []
        # a CPU world (tests): the same program, eagerly, on a worker thread -- the simulated kernels block in their spin exactly like the
        # device, so the liveness / guard loop below runs against a live round as it does behind a replay
        fin, _ev = self._launch(rows, side=False, failed=failed)
        live = getattr(self.exchange, "liveness", None)
        host = self.exchange.geometry.host_rank
        next_live = t0 + self.liveness_every_s
        gone: Optional[str] = None
        guarded = False
        t_guard = 0.0
        while not fin.is_set():
            now = self.clock_fn()
            if gone is None and live is not None and now >= next_live:
                next_live = now + self.liveness_every_s
                why = live(host)
                if why is not None:
                    gone = why
                    _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_PEER_GONE"], C["FORMHP_PARTICIPANT_HOST"],
                                                                seq_of(round_no, 0, self.layers)))
            if not guarded and now - t0 > self.guard_s:
                guarded = True  # the device deadline should have ended the round long ago: release the spin by hand
                t_guard = now
                _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_HOST_RELEASE"], C["FORMHP_WHO_WATCHDOG"],
                                                            seq_of(round_no, 0, self.layers)))
            if guarded and now - t_guard > self.guard_s:   # formhp-spinwait-1110 (re-review (c)): the release itself is bounded -- it never waits for ever
                raise FormhpPeerDeadline(host, "arrival", f"the python round driver: round {round_no} did not end within {self.guard_s:.1f} s of the guard's "
                                         "mirror release (a parked memop node or a wedged kernel; FORMHP-PEERWAIT lines name the release)", now - t0)
            fin.wait(self.liveness_every_s)  # formhp-peersleep-1027: asleep on the round's end, not a time.sleep(0) spin on ev.query
        if failed:
            raise failed[0]
        return gone

    # -- formhp-pkge-1027: rounds through the C++ loop ------------------------------------------------------------------------------
    def _serve_cpp(self, *, prearmed: bool, stop: Optional[Callable[[], bool]]) -> Any:
        """One round through the engine. ``prearmed``: called at the round boundary before the request exists (returns rows / "stop" /
        "declined" / "classic" like ``serve_round_prearmed``); else the request is visible (returns rows or None like ``serve_round``)."""
        rt = self.peer
        cur = rt._cursor
        if cur.next_layer != 0 or cur.broken is not None:
            return "classic" if prearmed else None
        round_no = cur.round
        if not prearmed and self._cpp_decline is not None and self._cpp_decline[0] == round_no:
            # this very request already declined as another program (prefill chunks / a row count no graph covers): the eager loop
            self.last_decline = "chunks_or_rows"
            self._cpp_decline = None
            self.declined += 1
            return None
        rows = self.rows_pred if self.rows_pred in self.programs else self.rows[0]
        t_arm0 = time.perf_counter()
        try:
            self._arm_state(round_no)
            if self.clock is not None:
                self.clock.before(round_no)
            arm_s = time.perf_counter() - t_arm0
            t0 = self.clock_fn()
            tw0 = time.perf_counter()
            gone, res = self._run_cpp(rows, round_no, t0, stop, idle=prearmed)
            wall_s = time.perf_counter() - tw0
            soft = self._verdict(int(res.rows), round_no, gone, self.clock_fn() - t0, served=res.status == LOOP_SERVED)
        except BaseException as exc:
            cur.broken = exc
            self.errors.append(exc)
            raise
        if soft is not None:
            name = SOFT_NAMES.get(soft, str(soft))
            self.soft_declines[name] = self.soft_declines.get(name, 0) + 1
            self.last_decline = name
            if soft in (SOFT_CHUNKS, SOFT_ROWS):
                self._cpp_decline = (round_no, soft)
            if prearmed and soft == SOFT_CTRL and not self._take_ack_release():
                self.note_ctrl(True)
                self._ctrl_noted = True  # the classic wait loop that follows applies this very record: one observation, not two
            if self.clock is not None:
                self.clock.after_decline(name)
            if prearmed:
                return {SOFT_STOP: "stop", SOFT_IDLE: "classic"}.get(soft, "declined")
            self.declined += 1
            return None
        if prearmed:
            self.note_ctrl(False)
        rows = int(res.rows)
        cur.advance_round()
        self.replays += 1
        if prearmed:
            self.prearmed += 1
        self.rows_pred = rows
        if self.clock is not None:
            self.clock.arm_skipped, self.clock.ctrl_rate = self.arm_skipped, self.ctrl_rate
            self.clock.ack_busy = getattr(self, "ack_polls_busy", 0)  # formhp-pdconcfix-1030
            self.clock.blind_polls = tuple(self.__dict__.get("blind_polls", (0, 0, 0)))   # formhp-nohalt-1120 instrument
            self.clock.held = tuple(self.held.values())
            self.clock.loop_name = "cpp"
            if getattr(self.clock, "_sampling", False):
                try:
                    self.clock.loop_stats = self.loop.stats()
                except Exception:  # noqa: BLE001 -- an instrument never breaks the serve loop
                    pass
            ho = (res.t_body_ns - res.t_started_ns) / 1e3 if res.handoff else None
            lead = (res.t_started_ns - res.t_armed_ns) / 1e6 if res.handoff and res.t_started_ns >= res.t_armed_ns else None
            self.clock.after(rows=rows, wall_s=wall_s, arm_s=0.0 if prearmed else arm_s, replays=self.replays, eager_rounds=self.declined,
                             prearmed=self.prearmed, soft=self.soft_declines, handoff_us=ho, lead_ms=lead)
        return rows

    def _run_cpp(self, rows: int, round_no: int, t0: float, stop: Optional[Callable[[], bool]], *, idle: bool
                 ) -> Tuple[Optional[str], LoopResultC]:
        """Submit the round and sleep in the engine's wait (GIL released), woken every ``liveness_every_s`` for the checks: liveness (host
        gone -> PEER_GONE into the mirror), while not started ``stop()`` / the idle release (soft words, pre-armed only) or the request
        deadline (a visible request the device does not take: DEADLINE_REQ), once started the guard (HOST_RELEASE). The engine itself
        never decides on liveness: the mirror ends the device spin, the engine sees the arm / body end and answers."""
        lp = self.loop
        self._follow_one_start()
        self._follow_plain()
        lp.order()
        rc = lp.submit(round_no, rows, self._arm_words())
        if rc != 0:
            raise FormhpForwardError(f"peer rank {self.exchange.rank}: the C++ peer loop refused round {round_no} rows {rows}: "
                                     f"{LOOP_SUBMIT_ERRORS.get(rc, rc)}")
        live = getattr(self.exchange, "liveness", None)
        host = self.exchange.geometry.host_rank
        seq0 = seq_of(round_no, 0, self.layers)
        want = round_no + 1
        period = self.liveness_every_s
        next_check = t0
        wd = self._idle_watchdog() if idle else None  # formhp-pfwarm-1030: the second, CUDA-free releaser of an idle armed spin
        # formhp-idleloop-1112: EVENT mode (no engine-wait period) when the host's wake is complete. Order (review of ce24fc8e68): the hooks are installed and the mode is
        # decided; the watchdog is armed (a FRESH ``released_by``: before, an EOF between the target and the arm met the previous round's stale "bell" and stored nothing);
        # only then ``_cpp_round`` -- the hooks' target -- is set, and ONE state check closes the window of every event that came before it (EOF / STOP / lane P failure
        # change the state before they call their hook: either the hook finds the round, or this check sees the state).
        self._wake_gone = None
        self._wake_end = None   # nemochonk-1219 (m1x): which host-end hook ended this round (the FORMHP-PEERWAIT STATE line below)
        ev_why = self._event_mode_why(idle, wd)
        if ev_why is None:
            self._hook_wake_closed()
            ev_why = self._event_mode_why(idle, wd)
        ev = ev_why is None
        if wd is not None:
            wd.arm(round_no, seq0, want, event=ev)
            self._release_if_inflight_done(wd)
            self._release_if_idle_signalled(wd)   # formhp-idleloop-1112
        self._cpp_round = (seq0, want, bool(idle))
        if ev:
            self._release_if_wake_ended()
        self._note_wait_mode(ev, ev_why, idle)
        try:
            if ev:
                gone, res = self._run_cpp_wait_events(lp, round_no, t0, idle=idle, live=live, host=host, seq0=seq0, want=want)
            else:
                gone, res = self._run_cpp_wait(lp, round_no, t0, stop, idle=idle, wd=wd, live=live, host=host, seq0=seq0, want=want,
                                               period=period, next_check=next_check)
        finally:
            self._cpp_round = None
            if wd is not None:
                wd.disarm()
        if self.memop_on and (gone is not None or getattr(self, "_wake_end", None)):
            self._memop_state_line(round_no, rows, res, gone or f"host end ({self._wake_end})")
        failed = lp.take_failed()
        if failed is not None:
            raise failed
        if res.status == LOOP_ERROR:
            raise FormhpForwardError(
                f"peer rank {self.exchange.rank}: the C++ peer loop's {LOOP_OPS.get(int(res.error_op), res.error_op)} returned "
                f"{int(res.error_code)} (round {round_no}, rows {int(res.rows)})")
        return gone, res

    def _memop_state_line(self, round_no: int, rows: int, res: Any, why: str) -> None:
        """nemochonk-1219 (m1x): ONE line when a round of the C++ loop was ended by the HOST'S END (EOF / stop / gone) with the memop on -- the state a parked node leaves
        behind and no other line names: the request flag against this round's layer-0 use, the request header in the slot, what the release found and wrote, the engine's
        row fixes, the device words. The signature of 19.12. (a declined request lowered under a re-armed node) reads here as 'header of THIS round in the slot, flag
        OLDER than its use, row_fixes >= 1'. After the engine answered (nothing parked any more); never raises, never waits beyond the bounded flag read."""
        try:
            ex, g = self.exchange, self.exchange.geometry
            st = [int(v) & ((1 << 64) - 1) for v in self._h_state.tolist()]
            use0 = int(ex._use(round_no, 0, 0)) & 0xFFFFFFFF
            seq0 = seq_of(round_no, 0, self.layers)
            flag = self._flag_now()
            try:
                hdr = tuple(int(x) for x in ex._read_header(g.peer_req_slot(0)))
            except Exception as exc:  # noqa: BLE001 -- an instrument
                hdr = (f"unreadable: {type(exc).__name__}",)
            here = len(hdr) == 4 and hdr[0] == seq0
            newer = flag >= 0 and seq_not_older(flag, use0)
            if here and not newer:
                verdict = "the request of THIS round is in the slot but the flag is OLDER than its use -- a lowered / overwritten request (a node parked on it)"
            elif here:
                verdict = "the request of this round stands"
            else:
                verdict = "no request of this round"
            exp = peerwait_expect(int(self.ep.counter_base), int(self.ep.layers_per_round), int(self.ep.max_uses_per_window))
            node = "-" if exp is None or flag < 0 else ("passes" if ((flag >> exp[0]) & 1) == exp[1] else "parks")
            rel = self.memop_release
            logger.warning("%s STATE rank=%s round=%s why=%s rows=%s->%s status=%s row_fixes=%s started=%s (want %s) flag=%#x use0=%#x header=%s: %s; layer-0 node %s; "
                           "release[%s] d_state=%s mirror=%#x engine=%s", PEERWAIT_TAG, ex.rank, round_no, why, rows, int(res.rows), int(res.status),
                           int(res.row_fixes), _mirror_load(self.started_ptr), round_no + 1, flag & 0xFFFFFFFF if flag >= 0 else 0xFFFFFFFF, use0, hdr, verdict, node,
                           rel.state() if rel is not None else "-", [hex(v) for v in st[:8]], _mirror_load(self.mirror.ptr), self.loop.stats() if self.loop is not None else {})
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the peer's end
            logger.warning("%s STATE rank=%s round=%s: not readable (%s: %s)", PEERWAIT_TAG, getattr(self.exchange, "rank", "?"), round_no, type(exc).__name__, exc)

    def _event_mode_why(self, idle: bool, wd: Optional["IdleSpinWatchdog"]) -> Optional[str]:
        """formhp-idleloop-1112: does the engine wait of this round run without a period? None = yes (event mode), else the NAMED reason it keeps the old tick loop. Only with the
        host's wake complete (``armed``: idle edge + control publish announced, a live connection), no stop source pending, lane P not failed (lanes are fine: a lane P failure
        is an event, ``PeerLanes.p_error_hooks``), and -- for an idle armed round -- both a watchdog (the hook of the host's IDLE / EOF releases through it) and the kernel's idle
        control event (a record's ack is then released by the event, not by the tick's fallback)."""
        pw = _peerwake.peer_wake()
        if pw is None:
            return "no wake"
        if not pw.armed:
            return "wake incomplete"
        if pw.stop_pending:   # a stop source fired: the old tick loop (it evaluates stop() and the hold's deadline)
            return "stop pending"
        lanes = getattr(getattr(self, "peer", None), "lanes", None)
        if _lanes_ended(lanes):
            return "lane P failed or lanes stopping"
        if idle and wd is None:
            return "idle round without watchdog"
        if idle and getattr(self, "idle_ctrl_event", None) is None:
            return "idle round without the kernel's control event"
        if idle and getattr(self, "_armed_blind", False):
            # qwen-1224: a record for a later round is held, the kernel was told not to watch the inbox (:meth:`_arm_words`). When the host makes it due at once (``restamp_now``: its RUN ended before that
            # round) no event says so to an armed round -- the tick looks itself (:meth:`_ack_release_due`), as a V100's wait does
            return "armed blind beside a held record"
        return None

    def _event_mode(self, idle: bool, wd: Optional["IdleSpinWatchdog"]) -> bool:
        return self._event_mode_why(idle, wd) is None

    def _note_wait_mode(self, ev: bool, why: Optional[str], idle: bool) -> None:
        """One counter per mode (``event`` / ``tick: <reason>``) and one line at the first round of each and every 4096th: the boot shows how often the period-free wait is taken."""
        cnt = self.__dict__.setdefault("_wait_modes", {})
        key = "event" if ev else f"tick: {why}"
        cnt[key] = cnt.get(key, 0) + 1
        n = cnt[key]
        if n == 1 or n % 4096 == 0:
            logger.info("FORMHP-PEERWAIT rank %s: armed-round engine wait mode=%s idle=%s n=%d counts=%s", getattr(self.exchange, "rank", "?"), key, bool(idle), n,
                        {k: v for k, v in sorted(cnt.items())})

    def _release_if_wake_ended(self) -> None:
        """Right after ``_cpp_round`` is set: a host EOF / a stop source / a lane P failure that came BEFORE the hooks could find the round is read from the state (the same
        shape as :meth:`_release_if_idle_signalled`: a condition, not a poll). The hooks are idempotent."""
        pw = _peerwake.peer_wake()
        if pw is None or not pw.armed:
            self._wake_closed()
            return
        lanes = getattr(getattr(self, "peer", None), "lanes", None)
        if pw.stop_pending or _lanes_ended(lanes):
            self._wake_stop()

    def _hook_wake_closed(self) -> None:
        """Install this runtime's hooks on the peer wake (keyed by the runtime, so lane D's and lane P's runtimes each get theirs) and on the lanes' failure list."""
        pw = _peerwake.peer_wake()
        if pw is not None:
            pw.hook("closed", id(self), self._wake_closed)
            pw.hook("stop", id(self), self._wake_stop)
        lanes = getattr(getattr(self, "peer", None), "lanes", None)
        hooks = getattr(lanes, "p_error_hooks", None)
        if hooks is not None:
            hooks[id(self)] = self._wake_stop
        hooks = getattr(lanes, "p_stop_hooks", None)
        if hooks is not None:
            hooks[id(self)] = self._wake_stop

    def _wake_stop(self) -> None:
        """A stop source fired (board shutdown, the host's EXITED / ERROR, the held SIGTERM -- STOP byte or signal pipe, the wake's reader thread): an IDLE armed round that
        consumed nothing is released with soft IDLE so the classic loop (now polling: ``stop_pending``) evaluates stop(). A round with a request in flight is left to its own
        deadlines and ends normally; the loop sees the stop after it. No CUDA call."""
        cur = getattr(self, "_cpp_round", None)
        if cur is None:
            return
        seq0, want, idle = cur
        if not idle or _mirror_load(self.started_ptr) == want:
            return
        self._wake_end = "stop"
        wd = getattr(self, "_idle_wd", None)
        self._soft_release(wd, soft_word(SOFT_IDLE, seq0))

    def _wake_closed(self) -> None:
        """The host's connection ended (EOF / HUP, the wake's reader thread): end the round the engine is waiting on, with the word that fits -- the hard PEER_GONE once the
        round started or when a visible request is in flight (the in-round waits leave at once), soft IDLE for an idle armed round that consumed nothing (the classic loop,
        now without a wake, decides stop / liveness). No CUDA call. Nothing in flight: nothing to do (the next round's mode check sees the wake gone)."""
        cur = getattr(self, "_cpp_round", None)
        if cur is None:
            return
        seq0, want, idle = cur
        started = _mirror_load(self.started_ptr) == want
        self._wake_end = "eof"
        if started or not idle:
            self._wake_gone = "hard"
            _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_PEER_GONE"], C["FORMHP_PARTICIPANT_HOST"], seq0))
            return
        self._wake_gone = "soft"   # a clean end of the host (STOP, then EOF): the loop's own liveness verdict decides, no ERROR is invented here
        wd = getattr(self, "_idle_wd", None)
        self._soft_release(wd, soft_word(SOFT_IDLE, seq0))

    def _run_cpp_wait_events(self, lp: Any, round_no: int, t0: float, *, idle: bool, live: Any, host: int, seq0: int, want: int
                             ) -> Tuple[Optional[str], Any]:
        """formhp-idleloop-1112: the engine wait WITHOUT a period (nothing re-checks on its own, an end is an event).
        * an idle armed round (no request yet) waits for ever: it ends by the request on the device, by the host's IDLE / EOF (reader thread, ``IdleSpinWatchdog.release_idle``
          / :meth:`_wake_closed`), by a swap job's completion (``release_ctrl``) or by the kernel's own control event -- no stop() poll, no idle timer, no beat;
        * a round with a VISIBLE request keeps its two real deadlines, each as ONE wait on the remainder (never a period): the request must be taken within ``deadline_s``
          (else DEADLINE_REQ), a started round must end within ``guard_s`` (else HOST_RELEASE), and the engine must answer within ``guard_s`` of a release (else FormhpPeerDeadline).
        What this drops for an idle armed round: the host-side guard of a started round (the device's own in-round deadlines and the EOF stay) and ``stop()`` (the host's exit is the EOF).
        """
        if idle:
            res = lp.wait(LOOP_WAIT_FOREVER_S)
            while res is None:     # unreachable in practice (a huge number); a spurious return must not end the round
                res = lp.wait(LOOP_WAIT_FOREVER_S)
        else:
            now = self.clock_fn()
            res = lp.wait(max(0.0, self.deadline_s - (now - t0)))
            if res is None:
                if _mirror_load(self.started_ptr) == want:
                    res = lp.wait(self.guard_s)
                    if res is None:
                        _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_HOST_RELEASE"], C["FORMHP_WHO_WATCHDOG"], seq0))
                        res = lp.wait(self.guard_s)
                else:
                    _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_DEADLINE_REQ"], C["FORMHP_PARTICIPANT_HOST"], seq0))
                    res = lp.wait(self.guard_s)
                if res is None:
                    raise FormhpPeerDeadline(host, "arrival", f"the C++ peer loop did not answer round {round_no} within {self.guard_s:.1f} s "
                                             f"of the mirror release (engine stats {lp.stats()})", self.clock_fn() - t0)
        gone: Optional[str] = None
        wg = getattr(self, "_wake_gone", None)
        if wg:
            gone = live(host) if live is not None else None
            if not gone and wg == "hard":   # a round the host's end cut off in flight: named even when the board says nothing yet. A SOFT release (an idle round that consumed
                gone = "the host's wake connection ended (EOF)"   # nothing: STOP, then EOF) invents no reason -- a clean host exit must end EXITED, not ERROR
        return gone, res

    def _run_cpp_wait(self, lp: Any, round_no: int, t0: float, stop: Optional[Callable[[], bool]], *, idle: bool,
                      wd: Optional[IdleSpinWatchdog], live: Any, host: int, seq0: int, want: int, period: float, next_check: float
                      ) -> Tuple[Optional[str], Any]:
        """The wait loop of :meth:`_run_cpp` (formhp-pfwarm-1030: split out so the watchdog's arm / disarm brackets it)."""
        gone: Optional[str] = None
        released = guarded = False
        t_started: Optional[float] = None
        t_mirror: Optional[float] = None
        while True:
            res = lp.wait(period)
            if res is not None:
                break
            now = self.clock_fn()
            if wd is not None:
                wd.beat_now()
                if not released and wd.released_by in ("watchdog", "event", "inflight", "bell"):
                    released = True  # the watchdog's soft IDLE went out while this thread was stuck: the guard counts from here
                    t_mirror = t_mirror or now
            if t_started is None and _mirror_load(self.started_ptr) == want:
                t_started = now
            if gone is None and live is not None and now >= next_check:
                next_check = now + period
                why = live(host)
                if why is not None:
                    gone = why
                    t_mirror = t_mirror or now
                    _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_PEER_GONE"], C["FORMHP_PARTICIPANT_HOST"], seq0))
            if t_started is None and not released and gone is None:
                if idle:
                    if stop is not None and stop():
                        released = True
                        t_mirror = t_mirror or now
                        self._soft_release(wd, soft_word(SOFT_STOP, seq0))
                    elif self._ack_release_due():
                        released = True  # formhp-ackrel-1028: the record's ack goes out now, not with the next request
                        t_mirror = t_mirror or now
                        if self._soft_release(wd, soft_word(SOFT_CTRL, seq0)):
                            self._ack_released = True
                    elif self._idle_release_due(now, t0):
                        released = True  # an idle server: the card gets its idle state back (the next round arms classically)
                        t_mirror = t_mirror or now
                        self._soft_release(wd, soft_word(SOFT_IDLE, seq0))
                elif now - t0 > self.deadline_s:
                    released = True  # the request was visible to the host loop, the device never took it: the device deadline's word
                    t_mirror = t_mirror or now
                    _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_DEADLINE_REQ"], C["FORMHP_PARTICIPANT_HOST"], seq0))
            if t_started is not None and not guarded and now - t_started > self.guard_s:
                guarded = True
                t_mirror = t_mirror or now
                _mirror_store(self.mirror.ptr, D.abort_word(C["FORMHP_ABORT_HOST_RELEASE"], C["FORMHP_WHO_WATCHDOG"], seq0))
            if t_mirror is not None and now - t_mirror > self.guard_s:
                raise FormhpPeerDeadline(host, "arrival", f"the C++ peer loop did not answer round {round_no} within {self.guard_s:.1f} s "
                                         f"of the mirror release (engine stats {lp.stats()})", now - t0)
        return gone, res

    def _prearm_selftest_cpp(self, *, settle_s: float, timeout_s: float) -> Tuple[bool, str]:
        """``prearm_selftest`` through the engine: arm the smallest program, let it spin, release it with the soft STOP word; it must not
        end by itself, must leave within ``timeout_s`` as ARM_ENDED with the soft STOP and nothing consumed."""
        rows = min(self.rows)
        round_no = self.peer._cursor.round
        self._arm_state(round_no)
        lp = self.loop
        lp.order()
        rc = lp.submit(round_no, rows, self._arm_words())
        if rc != 0:
            return False, f"the C++ loop refused the self-test round: {LOOP_SUBMIT_ERRORS.get(rc, rc)}"
        res = lp.wait(settle_s)
        ended_early = res is not None
        t_rel = time.perf_counter()
        _mirror_store(self.mirror.ptr, soft_word(SOFT_STOP, seq_of(round_no, 0, self.layers)))
        if res is None:
            res = lp.wait(timeout_s)
        if res is None:
            raise FormhpPeerPrearmWedged(
                f"peer rank {self.exchange.rank}: the pre-armed layer-0 spin of the C++ loop did not leave within {timeout_s:.1f} s of the "
                "mirror release (the device does not see the mapped abort word). FLLIPER_FORMHP_PEER_PREARM=0 keeps the classic arm; the "
                "abort-mirror visibility must be fixed first.")
        release_us = (time.perf_counter() - t_rel) * 1e6
        failed = lp.take_failed()
        st = [int(v) for v in self._h_state.tolist()]
        code = soft_code(st[ST_ABORT])
        started = _mirror_load(self.started_ptr)
        self.state.d_state[ST_ABORT].fill_(0)
        _mirror_store(self.mirror.ptr, 0)
        _mirror_store(self.started_ptr, 0)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if failed is not None:
            return False, f"{type(failed).__name__}: {failed}"
        if res.status == LOOP_ERROR:
            return False, f"the C++ loop's {LOOP_OPS.get(int(res.error_op), res.error_op)} returned {int(res.error_code)}"
        if ended_early:
            return False, f"the armed round ended before the release (status {int(res.status)}, abort word {describe_abort(st[ST_ABORT])})"
        if res.status != LOOP_ARM_ENDED or code != SOFT_STOP or started != 0:
            return False, (f"status {int(res.status)} verdict {describe_abort(st[ST_ABORT])} started={started}, expected the arm graph to end "
                           "with the soft STOP and nothing consumed")
        return True, f"idle spin released by the mirror in {release_us:.0f} us, rows {rows} (C++ loop)"

    def _late_arrival_note(self, round_no: int, layer: int) -> str:
        """After a device deadline: ONE host read of the request flag (the kernel has ended, so a CPU-initiated read sees what landed).
        If the request IS there, the host did send and the running spin did not see the BAR1 write -- the in-kernel visibility failure
        of barlink-visibility-1023 (GPUDirect contract: a running kernel may observe stale data) -- and the message says so, with the
        A/B switch. Otherwise the host really was silent."""
        if not 0 <= layer < self.layers:
            return ""
        ex, g = self.exchange, self.exchange.geometry
        try:
            now = ex._read_u32(g.peer_req_arrive_flag(0))
        except Exception as exc:  # noqa: BLE001 -- a diagnostic read never masks the deadline itself
            return f" (flag re-read failed: {type(exc).__name__})"
        want = ex._use(round_no, layer, 0)
        if seq_not_older(now, want):
            return (f"; AFTER the kernel ended the flag reads {now} >= {want}: the host DID send, the running device spin did not see "
                    "its write (in-kernel visibility failure of the request window, barlink-visibility-1023) -- "
                    "FLLIPER_FORMHP_PEER_GRAPH=0 serves this peer from the eager loop")
        return f"; flag after the kernel {now} < {want}: the host really was silent"

    def _verdict(self, rows: int, round_no: int, gone: Optional[str], waited_s: float, *, served: bool = True) -> Optional[int]:
        """None = the round was served; a soft-decline code (formhp-peerpipe-1026: layer 0 did not consume the request); else raises.
        ``served=False`` (formhp-pkge-1027): the C++ loop's arm graph ended without a pass -- a clean abort word then is a contradiction."""
        st = [int(v) for v in self._h_state.tolist()]
        abort = st[ST_ABORT] & ((1 << 64) - 1)
        host = self.exchange.geometry.host_rank
        L = self.layers
        self._restore_declined_flag(st)   # formhp-spinwait-1110: a soft decline's request the device drain lowered goes back BEFORE the eager loop reads it
        if abort == 0 and not served:
            raise FormhpForwardError(
                f"peer rank {self.exchange.rank}: the C++ loop's arm graph (round {round_no}, rows {rows}) ended without a pass, yet the "
                f"snapshot's abort word is 0 (started word {_mirror_load(self.started_ptr)}, want {round_no + 1}): no verdict to name")
        if abort == 0:
            err = int(self._h_err[0])
            if err:
                raise TierMapError(
                    f"peer rank {self.exchange.rank}: router id(s) outside 0..{self.peer.tier_map.num_experts - 1} in round {round_no} "
                    "(counted on the device, the lookup was in no tier; the eager peer raises at the classify)")
            return None
        reason, who, aseq = (abort >> 56) & 0xFF, (abort >> 48) & 0xFF, abort & ((1 << 48) - 1)
        if reason == SOFT_REASON and gone is None:
            own = int(who) == SOFT_CTRL and (st[ST_HDR] & ((1 << 64) - 1)) == IDLE_CTRL_MAGIC
            if own:
                self._note_kernel_ctrl_exit()  # formhp-ackevent-1107: the kernel's own exit, not a decline of a request and not a tick release
            if int(who) == SOFT_CTRL and self._armed_held and self.reads_stamp and (own or not getattr(self, "_ack_released", False)):     # (.. or the tick's own release: the record was seen first there, too)
                self._note_held(own)
            return int(who)
        seq = st[C["FORMHP_DSTATE_SEQ"]]
        layer = (seq - round_no * L) % (1 << 32) if seq else -1
        wait_s = st[C["FORMHP_DSTATE_WAIT_NS"]] / 1e9
        live = getattr(self.exchange, "liveness", None)
        if gone is None and live is not None and reason in (C["FORMHP_ABORT_DEADLINE_REQ"], C["FORMHP_ABORT_HOST_RELEASE"]):
            gone = live(host)
        if gone is not None or reason == C["FORMHP_ABORT_PEER_GONE"]:
            raise FormhpPeerGone(host, "arrival", f"{gone or 'abort mirror'} (device window, layer {layer})", max(wait_s, waited_s))
        if abort == DRY_WORD:
            raise FormhpForwardError("peer device window replayed with the DRY sentinel armed (construction did not clear it)")
        if reason == C["FORMHP_ABORT_DEADLINE_REQ"]:
            use = st[C["FORMHP_DSTATE_LAST_VALUE"]]
            raise FormhpPeerDeadline(host, "arrival", f"request of seq {seq} (layer {layer} of round {round_no}) on slot 0 in the device "
                                     f"window; last flag value {use}{self._late_arrival_note(round_no, layer)}", wait_s)
        if reason == C["FORMHP_ABORT_HOST_RELEASE"]:
            # formhp-spinwait-1110 (7xc5c4): WHERE the round stood (the layer whose wait the guard's mirror word ended), the flag it saw, the memop state
            mst = peerwait_memop_state(self.kernels)
            logger.error("%s GUARD rank=%s round %s: ended at layer %s (seq %s), last flag value %#x, request flag word now %#x, memop %s", PEERWAIT_TAG,
                         self.exchange.rank, round_no, layer, seq, int(st[C["FORMHP_DSTATE_LAST_VALUE"]]) & 0xFFFFFFFFFFFFFFFF,
                         self._flag_now(), "on nodes=%s err=%s" % (mst[1], mst[2]) if mst is not None and self.memop_on else "off")
            raise FormhpPeerDeadline(host, "arrival", f"round {round_no} not done after the {self.guard_s:.1f} s guard (the device deadline "
                                     f"did not end it: a wedged kernel; stood at layer {layer}, memop {'on' if self.memop_on else 'off'})", waited_s)
        if reason == C["FORMHP_ABORT_PROTOCOL"]:
            v, hdr = st[C["FORMHP_DSTATE_LAST_VALUE"]], st[ST_HDR]
            h_seq, h_rows, h_chunk, h_n = (v >> 32) & 0xFFFFFFFF, v & 0xFFFFFFFF, (hdr >> 32) & 0xFFFFFFFF, hdr & 0xFFFFFFFF
            if h_seq == seq and h_chunk == 0 and h_n == 1:
                raise FormhpSequenceDisagreement(
                    f"layer {layer} window has {h_rows} rows, the pass started with {rows} (peer device window, round {round_no}).")
            raise FormhpHeaderMismatch(
                f"peer device window (rank {self.exchange.rank}, layer {layer} of round {round_no}): woke on a header with seq {h_seq} "
                f"chunk {h_chunk} n_chunks {h_n} rows {h_rows}, expected seq {seq} chunk 0 n_chunks 1 rows {rows}. A stale landing is not "
                "a delivery.")
        raise FormhpForwardError(f"peer device window aborted: {describe_abort(abort)} (who {who}, seq {aseq}; state {st})")


# ---------------------------------------------------------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------------------------------------------------------
def attach_peer_graph(peer: FormhpPeerRuntime, *, device: Any, rows: Optional[Sequence[int]] = None, lib: Any = None,
                      capture: Optional[bool] = None, mirror: Any = None,
                      kernels_factory: Optional[Callable[[PeerEndpointC], Any]] = None, windows: Sequence[int] = ()
                      ) -> Tuple[Optional[FormhpPeerGraphRuntime], Optional[str]]:
    """Build + capture the peer's device window and attach it (``peer.graph``). Every failure is a NAMED fall-back to the eager loop:
    one ``FORMHP-PEERGRAPH FALLBACK eager (<stage>)`` line, ``(None, reason)``. Success: one ``FORMHP-PEERGRAPH ON`` line. ``windows``: the row counts of whole decode windows (:func:`peer_plain_rows`)."""
    dev = torch.device(device)
    rank = peer.exchange.rank
    stage = "rows"
    gr: Optional[FormhpPeerGraphRuntime] = None
    try:
        rows_t = tuple(rows) if rows is not None else peer_graph_rows(peer.exchange.geometry.max_decode_rows)
        stage = "kernels"
        if lib is not None:
            check_abi(lib)  # an injected library is verified like the built one
        L = lib if lib is not None else peer_lib(process_build_profile())   # formhp-einecode LA11 (plan E14): a 1cat card builds the SAME sources with ITS profile (R1)
        stage = "mirror"
        if mirror is None and dev.type == "cuda":
            from flliper.srt.layers.moe.formhp_door_runtime import HostMemory

            mirror = HostMemory(64, backend="cuda")
        stage = "ackevent"
        idle_ev = idle_ctrl_event_of(L)  # formhp-ackevent-1107: a library without it keeps the tick release (named below)
        stage = "build"
        clock = peergraph_clock_from_env(peer.exchange.geometry.layers_per_round, dev, rank=rank,
                                         seat=peer.exchange.geometry.seat_of(rank))
        make_k = kernels_factory if kernels_factory is not None else (lambda ep: CudaPeerKernels(ep, lib=L))
        gr = FormhpPeerGraphRuntime(peer, kernels_factory=make_k, device=dev, rows=rows_t,
                                    capture=(dev.type == "cuda") if capture is None else capture, mirror=mirror, clock=clock, windows=windows)
        gr.idle_ctrl_event = idle_ev
        gr.reads_stamp = reads_stamp(L)
        logger.info("%s %s rank %d seat %d: %s", ACKEVENT_TAG, "ON" if idle_ev is not None and ack_release_on() else "OFF", rank, gr.seat,
                    "the idle armed kernel watches the control inbox and leaves on a pending COMMIT / LAND (no host tick)"
                    if idle_ev is not None and ack_release_on() else
                    ("FLLIPER_FORMHP_PEER_ACK_RELEASE=0" if idle_ev is not None else "library without the event: the tick release stays"))
        logger.info("%s rank %d seat %d: a table record for a LATER round %s (nemochonk-1222)", ACKEVENT_TAG, rank, gr.seat,
                    "holds no armed round: the kernel reads its round stamp" if getattr(L, "formhp_peer_ctrl_stamp", None) is not None else
                    "still ends an armed round (library without formhp_peer_ctrl_stamp): served again behind a blind arm")
        stage = "cls"
        if gr.cls_c is not None:  # formhp-peerchain-1029 (FORMHP-PEERCLS): before the capture (it fixes the program), named either way
            ok, why = gr.cls_selftest()
            gr.cls_why = ("PASSED: " if ok else "FAILED -> separate classify: ") + why
            (logger.info if ok else logger.warning)(
                "%s self-test %s rank %d seat %d: %s%s", CLS_TAG, "PASSED" if ok else "FAILED -> separate classify + where", rank, gr.seat,
                why, " -- classify + weight mask run inside the wait kernel (2 graph nodes fewer per layer); FLLIPER_FORMHP_PEER_CLS_FOLD=0 "
                "= the separate kernels" if ok else "")
        else:
            logger.info("%s OFF rank %d: %s (the separate classify + where)", CLS_TAG, rank, gr.cls_why)
        stage = "zcfold"
        pz = getattr(peer, "zc", None)
        if pz is not None and callable(getattr(pz, "fold_selftest", None)) and gr.src_bf16 and dev.type == "cuda":
            ok, why = pz.fold_selftest()  # formhp-d2d-1029 (FORMHP-ZC-FOLD): before the capture (it fixes the round's ZC nodes)
            from flliper.srt.layers.moe.formhp_zc import _fold_enabled

            lvl, text = zc_fold_line(ok, why, rank, gr.seat, enabled=_fold_enabled())
            getattr(logger, lvl)("%s", text)
        stage = "putgrid"
        if gr.putgrid_why == "not tested":  # formhp-d2d-1029 (FORMHP-PEERPUTGRID): before the capture (it fixes the put form)
            ok, why = gr.putgrid_selftest()
            (logger.info if ok else logger.warning)(
                "%s self-test %s rank %d seat %d: %s%s", PUTGRID_TAG, "PASSED" if ok else "FAILED -> one-block put", rank, gr.seat, why,
                " -- the partial put runs as a grid of up to 32 blocks (same stores, same flags); FLLIPER_FORMHP_PEER_PUT_GRID=0 = one block"
                if ok else "")
        else:
            logger.info("%s OFF rank %d: %s (the one-block put)", PUTGRID_TAG, rank, gr.putgrid_why)
        stage = "seatrows"
        if dev.type == "cuda" and hasattr(getattr(gr, "kernels", None), "put_one_ep"):  # qwen-v100-1223 (FORMHP-SEATROWS): a seat behind a slow link does not answer the rows it was not sent
            from flliper.srt.layers.moe import formhp_seat_rows as _seatrows

            _seatrows.arm_partner(gr.kernels, gr.ep, seat=int(gr.seat), n_peers=len(peer.exchange.geometry.peers), rank=rank, max_rows=int(gr.max_rows), device=dev)
            from flliper.srt.layers.moe import formhp_arrived as _arrived

            _arrived.arm_for(gr, peer, rank=rank, device=dev)  # FORMHP-ARRIVED: is a request complete behind its flag (never raises)
        stage = "pfpieces"
        if gr.capture_graphs and dev.type == "cuda":   # formhp-pf3080-1110: before the capture (its statics must exist; the pieces are captured behind the decode graphs)
            from flliper.srt import formhp_peer_pfgraph as _pfg

            try:   # formhp-v100set-1110 (review of pf3080 N4): a build that RAISES takes only the pieces down (named, loud), never the decode graph
                gr.pf = _pfg.build(gr, lib=L)   # None only with FLLIPER_FORMHP_PEER_PFGRAPH=0; a refusal stands off by name and counts
            except Exception as exc:  # noqa: BLE001 -- named; the decode graph still captures, the prefill windows run the eager loop
                gr.pf = None
                logger.error("%s ROT build FAILED rank %d seat %d: %s: %s -- the 3080 prefill pieces are NOT built, prefill windows run the eager loop (the decode graph stays; "
                             "the decode graph's soft declines count them)", _pfg.MARK, rank, gr.seat, type(exc).__name__, str(exc)[:300])
        stage = "capture"
        try:  # formhp-int-1027 FORMHP-208-PROBE
            from flliper.srt.distributed.device_communicators.barlink_user_region import probe208

            probe208(f"peer graph rank {rank}: after build (mirror + endpoint, put target = the BAR1 mapping in push mode)", dev)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        gr.capture()
        try:  # formhp-int-1027 FORMHP-208-PROBE
            from flliper.srt.distributed.device_communicators.barlink_user_region import probe208

            probe208(f"peer graph rank {rank}: after capture", dev)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        stage = "v100probe"
        # formhp-pf2b-v100probe-1124 (143): a 1Cat member measures ONE whole layer's expert pass on its card (its own view + pool views filled
        # through the arena's own calls), restores its arena and proves it -- before it serves. Not this card / off / a named failure: None.
        # Only a restore that cannot be proven raises (a member whose arena differs from the host's tables must not serve).
        from flliper.srt import formhp_pf2b_v100probe as _v100probe

        _v100probe.at_member_boot(peer, rank=rank, log=logger.info)
        stage = "prearm"
        if gr.prearm_capable:  # formhp-peerpipe-1026 (D2b): boot self-test of the pre-armed round, named line either way
            ok, why = gr.prearm_selftest()
            gr.prearm_ok, gr.prearm_why = bool(ok), why
            (logger.info if ok else logger.warning)(
                "%s self-test %s rank %d seat %d: %s%s", PREARM_TAG, "PASSED" if ok else "FAILED -> classic arm", rank, gr.seat, why,
                ("" if not ok else
                 " -- the arm graph is launched before the host's request, the C++ loop launches the round graph on the started word"
                 if gr.loop is not None else
                 " -- the round graph is launched before the host's request, layer 0 waits on the device"))
        else:
            logger.info("%s OFF rank %d: %s (classic arm: the graph is launched once the request is visible)", PREARM_TAG, rank, gr.prearm_why)
        try:  # formhp-int-1027 FORMHP-208-PROBE
            from flliper.srt.distributed.device_communicators.barlink_user_region import probe208

            probe208(f"peer graph rank {rank}: after the prearm self-test", dev, sync=False)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    except FormhpPeerPrearmWedged:
        raise  # a wedged device spin must stop the boot by name (never a silent fall-back with a kernel left spinning)
    except BaseException as exc:  # noqa: BLE001 -- the eager loop always works; the reason is logged by name
        if gr is not None:  # formhp-pkge-1027: no engine thread is left behind by a refused device window
            try:
                gr.close_loop()
            except Exception:  # noqa: BLE001
                pass
        reason = f"{type(exc).__name__}: {exc}"
        logger.warning("%s (%s): peer rank %d keeps the Python flag loop: %s", FALLBACK_TAG, stage, rank, reason)
        return None, f"{stage}: {reason}"
    peer.graph = gr
    if gr.loop is not None:
        st, sc = gr.loop.stats(), gr.loop_cfg
        logger.info("%s rank %d seat %d: engine tid=%d pinned=%d cpus=%s spin_us=%.0f (then ONE blocking event wait, no nap loop) arm_graphs=%d -- the round "
                    "is driven from C++ (arm graph, started word, cuGraphLaunch of the round graph, blocking event); "
                    "FLLIPER_FORMHP_PEER_LOOP_CPP=0 = the Python driver", LOOP_ON_TAG, rank, gr.seat, st.get("tid", 0), st.get("pinned", 0),
                    ",".join(map(str, sc.get("cpus", []))) or "-", sc.get("spin_ns", 0) / 1e3, len(gr.arm_graphs))
    logger.info(
        "FORMHP-PEERGRAPH ON rank %d seat %d tier %s: rows=%s graphs=%d layers=%d deadline_ms=%.0f device_inround_deadline_ms=%.0f %s probe_mask=%d capture_ms=%.0f "
        "clock_every=%s part_bytes=%d src_bf16=%d loop=%s trim=%s cls_fold=%d put_grid=%d", rank, gr.seat, TIER_NAME[peer.my_tier], ",".join(map(str, gr.rows)), len(gr.graphs),
        gr.layers, gr._deadline_serving_s * 1e3, gr.device_deadline_s * 1e3, _readback_fields(gr.ep.readback), gr.ep.probe_mask, gr.capture_ms,
        gr.clock.every if gr.clock is not None else 0,
        gr.ep.part_bytes, gr.ep.src_bf16, "cpp" if gr.loop is not None else f"py ({gr.loop_why})", gr.capture_trim or "-", int(gr.cls_fold), int(gr.putgrid_ok))
    return gr, None


def _xp_decode_scope():
    """formhp-exprec-1029: the peer device window is decode arithmetic (FLLIPER_FORMHP_EXP_DECODE_3080)."""
    from flliper.srt.layers.moe import formhp_exprec as _xp

    return _xp.phase_scope(_xp.DECODE)
