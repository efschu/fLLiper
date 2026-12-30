# SPDX-License-Identifier: Apache-2.0
"""Form B host window as a CUDA-graph-capturable program (formhp-v-1025, WP15 "capture of the host window").

Why this exists. ``FormhpHostRuntime._window`` (formhp_worker_forward.py) is the PROTOCOL reference of one MoE layer window of the
attention host: per layer it reads the device (classify verdict, cold count, observer ids), decides in Python (door or wave), puts
the request to both peers with Python seq / flag arithmetic, spins on ``.item()`` flag reads and adds the partials with Python
slices. That is correct, and it cannot be captured: 48 layers of it are an eager flag/door loop, ``moe_span`` >= 15 ms against a
Form A graph replay of 0.7 ms (formhp-q-1025.md, section 0). This module is the same window with every piece of Python control flow
turned into fixed-shape DEVICE work, so the whole verify forward replays as one graph per batch-size bucket.

What was host-side per layer, and what it became (the table the report carries too)::

    eager window (_window)                         captured window (FormhpGraphWindow.run)
    ---------------------------------------------  -----------------------------------------------------------------------
    router ids -> ids32/w32/h_wire casts           same torch ops (graph nodes)
    classify: 1 fused device read (range verdict,  ``_classify``: pure device ops. Range verdict -> device error counter
      unique cold count, observer ids) + Python      (read after the round), cold count -> a per-layer device stat, observer
      branch on n_cold / T / overflow                ids -> device heat counts. No branch: every tier ALWAYS runs, a dead tier
                                                     is a masked-id list of -1 (zero rows of work, measured cheap, door floor 13.6 us)
    tier_inputs (masks via torch.where)            unchanged (static shapes, device ops)
    door submit: Python mailbox publish (D2H of    backend.door_submit: ``formhp_door_store_kernel`` (payload rows, trailer,
      three tensors, memcpy into a bytearray)        release fence, REQ = seq), seq from the DEVICE round counter
    put request: place_request_chunk (Python seq,  backend.put_request: ``formhp_xchg_put_kernel`` -- both peers' slot, header,
      credit spin, torch.cat pack, put + flag)       fence, flag = use counter, all computed on the device from d_state[ROUND]
    host tier: host_experts (Marlin masked/compact) unchanged (the call is already static-shape, no sync: formhp_marlin_grouped)
    collect peers: _spin on ``.item()`` flag reads backend.collect_peers: ``formhp_xchg_wait_add_kernel`` -- ONE spinning thread
      + Python ``total[s:s+c] += got``                with its own deadline, header check, total += p0; total += p1 (seat order),
                                                     consumed flags
    collect door: Python spin + bytes -> tensor    backend.door_collect: wait+copy kernel (``formhp_door_wait_copy_kernel``,
                                                     13.6 us/layer measured), then ``total += cpu_partial`` (same sum order)
    cursor / round bookkeeping in Python           the round counter lives in VRAM (d_state[ROUND]); ``round_advance`` at the end of
                                                     the round; the Python cursor advances once per REPLAY (after_replay)
    FORMHP-ROUND / heat observer per window        per-layer device stats, read ONE round later through a pinned mirror + event
                                                     (``GraphStats``), never inside the graph

The sum order is the eager one: ``(host experts + shared) + peer1 + peer2 + CPU/cold`` -- bit for bit (the tests compare the captured
program against the eager runtime on the same fabric).

Backends. The window talks to the outside only through :class:`GraphBackend`. The CUDA implementation is
``formhp_graph_ops.CudaGraphBackend`` (the kernels of formhp_csrc, launched on the capture stream). :class:`ReferenceGraphBackend`
is the CPU twin the tests use: it emulates each KERNEL with the existing protocol objects (``FormhpExchangeV2``, ``DoorCpuTier``),
driven by the same device round counter, inside a :func:`~formhp_graph_guard.kernel_scope` -- so the guard can prove that the WINDOW
code around the kernels performs no host read.

DRY mode. A ``d_state[ABORT]`` word that is set makes every communication kernel drain without touching a window. The warm-up
forwards of a graph capture (two per shape, plus the runner's autotune forward) run with a preset sentinel word (:data:`DRY_WORD`):
the Python code path is IDENTICAL to the recorded one, the Marlin / classify / Triton kernels warm up for real, and nothing is put or
spun on (the peers are not in their loop at that time). :meth:`FormhpGraphRuntime.before_replay` clears the sentinel.

Failure policy. A capture that fails raises :class:`FormhpGraphCaptureRefused` naming the failing OP (``route``, ``classify``,
``door_submit``, ``put_request``, ``host_tier``, ``collect_peers``, ``door_collect`` ...), the layer and the cause. There is no silent
fallback to the eager runner: the caller (``ModelRunner.init_cuda_graphs``) lets it propagate.

Fremdprojekte: Basalt's captured verify with the door spin (MIT, via formhp-h/o kernels), sglang/vLLM static-shape EP dispatch and
DeepEP low-latency mode (fixed-size dispatch buffers + masked layouts, device-side counters): the pattern adopted here is the
static-shape masked dispatch and the device-resident sequence counters; no code copied.
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
from flliper.srt.formhp_boot_window import SERVING_DEADLINE_S  # nemochonk-422b-1225
import logging
import os
import sys
import time

import numpy as np
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Sequence, Tuple

import torch

from flliper.srt.formhp_dstep import mark as _dstep_mark
from flliper.srt import formhp_l2pf as _l2pf
from flliper.srt import formhp_answer_guard as _answers
from flliper.srt import formhp_held as _held
from flliper.srt import formhp_pass_tally as _tally
from flliper.srt import formhp_round_tally as _round_tally
from flliper.srt import formhp_probes as _probes
from flliper.srt import formhp_round_gate as _round_gate
from flliper.srt.formhp_denseclock import dense_mark
from flliper.srt.formhp_denseclock import paused as _dense_paused
from flliper.srt import formhp_window_fork as _fork
from flliper.srt.formhp_rows import rung_for
from flliper.srt.formhp_graph_guard import kernel_scope
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST
from flliper.srt.formhp_worker_forward import (
    FormhpColdTierUnavailable,
    FormhpForwardError,
    FormhpHostRuntime,
    _check_partial,
    tier_inputs,
)
from flliper.srt.layers.moe.formhp_exchange import FormhpPeerGone, plan_chunks, seq_of
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap, TierMapError

logger = logging.getLogger(__name__)

__all__ = [
    "DRY_WORD",
    "ST_ROUND",
    "ST_ABORT",
    "FormhpGraphCaptureRefused",
    "FormhpGraphWindowAborted",
    "GraphState",
    "GraphStats",
    "GraphBackend",
    "ReferenceGraphBackend",
    "FormhpGraphWindow",
    "FormhpGraphRuntime",
    "graph_enabled",
    "describe_abort",
]

#: indices into the device state array (``FORMHP_DSTATE_*`` of formhp_door_protocol.h; the door kernels' own words)
ST_ROUND = 0
ST_ABORT = 1
ST_LATE = 6  # FORMHP_DSTATE_LATE (formhp-cpucold2): DONE waits that outlived the deadline while the poller heartbeat advanced
ST_DEADLINE = 7  # FORMHP_DSTATE_DEADLINE_NS (formhp-bootwindow-1220): the boot window's floor of the host's DONE / partial-arrival deadlines
ST_WORDS = 8
#: sentinel stored in ``d_state[ABORT]`` during warm-up forwards (reason byte 0x7E is not a door abort reason): every
#: communication kernel drains. Never produced by a kernel; ``describe_abort`` names it.
DRY_WORD = 0x7E << 56

ENV_GRAPH = "FLLIPER_FORMHP_GRAPH"  # default ON: the host window is captured (the rule 14.10: new features on)


def graph_enabled() -> bool:
    """``FLLIPER_FORMHP_GRAPH`` (environ.py, default on). Off = the eager window, kept for an A/B and for hosts without CUDA."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_GRAPH.get())


class FormhpGraphCaptureRefused(FormhpForwardError):
    """The host window cannot be captured -- by name: the failing op, the layer and the cause."""

    def __init__(self, op: str, layer: Optional[int], cause: str):
        self.op, self.layer, self.cause = op, layer, cause
        super().__init__(
            f"Form B host window capture refused in op {op!r}"
            + (f" (layer {layer})" if layer is not None else "")
            + f": {cause}. The captured window never falls back to the eager flag loop silently."
        )


class FormhpGraphWindowAborted(FormhpForwardError):
    """A communication kernel of the captured window set the sticky abort word (deadline, protocol, overflow)."""


class FormhpGraphPeerGone(FormhpPeerGone):
    """formhp-t x formhp-v: the captured window's wait kernel timed out on a peer (or a replay was about to start) while the detach
    board says that peer is DEAD (process gone / error record / heartbeat silent). The same exception type the eager window raises from
    its spin (``FormhpPeerGone``), named with the rank and the board's reason -- not a bare device deadline word."""

    def __init__(self, counterparty: int, reason: str, where: str):
        self.counterparty = counterparty
        self.reason = reason
        super(FormhpPeerGone, self).__init__(
            f"captured Form B window ({where}): rank {counterparty} is gone ({reason}). Form B peer detach: refusing by name "
            "instead of replaying into a peer that left."
        )


def describe_abort(word: int) -> str:
    """``reason/who/seq`` of a device abort word (the door's encoding), or the dry sentinel."""
    word = int(word) & ((1 << 64) - 1)
    if word == 0:
        return "none"
    reason, who, seq = (word >> 56) & 0xFF, (word >> 48) & 0xFF, word & ((1 << 48) - 1)
    if reason == (DRY_WORD >> 56):
        return "dry (warm-up sentinel)"
    if reason == 0x7D:  # formhp-peerpipe-1026: formhp_peer_graph.SOFT_REASON
        names = {1: "rows", 2: "chunks", 3: "ctrl", 4: "stop"}
        return f"soft decline of the pre-armed peer round ({names.get(who, who)}) at seq {seq}"
    from flliper.srt.layers.moe import formhp_door as door

    return f"{door.ABORT_REASON_NAMES.get(reason, reason)} raised by participant {who} at seq {seq}"


# ---------------------------------------------------------------------------
# Device state + stats
# ---------------------------------------------------------------------------
class GraphState:
    """The device words every kernel of the captured window shares (``d_state``, int64 [8]): the absolute ROUND counter and the
    sticky ABORT word. All writers here are device ops (fill kernels): no host read. ``dry`` is the host-side bookkeeping of
    "the sentinel is set" (so clearing needs no device read)."""

    def __init__(self, device: Any = "cpu"):
        self.device = torch.device(device)
        self.d_state = torch.zeros(ST_WORDS, dtype=torch.int64, device=self.device)
        self.dry = False
        self.floor_ns = 0
        # formhp-bootwindow-1220: the window's kernels read the boot window's deadline floor from d_state[ST_DEADLINE]; a state born
        # while the host's window stands takes the floor at once, every later change reaches it through the boot window's registry
        from flliper.srt import formhp_boot_window as _bw

        _bw.register_state(self)

    @property
    def ptr(self) -> int:
        return int(self.d_state.data_ptr())

    def set_round(self, round_no: int) -> None:
        self.d_state[ST_ROUND].fill_(int(round_no))

    def set_deadline_floor(self, ns: int) -> None:
        """formhp-bootwindow-1220: d_state[FORMHP_DSTATE_DEADLINE_NS] = ``ns`` (0 = none) -- the captured waits' deadline is never below it.
        A device op (fill kernel), no host read; ``floor_ns`` is the host's bookkeeping of the value."""
        self.d_state[ST_DEADLINE].fill_(int(ns))
        self.floor_ns = int(ns)

    def arm_dry(self) -> None:
        if not self.dry:
            self.d_state[ST_ABORT].fill_(DRY_WORD)
            self.dry = True

    def clear_dry(self) -> None:
        if self.dry:
            self.d_state[ST_ABORT].fill_(0)
            self.dry = False

    # -- readers (host syncs; used by emulated kernels, drain and tests only) --------------------------------------
    def round_value(self) -> int:
        return int(self.d_state[ST_ROUND].item())

    def abort_word(self) -> int:
        return int(self.d_state[ST_ABORT].item()) & ((1 << 64) - 1)

    def aborted(self) -> bool:
        return self.abort_word() != 0

    def advance(self) -> None:
        """What ``formhp_round_advance_kernel`` does (reference form)."""
        if not self.aborted():
            self.d_state[ST_ROUND] += 1


#: formhp-heatcum-1120: inside a RUN the cumulative heat is fed to the observer at least every this many consumed rounds
HEAT_FEED_EVERY = 8
#: nemochonk-422b-1225: the same for the rounds launched one by one (:meth:`FormhpGraphRuntime._heat_midrun`), changed while the server runs; 0 = only when a stats event is complete, as before
HEAT_EVERY_ENV = "FLLIPER_FORMHP_HEAT_FEED_EVERY"
HEAT_FEED_MARK = "FORMHP-HEAT-FEED"


def heat_cum_on() -> bool:
    """formhp-heatcum-1120 ``FLLIPER_FORMHP_HEAT_CUM`` (default ON): the window's device heat counter is cumulative (never zeroed), a read takes
    the difference -- every decode round's lookups reach the usage heat, also the rounds of the C++ decode RUN. 0 = copy + zero per round, as before."""
    import os

    return os.environ.get("FLLIPER_FORMHP_HEAT_CUM", "1").strip().lower() not in ("0", "false", "off", "no", "")


#: nemochonk-1222 ``FLLIPER_FORMHP_HEAT_RING``: every round's lookups reach the placement although the host is a round ahead (:meth:`GraphStats.read_ring`).
#: At 0 the exchange is blind whenever the host is ahead: c13 heard of an answer of 409 rounds in one drain, after its end. The decision 23.12.2026 (asked:
#: yes): the default becomes 1 once the measurement on the device
#: shows the gain (round time and tok/s at one and eight sessions). A runtime switch (formhp_pf2b_switches.NAMES)
HEAT_RING_ENV = "FLLIPER_FORMHP_HEAT_RING"


def heat_feed_every() -> int:
    import os

    try:
        return max(0, int(os.environ.get(HEAT_EVERY_ENV, "") or HEAT_FEED_EVERY))
    except ValueError:
        return HEAT_FEED_EVERY


def heat_ring_on() -> bool:
    import os

    return os.environ.get(HEAT_RING_ENV, "0").strip().lower() in ("1", "true", "on", "yes")


def _heat_feed_note(grt: Any, heat: Any, rounds: int) -> None:
    """formhp-heatcum-1120: the measured answer to "does the heat see the decode?" -- takes, the rounds they covered, the lookups, takes without a
    lookup; one line at the 1st-3rd take and every 30 s. An instrument: never raises."""
    try:
        st_ = grt.stats
        d = st_.__dict__.setdefault("_feed", {"n": 0, "rounds": 0, "lookups": 0, "empty": 0, "t": 0.0, "n0": 0, "rounds0": 0, "lookups0": 0})
        lk = int(heat.sum()) if heat is not None else 0
        d["n"] += 1
        d["rounds"] += int(rounds)
        d["lookups"] += lk
        d["empty"] += int(lk == 0)
        now = time.monotonic()
        if d["n"] <= 3 or now - d["t"] >= 30.0:
            r_w, l_w = d["rounds"] - d["rounds0"], d["lookups"] - d["lookups0"]
            L_ = int(heat.shape[0]) if heat is not None and hasattr(heat, "shape") else 0
            logger.info("%s mode=cum takes=%d rounds=%d lookups=%d empty_takes=%d midrun_takes=%d resets=%d | window: takes=%d rounds=%d lookups=%d "
                        "lookups_per_round=%.1f per_layer_round=%.2f (formhp-heatcum-1120: the device heat is cumulative, a take is the difference to "
                        "the last one -- every decode round reaches the usage heat; before: one mirror overwritten and zeroed per RUN round, ~1-5 %% "
                        "of the rounds read; FLLIPER_FORMHP_HEAT_CUM=0 = as before)", HEAT_FEED_MARK, d["n"], d["rounds"], d["lookups"], d["empty"],
                        int(getattr(st_, "heat_midrun", 0)), int(getattr(st_, "heat_resets", 0)), d["n"] - d["n0"], r_w, l_w,
                        l_w / max(1, r_w), l_w / max(1, r_w) / max(1, L_))
            d["t"], d["n0"], d["rounds0"], d["lookups0"] = now, d["n"], d["rounds"], d["lookups"]
    except Exception:  # noqa: BLE001
        pass


def _sticky(stats: Any) -> bool:
    fn = getattr(stats, "sticky", None)      # (a stand-in without the mirror: the event path alone, as before)
    return bool(fn()) if fn is not None else False


def _one_more_round(st_: Any) -> None:
    """One more decode round behind the next take, and whether anybody but a probe is answered by it (nemochonk-1224: formhp_probes)."""
    st_.heat_rounds = int(getattr(st_, "heat_rounds", 0) or 0) + 1
    if _probes.NOW[0]:
        st_.heat_probes = int(getattr(st_, "heat_probes", 0) or 0) + 1


def _only_probes(st_: Any) -> bool:
    """Did every round since the last take answer a probe? No round since (the counts of the last one landed late): it is not said, they count."""
    return 0 < int(getattr(st_, "heat_rounds", 0) or 0) <= int(getattr(st_, "heat_probes", 0) or 0)


class GraphStats:
    """Per-layer device statistics of the captured window and the one-round-late host mirror.

    ``err`` (int64 [1]): out-of-range router ids seen (the eager path raises ``TierMapError`` at once; a device cannot, so the id is
    clamped for the lookup, counted here and raised after the round). ``cold`` (int64 [L]): unique CPU-tier experts per layer (the
    FORMHP-ROUND ``cold`` column). ``heat`` (int32 [L, E], optional): routed lookups per expert since the last drain (the swap
    executor's heat windows). :meth:`snapshot_async` copies all of it plus ``d_state`` into pinned buffers behind the graph and
    records an event; :meth:`read` returns them once the event completed (``force`` waits). One host read per ROUND, never inside
    the graph, lagging the device by up to one round."""

    def __init__(self, layers: int, experts: int, state: GraphState, *, heat: bool = True):
        dev = state.device
        self.layers, self.experts, self.state = layers, experts, state
        self.err = torch.zeros(1, dtype=torch.int64, device=dev)
        self.cold = torch.zeros(layers, dtype=torch.int64, device=dev)
        self.heat = torch.zeros((layers, experts), dtype=torch.int32, device=dev) if heat else None
        pin = dev.type == "cuda"
        self._h_err = torch.zeros(1, dtype=torch.int64, pin_memory=pin)
        self._h_cold = torch.zeros(layers, dtype=torch.int64, pin_memory=pin)
        self._h_state = torch.zeros(ST_WORDS, dtype=torch.int64, pin_memory=pin)
        self._h_heat = torch.zeros((layers, experts), dtype=torch.int32, pin_memory=pin) if heat else None
        #: nemochonk-1222: the mirror's two verdict words as host memory (:meth:`sticky`) -- no tensor call, so nothing the host-sync guard would have to excuse
        self._v_state, self._v_err = self._h_state.numpy(), self._h_err.numpy()
        #: formhp-heatcum-1120 (FLLIPER_FORMHP_HEAT_CUM, default ON): the device heat is a CUMULATIVE counter -- never zeroed; a read takes the
        #: difference to the last read (``heat_take``). Measured P2B94 (fca23c0411), one session: 2331 rounds of the C++ decode RUN + 35
        #: Python rounds in the minute, the heat grew by 91 680 lookups = 24 rounds' worth (bs6: 661 + 116 rounds, 43 rounds' worth):
        #: every RUN round copied its counts into the ONE mirror and zeroed the counter, the mirror was read only now and then -- ~98 % of the
        #: decode's lookups never reached the heat the placement follows (FORMHP-RESIDENCY: cover_live 99 % of the heat's top-K on the 5090,
        #: 10-30 % of the window's lookups served there; 22 % = a random placement).
        self.heat_cum = bool(heat) and heat_cum_on()
        self._heat_seen: Optional[np.ndarray] = None
        self.heat_rounds = 0      # rounds finished since the last take (the consumer's decay clock)
        self.heat_probes = 0      # nemochonk-1224: those of them that answered nothing but a probe (formhp_probes)
        self.heat_resets = 0
        self._event: Optional[Any] = torch.cuda.Event() if dev.type == "cuda" else None
        self._pending = False
        #: nemochonk-1222 (:data:`HEAT_RING_ENV`): the second round's own "copied" event, the rounds whose copies are still out -- oldest first,
        #: ``(post number, event)``, at most one per event -- and the number of rounds posted
        self._event2: Optional[Any] = torch.cuda.Event() if dev.type == "cuda" else None
        self._due: List[Tuple[int, Any]] = []
        self.posts = 0
        #: formhp-unmapfix-1030: ``ExpertTierMap.readguard_hits`` (int64 [L], cumulative) -- set by the runtime (:meth:`watch`), copied with the rest
        self.rguard_src: Optional[torch.Tensor] = None
        self._h_rguard: Optional[torch.Tensor] = None
        #: v100-1225: (host, card) pairs that go with every round's copies, whoever issues them: :meth:`snapshot_async`, the native launcher, the C++ loop (formhp_window_launch.for_runtime)
        self.more: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def watch(self, src: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """v100-1225: ``src`` (a small tensor of the card's) reaches the host behind every round from here on; -> its mirror. Before the first round is recorded or launched. The count of FORMHP-MAP-READGUARD had
        its mirror made inside :meth:`snapshot_async`, which a server with the native launcher never runs: a lookup the guard refused was said nowhere."""
        if src is None:
            return None
        host = _gated_pin_if(src.device.type == "cuda", torch.zeros, tuple(src.shape), dtype=src.dtype, what="formhp_graph_window.watch")
        self.more.append((host, src))
        return host

    # -- nemochonk-1222: a "copied" event of its own for every round ---------------------------------------------------------------------------
    # WHY. One event said "the last launched round is copied", and every launch re-recorded it. The host launches round R+1 while R runs, so the question right
    # before a launch was answered no, round after round, for as long as the host stayed ahead: the placement saw nothing of the decode (787479362f, real traffic:
    # one take per 107 rounds, 0.90 moves a round; 77940b7d7f bs1: a take every round = 12.2 moves a round, one per 3208 = none). The C++ RUN has
    # its own provision (HEAT_FEED_EVERY); a round launched from Python had none.
    #
    # Two events, used in turn: at the launch of R+1 the event of R-1 is answered yes -- its tokens were read already -- so every round is taken once, one round
    # later than its end. ONE counter buffer is enough: the card's counter only counts up and is never zeroed, a take is the difference to the last one. No round is
    # lost whatever the cadence, and a copy of R landing beside the read only moves a count into the next take. (Two buffers read in the wrong order would show the
    # counter going back, which :meth:`heat_take` must read as a restart: every lookup since the boot counted again.)
    def next_event(self) -> Tuple[int, Any]:
        """The turn of the round being launched: (0 / 1, its event)."""
        k = self.posts % 2
        return k, (self._event2 if k else self._event)

    def note_post(self) -> None:
        """The copies of the round just launched are queued, behind them its own event."""
        ev = self.next_event()[1]
        self.posts += 1
        self._due = [d for d in self._due if d[1] is not ev][-1:] + [(self.posts, ev)]

    def read_ring(self) -> Optional[Dict[str, Any]]:
        """The snapshot as :meth:`read` returns it, for the newest round whose own copies are complete; None = none is. Never waits."""
        done = None
        while self._due and (self._due[0][1] is None or self._due[0][1].query()):
            done = self._due.pop(0)
        if done is None:
            return None
        behind = self.posts - done[0]                       # launched since: their lookups are the next takes'
        rounds = max(1, int(self.heat_rounds) - behind)
        out = self._mirror()
        if "heat" in out:
            out["heat_rounds"] = rounds
        out["behind"] = behind
        self.heat_rounds, self.heat_probes = behind, behind if _probes.NOW[0] else 0
        self._pending = bool(self._due)                     # a forced read still waits for what is out
        return out

    def snapshot_async(self, event: Optional[Any] = None) -> None:
        self._h_err.copy_(self.err, non_blocking=True)
        self._h_cold.copy_(self.cold, non_blocking=True)
        self._h_state.copy_(self.state.d_state, non_blocking=True)
        for host, src in self.more:
            host.copy_(src, non_blocking=True)
        if self.heat is not None:
            self._h_heat.copy_(self.heat, non_blocking=True)
            if not getattr(self, "heat_cum", False):
                self.heat.zero_()  # the next round counts from zero (stream-ordered behind the copy above)
        ev = event if event is not None else self._event
        if ev is not None:
            ev.record()
        self._pending = True

    def sticky(self) -> bool:
        """nemochonk-1222: does the host mirror carry a verdict of the card -- the sticky abort word, or a router id outside the map? The mirror is written behind every
        round's graph; both words only ever go from zero to a value, so a look while a newer round's copy lands is sound: no event is asked, nothing is waited for.
        (:meth:`read` answers only when the LAST launched round's copy is complete; with the host a round ahead of the card it is not, at any launch.)"""
        a = int(self._v_state[ST_ABORT]) & ((1 << 64) - 1)
        return a not in (0, DRY_WORD) or int(self._v_err[0]) != 0

    def read_verdict(self) -> Optional[Dict[str, Any]]:
        """The mirror behind a :meth:`sticky` verdict, whole: waits for the newest launched round's copy (behind an abort every round runs through at once)."""
        self._pending = True
        return self.read(force=True)

    def heat_peek(self) -> Optional[np.ndarray]:
        """nemochonk-1223: the cumulative counts the mirror holds now, copied (uint32 ``[L, E]``) -- nothing is taken, :meth:`heat_take` goes on from its own base."""
        if self._h_heat is None or not getattr(self, "heat_cum", False):
            return None
        return self._h_heat.numpy().view(np.uint32).copy()

    def heat_take(self) -> Optional[torch.Tensor]:
        """formhp-heatcum-1120: the routed lookups since the LAST take -- the mirror's cumulative counts minus the counts seen then (uint32
        wrap arithmetic: exact across a counter wrap). Safe at any time, also while the engine's copy of a newer round is landing in the mirror:
        every cell is monotone, so a torn read loses nothing and counts nothing twice -- the next take carries the rest. A counter that went
        BACK (a zero from an old path / a reset) is taken as a fresh start, counted ``heat_resets``. -> int32 ``[L, E]`` (zeros = nothing new)."""
        if self._h_heat is None:
            return None
        cur = self._h_heat.numpy().view(np.uint32).copy()
        seen = self.__dict__.get("_heat_seen")
        if seen is None:
            delta = cur
        else:
            delta = cur - seen
            if int(delta.max(initial=0)) >= (1 << 31):     # a cell went back: not a wrap of a whole 2^31 in one interval, a zeroed counter
                self.heat_resets = int(getattr(self, "heat_resets", 0)) + 1
                delta = cur
        self._heat_seen = cur
        return torch.from_numpy(delta.astype(np.int32))

    def read(self, force: bool = False) -> Optional[Dict[str, Any]]:
        if not self._pending:
            return None
        if self._event is not None and not force and not self._event.query():
            return None
        if force:
            for ev in ([self._event] if self._event is not None else []) + [d[1] for d in self._due if d[1] is not None and d[1] is not self._event]:
                ev.synchronize()
            self._due = []
        self._pending = False
        return self._mirror()

    def _mirror(self) -> Dict[str, Any]:
        """What the host mirror holds now (its copies are complete, or only counting up), the heat as the difference to the last take."""
        out: Dict[str, Any] = {
            "err": int(self._h_err[0]),
            "cold": [int(v) for v in self._h_cold.tolist()],
            "state": [int(v) for v in self._h_state.tolist()],
        }
        if self._h_heat is not None:
            if getattr(self, "heat_cum", False):
                # formhp-heatcum-1120: everything counted since the last take (all the rounds in between), and how many rounds that was
                out["heat"] = self.heat_take()
                out["heat_rounds"] = max(1, int(getattr(self, "heat_rounds", 0) or 0))
                out["heat_probe"] = _only_probes(self)
                self.heat_rounds = self.heat_probes = 0
            else:
                out["heat"] = self._h_heat.clone()
        if self._h_rguard is not None:
            out["rguard"] = [int(v) for v in self._h_rguard.tolist()]
        return out


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class GraphBackend(Protocol):
    """The window's four communication steps + the round advance. On the cards every method is ONE kernel launch (or two) on the
    current stream with no host work; ``rows`` is static per bucket."""

    max_rows: int

    def put_request(self, layer: int, h: torch.Tensor, ids32: torch.Tensor, w32: torch.Tensor) -> None: ...

    def door_submit(self, layer: int, h: torch.Tensor, cpu_slots: torch.Tensor, cpu_w: torch.Tensor) -> None: ...

    def collect_peers(self, layer: int, total: torch.Tensor) -> None:
        """``total += peer1 partial; total += peer2 partial`` in place, seat order."""

    def door_collect(self, layer: int, total: torch.Tensor) -> None:
        """``total += CPU-tier partial`` in place (wait + copy, then add)."""

    def round_advance(self) -> None: ...


class ReferenceGraphBackend:
    """CPU twin of the CUDA kernels, over the protocol objects the eager runtime uses (``FormhpExchangeV2`` of the host, a
    ``CpuTier`` door). Every method is the emulation of ONE kernel: it reads the round counter and the abort word from the device
    state exactly as the kernels do (the round is NOT a Python argument) and honours the sticky ABORT (drain, touch nothing). The
    host reads inside happen in a :func:`kernel_scope` -- on a GPU they are device code."""

    def __init__(self, exchange, cpu_tier, state: GraphState, *, deadline_s: float = SERVING_DEADLINE_S):
        self.ex = exchange
        self.cpu_tier = cpu_tier
        self.state = state
        self.deadline_s = deadline_s
        g = exchange.geometry
        self.max_rows = min(int(g.max_decode_rows), int(getattr(cpu_tier, "door_rows", getattr(cpu_tier, "max_rows", g.max_decode_rows))))
        self._tickets: Dict[int, Any] = {}
        self.launches: List[Tuple[str, int]] = []

    def put_request(self, layer, h, ids32, w32):
        with kernel_scope():
            self.launches.append(("put_request", layer))
            if self.state.aborted():
                return
            round_no = self.state.round_value()
            n = int(h.shape[0])
            plan = plan_chunks(n, self.ex.geometry.prefill_sub_chunk_rows)
            if plan.n_chunks != 1:
                raise FormhpForwardError(f"captured window rows {n} need {plan.n_chunks} chunks: decode windows are one chunk")
            for peer in sorted(set(self.ex.geometry.peers) - set(getattr(self.ex, "away_peers", ()))):  # (a card that is out gets nothing: FORMHP-SEATS-GONE)
                self.ex.place_request_chunk(peer, h, ids32, w32, round_no, layer, 0, 1, deadline_s=self.deadline_s)

    def door_submit(self, layer, h, cpu_slots, cpu_w):
        with kernel_scope():
            self.launches.append(("door_submit", layer))
            if self.state.aborted():
                return
            self._tickets[layer] = self.cpu_tier.submit(self.state.round_value(), layer, h, cpu_slots, cpu_w)

    def collect_peers(self, layer, total):
        with kernel_scope():
            self.launches.append(("collect_peers", layer))
            if self.state.aborted():
                return
            n = int(total.shape[0])
            plan = plan_chunks(n, self.ex.geometry.prefill_sub_chunk_rows)
            self.ex.collect_chunk(self.state.round_value(), layer, 0, plan, total, deadline_s=self.deadline_s)

    def door_collect(self, layer, total):
        with kernel_scope():
            self.launches.append(("door_collect", layer))
            ticket = self._tickets.pop(layer, None)
            if self.state.aborted() or ticket is None:
                return
            partial = self.cpu_tier.collect(ticket)
            if partial is not None:
                total += partial.to(total.device)

    def round_advance(self):
        with kernel_scope():
            self.launches.append(("round_advance", -1))
            self.state.advance()


# ---------------------------------------------------------------------------
# The window program
# ---------------------------------------------------------------------------
class FormhpGraphWindow:
    """One MoE layer window as a static program of device ops + backend kernels (module docstring has the table).

    No method here reads a device value, branches on one, or synchronises; every shape depends only on the bucket (``T = h.shape[0]``).
    ``trace`` records ``(op, shapes)`` of the last window so a test can assert the op sequence and shapes are data-independent."""

    #: v100-1225 (FORMHP-ROUND-TALLY): counts the tables the round's calls are handed, one kernel at the last layer; None = no such kernel, as in a window built without its beginning
    count: Any = None

    def __init__(self, rt: FormhpHostRuntime, backend: GraphBackend, state: GraphState, stats: GraphStats):
        self.rt = rt
        self.backend = backend
        self.state = state
        self.stats = stats
        self.tmap: ExpertTierMap = rt.tier_map
        self.layers = rt.exchange.geometry.layers_per_round
        self.hidden = rt.exchange.geometry.hidden_size
        self.max_rows = int(backend.max_rows)
        self.op = "idle"  # the op the capture was in when it failed (named in the refusal)
        self.trace: List[Tuple[str, Tuple[int, ...]]] = []
        self._prep: Any = None  # formhp-dense-1026: WindowPrep (bitmap scratch + self-test verdict), built on the first CUDA window
        #: ds41-1229: the next window's preamble, if the router's kernel has made it already (models/deepseek_v41_choice.Chosen)
        self.chosen: Any = None
        #: formhp-zc-1027: the 5090's zero-copy share of the CPU tier (layers/moe/formhp_zc.ZcHost), None = the door computes every CPU lookup
        self.zc: Any = None
        #: formhp-adaptk-1028 (FORMHP-ADAPTIVE-K): int8 [max_rows] row mask at a fixed address (baked into the captured windows), all ones
        #: except between the DFlash verify launch and its accept, which mask the rows a seat does not verify; None = switch off
        self.rmask: Optional[torch.Tensor] = None
        try:
            from flliper.srt.speculative import formhp_verify_rowmask as _rowmask

            self.rmask = _rowmask.make_window_mask(self.max_rows, self.tmap.tier_of.device)
        except Exception as e:  # noqa: BLE001 -- the mask is an optimisation; without it every row is verified
            logger.warning("FORMHP-ADAPTIVE-K: no row mask for this window (%s) -- full verify width", e)
            self.rmask = None

    def _step(self, name: str, *tensors: Optional[torch.Tensor]) -> None:
        self.op = name
        self.trace.append((name, tuple(int(s) for t in tensors if t is not None for s in t.shape)))

    def run(self, layer: int, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
            shared_out: Optional[torch.Tensor] = None,
            shared_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None) -> torch.Tensor:
        """The window of MoE ordinal ``layer`` (``_run_window``), then formhp-d1overlap-1031 (D1b, FORMHP-L2PF): the next layer's dense weights go into L2 on a
        side stream (a cache hint: no value changes; ``srt/formhp_l2pf.py``, never raises, FLLIPER_FORMHP_L2PF=0 = nothing)."""
        out = self._run_window(layer, h, ids, weights, shared_out, shared_fn)
        _l2pf.after_window(self.layers, layer, h)
        return out

    def _run_window(self, layer: int, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                    shared_out: Optional[torch.Tensor] = None,
                    shared_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None) -> torch.Tensor:
        """``shared_fn`` (formhp-peerpipe-1026): the shared expert as a thunk, evaluated AFTER the put / door requests are out -- the 5090
        computes it (and then its own tier) while the peers and the CPU compute theirs. ``shared_out`` = already computed (the old order)."""
        rt, be, st = self.rt, self.backend, self.stats
        T, H = int(h.shape[0]), self.hidden
        if not 0 < T <= self.max_rows:
            raise FormhpColdTierUnavailable(
                f"captured window of {T} rows exceeds the door / decode slot ({self.max_rows} rows): this bucket cannot be captured "
                "(prefill-size windows run the eager path with cold waves)"
            )
        self.trace = []
        L = self.layers
        ex_dtype = rt.exchange.dtype

        # ---- casts (router returns int64 / bf16; the wire is int32 / fp32 / bf16) ------------------------------------
        self._step("cast", h, ids, weights)
        h_wire = h.to(ex_dtype).contiguous()
        # formhp-dense-1026 (lever A): casts + classify + tier_inputs + stats are ~33 graph nodes before the put kernel; one kernel
        # does them all (bit-equal, boot-validated); ``None`` = the torch chain below
        fused = self._fused_prep(layer, ids, weights)
        if fused is not None:
            ids32, w32, cpu_slots, cpu_w, host_slots, host_w = fused
            self._step("classify", ids32)
        else:
            ids32 = ids.to(torch.int32).contiguous()
            w32 = weights.to(torch.float32).contiguous()
            live = None
            if self.rmask is not None:
                # formhp-adaptk-1028: the torch twin of the prep kernel's row mask (masked lane: id -1, weight 0, no tier / stats)
                from flliper.srt.layers.moe.formhp_window_prep import row_live

                live = row_live(self.rmask, ids32)
                ids32 = torch.where(live, ids32, torch.full_like(ids32, -1))
                w32 = torch.where(live, w32, torch.zeros_like(w32))
            # formhp-padmask-1109: a -1 lane (the router's padded rows) is "no expert": weight 0, no tier / heat / cold, no error -- the torch twin of the prep kernel
            from flliper.srt.layers.moe.formhp_window_prep import no_expert_lanes

            w32, live = no_expert_lanes(ids32, w32, live)

            # ---- classify: pure device work; verdicts land in device stats read after the round --------------------------
            self._step("classify", ids32)
            cls, safe = self._classify(layer, ids32, live)
            cpu_slots, cpu_w = tier_inputs(cls, TIER_CPU, w32)
            host_slots, host_w = tier_inputs(cls, TIER_HOST, w32)
            from flliper.srt.layers.moe.formhp_window_prep import readguard_slots

            host_slots, host_w = readguard_slots(self.tmap, layer, host_slots, host_w)  # formhp-unmapfix-1030 READGUARD

        dense_mark("prep")  # FORMHP-DENSECLOCK: the preamble ends at the put kernel (no-op unless the verify capture is armed)
        tl = _tally.now()           # FORMHP-PASS-SKETCH: a short piece of a prompt (:meth:`FormhpGraphRuntime._eager_window` asks); a recording never
        if tl is not None:
            tl.open(layer, 0, h_wire, ids32, w32)

        # ---- formhp-zc-1027: the CPU lookups the 5090 owns (owner table, fixed address) leave the door request ----------------------
        zc = self.zc if (self.zc is not None and getattr(self.zc, "enabled", False)
                         and (h.is_cuda or getattr(self.zc, "cpu_ok", False))) else None
        zc_slots = None
        door_slots = cpu_slots
        if zc is not None and getattr(zc, "deals", False):
            # nemochonk-422b-1225 (FORMHP-RAM-SHARE): some of the layer's experts in host RAM go to a partner; the request that goes out next tells it which (in the weights)
            self._step("ram_share", cpu_slots)
            door_slots, w32 = zc.deal(layer, ids32, w32, cpu_slots)
            own = zc.own_slots(layer, door_slots)       # ... and some this card computes itself, straight out of host RAM
            if own is not None:
                door_slots, zc_slots = own
            zc.split_captured = True
        elif zc is not None:
            self._step("zc_split", cpu_slots)
            door_slots, zc_slots = zc.split(layer, cpu_slots)
            # formhp-zc3-1027: this window's code (warm-up / capture: replays never run Python) takes the owned rows out of the door
            # request -- only then may before_replay announce a round to the 3080s (they add their rows to their partials)
            zc.split_captured = True

        # ---- exchange: request to both peers, door request for the cold lookups (always: a dead tier = -1 ids) -------
        if getattr(be, "put_door", False):
            # formhp-devdraft-c-1028 (FORMHP-PUTDOOR): put + door store as ONE launch of two blocks (byte-identical, boot self-test);
            # the two DENSECLOCK-FINE marks stay (the door segment is then empty: its time is inside ~put)
            self._step("put_door", h_wire, ids32, w32, door_slots, cpu_w)
            be.put_door_submit(layer, h_wire, ids32, w32, door_slots, cpu_w)
            dense_mark("~put")
            dense_mark("~door")
        else:
            self._step("put_request", h_wire, ids32, w32)
            be.put_request(layer, h_wire, ids32, w32)
            dense_mark("~put")  # FORMHP-DENSECLOCK-FINE: the put kernel (peer request) ends here
            self._step("door_submit", h_wire, door_slots, cpu_w)
            be.door_submit(layer, h_wire, door_slots, cpu_w)
            dense_mark("~door")  # the door store ends here

        # ---- shared expert, late (formhp-peerpipe-1026): the requests are out, the tiers run; the 5090 does its own work meanwhile ------
        hs = self._hostsplit()
        side = None
        cur = None
        ram_done = False
        if shared_fn is not None and shared_out is None:
            self._step("shared", h)
            beside = bool(getattr(shared_fn, "beside", False))  # nemochonk-1223 (formhp_window_fork): the block's mixer and shared expert, nothing to add here
            begun = shared_fn if isinstance(shared_fn, _fork.Begun) else None       # ds41-1229: it has been running since before the router (:meth:`begin`)
            side = self._shared_stream(h, first=beside and _fork.beside_first()) if begun is None else begun.stream
            if beside:
                _fork.note_forked(side is not None and side is not getattr(self, "_side", None))
            if side is not None:
                # formhp-moewin-1029 (FORMHP-SHARED-SIDE, Basalt verify.cpp sh_stream / ev_join_): fork -- the shared expert runs beside the
                # host tier's Marlin chain; joined below right before its result is added. Its dense marks are paused (an event on the
                # side stream would break DENSECLOCK's telescoping chain).
                cur = torch.cuda.current_stream(h.device)
                if begun is None:
                    side.wait_stream(cur)
                else:
                    _fork.guard(layer, *begun.nodes)
                nodes = _fork.tail(cur) if beside and _capturing() else None
                with torch.cuda.stream(side), _dense_paused():
                    shared_out = shared_fn()
                    if hs is not None:  # GRAPHCLOCK host split: the shared expert ends (on its stream)
                        hs.stamp(layer, 0)
                    if (zc_slots is not None and getattr(zc, "beside", False) and shared_out is not None and shared_out.dtype == torch.bfloat16 and tuple(shared_out.shape) == (T, H)
                            and shared_out.is_contiguous()):
                        # v100-1226 (FORMHP-ZC-BESIDE): this card's experts out of host RAM are computed here, too, and go into the shared expert's update: four kernels fewer behind the card's own
                        self._step("zc_beside", h_wire, zc_slots, shared_out)
                        zc.compute(layer, h_wire, zc_slots, cpu_w)
                        zc.add_bf16(layer, h_wire, zc_slots, cpu_w, shared_out)
                        ram_done = True
                if nodes is not None:
                    _fork.guard(layer, nodes, _fork.tail(cur))  # a kernel of the mixer's part on the main stream: this recording is not used
                if hs is not None:
                    hs.side = True
                dense_mark("shared")  # FORMHP-DENSECLOCK: with the side stream the segment ending here is put + door store
            else:
                shared_out = shared_fn()
                dense_mark("shared")  # FORMHP-DENSECLOCK: with the late order the segment ending here is put + door store + shared expert
        if hs is not None and side is None:  # formhp-moewin-1029 (GRAPHCLOCK host split): shared expert ends (stamped layers of a capture)
            hs.stamp(layer, 0)

        def _join() -> Optional[torch.Tensor]:
            if side is not None:
                cur.wait_stream(side)
                if shared_out is not None:
                    shared_out.record_stream(cur)  # allocated on the side stream, consumed here
            return shared_out

        # ---- host tier (+ shared experts) -------------------------------------------------------------------------
        self._step("host_tier", h_wire, host_slots, host_w)
        call_add = getattr(rt.host_experts, "call_add", None)
        # v100-1224 (FORMHP-TAIL-SHARED): the shared expert's update goes to the window's tail, which adds it with the partners' partials; no kernel of its own behind this card's experts
        late = (callable(call_add) and shared_out is not None and bool(getattr(be, "tail_shared", False)) and bool(getattr(be, "tail", False)) and h.dtype == torch.bfloat16
                and shared_out.dtype == torch.bfloat16 and tuple(shared_out.shape) == (T, H) and shared_out.is_contiguous())
        if callable(call_add):
            # formhp-moewin-1029 (FORMHP-MOE-LEAN): host Marlin + fp32 widen + shared add as ONE tier call (the lean chain's epilog adds the
            # shared expert; switch off / self-test failed = the old chain computes the same widen + add); the thunk runs after GEMM2
            def _after_gemms() -> Optional[torch.Tensor]:
                if hs is not None:  # the host Marlin GEMMs end
                    hs.stamp(layer, 1)
                return None if late else _join()

            total = call_add(layer, h_wire, host_slots, host_w, _after_gemms)
            _check_partial(total, T, H, "host tier")
        else:
            part = rt.host_experts(layer, h_wire, host_slots, host_w)
            _check_partial(part, T, H, "host tier")
            if hs is not None:  # the host Marlin call ends
                hs.stamp(layer, 1)
            sh = _join()
            total = (part if sh is None else part + sh.to(torch.float32)).contiguous()  # the kernels add into it in place
        if hs is not None:  # the cast + add ends; the ZC share (below) ends at the exchange wait kernel's WAIT_ENTER stamp
            hs.stamp(layer, 2)
        if tl is not None:
            tl.part("own", None, host_slots, host_w, total)     # (the shared expert is in its sums here)
            tl.part("door", None, door_slots, cpu_w, None)
            if ram_done:
                tl.part("zc", None, zc_slots, cpu_w, None)      # (its sums are in the shared expert's)
        if zc_slots is not None and not ram_done:
            # formhp-zc-1027: the owned CPU experts straight from the pinned arena over PCIe (the CPU tier's arithmetic), added into total
            # while the peers and the door compute theirs
            self._step("zc", h_wire, zc_slots, total)
            zc.compute(layer, h_wire, zc_slots, cpu_w)
            zc.add(layer, h_wire, zc_slots, cpu_w, total)
            if tl is not None:
                tl.part("zc", None, zc_slots, cpu_w, None)
                tl.note("own_zc", total)

        if self.count is not None:       # FORMHP-ROUND-TALLY: under the last layer's wait
            try:
                self.count.layer(layer, ((ids32, w32), (host_slots, host_w), (door_slots, cpu_w), (zc_slots, cpu_w)))
            except Exception as exc:  # noqa: BLE001 -- an instrument: nothing was launched, the round goes on without it
                self.count = None
                _round_tally.broke(0, f"layer {layer}: {type(exc).__name__}: {exc}")

        # ---- collect: peers (seat order), then the CPU tier: the eager sum order ------------------------------------------
        if getattr(be, "tail", False) and h.dtype == torch.bfloat16:
            # formhp-barput-1029 (FORMHP-TAIL): peer wait + door wait + ONE add pass (seat 0, seat 1, CPU rows) + bf16 cast as one grid
            # launch (bit-equal to collect_peers + door_collect_rows; armed after its boot self-test)
            out = torch.empty(h.shape, dtype=h.dtype, device=h.device)
            self._step("window_tail", total, door_slots, out)
            _l2pf.before_tail(L, layer, h, _l2pf.wait_words(be, layer))   # nemochonk-1221 (k49): the next layer's weights into the L2 beside this tail wait (FLLIPER_FORMHP_L2PF_AT_TAIL)
            if late:
                be.window_tail(layer, total, door_slots.contiguous(), out, _join())
            else:
                be.window_tail(layer, total, door_slots.contiguous(), out)
            dense_mark("moe")
            if layer == L - 1:
                self._step("round_advance")
                be.round_advance()
            self.op = "idle"
            return out
        self._step("collect_peers", total)
        _l2pf.before_tail(L, layer, h, _l2pf.wait_words(be, layer))       # nemochonk-1221 (k49): the same fork point without the fused tail
        be.collect_peers(layer, total)
        if tl is not None:
            tl.note("mid", total)
        # formhp-fenster-1027 (DOOR-ROWS): wait + only the rows with a CPU-tier lookup read over PCIe + add + bf16 cast in ONE kernel
        # (bit-equal to the three steps below; the backend arms it after its boot self-test, else returns False)
        if getattr(be, "door_rows", False) and h.dtype == torch.bfloat16:
            out = torch.empty(h.shape, dtype=h.dtype, device=h.device)
            self._step("door_collect_rows", total, door_slots, out)
            be.door_collect_rows(layer, total, door_slots.contiguous(), out)
        else:
            self._step("door_collect", total)
            be.door_collect(layer, total)
            self._step("cast_out", total)
            out = total.to(h.dtype)
        dense_mark("moe")  # FORMHP-DENSECLOCK: the window itself ends here
        if layer == L - 1:
            self._step("round_advance")
            be.round_advance()
        self.op = "idle"
        return out

    def begin(self, like: torch.Tensor, work: Callable[[], None]) -> Optional["_fork.Begun"]:
        """ds41-1229: ``work`` = what the next window would run beside itself, launched now on the window's side stream, behind what the main stream has launched so far. The router and the request that open the
        window go on beside it. On the window's OWN side stream, never the one for branches that go first: the router goes first on the card, the partners and the processor wait for its request.
        The caller keeps what ``work`` reads until the window has run (its join). ``like`` = a tensor on the card. None = no side stream, nothing was launched."""
        side = self._shared_stream(like)
        if side is None:
            return None
        cur = torch.cuda.current_stream(like.device)
        side.wait_stream(cur)
        before = _fork.tail(cur) if _capturing() else None
        with torch.cuda.stream(side), _dense_paused():
            work()
        return _fork.Begun(side, (before, None if before is None else _fork.tail(cur)))

    def _shared_stream(self, h: torch.Tensor, first: bool = False):
        """formhp-moewin-1029 (FORMHP-SHARED-SIDE): the side stream of the late shared expert (one per window, made on the first CUDA window --
        a warm-up, before any capture), or ``None`` (CPU tensors, switch off). ``first`` (qwen-v100-1223, formhp_window_fork "who goes first on the card"): the card's stream for branches that go
        in front of the recorded chain, where the round has one."""
        if not h.is_cuda:
            return None
        try:
            from flliper.srt.environ import envs

            if not envs.FLLIPER_FORMHP_SHARED_SIDE.get():
                return None
        except Exception:  # noqa: BLE001 -- default on
            pass
        if first:
            from flliper.srt import formhp_pdconc as _pdc

            s = _pdc.branch_stream(h.device)
            if s is not None:
                return s
        s = getattr(self, "_side", None)
        if s is None:
            # formhp-l2pf-privstream-1105 (rule formhp-capstream-1102): a private stream, never torch's pool -- 48 pooled priority-0
            # streams (one per window) collided round robin with the stock capture Stream() and the L2PF stream; a side stream that IS
            # the capture stream makes the fork a no-op (the shared expert on the main chain). Made here, on the first (eager) window.
            from flliper.srt.layers.attention.formhp_commit_graph import private_capture_stream

            s = self._side = private_capture_stream(h.device)
        return s

    def _hostsplit(self):
        """formhp-moewin-1029: the GRAPHCLOCK host-split stamp table (``layers/moe/formhp_hostsplit.HostSplit``) while a capture runs (the
        stamps are graph nodes of the captured window only: warm-up / eager windows launch none), else ``None``. ``capturing`` is the
        runtime's predicate (tests inject one)."""
        g = getattr(self.rt, "graph", None)
        clk = getattr(g, "clock", None) if g is not None else None
        hs = getattr(clk, "hostsplit", None) if clk is not None else None
        if hs is None:
            return None
        cap = getattr(g, "_capturing", _capturing)
        try:
            return hs if cap() else None
        except Exception:  # noqa: BLE001 -- an instrument never breaks a window
            return None

    # -- fused preamble (formhp-dense-1026, lever A) ----------------------------------------------------------------
    def _fused_prep(self, layer: int, ids: torch.Tensor, weights: torch.Tensor):
        """The one-kernel preamble (layers/moe/formhp_window_prep.py) or ``None`` (CPU tensors, switch off, kernel declines, self-test
        failed, or not validated yet while a capture is running -- a capture cannot synchronise, so the first window of a boot runs the
        torch chain until the eager warm-up has validated the kernel)."""
        made, self.chosen = self.chosen, None
        if made is not None:
            if made.layer == layer and all(a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.dtype == b.dtype for a, b in ((made.ids, ids), (made.w, weights))):
                return made.prep
            logger.error("FORMHP-WINDOW-PREP: the router's kernel made the tables of layer %d, and the window that came is layer %d's, or has other experts: it makes its own", made.layer, layer)
        prep = self._prep
        if prep is None:
            if not ids.is_cuda or _capturing():
                return None  # built by the first eager CUDA window, never inside a capture
            prep = self._prep = self._make_prep(ids) or False
        if prep is False or prep.ok is False:
            return None
        if prep.ok is None:
            if _capturing():
                return None
            from flliper.srt.layers.moe import formhp_window_prep as wp

            k = int(ids.shape[-1]) if ids.dim() > 1 else 1
            ok, why = wp.selftest(prep, experts=self.tmap.num_experts, top_k=k, rows=(1, 5, 16, min(48, self.max_rows)),
                                  device=ids.device, tier_host=TIER_HOST, tier_cpu=TIER_CPU)
            prep.ok = bool(ok)
            (logger.info if ok else logger.error)(
                "FORMHP-WINDOW-PREP self-test %s (%s): %s", "PASSED" if ok else "FAILED -> torch chain", why, ids.device)
            if not ok:
                return None
            # formhp-sitze16-1110 (review A3 / B2): the WIDE windows (bs9..16 and up: rows above 48, the kernel bound is the one row cap x top-k) get their own self-test
            # (``wp.wide_selftest``: an exception -- Triton OutOfResources / a compiler error at BLOCK 2048 / 4096 -- counts as a failure); a failure lowers the bound to the proven
            # 1024 lookups (the narrow buckets keep the kernel), named -- it never turns the kernel off for every bucket
            ok2, why2 = wp.wide_selftest(prep, experts=self.tmap.num_experts, top_k=k, max_rows=int(self.max_rows), device=ids.device, tier_host=TIER_HOST, tier_cpu=TIER_CPU)
            if ok2 is True:
                logger.info("FORMHP-WINDOW-PREP wide self-test PASSED (%s, kernel bound %d lookups): %s", why2, prep.max_lookups, ids.device)
            elif ok2 is False:
                logger.warning("FORMHP-WINDOW-PREP wide self-test FAILED (%s): the kernel keeps windows up to %d lookups, the wider buckets run the torch chain", why2, prep.max_lookups)
        from flliper.srt.layers.moe import formhp_window_prep as wp

        tmap, st = self.tmap, self.stats
        rg = wp.readguard_tensors(tmap, layer)  # formhp-unmapfix-1030 FORMHP-MAP-READGUARD (None = off: the old kernel)
        return wp.window_prep(
            prep, ids, weights, tmap.tier_of[layer], tmap.slot_of[layer], tmap.cpu_row[layer], st.err, st.cold[layer:layer + 1],
            st.heat[layer] if st.heat is not None else None, tier_host=TIER_HOST, tier_cpu=TIER_CPU,
            rmask=getattr(self, "rmask", None), bound=None if rg is None else rg[0], rguard=None if rg is None else rg[1])

    def choice_tables(self, layer: int, rows: int) -> Any:
        """What :meth:`_fused_prep` would give its kernel for a window of ``rows`` rows of ``layer`` (formhp_window_prep.Tables), for one that makes the router's choice in the same launch; None = this window makes its preamble
        itself: the kernel is off here, or has not shown yet that it is right."""
        prep = self._prep
        if not prep or prep.ok is not True:
            return None
        from flliper.srt.layers.moe import formhp_window_prep as wp

        tmap, st = self.tmap, self.stats
        rg, mask = wp.readguard_tensors(tmap, layer), getattr(self, "rmask", None)
        if mask is not None and (mask.dtype != torch.int8 or int(mask.numel()) < rows):
            return None
        at = wp.Tables(tmap.tier_of[layer], tmap.slot_of[layer], tmap.cpu_row[layer], st.cold[layer:layer + 1], st.heat[layer] if st.heat is not None else None, mask, None if rg is None else rg[0],
                       None if rg is None else rg[1], TIER_HOST, TIER_CPU)
        want = (torch.uint8, torch.int16, torch.int32, torch.int64, torch.int32, torch.int8, torch.int32, torch.int64)
        return at if all(v is None or v.dtype == d and v.is_contiguous() and v.device == at.tier.device for v, d in zip(at, want)) else None

    def _make_prep(self, ids: torch.Tensor):
        if not ids.is_cuda:
            return None
        try:
            from flliper.srt.environ import envs

            if not envs.FLLIPER_FORMHP_WINDOW_PREP.get():
                return None
            from flliper.srt.layers.moe import formhp_window_prep as wp
        except Exception:  # noqa: BLE001 -- an optimisation never breaks a window
            return None
        if not wp._HAS_TRITON:
            return None
        return wp.WindowPrep(self.tmap.num_experts, ids.device)

    # -- classify -------------------------------------------------------------------------------------------------
    def _classify(self, layer: int, ids32: torch.Tensor, live: Optional[torch.Tensor] = None):
        """``ExpertTierMap.classify`` without a read: the range check becomes a device counter (ids are clamped for the lookup so
        an out-of-range id cannot fault; ``stats.err`` is read after the round and raises the named TierMapError there), the
        unique cold count a per-layer device stat, the observer ids a device heat count. ``live`` (formhp-adaptk-1028): bool like
        ``ids32``, False = a masked verify row's lane -- in no tier mask, not an error, no heat, no cold bit."""
        tmap, st = self.tmap, self.stats
        E = tmap.num_experts
        flat = ids32.reshape(-1).long()
        flat_live = None if live is None else live.reshape(-1)
        bad_m = (flat < 0) | (flat >= E)
        bad = (bad_m if flat_live is None else bad_m & flat_live).sum()
        safe = flat.clamp(0, E - 1)
        cls = tmap.classify(layer, safe.view(ids32.shape), check=False)
        if live is not None:
            for t in list(cls.masks):
                cls.masks[t] = cls.masks[t] & live
        st.err.add_(bad)
        cold = cls.masks[TIER_CPU].reshape(-1)
        hits = torch.zeros(E + 1, dtype=torch.int64, device=flat.device)
        hits.index_fill_(0, torch.where(cold, safe, torch.full_like(safe, E)), 1)
        st.cold[layer : layer + 1].copy_(hits[:E].sum().view(1))
        if st.heat is not None:
            ones = torch.ones_like(safe, dtype=torch.int32) if flat_live is None else flat_live.to(torch.int32)
            st.heat[layer].index_add_(0, safe, ones)
        return cls, safe


# ---------------------------------------------------------------------------
# Runtime glue: modes, rounds, replay hooks, drain
# ---------------------------------------------------------------------------
#: formhp-unmapfix-1030: FORMHP-MAP-READGUARD is named at most once per this many rounds (the counter is cumulative)
READGUARD_LINE_ROUNDS = 64


def readguard_line(owner: Any, per_layer: List[int], rnd: int) -> Optional[str]:
    """FORMHP-MAP-READGUARD: host lookups the decode / prefill routed away because their slot had no pages (the H1 witness:
    a map cell above the mapped rows, which the writers' MAP-BOUND never saw). Throttled to one line per
    ``READGUARD_LINE_ROUNDS`` rounds; the counts are cumulative, the line names the new ones since the last line."""
    total = int(sum(int(v) for v in per_layer))
    seen = int(getattr(owner, "_rg_seen", 0) or 0)
    if total <= seen:
        return None
    last = int(getattr(owner, "_rg_line_round", -(1 << 30)))
    if rnd - last < READGUARD_LINE_ROUNDS:
        return None
    prev = list(getattr(owner, "_rg_prev", None) or [0] * len(per_layer))
    new = {l: int(v) - int(prev[l] if l < len(prev) else 0) for l, v in enumerate(per_layer)}
    layers = ",".join(f"L{l}:{d}" for l, d in new.items() if d > 0)
    line = (f"FORMHP-MAP-READGUARD round={rnd} new={total - seen} total={total} layers={layers} -- host lookups whose slot "
            "had no pages in the 5090 arena were routed as a miss (slot -1, weight 0: that expert is skipped for that token) "
            "instead of faulting the Marlin MoE; a map cell above the mapped rows exists (H1 witness, FLLIPER_FORMHP_MAP_READGUARD=0 "
            "= Notaus)")
    logger.error(line)
    owner._rg_seen, owner._rg_line_round, owner._rg_prev = total, int(rnd), list(int(v) for v in per_layer)
    return line


def _hc_clock(when: str, round_no: int = 0) -> None:
    """formhp-hcclock-1028: FORMHP-HCCLOCK around a decode replay (no-op until a HC read made its slots)."""
    try:
        from flliper.srt.layers import hc_read_fused as hr
    except Exception:  # noqa: BLE001 -- an instrument never breaks a replay
        return
    if when == "before":
        hr.clock_before_replay(round_no)
    else:
        hr.clock_after_replay()


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _runner_capture_mode() -> bool:
    try:
        from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

        return bool(get_is_capture_mode())
    except Exception:  # noqa: BLE001 -- the runner stack is not importable (unit tests): no capture mode
        return False


DRAIN_AFTER_ENV = "FLLIPER_FORMHP_DRAIN_AFTER_REPLAY"


def drain_after_replay() -> bool:
    """formhp-draincons-1028: the replay path feeds the drained snapshot to the collector / heat observer after the launch
    (default on; 0/false/no/off = inside ``before_replay`` as before). Read per call, like the other FORMHP switches."""
    return str(os.environ.get(DRAIN_AFTER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: seconds the host has been at each part of what it does behind a launch (:meth:`FormhpGraphRuntime.after_replay`) since the start: the round's copies, the drafter's launch, counters and heat of the round before, the exchange's
#: tick, its search. Whoever wants a round's takes the difference (deepseek_v41_ahead.Clock)
BEHIND_S: Dict[str, float] = dict.fromkeys(("copies", "drafter", "heat", "tick", "scan"), 0.0)


def _behind(part: str, since: float) -> float:
    now = time.perf_counter()
    BEHIND_S[part] += now - since
    _held.step(part, now - since)
    return now


#: when a round's tick last ran beside the round before it (monotonic s)
TICKED: Dict[str, float] = {"t": 0.0}


#: when the round was launched whose loads :func:`late_switch` has not looked at yet
#: ("tick": the tick behind a launch runs, and a look comes before every launch; it collects and leaves every switch to that look -- a switch of its own would be stamped for the same round and be under way when the look comes:
#: start 28, 27.12., one look in 618 rounds)
LATE: Dict[str, Any] = {"t": None, "tick": False}


#: what the exchange has its turn beside. ``round``: a recorded round that is out (its scan, its late look); one that reads a prompt (deepseek_v41_read) is a pass for the scheduler and a round for the exchange.
#: ``s``: how long what runs beside it takes, None = as long as an answer's round usually does (:func:`takes`, ``CascadeSwapDriver._advance_pass``); ``over_at``: when the round launched last is over (monotonic s), if it
#: reads a prompt and nobody has looked yet at what its scan has loaded (:func:`look_reading`); ``stream``: the one that round runs on, None where there is no card
BESIDE: Dict[str, Any] = {"round": False, "s": None, "over_at": None, "stream": None}


def stream_here() -> Optional[int]:
    """The handle of the stream this thread stands on, None where there is no card."""
    if not torch.cuda.is_initialized():
        return None
    from flliper.srt.formhp_devorder import stream_handle

    return stream_handle(torch.cuda.current_stream())


def _round_out() -> None:
    """A recorded round has just been launched from here: which stream it runs on, and when it is over, if whoever launched it has said how long it takes."""
    BESIDE["stream"], BESIDE["over_at"] = stream_here(), None if BESIDE["s"] is None else time.monotonic() + BESIDE["s"]


def prompts_beside_on() -> bool:
    """``FLLIPER_FORMHP_PROMPTS_BESIDE`` (default ON, read at every use, also in the switch file): the exchange of experts goes on beside what a prompt runs, not in front of it. 0 = as before: a recorded round that reads a
    prompt is a pass for it (it waits for the round and scans behind it), and in front of a prompt it takes as many steps as it finds something to do (up to 16).

    Replayed on 179 of start 90's prompts (5 to 513 tokens, copies, rounds and steps taking as long as they did there), ms a prompt | experts that change places in a second | share of the lookups in host RAM, before and now:
      the next prompt waits already      192 -> 124 | 2218 -> 2384 | 2.3 -> 2.2 %          .. every prompt by a pass   253 -> 213 |  960 ->  830 | 2.8 -> 3.2 %
      it comes 3 ms behind the answer    146 -> 128 | 1440 -> 2443 | 2.7 -> 2.2 %                                      220 -> 218 |  748 ->  928 | 3.3 -> 3.0 %"""
    return str(os.environ.get("FLLIPER_FORMHP_PROMPTS_BESIDE", "1")).strip().lower() not in ("0", "false", "off", "no", "")


@contextmanager
def takes(seconds: Optional[float]) -> Iterator[None]:
    """What is launched in here takes so long, as far as whoever launches it knows: a scan beside it orders accordingly more (``BufSwapHost.times``)."""
    before, BESIDE["s"] = BESIDE["s"], seconds
    try:
        yield
    finally:
        BESIDE["s"] = before


#: s of the usual round the orders of one scan are reckoned for (``BufSwapHost.RAM_A_USUAL_ROUND``: so long they keep the host's memory busy)
USUAL_ROUND_S = 0.035


def times(n: int) -> int:
    """``n`` orders are what a scan of the exchange gives out beside a usual round: so many it gives out now. (ds41-1229: a round of 64 rows that reads a prompt takes 75 ms, a pass 140 and more, and beside each of them there is
    ONE scan: with the orders of a usual round it left half of the time unused. What runs says how long it takes, :func:`takes`; where nobody has, it is a usual one.)"""
    s = BESIDE["s"]
    return n if s is None or not prompts_beside_on() else int(n * max(1.0, float(s) / USUAL_ROUND_S))


def every_layer() -> bool:
    """The pairs between the V100s and the 3080s are looked for in every other layer a scan, in turn: a pair is on its way for two rounds, and the scheduler's thread is at it beside each of them. Beside what takes as long as two
    usual rounds there is one scan, and it looks at all of them. (With half of them the V100s came to compute a fifth of what start 90's prompts look up instead of a fourteenth.)"""
    return times(1) > 1


def reading_begins() -> None:
    """Asked in front of the first recorded round that reads a prompt (``CascadeSwapDriver.reading_begins``)."""
    sc = sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    d = None if sc is None else sc._INSTALLED
    if d is not None and prompts_beside_on():
        d.reading_begins()


def look_reading() -> int:
    """Asked by whoever is about to wait for a round that reads a prompt, when all that hangs on it is launched (deepseek_v41_read between two of them; the scheduler in front of a prompt's first token,
    formhp_prefill_first): what its scan has loaded is waited for as long as the round runs, less what the switch takes, and holds from the next round on. -> groups switched; 0 for every other round."""
    over_at, BESIDE["over_at"] = BESIDE["over_at"], None
    return 0 if over_at is None or not prompts_beside_on() else late_switch(over_at - time.monotonic(), reading=True)


def late_switch(left: Optional[float] = None, reading: bool = False) -> int:
    """Asked by the host right before it waits for a round's tokens (managers/tp_worker): what this round's scan loaded is there within milliseconds -- it switches at this round's end, not two
    rounds later. An exchange took three rounds: loaded behind the launch of R, switched by the tick behind R + 1 (for R + 2), its row free for the scan behind R + 3. One a round and layer
    now: the scan behind R loads, this sends the switch for R + 1, the tick behind R + 1 collects the acknowledgements in front of the next scan. -> groups switched. ``left``: seconds the round is
    expected to run on, None = nobody knows (the look comes right behind the launch then). ``reading``: it reads a prompt, takes that long and no longer than that is waited (:func:`look_reading`)."""
    t, LATE["t"] = LATE["t"], None
    if t is None:
        return 0
    from flliper.srt.layers.moe import formhp_swap_cascade as _sc

    d = _sc._INSTALLED
    if d is None:
        return 0
    BESIDE["round"] = True
    try:
        return int((d.late_switch(t, left, True) if reading else d.late_switch(t, left)) or 0)
    finally:
        BESIDE["round"] = False


def tick_beside() -> bool:
    """The swap's tick of round R + 1 right behind the launch of round R, for a model whose next round waits for this one's tokens (plan profile ``waits_each_round``).

    The switch record's way is built for a host that launches a round ahead: it reaches the partners while they compute, their boundary applies it before they arm the next round
    (formhp_swap_cascade, "the switch record on its own stream"). A host that waits for every round ticked behind the round's end, when the partners had armed the next one: each gave
    it up, applied the record and armed again while this card stood in its first block (DeepSeek-V4.1, starts 22 and 26, 27.12.: armed rounds 163 of 1 776, the first block's wait
    2.3 ms; the NemoChonk 422B 18 516 of 19 274, 0.006 ms), and the tick's own 2 to 5 ms stood between two rounds. ``FLLIPER_FORMHP_TICK_BESIDE`` = 0: behind the round's end."""
    if str(os.environ.get("FLLIPER_FORMHP_TICK_BESIDE", "1")).strip().lower() in ("0", "false", "off", "no"):
        return False
    try:
        from flliper.srt import formhp_plan as _fp

        return bool((_fp.model_profile() or {}).get("waits_each_round"))
    except Exception:  # noqa: BLE001 -- no plan: as before
        return False


class FormhpGraphRuntime:
    """Attached to a :class:`FormhpHostRuntime` as ``rt.graph``. ``formhp_host_mlp`` routes every MoE window through
    :meth:`moe_forward`; the model runner's decode replay site calls :meth:`before_replay` / :meth:`after_replay`.

    Three situations of one window, ONE code path (:class:`FormhpGraphWindow`):
      * capture (``is_current_stream_capturing``): the program is recorded (kernels, torch ops). A failure is a named refusal.
      * warm-up inside the runner's capture mode (not capturing): the program runs DRY (``DRY_WORD`` armed): everything real except
        the communication, which drains. The cursor does not move.
      * a real eager window (T <= max_rows, no capture mode): the program runs live, the Python cursor advances per layer and the device
        round advances at the last layer (the eager twin of a replay -- used for a batch size no graph covers).
    Windows larger than ``max_rows`` (prefill) take the unchanged eager runtime (``rt.moe_forward``: cold waves, no door)."""

    def __init__(self, rt: FormhpHostRuntime, backend: GraphBackend, *, state: Optional[GraphState] = None,
                 device: Any = None, heat: Optional[bool] = None,
                 capture_mode: Callable[[], bool] = _runner_capture_mode,
                 capturing: Callable[[], bool] = _capturing):
        g = rt.exchange.geometry
        self.rt = rt
        self.backend = backend
        self.state = state if state is not None else GraphState(device if device is not None else "cpu")
        self.stats = GraphStats(g.layers_per_round, rt.tier_map.num_experts, self.state,
                                heat=(rt.observe is not None) if heat is None else heat)
        self.window = FormhpGraphWindow(rt, backend, self.state, self.stats)
        # formhp-unmapfix-1030 FORMHP-MAP-READGUARD: the map's cumulative per-layer counter rides the round snapshot
        self.stats.rguard_src = getattr(rt.tier_map, "readguard_hits", None)
        self.stats._h_rguard = self.stats.watch(self.stats.rguard_src)
        self.answers = _answers.attach(rt.tier_map, self.stats)      # FORMHP-WRONG-READ: its words, too
        self.max_rows = self.window.max_rows
        # formhp-peerpipe-1026 (D2a): a backend with tier-skip kernels gets the host tier map + the per-layer cold counts (static addresses,
        # baked at capture) and runs its own boot self-test; the reference twin has none (it always waits, which is equal in numbers)
        bind = getattr(backend, "bind_window", None)
        if callable(bind):
            bind(tier_of=rt.tier_map.tier_of, cold=self.stats.cold)
        self._capture_mode = capture_mode
        self._capturing = capturing
        self.dry_depth = 0  # >0 inside formhp_dry_scope (the runner's warm-up / autotune dummy forwards)
        self.rounds_replayed = 0
        self.rounds_eager = 0
        self.captured_windows = 0
        self.errors: List[BaseException] = []
        self.capture_failed: Optional[str] = None  # set by formhp_graph_capture_fallback: the decode capture failed, windows run eagerly
        self._door_late_seen = 0
        self.clock: Optional[Any] = None  # formhp-window-1026: FormhpGraphClock (the kernels' trace tables), set by attach_graph_runtime
        self._tmap_ptrs = self._tmap_pointers()
        self.window.count = _round_tally.for_host(self)      # before the first recording
        #: formhp-pkgc-1027: the native per-round stream work (layers/moe/formhp_window_launch.WindowLauncher), resolved at the first
        #: replay; None = the torch path (switch FLLIPER_FORMHP_WINDOW_CPP off, CPU state, or a named build / setup failure)
        self._wl: Optional[Any] = None
        self._wl_tried = False
        #: formhp-pdconc1b-lane-1029: the runtime that takes windows larger than ``max_rows`` (lane P with lanes; None = ``rt``)
        self.rt_large: Optional[Any] = None
        rt.graph = self
        from flliper.srt import formhp_round_accept as _ra

        _ra.install(self)   # nemochonk-1222: asked before the tokens of a decode round are used

    # -- helpers ---------------------------------------------------------------------------------------------------
    def _after_prompt(self) -> None:
        """nemochonk-1223: one more decode round for the measure behind a prompt (formhp_promo.AfterPrompt), when one runs. A probe's round is none (formhp_probes)."""
        if _probes.NOW[0]:
            return
        ex = getattr(getattr(self.rt, "observe", None), "executor", None)
        a = getattr(ex, "__dict__", {}).get("_after")
        if a is not None:
            a.round(ex, self.stats)

    def _seat_rows_tick(self) -> None:
        """qwen-v100-1223 (FORMHP-SEATROWS): one more decode round for the switch and the effect line of the rows a slow seat gets."""
        sr = getattr(getattr(self, "backend", None), "seat_rows", None)
        if sr is not None:
            sr.tick()
        ways = getattr(getattr(self, "backend", None), "ways", None)
        if ways is not None:  # v100-1224 (FORMHP-WAYS)
            ways.tick()

    def window_launcher(self) -> Optional[Any]:
        """formhp-pkgc-1027: the :class:`~flliper.srt.layers.moe.formhp_window_launch.WindowLauncher` of this runtime (built once, at
        the first replay, on the replay's thread: the CUDA context it binds is that thread's), or ``None`` -- the torch path."""
        if self._wl_tried:
            return self._wl
        self._wl_tried = True
        if self.state.device.type != "cuda":
            return None
        from flliper.srt.layers.moe import formhp_window_launch as _fwl

        self._wl = _fwl.for_runtime(self)
        if self._wl is not None:
            logger.info("FORMHP-WINDOW-CPP on: the verify round's input copies, round word, replay-done event and stats snapshot "
                        "(%d B D2H + heat zero) are issued by one native call each (%s=0 = the torch path)",
                        self._wl.snap_bytes, _fwl.ENV)
        return self._wl

    def eligible(self, rows: int) -> bool:
        """A window the DOOR program serves (the decode protocol: every peer pushes its reply into the host's slot) -- inside the slot
        (``0 < rows <= max_rows``) AND not a prefill piece by THE one rule both sides use (``geometry.is_prefill_window``, formhp-pfrefuse-1110 S2a).

        nemochonk-1220 (v100): with ``max_decode_rows`` 128 (d16: 8 seats x 16 verify tokens) a one-chunk
        window of 65..127 rows on no decode rung (a short prompt: 90 tokens, the warm-up's 8 x 15 = 120) is a PREFILL piece on every peer
        (``formhp_rows.window_class``: above the prefill floor 64), and the 3080s answer a prefill piece in PULL mode (the header into their own
        out-slot, only the arrival flag into the host's window: ``FormhpExchangeV2._send_partial_pull``). The host ran it as a door round and read
        the stale header of the last decode round in its slot -- d16 aec05df03f "protocol raised by participant 2 at seq 644 (device
        state words [23, 288793326105133700, 0, 2761663971344, 4194464, 644, ...])": seq 644 = round 23 x 28 + layer 0, the header read
        (643 << 32) | 16 = layer 27 of the decode round before, 16 rows; the same at d16k8 (seq 113456, a 90-token prompt) and on f2038eeb19
        without dfplan 2 (seq 110516, a 90-token prompt). Such a window takes the eager prefill runtime, as it does on the peers. A geometry
        without the rule (a stub): the slot alone, as before."""
        if not 0 < int(rows) <= self.max_rows:
            return False
        geo = getattr(getattr(self.rt, "exchange", None), "geometry", None)
        one_rule = getattr(geo, "is_prefill_window", None)
        return one_rule is None or not one_rule(int(rows), 1)

    def forks(self, rows: int) -> bool:
        """nemochonk-1223 (formhp_window_fork): the next window of ``rows`` rows is recorded, or warmed up for a recording -- its caller may hand over the block's mixer part
        as ``shared_fn`` instead of running it first. An eager window keeps the block's old order."""
        return _fork.on() and self.eligible(rows) and (self._capturing() or self.dry_depth > 0 or self._capture_mode())

    def _tmap_pointers(self) -> Tuple[int, int, int]:
        t = self.rt.tier_map
        return (int(t.tier_of.data_ptr()), int(t.slot_of.data_ptr()), int(t.cpu_row.data_ptr()))

    def _peer_ranks(self) -> List[int]:
        return sorted(int(p) for p in self.rt.exchange.geometry.peers)

    def check_peers_alive(self, where: str) -> None:
        """formhp-t liveness (``exchange.liveness`` = the detach board's ``PeerHealthMonitor.check``; ``None`` = peers are scheduler
        ranks, no board: inert, the device deadline alone). A dead peer is named BEFORE a replay / eager round is launched, so the host
        never spins a deadline against a peer that left. A cached verdict per peer: no device work, no syscalls on the hot path."""
        live = getattr(self.rt.exchange, "liveness", None)
        if live is None:
            return
        for rank in self._peer_ranks():
            why = live(rank)
            if why is not None:
                exc = FormhpGraphPeerGone(rank, why, where)
                self.errors.append(exc)
                raise exc

    def _abort_names_a_dead_peer(self, abort: int) -> Optional[BaseException]:
        """The device abort word blames a PEER participant (deadline / protocol, ``who = PEER0 + seat``): when the detach board says
        that peer is dead, the abort is a ``FormhpGraphPeerGone`` (named, with the board's reason)."""
        live = getattr(self.rt.exchange, "liveness", None)
        if live is None:
            return None
        from flliper.srt.layers.moe import formhp_door as door

        who = (abort >> 48) & 0xFF
        seat = who - int(door.C["FORMHP_PARTICIPANT_PEER0"])
        peers = self._peer_ranks()
        if not 0 <= seat < len(peers):
            return None
        why = live(peers[seat])
        if why is None:
            return None
        return FormhpGraphPeerGone(peers[seat], why, f"device abort: {describe_abort(abort)}")

    def check_tier_map_unmoved(self) -> None:
        """The captured graph baked the device addresses of the tier-map tensors; swaps must update them IN PLACE."""
        if self._tmap_pointers() != self._tmap_ptrs:
            raise FormhpGraphCaptureRefused(
                "tier_map", None,
                "a tier-map tensor was re-bound after capture (the graph reads the old address): update the tables in place")

    def capture_mark(self, name: str) -> None:
        """formhp-hostlayer-1026: a FORMHP-GRAPHCLOCK mark (``start`` / ``l0`` / ``lend`` / ``end``) baked into the graph being
        captured. Outside a capture (warm-up, eager rounds, replays) and without a clock: nothing."""
        clk = self.clock
        if clk is not None and self._capturing():
            clk.mark(name)

    # -- the window entry (formhp_host_mlp) ------------------------------------------------------------------------
    def moe_forward(self, layer: int, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, *,
                    shared_out: Optional[torch.Tensor] = None,
                    shared_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None) -> torch.Tensor:
        """``shared_fn`` (formhp-peerpipe-1026): the shared expert as a thunk -- a device window evaluates it after its requests are out;
        every other path (eager runtime, warm-up zeros) evaluates it first, as before."""
        T = int(h.shape[0])
        if T == 0:
            return h
        capturing = self._capturing()
        dry_scope = self.dry_depth > 0
        in_capture_mode = capturing or dry_scope or self._capture_mode()
        if not in_capture_mode and self._few() < T <= self.max_rows:
            return self._pass_window(layer, h, ids, weights, shared_out if shared_out is not None or shared_fn is None else shared_fn())
        if not self.eligible(T):
            if dry_scope and not capturing:
                # a warm-up dummy forward of a shape no graph covers (the runner's autotune buffers are not capped): the MoE output of a
                # warm-up is never read; nothing is communicated (the peers are not in their loop at that time).
                return torch.zeros_like(h)
            if in_capture_mode:
                raise FormhpGraphCaptureRefused(
                    "bucket", layer,
                    (f"{T} rows exceed the {self.max_rows}-row decode/door slot; capture only buckets of <= {self.max_rows} tokens "
                     "(larger batches run the eager window)") if T > self.max_rows else
                    (f"{T} rows sit on no decode rung above the prefill floor: a prefill piece on every peer (formhp_rows.window_class), "
                     "never a door round -- capture only the ladder's buckets"))
            if shared_out is None and shared_fn is not None:
                shared_out = shared_fn()
                dense_mark("shared")
            # formhp-pdconc1b-lane-1029: with lanes the prefill-size windows go to lane P's runtime (``rt_large``)
            big = self.rt_large if self.rt_large is not None else self.rt
            return big.moe_forward(layer, h, ids, weights, shared_out=shared_out)
        if in_capture_mode:
            if not capturing:
                self.state.arm_dry()
            if capturing and layer == 0:
                self.capture_mark("l0")
            try:
                out = (self.window.run(layer, h, ids, weights, shared_out) if shared_fn is None else
                       self.window.run(layer, h, ids, weights, shared_out, shared_fn))
            except BaseException as exc:
                if capturing:
                    raise FormhpGraphCaptureRefused(self.window.op, layer, f"{type(exc).__name__}: {exc}") from exc
                raise
            if capturing:
                self.captured_windows += 1
                if layer == self.window.layers - 1:
                    self.capture_mark("lend")
            return out
        rows = self._rung(T)
        if rows == T:
            return self._eager_window(layer, h, ids, weights, shared_out, shared_fn)
        if shared_out is None and shared_fn is not None:         # (it is made of the rows there are)
            shared_out = shared_fn()

        def up(t: torch.Tensor, value: float) -> torch.Tensor:
            out = t.new_full((rows, *t.shape[1:]), value)
            out[:T].copy_(t)
            return out

        return self._eager_window(layer, up(h, 0), up(ids, -1), up(weights, 0), None if shared_out is None else up(shared_out, 0))[:T]

    def _few(self) -> int:
        """Rows up to which a window from Python is a decode round's (``formhp_rows.pass_above``): the slot may have room for wider recordings."""
        n = getattr(getattr(self.rt, "cpu_tier", None), "max_rows", None)
        return int(n) if isinstance(n, int) and not isinstance(n, bool) and 0 < n < self.max_rows else self.max_rows

    def _pass_window(self, layer: int, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, shared_out: Optional[torch.Tensor]) -> torch.Tensor:
        """A prompt pass's window that would fit a wider recording's slot: through the prefill runtime, as it was before there was one. The partner cards tell the two apart by the rows alone, so a few more that ask for nobody
        go with it where it has as many as a recording, or fewer than any window of theirs (``formhp_rows.pass_rows``)."""
        from flliper.srt.formhp_worker_forward import _pass_rows, nobodys

        big, T = self.rt_large if self.rt_large is not None else self.rt, int(h.shape[0])
        rows = _pass_rows(T, self.rt.exchange.geometry)
        if rows == T:
            return big.moe_forward(layer, h, ids, weights, shared_out=shared_out)
        dead = nobodys(self.rt, layer, int(ids.shape[1])).to(ids.device, ids.dtype, non_blocking=True)

        def up(t: torch.Tensor) -> torch.Tensor:
            return torch.cat([t, t.new_zeros((rows - T, *t.shape[1:]))])

        return big.moe_forward(layer, up(h), torch.cat([ids, dead.expand(rows - T, -1)]), up(weights), shared_out=None if shared_out is None else up(shared_out))[:T]

    def _rung(self, rows: int) -> int:
        """The rows a window of ``rows`` is run at: as many, or, where no card has recorded that count (``formhp_rows.whole_windows``: a prompt's last 5 to 7 tokens), the next rung. The rows behind are zeros and name no
        expert (``ids`` -1, weight 0: no lookup in any tier, as the rows a recorded batch is padded with), and the answer is cut."""
        geo = getattr(self.rt.exchange, "geometry", None)
        return min(rung_for(rows, getattr(geo, "_decode_rungs", None)), self.max_rows)

    def _eager_window(self, layer, h, ids, weights, shared_out, shared_fn=None):
        cur = self.rt._cursor
        cur.expect(layer, "FormhpGraphRuntime")
        L = self.rt.exchange.geometry.layers_per_round
        if layer == 0:
            self.check_peers_alive("before an eager round")
            self._begin_round(int(h.shape[0]))
            self._round_start()
        tl = _tally.window(True, self.rt.exchange.rank, cur.round, layer, int(h.shape[0]), 1, short=True)
        if layer == 0 and self.window.count is not None:
            self.window.count.name(cur.round)               # FORMHP-ROUND-TALLY: a short piece of a prompt is always looked at
        try:
            out = (self.window.run(layer, h, ids, weights, shared_out) if shared_fn is None else
                   self.window.run(layer, h, ids, weights, shared_out, shared_fn))
        except BaseException as exc:
            cur.broken = exc
            raise
        if tl is not None:
            tl.who(layer, self.rt.tier_map, (), {}, None, None)
            tl.shut(out)
            if layer == L - 1:
                tl.end()
        cur.advance()
        if layer == L - 1:
            self.rounds_eager += 1
            self._end_round()
            if getattr(self.rt, "lanes", None) is not None:
                self.rt._lane_round_end()  # formhp-pdconc1b-lane-1029
        return out

    # -- rounds ---------------------------------------------------------------------------------------------------
    def _round_start(self, defer_grant: bool = False) -> None:
        """formhp-swaps-1026: the swap cascade's tick (``FormhpHostRuntime.round_start``) at a round boundary, after the
        drain (the heat of the last finished round is in) and before anything of the round is issued. A table flip edits
        the tier-map tensors IN PLACE (the captured graph keeps reading the same addresses).

        ``defer_grant`` (formhp-rundenaufwand-1027, the replay path): the tick runs here, its staging grant is released by
        :meth:`after_replay` right after the launch (``round_start_deferred`` / ``round_grant``; a runtime without them
        ticks with the grant as before)."""
        rt = self.rt
        if rt._cursor.next_layer != 0:
            return
        deferred = getattr(rt, "round_start_deferred", None) if defer_grant else None
        cb = deferred if deferred is not None else rt.round_start
        lanes = getattr(rt, "lanes", None)
        if lanes is not None:
            # formhp-pdconc1b-lane-1029 (R-L2 / R-L5): tick + lane D opens under the lanes' lock -- no lane-P round starts inside the
            # tick, and the tick sees a lane-P round in flight through rt.next_layer (it then skips: no map change mid P-round)
            with lanes.lock:
                if cb is not None:
                    cb()
                    self.check_tier_map_unmoved()
                    self._grant_due = deferred is not None
                lanes.begin(rt.lane)
            return
        if cb is not None:
            cb()
            self.check_tier_map_unmoved()
            self._grant_due = deferred is not None

    def _release_grant(self) -> None:
        if getattr(self, "_grant_due", False):
            self._grant_due = False
            grant = getattr(self.rt, "round_grant", None)
            if grant is not None:
                grant()

    def _begin_round(self, rows: int) -> None:
        # formhp-hostrunde2-1027: eager windows issue MoE work outside any replay -- the swap commit cannot fence on the
        # last replay's event then (it syncs the stream as before)
        self.rt.replay_done_event = None
        self.state.clear_dry()
        self.state.set_round(self.rt._cursor.round)
        clk = self.rt.hostclock
        if clk is not None:
            clk.begin_window(self.rt._cursor.round, rows)
        self.drain()
        self._zc_announce(self.rt._cursor.round, live=True)

    def _end_round(self) -> None:
        self.stats.snapshot_async()
        clk = self.rt.hostclock
        if clk is not None:
            clk.end_window()

    def engine_round_ok(self) -> Optional[str]:
        """formhp-cxxloop-1029 (U4b): None when the C++ round engine may issue this window's stream work of a replay (its
        :meth:`before_replay` / :meth:`after_replay` then run with ``device=False``), else the reason: no native window launcher
        (the round words + the post copies are its ops), or the dry sentinel of a warm-up forward (ABORT to clear)."""
        wl = self._wl if self._wl_tried else self.window_launcher()
        if wl is None or getattr(wl, "sim", False):
            return "no_window_launcher"
        if self.state.dry:
            return "window_dry"
        return None

    # -- cxx-dauerschleife-1105 S2a: the window's per-round work for a RUN of the C++ round engine ----------------------------------
    def run_refusal(self) -> Optional[str]:
        """None when the window's per-round work can leave the round's critical edge for a RUN (engine ops + lagged host half), else
        the named reason (the caller falls back to today's path): no native launcher / dry window (:meth:`engine_round_ok`), lanes
        (the lane lock is taken per round), a swap cascade that is not idle (its tick may commit -- a tier-map edit belongs to a
        round boundary, never under rounds in flight)."""
        why = self.engine_round_ok()
        if why:
            return why
        if getattr(self.rt, "lanes", None) is not None:
            return "lanes"
        # cxx-dauerschleife-1105 §13: a busy swap cascade is no refusal any more (230bw: a job active 23 % of the time) -- it keeps
        # ticking per consumed RUN round (lagged), its commits are held for the run and flip at the run's boundary (formhp_df_run)
        return None

    def swap_driver(self) -> Any:
        """The swap cascade's driver behind ``rt.round_start`` (None: no cascade / disabled)."""
        drv = getattr(getattr(self.rt, "round_start", None), "__self__", None)
        if drv is None or getattr(drv, "disabled", None) is not None or not callable(getattr(drv, "tick", None)):
            return None
        return drv

    def run_plan(self, word_host: int, round_base: int, ring: int, L: Any = None) -> Dict[str, Any]:
        """The window's stream work of one round as engine ops (``pre`` before the verify segments, ``post`` behind the replay) for a
        RUN program: the round word (``WindowLauncher.engine_ops_pre``: engine round + ``round_base``), the zc announce on the
        3080s' board as a built-in C++ affine store (it must precede the round's first door request -- never lagged), and the post
        copies (``engine_ops_post``). ``keep`` must live as long as the program; ``zc_sel`` = the owner table the announces carry (a
        flip of it ends the run: :meth:`run_lagged` returns ``"zc"``)."""
        from flliper.srt import formhp_boot_window as _bw
        from flliper.srt.speculative import formhp_round_loop as rl

        # nemochonk-1220 (dflash b17): a RUN replays through the C++ round engine -- before_replay(device=False) issues no stream op, so the
        # boot window's floor (d_state[FORMHP_DSTATE_DEADLINE_NS]) follows the host's window HERE, on the forward stream before the RUN starts
        # (no RUN runs while its program is built). Device 20.12. (d16k8): the first serving rounds after READY ran with the 180 s
        # floor still in word 7 -- "device state words [4074, ..., 113456, 0, 180000000000]" -- the Python path had cleared it at its next replay
        # ("DONE-FLOOR OFF (replay)", d8), a boot that serves through RUNs alone kept the boot's deadline for its whole life.
        st_ = getattr(self, "state", None)
        if st_ is not None:
            _bw.sync_state(st_, "a RUN starts")
        wl = self._wl if self._wl_tried else self.window_launcher()
        if wl is None:
            raise rl.RoundLoopUnavailable("run_plan without a native window launcher")
        pre = list(wl.engine_ops_pre(word_host, round_base, ring))
        keep: List[Any] = []
        zc = getattr(self.window, "zc", None)
        sel = None
        if zc is not None and getattr(zc, "_late", None):
            zc.settle_rows()
        if zc is not None and getattr(zc, "share", None) is not None and getattr(zc, "enabled", False) and getattr(zc, "split_captured", False):
            arr = zc.share.zc_ring
            sel = int(zc._sel)
            st = rl.AffineStoreC()
            st.addr, st.stride, st.mod = int(arr.ctypes.data), int(arr.itemsize), int(arr.shape[0])
            st.mul, st.add, st.round_add = 2, 2 + sel, int(round_base) & 0xFFFFFFFFFFFFFFFF
            pre.append(rl.affine_store_op(st, "fwl.zc_announce", L))
            keep.append(st)
        post = list(wl.engine_ops_post())
        clk_ring = False
        clk = getattr(self, "clock", None)
        if clk is not None and callable(getattr(clk, "run_engine_ops", None)) and _run_clock_on():
            try:  # §25: the GRAPHCLOCK trace copy behind the replay, every round (FLLIPER_FORMHP_CXXRUN_GRAPHCLOCK, default on)
                cops, ckeep = clk.run_engine_ops()
                post += cops
                keep += ckeep
                clk_ring = True
            except Exception as exc:  # noqa: BLE001 -- the clock stays blind in the RUN, named once
                if not getattr(self, "_run_clock_said", False):
                    self._run_clock_said = True
                    logger.warning("FORMHP-GRAPHCLOCK RUN ring not armed (%s: %s): the 5090 side stays unmeasured inside a RUN", type(exc).__name__, exc)
        return {"pre": pre, "post": post, "keep": keep, "zc_sel": sel, "round_base": int(round_base), "clock_ring": clk_ring}

    def run_lagged(self, plan: Dict[str, Any]) -> Optional[str]:
        """The host half of one RUN round, LAGGED (the consumer of the result ring calls it per consumed round, never the engine):
        cursor + replay count, the replay-done event / pending snapshot of the engine's post copies, the drain (raises a device
        abort -- seen up to lag rounds later than on today's path, the abort is sticky either way), the peer / tier-map checks, the
        table-publish ack check. Returns a boundary event name when the run must end (``"zc"``: the owner table flipped), else None.
        Not here: the swap tick (boundary only, :meth:`run_refusal`), the host clock / peer clock (instruments of today's path)."""
        cur = self.rt._cursor
        cur.advance_round()
        self.rounds_replayed += 1
        FormhpGraphRuntime._after_prompt(self)
        FormhpGraphRuntime._seat_rows_tick(self)
        wl = self._wl
        if wl is not None:
            self.rt.replay_done_event = wl.replay_event
        self.stats._pending = True
        st_ = self.stats
        if getattr(st_, "heat_cum", False):
            _one_more_round(st_)
        if self.drain(consume=True) is None and getattr(st_, "heat_cum", False) and st_.heat_rounds >= HEAT_FEED_EVERY:
            # formhp-heatcum-1120: the stats read was not due (the engine is rounds ahead: its newest stats event is still out) -- the cumulative
            # heat needs no event (``heat_take`` is torn-safe): fed every HEAT_FEED_EVERY consumed rounds, so the placement sees the decode
            # DURING a long RUN, not only at its end
            FormhpGraphRuntime._consume_heat(self)
        self.check_peers_alive("a RUN round")
        self.check_tier_map_unmoved()
        if self.rt.after_layer0 is not None:
            self.rt.after_layer0()
        er = plan.get("engine_round")
        if er is not None and plan.get("clock_ring") and getattr(self, "clock", None) is not None:
            self.clock.run_sample(int(er), int(cur.round) - 1)  # §25: the protocol round of the consumed round (the clock emits)
        zc = getattr(self.window, "zc", None)
        if plan.get("zc_sel") is not None and zc is not None and int(zc._sel) != int(plan["zc_sel"]):
            return "zc"
        return None

    def before_replay(self, rows: Optional[int] = None, *, device: bool = True, stamp: bool = True) -> None:
        """Before a decode graph replay: the device round counter takes the Python cursor's value (prefill windows run eager and
        advanced the cursor without the device); the dry sentinel of the warm-up forwards is cleared; the previous round's
        stats are drained if their copy finished. Device ops only, plus the lagged drain.

        ``device=False`` (formhp-cxxloop-1029, U4b: the C++ round engine issues the round word -- ``WindowLauncher.engine_ops_pre``
        -- and the replay): the HOST half only, in the same order -- cursor check, tier map / peer checks, host clock, drain, zc
        announce, the swap tick; no stream op, no clock event (the engine round carries no clock pair).

        ``stamp=False``: the launch comes later (its tokens are still being made, deepseek_v41_ahead); :meth:`stamp_replay` right in front of it."""
        cur = self.rt._cursor
        cur.expect(0, "FormhpGraphRuntime.before_replay")
        self.check_tier_map_unmoved()
        self.check_peers_alive("before a replay")
        if device:
            from flliper.srt import formhp_boot_window as _bw

            _bw.sync_state(self.state)  # formhp-bootwindow-1220: the floor follows the host's window (a write only when it changed)
            wl = self._wl if self._wl_tried else self.window_launcher()
            if wl is not None and wl.pre(cur.round, self.state.dry):
                # formhp-pkgc-1027: ABORT = 0 (only when the dry sentinel is set) + ROUND = cursor, one H2D from the pinned staging ring
                self.state.dry = False
            else:
                self.state.clear_dry()
                self.state.set_round(cur.round)
        clk = self.rt.hostclock
        if clk is not None:
            clk.begin_window(cur.round, rows if rows is not None else 0)
        # formhp-draincons-1028: only the read + abort/err checks before the launch; the collector / heat consumers run in
        # after_replay, beside the GPU window (Basalt: nothing but staging between a window boundary and its launch)
        self.drain(consume=not drain_after_replay())
        _dstep_mark("v_drain")
        self._zc_announce(cur.round)  # formhp-dstep-1026 (FORMHP-DSTEP; one global read when off)
        ticked, self._ticked = getattr(self, "_ticked", None), None
        if ticked == cur.round:                  # beside the round before (tick_beside)
            self.check_tier_map_unmoved()
        else:
            self._round_start(defer_grant=True)
        _dstep_mark("v_tick")
        if not device:
            return
        if stamp:
            self.stamp_replay()
        elif self.clock is not None and callable(getattr(self.clock, "poll", None)):
            self.clock.poll()                    # (a sample of the round before is read, and its line written, while there is time for it)

    def stamp_replay(self) -> None:
        """The clocks' part of :meth:`before_replay`, the last thing in front of the launch."""
        cur = self.rt._cursor
        if self.clock is not None:  # after the swap tick: the event pair brackets the replay itself
            self.clock.before_replay(cur.round)  # formhp-peerrtt-1027: sampled by the protocol round (the peers' lines name the same rounds)
        _hc_clock("before", cur.round)  # formhp-hcclock-1028: arms the HC read stamps on a sampled round, reads a landed sample

    def _zc_announce(self, round_no: int, *, live: bool = False) -> None:
        """formhp-zc3-1027: a round whose windows take the owned rows out of the door request announces itself to the 3080s on the shared
        board (ring entry with the owner table in force) BEFORE its first request is put: a replay (before_replay; the graph carries the
        split only if the capture ran it) and a live eager round of this window code (_begin_round, ``live``: the code that is about to run
        splits). Rounds of the plain eager runtime (more rows than the decode slot) never come here -> the peers add nothing."""
        zc = getattr(self.window, "zc", None)
        if zc is not None and callable(getattr(zc, "announce", None)):
            zc.announce(round_no, live=live)

    def after_replay(self, *, device: bool = True, posted: Optional[Callable[[], None]] = None) -> None:
        """Right after a replay was LAUNCHED: the cursor moves one round, the stats snapshot is enqueued behind the graph, the
        table-publish ack check of WP11b runs (one truth test when nothing is outstanding).

        ``device=False`` (formhp-cxxloop-1029, U4b): the C++ round engine issued the post copies (``WindowLauncher.engine_ops_post``:
        replay-done event, stats D2H, heat zero, stats event) behind the replay; here only their host effects (the replay-done
        event to fence on, the pending snapshot) and the host half, in the same order. No clock event.

        ``posted()``: the round is queued. What hangs on its end is queued now, in front of the window's own copies, which the card works on for 14 us and nobody waits for, and of the swap's tick and scan: these may take longer than
        the round (deepseek_v41_ahead)."""
        _held.launched(getattr(self.rt._cursor, "round", 0))
        t = time.perf_counter()
        _round_out()
        if device:
            if self.clock is not None:  # first: the end event and the trace copy go right behind the graph launch
                self.clock.after_replay()
            _hc_clock("after")  # formhp-hcclock-1028: disarm + the stamps' copy right behind the graph launch
        cur = self.rt._cursor
        cur.advance_round()
        self.rounds_replayed += 1
        FormhpGraphRuntime._after_prompt(self)
        FormhpGraphRuntime._seat_rows_tick(self)
        if getattr(self.stats, "heat_cum", False):
            _one_more_round(self.stats)      # formhp-heatcum-1120
        if getattr(self.rt, "lanes", None) is not None:
            self.rt._lane_round_end()  # formhp-pdconc1b-lane-1029: the replay is launched -- lane D is at its round boundary again
        if posted is not None:
            posted()
            t = _behind("drafter", t)
        wl = self._wl
        if not device:
            if wl is None:
                raise RuntimeError("after_replay(device=False) without a native window launcher (engine_round_ok said no)")
            self.rt.replay_done_event = wl.replay_event
            self.stats._pending = True
        elif heat_ring_on() and getattr(self.stats, "heat_cum", False):
            self._post_ring(wl)              # nemochonk-1222: the same copies, this round's own event behind them
        elif wl is not None and wl.post():
            # formhp-pkgc-1027: replay-done event + stats D2H + heat zero + stats event, one native call, the torch order
            self.rt.replay_done_event = wl.replay_event
            self.stats._pending = True
        else:
            self._record_replay_done()
            self.stats.snapshot_async()
        t = _behind("copies", t)
        _round_gate.leave()  # formhp-rundenaufwand-1027: the replay is launched -- the card has its 20 ms of work
        self._release_grant()  # formhp-rundenaufwand-1027: the staging burst starts beside the GPU window
        if self.rt.after_layer0 is not None:
            self.rt.after_layer0()
        self._heat_midrun()
        clk = self.rt.hostclock
        if clk is not None:
            clk.end_window()
        self.consume_pending()  # formhp-draincons-1028: the lagged round's collector + heat, while the card runs
        beside = device and tick_beside()
        t = _behind("heat", t)
        if beside:                               # first what the partners have acknowledged: its rows are free for the scan behind it
            LATE["tick"] = LATE["t"] is None     # (nobody has looked since the last launch, for that round was over (deepseek_v41_ahead.Ahead._look): this tick switches, behind the launch, as it does with a look's late record)
            try:
                self._round_start(defer_grant=True)
            finally:
                LATE["tick"] = False
            self._release_grant()
            self._ticked, TICKED["t"] = cur.round, time.monotonic()
            t = _behind("tick", t)
        reckoned = getattr(self.rt, "pass_reckoned", None)
        if reckoned is not None:
            reckoned()                           # (what is left of a prompt's pass in front of this round)
        self._after_launch_scan()  # nemochonk-1220 (v19): the swap executor's scan half of this round's tick, while the card runs
        _behind("scan", t)
        LATE["t"] = TICKED["t"] if beside else None

    def _post_ring(self, wl: Any) -> None:
        """nemochonk-1222: :meth:`after_replay`'s copies with the round's OWN event (:meth:`GraphStats.next_event`) -- the native launcher for the first event, a second
        one over the same buffers for the other (its event is part of the native handle); without a native launcher the torch copies."""
        st = self.stats
        k, ev = st.next_event()
        w = wl if k == 0 or wl is None else self._second_launcher()
        if w is not None and w.post():
            self.rt.replay_done_event = w.replay_event
        else:
            self._record_replay_done()
            st.snapshot_async(ev)
        st.note_post()

    def _second_launcher(self) -> Optional[Any]:
        if not self.__dict__.get("_wl2_tried", False):
            self._wl2_tried = True
            from flliper.srt.layers.moe import formhp_window_launch as _fwl

            self._wl2 = _fwl.for_runtime(self, stats_event=self.stats._event2)
            logger.info("%s RING on: every round's lookups are taken although the host is a round ahead -- two copy events in turn, one counter (second launcher %s; "
                        "%s=0 = one event, blind while the host is ahead)", HEAT_FEED_MARK, "native" if self._wl2 is not None else "torch", HEAT_RING_ENV)
        return self._wl2

    def _after_launch_scan(self) -> None:
        """nemochonk-1220 (v19): the buffer-swap executor's scan half that this round's tick (``_round_start``, before the replay) left --
        ``FormhpHostRuntime.round_after_launch`` = CascadeSwapDriver.after_launch -- right after the launch and the lagged round's heat, on this thread
        beside the GPU round (11a2cb6806: the host waits ~17 ms a round for the card; a scan is 5.26 ms). DSTEP: the after-replay bookkeeping before it
        stays ``v_post``, the scan is ``v_scan``. Under the lanes' lock like the tick (formhp-pdconc1b-lane-1029). No hook: nothing."""
        cb = getattr(self.rt, "round_after_launch", None)
        if cb is None:
            return
        _dstep_mark("v_post")
        lanes = getattr(self.rt, "lanes", None)
        BESIDE["round"] = True
        try:
            if lanes is not None:
                with lanes.lock:
                    cb()
            else:
                cb()
        finally:
            BESIDE["round"] = False
        _dstep_mark("v_scan")

    def _record_replay_done(self) -> None:
        """formhp-hostrunde2-1027: an event on the replay's stream right behind the launch -- it completes when this
        round's graph (every MoE window, every door / peer request of it) is done. The swap cascade's commit at the next
        round boundary waits on THIS instead of the whole stream (which by then also holds the next round's draft).
        One reusable event (``record`` re-arms it; ``synchronize`` waits for the latest record)."""
        if not torch.cuda.is_available():
            self.rt.replay_done_event = None
            return
        ev = getattr(self, "_replay_done_ev", None)
        if ev is None:
            ev = self._replay_done_ev = torch.cuda.Event()
        ev.record()
        self.rt.replay_done_event = ev

    # -- drain (one round late) -------------------------------------------------------------------------------------
    def drain(self, force: bool = False, consume: bool = True) -> Optional[Dict[str, Any]]:
        """Read the one-round-late snapshot, raise a device abort / out-of-range id at once, then feed the collector and the
        heat observer. ``consume=False`` (formhp-draincons-1028, the replay path) keeps the snapshot for :meth:`consume_pending`
        -- called from :meth:`after_replay`, so the [L, E] heat and the per-layer collector run beside the GPU window instead
        of in the serial stretch before the launch. A kept snapshot is never lost: the next drain consumes it first."""
        FormhpGraphRuntime.consume_pending(self)  # class-bound: also callable with a bare namespace as ``self`` (tests)
        # nemochonk-1222: rounds posted with an event of their own (:meth:`_post_ring`) are read by it -- what is OUT decides, not the switch's value now
        ring = not force and bool(getattr(self.stats, "_due", None))
        snap = self.stats.read_ring() if ring else self.stats.read(force=force)
        if snap is None and _sticky(self.stats):
            snap = self.stats.read_verdict()      # nemochonk-1222: the card said no in an earlier round -- its newest copy, named below
        if snap is None:
            return None
        rt = self.rt
        abort = int(snap["state"][ST_ABORT]) & ((1 << 64) - 1)
        if abort not in (0, DRY_WORD):
            gone = self._abort_names_a_dead_peer(abort)
            if gone is not None:
                self.errors.append(gone)
                raise gone
            exc = FormhpGraphWindowAborted(
                f"the captured Form B window aborted: {describe_abort(abort)} (device state words {snap['state']}); the round's "
                "output is invalid and every later window drains until a new epoch (restart) -- the abort is sticky by design"
            )
            self.errors.append(exc)
            raise exc
        late = int(snap["state"][ST_LATE]) if len(snap["state"]) > ST_LATE else 0
        if late > self._door_late_seen:  # formhp-cpucold2: DONE waits that outlived the deadline with the poller alive
            logger.warning(
                "FORMHP-DOOR-LATE captured window: %d door DONE wait(s) outlived the deadline while the CPU poller's heartbeat "
                "advanced (slow, not dead): waited on, no abort (total %d)", late - self._door_late_seen, late)
            self._door_late_seen = late
        if snap["err"]:
            exc = TierMapError(
                f"{snap['err']} router id(s) outside 0..{rt.tier_map.num_experts - 1} in the last captured round "
                "(clamped for the lookup, counted on the device)")
            self.errors.append(exc)
            raise exc
        rnd = rt._cursor.round - 1 - int(snap.get("behind", 0) or 0)
        if snap.get("rguard") is not None:
            readguard_line(self, snap["rguard"], rnd)
        if not consume:
            self._drain_pending = (snap, rnd)
            return snap
        FormhpGraphRuntime._consume(self, snap, rnd)
        return snap

    def accept_round(self) -> None:
        """nemochonk-1222: right before the tokens of a decode round are taken over (``formhp_round_accept``; the round's result has arrived). The round's state words
        were copied behind its graph and before its result, so an abort of THIS round is in the mirror now -- raised by name (:meth:`drain`), its tokens are not used."""
        if _sticky(self.stats):
            self.drain()

    def consume_pending(self) -> None:
        """formhp-draincons-1028: feed a snapshot :meth:`drain` kept (``consume=False``) to the collector and the heat observer."""
        kept = getattr(self, "_drain_pending", None)
        if kept is None:
            return
        self._drain_pending = None
        FormhpGraphRuntime._consume(self, *kept)

    def _heat_midrun(self) -> None:
        """nemochonk-422b-1225: the rounds launched one by one take the heat every :data:`HEAT_FEED_EVERY` rounds as well (until now only :meth:`run_lagged`, the RUN, did). The host is a
        round ahead of the card, so the stats event is still out at every launch and :meth:`drain` never took: seen on the 422B, one take for 1611 rounds, the
        exchange decided on frozen counts (0 moves a minute instead of ~10 000), the decode fell from 50 to 20 tok/s until the next request made a pause."""
        st_, every = self.stats, heat_feed_every()
        if every and getattr(st_, "heat_cum", False) and int(getattr(st_, "heat_rounds", 0)) >= every and callable(getattr(st_, "heat_take", None)):
            FormhpGraphRuntime._consume_heat(self)

    def _consume_heat(self) -> None:
        """formhp-heatcum-1120: the heat alone (no stats snapshot) to the observer -- what was counted since the last take."""
        st_ = self.stats
        obs = self.rt.observe
        counts_all = getattr(obs, "counts_all", None) if obs is not None else None
        if counts_all is None:
            return
        h = st_.heat_take()
        if h is None:
            return
        n_r = max(1, int(getattr(st_, "heat_rounds", 0) or 0))
        probe = _only_probes(st_)
        st_.heat_rounds = st_.heat_probes = 0
        if probe:
            _probes.left_out("takes", n_r)
            return
        st_.heat_midrun = int(getattr(st_, "heat_midrun", 0)) + 1
        _heat_feed_note(self, h, n_r)
        rnd = self.rt._cursor.round - 1
        if n_r > 1 and getattr(obs, "takes_rounds", False):
            counts_all(h, rnd, rounds=n_r)
        else:
            counts_all(h, rnd)

    def _consume(self, snap: Dict[str, Any], rnd: int) -> None:
        rt = self.rt
        col = rt.collector
        if col is not None:
            col.start_round(max(rnd, 0))
            thr = rt.overflow_threshold
            record_layers = getattr(col, "record_layers", None)
            if record_layers is not None:  # formhp-rundenaufwand-1027: one call per round instead of 48
                record_layers(snap["cold"], overflow_threshold=thr)
            else:
                for layer, n_cold in enumerate(snap["cold"]):
                    col.record_layer(layer, int(n_cold), door_wait_ms=None, xchg_wait_ms=None, overflow=int(n_cold) > thr)
            if rt.swap_bytes_source is not None:  # formhp-swaps-1026: the captured rounds report the cascade's bytes too
                col.record_swap_bytes(int(rt.swap_bytes_source()))
            col.finish_round()
        obs = rt.observe
        if obs is not None and snap.get("heat_probe"):
            _probes.left_out("takes", int(snap.get("heat_rounds", 1) or 1))      # nemochonk-1224: these rounds answered a probe
        elif obs is not None and "heat" in snap:
            counts_all = getattr(obs, "counts_all", None)
            n_r = int(snap.get("heat_rounds", 1) or 1)
            if "heat_rounds" in snap:
                _heat_feed_note(self, snap["heat"], n_r)
            if counts_all is not None:
                # formhp-rundenaufwand-1027: the whole [L, E] drain in one call per consumer (FORMHP-DSTEP v_drain ~2 ms
                # of 48 x per-layer numpy calls, in the serial stretch where the card waits for the verify launch)
                if n_r > 1 and getattr(obs, "takes_rounds", False):
                    counts_all(snap["heat"], rnd, rounds=n_r)   # formhp-heatcum-1120: one take covers n_r rounds (the usage's decay clock counts them)
                else:
                    counts_all(snap["heat"], rnd)
            else:
                counts = getattr(obs, "counts", None)
                if counts is not None:
                    for layer in range(snap["heat"].shape[0]):
                        counts(layer, snap["heat"][layer])

    # -- capture driver helpers (the model runner's seam) ---------------------------------------------------------------
    @contextmanager
    def capture_prep(self):
        """Around a whole decode-graph capture session: warm-up forwards run dry (armed lazily by the first window); on exit the
        sentinel is cleared and the cursor is untouched."""
        try:
            yield self
        finally:
            self.state.clear_dry()


def _run_clock_on() -> bool:
    """§25 ``FLLIPER_FORMHP_CXXRUN_GRAPHCLOCK`` (default on): the GRAPHCLOCK trace rides the RUN program's post ops (0 = blind in a RUN)."""
    return os.environ.get("FLLIPER_FORMHP_CXXRUN_GRAPHCLOCK", "1").strip().lower() not in ("0", "false", "off", "no")
