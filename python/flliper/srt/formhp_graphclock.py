# SPDX-License-Identifier: Apache-2.0
"""FORMHP-GRAPHCLOCK / FORMHP-PEERCLOCK: where the time of a CAPTURED Form B decode window goes (formhp-window-1026).

Why. formb15 serves with the host verify captured (WP15) and decodes at 10-14 tok/s: ``FORMHP-HOSTCLOCK wall`` ~180 ms per window,
``Decode rank batch gpu-ms`` (draft + verify DEVICE brackets) ~175 ms, the scheduler terms ~1 ms. The window is device-bound, and inside
the graph nothing was timed: the MoE phases of FORMHP-HOSTCLOCK read 0 (they time the EAGER window), ``FORMHP-ROUND`` door/xchg read
``-`` (the captured round has no host spin to time). Whether the 5090's "100 % util" is the GPU spinning on the PEERS (BAR1 round trip
+ the peers' Python flag loop) or on the CPU DOOR (AVX2 cold experts) could not be read from any line.

What it reads. The communication kernels of the captured window ALREADY stamp ``%globaltimer`` into an optional per-layer trace
(``formhp_door_protocol.h``: ``FORMHP_TRACE_STRIDE`` u64 per layer, slots STORE_ENTER / REQ_STORED / WAIT_ENTER / WAIT_OK / COPY_END,
written by thread 0 of the put / door-store / wait kernels as ONE VRAM store each) -- the pointer was null. This module owns two VRAM
buffers ``[L, 8] int64`` (one for the exchange endpoint, one for the door endpoint), hands their addresses to the endpoints BEFORE
capture (they are by-value kernel parameters, baked into the graph), and every ``every``-th replay enqueues ONE async D2H copy of both
buffers into pinned mirrors behind the graph plus a CUDA event pair around the replay; the sample is read by ``query()`` on a later
replay (never ``synchronize``). One line every ``per_line`` samples::

    FORMHP-GRAPHCLOCK rank=0 samples=<n> every=<k> invalid=<i> span_ms=<med>/<max> moe_span_ms=.. outside_ms=.. dense_ms=..
        put_ms=.. door_store_ms=.. host_tier_ms=.. peer_wait_ms=.. door_wait_ms=.. add_ms=.. peer_rtt_ms=.. cpu_rtt_ms=..
        peer_rtt_layer_us=<med>/<max> cpu_rtt_layer_us=<med>/<max> door_binds=<layers where the door answered after the peers>/<L>
        door_served=<requests> door_tier_us=<mean>/<lifetime max> door_gaps_gt_1ms=<delta> (legend)

Terms (per replay = one verify window, summed over the L layers, med/max over the samples; layer l, X = exchange trace, D = door trace):

* ``span``      -- CUDA events around the replay (after the swap tick, before ``replay`` / right after): the verify graph's device time
  (plus the launch gap when the stream was idle). ``outside = span - moe_span``: embedding, layer-0 attention, final norm, lm_head,
  sampling -- everything of the graph that is not between the first and the last MoE window.
* ``moe_span``  -- ``D[L-1].COPY_END - X[0].STORE_ENTER``.
* ``dense``     -- sum over l>=1 of ``X[l].STORE_ENTER - D[l-1].COPY_END``: attention / GDN / norms / router / classify / casts between
  two MoE windows (the previous window's ``total += cpu partial`` and cast too).
* ``put``       -- ``X.REQ_STORED - X.STORE_ENTER`` (request rows to both peers over BAR1). ``door_store`` -- the door request store.
* ``host_tier`` -- ``X.WAIT_ENTER - D.REQ_STORED``: host Marlin experts + shared expert (+ the door store's tail).
  formhp-moewin-1029: split into ``host_marlin_ms`` / ``host_zc_ms`` / ``host_shared_ms`` / ``host_add_ms`` by three extra %globaltimer
  stamps per stamped layer of the captured window (``layers/moe/formhp_hostsplit.py``, ``FLLIPER_FORMHP_HOSTSPLIT_CLOCK``), scaled to the
  replay's exact ``host_tier``; ``host_experts_med/max`` = distinct host experts per layer from the TierCostRecorder.
* ``peer_wait`` -- ``X.WAIT_OK - X.WAIT_ENTER``: the GPU spinning for BOTH peers' partials after its own experts.
* ``door_wait`` -- ``D.WAIT_OK - D.WAIT_ENTER``: the GPU spinning for the CPU tier AFTER the peers were in.
* ``add``       -- ``(X.COPY_END - X.WAIT_OK) + (D.COPY_END - D.WAIT_OK)``: the partial reads over PCIe and the adds.
* ``peer_rtt``  -- ``X.WAIT_OK - X.REQ_STORED``: request stored -> both partials arrived, the full peer turn (BAR1 put, the peers'
  flag loop, their Marlin, the host-staged write back). ``cpu_rtt`` -- ``D.WAIT_OK - D.REQ_STORED``: door request -> CPU partial ready.
* ``door_binds`` -- layers where the CPU answered later than the peers (``D.WAIT_OK - D.WAIT_ENTER > 2 us``): the door binds there.
* ``door_*``    -- the C++ poller's own counters (``formhp_poller_stats_ex``), deltas over the line: requests served, mean AVX2 tier time
  per request (the adapter call, rows x cold experts), the lifetime max, and the poller's >1 ms hiccups. formhp-cpucold2: plus the
  CPU tier's stealing-run counters (``CpuTier.steal_stats``): ``door_runs`` = non-empty requests, ``door_run_us`` their mean /
  lifetime max, ``door_caller_chunks`` the share the poller computed itself (high = the pool workers came late),
  ``door_p1wait_us`` the down phase waiting for an item's gate/up per run.

CAPTURED MARKS (formhp-hostlayer-1026). formb17 read ``outside_ms`` ~100 of a ~200 ms span (moe_span ~90): half the window is NOT
between the first and the last MoE window, and the kernel stamps cannot say whether it is the graph's head or its tail. Four
``external`` CUDA event record nodes are captured into the verify graph -- ``start`` (before the model forward, decode runner
``run_once``), ``l0`` (entry of layer 0's window), ``lend`` (after the last layer's window), ``end`` (after the forward) -- and the
sampled replay reads them in the event clock of ``span``: ``launch`` (ev0 -> start), ``head`` (start -> l0), ``moe_ev`` (l0 -> lend,
the event twin of ``moe_span``), ``tail`` (lend -> end), ``post`` (end -> ev1); ``launch + head + moe_ev + tail + post = span``. Every
replay re-records them, so a sample is read only while no later replay was launched (else ``marks_stale``). Appended to the line as
``launch_ms head_ms moe_ev_ms tail_ms post_ms marks=<n>/<samples> marks_stale=<k>``.

REST MARKS (formhp-graphclock-rest-1104, A3 of forward-paketplan-v8). The budget's "Rest" (bs1 1.2 ms, bs6 SHORT 4.4 ms, bs6 under load 11-17 %)
was ``span - dense - host_tier - peer_wait - door_wait - shared``: the shared expert runs INSIDE host_tier (side stream joined before the wait
kernel), so subtracting it again hid part of the span, and what was left (put, add, head, tail, the kernel gaps) was never listed as one block.
The line now carries the identity in its own fields, with no new sync and no extra graph node for the first two:

* ``gap``       -- ``moe_span`` minus every named window term: the idle between two kernels of ONE window (put end -> door store start, peer add
  end -> door wait entry), from the stamps the tables already hold (``gap_ms``, ``gap_layer_us``). It was the only part of ``moe_span`` no field named.
* ``unsplit``   -- ``span - dense - host_tier - peer_wait - door_wait``: the old Rest WITH the shared expert still in it, i.e. the block that
  ``launch + head + tail + post + put + door_store + add + gap`` must fill; ``unsplit_open_ms`` = unsplit minus those eight = what is STILL unnamed
  (expected ~0; a value above the event-vs-%globaltimer skew ``clos_ms`` = moe_ev - moe_span names a missing term).
* tail marks   -- three event nodes after ``lend`` (``t_loop`` = the layer loop returned, ``t_mix`` = the final hyper-connection mix done,
  ``t_lmhead`` = the lm_head GEMM done) split ``tail`` into ``tail_layer`` (last layer's combine + PLE commit), ``tail_mix`` (final HC mix
  + norm), ``tail_head`` (hidden gather + lm_head GEMM) and ``tail_out`` (logits gather / copy / softcap); ``tail_layer + tail_mix +
  tail_head + tail_out = tail``. Call sites: ``tail_mark(name)`` (qwen4_exp.py model forward, logits_processor.py); a no-op unless the
  verify graph is being CAPTURED between its ``start`` and ``end`` marks.

COST: the stamps are 10 VRAM stores per layer by one thread (always on while the clock exists: they cannot be switched per replay
without re-capture); one 2x3 KiB async copy + 3 event records per ``every`` replays (default 16); one ``query()`` per replay while a
sample is pending; one ctypes call per line. No lock, no collective, no sync.

FORMHP-PEERCLOCK (the peer's side of ``peer_rtt``). On each 3080 peer, ``FormhpPeerRuntime._serve`` is a Python flag loop. Per window
it records ``perf_counter`` phases -- ``spin`` (waiting for the request flag: ``exchange.stats['waited_s']``), ``deliver`` (header
check, unpack/clone, consumed flag, minus the spin), ``classify`` (tier map + masks), ``experts`` (the Marlin call: a LAUNCH, the device
runs async), ``send`` (pack + the host-staged async D2H + flag) -- and every ``every``-th round CUDA events around classify..experts
per layer (device time of the peer's expert pass, read late by ``query()``). One line every ``every`` rounds::

    FORMHP-PEERCLOCK rank=<r> rounds=<n> busy_ms=<med>/<max> spin_ms=.. deliver_ms=.. classify_ms=.. experts_ms=.. send_ms=..
        busy_layer_us=<med>/<max> gpu_experts_ms=<med>/<max> gpu_n=<k> (legend)

``busy = deliver + classify + experts + send`` (the peer thread's host time per round, outside the request spin). When ``busy`` per
layer is close to the host's ``peer_rtt`` per layer, the peers' Python loop is the term; when ``gpu_experts`` is, their Marlin is.

Fremdprojekte: none adopted -- the stamps are the formhp-o/v kernels' own trace slots (in-tree), the readout pattern is the in-tree
GraphStats one-round-late pinned mirror. Nsight Systems would show the same split but cannot run inside a serving boot (it needs a
relaunch under ``nsys`` and perturbs the spin kernels); CUPTI activity records would need a native extension per process.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_window_fork as _fork

logger = logging.getLogger(__name__)

__all__ = [
    "TRACE_STRIDE",
    "GRAPH_TERMS",
    "PEER_TERMS",
    "MARKS",
    "MARK_TERMS",
    "TAIL_MARKS",
    "TAIL_TERMS",
    "tail_mark",
    "tail_segments",
    "mark_segments",
    "FormhpGraphClock",
    "FormhpPeerClock",
    "graphclock_from_env",
    "peerclock_from_env",
    "segments_from_trace",
    "legs_from_trace",
    "LEG_TERMS",
    "parse_clock_line",
]

#: ``FORMHP_TRACE_*`` of formhp_door_protocol.h (pinned against the header by the test)
TRACE_STRIDE = 8
STORE_ENTER, REQ_STORED, WAIT_ENTER, WAIT_OK, COPY_END = 0, 1, 2, 3, 4
#: formhp-peerpipe-1026: extra slots of the EXCHANGE trace written by the wait kernel -- the moment each seat's partial was seen (0 = the seat
#: had no entries in that layer and was not waited on) -- and of the DOOR trace: 1 = the layer had no CPU entries, the door wait was skipped
#: formhp-v100-1106: with N > 2 partners the second word is the LAST seen of seats 1..N-1 (formhp_xchg_seen_rest: the trace stride has two
#: seat words) -- ``seat1`` / ``peer2`` below then read "the latest of the partners after seat 0", not seat 1 alone; N = 2: seat 1 as before
SEAT_SEEN = (5, 6)
SEATS_STAMPED = 7  # 1 = the tier-skip wait kernel wrote the two SEAT_SEEN slots of this layer (a 0 there = a skipped seat)
DOOR_SKIPPED = 5
#: formhp-peerrtt-1026 (F), on int2: the host-side legs of the peer round trip come from the seat stamps the tier-skip wait already writes
#: (SEAT_SEEN = the moment each seat's partial flag was seen); the request put's payload/read-back split has no free host trace slot
#: (5/6/7 are the seats + the stamped word) and is not measured on the host -- the PEER's put split is in FORMHP-PEERGRAPH (payload/readback)
LEG_TERMS: Tuple[str, ...] = ("seat0", "seat1", "skew", "detect")
#: formhp-roundclock-1107: ``FORMHP_XCHG_SEAT_TRACE_STRIDE`` of formhp_xchg_kernels.cu (= FORMHP_XCHG_MAX_PEERS; pinned by the test) -- the
#: N-partner endpoint's optional per-seat seen table, one u64 per seat and layer (0 = the seat was not waited on / the window drained)
SEAT_TRACE_STRIDE = 6
SEAT_TRACE_MARK = "FORMHP-PEERSKEW-SEATS"
#: formhp-d2d-1029: ``rtt_waited`` = the peer round trip IN THE LAYERS WHERE THE PEER WAS THE BOTTLENECK -- the 5090 really waited for the
#: last seat (its flag came > WAITED_NS after the wait kernel started): there the seat stamp is the arrival (+ one poll), not the moment
#: the host got there. ``peer_rtt`` (request stored -> wait done) is max(peer round trip, the 5090's own host tier) -- in 73 % of the bs1
#: layers of formb187b the 5090 came later, so peer_rtt - compute - xfer (the "18-21 us flight") measured the host, not the link.
#: Q1 SOLL 2: the selection (rtt > host part + 2 us) cuts the sample from BELOW -- its median lies above the true peer median whenever peer
#: and host overlap, and "flight = rtt_waited - turn" (join with FORMHP-PEERGRAPH turn_layer_us) is biased UP for the same reason. The
#: GRAPHCLOCK line therefore prints the share ``rtt_waited_n / rtt_stamped_n`` (stamped layers with both seats) next to it.
WAITED_NS = 2000


def seen_there_on() -> bool:
    """v100-1225 (FORMHP-SEEN-THERE): ``FLLIPER_FORMHP_SEEN_THERE`` (environ.py, default on, read at every sample): whether the 5090 waited for an answer is told by the lowest bit of its stamp
    (``formhp_xchg_seen`` of the kernels: 1 = it lay there at the first look), not by :data:`WAITED_NS`. A read more in front of the first look had moved the stamp of an answer that lay there from below 2 us
    to 3 to 5: from then on 97 to 100 % of the layers counted as waited for (in the Qwen's stores 62 to 69 % of a partner's samples stood 2 to 6 us behind the start of the wait, 1 to 3 % before)."""
    return str(os.environ.get("FLLIPER_FORMHP_SEEN_THERE", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-d2d-1029 (FORMHP-PUTGRID split): DOOR trace slots 6 / 7 (formhp_door_protocol.h PUT_GO / PUT_PAYLOAD) -- the leader's GO publish
#: and the last block's entry into the flag tail; put = lead (STORE_ENTER -> GO: settles, seat counts, door checks) + pay (GO -> PAYLOAD:
#: every block's stores + fence + done count) + flag (PAYLOAD -> REQ_STORED: read-back + flags)
PUT_GO, PUT_PAYLOAD = 6, 7
PUT_TERMS: Tuple[str, ...] = ("put_lead", "put_pay", "put_flag")
#: v100-1223: the lead taken apart. The put's leader counts the seats' lookups and, where the layer before had nothing for the CPU, reads that layer's answer in the host's memory before it goes on (the
#: deferred DONE wait, formhp_door_settle): ``put_confirm`` = kernel start -> both done in such a layer, ``put_own`` = the same where nothing was put off (a round's first layer, a layer behind one with
#: CPU lookups), ``put_go`` = from there to the leader's word to the other blocks. ``put_confirm`` - ``put_own`` is the wait for the host's memory.
LEAD_TERMS: Tuple[str, ...] = ("put_confirm", "put_own", "put_go")
DOOR_BIND_NS = 2000  # a door wait longer than this after the peers were in = the CPU answered last
#: formhp-peerpipe-1026: the tier whose result the 5090 waited for last in a layer (layer time = dense + max(tiers))
LAST_TIERS: Tuple[str, ...] = ("host", "peer1", "peer2", "peer", "cpu")

GRAPH_TERMS: Tuple[str, ...] = (
    "moe_span", "dense", "put", "door_store", "host_tier", "peer_wait", "door_wait", "add", "peer_rtt", "cpu_rtt",
)
PEER_TERMS: Tuple[str, ...] = ("busy", "spin", "deliver", "classify", "experts", "send")
#: formhp-hostlayer-1026: the four CAPTURED marks of the verify graph (external CUDA event record nodes, baked into the graph):
#: ``start`` = before the model forward (embed), ``l0`` = entry of layer 0's MoE window, ``lend`` = after the last layer's window,
#: ``end`` = after the model forward (lm_head / logits). They split ``outside`` into the graph's head and tail.
MARKS: Tuple[str, ...] = ("start", "l0", "lend", "end")
#: the mark segments of one sampled replay (ms): ``launch`` = ev0 -> start (stream gap before the graph's first node), ``head`` =
#: start -> l0 (embed, the PLE prep + prefetch fork, layer 0's attention / router / classify), ``moe_ev`` = l0 -> lend (the event twin
#: of ``moe_span``), ``tail`` = lend -> end (last residual, hc mixer, final norm, lm_head, logits), ``post`` = end -> ev1
MARK_TERMS: Tuple[str, ...] = ("launch", "head", "moe_ev", "tail", "post")
#: formhp-graphclock-rest-1104 (A3): the three OPTIONAL marks inside the tail (lend -> end), recorded by ``tail_mark`` from the model forward and the
#: logits processor, and the four terms they cut the tail into (ms, one replay): layer = lend -> t_loop, mix = t_loop -> t_mix, head =
#: t_mix -> t_lmhead, out = t_lmhead -> end. All four are present or none (a missing mark leaves the tail as the one ``tail`` term).
TAIL_MARKS: Tuple[str, ...] = ("t_loop", "t_mix", "t_lmhead")
TAIL_TERMS: Tuple[str, ...] = ("tail_layer", "tail_mix", "tail_head", "tail_out")
#: formhp-p0-1107: the %globaltimer stamp slots of the marks (the C++ RUN re-records event nodes under the reader: ``marks=0/8``); a stamp node next to
#: each event node, read from a table the RUN ring / the replay sample copies. Slot 7 takes the one-time compile stamp.
STAMP_MARK_SLOT: Dict[str, int] = {"start": 0, "l0": 1, "lend": 2, "end": 3, "t_loop": 4, "t_mix": 5, "t_lmhead": 6}
STAMP_SLOTS = 8


def stamp_marks_segments(t: Sequence[int]) -> Optional[Dict[str, float]]:
    """formhp-p0-1107: the mark segments (ms) of one replay from the copied stamp table ``t`` (ns): ``head`` = start -> l0, ``moe_ev`` = l0 -> lend,
    ``tail`` = lend -> end and, when the three tail marks were stamped, the TAIL_TERMS. ``launch`` / ``post`` need the event pair around a Python
    replay and are ABSENT (not zero) in a RUN. None when a core stamp is missing or the chain runs backwards (a torn / foreign table)."""
    g = lambda n: int(t[STAMP_MARK_SLOT[n]])  # noqa: E731
    chain = [g("start"), g("l0"), g("lend"), g("end")]
    if min(chain) <= 0 or any(b < a for a, b in zip(chain, chain[1:])):
        return None
    out = {"head": (chain[1] - chain[0]) / 1e6, "moe_ev": (chain[2] - chain[1]) / 1e6, "tail": (chain[3] - chain[2]) / 1e6}
    tl = [g("lend"), g("t_loop"), g("t_mix"), g("t_lmhead"), g("end")]
    if min(tl) > 0 and all(b >= a for a, b in zip(tl, tl[1:])):
        out.update({k: (b - a) / 1e6 for k, a, b in zip(TAIL_TERMS, tl, tl[1:])})
    return out

#: the clock whose verify graph is being captured (set by its ``start`` mark, cleared by ``end``): ``tail_mark`` routes to it
_TAIL_ARMED: Optional["FormhpGraphClock"] = None


def tail_mark(name: str) -> None:
    """Call-site hook (qwen4_exp model forward, logits processor): a no-op (one global read) unless a GraphClock is armed, i.e. the target verify
    graph is being captured. The first call of a name per capture counts (a second logits call in the same forward does not move the mark)."""
    c = _TAIL_ARMED
    if c is not None:
        c.mark_tail(name)


def disarm_tail() -> None:
    """formhp-graphclock-rest-1104 review SOLL: end the tail arm when a verify capture session ENDS -- the runner calls
    this in a ``finally`` around the capture. A capture aborted between the ``start`` and ``end`` marks would otherwise leave the clock armed:
    eager ``tail_mark`` calls stay harmless (the capture check in ``mark_tail``), but a LATER foreign capture of the same model (prefill / draft /
    peer graph) would record this clock's tail events into ITS graph and overwrite the verify clock's timestamps -- wrong instrument values, never
    wrong tokens. Disarming after a GOOD capture is a no-op (``mark("end")`` already cleared it)."""
    global _TAIL_ARMED
    _TAIL_ARMED = None


def _cardload_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CARDLOAD.get())
    except Exception:  # noqa: BLE001 -- default ON (formhp-decodeutil-1026)
        return True


def _env_int(name: str, default: int) -> int:
    try:
        from flliper.srt.environ import envs

        return max(0, int(getattr(envs, name).get()))
    except Exception:  # noqa: BLE001 -- an instrument never breaks construction
        return default


def _med_max(xs: Sequence[float], fmt: str = "{:.2f}") -> str:
    if not xs:
        return "-"
    s = sorted(xs)
    return (fmt + "/" + fmt).format(s[len(s) // 2], s[-1])


# ---------------------------------------------------------------------------------------------------------------------------
# trace arithmetic (pure: CPU int64 [L, 8] tensors / nested lists)
# ---------------------------------------------------------------------------------------------------------------------------
def segments_from_trace(xchg: Any, door: Any, layers: int, put_door_fused: bool = False) -> Optional[Dict[str, Any]]:
    """Per-replay terms (ns sums over the layers + per-layer rtt lists) from the two stamp tables, or ``None`` when the sample is not
    one complete, ordered replay (a zero stamp, a stamp running backwards inside a layer or across two layers).

    ``put_door_fused`` (formhp-devdraft-c-1028, FORMHP-PUTDOOR): put and the door store are ONE launch of two blocks that run side by
    side, so [X0, X1] and [D0, D1] overlap and the serial program order below cannot hold. Then ``put`` = the launch,
    ``max(X1, D1) - min(X0, D0)``, ``door_store`` = 0, ``host_tier`` starts at ``max(X1, D1)``; each block must still be ordered
    in itself and the rest of the window must follow the launch."""
    X = xchg.tolist() if hasattr(xchg, "tolist") else xchg
    D = door.tolist() if hasattr(door, "tolist") else door
    if len(X) < layers or len(D) < layers or layers <= 0:
        return None
    acc = dict.fromkeys(GRAPH_TERMS, 0)
    acc["gap"] = 0  # formhp-graphclock-rest-1104: idle between two kernels of one window (moe_span minus every other term)
    gap_l: List[int] = []
    peer_rtt_l: List[int] = []
    peer_wait_l: List[int] = []
    cpu_rtt_l: List[int] = []
    dense_l: List[int] = []
    tiermax_l: List[int] = []
    door_wait_l: List[int] = []
    host_tier_l: List[int] = []
    last = dict.fromkeys(LAST_TIERS, 0)
    # formhp-v100-1106: one skip counter per stamped seat (the decode kernel stamps SEAT_SEEN; v2: peer1 / peer2) + the cpu
    skips = {**{f"peer{i + 1}": 0 for i in range(len(SEAT_SEEN))}, "cpu": 0}
    binds = 0
    prev_end: Optional[int] = None
    for l in range(layers):
        x, d = X[l], D[l]
        xs = [int(x[i]) for i in range(5)]
        ds = [int(d[i]) for i in range(5)]
        seen = [int(x[i]) if len(x) > i else 0 for i in SEAT_SEEN]
        door_skipped = len(d) > DOOR_SKIPPED and int(d[DOOR_SKIPPED]) == 1
        if min(xs) <= 0 or min(ds) <= 0:
            return None
        # program order of one window: put (X0,X1) -> door store (D0,D1) -> host tier -> peer wait (X2,X3) -> add (X4) -> door wait
        # (D2,D3) -> copy (D4)
        if put_door_fused:
            if xs[REQ_STORED] < xs[STORE_ENTER] or ds[REQ_STORED] < ds[STORE_ENTER]:
                return None
            store_in, store_out = min(xs[STORE_ENTER], ds[STORE_ENTER]), max(xs[REQ_STORED], ds[REQ_STORED])
            order = (store_in, store_out, xs[WAIT_ENTER], xs[WAIT_OK], xs[COPY_END], ds[WAIT_ENTER], ds[WAIT_OK], ds[COPY_END])
        else:
            store_in, store_out = xs[STORE_ENTER], ds[REQ_STORED]
            order = (xs[STORE_ENTER], xs[REQ_STORED], ds[STORE_ENTER], ds[REQ_STORED], xs[WAIT_ENTER], xs[WAIT_OK], xs[COPY_END],
                     ds[WAIT_ENTER], ds[WAIT_OK], ds[COPY_END])
        if any(b < a for a, b in zip(order, order[1:])):
            return None
        if prev_end is not None:
            if store_in < prev_end:
                return None
            acc["dense"] += store_in - prev_end
            dense_l.append(store_in - prev_end)
        if put_door_fused:
            acc["put"] += store_out - store_in
        else:
            acc["put"] += xs[REQ_STORED] - xs[STORE_ENTER]
            acc["door_store"] += ds[REQ_STORED] - ds[STORE_ENTER]
        acc["host_tier"] += xs[WAIT_ENTER] - store_out
        host_tier_l.append(xs[WAIT_ENTER] - store_out)
        # the two places a window's own time was not named: put end -> door store start (0 when put and door store are one launch) and
        # peer add end -> door wait entry; both lie between stamps of the same layer, so they are >= 0 by the order check above
        g = (0 if put_door_fused else ds[STORE_ENTER] - xs[REQ_STORED]) + (ds[WAIT_ENTER] - xs[COPY_END])
        acc["gap"] += g
        gap_l.append(g)
        pw = xs[WAIT_OK] - xs[WAIT_ENTER]
        acc["peer_wait"] += pw
        peer_wait_l.append(pw)
        dw = ds[WAIT_OK] - ds[WAIT_ENTER]
        acc["door_wait"] += dw
        door_wait_l.append(dw)
        binds += 1 if dw > DOOR_BIND_NS else 0
        # formhp-peerpipe-1026: which tier the 5090 waited for LAST in this layer, and the layer's max(tiers) from the window's first store
        # (layer time = dense + max(tiers)). CPU if the door wait bound; else the later peer seat if the peer wait bound (by the seat
        # stamps; "peer" when the kernel wrote none); else the 5090's own tier was the last one.
        if dw > DOOR_BIND_NS:
            who, t_last = "cpu", ds[WAIT_OK]
        elif pw > DOOR_BIND_NS:
            t_last = xs[WAIT_OK]
            # formhp-v100-1106: the LATEST stamped seat (ties: the lower seat, the v2 rule s0 >= s1 -> peer1); with N > 2 partners
            # "peer2" = the second stamp = the last of seats 1..N-1 (SEAT_SEEN legend), i.e. "a partner after seat 0"
            who = "peer" if all(v <= 0 for v in seen) else f"peer{1 + max(range(len(seen)), key=lambda i: (seen[i], -i))}"
        else:
            who, t_last = "host", xs[WAIT_ENTER]
        last[who] = last.get(who, 0) + 1
        tiermax_l.append(t_last - min(xs[STORE_ENTER], ds[STORE_ENTER]))
        if len(x) > SEATS_STAMPED and int(x[SEATS_STAMPED]) == 1:  # the skip kernel stamped this layer: a 0 is a skipped seat
            for i, v in enumerate(seen):
                skips[f"peer{i + 1}"] += 1 if v == 0 else 0
        skips["cpu"] += 1 if door_skipped else 0
        acc["add"] += (xs[COPY_END] - xs[WAIT_OK]) + (ds[COPY_END] - ds[WAIT_OK])
        pr, cr = xs[WAIT_OK] - xs[REQ_STORED], ds[WAIT_OK] - ds[REQ_STORED]
        acc["peer_rtt"] += pr
        acc["cpu_rtt"] += cr
        peer_rtt_l.append(pr)
        cpu_rtt_l.append(cr)
        prev_end = ds[COPY_END]
    acc["moe_span"] = int(D[layers - 1][COPY_END]) - int(X[0][STORE_ENTER])
    out: Dict[str, Any] = {k: float(v) for k, v in acc.items()}
    out["door_binds"] = binds
    out["peer_rtt_l"] = peer_rtt_l
    out["peer_wait_l"] = peer_wait_l
    out["cpu_rtt_l"] = cpu_rtt_l
    out["door_wait_l"] = door_wait_l
    out["host_tier_l"] = host_tier_l
    out["dense_l"] = dense_l
    out["gap_l"] = gap_l
    out["tiermax_l"] = tiermax_l
    out["last"] = last
    out["skips"] = skips
    return out




def peer_waits_us(xchg: Any, layers: int) -> List[Optional[float]]:
    """nemochonk-1221 (k49): ``X.WAIT_OK - X.WAIT_ENTER`` of every layer in us (the 5090 spinning for the peers' partials: the L2 prefetch's window),
    None where the layer carries no valid pair of stamps."""
    X = xchg.tolist() if hasattr(xchg, "tolist") else xchg
    out: List[Optional[float]] = []
    for l in range(min(int(layers), len(X))):
        try:
            we, wo = int(X[l][WAIT_ENTER]), int(X[l][WAIT_OK])
        except (IndexError, TypeError, ValueError):
            out.append(None)
            continue
        out.append((wo - we) / 1e3 if we > 0 and wo >= we else None)
    return out


def legs_from_trace(xchg: Any, layers: int, there: bool = False) -> Dict[str, List[float]]:
    """Per-layer seat legs of the host's peer exchange, in us, from the tier-skip wait's seat stamps (``SEAT_SEEN``; empty lists when the
    layer was not stamped, e.g. an older kernel library, or a seat had no entries and was not waited on):

    * ``seat0`` / ``seat1`` = request stored -> that seat's partial flag seen (the seat's whole round trip without the header check);
      formhp-v100-1106: with N > 2 partners ``seat1`` is the LAST of seats 1..N-1 (the kernel's second seat word), not seat 1 alone;
    * ``skew`` = ``seat1 - seat0`` (signed: > 0 seat 1 -- with N > 2: the slowest later seat -- answered later); ``detect`` = last flag
      seen -> every header checked (``WAIT_OK``).
    The per-leg numbers that need the PEER's clock (its header check / copy / compute / payload / read-back) are in FORMHP-PEERGRAPH;
    ``devtools/formhp_peerrtt_split.py`` joins the two. ``seat_layers`` (formhp-peerskew-1104) is the layer index of every ``seat0`` /
    ``seat1`` entry -- the flat lists lose it whenever a layer is skipped, the FORMHP-PEERSKEW accumulator needs it.
    ``there`` (v100-1225): the stamps say themselves whether the last answer was waited for (:func:`seen_there_on`)."""
    X = xchg.tolist() if hasattr(xchg, "tolist") else xchg
    out: Dict[str, List[float]] = {k: [] for k in LEG_TERMS + ("rtt_waited", "rtt_stamped", "seat_layers") + (("waited",) if there else ())}
    if len(X) < layers or layers <= 0 or len(X[0]) <= SEATS_STAMPED:
        return out
    for l in range(layers):
        x = [int(v) for v in X[l][: SEATS_STAMPED + 1]]
        rs, wo, we = x[REQ_STORED], x[WAIT_OK], x[WAIT_ENTER]
        f0, f1 = x[SEAT_SEEN[0]], x[SEAT_SEEN[1]]
        if x[SEATS_STAMPED] != 1 or min(rs, wo) <= 0:
            continue
        if f0 > 0 and f1 > 0 and rs <= f0 <= wo and rs <= f1 <= wo:
            out["seat0"].append((f0 - rs) / 1e3)
            out["seat1"].append((f1 - rs) / 1e3)
            out["seat_layers"].append(l)
            out["skew"].append((f1 - f0) / 1e3)
            out["detect"].append((wo - max(f0, f1)) / 1e3)
            out["rtt_stamped"].append((max(f0, f1) - rs) / 1e3)  # Q1 SOLL 2: every stamped layer (the denominator of the share)
            if there:
                out["waited"].append((max(f0, f1) & 1) == 0)  # beside ``seat_layers``: did this card wait for the last answer of the layer
            if (max(f0, f1) & 1) == 0 if there else (we > 0 and max(f0, f1) - we > WAITED_NS):  # formhp-d2d-1029: the 5090 waited -> the stamp is the arrival
                out["rtt_waited"].append((max(f0, f1) - rs) / 1e3)
    return out


def seat_legs_from_trace(xchg: Any, seat: Any, layers: int, n_seats: int, all_waited: bool = False, there: bool = False) -> Dict[str, List[Any]]:
    """formhp-roundclock-1107: per stamped layer, EVERY seat's leg (us, request stored -> that seat's partial flag seen) from the per-seat
    table of the N-partner endpoint (``seat`` = ``[L, SEAT_TRACE_STRIDE]``), aligned with the exchange trace's REQ_STORED / WAIT_OK.
    ``seat_n_layers`` = the layer of each entry, ``seat_c`` = its censoring level (us, see below), ``seat_n`` = one list of ``n_seats`` values per entry (None = that seat not waited on in
    that layer, or its stamp outside [REQ_STORED, WAIT_OK]); a layer whose exchange words are not stamped (SEATS_STAMPED != 1) or that no
    seat stamped is left out. Pure (CPU int64 tensors / nested lists).
    ``all_waited`` (v100-1224): no layer gets a level, every leg counts as an arrival.
    ``there`` (v100-1225, :func:`seen_there_on`): the stamps say it seat by seat: ``seat_there`` = one list of ``n_seats`` values per entry, True = the answer lay there at the first look, its leg says only
    that it came before; no layer gets a level then."""
    X = xchg.tolist() if hasattr(xchg, "tolist") else xchg
    S = seat.tolist() if hasattr(seat, "tolist") else seat
    out: Dict[str, List[Any]] = {"seat_n_layers": [], "seat_n": [], "seat_c": [], **({"seat_there": []} if there else {})}
    n = max(0, min(int(n_seats), SEAT_TRACE_STRIDE))
    if n <= 0 or layers <= 0 or len(X) < layers or len(S) < layers or len(X[0]) <= SEATS_STAMPED:
        return out
    for l in range(layers):
        x = X[l]
        rs, wo = int(x[REQ_STORED]), int(x[WAIT_OK])
        if int(x[SEATS_STAMPED]) != 1 or min(rs, wo) <= 0:
            continue
        vals: List[Optional[float]] = []
        for s_ in range(n):
            f = int(S[l][s_]) if len(S[l]) > s_ else 0
            vals.append((f - rs) / 1e3 if f > 0 and rs <= f <= wo else None)
        if any(v is not None for v in vals):
            out["seat_n_layers"].append(l)
            out["seat_n"].append(vals)
            # formhp-classcost-lookup-1107: the CENSORING level of this layer's legs (us from request stored to the moment the 5090 started to wait):
            # a seat whose flag was already set when the wait began is stamped at the wait's first poll, so its leg is only an upper bound of its
            # arrival -- a leg within WAITED_NS of this level is censored from below, a leg beyond it is the real arrival. None = not stamped.
            we = int(x[WAIT_ENTER])
            out["seat_c"].append((we - rs) / 1e3 if we > 0 and not all_waited and not there else None)
            if there:
                out["seat_there"].append([None if v is None else bool(int(S[l][s_]) & 1) for s_, v in enumerate(vals)])
    return out


def _skip_keys(recs: Any) -> Tuple[str, ...]:
    """formhp-v100-1106: the skip counters of a window's records -- peer1, peer2 (always, the v2 line), every further stamped seat, cpu."""
    extra = sorted({k for r in recs for k in (r.get("skips", {}) or {}) if k.startswith("peer") and k not in ("peer1", "peer2")},
                   key=lambda k: int(k[4:]) if k[4:].isdigit() else 0)
    return ("peer1", "peer2", *extra, "cpu")


def put_split_from_trace(xchg: Any, door: Any, layers: int) -> Dict[str, List[float]]:
    """formhp-d2d-1029: per layer (us) the three parts of the grid put from the door trace's PUT_GO / PUT_PAYLOAD stamps; a layer without
    both stamps (an older kernel, the two-block put, a drained put) or out of order is skipped."""
    X = xchg.tolist() if hasattr(xchg, "tolist") else xchg
    D = door.tolist() if hasattr(door, "tolist") else door
    out: Dict[str, List[float]] = {k: [] for k in PUT_TERMS + LEAD_TERMS}
    if len(X) < layers or len(D) < layers or layers <= 0 or len(D[0]) <= PUT_PAYLOAD:
        return out
    for l in range(layers):
        x0, x1 = int(X[l][STORE_ENTER]), int(X[l][REQ_STORED])
        go, pay = int(D[l][PUT_GO]), int(D[l][PUT_PAYLOAD])
        if min(x0, x1, go, pay) <= 0 or not (x0 <= go <= pay <= x1):
            continue
        out["put_lead"].append((go - x0) / 1e3)
        d0 = int(D[l][STORE_ENTER])                              # stamped behind the settle
        if x0 <= d0 <= go:
            put_off = l > 0 and int(D[l - 1][DOOR_SKIPPED]) == 1  # a round's last layer never puts its wait off
            out["put_confirm" if put_off else "put_own"].append((d0 - x0) / 1e3)
            out["put_go"].append((go - d0) / 1e3)
        out["put_pay"].append((pay - go) / 1e3)
        out["put_flag"].append((x1 - pay) / 1e3)
    return out


def mark_segments(elapsed: Callable[[Any, Any], float], ev0: Any, marks: Dict[str, Any], ev1: Any) -> Optional[Dict[str, float]]:
    """The MARK_TERMS (ms) of one replay from ``elapsed(a, b)`` (``torch.cuda.Event.elapsed_time`` or a CPU stand-in), or ``None``
    when a mark is missing or the chain ev0 <= start <= l0 <= lend <= end <= ev1 runs backwards (a mark of another replay)."""
    if ev0 is None or ev1 is None or any(marks.get(k) is None for k in MARKS):
        return None
    chain = [ev0] + [marks[k] for k in MARKS] + [ev1]
    try:
        seg = [float(elapsed(a, b)) for a, b in zip(chain, chain[1:])]
    except Exception:  # noqa: BLE001 -- an unrecorded event: no sample, never a raise on the replay path
        return None
    if any(v < 0.0 for v in seg):
        return None
    return dict(zip(MARK_TERMS, seg))


def tail_segments(elapsed: Callable[[Any, Any], float], lend: Any, tail_marks: Dict[str, Any], end: Any) -> Optional[Dict[str, float]]:
    """The TAIL_TERMS (ms) of one replay from ``elapsed(a, b)``: lend -> t_loop -> t_mix -> t_lmhead -> end, or ``None`` when a mark is missing or
    the chain runs backwards (a mark of another replay). The four add up to the ``tail`` term of ``mark_segments`` (same events)."""
    if lend is None or end is None or any(tail_marks.get(k) is None for k in TAIL_MARKS):
        return None
    chain = [lend] + [tail_marks[k] for k in TAIL_MARKS] + [end]
    try:
        seg = [float(elapsed(a, b)) for a, b in zip(chain, chain[1:])]
    except Exception:  # noqa: BLE001 -- an unrecorded event: no sample, never a raise on the replay path
        return None
    if any(v < 0.0 for v in seg):
        return None
    return dict(zip(TAIL_TERMS, seg))


# ---------------------------------------------------------------------------------------------------------------------------
# host: the captured window
# ---------------------------------------------------------------------------------------------------------------------------
class FormhpGraphClock:
    """Owner of the two device trace tables of the captured window + the sampled readout. ``device`` cpu = tests (copies are sync,
    no events)."""

    def __init__(self, layers: int, device: Any, *, every: int = 16, per_line: int = 8, rank: int = 0,
                 door_stats: Optional[Callable[[], Optional[Tuple[int, ...]]]] = None,
                 emit: Optional[Callable[[str], None]] = None, seats: int = 2):
        self.layers = int(layers)
        self.device = torch.device(device)
        self.every = max(1, int(every))
        self.per_line = max(1, int(per_line))
        self.rank = int(rank)
        self.door_stats = door_stats
        self.emit = emit if emit is not None else logger.info
        self.cuda = self.device.type == "cuda"
        # formhp-dense-1026: FORMHP-DENSECLOCK (formhp_denseclock.py) -- sub-block events of the captured verify graph, armed by the
        # ``start`` / ``end`` marks below, read with each completed sample, one line next to the GRAPHCLOCK line
        from flliper.srt.formhp_denseclock import denseclock_from_env

        self.dense = denseclock_from_env(cuda=self.cuda, rank=int(rank))
        # formhp-peerskew-1104: FORMHP-PEERSKEW (formhp_peerskew.py) -- per layer, the two partners' seat legs against each other and
        # the TierCostRecorder's per-partner expert counts, med/p90 over a window of every_lines GRAPHCLOCK lines. Pure aggregation
        # of the legs this class already computes; no stamp, no sync. CARDLOAD-style, it logs its own line.
        from flliper.srt.formhp_peerskew import peerskew_from_env

        self._skew = peerskew_from_env(layers=self.layers, rank=int(rank))
        self.skew_emit: Callable[[str], None] = logger.info
        if self._skew is not None:
            self._skew.emit = lambda s: self.skew_emit(s)
        self.xchg_trace = torch.zeros((self.layers, TRACE_STRIDE), dtype=torch.int64, device=self.device)
        self.door_trace = torch.zeros((self.layers, TRACE_STRIDE), dtype=torch.int64, device=self.device)
        self._h_x = torch.zeros((self.layers, TRACE_STRIDE), dtype=torch.int64, pin_memory=self.cuda)
        self._h_d = torch.zeros((self.layers, TRACE_STRIDE), dtype=torch.int64, pin_memory=self.cuda)
        # formhp-roundclock-1107 (A): the per-seat seen table of the N-partner endpoint (N > 2 only; two partners: none, the legacy kernels)
        self.seats = int(seats)
        self.seat_trace: Optional[torch.Tensor] = None
        self._h_s: Optional[torch.Tensor] = None
        if self.seats > 2 and _seat_trace_on():
            self.seat_trace = torch.zeros((self.layers, SEAT_TRACE_STRIDE), dtype=torch.int64, device=self.device)
            self._h_s = torch.zeros((self.layers, SEAT_TRACE_STRIDE), dtype=torch.int64, pin_memory=self.cuda)
            logger.info("%s ON: per-seat seen table [%d, %d] for %d partner seats (one %%globaltimer word per seat and layer, thread 0 of the "
                        "tier-skip wait / the tail leader; copied with the exchange trace on the sampled replays -- in the C++ RUN behind EVERY round "
                        "into the trace ring, L x 48 B) -> FORMHP-PEERSKEW "
                        "seat0..seat%d_med_us + last_share (the seat the 5090 waited for last); FEATURE-EFFECT peerskew-seats metric = "
                        "seat_imbalance_ms (slowest - fastest seat, SUM of per-layer medians per round), target <= 1 ms "
                        "(FLLIPER_FORMHP_SEAT_TRACE=0 = off)", SEAT_TRACE_MARK, self.layers, SEAT_TRACE_STRIDE, self.seats, self.seats - 1)
        # formhp-moewin-1029: the host-split stamp table (layers/moe/formhp_hostsplit.py): host_tier -> marlin / zc / shared / add; the
        # captured window stamps it, the sampled replay copies it with the two trace tables (None = switch off)
        self.hostsplit = None
        self._h_h = None
        self._hs_invalid = 0
        #: v100-1224 (FORMHP-WAYS): () -> the parts of a recorded round the switch file has turned off now
        self.ways_off: Optional[Callable[[], List[str]]] = None
        #: v100-1224: () -> the window's tail asks for everything at once (FORMHP-TAIL-QUICK). The tail before it saw an answer that was already there 3 to 5 us behind the start of its wait, more than
        #: WAITED_NS: every layer counted as waited for (rtt_waited_share=1.00 in every line of the Qwen's), and the cost table (formhp_tier_cost) is made of samples judged like that. The new one sees such
        #: an answer after one us; judged by the same rule the table would drift to other prices and the plan to other places in the very start that is to say what the tail is worth. So under it the cost
        #: table's legs go on counting as they did. The judgement itself is put right in a step of its own, with a mark in the table for the clock it was made with.
        self.tail_quick_fn: Optional[Callable[[], bool]] = None
        #: v100-1225 (FORMHP-SEEN-THERE): the library stamps like this (formhp_xchg_seen_there); then the judgement above is the stamps' own and holds for every tail
        self.seat_there = False
        try:
            from flliper.srt.layers.moe.formhp_hostsplit import hostsplit_from_env

            self.hostsplit = hostsplit_from_env(self.layers, self.device)
        except Exception:  # noqa: BLE001 -- an instrument never breaks construction
            self.hostsplit = None
        if self.hostsplit is not None:
            self._h_h = torch.zeros(tuple(self.hostsplit.trace.shape), dtype=torch.int64, pin_memory=self.cuda)
        # formhp-p0-1107: the stamp tables of the marks (this class) and of the DENSECLOCK (formhp_denseclock) -- cards only
        self.mark_trace: Optional[torch.Tensor] = None
        self._h_m: Optional[torch.Tensor] = None
        self._mark_stamp = None
        if self.cuda:
            try:
                from flliper.srt.layers.moe.formhp_hostsplit import _HAS_TRITON, launch_stamp

                if _HAS_TRITON:
                    self.mark_trace = torch.zeros(STAMP_SLOTS, dtype=torch.int64, device=self.device)
                    self._h_m = torch.zeros(STAMP_SLOTS, dtype=torch.int64, pin_memory=True)
                    launch_stamp(self.mark_trace, STAMP_SLOTS - 1)   # compile + load now: a first Triton launch inside a capture would JIT mid-capture
                    self._mark_stamp = lambda slot: launch_stamp(self.mark_trace, int(slot))
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks construction
                logger.warning("FORMHP-GRAPHCLOCK mark stamps not armed (%s: %s): marks stay event nodes (a RUN cannot read them)", type(exc).__name__, exc)
                self.mark_trace = self._h_m = self._mark_stamp = None
        # qwen-ruecknahme-1223: FORMHP-TAILCLOCK (formhp_tailclock) -- the parts of a round between two check passes; its table rides the RUN ring behind every replay
        from flliper.srt import formhp_tailclock as _tailclock

        self.tailclock = _tailclock.for_card(self.device, int(rank)) if self.mark_trace is not None else None
        self._replays = 0
        self._sample_round: Optional[int] = None
        self._pending_round: Optional[int] = None
        #: nemochonk-1223 (formhp_window_fork): the order the sampled replay ran, 1 = the experts beside the mixer, 0 = after it, None = a model without a fork
        self._sample_arm: Optional[int] = None
        self._pending_arm: Optional[int] = None
        self._sample_first: Optional[int] = None      # qwen-v100-1223: ... and whether its mixers went in front of the experts on the card (None = no fork)
        self._pending_first: Optional[int] = None
        self._sample_set: Optional[int] = None        # ds41-1228: ... and which set of launches (formhp_window_fork.compare_launches; None = there is one)
        self._pending_set: Optional[int] = None
        #: the 3080s' own time a window, over their board (formhp_peer_turn.Reader; made with the first sample of a model that forks), None = the round trip as this card saw it
        self.peer_turns: Any = None
        self._turns_asked = False
        self._ev0: Any = None
        self._pending: Optional[Tuple[Any, Any, Any]] = None  # (ev0, ev1, ev_copied)
        self._recs: List[Dict[str, Any]] = []
        self._invalid = 0
        self._door_prev: Optional[Tuple[int, ...]] = self._read_door()
        # formhp-cpucost-1026: the door adapter's per-request cost histogram (door_stats_reader(...).cost), interval deltas
        self._cost_prev = self._read_cost()
        # formhp-cpuwarm-1026: the CPU warm-up's lifetime counters (door_stats_reader(...).warm), one FORMHP-CPU-WARM line per line
        self._warm_prev = self._read_warm()
        self.warm_emit: Callable[[str], None] = logger.info
        self.lines_written = 0
        # formhp-hostlayer-1026: the captured marks (``mark``) and the replay count at the sampled replay's end -- the marks are
        # re-recorded by EVERY replay, so a sample reads them only while no later replay was launched
        self._marks: Dict[str, Any] = {}
        self._tail_marks: Dict[str, Any] = {}  # formhp-graphclock-rest-1104: TAIL_MARKS events of the verify capture
        self._pending_replays = -1
        self._marks_stale = 0
        # formhp-decodeutil-1026: FORMHP-CARDLOAD -- the window period (replay launch -> next replay launch) is the denominator
        self._cardload = _cardload_on()
        self._period = None
        self._split_prev: Optional[Tuple[Tuple[float, ...], int]] = None
        #: CARDLOAD lines go to the log, not through ``emit`` (the GRAPHCLOCK line consumer, e.g. a test or the swap tuner)
        self.cardload_emit: Callable[[str], None] = logger.info
        if self._cardload:
            from flliper.srt.formhp_cardload import PeriodMeter

            self._period = PeriodMeter()
        # §25 RUN: the C++ round engine replays the verify graph -- before_replay / after_replay never run there; the trace copy rides
        # the engine's post ops into a pinned host ring (run_engine_ops), the RUN consumer reads a slot per sampled round (run_sample)
        self._run_ring: Optional[Dict[str, Any]] = None
        self._run_samples = 0
        self._run_torn = 0

    # -- §25: the clock inside a RUN (cxx-dauerschleife-1106; 230dk bs6: GRAPHCLOCK blind in the RUN, the 5090 side of the round --
    #    dense / host tier / peer wait / door wait -- unmeasurable, the +2.5 ms load-adjusted wait on the 5090 unsplittable) ----------
    RUN_RING = 16

    def run_engine_ops(self) -> Tuple[List[Any], List[Any]]:
        """(ops, keep) for the RUN program, behind the verify replay every round: D2H of the exchange / door (/ host-split) (/ per-seat,
        formhp-roundclock-1107: N > 2 partners, L x 48 B) trace into slot ``round % RUN_RING`` of a pinned host ring, then a stream-ordered
        WRITE64 of the engine round into the slot's stamp -- the reader takes a slot only when its stamp names the round it wants (never a
        torn or a later round's slot). 2-3 x L x 64 B (+ L x 48 B with the per-seat table) EVERY round (48 layers: 6-11 KiB), no event, no
        sync; the reader samples every ``every``-th."""
        from flliper.srt.speculative import formhp_round_loop as rl

        if not self.cuda:
            raise ValueError("run_engine_ops of a cpu clock")
        n = int(self.RUN_RING)
        if self._run_ring is None:  # a RUN start (after boot): the pinned allocations under the capture gate (formhp-capgate-cover-1103)
            from flliper.srt.formhp_capture_gate import gated_pin

            mk = lambda t: gated_pin(torch.zeros, (n,) + tuple(t.shape), dtype=torch.int64, what="gclk.run_ring")  # noqa: E731
            st = gated_pin(torch.empty, (n,), dtype=torch.int64, what="gclk.run_ring")
            st.fill_(-1)
            self._run_ring = {"x": mk(self.xchg_trace), "d": mk(self.door_trace),
                              "h": mk(self.hostsplit.trace) if self.hostsplit is not None else None, "st": st}
            if self.mark_trace is not None:   # formhp-p0-1107: the mark stamps ride the ring (8 words) ...
                self._run_ring["m"] = mk(self.mark_trace)
            d = self.dense
            if d is not None and d.stamp and d.table is not None and d.host is not d.table:
                self._run_ring["t"] = mk(d.table)   # ... and the DENSECLOCK stamp table (STAMP_SLOTS = 256 int64 words = 2 KiB per round)
            if self.seat_trace is not None:  # formhp-roundclock-1107: the per-seat table rides the same ring (N > 2 only)
                self._run_ring["s"] = mk(self.seat_trace)
            if self.tailclock is not None:   # qwen-ruecknahme-1223: the stretch of the round before this replay (8 words)
                self._run_ring["r"] = mk(self.tailclock.table)
                self._run_ring["q"] = mk(self.tailclock.draft_table)   # ... and the draft in it (32 words)
        rr = self._run_ring
        ops: List[Any] = []
        for key, dev in (("x", self.xchg_trace), ("d", self.door_trace), ("h", getattr(self.hostsplit, "trace", None)),
                         ("s", self.seat_trace), ("m", self.mark_trace), ("r", getattr(getattr(self, "tailclock", None), "table", None)),
                         ("q", getattr(getattr(self, "tailclock", None), "draft_table", None)),
                         ("t", self.dense.table if (self.dense is not None and self.dense.stamp and self.dense.host is not self.dense.table) else None)):
            if rr.get(key) is None or dev is None:
                continue
            nb = int(dev.numel()) * dev.element_size()
            ops.append(rl.Op(rl.OP_D2H, a=int(rr[key].data_ptr()), b=int(dev.data_ptr()), n=nb, flags=rl.F_RING_A, ring_stride=nb, user=n,
                             name=f"gclk.run.{key}"))
        ops.append(rl.Op(rl.OP_WRITE64, a=int(rr["st"].data_ptr()), b=0, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=n,
                         name="gclk.run.stamp"))
        return ops, [rr]

    def run_sample(self, engine_round: int, round_no: Optional[int] = None) -> Optional[str]:
        """The RUN consumer, per consumed round (``engine_round`` = the engine's round, ``round_no`` = the protocol round the peers sample
        by): every ``every``-th round the ring slot of that round -> the host mirrors -> the same segment readout as a replay sample.
        span = moe_span (no event pair around an engine replay: ``outside`` is unmeasured there, the line says ``span_src=run``)."""
        rr = self._run_ring
        if rr is None:
            return None
        key = int(engine_round) if round_no is None else int(round_no)
        if key % self.every != 0:
            return None
        from flliper.srt.layers.attention import formhp_gdn_aside as _aside

        _aside.refresh()   # qwen-v100-1223 (FORMHP-GDN-ASIDE): a run has no Python in its rounds -- the live switch reaches its words from here
        slot = int(engine_round) % int(self.RUN_RING)
        if int(rr["st"][slot]) != int(engine_round):
            self._run_torn += 1
            self._invalid += 1
            return self._write() if len(self._recs) + self._invalid >= self.per_line else None
        self._h_x.copy_(rr["x"][slot])
        self._h_d.copy_(rr["d"][slot])
        if self._h_h is not None and rr.get("h") is not None:
            self._h_h.copy_(rr["h"][slot])
        if self._h_s is not None and rr.get("s") is not None:
            self._h_s.copy_(rr["s"][slot])
        marks = None
        if self._h_m is not None and rr.get("m") is not None:   # formhp-p0-1107: the marks of the RUN round from its own copied stamps
            self._h_m.copy_(rr["m"][slot])
            marks = stamp_marks_segments(self._h_m.tolist())
            if marks is None:
                self._marks_stale += 1
        if self.dense is not None and self.dense.stamp and rr.get("t") is not None:
            self.dense.host.copy_(rr["t"][slot])
        if rr.get("r") is not None and rr.get("m") is not None:
            before = (int(engine_round) - 1) % int(self.RUN_RING)
            if int(rr["st"][before]) == int(engine_round) - 1:      # (the RUN's first round has none before it)
                stretch = rr["r"][slot].tolist()
                if self.tailclock.take(stretch, int(rr["m"][slot][STAMP_MARK_SLOT["start"]]), int(rr["m"][before][STAMP_MARK_SLOT["start"]]),
                                       int(rr["m"][before][STAMP_MARK_SLOT["end"]])) and rr.get("q") is not None:
                    self.tailclock.take_draft(rr["q"][slot].tolist(), stretch)
        self._run_samples += 1
        self._pending_round = None if round_no is None else int(round_no)
        return self._ingest(None, marks, fresh=True)

    @property
    def xchg_ptr(self) -> int:
        return int(self.xchg_trace.data_ptr())

    @property
    def door_ptr(self) -> int:
        return int(self.door_trace.data_ptr())

    @property
    def seat_ptr(self) -> int:
        """formhp-roundclock-1107: the per-seat seen table's address (0 = none: two partners or the switch off)."""
        return int(self.seat_trace.data_ptr()) if self.seat_trace is not None else 0

    def _read_cost(self):
        fn = getattr(self.door_stats, "cost", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:  # noqa: BLE001 -- an instrument
            return None

    def _read_warm(self):
        fn = getattr(self.door_stats, "warm", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:  # noqa: BLE001 -- an instrument
            return None

    def _warm_line(self, peer_door_ms=None, door_ms=None) -> Optional[str]:
        """FORMHP-CPU-WARM over this interval: hits / misses / saved us per decode window (formhp_cpu_warm.interval_line);
        formhp-e1-cpuwarm-1103: this interval's peer_wait + door_wait per replay feed FEATURE-EFFECT cpu-warm-e1."""
        now = self._read_warm()
        prev, self._warm_prev = self._warm_prev, now
        if now is None:
            return None
        from flliper.srt.layers.moe.formhp_cpu_warm import interval_line

        return interval_line(prev, now, rank=self.rank, peer_door_ms=peer_door_ms, door_ms=door_ms)

    def _cost_part(self) -> Optional[str]:
        """``door_cost_med_us=a+b/expert door_cost_mean_us=a+b/expert door_cost_reqs=N`` over this interval's door requests
        (the poller's own clock per request vs its distinct experts; median = typical request, mean = with the tails)."""
        now = self._read_cost()
        prev, self._cost_prev = self._cost_prev, now
        if now is None or prev is None:
            return None
        from flliper.srt.layers.moe.formhp_door_runtime import cost_fit

        fit = cost_fit(now[0] - prev[0], now[1] - prev[1])
        if fit is None:
            return "door_cost_med_us=- door_cost_mean_us=-"
        return (f"door_cost_med_us={fit['fixed_med_us']:.1f}+{fit['per_expert_med_us']:.1f}/expert "
                f"door_cost_mean_us={fit['fixed_mean_us']:.1f}+{fit['per_expert_mean_us']:.1f}/expert "
                f"door_cost_reqs={fit['requests']} door_cost_n={fit['n_min']}..{fit['n_max']}")

    def _door_stage_part(self) -> str:
        """formhp-winfix-1102: ``door_prep_us / door_pub_us / door_turn_us`` (median/p90) from the poller's trace ring, the records since the last line."""
        fn = getattr(self.door_stats, "trace", None)
        if fn is None:
            return "door_stage=-"
        try:
            rec = fn()
            if rec is None:   # the trace ring is off (or nothing recorded yet)
                return "door_stage=-"
            n, last, prep, pub, turn = door_stage_summary(rec, int(getattr(self, "_door_trace_seq", 0)))
        except Exception:  # noqa: BLE001 -- an instrument never breaks the line
            return "door_stage=-"
        self._door_trace_seq = last
        f = (lambda v: "-" if v is None else f"{v[0]:.1f}/{v[1]:.1f}")
        return f"door_stage_n={n} door_prep_us={f(prep)} door_pub_us={f(pub)} door_turn_us={f(turn)}"

    def _read_door(self) -> Optional[Tuple[int, ...]]:
        if self.door_stats is None:
            return None
        try:
            return self.door_stats()
        except Exception:  # noqa: BLE001
            return None

    # -- captured marks (FormhpGraphRuntime.capture_mark, called only while the verify graph is being captured) -------------
    def mark(self, name: str) -> None:
        """Record mark ``name`` (one of MARKS) on the current stream. Under capture an ``external`` event record becomes a node of the
        graph, re-recorded by every replay (one timestamp write; no sync, no host work on replay). CPU: a perf_counter stand-in."""
        if name not in MARKS:
            raise ValueError(f"unknown FORMHP-GRAPHCLOCK mark {name!r} (known: {MARKS})")
        if self.dense is not None and name in ("start", "end"):
            (self.dense.arm if name == "start" else self.dense.disarm)()
        global _TAIL_ARMED
        if name == "start":
            _TAIL_ARMED = self
            self._tail_seen: set = set()
        elif name == "end" and _TAIL_ARMED is self:
            _TAIL_ARMED = None
        if self.cuda and self._mark_stamp is not None:
            self._marks[name] = "stamp"   # nemochonk-1223: the stamp alone -- the event node beside it was re-recorded by every replay and read late, never in time
            self._stamp_mark(name)
        elif self.cuda:
            try:
                ev = self._marks.get(name)
                if ev is None:
                    ev = torch.cuda.Event(enable_timing=True, external=True)
                    self._marks[name] = ev
                ev.record()
            except Exception:  # noqa: BLE001 -- an instrument never breaks a capture
                self._marks.pop(name, None)
        else:
            self._marks[name] = time.perf_counter()

    def _stamp_mark(self, name: str) -> None:
        """formhp-p0-1107: the stamp node next to the event node of mark ``name`` (a one-thread %globaltimer kernel under capture)."""
        fn = self._mark_stamp
        slot = STAMP_MARK_SLOT.get(name)
        if fn is None or slot is None:
            return
        try:
            fn(slot)
        except Exception:  # noqa: BLE001 -- an instrument never breaks a capture
            pass

    def mark_tail(self, name: str) -> None:
        """formhp-graphclock-rest-1104: record tail mark ``name`` (one of TAIL_MARKS) on the current stream, like ``mark`` (an ``external`` event
        node of the capture). Only while the stream is capturing (a stray eager call between a replay and its readout would overwrite the baked
        event); only the first call of a name per capture. CPU: a perf_counter stand-in."""
        if name not in TAIL_MARKS:
            raise ValueError(f"unknown FORMHP-GRAPHCLOCK tail mark {name!r} (known: {TAIL_MARKS})")
        seen = getattr(self, "_tail_seen", None)
        if seen is None or name in seen:
            return
        if self.cuda:
            try:
                if not torch.cuda.is_current_stream_capturing():
                    return
                if self._mark_stamp is not None:
                    self._tail_marks[name] = "stamp"
                    self._stamp_mark(name)
                    seen.add(name)
                    return
                ev = self._tail_marks.get(name)
                if ev is None:
                    ev = torch.cuda.Event(enable_timing=True, external=True)
                    self._tail_marks[name] = ev
                ev.record()
                seen.add(name)
            except Exception:  # noqa: BLE001 -- an instrument never breaks a capture
                self._tail_marks.pop(name, None)
        else:
            self._tail_marks[name] = time.perf_counter()
            seen.add(name)

    # -- hot path (FormhpGraphRuntime.before_replay / after_replay) -----------------------------------------------------
    def before_replay(self, round_no: Optional[int] = None) -> None:
        """formhp-peerrtt-1027: sampled by the PROTOCOL round number (``round_no`` = the cursor's round, identical on the host and on both
        peers, whose FORMHP-PEERGRAPH samples by it too) so a host line and a peer line describe the same rounds (``sample_rounds=``); ``None``
        = the replay counter (tests / old callers)."""
        self.poll()
        self._ev0 = None
        key = self._replays if round_no is None else int(round_no)
        if self._pending is not None or key % self.every != 0:
            return
        self._sample_round = None if round_no is None else int(round_no)
        self._sample_arm, self._sample_first, self._sample_set = _fork.replay_arm(), _fork.replay_rank(), _fork.replay_set()
        if self.cuda:
            try:
                self._ev0 = torch.cuda.Event(enable_timing=True)
                self._ev0.record()
            except Exception:  # noqa: BLE001
                self._ev0 = None
        else:
            self._ev0 = time.perf_counter()

    def after_replay(self) -> None:
        self._replays += 1
        if self._period is not None:                             # (from launch to launch, whichever side of it: here nobody waits for its median)
            self._period.note()
        ev0, self._ev0 = self._ev0, None
        if ev0 is None:
            return
        try:
            if self.cuda:
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record()
                self._h_x.copy_(self.xchg_trace, non_blocking=True)
                self._h_d.copy_(self.door_trace, non_blocking=True)
                if self._h_h is not None:
                    self._h_h.copy_(self.hostsplit.trace, non_blocking=True)
                if self._h_s is not None:
                    self._h_s.copy_(self.seat_trace, non_blocking=True)
                self._copy_stamps(non_blocking=True)
                done = torch.cuda.Event()
                done.record()
                self._pending = (ev0, ev1, done)
            else:
                self._h_x.copy_(self.xchg_trace)
                self._h_d.copy_(self.door_trace)
                if self._h_h is not None:
                    self._h_h.copy_(self.hostsplit.trace)
                if self._h_s is not None:
                    self._h_s.copy_(self.seat_trace)
                self._pending = (ev0, time.perf_counter(), None)
            self._pending_replays = self._replays
            self._pending_round, self._pending_arm, self._pending_first, self._pending_set = self._sample_round, self._sample_arm, self._sample_first, self._sample_set
        except Exception:  # noqa: BLE001
            self._pending = None
        if not self.cuda:
            self.poll()

    def _copy_stamps(self, *, non_blocking: bool) -> None:
        """formhp-p0-1107: the mark / dense stamp tables of THIS replay to their host mirrors (stream-ordered behind it)."""
        if self.mark_trace is not None and self._h_m is not None:
            self._h_m.copy_(self.mark_trace, non_blocking=non_blocking)
        d = self.dense
        if d is not None and d.stamp and d.table is not None and d.host is not None and d.host is not d.table:
            d.host.copy_(d.table, non_blocking=non_blocking)

    def poll(self) -> Optional[str]:
        if self._pending is None:
            return None
        ev0, ev1, done = self._pending
        try:
            if done is not None and not done.query():
                return None
            span_ms = float(ev0.elapsed_time(ev1)) if done is not None else (ev1 - ev0) * 1000.0
        except Exception:  # noqa: BLE001
            self._pending = None
            return None
        self._pending = None
        marks = None
        if self._marks and done is not None and self._h_m is not None:
            # nemochonk-1223: the stamps were copied behind their own replay (:meth:`_copy_stamps`), so a later replay takes nothing from them. The event marks were read
            # only while no later replay was launched, and the host launches a round ahead: c13 had 40 of 40 samples stale. launch and post have no stamp of
            # their own; ``edge`` = both, the event pair's span less the graph's own first to last mark.
            marks = stamp_marks_segments(self._h_m.tolist())
            if marks is None:
                self._marks_stale += 1
            else:
                marks["edge"] = span_ms - marks["head"] - marks["moe_ev"] - marks["tail"]
        elif self._marks:
            if self._replays == self._pending_replays:
                if done is not None:
                    marks = mark_segments(lambda a, b: a.elapsed_time(b), ev0, self._marks, ev1)
                else:
                    marks = mark_segments(lambda a, b: (b - a) * 1000.0, ev0, self._marks, ev1)
            if marks is None:
                self._marks_stale += 1
            elif self._tail_marks:  # formhp-graphclock-rest-1104: the tail cut at the three tail marks (same events, same staleness rule)
                el = (lambda a, b: a.elapsed_time(b)) if done is not None else (lambda a, b: (b - a) * 1000.0)
                ts = tail_segments(el, self._marks.get("lend"), self._tail_marks, self._marks.get("end"))
                if ts is not None:
                    marks.update(ts)
        return self._ingest(span_ms, marks, fresh=self._replays == self._pending_replays)

    def _ingest(self, span_ms: Optional[float], marks: Optional[Dict[str, float]], *, fresh: bool) -> Optional[str]:
        """The sample in the host mirrors -> one record (shared by the replay sample and the RUN sample, §25)."""
        if self.dense is not None:  # the sub-block events obey the marks' staleness rule: no later replay launched
            self.dense.read_sample(fresh)
        fused_fn = getattr(self, "put_door_fused_fn", None)
        seg = segments_from_trace(self._h_x, self._h_d, self.layers, put_door_fused=bool(fused_fn()) if fused_fn else False)
        if seg is None:
            self._invalid += 1
        else:
            there = bool(self.seat_there) and seen_there_on()   # v100-1225 (FORMHP-SEEN-THERE)
            seg["legs"], seg["look"] = legs_from_trace(self._h_x, self.layers, there), there  # formhp-peerrtt-1026 (F)
            try:   # nemochonk-1221 (k49): the tail waits of this sampled round, and the moment the L2 prefetch takes its switches' new values (formhp_l2pf.note_round)
                from flliper.srt import formhp_l2pf as _l2pf

                _l2pf.note_round(peer_waits_us(self._h_x, self.layers))
            except Exception:  # noqa: BLE001 -- an instrument's consumer
                pass
            if self._h_s is not None:  # formhp-roundclock-1107 (A): every seat's leg, layer-aligned (FORMHP-PEERSKEW per seat)
                seg["legs"].update(seat_legs_from_trace(self._h_x, self._h_s, self.layers, self.seats, all_waited=bool(self.tail_quick_fn is not None and self.tail_quick_fn()), there=there))
            seg["putsplit"] = put_split_from_trace(self._h_x, self._h_d, self.layers)  # formhp-d2d-1029
            seg["fork"] = int(self._pending_arm == 1)  # nemochonk-1223: its windows held the mixer (formhp_window_fork.prices)
            if self._h_h is not None:  # formhp-moewin-1029: host_tier split (stamped layers, scaled to this replay's host_tier)
                try:
                    from flliper.srt.layers.moe.formhp_hostsplit import hostsplit_from_trace

                    hsp = hostsplit_from_trace(self._h_x, self._h_d, self._h_h, self.layers, sorted(self.hostsplit.layer_set),
                                               seg["host_tier"], put_door_fused=bool(fused_fn()) if fused_fn else False,
                                               side=bool(self.hostsplit.side))
                    if seg["fork"]:
                        seg["beside"] = _fork.window_terms(self._h_x, self._h_d, self._h_h, sorted(self.hostsplit.layer_set), self.layers,
                                                           bool(fused_fn()) if fused_fn else False)
                except Exception:  # noqa: BLE001 -- an instrument
                    hsp = None
                if hsp is None:
                    self._hs_invalid += 1
                else:
                    seg["hsplit"] = hsp
            try:  # formhp-zcbase-1027: the ZC cost model's existing load per stage follows this measurement
                from flliper.srt.layers.moe import formhp_zc as _zc

                _zc.observe_clock(seg, self.layers)
            except Exception:  # noqa: BLE001 -- the owner plan keeps its last base (correct either way)
                pass
            if span_ms is None:  # §25 RUN: no event pair around an engine replay -- the MoE span stands for it (outside unmeasured)
                span_ms = float(seg["moe_span"]) / 1e6
                seg["span_src"] = "run"
            seg["span_ms"] = span_ms
            seg["rno"], seg["arm"], seg["first"], seg["set"] = self._pending_round, self._pending_arm, self._pending_first, self._pending_set
            try:  # nemochonk-422b-1225 (FORMHP-RAM-SHARE): the layers' times against what was dealt in this round
                from flliper.srt.layers.moe import formhp_ram_share as _rs

                _rs.observe(seg, seg["rno"])
                _rs.leave_out(seg)
            except Exception:  # noqa: BLE001 -- the table keeps the times it has
                pass
            if marks is not None:
                seg["marks"] = marks
            if self._pending_arm is not None and self.cuda and self.rank == 0 and not self._turns_asked:
                from flliper.srt import formhp_peer_turn as _pt

                self._turns_asked, self.peer_turns = True, _pt.reader(self.layers, self.seats, self.every)
            if self.peer_turns is not None:
                seg["waited"] = _fork.waited_legs(self._h_x, self.layers, SEAT_SEEN, SEATS_STAMPED, (REQ_STORED, WAIT_ENTER, WAIT_OK), WAITED_NS, there)
            if self._recs and (self._recs[-1]["arm"], self._recs[-1].get("first"), self._recs[-1].get("set")) != (seg["arm"], seg["first"], seg["set"]):
                self._write()   # nemochonk-1223: one line, one order (and one rank, one set of launches)
            self._recs.append(seg)
        if len(self._recs) + self._invalid >= self.per_line:
            return self._write()
        return None

    #: ds41-1229 (FORMHP-LOAD-TURNS): [what the switch says, sampled rounds since it said so, those that waited for more than a millisecond for a partner in their first layer: its round began late]
    _late0: Optional[List[int]] = None

    def _began_late(self, first_us: Sequence[float]) -> str:
        """One minute of a decode with the switch at 1 and one at 0, turned in the running server, are two numbers to compare."""
        from flliper.srt.layers.moe.formhp_copy_gate import turns_on

        way = int(turns_on())
        if self._late0 is None or self._late0[0] != way:
            self._late0 = [way, 0, 0]
        self._late0[1] += len(first_us)
        self._late0[2] += sum(1 for v in first_us if v > 1000.0)
        return f"pw_l0_gt1ms={self._late0[2]}/{self._late0[1]} load_turns={way}"

    def _write(self) -> Optional[str]:
        if self.dense is not None:
            self.dense.flush()
        if getattr(self, "tailclock", None) is not None:
            self.tailclock.flush()
        recs, self._recs = self._recs, []
        invalid, self._invalid = self._invalid, 0
        ms = lambda key: [r[key] / 1e6 for r in recs]  # noqa: E731
        parts = [f"FORMHP-GRAPHCLOCK rank={self.rank} samples={len(recs)} every={self.every} invalid={invalid}",
                 f"span_ms={_med_max([r['span_ms'] for r in recs])}", f"moe_span_ms={_med_max(ms('moe_span'))}",
                 f"outside_ms={_med_max([r['span_ms'] - r['moe_span'] / 1e6 for r in recs])}"]
        n_run = sum(1 for r in recs if r.get("span_src") == "run")
        if n_run or self._run_torn:  # §25: samples read from the RUN ring (span = moe_span, outside unmeasured) and slots refused
            parts.append(f"span_src=run_moe_span run_samples={n_run}/{len(recs)} run_torn={self._run_torn}")  # outside unmeasured in a RUN
            self._run_torn = 0
        mk = [r["marks"] for r in recs if "marks" in r]
        stale, self._marks_stale = self._marks_stale, 0
        if self._marks or mk:
            parts += [f"{k}_ms={_med_max([m[k] for m in mk if k in m])}" for k in MARK_TERMS]
            if any("edge" in m for m in mk):
                parts.append(f"edge_ms={_med_max([m['edge'] for m in mk if 'edge' in m])}")
            parts.append(f"marks={len(mk)}/{len(recs)} marks_stale={stale}")
            if self._tail_marks or any(k in m for m in mk for k in TAIL_TERMS):  # formhp-graphclock-rest-1104
                tk = [m for m in mk if all(k in m for k in TAIL_TERMS)]
                parts += [f"{k}_ms={_med_max([m[k] for m in tk])}" for k in TAIL_TERMS]
                parts.append(f"tail_marks={len(tk)}/{len(mk)}")
        parts += [f"{k}_ms={_med_max(ms(k))}" for k in GRAPH_TERMS if k != "moe_span"]
        parts.append(self._rest_part(recs, mk))
        if self.hostsplit is not None:  # formhp-moewin-1029: host_tier = marlin + zc + shared + add (serial order)
            hsr = [r["hsplit"] for r in recs if "hsplit" in r]
            hinv, self._hs_invalid = self._hs_invalid, 0
            parts += [f"host_{k}_ms={_med_max([v[k] / 1e6 for v in hsr])}" for k in ("marlin", "zc", "shared", "add")]
            parts.append(f"host_split={len(hsr)}/{len(recs)} host_split_invalid={hinv} "
                         f"host_split_layers={len(self.hostsplit.layer_set)}/{self.layers} "
                         f"host_split_order={'side' if self.hostsplit.side and (not recs or recs[-1].get('arm') != 0) else 'serial'}")
            parts.append(_fork.line_part(recs))
        off = self.ways_off() if self.ways_off is not None else []
        if off:  # v100-1224: whoever compares lines sees which rounds these are (a line may straddle the moment of the switch)
            parts.append(f"ways_off={','.join(off)}")
        hx = self._host_experts_part()
        if hx is not None:
            parts.append(hx)
        # formhp-peerskew-1104: the per-partner expert counts of this interval, read HERE (publish_clock at the line's end resets the
        # recorder); fed to the accumulator with the same recs the GRAPHCLOCK line aggregates
        peers = self._peer_experts_counts() if self._skew is not None else None
        cx = self._card_experts() if self._cardload else None   # v100cardload-1109 (F3): every card's experts per round, read before the reset too
        pl = [v / 1e3 for r in recs for v in r["peer_rtt_l"]]
        cl = [v / 1e3 for r in recs for v in r["cpu_rtt_l"]]
        parts.append(f"peer_rtt_layer_us={_med_max(pl, '{:.1f}')} cpu_rtt_layer_us={_med_max(cl, '{:.1f}')}")
        # formhp-peerrtt-1027: where the peer wait sits -- layer 0 (the pre-arm's decline + relaunch lands there) against the other layers, and
        # the layers that waited a long time (a tail the median hides: the mean peer_wait per layer was ~90 us against a ~25 us median)
        pw0 = [r["peer_wait_l"][0] / 1e3 for r in recs if r.get("peer_wait_l")]
        pwr = [v / 1e3 for r in recs for v in r.get("peer_wait_l", [])[1:]]
        gt500 = [sum(1 for v in r.get("peer_wait_l", []) if v > 500_000) for r in recs]
        gt100 = [sum(1 for v in r.get("peer_wait_l", []) if v > 100_000) for r in recs]
        gtn = float(len(recs)) or 1.0
        parts.append(f"pw_l0_us={_med_max(pw0, '{:.1f}')} pw_rest_layer_us={_med_max(pwr, '{:.1f}')} "
                     f"pw_gt100us_layers={sum(gt100) / gtn:.1f} pw_gt500us_layers={sum(gt500) / gtn:.1f} {self._began_late(pw0)}")
        price = _fork.prices(recs, self.peer_turns, self.layers)
        parts.append(f"price_src={price['src']} price_rounds={price['n']}/{len(recs)} price_line_us={'-' if price['line_ns'] is None else format(price['line_ns'] / 1e3, '.1f')} "
                     f"price_held={price['held'] or '-'}")
        rn = [str(r["rno"]) for r in recs if r.get("rno") is not None]
        parts.append(f"sample_rounds={','.join(rn) if rn else '-'}")
        # formhp-peerrtt-1026 (F): the seat legs of the peer round trip (median/max over the layers of the sampled replays, us)
        parts.append(" ".join(f"{k}_us={_med_max([v for r in recs for v in r.get('legs', {}).get(k, [])], '{:.1f}')}" for k in LEG_TERMS))
        # formhp-d2d-1029: the true peer round trip (layers where the 5090 waited) and the grid put's three parts, per layer, med/max
        rw = [v for r in recs for v in r.get("legs", {}).get("rtt_waited", [])]
        n_st = sum(len(r.get("legs", {}).get("rtt_stamped", [])) for r in recs)
        # Q1 SOLL 2: rtt_waited = the peer round trip only where the peer was the bottleneck (a sample cut from below); its share of the
        # stamped layers says how much of the round it describes
        parts.append(f"rtt_waited_us={_med_max(rw, '{:.1f}')} rtt_waited_n={len(rw)} rtt_stamped_n={n_st} "
                     f"rtt_waited_share={(len(rw) / n_st) if n_st else 0.0:.2f} rtt_waited_by={'look' if recs and recs[-1].get('look') else 'time'} "
                     + " ".join(f"{k}_us={_med_max([v for r in recs for v in r.get('putsplit', {}).get(k, [])], '{:.1f}')}"
                                for k in PUT_TERMS + LEAD_TERMS))
        binds = [r["door_binds"] for r in recs]
        parts.append(f"door_binds={(sum(binds) / len(binds)) if binds else 0:.1f}/{self.layers}")
        # formhp-peerpipe-1026: layer time = dense + max(tiers); which tier finished last (layers per replay, mean); skipped tiers
        dl = [v / 1e3 for r in recs for v in r.get("dense_l", [])]
        tl = [v / 1e3 for r in recs for v in r.get("tiermax_l", [])]
        n = float(len(recs)) or 1.0
        parts.append(f"dense_layer_us={_med_max(dl, '{:.1f}')} tiermax_layer_us={_med_max(tl, '{:.1f}')} "
                     + " ".join(f"last_{k}={sum(r.get('last', {}).get(k, 0) for r in recs) / n:.1f}" for k in LAST_TIERS) + " "
                     + " ".join(f"skip_{k}={sum(r.get('skips', {}).get(k, 0) for r in recs) / n:.1f}" for k in _skip_keys(recs)))
        now = self._read_door()
        prev, self._door_prev = self._door_prev, now
        if now is not None and prev is not None:
            served, tsum, tmax, gaps = (now[0] - prev[0], now[1] - prev[1], now[2], now[3] - prev[3])
            parts.append(f"door_served={served} door_tier_us={(tsum / served / 1e3) if served > 0 else 0.0:.1f}/{tmax / 1e3:.1f} "
                         f"door_gaps_gt_1ms={gaps}")
            if len(now) >= 10 and len(prev) >= 10:  # formhp-cpucold2: the CPU tier's stealing-run counters (non-empty requests only)
                runs, rns, rmax = now[4] - prev[4], now[5] - prev[5], now[6]
                cc, cw, wns = now[7] - prev[7], now[8] - prev[8], now[9] - prev[9]
                parts.append(f"door_runs={runs} door_run_us={(rns / runs / 1e3) if runs > 0 else 0.0:.1f}/{rmax / 1e3:.1f} "
                             f"door_caller_chunks={(cc / (cc + cw)) if cc + cw > 0 else 0.0:.2f} "
                             f"door_p1wait_us={(wns / runs / 1e3) if runs > 0 else 0.0:.1f}")
                if len(now) >= 11 and len(prev) >= 11:  # formhp-cpucost: pool workers per run that computed under SCHED_FIFO
                    parts.append(f"door_rt_workers={((now[10] - prev[10]) / runs) if runs > 0 else 0.0:.1f}")
                if len(now) >= 14 and len(prev) >= 14:  # formhp-winfix-1102: the run's prep, FIFO duty-bound skips and scheduler calls per run
                    parts.append(f"door_prep_run_us={((now[11] - prev[11]) / runs / 1e3) if runs > 0 else 0.0:.1f} "
                                 f"door_rt_duty_skips={((now[12] - prev[12]) / runs) if runs > 0 else 0.0:.2f} "
                                 f"door_rt_switches={((now[13] - prev[13]) / runs) if runs > 0 else 0.0:.2f}")
                if len(now) >= 15 and len(prev) >= 15:  # cpu-input-1228: runs whose experts were cut along their input
                    parts.append(f"door_along={now[14] - prev[14]}")
        else:
            parts.append("door_served=- door_tier_us=- door_gaps_gt_1ms=-")
        parts.append(self._door_stage_part())
        cost = self._cost_part()
        if cost is not None:
            parts.append(cost)
        parts.append(
            "(med/max over sampled replays of the captured verify, sums over the layers from the kernels' %globaltimer stamps; "
            "span = CUDA events around the replay; outside = span - moe_span = launch + head + tail (+ post); head = graph start -> "
            "layer 0's MoE window (embed, PLE prep + prefetch, layer 0 attention); tail = last window -> graph end (hc mix, norm, "
            "lm_head, logits; tail_layer / tail_mix / tail_head / tail_out cut it at the tail marks: last layer's combine + PLE commit / final HC mix + "
            "norm / hidden gather + lm_head GEMM / logits gather, copy, softcap); gap = idle between two kernels of one window (moe_span minus "
            "the named window terms); unsplit = span - dense - host_tier - peer_wait - door_wait, unsplit_open = unsplit minus launch + head + tail + "
            "post + put + door_store + add + gap (~0 = fully named), clos = moe_ev - moe_span (event clock vs %globaltimer); edge = launch + post, read from the stamps; launch = replay start -> the graph's first node; dense = between two MoE windows; peer_rtt = request stored "
            "-> both peer partials in; cpu_rtt = door request -> CPU partial ready; peer_wait / door_wait = the GPU spinning after its "
            "own experts / after the peers; door_tier_us = the poller's AVX2 call per request, mean/lifetime max; door_runs / door_run_us = "
            "the CPU tier's stealing runs = NON-EMPTY requests, mean/lifetime max; door_caller_chunks = share of chunks the poller "
            "computed itself; door_p1wait_us = per run, down-phase claimers waiting for an item's gate/up; door_rt_workers = pool "
            "workers per run that computed under SCHED_FIFO (0 = RT refused or off, see FORMHP-CPU-RT); door_along = of door_runs those whose "
            "experts were cut along their input; door_cost_med_us / "
            "door_cost_mean_us = fixed + per distinct expert of ONE door request from the poller's own clock, fitted over this "
            "interval's requests on the per-expert-count median (typical) / mean (tails included); dense_layer_us / "
            "tiermax_layer_us = per layer, layer time = dense + max(tiers) from the window's first request store to the last tier's "
            "result; last_<tier> = layers per replay in which the 5090 waited for that tier last (host = its own experts, peer = a peer "
            "without seat stamps); skip_<tier> = layers per replay in which that tier had no entries and was not waited on; seat0_us / "
            "seat1_us = request stored -> that peer's partial flag seen (layers where both seats were waited on); skew_us = seat1 - seat0; "
            "detect_us = last flag seen -> both headers checked; all per layer, med/max; host_marlin / host_zc / host_shared / host_add = "
            "host_tier split by %globaltimer stamps after the shared expert / the host Marlin call / the cast + add (zc = add end -> peer "
            "wait entry) in host_split_layers, scaled to the replay's host_tier; serial order: the four add up to host_tier, side order: "
            "shared overlaps marlin; host_experts_med/max = distinct host experts per layer, sampled decode rounds; fork = 1: the experts ran beside the mixer "
            "(formhp_window_fork), beside = request out -> mixer + shared expert done, own = request out -> this card's experts done, overlap = both at once, host_tier holds the longer "
            "one; price_src = what the 3080s' tier price was fed from: turn = their own time + the line's share, seen = the round trip as this card saw it, price_held = no point for that tier)")
        line = " ".join(parts)
        self.lines_written += 1
        if recs and self.rank == 0:  # formhp-swaplfu-1026: the swap cascade derives its window time / tier costs from these
            try:
                if n_run == len(recs):
                    raise LookupError("§25: RUN samples carry no window span (moe_span only) -- the tuner keeps its last window time")
                from flliper.srt.layers.moe.formhp_swap_tune import publish_clock

                med = lambda xs: float(sorted(xs)[len(xs) // 2]) if xs else None  # noqa: E731
                # nemochonk-1223: None = this line has no price for the tier (a forked round, formhp_window_fork.prices): the tuner's sums keep what they have
                publish_clock({"span_ms": med([r["span_ms"] for r in recs]), "host_tier_ms": med([v / 1e6 for v in price["host"]]),
                               "peer_rtt_layer_us": med([v / 1e3 for w in price["peer"] for v in w]), "cpu_rtt_layer_us": med(cl), "layers": self.layers})
                try:  # formhp-p3b-1107: FEATURE-EFFECT p3-peer-chain -- the host tier per layer at this round's DSTEP rows (the host side of the two chain cuts)
                    from flliper.srt import formhp_dstep as _ds
                    from flliper.srt import formhp_p3_effect as _p3fx

                    _d = _ds.active()
                    _rows = int(getattr(_d, "_rows", 0) or 0) if _d is not None else 0
                    if _rows > 0 and price["host"]:
                        _p3fx.note_host_tier(_rows, med([v / 1e6 for v in price["host"]]), int(self.layers))
                except Exception:  # noqa: BLE001 -- an instrument feed
                    pass
            except Exception:  # noqa: BLE001 -- an instrument feed
                pass
            try:  # formhp-schedcore-1104 (H4): FEATURE-EFFECT sched-own-core -- the door stage's price of the core it gave
                from flliper.srt.formhp_sched_core import graphclock_note as _sc_gc

                _sc_gc(med(ms("door_wait")), med(cl))
            except Exception:  # noqa: BLE001 -- an instrument feed
                pass
            try:  # formhp-passhold-1106: the decode's door wait per round, booked held / lent / free for the FORMHP-ROOM-PASSHOLD line
                from flliper.srt import formhp_chunk_fit as _cf_pd

                _cf_pd.note_round_door(med(ms("door_wait")))
            except Exception:  # noqa: BLE001 -- an instrument feed
                pass
            try:  # formhp-slotcost-1026: the per-layer stamps price the tiers for the next plan (FORMHP-TIER-COST)
                from flliper.srt.formhp_tier_cost import publish_clock as _tier_cost_clock

                _tier_cost_clock(price["peer"], [_fork.undealt(r, "cpu_rtt_l") for r in recs], price["host"],
                                 seat_legs=[r.get("legs") for r in recs], held=price["held"])   # formhp-p1cascade-1107 (review A1): the per-class fits' input
            except Exception:  # noqa: BLE001 -- an instrument feed
                pass
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        try:  # formhp-cpuwarm-1026: its own line (the GRAPHCLOCK line's consumers parse that one unchanged)
            wl = self._warm_line(peer_door_ms=[(r["peer_wait"] + r["door_wait"]) / 1e6 for r in recs], door_ms=ms("door_wait"))
            if wl is not None:
                self.warm_emit(wl)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the decode loop
            pass
        if recs and self._period is not None:
            try:
                self._write_cardload(recs, ms, pl, cl, cx)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the decode loop
                pass
        if recs and self._skew is not None:  # formhp-peerskew-1104: per layer, partner against partner (its own line, every N GRAPHCLOCK)
            try:
                self._skew.feed(recs, peers)
                self._skew.note_line()
            except Exception:  # noqa: BLE001 -- an instrument never breaks the decode loop
                pass
        return line

    @staticmethod
    def _card_experts():
        """v100cardload-1109 (F3): ``{card: (median, p90)}`` of the distinct experts per layer of a decode round over this interval's sampled rounds
        (the TierCostRecorder's per-round count of the host and every partner tier, V100 seats included), for the FORMHP-CARDLOAD line; None with no
        recorder / no finished sampled round. Read BEFORE ``publish_clock`` resets the recorder (same discipline as :meth:`_host_experts_part`)."""
        try:
            from flliper.srt import formhp_tier_cost as _tc
            from flliper.srt.formhp_cardload import experts_stats

            rec = _tc.active()
            if rec is None:
                return None
            out = {c: st for c, st in ((c, experts_stats(v)) for c, v in rec.card_experts_rounds().items()) if st is not None}
            return out or None
        except Exception:  # noqa: BLE001 -- an instrument
            return None

    @staticmethod
    def _peer_experts_counts():
        """formhp-peerskew-1104: the TierCostRecorder's distinct active experts per layer for peer1 / peer2 over this interval
        (``(p1, p2)`` layer-aligned, or None with no recorder / no sampled round). Read BEFORE ``publish_clock`` resets the recorder
        (same discipline as :meth:`_host_experts_part`)."""
        try:
            from flliper.srt import formhp_tier_cost as _tc

            rec = _tc.active()
            return rec.peer_experts_per_layer() if rec is not None else None
        except Exception:  # noqa: BLE001 -- an instrument
            return None

    @staticmethod
    def _rest_part(recs: Sequence[Dict[str, Any]], mk: Sequence[Dict[str, float]]) -> str:
        """formhp-graphclock-rest-1104 (A3): ``gap_ms gap_layer_us unsplit_ms unsplit_open_ms clos_ms`` -- see the module docstring. ``unsplit`` =
        span - dense - host_tier - peer_wait - door_wait (the budget's old Rest + the shared expert); ``unsplit_open`` = unsplit - (launch + head +
        tail + post + put + door_store + add + gap), per sample with marks (~0 when every term is named); ``clos`` = moe_ev - moe_span (event
        clock against %globaltimer)."""
        gap = [r["gap"] / 1e6 for r in recs if "gap" in r]
        gl = [v / 1e3 for r in recs for v in r.get("gap_l", [])]
        uns = [r["span_ms"] - (r["dense"] + r["host_tier"] + r["peer_wait"] + r["door_wait"]) / 1e6 for r in recs]
        opn, clos = [], []
        for r in recs:
            m = r.get("marks")
            if m is None:
                continue
            ends = m["edge"] if "edge" in m else (m["launch"] + m["post"] if "launch" in m and "post" in m else None)
            if ends is not None:   # formhp-p0-1107: a RUN sample has no event pair around the replay: launch / post are unmeasured
                named = ends + m["head"] + m["tail"] + (r["put"] + r["door_store"] + r["add"] + r.get("gap", 0)) / 1e6
                opn.append(r["span_ms"] - (r["dense"] + r["host_tier"] + r["peer_wait"] + r["door_wait"]) / 1e6 - named)
            clos.append(m["moe_ev"] - r["moe_span"] / 1e6)
        return (f"gap_ms={_med_max(gap)} gap_layer_us={_med_max(gl, '{:.1f}')} unsplit_ms={_med_max(uns)} "
                f"unsplit_open_ms={_med_max(opn)} clos_ms={_med_max(clos)}")

    @staticmethod
    def _host_experts_part() -> Optional[str]:
        """formhp-moewin-1029: ``host_experts_med=<m> host_experts_max=<x>`` -- distinct host-tier experts per layer over this interval's
        sampled decode rounds (the TierCostRecorder's own count; read BEFORE ``publish_clock`` resets it). None = no recorder (peers,
        switch off)."""
        try:
            from flliper.srt import formhp_tier_cost as _tc

            rec = _tc.active()
            st = rec.host_experts_stats() if rec is not None else None
        except Exception:  # noqa: BLE001 -- an instrument
            return None
        if rec is None:
            return None
        if st is None:
            return "host_experts_med=- host_experts_max=-"
        return f"host_experts_med={st[0]:g} host_experts_max={st[1]:g}"

    def _split_per_window(self) -> Optional[Dict[str, float]]:
        """DECODE-HOST-SPLIT host spans since the previous CARDLOAD line, per replay (ms); None before the second line or when the
        decode path does not feed them (every span zero)."""
        try:
            from flliper.srt.managers.scheduler_components.decode_host_split import SPLIT, SplitCounters
        except Exception:  # noqa: BLE001
            return None
        snap, prev = SPLIT.snapshot(), self._split_prev
        self._split_prev = (snap, self._replays)
        if prev is None or self._replays <= prev[1]:
            return None
        n = float(self._replays - prev[1])
        names = SplitCounters.__slots__
        d = {k: (snap[i] - prev[0][i]) / n for i, k in enumerate(names)}
        out = {"draft": d["draft_ms"], "vprep": d["vprep_ms"], "ple": d["ple_sync_ms"] + d["ple_stage_ms"], "launch": d["launch_ms"],
               "accept": d["accept_ms"], "dext": d["dext_ms"], "sched": d["sched_ms"], "recv": d["recv_ms"], "result": d["result_ms"]}
        if not any(out[k] > 0.0 for k in ("draft", "vprep", "launch", "accept", "dext")):
            return None
        return out

    def _write_cardload(self, recs, ms, pl, cl, experts=None) -> Optional[str]:
        from flliper.srt.formhp_cardload import format_line, host_load

        med = lambda xs: float(sorted(xs)[len(xs) // 2]) if xs else None  # noqa: E731
        gc = {"span_ms": med([r["span_ms"] for r in recs]), "peer_rtt_layer_us": med(pl), "cpu_rtt_layer_us": med(cl)}
        for k in GRAPH_TERMS:
            if k != "moe_span":
                gc[f"{k}_ms"] = med(ms(k))
        load = host_load(gc, self._period.take(), self._split_per_window(), experts)
        if load is None:
            return None
        line = format_line("host", self.rank, load)
        self.cardload_emit(line)
        return line


def graphclock_from_env(layers: int, device: Any, *, rank: int = 0,
                        door_stats: Optional[Callable[[], Optional[Tuple[int, ...]]]] = None, seats: int = 2) -> Optional[FormhpGraphClock]:
    """``FLLIPER_FORMHP_GRAPHCLOCK_EVERY`` (default 16 replays, 0 = off; the trace tables are then not wired either) and
    ``FLLIPER_FORMHP_GRAPHCLOCK_LINE`` (samples per line, default 8). ``seats`` (formhp-roundclock-1107) = the partner count: > 2 adds the
    per-seat seen table (``FLLIPER_FORMHP_SEAT_TRACE``)."""
    every = _env_int("FLLIPER_FORMHP_GRAPHCLOCK_EVERY", 16)
    if every <= 0:
        return None
    return FormhpGraphClock(layers, device, every=every, per_line=_env_int("FLLIPER_FORMHP_GRAPHCLOCK_LINE", 8) or 8, rank=rank,
                            door_stats=door_stats, seats=seats)


def _seat_trace_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SEAT_TRACE.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): default ON
        return os.environ.get("FLLIPER_FORMHP_SEAT_TRACE", "1").strip().lower() not in ("0", "false", "off", "no")


def door_stage_summary(records, after_seq: int = 0):
    """formhp-winfix-1102: the CPU tier's window protocol seen from the poller. ``records`` = ``(n, 5)`` uint64 rows
    ``(seq, t_seen, t_tier0, t_tier1, t_done)`` (ns, one CLOCK_MONOTONIC; a list of 5-tuples is accepted), only those with ``seq > after_seq`` count. Returns
    ``(n, max_seq, prep, pub, turn)`` where each stage is ``(median_us, p90_us)`` or None:
    ``prep`` = REQ seen -> tier call starts (trailer checks, call set-up); ``pub`` = tier call ends -> DONE stored (precheck, trailer, flush);
    ``turn`` = DONE of request k -> REQ k+1 seen (consecutive seqs only): what the card does in between -- the DONE reaching it, the response rows
    read over PCIe, the add, the next layer's dense work and router, the request store. TIER-COST's per-window fixed cost (cpu 112-131 us) is the
    tier call's own fixed part (door_cost_med_us ``a+``) plus prep + pub plus the transport share inside ``turn``. Vectorised (numpy): ~0.1-0.2 ms for a
    4032-record ring, one boolean mask, no sorting unless the ring came back out of order."""
    import numpy as np

    a = np.asarray(records, dtype=np.uint64)
    if a.ndim != 2 or a.shape[0] == 0:
        return 0, after_seq, None, None, None
    seq = a[:, 0].astype(np.int64)
    if int(seq.max()) < after_seq:   # a restarted door epoch counts seqs from 1 again
        after_seq = 0
    m = seq > after_seq
    if not m.any():
        return 0, after_seq, None, None, None
    a, seq = a[m], seq[m]
    if seq.shape[0] > 1 and (seq[1:] < seq[:-1]).any():   # the ring is written in order; a torn or wrapped read is put back in order
        o = np.argsort(seq, kind="stable")
        a, seq = a[o], seq[o]
    t = a[:, 1:].astype(np.int64)   # one conversion for the four time columns
    seen, t0, t1, done = t[:, 0], t[:, 1], t[:, 2], t[:, 3]

    def q(x):
        if x.shape[0] == 0:
            return None
        k = x.shape[0]
        i50, i90 = k // 2, min(k - 1, int(k * 0.9))
        v = np.partition(x, (i50, i90))        # two order statistics, no full sort, no interpolation
        return float(v[i50]) / 1e3, float(v[i90]) / 1e3

    prep = (t0 - seen)[t0 >= seen]
    pub = (done - t1)[done >= t1]
    gap = (seen[1:] - done[:-1])[(seq[1:] == seq[:-1] + 1) & (seen[1:] >= done[:-1])]
    return int(seq.shape[0]), int(seq[-1]), q(prep), q(pub), q(gap)


def door_stats_reader(runtime: Any, i: int = 0) -> Callable[[], Optional[Tuple[int, ...]]]:
    """``(served, tier_ns_sum, tier_ns_max, gaps_gt_1ms)`` of door ``i``'s poller (``DoorRuntime.status`` / ``status_ex``), plus
    (formhp-cpucold2) ``(runs, run_ns, run_ns_max, chunks_caller, chunks_workers, wait_ns)`` of its CPU tier's stealing run when
    the tier exposes ``steal_stats``."""

    def read() -> Optional[Tuple[int, ...]]:
        s, x = runtime.status(i), runtime.status_ex(i)
        base = (int(s.served), int(x.tier_ns_sum), int(x.tier_ns_max), int(x.gaps_gt_1ms))
        try:
            st = runtime.tiers[i].tier.steal_stats()
        except Exception:  # noqa: BLE001 -- no stealing counters (older tier / fake runtime): the four poller fields only
            return base
        keys = ("runs", "run_ns", "run_ns_max", "chunks_caller", "chunks_workers", "wait_ns") + (("rt_visits",) if "rt_visits" in st else ())
        # formhp-winfix-1102: + the run's own prep time, the visits the SCHED_FIFO duty bound turned into SCHED_OTHER, the workers' scheduler calls
        extra = tuple(k for k in ("prep_ns", "rt_duty_skips", "rt_switches", "along_runs") if k in st) if "rt_visits" in st else ()
        return base + tuple(int(st[k]) for k in keys) + tuple(int(st[k]) for k in extra)

    def cost():  # formhp-cpucost-1026: the adapter's per-request cost histogram (None: no adapter with one)
        tier = runtime.tiers[i]
        return tier.cost_hist() if hasattr(tier, "cost_hist") else None

    def warm():  # formhp-cpuwarm-1026: the CPU warm-up's lifetime counters (None: off / no adapter with one)
        tier = runtime.tiers[i]
        return tier.warm_stats() if hasattr(tier, "warm_stats") else None

    _buf = [None]

    def trace():  # formhp-winfix-1102: the poller's last per-request records as an (n, 5) array over ONE reusable buffer, None while the trace ring is off
        arr, _buf[0] = runtime.poller_trace_array(i, 1 << 20, _buf[0])
        return arr

    read.cost = cost  # type: ignore[attr-defined]
    read.warm = warm  # type: ignore[attr-defined]
    read.trace = trace  # type: ignore[attr-defined]
    return read


# ---------------------------------------------------------------------------------------------------------------------------
# peer: the flag loop
# ---------------------------------------------------------------------------------------------------------------------------
class FormhpPeerClock:
    """Per-window phase accumulator of one peer's flag loop; one line every ``every`` rounds."""

    def __init__(self, every: int = 64, *, rank: int = 0, layers: int = 48, device_events: bool = False,
                 emit: Optional[Callable[[str], None]] = None, clock: Callable[[], float] = time.perf_counter):
        self.every = max(1, int(every))
        self.rank = int(rank)
        self.layers = int(layers)
        self.device_events = bool(device_events)
        self.emit = emit if emit is not None else logger.info
        self.clock = clock
        self._round = dict.fromkeys(PEER_TERMS, 0.0)
        self._layer_busy: List[float] = []
        self._recs: List[Dict[str, float]] = []
        self._rounds = 0
        self._sampling = False
        self._ev: List[Tuple[Any, Any]] = []
        self._gpu_pending: List[List[Tuple[Any, Any]]] = []
        self._gpu_ms: List[float] = []
        self.lines_written = 0

    @property
    def sampling(self) -> bool:
        return self._sampling

    def window(self, spin_s: float, t0: float, t_deliver: float, t_classify: float, t_experts: float, t_send: float) -> None:
        """One window's stamps (t0 = entry of _serve, then the end of each phase) and its request spin."""
        deliver = max((t_deliver - t0) - spin_s, 0.0)
        r = self._round
        r["spin"] += spin_s
        r["deliver"] += deliver
        r["classify"] += t_classify - t_deliver
        r["experts"] += t_experts - t_classify
        r["send"] += t_send - t_experts
        busy = deliver + (t_send - t_deliver)
        r["busy"] += busy
        self._layer_busy.append(busy)

    def event_pair(self) -> Optional[Tuple[Any, Any]]:
        """CUDA events around one window's classify..experts on a sampled round (``None`` otherwise)."""
        if not (self._sampling and self.device_events):
            return None
        try:
            pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        except Exception:  # noqa: BLE001
            return None
        self._ev.append(pair)
        return pair

    def begin_round(self) -> None:
        self._sampling = self.device_events and (self._rounds % self.every == 0)

    def end_round(self) -> Optional[str]:
        rec = {k + "_ms": v * 1000.0 for k, v in self._round.items()}
        self._recs.append(rec)
        self._round = dict.fromkeys(PEER_TERMS, 0.0)
        if self._ev:
            self._gpu_pending.append(self._ev)
            self._ev = []
        self._sampling = False
        self._rounds += 1
        self._poll_gpu()
        if len(self._recs) >= self.every:
            return self._write()
        return None

    def _poll_gpu(self) -> None:
        while self._gpu_pending:
            pairs = self._gpu_pending[0]
            try:
                if not pairs[-1][1].query():
                    return
                self._gpu_ms.append(sum(float(a.elapsed_time(b)) for a, b in pairs))
            except Exception:  # noqa: BLE001
                pass
            self._gpu_pending.pop(0)

    def _write(self) -> str:
        recs, self._recs = self._recs, []
        lb, self._layer_busy = self._layer_busy, []
        gpu, self._gpu_ms = self._gpu_ms, []
        parts = [f"FORMHP-PEERCLOCK rank={self.rank} rounds={len(recs)}"]
        parts += [f"{k}_ms={_med_max([r[k + '_ms'] for r in recs])}" for k in PEER_TERMS]
        parts.append(f"busy_layer_us={_med_max([v * 1e6 for v in lb], '{:.1f}')}")
        parts.append(f"gpu_experts_ms={_med_max(gpu)} gpu_n={len(gpu)}")
        parts.append(
            "(med/max over rounds, sums over the layers, perf_counter on the peer's flag-loop thread; spin = waiting for the request flag; "
            "deliver = header + unpack + consumed flag; classify = tier map + masks; experts = the Marlin LAUNCH; send = pack + host-staged "
            "async D2H + flag; busy = deliver + classify + experts + send; gpu_experts = CUDA events around classify..experts per layer "
            "on sampled rounds)")
        line = " ".join(parts)
        self.lines_written += 1
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        return line


def peerclock_from_env(*, rank: int, layers: int) -> Optional[FormhpPeerClock]:
    """``FLLIPER_FORMHP_PEERCLOCK_EVERY`` (default 64 rounds, 0 = off)."""
    every = _env_int("FLLIPER_FORMHP_PEERCLOCK_EVERY", 64)
    if every <= 0:
        return None
    return FormhpPeerClock(every, rank=rank, layers=layers, device_events=torch.cuda.is_available())


def parse_clock_line(line: str, tag: str = "FORMHP-GRAPHCLOCK") -> Dict[str, str]:
    """``key=value`` pairs of one FORMHP-GRAPHCLOCK / FORMHP-PEERCLOCK line (the legend in parentheses is dropped)."""
    i = line.find(tag)
    if i < 0:
        raise ValueError(f"not a {tag} line")
    body = line[i + len(tag):]
    j = body.find("(")
    if j >= 0:
        body = body[:j]
    return dict(tok.split("=", 1) for tok in body.split() if "=" in tok)
