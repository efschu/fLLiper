# SPDX-License-Identifier: Apache-2.0
"""Form B (FormHP) worker forward v2 + host insertion (design WP11).

Design, 3.1,
3.4, 6 row WP11, risk R6. Form A's ``form_a_worker_forward`` carries the
host's MoE input to the workers with an ALL-REDUCE of zeros (a carrier
collective) and combines with a second all-reduce: 96 collectives per round.
Form B has NONE in the MoE path:

    host (one per layer window)                   peer (one loop per rank)
    ------------------------------------------    ------------------------------------
    router -> ids, w                              spin on the request flag
    classify(ids) -> tier of every lookup         <- put [h | ids | w] + flag
    put [h | ids | w] to both peers (+ flags)     classify the same ids (own tier map)
    submit the CPU door (masked rows)             masked-id expert pass on OWN experts
    host-tier experts + shared experts            put the fp32 partial rows + flag ->
    collect peer partials (seat order), CPU       (next layer: back to the spin)
    -> MoE output

Every cross-rank hand-off is a directed put plus a monotone flag
(``formhp_exchange.FormhpExchangeV2``, WP4) or a door word
(``formhp_door``, WP6). ``torch.distributed`` is never touched after boot;
:class:`CollectiveTrace` is the instrument that proves it (and that fails a
test if a path ever regrows a collective).

WHAT THIS MODULE IS AND IS NOT
------------------------------
It is the PROTOCOL-level forward: round/layer cursor, request/partial
pipeline with sub-chunk credit, tier partition (WP3), CPU-tier interface,
instruments (WP13) wired per layer, the process-global install/hook points.
The numerics of each tier are INJECTED (:class:`TierExpertsFn`): on the cards
that is the Marlin W4A16 masked-id grouped call on every GPU tier (variant
(a) of the design: one decode arithmetic across the tiers) and the AVX2 CPU
tier of branch wip/formhp-c-1025 behind :class:`CpuTier`. The reference
implementation here (:func:`reference_masked_partial`) is what the CPU tests
and the later kernels are compared against. CUDA-graph capture of this loop
is WP15 (spin kernels): :func:`formhp_worker_route` refuses capture by name.

SEQUENCE NUMBERS
----------------
One window = one MoE layer of one forward pass. Host and peers count the
same way, with no message to agree on it: ``seq = round * L + layer``
(``formhp_exchange.seq_of``; ``L = layers_per_round`` = 48), carried in every
payload header and checked by EXACT match; the CPU door's absolute counter is
``door_seq = seq + 1`` (``formhp_door.door_seq``; 0 means "never"). A rank
that disagrees does not hang: its header check raises. :func:`check_flag_agreement`
is the offline form of the same check over recorded :class:`FormhpFlagTrace` s.

ROUND CURSOR
------------
Both sides walk layers 0..L-1 in order and then advance the round. A window
out of order is a named :class:`FormhpLayerOrderError` (a skipped layer on one
side is exactly the peer hang this protocol exists to turn into an error). An
EMPTY batch (T == 0) consumes no window on either side (the host's MoE block
short-circuits before its hook; the peers see no request). Any failure inside
a window poisons the cursor (:class:`FormhpEpochBroken`): the peers' protocol
state is undefined after an abort, and the door model's rule applies -- a
restart is a fresh epoch (new exchange, zeroed windows), never a continue.

SUM ORDER (deterministic, placement-independent order of the sum)
-----------------------------------------------------------------
``(host experts + shared) + peer1 + peer2`` (seat order, per sub-chunk) ``+ CPU / cold-wave``.

Fremdprojekte: Basalt's door/flag design is adopted through
WP4/WP6 (no code copied here); sglang AFD (PR #45562) roles idea = the
host/peer split already in ``rank_role``; no external code adopted in this
module -- it is glue over in-tree protocol modules.
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
from flliper.srt.formhp_boot_window import SERVING_DEADLINE_S  # nemochonk-422b-1225
import abc
import contextlib
import contextvars
import functools
import hashlib
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import numpy as np
import torch

from flliper.srt import formhp_boot_window as _boot_window   # formhp-bootwindow-1125 (191): the boot's deadline while the host boots
from flliper.srt import formhp_pendfree as _pendfree
from flliper.srt import formhp_peerwake as _peerwake   # formhp-idleloop-1112: the host's BUSY / IDLE / CTRL events
from flliper.srt import formhp_pf_cardstamp as _pfcard
from flliper.srt import formhp_pf_line as _pfline
from flliper.srt import formhp_pf_overlap as _pfo
from flliper.srt import formhp_pfgraph as _pf
from flliper.srt import formhp_pf2b_sender as _pf2b_sender
from flliper.srt import formhp_pass_sketch  # noqa: F401 -- FORMHP-PASS-SKETCH joins the counted passes
from flliper.srt import formhp_fresh_fill as _fresh
from flliper.srt import formhp_pass_tally as _tally
from flliper.srt import formhp_route_edge as _edge
from flliper.srt.layers.moe import formhp_router_f32 as _router_f32
from flliper.srt.formhp_denseclock import dense_mark
from flliper.srt.formhp_hostclock import FormhpHostClock, hostclock_from_env
from flliper.srt.formhp_instruments import (
    OVERFLOW_COLD_PER_LAYER,
    FormhpRoundCollector,
)
from flliper.srt.formhp_placement import (
    GPU_TIERS,
    TIER_CPU,
    TIER_HOST,
    TIER_NAME,
    peer_tier as _peer_tier,
    tier_label,
    TIER_PEER1,
    TIER_PEER2,
)
from flliper.srt.layers.moe.formhp_cold_stream import ColdBlock
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_pass_end as _pass_end
from flliper.srt.layers.moe import formhp_peer_cardclock as _cardclock
from flliper.srt.layers.moe import formhp_peer_scratch as _pscr
from flliper.srt.layers.moe import formhp_peer_sums as _psums  # FORMHP-PEER-SUMS: a partner card's part of a sub-chunk in one buffer (GGUF experts)
from flliper.srt.layers.moe import formhp_tier_calls as _tc  # ds41-1227: a window's rows in one call of the expert kernel
from flliper.srt.layers.moe.formhp_exchange import (
    HEADER_WORDS,
    SEQ_MODULUS,
    FormhpExchangeV2,
    FormhpPassEnded,
    FormhpPeerDeadline,
    FormhpSitsOut,
    plan_chunks,
    seq_not_older,
    seq_of,
)
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap, TierClassification, TierMapError

logger = logging.getLogger(__name__)

_PFO_MARK = _pfo.MARK

__all__ = [
    "FormhpForwardError",
    "FormhpRuntimeMissing",
    "FormhpLayerOrderError",
    "FormhpEpochBroken",
    "FormhpDegradedExchange",
    "FormhpColdTierUnavailable",
    "FormhpCpuTierAborted",
    "FormhpCpuTierDeadline",
    "FormhpSequenceDisagreement",
    "FormhpCollectiveInMoePath",
    "FormhpGraphCaptureUnsupported",
    "FlagEvent",
    "FormhpFlagTrace",
    "check_flag_agreement",
    "CollectiveTrace",
    "TierExpertsFn",
    "ExpertApplyFn",
    "tier_inputs",
    "reference_masked_partial",
    "ReferenceTierExperts",
    "CpuTier",
    "UnavailableCpuTier",
    "DoorAbortMirrors",
    "DoorCpuTier",
    "DoorCpuPoller",
    "tier_map_fingerprint",
    "formhp_declaration",
    "check_declarations",
    "swap_bytes_delta_source",
    "FormhpHostRuntime",
    "FormhpPeerRuntime",
    "formhp_active",
    "formhp_target_graph_refusal",
    "formhp_host_graph_wanted",
    "formhp_host_graph_blocker",
    "formhp_graph_capture_fallback",
    "formhp_graph_capture_retry_prepare",
    "formhp_graph_hooks",
    "formhp_capture_bs_cap",
    "formhp_dry_scope",
    "install_formhp_host_runtime",
    "install_formhp_peer_runtime",
    "get_formhp_host_runtime",
    "get_formhp_peer_runtime",
    "clear_formhp_runtimes",
    "mark_host_tier",
    "mark_host_tier_layers",
    "formhp_host_mlp",
    "formhp_worker_route",
]


def _observe_prefill(observe, layer: int, *, ids=None, counts=None) -> None:
    """formhp-kvback-1030 Hebel 2: one PREFILL window's routing to the heat observer -- through its ``prefill_counts``
    (kept out of the decode placement's heat, ``ExecutorObserver.prefill_counts``) when it has one, else as before
    (``counts`` / ``__call__``). The prefill arena and the cold ring do not read the observer."""
    fn = getattr(observe, "prefill_counts", None)
    if fn is not None:
        if counts is None:
            E = int(getattr(observe, "num_experts", 0) or 0)
            flat = ids.reshape(-1).long().cpu()
            counts = torch.bincount(flat, minlength=E) if E > 0 else torch.bincount(flat)
        fn(layer, counts)
        return
    if counts is not None:
        observe.counts(layer, counts)
    else:
        observe(layer, ids)


# ---------------------------------------------------------------------------
# Refusals -- every one names itself
# ---------------------------------------------------------------------------

class FormhpForwardError(RuntimeError):
    """A Form B forward cannot proceed -- by name."""


class FormhpRuntimeMissing(FormhpForwardError):
    """FLLIPER_FORMHP is on but no runtime was installed in this process."""


class FormhpLayerOrderError(FormhpForwardError):
    """A window arrived out of the (round, layer) order both sides count in."""


class FormhpEpochBroken(FormhpForwardError):
    """A window failed earlier; the protocol state is undefined (new epoch needed)."""


class FormhpDegradedExchange(FormhpForwardError):
    """The exchange fell back to the collective shape Form B exists to delete."""


class FormhpColdTierUnavailable(FormhpForwardError):
    """A lookup landed on the CPU tier and no engine / wave path can serve it."""


class FormhpCpuTierAborted(FormhpForwardError):
    """The CPU door was aborted (abort mirror set or release word seen)."""


class FormhpCpuTierDeadline(FormhpForwardError):
    """The CPU poller did not answer within the door deadline (abort raised)."""


class FormhpSequenceDisagreement(FormhpForwardError):
    """Host and peers do not agree on the window / sequence they processed."""


class FormhpCollectiveInMoePath(FormhpForwardError):
    """A torch.distributed collective was issued where Form B allows none."""


class FormhpGraphCaptureUnsupported(FormhpForwardError):
    """The Python flag loop cannot be captured; WP15's spin kernels can."""


# ---------------------------------------------------------------------------
# Flag trace: what a rank put / waited for, and the agreement check
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FlagEvent:
    """One flag-protocol event of one rank.

    ``kind``: host ``put_request`` / ``collect_partial`` / ``cpu_submit`` /
    ``cpu_collect``; peer ``await_request`` / ``send_partial``. ``peer`` is the
    COUNTERPART rank (-1 for the CPU door)."""

    kind: str
    round_no: int
    layer: int
    chunk: int
    seq: int
    rows: int
    n_chunks: int
    peer: int


class FormhpFlagTrace:
    def __init__(self, rank: int, role: str):
        self.rank = rank
        self.role = role
        self.events: List[FlagEvent] = []

    def record(self, kind: str, round_no: int, layer: int, chunk: int, seq: int,
               rows: int, n_chunks: int, peer: int) -> None:
        self.events.append(FlagEvent(kind, round_no, layer, chunk, seq, rows, n_chunks, peer))

    def select(self, kind: str, peer: Optional[int] = None) -> List[FlagEvent]:
        return [e for e in self.events if e.kind == kind and (peer is None or e.peer == peer)]


def _key(e: FlagEvent) -> Tuple[int, int, int, int, int, int]:
    return (e.round_no, e.layer, e.chunk, e.seq, e.rows, e.n_chunks)


def check_flag_agreement(
    host: FormhpFlagTrace,
    peers: Mapping[int, FormhpFlagTrace],
    layers_per_round: int = door.C["FORMHP_DOOR_LAYERS_PER_ROUND"],
    *,
    depth: Optional[int] = None,
) -> None:
    """Host and every peer processed the SAME windows with the SAME sequence
    numbers in the SAME order, and every seq is the protocol's
    ``round * L + layer`` (the CPU door's is that plus one).

    ``depth`` (formhp-pfpipe-1027): the host's request puts may run ahead
    across a window boundary (the wavefront's early ranges put chunk k of
    window l + 1 into its slot once every 3080 read the slot's last chunk of
    window l, possibly before the host put window l's later chunks into the
    OTHER slots). Then the host's puts must agree with the peer's reads PER
    SLOT (``chunk % depth``) in order, and as a whole as a set; collects and
    sends stay strictly ordered.

    Raises :class:`FormhpSequenceDisagreement` naming the first divergence.
    """
    for e in host.events + [ev for t in peers.values() for ev in t.events]:
        if e.kind in ("cpu_submit", "cpu_collect"):
            want = (seq_of(e.round_no, e.layer, layers_per_round) + 1) % SEQ_MODULUS
            if e.seq % SEQ_MODULUS != want:
                raise FormhpSequenceDisagreement(
                    f"{e.kind} (round {e.round_no}, layer {e.layer}) carries door seq "
                    f"{e.seq}, expected seq_of + 1 = {want}."
                )
        elif e.seq != seq_of(e.round_no, e.layer, layers_per_round):
            raise FormhpSequenceDisagreement(
                f"{e.kind} with counterpart rank {e.peer} (round {e.round_no}, layer "
                f"{e.layer}) carries seq {e.seq}, expected "
                f"{seq_of(e.round_no, e.layer, layers_per_round)}."
            )
    for rank, trace in sorted(peers.items()):
        for host_kind, peer_kind in (("put_request", "await_request"),
                                     ("collect_partial", "send_partial")):
            a = [_key(e) for e in host.select(host_kind, peer=rank)]
            b = [_key(e) for e in trace.select(peer_kind)]
            if depth is not None and host_kind == "put_request":
                for slot in range(int(depth)):
                    sa = [x for x in a if x[2] % int(depth) == slot]
                    sb = [x for x in b if x[2] % int(depth) == slot]
                    if sa != sb:
                        first = next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), min(len(sa), len(sb)))
                        raise FormhpSequenceDisagreement(
                            f"host put_request vs rank {rank} await_request on slot {slot}: first divergence at event "
                            f"{first} (host {sa[first] if first < len(sa) else None} vs peer "
                            f"{sb[first] if first < len(sb) else None}); counts {len(sa)} vs {len(sb)}.")
                a = sorted(a)  # the slots agree in order; across slots the same set (the peer's order is the protocol's)
            if a != b:
                first = next(
                    (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
                )
                raise FormhpSequenceDisagreement(
                    f"host {host_kind} vs rank {rank} {peer_kind}: first divergence at event "
                    f"{first} (host {a[first] if first < len(a) else None} vs peer "
                    f"{b[first] if first < len(b) else None}); counts {len(a)} vs {len(b)} "
                    "(tuples are (round, layer, chunk, seq, rows, n_chunks))."
                )


# ---------------------------------------------------------------------------
# Collective trace: the instrument behind "zero collectives in the MoE path"
# ---------------------------------------------------------------------------
class CollectiveTrace:
    """Records (or forbids) every ``torch.distributed`` collective.

    The pattern of the Form A trace tests (``form_a_symmetry.RankTrace``): a
    rank's forward is its SEQUENCE OF COLLECTIVES per communicator; ranks that
    would enter different ops hang. ``CollectiveTrace`` observes the real thing
    instead of a model: it wraps the functional API for the span of
    :meth:`active`. ``ops`` is ``[(communicator_label, op_name)]`` in call
    order; ``per_group()`` splits it by communicator (labels are assigned in
    order of first appearance, ``"world"`` for the default group, so they are
    comparable between ranks). Point-to-point ``send/recv`` are NOT
    collectives and are not recorded. ``forbid=True`` raises
    :class:`FormhpCollectiveInMoePath` at the first call instead.
    """

    NAMES: Tuple[str, ...] = (
        "all_reduce", "all_reduce_coalesced", "broadcast", "all_gather",
        "all_gather_into_tensor", "all_gather_coalesced", "all_gather_object",
        "reduce", "reduce_scatter", "reduce_scatter_tensor", "all_to_all",
        "all_to_all_single", "gather", "gather_object", "scatter",
        "scatter_object_list", "broadcast_object_list", "barrier", "monitored_barrier",
    )

    def __init__(self, forbid: bool = False):
        self.forbid = forbid
        self.ops: List[Tuple[str, str]] = []
        self._labels: Dict[int, str] = {}

    def _label(self, group: Any) -> str:
        if group is None:
            return "world"
        gid = id(group)
        if gid not in self._labels:
            self._labels[gid] = f"pg{len(self._labels)}"
        return self._labels[gid]

    def per_group(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for label, name in self.ops:
            out.setdefault(label, []).append(name)
        return out

    @contextlib.contextmanager
    def active(self) -> Iterator["CollectiveTrace"]:
        import torch.distributed as dist

        saved: Dict[str, Any] = {}

        def wrap(name: str, fn: Callable) -> Callable:
            def traced(*args, **kwargs):
                group = kwargs.get("group")
                self.ops.append((self._label(group), name))
                if self.forbid:
                    raise FormhpCollectiveInMoePath(
                        f"torch.distributed.{name} called inside a Form B region "
                        "that allows no collective (the MoE path is directed puts + "
                        "flags only)."
                    )
                return fn(*args, **kwargs)

            traced.__wrapped__ = fn  # type: ignore[attr-defined]
            return traced

        for name in self.NAMES:
            fn = getattr(dist, name, None)
            if fn is None:
                continue
            saved[name] = fn
            setattr(dist, name, wrap(name, fn))
        try:
            yield self
        finally:
            for name, fn in saved.items():
                setattr(dist, name, fn)


# ---------------------------------------------------------------------------
# Tier compute interface (injected) + the torch reference
# ---------------------------------------------------------------------------
class TierExpertsFn(Protocol):
    """One tier's masked-id grouped expert pass.

    ``slots`` int32 ``[T, k]``: arena row of the lookup on THIS tier (CPU tier:
    the CPU row), ``-1`` where the lookup belongs to another tier; ``weights``
    fp32 ``[T, k]`` zero there. Returns fp32 ``[T, H]`` =
    ``sum_j weights[t, j] * expert_{slots[t, j]}(h[t])`` over this tier's
    lookups only. On the cards: Marlin W4A16 on masked ids (all GPU tiers,
    design D3 variant (a)); on the CPU: ``CpuTier``'s engine."""

    def __call__(self, layer: int, h: torch.Tensor, slots: torch.Tensor,
                 weights: torch.Tensor) -> torch.Tensor: ...


#: one expert on a batch of its rows: ``(layer, slot, x[n, H]) -> y[n, H]``;
#: must be row-wise (row i of the output depends on row i of the input only).
ExpertApplyFn = Callable[[int, int, torch.Tensor], torch.Tensor]


def tier_inputs(cls: TierClassification, tier: int,
                weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(slots int32 [T,k], weights fp32 [T,k])`` masked to ``tier``."""
    mask = cls.masks[tier]
    src = cls.cpu_row if tier == TIER_CPU else cls.local_slot
    slots = torch.where(mask, src.to(torch.int32), torch.full_like(src, -1, dtype=torch.int32))
    w = torch.where(mask, weights.to(torch.float32), torch.zeros_like(weights, dtype=torch.float32))
    return slots, w


def reference_masked_partial(apply: ExpertApplyFn, layer: int, h: torch.Tensor,
                             slots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Torch reference of the masked-id grouped call (fp32 accumulation, column
    order ``j`` ascending per row, rows grouped per expert). What the Marlin /
    CPU kernels are parity-tested against."""
    T, k = slots.shape
    out = torch.zeros((T, h.shape[1]), dtype=torch.float32)
    for j in range(k):
        col = slots[:, j]
        rows = torch.nonzero(col >= 0).squeeze(1)
        if rows.numel() == 0:
            continue
        for s in torch.unique(col[rows]).tolist():
            r = rows[col[rows] == s]
            y = apply(layer, int(s), h[r]).to(torch.float32)
            out[r] += weights[r, j].unsqueeze(1) * y
    return out


class ReferenceTierExperts:
    """:class:`TierExpertsFn` over a row-wise single-expert ``apply``."""

    def __init__(self, apply: ExpertApplyFn):
        self.apply = apply

    def __call__(self, layer, h, slots, weights):
        return reference_masked_partial(self.apply, layer, h, slots, weights)


# ---------------------------------------------------------------------------
# CPU tier: interface, the unavailable stub, and the door-backed reference
# ---------------------------------------------------------------------------
class CpuTier(abc.ABC):
    """The host's view of the CPU expert tier (spec s3'/s6/s7). A ticket is
    whatever ``submit`` returns; ``collect`` turns it into fp32 ``[T, H]``
    (``None`` for an empty request)."""

    #: largest T one submit can carry (the mailbox slot rows)
    max_rows: int = 0

    @abc.abstractmethod
    def submit(self, round_no: int, layer: int, h: torch.Tensor, slots: torch.Tensor,
               weights: torch.Tensor) -> Any: ...

    @abc.abstractmethod
    def collect(self, ticket: Any) -> Optional[torch.Tensor]: ...


class UnavailableCpuTier(CpuTier):
    """No CPU engine installed (the AVX2 tier is branch wip/formhp-c-1025).
    An EMPTY request passes (nothing is cold), a request with a cold lookup is
    refused by name instead of silently dropping the expert's contribution."""

    max_rows = 1 << 30

    def submit(self, round_no, layer, h, slots, weights):
        if bool((slots >= 0).any()):
            raise FormhpColdTierUnavailable(
                f"layer {layer} round {round_no}: {int((slots >= 0).sum())} lookups are CPU-tier "
                "resident but no CPU tier is installed (AVX2 engine: branch wip/formhp-c-1025; "
                "wave path: WP9). A dropped cold expert is a wrong answer, not a slowdown."
            )
        return None

    def collect(self, ticket):
        return None


class DoorAbortMirrors:
    """Per-participant abort mirrors (formhp_door docstring: every wait polls a
    LOCAL word; mirrors are sticky, set-if-zero, never cleared in an epoch).
    Participant 0 = host card (P), 1 = CPU poller (C)."""

    HOST, POLLER = 0, 1

    def __init__(self, n: int = 2):
        self.words = [0] * n

    def load(self, who: int) -> int:
        return self.words[who]

    def set_if_zero(self, who: int, word: int) -> bool:
        if self.words[who] == 0:
            self.words[who] = word
            return True
        return False


@dataclass(frozen=True)
class _DoorTicket:
    seq: int
    rows: int
    layer: int


class DoorCpuTier(CpuTier):
    """Host side of one door over a :class:`~formhp_door.BytesMailbox` (the
    reference of the mapped-pinned mailbox the WP15 store/spin kernels use).
    Request payload = ``x bf16 [n,H] | cpu_rows i32 [n,k] | w f32 [n,k]``,
    response = ``partial f32 [n,H]``; stamps/trailers/abort exactly as in
    ``formhp_door``. ``deadline_ns`` defaults to a CPU-test-friendly 2 s (the
    protocol constant ``DEADLINE_DONE_NS`` is 1 s for the real
    kernel); a timeout raises the door abort (mirrors set, REQ word released)
    and :class:`FormhpCpuTierDeadline`."""

    def __init__(self, mailbox: door.BytesMailbox, mirrors: DoorAbortMirrors, *,
                 layers_per_round: int = door.C["FORMHP_DOOR_LAYERS_PER_ROUND"],
                 deadline_ns: int = 2_000_000_000,
                 clock_ns: Callable[[], int] = time.monotonic_ns,
                 relax: Callable[[], None] = lambda: time.sleep(0)):
        self.mailbox = mailbox
        self.mirrors = mirrors
        self.layers_per_round = layers_per_round
        self.deadline_ns = deadline_ns
        self.clock_ns = clock_ns
        self.relax = relax
        from flliper.srt.formhp_rows import few_rows

        self.max_rows, self.door_rows = few_rows(mailbox.layout.max_rows), mailbox.layout.max_rows

    # -- host side --------------------------------------------------------
    def submit(self, round_no, layer, h, slots, weights):
        lay = self.mailbox.layout
        n = int(h.shape[0])
        if n > lay.max_rows:
            raise FormhpColdTierUnavailable(
                f"door request of {n} rows exceeds the mailbox slot ({lay.max_rows} rows); "
                "prefill cold lookups need the wave path (WP9)."
            )
        k = int(slots.shape[1])
        if h.shape[1] != lay.hidden or k != lay.topk:
            raise FormhpCpuTierAborted(
                f"door geometry (hidden {lay.hidden}, topk {lay.topk}) does not match the request "
                f"({h.shape[1]}, {k})."
            )
        payload = bytearray(lay.req_w_off + n * k * 4)
        # formhp-q: ONE device->host transfer for the three request parts (a rank's h / slots / weights are
        # CUDA tensors; ``.numpy()`` refused them, and three separate copies were three stream drains).
        hb = h.contiguous().view(torch.uint8).reshape(-1)
        sb = slots.to(torch.int32).contiguous().view(torch.uint8).reshape(-1)
        wb = weights.to(torch.float32).contiguous().view(torch.uint8).reshape(-1)
        raw = torch.cat((hb, sb, wb)).cpu().numpy()
        nh, ns = int(hb.numel()), int(sb.numel())
        payload[: nh] = raw[:nh].tobytes()
        payload[lay.req_ids_off : lay.req_ids_off + n * k * 4] = raw[nh : nh + ns].tobytes()
        payload[lay.req_w_off : lay.req_w_off + n * k * 4] = raw[nh + ns :].tobytes()
        seq = door.door_seq(round_no, layer, self.layers_per_round)
        self.mailbox.publish_request(seq, n, bytes(payload))
        return _DoorTicket(seq=seq, rows=n, layer=layer)

    def collect(self, ticket):
        if ticket is None:
            return None
        mb = self.mailbox
        # formhp-bootwindow-1220: the eager DONE wait has the boot window's floor too (0 = none stays none)
        dl = int(self.deadline_ns)
        if dl:
            dl = max(dl, _boot_window.host_floor_ns())
        code, _v = door.spin_wait(
            lambda: mb.load_u64(door.OFF_DONE), ticket.seq,
            lambda: self.mirrors.load(DoorAbortMirrors.HOST),
            dl, self.clock_ns, relax=self.relax,
        )
        if code == door.WAIT_ABORTED:
            reason, who, seq = door.decode_abort_word(self.mirrors.load(DoorAbortMirrors.HOST))
            raise FormhpCpuTierAborted(
                f"CPU door aborted while waiting for seq {ticket.seq}: "
                f"{door.ABORT_REASON_NAMES.get(reason, reason)} raised by participant {who} at seq {seq}."
            )
        if code == door.WAIT_TIMEOUT:
            self.abort(door.ABORT_DEADLINE_DONE, ticket.seq)
            raise FormhpCpuTierDeadline(
                f"CPU poller did not answer seq {ticket.seq} (layer {ticket.layer}) within "
                f"{self.deadline_ns} ns: door aborted (DEADLINE_DONE). Descheduled or dead poller; "
                f"heartbeat word = {mb.load_u64(door.OFF_BEAT)}."
            )
        n, stamp = mb.read_response(ticket.seq)
        if stamp != ticket.seq or n != ticket.rows:
            self.abort(door.ABORT_PROTOCOL, ticket.seq)
            raise FormhpCpuTierAborted(
                f"door response stamp {stamp} / rows {n} contradict the request "
                f"(seq {ticket.seq}, rows {ticket.rows}): PROTOCOL abort."
            )
        lay = mb.layout
        base = lay.resp_slot_off(ticket.seq)
        raw = bytes(mb.buf[base : base + n * lay.hidden * 4])
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).view(n, lay.hidden).clone()

    def abort(self, reason: int, seq: int) -> None:
        """P-side abort (formhp_door ABORT PROPAGATION): own mirror first, then
        the poller's, the diag record (published word LAST), then the release
        word -- stored by P, which is REQ's normal writer."""
        mb = self.mailbox
        word = door.abort_word(reason, DoorAbortMirrors.HOST, seq)
        self.mirrors.set_if_zero(DoorAbortMirrors.HOST, word)
        self.mirrors.set_if_zero(DoorAbortMirrors.POLLER, word)
        base = door.OFF_DIAG
        mb.store_u64(base + 8, reason)
        mb.store_u64(base + 16, seq)
        mb.store_u64(base + 24, DoorAbortMirrors.HOST)
        mb.store_u64(base + 32, mb.load_u64(door.OFF_BEAT))
        mb.store_u64(base, 1)  # published, last
        mb.store_u64(door.OFF_REQ, door.RELEASE_WORD)


class DoorCpuPoller:
    """The CPU poller of one door: ``engine(layer, x bf16 [n,H], cpu_rows int32
    [n,k], w fp32 [n,k]) -> fp32 [n,H]`` is the CPU tier (AVX2 engine of
    wip/formhp-c-1025; a torch reference in the tests). One thread, never an
    unbounded spin (WDSPIN-1023): it relaxes between reads (``relax``) and
    leaves on its abort mirror, on ``REQ == RELEASE_WORD`` or on ``stop()``."""

    def __init__(self, mailbox: door.BytesMailbox, mirrors: DoorAbortMirrors,
                 engine: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor], *,
                 layers_per_round: int = door.C["FORMHP_DOOR_LAYERS_PER_ROUND"],
                 poll_sleep_s: float = 50e-6):
        self.mailbox = mailbox
        self.mirrors = mirrors
        self.engine = engine
        self.layers_per_round = layers_per_round
        self.poll_sleep_s = poll_sleep_s
        self.last_seq = 0
        self.served = 0

    class _Stop(Exception):
        pass

    def serve_one(self, stop: Optional[Callable[[], bool]] = None) -> str:
        """-> ``"served"`` | ``"aborted"`` | ``"stopped"``."""
        mb = self.mailbox
        lay = mb.layout

        def relax() -> None:
            mb.beat()
            if stop is not None and stop():
                raise self._Stop()
            time.sleep(self.poll_sleep_s)

        try:
            code, v = door.spin_wait(
                lambda: mb.load_u64(door.OFF_REQ), self.last_seq + 1,
                lambda: self.mirrors.load(DoorAbortMirrors.POLLER),
                None, relax=relax, probe_mask=0,
            )
        except self._Stop:
            return "stopped"
        if code != door.WAIT_OK:
            return "aborted"
        n, stamp = mb.read_request(v)
        if stamp != v or not 0 < n <= lay.max_rows:
            word = door.abort_word(door.ABORT_PROTOCOL, DoorAbortMirrors.POLLER, v)
            self.mirrors.set_if_zero(DoorAbortMirrors.POLLER, word)  # own mirror first, then P's
            self.mirrors.set_if_zero(DoorAbortMirrors.HOST, word)
            mb.store_u64(door.OFF_DONE, door.RELEASE_WORD)  # DONE's normal writer
            return "aborted"
        base = lay.req_slot_off(v)
        k = lay.topk
        x = torch.frombuffer(
            bytearray(mb.buf[base : base + n * lay.hidden * 2]), dtype=torch.bfloat16
        ).view(n, lay.hidden)
        rows = torch.frombuffer(
            bytearray(mb.buf[base + lay.req_ids_off : base + lay.req_ids_off + n * k * 4]),
            dtype=torch.int32,
        ).view(n, k)
        w = torch.frombuffer(
            bytearray(mb.buf[base + lay.req_w_off : base + lay.req_w_off + n * k * 4]),
            dtype=torch.float32,
        ).view(n, k)
        _round, layer = door.split_seq(v, self.layers_per_round)
        out = self.engine(layer, x, rows, w).to(torch.float32).contiguous()
        if tuple(out.shape) != (n, lay.hidden):
            raise FormhpForwardError(
                f"CPU engine returned {tuple(out.shape)}, expected {(n, lay.hidden)}."
            )
        if self.mirrors.load(DoorAbortMirrors.POLLER) != 0:
            return "aborted"  # a late poller publishes nothing anybody consumes
        mb.publish_response(v, n, out.view(torch.uint8).numpy().tobytes())
        self.last_seq = v
        self.served += 1
        return "served"

    def run(self, stop: Callable[[], bool]) -> int:
        while self.serve_one(stop) == "served":
            pass
        return self.served


# ---------------------------------------------------------------------------
# Boot-time agreement (collectives are allowed at BOOT; never in the MoE path)
# ---------------------------------------------------------------------------
def _env_flag(name: str, default: bool) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- the knob missing (tests with a stub env): the default
        return default


def tier_map_fingerprint(tier_map: ExpertTierMap) -> str:
    """sha256 over the three tier tensors: peers classify the ids themselves, so
    every rank must hold the SAME map (adaptive swaps update all of them in
    lockstep; WP12)."""
    h = hashlib.sha256()
    for t in (tier_map.tier_of, tier_map.slot_of, tier_map.cpu_row):
        h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def formhp_declaration(tier_map: ExpertTierMap, exchange: FormhpExchangeV2, *,
                       lane_exchange: Optional[FormhpExchangeV2] = None, lane_on: bool = False) -> Dict[str, Any]:
    """What a rank declares to the boot agreement (the Form B analogue of the
    Form A boot gate's collective declaration: 0 collectives per layer, flag
    protocol versions, geometry, tier map). ``lane_on`` (formhp-pdconc1b-lane-1029, ``FLLIPER_FORMHP_PDCONC_LANE``): the key
    ``pdconc_lane`` declares lane D's geometry (``{"on": False}`` after a one-lane fallback); with the switch off the
    declaration is the one before, key for key."""
    g = exchange.geometry
    decl = {
        "collectives_per_layer": 0,
        "door_protocol_version": door.PROTOCOL_VERSION,
        "exchange_header_words": HEADER_WORDS,
        "exchange_mode": exchange.exchange_mode,
        "layers_per_round": g.layers_per_round,
        "hidden_size": g.hidden_size,
        "top_k": g.top_k,
        "buffer_depth": g.buffer_depth,
        "prefill_sub_chunk_rows": g.prefill_sub_chunk_rows,
        "prefill_partial_bytes": g.prefill_partial_bytes,  # formhp-peerrtt-1026: the wire dtype of a partial must agree (it was derived per rank only)
        "decode_partial_bytes": g.decode_partial_bytes,
        "partial_slot_bytes": int(getattr(g, "partial_slot_bytes", 4)),  # formhp-collect-1029: the slot layout must agree
        "max_uses_per_window": g.max_uses_per_window,
        "decode_buckets": list(getattr(g, "decode_buckets", ())),  # formhp-pfrefuse-1110 S2a: boot-agreed ladder, so every rank classifies with window_class
        "host_rank": g.host_rank,
        "peers": list(g.peers),
        "tier_map": tier_map_fingerprint(tier_map),
    }
    if lane_on:
        from flliper.srt.layers.moe import formhp_lane as _fl

        decl["pdconc_lane"] = _fl.declaration(lane_exchange.geometry if lane_exchange is not None else None)
    return decl


def check_declarations(declarations: Sequence[Mapping[str, Any]]) -> None:
    """Every rank declared the same protocol. A difference names the key."""
    if not declarations:
        raise FormhpSequenceDisagreement("no declarations to compare")
    first = declarations[0]
    for i, d in enumerate(declarations[1:], 1):
        for key in sorted(set(first) | set(d)):
            if first.get(key) != d.get(key):
                raise FormhpSequenceDisagreement(
                    f"rank {i} declares {key}={d.get(key)!r}, rank 0 declares {first.get(key)!r}: "
                    "ranks that disagree about the protocol hang or read stale data."
                )


def swap_bytes_delta_source(read_total: Callable[[], int]) -> Callable[[], int]:
    """Adapter for the WP12 swap executor: ``read_total()`` returns its running
    link-byte total (``SwapStats.link_bytes``); the result returns the bytes
    moved since the previous call -- the ``swap_bytes`` of the FORMHP-ROUND line."""
    last = [int(read_total())]

    def delta() -> int:
        cur = int(read_total())
        d = cur - last[0]
        last[0] = cur
        return max(0, d)

    return delta


# ---------------------------------------------------------------------------
# Round / layer cursor
# ---------------------------------------------------------------------------
class _Cursor:
    """Both sides walk the round's layers in order. formhp-pf2b-runner-1108 S1f: a stage of the prefill stage pipeline walks only ITS layers
    (``set_range``: the ordered layer list of its segments); without a range it is 0..L-1 exactly as before."""

    def __init__(self, layers_per_round: int):
        self.layers = layers_per_round
        self.round = 0
        self.next_layer = 0
        self.broken: Optional[BaseException] = None
        self._range: Optional[Tuple[int, ...]] = None
        self._pos = 0

    def set_range(self, layers: Optional[Sequence[int]]) -> None:
        """Declare the ordered layers this side walks per round (a stage's segments), or None for 0..L-1. Only on a round boundary."""
        if (self._pos if self._range is not None else self.next_layer) != 0:
            raise FormhpLayerOrderError(f"layer range changed in the middle of round {self.round}: only on a round boundary")
        if layers is None:
            self._range, self.next_layer = None, 0
            return
        rng = tuple(int(x) for x in layers)
        if not rng or list(rng) != sorted(set(rng)) or rng[0] < 0 or rng[-1] >= self.layers:
            raise FormhpLayerOrderError(f"layer range {rng} must be ascending, distinct and inside 0..{self.layers - 1}")
        self._range, self._pos, self.next_layer = rng, 0, rng[0]

    def expect(self, layer: int, who: str) -> None:
        if self.broken is not None:
            raise FormhpEpochBroken(
                f"{who}: an earlier window failed ({type(self.broken).__name__}: {self.broken}); "
                "the protocol state is undefined, start a new epoch."
            )
        if layer != self.next_layer:
            walk = f"0..{self.layers - 1}" if self._range is None else f"the stage layers {list(self._range)}"
            raise FormhpLayerOrderError(
                f"{who}: window for layer {layer} arrived but this side is at layer "
                f"{self.next_layer} of round {self.round}. Both sides walk {walk} in "
                "order; a skipped or repeated layer on one side is a peer hang."
            )

    def advance(self) -> None:
        if self._range is not None:
            self._pos += 1
            if self._pos == len(self._range):
                self._pos = 0
                self.round += 1
            self.next_layer = self._range[self._pos]
            return
        self.next_layer += 1
        if self.next_layer == self.layers:
            self.next_layer = 0
            self.round += 1

    def advance_round(self) -> None:
        """A whole round passed at once (one captured-graph replay = layers 0..L-1; formhp-v-1025)."""
        at_start = (self._pos == 0) if self._range is not None else (self.next_layer == 0)
        if not at_start:
            raise FormhpLayerOrderError(
                f"a captured round replayed while this side is at layer {self.next_layer} of round {self.round}: "
                "graph replays start and end on a round boundary."
            )
        self.round += 1


def _check_partial(partial: torch.Tensor, rows: int, hidden: int, who: str) -> None:
    if partial.dtype != torch.float32 or tuple(partial.shape) != (rows, hidden):
        raise FormhpForwardError(
            f"{who}: expert pass returned {partial.dtype} {tuple(partial.shape)}, expected "
            f"float32 {(rows, hidden)} (tier partials are fp32 end to end)."
        )


def _require_directed(exchange: FormhpExchangeV2, allow_degraded: bool, who: str) -> None:
    if exchange.exchange_mode == "collective" and not allow_degraded:
        raise FormhpDegradedExchange(
            f"{who}: the exchange transport has no put+flags (exchange_mode='collective'): rows "
            "would travel through broadcast/reduce collectives -- the shape Form B deletes (0 "
            "collectives per round). Fix the transport (barlink_bar1 put) instead of running degraded."
        )


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------
ColdWaveFn = Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class _PfRow:
    """formhp-pfcpp-1026: a deferred prefill window whose numbers are in row ``row`` of the round's C++ stats block."""

    __slots__ = ("row",)

    def __init__(self, row: int):
        self.row = int(row)


def _pfbal_mode(T: int, pc: Any) -> str:
    """Paket 2a (review Ist-Karte 7: 15 rounds labelled stream_all although they ran routed): the mode the round RAN in -- the policy's mode at the
    round's first window (``formhp_cold_stream.round_mode_for``), not the threshold as it stands after the round's own end (which moved it)."""
    try:
        from flliper.srt.layers.moe.formhp_cold_stream import round_mode_for

        m = round_mode_for(int(T))
        if m is not None:
            return m
    except Exception:  # noqa: BLE001
        pass
    return "stream_all" if T >= pc.stream_all_min else "routed"


class FormhpHostRuntime:
    """The attention host's MoE path (insertion point: ``qwen4_exp._run_qwen4_exp_mlp``).

    ``host_experts`` serves the host tier (and the shared experts are added by
    the caller via ``shared_out``). ``cpu_tier`` serves CPU-tier lookups in
    decode windows (T <= its ``max_rows``) through the door; ``cold_wave``
    (WP9 / the overflow wave path) serves them when T is larger or a layer
    overflows. ``collector`` (WP13) emits the ``FORMHP-ROUND`` line; on by
    default. ``swap_bytes_source`` reports WP12 link bytes per round.
    """

    #: nemochonk-1222: the round that runs without the watching instruments (_small_pass_quiet), -1 = none
    _pf_quiet_round = -1

    def __init__(
        self,
        exchange: FormhpExchangeV2,
        tier_map: ExpertTierMap,
        host_experts: TierExpertsFn,
        *,
        cpu_tier: Optional[CpuTier] = None,
        cold_wave: Optional[ColdWaveFn] = None,
        collector: Optional[FormhpRoundCollector] = None,
        instruments: bool = True,
        swap_bytes_source: Optional[Callable[[], int]] = None,
        trace: Optional[FormhpFlagTrace] = None,
        deadline_s: float = SERVING_DEADLINE_S,
        overflow_threshold: int = OVERFLOW_COLD_PER_LAYER,
        layer_ids: Optional[Sequence[int]] = None,
        route_fn: Optional[Callable[[Any, torch.Tensor, Any], Tuple[torch.Tensor, torch.Tensor]]] = None,
        shared_fn: Optional[Callable[[Any, torch.Tensor], Optional[torch.Tensor]]] = None,
        allow_degraded: bool = False,
        after_layer0: Optional[Callable[[], None]] = None,
        observe: Optional[Callable[[int, torch.Tensor], None]] = None,
        hostclock: Optional[FormhpHostClock] = None,
    ):
        if not exchange.is_host:
            raise FormhpForwardError(f"rank {exchange.rank} is not the host of this exchange.")
        _require_directed(exchange, allow_degraded, "FormhpHostRuntime")
        g = exchange.geometry
        if tier_map.num_layers != g.layers_per_round:
            raise FormhpForwardError(
                f"tier map has {tier_map.num_layers} layers, the exchange geometry "
                f"{g.layers_per_round}: both count windows per round."
            )
        self.exchange = exchange
        self.tier_map = tier_map
        # formhp-pfbal-1026 (R2): per-peer eager request puts while the host spins on a partial (FLLIPER_FORMHP_EAGER_PUTS)
        self.eager_puts_on = _env_flag("FLLIPER_FORMHP_EAGER_PUTS", True)
        self.eager_puts = 0
        # formhp-pfseatdecouple-1111 (approved design (a), 11.11.): the window's put of chunk k+1+depth goes out BEFORE the
        # device collect of chunk k is finalized (the links of k are queued first, so dc_order_after_read keeps every seat's slot safe).
        # A slow V100 seat no longer holds the fast seats' puts behind the collect's finalize. The sum order is unchanged. Default ON;
        # the environ line FLLIPER_FORMHP_PF_SEAT_DECOUPLE = EnvBool(True) goes to the integrator. 0 = the old collect-then-put order.
        self.pf_seat_decouple_on = _env_flag("FLLIPER_FORMHP_PF_SEAT_DECOUPLE", True)
        self.host_experts = host_experts
        self.cpu_tier = cpu_tier if cpu_tier is not None else UnavailableCpuTier()
        self.cold_wave = cold_wave
        self.collector = (
            collector if collector is not None
            else (FormhpRoundCollector(g.layers_per_round) if instruments else None)
        )
        self.swap_bytes_source = swap_bytes_source
        self.trace = trace
        self.deadline_s = deadline_s
        self.overflow_threshold = overflow_threshold
        from flliper.srt.environ import envs as _envs

        self.overflow_stays_on_door = bool(_envs.FLLIPER_FORMHP_OVERFLOW_STAYS_ON_DOOR.get())
        self.layer_ids = list(layer_ids) if layer_ids is not None else list(range(g.layers_per_round))
        if len(self.layer_ids) != g.layers_per_round:
            raise FormhpForwardError(
                f"layer_ids has {len(self.layer_ids)} entries, geometry says {g.layers_per_round}."
            )
        self.route_fn = route_fn or _default_route
        self.shared_fn = shared_fn or _default_shared
        self._cursor = _Cursor(g.layers_per_round)
        self.overflow_events = 0
        # formhp-v-1025: the captured-window runtime (formhp_graph_window.FormhpGraphRuntime) attaches itself here; None = every
        # window is the eager ``_window`` below.
        self.graph = None
        # WP11b: runs once per round right after layer 0's requests were put, BEFORE their partials are
        # collected: a peer acks a published tier-table record before it serves the layer, so the host verifies
        # the acks here and a diverged or dead peer is named by the control check, not by a bare deadline.
        self.after_layer0 = after_layer0
        # WP11b: ``observe(layer, ids int32 [T,k])`` feeds the WP12 heat windows (one call per window).
        self.observe = observe
        # formhp-swaps-1026: called once per round at its START (cursor at layer 0, nothing in flight) -- the swap
        # cascade's tick (``formhp_swap_cascade.CascadeSwapDriver.tick``): table flips and the control records it
        # sends are ordered before the round's first MoE request. The graph runtime calls it from ``before_replay`` /
        # its eager round start. None = no swaps.
        self.round_start: Optional[Callable[[], None]] = None
        # formhp-rundenaufwand-1027: the captured decode path's tick with the staging grant held (round_start_deferred) and
        # its release right after the verify replay launch (round_grant); None = round_start as before
        self.round_start_deferred: Optional[Callable[[], None]] = None
        self.round_grant: Optional[Callable[[], None]] = None
        # formhp-q: FORMHP-HOSTCLOCK (host ms per step of the window); on by default with the instruments.
        self.hostclock = (
            hostclock if hostclock is not None
            else (hostclock_from_env(rank=exchange.rank, decode_rows_max=g.max_decode_rows)
                  if instruments else None)
        )
        # formhp-prefill-1026 (layers/moe/formhp_cold_stream.py): the prefill windows' cold experts stream to the host card
        # (``GpuStreamColdWave``, attached by construct_rank on a CUDA host; None = the CPU cold wave as before). A window
        # whose stream raises falls back to ``cold_wave`` by name (FORMHP-COLDSTREAM FALLBACK), never a dead rank.
        self.cold_stream: Optional[Callable[..., torch.Tensor]] = None
        self.cold_stream_fallbacks = 0
        # formhp-prefill2-1026: no host sync in a streamed prefill window's classify; request puts on their own stream
        self.prefill_nosync = bool(_envs.FLLIPER_FORMHP_PREFILL_NOSYNC.get())
        #: formhp-prefill3-1026: cold experts with few rows in a routed prefill window run on the CPU (FORMHP-PREFILL-CPUSPLIT,
        #: layers/moe/formhp_prefill_cpu_split.PrefillCpuSplit, attached by attach_cold_stream); None = every one is streamed
        self.cpu_split: Optional[Any] = None
        #: formhp-copyahead-1103 (P3 step 1, FORMHP-COPYAHEAD-EST, layers/moe/formhp_copy_ahead.CopyAheadEstimate, attached by
        #: attach_cold_stream): a routed prefill window estimates layer + 1's experts (router of L+1 on the MoE input of L) and the next
        #: window measures that estimate against its real top-k -- an instrument, nothing is copied; None = off
        self.copy_ahead: Optional[Any] = None
        self.prefill_put_stream = bool(_envs.FLLIPER_FORMHP_PREFILL_PUT_STREAM.get())
        self._prefill_deferred: List[Any] = []
        # formhp-peercold-1026 (layers/moe/formhp_peer_cold.HostPeerCold): a prefill window's cold experts are split over the three
        # cards before its requests are put; the host streams only its rows. None = the host card streams them all. (:meth:`_deal_or_not`: a pass can go without)
        self.peer_cold: Optional[Any] = None
        #: formhp-pfrelief-1121 FORMHP-PFRELIEF (layers/moe/formhp_pf_relief.PfRelief, set by formhp_construct._attach_pf_relief): a slow-link seat computes only part of its
        #: experts in a multi-chunk prefill window, the host streams the rest from the relief ring; None = every seat computes its own tier (the windows as before)
        self.pf_relief: Optional[Any] = None
        # formhp-prefill-1026: FORMHP-PREFILLCLOCK, one line per prefill round (the decode HOSTCLOCK times no prefill stage)
        self.prefillclock = None
        if instruments:
            try:
                from flliper.srt.layers.moe.formhp_cold_stream import prefill_clock_from_env

                self.prefillclock = prefill_clock_from_env(rank=exchange.rank)
            except Exception:  # noqa: BLE001 -- an instrument never breaks construction
                self.prefillclock = None
        # formhp-pfcpp-1026: the prefill window's classify in C++ (layers/moe/formhp_pfcpp.py, FLLIPER_FORMHP_PF_CPP, default on);
        # the per-round stats block [L, 2 + 2E] it writes (read once at the round end)
        from flliper.srt.layers.moe import formhp_pfcpp as _pfcpp

        self.pf_cpp = _pfcpp.enabled()
        if self.pf_cpp:
            _pfcpp.prepare()  # a cached library loads now; a missing one builds in the background (never inside a window)
            from flliper.srt.layers.moe import formhp_collect_window as _colw

            _colw.prepare()   # nemochonk-1223 FORMHP-COLLECT-WINDOW: the same for its library
        self._pf_blob: Optional[torch.Tensor] = None
        self._pf_counts = _pass_end.Counts()
        # formhp-pfcpp-1026: FORMHP-PFPY (host-thread ms per Python section of a prefill round's MoE windows), default on
        self.pfpy = None
        if instruments:
            try:
                from flliper.srt.formhp_pfpy import host_pfpy_from_env

                self.pfpy = host_pfpy_from_env(rank=exchange.rank)
            except Exception:  # noqa: BLE001 -- an instrument never breaks construction
                self.pfpy = None
        # formhp-pfovl-1026 (formhp_pf_overlap.py): the open range-A window of a wavefront round whose early puts may still wait for a
        # slot (put from the collect loop of the window before it), the collect state of the window being collected, the instrument
        self._pfo_next: Optional[Any] = None
        self._pfo_flushing = False  # formhp-pfpipe-1027: a flush of the next window's early chunks is running (no nesting)
        self._pfo_coll: Optional[Tuple[int, int, int, int]] = None  # (round, layer, n_chunks, last collected chunk)
        self.pfovl = _pfo.overlap_clock_from_env(exchange.rank) if instruments else None
        self._pf_line = _pfline.line() if instruments else None      # qwen-uebertrag-1223 FORMHP-PFLINE
        # formhp-pdconc1b-lane-1029 (layers/moe/formhp_lane.py): ``lanes`` = the HostLanes this runtime is one lane of (None = one
        # lane, the path before); ``lane`` = "P" | "D"; ``lane_no_door`` = lane P never talks to the CPU door (R-L4)
        self.lanes: Optional[Any] = None
        self.lane: Optional[str] = None
        self.lane_no_door = False

    # -- state ---------------------------------------------------------------
    @property
    def round_no(self) -> int:
        return self._cursor.round

    @property
    def next_layer(self) -> int:
        """The boundary view other modules ask (swap cascade, KV-elastic, the publisher): with lanes (formhp-pdconc1b-lane-1029,
        R-L2) 0 only while NO lane has a round open; this runtime's own window code reads its cursor directly."""
        lanes = self.lanes
        if lanes is not None:
            return lanes.mid_round_layer()
        return self._cursor.next_layer

    def _lane_round_start(self, tick: Optional[Callable[[], None]]) -> None:
        """The round start of this runtime: the swap tick (if any), then -- with lanes -- the lane opens, both under the lanes'
        lock so no other lane starts a round inside the tick (formhp_lane R-L2 / R-L5). Without lanes: the tick, as before."""
        lanes = self.lanes
        if lanes is None:
            if tick is not None:
                tick()
            return
        with lanes.lock:
            if tick is not None:
                tick()
            lanes.begin(self.lane)

    def _lane_round_end(self) -> None:
        lanes = self.lanes
        if lanes is not None:
            lanes.end(self.lane)

    def layer_ordinal(self, layer_id: int) -> int:
        try:
            return self.layer_ids.index(int(layer_id))
        except ValueError:
            raise FormhpLayerOrderError(
                f"decoder layer {layer_id} is not one of the {len(self.layer_ids)} MoE layers "
                f"{self.layer_ids[:3]}..{self.layer_ids[-1]} this runtime windows."
            ) from None

    def _rec(self, kind, round_no, layer, chunk, seq, rows, n_chunks, peer) -> None:
        if self.trace is not None:
            self.trace.record(kind, round_no, layer, chunk, seq, rows, n_chunks, peer)

    # -- the window ----------------------------------------------------------
    def moe_forward(self, layer: int, h: torch.Tensor, ids: torch.Tensor,
                    weights: torch.Tensor, *,
                    shared_out: Optional[torch.Tensor] = None, pfo_split: Any = None) -> torch.Tensor:
        """One MoE layer window. ``layer`` is the MoE ORDINAL 0..L-1. ``pfo_split`` (formhp-pfovl-1026, formhp_pf_overlap.SplitWindow):
        this window's range A was opened by :meth:`open_split` (its sub-chunks put early); ``h`` etc. are A + B."""
        if int(h.shape[0]) == 0:
            return h  # no window on either side (see module docstring)
        if (layer == 0 and self._cursor.next_layer == 0 and (self.round_start is not None or self.lanes is not None)
                and not (pfo_split is not None and pfo_split.round_started)):
            self._lane_round_start(self.round_start)
        self._cursor.expect(layer, "FormhpHostRuntime")
        pfd = _pfdense_installed()
        tok = pfd.span_begin() if pfd is not None else None  # formhp-pfmoe-1028: FORMHP-PFDENSE moe.window
        try:
            out = self._window(layer, h, ids, weights, shared_out, pfo_split)
        except BaseException as exc:
            self._cursor.broken = exc
            raise
        if tok is not None:
            pfd.span_end(tok)
        self._cursor.advance()
        if self.lanes is not None and self._cursor.next_layer == 0:
            self._lane_round_end()
        return out

    _pf_walked = 0
    #: ds41-1227: the window running is one nobody reads (:func:`formhp_host_idle`): no sample of anything; and the layers of the running round that had one
    idle_window = False
    _pf_idle: Tuple[int, ...] = ()

    #: qwen-1225 (FORMHP-PEERCOLD-PASS): the split as it was built, whether the pass running goes without it, how often that turned and what the switch said when the log named it last, the cold stream's hook that
    #: belongs to it, and (map version, no expert in host RAM)
    _peer_cold: Optional[Any] = None
    _undealt = False
    _deal_turns, _deal_said = 0, ""
    _dealt_next_rows: Any = None
    _ram_empty: Tuple[Any, bool] = (None, False)

    @property
    def peer_cold(self) -> Optional[Any]:
        """The split of a prompt window's cold experts over the cards; None = there is none, or this pass goes without."""
        return None if self._undealt else self._peer_cold

    @peer_cold.setter
    def peer_cold(self, split: Optional[Any]) -> None:
        self._peer_cold = split

    def _deal_or_not(self, round_no: int) -> None:
        """FORMHP-PEERCOLD-PASS, at the first window of a pass, before its first request: does it deal cold experts to the partner cards over the board? Where the host's Marlin ring is shared with them it does
        not: a wide pass hands them those experts from the ring (the prefill relief), a narrow one takes them on this card, and the partner cards compute their pieces recorded. Nor does it while no expert at
        all lies in host RAM. The split costs even where none is cold: 48 stamps and as many reads of the routes, 11 to 14 ms a pass, and the 3080s' pieces run from Python as long as the board may hold a
        row for them (the Qwen, 25.12.2026)."""
        split = self._peer_cold
        deal = getattr(getattr(split, "share", None), "deal", None)
        if deal is None:
            return
        from flliper.srt.layers.moe import formhp_peer_cold as _fpc

        way = _fpc.pass_way()
        ring = getattr(self.pf_relief, "cpu_store", None) is not None
        off = way == "0" or (way == "auto" and (ring or self._nothing_in_ram()))
        if off == self._undealt:
            return
        deal(round_no, not off)
        self._undealt, self._deal_turns, cs = off, self._deal_turns + 1, self.cold_stream
        if hasattr(cs, "next_rows"):        # the stream's prefetch of the next layer: this card's part of the split, or what the relief leaves it (set where the relief opens its window)
            if off:
                self._dealt_next_rows, cs.next_rows = cs.next_rows, None
            else:
                cs.next_rows = self._dealt_next_rows
        if way != self._deal_said or self._deal_turns <= 4 or self._deal_turns % 64 == 0:       # (every turn of the switch; those of the map, which may come with every wide pass, now and then)
            self._deal_said = way
            logger.info("%s PASS from round %d on: %s (%s=%s; the Marlin ring %s shared with the partner cards, %s in host RAM; turn %d)", _fpc.MARK, round_no,
                        "no cold expert is dealt over the board, the partner cards' prompt pieces run recorded" if off else "a prompt window's cold experts are dealt over the board", _fpc.PASS_ENV, way,
                        "is" if ring else "is not", "no expert" if self._nothing_in_ram() else "experts", self._deal_turns)

    def _nothing_in_ram(self) -> bool:
        """No expert of any layer in the CPU stage, as a prompt's window sees the map (counted once a version of it; the map does not move inside a pass). A map that cannot say: False."""
        live = self.tier_map
        view = getattr(live, "prefill_view", None)
        tm = view() if callable(view) else live
        v = getattr(tm, "version", None)
        if tm is not live or v is None:     # (a V100 outside the prompt passes: its experts are the CPU stage's there)
            return False
        if self._ram_empty[0] != v:
            self._ram_empty = (v, not bool((tm.host_tables()[0].numpy() == TIER_CPU).any()))
        return self._ram_empty[1]

    def _window(self, layer, h, ids, weights, shared_out, pfo_split=None):
        """formhp-v100-1106 S5e (released): a PREFILL window classifies with the tier map's prefill view -- the
        x4 V100's unmirrored experts on the CPU path (their prefill copies), its mirrored ones on the x16, the x4 itself takes no
        prefill rows; a decode window keeps the live map (tier 5 = seat 3). The v2 host: ``prefill_view()`` IS the live map.
        The swap is of this runtime's attribute for the window's duration: a host with V100 seats runs one lane (lane_d=0)."""
        live = self.tier_map
        pv = getattr(live, "prefill_view", None)
        view = pv() if callable(pv) else live
        if view is live:
            return self._window_body(layer, h, ids, weights, shared_out, pfo_split)
        g = self.exchange.geometry
        T = int(h.shape[0])
        if not g.is_prefill_window(T, plan_chunks(T, g.prefill_sub_chunk_rows).n_chunks):
            return self._window_body(layer, h, ids, weights, shared_out, pfo_split)
        self.tier_map = view
        try:
            return self._window_body(layer, h, ids, weights, shared_out, pfo_split)
        finally:
            self.tier_map = live

    def _host_ram_share(self, layer: int) -> bool:
        """nemochonk-1222: can a lookup of MoE layer ``layer`` go to host RAM in THIS pass? Asked of the table the pass classifies its lookups with (its host
        mirror, no device read; a swap or a lease that moved an expert there is in it from the next pass on); a table that cannot say counts as yes.
        The round's end holds the card's own count against it (_flush_prefill_round). FLLIPER_FORMHP_PF_RAM_ASK=0 = nobody is asked, every window as
        before (also in the runtime switch file).

        qwen-1224: the cold stream's rows are no witness any more (2 = they are, as from 22. to 24.12.). They were asked as well, and on the Qwen every
        layer has some 110 of them for the copies of experts a prompt may borrow the rows of (RESERVE): the answer was yes for all 48 layers of every
        pass, the host stood once a layer until the card had caught up -- 24 to 114 ms in a pass of 500 to 2 300 rows in which not one expert came from
        host RAM (start 16g2, 24.12.2026: cold_experts=0, cpusplit_ms=55.5). A wide pass streams the table's rows and nobody else's since ever."""
        ask = os.environ.get("FLLIPER_FORMHP_PF_RAM_ASK", "1").strip()
        if ask == "0":
            return True
        try:
            if self.tier_map.live_cpu_rows(layer):
                return True
            return ask == "2" and len(self.cold_stream.arenas.get(layer, ()) or ()) > 0
        except Exception:  # noqa: BLE001 -- no mirror / no arenas to ask (another tier map, a stand-in stream)
            return True

    def _small_pass_quiet(self, T: int) -> bool:
        """nemochonk-1222 (v100, short passes): does this round run without the instruments that ONLY watch -- the card stamps at five seams a window
        (FORMHP-PFCARD, 2.75 ms a pass by its own count), the tier line (FORMHP-PFTIER), the census of every thread in the section clock's line? A pass of a
        few hundred rows is bound by this thread: what they cost, the first token waits. Every :data:`SMALL_PASS_EVERY`-th such pass carries them, the
        first of the boot too; wider passes always. Whatever a decision is made from runs in EVERY pass: the heat counts of the placer,
        FORMHP-PREFILLCLOCK (chunk price, room balance), the section clock (formhp_class_cost prices the partner cards from its rounds)."""
        if T <= self.cpu_tier.max_rows or T > SMALL_PASS_ROWS:
            return False
        n = self._pf_small_n = getattr(self, "_pf_small_n", -1) + 1
        return n % small_pass_every() != 0

    def _refuse_window(self, T: int, n_chunks: int) -> None:
        """formhp-pfrefuse-1110 S4 (the NET, host side): the geometry's named refusal of this pass's window BEFORE the round's first request is
        put (layer 0: every layer of a pass has the same T and chunk plan). Raises :class:`FormhpWindowRefused` (a ``HostMoEExchangeError``);
        nothing was sent, so the peers' memop node is never parked on an over-budget window. WHO CATCHES IT: ``moe_forward``'s
        ``except BaseException`` marks the cursor broken (the pass cannot go on) and re-raises, the forward fails BY NAME (one ERROR line
        ``FORMHP-WINDOW-REFUSED key=.. rows=.. n_chunks=..``) instead of a peer hang. In normal operation it never fires: the boot check
        FORMHP-WINDOW-BUDGET bounds ``--chunked-prefill-size``; it is the guard for chunking off / a mixed pass beyond the plan. A
        request-level rejection at ADMISSION (the scheduler's max_req_input_len) is the follow-up, not part of this seam."""
        ex = self.exchange
        check = getattr(ex, "check_window", None)
        if check is not None:
            check(int(T), int(n_chunks), seat_prefill=bool(_window_peers(ex, T, n_chunks)))

    def _window_body(self, layer, h, ids, weights, shared_out, pfo_split=None):
        ex = self.exchange
        g = ex.geometry
        T, H = int(h.shape[0]), g.hidden_size
        round_no = self._cursor.round
        L = g.layers_per_round
        self.pass_reckoned()
        if layer == 0 and pfo_split is None:
            self._deal_or_not(round_no)         # (a pass whose range A opened the window: it asked there)
        if layer == 0 and self.collector is not None:
            self.collector.start_round(round_no)
            # formhp-pbmin-1104: a prefill pass's cold lookups are no decode round's (note_round_cold); review S2: a small prefill on lane P (no door)
            # has no door waits either -- marked too
            if T > self.cpu_tier.max_rows or (self.lane_no_door and T > 1):
                _mp = getattr(self.collector, "mark_prefill", None)
                if _mp is not None:
                    _mp()
        if T <= self.cpu_tier.max_rows:
            _pendfree.poll_if_queued()  # formhp-pendfree-1104: the last prefill window's payload back to its pool (nothing queued: free)
        # ds41-1227: the rows of all the pass's windows. A rate per row and layer divides by them: a model whose upper blocks skip rows (deepseek_v41.V41Text.spared) walks half of rows x layers, and
        # every card's own experts looked twice as cheap
        self._pf_walked = T + (self._pf_walked if layer else 0)
        self._pf_idle = (self._pf_idle if layer else ()) + ((int(layer),) if self.idle_window else ())
        if T > self.cpu_tier.max_rows:  # formhp-paket-b-1104 FORMHP-PF-LAYERMEM: the allocator's host counters at each MoE window entry (no sync)
            _pendfree.window_entry(int(layer))  # formhp-pendfree-1104: reclaim the put payloads the put streams passed (query, no wait)
            try:
                from flliper.srt import formhp_pf_layermem as _plm

                _plm.note_layer(torch.cuda, round_no, int(layer), int(T), layers=int(L))  # formhp-statsus-1104: 3 stats reads per sampled pass
            except Exception:  # noqa: BLE001 -- an instrument never breaks the forward
                pass
        _hyb = getattr(self.peer_cold, "hyb", None) if self.peer_cold is not None else None
        if _hyb is not None and ids.dim() == 2:
            _hyb.top_k = int(ids.shape[1])  # formhp-prefill-1027: the expected rows per expert use the router's k
        seq = seq_of(round_no, layer, L)
        clk = self.hostclock
        if clk is not None and layer == 0:
            clk.begin_window(round_no, T, h)
        # formhp-pfcpp-1026: FORMHP-PFPY, the same windows as the prefill clock (T beyond the door's rows). formhp-h4-order-1109: it BEGINS FIRST -- its
        # RoundGil begin reads /proc/self/task/*/schedstat of every Python thread (0.3-0.8 ms), and after ``pclk.begin_window`` that read sat inside
        # PREFILLCLOCK's wall, which note_prefill_round feeds into the chunk fit / room balance / bundle hold (the fixed ms a). Order only.
        if layer == 0:
            self._pf_quiet_round = round_no if self._small_pass_quiet(T) else -1
        quiet = self._pf_quiet_round == round_no
        pf = self.pfpy if (self.pfpy is not None and T > self.cpu_tier.max_rows) else None
        if pf is not None and layer == 0:
            pf.begin(round_no, T, census=not quiet)
            ex.pfpy = pf
        elif pf is not None and not pf.active:
            pf = None
        elif pf is None and layer == 0:
            ex.pfpy = None  # a decode round: the exchange times nothing
        # formhp-prefill-1026: the prefill instrument runs for windows the door cannot carry (T > its rows)
        pclk = self.prefillclock if (self.prefillclock is not None and T > self.cpu_tier.max_rows) else None
        if pclk is not None and layer == 0:
            pclk.begin_window(round_no, T, h)
            if pfo_split is None:
                self._settle_way(T)         # (a piece in ranges: its first range did, in front of the first share)
            try:  # formhp-attnstage-1103: the staged-extend figures of this round only
                from flliper.srt import formhp_kvstream as _kvs0

                _kvs0.take_attn_stage(emit=False)  # review F4: discard only, no feature-effect observation
                from flliper.srt import formhp_qsacard as _qsac0

                _qsac0.discard()  # formhp-qsacard-1110: the indexer's event pairs of this round only
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        elif pclk is not None and not pclk.active:
            pclk = None  # a round that did not start at layer 0 under the clock (instrument switched mid-round)
        if T > self.cpu_tier.max_rows:
            self._keep_dealt(layer, seq, T, pfo_split)
        if pclk is not None:
            pclk.window_start()
        if pf is not None:
            pf.window_start()
        _pc = time.perf_counter
        t_ph = _pc()
        t_pf = t_ph
        t_py = t_ph
        # formhp-prefill2-1026: a prefill window that streams its cold experts needs no host-side cold count, range verdict or
        # router ids in the window: they stay on the card and are read ONCE at the round end (``_flush_prefill_round``), so the
        # host never waits here for the layer's dense compute and keeps the card fed (was ~160 ms per 4096 chunk on formb20).
        nosync = (self.cold_stream is not None and T > self.cpu_tier.max_rows and self.prefill_nosync
                  and (self.observe is None or hasattr(self.observe, "counts")))
        if layer == 0:
            self._prefill_deferred = []
        # formhp-pfcpp-1026: such a window's wire conversion + classify + both tier inputs (+ the heat counts) in ONE C++ call
        # (formhp_pfcpp.host_classify): the Python chain was ~20 tensor ops and its CUDA bincount read max() per layer (a sync per
        # window). None = the Python chain below (switched off / unavailable: named once).
        _ls = 0.0
        if T > self.cpu_tier.max_rows and layer > 0:
            # nemochonk-1223 FORMHP-COLLECT-WINDOW: a round whose answers are queued as whole windows waits for no partner while it queues; here, before this window's request rows are made, it
            # waits until the window before is answered (nothing to wait for in any other round)
            _lead, _pump = getattr(ex, "collect_window_lead", None), getattr(self.cold_stream, "pump", None)
            # its spare time goes where the spins of the old way put it: into the refill of the cold stream's ring
            _ls = _lead(round_no, layer, None if _pump is None else (lambda: _pump(capped=True))) if _lead is not None else 0.0
            if _ls > 0.0:
                if pf is not None:
                    pf.add("coll_spin", _ls * 1000.0)
                    t_py += _ls
                if pclk is not None:
                    pclk.add("collect", _ls * 1000.0)
                    t_pf += _ls
                t_ph += _ls
        fused = self._pf_host_classify(layer, ids, weights) if (nosync and self.pf_cpp) else None
        if fused is not None:
            h_wire = h.to(ex.dtype).contiguous()
            ids32, w32, f_host_slots, f_host_w, f_cpu_slots, f_cpu_w = fused
            if pf is not None:
                pf.note_cpp("classify")
        else:
            h_wire = h.to(ex.dtype).contiguous()
            ids32 = ids.to(torch.int32).contiguous()
            w32 = weights.to(torch.float32).contiguous()
        if pf is not None:
            t1 = _pc()
            pf.add("wire" if fused is None else "classify", (t1 - t_py) * 1000.0)
            t_py = t1
        if fused is not None:
            cls, n_cold_dev, bad_dev, counts_dev = None, _PfRow(layer), None, None
            n_cold = -1  # unknown on the host until the round end
        elif nosync:
            cls, n_cold_dev, bad_dev = self._classify_device(layer, ids32)
            counts_dev = None
            if self.observe is not None:
                E = self.tier_map.num_experts
                # formhp-pfbw-1026: NOT torch.bincount -- on CUDA it reads min and max to the host (ATen
                # native/cuda/SummaryOps.cu _bincount_cuda_template: ``self_min.cpu()`` + ``self_max.item()``), two syncs per
                # window that made this "no-sync" path wait for the card's dense layers in every window (formb46: classify_ms
                # 420-480 of a 9920-row chunk). The same integer counts by an index_add, no read.
                flat_ids = ids32.reshape(-1).long().clamp(0, E - 1)
                counts_dev = torch.zeros(E, dtype=torch.int64, device=flat_ids.device)
                counts_dev.index_add_(0, flat_ids, torch.ones_like(flat_ids))
            n_cold = -1  # unknown on the host until the round end
        else:
            n_cold, cls, ids_host = self._classify_fused(layer, ids32, want_ids=self.observe is not None)
            if self.observe is not None and not self.idle_window:
                # the ids came over in the window's one fused read: the heat observer does not read them again
                if T > self.cpu_tier.max_rows:
                    # formhp-kvback-1030 Hebel 2: a window wider than the decode door is a prefill window
                    _observe_prefill(self.observe, layer, ids=ids_host)
                else:
                    self.observe(layer, ids_host)
        plan = plan_chunks(T, g.prefill_sub_chunk_rows)
        if layer == 0 and g.is_prefill_window(T, plan.n_chunks):
            begins = getattr(self.cold_stream, "pass_begins", None)      # (switches of the streamed experts: read here, for the whole pass; a decode round beside a prompt that is being read turns nothing)
            if begins is not None:
                begins()
        if layer == 0 and pfo_split is None:
            self._refuse_window(T, plan.n_chunks)   # formhp-pfrefuse-1110 S4: the net, before the round's first put (range A's was checked in open_split)
        if pfo_split is not None and tuple(pfo_split.plan.counts) != tuple(plan.counts):
            raise FormhpForwardError(f"{_PFO_MARK}: window {layer} has {T} rows, range A opened it for {pfo_split.T}")
        tl = _tally.window(True, ex.rank, round_no, layer, T, plan.n_chunks) if g.is_prefill_window(T, plan.n_chunks) else None      # FORMHP-PASS-TALLY
        if tl is not None:
            for _own, _nm, _wh in ((self.cold_stream, "tier_fn", "cold"), (self.pf_relief, "tier_fn", "relief"), (self, "cold_wave", "cold")) if layer == 0 else ():
                _tally.watch(_own, _nm, _wh)
            tl.open(layer, 0, h_wire, ids32, w32)
            tl.note("shared", shared_out)
        if pf is not None:
            t1 = _pc()
            pf.add("classify", (t1 - t_py) * 1000.0)
            t_py = t1
        if clk is not None:
            clk.note_sync()
            t1 = _pc()
            clk.add("classify", (t1 - t_ph) * 1000.0)
            t_ph = t1
        if pclk is not None:
            t1 = _pc()
            pclk.add("classify", (t1 - t_pf) * 1000.0)
            t_pf = t1

        # ---- CPU tier / cold path -------------------------------------------
        if layer == 0 and self.pf_relief is not None and not (pfo_split is not None and pfo_split.early):
            # q14: before the round's first request (range A asked for its own) -- and before anything of the routes is read back for the split with the CPU: a pass whose experts of host RAM the partner cards
            # compute (FORMHP-PFRELIEF-COLD) needs none of it
            _streams = (n_cold > 0 or nosync) and (T > self.cpu_tier.max_rows or self.lane_no_door) and self.cold_stream is not None and self.peer_cold is None
            self._pf_sit_out(round_no, layer, T, plan.n_chunks, bool(_streams and T >= int(getattr(self.cold_stream, "stream_all_min", 1 << 30))), wave=False, cold_may=bool(_streams))
        given = self._cold_given == round_no
        overflow = n_cold > self.overflow_threshold  # nosync: decided at the round end (n_cold == -1 here)
        if overflow:
            self.overflow_events += 1
            # formhp-legacy-1026: one warning per overflowing LAYER per round sat in the MoE window (formb11: 4108 lines
            # in 11 min); FORMHP-ROUND carries overflow=N overflow_layers=... for every round. Sampled: the first event
            # and every OVERFLOW_LOG_EVERY-th after, with the running count.
            if overflow_log_due(self.overflow_events):
                logger.warning(
                    "FORMHP-OVERFLOW round=%d layer=%d unique_cold=%d threshold=%d events=%d (sampled 1/%d; per round: "
                    "FORMHP-ROUND overflow=)",
                    round_no, layer, n_cold, self.overflow_threshold, self.overflow_events, OVERFLOW_LOG_EVERY,
                )
        if pf is not None:
            t_py = _pc()
        cpu_slots, cpu_w = (f_cpu_slots, f_cpu_w) if fused is not None else tier_inputs(cls, TIER_CPU, w32)
        if pf is not None:
            t1 = _pc()
            pf.add("tiers", (t1 - t_py) * 1000.0)
            t_py = t1
        # formhp-prefill3-1026 (formb43: a 57-token prefill streamed ~19 whole experts per layer for ~3 rows each, 552 ms): in a
        # ROUTED prefill window (below the stream-all threshold: it reads its routed rows anyway) the cold experts whose measured
        # CPU cost is below their stream cost go to the CPU part (computed on this thread while the cards work), the rest stream
        cpu_light = lvw = None
        self._pf_routed_counts = self._lv_win = None  # formhp-pfpy-1028: set by this window's CPU split (the streamed rows' counts, on the host)
        # formhp-copyahead-1103 (P3): before this window's host sync (the CPU split's / the peer assign's one read) -- the comparison of
        # this window's REAL top-k with the estimate made for it, and the estimate of layer + 1 (router of L+1 on the MoE input of L,
        # Basalt prefill.cpp 2063-2073); device work + non-blocking copies, read after the collect without a wait (instrument only)
        ca = self.copy_ahead if T > self.cpu_tier.max_rows else None  # decode windows never reach it (no per-window cost there)
        ram = self._host_ram_share(layer) if T > self.cpu_tier.max_rows else True
        if pclk is not None and self.cold_stream is not None:       # ds41-1227 (formhp_stream_learn): the way this window goes; one without experts of host RAM, or whose partner cards compute them, tells nothing
            _wave = pfo_split is not None and pfo_split.early and not pfo_split.join_reason
            pclk.window_way(T, None if not ram or given or self.idle_window else "wave" if _wave else "stream_all" if T >= int(getattr(self.cold_stream, "stream_all_min", 1 << 30)) else "routed")
        # nemochonk-1222: neither this layer nor the next has an expert in host RAM -- no copy to be ahead of, no estimate (1.7 ms a pass); the round's end
        # (release, take_round) as ever
        ca_due = (ram or (layer + 1 < L and self._host_ram_share(layer + 1))) and (ca is None or self._level_ahead(round_no, T))
        h_est = h
        if ca is not None and ca_due:
            # nemochonk-1219 (e15): a model that routes itself handed the rows its routers read (formhp_host_routed route_rows) --
            # the estimator runs the next block's router on THOSE; a row count that is not this window's (a joined window) = no estimate
            _rr = window_route_rows()
            if _rr is not None:
                if int(_rr.shape[0]) == T:
                    h_est = _rr
                else:
                    ca = None
        ca_on = ca is not None and ca_due and ca.begin_window(layer, h_est, ids, T, L, self.cpu_tier.max_rows, split=pfo_split is not None,
                                                   round_no=round_no)
        # nemochonk-1222 (v100, short passes): ... and only where an expert of the layer lies in host RAM (_host_ram_share) -- the split's one read holds this
        # thread until the card has caught up, in every window of a pass of 33 to stream_all_min - 1 rows (c9, every expert on a card: 5 ms a pass on an
        # empty context, 15 at 59k, 32-36 at 155k tokens; a wider pass, which never splits, 0.2)
        if (ram and self.cpu_split is not None and T > self.cpu_tier.max_rows and self.cold_stream is not None
                and T < int(getattr(self.cold_stream, "stream_all_min", 1 << 30)) and not given):
            _erl = pfo_split.rlf if (pfo_split is not None and pfo_split.early) else None
            if _erl is not None:   # q9: the threshold rose behind range A's back -- the lookups the partner cards were given are nobody else's
                cpu_slots, cpu_w = _erl.host_cold_inputs(cpu_slots, cpu_w)
            self._lv_ctx = (round_no, pclk, pf)
            cpu_slots, cpu_w, cpu_light = self._cpu_split_window(layer, T, h_wire, cpu_slots, cpu_w)
            lvw, self._lv_ctx = self._lv_win, None   # nemochonk-422b-1225 FORMHP-PFLEVEL: this window's split was made in one step (None: the rules of before)
        if pf is not None:
            t1 = _pc()
            pf.add("cpusplit", (t1 - t_py) * 1000.0)
            t_py = t1
        use_door = T <= self.cpu_tier.max_rows and not self.lane_no_door  # formhp-pdconc1b-lane-1029 R-L4: lane P has no door
        # formhp-cpucold-1026: an overflow window leaves the door only for a wave executor that takes the work OFF the CPU
        # (H2D to a card). When the wave executor is the CPU engine itself, the wave computed the same experts on the same
        # cores, synchronously, BEFORE the host tier and the peer puts (formb11: cold_wave 70 ms of a 410 ms window); the
        # door computes them while the host tier and the peers run (the Basalt overlap).
        overflow_wave = overflow and self.cold_wave is not None and not (
            self.overflow_stays_on_door and getattr(self.cold_wave, "runs_on_cpu", False))
        # formhp-prefill-1026: a window the door cannot carry streams its cold experts to this card (after the peer puts,
        # below); the CPU computes nothing for it. Decode-size overflow windows keep the door (unchanged).
        stream_cold = (n_cold > 0 or nosync) and not use_door and self.cold_stream is not None
        to_wave = n_cold > 0 and (not use_door or overflow_wave) and not stream_cold
        if to_wave and self.cold_wave is None:
            raise FormhpColdTierUnavailable(
                f"layer {layer} round {round_no}: {n_cold} cold experts for T={T} rows exceed the "
                f"door ({getattr(self.cpu_tier, 'max_rows', 0)} rows) and no cold-wave path is "
                "installed (WP9 prefill cold waves / expert-major overflow waves)."
            )
        ticket = None
        if use_door:
            if to_wave:  # keep the door's seq dense: an empty request
                sl, wt = torch.full_like(cpu_slots, -1), torch.zeros_like(cpu_w)
            else:
                sl, wt = cpu_slots, cpu_w
            ticket = self.cpu_tier.submit(round_no, layer, h_wire, sl, wt)
            self._rec("cpu_submit", round_no, layer, 0, seq + 1, T, 1, -1)
        elif getattr(self.cpu_tier, "dense", False) and not self.lane_no_door:
            # formhp-pdconc1b-lane-1029 R-L4: lane P sends no empty request -- the door counts lane-D rounds only (dense by themselves)
            # formhp-v-1025: a DENSE door (the C++ poller serves seq = last + 1 exactly and aborts a gap as a lost request) must
            # see EVERY window, in order -- also a prefill-size window whose cold lookups go to the wave path: an empty request.
            ticket = self.cpu_tier.submit_empty(round_no, layer)
            self._rec("cpu_submit", round_no, layer, 0, seq + 1, 0, 1, -1)
        if clk is not None:
            t1 = _pc()
            clk.add("door_submit", (t1 - t_ph) * 1000.0)
            t_ph = t1
        if pclk is not None:
            t1 = _pc()
            pclk.add("door_submit", (t1 - t_pf) * 1000.0)
            t_pf = t1
        cold_partial = None
        if to_wave:
            # the CPU tier's boundary: the AVX2 engine reads host memory (no-op on a CPU rank)
            cold_partial = self.cold_wave(layer, h_wire.cpu(), cpu_slots.cpu(), cpu_w.cpu())
            _check_partial(cold_partial, T, H, "cold_wave")
            if clk is not None:
                t1 = _pc()
                clk.add("cold_wave", (t1 - t_ph) * 1000.0)
                t_ph = t1
            if pclk is not None:
                t1 = _pc()
                pclk.add("cold_cpu", (t1 - t_pf) * 1000.0)
                pclk.note_cold("cpu", n_cold)
                t_pf = t1
        if pf is not None:
            t1 = _pc()
            pf.add("door", (t1 - t_py) * 1000.0)
            t_py = t1

        # ---- host tier + peers: pipelined sub-chunks ------------------------------
        if fused is not None:
            host_slots, host_w = f_host_slots, f_host_w        # (formhp-unmapfix-1030 READGUARD: in the same kernel, nemochonk-1225)
        else:
            from flliper.srt.layers.moe.formhp_window_prep import readguard_slots

            host_slots, host_w = readguard_slots(self.tier_map, layer, *tier_inputs(cls, TIER_HOST, w32))
        if pf is not None:
            t1 = _pc()
            pf.add("tiers", (t1 - t_py) * 1000.0)
            t_py = t1
        # formhp-q: on the window's device -- the host-tier partials and the BAR-mapped peer inbox are CUDA
        # tensors on a rank (a CPU accumulator made every add a cross-device op; CPU tests are unchanged).
        total = torch.empty((T, H), dtype=torch.float32, device=h.device)
        depth = g.buffer_depth
        # formhp-pfrelief-1121 step 3: the window's CPU-tier experts may go to the partner cards too when the host's cold stream serves it in its stream-all form (no
        # door, no CPU split, no peer cold share): then the stream gets its rows by name and the routes stay an exact partition
        _cs = self.cold_stream
        # (FORMHP-PFRELIEF-COLD: ... or when the pass gave them away at its first window: the stream then loads what is left, on demand, in the buffers of a routed window)
        _cpu_ok = bool(stream_cold and self.peer_cold is None and cpu_light is None and _cs is not None
                       and (given or T >= int(getattr(_cs, "stream_all_min", 1 << 30))))
        # formhp-v100-1106 S5c (released by the neighbour seat): a PREFILL window goes to the prefill seats only (the x4 V100 takes
        # none: PeerCard.prefill); the collect of such a window waits for them only (FormhpExchangeV2.collect_chunk). v2: every peer.
        peers = _window_peers(ex, T, plan.n_chunks)
        bounds = list(plan)
        placed = pfo_split.placed if pfo_split is not None else 0  # formhp-pfovl-1026: range A's sub-chunks went out early
        wait0 = ex.stats["waited_s"]
        # formhp-rtsplit-1106 FORMHP-RTSPLIT: the host's stamps of this window (put / collect), joined with the peers' on the side thread
        rts = self._rts_host(self.peer_cold) if (plan.n_chunks > 0 and g.is_prefill_window(T, plan.n_chunks)) else None   # review 86-1: a prefill window only (as pc_on and the peer)
        rts_seat = {p: g.seat_of(p) for p in peers} if rts is not None else {}
        rts_c = [0, 0, 0.0, 0.0]  # collect begin ns, end ns, spin ms, read ms
        # formhp-pfcard-1106 FORMHP-PFCARD (L4): five card-timeline seams in this window (prep | tier | cpu | collect | join | tail), small passes only
        cs_r = _pfcard.recorder() if (pclk is not None and getattr(pclk, "cuda", False) and plan.n_chunks > 0) else None
        # qwen-uebertrag-1223 FORMHP-PFLINE: one layer of a wide pass step by step on the card's clock (one pass in twelve; nothing otherwise)
        _ln = getattr(self, "_pf_line", None) if (T > self.cpu_tier.max_rows and plan.n_chunks > 0 and not quiet) else None
        if _ln is not None and layer == 0:
            _bs = pfo_split.wf.bounds if pfo_split is not None else (0, T)
            _ln.begin(round_no, T, "/".join(str(b - a) for a, b in zip(_bs[:-1], _bs[1:])))
        _mk = _ln.mark if (_ln is not None and _ln.on) else None
        if _mk is not None:
            _mk(layer, "in")
        cs_w = cs_r.window() if (cs_r is not None and T <= cs_r.small and not quiet) else None
        light_wait_ms = 0.0

        # formhp-prefill2-1026: a prefill window's request puts (payload + flag, one ordered stream) go on their OWN stream,
        # behind an event recorded once the wire rows exist: a put of chunk k >= depth is issued after collect(k - depth), and
        # on the compute stream it queued behind the host tier and the whole cold stream -- the peers sat idle for that long.
        # formhp-pfbal-1026: one put stream PER PEER (FLLIPER_FORMHP_PER_PEER_PUT_STREAMS): a 3080's next request is never queued
        # behind the other 3080's put of the same chunk (the copies are ordered per stream)
        put_on = T > self.cpu_tier.max_rows and plan.n_chunks > 0
        # formhp-pfrelief-1121 FORMHP-PFRELIEF: the relieved seats' payloads of this window (their relieved lookups masked) and the relieved experts' records on
        # their way to this card -- BEFORE the rows_ready event below, so the put streams read finished tensors. A one-chunk window and a decode window are not
        # relieved. A failure here is harmless (nothing was masked yet): named, the seats compute.
        # qwen-uebertrag-1223 (q9): of a wavefront the relieved window is open since range A came by (:meth:`_pfo_relief_open`), range A's rows went out masked:
        # here come the rows of the whole window, for the sub-chunks that did not go early.
        rlf = None
        _rl = self.pf_relief
        if _rl is not None and put_on:
            if pfo_split is not None and pfo_split.early:
                rlf = pfo_split.rlf
                if rlf is not None:
                    _rl.fill(rlf, ids32, w32)
            else:
                if _cpu_ok and getattr(_rl, "cpu_store", None) is not None and getattr(_cs, "next_rows", False) is None:
                    _cs.next_rows = _rl.next_cpu_rows     # the stream's prefetch of layer + 1 queues the host's share only
                try:
                    rlf = _rl.open(round_no, layer, plan.n_chunks, ids32, w32, peers, cpu_ok=_cpu_ok)
                except Exception as exc:  # noqa: BLE001 -- named fall-back: this window as before
                    self._pf_relief_kept(round_no, layer, exc)
                    rlf = None
                    _rl.note_open_failure(layer, exc)
            if rlf is not None:       # FORMHP-PF-OWN: some of this card's own experts are the partner cards' in this window
                host_slots, host_w = rlf.host_own_inputs(host_slots, host_w)
        put_streams = {p: self._put_stream_for(h, p) for p in peers} if put_on else {}
        if put_streams and any(st is None for st in put_streams.values()):
            put_streams = {}
        # nemochonk-1223 FORMHP-COLLECT-WINDOW: the round queues its answers with its requests -- then every request of this window goes out below, before this card's own experts, and none of them
        # waits on this thread: a request into a used slot is behind the event of the link that shows this seat has read the slot
        whole = put_on and self._collect_whole(round_no, plan, h.device)
        # nemochonk-1224 FORMHP-SEND-WINDOW: the requests this thread does not have to wait for leave in one call (the first ``depth``, all of them where ``whole``); None = one by one
        snd = self._send_window(round_no, plan, h.device, put_streams) if put_on else None
        if layer == L - 1 and fused is not None and _pass_end.on():
            # qwen-1226 (FORMHP-PASS-END): with this window classified the pass is counted; the counts go over beside the compute stream, and the host works through them before the last answers are in
            _tm = self.tier_map
            self._pf_counts.send(round_no, (self._pf_blob, _tm.tier_of, _tm.slot_of, _tm.cpu_row), put_streams[peers[0]] if put_streams else None)
        pend_tk = rows_ready = None
        rows_open = [False]
        if put_streams:
            rows_ready = torch.cuda.Event()
            rows_ready.record(torch.cuda.current_stream(h.device))
            # formhp-pendfree-1104: held until the put streams pass this window's release point (after its last put) -- record_stream
            # frees are parked for the whole pass while the pass pool routes (torch < 2.13): 230bq 0.376 MiB/row pending
            _held, _by = (h_wire, ids32, w32), set(put_streams.values())
            if snd is not None:
                _held, _by = (*_held, *(t for iw in (rlf.wire.values() if rlf is not None else ()) for t in iw)), _by | set(snd.streams.values())
            pend_tk = _hold_put_payload(_held, _by, T)

        def _open_rows() -> None:
            """For the requests that leave one by one: the put streams stand behind the rows, and of a compact seat's sub-chunks that are left the rows are found."""
            rows_open[0] = True
            if not put_streams:
                return
            for st in set(put_streams.values()):
                st.wait_event(rows_ready)
            k = min(placed_by.values(), default=placed)
            if k < plan.n_chunks:
                _s0 = int(bounds[k][0])
                self._seat_rows_open(peers, put_streams, round_no, layer, k, plan.n_chunks, lambda p: (rlf.wire.get(p, (ids32, w32)) if rlf is not None else (ids32, w32))[0][_s0:])

        _PUT_SUB = ("put_credit", "put_pack", "put_xfer", "put_flag")

        # formhp-pfbal-1026 (R2): requests are placed PER PEER. The blocking ``place_until`` keeps the old order (chunk by chunk,
        # both peers); ``place_ready`` (eager, FLLIPER_FORMHP_EAGER_PUTS) puts every chunk whose slot that peer has already
        # freed -- proven by ITS partial of chunk - depth having arrived -- without waiting for the host's collect of it. It
        # runs while the host spins in a collect (``ex.idle``), so a 3080 finds its next request ready instead of waiting
        # for the host's read + add + Python of an earlier chunk (formb52: the 3080s waited 1711 ms a round for requests).
        placed_by = {p: placed for p in peers}  # formhp-pfovl-1026: range A's early chunks went to both peers
        putting = [False]  # a put is in progress (its credit spin calls the idle work): no nested put from there
        if snd is None:
            _open_rows()

        def _put_range(k1: int) -> None:
            """nemochonk-1224: the sub-chunks from ``placed`` to ``k1`` (excluded) to every peer, one call."""
            nonlocal placed
            k0 = placed
            s0, e = bounds[k0][0], bounds[k1 - 1][0] + bounds[k1 - 1][1]
            if rts is not None and k0 == 0:
                for peer in peers:
                    rts.put_begin(round_no, layer, rts_seat[peer])

            def rows_of(peer: int) -> Tuple[torch.Tensor, torch.Tensor]:
                ids_p, w_p = rlf.wire.get(peer, (ids32, w32)) if rlf is not None else (ids32, w32)
                return ids_p[s0:e], w_p[s0:e]

            snd.put(round_no, layer, peers, k0, k1, plan.n_chunks, h_wire[s0:e], rows_of, rows_ready)
            if rts is not None and k0 == 0:
                for peer in peers:
                    rts.put_end(round_no, layer, rts_seat[peer])
            for peer in peers:
                for k in range(k0, k1) if self.trace is not None else ():
                    self._rec("put_request", round_no, layer, k, seq, bounds[k][1], plan.n_chunks, peer)
                placed_by[peer] = k1
            placed = k1

        def _put_one(peer: int, credit_known: bool = False) -> None:
            if not rows_open[0]:
                _open_rows()
            k = placed_by[peer]
            s, c = bounds[k]
            putting[0] = True
            if rts is not None and k == 0:
                rts.put_begin(round_no, layer, rts_seat[peer])
            try:
                # formhp-pfrelief-1121: a relieved seat's payload carries its relieved lookups masked (weight 0, a host-tier id)
                ids_p, w_p = rlf.wire.get(peer, (ids32, w32)) if rlf is not None else (ids32, w32)
                with (torch.cuda.stream(put_streams[peer]) if put_streams else contextlib.nullcontext()):
                    if whole and k >= depth:
                        ex.dc_order_after_read(peer, round_no, layer, k - depth)
                        credit_known = True
                    ex.place_request_chunk(peer, h_wire[s : s + c], ids_p[s : s + c], w_p[s : s + c], round_no, layer, k,
                                           plan.n_chunks, deadline_s=self.deadline_s, credit_known=credit_known)
                    _pfline.side(layer, f"sent{k}>{g.seat_of(peer)}")
            finally:
                putting[0] = False
            if rts is not None and k == 0:
                rts.put_end(round_no, layer, rts_seat[peer])
            self._rec("put_request", round_no, layer, k, seq, c, plan.n_chunks, peer)
            placed_by[peer] = k + 1

        def place_ready() -> None:
            if putting[0]:
                return
            for peer in peers:
                while placed_by[peer] < plan.n_chunks and ex.put_ready(peer, round_no, layer, placed_by[peer]):
                    _put_one(peer, credit_known=True)  # its partial of chunk - depth arrived: it read that request
                    self.eager_puts += 1

        def place_until(upto: int) -> None:
            nonlocal placed
            t_put = _pc() if (clk is not None or pclk is not None or pf is not None) else 0.0
            sub0 = sum(pf.ms[k] for k in _PUT_SUB) if pf is not None else 0.0
            upto = min(upto, plan.n_chunks)
            if snd is not None and placed < (upto if whole else min(upto, depth)):
                _q0 = pf.ms["coll_other"] if pf is not None else 0.0
                _put_range(upto if whole else min(upto, depth))
                sub0 += (_q0 - pf.ms["coll_other"]) if pf is not None else 0.0       # (the answers queued on the way are the collect's time, not "put_other")
            while placed < upto:
                for peer in peers:
                    if placed_by[peer] <= placed:
                        _put_one(peer)
                placed += 1
            if clk is not None:
                clk.add("put", (_pc() - t_put) * 1000.0)
            if pclk is not None:
                pclk.add("put", (_pc() - t_put) * 1000.0)
            if pf is not None:
                pf.add("put_other", (_pc() - t_put) * 1000.0 - (sum(pf.ms[k] for k in _PUT_SUB) - sub0))

        # formhp-peercold-1026: the owners of this window's cold rows go on the board BEFORE the first request (the peers read them
        # after it arrived); every prefill-size window is stamped, also one whose cold lookups stay on the door / CPU wave
        pc = self.peer_cold
        pc_on = pc is not None and g.is_prefill_window(T, plan.n_chunks)
        host_rows = None
        if pf is not None:
            t1 = _pc()
            pf.add("putsetup", (t1 - t_py) * 1000.0)
            t_py = t1
        if pc_on and pfo_split is not None and pfo_split.assigned:
            host_rows = pfo_split.host_rows  # formhp-pfovl-1026: stamped by range A before its early requests
        elif pc_on:
            t_as = _pc() if pclk is not None else 0.0
            self._pfo_bal_overlap(None)  # formhp-pfovl-1026: no dense of another range inside this window
            arena = getattr(self.cold_stream, "arenas", {}).get(layer, []) if stream_cold else []
            _rc = self._pf_routed_counts
            # formhp-pfpy-1028: the CPU split's host counts of this window when it ran (no second device read); other assign
            # implementations (doubles) keep their signature
            _kw = {"counts_host": _rc[1]} if (_rc is not None and _rc[0] == layer) else {}
            host_rows = pc.assign(layer, seq, cpu_slots, arena, T, stream=stream_cold, n_cold=n_cold, **_kw)
            if pclk is not None:
                pclk.add_host("assign", (_pc() - t_as) * 1000.0)
        if pf is not None:
            t1 = _pc()
            pf.add("assign", (t1 - t_py) * 1000.0)
            t_py = t1
        # ds41-1228 FORMHP-ROUTED-RING: the first of this card's experts of host RAM set out in front of the requests and of its own experts, when the CPU's part and the partner cards' copies do
        routed = pc_on and stream_cold and bool(host_rows) and self.cpu_tier.max_rows < T < int(getattr(self.cold_stream, "stream_all_min", 1 << 30))
        if routed:
            self._routed_ahead(round_no, layer, pf, host_rows, T)
        # formhp-pfbal-1026: a split prefill window is marked on the host card (start / own MoE work queued / last partial added):
        # the round trip of the 3080s' partials is measured there and priced by the next round's split (FORMHP-PFBAL)
        # formhp-prefill-1027 FORMHP-PFHYB: the live cold rows the stream-all split left in host RAM -- their lookups go to the CPU
        # engine; the device->host copy of the window's slots + rows is queued now on a side stream behind the router, the
        # compute stream keeps its queue (host tier, cold stream) and the CPU part runs below while the cards work
        hyb_io = None
        hyb_drop: List[int] = []
        hyb_ahead = rlf is None and cpu_light is None and _env_flag("FLLIPER_FORMHP_PFHYB_AHEAD", True)
        #: ds41-1228 (FORMHP-PFHYB-RANGES): the early ranges whose jobs are under way, and the first row of the one that begins here (0 = all of the window's)
        ranged = (list(pfo_split.parts) if hyb_ahead and pfo_split is not None and pfo_split.early and not pfo_split.join_reason and all(p.light is not None for p in pfo_split.parts) else [])
        m0 = int(pfo_split.m) if ranged else 0
        if (pc_on and stream_cold and host_rows is not None and getattr(pc, "hyb", None) is not None
                and self.cpu_split is not None):
            hyb_drop = pc.dropped_of(layer, T)
            if hyb_drop:
                try:
                    hyb_io = self._hyb_io().begin(cpu_slots[m0:], cpu_w[m0:], h_wire[m0:])
                except Exception as exc:  # noqa: BLE001 -- the residual then streams on this card (named below)
                    hyb_io, ranged, m0 = ("failed", exc), [], 0
        if tl is not None:
            tl.who(layer, self.tier_map, peers, {p: (_peer_tier(g.seat_of(p)), 1 + g.seat_of(p)) for p in peers}, rlf, pc.last.get(layer) if pc_on else None, hyb_drop)
        # formhp-pfhost-1028 F4b: the cards' time of a hybrid window from where the CPU part is submitted to the last partial -- the next round's cap of this layer's CPU part (FORMHP-PFHYB card_cap)
        hyb_card = (pc_on and stream_cold and host_rows is not None and self.cpu_split is not None
                    and getattr(pc, "hyb", None) is not None and getattr(pc.hyb, "card_cap_on", False))
        # ds41-1227: the worker gets that part here, right behind the copy it reads, no longer behind this card's own experts and its stream: their launches keep this thread for some 30 ms a layer, and
        # the first range of a wavefront waited for the CPU before it could go on (DeepSeek-V4.1, 5 985 rows: 730 to 880 ms of a pass of 3.2 to 3.8 s). Joined where it was, a failure is named there
        hyb_part, t_light0 = None, 0.0
        if hyb_io is not None and hyb_io[0] != "failed" and hyb_ahead:
            t_light0 = _pc() if hyb_card else 0.0
            hyb_part = self._hyb_residual(layer, round_no, T - m0, H, h_wire[m0:], cpu_slots[m0:], cpu_w[m0:], hyb_io, hyb_drop, pclk, pf, total.device, ahead=True,
                                          at=dict(first=m0, n=len(ranged), sum=pfo_split.light_sum, last=True) if ranged else None)
            if ranged:
                from flliper.srt.layers.moe.formhp_pfhyb import LightByRange

                for p in ranged:
                    p.light.open((h_wire[p.start:p.start + p.n], cpu_slots[p.start:p.start + p.n], cpu_w[p.start:p.start + p.n]), pclk, pf)
                hyb_part = LightByRange([(p, p.start, p.n, p.light) for p in ranged] + [(None, m0, T - m0, hyb_part)])
        bal = getattr(pc, "bal", None) if (pc_on and stream_cold and host_rows is not None and pclk is not None) else None
        bal_m0 = bal_own = None
        bal_issue = (0.0, 0)  # formhp-prefill4-1027 HOST-SIDE: (host-thread ms, experts) of the host's own cold share
        #: ds41-1227: (mark, [(mark, mark)]) = what the card did for a range it handed its rows inside this window (:meth:`_pfo_after_collect`)
        self._bal_hand = (bal.mark, []) if bal is not None else None
        bal_coll = [0.0, 0.0, True]  # ms waited for the later 3080 flag, ms read after it, every chunk measured
        if T > self.cpu_tier.max_rows:
            self._pfo_window_open(layer, round_no, T, pfo_split)
        if _mk is not None:
            _mk(layer, "wire")
        place_until(plan.n_chunks if (snd is not None and whole) else depth)
        # formhp-pfbal-1026 (R2/R3): while the host spins on a peer's partial its thread places the requests that became possible and refills the cold ring -- capped, so a partial's read never queues behind a
        # deep prefetch. ds41-1227: ... and between this card's launches. A ring with fewer slots than the window has sub-chunks (FLLIPER_FORMHP_PF_XCHG_DEPTH=2: 0.8 GiB of host RAM less with five cards) let
        # the third request wait for the first collect, some 30 ms of launches later, although the partners had answered the first range's before the window began
        eager = self.eager_puts_on and plan.n_chunks > g.buffer_depth
        put_free = place_ready if (eager and not whole) else (lambda: None)
        put_free()
        if _mk is not None:
            _mk(layer, "put")
        if routed:
            self._routed_ahead(round_no, layer, pf)
        if whole:
            t_qu = _pc()
            _sub = _PUT_SUB + ("put_other",)
            _put0 = sum(pf.ms[kk] for kk in _sub) if pf is not None else 0.0
            ex.collect_window_queue(round_no, layer, placed)
            while placed < plan.n_chunks:
                place_until(placed + depth)
                ex.collect_window_queue(round_no, layer, placed)
            self._pfo_coll = (round_no, layer, plan.n_chunks, plan.n_chunks - 1)    # for the next window's early requests this one is collected: queued on the card
            _pendfree.release(pend_tk)      # the last request of these rows is queued
            pend_tk = None
            if pf is not None:
                pf.add("coll_other", (_pc() - t_qu) * 1000.0 - (sum(pf.ms[kk] for kk in _sub) - _put0))
        # formhp-pfcollect-1027 FORMHP-PULL-AHEAD (P1): the chunks the 3080s already delivered (range A's early puts ran during
        # range B's dense) start their BAR1 read NOW, under the host's own MoE work queued below, not inside the collect
        pull_ahead = getattr(ex, "pull_ahead", None) if T > self.cpu_tier.max_rows else None
        if pull_ahead is not None:
            pull_ahead(round_no, layer, plan, 0, device=total.device)
        if layer == 0 and self.after_layer0 is not None:
            self.after_layer0()
        if cs_w is not None:
            cs_r.mark(cs_w)   # seam 1: prep done (classify, door submit, the peers' requests put)

        beside, both = None, None     # qwen-1223 FORMHP-COLD-BESIDE: this window's streamed experts as a block, the lookups' places (this card's own ones, the block's behind them) and weights

        def host_tier(k: int, s: int, c: int) -> None:
            t_h = _pc() if pf is not None else 0.0
            ev_ht = pclk.mark() if pclk is not None else None
            there = beside is None and _tc.own(self.host_experts, layer, h_wire[s : s + c], host_slots[s : s + c], host_w[s : s + c], total[s : s + c])      # (a kernel whose sums stand there of themselves)
            with _tc.into(total[s : s + c]) if not there and _tc.wide(total, c, g.prefill_sub_chunk_rows) else contextlib.nullcontext():      # ds41-1228: a wide call sums where its rows belong, not in a buffer beside them
                if there:
                    part = total[s : s + c]
                elif beside is None:
                    part = self.host_experts(layer, h_wire[s : s + c], host_slots[s : s + c], host_w[s : s + c])
                else:
                    part = self.host_experts.beside(layer, h_wire[s : s + c], both[0][s : s + c], both[1][s : s + c], beside.block)
            _check_partial(part, c, H, "host tier")
            if tl is not None:
                tl.part("own", h_wire[s : s + c], *((host_slots[s : s + c], host_w[s : s + c]) if beside is None else (both[0][s : s + c], both[1][s : s + c])), part)
            if not there:
                total[s : s + c] = part
            del part
            if shared_out is not None:
                total[s : s + c] += shared_out[s : s + c]
            if pclk is not None:
                pclk.add_span("host_tier", ev_ht, pclk.mark())
            if pf is not None:
                pf.add("host_tier", (_pc() - t_h) * 1000.0)

        tier_done = 0
        if stream_cold:
            # formhp-prefill2-1026: the host tier's resident experts need no copy -- queue them FIRST, so the card computes
            # them while the cold experts' first wave is still on the link (they used to queue behind the whole stream)
            # qwen-1223 FORMHP-COLD-BESIDE: ... unless one call computes both: then the block is made ready first (its copies went out a layer ago) and the tier's calls take it in
            t_ht = _pc() if clk is not None else 0.0
            if bal is not None:
                bal_m0 = bal.mark()
                if lvw is not None:
                    lvw["host"] = ((_pc() - lvw["t"]) * 1000.0, bal_m0, None)
            # formhp-prefill-1026: the peers hold their requests now and compute while this card streams + runs the cold experts
            # (formhp-peercold-1026: only the host's share when the window was split)
            # formhp-pfrelief-1121 step 3: the CPU rows the partner cards compute leave the host's cold inputs (whatever serves the host's share -- the stream,
            # its named CPU fall-back -- computes the host's rows only) and the stream is told its rows by name
            _rl_rows = rlf.cpu_host_rows if (rlf is not None and not pc_on) else None
            _cold_rows = host_rows if pc_on else _rl_rows
            if _cold_rows is None:
                _cold_rows = self._split_rows(layer, T)   # qwen-1224: read already, by the CPU split
            # nemochonk-1222: a layer without experts in host RAM has no cold share -- the stream returned zeros for it, added in every window
            has_cold = ram and not (_cold_rows is not None and len(_cold_rows) == 0)
            if not has_cold and hasattr(self.cold_stream, "no_share"):
                self.cold_stream.no_share(layer, T)      # (whoever comes to the stream for this layer now has the rows of a part of the window)

            def cold_share(as_block: bool) -> Any:
                """This card's cold share of the window: its partial, or (``as_block``) the block its own tier call takes in; None = there is none."""
                nonlocal cpu_slots, cpu_w, bal_issue
                if _rl_rows is not None:
                    cpu_slots, cpu_w = rlf.host_cold_inputs(cpu_slots, cpu_w)
                    if _mk is not None:
                        _mk(layer, "masked")
                if not has_cold:
                    return None
                t_cs = _pc() if (pf is not None or pclk is not None) else 0.0
                got = self._stream_cold(layer, round_no, h_wire, cpu_slots, cpu_w, T, H, max(n_cold, 0), pclk, rows=_cold_rows, as_block=as_block)
                if pf is not None:
                    pf.add("cold", (_pc() - t_cs) * 1000.0)
                if pclk is not None:
                    pclk.add_host("issue", (_pc() - t_cs) * 1000.0)
                if bal is not None:  # formhp-prefill4-1027 HOST-SIDE: this thread's ms on its own cold share
                    bal_issue = ((_pc() - t_cs) * 1000.0, len(host_rows) if host_rows is not None else 0)
                return got

            own_calls = _tc.cut(bounds, _tc.rows_a_call(g.prefill_sub_chunk_rows))      # ds41-1227: all rows in one call of the kernel, not one a sub-chunk (nobody waits for a sub-chunk's own part here)
            block_first = has_cold and self._takes_beside(own_calls)
            if block_first:
                got = cold_share(True)
                if isinstance(got, ColdBlock):
                    beside, first = got, int(self.host_experts.places(layer))
                    own, theirs = host_slots >= 0, beside.slots
                    both = (torch.where(own, host_slots, torch.where(theirs >= 0, theirs + first, torch.full_like(theirs, -1)).to(host_slots.dtype)).to(torch.int32), torch.where(own, host_w, cpu_w))
                else:
                    cold_partial = got
            for k, (s, c) in enumerate(own_calls):
                host_tier(k, s, c)
                put_free()
            tier_done = len(bounds)
            if beside is not None:
                self._cold_block_done(beside, layer, round_no, pclk, pf)
            if _mk is not None:
                _mk(layer, "tier")
            if clk is not None:
                clk.add("host_tier", (_pc() - t_ht) * 1000.0)
            if not block_first:
                cold_partial = cold_share(False)
            put_free()
            if lvw is not None and bal is not None:
                lvw["host"] = (*lvw["host"][:2], bal.mark())   # (before the CPU's part when that runs on this thread: this mark is this card's own end)
        # formhp-pincopy-1107 (S-E3 LENT): the lend band's experts of this window, streamed from the pinned copy by the cold stream's LENT branch and folded into the
        # cold partial (every consumer of ``cold_partial`` below stays as it was); None while no cell is LENT (the default: nothing runs)
        lent_partial = self._stream_lent(layer, h_wire, ids32, w32, T, H)
        if lent_partial is not None:
            cold_partial = lent_partial if cold_partial is None else cold_partial + lent_partial
        if rlf is not None:
            # formhp-pfrelief-1121: the relieved seats' lookups, computed here from the block their records were streamed into (queued behind the copies' event,
            # while the partners compute their requests); folded into the cold partial like the lent share. No fall-back: the requests went out masked.
            t_rl = _pc() if (pf is not None or pclk is not None) else 0.0
            cold_partial = self.pf_relief.compute(rlf, h_wire, cold_partial)
            if cold_partial is not None:      # step 2 (the partner cards compute the relieved lookups): nothing was added here
                _check_partial(cold_partial, T, H, "pf_relief")
            if pf is not None:
                pf.add("cold", (_pc() - t_rl) * 1000.0)
            if pclk is not None:
                pclk.add_host("issue", (_pc() - t_rl) * 1000.0)
        if _mk is not None:
            _mk(layer, "cold")
        ahead = self._ahead_rows(layer + 1, T) if lvw is not None and layer + 1 < L else None    # ds41-1228 FORMHP-HEAT-AHEAD: chosen while this thread would wait for the partner cards
        if cs_w is not None:
            cs_r.mark(cs_w)   # seam 2: the host tier + the cold stream's issue are queued
            cs_w.tier_in_loop = not stream_cold
        light_partial = None
        if hyb_card and hyb_part is None:
            t_light0 = _pc()
        if hasattr(cpu_light, "resolve"):
            light_partial = cpu_light   # nemochonk-422b-1225: it has been running beside this thread since the split was known; joined where it is added, below
        elif cpu_light is not None:
            # the CPU part: on this thread, while the host card runs its tier + stream and the peers compute
            t_cl = _pc()
            h_c, sl_c, w_c, n_e, n_r, pred = cpu_light
            light_partial = self.cpu_split.run(layer, h_c, sl_c, w_c, n_e, n_r, pred)
            _check_partial(light_partial, T, H, "prefill cpu split")
            if tl is not None:
                tl.part("cpu", None, sl_c, w_c, light_partial)
            if pclk is not None:
                pclk.add("cold_cpu", (_pc() - t_cl) * 1000.0)
            if pf is not None:
                pf.add("light", (_pc() - t_cl) * 1000.0)
            if lvw is not None:
                lvw["cpu"] = ((t_cl - lvw["t"]) * 1000.0, (_pc() - lvw["t"]) * 1000.0)
        elif hyb_part is not None:
            light_partial = hyb_part
            hyb_part.poll()         # the experts the router asked for against the heat are known by now, as a rule: their copies start here
        elif hyb_io is not None:
            # formhp-prefill-1027 FORMHP-PFHYB: the dropped rows' routed lookups, on this thread while the cards work
            light_partial = self._hyb_residual(layer, round_no, T, H, h_wire, cpu_slots, cpu_w, hyb_io, hyb_drop, pclk, pf,
                                               total.device)
        if cs_w is not None:
            cs_r.mark(cs_w)   # seam 3: the CPU light part / hybrid residual ran on this thread
        _COLL_SUB = ("coll_spin", "coll_hdr", "coll_inbox", "coll_add", "coll_flag")
        # formhp-pfbw-1026: the host card's own MoE work of this window is queued (host tier + its cold share); after the last
        # collect one non-blocking query says which branch was late (the host's own work or the peers' partials)
        ev_moe = None
        if pclk is not None and pclk.cuda and stream_cold:
            ev_moe = torch.cuda.Event()
            ev_moe.record()
        if bal is not None:
            bal_own = bal.mark()
        pump = getattr(self.cold_stream, "pump", None) if stream_cold else None
        if hyb_io is not None and getattr(light_partial, "early", None) is not None:
            # nemochonk-422b-1223: the experts the router asked for against the heat (nacht16: ~17 a layer) start their way onto this card while it waits for the
            # partner cards; until now they went one by one behind the last partial, the card idle
            _pump0, _light0 = pump, light_partial

            def pump(*a: Any, **k: Any) -> Any:
                _light0.poll()
                return _pump0(*a, **k) if _pump0 is not None else None

        # formhp-pfpipe-1027 XWIN-CREDIT: the next window's early range chunks, as soon as their slot is free (a 3080 read the
        # previous occupant), go out from this window's spins too -- not only after this window's own collects
        xflush = T > self.cpu_tier.max_rows and bool(getattr(ex, "xwin_credit", False))

        # formhp-routerids-1109 (review): the idle work runs on THIS window's compute stream, also when the spin that calls it is a put's
        # credit spin inside torch.cuda.stream(put stream) (_put_one) -- the cold pump's plan-ahead (_note_ahead_plan -> _plan: H2D + casts,
        # allocated and queued on the CURRENT stream) belongs to the compute stream that consumes it, never to a put stream
        ex.idle = (_window_idle(place_ready if eager else None, self._pfo_idle_flush if xflush else None, pump,
                                torch.cuda.current_stream(h.device) if h.is_cuda else None)
                   if (eager or pump is not None or xflush) and not whole else None)
        if pull_ahead is not None:
            pull_ahead(round_no, layer, plan, 0, device=total.device)  # (P1b) what came in while the own MoE was queued
        try:
            if whole:
                # nemochonk-1223: the answers are taken in range by range -- one call for all chunks of the range, at its last one; a window without early ranges is one range
                if rts is not None:
                    rts_c[0] = time.perf_counter_ns()
                bal_coll[2] = False     # nobody waited here: nothing measured on the host
                _early = pfo_split is not None and pfo_split.early and not pfo_split.join_reason
                for k in sorted({p.k1 - 1 for p in pfo_split.parts} | {plan.n_chunks - 1} if _early else {plan.n_chunks - 1}):
                    while tier_done <= k:       # no cold stream: this card's own experts of the range, whose sums the answers are added to
                        host_tier(tier_done, *bounds[tier_done])
                        tier_done += 1
                    t_pc = _pc()
                    ex.collect_window_add(round_no, layer, total, k)
                    if _mk is not None:
                        _mk(layer, f"c{k}")      # nemochonk-1224: a pass that is written down shows its answers here, too
                    if pf is not None:
                        pf.add("coll_add", (_pc() - t_pc) * 1000.0)
                    if pclk is not None:
                        pclk.add("collect", (_pc() - t_pc) * 1000.0)
                    if pfo_split is not None or self._pfo_next is not None:
                        self._pfo_after_collect(layer, round_no, k, plan, pfo_split, total, cold_partial, light_partial, h.dtype,
                                                ticket, queued=True)
                for k, (_s, c) in enumerate(bounds):
                    for peer in peers:
                        self._rec("collect_partial", round_no, layer, k, seq, c, plan.n_chunks, peer)
                if rts is not None:
                    rts_c[1] = time.perf_counter_ns()
            for k, (s, c) in (() if whole else enumerate(bounds)):
                t_ht = _pc() if clk is not None else 0.0
                if k >= tier_done:
                    host_tier(k, s, c)
                if clk is not None:
                    t_co = _pc()
                    if k >= tier_done:
                        clk.add("host_tier", (t_co - t_ht) * 1000.0)
                t_pc = _pc() if (pclk is not None or pf is not None) else 0.0
                csub0 = sum(pf.ms[kk] for kk in _COLL_SUB) if pf is not None else 0.0
                _put_ms = [0.0]   # formhp-pfseatdecouple-1111 A1/A2: the put's wall ms when it runs inside the collect (0 otherwise)
                if rts is not None and k == 0:
                    rts_c[0] = time.perf_counter_ns()
                if self.pf_seat_decouple_on:
                    # formhp-pfseatdecouple-1111 (design (a)): the put of chunk k+1+depth goes out INSIDE the collect -- after the device
                    # links of k are queued (dc_order_after_read keeps every seat's slot safe) and BEFORE the fixed-order sum is finalized.
                    # A slow V100 seat's partial no longer holds the fast seats' puts behind the collect. The serial/ready collect keeps the
                    # old order (the callback runs after its blocking collect). The put books its own PFPY/PREFILLCLOCK sub; the collect
                    # figures below subtract it so nothing is double-counted.
                    def _pbf() -> None:
                        _t0 = _pc()
                        place_until(k + 1 + depth)
                        _put_ms[0] = (_pc() - _t0) * 1000.0

                    ex.collect_chunk(round_no, layer, k, plan, total, deadline_s=self.deadline_s, put_before_finalize=_pbf)
                else:
                    ex.collect_chunk(round_no, layer, k, plan, total, deadline_s=self.deadline_s)
                if _mk is not None:
                    _mk(layer, f"c{k}")
                if rts is not None or cs_w is not None:  # formhp-rtsplit-1106 / formhp-pfcard-1106: collect end + the host's spin / read of this chunk
                    # formhp-pfseatdecouple-1111 A2: the collect end seam minus the put that ran inside the collect (RTSPLIT's collect
                    # span is the collect alone). The PFCARD seam cs_w closes on the window's card events (pclk.window_end below); its
                    # host end carries the put in decouple mode -- named there, not subtractable from a card event.
                    rts_c[1] = time.perf_counter_ns() - int(_put_ms[0] * 1e6)
                    _rl = getattr(ex, "last_collect", None)
                    if _rl is not None:
                        rts_c[2] += float(_rl[0])
                        rts_c[3] += float(_rl[1])
                if bal is not None:  # formhp-prefill4-1027 HOST-SIDE
                    lc = getattr(ex, "last_collect", None)
                    if lc is None:
                        bal_coll[2] = False
                    else:
                        bal_coll[0] += float(lc[0])
                        bal_coll[1] += float(lc[1])
                for peer in peers:
                    self._rec("collect_partial", round_no, layer, k, seq, c, plan.n_chunks, peer)
                if pf is not None:
                    # formhp-pfseatdecouple-1111 A1: subtract the WHOLE put wall (_put_ms[0]), not just the _PUT_SUB delta -- place_until
                    # also books put_other, which the _PUT_SUB delta misses and would double-count into coll_other.
                    _coll = (_pc() - t_pc) * 1000.0 - (sum(pf.ms[kk] for kk in _COLL_SUB) - csub0) - _put_ms[0]
                    pf.add("coll_other", _coll)
                if clk is not None:
                    clk.add("collect", (_pc() - t_co) * 1000.0 - _put_ms[0])
                if pclk is not None:
                    pclk.add("collect", (_pc() - t_pc) * 1000.0 - _put_ms[0])
                if not self.pf_seat_decouple_on:
                    place_until(k + 1 + depth)
                if pfo_split is not None or self._pfo_next is not None:
                    # formhp-pfovl-1026: the next window's range-A puts whose slot this collect freed; range A's hand-off
                    self._pfo_after_collect(layer, round_no, k, plan, pfo_split, total, cold_partial, light_partial, h.dtype,
                                            ticket)
        finally:
            ex.idle = None
            # formhp-pendfree-1104: every put of this window's rows is queued (place_until(n_chunks) above; ex.idle is gone): the release
            # point of h_wire / ids32 / w32 on the put streams. An exception before here: the ticket's finalizer releases at frame exit.
            _pendfree.release(pend_tk)
        if cs_w is not None:
            cs_r.mark(cs_w)   # seam 4: every peer's partial is read and added
        if tl is not None:
            tl.note("mid", total)
        if lvw is not None and plan.n_chunks == 1:
            _arr = getattr(ex, "last_arrivals", None)
            if _arr is not None:
                lvw["arr"] = {int(seat) + 1: ((_arr[0] - lvw["t"]) * 1000.0 + float(v[0]), bool(v[1])) for seat, v in _arr[1].items()}
        if hyb_card:
            try:  # formhp-pfhost-1028 F4b: minus the CPU wait a range hand-off already did inside the loop
                from flliper.srt.layers.moe.formhp_pfhyb import window_card_ms

                w_in = float(getattr(light_partial, "wait_ms", 0.0)) if getattr(light_partial, "_resolved", False) else 0.0
                pc.hyb.note_card_ms(layer, T, window_card_ms(t_light0, _pc(), w_in))
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window (no cap for this layer then)
                pass
        if pump is not None:
            pump(capped=False)  # every partial of the window is in: the ring fills deep for the dense layers ahead
        if ca_on:
            # formhp-copyahead-1103 (P3 step 1): this window's FORMHP-COPYAHEAD-EST line (Basalt would issue its copy_ahead here,
            # prefill.cpp 2839: every input of this layer's combine is in)
            from flliper.srt.layers.moe.formhp_cold_stream import uplink_gbps as _ugbps0

            ca.end_window(layer, _ugbps0())
        xchg_wait_ms = (ex.stats["waited_s"] - wait0 + _ls) * 1000.0
        if rts is not None:
            rts.window_end(round_no, layer, T, plan.n_chunks, tuple(rts_seat[p] for p in peers), rts_c[0], rts_c[1], rts_c[2], rts_c[3])
        if T > self.cpu_tier.max_rows:
            self._pfo_window_collected(round_no, layer, plan, xchg_wait_ms)
        if ev_moe is not None:
            pclk.note_branch(bool(ev_moe.query()))
        if bal is not None:
            try:
                tm = pc.terms_of(layer)
                ok = bool(bal_coll[2])
                bal.window(layer, bal_m0, bal_own, bal.mark(), pc.finish_of(layer), tm.rt if tm is not None else 0.0, tm,
                           peer_wait_ms=bal_coll[0] if ok else None, pull_ms=bal_coll[1] if ok else None,
                           issue_ms=bal_issue[0], host_n=bal_issue[1], hand=self._bal_hand[1] if self._bal_hand else ())
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                logger.exception("FORMHP-PFBAL: the window could not be marked")
        t_py = _pc() if pf is not None else 0.0
        if pc_on and stream_cold:
            # formhp-peercold-1026: a peer that named its share failed sent partials without it (from chunk k on): this card
            # computes that share now, by name (never a wrong sum, never a dead rank)
            n_rows = len(getattr(self.cold_stream, "arenas", {}).get(layer, []))
            self._peer_cold_said(layer, seq, plan.n_chunks)
            for card, rows_f, k0 in pc.failures(layer, seq):
                s0 = bounds[k0][0] if 0 <= k0 < len(bounds) else T
                if s0 >= T:
                    continue
                from flliper.srt.layers.moe.formhp_peer_cold import restrict_slots

                sl, wt = restrict_slots(cpu_slots[s0:], cpu_w[s0:], rows_f, n_rows)
                total[s0:] += self._stream_cold(layer, round_no, h_wire[s0:], sl, wt, T - s0, H, len(rows_f), pclk,
                                                rows=rows_f).to(total.device)

        door_wait_ms: Optional[float] = None
        t_ph = _pc()
        t_dc = t_ph
        if pf is not None:
            pf.add("fail", (t_ph - t_py) * 1000.0)
            t_py = t_ph
        if ticket is not None:
            t0 = time.monotonic()
            cpu_partial = self.cpu_tier.collect(ticket)
            door_wait_ms = (time.monotonic() - t0) * 1000.0
            self._rec("cpu_collect", round_no, layer, 0, seq + 1, T, 1, -1)
            if cpu_partial is not None:
                _check_partial(cpu_partial, T, H, "cpu tier")
                if tl is not None:
                    tl.part("cpu", None, cpu_slots, cpu_w, cpu_partial)
                total += cpu_partial.to(total.device)
        if cold_partial is not None:
            total += cold_partial.to(total.device)
        if rlf is not None:
            self.pf_relief.close(rlf)   # formhp-pfrelief-1121 step 2: every partial of the window is in -- the leased ring records go back
        elif layer == L - 1 and put_on and self.pf_relief is not None:
            self.pf_relief.close_pass()      # the last layer had nothing to hand over: the ones before it did
        if layer == L - 1 and getattr(ex, "_sitting_out", ()):
            ex.sit_out(round_no, ())    # q14: the pass is through -- the next one asks again, and a decode round has every seat anyway
        if light_partial is not None and hasattr(light_partial, "resolve"):
            t_lw = _pc()
            light_partial = light_partial.resolve()  # formhp-prefill3-1027: join the hybrid's CPU part only here
            light_wait_ms = (_pc() - t_lw) * 1000.0
            if pf is not None:
                t_py += light_wait_ms / 1000.0   # (its "light" section has this wait already: without this the "tail" section below had it a second time)
        if lvw is not None:
            pc.level.note(n=lvw["n"], cpu_n=len(lvw["cpu_rows"]), here=lvw["here"], end_ms=lvw["end"], arrivals=lvw["arr"], host=lvw["host"], cpu=lvw["cpu"])
        if light_partial is not None:
            if hasattr(light_partial, "add_into"):  # formhp-prefill-1027: the hybrid's compact CPU part
                light_partial.add_into(total)
            else:
                total += light_partial.to(device=total.device, dtype=total.dtype)
        if ahead:       # .. and sent for when the last side is done: until the next window's split nobody reads the host's RAM
            self._routed_ahead(round_no, layer + 1, pf, ahead)
        if tl is not None:
            tl.shut(total)
            if layer == L - 1:
                tl.end()
        if clk is not None:
            t1 = _pc()
            clk.add("door_collect", (t1 - t_ph) * 1000.0)
            t_ph = t1
        if pclk is not None:
            pclk.add("door_collect", (_pc() - t_dc) * 1000.0)
        if cs_w is not None:
            cs_r.mark(cs_w)   # seam 5: the CPU tier's door join and the cold / light partials are added
            cs_w.spin_ms, cs_w.read_ms = rts_c[2], rts_c[3]
            cs_w.door_ms, cs_w.light_ms = float(door_wait_ms or 0.0), float(light_wait_ms)

        counted, _pe = False, ""
        if layer == L - 1 and nosync:
            t_cn = _pc()
            _sent = self._pf_counts.take(round_no)
            if _sent is not None:      # qwen-1226 (FORMHP-PASS-END): the card still computes what lies in front of this window's last answer
                t_got = _pc()
                self._prefill_deferred.append((layer, n_cold_dev, bad_dev, counts_dev, door_wait_ms, xchg_wait_ms))
                self._flush_prefill_round(round_no, sent=_sent)
                counted, _pe = True, f"counts:{(_pc() - t_got) * 1000.0:.1f}"
                if pf is not None:
                    pf.add("coll_spin", (t_got - t_cn) * 1000.0)       # the card has not come to the last classification before: a wait like the round's end below
                    pf.add("flush", (_pc() - t_got) * 1000.0)
                    t_py += _pc() - t_cn
        if layer == L - 1:
            # review se5-fix-1108: for EVERY round, not only T > cpu_tier.max_rows -- the device collect is chosen by the exchange's own prefill
            # rule (is_prefill_window: rows > max_decode_rows or several chunks), so a short prefill through the door queued links too; they
            # stayed unwatched (headers unchecked, no liveness) until the next big round. No links = None at once.
            # formhp-se5-1108 DEVCOLLECT: the round's device-ordered collects end here -- block on the seats' last events (liveness + deadline
            # watched, pending waits released on a fault), the deferred headers checked, the arrivals on the card booked (pfcollect mode=device)
            _dce = getattr(ex, "devcollect_round_end", None)
            if _dce is not None:
                t_dce = _pc()
                _dcl = _dce()
                if _dcl:   # review A5: the round's figures for FEATURE-EFFECT se5-devcollect (booked at the PREFILLCLOCK end)
                    from flliper.srt import formhp_se5_effect as _se5fx

                    self._se5_round = ((_pc() - t_dce) * 1000.0,) + _se5fx.parse_round_line(_dcl)
                if _dcl and pclk is not None:
                    # formhp-dcgate-1109: the SE5 round's ``issue_ms`` is booked as ``dc_issue_ms`` (the head's ``issue_ms`` is the cold issue; one name twice made
                    # last-match readers report the device collect as the cold issue) -- formhp_se5_effect.prefillclock_segment
                    pclk.extra = (pclk.extra + " " if pclk.extra else "") + _se5fx.prefillclock_segment(_dcl)
                if pf is not None:
                    _blk = _pc() - t_dce
                    pf.add("coll_spin", _blk * 1000.0)   # the round end's block: the only host wait the device collect has
                    # nemochonk-1222 (v100): the window's
                    # ``tail`` section below runs from t_py, which lay before this block, so it counted the block a second time, as
                    # orchestration (device fa1ac3b105, 7090-row rounds: tail 56.0 = coll_spin 54.3 + 2 ms; py_ms ~54 ms too high)
                    t_py += _blk
        if nosync and not counted:
            self._prefill_deferred.append((layer, n_cold_dev, bad_dev, counts_dev, door_wait_ms, xchg_wait_ms))
            if layer == L - 1:
                t_fl = _pc() if pf is not None else 0.0
                self._flush_prefill_round(round_no)
                if pf is not None:
                    pf.add("flush", (_pc() - t_fl) * 1000.0)
                    t_py += _pc() - t_fl
        if self.collector is not None:
            if not nosync:
                self.collector.record_layer(
                    layer, n_cold, door_wait_ms=door_wait_ms, xchg_wait_ms=xchg_wait_ms,
                    overflow=overflow,
                )
            if layer == L - 1:
                if self.swap_bytes_source is not None:
                    self.collector.record_swap_bytes(int(self.swap_bytes_source()))
                self.collector.finish_round()
        if layer == L - 1 and pclk is not None:
            # what the end took, and how long the host was still at it when the card had nothing left (this line's own making is not in it)
            _said = getattr(ex, "pass_end_said", None)
            _w = ",".join(x for x in (_pe, _said() if _said is not None else "") if x)
            if _w:
                pclk.extra = (pclk.extra + " " if pclk.extra else "") + "pass_end=" + _w
        out = total.to(h.dtype)
        if _mk is not None:
            _mk(layer, "out")
            if layer == L - 1:
                _ln.end()
        if clk is not None:
            clk.add("tail", (_pc() - t_ph) * 1000.0)
            if layer == L - 1:
                clk.end_window()
        pol = getattr(self.cold_stream, "policy", None)
        if pol is not None and layer == L - 1 and T > self.cpu_tier.max_rows:
            pol.end_round()  # formhp-prefill3-1026: a routed round's fraction moves the stream-all threshold (next round on)
        if stream_cold and layer == L - 1:
            # formhp-prefill2-1026: the round's last window: the stream's persistent prefetch ring goes back to the allocator
            end_round = getattr(self.cold_stream, "end_round", None)
            if end_round is not None:
                end_round()
        if ca is not None and layer == L - 1:
            ca.release()  # formhp-copyahead-1103: no estimate crosses into the next round
        if pf is not None:
            t1 = _pc()
            pf.add("tail", (t1 - t_py) * 1000.0)
            t_py = t1
        if pclk is not None:
            pclk.window_end()
            if cs_w is not None and pclk._wins:
                _w = pclk._wins[-1]
                cs_r.close(cs_w, _w[0], _w[1], _w[2], _w[3])   # formhp-pfcard-1106: the window's own start / end events close the six segments
        if pf is not None:
            pf.add("instr", (_pc() - t_py) * 1000.0)
            pf.window_end(plan.n_chunks)
            if layer == L - 1:
                ex.pfpy = None
        if pfo_split is not None and self.pfovl is not None:
            self.pfovl.note_split(pfo_split)
        if layer == L - 1:                                       # (what the pass was is reckoned and written when its answer is on its way)
            self._behind_the_pass(plan.n_chunks, functools.partial(self._pass_reckoned, pclk, pf, ca, pc, round_no, L, H, peers, T, plan.n_chunks))
        if layer == L - 1 and getattr(self.cold_stream, "landed", None) is not None:      # ds41-1228 (FORMHP-LANDED): the pass's copies out of the landing place are through
            self.cold_stream.landed.end_round(round_no)
        if layer == L - 1 and T > self.cpu_tier.max_rows and getattr(self.cold_stream, "routed", None) is not None:      # ds41-1228 (FORMHP-ROUTED-RING): nothing of a pass's memory stays behind it, whoever computed its last layer
            self.cold_stream.routed.end_round(round_no)
        if layer == L - 1 and T > self.cpu_tier.max_rows and pc is not None and getattr(pc, "hyb", None) is not None:
            try:  # formhp-prefill-1027: the round's FORMHP-PFHYB line
                pc.hyb.end_round(round_no, T)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                logger.exception("FORMHP-PFHYB: the line could not be built")
        return out

    #: what is left of the last pass (:meth:`_behind_the_pass`)
    _left: Optional[Callable[[], None]] = None

    def _behind_the_pass(self, n_chunks: int, reckon: Callable[[Optional[float]], None]) -> None:
        """The pass's clocks are read, its prices learnt and its lines written: 8 to 10 ms of a pass of 40 windows, however short, and they wait for the card to have done all of it. That stood between the last window and the
        answer's first token. It is done behind the launch of the next round now, or in front of the next window if that comes first: whoever asks for a price of this pass comes behind it. So it is for
        a model whose rounds wait for each other, for the round behind which it is done has nothing else to wait for (formhp_graph_window.tick_beside), and in a pass of one chunk: behind a wider one the next piece of its
        prompt is planned, by what this one took."""
        self.pass_reckoned()
        if n_chunks > 1 or not _pass_behind():
            reckon(None)
        else:
            self._left = functools.partial(reckon, time.perf_counter())

    def pass_reckoned(self) -> None:
        """What is left of the last pass, if anything is."""
        left, self._left = self._left, None
        if left is not None:
            left()

    def _pass_reckoned(self, pclk: Any, pf: Any, ca: Any, pc: Any, round_no: int, L: int, H: int, peers: Any, T: int, n_chunks: int, ended: Optional[float]) -> None:
        """``ended`` = when its last window was through on this thread (time.perf_counter); None = now, and the card is waited for."""
        now = time.perf_counter() if ended is None else ended
        _pc = lambda: now  # noqa: E731 -- (the pass's own end: what is read here is what it took)
        if pclk is not None:
            if self.pf_seat_decouple_on:
                # formhp-pfseatdecouple-1111 A2: name the mode in the line. coll_other / RTSPLIT collect / dc_issue_ms have the put taken
                # back out; the PFCARD seam (cs_w) closes on the window's card events, so its host end still carries the put -- named, not
                # subtractable from a card event.
                pclk.extra = (pclk.extra + " " if pclk.extra else "") + "pfseat_decouple=1 pfcard_seam_includes_put=1"
            take = getattr(self.cold_stream, "take_times", None)
            try:
                times = take() if take is not None else None
                split = pc.take_round() if pc is not None else None
                if split is not None:
                    # formhp-npeer-1104: every card of the board in its order (v2: host, peer1, peer2 -- the line as before)
                    cards = [k for k in split if k == "host" or (k.startswith("peer") and k[4:].isdigit())]
                    peers_n = sum(int(split[k]) for k in cards if k != "host")
                    tot = int(split["host"]) + peers_n
                    pclk.extra = ("cold_split=" + ",".join(f"{k}:{split[k]}" for k in cards) + " "
                                  f"cold_host_pct={100.0 * split['host'] / tot if tot else 0.0:.1f}" + (pc.words_line(split) if hasattr(pc, "words_line") else ""))
                    # formhp-pfbw-1026: the 3080s' cold bytes of the round (FORMHP-PREFILLBW all-cards uplink load)
                    per = getattr(getattr(pc, "share", None), "expert_bytes", 0)
                    pclk.peer_bytes = int(per) * int(peers_n)
                if self.cpu_split is not None:  # formhp-prefill3-1026: the round's CPU part, measured against its prediction
                    r = self.cpu_split.take_round()
                    try:   # formhp-pflearn-1106 (item 11c): the round's measured stream side folds into the routed split's price
                        if split is not None and times:
                            _tot_streamed = int(split["host"]) + sum(int(split[k]) for k in split if k.startswith("peer") and k[4:].isdigit())
                            self.cpu_split.note_round_stream(float(times.get("cold_h2d", 0.0)), _tot_streamed, float(r.get("cpu_ms", 0.0)))
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                    # formhp-smallpf-1030: the routed split's cpu / stream share and the live price scale in every round it
                    # decided (formb205: the split decided all 48 windows of a 167-token round and took none -- invisible before)
                    _dec = int(r.get("decided", 0))
                    _dc, _ds = int(r.get("decided_cpu_experts", 0)), int(r.get("stream_experts", 0))
                    _pct = 100.0 * _dc / (_dc + _ds) if (_dc + _ds) else 0.0
                    _sc = f"scale:{r.get('scale', 1.0):.2f}->{r.get('scale_after', 1.0):.2f}"
                    if r["windows"]:
                        pclk.extra = ((pclk.extra + " ") if pclk.extra else "") + (
                            f"cpu_split=windows:{r['windows']},experts:{r['cpu_experts']},rows:{r['cpu_rows']},"
                            f"ms:{r['cpu_ms']:.1f},pred_ms:{r['pred_ms']:.1f},rstar:{self.cpu_split.r_star():.1f},"
                            f"decided:{_dec},stream:{_ds},cpu_pct:{_pct:.1f},{_sc},clipped:{int(r.get('clipped', 0))}")
                    elif _dec:
                        pclk.extra = ((pclk.extra + " ") if pclk.extra else "") + (
                            f"cpu_split_none=decided:{_dec},stream:{_ds},cpu_pct:0.0,scale_blocked:{int(r.get('scale_blocked', 0))},"
                            f"{_sc}")
                    try:
                        from flliper.srt.layers.moe.formhp_prefill_cpu_split import cpu_costs_from_store

                        _pe, _src = cpu_costs_from_store()
                        _set = getattr(self.cpu_split, "set_cpu_costs", None)
                        if _set is not None:  # formhp-coldh2d-1031: the per-row price follows the boot format's measurement
                            _set(_pe, _src)
                        else:
                            self.cpu_split.pe, self.cpu_split.cpu_source = _pe, _src
                    except Exception:  # noqa: BLE001
                        pass
                if ca is not None:  # formhp-copyahead-1103: the round's estimate figures + FEATURE-EFFECT copy-ahead-estimate
                    try:  # formhp-copyahead-1103 (Paket 2c): the round's uplink use (the host's copy stream ms over the wall so far) sets its gain threshold
                        _wall_so_far = (_pc() - pclk.t0) * 1000.0
                        _busy = (min(1.0, float((times or {}).get("cold_h2d", 0.0)) / _wall_so_far) if (_wall_so_far > 0.0 and times) else None)
                    except Exception:  # noqa: BLE001
                        _busy = None
                    _ca = ca.take_round(_busy, wall_ms=(_pc() - pclk.t0) * 1000.0, tokens=int(pclk.tokens),
                                        h2d_ms=float((times or {}).get("cold_h2d", 0.0)),
                                        cold_mib=float(pclk.cold_bytes) / 2**20,  # formhp-copyahead2-1104: FEATURE-EFFECT pf-copyahead
                                        exposed_ms=(min(float((times or {}).get("cold_h2d", 0.0)), float((times or {}).get("cold_wait", 0.0)))
                                                    if times else None))  # §76: h2d_exposed_ms (as OverlapClock.end) -- the learner's gain bound
                    if pf is not None:  # the instrument's own host cost is a PFPY 'instr' ms (review B2: Boot B must see what it costs the thread)
                        pf.add("instr", float(ca.last_py_us) / 1000.0)
                    if _ca:
                        pclk.extra = (pclk.extra + " " if pclk.extra else "") + _ca
                _se5r = getattr(self, "_se5_round", None)
                _dgt = getattr(self.exchange, "dcgate_take_pass", None)
                if _dgt is not None:   # formhp-dcgate-1109: FEATURE-EFFECT se5-dcgate -- the way the pass took (gate by width), its host collect ms, the ms saved against the other way
                    try:
                        _dgp = _dgt()
                        if _dgp is not None:
                            from flliper.srt import formhp_dcgate_effect as _dgfx

                            _dgfx.note_pass(int(_dgp[0]), bool(_dgp[1]), float(pclk.ms.get("collect", 0.0)),
                                            float(_se5r[0]) if (_dgp[1] and _se5r is not None) else 0.0)
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                if _se5r is not None:   # review A5: FEATURE-EFFECT se5-devcollect (window line) + its once-per-boot verdict line
                    self._se5_round = None
                    try:
                        from flliper.srt import formhp_se5_effect as _se5fx

                        try:   # formhp-pfwidth-1109 F-C: the CARD time of the pass (CUDA events over the MoE windows / the gaps; None = not resolved)
                            _sp5 = pclk._split()
                            _mc5, _dc5 = float(_sp5.get("moe_card", 0.0)), float(_sp5.get("dense_card", 0.0))
                        except Exception:  # noqa: BLE001 -- an instrument
                            _mc5 = _dc5 = None
                        _se5fx.note_pass(int(pclk.tokens), (_pc() - pclk.t0) * 1000.0, float(pclk.ms.get("collect", 0.0)), _se5r[0], _se5r[1],
                                         _se5r[2], moe_card_ms=_mc5, dense_card_ms=_dc5, host_tier_ms=float(pclk.ms.get("host_tier", 0.0)),
                                         cold_ms=float(pclk.ms.get("cold_convert", 0.0)) + float(pclk.ms.get("cold_compute", 0.0)))
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                _pcc = getattr(self.exchange, "pfcollect", None)
                if _pcc is not None:  # formhp-pfcollect-1107: the pass's collect in ready order (spin per seat, bottleneck, credit hold) + FEATURE-EFFECT pf-collect-ready
                    try:
                        _pct = _pcc.take_round(int(pclk.tokens), float(pclk.ms.get("collect", 0.0)))
                        if _pct:
                            pclk.extra = (pclk.extra + " " if pclk.extra else "") + _pct
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                skipped = getattr(self.cold_stream, "take_skipped", None)
                if skipped is not None:  # formhp-prefill3-1026: standby rows of host-resident experts not streamed this round
                    n_sk = int(skipped()) + (int(split.get("idle_skipped", 0)) if split is not None else 0)
                    pclk.extra = (pclk.extra + " " if pclk.extra else "") + f"cold_rows_idle_skipped={n_sk}"
                if split is not None and "paged" in split:       # ds41-1227 (formhp_peer_cold.trade_paged)
                    pclk.extra += f" paged=traded:{split['paged']},left:{split['paged_left']}" + (f",cpu:{split['far_cpu']}" if split.get("far_cpu") else "")
                try:  # formhp-pfbreaks-1103: the host ms of the replayed body's eager breaks (attn / gdn / qsa / ple) -- the parts of between_host_ms
                    from flliper.srt import formhp_pfgraph as _pfg

                    from flliper.srt import formhp_kvstream as _kvs

                    _bk = (_pfg.take_break_ms() + " " + _kvs.take_attn_stage()).strip()  # formhp-attnstage-1103: staging vs kernel of the staged extend
                    from flliper.srt import formhp_qsacard as _qsac

                    _qk, _qe = _qsac.take(int(pclk.tokens), int(_kvs.ATT_LAST.get("n_max", 0)))  # formhp-qsacard-1110: the indexer's CARD ms (events resolved by query(), no wait) + FEATURE-EFFECT qsa-indexer-card
                    _bk = _qsac.splice(_bk, _qk, _qe)
                    if _bk:
                        pclk.extra = (pclk.extra + " " if pclk.extra else "") + _bk
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
                pclk.end_window(times, ended)
                if self.pfovl is not None and self.pfovl.active:
                    self.pfovl.note_cold(times)
                if split is not None and times:
                    pc.observe_host(times, split["host"], split["lookups_host"], pclk.ms.get("host_tier", 0.0), self._pf_walked,
                                    chunk_rows=pclk.tokens)
                if split is not None and getattr(pc, "bal", None) is not None:
                    self._pfbal_end_round(pc, pclk, split, round_no, L, H, len(peers))
                if split is not None and getattr(pc, "level", None) is not None:
                    pc.level.end_round(int(pclk.tokens), ms=getattr(getattr(pc, "bal", None), "_ms", None),
                                       extra=f"cpu_ms={r['cpu_ms']:.1f} cpu_pred_ms={r['pred_ms']:.1f} cpu_wait_ms={float(pclk.ms.get('cold_cpu', 0.0)):.1f}" if self.cpu_split is not None else "")
                _cs_rr = _pfcard.recorder()
                if _cs_rr is not None:  # formhp-pfcard-1106: hand the round's seams to the side thread (the partition is computed there, after the round's sync)
                    try:
                        _ref = float(pclk._split().get("moe_card", 0.0))
                    except Exception:  # noqa: BLE001 -- an instrument
                        _ref = 0.0
                    _cs_rr.round_end(round_no, int(pclk.tokens), dict(pclk.ms), _ref, side_alive=_pfcard.side_alive())
                _rts_r = getattr(self, "_rts", None)
                if _rts_r is not None:  # formhp-rtsplit-1106: hand the round's window stamps to the side thread (no join here)
                    from flliper.srt import formhp_rtsplit as _rtsm

                    _rts_r.round_end(round_no, int(pclk.tokens),
                                     float(((getattr(getattr(pc, "bal", None), "last", None)) or {}).get("rt_priced_ms", 0.0)),
                                     side_alive=_rtsm.side_alive())
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                logger.exception("FORMHP-PREFILLCLOCK: the line could not be built")
                pclk.active = False
        if pf is not None:
            try:
                pf.end(ended=ended)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                logger.exception("FORMHP-PFPY: the line could not be built")
                pf.cancel()
        if self.pfovl is not None and self.pfovl.active:
            try:
                if self.pf_relief is not None and T > self.cpu_tier.max_rows:
                    self.pf_relief.note_pass(round_no, T, n_chunks)      # v100-1224 (FORMHP-RELIEF-PRICE)
                    self.pfovl.relief = self.pf_relief.pass_word()
                    if self.pfovl.mode == "wavefront":        # what this pass's number of lent experts was worth
                        self.pf_relief.pass_over(round_no, T, (now - self.pfovl.t0) * 1000.0)
                self.pfovl.end(L, ended)
            except Exception:  # noqa: BLE001 -- an instrument never breaks the window
                logger.exception("%s: the line could not be built", _PFO_MARK)
                self.pfovl.active = False

    # -- formhp-pfovl-1026: the two-range wavefront (formhp_pf_overlap.py) ------------------------------------------------
    def split_refusal(self, T: int) -> Optional[str]:
        """None when a window of ``T`` rows can put range A early (the streamed, no-sync, stream-all prefill window: its peer-cold
        owners are a pure function of (layer, T), so A stamps them before B's router ran); else the reason (named fallback)."""
        if self.graph is not None and getattr(self.graph, "dry_depth", 0) > 0:
            return "graph_dry_scope"
        if T <= self.cpu_tier.max_rows:
            return "decode_window"
        if self.cold_stream is None:
            return "no_cold_stream"
        if not self.prefill_nosync:
            return "prefill_nosync_off"
        if self.observe is not None and not hasattr(self.observe, "counts"):
            return "observe_reads_ids"  # the window classifies with a host read: its cold count decides the owners
        thr = int(getattr(self.cold_stream, "stream_all_min", 1 << 30))
        pc = self.peer_cold
        if pc is not None:
            thr = max(thr, int(getattr(pc, "stream_all_min", 0)))
        if T < thr:
            return "routed_window"
        g = self.exchange.geometry
        n = -(-int(T) // g.prefill_sub_chunk_rows)
        if _pfo.a_chunks(n, g.buffer_depth) < 1:
            return "one_sub_chunk"
        if not self.range_cuts(T):
            # formhp-pfsmall-1028: no cut leaves every range at least FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS rows (one sub-chunk):
            # the hand-off would cost more than the overlap (formb137-139: B < 768 rows +310..+620 ms a round)
            return "small_range"
        return None

    def _settle_way(self, T: int) -> None:
        """How a prompt's pass gets its experts of host RAM, by the routes or all of them ahead (``StreamAllPolicy.begin_round``, formhp-streamprice-1103): settled ONCE, in front of the first window's first share -- by
        :meth:`open_split` for a piece in ranges, at the window's start for one in one -- and kept to the pass's end.

        ds41-1227: a piece in ranges was asked for it in its LAST range, when the first had dealt the experts of layer 0 (and ahead of time those of layer 1) to the cards as a streamed window's. Where the answer contradicted
        the threshold the first range had read -- the verdict for the pass's prefix class and width against it, or a threshold a pass that ended early had left behind --, the pass went on by the routes and the processor
        computed experts a partner card had been given: twice in the sums of both layers."""
        if self.prefillclock is None or T <= self.cpu_tier.max_rows:
            return
        try:
            from flliper.srt import formhp_pfpool as _pfp_sp
            from flliper.srt.layers.moe.formhp_cold_stream import policy_begin_round as _sp_begin

            _sp_begin(T, _pfp_sp.pass_prefix())
        except Exception:  # noqa: BLE001 -- the threshold decides
            logger.exception("FORMHP-COLDSTREAM price: begin_round failed (the threshold decides this round)")

    #: how often :meth:`_keep_dealt` had something to keep since the start
    ways_kept = 0

    def _keep_dealt(self, layer: int, seq: int, T: int, sp: Any) -> None:
        """The net under :meth:`_settle_way`: the partner cards have their shares of this window as of a streamed one -- its first range dealt them, or the window before it did --, and by now the pass would go by the routes.
        It stays streamed to its end; one line a start names it."""
        pc, cs = self.peer_cold, self.cold_stream
        if pc is None or cs is None or not ((sp is not None and sp.assigned) or getattr(pc, "dealt_ahead", lambda *_a: False)(layer, seq, T)):
            return
        now = max(int(getattr(cs, "stream_all_min", 0)), int(getattr(pc, "stream_all_min", 0)))
        if T >= now:
            return
        stay = getattr(getattr(cs, "policy", None), "stay_streamed", None)
        if stay is not None:
            stay(T)
        for o in (cs, pc):
            o.stream_all_min = min(int(o.stream_all_min), T)
        self.ways_kept += 1
        if self.ways_kept == 1:
            logger.error("FORMHP-COLDSTREAM WAY KEPT round=%d layer=%d rows=%d: the cards have their experts of host RAM as of a streamed window, the threshold says %d by now -- the pass stays a streamed one, its sums are right "
                         "(named once a start; something turns the threshold inside a pass)", self._cursor.round, layer, T, now)

    def a_rows(self, T: int) -> int:
        """Rows of range A for a chunk of ``T`` rows in a TWO-range wavefront (whole sub-chunks; 0 = no split)."""
        g = self.exchange.geometry
        n = -(-int(T) // g.prefill_sub_chunk_rows)
        return _pfo.a_chunks(n, g.buffer_depth, int(T), g.prefill_sub_chunk_rows) * g.prefill_sub_chunk_rows

    def range_cuts(self, T: int) -> List[int]:
        """formhp-pfpipe-1027: the interior row cuts of a chunk of ``T`` rows into K ranges (FLLIPER_FORMHP_PF_OVERLAP_RANGES,
        auto: 3 ranges from 4 sub-chunks, 4 from 8; [] = no split)."""
        g = self.exchange.geometry
        return _pfo.range_cuts(T, g.prefill_sub_chunk_rows, g.buffer_depth,
                               min_rows=_pfo.min_range_rows(g.prefill_sub_chunk_rows))

    def moe_forward_wavefront(self, wf: Any, child: int, layer: int, h: torch.Tensor, ids: torch.Tensor,
                              weights: torch.Tensor, shared_out: Optional[torch.Tensor]) -> torch.Tensor:
        """The MoE window of a wavefront child. An EARLY range (child < K - 1) opens (range 0) or extends the window, puts its
        sub-chunks and yields; it gets its rows back at its hand-off. The LAST range runs THE window (every range's rows,
        :meth:`moe_forward`), hands each early range its rows as their last chunk comes back, and returns its own rows."""
        K = int(getattr(wf, "K", 2))
        if child < K - 1:
            if child == 0:
                sp = self.open_split(wf, layer, h, ids, weights, shared_out)
                wf.pending[layer] = sp
            else:
                sp = wf.pending.get(layer)
                if sp is None:
                    raise FormhpLayerOrderError(f"{_PFO_MARK}: range {child} reached window {layer} before range 0 opened it")
                self.extend_split(sp, child, h, ids, weights, shared_out)
            wf.yield_next()
            part = sp.parts[child]
            if part.out is None:
                raise FormhpForwardError(f"{_PFO_MARK}: window {layer}: range {child} resumed without its rows (no hand-off)")
            out, part.out = part.out, None
            return out
        sp = wf.pending.pop(layer, None)
        if sp is None:
            raise FormhpLayerOrderError(f"{_PFO_MARK}: the last range reached window {layer} before range 0 opened it")
        if len(sp.parts) != K - 1:
            raise FormhpLayerOrderError(f"{_PFO_MARK}: window {layer}: {len(sp.parts)} early ranges of {K - 1} opened it")
        if any((shared_out is None) != (p.shared is None) for p in sp.parts):
            raise FormhpForwardError(f"{_PFO_MARK}: window {layer}: one range has a shared-expert output, another none")
        h_full = torch.cat([p.h for p in sp.parts] + [h], dim=0)
        ids_full = torch.cat([p.ids for p in sp.parts] + [ids.to(sp.parts[0].ids.dtype)], dim=0)
        w_full = torch.cat([p.w for p in sp.parts] + [weights.to(sp.parts[0].w.dtype)], dim=0)
        sh_full = None if shared_out is None else torch.cat(
            [p.shared for p in sp.parts] + [shared_out.to(sp.parts[0].shared.dtype)], dim=0)
        out = self.moe_forward(layer, h_full, ids_full, w_full, shared_out=sh_full, pfo_split=sp)
        # the ranges not handed inside the window (a joined window, or a hand-off withheld): after the whole window, in range
        # order -- exact, without overlap
        for part in sp.parts:
            if part.handed:
                continue
            part.out = out[part.start : part.start + part.n]
            part.handed = True
            t0 = time.perf_counter()
            wf.hand_to(part.r)
            if self.pfovl is not None and sp.early:
                self.pfovl.note_handoff((time.perf_counter() - t0) * 1000.0)
        return out[sp.m :]

    def open_split(self, wf: Any, layer: int, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                   shared_out: Optional[torch.Tensor]):
        """Range 0's half of window ``layer``: stamp the peer-cold owners of the whole window (stream-all: a function of (layer, T)),
        put its first sub-chunks (as far as the slots allow; the rest go out from the owner's window) and leave the window open
        for the next ranges. A window that cannot do that is opened ``join`` (every early range's rows come after the window)."""
        ex = self.exchange
        g = ex.geometry
        L = g.layers_per_round
        cur = self._cursor
        if cur.broken is not None:
            raise FormhpEpochBroken(f"{_PFO_MARK}: the window cursor is broken: {cur.broken!r}")
        if layer not in (cur.next_layer, cur.next_layer + 1):
            raise FormhpLayerOrderError(
                f"{_PFO_MARK}: range A opens window {layer} while the cursor expects {cur.next_layer}")
        round_no = cur.round
        T = int(wf.T)
        plan = plan_chunks(T, g.prefill_sub_chunk_rows)
        if layer == 0:
            self.pass_reckoned()                    # (a short pass right in front of this one: its clocks and its way are read before this one's begin)
            self._refuse_window(T, plan.n_chunks)   # formhp-pfrefuse-1110 S4: the net, before range A's early puts
            self._deal_or_not(round_no)
        sub = g.prefill_sub_chunk_rows
        sp = _pfo.SplitWindow(wf=wf, layer=layer, round_no=round_no, seq=seq_of(round_no, layer, L), T=T, m=0, k_a=0,
                              plan=plan, t_open=time.perf_counter())
        bounds = list(getattr(wf, "bounds", [0, int(h.shape[0]), T]))
        if layer == 0 and self.pfovl is not None:
            self.pfovl.begin(round_no, T, mode="wavefront", m=bounds[1], t0=sp.t_open)
            self.pfovl.ranges = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
        if layer == 0 and cur.next_layer == 0 and (self.round_start is not None or self.lanes is not None):
            # the swap cascade's tick stays ordered before the round's first request (range 0's, now); with lanes the lane opens here
            self._lane_round_start(self.round_start)
            sp.round_started = True
        if layer == 0:
            self._settle_way(T)         # before anybody asks for the threshold and before the first share
        reason = self.split_refusal(T)
        if reason is None and (int(h.shape[0]) != bounds[1] - bounds[0]
                               or any(b % sub != 0 for b in bounds[1:-1]) or not (bounds[-2] < T)):
            reason = "split_rows"
        if reason is None:
            pc = self.peer_cold
            if pc is not None and getattr(pc, "hyb", None) is not None and ids.dim() == 2:
                pc.hyb.top_k = int(ids.shape[1])  # formhp-prefill-1027: before range A freezes the round (assign of layer 0)
            if pc is not None and g.is_prefill_window(T, plan.n_chunks):
                # formhp-pfbal: the early ranges' dense of the next layer (bounds[-2] of T rows) runs on the 5090 INSIDE this
                # window, before the last partials are added -- the water-filling split prices it (fixed_host += dense(T) x
                # dense_overlap)
                self._pfo_bal_overlap(bounds[-2] / float(T))
                arena = getattr(self.cold_stream, "arenas", {}).get(layer, [])
                sp.host_rows = pc.assign(layer, sp.seq, None, arena, T, stream=True, n_cold=-1)
                sp.assigned = True
            sp.early = True
            sp.rlf = self._pfo_relief_open(sp)
        else:
            sp.join_reason = reason
            self._pfo_next = None
        self._pfo_add_part(sp, 0, bounds, h, ids, weights, shared_out)
        if sp.early:
            self._pfo_next = sp
            self._pfo_flush(sp)
        if self.pfovl is not None:
            # formhp-pfpipe-1027: range 0's own window work inside its hand-off (stamp + early puts); handoff - open = its dense
            self.pfovl.open_ms += (time.perf_counter() - sp.t_open) * 1000.0
        return sp

    #: FORMHP-PFRELIEF-COLD: the round whose experts of host RAM the partner cards compute although nobody is relieved in it
    _cold_given: int = -1

    def _gives_cold(self, round_no: int, T: int, n_chunks: int, may: bool) -> bool:
        """FORMHP-PFRELIEF-COLD, the first window of a prompt pass in which no seat is relieved: do the partner cards compute its experts of host RAM (``PfRelief.gives_cold``)? ``may``: the window's cold experts
        go through this card's stream. No window of the round then reads its routes back; the pass's time is no price of either way of the stream."""
        ask, g, cs = getattr(self.pf_relief, "gives_cold", None), self.exchange.geometry, self.cold_stream
        if ask is None or not may or not g.is_prefill_window(T, n_chunks):      # (a decode round's width: the partner cards run it as one)
            return False
        pol = getattr(cs, "policy", None)
        used = 1.0 if pol is None or T >= int(getattr(cs, "stream_all_min", 1 << 30)) else float(pol.f_of(T))
        try:
            got = bool(ask(round_no, n_chunks, _window_peers(self.exchange, T, n_chunks), used))
        except Exception as exc:  # noqa: BLE001 -- named: this card loads them, as before
            self.pf_relief.note_open_failure(0, exc)
            return False
        if got and pol is not None:
            pol.leave_out(T)
        return got

    def _pf_sit_out(self, round_no: int, layer: int, T: int, n_chunks: int, cpu_ok: bool, wave: bool, cold_may: Optional[bool] = None) -> None:
        """qwen-uebertrag-1223 (q14): before the first request of a prefill pass -- which partner cards have nothing to do in ALL of it, because the prefill relief hands every expert they
        hold to the others (``PfRelief.covers_pass``)? The pass runs without them (``FormhpExchangeV2.sit_out``). Asked at every pass, so a card that sat one out takes part in the next
        again unless it is covered there too. A stage's pass (a layer range of its own) asks nobody to sit out."""
        if layer != 0:
            return
        self._cold_given = -1
        ex = self.exchange
        sit = getattr(ex, "sit_out", None)
        if sit is None:
            return
        sit(round_no, ())
        rl = self.pf_relief
        ask = getattr(rl, "covers_pass", None)
        if ask is None or self._cursor._range is not None:
            return
        try:
            who = ask(round_no, n_chunks, _window_peers(ex, T, n_chunks), cpu_ok=cpu_ok, wave=wave, rows=T)
        except Exception as exc:  # noqa: BLE001 -- named: everybody takes part, as before
            rl.note_open_failure(0, exc)
            rl.promise_nothing()
            return
        if who:
            sit(round_no, who)
        elif self._gives_cold(round_no, T, n_chunks, cpu_ok if cold_may is None else cold_may):
            self._cold_given = round_no

    def _pf_relief_kept(self, round_no: int, layer: int, exc: BaseException) -> None:
        """q14: a window of a pass some card sits out could not be relieved. Nobody computes that card's experts then: the pass ends here, by name, never with a short sum."""
        kept = getattr(self.pf_relief, "promised", None)
        if kept is not None and kept(round_no):
            raise FormhpForwardError(f"window {layer} of round {round_no}: the cards {list(kept(round_no))} sit this pass out and their experts of this layer could not be handed to "
                                     f"the partner cards ({type(exc).__name__}: {exc})") from exc

    def _pfo_relief_open(self, sp: Any) -> Any:
        """qwen-uebertrag-1223 (q9): the prefill relief of a wavefront window, opened by range A before its first early put. What is relieved follows from the tier
        map and the ring, not from the routes, so nothing of the other ranges is needed. None = not relieved, the reason counted by the relief."""
        rl = self.pf_relief
        if rl is None:
            return None
        cs = self.cold_stream
        cpu_ok = self.peer_cold is None and cs is not None      # an early window is a stream-all one (split_refusal): no door, no CPU split
        if cpu_ok and getattr(rl, "cpu_store", None) is not None and getattr(cs, "next_rows", False) is None:
            cs.next_rows = rl.next_cpu_rows                      # the stream's prefetch of layer + 1 queues the host's share only
        self._pf_sit_out(sp.round_no, sp.layer, sp.T, sp.plan.n_chunks, cpu_ok, wave=True)
        try:
            return rl.open_window(sp.round_no, sp.layer, sp.plan.n_chunks, _window_peers(self.exchange, sp.T, sp.plan.n_chunks), cpu_ok=cpu_ok, wave=True)
        except Exception as exc:  # noqa: BLE001 -- named fall-back: nothing was masked yet, every seat computes its experts
            self._pf_relief_kept(sp.round_no, sp.layer, exc)
            rl.note_open_failure(sp.layer, exc)
            return None

    def _pfo_relief_rows(self, sp: Any, part: Any) -> None:
        """q9: one range's masked rows for the relieved seats, on the stream that made its wire tensors (before ``ready_ev`` is recorded)."""
        rl = self.pf_relief
        try:
            part.wire, _ = rl.payloads(sp.rlf, part.ids32, part.w32)
            rl.arm(sp.rlf)
        except Exception as exc:
            self._pf_relief_kept(sp.round_no, sp.layer, exc)
            if part.r == 0:      # nothing went out yet: the window as if it had never been opened
                rl.withdraw(sp.rlf, exc)
                part.wire = sp.rlf = None
                return
            raise FormhpForwardError(f"{_PFO_MARK}: window {sp.layer}: range {part.r}'s masked rows could not be built after range 0's went out "
                                     f"({type(exc).__name__}: {exc})") from exc

    def extend_split(self, sp: Any, r: int, h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                     shared_out: Optional[torch.Tensor]) -> None:
        """formhp-pfpipe-1027: early range ``r`` (1 .. K-2) adds its rows to the open window and puts its sub-chunks as far as the
        slots allow (the rest go out from the owner's window)."""
        t0 = time.perf_counter()
        if len(sp.parts) != r:
            raise FormhpLayerOrderError(f"{_PFO_MARK}: range {r} extends window {sp.layer} after {len(sp.parts)} ranges")
        bounds = list(sp.wf.bounds)
        if int(h.shape[0]) != bounds[r + 1] - bounds[r]:
            raise FormhpForwardError(f"{_PFO_MARK}: window {sp.layer}: range {r} brings {int(h.shape[0])} rows, its cut "
                                     f"says {bounds[r + 1] - bounds[r]}")
        self._pfo_add_part(sp, r, bounds, h, ids, weights, shared_out)
        if sp.early:
            self._pfo_flush(sp)
        if self.pfovl is not None:
            self.pfovl.open_ms += (time.perf_counter() - t0) * 1000.0

    def _pfo_add_part(self, sp: Any, r: int, bounds: List[int], h: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                      shared_out: Optional[torch.Tensor]) -> None:
        g = self.exchange.geometry
        sub = g.prefill_sub_chunk_rows
        start, n = int(bounds[r]), int(h.shape[0])
        part = _pfo.RangePart(r=r, start=start, n=n, k0=start // sub, k1=-(-(start + n) // sub), h=h, ids=ids, w=weights,
                              shared=shared_out)
        if sp.early:
            _ln = getattr(self, "_pf_line", None)
            if _ln is not None and _ln.on:
                _ln.mark(int(sp.layer), f"early{r}")            # range r's dense of this layer is over: its rows go out ahead of the window
            part.h_wire = h.to(self.exchange.dtype).contiguous()
            part.ids32 = ids.to(torch.int32).contiguous()
            part.w32 = weights.to(torch.float32).contiguous()
            if sp.rlf is not None:
                self._pfo_relief_rows(sp, part)
            # formhp-routerids-1109: the producer's point, taken HERE on the stream that made the wire tensors (the range's compute stream); the
            # first early put waits on it from whichever context it is issued (an idle flush inside a put-stream credit spin included)
            part.ready_ev = _pfo_ready_event(part.h_wire)
            part.light = self._pfo_light(sp, part)
            sp.k_pre = part.k1  # every chunk of the parts so far may go early (as the slots allow)
        sp.parts.append(part)
        sp.m = start + n
        sp.k_a = part.k1

    def _pfo_light(self, sp: Any, part: Any) -> Any:
        """ds41-1228 (FORMHP-PFHYB-RANGES, formhp_pfhyb.LightByRange): the CPU's part of an early range's rows, on its way as soon as the range is through its router. None = the window's one job covers them, as
        before: nothing left out of the stream, a relieved window, the switch, a failure (the window tries again over all rows and names it)."""
        from flliper.srt.layers.moe.formhp_pfhyb import ranges_on

        pc = self.peer_cold
        if (not sp.assigned or sp.rlf is not None or pc is None or getattr(pc, "hyb", None) is None or self.cpu_split is None or not _env_flag("FLLIPER_FORMHP_PFHYB_AHEAD", True) or not ranges_on()
                or any(p.light is None for p in sp.parts)):
            return None
        drop = pc.dropped_of(sp.layer, sp.T)
        if not drop:
            return None
        try:
            slots, w = self._ram_lookups(sp.layer, part.ids32, part.w32)
            io = self._hyb_io().begin(slots, w, part.h_wire)
        except Exception:  # noqa: BLE001 -- see above
            return None
        return self._hyb_residual(sp.layer, sp.round_no, part.n, int(part.h_wire.shape[1]), part.h_wire, slots, w, io, drop, None, None, part.h_wire.device, ahead=True,
                                  at=dict(first=part.start, n=part.r, sum=sp.light_sum, last=False))

    def _ram_lookups(self, layer: int, ids32: torch.Tensor, w32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """These rows' lookups of experts in host RAM -> (the expert's row there, -1 = another tier's; its weight), on the card, without a wait: what the window's own classification says of the same rows."""
        tmap = self.tier_map
        if self.pf_cpp:
            from flliper.srt.layers.moe import formhp_pfcpp

            got = formhp_pfcpp.peer_classify(tmap, layer, ids32, w32, TIER_HOST, torch.zeros((1,), dtype=torch.int64, device=ids32.device))      # (ids out of range: the window counts them)
            if got is not None:
                return got[2], got[3]
        return tier_inputs(tmap.classify(layer, ids32.long().clamp(0, tmap.num_experts - 1), check=False), TIER_CPU, w32)

    def _pfo_bal_overlap(self, frac: Optional[float]) -> None:
        """Feed the prefill balancer (formhp_pfbal, ``HostPeerCold.bal.dense_overlap``): the share of the host's dense layers that
        runs inside a window -- ``m / T`` in a wavefront round, the configured value otherwise."""
        bal = getattr(self.peer_cold, "bal", None) if self.peer_cold is not None else None
        if bal is None or not hasattr(bal, "dense_overlap"):
            return
        base = getattr(self, "_pfo_bal_base", None)
        if base is None:
            base = self._pfo_bal_base = float(bal.dense_overlap)
        bal.dense_overlap = base if frac is None else max(base, min(1.0, float(frac)))

    def _collect_whole(self, round_no: int, plan: Any, device: Any) -> bool:
        """nemochonk-1223 FORMHP-COLLECT-WINDOW: does this prefill round queue its answers with its requests (:meth:`FormhpExchangeV2.collect_window_begin`; answered once per round)? A round whose
        partners compute cold shares does not: a share that failed is named on the board while the answers come in, and the thread asks for it chunk by chunk."""
        if getattr(self, "peer_cold", None) is not None:
            return False
        if torch.device(device).type == "cuda" and not getattr(self, "prefill_put_stream", False):
            return False    # the requests go out on the compute stream: a request that waits for an answer would hold this card's own work up
        f = getattr(self.exchange, "collect_window_begin", None)
        return bool(f is not None and f(round_no, plan, device))

    def _send_window(self, round_no: int, plan: Any, device: Any, streams: Dict[int, Any]) -> Any:
        """nemochonk-1224 FORMHP-SEND-WINDOW: who takes whole ranges of this prefill round's requests (:meth:`FormhpExchangeV2.send_window_begin`; answered once per round), None = nobody."""
        f = getattr(self.exchange, "send_window_begin", None)
        return f(round_no, plan, device, streams) if f is not None else None

    def _pfo_slot_free(self, chunk_k: int) -> bool:
        """May chunk ``chunk_k`` of the NEXT window be put now? See :meth:`_pfo_slot_state` (None = not yet)."""
        return FormhpHostRuntime._pfo_slot_state(self, chunk_k) is not None

    def _pfo_slot_state(self, chunk_k: int) -> Optional[str]:
        """May chunk ``chunk_k`` of the NEXT window be put now? ``"free"``: every chunk of the window being collected that uses the
        same slot (``chunk_k % depth``) was collected -- its request slot (peer side) and partial slot (host side) are free, the
        guarantee the sequential window had because it put nothing before the previous window was fully collected.

        formhp-pfpipe-1027 XWIN-CREDIT (push partials, ``exchange.xwin_credit``): ``"xwin"`` when the last such chunk is not
        collected yet but EVERY 3080's partial of it has arrived -- so each 3080 read that request (its request slot is free) --
        and the 3080 itself waits for the host's consumed flag before its next partial overwrites the host slot
        (``FormhpExchangeV2.send_partial``). The early puts of range A then reach the 3080s during the hand-off instead of after
        range B's collects (formb111/112: deferred_puts 94 of 94 per 8k round). Pulled partials (R1 out-slots, reused without a
        cross-window credit) keep the collected-only rule. None = not yet.

        formhp-xwincredit-1109 F-A: under the device collect (S-E5) "collected" means QUEUED on the seat chains, not "every seat's partial is in"
        (the premise of the sequential window); ``"dev"`` is the verdict of a slot whose last occupant is collected on the host side but at least one
        seat's link has not run on the card: the put may be issued if each seat's put stream first waits, on the card, for that seat's link."""
        st = self._pfo_coll
        if st is None:
            return "free"
        r, l, n, last = st
        ex = self.exchange
        g = ex.geometry
        pull = bool(getattr(ex, "pull", False)) and int(getattr(g, "pull_depth", 0) or 0) > 0
        xwin = (not pull) and bool(getattr(ex, "xwin_credit", False)) and hasattr(ex, "partial_arrived")
        verdict = "free"
        D = int(g.buffer_depth)
        s = int(chunk_k) % D
        js = [j for j in range(n) if j % D == s]
        if js and js[-1] > last:
            if not xwin:
                return None
            j = js[-1]  # in-order peers: the last occupant's partial implies every earlier one on the slot
            if not all(ex.partial_arrived(p, r, l, j) for p in _window_peers(ex, None, None)):  # S5c: the prefill seats
                return None
            verdict = "xwin"
        elif js:
            # formhp-xwincredit-1109 F-A (230v7x9): "collected" is only QUEUED under the device collect (S-E5 DEVCOLLECT) -- the seat's partial of the
            # slot's last occupant may not exist yet, i.e. the seat may not have READ that request. ``"dev"`` = free once the put stream has waited,
            # on the card, for the seats' links of it (``dc_order_after_read`` in _pfo_flush_body); no host wait, no poll.
            pend = getattr(ex, "dc_slot_pending", None)
            if pend is not None and pend(_window_peers(ex, None, None), r, l, js[-1]):
                verdict = "dev"
        if pull:
            P = int(g.pull_depth)  # formhp-pfbal R1: the peer's out-slot ``chunk % pull_depth`` is reused without credit too
            s = int(chunk_k) % P
            js = [j for j in range(n) if j % P == s]
            if js and js[-1] > last:
                return None
        return verdict

    def _seat_rows_open(self, peers: Sequence[int], streams: Mapping[int, Any], round_no: int, layer: int, first: int, n_chunks: int, ids_of: Callable[[int], torch.Tensor]) -> None:
        """qwen-uebertrag-1223 (FORMHP-SEATPUT): the sub-chunks from ``first`` on go out next, ``ids_of(peer)`` = a seat's own rows of them. A compact seat's are looked at once, all together, on its
        put stream (``FormhpExchangeV2.compact_open``), instead of sub-chunk by sub-chunk with some twenty kernels each."""
        ex = self.exchange
        compact, fn = getattr(ex, "_compact", None), getattr(ex, "compact_open", None)
        if not compact or fn is None:
            return
        for peer in peers:
            if peer in compact and streams.get(peer) is not None:
                with torch.cuda.stream(streams[peer]):
                    fn(peer, round_no, layer, first, n_chunks, ids_of(peer))

    def _pfo_idle_flush(self) -> None:
        """formhp-pfpipe-1027: while the window owner spins on a partial, the next window's early range chunks whose slot became
        free go out (their 3080 has nothing else queued once the current window's chunks are done)."""
        nxt, st = self._pfo_next, self._pfo_coll
        if nxt is None or st is None or getattr(self, "_pfo_flushing", False):
            return
        if not nxt.early or nxt.placed >= nxt.k_pre or nxt.round_no != st[0] or nxt.layer != st[1] + 1:
            return
        n = self._pfo_flush(nxt, deferred=True)
        if n and self.pfovl is not None:
            self.pfovl.idle_puts += n

    def _pfo_flush(self, sp: Any, deferred: bool = False) -> int:
        """Put range A's early sub-chunks of ``sp`` in order while their slot is free; returns how many went out now."""
        if not sp.early or sp.placed >= sp.k_pre or getattr(self, "_pfo_flushing", False):
            return 0
        self._pfo_flushing = True  # a put's spin calls the idle work: never a nested flush of the same window from there
        try:
            return self._pfo_flush_body(sp, deferred)
        finally:
            self._pfo_flushing = False

    def _pfo_flush_body(self, sp: Any, deferred: bool) -> int:
        ex = self.exchange
        g = ex.geometry
        bounds = sp.bounds()
        D = int(g.buffer_depth)
        peers = _window_peers(ex, None, None)  # formhp-v100-1106 S5c: range A's early puts are prefill -- the prefill seats
        streams: Dict[int, Any] = {}
        snd = None          # nemochonk-1224: ... and does it send whole ranges in one call
        n0 = sp.placed
        whole = None        # nemochonk-1223: does the round queue its answers with its requests (asked with the first chunk that can go out)
        while sp.placed < sp.k_pre:
            k = sp.placed
            part = sp.part_of_chunk(k)
            if part is None or part.h_wire is None:
                break
            if whole is None:
                whole = FormhpHostRuntime._collect_whole(self, sp.round_no, sp.plan, part.h_wire.device)
                streams = {p: self._put_stream_for(part.h_wire, p) for p in peers}
                if any(st is None for st in streams.values()):
                    streams = {}
                snd = FormhpHostRuntime._send_window(self, sp.round_no, sp.plan, part.h_wire.device, streams)
            if snd is not None and (whole or k < D):
                n = FormhpHostRuntime._pfo_put_range(self, sp, part, snd, whole, peers, streams)
                if not n:
                    break
                continue
            credit_known = False
            if k >= D and whole:
                # the answer to chunk k - D is queued behind its request: the put streams wait, on the card, for the event that says this seat has read it
                ex.collect_window_queue(sp.round_no, sp.layer, k)
                state, credit_known = "read", True
            elif k >= D:
                # formhp-pfpipe-1027: inside the window, chunk k - D held the slot -- every 3080 must have READ it (its partial of
                # it arrived); an early range never spins on a credit here (the owner's window puts it otherwise)
                if not all(ex.put_ready(p, sp.round_no, sp.layer, k) for p in peers):
                    break
                state, credit_known = "free", True
            else:
                state = self._pfo_slot_state(k)
                if state is None:
                    break
            if streams and not part.rows_ready:
                # formhp-routerids-1109: the event of the PRODUCER (recorded in _pfo_add_part), never one recorded here: this flush also runs
                # from ex.idle inside a put's credit spin (place_until -> _put_one -> torch.cuda.stream(put stream) -> place_request_chunk ->
                # _spin_flag -> _pfo_idle_flush), where the current stream is a PUT stream -- an event there orders nothing against the
                # range's router / wire conversion still queued on the compute stream (230v7w2 round 42836: one chunk of garbage ids)
                ev = part.ready_ev
                if ev is None:
                    raise FormhpForwardError(
                        f"{_PFO_MARK}: window {sp.layer}: range {part.r}'s wire rows carry no producer event (made outside _pfo_add_part): "
                        "an early put would not be ordered after the router that wrote them")
                for st in set(streams.values()):
                    st.wait_event(ev)
                # formhp-pendfree-1104: range A's early-put copy, released when its window opens (no early put after k_pre = placed)
                FormhpHostRuntime._pfo_hold_rows(self, part, set(streams.values()))
                part.rows_ready = True
                _s0 = int(bounds[k][0]) - int(part.start)
                self._seat_rows_open(peers, streams, sp.round_no, sp.layer, k, sp.plan.n_chunks, lambda p: (part.wire or {}).get(p, (part.ids32, part.w32))[0][_s0:])
            if state == "xwin" and self.pfovl is not None:
                self.pfovl.xwin_puts += 1
            hold_win = (sp.round_no, sp.layer, k - D) if state == "read" else None
            if state == "dev":
                # formhp-xwincredit-1109 F-A: the window whose last occupant of this slot the seats' links still have to read out
                r_, l_, n_, _last = self._pfo_coll
                hold_win = (r_, l_, max(j for j in range(n_) if j % D == k % D))
            elif state == "xwin" and hasattr(ex, "xwc_note"):
                ex.xwc_note("host_checked")   # the seats' partials were in at the host: no device edge needed
            if k == 0 and self.pfovl is not None:
                self.pfovl.first_put(time.perf_counter())
            s, c = bounds[k]
            o = s - part.start
            _rts = getattr(self, "_rts", None) if k == 0 else None   # formhp-rtsplit-1106: range A's early puts are the window's first put
            for peer in peers:
                ids_p, w_p = (part.wire or {}).get(peer, (part.ids32, part.w32))    # q9: a relieved seat's rows carry its relieved lookups masked
                if _rts is not None:
                    _rts.put_begin(sp.round_no, sp.layer, ex.geometry.seat_of(peer))
                with (torch.cuda.stream(streams[peer]) if streams else contextlib.nullcontext()):
                    if hold_win is not None:   # formhp-xwincredit-1109 F-A: this seat's put stream waits for the seat's read of the previous occupant
                        ex.dc_order_after_read(peer, *hold_win)
                    ex.place_request_chunk(peer, part.h_wire[o : o + c], ids_p[o : o + c], w_p[o : o + c],
                                           sp.round_no, sp.layer, k, sp.plan.n_chunks, deadline_s=self.deadline_s,
                                           credit_known=credit_known)
                    _pfline.side(sp.layer, f"sent{k}>{g.seat_of(peer)}")
                if _rts is not None:
                    _rts.put_end(sp.round_no, sp.layer, ex.geometry.seat_of(peer))
                self._rec("put_request", sp.round_no, sp.layer, k, sp.seq, c, sp.plan.n_chunks, peer)
            sp.placed += 1
            sp.t_put_end = time.perf_counter()
        if whole and sp.placed > n0:
            ex.collect_window_queue(sp.round_no, sp.layer, sp.placed)
        if self.pfovl is not None and deferred and sp.placed > n0:
            self.pfovl.deferred_puts += sp.placed - n0
        return sp.placed - n0

    def _pfo_hold_rows(self, part: Any, streams: Any) -> None:
        """formhp-pendfree-1104: a range's early rows stay alive until ``streams`` have read them; given back when the range's window opens."""
        if part.pendfree is None:
            part.pendfree = _hold_put_payload((part.h_wire, part.ids32, part.w32, *(t for iw in (part.wire or {}).values() for t in iw)), streams, 0)

    def _pfo_put_range(self, sp: Any, part: Any, snd: Any, whole: bool, peers: Sequence[int], streams: Dict[int, Any]) -> int:
        """nemochonk-1224 FORMHP-SEND-WINDOW: the early sub-chunks of ``part`` that can go now, in one call -- by the slot rule of the way below: one of the first ``depth`` as soon as the window
        before is out of its slot (:meth:`_pfo_slot_state`), a later one where the round queues its answers with its requests. -> how many went out."""
        ex = self.exchange
        D, bounds = int(ex.geometry.buffer_depth), sp.bounds()
        k0, k1, end = sp.placed, sp.placed, min(sp.k_pre, part.k1)
        behind: Dict[int, Tuple[int, int, int]] = {}
        while k1 < end:
            if k1 >= D:
                if not whole:
                    break
            else:
                state = self._pfo_slot_state(k1)
                if state is None:
                    break
                if state == "dev":        # the card has to see the seats' answers to the slot's last occupant first
                    r_, l_, n_, _last = self._pfo_coll
                    behind[k1] = (r_, l_, max(j for j in range(n_) if j % D == k1 % D))
                elif state == "xwin":
                    if self.pfovl is not None:
                        self.pfovl.xwin_puts += 1
                    if hasattr(ex, "xwc_note"):
                        ex.xwc_note("host_checked")
            k1 += 1
        if k1 == k0:
            return 0
        if streams:
            if part.ready_ev is None:
                raise FormhpForwardError(f"{_PFO_MARK}: window {sp.layer}: range {part.r}'s wire rows carry no producer event (made outside _pfo_add_part): an early put would not be ordered after "
                                         "the router that wrote them")
            FormhpHostRuntime._pfo_hold_rows(self, part, set(streams.values()) | set(snd.streams.values()))
        if k0 == 0 and self.pfovl is not None:
            self.pfovl.first_put(time.perf_counter())
        _rts = getattr(self, "_rts", None) if k0 == 0 else None
        for peer in peers if _rts is not None else ():
            _rts.put_begin(sp.round_no, sp.layer, ex.geometry.seat_of(peer))
        o, e = bounds[k0][0] - part.start, bounds[k1 - 1][0] + bounds[k1 - 1][1] - part.start

        def rows_of(peer: int) -> Tuple[torch.Tensor, torch.Tensor]:
            ids_p, w_p = (part.wire or {}).get(peer, (part.ids32, part.w32))    # q9: a relieved seat's rows carry its relieved lookups masked
            return ids_p[o:e], w_p[o:e]

        snd.put(sp.round_no, sp.layer, peers, k0, k1, sp.plan.n_chunks, part.h_wire[o:e], rows_of, part.ready_ev if streams else None, behind)
        for peer in peers if _rts is not None else ():
            _rts.put_end(sp.round_no, sp.layer, ex.geometry.seat_of(peer))
        for k in range(k0, k1) if getattr(self, "trace", None) is not None else ():
            for peer in peers:
                self._rec("put_request", sp.round_no, sp.layer, k, sp.seq, bounds[k][1], sp.plan.n_chunks, peer)
        sp.placed = k1
        sp.t_put_end = time.perf_counter()
        return k1 - k0

    def _pfo_window_open(self, layer: int, round_no: int, T: int, sp: Any) -> None:
        """A prefill window starts its own puts (range B's, or all of a sequential window's). From here the window's own
        ``place_until`` owns every chunk not yet put: the open range-A state is closed (no early put of it can follow)."""
        now = time.perf_counter()
        # formhp-pfpipe-1027: the window is "being collected" from its start (no chunk collected yet): an early put of the next
        # window from here on obeys the slot rule against THIS window, never the "nothing outstanding" shortcut
        self._pfo_coll = (round_no, layer, -(-int(T) // self.exchange.geometry.prefill_sub_chunk_rows), -1)
        if sp is not None:
            sp.k_pre = sp.placed
            sp.t_first_collect = now  # range B's dense of this layer ran between A's puts and here (the overlap)
            for part in getattr(sp, "parts", ()):  # formhp-pendfree-1104: no early put of these parts can follow (k_pre = placed)
                tk, part.pendfree = getattr(part, "pendfree", None), None
                _pendfree.release(tk)
            if self._pfo_next is sp:
                self._pfo_next = None
        clk = self.pfovl
        if clk is None:
            return
        if layer == 0 and not (clk.active and clk.round_no == round_no and clk.mode == "wavefront"):
            clk.begin(round_no, T, mode="sequential")
            r = _pfo.take_pending_reason()
            clk.reason = r if r else ("below_min_rows" if T < _pfo.NAME_MIN_ROWS else "not_offered")
        if sp is None or not sp.early or sp.placed == 0:
            clk.first_put(now)

    def _pfo_after_collect(self, layer: int, round_no: int, k: int, plan: Any, sp: Any, total: torch.Tensor,
                           cold_partial: Optional[torch.Tensor], light_partial: Optional[torch.Tensor], dtype: Any,
                           ticket: Any = None, queued: bool = False) -> None:
        """After chunk ``k`` of window ``layer`` was collected (and the window's own next chunk put): put the next window's early
        chunks whose slot this freed, then -- once the next early range's last chunk is in -- hand that range its rows and the
        baton (ranges in order; a withheld hand-off sends this and every later range to after the window). ``queued``
        (nemochonk-1223): every chunk of the window is queued on the card already, not only ``k``."""
        self._pfo_coll = (round_no, layer, plan.n_chunks, plan.n_chunks - 1 if queued else k)
        nxt = self._pfo_next
        if nxt is not None and nxt is not sp and nxt.early and nxt.round_no == round_no and nxt.layer == layer + 1:
            self._pfo_flush(nxt, deferred=True)
        if sp is None or not sp.early or sp.join_reason:
            return
        part = sp.next_unhanded()
        if part is None or k != part.k1 - 1:
            return
        if ticket is not None and int(getattr(ticket, "rows", 0) or 0) > 0:
            sp.join_reason = "door_rows"
            return  # the CPU door computes rows of this window: its partial comes after the loop
        if self._pfo_peer_cold_failed(layer, sp, part.k1):
            sp.join_reason = "peer_cold_failed"
            return  # the range's rows get the host's recompute of the failed share after the loop: hand-off after the window
        s0, n = part.start, part.n
        a = total[s0 : s0 + n]
        view = True
        if cold_partial is not None:
            a = a + cold_partial[s0 : s0 + n].to(total.device)
            view = False
        hand = getattr(self, "_bal_hand", None)
        h0 = hand[0]() if hand else None
        own, at = None, s0
        if hasattr(light_partial, "of"):            # ds41-1228 (FORMHP-PFHYB-RANGES): the job of this range's rows alone, counted from its first; it covers every expert the window left out
            own = light_partial = light_partial.of(part)
            at = 0
        if light_partial is not None and hasattr(light_partial, "resolve"):
            light_partial = light_partial.resolve()  # formhp-prefill3-1027: join the hybrid's CPU part only here
        if light_partial is not None:
            if hasattr(light_partial, "range_added"):  # formhp-prefill-1027: the hybrid's compact CPU part (no host read)
                a = light_partial.range_added(a.clone() if view else a, at, n)
            else:
                a = a + light_partial[at : at + n].to(device=total.device, dtype=total.dtype)
        if own is not None:
            own.added()                             # (FORMHP-PASS-TALLY: these rows go on with it in them)
        part.out = a.to(dtype)
        part.handed = True
        ex = self.exchange
        pull_ahead = getattr(ex, "pull_ahead", None)
        if pull_ahead is not None:
            # formhp-pfcollect-1027 FORMHP-PULL-AHEAD (P2): the later chunks' reads run while the handed range runs its dense of
            # the next layer (the hand-off below) instead of after it
            pull_ahead(round_no, layer, plan, k + 1, device=total.device)
        t0 = time.perf_counter()
        idle, ex.idle = getattr(ex, "idle", None), None  # formhp-pfbal R2/R3 belong to THIS window's loop, not to the range's code
        _ln = getattr(self, "_pf_line", None)
        _mk = _ln.mark if (_ln is not None and _ln.on) else None
        if _mk is not None:
            _mk(layer, f"hand{part.r}")
        try:
            sp.wf.hand_to(part.r)  # the range: its dense of the next layer + its early puts of the next window, while the 3080s run on
        finally:
            ex.idle = idle
        if hand:
            hand[1].append((h0, hand[0]()))
        if _mk is not None:
            _mk(layer, f"back{part.r}")
        if self.pfovl is not None:
            self.pfovl.note_handoff((time.perf_counter() - t0) * 1000.0)

    def _peer_cold_said(self, layer: int, seq: int, chunks: int) -> None:
        """Until every partner with a share of this window's experts in host RAM has said what became of it in its first ``chunks`` answers (``HostPeerCold.unsaid``). Answers that are in have said it. Where
        they are only queued on the card the partner says it as soon as it has launched its part, while this card still has its own to compute."""
        pc = self.peer_cold
        unsaid = getattr(pc, "unsaid", None)
        card = unsaid(layer, seq, chunks) if unsaid is not None else None
        if card is None:
            return
        t0, ex = time.perf_counter(), self.exchange

        def said() -> bool:
            if unsaid(layer, seq, chunks) is None:
                return True
            time.sleep(0)                                      # (this process's other threads have their turn)
            return False

        ex._spin(said, counterparty=ex._seat_rank(card - 1), kind="cold share", deadline_s=self.deadline_s,
                 expectation=f"seq {seq}: what became of its experts of host RAM in {chunks} answers")
        pc.waited((time.perf_counter() - t0) * 1000.0)

    def _pfo_peer_cold_failed(self, layer: int, sp: Any, k_end: Optional[int] = None) -> bool:
        """Did a 3080 report its cold share of this window failed from a chunk before ``k_end`` on (the handed range's chunks;
        default range A's) (``formhp_peer_cold`` fail board)?
        Read without counting (the window's own ``failures`` call after the loop counts it)."""
        pc = self.peer_cold
        share = getattr(pc, "share", None) if pc is not None else None
        fail = getattr(share, "fail", None)
        if fail is None:
            return False
        FormhpHostRuntime._peer_cold_said(self, layer, int(sp.seq), sp.k_a if k_end is None else int(k_end))
        try:
            for seat in range(len(fail)):   # formhp-npeer-1104: every peer seat's failure word (v2: 2)
                s, k0 = (int(v) for v in fail[seat, layer])
                if s == int(sp.seq) + 1 and 0 <= k0 < (sp.k_a if k_end is None else int(k_end)):
                    return True
        except Exception:  # noqa: BLE001 -- an unreadable board: assume a failure (exact, no early hand-off)
            return True
        return False

    def _pfo_window_collected(self, round_no: int, layer: int, plan: Any, xchg_wait_ms: float) -> None:
        # formhp-xwincredit-1109 F-A: under the device collect "every chunk collected" is "every chunk queued": while a seat's link of this window
        # has not run on the card the slot state stays (all collected, last = n - 1) and the next window's early puts take the "dev" verdict of
        # _pfo_slot_state; None ("nothing outstanding") only when no link of the window is pending (always so for the host collect)
        pend = getattr(self.exchange, "dc_window_pending", None)
        if pend is not None and pend(round_no, layer):
            self._pfo_coll = (round_no, layer, plan.n_chunks, plan.n_chunks - 1)
        else:
            self._pfo_coll = None
        nxt = self._pfo_next
        if nxt is not None and nxt.early and nxt.round_no == round_no and nxt.layer == layer + 1:
            self._pfo_flush(nxt, deferred=True)  # every slot is free now
        elif nxt is not None and not (nxt.round_no == round_no and nxt.layer > layer):
            self._pfo_next = None  # a stale range-A state (its round ended without its window): never put from it
        if self.pfovl is not None:
            self.pfovl.window_done(time.perf_counter(), xchg_wait_ms)

    #: formhp-pfcpp-1026: a routed window's rows ride the split's one device->host read when they are at most this many bytes
    PF_SPLIT_H_BYTES = 4 << 20

    def _rts_host(self, pc: Any):
        """formhp-rtsplit-1106: the FORMHP-RTSPLIT recorder of this host (created on the first prefill window, None = off)."""
        r = getattr(self, "_rts", False)
        if r is False:
            from flliper.srt import formhp_rtsplit as _rtsm

            r = _rtsm.host(str(getattr(getattr(pc, "share", None), "path", "") or ""))
            self._rts = r
        return r

    def _pfbal_end_round(self, pc: Any, pclk: Any, split: Mapping[str, int], round_no: int, L: int, H: int, n_peers: int) -> None:
        """formhp-pfbal-1026: the round's FORMHP-PFBAL line and the round trip the next round's split prices (after the prefill
        clock synchronized: the window marks resolve without a wait)."""
        try:
            from flliper.srt.environ import envs
            from flliper.srt.layers.moe.formhp_peer_cold import ST_CAP, card_name, tier_of_card

            caps_t = self.tier_map.tier_capacities()
            n_cards = int(getattr(getattr(pc, "share", None), "n_cards", 3))   # formhp-npeer-1104: the board's cards
            resident = {card_name(c): (caps_t.get(tier_of_card(c), 0) if tier_of_card(c) is not None else 0) for c in range(n_cards)}
            T = int(pclk.tokens)
            ms = pclk.ms
            host_meas = (float(ms.get("host_tier", 0.0)) + float(ms.get("cold_convert", 0.0)) + float(ms.get("cold_compute", 0.0))
                         + float(ms.get("cold_wait", 0.0)))
            # the 5090's ingress this round: its cold copies + the 3080s' partials re-uploaded (to_host host_staged, bf16 wire)
            part_bytes = float(n_peers) * T * H * 2 * L
            ingress = float(ms.get("cold_h2d", 0.0)) + part_bytes / (float(envs.FLLIPER_FORMHP_UPLINK_GBPS.get()) * 1e6)
            tab = pc._tab if pc._tab is not None else pc.rates.table()
            windows = L
            room = 0
            if int(split.get("host", 0)) > 0:  # the 3080s could still take cold rows the host streamed
                for c in range(1, int(tab.shape[0])):
                    room += max(0, int(tab[c, ST_CAP]) * windows - int(split.get(card_name(c), 0)))
                if T >= pc.stream_all_min and pc.stream_all_host_only:
                    room = 0
            bal = pc.bal
            capped = sum(1 for v in pc.capped_by_layer.values() if v)
            try:  # the round's dense layers on the host card (the solve's dense term when they run inside a window)
                bal.note_dense(float(pclk._split().get("dense_card", 0.0)), T, max(1.0, self._pf_walked / max(1, T)))
            except Exception:  # noqa: BLE001
                pass
            bal.end_round(round_no=round_no, tokens=T, wall_ms=bal.round_wall_ms(),
                          mode=_pfbal_mode(T, pc), split=split, resident=resident,
                          host_meas_ms=host_meas, host_ingress_ms=ingress, rates=tab,
                          blob_bytes=int(getattr(pc.share, "expert_bytes", 0)), peers_cold_room=room, cap_bound=capped, windows=windows)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the window
            logger.exception("FORMHP-PFBAL: the line could not be built")

    def _cpu_split_window(self, layer: int, T: int, h_wire: torch.Tensor, cpu_slots: torch.Tensor, cpu_w: torch.Tensor):
        """formhp-prefill3-1026: split a routed prefill window's cold lookups into a CPU part (few rows per expert) and the streamed
        rest. Returns (streamed slots, streamed weights, CPU part inputs or None).

        formhp-pfcpp-1026: ONE host sync for the whole split (was up to four per layer: ``cpu_slots.cpu()``, ``cpu_w.cpu()``,
        ``h_wire.cpu()`` and the streamed side's index upload ``torch.tensor(rows, device=...)``, a synchronous pageable copy):
        slots + weights (+ the rows when small) come over in one batch of async copies into pinned memory and one event wait; the
        streamed side's row mask goes up pinned + non-blocking. Same values (tests: test_formhp_pfcpp_1026.py).

        nemochonk-422b-1225 FORMHP-PFLEVEL (``_lv_ctx``: the window's round and clocks; ``HostPeerCold.level``): the CPU's part and the cards' shares are ONE split, every side done at one time
        (``formhp_pflevel``); the cards' part waits on the board object for :meth:`HostPeerCold.assign`, and the CPU's part starts HERE, beside this thread
        (:meth:`_cpu_part_aside`) -- the third value is then its pending result."""
        from flliper.srt.layers.moe.formhp_peer_cold import restrict_slots

        cs = self.cold_stream
        n_rows = len(getattr(cs, "arenas", {}).get(layer, []) or [])
        small = int(h_wire.numel()) * int(h_wire.element_size()) <= self.PF_SPLIT_H_BYTES
        slots_h, w_h, h_h = _read_to_host(cpu_slots, cpu_w, h_wire if small else None)
        # formhp-pfpy-1028: the counts from numpy (was a torch scalar index per routed row); the streamed rows' counts are kept for
        # this window's peer split (``_pf_routed_counts``), which then needs no second device read of the same slots
        sn = slots_h.numpy().reshape(-1)
        live = sn[sn >= 0].astype(np.int64)
        pol = getattr(cs, "policy", None)
        if live.size == 0 or n_rows == 0:
            if pol is not None and n_rows and not self.idle_window:
                pol.observe(T, 0, len(cs.all_rows(layer, n_rows, count=False)), layer=layer)
            if n_rows:
                self._pf_routed_counts = (layer, {})
            return cpu_slots, cpu_w, None
        bcn = np.bincount(live, minlength=n_rows)
        nzn = np.flatnonzero(bcn)
        if pol is not None:  # the routed fraction of ALL cold rows (the streamed paths see only the heavy ones)
            pol.observe(T, int(nzn.size), len(cs.all_rows(layer, n_rows, count=False)), layer=layer)
        dec_arr = getattr(self.cpu_split, "decide_arrays", None)
        round_no, pclk, pf = getattr(self, "_lv_ctx", None) or (None, None, None)
        lvw = self._level_split_window(layer, round_no, nzn.astype(np.int64), bcn[nzn].astype(np.int64)) if round_no is not None else None
        if lvw is not None:
            cpu_rows, stream_rows, pred_ms = lvw["cpu_rows"], lvw["stream_rows"], lvw["cpu_ms"]
            self._pf_routed_counts = (layer, dict(zip(stream_rows, bcn[stream_rows].astype(np.float64).tolist())))
            n_cpu_lookups = int(bcn[cpu_rows].sum()) if cpu_rows else 0
            if cpu_rows and lvw["aside"]:
                part = self._cpu_part_aside(layer, round_no, h_wire, h_h, slots_h, w_h, cpu_slots, cpu_w, cpu_rows, n_rows, pred_ms, pclk, pf, lvw)
                return (*_restrict_slots_async(cpu_slots, cpu_w, stream_rows, n_rows), part)
        elif dec_arr is not None and _split_vec_on():
            # formhp-pfsplit-1028: the split decides on the bincount arrays (no dict, no per-row Python), same result
            cpu_rows, stream_rows, pred_ms = dec_arr(nzn.astype(np.int64), bcn[nzn].astype(np.int64))
            self._pf_routed_counts = (layer, dict(zip(stream_rows, bcn[stream_rows].astype(np.float64).tolist())))
            n_cpu_lookups = int(bcn[cpu_rows].sum()) if cpu_rows else 0
        else:
            counts = dict(zip(nzn.tolist(), bcn[nzn].tolist()))
            cpu_rows, stream_rows, pred_ms = self.cpu_split.decide(counts)
            self._pf_routed_counts = (layer, {int(r): float(counts[r]) for r in stream_rows})
            n_cpu_lookups = sum(counts[r] for r in cpu_rows)
        if not cpu_rows:
            return cpu_slots, cpu_w, None
        sl_c, w_c = restrict_slots(slots_h, w_h, cpu_rows, n_rows)
        sl_g, w_g = _restrict_slots_async(cpu_slots, cpu_w, stream_rows, n_rows)
        if h_h is None:
            h_h = h_wire.cpu()
        return sl_g, w_g, (h_h, sl_c, w_c, len(cpu_rows), n_cpu_lookups, pred_ms)

    def _level_ahead(self, round_no: int, T: int) -> bool:
        """nemochonk-422b-1225 FORMHP-PFLEVEL: False = this window belongs to a leveled pass, which makes no copies ahead (``formhp_pflevel.ahead_on``)."""
        pc, cs = self.peer_cold, self.cold_stream
        if pc is None or getattr(pc, "level", None) is None or not hasattr(self.cpu_split, "pe") or cs is None or T >= int(getattr(cs, "stream_all_min", 1 << 30)):
            return True
        from flliper.srt.layers.moe import formhp_pflevel as _pfl

        try:
            return _pfl.ahead_on() or not pc.level_on(int(round_no))
        except Exception:  # noqa: BLE001 -- no board to ask: as before
            return True

    def _level_split_window(self, layer: int, round_no: int, rows: np.ndarray, cnt: np.ndarray) -> Optional[Dict[str, Any]]:
        """nemochonk-422b-1225 FORMHP-PFLEVEL: this window's experts in host RAM over the CPU and the cards (``HostPeerCold.level_plan``). -> the window's record (the
        split and, from here on, what its sides measured: ``t`` = the moment the split was known), None = the rules of before (off, no board, a tier without a price)."""
        pc, sp = self.peer_cold, self.cpu_split
        if pc is None or getattr(pc, "level", None) is None or not hasattr(sp, "pe"):
            return None
        try:
            if not pc.level_on(int(round_no)):
                return None
            here = getattr(self.cold_stream, "ca_rows_here", None)
            here = here(layer) if here is not None else []
            p = pc.level_plan(layer, rows, cnt, float(sp.scale) * np.maximum(float(sp.pe), float(sp.pr) * np.maximum(cnt, 1)) / 1000.0, here=here)
        except Exception:  # noqa: BLE001 -- the rules of before take the window, by name
            self._lv_failed = getattr(self, "_lv_failed", 0) + 1
            if overflow_log_due(self._lv_failed):
                logger.exception("FORMHP-PFLEVEL: the split failed at layer %d (count %d) -- this window is split by the rules of before", layer, self._lv_failed)
            return None
        loaded = [len(p.split.get(c, ())) for c in range(pc.n_cards)]
        at_hand = len(set(here) & set(p.split.get(0, ()))) if here else 0
        note = getattr(sp, "_note_decision", None)
        if note is not None:
            note(len(p.cpu_rows), sum(loaded), 0)
        loaded[0] -= at_hand
        self._lv_win = {"cpu_rows": p.cpu_rows, "stream_rows": sorted(r for v in p.split.values() for r in v), "cpu_ms": p.cpu_ms, "end": p.end_ms, "n": loaded, "here": at_hand,
                        "aside": bool(pc.level.aside), "t": time.perf_counter(), "cpu": None, "host": None, "arr": {}}
        return self._lv_win

    def _cpu_part_aside(self, layer: int, round_no: int, h_wire: torch.Tensor, h_h: Optional[torch.Tensor], slots_h: torch.Tensor, w_h: torch.Tensor,
                        cpu_slots: torch.Tensor, cpu_w: torch.Tensor, cpu_rows: Sequence[int], n_rows: int, pred_ms: float, pclk: Any, pf: Any, lvw: Dict[str, Any]) -> Any:
        """nemochonk-422b-1225 FORMHP-PFLEVEL: the CPU's part of a routed window on the hybrid's worker thread, from the moment the split is known. On this thread it began behind
        the requests, this card's own experts and its copies: 4.5 to 9 ms a layer in which the CPU and the RAM stood (422B: 160 to 320 ms of a pass of 0.8 to 2.5 s).
        Only the token rows with such a lookup go through the engine and come back. Joined where it is added (``PendingCpuPart.resolve``); a failure loads those experts on
        this card, by name -- never a lost lookup."""
        from flliper.srt.layers.moe.formhp_pfhyb import PendingCpuPart, submit_cpu

        split, T, H, device = self.cpu_split, int(h_wire.shape[0]), int(h_wire.shape[1]), h_wire.device
        ready = None
        if h_h is None:
            h_h, ready = self._hyb_io().rows_to_host(h_wire)
        keep = np.zeros(int(n_rows) + 1, dtype=bool)
        keep[np.asarray(cpu_rows, dtype=np.int64) + 1] = True
        tally = sys.modules.get("flliper.srt.formhp_pass_tally")          # where a pass counts who computed which lookup (98e0d0b7ff), this part is one of them
        counted = tally.now() if tally is not None else None

        def work():
            if ready is not None:
                ready.synchronize()
            sl = slots_h.numpy()
            mine = keep[sl + 1]
            tok = np.flatnonzero(mine.any(axis=1))
            mine = mine[tok]
            sl_c = torch.from_numpy(np.where(mine, sl[tok], np.int32(-1)).astype(np.int32))
            w_c = torch.from_numpy(np.where(mine, w_h.numpy()[tok], np.float32(0.0)).astype(np.float32))
            idx = torch.from_numpy(tok)
            t0 = time.perf_counter()
            part = split.run(layer, h_h.index_select(0, idx), sl_c, w_c, len(cpu_rows), int(mine.sum()), pred_ms)
            _check_partial(part, int(idx.numel()), H, "prefill cpu split")
            t1 = time.perf_counter()
            if counted is not None:
                counted.rows_of("cpu", idx, sl_c, w_c, part, layer)
            return idx, part, t0, t1

        def done(res, wait_ms):
            idx, part, t0, t1 = res
            lvw["cpu"] = ((t0 - lvw["t"]) * 1000.0, (t1 - lvw["t"]) * 1000.0)
            if pclk is not None:
                pclk.add("cold_cpu", wait_ms)      # what this thread waited for it (cpu_split=...ms: what it took)
            if pf is not None:
                pf.add("light", wait_ms)
            return self._hyb_io().upload(part, idx, T, H, device)

        def failed(exc):
            self._aside_failed = getattr(self, "_aside_failed", 0) + 1
            if overflow_log_due(self._aside_failed):
                logger.warning("FORMHP-PFLEVEL CPU-PART FALLBACK round=%d layer=%d rows=%d experts=%d count=%d: %s: %s (this card loads and computes them; sampled 1/%d)", round_no,
                               layer, T, len(cpu_rows), self._aside_failed, type(exc).__name__, str(exc).strip().splitlines()[0][:300] if str(exc).strip() else "", OVERFLOW_LOG_EVERY)
            with tally.named("rescued") if tally is not None else contextlib.nullcontext():
                return self._stream_cold(layer, round_no, h_wire, cpu_slots, cpu_w, T, H, len(cpu_rows), pclk, rows=list(cpu_rows))

        try:
            return PendingCpuPart(submit_cpu(work), done, failed)
        except Exception as exc:  # noqa: BLE001 -- no worker thread: the same fall-back, at the join
            return PendingCpuPart(_Raised(exc), done, failed)

    def _stream_lent(self, layer: int, h_wire: torch.Tensor, ids32: torch.Tensor, w32: torch.Tensor, T: int, H: int) -> Optional[torch.Tensor]:
        """formhp-pincopy-1107: the LENT share of a prefill window. No fall-back: a lent expert is never computed on the CPU ([GL-2]); a cold stream without the
        pinned-copy branch, or a lent expert without a copy, raises by name."""
        tm = self.tier_map
        if not getattr(tm, "lent_active", False):
            return None
        lent = tm.lent_lookups(layer, ids32)
        call = getattr(self.cold_stream, "call_lent", None)
        if call is None:
            raise FormhpColdTierUnavailable("LENT experts in the window but the cold stream has no pinned-copy branch (GpuStreamColdWave.attach_pincopy)")
        part = call(layer, h_wire, lent, w32)
        _check_partial(part, T, H, "lent_stream")
        return part

    def _takes_beside(self, bounds: Sequence[Tuple[int, int]]) -> bool:
        """qwen-1223 FORMHP-COLD-BESIDE: one call of a sub-chunk of this window computes the card's own experts and the streamed ones (a narrow last sub-chunk: two calls, the tier's own business)."""
        fn = getattr(self.host_experts, "takes_beside", None)
        return fn is not None and bool(bounds) and bool(fn(max(c for _s, c in bounds)))

    def _cold_block_done(self, block: "ColdBlock", layer: int, round_no: int, pclk: Any, pf: Any) -> None:
        """Behind the last call that reads the block: the ring's groups go back and the next layers' copies are queued. The window is computed by then: a failure here costs the copies made ahead, named."""
        t0 = time.perf_counter()
        try:
            block.done()
        except Exception as exc:  # noqa: BLE001
            self.cold_stream_fallbacks += 1
            FormhpHostRuntime._cold_reset(self)
            logger.warning("FORMHP-COLDSTREAM round=%d layer=%d: the copies ahead behind the window's block failed (%s: %s) -- the ring is made anew, the next layers copy when they are called", round_no,
                           layer, type(exc).__name__, str(exc)[:300])
        ms = (time.perf_counter() - t0) * 1000.0
        if pf is not None:
            pf.add("cold", ms)
        if pclk is not None:
            pclk.add_host("issue", ms)

    def _cold_reset(self) -> None:
        """A failed runtime call of the cold stream leaves nothing behind: its code in the last-error slot (formb222: the next torch launch check would raise it from an unrelated place; every loaded
        libcudart) and its ring / prefetch state are dropped, the next window starts clean."""
        try:
            from flliper.srt.utils.cuda_tolerated import clear_last_error

            self._cold_cleared = clear_last_error()
        except Exception:  # noqa: BLE001
            self._cold_cleared = []
        try:
            _er = getattr(self.cold_stream, "end_round", None)
            if _er is not None:
                _er()
        except Exception:  # noqa: BLE001 -- a ring reset that fails: its own code cleared too
            try:
                from flliper.srt.utils.cuda_tolerated import clear_last_error

                clear_last_error()
            except Exception:  # noqa: BLE001
                pass

    def _ahead_rows(self, layer: int, T: int) -> List[int]:
        """ds41-1228 FORMHP-HEAT-AHEAD: the experts of host RAM that ``layer``, the next one, will most likely ask for: the surest first, as many as the ring has room for, none that no process registered."""
        ring, pc = getattr(self.cold_stream, "routed", None), self.peer_cold
        try:
            return pc.hyb.likely(layer, T, int(ring.most_ahead()), pc.far_from(layer)) if ring is not None and getattr(pc, "hyb", None) is not None else []
        except Exception:  # noqa: BLE001 -- nothing goes ahead then
            logger.debug("FORMHP-HEAT-AHEAD: layer %d could not be asked", layer, exc_info=True)
            return []

    def _routed_ahead(self, round_no: int, layer: int, pf: Any, rows: Optional[Sequence[int]] = None, T: int = 0) -> None:
        """ds41-1228 FORMHP-ROUTED-RING: waves of this card's experts of host RAM go out in front of the call that computes them: the first one of ``rows``, with which a window of ``T`` rows begins; the next ones (no
        ``rows``); or, without ``T``, ``rows`` of a layer whose window is still to come. A copy that is refused leaves nothing behind: the call sends them itself, or takes the fall-back it has."""
        ring = getattr(self.cold_stream, "routed", None)
        if ring is None:
            return
        t = time.perf_counter()
        try:
            ring.more() if rows is None else ring.begin(layer, rows, T) if T else ring.send_ahead(layer, rows)
        except Exception as exc:  # noqa: BLE001 -- named; nothing needs what goes out early
            FormhpHostRuntime._cold_reset(self)
            self._routed_failed = getattr(self, "_routed_failed", 0) + 1
            if overflow_log_due(self._routed_failed):
                logger.warning("FORMHP-ROUTED-RING round=%d layer=%d: the copies in front of the window's requests failed (count %d): %s: %s -- the call that computes the experts sends them", round_no, layer,
                               self._routed_failed, type(exc).__name__, str(exc)[:300])
        if pf is not None:
            pf.add("cold", (time.perf_counter() - t) * 1000.0)

    def _split_rows(self, layer: int, T: int) -> Optional[List[int]]:
        """qwen-1224: the CPU rows this window streams, where the CPU split has read the window's lookups to the host just now (``_pf_routed_counts``: the rows it left to the stream). The stream looked them up a second time on
        the card -- a mask, a ``unique``, a list: three waits for the card a window (7 to 13 ms of a small pass). Ascending, as ``torch.unique`` gives them; the stream's policy hears what it heard from that read.
        None = no split in this window: the stream finds out by itself, as before."""
        rc = self._pf_routed_counts
        if rc is None or rc[0] != layer:
            return None
        rows = sorted(int(r) for r in rc[1])
        cs = self.cold_stream
        pol = getattr(cs, "policy", None)
        if pol is not None:
            try:
                n = len(cs.arenas.get(layer) or ())
                pol.observe(T, len(rows), len(cs.all_rows(layer, n, count=False)), layer=layer)
            except Exception:  # noqa: BLE001 -- another stream: it asks for itself
                return None
        return rows

    def _stream_cold(self, layer: int, round_no: int, h_wire: torch.Tensor, cpu_slots: torch.Tensor,
                     cpu_w: torch.Tensor, T: int, H: int, n_cold: int, pclk: Any,
                     rows: Optional[Sequence[int]] = None, as_block: bool = False) -> Any:
        """formhp-prefill-1026: the window's cold share on this card (``cold_stream``). A raise (e.g. the ring did not fit)
        is a NAMED fall-back to the CPU cold wave for this window -- slower, never a dead rank; sampled log line. ``as_block``
        (FORMHP-COLD-BESIDE): a :class:`ColdBlock` for the tier's own call where the stream has one, else the partial as ever."""
        st = getattr(self.cold_stream, "stats", None)
        e0 = st["experts"] if st is not None else 0
        b0 = st["bytes"] if st is not None else 0
        counted = _tally.mark()
        try:
            part = self.cold_stream(layer, h_wire, cpu_slots, cpu_w, **({} if rows is None else {"rows": rows}), **({"as_block": True} if as_block else {}))
            if not isinstance(part, ColdBlock):
                _check_partial(part, T, H, "cold_stream")
            if pclk is not None and st is not None:
                pclk.note_cold("gpu", st["experts"] - e0, st["bytes"] - b0)
            return part
        except Exception as exc:  # noqa: BLE001 -- named fall-back
            self.cold_stream_fallbacks += 1
            _tally.back(counted)            # FORMHP-PASS-TALLY: the processor computes all of them, those too that were computed before it gave up
            # formb222 (the fall-back ran, then the scheduler died of the SAME "CUDA error: invalid argument" one call
            # later): a failed runtime call leaves its code in the last-error slot, the next torch launch check raises it from an
            # unrelated place -- cleared here (every loaded libcudart), and the stream's ring / prefetch state is dropped so the
            # next window starts clean
            FormhpHostRuntime._cold_reset(self)
            # nemochonk-1219 (e8): the line is the first fall-back of the boot and then at most ONE A MINUTE, and it carries the TRUE
            # count (total and since the last line). It was sampled 1 in OVERFLOW_LOG_EVERY (1024): device 19.12.2026, a boot whose
            # every cached cold wave fell back showed ONE line 'fallbacks=1' in six minutes -- how often it fell was not in the log.
            _now_fb = time.monotonic()
            if self.cold_stream_fallbacks == 1 or _now_fb - float(getattr(self, "_cold_fb_t", 0.0)) >= COLD_FALLBACK_LOG_S:
                _since_fb = self.cold_stream_fallbacks - int(getattr(self, "_cold_fb_n", 0))
                self._cold_fb_t, self._cold_fb_n = _now_fb, self.cold_stream_fallbacks
                logger.warning(
                    "FORMHP-COLDSTREAM FALLBACK cpu round=%d layer=%d rows=%d unique_cold=%d fallbacks=%d (+%d since the last line): "
                    "%s: %s (this window's cold experts run on the CPU engine; the first of the boot, then at most one line per "
                    "%.0f s with the true count; cleared CUDA codes %s)", round_no, layer, T, n_cold,
                    self.cold_stream_fallbacks, _since_fb, type(exc).__name__,
                    str(exc).strip().splitlines()[0][:600] if str(exc).strip() else "", COLD_FALLBACK_LOG_S,
                    getattr(self, "_cold_cleared", []),
                    exc_info=exc if self.cold_stream_fallbacks == 1 else None)  # formb219: the first one with its traceback
            if self.cold_wave is None:
                raise
            t0 = time.perf_counter()
            if rows is not None:  # only this card's share: the other rows were computed by the peers
                from flliper.srt.layers.moe.formhp_peer_cold import restrict_slots

                n_rows = len(getattr(self.cold_stream, "arenas", {}).get(layer, [])) or int(cpu_slots.max().item()) + 1
                cpu_slots, cpu_w = restrict_slots(cpu_slots, cpu_w, rows, max(n_rows, int(cpu_slots.max().item()) + 1))
            part = self.cold_wave(layer, h_wire.cpu(), cpu_slots.cpu(), cpu_w.cpu())
            _check_partial(part, T, H, "cold_wave")
            if pclk is not None:
                pclk.add("cold_cpu", (time.perf_counter() - t0) * 1000.0)
                pclk.note_cold("cpu", n_cold)
            return part

    def _hyb_io(self) -> Any:
        io = getattr(self, "_hyb_io_obj", None)
        if io is None:
            from flliper.srt.layers.moe.formhp_pfhyb import ResidualIO

            io = self._hyb_io_obj = ResidualIO()
        return io

    def _hyb_residual(self, layer: int, round_no: int, T: int, H: int, h_wire: torch.Tensor, cpu_slots: torch.Tensor,
                      cpu_w: torch.Tensor, io: Any, dropped: Sequence[int], pclk: Any, pf: Any, device: Any, ahead: bool = False, at: Optional[Dict[str, Any]] = None) -> Any:
        """formhp-prefill-1027 FORMHP-PFHYB: the CPU part of the live cold rows a stream-all window did not stream -- only the
        token rows with such a lookup go to the CPU engine and come back (compact). A failure streams those rows on this card
        (named, sampled): never a lost lookup.

        formhp-prefill3-1027 (formb77b: round 2417 cold_cpu 966.9 of wall 1749.4 ms, round 2413 610 of 1250 -- the CPU part ran
        on the host thread, the collect spins and the eager puts waited for it): the part is a PENDING object. A worker thread
        waits for the side-stream copy, builds the inputs and runs the AVX2 engine (ctypes: the GIL is released while it
        computes); the host thread goes on into the window's collect loop and joins only where the rows are added (range A's
        hand-off or the window end), then uploads the compact part (``PendingCpuPart.resolve``). ``ahead`` (ds41-1227): this
        card's own work of the window is not queued yet -- a missing worker is named at the join, too, not here.

        ds41-1228 (FORMHP-PFHYB-RANGES): ``at`` = the job covers one range of the window, ``T`` rows from ``first`` on, ``n`` = the range's number; ``last`` = the last range's, whose join notes what all of the window's
        jobs computed (``sum``). An early range's job begins before the window is open: its ``open`` gives it the window's own rows, and until then it streams nothing (the layer's one call of the ring round is still
        to come, and a stream call is counted by where its rows lie in the window)."""
        from flliper.srt.layers.moe.formhp_peer_cold import far_to_cpu_on
        from flliper.srt.layers.moe.formhp_pfhyb import PendingCpuPart, ResidualIO, submit_cpu

        hyb = self.peer_cold.hyb
        if isinstance(io, tuple) and io and io[0] == "failed":
            return self._hyb_fallback(layer, round_no, T, H, h_wire, cpu_slots, cpu_w, dropped, pclk, io[1])
        split = self.cpu_split
        drop = list(dropped)
        #: nemochonk-422b-1223: rescue = the rows once the worker knows them, dense = their stream on this card once issued
        early: Dict[str, Any] = {"rescue": None, "dense": None}
        tl_ = _tally.now()          # FORMHP-PASS-TALLY: the pass this window belongs to, for the worker's thread
        ctx: Dict[str, Any] = dict(rows=(h_wire, cpu_slots, cpu_w), pclk=pclk, pf=pf, open=at is None or bool(at["last"]))

        def told(tok: torch.Tensor, sl_c: torch.Tensor, w_c: torch.Tensor, part: torch.Tensor) -> None:
            """A range's part is in the rows that go on (LightByRange). Asked now for the pass: the first range's job of layer 0 begins in front of the pass's first window."""
            p = _tally.now()
            if p is not None and p.round == int(round_no):
                p.rows_of("cpu", tok + int(at["first"]), sl_c, w_c, part, layer, int(at["n"]))

        def streamed(rows_: Sequence[int]) -> torch.Tensor:
            with _tally.named("rescued"):
                return self._stream_cold(layer, round_no, *ctx["rows"], T, H, len(rows_), ctx["pclk"], rows=list(rows_))

        def rescue_early() -> bool:
            rows_r = early["rescue"]
            if rows_r is None or not ctx["open"]:
                return False
            if rows_r:
                early["dense"] = streamed(rows_r)
            return True

        def work():
            t0 = time.perf_counter()
            slots_h, w_h, h_h = ResidualIO.finish(io)
            _nr = getattr(hyb, "note_routed", None)
            from flliper.srt.formhp_chunk_fit import saturating_model

            if _nr is not None and saturating_model():      # (the 422B's rule: a prompt's next piece goes by what the pieces before it routed; elsewhere by the heat, as measured there)
                _nr(layer, slots_h)
            tok, sl_c, w_c, n_e, n_r, counts = hyb.residual_inputs(slots_h, w_h, drop)
            # formhp-pfgapfix-1029 MISS RESCUE: rows the router routed past the select's bound stream on the host card instead
            rescue, rescue_ms = hyb.rescue_rows(counts, self.peer_cold.far_from(layer) if far_to_cpu_on(wide=True) else None) if tok.numel() else ([], 0.0)
            early["rescue"] = list(rescue)      # (the host thread streams them while it waits for the partner cards: rescue_early)
            if rescue:
                rs = set(rescue)
                light = [r for r in drop if int(r) not in rs]
                tok, sl_c, w_c, n_e, n_r, _lc = (hyb.residual_inputs(slots_h, w_h, light) if light
                                                 else (tok[:0], None, None, 0, 0, {}))
            part, pred = None, 0.0
            if tok.numel():
                pred = hyb.pred_ms_of(_lc if rescue else counts)
                part = split.run(layer, h_h.index_select(0, tok), sl_c, w_c, n_e, n_r, pred)
                _check_partial(part, int(tok.numel()), H, "prefill hybrid cpu part")
                if at is not None:
                    part_.tell = lambda: told(tok, sl_c, w_c, part)
                elif tl_ is not None:
                    tl_.rows_of("cpu", tok, sl_c, w_c, part, layer)
            return tok, part, n_e, n_r, (time.perf_counter() - t0) * 1000.0, pred, counts, rescue, rescue_ms

        def done(res, wait_ms):
            tok, part, n_e, n_r, ms, pred, counts, rescue, rescue_ms = res
            if at is None:
                hyb.note_residual(n_e, n_r, ms, pred, counts, len(drop), int(tok.numel()), layer=layer)
            else:
                at["sum"].append((ms, pred, counts, int(tok.numel()), set(counts) - set(rescue), n_r))
                if at["last"]:              # one note a window: an expert's lookups are those of all its rows (what "routed after all" means goes by their number)
                    whole: Dict[int, int] = {}
                    for _ms, _pred, some, *_n in at["sum"]:
                        for r, c in some.items():
                            whole[r] = whole.get(r, 0) + c
                    ms_, pred_, _c, tok_, here_, nr_ = zip(*at["sum"])
                    hyb.note_residual(len(set().union(*here_)), sum(nr_), sum(ms_), sum(pred_), whole, len(drop), sum(tok_), layer=layer)
            if ctx["pclk"] is not None:
                ctx["pclk"].add("cold_cpu", wait_ms)  # what the host thread waited for (the rest ran beside the window)
            if ctx["pf"] is not None:
                ctx["pf"].add("light", wait_ms)
            cp = None if part is None else self._hyb_io().upload(part, tok, T, H, device)
            if not rescue:
                return cp
            from flliper.srt.layers.moe.formhp_pfhyb import RescuedPartial

            hyb.note_rescue(len(rescue), sum(int(counts.get(r, 0)) for r in rescue), rescue_ms)
            dense = early["dense"]
            if dense is None:
                dense = streamed(rescue)
            return RescuedPartial(dense, cp)

        def failed(exc):
            return self._hyb_fallback(layer, round_no, T, H, *ctx["rows"], drop, ctx["pclk"], exc)

        part_ = PendingCpuPart(None, done, failed)
        part_.open = lambda rows, pclk, pf: ctx.update(rows=rows, pclk=pclk, pf=pf, open=True)
        try:
            part_.fut = submit_cpu(work)
        except Exception as exc:  # noqa: BLE001 -- no worker: the copy engine path, named
            if not ahead:
                return failed(exc)
            part_.fut = _Raised(exc)
        if str(os.environ.get("FLLIPER_FORMHP_PFHYB_RESCUE_EARLY", "1")).strip().lower() not in ("0", "false", "off", "no"):
            part_.early = rescue_early
        return part_

    def _hyb_fallback(self, layer: int, round_no: int, T: int, H: int, h_wire: torch.Tensor, cpu_slots: torch.Tensor,
                      cpu_w: torch.Tensor, dropped: Sequence[int], pclk: Any, exc: BaseException) -> torch.Tensor:
        from flliper.srt.layers.moe.formhp_pfhyb import MARK as _HM

        hyb = self.peer_cold.hyb
        hyb.fallbacks += 1
        if overflow_log_due(hyb.fallbacks):
            logger.warning("%s FALLBACK stream round=%d layer=%d rows=%d dropped=%d fallbacks=%d: %s: %s (this window's dropped "
                           "cold rows stream on the host card; sampled 1/%d)", _HM, round_no, layer, T, len(dropped),
                           hyb.fallbacks, type(exc).__name__, str(exc).strip().splitlines()[0][:300] if str(exc).strip() else "",
                           OVERFLOW_LOG_EVERY)
        with _tally.named("rescued"):
            return self._stream_cold(layer, round_no, h_wire, cpu_slots, cpu_w, T, H, len(dropped), pclk, rows=list(dropped))

    def _put_stream_for(self, h: torch.Tensor, peer: Optional[int] = None) -> Optional[Any]:
        """The prefill request-put stream (``FLLIPER_FORMHP_PREFILL_PUT_STREAM``, default on); None off a card. formhp-pfbal-1026:
        with ``peer`` one stream per peer (``FLLIPER_FORMHP_PER_PEER_PUT_STREAMS``, default on; 0 = the one shared stream)."""
        if not (h.is_cuda and self.prefill_put_stream):
            return None
        if peer is not None and _env_flag("FLLIPER_FORMHP_PER_PEER_PUT_STREAMS", True):
            ps = getattr(self, "_put_streams", None)
            if ps is None:
                ps = self._put_streams = {}
            st = ps.get(int(peer))
            if st is None:
                st = ps[int(peer)] = self._new_put_stream(h.device, f"peer {int(peer)}")
            return st
        st = getattr(self, "_put_stream", None)
        if st is None:
            st = self._put_stream = self._new_put_stream(h.device, "shared")
        return st

    def _new_put_stream(self, device: Any, who: str) -> Any:
        """nemochonk-1222 (v100, profiles kalt0026 / kalt0131 / kalt0225 of the 5090): ONE of the two per-peer put streams WAS the compute
        stream. The trace's stream 21 carries all 23816 kernels AND one peer's 1740 request copies (918 MiB, 34.2 ms per 3 passes, during which
        no kernel ran anywhere); the other peer's copies sit on stream 25. ``torch.cuda.Stream()`` hands out torch's 32 pool streams round
        robin, so a put stream can BE the forward stream (formhp_devorder.own_stream: the se5-fix-1108 finding). A put stream is now a driver
        stream of its own (``FLLIPER_FORMHP_PUT_OWN_STREAM``, default on; 0 = a pool stream as before). The line names both handles."""
        if _env_flag("FLLIPER_FORMHP_PUT_OWN_STREAM", True):
            from flliper.srt import formhp_devorder as _do

            st = _do.own_stream(device)
        else:
            st = torch.cuda.Stream(device=device)
        try:
            cur = int(torch.cuda.current_stream(device).cuda_stream)
            mine = int(st.cuda_stream)
            logger.info("FORMHP-PUTSTREAM %s: %s stream 0x%x, the compute stream 0x%x%s (formhp-prefill2-1026 / pfbal-1026: a prefill "
                        "window's request puts on their own stream; FLLIPER_FORMHP_PUT_OWN_STREAM=0 = a torch pool stream)", who,
                        "own" if type(st).__name__ == "ExternalStream" else "POOL", mine, cur,
                        " -- THE SAME STREAM: the puts queue in the compute stream" if mine == cur else "")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return st

    def _pf_host_classify(self, layer: int, ids: torch.Tensor, weights: torch.Tensor):
        """formhp-pfcpp-1026: the C++ classify of a no-sync prefill window -> ``(ids32, w32, host_slots, host_w, cpu_slots, cpu_w)``;
        its range count, unique cold count and routed counts land in row ``layer`` of the round's stats block. None = Python."""
        from flliper.srt.layers.moe import formhp_pfcpp

        tmap = self.tier_map
        W = formhp_pfcpp.stats_words(tmap)
        L = self.exchange.geometry.layers_per_round
        blob = self._pf_blob
        if layer == 0 or blob is None or blob.device != ids.device or tuple(blob.shape) != (L, W):
            blob = self._pf_blob = torch.empty((L, W), dtype=torch.int64, device=ids.device)
        return formhp_pfcpp.host_classify(tmap, layer, ids, weights, blob[layer], counts=self.observe is not None)

    def _classify_device(self, layer: int, ids32: torch.Tensor) -> Tuple[TierClassification, torch.Tensor, torch.Tensor]:
        """``_classify_fused`` without its device->host read: the classification, the unique cold count and the out-of-range
        count stay device scalars (read at the round end). Same tensor op chain as the fused form."""
        tmap = self.tier_map
        E = tmap.num_experts
        flat = ids32.reshape(-1).long()
        bad = ((flat < 0) | (flat >= E)).sum()
        safe = flat.clamp(0, E - 1)
        cls = tmap.classify(layer, safe.view(ids32.shape), check=False)
        cold = cls.masks[TIER_CPU].reshape(-1)
        hits = torch.zeros(E + 1, dtype=torch.int64, device=flat.device)
        hits.index_fill_(0, torch.where(cold, safe, torch.full_like(safe, E)), 1)
        return cls, hits[:E].sum(), bad

    def _flush_prefill_round(self, round_no: int, sent: Optional[Tuple[torch.Tensor, ...]] = None) -> None:
        """formhp-prefill2-1026: the round end of a no-sync prefill round -- ONE device->host read of every layer's cold count,
        out-of-range count and routed-lookup counts; then the range verdict (raised by name, as the fused classify did), the
        overflow census, the FORMHP-ROUND layer records and the heat observer's counts, in layer order. qwen-1226 (FORMHP-PASS-END): ``sent`` = the stats block and the card's three tier tables, on the host
        already: nothing is read off the card, but for a window the Python chain classified."""
        rows = self._prefill_deferred
        self._prefill_deferred = []
        if not rows:
            return
        # formhp-pfcpp-1026: a window classified in C++ left its numbers in the round's stats block (row = its layer): ONE read
        # for all of them; a window of the Python chain (a named fallback mid-round) keeps its device scalars
        E = self.tier_map.num_experts
        want_counts = self.observe is not None and hasattr(self.observe, "counts")
        nc: List[int] = [0] * len(rows)
        bd: List[int] = [0] * len(rows)
        ct: List[Optional[torch.Tensor]] = [None] * len(rows)
        cpp_i = [i for i, r in enumerate(rows) if isinstance(r[1], _PfRow)]
        py_i = [i for i, r in enumerate(rows) if not isinstance(r[1], _PfRow)]
        if cpp_i:
            pb = sent[0] if sent is not None else self._pf_blob.cpu()  # THE one device->host read of the C++ windows
            for i in cpp_i:
                row = pb[rows[i][1].row]
                bd[i], nc[i] = int(row[0]), int(row[1])
                if want_counts:
                    ct[i] = row[2 : 2 + E]
        if py_i:
            prow = [rows[i] for i in py_i]
            scal = torch.stack([torch.stack((r[1], r[2])) for r in prow])
            counts = [r[3] for r in prow]
            if counts[0] is None:
                blob = scal.cpu()
            else:
                both = torch.cat((scal.reshape(-1), torch.stack(counts).reshape(-1))).cpu()
                blob = both[: scal.numel()].view(scal.shape)
                cnt = both[scal.numel():].view(len(prow), -1)
            for j, i in enumerate(py_i):
                nc[i], bd[i] = int(blob[j, 0]), int(blob[j, 1])
                if counts[0] is not None:
                    ct[i] = cnt[j]
        n_bad = sum(bd)
        if n_bad:
            raise TierMapError(f"{n_bad} router ids outside 0..{self.tier_map.num_experts - 1} in round {round_no} "
                               "(prefill window, range verdict read at the round end)")
        cs = self.cold_stream
        if getattr(cs, "live_rows", None) is not None and hasattr(self.tier_map, "verify_host_rows"):
            # formhp-prefill3-1026: the stream-all windows of this round streamed the mirror's live rows; a mirror out of step with
            # the device map would have skipped a live row (its lookups lost). Checked here (the stream is drained: ~free), named,
            # the mirror re-read. apply_cells is the map's one writer and keeps it in step -- this is the guard, not the mechanism.
            bad = self.tier_map.verify_host_rows(sent[1:]) if sent is not None else self.tier_map.verify_host_rows()
            if bad:
                self.live_rows_resyncs = getattr(self, "live_rows_resyncs", 0) + 1
                logger.error("FORMHP-COLDSTREAM LIVE-ROWS RESYNC round=%d cells=%d resyncs=%d: the tier map's host mirror was out "
                             "of step with the device map (a live CPU row may have been skipped this round); mirror re-read",
                             round_no, bad, self.live_rows_resyncs)
        if want_counts and _pftier_on() and self._pf_quiet_round != round_no:
            self._note_pftier(round_no, rows, ct)
        note = getattr(self.pf_relief, "note_counts", None) if want_counts else None
        if note is not None and all(c is not None for c in ct):
            note(round_no, [int(r[0]) for r in rows], ct)       # FORMHP-RELIEF-SHARE: which part of a pass is whose
        for i, (layer, _nc, _bd, _ct, door_wait_ms, xchg_wait_ms) in enumerate(rows):
            n_cold = nc[i]
            if n_cold and not self._host_ram_share(layer):
                # nemochonk-1222: the card's table sent lookups to host RAM, its host mirror and the stream know no expert there -- their share is in no sum
                # (before, the stream returned zeros for a layer without rows, without a word)
                self._cold_nowhere = getattr(self, "_cold_nowhere", 0) + 1
                if overflow_log_due(self._cold_nowhere):
                    logger.error("FORMHP-COLDSTREAM NO-ARENA round=%d layer=%d: %d expert(s) routed to host RAM, the layer has none there -- their "
                                 "share is missing in this pass's sum (count %d)", round_no, layer, n_cold, self._cold_nowhere)
            overflow = n_cold > self.overflow_threshold
            if overflow:
                self.overflow_events += 1
            if self.collector is not None:
                self.collector.record_layer(layer, n_cold, door_wait_ms=door_wait_ms, xchg_wait_ms=xchg_wait_ms,
                                            overflow=overflow)
            if ct[i] is not None and self.observe is not None and layer not in self._pf_idle:
                _observe_prefill(self.observe, layer, counts=ct[i])  # formhp-kvback-1030 Hebel 2: a prefill round

    def _note_pftier(self, round_no: int, rows, ct) -> None:
        """v100 (d) FORMHP-PFTIER: ONE line a prefill round with the routed (row, expert)
        pairs each tier computes -- the 5090 (host), the partner cards, the CPU tier -- summed over the round's MoE windows from the
        routed counts the round end already read (the C++ windows' stats block, no extra device read), and the host experts' rows (pairs)
        an expert: what the host tier's Marlin time divides into (its TFLOPS) and how the work splits against the 3080s. The tier of an
        expert is the tier map's host mirror (``host_tables``: no device read after the first). An instrument: never raises."""
        try:
            tier_host = self.tier_map.host_tables()[0].numpy()
            tot: Dict[int, int] = {}
            per_exp: List[np.ndarray] = []
            per_cold: List[np.ndarray] = []    # v100-1224: of the experts in host RAM the ones with a row in this round -- beside FORMHP-PFHYB's streamed= and cpu_experts= they say how many were loaded for none
            layers = 0
            if rows and _pass_end.on() and all(c is not None for c in ct):      # qwen-1226 (FORMHP-PASS-END): all layers at once
                layers = len(rows)
                tot, hp_, cp_ = _pass_end.by_tier(np.stack([np.asarray(c) for c in ct]), tier_host[[int(r[0]) for r in rows]], TIER_HOST, TIER_CPU)
                per_exp, per_cold = [hp_], [cp_]
            for i, row in enumerate(rows if not layers else ()):
                c = ct[i]
                if c is None:
                    continue
                cn = c.numpy() if hasattr(c, "numpy") else np.asarray(c)
                tiers = tier_host[int(row[0])]
                for t in np.unique(tiers).tolist():
                    tot[int(t)] = tot.get(int(t), 0) + int(cn[tiers == t].sum())
                hc = cn[tiers == TIER_HOST]
                per_exp.append(hc[hc > 0])
                cc = cn[tiers == TIER_CPU]
                per_cold.append(cc[cc > 0])
                layers += 1
            if not layers:
                return
            pairs = sum(tot.values())
            hp = np.concatenate(per_exp) if per_exp else np.zeros(0)
            parts = " ".join(f"{tier_label(t, f'tier{t}')}={n} ({100.0 * n / max(1, pairs):.1f}%)" for t, n in sorted(tot.items()))
            cp = np.concatenate(per_cold) if per_cold else np.zeros(0)
            logger.info("FORMHP-PFTIER round=%d layers=%d pairs=%d %s | host experts touched %.1f a layer, pairs an expert mean %.1f "
                        "p50 %.0f max %d | cold experts touched %d, pairs one mean %.1f p50 %.0f, of one row %d (routed (row, expert) pairs of the round's MoE windows by the expert's tier, the tier map's host "
                        "mirror%s; FLLIPER_FORMHP_PFTIER=0 = off)", round_no, layers, pairs, parts, hp.size / max(1, layers),
                        float(hp.mean()) if hp.size else 0.0, float(np.median(hp)) if hp.size else 0.0, int(hp.max()) if hp.size else 0,
                        cp.size, float(cp.mean()) if cp.size else 0.0, float(np.median(cp)) if cp.size else 0.0, int((cp == 1).sum()),
                        "; prefill copies set" if self.tier_map.has_prefill_copies() else "")
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the round
            logger.debug("FORMHP-PFTIER skipped: %s", exc)

    def _classify_fused(self, layer: int, ids32: torch.Tensor, *,
                        want_ids: bool = False) -> Tuple[int, TierClassification, Optional[torch.Tensor]]:
        """Classify + range check + unique cold count with ONE device->host read (formhp-q).

        Was: ``classify`` read min and max (2 syncs), then ``bool(cold_mask.any())``, the boolean
        gather and ``torch.unique`` (3 more) -- five host<->device round trips per MoE window, 240 per
        decode window, each one draining the stream before the host may enqueue the next layer. Now the
        range verdict and the unique cold count are reduced on the device and read together. The ids are
        clamped for the table lookup only, so an out-of-range id still raises the named TierMapError
        (before anything is put) instead of a device-side assert; the classification of valid ids is the
        same tensor op chain as before. ``want_ids``: the router ids ride the same transfer and come back as
        a host int32 tensor of ``ids32``'s shape (the WP12 heat observer's input), else ``None``."""
        tmap = self.tier_map
        E = tmap.num_experts
        flat = ids32.reshape(-1).long()
        if flat.numel() == 0:
            return 0, tmap.classify(layer, ids32), (ids32.cpu() if want_ids else None)
        bad = ((flat < 0) | (flat >= E)).sum()
        safe = flat.clamp(0, E - 1)
        cls = tmap.classify(layer, safe.view(ids32.shape), check=False)
        cold = cls.masks[TIER_CPU].reshape(-1)
        hits = torch.zeros(E + 1, dtype=torch.int64, device=flat.device)
        hits.index_fill_(0, torch.where(cold, safe, torch.full_like(safe, E)), 1)
        head = torch.stack((bad, hits[:E].sum()))
        blob = (torch.cat((head, flat)) if want_ids else head).cpu()  # THE one device->host transfer
        n_bad, n_cold = (int(v) for v in blob[:2].tolist())
        if n_bad:
            lo, hi = (int(v) for v in torch.stack(torch.aminmax(flat)).tolist())
            raise TierMapError(f"id outside 0..{E - 1}: min {lo}, max {hi} (layer {layer})")
        ids_host = blob[2:].to(torch.int32).view(ids32.shape) if want_ids else None
        return n_cold, cls, ids_host


def _pftier_on() -> bool:
    """FLLIPER_FORMHP_PFTIER (default ON; "0" = no FORMHP-PFTIER line)."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_PFTIER", "1") or "1").strip() != "0"


def _window_idle(place_ready, flush, pump, stream):
    """formhp-routerids-1109 (review): a window's ``ex.idle`` -- eager puts, the next window's early flush, the cold pump -- run on the
    window's compute stream ``stream`` whatever stream the calling spin has current (a put's credit spin runs inside its put stream).
    Each put enters its own put stream itself; None = off a card (no stream to pin)."""

    def _idle() -> None:
        with (torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()):
            if place_ready is not None:
                place_ready()
            if flush is not None:
                flush()
            if pump is not None:
                pump(capped=True)

    return _idle


def _pfo_ready_event(t):
    """formhp-routerids-1109: an event recorded NOW on the current stream of ``t``'s device -- called right where an early range's wire tensors
    were made, so the current stream is their producer; None off a card (no put streams there)."""
    if not bool(getattr(t, "is_cuda", False)):
        return None
    ev = torch.cuda.Event()
    ev.record(torch.cuda.current_stream(t.device))
    return ev


class _Raised:
    """A future that never ran: its ``result`` raises what kept it from starting."""

    def __init__(self, exc: BaseException):
        self.exc = exc

    def result(self) -> Any:
        raise self.exc


def _hold_put_payload(tensors, streams, rows: int):
    """formhp-pendfree-1104: protect a prefill request payload read on the put streams (the window's h_wire / ids32 / w32, range A's early
    copy). Returns the :class:`formhp_pendfree.Ticket` the producer releases after its last put; None = switched off / capturing: the
    allocator's ``record_stream`` as before (torch < 2.13 parks those frees for the whole pass while the pass pool routes)."""
    tk = _pendfree.hold(tensors, streams, rows=int(rows))
    if tk is None:
        for st in streams:
            for t in tensors:
                t.record_stream(st)
    return tk


def _pfdense_installed():
    """formhp-pfmoe-1028: the FORMHP-PFDENSE instrument of this process, or None (never raises)."""
    try:
        from flliper.srt.formhp_pfdense import installed

        return installed()
    except Exception:  # noqa: BLE001
        return None


def _split_vec_on() -> bool:
    """formhp-pfsplit-1028: FLLIPER_FORMHP_PF_SPLIT_VEC (the window's CPU split on numpy arrays)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PF_SPLIT_VEC.get())


def _read_to_host(*tensors: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], ...]:
    """formhp-pfcpp-1026: host copies of ``tensors`` (None stays None) with ONE wait: off a card ``.cpu()`` each; on a card async
    copies into pinned memory on the current stream and one event wait (``.cpu()`` per tensor was one stream sync each)."""
    cuda = [t for t in tensors if t is not None and t.is_cuda]
    if not cuda:
        return tuple(t.cpu() if t is not None else None for t in tensors)
    out: List[Optional[torch.Tensor]] = []
    for t in tensors:
        if t is None:
            out.append(None)
            continue
        if not t.is_cuda:
            out.append(t.cpu())
            continue
        b = _gated_pin(torch.empty, t.shape, dtype=t.dtype, what="formhp_worker_forward._read_to_host")
        b.copy_(t, non_blocking=True)
        out.append(b)
    ev = torch.cuda.Event()
    ev.record(torch.cuda.current_stream(cuda[0].device))
    ev.synchronize()
    return tuple(out)


def _restrict_slots_async(cpu_slots: torch.Tensor, cpu_w: torch.Tensor, rows: Sequence[int],
                          n_rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """``formhp_peer_cold.restrict_slots`` with the row mask built on the host and uploaded pinned + non-blocking
    (formhp-pfcpp-1026: ``torch.tensor(rows, device=card)`` there is a synchronous pageable copy); identical values."""
    if not cpu_slots.is_cuda:
        from flliper.srt.layers.moe.formhp_peer_cold import restrict_slots

        return restrict_slots(cpu_slots, cpu_w, rows, n_rows)
    keep_h = torch.zeros(n_rows + 1, dtype=torch.bool)
    if rows:
        keep_h[torch.tensor([int(r) + 1 for r in rows], dtype=torch.int64)] = True
    from flliper.srt.formhp_pin_fallback import to_card

    keep = to_card(keep_h, cpu_slots.device, "restrict_slots")
    m = keep.index_select(0, (cpu_slots.to(torch.int64) + 1).reshape(-1)).view(cpu_slots.shape)
    return torch.where(m, cpu_slots, torch.full_like(cpu_slots, -1)), torch.where(m, cpu_w, torch.zeros_like(cpu_w))


#: nemochonk-1222: a prefill pass up to this many rows is a short one, and every so-many-th of them is watched (_small_pass_quiet)
SMALL_PASS_ROWS = 1024
SMALL_PASS_EVERY = 8


def small_pass_every() -> int:
    """FLLIPER_FORMHP_PF_SMALL_EVERY (default :data:`SMALL_PASS_EVERY`; 1 = the instruments in every short pass, as before)."""
    try:
        return max(1, int(os.environ.get("FLLIPER_FORMHP_PF_SMALL_EVERY", "") or SMALL_PASS_EVERY))
    except ValueError:
        return SMALL_PASS_EVERY


def _default_route(mlp, h, forward_batch):
    """Router + top-k of the model's MoE block (the same calls its own
    ``_forward_router_experts`` makes); logical ids, no expert-location map."""
    routed = getattr(mlp, "_hc_routed", None)
    if routed is not None:
        mlp._hc_routed = None
        m, ids, w = routed
        if m is h or (m.data_ptr() == h.data_ptr() and m.shape == h.shape):
            # formhp-hcread-1026: the FFN read computed router + top-k (layers/hc_read_fused.py); the side effects of select_experts kept
            from flliper.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
            from flliper.srt.layers.moe.topk import capture_routed_experts_if_allowed

            capture_routed_experts_if_allowed(mlp.topk.topk_config, getattr(mlp.topk, "layer_id", None), ids)
            get_global_expert_distribution_recorder().on_select_experts(topk_ids=ids)
            return ids, w
    router_logits = _router_f32.scores(mlp.gate, h)  # FORMHP-ROUTER-F32: rounded to BF16, or as they were summed
    dense_mark("~router_gemm")  # FORMHP-DENSECLOCK-FINE: router GEMM ends here, top-k is the rest of the route segment
    edge = _edge.on()
    if edge:
        _edge.turn(getattr(mlp, "layer_id", getattr(mlp.topk, "layer_id", None)), router_logits, forward_batch, getattr(getattr(mlp.topk, "topk_config", None), "top_k", None))      # FORMHP-ROUTE-SWAP
    out = mlp.topk(h, router_logits)
    ids = getattr(out, "topk_ids", None)
    if edge and ids is not None:
        _edge.keep(router_logits, ids, forward_batch)                                                                 # FORMHP-ROUTE-EDGE
    w = getattr(out, "topk_weights", None)
    if ids is None or w is None:
        raise FormhpForwardError(
            f"the router returned {type(out).__name__} without topk_ids/topk_weights; Form B "
            "ships ids and weights and needs the standard top-k format."
        )
    return ids, w


def _default_shared(mlp, h):
    fn = getattr(mlp, "_forward_shared_experts", None)
    return fn(h) if fn is not None else None


# ---------------------------------------------------------------------------
# Peer side
# ---------------------------------------------------------------------------
def _window_peers(ex: Any, rows: Optional[int], n_chunks: Optional[int]) -> List[int]:
    """formhp-v100-1106 S5c: the peers a window of ``rows`` rows in ``n_chunks`` chunks goes to -- the exchange's prefill seats
    (``FormhpExchangeV2.prefill_peers``) for a prefill window (None / None = a window known to be prefill), every peer for a decode
    window. An exchange without prefill seats (a stub, the v2 host): every peer, in seat order."""
    g = ex.geometry
    away = getattr(ex, "away_peers", ())                     # (cards that are out of the group: formhp_card_out)
    every = sorted(p for p in g.peers if p not in away) if away else sorted(g.peers)
    pp = getattr(ex, "prefill_peers", None)
    if pp is None:
        return every
    if rows is not None and n_chunks is not None and not g.is_prefill_window(int(rows), int(n_chunks)):
        return every
    return list(pp)


def _cold_dealt(cold: Any, round_no: int) -> bool:
    """PEER, behind the request's arrival: does the host deal cold rows over the board in this pass (FORMHP-PEERCOLD-PASS)?"""
    from flliper.srt.layers.moe.formhp_peer_cold import deals_in

    return deals_in(getattr(cold, "share", None), round_no)


def _peer_request_pending(ex: FormhpExchangeV2, round_no: int, layer: int, chunk: int) -> bool:
    """Non-blocking: has chunk ``chunk`` of window (round, layer) arrived? (The
    idle poll between rounds; in-round waits are the strict deadline path.)"""
    g = ex.geometry
    slot = chunk % g.buffer_depth
    if ex.exchange_mode == "put":
        return seq_not_older(ex._read_u32(g.peer_req_arrive_flag(slot)), ex._use(round_no, layer, chunk))
    return ex._header_matches(
        g.peer_req_slot(slot), seq_of(round_no, layer, g.layers_per_round), chunk
    )


def bind_round_fn(control: Any, rt: "FormhpPeerRuntime") -> None:
    """formhp-round-stamp-1111 (review A2): the ONE binding of a peer control's round source -- the runtime's cursor round in
    CURSOR units (the count the door sequences / ``seq_of`` carry). With pdconc lanes both lane runtimes hold the SAME control;
    the decode rounds advance on lane D's cursor, so ``formhp_construct`` re-binds with ``rt_d`` after ``PeerLanes`` -- last binder
    is by construction the decode lane. A control without a bound round applies stamps immediately and names it once
    (:meth:`formhp_control.PeerControl._stamp_state`)."""
    control.round_fn = lambda: int(rt._cursor.round)


def _errand() -> bool:
    """A partner card between two rounds, nothing launched ahead: one step of what somebody has for this very thread (formhp_card_out.ERRANDS). -> is something left?"""
    from flliper.srt.layers.moe import formhp_card_out as _out

    return bool(_out.ERRANDS) and _out.errand()


class FormhpPeerRuntime:
    """One expert peer's flag-driven loop (a 3080). No dense module, no router,
    no collective: it waits on the request flag, runs its own masked-id expert
    pass, puts the fp32 partial rows back."""

    def __init__(
        self,
        exchange: FormhpExchangeV2,
        tier_map: ExpertTierMap,
        my_tier: int,
        experts: TierExpertsFn,
        *,
        trace: Optional[FormhpFlagTrace] = None,
        deadline_s: float = SERVING_DEADLINE_S,
        idle_poll_s: float = 2e-4,
        allow_degraded: bool = False,
        control: Optional[Any] = None,
    ):
        if exchange.is_host:
            raise FormhpForwardError("the host rank cannot run the peer loop.")
        _require_directed(exchange, allow_degraded, "FormhpPeerRuntime")
        g = exchange.geometry
        seat = g.seat_of(exchange.rank)
        # formhp-v100-1106: the seat -> tier table for any number of partners (seats 0 / 1 = TIER_PEER1 / TIER_PEER2 as
        # before, seat s >= 2 = formhp_placement.peer_tier(s) = 2 + s, never TIER_CPU)
        from flliper.srt.formhp_placement import peer_tier as _peer_tier

        want = _peer_tier(seat)
        if my_tier != want:
            raise FormhpForwardError(
                f"rank {exchange.rank} is seat {seat} (summed as partner {seat + 1} of {len(g.peers)} "
                f"by the host) and must serve tier {TIER_NAME[want]}, not "
                f"{tier_label(my_tier)}: tier codes and seats are one table."
            )
        if my_tier not in getattr(tier_map, "tiers", (my_tier,)):
            raise FormhpForwardError(
                f"rank {exchange.rank} serves tier {TIER_NAME[my_tier]} but its tier map partitions only "
                f"{[TIER_NAME[t] for t in tier_map.tiers]} (build it with n_peers={len(g.peers)})."
            )
        if tier_map.num_layers != g.layers_per_round:
            raise FormhpForwardError(
                f"tier map has {tier_map.num_layers} layers, geometry {g.layers_per_round}."
            )
        self.exchange = exchange
        self.tier_map = tier_map
        self.my_tier = my_tier
        self.experts = experts
        self.trace = trace
        self.deadline_s = deadline_s
        self.idle_poll_s = idle_poll_s
        self._cursor = _Cursor(g.layers_per_round)
        self.wait_ms_by_layer: Dict[int, float] = {}
        self.rounds_served = 0
        # WP11b: ``formhp_control.PeerControl`` -- applies the host's published tier-table records to this
        # rank's map BEFORE a round's first window (see formhp_control's ordering rule).
        self.control = control
        # formhp-round-stamp-1111: the control reads this peer's round through the cursor (CURSOR units -- the same count
        # the door sequences carry); records stamped for a later round hold, records due apply before layer 0 of that round.
        # formhp-round-stamp-1111 (review A2): with pdconc lanes the SAME control hangs on both lane runtimes; the binding
        # behind the lane rule is redone by ``formhp_construct`` for the DECODE lane (rt_d) -- ``bind_round_fn`` is one rule.
        if control is not None:
            bind_round_fn(control, self)
        # formhp-req1: the device the tier pass computes on (the tier map lives there, so do the Marlin arenas). The
        # request lands in THIS rank's window: the BAR1 region in the 3080's VRAM when the host -> peer route is BAR1,
        # the host-staged shared window (CPU memory) when barlink did not come up -- then h / ids / w arrive as CPU
        # tensors and must be moved before classify (CUDA tier map) and the Marlin call.
        self.device = torch.device(tier_map.tier_of.device)
        # formhp-window-1026: FORMHP-PEERCLOCK (where the peer's turn goes: spin / deliver / classify / experts / send), default on
        from flliper.srt.formhp_graphclock import peerclock_from_env

        try:
            self.clock = peerclock_from_env(rank=exchange.rank, layers=g.layers_per_round)
        except Exception:  # noqa: BLE001 -- an instrument never breaks construction
            self.clock = None
        # formhp-peerdev-1026: the peer's DEVICE window (formhp_peer_graph.FormhpPeerGraphRuntime, set by attach_peer_graph): a decode
        # round whose first request is visible is served by ONE graph replay instead of 48 Python windows; None = this eager loop only
        self.graph: Optional[Any] = None
        # formhp-peercold-1026 (layers/moe/formhp_peer_cold.PeerColdExecutor, attached by construct_rank): this card's share of a
        # PREFILL window's cold experts, streamed over its own link and added into its partials. None = residents only.
        self.cold: Optional[Any] = None
        # formhp-peeroom-1029 (layers/moe/formhp_peer_scratch.PeerPrefillScratch, booked by construct_rank before the peer graph
        # capture): fused_marlin_moe's cache13 + cache2 of a prefill window come out of this held buffer instead of a fresh
        # allocation at the prefill spike (formb190 TP2). None = per call (FLLIPER_FORMHP_PEER_PF_BOOK=0, tests).
        self.pf_scratch: Optional[Any] = None
        #: formhp-pfrelief-1121 step 2 (layers/moe/formhp_pf_relief.PfReliefPeer, set by formhp_construct): this card's share of the experts a slow-link seat
        #: was relieved of in a prefill window -- loaded from the shared relief ring, added to this card's partial; None = no share (the windows as before)
        self.pf_relief_peer: Optional[Any] = None
        # formhp-pfcpp-1026: the prefill window's classify in C++ (FLLIPER_FORMHP_PF_CPP, default on); the round's out-of-range
        # counter on the card (zeroed at the round's first C++ call, read at its last layer)
        from flliper.srt.layers.moe import formhp_pfcpp as _pfcpp

        self.pf_cpp = _pfcpp.enabled()
        if self.pf_cpp:
            _pfcpp.prepare()  # a cached library loads now; a missing one builds in the background (never inside a window)
        self._pf_bad: Optional[torch.Tensor] = None
        self._pf_bad_round: Optional[int] = None
        # formhp-pfcpp-1026: FORMHP-PFPY on the peer (host-thread ms per Python section of a prefill round), default on
        try:
            from flliper.srt.formhp_pfpy import peer_pfpy_from_env

            self.pfpy = peer_pfpy_from_env(rank=exchange.rank)
        except Exception:  # noqa: BLE001 -- an instrument never breaks construction
            self.pfpy = None
        # formhp-pdconc1b-lane-1029 (layers/moe/formhp_lane.PeerLanes): the two lanes of this peer (None = one lane); "D" = this
        # runtime serves decode on the main thread (graph / C++ engine), "P" = prefill on the lane-P thread
        self.lanes: Optional[Any] = None
        self.lane: Optional[str] = None
        self.rounds_sat_out = 0         # qwen-uebertrag-1223 (q14): prefill rounds the host ran without this card

    #: formhp_card_out.PeerSeat (set by formhp_construct): this card may leave the group while the server runs; None = it may not
    card_out: Optional[Any] = None

    def _leaves(self) -> bool:
        """The host has asked this card to be ready to leave: nothing is launched ahead of its request any more, a kernel would wait on the card for one that never comes."""
        return self.card_out is not None and self.card_out.leaving

    def _parked(self, stop: Optional[Callable[[], bool]]) -> Optional[bool]:
        """At a boundary. None = this card is in the group; True = it was out of it and computes again from here; False = ``stop()`` came while it was out."""
        s = self.card_out
        return None if s is None or not s.due() else bool(s.park(stop))

    @property
    def round_no(self) -> int:
        return self._cursor.round

    def _rec(self, kind, round_no, layer, chunk, seq, rows, n_chunks) -> None:
        if self.trace is not None:
            self.trace.record(kind, round_no, layer, chunk, seq, rows, n_chunks, self.exchange.geometry.host_rank)

    def apply_control(self) -> int:
        """Apply pending published tier-table records (round boundary only). With lanes (formhp-pdconc1b-lane-1029, R-L3) only
        while the OTHER lane of this peer is at its round boundary too."""
        if self.control is None or self._cursor.next_layer != 0:
            return 0
        lanes = self.lanes
        if lanes is None:
            self.control.serving_round = int(self._cursor.round)   # nemochonk-1222: the round this boundary lies before -- a round-ack record's ack names it
        try:   # formhp-buffer-swap-1119 7.2: the load thread and the control records never interleave (the lock is free unless the thread is inside one short poll)
            from flliper.srt.layers.moe import formhp_bufswap_peer as _bsp_l

            _bs_lock = _bsp_l._PEER_LOCK
        except Exception:  # noqa: BLE001
            _bs_lock = None
        if _bs_lock is not None:
            t0 = time.perf_counter()
            mine = _bsp_l.at_boundary(getattr(self.control, "data", None), getattr(self.control, "due", None))
            try:
                stood = getattr(getattr(self.control, "commit_hooks", None), "stood", None)
                if stood is not None:              # (a V100: the minute's line says how long its rounds stood behind the lane's loads, formhp_v100_copies)
                    stood((time.perf_counter() - t0) * 1e3)
                n = 0 if not mine else lanes.apply_control(self) if lanes is not None else self.control.apply_pending()
            finally:
                if mine:
                    _bs_lock.release()
        else:
            n = lanes.apply_control(self) if lanes is not None else self.control.apply_pending()
        try:   # formhp-buffer-swap-1119 S5c: this card's buffer-swap loads (answer finished copies, issue new ones) -- the round boundary is the event, no thread
            from flliper.srt.layers.moe import formhp_bufswap_peer as _bsp

            _bsp.peer_tick(getattr(self.control, "data", None))
            if self.pf_relief_peer is not None:
                self.pf_relief_peer.tick()     # formhp-pfrelief-1121: attach the shared relief ring + table once the host created them (READY word)
        except Exception as exc:  # noqa: BLE001 -- a loader failure is named once per kind, never a round's failure
            _bs_said = getattr(self, "_bufswap_said", None)
            if _bs_said is None:
                _bs_said = self._bufswap_said = set()
            if type(exc).__name__ not in _bs_said:
                _bs_said.add(type(exc).__name__)
                logger.warning("FORMHP-BUFSWAP peer tick failed: %s: %s", type(exc).__name__, exc)
        if n:   # P4: an applied control / ROWS record can move this card's free bytes: the board-only publisher is owed
            try:
                from flliper.srt import formhp_peer_vram as _pvn

                _pvn.note_event()
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        return n

    def _record_under_way(self, pw: Any) -> bool:
        """True = the host rang for a table record this peer has not applied: it napped instead of blocking, the caller looks at its window again (:class:`formhp_peerwake.RecordWatch`)."""
        want = getattr(self.control, "next_want", None)
        w = self.__dict__.get("_rec_watch")
        if w is None:
            w = self.__dict__["_rec_watch"] = _peerwake.RecordWatch()
        return w.nap(pw, None if want is None else int(want) - 1, self.idle_poll_s)

    def _report_awake(self) -> None:
        """nemochonk-422b-1225: an event of the host ended this card's idle -- its free bytes go on the board anew (``formhp_peer_vram.ask_old_reports``), with lanes only beside a closed other lane."""
        try:
            from flliper.srt import formhp_peer_vram as _pvb

            if self.lanes is None:
                _pvb.report_awake()
            else:
                self.lanes.boundary_tick(self, _pvb.report_awake)
        except Exception as exc:  # noqa: BLE001 -- the host then plans with care
            logger.warning("FORMHP-PEERVRAM report out of the idle failed: %s: %s", type(exc).__name__, exc)

    def _lane_serve(self, fn: Callable[[], Any], stop: Optional[Callable[[], bool]]) -> Any:
        """``fn()`` as one round of this lane (formhp-pdconc1b-lane-1029): opened by ``PeerLanes.begin`` (never while a record is
        pending), closed afterwards. ``_LANE_STOP`` when ``stop()`` turned true while waiting to open. Without lanes: ``fn()``."""
        lanes = self.lanes
        if lanes is None:
            return fn()
        if not lanes.begin(self, stop):
            return _LANE_STOP
        try:
            return fn()
        finally:
            lanes.end(self)

    def serve_layer(self, layer: int) -> int:
        """Serve one window; returns the total rows of the window."""
        self.apply_control()
        self._cursor.expect(layer, "FormhpPeerRuntime")
        try:
            with _fresh.window():                        # FORMHP-FRESH-FILL: nothing unless the switch is on
                rows = self._serve(layer)
        except FormhpSitsOut:
            # qwen-uebertrag-1223 (q14): the host runs this round without this card -- the round passes at once, on this side too
            self._cursor.advance_round()
            self.rounds_sat_out += 1
            raise
        except FormhpPassEnded as exc:
            # formhp-pf2b-end2-1109 P1: the host ended the PF2b stage episode while this rank waited for its next window's request. At the FIRST wait
            # of a window on the range's boundary nothing was consumed: the window is not served, the cursor is NOT poisoned (the decode round that
            # follows runs); anywhere else the epoch is undefined, as before.
            cur = self._cursor
            at_start = (cur._pos if cur._range is not None else cur.next_layer) == 0
            if not (exc.first_wait and at_start):
                cur.broken = exc
            raise
        except BaseException as exc:
            self._cursor.broken = exc
            raise
        self._cursor.advance()
        return rows

    def _early_ready(self, cold: Any, round_no: int, layer: int) -> bool:
        """formhp-peerearly-1106: may window ``layer`` stage its cold share from the host's stamp? Only inside a prefill round (the previous window of the SAME round was a
        prefill window), never the round's first window, with a live cold share on a real card; the stager is made on first use (None = the knob is off)."""
        prev = getattr(self, "_early_prev", None)
        if prev is None or prev != (round_no, layer - 1) or layer <= 0 or not _cold_dealt(cold, round_no):
            return False
        st = getattr(self, "_early", False)
        if st is False:
            from flliper.srt import formhp_peer_early as _pe

            st = _pe.from_env(getattr(self, "rank", -1), getattr(cold, "card", -1))
            self._early = st
        return st is not None

    def _rts_peer(self, ex: Any, n_chunks: int, rows: int, g: Any):
        """formhp-rtsplit-1106: the stamper of this peer for a PREFILL window (more chunks than one or more rows than a decode window);
        None for a decode window, with the knob off, or when the seat is unknown."""
        if not (g.is_prefill_window(rows, n_chunks)):
            return None
        r = getattr(self, "_rts_p", False)
        if r is False:
            from flliper.srt import formhp_rtsplit as _rtsm

            try:
                cold = getattr(self, "cold", None)
                r = _rtsm.PeerStamper.open(str(getattr(getattr(cold, "share", None), "path", "") or ""), g.seat_of(ex.rank))
            except Exception:  # noqa: BLE001 -- an instrument
                r = None
            self._rts_p = r
        return r

    def _serve(self, layer: int) -> int:
        ex = self.exchange
        g = ex.geometry
        round_no = self._cursor.round
        seq = seq_of(round_no, layer, g.layers_per_round)
        total_rows, n_chunks, k = 0, 1, 0
        rts = None  # formhp-rtsplit-1106: this window's stamper (a prefill window only)
        rl_st = None  # formhp-pfrelief-1121 step 2: this card's staged share of the window's relieved experts
        wait0 = ex.stats["waited_s"]
        clk = self.clock
        if clk is not None and layer == 0:
            clk.begin_round()
        cold = self.cold
        staged, cold_ok = None, False
        ahead_last = False   # FORMHP-COPY-GATE: layer + 1's experts wait for this window's last rows (PeerColdExecutor.rows_first)
        ex.rows_device = self.device if getattr(self.device, "type", "") == "cuda" else None
        # formhp-pfcpp-1026: FORMHP-PFPY -- armed at layer 0 of every eager round, dropped at once when chunk 0 is a decode window
        cc = _cardclock.of(self, layer)  # nemochonk-1223 FORMHP-PEER-PFTIME: the card's own time per phase of a piece (a prompt's wide pass only)
        pf = self.pfpy
        if pf is not None and layer == 0:
            pf.begin(round_no, 0)
            ex.pfpy = pf
        elif pf is not None and not pf.active:
            pf = None
        _pc = time.perf_counter
        _AW_SUB = ("await_spin", "await_hdr", "unpack", "await_flag")
        _SD_SUB = ("send_credit", "send_pack", "send_xfer", "send_flag")
        while k < n_chunks:
            t0 = time.perf_counter() if clk is not None else 0.0
            spin0 = ex.stats["waited_s"]
            if k == 0 and cold is not None and self._early_ready(cold, round_no, layer):
                # formhp-peerearly-1106 FORMHP-PEEREARLY: the previous window of this round was a prefill window -- the cold share is copied + converted from the host's
                # owners STAMP, before the request lands (the put is stream-ordered behind the 5090's dense layer; the stamp is not)
                self._early.prestage(cold, layer, seq, g.layers_per_round, round_no)
            if cc is not None:
                cc.mark("gap")
            if pf is not None:
                if k == 0:
                    pf.window_start()
                t_aw = _pc()
                aw0 = sum(pf.ms[kk] for kk in _AW_SUB)
            try:
                h, ids, w, n = ex.await_request(round_no, layer, k, deadline_s=_boot_window.deadline(self.deadline_s, rank=ex.rank))
            except FormhpPassEnded as _pe:
                _pe.first_wait = k == 0     # formhp-pf2b-end2-1109 P1: nothing of this window consumed yet
                raise
            except FormhpSitsOut:
                if pf is not None:          # q14: the section clock began this round a moment ago
                    pf.cancel()
                    ex.pfpy = None
                raise
            # formhp-einecode LA12f (FORMHP-PFCOMPACT on the rank path, boot LA12B5d): a COMPACT request holds only the n rows whose top-k hit this card's experts; the window's plan
            # numbers (sub-chunk rows, prefill-window test, stamps, tokens) are the DENSE rows of its header, the experts see the n rows, the partial goes back compact
            dense_c = getattr(ex, "request_dense_rows", None)
            win_rows = int(dense_c) if dense_c is not None else int(h.shape[0])
            if k == 0 and getattr(self, "_early", None) is not None:
                self._early.note_request()
            rts = self._rts_peer(ex, n, win_rows, g) if k == 0 else rts  # formhp-rtsplit-1106 (prefill windows only)
            if rts is not None and k == 0:
                rts.begin(round_no, layer)
            if pf is not None:
                if layer == 0 and k == 0 and not g.is_prefill_window(win_rows, n):
                    pf.cancel()  # a decode round: nothing to time, no line (formhp-pfgil-1028: its switch interval restored)
                    ex.pfpy = None
                    pf = None
                else:
                    t_py = _pc()
                    pf.add("await_other", (t_py - t_aw) * 1000.0 - (sum(pf.ms[kk] for kk in _AW_SUB) - aw0))
                    if layer == 0:
                        pf.tokens += win_rows
            if cc is not None:
                cc.mark("req" if k else "req0")
            elif layer == 0 and k == 0 and n > 1 and g.is_prefill_window(win_rows, n):
                cc = _cardclock.start(self, round_no, g.prefill_sub_chunk_rows, n)
            if cold is not None and (getattr(ex, "rows_direct", False) or h.device != self.device):
                cold.rows_from_host = True      # FORMHP-COPY-GATE: the rows come over the link this card's experts come over
            if h.device != self.device:
                h, ids, w = h.to(self.device), ids.to(self.device), w.to(self.device)
            if ahead_last and k == n_chunks - 1:
                cold.prefetch_next(layer, seq, g.layers_per_round)
            if pf is not None:
                t1 = _pc()
                pf.add("todev", (t1 - t_py) * 1000.0)
                t_py = t1
            t_deliver = time.perf_counter() if clk is not None else 0.0
            evp = clk.event_pair() if clk is not None else None
            if evp is not None:
                evp[0].record()
            if k == 0:
                n_chunks = n
            elif n != n_chunks:
                raise FormhpSequenceDisagreement(
                    f"chunk {k} of window ({round_no}, {layer}) announces {n} chunks, chunk 0 said {n_chunks}."
                )
            rows = win_rows   # LA12f: the DENSE rows of the window (= the slot's rows for a dense request)
            n_rows = int(h.shape[0])
            if k < n_chunks - 1 and rows != g.prefill_sub_chunk_rows:
                raise FormhpSequenceDisagreement(
                    f"non-final chunk {k} of window ({round_no}, {layer}) has {rows} rows, the "
                    f"sub-chunk plan says {g.prefill_sub_chunk_rows}."
                )
            self._rec("await_request", round_no, layer, k, seq, rows, n_chunks)
            if layer == 0 and k == 0 and g.is_prefill_window(rows, n_chunks):
                _fresh.begin(rows, f"rank {ex.rank}")
            tl = _tally.window(False, ex.rank, round_no, layer if k == 0 else -1, rows, n_chunks) if g.is_prefill_window(rows, n_chunks) else None      # FORMHP-PASS-TALLY
            if tl is not None:
                for _own, _nm, _wh in ((getattr(cold, "_stream", None), "tier_fn", "cold"), (self.pf_relief_peer, "tier_fn", "relief")) if layer == 0 and k == 0 else ():
                    _tally.watch(_own, _nm, _wh)
                tl.open(layer, k, h, ids, w, dense_c)
            # formhp-exprec-1029: this window's phase for the expert precision switch (resident call AND the cold apply below); the
            # host's rule (more rows than a decode window, or several chunks) -- set per window on the serve thread
            _xp_window_phase(g.is_prefill_window(rows, n_chunks))
            if cold is None and layer == 0 and (g.is_prefill_window(rows, n_chunks)):   # formhp-vramboss-s4d-1109 D0b: the round's price without a cold clock
                from flliper.srt import formhp_peer_vram as _pvb

                _pvb.board_round_rows(rows, round_no, id(self))
                self._vb_open = True   # THIS runtime's prefill round (a lane-D runtime's last layer never closes lane P's round)
            # formhp-pfcpp-1026: a prefill window's classify + both tier inputs in ONE C++ call, its range verdict counted on the card
            # and checked at the round end (tier_map.classify read aminmax per chunk: a sync on the compute stream). None = Python.
            fused = (self._pf_peer_classify(layer, ids, w, round_no)
                     if (self.pf_cpp and (g.is_prefill_window(rows, n_chunks)) and n_rows > 0) else None)
            if fused is not None:
                cls = None
                slots, weights, f_cs, f_cw = fused
                if pf is not None:
                    pf.note_cpp("classify")
            elif n_rows == 0:
                cls = None   # LA12f: a compact chunk without a hit row on this card: nothing to classify or compute, the partial is the empty one
            else:
                cls = self.tier_map.classify(layer, ids)
            if pf is not None:
                t1 = _pc()
                pf.add("classify", (t1 - t_py) * 1000.0)
                t_py = t1
            if fused is None and n_rows > 0:
                slots, weights = tier_inputs(cls, self.my_tier, w)
            t_classify = time.perf_counter() if clk is not None else 0.0
            if pf is not None:
                t1 = _pc()
                pf.add("tiers", (t1 - t_py) * 1000.0)
                t_py = t1
            pend = None
            if k == 0:
                staged, cold_ok = None, False
                # formhp-peercold-1026: a prefill window (the host's rule: more rows than a decode window) carries this card's share
                # of the cold experts; the host stamped the owners before it put the requests
                if cold is not None and g.is_prefill_window(rows, n_chunks) and _cold_dealt(cold, round_no):
                    ahead_last = n_chunks > 1 and getattr(cold, "rows_first", False)
                    pend, cold_ok = self._cold_begin(cold, layer, round_no, seq, rows, n_chunks, spin0, ahead=not ahead_last)
                    if cold_ok and dense_c is not None and not getattr(cold, "compact_ok", False):
                        # formhp-einecode LA12g A2 (review LA12B5f'): the host takes a compact seat out of the cold split (HostPeerCold.no_cold_cards, formhp_construct.attach_peer_cold), so a compact
                        # window with cold rows for THIS seat is a protocol violation: the cold share needs every row of the chunk. Named, never a silent wrong sum.
                        raise FormhpSequenceDisagreement(f"FORMHP-PFCOMPACT: compact request AND cold rows for this seat (rank {ex.rank}, window "
                                                         f"({round_no}, {layer})): the host must not give a compact seat a cold share")
            if pf is not None:
                t1 = _pc()
                pf.add("cold_begin", (t1 - t_py) * 1000.0)
                t_py = t1
            # formhp-pfbal-1026: the resident experts are timed in EVERY window of a prefill round, not only in those with a cold
            # share (formb49: a stream-all round without one printed resident_ms=0.0 and ST_RES never learnt the 3080's load)
            ev_res = cold.clock.spans.mark() if (cold is not None and cold.clock.active) else None
            # formhp-peeroom-1029: a prefill window's Marlin caches from the held scratch (resident call + cold apply below)
            pf_win = _pscr.window(self.pf_scratch, g.is_prefill_window(rows, n_chunks))
            ps = self._peer_sums() if n_rows > 0 and g.is_prefill_window(rows, n_chunks) else None      # FORMHP-PEER-SUMS (None = another format's experts, or switched off: as ever)
            if ps is not None:
                h = _psums.once_fp16(h)
            with pf_win:
                if n_rows == 0:
                    partial = torch.zeros((0, g.hidden_size), dtype=torch.float32, device=self.device)   # LA12f
                else:
                    partial = self.experts(layer, h, slots, weights) if ps is None else ps.own(layer, h, slots, weights)
                    if tl is not None:
                        tl.part("own", None, slots, weights, partial)
            if ev_res is not None:
                cold.clock.spans.add("resident", ev_res, cold.clock.spans.mark())
            if cc is not None:
                cc.mark("mid")
            if pf is not None:
                t1 = _pc()
                pf.add("resident", (t1 - t_py) * 1000.0)
                t_py = t1
            if cold_ok:
                counted = _tally.mark()                        # (behind the card's own experts: they stay, whatever becomes of the share)
                try:
                    if k == 0:
                        staged = cold.stage_finish(pend)
                        if not ahead_last and hasattr(cold, "prefetch_next"):  # formhp-prefill3-1026: layer + 1's share rides the link now
                            cold.prefetch_next(layer, seq, g.layers_per_round)
                    if staged is not None and n_rows > 0:      # (a compact chunk without a row for this card: nothing to add)
                        cs_, cw_ = (f_cs, f_cw) if fused is not None else tier_inputs(cls, TIER_CPU, w)
                        with _pscr.window(self.pf_scratch, True):
                            if ps is None:
                                partial = partial.to(torch.float32) + cold.apply(staged, h, cs_, cw_)
                            else:
                                part = cold.apply(staged, h, cs_, cw_, add=ps.add)
                                partial = partial if part is None else partial.to(torch.float32) + part
                except Exception as exc:  # noqa: BLE001 -- named: the host computes this share from this chunk on
                    cold.fail(layer, seq, k, exc)
                    _tally.back(counted)                       # FORMHP-PASS-TALLY: .. and counts it, so nothing of it is this card's, should it have failed behind its count
                    staged, cold_ok = None, False
                    if ps is not None:
                        partial = None                         # (a part of the share may stand in these sums already)
                if partial is None:                            # .. behind the exception, which holds on to them: there is no room for two
                    partial = ps.anew(layer, h, slots, weights)
                if cold_ok and hasattr(cold, "say"):
                    cold.say(layer, seq, -(k + 1))             # it is in this answer: the host waits for this word, or for the other one
            # formhp-pfrelief-1121 step 2: this card's share of the experts a slow-link seat was relieved of in this window (the host wrote the layer's table row
            # before its first put). No fall-back: the host masked those lookups in the seat's payload -- a failure raises by name.
            _rp = self.pf_relief_peer
            if _rp is not None and dense_c is None and n_rows > 0 and g.is_prefill_window(rows, n_chunks):   # the row's ARMED stamp decides, not the window's size
                if k == 0:
                    rl_st = _rp.begin(round_no, layer)
                if rl_st is not None:
                    with _pscr.window(self.pf_scratch, True):
                        partial = partial.to(torch.float32) + _rp.apply(rl_st, h, ids, w)
                if k == n_chunks - 1:
                    _rp.end_window(round_no, layer)      # (behind a window without a share, too: the next layer's may be written by now)
            if pf is not None:
                t1 = _pc()
                pf.add("cold_apply", (t1 - t_py) * 1000.0)
                t_py = t1
                sd0 = sum(pf.ms[kk] for kk in _SD_SUB)
            pz = getattr(self, "zc", None)
            if pz is not None and pz.ready and not g.is_prefill_window(rows, n_chunks) and fused is None:
                # formhp-zc3-1027: a decode window the graph declined -- this card's announced share of the CPU tier, as in the graph
                partial = pz.apply_eager(layer, round_no, h, tier_inputs(cls, TIER_CPU, w)[0], w, partial)
            if evp is not None:
                evp[1].record()
            t_experts = time.perf_counter() if clk is not None else 0.0
            if cc is not None:
                cc.mark("relief")
                w_cc = ex.stats["waited_s"]
            if ps is not None:
                partial = ps.answer(partial)
            _check_partial(partial, n_rows, g.hidden_size, f"peer tier {TIER_NAME[self.my_tier]}")
            if tl is not None:
                tl.shut(partial)
                if layer == g.layers_per_round - 1 and k == n_chunks - 1:
                    tl.end()
            if rts is not None and k == 0:
                rts.sent(round_no, layer)
            if dense_c is not None:   # LA12f: the compact partial of the n hit rows (the host scatters it dense-equivalently)
                ex.send_partial_compact(partial, round_no, layer, k, n_chunks, int(dense_c), deadline_s=self.deadline_s)
            else:
                ex.send_partial(partial, round_no, layer, k, n_chunks, deadline_s=self.deadline_s)
            if ps is not None:                                 # (the answer has gone out of the sums: they make room for the next sub-chunk's)
                partial = None
                ps.sent()
            if getattr(ex, "rows_direct", False):
                ex.rows_done()
            if layer == g.layers_per_round - 1 and k == n_chunks - 1 and getattr(ex, "rows_device", None) is not None:
                ex.rows_close()
            if cc is not None:
                cc.mark("send", (ex.stats["waited_s"] - w_cc) * 1000.0)
            if k == n_chunks - 1:   # formhp-peerearly-1106: the next window of this round may stage from its stamp when this one was a prefill window
                self._early_prev = (round_no, layer) if (g.is_prefill_window(rows, n_chunks)) else None
                if getattr(self, "_early", None) is not None:
                    self._early.drop_pre()   # review 90-4: no early copy outlives its window
            if rts is not None and k == n_chunks - 1:
                rts.done(round_no, layer, rows, n_chunks)
            if pf is not None:
                t1 = _pc()
                pf.add("send_other", (t1 - t_py) * 1000.0 - (sum(pf.ms[kk] for kk in _SD_SUB) - sd0))
                t_py = t1
            if clk is not None:
                clk.window(ex.stats["waited_s"] - spin0, t0, t_deliver, t_classify, t_experts, time.perf_counter())
            self._rec("send_partial", round_no, layer, k, seq, rows, n_chunks)
            if cold is not None and cold.clock.active:
                cold.clock.walked += rows
                if layer == 0:
                    cold.clock.tokens += rows
            total_rows += rows
            k += 1
            if pf is not None:
                pf.add("instr", (_pc() - t_py) * 1000.0)
        if cc is not None and layer == g.layers_per_round - 1:
            _cardclock.done(self, cc)
        if layer == g.layers_per_round - 1 and getattr(self, "_psums", None):      # FORMHP-PEER-SUMS (in front of the pass's price, below)
            self._psums.end_pass(n_chunks, relief=self.pf_relief_peer is not None)
        self.wait_ms_by_layer[layer] = (ex.stats["waited_s"] - wait0) * 1000.0
        if cold is not None and cold.clock.active:
            cold.clock.add_wait((ex.stats["waited_s"] - wait0) * 1000.0)
            if layer == g.layers_per_round - 1:
                cold.end_round(g.layers_per_round)
                if getattr(self, "_early", None) is not None:   # formhp-peerearly-1106: the round's wait_copy (PREFILLBW) for the FE, and no early copy left over
                    self._early.note_round(str(getattr(getattr(cold, "clock", None), "last_bw_line", "") or ""))
        if cold is None and layer == g.layers_per_round - 1 and getattr(self, "_vb_open", False):   # formhp-vramboss-s4d-1109 D0b: close the round this runtime opened
            from flliper.srt import formhp_peer_vram as _pvb

            self._vb_open = False
            _pvb.board_round_end()
        if clk is not None and layer == g.layers_per_round - 1:
            clk.end_round()
        if layer == g.layers_per_round - 1 and self._pf_bad_round == round_no:
            self._pf_check_bad()  # formhp-pfcpp-1026: the round's range verdict of the C++ classify (raises by name)
        if pf is not None:
            pf.window_end(n_chunks)
            if layer == g.layers_per_round - 1:
                ex.pfpy = None
                try:
                    pf.end()
                except Exception:  # noqa: BLE001 -- an instrument never breaks the loop
                    logger.exception("FORMHP-PFPY: the peer line could not be built")
                    pf.cancel()
        return total_rows

    def _peer_sums(self) -> Any:
        """FORMHP-PEER-SUMS of this card (``formhp_peer_sums.PeerSums``), asked for once: None = every sub-chunk as ever."""
        got = getattr(self, "_psums", False)
        if got is False:
            got = self._psums = _psums.PeerSums.of(self.experts, self.exchange.geometry.prefill_sub_chunk_rows)
        return got

    def _pf_peer_classify(self, layer: int, ids: torch.Tensor, w: torch.Tensor, round_no: int):
        """formhp-pfcpp-1026: ``(my_slots, my_w, cpu_slots, cpu_w)`` of a prefill request chunk from the C++ classify; None = Python."""
        from flliper.srt.layers.moe import formhp_pfcpp

        bad = self._pf_bad
        if bad is None or bad.device != ids.device:
            bad = self._pf_bad = torch.zeros(1, dtype=torch.int64, device=ids.device)
            self._pf_bad_round = None
        if self._pf_bad_round != round_no:
            bad.zero_()
            self._pf_bad_round = round_no
        return formhp_pfcpp.peer_classify(self.tier_map, layer, ids, w, self.my_tier, bad)

    def _pf_check_bad(self) -> None:
        """The range verdict of the round's C++ classify calls: ONE read at the round's last layer (the card is done with the
        round by then: its last partial was sent). Out-of-range ids raise the named TierMapError, as the Python classify did per
        chunk (its index_select would have hit a device assert; the C++ classify clamped them)."""
        rnd = self._pf_bad_round
        self._pf_bad_round = None
        if self._pf_bad is None:
            return
        n = int(self._pf_bad.item())
        if n:
            raise TierMapError(f"{n} router ids outside 0..{self.tier_map.num_experts - 1} in round {rnd} on peer rank "
                               f"{self.exchange.rank} (prefill request chunks; range verdict of the C++ classify read at the round end)")

    def _cold_begin(self, cold: Any, layer: int, round_no: int, seq: int, rows: int, n_chunks: int, spin0: float, ahead: bool = True):
        """formhp-peercold-1026: chunk 0 of a prefill window -- this card's rows (spin on the host's stamp), the copy of their
        bytes queued on the side stream. ``(pending, ok)``; a failure is named on the board (the host computes the share).
        ``ahead`` False: layer + 1's share is queued behind the window's last rows (:meth:`_serve`), not here."""
        if layer == 0 and not cold.clock.active:
            cold.clock.begin(cold.cuda)
        try:
            t0 = time.perf_counter()
            mine = cold.rows_of(layer, seq)
            if cold.clock.active:
                cold.clock.add_wait((time.perf_counter() - t0) * 1000.0)
                cold.note_window(layer, len(mine))
            if not mine:
                # formhp-prefill3-1026: no share in this layer -- the link is free now: queue layer + 1's share at once
                if ahead and hasattr(cold, "prefetch_next"):
                    cold.prefetch_next(layer, seq, self.exchange.geometry.layers_per_round)
                return None, False
            # formhp-prefill3-1026: the copy queued one window early (prefetch_next) when its rows are this window's owners
            early = getattr(self, "_early", None)   # formhp-peerearly-1106
            pre = early.take(layer, seq, mine) if early is not None else None
            if pre is not None:
                return pre, True   # the pending copy queued from the stamp; stage_finish stays after the resident experts (review 90-1)
            pend = cold.take_prefetched(layer, seq, mine) if hasattr(cold, "take_prefetched") else None
            return (pend if pend is not None else cold.stage_copy(layer, mine)), True
        except FormhpSequenceDisagreement:
            raise
        except Exception as exc:  # noqa: BLE001
            cold.fail(layer, seq, 0, exc)
            return None, False

    def serve_round(self, stop: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """One forward pass = ``L`` windows. With ``stop`` the round-start wait is
        an idle poll (between requests there may be no pass for minutes) that
        returns ``None`` when ``stop()`` turns true; waits INSIDE the round
        always use the strict deadline."""
        L = self._cursor.layers
        g = self.graph
        pz = getattr(self, "zc", None)
        if pz is not None and self._cursor.next_layer == 0 and not pz.ready and pz.failed is None:
            pz.activate()  # formhp-zc3-1027: once the host published the shared arena -- card self-test, READY (no round in flight here)
        # formhp-pdconc1b-fixlane-1030 (Q1 S9): with lanes the cold ring belongs to lane P's runtime; its idle tick runs at either
        # lane's boundary while the OTHER lane is closed (PeerLanes.boundary_tick) -- never beside a lane-D round (give-back ->
        # empty_cache = cudaFree / device sync mid-round, unlocked lease dicts) nor beside a lane-P round (the ring it uses)
        lanes_t = self.lanes
        cold_t = self.cold if lanes_t is None else getattr(lanes_t.rt.get("P"), "cold", None)
        if self._cursor.next_layer == 0 and cold_t is not None and hasattr(cold_t, "idle_tick"):
            try:  # formhp-peerring-1027: a cold-ring loan with no prefill round for a while goes back to the expert slots
                if lanes_t is None:
                    cold_t.idle_tick()
                else:
                    lanes_t.boundary_tick(self, cold_t.idle_tick)
            except Exception as exc:  # noqa: BLE001 -- named, the next round retries
                logger.warning("FORMHP-PEERCOLD RING give-back failed: %s: %s", type(exc).__name__, exc)
        if self._cursor.next_layer == 0 and cold_t is None:
            try:  # formhp-vramboss-s4d-1109 D0b: no cold share on this boot -> the peer's free / trimmable bytes still reach the host (board-only share), at the same round boundary
                from flliper.srt import formhp_peer_vram as _pvb

                if _pvb.attached():
                    _pvb.board_round_check(self._cursor.round, id(self))   # N5: a board round that never reached its last layer is closed at the NEXT boundary
                if _pvb.attached() and _pvb.publish_due():   # P4: events only (first round, a prefill round's end, an applied record) -- not every decode round
                    if lanes_t is None:
                        _pvb.round_start()
                    else:
                        lanes_t.boundary_tick(self, _pvb.round_start)
            except Exception as exc:  # noqa: BLE001 -- named, the next round retries
                logger.warning("FORMHP-PEERVRAM-BOARD round-start publish failed: %s: %s", type(exc).__name__, exc)
        if g is not None and stop is not None and self._cursor.next_layer == 0 and getattr(g, "prearm_ok", False):
            # formhp-peerpipe-1026 (D2b): the round graph is launched BEFORE the host's request (layer 0 waits on the device; Basalt starts
            # its peer kernel ahead of the host graph). Control records published between rounds are applied first; a request the armed
            # graph cannot take (rows / prefill / a record that arrived with it) is declined unconsumed and served by the classic path below.
            self.apply_control()
            was_out = self._parked(stop)
            if was_out is not None:
                return self.serve_round(stop) if was_out else None
            st_rows = _pf2b_detached_round(self)   # formhp-pf2b-runner-1108: a GO record applied -> this round is the stage pass
            if st_rows is not None:
                self.rounds_served += 1
                return st_rows
            res = "classic" if _errand() or self._leaves() else self._lane_serve(lambda: g.serve_round_prearmed(stop), stop)
            if res == "stop" or res is _LANE_STOP:
                return None
            if isinstance(res, int):
                self.rounds_served += 1
                return res
        if self._cursor.next_layer == 0 and (stop is not None or self.control is not None):
            t0 = time.monotonic()
            n_ctrl = 0
            # formhp-bs6r3-1027: a cascade PREPARE changes no map and no longer declines a pre-armed round (formhp_xchg_kernels.cu
            # FORMHP_CTRL_KIND_PREPARE) -- the pending-record share counts only map-changing (COMMIT) records
            c0 = int(getattr(self.control, "n_commits", 0) or 0) if self.control is not None else 0
            _redo, _woke = 0, False
            while True:
                _pw = _peerwake.peer_wake()
                # formhp-idleloop-1112: THIS waiter's own mark of the wake generation, taken BEFORE the checks below -- an event that lands between a check and the wait has
                # already moved the generation (no lost wake), and lane D / lane P (one PeerWake per process) never clear each other's wake
                _mark = _pw.mark() if _pw is not None else 0
                _got = self.apply_control()
                n_ctrl += _got
                if _got:
                    _redo = 0   # a control record WAS the reason the armed graph declined: not the defect the count below names
                was_out = self._parked(stop)
                if was_out is not None:
                    return self.serve_round(stop) if was_out else None
                more = _errand()                             # (one step of it, then a request that has come is served)
                if _woke:       # (behind the record it may have been woken for)
                    _woke = False
                    self._report_awake()
                st_rows = _pf2b_detached_round(self)   # formhp-pf2b-runner-1108: a GO record applied -> this round is the stage pass
                if st_rows is not None:
                    self.rounds_served += 1
                    return st_rows
                if _peer_request_pending(self.exchange, self._cursor.round, 0, 0):
                    # the request is visible only AFTER the host's control record (same ordered link, host
                    # program order): one more look closes the check-then-arrive race
                    n_ctrl += self.apply_control()
                    if g is not None and hasattr(g, "note_ctrl_classic"):
                        # formhp-peerrtt-1027: one observation per round for the pre-arm's pending-record share (formhp_peer_graph.note_ctrl)
                        commits = (int(getattr(self.control, "n_commits", 0) or 0) - c0) if self.control is not None else n_ctrl
                        g.note_ctrl_classic(commits > 0)
                    break
                if stop is not None and stop():
                    return None
                if stop is None and time.monotonic() - t0 >= _boot_window.deadline(self.deadline_s, rank=self.exchange.rank):
                    break  # the strict-deadline error comes from serve_layer's await
                if more:
                    continue
                if _pw is not None and _pw.armed and stop is not None and not _pw.stop_pending:
                    # formhp-idleloop-1112: the host's wake is connected and complete (idle edge + control publish both announced) and no stop source fired. BUSY = work is
                    # coming: arm exactly as the pre-armed branch above does (kernel + engine, event driven on the card, the CPU asleep in the engine's wait). The host IDLE
                    # (``idle_signalled``) is the ONLY state this loop BLOCKS in -- until the host's next event: a control record, BUSY, a STOP, or the end of its connection
                    # (EOF = the host is gone). BUSY without an armable graph here (lane P: ``graph`` None / no prearm; lane D in the fallback) is NOT blocked: BUSY rings only at
                    # the edge, a request that becomes visible later rings nothing -- that case keeps the old poll below.
                    if _pw.busy and g is not None and getattr(g, "prearm_ok", False) and not self._leaves():
                        res = self._lane_serve(lambda: g.serve_round_prearmed(stop), stop)
                        if res == "stop" or res is _LANE_STOP:
                            return None
                        if isinstance(res, int):
                            self.rounds_served += 1
                            return res
                        # "classic" / "declined": look at once (request, control, stop, the host's state) -- no nap; a declined arm names an event that is already visible.
                        # A COUNT (never a clock) names the defect where it is not: 64 re-arms in a row that served and consumed nothing.
                        _redo += 1
                        if _redo > 64:
                            if _redo == 65:
                                logger.warning("FORMHP-PEERWAKE rank %s: 64 pre-armed rounds in a row ended without a request, a control record or a stop -- DEFECT (the armed "
                                               "graph returns at once); the old short nap is the net until a round is served", getattr(self.exchange, "rank", "?"))
                            time.sleep(self.idle_poll_s)
                        continue
                    if _pw.idle_signalled():
                        if not self._record_under_way(_pw):
                            from flliper.srt.pdflip import gc_instrument as _gci

                            _gci.partner_idle(_pw, _mark)   # FORMHP-GC-QUIET: the garbage collector's full pass belongs here
                            _pw.wait_change(_mark)
                            _woke = True
                        continue
                time.sleep(self.idle_poll_s)
        if self.lanes is not None and self._cursor.next_layer == 0:
            res = self._lane_serve(lambda: self._serve_rest(L), stop)
            return None if res is _LANE_STOP else res
        return self._serve_rest(L)

    def _serve_rest(self, L: int) -> Optional[int]:
        """The round from the visible request on: the device round when the graph takes it, else the eager windows."""
        if self.graph is not None and self._cursor.next_layer == 0:
            # formhp-peerdev-1026: the whole round on the device (the request of layer 0 is visible, the control records applied);
            # None = declined (prefill chunks, a row count no graph covers): this round runs the eager loop below
            rows_g = self.graph.serve_round()
            if rows_g is not None:
                self.rounds_served += 1
                return rows_g
            # formhp-pf3080-1110 FORMHP-PEER-PFGRAPH: a PREFILL window the decode graph declined (several chunks / more rows than a decode window) runs as graph
            # pieces (wait_pf -> classify -> Marlin at a fixed width -> put_pf, the V100's kernels and pattern); None = not a prefill window, or the eager
            # loop below (named + counted there). The cursor sits at layer 0 either way.
            pf = getattr(self.graph, "pf", None)
            if pf is not None and self._cursor.next_layer == 0:
                rows_pf = pf.serve_window(self)
                if isinstance(rows_pf, int):
                    self.rounds_served += 1
                    return rows_pf
            self._eager_live_note(pf)
        rows0: Optional[int] = None
        for layer in range(self._cursor.next_layer, L):
            try:
                rows = self.serve_layer(layer)
            except FormhpSitsOut:       # q14: nothing of this round is ours
                self.rounds_served += 1
                return 0
            if rows0 is None:
                rows0 = rows
            elif rows > rows0:         # fewer is a model whose upper blocks skip rows nobody reads (deepseek_v41.V41Text.spared); every window names its own count
                raise FormhpSequenceDisagreement(
                    f"layer {layer} window has {rows} rows, the pass started with {rows0}."
                )
        self.rounds_served += 1
        return rows0

    def _eager_live_note(self, pf: Any) -> None:
        """formhp-v100set-1110 ("ein Code": the V100 peer's live eager counter, formhp-v100eagerlive-1110, for the 3080 too): the decode graph declined this round and no prefill
        piece took it, so the eager loop serves it. Count it by NAMED reason (the prefill defect ``serve_window`` left, else the decode graph's last soft decline) and write
        ``3080 EAGER reason=<r> bs=- rows=<dense rows> chunks=<n> n=<events of r> total=<all eager rounds, this one included> rank=<r>`` at the 1st and every 64th event of
        that reason -- the shared formhp_peer_pfpieces.eager_live_line (a count at the eager branch, never a clock). Never raises."""
        try:
            from flliper.srt.layers.moe import formhp_peer_pfpieces as _pfp

            cause = pf.take_eager_cause() if pf is not None else None
            reason, rows, chunks, noted = cause if cause is not None else (str(getattr(self.graph, "last_decline", "") or "declined"), 0, 0, False)
            by = self.__dict__.setdefault("_eager_by_reason", {})
            total = sum(by.values()) + 1
            line = _pfp.eager_live_line(by, reason, rows, chunks, total, rank=self.exchange.rank, label="3080 EAGER", quiet=noted)
            if line is not None:
                logger.info("%s", line)
        except Exception:  # noqa: BLE001 -- an instrument never stops the peer
            pass

    def serve_forever(self, should_stop: Callable[[], bool]) -> int:
        try:   # formhp-idleloop-1112: the listener of the host's events is bound BEFORE the first round (the host's first connect must find it); None = switch off / cannot listen
            _peerwake.ensure_peer(int(self.exchange.rank))
        except Exception as exc:  # noqa: BLE001 -- the old release timer and poll loop stay
            logger.warning("FORMHP-PEERWAKE rank %s: not started (%s: %s) -- the old release timer and the poll loop", getattr(self.exchange, "rank", "?"), type(exc).__name__, exc)
        try:   # formhp-idle-kpi-1113 (I2B5): the target figure of the idle load -- idle power of THIS card + spin share, one NVML-read window per idle episode (default ON, FLLIPER_FORMHP_IDLE_KPI)
            from flliper.srt import formhp_idle_kpi as _idle_kpi

            _idle_kpi.start_for_peer(_peerwake.peer_wake(), int(self.exchange.rank), getattr(self, "device", None))
        except Exception as exc:  # noqa: BLE001 -- an instrument never stops the peer
            logger.warning("FORMHP-IDLEKPI rank %s: not started (%s: %s)", getattr(self.exchange, "rank", "?"), type(exc).__name__, exc)
        if self.pf_cpp:
            # formhp-pfwarm-1030: BEFORE the first serving round and before lane P starts -- the only armed spin so far was the boot
            # self-test, released and synchronized. The cuda library of the prefill window is warm from here on (or not loaded at all):
            # its first kernel launch is never a lazy module load next to lane D's idle armed spin (formb211 1030_225003).
            from flliper.srt.layers.moe import formhp_pfcpp as _pfcpp

            _pfcpp.warm_gate(self.device, who=f"peer rank {self.exchange.rank}")
        try:   # formhp-idleloop-1112 (review D): the swap engine's open + the swap / lane-P torch ops launch their first kernels HERE, before lane P and before the first armed spin
            from flliper.srt import formhp_peer_warm as _peer_warm

            _peer_warm.warm_first_launches(getattr(self, "device", None), who=f"peer rank {self.exchange.rank}", rank=int(self.exchange.rank))
        except Exception as exc:  # noqa: BLE001 -- named in the module; serving goes on
            logger.warning("FORMHP-PEER-WARM rank %s: not run (%s: %s)", getattr(self.exchange, "rank", "?"), type(exc).__name__, exc)
        lanes = self.lanes
        if lanes is not None and self.lane == "D":
            # formhp-pdconc1b-lane-1029: lane P on its own thread (own CUDA stream), lane D here; a failure of either ends both
            lanes.start_p(should_stop)
            stop = lambda: should_stop() or lanes.p_error is not None  # noqa: E731
            try:
                while self.serve_round(stop=stop) is not None:
                    pass
            finally:
                lanes.stop_p()
            if lanes.p_error is not None:
                raise lanes.p_error
            return self.rounds_served
        while self._another_round(should_stop):
            pass
        return self.rounds_served

    def _another_round(self, stop: Callable[[], bool]) -> bool:
        """-> is there more to come? A round that breaks off is the server's end, unless the server has gone on without this card (formhp_card_out.PeerSeat.given_up)."""
        try:
            return self.serve_round(stop=stop) is not None
        except FormhpPeerDeadline as exc:
            if self.card_out is None or not self.card_out.given_up(exc):
                raise
            return True


#: formhp-pdconc1b-lane-1029: ``FormhpPeerRuntime._lane_serve`` 's answer when ``stop()`` turned true while the lane waited to open
_LANE_STOP = object()


# ---------------------------------------------------------------------------
# Process-global install + the two hook points (model forward, model runner)
# ---------------------------------------------------------------------------
_HOST_RT: Optional[FormhpHostRuntime] = None
_PEER_RT: Optional[FormhpPeerRuntime] = None


#: formhp-legacy-1026: FORMHP-OVERFLOW is logged for the first overflow event and every Nth after (per-round counts are
#: on the FORMHP-ROUND line).
OVERFLOW_LOG_EVERY = 1024
#: nemochonk-1219 (e8): seconds between two FORMHP-COLDSTREAM FALLBACK lines after the first of the boot (each carries the true count)
COLD_FALLBACK_LOG_S = 60.0


def overflow_log_due(events: int) -> bool:
    """The FORMHP-OVERFLOW sampling: the first overflow event, then every OVERFLOW_LOG_EVERY-th."""
    return int(events) == 1 or int(events) % OVERFLOW_LOG_EVERY == 0


def formhp_active() -> bool:
    """FLLIPER_FORMHP (set by the launcher's --formhp mode, WP10)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP.get())


def formhp_host_graph_blocker(is_draft_worker: bool) -> Optional[str]:
    """Why THIS runner does NOT capture its target graphs as the Form B host -- the NAMED reason -- or ``None`` when it does
    (formhp-v-1025, adapted by formhp-v2-1026). Process state only (role from the boot plan published by ``formhp_prepare_process``,
    env, CUDA, installed runtime), identical on every host start, never a module probe.

    * not the host role / draft runner / no ``--formhp``: the peers (and the draft) are not graph runners of this feature;
    * ``FLLIPER_FORMHP_GRAPH=0`` / no CUDA device;
    * the vocabulary heads are SHARDED (``formhp_heads.vocab_is_unsharded()`` False: ``FLLIPER_FORMHP_HOST_ONLY_HEADS=0`` and no F13
      role plan): the host forward then holds a TP collective (embed all-reduce / logits all-gather) that a rank-local capture
      cannot replay against peers that never captured it -- formhp-u makes the host's heads full-vocab, formhp-t/u are what let the
      host graph be collective-free; without them it stays eager by name;
    * the construction fell back (``FORMHP-GRAPH FALLBACK`` line): the installed host runtime has no graph runtime, and capturing the
      eager Python window would record host syncs."""
    if is_draft_worker or not formhp_active():
        return "not a Form B target runner"
    from flliper.srt.formhp_graph_window import graph_enabled

    if not graph_enabled():
        return "FLLIPER_FORMHP_GRAPH=0"
    if not torch.cuda.is_available():
        return "no CUDA device"
    from flliper.srt.formhp_construct import get_process_boot

    got = get_process_boot()
    if got is None or got[1] != "host":
        return "not the Form B host (peers stay eager: their loop is a flag loop)"
    from flliper.srt.formhp_heads import vocab_is_unsharded

    if not vocab_is_unsharded():
        return (
            "the vocabulary heads are sharded (FLLIPER_FORMHP_HOST_ONLY_HEADS=0 and no Form A role plan): the host forward holds an "
            "embed all-reduce / logits all-gather that a rank-local capture cannot replay"
        )
    if _HOST_RT is not None and _HOST_RT.graph is None:
        return "the host runtime was built without the graph runtime (see the FORMHP-GRAPH FALLBACK construction line)"
    return None


def formhp_host_graph_wanted(is_draft_worker: bool) -> bool:
    """Is THIS process the Form B host that captures its target graphs (formhp-v-1025)? See :func:`formhp_host_graph_blocker`."""
    return formhp_host_graph_blocker(is_draft_worker) is None


def formhp_target_graph_refusal(is_draft_worker: bool) -> Optional[str]:
    """``ModelRunner.init_cuda_graphs`` seam: the reason line when this runner must stay eager, ``None`` otherwise.

    formhp-q made the target eager on EVERY rank (the host window was a Python flag/door loop). formhp-v-1025 (WP15) captures the HOST's
    decode / verify graphs (:func:`formhp_host_graph_wanted`): the carve is removed for that runner -- default ON. The PEERS stay eager
    (they are detached flag-loop servers, formhp-t, or -- detach off -- scheduler mirrors whose window loop refuses capture by name). The
    solo DFlash2/MTP draft runner has no MoE window and keeps its graphs. Off-path (no --formhp): ``None``."""
    if is_draft_worker or not formhp_active():
        return None
    why = formhp_host_graph_blocker(is_draft_worker)
    if why is None:
        return None
    return (
        f"FORMHP-GRAPH target runner EAGER ({why}): the peers' flag loop refuses capture and the eager host window is the Python "
        "flag/door loop (formhp_host_mlp); decode/verify/prefill graphs of this target runner are not captured. Draft graphs unaffected."
    )


def formhp_graph_hooks(model_runner):
    """The captured-window runtime of THIS process's host runner, or ``None`` (one attribute test on the replay path): the decode replay
    site calls ``before_replay`` / ``after_replay`` on it."""
    rt = _HOST_RT
    if rt is None or getattr(model_runner, "is_draft_worker", False):
        return None
    return rt.graph


@contextlib.contextmanager
def formhp_dry_scope():
    """Around the model runner's warm-up / autotune dummy forwards (``BaseRunner.warmup``): on the Form B host those run its MoE windows
    DRY (no put, no door, no spin: the peers are not in their loop at that time). Identity on every other process."""
    rt = _HOST_RT
    g = rt.graph if rt is not None else None
    if g is None:
        yield
        return
    g.dry_depth += 1
    g.state.arm_dry()
    try:
        yield
    finally:
        g.dry_depth -= 1
        if g.dry_depth == 0:
            g.state.clear_dry()


def formhp_capture_bs_cap(model_runner, capture_bs, tokens_per_bs: int):
    """Decode capture sizes of the host: only buckets whose token count fits the door slot / decode window (``<= graph.max_rows``) can be
    captured (larger batches run the eager window). Identity when the host graph is not installed. An empty result is a named refusal:
    the boot must not silently capture nothing."""
    g = formhp_graph_hooks(model_runner)
    if g is None:
        return capture_bs
    kept = [bs for bs in capture_bs if bs * int(tokens_per_bs) <= g.max_rows]
    if not kept:
        raise FormhpGraphCaptureUnsupported(
            f"no decode capture size fits the Form B window: capture sizes {list(capture_bs)} x {tokens_per_bs} tokens per request all exceed "
            f"the {g.max_rows}-row decode/door slot; raise --formhp door rows or capture a smaller bs"
        )
    return kept


def _capture_cleanup(exc: BaseException, failed: bool) -> None:
    """The dry sentinel armed by the warm-up forwards is cleared, the stream's capture state is checked (a stream still capturing cannot be recovered: ``exc`` is re-raised).
    ``failed``: the host graph remembers the failure (``capture_failed``, the windows run eagerly); a retry (formhp-bootfix-1110) clears it again."""
    rt = _HOST_RT
    g = rt.graph if rt is not None else None
    if g is not None:
        g.dry_depth = 0
        g.state.clear_dry()
        g.capture_failed = f"{type(exc).__name__}: {exc}" if failed else None
    if torch.cuda.is_available():
        try:
            if torch.cuda.is_current_stream_capturing():
                raise exc
            torch.cuda.synchronize()
        except BaseException as e:  # noqa: BLE001 -- a poisoned stream is not a fallback
            if e is exc:
                raise
            raise exc from e


def formhp_graph_capture_retry_prepare(exc: BaseException) -> None:
    """formhp-bootfix-1110: the state of a FAILED capture attempt made ready for another attempt (the OOM retry, ``formhp_capture_place``): the cleanup of the fallback, without
    remembering the failure."""
    _capture_cleanup(exc, failed=False)


def formhp_graph_capture_fallback(model_runner, exc: BaseException) -> str:
    """The decode-graph capture of the Form B host FAILED (or was refused): the runtime side of the fallback to the eager window, and
    the one log line (formhp-v2-1026; ``FORMHP-GRAPH FALLBACK``). Never raises for a recoverable state.

    What "eager" means here: the host runner takes its :class:`EagerRunner` for decode / verify, and every MoE window runs through
    ``FormhpGraphRuntime._eager_window`` -- the SAME device program (put / door / wait kernels, device round counter) launched kernel
    by kernel from the host loop, exactly the path a batch size no graph covers already takes. The door stays the dense C++ door, the
    wire format is the eager one byte for byte, so the peers (detached servers or mirrors) notice nothing. ``FLLIPER_FORMHP_GRAPH=0`` is
    the pure-Python window (needs a boot); a construction that could not even build the graph machinery falls back to THAT by itself
    (``formhp_graph_wiring.host_with_graph_or_eager``).

    The dry sentinel armed by the warm-up forwards is cleared and the stream's capture state is checked: a stream still capturing
    after the failure cannot be recovered and the original exception is re-raised (named by the runner as before)."""
    _capture_cleanup(exc, failed=True)
    from flliper.srt.formhp_exc_chain import chain_text

    chain = chain_text(exc)  # formhp-capturediag-1107: exc, __cause__, __context__ (230v6a logged only "unjoined work")
    try:  # hotfix 10.11.: the 7xc5b2 boot named "Cannot copy between CPU and CUDA ... during capture" without the line that did it
        import traceback as _tb
        _inner = exc.__cause__ or exc.__context__ or exc
        logger.error("FORMHP-GRAPH FALLBACK traceback (innermost cause):\n%s",
                     "".join(_tb.format_exception(type(_inner), _inner, _inner.__traceback__)))
    except Exception:  # noqa: BLE001 -- the diagnosis must never mask the fallback
        pass
    return (
        f"FORMHP-GRAPH FALLBACK eager: the host's decode/verify graph capture failed ({chain}); "
        "this target runner decodes eagerly -- every MoE window runs the same device program launched kernel by kernel "
        "(no graph replay), the peers are unaffected. FLLIPER_FORMHP_GRAPH=0 pins the pure-Python window at the next boot."
    )


def install_formhp_host_runtime(rt: FormhpHostRuntime) -> None:
    global _HOST_RT
    _HOST_RT = rt
    try:   # formhp-idleloop-1112: which detached peers hear the host's BUSY / IDLE / CTRL
        import os as _os

        peers = sorted(int(p) for p in rt.exchange.geometry.peers)
        ext = int(_os.environ.get("FLLIPER_FORMHP_EXTERNAL_PEERS", "0") or 0)
        # formhp-idleloop-1112 I3B5: the external seats (the V100 peers) are rung too. Their processes run in THIS container's network namespace (foreign_rank.py spawns them as children of the
        # server, v100_init.sh in the container; nvv_c.sh does ``unshare -m`` only: a MOUNT namespace) -- the abstract-unix address is per network namespace, so the same address reaches them.
        # A seat that is not listening (an old-style V100 started elsewhere, the peer not yet in its serve loop) is only a counted failed connect and a retry at the next ring.
        # FLLIPER_FORMHP_PEERWAKE_V100=0 = the old rule (TP peers only).
        _ringed = peers if (ext <= 0 or _peerwake.v100_wake_enabled()) else peers[: len(peers) - ext]
        _peerwake.configure_ringer(None, _ringed)
        if ext > 0:
            logger.info("FORMHP-PEERWAKE host: ringer ranks %s (%d external seat(s) %s; FLLIPER_FORMHP_PEERWAKE_V100=%s)", _ringed, ext, "included" if len(_ringed) == len(peers) else "NOT included",
                        _os.environ.get("FLLIPER_FORMHP_PEERWAKE_V100", "1"))
    except Exception as exc:  # noqa: BLE001 -- no ringer: the peers keep the old release timer and the poll loop
        logger.warning("FORMHP-PEERWAKE host: ringer not configured (%s: %s) -- the peers keep the old release timer and the poll loop", type(exc).__name__, exc)


def install_formhp_peer_runtime(rt: FormhpPeerRuntime) -> None:
    global _PEER_RT
    _PEER_RT = rt
    try:  # formhp-pf2b-runner-1108 REAL_RUNNER: this worker's PF2b stage service (default ON; FLLIPER_FORMHP_PF2B_STAGESVC=0 = none)
        from flliper.srt import formhp_pf2b_stagesvc as _pf2b_svc

        _pf2b_svc.install(rt)
    except Exception as exc:  # noqa: BLE001 -- no service = every ARM refused by name, the peer serves on
        logger.warning("FORMHP-PF2B-STAGE install failed: %s: %s (every ARM is refused)", type(exc).__name__, exc)


def get_formhp_host_runtime() -> FormhpHostRuntime:
    if _HOST_RT is None:
        raise FormhpRuntimeMissing(
            "FLLIPER_FORMHP is on but no FormhpHostRuntime is installed in this process "
            "(install_formhp_host_runtime). Refusing to fall back to the Form A carrier: "
            "that would issue collectives the peers' flag loop never joins."
        )
    return _HOST_RT


def get_formhp_peer_runtime() -> FormhpPeerRuntime:
    if _PEER_RT is None:
        raise FormhpRuntimeMissing(
            "FLLIPER_FORMHP is on but no FormhpPeerRuntime is installed in this process "
            "(install_formhp_peer_runtime)."
        )
    return _PEER_RT


def clear_formhp_runtimes() -> None:
    global _HOST_RT, _PEER_RT
    _HOST_RT = _PEER_RT = None


def mark_host_tier(mlp) -> bool:
    """Mark ``mlp.experts`` as a Form B HOST-tier layer (``formhp_host_tier = True``).

    The WP16 host prefill hook (``formhp_host_prefill_moe.host_tier_marked``,
    called from ``ModelOptNvFp4FusedMoEMethod.apply``) reads this attribute to
    decide whether a prefill chunk may run native W4A4 on the 5090. Host only:
    the peers' construction never calls this (their cards are sm_86), and the
    solo draft never reaches :func:`formhp_host_mlp`. Returns whether the
    attribute was newly set."""
    experts = getattr(mlp, "experts", None)
    if experts is None or getattr(experts, "formhp_host_tier", False) is True:
        return False
    experts.formhp_host_tier = True
    return True


def mark_host_tier_layers(model) -> int:
    """Construction-time form of :func:`mark_host_tier`: every routed-MoE block of
    ``model`` (same walk as ``form_a_worker_forward.form_a_moe_blocks``)."""
    from flliper.srt.form_a_worker_forward import form_a_moe_blocks

    return sum(1 for _lid, mlp in form_a_moe_blocks(model) if mark_host_tier(mlp))


def _padding_mask_on() -> bool:
    from flliper.srt import formhp_seats as _fseats

    return bool(_fseats.padding_mask_on())


def _route_masked(rt, mlp, hidden_states: torch.Tensor, forward_batch):
    """formhp-padmask-1109 (review F1): ``rt.route_fn`` (``_default_route``: the HC-folded ``_hc_routed`` ids or ``mlp.topk``) and the rows a CUDA graph pads the batch with. Under
    Form B the NF model never reaches ``Qwen2MoeSparseMoeBlock.forward``, so the padded rows (index >= ``forward_batch.num_token_non_padded``) are masked HERE: ``topk_ids = -1``
    in place, a graph-safe device fill (the host window prep reads -1 as "no expert": weight 0, no tier / heat / cold / error). ``None`` (no padding, an unregistered buffer) = the
    ids as routed."""
    ids, w = rt.route_fn(mlp, hidden_states, forward_batch)
    ntnp = getattr(forward_batch, "num_token_non_padded", None)
    # formhp-ntnpfix-1110: the mask only where the padding mask is ON (a gapped ladder, formhp_seats.padding_mask_on). With the switch OFF a graph captured for the last bs
    # (the CAPTURE ForwardBatch carried the buffer, filled with the capture's token count, and nothing refills it at replay) would mask every row from that count on:
    # the second sequence and each further one routed no expert, only the shared one
    if ntnp is not None and _padding_mask_on():
        from flliper.srt.layers.moe.topk import _mask_topk_ids_padded_region

        _mask_topk_ids_padded_region(ids, ntnp)
    return ids, w


def formhp_host_mlp(mlp, hidden_states: torch.Tensor, forward_batch, layer_id: int) -> torch.Tensor:
    """Replacement for ``self.mlp(hidden_states, forward_batch)`` in
    ``qwen4_exp._run_qwen4_exp_mlp`` when Form B is on and the layer is a
    target layer (the solo draft keeps its own all-resident experts and never
    comes here): router -> classify -> put / door / host tier -> collect."""
    # formhp-pf2b-runner-1108 REAL_RUNNER: on a PF2b stage thread (a 3080 running its stage layers) the MoE goes to the stage's sender in the
    # multi-sender exchange (formhp_pf2b_sender); outside an episode this is one thread-local read
    _pf2b_s = _pf2b_sender.current_stage_sender()
    if _pf2b_s is not None:
        return _pf2b_s.moe(mlp, hidden_states, forward_batch, layer_id)
    rt = get_formhp_host_runtime()
    layer = rt.layer_ordinal(layer_id)
    mark_host_tier(mlp)  # WP16: this layer's experts are the host tier
    if hidden_states.shape[0] == 0:
        return hidden_states
    if _pf.active():
        # formhp-pfgraph-1026: a captured prefill chunk -- router and shared expert are graph nodes (row-wise, on the bucket rows), the
        # window itself is an eager break on the live rows (the unchanged eager window at a replay, a dry one at capture / self-test)
        ids, w = _route_masked(rt, mlp, hidden_states, forward_batch)
        shared = rt.shared_fn(mlp, hidden_states)
        return _pf.moe_window_break(hidden_states, ids, w, shared, layer)
    graph = rt.graph
    lanes = getattr(rt, "lanes", None)
    if lanes is not None and _pfo.current() is None:
        # formhp-pdconc1b-lane-1029 (formhp_lane R-L1): the round's lane -- decode-size windows on lane D (its runtime, its graph),
        # prefill-size windows through the graph runtime to lane P (``rt_large``) or straight to lane P without a graph; a window
        # forced onto lane P (the prefill thread) never touches the decode graph
        T_l = int(hidden_states.shape[0])
        if lanes.lane_for(T_l) == "D":
            rt = lanes.rt["D"]
            graph = rt.graph
        elif graph is None or graph.eligible(T_l):
            graph = None
    # with the graph runtime attached the window clock belongs to it (round-level, around replays): no per-window phases here
    clk = rt.hostclock if graph is None else None
    if clk is not None and layer == 0:
        clk.begin_window(rt.round_no, int(hidden_states.shape[0]), hidden_states)
    t0 = time.perf_counter()
    ids, w = _route_masked(rt, mlp, hidden_states, forward_batch)
    dense_mark("route")  # FORMHP-DENSECLOCK (no-op unless the verify capture is armed)
    wfc = _pfo.current()
    if wfc is not None:
        # formhp-pfovl-1026: one range of a wavefront prefill chunk (formhp_pf_overlap.py); a prefill-size window, which the graph
        # runtime would hand to the eager runtime after evaluating the shared expert anyway
        shared = rt.shared_fn(mlp, hidden_states)
        dense_mark("shared")
        return rt.moe_forward_wavefront(wfc[0], wfc[1], layer, hidden_states, ids, w, shared)
    if graph is not None and _shared_late():
        # formhp-peerpipe-1026: the shared expert goes into the window AFTER the requests to the peers / the CPU door (the 5090 computes it
        # while the tiers run, Basalt's side-stream shared expert); a window the graph runtime does not take evaluates it first.
        return graph.moe_forward(layer, hidden_states, ids, w, shared_fn=lambda: rt.shared_fn(mlp, hidden_states))
    shared = rt.shared_fn(mlp, hidden_states)
    dense_mark("shared")
    if clk is not None:
        clk.add("route", (time.perf_counter() - t0) * 1000.0)
    if graph is not None:
        # formhp-v-1025: the captured / device-only window (capture, dry warm-up, eager small-T); larger windows fall through to
        # the eager runtime inside ``graph.moe_forward``.
        return graph.moe_forward(layer, hidden_states, ids, w, shared_out=shared)
    return rt.moe_forward(layer, hidden_states, ids, w, shared_out=shared)


#: nemochonk-1219 (e15): the rows a self-routing model's ROUTER reads, for the window that runs now (None = the router reads the experts'
#: rows, every model so far). Set by :func:`formhp_host_routed` / the prefill graph's break around the window.
#: v100 wavefront port: a CONTEXT variable, not a thread-local -- the ranges of a prefill
#: wavefront are greenlets on ONE thread (formhp_pf_overlap.Wavefront, formhp-greenwf-1101), each in its own copy of the context: range A
#: suspended inside its window while range B sets its own rows would otherwise read B's (or, after B's scope ended, A's restore would
#: put back B's tensor -- a [rows, streams, hidden] reference held past the pass).
_ROUTE_CV: "contextvars.ContextVar[Optional[torch.Tensor]]" = contextvars.ContextVar("formhp_route_rows", default=None)


def window_route_rows() -> Optional[torch.Tensor]:
    """nemochonk-1219 (e15): what the copy-ahead estimator of the window running now hands the NEXT block's router
    (``formhp_copy_ahead.estimate_ids``): the model's own route rows (:func:`formhp_host_routed` ``route_rows``), or None = the
    window's ``h``."""
    return _ROUTE_CV.get()


@contextlib.contextmanager
def route_rows_scope(rows: Optional[torch.Tensor]):
    tok = _ROUTE_CV.set(rows)
    try:
        yield
    finally:
        _ROUTE_CV.reset(tok)


def _window_graph(rt: Any, rows: int) -> Tuple[Any, Any]:
    """(runtime, graph program or None) of the next window of ``rows`` rows of a model that routes itself: the round's lane, the choice of :func:`formhp_host_mlp`."""
    graph = rt.graph
    lanes = getattr(rt, "lanes", None)
    if lanes is not None and _pfo.current() is None:
        if lanes.lane_for(int(rows)) == "D":
            rt = lanes.rt["D"]
            graph = rt.graph
        elif graph is None or graph.eligible(int(rows)):
            graph = None
    return rt, graph


def host_window_forks(rows: int) -> bool:
    """nemochonk-1223 (formhp_window_fork): the next window of ``rows`` rows is a recorded decode window (or its warm-up), so the block may hand its mixer part
    to :func:`formhp_host_routed` as ``beside``. False for every prefill pass, a prefill graph, a wavefront range, an eager decode window and with the switch off."""
    from flliper.srt import formhp_window_fork as _fork

    if not _fork.on() or _pf.active() or _pfo.current() is not None:
        return False
    try:
        rt = get_formhp_host_runtime()
    except Exception:  # noqa: BLE001 -- not the Form B host
        return False
    graph = None if rt is None else _window_graph(rt, rows)[1]
    return graph is not None and graph.forks(rows)


def host_window_choice(rows: int) -> Optional[Any]:
    """ds41-1229: the window (formhp_graph_window.FormhpGraphWindow) the next ``rows`` rows go to, if it is a recorded decode window or its warm-up; None = any other."""
    return _window_graph(get_formhp_host_runtime(), rows)[1].window if host_window_forks(rows) else None


def host_window_begin(like: torch.Tensor, work: Callable[[], None]) -> Optional[Any]:
    """ds41-1229: ``work`` = what would go to :func:`formhp_host_routed` as ``beside`` for the next window (as many rows as ``like``), launched now, in front of the router that opens the window. What comes back is
    that ``beside``. None = nothing was launched: no recorded decode window (:func:`host_window_forks`), or no side stream."""
    rows = int(like.shape[0])
    return _window_graph(get_formhp_host_runtime(), rows)[1].window.begin(like, work) if host_window_forks(rows) else None


def formhp_host_routed(layer: int, hidden_states: torch.Tensor, ids: torch.Tensor, w: torch.Tensor,
                       shared: Optional[torch.Tensor] = None, route_rows: Optional[torch.Tensor] = None,
                       beside: Optional[Callable[[], None]] = None) -> torch.Tensor:
    """nemochonk-1219: the window of :func:`formhp_host_mlp` for a model that routes ITSELF (a latent MoE: the router reads
    another tensor than the experts' rows). ``layer`` is the MoE ORDINAL, ``hidden_states`` the experts' rows, ``ids`` / ``w``
    the routed top-k, ``shared`` an optional addend. The same lane / graph choice as there (a decode-sized window is the graph
    program's, a large one the Python window's); one range of a prefill wavefront (formhp_pf_overlap.Wavefront, the v100 wavefront
    port of Mistral Large 5's Form B prefill) goes to ``moe_forward_wavefront`` as in :func:`formhp_host_mlp`; no PF2b stage sender yet.

    ``route_rows`` (e15): the rows the model's routers read, one per row of ``hidden_states`` -- the cold stream's copy-ahead
    estimates the NEXT block's experts by running that block's router (the model's adapter, ``formhp_copy_ahead.LAYERS_ATTR``) on
    them. It got the experts' rows, which is the router's input only where a model routes on them (device 19.12.: Mistral Large 5,
    ``FORMHP-COPYAHEAD GATE closed reason=no_router``; its routers read their own normed read of the residual streams, the experts a
    768-wide latent). A reference only: nothing is computed from it unless the estimator estimates this window.

    ``beside`` (nemochonk-1223, formhp_window_fork; asked first: :func:`host_window_forks`): work of the block that reads nothing of this window. It runs once, on the
    window's side stream while the card computes its own experts, and is joined before the partners' results are collected."""
    if beside is not None:
        return _host_routed(layer, hidden_states, ids, w, shared, None, beside)
    if hidden_states.shape[0] == 0:
        return hidden_states
    if route_rows is None:
        return _host_routed(layer, hidden_states, ids, w, shared, None)
    tok = _ROUTE_CV.set(route_rows)
    try:
        return _host_routed(layer, hidden_states, ids, w, shared, route_rows)
    finally:
        _ROUTE_CV.reset(tok)


def pass_behind_on() -> bool:
    """``FLLIPER_FORMHP_PASS_BEHIND`` (1; 0 = a pass is reckoned in front of its answer's first token), read at every pass, also from the switch file."""
    return os.environ.get("FLLIPER_FORMHP_PASS_BEHIND", "1").strip().lower() not in ("0", "false", "off", "no")


def _pass_behind() -> bool:
    """... for a model of the plan profile ``waits_each_round``."""
    if not pass_behind_on():
        return False
    from flliper.srt import formhp_plan

    return bool((formhp_plan.model_profile() or {}).get("waits_each_round"))


#: rows of a window nobody reads, at the least. It has more than any decode window there is, so that every card takes it for one of the prompt pass (:func:`formhp_host_idle`)
IDLE_WINDOW_ROWS = 16


def _pass_rows(rows: int, geo: Any) -> int:
    from flliper.srt.formhp_rows import pass_rows

    return pass_rows(rows, int(geo.max_decode_rows), getattr(geo, "_decode_rungs", None) or ())


def nobodys(rt: Any, layer: int, top_k: int) -> torch.Tensor:
    """int64 [top_k]: what a row nobody reads asks for, with weight 0: experts of this card's own, so that no card and no processor loads or computes anything for it. (A row of a router names an expert once.)"""
    own = np.flatnonzero(rt.tier_map.host_tables()[0][int(layer)].numpy() == TIER_HOST)
    return torch.from_numpy(own[:top_k].astype(np.int64)) if own.size >= top_k else torch.arange(int(top_k))


def formhp_host_idle(layer: int, hidden: int, top_k: int, device: Any, dtype: torch.dtype) -> None:
    """ds41-1227: the window of MoE ordinal ``layer`` in a prompt pass that computes no row of that block (the partner cards walk every layer of a round, a missing window would hang them). Its rows are
    zeros whose routes name an expert of this card's own with weight 0: no card and no processor loads or computes anything for them, what is left is one small exchange."""
    rt = get_formhp_host_runtime()
    # more rows than a window from Python may have to be a decode round's, for every card
    geo = getattr(getattr(rt, "exchange", None), "geometry", None)
    decode, few, k = int(getattr(geo, "max_decode_rows", 0)), int(getattr(rt.cpu_tier, "max_rows", 0)), int(top_k)
    n = _pass_rows(max(IDLE_WINDOW_ROWS, 1 + few), geo) if few < decode else max(IDLE_WINDOW_ROWS, 1 + max(decode, few))
    ids = nobodys(rt, layer, k).to(device, non_blocking=True).expand(n, k).contiguous()
    rt.idle_window = True
    try:
        formhp_host_routed(layer, torch.zeros((n, int(hidden)), dtype=dtype, device=device), ids, torch.zeros((n, k), dtype=torch.float32, device=device))
    finally:
        rt.idle_window = False


def _host_routed(layer: int, hidden_states: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, shared: Optional[torch.Tensor],
                 route_rows: Optional[torch.Tensor], beside: Optional[Callable[[], None]] = None) -> torch.Tensor:
    rt = get_formhp_host_runtime()
    if beside is not None:
        if shared is not None or not host_window_forks(int(hidden_states.shape[0])):
            raise FormhpForwardError("work beside the window, but this window is not a recorded decode window (host_window_forks was not asked)")
        return _window_graph(rt, int(hidden_states.shape[0]))[1].moe_forward(layer, hidden_states, ids, w, shared_fn=beside)
    if _pf.active():
        return _pf.moe_window_break(hidden_states, ids, w, shared, layer, route_rows=route_rows)
    wfc = _pfo.current()
    if wfc is not None:
        # v100 wavefront port (formhp-pfovl-1026 for a self-routing model): one range of a wavefront prefill chunk -- early ranges put their
        # sub-chunks and yield, the last range runs THE window of the chunk's rows (formhp_pf_overlap.py; the window's copy-ahead takes the
        # route rows only when they are the whole window's, a range's are not: no estimate in a split window)
        return rt.moe_forward_wavefront(wfc[0], wfc[1], layer, hidden_states, ids, w, shared)
    rt, graph = _window_graph(rt, int(hidden_states.shape[0]))
    if graph is not None:
        return graph.moe_forward(layer, hidden_states, ids, w, shared_out=shared)
    return rt.moe_forward(layer, hidden_states, ids, w, shared_out=shared)


def _shared_late() -> bool:
    """``FLLIPER_FORMHP_SHARED_LATE`` (environ.py, default on; formhp-peerpipe-1026)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SHARED_LATE.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def _pf2b_detached_round(rt) -> Optional[int]:
    """formhp-pf2b-runner-1108 REAL_RUNNER: the stage pass of a DETACHED peer (formhp_detach: serve_forever, no scheduler batch) -- taken at the
    round start when a GO record was applied (formhp_pf2b_stagesvc.detached_round); None = today's round (one dict read)."""
    from flliper.srt import formhp_pf2b_stagesvc as _svc

    return _svc.detached_round(rt)


def formhp_worker_route(model_runner, forward_batch, num_tokens: int) -> Optional[int]:
    """Seam in ``ModelRunner.run_form_a_worker_route``: ``None`` when Form B is
    off (Form A continues untouched); otherwise serve one pass of the flag loop
    and check the host's row count against the scheduler's batch."""
    if not formhp_active():
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise FormhpGraphCaptureUnsupported(
            "the Form B peer loop is a Python flag loop; capturing it into a CUDA graph needs the "
            "WP15 spin kernels. Run the peers eager (graph-capture off for Form B peers) until then."
        )
    rt = get_formhp_peer_runtime()
    # formhp-pf2b-runner-1108 REAL_RUNNER: an ARMED PF2b stage service decides this round (a GO record -> this rank's stage pass, else today's
    # round); not armed: one dict read
    from flliper.srt import formhp_pf2b_stagesvc as _pf2b_svc

    st_rows = _pf2b_svc.worker_route(rt, model_runner, forward_batch)
    if st_rows is not None:
        return st_rows
    rows = rt.serve_round()
    if num_tokens is not None and rows is not None and int(num_tokens) != int(rows):
        # formhp-v-1025: a captured host window runs its graph BUCKET (bs padded up to a captured size), so the host's windows carry
        # the bucket's rows; this rank's scheduler mirror holds the real tokens. ``rows >= tokens`` is the captured shape; anything
        # else (and any mismatch with the graph off) is a disagreement, as before.
        from flliper.srt.formhp_graph_window import graph_enabled

        if not (graph_enabled() and int(rows) >= int(num_tokens)):
            raise FormhpSequenceDisagreement(
                f"the host's windows carry {rows} rows, this rank's batch has {int(num_tokens)} tokens."
            )
    return rows


def _xp_window_phase(prefill: bool) -> None:
    """formhp-exprec-1029: publish a peer window's phase to the expert precision switch (layers/moe/formhp_exprec.phase_for)."""
    try:
        from flliper.srt.layers.moe import formhp_exprec as _xp

        _xp.set_window_phase(prefill)
    except Exception:  # noqa: BLE001 -- the switch then falls back to the row rule
        pass
