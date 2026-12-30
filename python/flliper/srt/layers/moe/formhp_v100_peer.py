"""formhp_v100_peer -- the Form B experts peer process of a Tesla V100 (sm_70, driver 580 under ``nvv``).

ONE SOURCE TREE (einecode S2): runs in /opt/flliper/v100 (torch cu128 with sm_70, the 1Cat-vLLM wheel) under ``formhp_v100_container/v100_rank.py``, which
puts stub packages in place of the heavy ``__init__`` of flliper / flliper.srt.layers.moe and arms the LEAN guard (transformers / sgl_kernel / flashinfer / msgspec
refused by name). The protocol numbers, rules and sibling modules are the normal imports of the same tree the host runs; nothing of them is written twice.
Third parties: torch, numpy, safetensors, triton, the 1Cat wheel, and the exchange kernels of ``formhp_csrc`` (formhp_door_kernels.cu + formhp_xchg_kernels.cu,
built here for sm_70 with nvcc).

One process per V100. Wire protocol, flags, sum order: exactly ``formhp_exchange.FormhpExchangeV2`` (put mode, push partials):

    peer window (this card's VRAM, pinned in BAR1 with NV_ESC_NVV_BAR1_PIN; the host puts into it)
        req arrival flags u32[D] | partial consumed flags u32[D] | request slots [hdr u32[4] | h bf16 | ids i32 | w f32] x D
        ... control tail (ControlLayout: inbox flag @base, header @base+64, cells @base+96)
    host window (the host card's BAR1, mapped here through its resource1_wc + cuMemHostRegister(IOMEMORY); or a SHM file)
        req consumed flags u32[D] | partial arrival flags u32[n_peers x D] | partial slots [hdr | partial] x n_peers x D
        ... control tail (ack flag @base+64*seat, ack fingerprint @base+64*n_peers+16*seat)

    use(round, layer, chunk) = (counter_base + (round*L + layer) * max_uses_per_window + chunk // D + 1) mod 2**32, slot = chunk % D,
    seq = (round*L + layer) mod 2**32; flags compared in serial arithmetic (half space).

Hot path: one CUDA graph per round and decode bucket (rows): layer 0 = the pre-armed wait (idle spin on the request flag, soft decline
on rows / prefill chunks / a pending control record), layers 1..47 = the in-round wait (deadline), each followed by the V100 expert pass
(``V100Experts.decode_into``: Triton pack + 1Cat raw W13/W2 + Triton reduce) and the partial put (payload, system fence, read-back,
release flag). Python per ROUND only: arm words, replay, sleep on the round, read a pinned snapshot. PREFILL windows run under graph PIECES too
(v100-prefill-graph-1109, ``PrefillGraphs``): one graph per (layer, bucket of the x2 prefill ladder) = piece wait -> expert pass at the fixed width -> put_pf,
all 48 x C pieces of a window enqueued at once, one pool with the decode graphs; the eager round is left only as the NAMED, COUNTED defect path
(``eager_prefill``) and for row counts without a decode graph. ``prefill=False`` seats refuse any prefill window by name.

Handshake: the host writes ``<shm_dir>/formhp-v100-handshake-r<rank>.json`` (``HANDSHAKE_SCHEMA`` v1, validated by
``validate_handshake``); the peer answers with ``<shm_dir>/formhp-v100-reply-r<rank>.json`` (``REPLY_SCHEMA`` v1): state "pinned" as
soon as its window is pinned (BAR1 offset, size, probe pattern), "serving" once the experts are loaded and the graphs are captured
(the board slot says SERVING at the same moment), "error" with the reason.

Start (inside the NF container, v100_init.sh; by hand the same way):
  nvv_c.sh /opt/flliper/v100/bin/python -I <tree>/python/flliper/srt/layers/moe/formhp_v100_container/v100_rank.py \
      --shm-dir <FLLIPER_FORMHP_SHM_DIR> --rank <rank> --bdf 0000:14:00.0
The process waits for its handshake (``--wait-s``), so it may be started before the host boot.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes as C
import dataclasses
import importlib.util
import json
import logging
import mmap
import os
import queue
import re
import secrets
import struct
import sys
import threading
import time
import types
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
#: the package this file lives in: every sibling module is imported under THIS name (one instance per process, never a second one by file path)
MOE_PKG = "flliper.srt.layers.moe"
CSRC = os.path.join(HERE, "formhp_csrc")
# einecode S2 (plan): the protocol numbers and rules are IMPORTED from their one source, never written a second time. The local
# names stay (the diff of a later merge stays mechanical). This module runs under ``v100_rank.py`` (stub packages + LEAN guard, formhp_v100_container): ``flliper``
# imports there without the heavy package ``__init__``; started as a bare file (no flliper on the path) it ends at these imports with a ModuleNotFoundError.
from flliper.srt import formhp_v100_home  # noqa: E402
from flliper.srt.formhp_pf2b_order import arm_names_rank  # noqa: E402,F401
from flliper.srt.formhp_detach import SHUTDOWN_REASON, STATE_BOOT, STATE_ERROR, STATE_EXITED, STATE_NAME, STATE_SERVING  # noqa: E402,F401
from flliper.srt.formhp_detach import _HDR as BOARD_HDR  # noqa: E402,F401
from flliper.srt.formhp_detach import _MAGIC as BOARD_MAGIC  # noqa: E402,F401
from flliper.srt.formhp_detach import _REASON_LEN as BOARD_REASON_LEN  # noqa: E402,F401
from flliper.srt.formhp_detach import _REASON_OFF as BOARD_REASON_OFF  # noqa: E402,F401
from flliper.srt.formhp_detach import _SLOT as BOARD_SLOT  # noqa: E402,F401
from flliper.srt import formhp_card_profile as _CP  # noqa: E402
from flliper.srt import formhp_rows as _rows  # noqa: E402
from flliper.srt.formhp_peer_graph import ack_release_on  # noqa: E402,F401
from flliper.srt import formhp_peerwake as _peerwake  # noqa: E402  (formhp-idleloop-1112 I3B5: the host's BUSY / IDLE / CTRL events; stdlib only, already part of this process' hull through formhp_peer_graph)
from flliper.srt.formhp_vram_haus import V100_VRAM_TAG, pack_v100_word  # noqa: E402,F401
from flliper.srt.formhp_pf2b_epreg import PIN_ALIGN, pin_size  # noqa: E402,F401
from flliper.srt.formhp_placement import TIER_CPU, peer_tier  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_ack_bell import (  # noqa: E402,F401
    BELL_BYTES,
    BELL_MAGIC,
    BELL_SEM_OFF,
    BELL_SLOT_MARK,
    BELL_SLOT_WORD,
    ENV as BELL_ENV,
    bell_all_on as ack_bell_all_on,
    bell_on,
)
from flliper.srt.layers.moe.formhp_control import (  # noqa: E402,F401
    CELL_WORDS,
    KIND_COMMIT,
    KIND_LAND,
    KIND_PREPARE,
    KIND_ROWS,
    KIND_STAGE,
    NACK_FP,
    digest_parts as _digest_parts,
    kind_holds_rounds,
    read_stamp,
    stamp_due,
)
from flliper.srt.layers.moe.formhp_exchange import HEADER_BYTES, SEQ_MODULUS, FormhpExchangeGeometry, FormhpShapeMismatch, seq_not_older, seq_of  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import BAR_K0  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import MarlinPayloadCodec, PeerSwapData, SwapMailbox  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_control import FormhpControlError  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import DOWN as MB_DOWN  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import UP as MB_UP  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import _CK_FLAG as LANE_CK_FLAG  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import _CK_OFF as LANE_CK_OFF  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import _HDR_BYTES as LANE_HDR  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import _HDR_BYTES as MB_HDR_BYTES  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import _SLOT_ALIGN as MB_SLOT_ALIGN  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import payload_checksum_words as payload_checksum  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_cascade import slot_stride  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_shadow import is_fill_job  # noqa: E402,F401  # shadow-card-1111: the fill bit in the job word (a fill's copy is no orphan)
from flliper.srt.layers.moe.formhp_swap_direct import DIRECT_K0  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_v100_host import (  # noqa: E402,F401
    GEOMETRY_FIELDS,
    HANDSHAKE_SCHEMA,
    MAX_DECODE_BUCKET,
    PF2B_OFFER_KEY,
    PROBE_BYTES,
    REPLY_SCHEMA,
    REPLY_STATES,
    SCHEMA_VERSION,
    handshake_path,
    layout_fingerprint,
    map_path,
    reply_path,
    write_json_atomic,
)
from flliper.srt.layers.moe.formhp_swap_codec import FORMAT_ID_OFFSET as LANE_FMT_OFF  # noqa: E402,F401
from flliper.srt.layers.moe.formhp_swap_codec import FORMAT_IDS as LANE_FORMAT_IDS  # noqa: E402,F401
# formhp-v100-room-1106 NACK (boot 230v5f: both peers died on "V100IngestError: layer 37: no free local slot ... (capacity 92, all
# held)", the host after them; rule of the round-path owner): a LAND / PREPARE this card cannot
# serve -- no free local slot, a slot the host thought spare, an expert not here -- is REFUSED. The ack carries NACK_FP instead of the
# map fingerprint (the map is unchanged: a LAND / PREPARE never edits it) and 8 detail bytes behind it (formhp_control.HostControl.verify
# reads both; layer, expert, capacity, held as 4 x u16). NACK_FP is formhp_control's (imported above).

# formhp-ackfrist-1107: ``kind_holds_rounds`` is formhp_control's (imported above): a pending record that is not a PREPARE (a COMMIT / LAND) is acked at the next
# boundary, so an idle armed wait is released for it -- exactly what the 3080s' ``formhp_peer_graph._ack_release_due`` does (formhp-ackrel-1028).


# formhp-ackfrist-1107 / formhp-relocev-1109 S1a: ``ack_release_on`` is formhp_peer_graph's (FLLIPER_FORMHP_PEER_ACK_RELEASE), ``ack_bell_all_on`` is formhp_ack_bell.bell_all_on
# (FLLIPER_FORMHP_ACK_BELL_ALL AND the bell switch itself): the 3080's own switches, imported above -- the V100 peer reads them the way the 3080 peers do.


def idle_prepare_on() -> bool:
    """formhp-v100ack-1111: ``FLLIPER_FORMHP_V100_IDLE_PREPARE`` (default on) -- the V100 arms the kernel's SECOND idle-event bit
    (``FORMHP_PEER_ARM_PREPARE_SHIFT``), so an idle armed spin also leaves on a pending PREPARE and the swap job starts on the record's arrival.
    Only this module reads it (the environment is the whole interface, same form as :func:`ack_release_on`)."""
    return os.environ.get("FLLIPER_FORMHP_V100_IDLE_PREPARE", "1") not in ("0", "false", "False")


def idle_wake_on() -> bool:
    """formhp-idleloop-1112 I3B5: the V100's idle wait driven by the host's events (default ON; ``FLLIPER_FORMHP_PEERWAKE_V100=0`` or the master switch ``FLLIPER_FORMHP_PEER_BELL=0`` = the old
    armed spin until a request comes). Same switch as the host's ringer (:func:`formhp_peerwake.v100_wake_enabled`) -- one name for both ends."""
    return _peerwake.v100_wake_enabled()


class _WakeLogBridge(logging.Handler):
    """The V100 process has no logging configuration (``log()`` prints): the two modules that speak for the wake and the idle figure log through ``logging``, so their INFO
    lines are routed into this peer's log. Installed once, only on those two named loggers."""

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        try:
            log(record.getMessage())
        except Exception:  # noqa: BLE001 -- a log line never stops the peer
            pass


def _bridge_wake_logging() -> None:
    for name in ("flliper.formhp.peerwake", "flliper.srt.formhp_idle_kpi"):
        lg = logging.getLogger(name)
        if any(isinstance(h, _WakeLogBridge) for h in lg.handlers):
            continue
        lg.addHandler(_WakeLogBridge())
        lg.setLevel(logging.INFO)   # propagation stays: the V100 process' root logger has no handler, so nothing is printed twice


#: formhp-v100eager-1109: the eager-round counters by cause (stats eager_rows_gt_buckets / eager_rows_max / eager_soft / prefill_passes) go onto the
#: peer's FEATURE-EFFECT line every this many rounds -- counted at a round boundary (where Python runs anyway), never by a timer
EAGER_EFFECT_EVERY_ROUNDS = 2048
#: formhp-v100eager-1109 (b1): the largest decode bucket a handshake may name -- the V100 kernels' DECODE_WORK_MAX_TOKENS and the host's MAX_DECODE_BUCKET
#: (formhp_v100_host.MAX_DECODE_BUCKET, imported above: one number). The buckets of a boot are the host's LADDER up to
#: min(max_decode_rows, this): the widest verify window, max_running_requests x tokens_per_bs.
#: formhp-v100eagerlive-1110: the live eager line ``V100 EAGER reason=...`` is written at the 1st and then at every this-many-th eager event OF EACH REASON
#: (an event count at the eager branch, never a timer / clock): the round path keeps an integer counter and a modulo compare, the print is rare
EAGER_LIVE_EVERY = 64

# formhp-idleloop-1112: the cold/hot split of the V100 round graphs. The HOT graph runs layer 0's ARMED wait inside the SAME graph as the expert
# passes, so every soft exit of that wait (rows / chunks / ctrl / stop) leaves the remaining layers of the round running "over zeros"
# (formhp_xchg_kernels.cu: "drained: the round goes on over zeros ... and puts nothing") -- layers_per_round expert GEMMs without an arrived window.
# The split captures TWO graphs per bucket: ``arm_graphs[R]`` (layer 0's armed wait + the state snapshot only) and ``body_graphs[R]`` (layer 0's PLAIN
# wait -- it re-reads the same unconsumed request the armed wait saw, same buffers, bit-identical, the shape of the 3080 driver's PeerRoundProgram --
# then decode_into + put per layer, then the snapshot). A COLD round replays the arm graph, reads the verdict the way the hot path reads it, and takes
# the body graph only when layer 0 STARTED the round; a decline never reaches the body. HOT = today's single graph, byte-for-byte.
#: the 1st and every this-many-th cold event writes the V100-IDLELOAD line (counted at the round edge, never by a timer)
IDLELOAD_LOG_EVERY = 256


def cold_split_on() -> bool:
    """``FLLIPER_V100_COLD_SPLIT`` (default on; ``0`` / ``off`` / ``false`` / ``no`` = the single round graph always): the arm/body split of cold
    rounds. Only this module reads it (the environment is the whole interface, same form as :func:`idle_prepare_on`)."""
    return os.environ.get("FLLIPER_V100_COLD_SPLIT", "1").strip().lower() not in ("0", "false", "off", "no", "")


def cold_after_s() -> float:
    """``FLLIPER_V100_COLD_AFTER_S`` (default ``0.25``): the idle stretch after which the NEXT round takes the arm/body path. An invalid value falls
    back to the default -- never a crash, never a silent 0 (0 would flip every round cold through a too-small compare; the default IS the tuned value)."""
    try:
        return float(os.environ.get("FLLIPER_V100_COLD_AFTER_S", "0.25"))
    except (TypeError, ValueError):
        return 0.25


def choose_round_mode(now: float, t_last_served: float, cold_after: float, split_on: bool, have_graphs: bool) -> str:
    """Which graph path the NEXT round takes. ``"cold"`` (arm graph, verdict, body graph) only with the split on, graphs for these rows captured, and
    an idle stretch OVER ``cold_after`` since the last SUCCESSFULLY served round; every other edge is ``"hot"`` -- today's single-graph replay.
    ``t_last_served`` is the ``perf_counter`` time of that round's end, 0 at boot (which starts cold). This is state AT THE ROUND EDGE, read when a
    round launches anyway: no timer, no poll, no sleep (nie am Takt der Karten spielen, ereignisgetrieben)."""
    if not split_on or not have_graphs:
        return "hot"
    if t_last_served == 0:
        return "cold"
    return "cold" if now - t_last_served > cold_after else "hot"


class V100PeerError(RuntimeError):
    """Every refusal of the V100 peer, by name."""


class V100PrebuiltMissing(V100PeerError):
    """formhp-einecode B1 (review gate condition d): the prebuilt sm70 exchange library is not there (or does not load) and this boot does not build. A STATIC fault: no restart cures it, so the
    peer ends with rc ``EXIT_STATIC`` (78, the code of v100_rank's build fault) -- ``v100_init.sh`` then refuses (rc 0, no docker restart loop), whether the peer died right after its start or
    while the host runs."""


#: the exit code of a peer that stopped on a static fault (v100_rank.EXIT_BUILD's value: one code for "no restart cures this")
EXIT_STATIC = 78


class V100PeerStop(V100PeerError):
    """formhp-v100-1106: the host REQUESTED the shutdown while this peer waited inside a round (an eager / prefill wait on layer k > 0):
    an orderly exit -- reply "exited", board EXITED, rc 0 -- not an error. A host that died stays a V100PeerError."""


def log(msg: str) -> None:
    print(f"[v100peer {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =====================================================================================================================================
# protocol arithmetic: seq_of / seq_not_older (formhp_exchange), peer_tier (formhp_placement) are imported above; the digest FORMAT is formhp_control.digest_parts
# =====================================================================================================================================
def tier_map_digest_np(tier_of: np.ndarray, slot_of: np.ndarray, cpu_row: np.ndarray) -> bytes:
    """formhp_control.tier_map_digest of this peer's numpy tables (tier_of u8, slot_of i16, cpu_row i32, little endian): the shared digest format over them."""
    parts = []
    for t, dt in ((tier_of, np.uint8), (slot_of, np.int16), (cpu_row, np.int32)):
        a = np.ascontiguousarray(t, dtype=dt)
        parts.append((a.shape, a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()))
    return _digest_parts(parts)


@dataclasses.dataclass
class _CommitPlan:
    """formhp-einecode R3b: what ``V100Peer._commit_plan`` decided about one COMMIT record, handed to ``_commit_after`` (the part that needs the tables as they were BEFORE the cells)."""

    seq: int
    job: int
    last: Dict[Tuple[int, int], np.ndarray]
    incoming: List[Tuple[int, int]]
    outgoing: List[Tuple[int, int]]
    gaps: List[Tuple[int, int]]
    pending: set
    refused: Optional[Tuple[str, Tuple[int, int, int, int]]]


class V100ControlHooks:
    """formhp-einecode R3b + R3c: the V100's steps of a control record as the hooks of ``PeerControl`` (``commit_hooks`` AND ``record_hooks``: one object).

    ``pre_record(kind, seq, cells, job)`` (R3c) runs for EVERY record before PeerControl's generic branches: ROWS and STAGE are the V100's own (outcomes: acked unchanged / refused / in
    flight on the lend or the stage thread); a cascade record (PREPARE / LAND / COMMIT) first releases the orphans of an older cascade job (a record of a later job), in the old order
    (``_apply_one``: before the kind branches; NOT for ROWS / STAGE: a ROWS job word is no cascade job); PREPARE / LAND answer with an outcome (the cells of other tiers acked unchanged,
    a refusal by name, the job in flight on the swap thread); a COMMIT returns None -> the commit hooks.

    ``pre_commit`` (before the cells; takes the place of ``data.commit``): the map's own guards first (``check_row_bound`` / ``check_cpu_rows`` -- the checks ``apply_cells`` makes, made
    BEFORE a byte lands: a record they refuse leaves no row booked and no rollback to do), then the plan -- bytes of the incoming experts, the WHOLE-record refusal; a refusal returns
    ``(why, detail)`` and PeerControl answers NACK_FP + 4 x u16 and applies nothing. The plan (it needs the tables as they were BEFORE ``apply_cells``) is kept for ``post_cells`` (after
    ``apply_cells``: the landed-copy book, ``_sync_g2l`` on the round stream, the release of the outgoing slots). One record at a time: the host keeps one outstanding."""

    def __init__(self, peer: Any):
        self.peer = peer
        self._plan: Optional[_CommitPlan] = None

    def pre_record(self, kind: int, seq: int, cells: np.ndarray, job: int):
        p = self.peer
        if kind == KIND_ROWS:
            return p._rows_outcome(int(seq), cells, int(job))
        if kind == KIND_STAGE:
            return p._stage_outcome(int(seq), cells, int(job))
        p._release_orphans(int(job), keep={(int(r[0]), int(r[1])) for r in cells if int(r[2]) == p.tier})
        if kind in (KIND_PREPARE, KIND_LAND):
            return p._cascade_outcome(kind, int(seq), cells, int(job))
        return None

    def pre_commit(self, seq: int, cells: np.ndarray, job: int) -> Optional[Tuple[str, Tuple[int, int, int, int]]]:
        from flliper.srt.layers.moe.formhp_control import check_cpu_rows, check_row_bound, dedupe_last

        p = self.peer
        self._plan = None
        last = dedupe_last(np.asarray(cells, np.int32).reshape(-1, CELL_WORDS))
        check_row_bound(p.tier_map, last)   # the map's own guards BEFORE anything lands (R3c review A1)
        check_cpu_rows(last)
        plan = p._commit_plan(int(seq), cells, int(job))
        if plan.refused is not None:
            return plan.refused
        self._plan = plan
        return None

    def post_cells(self, seq: int, cells: np.ndarray, job: int) -> None:
        plan, self._plan = self._plan, None
        if plan is None or plan.seq != int(seq):
            raise V100PeerError(f"COMMIT record {seq}: post_cells without its pre_commit plan (plan of record {getattr(plan, 'seq', None)})")
        self.peer._commit_after(plan)
        self.peer._commit_what = f"COMMIT job {plan.job}, {len(plan.last)} cells ({len(plan.incoming)} in / {len(plan.outgoing)} out of tier {self.peer.tier})"


V100CommitHooks = V100ControlHooks   # the R3b name


class V100TierMapView:
    """formhp-einecode R3a (line A, "one code"): the ``ExpertTierMap`` SURFACE of this peer's three numpy tables, so ``formhp_control.PeerControl`` (the 3080's control end)
    can run over a V100 seat unchanged: its digest (``tier_map_digest``, cached under ``version``), its cell writer (``apply_cells``) and PeerSwapData read ``tier_of`` /
    ``slot_of`` / ``cpu_row`` / ``num_layers`` / ``num_experts`` / ``note_cells`` / ``version`` and nothing else of the map.

    No copy: ``torch.from_numpy`` of a C-contiguous CPU array is a VIEW of the same memory, so the peer's numpy tables (``V100Peer.tier_of`` ...: what the round path, the
    g2l sync and ``tier_map_digest_np`` read) and the tensors ``PeerControl`` / ``apply_cells`` read and write are ONE memory. No device read: the digest of this map is
    host bytes (what ``tier_map_digest_np`` always was), the bytes ``tier_map_digest`` hashes are the same format (``digest_parts``: str(shape) + raw little-endian bytes).

    The ONE rule of the cache: ``version`` rises in :meth:`note_cells` (``apply_cells`` calls it after every edit). A writer that edits the numpy tables behind the view's
    back (the old ``_apply_one`` still does until R3c) must call :meth:`touch`, or ``PeerControl``'s digest cache would answer for the map before the edit."""

    DTYPES = (np.uint8, np.int16, np.int32)   # tier_of u8, slot_of i16, cpu_row i32 -- the digest's dtypes (formhp_tier_map._check_capacity_consistent)

    def __init__(self, tier_of: np.ndarray, slot_of: np.ndarray, cpu_row: np.ndarray):
        tabs = (tier_of, slot_of, cpu_row)
        for name, a, dt in zip(("tier_of", "slot_of", "cpu_row"), tabs, self.DTYPES):
            if not isinstance(a, np.ndarray) or a.dtype != np.dtype(dt) or a.ndim != 2 or not a.flags["C_CONTIGUOUS"] or not a.flags["WRITEABLE"]:
                raise V100PeerError(f"V100TierMapView: {name} must be a writeable C-contiguous 2-D {np.dtype(dt)} array (got "
                                    f"{getattr(a, 'dtype', type(a))}, shape {getattr(a, 'shape', '?')}) -- the view shares its memory, it copies nothing")
        if not (tier_of.shape == slot_of.shape == cpu_row.shape):
            raise V100PeerError(f"V100TierMapView: table shapes differ: {tier_of.shape} / {slot_of.shape} / {cpu_row.shape}")
        self._np = tabs
        self.tier_of, self.slot_of, self.cpu_row = (torch.from_numpy(a) for a in tabs)
        self.version = 0

    @property
    def num_layers(self) -> int:
        return int(self._np[0].shape[0])

    @property
    def num_experts(self) -> int:
        return int(self._np[0].shape[1])

    def note_cells(self, cells: np.ndarray) -> None:
        """``apply_cells`` after an edit: the map moved (the digest cache of PeerControl is keyed on ``version``)."""
        self.version += 1

    def touch(self) -> None:
        """A writer that edited the numpy tables directly: the map moved."""
        self.version += 1

    def shares_memory_with(self, tier_of: np.ndarray, slot_of: np.ndarray, cpu_row: np.ndarray) -> bool:
        """True while the three arrays ARE the view's memory (the peer never rebinds its tables; this says so when a refactor does)."""
        return all(a is b or np.shares_memory(a, b) for a, b in zip(self._np, (tier_of, slot_of, cpu_row)))


class Geometry(FormhpExchangeGeometry):
    """The handshake's geometry: THE reference class of the exchange (fields, validation, seat arithmetic -- einecode S2: the peer's own copy of the 14 fields and of
    ``seat_of`` / ``use`` is gone) plus the two names this peer's round path asks with."""

    is_prefill = FormhpExchangeGeometry.is_prefill_window

    def use(self, counter_base: int, round_no: int, layer: int, chunk: int) -> int:
        """The flag value of window (round, layer) chunk ``chunk``: the boot's counter base plus the reference class's per-slot use counter, mod 2**32."""
        try:
            return (counter_base + self.slot_use(round_no, layer, chunk)) % SEQ_MODULUS
        except FormhpShapeMismatch as exc:
            raise V100PeerError(str(exc)) from exc

    def partial_bytes(self, rows: int, n_chunks: int) -> int:
        return self.prefill_partial_bytes if self.is_prefill(rows, n_chunks) else self.decode_partial_bytes


# =====================================================================================================================================
# handshake schema (host -> peer) and reply (peer -> host)
# =====================================================================================================================================
HANDSHAKE_DOC = """
{
  "schema": "flliper.formhp.v100_peer.handshake", "version": 1,
  "boot_id": str,                         # unique per host boot; echoed in the reply, a stale reply is ignored by the host
  "rank": int, "seat": int, "tier": int,  # seat = geometry.seat_of(rank); tier = formhp_placement.peer_tier(seat)
  "prefill": bool,                        # False: this seat never receives a prefill window (refused by name if it does)
  "prefill_rows": "full" | "compact",     # OPTIONAL (formhp-pfcompact-1106, default "full"): "compact" = a PREFILL request carries only
                                          # the rows whose top-k hit THIS seat's tier: header word 3 = 1<<31 | dense_rows<<16 | n, then
                                          # [h n x H | ids n x K | w n x K]; the partial goes back with the same word and n rows
  "geometry": {FormhpExchangeGeometry fields: host_rank, peers, hidden_size, top_k, dtype_bytes, max_decode_rows,
               prefill_sub_chunk_rows, buffer_depth, layers_per_round, window_bytes, max_uses_per_window,
               prefill_partial_bytes, decode_partial_bytes, partial_slot_bytes},
  "host_window_map": FormhpExchangeGeometry.host_window_map() verbatim,
  "peer_window_map": FormhpExchangeGeometry.peer_window_map() verbatim,
  "control": {"base", "max_cells", "n_peers", "inbox_flag", "inbox_header", "inbox_cells", "ack_flag", "ack_fp", "end"}
             (ControlLayout.of(geometry, max_cells); ack_flag / ack_fp = this seat's),
  "flags": {"counter_base": int, "max_uses_per_window": int, "buffer_depth": int, "part_chunk_bytes": int,
            "partial_dtype": {"decode": "bf16"|"fp32", "prefill": "bf16"|"fp32"}, "pull_partials": false},
  "decode_buckets": [int, ...],           # decode row counts the host replays (formhp_rows decode buckets), each <= max_decode_rows
  "prefill_buckets": [int, ...],          # OPTIONAL (v100-prefill-graph-1109, formhp_rows.prefill_ladder): the widths of the prefill graph pieces, ascending, all
                                          # > max_decode_rows, the last == prefill_sub_chunk_rows; absent = derived from the geometry (same numbers)
  "experts": {"<layer>": [global expert ids], ...},   # every layer 0..layers_per_round-1; <= kernel.max_experts_per_layer per layer
  "kernel": {"format", "form": "fast"|"grouped"|"raw", "act": "fp16"|"q8_1", "n_experts", "max_experts_per_layer"},
                                          # OPTIONAL (formhp-v100-generic-1106, formhp_v100_forms.Selection.handshake): absent = V1_KERNEL
                                          # (nvfp4 / fast / fp16 / 512 / 128, the v1 handshake byte for byte); the peer derives the same
                                          # from its checkpoint and refuses a difference by name
  "prefill_tiers": [int, ...],            # OPTIONAL (S5d prefill mirror): further tiers whose experts this seat may also hold (those
                                          # listed in "experts") and computes in PREFILL windows only; decode = its own tier
  "tier_map": {"shape": [L, E], "tier_of": b64 u8, "slot_of": b64 int16 LE, "cpu_row": b64 int32 LE,
               "fingerprint": hex of formhp_control.tier_map_digest (8 bytes)},
  "host_window": {"kind": "bar1", "bdf": "0000:xx:00.0", "bar1_offset": int, "size": int}
               | {"kind": "shm", "path": str, "size": int},          # size >= control.end
  "peer_window": {"kind": "bar1"} | {"kind": "shm", "path": str},     # where the host puts the requests
  "board": {"path": str, "world": int},   # DetachBoard file; this peer writes slot `rank` (pid word 0: other pid namespace)
  "model_dir": str,
  "deadline_s": float,                    # in-round request wait
  "host_timeout_s": float,                # host heartbeat silent this long -> stop
  "swap": {                               # OPTIONAL (S7): this card takes swaps (PeerCard.swaps); absent = static experts (v1)
      "kind": "shm", "path": str, "size": int,   # the host-RAM swap mailbox (formhp_swap_cascade.SwapMailbox layout)
      "n_seats": int, "seat": int,               # mailbox seats, this peer's mailbox seat
      "slots": int, "stride": int,               # slots per seat and direction; slot stride = align(64 + payload_bytes, 4096)
      "payload_bytes": int,                      # MarlinPayloadCodec.nbytes of one expert (formhp_arena_1cat.marlin_codec)
      "spare_per_layer": int,                    # free local slots per layer the arena keeps for LANDs (>= the host's ring)
      # formhp-v100-lane-1107 (F10): "kind" may be "lane" (no mailbox: path/size/n_seats/slots/stride absent) and a "lane" section may
      # sit beside the mailbox: the DIRECT LANE of the 5090 <-> this card halves (no host-RAM postbox)
      "lane": {"slots": int, "stride": int,      # stride = align(64 + payload_bytes, 4096)
               "payload_bytes": int,
               "staging": {"kind": "bar1"} | {"kind": "shm", "path": str},   # DOWN rows in THIS card's VRAM (BAR1-pinned); the 5090 writes
               "up": {"kind": "bar1", "bdf", "bar1_offset", "size"} | {"kind": "shm", "path", "size"},  # UP rows in the 5090's VRAM; pushed
               "check": bool}}                   # cells k in [BAR_K0, DIRECT_K0): k - BAR_K0 = staging row (LAND) / UP row (PREPARE)
}
Paths may be absolute or relative to the shm dir; FLLIPER_V100_PATH_MAP="from=to[,from=to]" rewrites container prefixes.
"""

REPLY_DOC = """
{
  "schema": "flliper.formhp.v100_peer.reply", "version": 1, "boot_id": str (from the handshake),
  "rank": int, "seat": int, "tier": int, "state": "pinned" | "serving" | "error" | "exited", "error": str | null,
  "pid_host_ns": int, "bdf": "0000:14:00.0",
  "swap_lane": {"kind": "bar1", "bdf", "bar1_offset", "size", "runs": 1, "gpu_uuid", "slots", "stride"} | {"kind": "shm", ..., "slots", "stride"}
               (formhp-v100-lane-1107: the DOWN staging, with the pinned reply; absent without swap.lane),
  "peer_window": {"kind": "bar1", "bdf": str, "bar1_offset": int, "size": int, "runs": 1, "gpu_uuid": hex}
               | {"kind": "shm", "path": str, "size": int},
  "probe": {"offset": int, "hex": str},  # 16 random bytes written at `offset` of the peer window: read them back through the mapping
  "fingerprint": {"layout": hex16 sha256 over geometry + maps + control + flags, "tier_map": hex of the digest this peer computed},
  "experts": int, "vram": {"plan_mib": int, "free_mib": int, "ask_sock": "vask-<hash>-r<rank>.sock" (path socket in the shm dir, relative; M1 VRAM-ASK, formhp_v100_vramask; absent when the peer could not start it), "nvml_driver": "580.x", "pid": int, "pid_ns": int (inode of /proc/self/ns/pid)}, "graphs": [rows...], "t_ns": int (time.time_ns),
  "max_decode_rows": int  (formhp-v100bs32-1109: the most rows of one decode bucket this peer carries = formhp_rows.DOOR_ADAPTER_MAX_ROWS; absent = a pre-v100bs32 peer, 64)
}
"""


def _need(d: Dict[str, Any], key: str, typ, where: str):
    if key not in d:
        raise V100PeerError(f"handshake: {where}{key} missing")
    v = d[key]
    if typ is int and isinstance(v, bool) or not isinstance(v, typ):
        raise V100PeerError(f"handshake: {where}{key} must be {getattr(typ, '__name__', typ)}, got {type(v).__name__}")
    return v


def validate_lane(lane: Dict[str, Any], payload_bytes: int) -> Dict[str, Any]:
    """formhp-v100-lane-1107: the 'swap.lane' section -- the DOWN staging in this card's BAR1 (the 5090 writes it) and the UP zone in the
    5090's VRAM (this card pushes into it). Raises by name."""
    for k in ("slots", "stride", "payload_bytes"):
        _need(lane, k, int, "swap.lane.")
    if lane["slots"] < 1 or lane["payload_bytes"] != payload_bytes:
        raise V100PeerError(f"handshake: swap.lane slots {lane['slots']}, payload_bytes {lane['payload_bytes']} (swap.payload_bytes "
                            f"{payload_bytes}): need slots >= 1 and the same payload")
    want = slot_stride(payload_bytes)
    if lane["stride"] != want:
        raise V100PeerError(f"handshake: swap.lane.stride {lane['stride']} != align(64 + payload_bytes {payload_bytes}, 4096) = {want}")
    st = _need(lane, "staging", dict, "swap.lane.")
    if st.get("kind") not in ("bar1", "shm") or (st.get("kind") == "shm" and not isinstance(st.get("path"), str)):
        raise V100PeerError(f"handshake: swap.lane.staging {st!r}: kind 'bar1' or 'shm' with a path")
    up = _need(lane, "up", dict, "swap.lane.")
    if up.get("kind") == "bar1":
        for k, typ in (("bdf", str), ("bar1_offset", int), ("size", int)):
            _need(up, k, typ, "swap.lane.up.")
        if up["bar1_offset"] % 4096:
            raise V100PeerError(f"handshake: swap.lane.up.bar1_offset {up['bar1_offset']} not page aligned")
    elif up.get("kind") == "shm":
        _need(up, "path", str, "swap.lane.up.")
        _need(up, "size", int, "swap.lane.up.")
    else:
        raise V100PeerError(f"handshake: swap.lane.up.kind {up.get('kind')!r}, expected 'bar1' or 'shm'")
    if up["size"] < lane["slots"] * lane["stride"]:
        raise V100PeerError(f"handshake: swap.lane.up.size {up['size']} < slots x stride {lane['slots'] * lane['stride']}")
    if "check" in lane and not isinstance(lane["check"], bool):
        raise V100PeerError("handshake: swap.lane.check must be a bool")
    return dict(lane)


def validate_swap(sw: Dict[str, Any]) -> Dict[str, Any]:
    """The optional 'swap' section (S7): this card takes swaps. ``kind`` 'shm' = the host-RAM swap mailbox (CPU-tier halves, the
    fallback), optionally with a lane; ``kind`` 'lane' = the lane only, no mailbox (formhp-v100-lane-1107: the mailbox-only force of S7 is
    gone). Raises by name."""
    kind = sw.get("kind")
    if kind not in ("shm", "lane"):
        raise V100PeerError(f"handshake: swap.kind {kind!r}: 'shm' (host-RAM mailbox, optional lane) or 'lane' (lane only)")
    keys = ["seat", "payload_bytes", "spare_per_layer"]
    if kind == "shm":
        _need(sw, "path", str, "swap.")
        keys += ["size", "n_seats", "slots", "stride"]
    for k in keys:
        _need(sw, k, int, "swap.")
    if sw["seat"] < 0 or sw["spare_per_layer"] < 0:
        raise V100PeerError(f"handshake: swap seat {sw['seat']}, spare {sw['spare_per_layer']}: need seat >= 0, spare_per_layer >= 0")
    if kind == "shm":
        if not 0 <= sw["seat"] < sw["n_seats"] or sw["slots"] < 1:
            raise V100PeerError(f"handshake: swap seat {sw['seat']} of {sw['n_seats']}, slots {sw['slots']}, spare {sw['spare_per_layer']}: "
                                "need 0 <= seat < n_seats, slots >= 1, spare_per_layer >= 0")
        want = slot_stride(sw["payload_bytes"])
        if sw["stride"] != want:
            raise V100PeerError(f"handshake: swap.stride {sw['stride']} != align(64 + payload_bytes {sw['payload_bytes']}, 4096) = {want}")
        if sw["size"] < sw["n_seats"] * 2 * sw["slots"] * sw["stride"]:
            raise V100PeerError(f"handshake: swap.size {sw['size']} < n_seats x 2 x slots x stride")
    if kind == "lane" and "lane" not in sw:
        raise V100PeerError("handshake: swap.kind 'lane' without a swap.lane section")
    if "lane" in sw:
        ln = _need(sw, "lane", dict, "swap.")
        # formhp-v100-up-1107: a lane that names a format (int4 / FP8 / MXFP4) carries the V100's own raw payload; the mailbox beside it keeps the
        # HOST codec's slot (CPU-tier halves: header-only on this side, the bytes come from each side's own checkpoint)
        validate_lane(ln, int(ln["payload_bytes"]) if "format" in ln else sw["payload_bytes"])
    if sw.get("mb_mode") not in (None, "ckpt"):
        raise V100PeerError(f"handshake: swap.mb_mode {sw.get('mb_mode')!r}: absent or 'ckpt'")
    return dict(sw)


def load_forms_lib():
    """formhp_v100_forms (stdlib only), the normal import under its real name -- ONE module object per process (the experts library finds it in sys.modules)."""
    return importlib.import_module(MOE_PKG + ".formhp_v100_forms")


#: formhp-v100eager-1109 (b1) / formhp-v100bs32-1109: the largest decode bucket a handshake may name = the V100 kernels' DECODE_WORK_MAX_TOKENS = the host's MAX_DECODE_BUCKET
#: = formhp_rows.DOOR_ADAPTER_MAX_ROWS (256 rows = 32 seats x block 8): ONE source -- ``MAX_DECODE_BUCKET`` is imported from formhp_v100_host at the top (einecode S2). The
#: buckets of a boot are the host's LADDER (formhp_rows.decode_ladder) up to min(max_decode_rows, this). The peer REPORTS it in its reply (``max_decode_rows``): the
#: host lifts its V100 seat cap from it.
#: formhp-v100bs32-1109 (review G3): the V100 profile's dense decode rows (formhp_rows.V100_DENSE_ROWS): the prefill pieces own every window above it that no decode
#: rung serves (``formhp_rows.prefill_floor`` / ``window_class``)
V100_DENSE_ROWS = int(_rows.V100_DENSE_ROWS)


def validate_kernel(k: Any) -> Dict[str, Any]:
    """The handshake's optional 'kernel' section (formhp-v100-generic-1106): format / form / act / n_experts / max_experts_per_layer.
    Absent = formhp_v100_forms.V1_KERNEL (the v1 handshake, Qwen3.8-Flash-Next NVFP4 on the fast ops)."""
    F = load_forms_lib()
    if k is None:
        return dict(F.V1_KERNEL)
    if not isinstance(k, dict):
        raise V100PeerError(f"handshake: kernel must be an object, got {type(k).__name__}")
    for f in ("format", "form", "act"):
        _need(k, f, str, "kernel.")
    for f in ("n_experts", "max_experts_per_layer"):
        if _need(k, f, int, "kernel.") < 1:
            raise V100PeerError(f"handshake: kernel.{f} = {k[f]} must be >= 1")
    if k["form"] not in F.FORMS or k["act"] not in F.ACTS:
        raise V100PeerError(f"handshake: kernel form {k['form']!r} / act {k['act']!r}: form in {F.FORMS}, act in {F.ACTS}")
    if k["max_experts_per_layer"] > k["n_experts"]:
        raise V100PeerError(f"handshake: kernel.max_experts_per_layer {k['max_experts_per_layer']} > n_experts {k['n_experts']}")
    out = {f: k[f] for f in ("format", "form", "act", "n_experts", "max_experts_per_layer")}
    if "kind" in k:   # nemochonk-1220: the expert kind other than SwiGLU (absent = SwiGLU, every handshake of before)
        try:
            F.parse_kind(_need(k, "kind", str, "kernel."))
        except F.V100FormRefused as exc:
            raise V100PeerError(f"handshake: {exc}") from exc
        out["kind"] = k["kind"]
    return out


#: pf2bfix-1110 (A): the handshake key of the PF2b offer, host -> peer. The host writes it (formhp_v100_host.PF2B_OFFER_KEY, imported above:
#: one constant). ``PF2B_OFFER_LEGACY_KEY`` is the name the peer read before 10.11. (and what a host of that time wrote in the doc's
#: first reading); accepted for the transition, never written. The peer -> host REPLY keys (``pf2b_stage`` = 1, ``pf2b_stage_info``) are another thing.
PF2B_OFFER_LEGACY_KEY = "pf2b_stage"


def pf2b_offer_of(hs: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """(the offer dict, the key it was found under): ``pf2b_offer`` first, else the legacy ``pf2b_stage``, else (None, None) = no offer on this seat.
    Both present: the canonical wins. A present key of the wrong type raises by name (_need)."""
    if PF2B_OFFER_KEY in hs:
        return _need(hs, PF2B_OFFER_KEY, dict, ""), PF2B_OFFER_KEY
    if PF2B_OFFER_LEGACY_KEY in hs:
        return _need(hs, PF2B_OFFER_LEGACY_KEY, dict, ""), PF2B_OFFER_LEGACY_KEY
    return None, None


#: pf2bfix2-1110 (1): ``arm_names_rank`` (does an ARM record name a segment of this card's rank?) is formhp_pf2b_order's, imported above: a seat WITHOUT a stage
#: service reads one header with it and loads no stage module.


def validate_handshake(hs: Dict[str, Any]) -> Dict[str, Any]:
    """Every field and every derived offset of the handshake checked; returns a dict of parsed values. Raises V100PeerError by name."""
    if hs.get("schema") != HANDSHAKE_SCHEMA:
        raise V100PeerError(f"handshake: schema {hs.get('schema')!r}, expected {HANDSHAKE_SCHEMA!r}")
    if hs.get("version") != SCHEMA_VERSION:
        raise V100PeerError(f"handshake: version {hs.get('version')!r}, this peer speaks {SCHEMA_VERSION}")
    _need(hs, "boot_id", str, "")
    rank, seat, tier = (_need(hs, k, int, "") for k in ("rank", "seat", "tier"))
    prefill = _need(hs, "prefill", bool, "")
    gd = _need(hs, "geometry", dict, "")
    for f in GEOMETRY_FIELDS:
        _need(gd, f, list if f == "peers" else int, "geometry.")
    try:
        g = Geometry(**{f: (tuple(gd[f]) if f == "peers" else int(gd[f])) for f in GEOMETRY_FIELDS})
    except FormhpShapeMismatch as exc:   # the reference class validates (einecode S2); the peer's refusal keeps its own name
        raise V100PeerError(f"handshake: geometry: {exc}") from exc
    if rank not in g.peers or rank == g.host_rank:
        raise V100PeerError(f"handshake: rank {rank} is not a peer of {g.peers} (host {g.host_rank})")
    if g.seat_of(rank) != seat:
        raise V100PeerError(f"handshake: seat {seat} but rank {rank} sits at {g.seat_of(rank)} of seat order {g.seat_order}")
    if peer_tier(seat) != tier:
        raise V100PeerError(f"handshake: tier {tier} but seat {seat} serves tier {peer_tier(seat)} (formhp_placement.peer_tier)")
    if g.dtype_bytes != 2 or g.hidden_size % 8 or g.top_k < 1:
        raise V100PeerError(f"handshake: geometry hidden {g.hidden_size} top_k {g.top_k} dtype_bytes {g.dtype_bytes}: the wire carries "
                            "bf16 rows of a hidden size divisible by 8 and top_k >= 1")
    # formhp-v100-generic-1106: the kernel the host planned with (formhp_v100_forms.Selection.handshake); absent = the v1 kernel
    kern = validate_kernel(hs.get("kernel"))
    n_exp, max_pl = int(kern["n_experts"]), int(kern["max_experts_per_layer"])
    for nm in ("decode_partial_bytes", "prefill_partial_bytes", "partial_slot_bytes"):
        if getattr(g, nm) not in (2, 4):
            raise V100PeerError(f"handshake: geometry.{nm} = {getattr(g, nm)}, must be 2 or 4")
    D = g.buffer_depth
    part_chunk = g.part_chunk_bytes
    # -- the maps: the reference class (formhp_exchange.FormhpExchangeGeometry, einecode S2: one arithmetic) gives every offset; the handshake's must equal them
    ref_pm, ref_hm = g.peer_window_map(), g.host_window_map()
    pm = _need(hs, "peer_window_map", dict, "")
    want_pm = {k: ref_pm[k] for k in ("buffer_depth", "flag_bytes", "req_chunk_bytes", "req_arrive_flags", "part_consumed_flags", "req_slots", "required_bytes")}
    for k, v in want_pm.items():
        if pm.get(k) != v:
            raise V100PeerError(f"handshake: peer_window_map.{k} = {pm.get(k)!r}, the geometry gives {v!r}")
    hm = _need(hs, "host_window_map", dict, "")
    sm = next((x for x in hm.get("seats", []) if x.get("rank") == rank), None)
    if sm is None or sm.get("seat") != seat:
        raise V100PeerError(f"handshake: host_window_map has no seat entry for rank {rank} / seat {seat}")
    want_hm = {k: ref_hm[k] for k in ("n_peers", "buffer_depth", "flag_bytes", "part_chunk_bytes", "req_consumed_flags", "required_bytes")}
    for k, v in want_hm.items():
        if hm.get(k) != v:
            raise V100PeerError(f"handshake: host_window_map.{k} = {hm.get(k)!r}, the geometry gives {v!r}")
    want_flags = [g.host_part_arrive_flag(seat, s) for s in range(D)]
    want_slots = [g.host_part_slot(seat, s) for s in range(D)]
    if sm.get("part_arrive_flags") != want_flags or sm.get("part_slots") != want_slots:
        raise V100PeerError(f"handshake: host_window_map seat {seat} flags/slots {sm.get('part_arrive_flags')}/{sm.get('part_slots')}, "
                            f"the geometry gives {want_flags}/{want_slots}")
    # -- control tail
    cd = _need(hs, "control", dict, "")
    for k in ("base", "max_cells", "n_peers", "inbox_flag", "inbox_header", "inbox_cells", "ack_flag", "ack_fp", "end"):
        _need(cd, k, int, "control.")
    base = -(-max(want_hm["required_bytes"], want_pm["required_bytes"]) // 64) * 64  # ControlLayout._ALIGN
    want_cd = {"base": base, "n_peers": len(g.peers), "inbox_flag": base, "inbox_header": base + 64, "inbox_cells": base + 96,
               "ack_flag": base + 64 * seat, "ack_fp": base + 64 * len(g.peers) + 16 * seat,
               "end": base + max(96 + cd["max_cells"] * CELL_WORDS * 4, 80 * len(g.peers))}
    for k, v in want_cd.items():
        if cd[k] != v:
            raise V100PeerError(f"handshake: control.{k} = {cd[k]}, ControlLayout gives {v}")
    if g.window_bytes < cd["end"]:
        raise V100PeerError(f"handshake: geometry.window_bytes {g.window_bytes} < control end {cd['end']}")
    # -- flags
    fl = _need(hs, "flags", dict, "")
    cb = _need(fl, "counter_base", int, "flags.")
    if not 0 <= cb < SEQ_MODULUS:
        raise V100PeerError(f"handshake: flags.counter_base {cb} outside [0, 2**32)")
    for k, v in (("max_uses_per_window", g.max_uses_per_window), ("buffer_depth", D), ("part_chunk_bytes", part_chunk)):
        if fl.get(k) != v:
            raise V100PeerError(f"handshake: flags.{k} = {fl.get(k)!r}, the geometry gives {v}")
    dt = {2: "bf16", 4: "fp32"}
    if fl.get("partial_dtype") != {"decode": dt[g.decode_partial_bytes], "prefill": dt[g.prefill_partial_bytes]}:
        raise V100PeerError(f"handshake: flags.partial_dtype {fl.get('partial_dtype')!r} disagrees with the geometry")
    if fl.get("pull_partials") is not False:
        raise V100PeerError("handshake: flags.pull_partials must be false: the V100 seat pushes its partials (no pull area served)")
    # -- buckets, experts, tier map
    buckets = _need(hs, "decode_buckets", list, "")
    if not buckets or any((not isinstance(r, int)) or not 1 <= r <= g.max_decode_rows or r > MAX_DECODE_BUCKET for r in buckets):
        raise V100PeerError(f"handshake: decode_buckets {buckets} must be ints in 1..min(max_decode_rows {g.max_decode_rows}, {MAX_DECODE_BUCKET})")
    # formhp-pfrefuse-v100-1110: the validated ladder becomes the geometry's classifier input (not a wire field of the geometry section -- GEOMETRY_FIELDS skips it):
    # from here, ``g.is_prefill`` answers with the SAME rule the host applies (wire rule + window_class over this exact ladder)
    g = dataclasses.replace(g, decode_buckets=tuple(sorted(buckets)))
    # v100-prefill-graph-1109: the prefill ladder (OPTIONAL: absent = the derivation of formhp_rows.prefill_ladder from the geometry, the same numbers)
    try:
        pf_ladder = prefill_ladder(g.max_decode_rows, g.prefill_sub_chunk_rows)
    except V100PeerError:
        pf_ladder = ()   # sub-chunk <= max_decode_rows: no rung between them -- the peer names "no prefill ladder" and serves eager with the counter
    if "prefill_buckets" in hs:
        pfb = hs["prefill_buckets"]
        if (not isinstance(pfb, list) or not pfb or any((not isinstance(b, int)) or isinstance(b, bool) for b in pfb)
                or pfb != sorted(set(pfb)) or pfb[0] <= min(g.max_decode_rows, V100_DENSE_ROWS) or pfb[-1] != g.prefill_sub_chunk_rows):
            raise V100PeerError(f"handshake: prefill_buckets {pfb!r} must be ascending ints above min(max_decode_rows {g.max_decode_rows}, {V100_DENSE_ROWS}), the last "
                                f"== prefill_sub_chunk_rows {g.prefill_sub_chunk_rows}")
        pf_ladder = tuple(pfb)
    ex = _need(hs, "experts", dict, "")
    experts: Dict[int, List[int]] = {}
    for L in range(g.layers_per_round):
        ids = ex.get(str(L))
        if not isinstance(ids, list) or len(ids) > max_pl or len(set(ids)) != len(ids) or any(not 0 <= int(e) < n_exp for e in ids):
            raise V100PeerError(f"handshake: experts[{L}] must be <= {max_pl} distinct ids in 0..{n_exp - 1} (kernel {kern})")
        experts[L] = [int(e) for e in ids]
    pf_tiers = hs.get("prefill_tiers", [])
    if not isinstance(pf_tiers, list) or any((not isinstance(t, int)) or isinstance(t, bool) or t in (0, TIER_CPU, tier)
                                             for t in pf_tiers):
        raise V100PeerError(f"handshake: prefill_tiers {pf_tiers!r} must be partner tiers other than this seat's {tier}")
    if pf_tiers and not prefill:
        raise V100PeerError("handshake: prefill_tiers on a prefill=False seat (the mirror computes in prefill windows only)")
    pf_rows = hs.get("prefill_rows", "full")
    if pf_rows not in ("full", "compact"):
        raise V100PeerError(f"handshake: prefill_rows {pf_rows!r}, expected 'full' or 'compact'")
    if pf_rows == "compact" and (not prefill or pf_tiers):
        raise V100PeerError("handshake: prefill_rows=compact needs prefill=True and no prefill_tiers (the host selects rows by THIS "
                            "seat's tier only)")
    tm = _need(hs, "tier_map", dict, "")
    shape = tuple(tm.get("shape", ()))
    if shape != (g.layers_per_round, n_exp):
        raise V100PeerError(f"handshake: tier_map.shape {shape}, expected ({g.layers_per_round}, {n_exp})")
    n = shape[0] * shape[1]
    try:
        tier_of = np.frombuffer(base64.b64decode(tm["tier_of"]), dtype=np.uint8).reshape(shape).copy()
        slot_of = np.frombuffer(base64.b64decode(tm["slot_of"]), dtype="<i2").reshape(shape).astype(np.int16)
        cpu_row = np.frombuffer(base64.b64decode(tm["cpu_row"]), dtype="<i4").reshape(shape).astype(np.int32)
    except Exception as exc:  # noqa: BLE001
        raise V100PeerError(f"handshake: tier_map tables unreadable ({type(exc).__name__}: {exc}; {n} cells each)") from exc
    fp = tier_map_digest_np(tier_of, slot_of, cpu_row).hex()
    if tm.get("fingerprint") != fp:
        raise V100PeerError(f"handshake: tier_map.fingerprint {tm.get('fingerprint')!r}, the tables digest to {fp}")
    for L in range(g.layers_per_round):
        # S5e: every expert of THIS seat's tier must be loaded; of the prefill tiers only the mirrored subset is (the rest the host's
        # CPU tier computes in prefill)
        mine = set(np.nonzero(tier_of[L] == tier)[0].tolist())
        extra = sorted(mine - set(experts[L]))
        if extra:
            raise V100PeerError(f"handshake: tier map assigns layer {L} experts {extra[:8]} to tier {tier} (this V100) but experts[{L}] "
                                "does not load them")
    hw = _need(hs, "host_window", dict, "")
    if hw.get("kind") == "bar1":
        for k, typ in (("bdf", str), ("bar1_offset", int), ("size", int)):
            _need(hw, k, typ, "host_window.")
        if hw["bar1_offset"] % 4096:
            raise V100PeerError(f"handshake: host_window.bar1_offset {hw['bar1_offset']} not page aligned")
    elif hw.get("kind") == "shm":
        _need(hw, "path", str, "host_window.")
        _need(hw, "size", int, "host_window.")
    else:
        raise V100PeerError(f"handshake: host_window.kind {hw.get('kind')!r}, expected 'bar1' or 'shm'")
    if hw["size"] < cd["end"]:
        raise V100PeerError(f"handshake: host_window.size {hw['size']} < control end {cd['end']}")
    pw = _need(hs, "peer_window", dict, "")
    if pw.get("kind") not in ("bar1", "shm") or (pw.get("kind") == "shm" and not isinstance(pw.get("path"), str)):
        raise V100PeerError(f"handshake: peer_window {pw!r}: kind 'bar1' or 'shm' with a path")
    bd = _need(hs, "board", dict, "")
    _need(bd, "path", str, "board.")
    if _need(bd, "world", int, "board.") <= rank:
        raise V100PeerError(f"handshake: board.world {bd['world']} does not hold rank {rank}")
    _need(hs, "model_dir", str, "")
    for k in ("deadline_s", "host_timeout_s"):
        v = _need(hs, k, (int, float), "")
        if not v > 0:
            raise V100PeerError(f"handshake: {k} must be > 0")
    if "lane_d" in hs:
        raise V100PeerError("handshake: lane_d (pdconc lane D) is not served by the V100 peer v1")
    swap = validate_swap(_need(hs, "swap", dict, "")) if "swap" in hs else None
    # pf2b-v100stage-1109: the host OFFERS the PF2b stage channel on this rank (its presence is the offer; the peer serves it, no switch).
    # pf2bfix-1110 (A): ONE key host -> peer, ``pf2b_offer`` (formhp_v100_host.PF2B_OFFER_KEY); the legacy ``pf2b_stage`` is accepted for a transition
    # and NAMED (``pf2b_offer_key`` in the result -> FORMHP-PF2B-HS-KEY at the peer's start). ``pf2b_stage`` stays the peer -> host REPLY flag (int 1).
    pf2b_stage, pf2b_offer_key = pf2b_offer_of(hs)
    return dict(rank=rank, seat=seat, tier=tier, prefill=prefill, prefill_tiers=tuple(pf_tiers), prefill_rows=pf_rows, geometry=g, control=cd, counter_base=cb, buckets=sorted(set(buckets)),
                experts=experts, tier_of=tier_of, slot_of=slot_of, cpu_row=cpu_row, tier_fp=fp, host_window=hw, peer_window=pw,
                board=bd, model_dir=hs["model_dir"], deadline_s=float(hs["deadline_s"]), host_timeout_s=float(hs["host_timeout_s"]),
                boot_id=hs["boot_id"], layout_fp=layout_fingerprint(hs), swap=swap, kernel=kern, pf2b_stage=pf2b_stage, pf2b_offer_key=pf2b_offer_key, prefill_buckets=pf_ladder)


# handshake_path / reply_path / map_path / write_json_atomic / layout_fingerprint are formhp_v100_host's (imported above): the host writes the handshake and reads the reply
# with the very functions the peer reads and writes them with.


# =====================================================================================================================================
# CUDA driver (libcuda 580 under nvv), windows
# =====================================================================================================================================
_cu = None


def cu():
    global _cu
    if _cu is None:
        _cu = C.CDLL("libcuda.so.1")
    return _cu


def ck(r: int, what: str) -> None:
    if r:
        s = C.c_char_p()
        cu().cuGetErrorString(r, C.byref(s))
        raise V100PeerError(f"{what}: CUresult {r} {s.value.decode() if s.value else ''}")


class _CAI:
    def __init__(self, ptr: int, n: int):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (int(ptr), False), "version": 3, "strides": None}


def device_tensor(ptr: int, n: int, dev: torch.device) -> torch.Tensor:
    """A uint8 CUDA tensor over memory torch does not own (cuMemAlloc / registered host memory, device pointer)."""
    return torch.as_tensor(_CAI(ptr, n), device=dev)


class HostRegion:
    """A host-visible region registered on this card: the host card's BAR1 slice (resource1_wc, IOMEMORY) or a SHM file."""

    def __init__(self, spec: Dict[str, Any], shm_dir: str, dev: torch.device):
        self.size = int(spec["size"])
        self.closed = False
        if spec["kind"] == "bar1":
            self.desc = f"bar1 {spec['bdf']}+{spec['bar1_offset']:#x}"
            fd = os.open(f"/sys/bus/pci/devices/{spec['bdf']}/resource1_wc", os.O_RDWR | os.O_SYNC)
            flags = 0x02 | 0x04  # DEVICEMAP | IOMEMORY
            off = int(spec["bar1_offset"])
        else:
            path = map_path(spec["path"], shm_dir)
            self.desc = f"shm {path}"
            fd = os.open(path, os.O_RDWR)
            have = os.fstat(fd).st_size
            if have < self.size:
                os.close(fd)
                raise V100PeerError(f"host window {path}: {have} B, smaller than {self.size} B")
            flags = 0x01 | 0x02  # PORTABLE | DEVICEMAP
            off = 0
        try:
            self.mm = mmap.mmap(fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off)
        finally:
            os.close(fd)
        self.hp = C.addressof(C.c_char.from_buffer(self.mm))
        ck(cu().cuMemHostRegister_v2(C.c_void_p(self.hp), C.c_size_t(self.size), flags), f"cuMemHostRegister({self.desc})")
        dp = C.c_uint64()
        ck(cu().cuMemHostGetDevicePointer_v2(C.byref(dp), C.c_void_p(self.hp), 0), f"cuMemHostGetDevicePointer({self.desc})")
        self.dptr = int(dp.value)
        self.t = device_tensor(self.dptr, self.size, dev)
        self.u32 = np.frombuffer(self.mm, dtype=np.uint32)

    def read_u32(self, off: int) -> int:
        return int(self.u32[off // 4])

    def close(self) -> None:
        """v100lease-1109 (A11): the END of a PF2b episode whose region this was -- cuMemHostUnregister FIRST (the GPU no longer maps it), then the
        CPU view goes (munmap). The views (``t``, ``u32``) are dropped before: nothing of this region is used afterwards. Idempotent; a failed
        unregister is raised AFTER the mmap is closed (named, no half-open view)."""
        if getattr(self, "closed", False):
            return
        self.closed = True
        self.t = None
        self.u32 = None
        err: Optional[BaseException] = None
        try:
            ck(cu().cuMemHostUnregister(C.c_void_p(self.hp)), f"cuMemHostUnregister({self.desc})")
        except Exception as exc:  # noqa: BLE001
            err = exc
        mm, self.mm = self.mm, None
        try:
            if mm is not None:
                mm.close()
        except BufferError as exc:    # an exported pointer still lives: the mapping stays until it goes (unregistered anyway)
            err = err or exc
        if err is not None:
            raise err


class PeerWindow:
    """This peer's own window: VRAM pinned into BAR1 (S5a "Ein Code": the pin / unpin is ``formhp_pf2b_epreg.PinDriver`` -- cuMemAlloc, zero, NV_ESC_NVV_BAR1_PIN
    240 on /dev/nvidiactl under nvv, UNPIN 241 -- the SAME code the PF2b regions use; this class keeps the CPU view of the window), or a SHM file."""

    def __init__(self, spec: Dict[str, Any], need: int, bdf: str, shm_dir: str, dev: torch.device):
        self.kind = spec["kind"]
        self.size = pin_size(need + 4096)  # MoE slots + control tail + the probe page, rounded up to the 64 KiB pin granule
        self.probe_off = need
        if self.kind == "bar1":
            from flliper.srt import formhp_pf2b_epreg as EPR

            self._drv = EPR.PinDriver(own_bdf=bdf)       # no quiet window: the decode window is made at the peer's start, no round loop runs yet
            try:
                self._a = self._drv.alloc(dev, self.size)
            except EPR.PinError as exc:
                raise V100PeerError(str(exc)) from exc
            self.size = int(self._a["size"])
            self.dptr, self.fd, pin = int(self._a["dptr"]), int(self._a["fd"]), self._a["pin"]
            self.handle, self.bar1_offset, self.uuid, self.runs = pin["handle"], pin["bar1_offset"], pin["uuid"], pin["runs"]
            # the CPU's view of the same bytes (control / eager polls): resource1_wc at the pinned offset
            fd = os.open(f"/sys/bus/pci/devices/{bdf}/resource1_wc", os.O_RDWR | os.O_SYNC)
            try:
                self.mm = mmap.mmap(fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=self.bar1_offset)
            finally:
                os.close(fd)
            self.t = self._a["tensor"]
            self.reply = {"kind": "bar1", "bdf": bdf, "bar1_offset": self.bar1_offset, "size": self.size, "runs": self.runs, "gpu_uuid": self.uuid}
        else:
            path = map_path(spec["path"], shm_dir)
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                if os.fstat(fd).st_size < self.size:
                    os.ftruncate(fd, self.size)
                self.mm = mmap.mmap(fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(fd)
            hp = self.hp = C.addressof(C.c_char.from_buffer(self.mm))
            ck(cu().cuMemHostRegister_v2(C.c_void_p(hp), C.c_size_t(self.size), 0x01 | 0x02), "cuMemHostRegister(peer window shm)")
            dp = C.c_uint64()
            ck(cu().cuMemHostGetDevicePointer_v2(C.byref(dp), C.c_void_p(hp), 0), "devptr(peer window shm)")
            self.dptr = int(dp.value)
            self.t = device_tensor(self.dptr, self.size, dev)
            self.reply = {"kind": "shm", "path": path, "size": self.size}
        self.u32 = np.frombuffer(self.mm, dtype=np.uint32)
        self.probe = secrets.token_bytes(PROBE_BYTES)

    def close(self) -> None:
        """pf2bv100lazy-1110: give the window back (a PF2b episode's stage window; the exchange window of the decode path never closes). ORDER: the
        views drop -> UNPIN (PinDriver.unpin) -> the CPU mapping (munmap) -> cuMemFree + the pin's fd (PinDriver.free). The caller
        runs it inside a quiet window (cuMemFree synchronises the device) and only for a PROVEN drain. An unpin that fails (a module without Patch B's unpin)
        is NAMED and not fatal: the free revokes the pin ("revoked by RM") and closing the fd releases it. Idempotent. A failed step is raised AFTER every
        later step ran (no half-open window)."""
        if getattr(self, "closed", False):
            return
        self.closed = True
        errs: List[str] = []
        self.u32 = None
        self.t = None
        if self.kind == "bar1":
            err = self._drv.unpin(self._a)
            if err:
                errs.append(err)
        mm, self.mm = self.mm, None
        try:
            if mm is not None:
                mm.close()
        except BufferError as exc:
            errs.append(f"munmap: {exc}")
        if self.kind == "bar1":
            try:
                self._drv.free(self._a)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"{type(exc).__name__}: {exc}")
        else:
            try:
                ck(cu().cuMemHostUnregister(C.c_void_p(self.hp)), "cuMemHostUnregister(peer window shm)")
            except Exception as exc:  # noqa: BLE001
                errs.append(f"{type(exc).__name__}: {exc}")
        if errs:
            raise V100PeerError(f"peer window close: {'; '.join(errs)}")

    def read_u32(self, off: int) -> int:
        return int(self.u32[off // 4])

    def read(self, off: int, n: int) -> bytes:
        return bytes(self.mm[off: off + n])

    def write_dev(self, off: int, data: bytes, stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream):  # the H2D staging copy on the same stream as the store (no cross-stream race)
            src = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(self.t.device)
            self.t[off: off + len(data)].copy_(src)


# =====================================================================================================================================
# exchange kernels of formhp_csrc, built for sm_70
# =====================================================================================================================================
# A-R1 (review 12.11., Ein Code): there is NO V100 build of its own any more -- ``PeerKernels`` loads ``formhp_peer_graph.peer_lib(SM70)``: the SAME sources, built for sm_70 through
# ``formhp_graph_ops.build_graph_library(profile)`` with the compiler / arch list of ``CardProfile.make_args()`` (the one source of build arguments; FLLIPER_V100_NVCC is the
# sm70 profile's own override), one cache per profile. Compile only on the host / build machine; the V100 venv loads the cached .so.


u32, u64, vp = C.c_uint32, C.c_uint64, C.c_void_p


# R2 (Ein Code): the endpoint struct is the SHARED one (formhp_peer_graph.PeerEndpointC, the same 21 fields in the same order -- this module had its own copy)
from flliper.srt.formhp_peer_graph import PeerEndpointC  # noqa: E402,F401


def protocol_constants() -> Dict[str, int]:
    out = {}
    for p in (os.path.join(HERE, "formhp_door_protocol.h"), os.path.join(CSRC, "formhp_xchg_kernels.cu")):
        with open(p) as f:
            for m in re.finditer(r"#define\s+(FORMHP_\w+)\s+(0x[0-9A-Fa-f]+|\d+)u?(?:ll|ull)?\b", f.read()):
                out.setdefault(m.group(1), int(m.group(2), 0))
    return out


#: formhp_arena_1cat's slot states (``FREE, LANDED, LIVE, LENT = 0, 1, 2, 3``), mirrored because the arena module is loaded lazily here (``load_ingest_lib``); a test pins them to the arena's own
_ARENA_FREE, _ARENA_LANDED, _ARENA_LIVE, _ARENA_LENT = 0, 1, 2, 3

class _PinRing:
    """formhp-einecode V1: a RING of pinned host rows (``slots`` x ``width`` int32) with one persistent event per slot, allocated ONCE (before serving): a pinned allocation made while a round
    sits armed on the card is an implicit device-wide synchronisation (the V100 allocates its staging before the first armed round for that reason: ``_ack_stage``). A row is lent to ONE
    non-blocking copy; its slot may be overwritten only after that copy ran (its event completed). ``take`` hands the next slot in ring order or None when that slot's copy is still pending
    (the caller then copies the old, synchronous way and counts it -- never overwrites a block a copy may still read)."""

    def __init__(self, width: int, slots: int = 512):
        self.rows = torch.zeros((int(slots), int(width)), dtype=torch.int32).pin_memory()
        self.ev = [torch.cuda.Event() for _ in range(int(slots))]
        self.used = [False] * int(slots)
        self.next = 0
        self.lock = threading.Lock()
        self.full = 0     # uploads that found the ring pending (counted, named once by the caller's stats)

    def take(self) -> Optional[int]:
        with self.lock:
            i = self.next
            if self.used[i] and not self.ev[i].query():
                self.full += 1
                return None
            self.used[i] = True
            self.next = (i + 1) % len(self.ev)
            return i


def _pf_upload(peer: Any, dst: torch.Tensor, row: torch.Tensor) -> None:
    """formhp-einecode V1 (review 12.11.): one prefill row to the card -- staged in a pinned ring row and copied NON-BLOCKING on the current stream; the pageable ``.to(dev)`` it
    replaces is a ``memcpy_and_sync`` (a host wait for the whole stream, which may sit behind an armed idle round). A CPU stand-in copies plainly. A ring that is still pending (counted:
    ``stats['pf_ring_full']``) falls back to the pageable copy of before."""
    if getattr(peer.dev, "type", "") != "cuda":
        dst.copy_(row)
        return
    ring = peer.__dict__.get("_pf_ring")
    if ring is None:
        ring = peer.__dict__["_pf_ring"] = _PinRing(int(row.numel()))
    i = ring.take()
    if i is None:
        st_ = peer.__dict__.get("stats")
        if isinstance(st_, dict):
            st_["pf_ring_full"] = ring.full
        if ring.full == 1 or ring.full % 64 == 0:   # an event count, not a clock: the first fallback and every 64th are SAID (review V1: a pageable H2D is a stream sync, also at a decode COMMIT)
            log(f"FORMHP-V100-PFRING FULL fallbacks={ring.full}: every ring row has a copy pending, this prefill-row upload takes the pageable (stream-synchronising) copy -- "
                f"the stream is behind (an armed idle round?); slots={len(ring.ev)}")
        dst.copy_(row)          # the pageable copy of before (a host wait for the stream), counted
        return
    ring.rows[i].copy_(row)
    dst.copy_(ring.rows[i], non_blocking=True)
    ring.ev[i].record(torch.cuda.current_stream(peer.dev))


def _note_eager_pass(peer: Any) -> None:
    """formhp-einecode V2: record an event on the CURRENT stream behind the expert pass that just ran (one event per stream, re-recorded: a waiter then waits for the latest pass of that
    stream, which is the conservative reading). No card (a CPU stand-in): nothing. Never raises into the pass."""
    try:
        if getattr(peer.dev, "type", "") != "cuda":
            return
        st = torch.cuda.current_stream(peer.dev)
        evs = peer.__dict__.setdefault("_eager_evs", {})
        ev = evs.get(int(st.cuda_stream))
        if ev is None:
            ev = evs[int(st.cuda_stream)] = torch.cuda.Event()
        ev.record(st)
    except Exception:  # noqa: BLE001 -- the fence is best effort here; the pass itself is not to fail for it
        pass


def _eager_events(peer: Any) -> list:
    """formhp-einecode V2: the events of the eager passes (every stream a pass has run on), for the arena's release fence (``before_unclaim``). [] = none ever recorded."""
    evs = peer.__dict__.get("_eager_evs")
    return list(evs.values()) if evs else []


GRAPHLIB_MARK = "FORMHP-V100-GRAPHLIB"


def graphlib_prebuilt_only() -> bool:
    """formhp-einecode B1: with FLLIPER_FORMHP_GRAPH_LIB_DIR set (the boot profile's prebuilt cache) the peer loads the prebuilt library and NEVER builds (``FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY``,
    default ON; 0 = the peer may JIT-build as before). Without the directory nothing changes: the peer's own /tmp cache, the MISS line says it."""
    return bool(os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR")) and os.environ.get("FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY", "1") not in ("0", "false", "False")


def graphlib_boot_line(profile: Any) -> bool:
    """formhp-einecode B1 (review 12.11.): the boot acceptance line of the sm70 exchange library -- HIT = a prebuilt library of the CURRENT sources sits in the cache directory (loaded, no
    compiler runs); MISS = ``peer_lib`` is about to JIT-build it in the middle of the boot (nvcc via make: boot acceptance JIT-BUILD=0 violated; a failed build ends in ``V100PeerError``);
    ``dir=UNSET`` = the peer's own /tmp (a fresh build at every first boot). Only a line, never a refusal: the precheck (``formhp_v100_graphlib check``) is what stops a boot. -> hit."""
    try:
        from flliper.srt.layers.moe.formhp_graph_ops import _cache_dir, graph_library_path

        so = graph_library_path(profile)
        hit = os.path.exists(so)
        dir_set = bool(os.environ.get("FLLIPER_FORMHP_GRAPH_LIB_DIR"))
        log(f"{GRAPHLIB_MARK} {'HIT' if hit else 'MISS (JIT BUILD NOW, boot acceptance JIT-BUILD=0 violated)'} path={so} dir={_cache_dir(create=False)}"
            f"{'' if dir_set else ' (UNSET: the peer /tmp, a fresh build at every first boot -- set FLLIPER_FORMHP_GRAPH_LIB_DIR)'}")
        return hit
    except Exception as exc:  # noqa: BLE001 -- an instrument never stops the peer
        log(f"{GRAPHLIB_MARK} line not available ({type(exc).__name__}: {exc})")
        return False


#: formhp-einecode B1: where the prebuilt sm70 library lives (the tool's default; the boot sets FLLIPER_FORMHP_GRAPH_LIB_DIR to it through DREI_V100_PEER_ENV)
GRAPHLIB_DIR_DEFAULT = os.path.join(formhp_v100_home.home(), "graphlib")
GRAPHLIB_CHECK_MARK = "FORMHP-V100-GRAPHLIB-CHECK"
GRAPHLIB_BUILD_MARK = "FORMHP-V100-GRAPHLIB-BUILD"


def graphlib_cli(argv: Sequence[str]) -> int:
    """formhp-einecode B1: ``formhp_v100_peer --graphlib {check,build,path} [--force]`` -- started the way the peer is (``python -I v100_rank.py --graphlib check``: the same stubs, guard,
    imports, environment), never a handshake, no card. ``build``: the sm70 exchange library from THIS source tree with the profile's nvcc (CUDA 12.8) into the cache directory (default
    :data:`GRAPHLIB_DIR_DEFAULT` unless FLLIPER_FORMHP_GRAPH_LIB_DIR is set), then the same load as ``check``. ``check``: the pre-boot check -- loads the library from the cache
    exactly as the peer does (``PeerKernels``: ABI, soft codes, idle-event bits) and NEVER builds: a library missing for the current sources / compiler settings, or one whose ABI differs, is a
    named FAIL. ``path``: prints the expected file name. rc 0 = ok, 3 = named failure (the line says why)."""
    ap = argparse.ArgumentParser(prog="formhp_v100_peer --graphlib", description="prebuilt sm70 exchange library: build / check (never builds) / path")
    ap.add_argument("mode", choices=("check", "build", "path"))
    ap.add_argument("--force", action="store_true", help="build: rebuild even when the file for the current sources exists")
    a = ap.parse_args([x for x in argv if x != "--graphlib"])
    os.environ.setdefault("FLLIPER_FORMHP_GRAPH_LIB_DIR", GRAPHLIB_DIR_DEFAULT)
    from flliper.srt.formhp_card_profile import SM70
    from flliper.srt.layers.moe import formhp_graph_ops as GO

    def say(mark: str, msg: str) -> None:
        print(f"{mark} {msg}", flush=True)

    try:
        so = GO.graph_library_path(SM70)
        if a.mode == "path":
            print(so, flush=True)
            return 0
        if a.mode == "build":
            t0 = time.time()
            built = GO.build_graph_library(force=a.force, profile=SM70)
            say(GRAPHLIB_BUILD_MARK, f"OK path={built} nvcc={GO._profile_build(SM70)[1]} seconds={time.time() - t0:.1f} dir={GO._cache_dir(create=False)}")
        # the same load the boot does, without a build: look first (named when missing), then the peer's own constructor (ABI + soft-code + idle-bit drift)
        loaded = GO.build_graph_library(profile=SM70, build=False)
        GO.graph_lib(SM70, build=False)
        PeerKernels()
        say(GRAPHLIB_CHECK_MARK, f"OK path={loaded} bytes={os.path.getsize(loaded)} dir={GO._cache_dir(create=False)} (prebuilt: the boot loads it, no compiler runs)")
        return 0
    except Exception as exc:  # noqa: BLE001 -- every refusal is named, rc 3
        say(GRAPHLIB_CHECK_MARK if a.mode != "build" else GRAPHLIB_BUILD_MARK, f"FAIL {type(exc).__name__}: {exc}")
        return 3


class PeerKernels:
    def __init__(self):
        from flliper.srt.formhp_card_profile import SM70
        from flliper.srt.formhp_peer_graph import peer_lib

        hit = graphlib_boot_line(SM70)   # B1: HIT / MISS of the prebuilt cache, said BEFORE a load that may build
        if graphlib_prebuilt_only():
            # formhp-einecode B1 (review 12.11.): the cache directory is SET -- the boot loads the prebuilt library or stops by name; it never compiles in the middle of the boot
            # (JIT-BUILD=0). ``graph_lib(build=False)`` loads it into the per-profile handle ``peer_lib`` below finds -- peer_lib builds only where no handle exists.
            try:
                from flliper.srt.layers.moe.formhp_graph_ops import graph_lib

                graph_lib(SM70, build=False)
            except Exception as exc:  # noqa: BLE001 -- the V100 peer's own error type, the cause named
                raise V100PrebuiltMissing(f"the prebuilt sm70 exchange library could not be loaded and this boot does not build ({type(exc).__name__}: {exc}) -- run "
                                    "formhp_v100_container/v100_graphlib.sh build on the box with CUDA 12.8 (or FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY=0 to let the peer build)") from exc
        try:     # the library's peer ABI + soft-code table are verified by peer_lib itself (check_abi / set_prearm_argtypes): a drifted build is a named refusal there
            self.lib = lib = peer_lib(SM70)
        except Exception as exc:  # noqa: BLE001 -- the V100 peer's own error type, the cause named
            raise V100PeerError(f"the sm70 exchange kernels could not be loaded ({type(exc).__name__}: {exc})") from exc
        self.K = protocol_constants()
        buf = (u64 * 7)()
        if lib.formhp_peer_abi(buf, 7) != 7:
            raise V100PeerError("formhp_peer_abi refused")
        self.wait_threads, self.put_threads, self.st_hdr = int(buf[4]), int(buf[5]), int(buf[6])
        sc = (u64 * 6)()
        lib.formhp_peer_soft_codes(sc, 6)
        self.soft_reason, self.soft_rows, self.soft_chunks, self.soft_ctrl, self.soft_stop, self.arm_words = (int(x) for x in sc)
        # formhp-ackevent-1107: the idle control event of the kernel (None = a library without it: the tick release in _wait_round stays)
        self.idle_ctrl_event = None
        ev = getattr(lib, "formhp_peer_idle_ctrl_event", None)
        if ev is not None:
            ev.argtypes = [C.POINTER(u64), C.c_int]
            eb = (u64 * 2)()
            want_ev = (self.K["FORMHP_PEER_ARM_EVENT_SHIFT"], self.K["FORMHP_PEER_IDLE_CTRL_MAGIC"])
            if ev(eb, 2) != 2 or (int(eb[0]), int(eb[1])) != want_ev:
                raise V100PeerError(f"peer idle-control-event table drift: library {(int(eb[0]), int(eb[1]))}, source {want_ev}")
            self.idle_ctrl_event = want_ev
        # formhp-v100ack-1111: the SECOND opt-in bit of that event (None = a library without it: PREPARE keeps waiting for the next round start).
        # The same drift rule as the event bit: the library's shift must equal the source constant, or the arm word means two different things.
        self.idle_prepare_bit = None
        pb = getattr(lib, "formhp_peer_idle_prepare_bit", None)
        if pb is not None:
            pb.argtypes = [C.POINTER(u64), C.c_int]
            pbb = (u64 * 1)()
            want_pb = self.K["FORMHP_PEER_ARM_PREPARE_SHIFT"]
            if pb(pbb, 1) != 1 or int(pbb[0]) != want_pb:
                raise V100PeerError(f"peer idle-prepare-bit table drift: library {int(pbb[0])}, source {want_pb}")
            self.idle_prepare_bit = want_pb
        # (argtypes / restype of arm_wait, wait and put: set by peer_lib -- one place)

    @staticmethod
    def _ok(rc: int, what: str) -> None:
        if rc:
            raise V100PeerError(f"{what}: launch returned {rc} (contract codes 1021.. of formhp_xchg_kernels.cu, else cudaError)")

    def arm_wait(self, ep, h, ids, w, rows, arm, started, stream) -> None:
        self._ok(self.lib.formhp_xchg_launch_peer_arm_wait(ep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, 0, arm.data_ptr(),
                                                            started, stream.cuda_stream), "peer_arm_wait")

    def wait(self, ep, layer, h, ids, w, rows, stream) -> None:
        self._ok(self.lib.formhp_xchg_launch_peer_wait(ep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, stream.cuda_stream),
                 f"peer_wait[{layer}]")

    def put(self, ep, layer, partial, rows, stream) -> None:
        self._ok(self.lib.formhp_xchg_launch_peer_put(ep, partial.data_ptr(), rows, layer, stream.cuda_stream), f"peer_put[{layer}]")


# =====================================================================================================================================
# detach board (formhp_detach.DetachBoard format; this class is the peer's view of the same page)
# =====================================================================================================================================
# BOARD_MAGIC / BOARD_HDR / BOARD_SLOT / STATE_* / STATE_NAME / SHUTDOWN_REASON are formhp_detach's, the bell page layout (BELL_*) and the bell switches are
# formhp_ack_bell's (formhp-taktfix-1108 ACK-BELL: the host's ack wait sleeps on a process-shared sem_t behind the board's slots; slot word 6 = BELL_SLOT_MARK of
# a process that posts after its acks) -- all imported at the top of this module.

# A12 (A12.2 / A12.16): the TWO-PHASE END's board page (formhp_pf2b_end2, the normal import: one module object
# for this board and the stage service) and the ack bell for EVERY kind of control ack. Both default ON.
from flliper.srt.formhp_pf2b_end2 import ENV as END2_ENV  # noqa: E402,F401
from flliper.srt.formhp_pf2b_order import RANKS as _PF2B_RANKS  # noqa: E402
from flliper.srt.formhp_pf2b_order import WORLD as _PF2B_WORLD  # noqa: E402 -- the same module of the peer's one import list (it re-exports the program's world)

#: the PF2b board ranks of the V100s (formhp_pf2b_order.RANKS): a Board whose rank is another's has no END2
#: formhp-pf2b-world-1121: the world's EXTERNAL cards, however many it describes (was the literal pair v100a / v100b -- a KeyError at import in any other world)
END2_V100_RANKS = tuple(sorted(int(_PF2B_RANKS[name]) for name, ext in _PF2B_WORLD if ext))


def reply_end2_version(reply: Dict[str, Any], board: Any, end2_page: Any, why: str = "") -> None:
    """END2 V3 handshake: ``pf2b_end2_ver`` = this tree's module VERSION (the host demands equality and refuses by name otherwise), and
    ``pf2b_end2_why`` = the reason when ``pf2b_end2`` is 0 (the board's probe text, a wrong board rank, the module, the stage)."""
    try:
        reply["pf2b_end2_ver"] = int(getattr(load_end2_lib(), "VERSION", 0)) or None
    except Exception:  # noqa: BLE001 -- named through the why
        reply["pf2b_end2_ver"] = None
    if int(reply.get("pf2b_end2", 0)) == 1:
        reply.pop("pf2b_end2_why", None)
        return
    reply["pf2b_end2_why"] = (why or (getattr(board, "end2_why", "") if end2_page is None else "") or
                              ("the END2 stage service is not ready (module / page)" if end2_page is not None else "no END2 page on this board"))[:300]


def load_end2_lib():
    """A12: formhp_pf2b_end2, the normal import under its real name -- the board and the stage service share ONE instance (the registered page and rank are its module state)."""
    return importlib.import_module("flliper.srt.formhp_pf2b_end2")


# formhp-vramhaus-1108 V100 HOUSEHOLD:
# slot word 7 = this card's VRAM figures for the host's household mirror, ONE aligned u64 store (no torn word):
# bits 0-15 free MiB (cudaMemGetInfo), 16-31 swap room MiB (the lane staging booked beside the expert plan), 32-47 the PF2b stage MiB this process holds
# (``set_stage_mib``), 48-55 a sequence byte, 56-63 VRAM_TAG. Written by the heartbeat thread every VRAM_EVERY beats, only after SERVING and never during a
# graph capture (``capture_guard``) -- never on the round path. flliper's formhp_vram_haus.unpack_v100_word reads it (the same numbers, pinned by its test).
VRAM_ENV = "FLLIPER_FORMHP_VRAMHAUS_V100"
VRAM_WORD = 7
VRAM_TAG = V100_VRAM_TAG   # formhp_vram_haus: the word's layout is defined there, packer and unpacker side by side (einecode S2)
VRAM_EVERY = 5
_VRAM_LOCK = threading.Lock()
#: S5a (Ein Code): the expert library's scratch buffers (prefill work space, the g2l view swap of S5d) belong to ONE caller at a time -- the round thread's eager path and the
#: OWNER service's chains (formhp_pf2b_compute_1cat.set_expert_tier -> _partial) both come through ``_partial``
_PARTIAL_LOCK = threading.Lock()
_VRAM_STATE: Dict[str, Any] = {"capturing": 0, "stage_mib": 0, "seq": 0, "posts": 0, "skipped_capture": 0, "fails": 0}


def vram_on() -> bool:
    """``FLLIPER_FORMHP_VRAMHAUS_V100`` (default ON; 0 = word 7 stays 0: the host arms no household for this card)."""
    return str(os.environ.get(VRAM_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


pack_vram = pack_v100_word


def set_stage_mib(mib: float) -> None:
    """The PF2b V100 stage (V100-Sitz) names the MiB its stage holds on this card; published with the next VRAM word."""
    _VRAM_STATE["stage_mib"] = max(0, int(mib))


class capture_guard:
    """Around every CUDA graph capture of this process: the heartbeat's cudaMemGetInfo never runs inside a (global-mode) capture."""

    def __enter__(self):
        with _VRAM_LOCK:
            _VRAM_STATE["capturing"] += 1
        return self

    def __exit__(self, *exc):
        with _VRAM_LOCK:
            _VRAM_STATE["capturing"] -= 1
        return False


class Board:
    def __init__(self, path: str, world: int, rank: int):
        self.path = path
        size = BOARD_HDR + BOARD_SLOT * world
        fd = os.open(path, os.O_RDWR)
        try:
            have = os.fstat(fd).st_size
            if have < size:
                raise V100PeerError(f"board {path} is {have} B, need {size}")
            self.mm = mmap.mmap(fd, max(size, int(have)), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self.u = np.frombuffer(self.mm, dtype=np.uint64)
        if int(self.u[0]) != BOARD_MAGIC or int(self.u[1]) != world:
            raise V100PeerError(f"board {path}: magic/world {int(self.u[0]):#x}/{int(self.u[1])}, expected {BOARD_MAGIC:#x}/{world}")
        self.rank, self.world = rank, world
        self._stop = threading.Event()
        # formhp-taktfix-1108: the bell (None = the host's board has none, or this switch is 0) -- stdlib ctypes only
        self.bell_addr: Optional[int] = None
        self.bell_posts = 0
        self.bell_fails = 0
        if bell_on() and len(self.mm) >= size + BELL_BYTES and struct.unpack("<Q", bytes(self.mm[size: size + 8]))[0] == BELL_MAGIC:
            self._bell_cell = C.c_char.from_buffer(self.mm, size + BELL_SEM_OFF)
            self.bell_addr = C.addressof(self._bell_cell)
            self._sem_post = C.CDLL("libc.so.6", use_errno=True).sem_post
            self._sem_post.argtypes = [C.c_void_p]
            self._sem_post.restype = C.c_int
        self._attach_end2(world)

    def _attach_end2(self, world: int) -> None:
        """A12.1: the END2 page behind the bell page (None = END2 is off in this process, named ONCE: ``end2_why``). Needs this process's switch ON,
        the module (the normal import), a file big enough and MAGIC / WORLD of the creator -- the host's board has the page only with its switch ON."""
        self.end2: Any = None
        self.end2_why = ""
        try:
            m = load_end2_lib()
            if not m.on():
                self.end2_why = f"{END2_ENV}=0 in this process"
            else:
                # END2 V3: ``probe`` says WHY there is no page (size / MAGIC / WORLD / VERSION page=X module=Y) -- never silent, never a foreign version
                probe = getattr(m.End2Page, "probe", None)
                if probe is not None:
                    self.end2, why = probe(self.mm, world)
                else:
                    self.end2, why = m.End2Page.attach(self.mm, world), ""
                if self.end2 is None:
                    self.end2_why = (f"the board has no usable END2 page: {why or 'no page'} (file {len(self.mm)} B, page at {m.page_offset(world)} + "
                                     f"{m.page_bytes(world)}; the host's {END2_ENV}=0 or an old host)")
        except Exception as exc:  # noqa: BLE001 -- named; the stage runs A11 (handshake pf2b_end2=0)
            self.end2, self.end2_why = None, f"formhp_pf2b_end2 not usable ({type(exc).__name__}: {exc})"
        if self.end2 is not None:
            log(f"FORMHP-PF2B-END2 ON board={self.path} world={world} page={load_end2_lib().page_offset(world)} (zwei Phasen: STOP-Wort nach Fence + "
                f"Unmap, FREE erst beim Quorum aller Schreiber; {END2_ENV}=0 = A11)")
        else:
            log(f"FORMHP-PF2B-END2 OFF board={self.path} world={world} why={self.end2_why}")

    def post_bell(self) -> bool:
        """formhp-taktfix-1108: wake the host's ack wait (call only after this process's ack flag LANDED). False = no bell / failed."""
        if self.bell_addr is None:
            return False
        if self._sem_post(C.c_void_p(self.bell_addr)) == 0:
            self.bell_posts += 1
            if self.bell_posts == 1:
                log(f"FORMHP-ACK-BELL PEER rank {self.rank} ON: every ack of a table record posts the board's bell after its flag landed (read-back of "
                    f"the flag word on the ack stream + synchronize, then sem_post); the host sleeps on it instead of polling the ack words every "
                    f"1 ms ({BELL_ENV}=0 = no post)")
            return True
        self.bell_fails += 1
        if self.bell_fails == 1:
            log(f"FORMHP-ACK-BELL PEER rank {self.rank} WARN: sem_post failed (errno {C.get_errno()}) -- the host's ack wait ends at a later post or "
                f"its deadline; fails counted")
        return False

    def _w(self, r: int, word: int) -> int:
        return (BOARD_HDR + BOARD_SLOT * r) // 8 + word

    def register(self) -> None:
        self.u[self._w(self.rank, 0)] = 0  # pid word 0: our pid lives in another pid namespace than the NF container
        # formhp-taktfix-1108: this process posts the bell after its acks -- the mark, or 0 (review B3: a re-register without the bell
        # never inherits the mark of an earlier process on this slot)
        self.u[self._w(self.rank, BELL_SLOT_WORD)] = BELL_SLOT_MARK if self.bell_addr is not None else 0
        if getattr(self, "end2", None) is not None:   # A12: this process's page and board rank, once (note_stop writes STOP[rank])
            # v100a12fix-1109 (planner rule): NO error_fn -- a failed END2 sets only the END2 side (FAILED(e) in the rank's verdict word, note_failed; DEAD is the host's alone); this
            # process's global board state (DetachBoard / PeerHealthMonitor / heartbeat) stays as it is, the peer serves the decode on
            load_end2_lib().register(self.end2, self.rank)
        self.set_state(STATE_BOOT, "V100 peer booting")
        self.beat()

    def beat(self) -> None:
        self.u[self._w(self.rank, 2)] = time.monotonic_ns()
        self.u[self._w(self.rank, 1)] = int(self.u[self._w(self.rank, 1)]) + 1

    def set_state(self, state: int, reason: str = "", code: int = 0) -> None:
        if reason:
            raw = reason.encode("utf-8", "replace")[:BOARD_REASON_LEN - 1]
            off = BOARD_HDR + BOARD_SLOT * self.rank + BOARD_REASON_OFF
            self.mm[off: off + BOARD_REASON_LEN] = raw + b"\0" * (BOARD_REASON_LEN - len(raw))
        self.u[self._w(self.rank, 4)] = int(code) & 0xFFFFFFFF
        self.u[self._w(self.rank, 5)] = time.monotonic_ns()
        if int(state) in (STATE_EXITED, STATE_ERROR):   # formhp-taktfix-1108 (review B3): a leaving process posts no more -- its mark goes
            self.u[self._w(self.rank, BELL_SLOT_WORD)] = 0
        self.u[self._w(self.rank, 3)] = int(state)

    def publish_vram(self, free_mib: int, swap_mib: int, stage_mib: int) -> int:
        _VRAM_STATE["seq"] = (int(_VRAM_STATE["seq"]) + 1) & 0xFF
        w = pack_vram(free_mib, swap_mib, stage_mib, _VRAM_STATE["seq"])
        self.u[self._w(self.rank, VRAM_WORD)] = w
        _VRAM_STATE["posts"] += 1
        return w

    def start_heartbeat(self, interval_s: float = 0.1) -> None:
        def run():
            n = 0
            while not self._stop.wait(interval_s):
                self.beat()
                n += 1
                fn = getattr(self, "vram_fn", None)
                if fn is None or n % VRAM_EVERY:
                    continue
                try:
                    with _VRAM_LOCK:
                        if _VRAM_STATE["capturing"]:
                            _VRAM_STATE["skipped_capture"] += 1
                            continue
                        free, swap = fn()
                    self.publish_vram(int(free), int(swap), int(_VRAM_STATE["stage_mib"]))
                except Exception as exc:  # noqa: BLE001 -- the heartbeat never dies of an instrument
                    _VRAM_STATE["fails"] += 1
                    if _VRAM_STATE["fails"] == 1:
                        log(f"FORMHP-VRAMHAUS V100 rank {self.rank} WARN: VRAM word not published ({type(exc).__name__}: {exc}); counted")
        threading.Thread(target=run, name=f"v100peer-beat-{self.rank}", daemon=True).start()

    def stop_heartbeat(self) -> None:
        self._stop.set()

    def host_stop_reason(self, host_rank: int, host_timeout_s: float) -> Optional[str]:
        if int(self.u[2]) != 0:
            return SHUTDOWN_REASON
        st = int(self.u[self._w(host_rank, 3)])
        if st in (STATE_EXITED, STATE_ERROR):
            off = BOARD_HDR + BOARD_SLOT * host_rank + BOARD_REASON_OFF
            why = bytes(self.mm[off: off + BOARD_REASON_LEN]).split(b"\0", 1)[0].decode("utf-8", "replace")
            return f"host state={STATE_NAME[st]} ({why or 'no reason'})"
        last = int(self.u[self._w(host_rank, 2)])
        if last and (time.monotonic_ns() - last) / 1e9 > host_timeout_s:
            return f"host heartbeat silent for {(time.monotonic_ns() - last) / 1e9:.1f} s (> {host_timeout_s:.0f} s)"
        return None


# =====================================================================================================================================
# the peer
# =====================================================================================================================================
def load_experts_lib():
    return importlib.import_module(MOE_PKG + ".formhp_v100_experts")


def load_rows_lib():
    """``formhp_peer_rows`` (the ROWS protocol: codes, yield, the release lender): the NORMAL import -- the V100 rank runs the same tree under the lean hull (S1), one
    module instance with the host's and the 3080's code."""
    return importlib.import_module("flliper.srt.formhp_peer_rows")


def load_roundclock_lib():
    """formhp-roundclock-1107 (B): FORMHP-PEER-ROUNDCLOCK (stdlib only, the same module the 3080 peers import)."""
    return importlib.import_module(MOE_PKG + ".formhp_peer_roundclock")


def load_fs_event_lib():
    """formhp-v100-t2events-1107: ``formhp_fs_event`` (stdlib only: inotify over ctypes + the event-latency instrument) -- the same module object the host imports."""
    return importlib.import_module(MOE_PKG + ".formhp_fs_event")


def load_vis_lib():
    """formhp-v100-visibility-1107: FORMHP-RDMA-VIS (stdlib + torch, the receiver's visibility step), the same module the host imports."""
    return importlib.import_module(MOE_PKG + ".formhp_rdma_vis")


#: v100-prefill-graph-1109: the kernel strand's python side of the piece wait / put_pf (formhp_peer_pfkern.py -- NEUTRAL name since pf3080-1110: the 3080 peers use the very
#: same file; stdlib + ctypes, the normal import; ABI). ``attach(lib, geometry)`` checks the library's ABI table; ``endpoint(...)`` builds the
#: piece endpoint.
def load_pfkern_lib():
    return importlib.import_module(MOE_PKG + ".formhp_peer_pfkern")


#: formhp-spinwait-1110 (E2'): the peers' memop wait (switch, named line, host-side release) -- ONE module for every card (the 3080 peers import it), the normal import
def load_peermemop_lib():
    return importlib.import_module(MOE_PKG + ".formhp_peer_memop")


#: formhp-pf3080-1110: the prefill PIECE pattern (``PrefillGraphs``) shared by every peer card -- the normal import (einecode S2: was a second instance by file path)
def load_pfpieces_lib():
    return importlib.import_module(MOE_PKG + ".formhp_peer_pfpieces")


_pfpieces = load_pfpieces_lib()


#: pf_state words the PYTHON side touches (ABI section 3; the kernel strand's FORMHP_PF_* defines are the source, a test pins them): PF_K and PF_RDY are
#: zeroed before every WINDOW (not every round) together with d_state[ABORT]
PF_STATE_WORDS, PF_K, PF_RDY = 48, 0, 3   # formhp-pfstueckzeit-1122: words 32..44 are the pieces' time sums (FORMHP_PF_T0)
#: the diagnostic words the peer READS (never writes): first error code, header re-read counters, finished pieces / windows (device side counts)
PF_ERR, PF_REREADS, PF_REREAD_OK, PF_PIECES, PF_WINDOWS = 4, 5, 6, 7, 8
#: PF_PREV_USE[slot] = word PF_PREV_USE0 + slot (bit 32 valid | use): the credit memory ACROSS windows. Python drops it when the previous window was not the
#: immediately previous round (review D2: the word ages while decode rounds go by and the serial compare tips over after 2^31 uses)
PF_PREV_USE0 = 10
#: pf_state[PF_NCHUNKS] = the C this peer enqueues for the window (0 = no check): chunk 0 of EVERY layer must announce it, else NCHUNKS_DRIFT (review D1)
PF_NCHUNKS = 9
#: formhp-spinwait-1110: the piece wait's phases + the FLUSH memop node + the CAN_FLUSH_REMOTE_WRITES probe are the shared formhp_peer_pfkern.py's
#: (PF_PHASES, phase_choice, can_flush_remote_writes, flush_memop, wait_piece) -- one code for every card, no copy here.
#: ABI: ep.base.deadline_ns must be at least the prefill deadline (a chunk gap is 0.7-1.8 s on the wire)
PF_MIN_DEADLINE_NS = 2_000_000_000


#: formhp-v100-t2events-1107: this process' event-latency instrument (FEATURE-EFFECT name=v100-events side=peer). None = the lib did not load.
_EVSTAT: Dict[str, Any] = {"stat": None, "lib": None}
#: the emergency brake of the peer's handshake wait (seconds): NOT the way the handshake is found -- that is the inotify event of the shm directory;
#: it covers a directory without inotify and a host that died between writing and replacing
HS_DEADLINE_S = 5.0


def ev_stat():
    """The peer's event-latency instrument: ``formhp_v100_events_effect`` (THE FEATURE-EFFECT of the tree, the host's own module; einecode S2: the EventStat
    twin is gone). Created on first use; None when ``formhp_fs_event`` (the inotify watch) cannot be loaded."""
    if _EVSTAT["stat"] is None and _EVSTAT["lib"] is None:
        try:
            _EVSTAT["lib"] = load_fs_event_lib()
            _EVSTAT["stat"] = importlib.import_module("flliper.srt.formhp_v100_events_effect")
        except Exception as exc:  # noqa: BLE001 -- the instrument only
            _EVSTAT["lib"] = False
            log(f"v100-events instrument unavailable ({type(exc).__name__}: {exc})")
    return _EVSTAT["stat"]


def ev_note(name: str, ms: float, every: int = 256) -> None:
    """Book one transition's event -> transition latency; the first four and every ``every``-th are written as the FEATURE-EFFECT line."""
    st = ev_stat()
    if st is None:
        return
    n = st.note(name, ms)
    if n <= 4 or n % every == 0:
        ln = st.line()
        if ln:
            log(ln.replace("name=v100-events", "name=v100-events side=peer"))


def ev_deadline(name: str, what: str) -> None:
    """The emergency brake found what the event should have: counted and named (the FEATURE-EFFECT line then says HARM)."""
    st = ev_stat()
    n = st.deadline(name) if st is not None else 0
    log(f"EVENT-DEADLINE {name} #{n}: {what} -- found by the deadline, not by its event (emergency brake)")
    ln = st.line() if st is not None else None
    if ln:
        log(ln.replace("name=v100-events", "name=v100-events side=peer"))


def load_ingest_lib(form: str = "fast"):
    """The swap ingest module of the kernel form: NVFP4 (fast / grouped: Marlin payload -> the 1Cat layout) or, for the RAW form (GGUF, int4: the
    arena holds the checkpoint's own blocks), formhp_arena_1cat_raw. Both expose payload_nbytes / the ingest class / V100IngestError."""
    return importlib.import_module(MOE_PKG + (".formhp_arena_1cat_raw" if form == "raw" else ".formhp_arena_1cat"))


class _RoundWaiter:
    """formhp-v100-t2events-1107 (Takt-Audit: the 100 us sleep of ``_wait_round``): ONE thread sleeps in ``cudaEventSynchronize`` on the round's
    blocking-sync event and then sets the round's ``threading.Event`` -- the V100's own waiter of the shape of formhp_peer_graph._RoundWaiter
    (formhp-peersleep-1027, the 3080 peers), which has no flush drain and no wake-up stamp (``box``), so it cannot serve here. No busy spin on purpose: the 3080 measurement was a spin holding one
    host core at 100 % and turning the CPU tier's 84 us door request into 441-592 us. The thread also drains the round instrument's samples
    (``V100Peer._rt_flush``) after it woke the driver, so the round path only appends a float."""

    def __init__(self, dev: Any, name: str, flush: Callable[[], None]):
        self._dev, self._flush = dev, flush
        self._q: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._th = threading.Thread(target=self._loop, name=name, daemon=True)
        self._th.start()

    def post(self, ev: Any, fin: threading.Event, failed: List[BaseException], box: List[int]) -> None:
        self._q.put((ev, fin, failed, box))

    def _loop(self) -> None:
        try:
            if self._dev is not None and getattr(self._dev, "type", "") == "cuda":
                torch.cuda.set_device(self._dev)   # the event's context is this thread's current one
        except BaseException:  # noqa: BLE001 -- a failing set_device surfaces at the first synchronize, on the round
            pass
        while True:
            item = self._q.get()
            if item is None:
                return
            ev, fin, failed, box = item
            try:   # review L1: the previous round's samples are booked BEFORE this round's wait (not between the wake-up and the next arm)
                self._flush()
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            try:
                ev.synchronize()   # blocking-sync event: the thread sleeps in the driver until the round's last kernel is done
            except BaseException as exc:  # noqa: BLE001 -- re-raised on the driver thread
                failed.append(exc)
            finally:
                box[0] = time.perf_counter_ns()
                fin.set()

    def close(self) -> None:
        self._q.put(None)


class _SwapJob:
    """One LAND / PREPARE of this tier on the swap thread: ``done`` set when finished, ``error`` the exception (raised by name at the
    next round boundary, PeerControl._finish_inflight)."""

    @property
    def nack_reason(self) -> Optional[str]:
        return self.nack

    @nack_reason.setter
    def nack_reason(self, v: Optional[str]) -> None:
        self.nack = v

    def __init__(self, kind: str, job: int, items: List[Tuple[int, int, int, int]]):
        self.kind, self.job, self.items = kind, int(job), items
        self.done = threading.Event()
        self.error: Optional[BaseException] = None
        self.ms = 0.0
        #: formhp-v100-t2events-1107: the swap thread acked this job itself at its completion (``_settle``); an error of that ack waits for the boundary
        self.acked = False
        self.ack_exc: Optional[BaseException] = None
        #: formhp-v100-room-1106 NACK: why this job was refused (None = served) and (layer, expert, capacity, held) of the refusal
        self.nack: Optional[str] = None
        self.nack_detail: Tuple[int, int, int, int] = (0, 0, 0, 0)
        #: formhp-einecode R3c: PeerControl's STAGE branch reads the refusal as ``nack_reason`` (the stage service's own word); one value, two names
        #: LAND: (layer, expert) already held here (a copy of an older, dropped job / a mirror copy) -- reused, not ingested again
        self.reuse: set = set()
        #: LAND: (layer, expert) this job ingested (released again when a later item of the same job is refused: all or nothing)
        self.landed: List[Tuple[int, int]] = []


# formhp-v100-lane-1107: ``payload_checksum`` = formhp_swap_cascade.payload_checksum_words (imported above; the lane's int64[2] over a Marlin payload read as int32 words).


class LaneStaging:
    """formhp-v100-lane-1107 (F10): the DOWN staging of the host's direct lane -- ``slots`` rows of ``stride`` bytes in THIS card's VRAM,
    pinned in BAR1 like the peer window (:class:`PeerWindow`): the 5090 writes payload, checksum, header into a row over BAR1 (no mailbox
    in host RAM), the swap thread ingests the payload from the row where it lies (VRAM-local). Row = [header int32 (job, layer, expert,
    valid) @0 | checksum 2 x int64 @16 | flag int32 @32 | Marlin payload @64]. The host never reads this window back (a GPU read of a V100 BAR1
    was NOT the Xid-13/31 of boot 230v5k -- that was a PLE-gather null pointer): the host fences its DOWN writes itself (PF1 route) and the
    end-to-end checksum below stays as an additional belt."""

    def __init__(self, lane: Dict[str, Any], bdf: str, shm_dir: str, dev: torch.device, win: Any = None):
        self.slots, self.stride, self.nb = int(lane["slots"]), int(lane["stride"]), int(lane["payload_bytes"])
        self.check = bool(lane.get("check", True))
        #: formhp-v100-formats-1107: the format THIS peer computes (set once the kernel selection is known); a row stamped with another id is
        #: refused by name (verify), 0 = not stamped = accepted (NVFP4, and the lane of before)
        self.fmt: Optional[str] = None
        self.win = win if win is not None else PeerWindow(lane["staging"], self.slots * self.stride, bdf, shm_dir, dev)
        self.t = self.win.t

    @property
    def reply(self) -> Dict[str, Any]:
        return dict(self.win.reply, slots=self.slots, stride=self.stride)

    def rows(self) -> torch.Tensor:
        return self.t[:self.slots * self.stride].view(self.slots, self.stride)

    def headers(self) -> np.ndarray:
        """int32 ``[slots, 16]``: the 64-byte header of every row (ONE D2H on the current stream): [0:4] (job, layer, expert, valid),
        [4:8] the two int64 checksum words, [8] the flag."""
        return self.rows()[:, :LANE_HDR].contiguous().view(torch.int32).reshape(self.slots, LANE_HDR // 4).cpu().numpy()

    def verify(self, j: int, hdrs: np.ndarray) -> Optional[str]:
        """None = the row's payload matches the checksum words in its header (or the host sent none and ``check`` is off); else why not."""
        if self.fmt is not None:   # a payload of another format is named, never ingested (the peer NACKs the record)
            fid = int(hdrs[j, LANE_FMT_OFF // 4])
            if fid not in (0, LANE_FORMAT_IDS[self.fmt]):
                other = next((k for k, v in LANE_FORMAT_IDS.items() if v == fid), fid)
                return f"slot {j}: stamped format {other!r}, this peer computes {self.fmt!r}"
        flag = int(hdrs[j, 8])
        if flag != 1:
            return None if not self.check else f"slot {j}: the header carries no checksum (flag {flag})"
        want = hdrs[j, 4:8].copy().view(np.int64).tolist()
        got = payload_checksum(self.rows()[j, LANE_HDR:LANE_HDR + self.nb]).cpu().tolist()
        return None if got == want else f"slot {j}: payload words {got} != header words {want}"


class LaneUp:
    """formhp-v100-lane-1107 (F10): the UP zone of the direct lane -- ``slots`` rows of ``stride`` bytes in the 5090's VRAM (a region the
    host holds as this V100), this card PUSHES its outgoing experts into it: payload, checksum words, flag, then ONE 4-byte fence READ from the
    same window (the row's header bytes, into a small local word, same stream: the non-posted read cannot pass the posted writes before it, the
    5090 has relaxed ordering on), and the header LAST (valid=1), each a copy on one stream, in this order."""

    def __init__(self, lane: Dict[str, Any], shm_dir: str, dev: torch.device, region: Any = None):
        self.slots, self.stride, self.nb = int(lane["slots"]), int(lane["stride"]), int(lane["payload_bytes"])
        self.reg = region if region is not None else HostRegion(lane["up"], shm_dir, dev)
        self.t = self.reg.t
        self.dev = dev
        self.fmt_id: Optional[int] = None   # formhp-v100-formats-1107: stamped at +40 of every pushed row (None = NVFP4: bytes as before)
        #: formhp-v100-up-1107: "ack" = the host lands UP experts from its own source; this card pushes the receipt only (header + format id)
        self.ack = str(lane.get("up_mode") or "") == "ack"
        self.fence_word = torch.zeros(4, dtype=torch.uint8, device=dev)
        self.fences = 0

    def _fence(self, off: int) -> None:
        self.fence_word.copy_(self.t[off:off + 4])
        self.fences += 1

    def _put(self, off: int, x: torch.Tensor) -> None:
        self.t[off:off + x.numel()].copy_(x)

    def push_ack(self, j: int, job: int, layer: int, expert: int, put: Optional[Callable] = None, fence: Optional[Callable] = None) -> int:
        """formhp-v100-up-1107: the UP row of a raw-format PREPARE: no payload (the host has the weights), the format id, a fence read, the header
        (job, layer, expert, valid) LAST -- the receipt that this card released the slot. -> 0 payload bytes."""
        if not 0 <= j < self.slots:
            raise V100PeerError(f"lane UP slot {j} outside 0..{self.slots - 1}")
        put = put or self._put
        fence = fence or self._fence
        b = j * self.stride
        put(b, torch.zeros(16, dtype=torch.uint8, device=self.dev))
        if self.fmt_id is not None:
            put(b + LANE_FMT_OFF, torch.tensor([int(self.fmt_id)], dtype=torch.int32, device=self.dev).view(torch.uint8))
        fence(b)
        put(b, torch.tensor([int(job), int(layer), int(expert), 1], dtype=torch.int32, device=self.dev).view(torch.uint8))
        return 0

    def push(self, j: int, job: int, layer: int, expert: int, payload: torch.Tensor, put: Optional[Callable] = None,
             fence: Optional[Callable] = None) -> int:
        if not 0 <= j < self.slots:
            raise V100PeerError(f"lane UP slot {j} outside 0..{self.slots - 1}")
        put = put or self._put
        fence = fence or self._fence
        b = j * self.stride
        put(b, torch.zeros(16, dtype=torch.uint8, device=self.dev))  # valid = 0 first: a half-written row is never taken
        put(b + LANE_HDR, payload.reshape(-1).view(torch.uint8))
        ck = payload_checksum(payload).view(torch.uint8)
        put(b + LANE_CK_OFF, ck)
        put(b + LANE_CK_FLAG, torch.tensor([1], dtype=torch.int32, device=self.dev).view(torch.uint8))
        if self.fmt_id is not None:
            put(b + LANE_FMT_OFF, torch.tensor([int(self.fmt_id)], dtype=torch.int32, device=self.dev).view(torch.uint8))
        fence(b)  # the 4-byte read of the same window (header bytes) behind the posted writes, before the header
        put(b, torch.tensor([int(job), int(layer), int(expert), 1], dtype=torch.int32, device=self.dev).view(torch.uint8))  # valid LAST
        return self.nb


class LaneBar:
    """formhp-einecode-s5a-1110: the V100's lane as ``PeerSwapData`` sees a card's lane (``mailbox.bar``: the peer side of ``SwapBar1Lanes``) -- the DOWN staging in THIS
    card's VRAM (:class:`LaneStaging`) and the UP zone in the 5090's (:class:`LaneUp`). The transport stays here (the visibility flush, the one re-look, the
    checksum belt); the LAND / PREPARE logic is PeerSwapData's, the rows go through ``OneCatArenaIO``. ``direct`` / ``up_put`` None: this lane has no direct
    arena lane and no posted UP push of the 3080 kind."""

    direct = False
    up_put = None

    def __init__(self, peer: Any, staging: "LaneStaging", up: "LaneUp"):
        self.peer, self.st, self.up = peer, staging, up
        self._hdrs: Optional[np.ndarray] = None

    @property
    def ack(self) -> bool:
        """The host lands UP experts from its own source (``up_mode`` ack): PREPARE pushes the receipt only."""
        return bool(self.up.ack)

    def _read(self, path: str) -> np.ndarray:
        v = self.peer.vis
        if v is not None:
            v.flush(path)   # formhp-v100-visibility-1107: the receiver's step after the record that announced bytes the 5090 wrote into this card's BAR1
        self._hdrs = self.st.headers()
        return self._hdrs

    def _where(self, job: int, h: np.ndarray) -> Dict[Tuple[int, int], int]:
        return {(int(h[j, 1]), int(h[j, 2])): j for j in range(self.st.slots) if int(h[j, 3]) == 1 and int(h[j, 0]) == int(job)}

    def index(self, seat: int, direction: int, job: int) -> Dict[Tuple[int, int], int]:
        return self._where(job, self._read("lane-down"))

    def reindex(self, seat: int, direction: int, job: int, want: Tuple[int, int, int]) -> Dict[Tuple[int, int], int]:
        """ONE look again behind a flush before a header that is not the announced one is refused (a header that had not yet become visible is the visibility
        case, not a protocol case); a row that is the right one the second time is counted. Notbremse (rereads off): the old straight NACK."""
        v = self.peer.vis
        where = self._where(job, self._read("lane-down-hdr-reread")) if (v is not None and v.rereads_on) else self._where(job, self._hdrs)
        ok = where.get((want[0], want[1])) == want[2]
        if v is not None and v.rereads_on:
            v.note_reread("lane-down-hdr", ok, ctx=f"job {job} slot {want[2]}", on_ok="record served", on_bad="NACK")
        if not ok:   # review A6: a lane row that is not the one the record names is a REFUSAL (NACK, the peer serves on), never a dead peer
            self.peer.stats["swap"]["lane_checksum_nacks"] = self.peer.stats["swap"].get("lane_checksum_nacks", 0) + 1
        return where

    def rows(self, seat: int, direction: int, k0: int, n: int) -> torch.Tensor:
        return self.st.rows()[k0:k0 + n]

    def verify_row(self, k: int) -> Optional[str]:
        """None = the row carries the payload its header checksum announces; else why not, AFTER one re-read behind a flush (the host fences its own DOWN
        writes; this is the additional belt)."""
        p = self.peer
        bad = self.st.verify(k, self._hdrs if self._hdrs is not None else self._read("lane-down"))
        if bad is None:
            return None
        p.swap_stream.synchronize()   # the event, not a timer: everything queued is done, then one more read
        bad2 = self.st.verify(k, self._read("lane-down-reread"))
        if p.vis is not None:
            p.vis.note_reread("lane-down", bad2 is None, ctx=f"rank {p.rank} seat {p.seat} slot {k}", on_ok="record served", on_bad="NACK")
        if bad2:
            p.stats["swap"]["lane_checksum_nacks"] = p.stats["swap"].get("lane_checksum_nacks", 0) + 1
        return bad2

    def push(self, k: int, job: int, layer: int, expert: int, payload: torch.Tensor) -> int:
        return self.up.push(k, job, layer, expert, payload)

    def push_ack(self, k: int, job: int, layer: int, expert: int) -> int:
        return self.up.push_ack(k, job, layer, expert)


# =====================================================================================================================================
# v100-prefill-graph-1109 (the V100 run under CUDA graphs, never eager): the PREFILL PASS as graph pieces.
# Design. One PIECE = the graph of ONE (layer, bucket B): piece wait -> expert pass at the fixed width B ->
# put_pf. Python enqueues all layers x chunks of a window in ONE go (48 * C replays, the device spins gate the order); the rounds do not hang on
# Python. The ladder and the bucket choice are formhp_rows' own functions (imported, einecode S2 -- no copy); the wrappers below only turn their ValueError into the
# peer's named error.
# =====================================================================================================================================
PFGRAPH_MARK = "FORMHP-V100-PFGRAPH"


def prefill_ladder(max_decode_rows: int, sub_chunk_rows: int) -> Tuple[int, ...]:
    """``formhp_rows.prefill_ladder`` (the shared function; a ValueError becomes the peer's named error)."""
    try:
        return tuple(_rows.prefill_ladder(max_decode_rows, sub_chunk_rows))
    except ValueError as exc:
        raise V100PeerError(str(exc)) from exc


def prefill_bucket_for(ladder: Sequence[int], dense_rows: int, n_chunks: int) -> int:
    """``formhp_rows.prefill_bucket_for`` (ceil; several chunks -> S; a chunk over S is a protocol break, named) -- the shared function; a ValueError becomes the peer's error."""
    try:
        return int(_rows.prefill_bucket_for(ladder, dense_rows, n_chunks))
    except ValueError as exc:
        raise V100PeerError(str(exc)) from exc


def split_prefill_header(word: int) -> Tuple[int, int, bool]:
    """Header word 3 of a prefill request -> (dense rows, rows in the slot, compact): the shared pattern module's function (formhp-pf3080-1110: one copy for
    every card). Compact (formhp-pfcompact-1106): bit 31 | dense << 16 | n (n <= dense hit rows follow); full: the word is the row count."""
    return _pfpieces.split_prefill_header(word)


def window_order(layers: int, n_chunks: int) -> List[Tuple[int, int]]:
    """The (layer, chunk) order the host sends a window in and the pieces are enqueued in: layer-major, chunk-minor (48 * C entries) -- the shared function."""
    return _pfpieces.window_order(layers, n_chunks)


class PrefillGraphs(_pfpieces.PrefillGraphs):
    """The captured prefill pieces of one V100 peer. The class is the ONE shared pattern of every peer card (formhp_peer_pfpieces.py, the normal
    import like the kernel binding; formhp-pf3080-1110: the 3080 peers use the same class). This subclass only supplies what is the V100's: its bucket choice (formhp_rows'
    functions, imported -- no copy; a ValueError becomes the peer's error), the V100 error type, the mark ``FORMHP-V100-PFGRAPH`` and the effect name ``v100-pf-graph``."""

    NO_SUBSTITUTE = "NONE (join refused)"
    NO_LARGER_NOTE = "no larger one = the join is refused by name (join_refusal), never eager"

    def __init__(self, layers: int, ladder: Sequence[int], sub_chunk_rows: int, *, rank: int = 0, emit: Callable[[str], None] = print):
        super().__init__(layers, ladder, sub_chunk_rows, bucket_for=prefill_bucket_for, rank=rank, emit=emit, error=V100PeerError, mark=PFGRAPH_MARK,
                         effect_name="v100-pf-graph")


class _QuietWindow:
    """pf2b-v100stage-1109 H3: one quiet window of the round edge (V100Peer.request_quiet). Enter = queued + the armed idle wait released
    softly + wait for the grant; exit = the round thread may arm again."""

    GRANT_S = 120.0

    def __init__(self, peer: Any, reason: str):
        self.peer, self.reason = peer, str(reason)
        self.ok, self.done = threading.Event(), threading.Event()
        self.t_req = time.perf_counter()

    def __enter__(self) -> "_QuietWindow":
        self.t_req = time.perf_counter()
        self.peer._quiet_q.put(self)
        self.peer._release_idle_for_quiet()
        if not self.ok.wait(self.GRANT_S):
            self.done.set()
            raise V100PeerError(f"quiet window {self.reason!r}: not granted within {self.GRANT_S:.0f} s (the round thread never reached its edge)")
        return self

    def __exit__(self, *exc) -> bool:
        self.done.set()
        return False


class V100Peer:
    mb_ckpt: bool = False   # formhp-v100-up-1107: mailbox halves are header-only (swap.mb_mode 'ckpt', see __init__)
    raw_fmt: bool = False   # int4 / FP8 / MXFP4: the V100 payload is not the host codec's
    #: experts per layer of the checkpoint (set from the kernel selection in __init__; 512 = the v1 handshake's Qwen3.8-Flash-Next)
    n_experts: int = 512
    # formhp-ackevent-1107 (review R1): the idle armed wait of the round in progress -- (want, seq0) while _wait_round runs, else None -- and the
    # lock that orders every writer of the mirror word (words_np[0]) against it: the swap thread's completion (a finished LAND / PREPARE releases the
    # idle spin by EVENT), the stop / gone words of the tick. One peer per process: class level (a test peer built without __init__ has them too).
    _idle_lk = threading.Lock()
    _t_done_prev = 0.0   # formhp-v100-t2events-1107: perf_counter of the previous round's end (the re-arm gap instrument)
    _settle_lk = threading.Lock()   # formhp-v100-t2events-1107: one ack of a finished swap job (swap thread or boundary, whoever is first)
    _idle_ctx: Optional[Tuple[int, int]] = None
    _ev_last_exit_want: Optional[int] = None
    _ev_suppress_want: Optional[int] = None
    #: formhp-v100-visibility-1107: the receiver's visibility step of THIS card (formhp_rdma_vis.RdmaVis); None = a test peer without one
    vis: Any = None

    def __init__(self, hs: Dict[str, Any], shm_dir: str, bdf: str, *, model_dir: Optional[str] = None):
        self.v = v = validate_handshake(hs)
        self.shm_dir, self.bdf = shm_dir, bdf
        self.g: Geometry = v["geometry"]
        self.rank, self.seat, self.tier, self.prefill = v["rank"], v["seat"], v["tier"], v["prefill"]
        #: S5d PREFILL MIRROR: further tiers this seat computes in prefill windows (their experts are loaded too); () = none
        self.pf_tiers = tuple(v.get("prefill_tiers", ()))
        #: formhp-pfcompact-1106 FORMHP-PFCOMPACT: prefill requests carry only this seat's hit rows (formhp_prefill_compact header word)
        self.pf_compact = v.get("prefill_rows", "full") == "compact"
        self.g2l_pf = None
        self.g2l_pass = None
        self.cb = v["counter_base"]
        self.ctl = v["control"]
        self.reply: Dict[str, Any] = {"schema": REPLY_SCHEMA, "version": SCHEMA_VERSION, "boot_id": v["boot_id"], "rank": self.rank,
                                      "seat": self.seat, "tier": self.tier, "state": "boot", "error": None, "pid_host_ns": os.getpid(),
                                      "bdf": bdf, "fingerprint": {"layout": v["layout_fp"], "tier_map": v["tier_fp"]}}
        self.board = Board(map_path(v["board"]["path"], shm_dir), v["board"]["world"], self.rank)
        self.board.register()
        self.board.start_heartbeat()
        # device by BDF (under nvv only the V100s are visible)
        # ONE CARD PER RANK (boot E4b 13.11.: rank 3 held a 308 MiB context on the card of rank 4 beside its own 13602 MiB): a process that sees more than its card puts a context on
        # device 0 -- the DEFAULT device of the first torch.cuda call and of every thread that sets none -- which is another rank's card. device_count() creates no context, so the
        # rank refuses BEFORE it touches anything (v100_init.sh and foreign_rank.child_env hand every rank CUDA_VISIBLE_DEVICES = the UUID of its card). FLLIPER_V100_ONECARD=0: named warning only.
        _n_vis = torch.cuda.device_count()
        _why = onecard_violation(_n_vis, os.environ.get("CUDA_VISIBLE_DEVICES"))
        if _why:
            if onecard_strict():
                raise V100PeerError(_why)
            log(f"V100-ONECARD WARN: {_why}")
        idx = None
        for i in range(_n_vis):
            pb = getattr(torch.cuda.get_device_properties(i), "pci_bus_id", None)
            if pb is not None and int(bdf.split(":")[1], 16) == int(pb):
                idx = i
        if idx is None:
            raise V100PeerError(f"no CUDA device with bus {bdf} (visible: {torch.cuda.device_count()})")
        self.dev = torch.device("cuda", idx)
        torch.cuda.set_device(self.dev)
        torch.zeros(1, device=self.dev)
        # formhp-v100vramconst2-1110: the CUDA context, MEASURED at the first touch (nothing else allocated yet): driver total - free - torch's own bytes. The
        # peer window and the lane staging are created after it; the experts' init measures the whole resident sum (context + window + lane) for its plan.
        _cf, _ct = torch.cuda.mem_get_info(self.dev)
        self.ctx_bytes = max(0, int(_ct) - int(_cf) - int(torch.cuda.memory_reserved(self.dev)))
        log(f"V100-CTX rank {self.rank}: CUDA context {self.ctx_bytes >> 20} MiB (driver total {int(_ct) >> 20} - free {int(_cf) >> 20} MiB - torch's "
            f"{torch.cuda.memory_reserved(self.dev) >> 20} MiB at the first touch; source torch.cuda.mem_get_info)")
        self.stream = torch.cuda.Stream(self.dev)
        # formhp-v100-visibility-1107: the card's own GPUDirect-RDMA facts (WritesOrdering / FlushWritesOptions -- first MEASURED value of this
        # card, in the peer log and the reply) and the visibility step of the eager receivers
        try:
            self.vis = load_vis_lib().RdmaVis(idx, label=f"V100 {bdf}", log=log)
            log(self.vis.on_line())
        except Exception as exc:  # noqa: BLE001 -- the step is an addition: a missing / broken file must not kill the peer
            self.vis = None
            log(f"FORMHP-RDMA-VIS OFF (module not usable: {type(exc).__name__}: {exc}) -- the swap lane keeps its checksum + the old re-read, the "
                "eager round its header check")
        # windows
        self.win = PeerWindow(v["peer_window"], self.g.window_bytes, bdf, shm_dir, self.dev)
        self.host = HostRegion(v["host_window"], shm_dir, self.dev)
        self._init_window()
        # formhp-v100-lane-1107 (F10): the direct lane -- the DOWN staging pinned in this card's BAR1 and the UP zone mapped (the 5090's
        # region): both BEFORE the pinned reply, which carries the staging's BAR1 offset (``swap_lane``) for the host's mapping
        sw0 = v.get("swap")
        self.lane: Optional[LaneStaging] = None
        self.lane_up: Optional[LaneUp] = None
        if sw0 and sw0.get("lane"):
            self._build_lane(sw0, bdf, shm_dir)
        if self.lane is not None:
            self.reply["swap_lane"] = self.lane.reply
            log(f"FORMHP-V100-LANE ON rank {self.rank} seat {self.seat}: staging {self.lane.win.kind} slots={self.lane.slots} "
                f"stride={self.lane.stride} B ({self.lane.slots * self.lane.stride / 2**20:.1f} MiB) up={self.lane_up.reg.desc}; DOWN host->V100 "
                "by BAR1 write, UP V100->host by push with a fence read before the header; checksum as an extra belt" + ("" if sw0["kind"] == "lane" else
                "; mailbox kept for the CPU-tier halves"))
        self.reply["vis"] = self.vis.snapshot() if self.vis is not None else {"can_flush": False, "why_off": "module not usable"}
        self.reply.update(state="pinned", peer_window=self.win.reply, probe={"offset": self.win.probe_off, "hex": self.win.probe.hex()})
        write_json_atomic(reply_path(shm_dir, self.rank), dict(self.reply, t_ns=time.time_ns()))
        log(f"rank {self.rank} seat {self.seat} tier {self.tier} on {bdf} ({self.dev}): window {self.win.reply}, host window "
            f"{self.host.desc}, prefill={self.prefill}")
        # experts
        X = load_experts_lib()
        self.X = X
        sw = v.get("swap")
        # formhp-v100-generic-1106: geometry + format from THIS checkpoint, kernel form by formhp_v100_forms; the host planned with the
        # same module -- any difference (another checkpoint, another switch) is refused by name before a byte is loaded
        mdir = model_dir or map_path(v["model_dir"], shm_dir)
        F = load_forms_lib()
        try:
            self.sel = F.select_for_checkpoint(mdir)
        except F.V100FormRefused as exc:
            raise V100PeerError(f"rank {self.rank}: {exc}") from exc
        sg = self.sel.geometry
        if (sg.hidden, sg.top_k) != (self.g.hidden_size, self.g.top_k) or sg.n_layers < self.g.layers_per_round:
            raise V100PeerError(f"rank {self.rank}: checkpoint {mdir} has hidden {sg.hidden} top_k {sg.top_k} layers {sg.n_layers}, the "
                                f"host's geometry hidden {self.g.hidden_size} top_k {self.g.top_k} layers {self.g.layers_per_round}")
        mine = self.sel.handshake()
        if mine != v["kernel"]:
            raise V100PeerError(f"rank {self.rank}: the host planned kernel {v['kernel']}, this peer selects {mine} for {mdir} "
                                f"({F.ACT_ENV} / {F.FORM_ENV} differ between host and peer?)")
        log(self.sel.on_line("peer", rank=self.rank, seat=self.seat, bdf=bdf))
        if self.lane is not None:   # formhp-v100-formats-1107: the format id the lane checks / stamps (NVFP4: no stamp, ids of other formats refused)
            self.lane.fmt = self.sel.format
            self.lane_up.fmt_id = None if self.sel.format == "nvfp4" else LANE_FORMAT_IDS[self.sel.format]
        self.reply["kernel"] = mine
        # v100-prefill-graph-1109: a prefill=False seat never gets a prefill window: no static piece buffers there (33 MiB, fast form only)
        lib_kw = {"prefill_graph": False} if (not self.prefill and self.sel.format == "nvfp4" and self.sel.form == "fast") else {}
        if self.sel.format == "nvfp4" and self.sel.form == "fast" and v.get("prefill_buckets"):
            lib_kw["prefill_ladder"] = tuple(int(b) for b in v["prefill_buckets"])   # formhp-v100vramconst2-1110: the plan's prefill pool counts THESE rungs
        self.lib = X.make_experts(mdir, v["experts"], self.dev, selection=self.sel, log=lambda s: log(s),
                                  spare=(sw["spare_per_layer"] if sw else 0), **lib_kw,
                                  decode_ladder=sorted(int(b) for b in v["buckets"]))   # formhp-v100eager-1109 (b1): DecodeWork ONLY on the rungs
        self.n_experts = int(sg.n_experts)
        # formhp-v100-1106 S7: the swap data plane (LAND = mailbox DOWN slot -> formhp_arena_1cat into a free local slot, PREPARE =
        # export -> mailbox UP slot, COMMIT = g2l from the slot table + the tier map, release of the experts that left)
        self.ing = None
        self.mb: Optional[Any] = None   # the shared formhp_swap_cascade.SwapMailbox over the mapped shm file (self.mb_reg: the registration)
        self._inflight: Optional[Tuple[int, bytes, _SwapJob]] = None
        self.data: Optional[PeerSwapData] = None   # the 3080's LAND / PREPARE / COMMIT data plane over THIS card's arena (arena_io), built behind the tier map
        #: formhp-v100-room-1106: (layer, expert) -> the cascade job whose LAND put the copy here, until a COMMIT makes it this tier's (or it
        #: is released). A copy of a job that never committed (dropped by the host: NACK of another seat, a KV grow, stale) is an ORPHAN once a
        #: record of a LATER cascade job arrives -- released then, so the free local slots stay equal to the host's spares of this tier
        self._landed_by: Dict[Tuple[int, int], int] = {}
        if sw:
            self.G = load_ingest_lib("fast" if self.sel.format == "nvfp4" else "raw")
            got = self.G.payload_nbytes(self.sel, mdir)
            #: formhp-v100-up-1107: int4 / FP8 / MXFP4 move NO bytes over the mailbox (the weights are read-only and on both sides: a LAND takes the
            #: expert from this card's own checkpoint, a PREPARE is the header only) -- the mailbox slot is the host codec's, whatever its size
            self.raw_fmt = self.sel.format in ("int4", "fp8", "mxfp4")
            #: header-only mailbox halves ONLY when the host says it fills the UP payloads itself (swap.mb_mode 'ckpt'), never by the format alone: a
            #: raw-format seat without the flag refuses its mailbox halves by name (the slot size is the host codec's, not this format's)
            self.mb_ckpt = self.raw_fmt and sw.get("mb_mode") == "ckpt"
            lane_pb = int(sw["lane"]["payload_bytes"]) if sw.get("lane") else None
            want = lane_pb if (self.raw_fmt and lane_pb is not None) else sw["payload_bytes"]
            if (not self.raw_fmt or lane_pb is not None) and got != want:
                raise V100PeerError(f"swap: the host's payload is {want} B, this peer's {self.sel.format} payload layout "
                                    f"({self.G.__name__}) {got} B")
            self.ing = (self.G.V100Ingest if self.sel.format == "nvfp4" else self.G.V100RawIngest)(self.lib, log=lambda s: log(s))
            self.ing.warm()
            # formhp-einecode-s5a-1110 (E): the mailbox is the 3080's own class over the mapped file (CPU tensor of the registered mapping; the slot size is
            # the host codec's: a placeholder codec of the same byte size carries it); lane-only = no mailbox
            self.mb = self.mb_reg = None
            _codec_ = MarlinPayloadCodec({"payload": ((int(sw["payload_bytes"]) - MB_HDR_BYTES,), torch.uint8)})
            if sw["kind"] != "shm":   # lane only: a mailbox without slots (every mailbox cell is refused by name, the lane carries the halves)
                self.mb = SwapMailbox(torch.zeros(0, dtype=torch.uint8), _codec_, 0, n_seats=1)
            else:
                self.mb_reg = HostRegion({"kind": "shm", "path": sw["path"], "size": sw["size"]}, shm_dir, self.dev)
                self.mb = SwapMailbox(torch.frombuffer(self.mb_reg.mm, dtype=torch.uint8), _codec_, int(sw["slots"]),
                                      n_seats=int(sw["n_seats"]), path=sw["path"], pinned=True)
                if self.mb.stride != int(sw["stride"]):
                    raise V100PeerError(f"swap mailbox: the host's slot stride is {sw['stride']} B, the shared layout gives {self.mb.stride} B")
            self.mb_seat = int(sw["seat"])
            # its OWN stream, created by the driver: torch.cuda.Stream() hands out a pool of 32 round robin (the 33rd "new" stream
            # is an old one), and a swap stream that aliased the round stream would queue every LAND / PREPARE behind the idle armed
            # wait -- a deadlock while the host waits for the ack
            hs_ = C.c_void_p()
            ck(cu().cuStreamCreate(C.byref(hs_), 1), "cuStreamCreate(CU_STREAM_NON_BLOCKING) for the swap stream")
            self.swap_stream = torch.cuda.ExternalStream(int(hs_.value), device=self.dev)
            if self.swap_stream.cuda_stream == self.stream.cuda_stream:
                raise V100PeerError("swap stream aliases the round stream")
            self.swap_buf = torch.empty(got if self.raw_fmt else sw["payload_bytes"], dtype=torch.uint8, device=self.dev)
            self.swap_buf_up = torch.empty_like(self.swap_buf)
            # before serving: the dry LAND + PREPARE (bit-exact round trip; loads every kernel of the swap path -- CUDA lazy loading
            # would otherwise stall a swap job's first launch behind the idle armed wait, see V100Ingest.selftest)
            self.ing.selftest(buf_down=self.swap_buf, buf_up=self.swap_buf_up, stream=self.swap_stream)
            log(f"swaps ON: " + (f"mailbox {self.mb_reg.desc} seat {sw['seat']}/{sw['n_seats']} slots {sw['slots']}" if self.mb_reg is not None
                else f"lane only (no mailbox) seat {sw['seat']}") + f", spare {sw['spare_per_layer']} "
                f"per layer")
        self._build_lend()   # v100lend-peer-1110: the release lender (ROWS LEND / RETURN) over the VMM arena; ``lend_geometry`` rides the Join answer
        self.tier_of, self.slot_of, self.cpu_row = v["tier_of"].copy(), v["slot_of"].copy(), v["cpu_row"].copy()
        # formhp-einecode R3a: the tier map as the 3080's control end reads it -- ONE memory with the three numpy tables above (a view, no copy); PeerSwapData's map and,
        # from R3c on, PeerControl's map. ALWAYS built (a seat without a swap lane has the map and the digest too)
        self.tier_map = V100TierMapView(self.tier_of, self.slot_of, self.cpu_row)
        if self.ing is not None:
            # formhp-einecode-s5a-1110: the V100 runs the SAME data plane as a 3080 -- PeerSwapData (LAND / PREPARE / COMMIT, the host names the slot, header identity, the
            # NACK on a refusal) over this card's arena behind the card profile's hook; the tier map it checks against is a view of the peer's own arrays (one memory)
            if self.lane is not None:
                self.mb.bar = LaneBar(self, self.lane, self.lane_up)
            _prof = _CP.current(self.dev)
            _mode = ("ckpt" if self.mb_ckpt else "refuse") if self.raw_fmt else "payload"
            self.arena_io = _prof.arena_io(ingest=self.ing, stream=self.swap_stream, mb_mode=_mode, fmt=self.sel.format, buf_down=self.swap_buf,
                                           buf_up=self.swap_buf_up, errors=(self.G.V100IngestError,))
            self.data = PeerSwapData(self.mb, types.SimpleNamespace(blocks={}), self.tier, self.mb_seat, self.tier_map, arena_io=self.arena_io,
                                     on_done=self._swap_done)
            self._wire_arena_free_hook()
            log(f"FORMHP-SWAP PATH shared rank={self.rank} seat={self.seat} arena={type(self.arena_io).__name__} profile={_prof.name} mb_mode={_mode} "
                f"lane={'on' if self.lane is not None else 'off'} (PeerSwapData: the 3080's LAND / PREPARE / COMMIT; the host names the slot, a PAIR job lands in a free row)")
        with torch.cuda.stream(self.stream):   # v100-g2l-race-1109: the init g2l is ordered on the round stream, before its first replay
            self._sync_g2l(range(self.g.layers_per_round))
        # kernels, buffers, graphs
        self.K = PeerKernels()
        self.ep = self._endpoint()
        # formhp-roundclock-1107 (B): FORMHP-PEER-ROUNDCLOCK -- the peer kernels' %globaltimer trace (the slots FORMHP-PEERGRAPH reads on
        # the 3080s) wired BEFORE the capture (a by-value kernel parameter), read on every TRACE_EVERY-th round; host clock every round
        self._round_split, self._split_prev_on = None, False   # FORMHP-V100-ROUND: round times split by 'a seat pass runs' (formhp_peer_roundclock.PassSplit)
        self.rclk = None
        self.trace = self.h_trace = None
        try:
            RC = load_roundclock_lib()
            self._round_split = RC.PassSplit()
            self.rclk = RC.from_env(rank=self.rank, seat=self.seat, kind=RC.card_kind(torch.cuda.get_device_name(self.dev)),
                                    kernel=f"{self.sel.format}-{self.sel.kernel_label()}-act_{self.sel.act}", layers=self.g.layers_per_round,
                                    emit=log)
            if self.rclk is not None:
                # formhp-v100-formats-1107 (§3b): the Nutzenmass = this card's expert pass per round against the HBM floor of the bytes it must read
                try:
                    F_ = load_forms_lib()
                    held = sum(len(v) for v in v["experts"].values()) / max(1, len(v["experts"]))
                    self.rclk.physics_fn = lambda rows, F_=F_, held=held: F_.physics_floor_ms(
                        self.sel, mdir, held, int(rows), self.g.layers_per_round)
                    self.rclk.physics_src = "hbm_floor_%sGBs_%s_%s_uniform_routing" % (
                        os.environ.get(F_.BW_ENV) or int(F_.V100_HBM2_GBS), self.sel.format, self.sel.act)
                except Exception as exc:  # noqa: BLE001
                    log(f"V100-KERNEL physics floor not armed ({type(exc).__name__}: {exc}) -- FEATURE-EFFECT without target")
                # formhp-v100-launches-1107: kernel starts per layer + us per layer (compute_ms / layers) with the target on the FE line
                if getattr(self.lib, "launch_starts", None) is not None:
                    self.rclk.starts_fn = self.lib.launch_starts
                    self.rclk.us_target = getattr(self.lib, "launch_target_us", "-")
                    self.rclk.ref_us_fn = getattr(self.lib, "launch_ref_us", None)   # the MEASURED us per layer (V100 07.11. 14:52) beside the live one
                self.rclk.cardload_card = "peer%d" % (self.seat + 1)   # tuisignal-1109: the window also writes FORMHP-CARDLOAD card=peer3/peer4 (busy_pct)
                self.trace = torch.zeros((self.g.layers_per_round, RC.TRACE_STRIDE), dtype=torch.int64, device=self.dev)
                self.h_trace = torch.zeros_like(self.trace, device="cpu").pin_memory()
                self.ep.trace = self.trace.data_ptr()
                log(self.rclk.on_line("V100 serve loop: graph replay -> event; trace slots wired into the round graphs"))
            else:
                log(f"{RC.MARK} OFF ({RC.ENV}=0)")
        except Exception as exc:  # noqa: BLE001 -- an instrument never stops the peer
            self.rclk, self.trace, self.h_trace = None, None, None
            self.ep.trace = None
            log(f"FORMHP-PEER-ROUNDCLOCK not armed ({type(exc).__name__}: {exc}) -- the peer serves without it")
        R = max(v["buckets"])
        self.h_buf = torch.zeros(R, self.g.hidden_size, dtype=torch.bfloat16, device=self.dev)
        self.ids_buf = torch.zeros(R, self.g.top_k, dtype=torch.int32, device=self.dev)
        self.w_buf = torch.zeros(R, self.g.top_k, dtype=torch.float32, device=self.dev)
        self.d_state = torch.zeros(16, dtype=torch.int64, device=self.dev)
        self.h_state = torch.zeros(16, dtype=torch.int64).pin_memory()
        self.hs_np = self.h_state.numpy()
        self.words = torch.zeros(4, dtype=torch.int64).pin_memory()  # [mirror, started, -, -] mapped host words
        # formhp-spinwait-1110: every store into the mirror word (soft release, ctrl, stop, peer gone, guard) also lets go a pending memop wait node
        # (HookedWords -> PeerWaitRelease); the release is created in _capture once the library is known
        self.words_np = load_peermemop_lib().HookedWords(self.words.numpy(), None)
        self.memop_release = None
        self.memop_on, self.memop_why = False, "not decided"
        self.arm = torch.zeros(4, dtype=torch.int64, device=self.dev)
        self.arm_h = torch.zeros(4, dtype=torch.int64).pin_memory()
        self.n_applied = 0
        # formhp-einecode R3c: the control records are applied by PeerControl (default; FLLIPER_FORMHP_V100_PEERCONTROL=0 = this seat's own path). Its ANSWER travels on a stream of its own,
        # created here before serving (a pool stream could alias the round stream, as the swap stream's comment says): never behind the armed round.
        self.control = None
        if os.environ.get("FLLIPER_FORMHP_V100_PEERCONTROL", "1") not in ("0", "false", "False", "off"):
            hs_ack = C.c_void_p()
            ck(cu().cuStreamCreate(C.byref(hs_ack), 1), "cuStreamCreate(CU_STREAM_NON_BLOCKING) for the control ack stream")
            self.ack_stream = torch.cuda.ExternalStream(int(hs_ack.value), device=self.dev)
            if self.ack_stream.cuda_stream == self.stream.cuda_stream:
                raise V100PeerError("control ack stream aliases the round stream")
        self._build_control()
        # v100-1225 (FORMHP-ROUND-TALLY): one counting kernel a layer behind this card's answer, before the rounds are recorded; None = no such kernel
        from flliper.srt import formhp_round_tally as _round_tally

        self.count = _round_tally.for_partner(self.rank, getattr(self.K, "lib", None), layers=self.g.layers_per_round, max_rows=R, topk=self.g.top_k, parts=1, state=self.d_state,
                                              stream_fn=lambda: self.stream.cuda_stream)
        self.graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_pool = None
        # formhp-idleloop-1112: the cold-round split (arm graph + body graph per bucket). ``_capture`` fills them and decides on/off WITH A NAMED
        # reason (memop on / switch / capture failure); an empty pair of dicts means: the hot single graph serves every bucket, as before.
        self.arm_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.body_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.idle_split_on, self.idle_split_why = cold_split_on(), "" if cold_split_on() else "switch FLLIPER_V100_COLD_SPLIT"
        self._t_last_served = 0.0   # perf_counter of the last successfully served round (choose_round_mode's idle measure; 0 = boot = cold)
        self._capture(v["buckets"])
        self.pfg: Optional[PrefillGraphs] = None
        self._capture_prefill()   # v100-prefill-graph-1109: AFTER the decode graphs (their pool is shared), BEFORE the stage starts and before serving
        self.stats = {"rounds": 0, "graph_rounds": 0, "eager_rounds": 0, "soft": {}, "records": 0, "resyncs": 0, "resync_rounds": 0,
                      # formhp-v100eager-1109: WHY a round ran eager (stores only): rows without a graph / any other soft code; prefill passes
                      "eager_rows_gt_buckets": 0, "eager_rows_max": 0, "eager_soft": 0, "prefill_passes": 0,
                      # formhp-idleloop-1112: cold rounds that ran through to the end / cold arms that declined before the body graph
                      "cold_rounds": 0, "cold_declines": 0,
                      # formhp-v100eagerlive-1110: the same eager rounds by NAMED reason (sum == eager_rounds); the live line counts from here
                      "eager_by_reason": {},
                      "swap": {"landed": 0, "prepared": 0, "released": 0, "committed_in": 0, "land_ms": 0.0, "prepare_ms": 0.0,
                               "nacks": 0, "reused": 0, "orphans": 0, "lane_landed": 0, "lane_prepared": 0,
                               "lane_bytes_down": 0, "lane_bytes_up": 0, "lane_land_ms": 0.0, "lane_prepare_ms": 0.0,
                               "lane_checksum_nacks": 0}}
        self.stats["pf_graph"] = self.pfg.stats   # the prefill pieces' counters ride the EXIT line (prefill windows, pieces, eager_prefill, histogram)
        self.reply.update(prefill_graphs=sorted(b for b in self.pfg.ladder if b not in self.pfg.missing and self.pfg.off_why is None),
                          pf_graph_mib=self.pfg.pool_mib, pf_static_mib=self.pfg.static_mib)
        self._eff_next = EAGER_EFFECT_EVERY_ROUNDS   # formhp-v100eager-1109: the round count of the next eager-counter line
        if self.rclk is not None:
            self.rclk.extra_fn = self._window_fields   # the existing FEATURE-EFFECT name=peer-roundclock line carries them (appended last): eager counters + the grouped pass (K1d)
        self.reply.update(state="serving", experts=sum(len(x) for x in v["experts"].values()), graphs=sorted(self.graphs),
                          max_decode_rows=int(max(self.graphs)),   # formhp-v100bs32-1109: the TOP RUNG actually captured (the V100-CAP follows what has a graph), not the constant cap
                          # 7xc (merge of v100pfpass into v100eager; review rule 3): decode round graphs and prefill pieces share ONE graph pool -- the household books it
                          # ONCE, measured over both captures (graph_mib = the decode buckets' cost + the prefill pieces' pool growth); the plan's ESTIMATE of that pool
                          # (plan["graphs"] = decode pool + prefill pool, in the plan's total for the fit check at init) is taken OUT of plan_mib so it is not booked a
                          # second time -- and so are the resident sum (context + peer window + lane: the household sees them as the card's own) and the post-init
                          # seed (formhp-v100vramconst2-1110: ``plan["outside"]``; absent in the other forms' plans)
                          vram={"plan_mib": (self.lib.plan["total"] - int(self.lib.plan.get("outside", 0))) >> 20,
                                "free_mib": torch.cuda.mem_get_info(self.dev)[0] >> 20,
                                "total_mib": torch.cuda.mem_get_info(self.dev)[1] >> 20,
                                "graph_mib": round((getattr(self, "graph_bytes", 0) + int(self.pfg.pool_mib) * 2**20) / 2**20, 2),   # formhp-v100eager-1109 (b1) decode buckets + pfpass pieces, measured
                                "work_mib": round((int((getattr(self.lib, "plan", None) or {}).get("decode", 0)) + int((getattr(self.lib, "plan", None) or {}).get("decode_grouped", 0))) / 2**20, 2),   # the ONE DecodeWork + the grouped pass's own buffers (formhp-v100grouped-1110), both in the plan
                                "lane_mib": (self.lane.slots * self.lane.stride >> 20) if self.lane is not None else 0,
                                # v100lend-peer-1110 (contract v2 5.1): what this card can lend and how -- backend release | none (+ why), granule, fields, layers
                                "geometry": getattr(self, "lend_geometry", {"v": 2, "backend": "none", "why": "not built"})})
        self._log_vram_bill()
        self._start_vramask()   # formhp-v100vramask-1110: the join reply carries vram.ask_sock (written at SERVING, after this)
        if self.lane is not None:  # review A7: the staging is booked beside the expert plan -- named, with the corridor's near-OOM line
            _free = torch.cuda.mem_get_info(self.dev)[0] >> 20
            log(f"FORMHP-V100-LANE VRAM: staging {self.lane.slots * self.lane.stride >> 20} MiB booked beside the expert plan {self.lib.plan['total'] >> 20} MiB; "
                f"free after the plan {_free} MiB" + (" -- UNDER the 400 MiB near-OOM line" if _free < 400 else ""))
        if vram_on():
            # formhp-vramhaus-1108 V100 HOUSEHOLD: from SERVING on (the capture of the round graphs is behind us; a later capture holds capture_guard)
            _lane_mib = (self.lane.slots * self.lane.stride >> 20) if self.lane is not None else 0
            _dev = self.dev
            self.board.vram_fn = lambda: (torch.cuda.mem_get_info(_dev)[0] >> 20, _lane_mib)
            log(f"FORMHP-VRAMHAUS V100 rank {self.rank} ON: board slot word {VRAM_WORD} carries free / swap room {_lane_mib} MiB / PF2b stage MiB every "
                f"{VRAM_EVERY} heartbeats (heartbeat thread, never the round path, never inside a graph capture) -- the host's household for this card "
                f"mirrors it ({VRAM_ENV}=0 = no word, no household)")
        self.stage_svc = None
        self._quiet_q: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        # pf2bfix2-1110 (1): this peer takes every KIND_STAGE record without a stage service too (LEND / GO / END ack, an ARM that names no segment of its
        # rank acks): the host then needs the stage service only on the V100 seats its plan USES. Set whatever the offer / the service does.
        self.reply["pf2b_unused_ok"] = 1
        self._note_offer_key(v)
        if v.get("pf2b_stage") is not None:
            self._start_stage(v["pf2b_stage"])

    def _start_vramask(self) -> None:
        """formhp-v100vramask-1110 (M1 VRAM-ASK): the host cannot see this card's driver (580 NVML in this mount namespace only), so this peer MEASURES ON REQUEST:
        one thread blocks in recv on the PATH socket ``<shm_dir>/vask-<hash of boot_id>-r<rank>.sock`` (AF_UNIX DGRAM, mode 0666; the NF container is on a bridge network, so an
        abstract socket would not reach this host-netns process) and answers each ask with a fresh ``nvmlDeviceGetMemoryInfo`` (formhp_v100_vramask: stdlib + ctypes). The path (relative to the shm dir) goes into the join reply as ``vram.ask_sock``, the NVML driver version as ``vram.nvml_driver``. A peer that cannot start it is
        NAMED, the reply carries no ask_sock, the host keeps board word 7 (default ON; ``FLLIPER_FORMHP_V100_VRAMASK=0`` = no socket)."""
        self.vramask = None
        try:
            from flliper.srt.layers.moe import formhp_v100_vramask as lib     # Ein Code: the normal import of the shared tree
            if not lib.on():
                log(f"FORMHP-V100-VRAMASK OFF rank {self.rank}: {lib.ENV}=0 -- no socket, the host's V100 free figure is board word 7 with the heartbeat age check")
                return
            # ONE source for every shm file of this peer: ``self.shm_dir`` = the ``--shm-dir`` the peer was started with (the handshake / reply / board / windows live there:
            # ``reply_path(shm_dir, rank)``, ``map_path``). NOT FLLIPER_FORMHP_SHM_DIR: the V100 peers do not carry that variable. A peer that has it AND differs from --shm-dir: RED line.
            _env_dir = str(os.environ.get("FLLIPER_FORMHP_SHM_DIR", "") or "").strip()
            if _env_dir and os.path.abspath(_env_dir) != os.path.abspath(self.shm_dir):
                log(f"FORMHP-V100-VRAMASK ROT rank {self.rank}: FLLIPER_FORMHP_SHM_DIR={_env_dir!r} in this peer's environment differs from its --shm-dir {self.shm_dir!r} -- the ask socket is "
                    f"bound in --shm-dir (where the handshake and the reply are), the host maps the join reply's relative name into ITS shm dir: check start5karten.sh / v100_init.sh")
            # A2: the socket goes where the handshake is: the directory of THIS peer's handshake file must be --shm-dir (it is by construction; checked and named, never assumed) and the
            # reply file it wrote is there -- else RED line
            _hd = os.path.dirname(os.path.abspath(handshake_path(self.shm_dir, self.rank)))
            if _hd != os.path.abspath(self.shm_dir) or not os.path.exists(reply_path(self.shm_dir, self.rank)):
                log(f"FORMHP-V100-VRAMASK ROT rank {self.rank}: dirname(handshake_path)={_hd!r} / the reply file are not in --shm-dir {self.shm_dir!r} -- the ask socket would not be where the host looks")
            # A4: dead socket files of earlier runs of THIS rank (exact name scheme, socket, connect refused -> that path only), before the bind
            lib.sweep_dead_sockets(self.shm_dir, re.compile(lib.VASK_RE % int(self.rank)), log)
            path = lib.sock_path(self.shm_dir, self.v["boot_id"], self.rank)
            mem = lib.NvmlMem(self.bdf)
            # stage_mib = the PF2b stage's measured MiB (set_stage_mib); pool_live / pool_total = the stage pool of the lazy-window strand: not in this tree yet -> 0
            self.vramask = lib.VramAsker(path, mem.memory, lambda: {"stage_mib": float(_VRAM_STATE["stage_mib"])}, log=log, rank=self.rank, driver=mem.driver).start()
            self.reply["vram"]["ask_sock"] = lib.wire_path(path, self.shm_dir)
            self.reply["vram"]["nvml_driver"] = mem.driver
            self.reply["vram"]["pid"] = os.getpid()      # the host may open a pidfd on it to see the seat's death -- ONLY when the namespace below is its own (formhp_peer_vramask.register_ask_socks)
            try:   # A2b: the identity of THIS process's PID namespace: the host compares the inode with its own before it trusts the pid (another namespace's pid names another process or none)
                self.reply["vram"]["pid_ns"] = int(os.stat("/proc/self/ns/pid").st_ino)
            except OSError as exc:
                log(f"FORMHP-V100-VRAMASK rank {self.rank}: /proc/self/ns/pid unreadable ({exc}): the join reply carries no pid_ns -- the host opens no pidfd on this seat")
            log(self.vramask.on_line())
            if not str(mem.driver).startswith("580"):
                log(f"FORMHP-V100-VRAMASK WARN rank {self.rank}: the NVML library reports driver {mem.driver!r}, the V100's driver is 580.x -- check LD_LIBRARY_PATH (libv of nvv_c.sh)")
        except Exception as exc:  # noqa: BLE001 -- named; the peer serves on, the host falls back to the word (counted there)
            self.vramask = None
            log(f"FORMHP-V100-VRAMASK NOT AVAILABLE rank {self.rank} ({type(exc).__name__}: {exc}): no ask_sock in the join reply -- the host's V100 free figure is "
                "board word 7 with the heartbeat age check (up to 2 s old)")

    def _note_offer_key(self, v: Dict[str, Any]) -> None:
        """pf2bfix-1110 (A) effect line FORMHP-PF2B-HS-KEY: under which handshake key the host's PF2b offer came (or that none came)."""
        if v.get("pf2b_stage") is None:
            log(f"FORMHP-PF2B-HS-KEY rank {self.rank}: the handshake carries no PF2b offer (neither '{PF2B_OFFER_KEY}' nor '{PF2B_OFFER_LEGACY_KEY}') "
                "-- no stage service on this seat, the reply carries no pf2b_stage (the host's QSA CAPABLE line names it)")
            return
        key = v.get("pf2b_offer_key") or PF2B_OFFER_KEY
        log(f"FORMHP-PF2B-HS-KEY rank {self.rank}: the host's PF2b offer came under '{key}'"
            + ("" if key == PF2B_OFFER_KEY else f" -- the LEGACY name (canonical '{PF2B_OFFER_KEY}'); accepted for the transition, the host is older than the peer")
            + f" -> starting the stage service (window_bytes={v['pf2b_stage'].get('window_bytes')})")

    def _log_vram_bill(self) -> None:
        """formhp-v100vramconst2-1110 (review B2): ONE line per boot at SERVING with the card's whole bill, measured, against the plan's forecast -- so the post-init seed
        (``X.POST_INIT_EST_BYTES``) is replaced by a measured value: free now, torch's reserved / allocated, the non-torch rest, the resident sum measured at the init,
        the expert plan, the graph pools measured, and what is left OUTSIDE all of them (the post-init part) against the seed. Never raises."""
        try:
            plan = getattr(self.lib, "plan", None) or {}
            if "outside" not in plan:
                return
            free, total = (int(x) for x in torch.cuda.mem_get_info(self.dev))
            reserved, allocated = int(torch.cuda.memory_reserved(self.dev)), int(torch.cuda.memory_allocated(self.dev))
            used = total - free
            core = int(plan["total"]) - int(plan["outside"])                   # arena + workspace + prefill buffers + DecodeWork + tables
            graph = int(getattr(self, "graph_bytes", 0)) + int(self.pfg.pool_mib) * 2**20
            resident = int(plan["resident"])
            post = used - resident - core - graph
            forecast = total - int(plan["total"])
            M = 2**20
            log(f"V100-VRAM-BILL rank {self.rank}: free {free // M} MiB measured vs forecast {forecast // M} MiB (card {total // M} - plan {int(plan['total']) // M}; "
                f"forecast - measured = {(forecast - free) // M:+d}, must not be positive); used {used // M} = resident {resident // M} (measured at the init) + expert plan {core // M} "
                f"+ graph pools {graph // M} (decode + prefill, measured) + post-init {post // M} (measured, outside all of them) vs seed {int(plan['post_init']) // M} "
                f"(lazy modules {self.X.POST_INIT_LAZY_MODULES_BYTES // M} + allocated above the plan {self.X.POST_INIT_ALLOC_OVER_PLAN_BYTES // M} + after the load "
                f"{self.X.POST_INIT_AFTER_LOAD_BYTES // M}; the Xid fix's named bytes are NOT in this post-init: their own plan items sit in the expert plan above (core = plan total - outside): "
                f"xid_named {int(plan.get('xid_named', 0)) / M:.2f} MiB = private check source {self.X.POST_INIT_CHECK_SRC_BYTES // M} + expansion tables "
                f"{self.X.POST_INIT_EXPAND_TABLES_BYTES / M:.2f}, ptr_dummy {int(plan.get('ptr_dummy', 0)) / M:.2f} MiB = the dummy sub-slots + the masked pointer tables); torch reserved {reserved // M} / allocated {allocated // M}, non-torch {(used - reserved) // M} MiB")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            log(f"V100-VRAM-BILL rank {self.rank}: not written ({type(exc).__name__}: {exc})")

    def _start_stage(self, cfg: Dict[str, Any]) -> None:
        """pf2b-v100stage-1109 / S5a (Ein Code): the PF2b V100 STAGE is the SAME ``WorkerStageService`` as the 3080's (formhp_pf2b_stagesvc.install_seat; the
        card profile sm70 supplies the 580 region driver, the 1Cat compute part and this peer's quiet windows). Started whenever the host offers it (no
        switch). Needs the lean hull (v100_rank.py: the normal import of the tree); on the emergency path (no flliper) it is NAMED in the reply and the
        log, and the decode loop serves on."""
        try:
            from flliper.srt import formhp_pf2b_stagesvc as SS

            # A12: the END2 page of this process's board -- only with the board rank of a V100 (RANKS[card]); another rank's slot would take our STOP
            end2_page = getattr(getattr(self, "board", None), "end2", None)
            end2_off_why = ""
            if end2_page is not None and int(self.rank) not in END2_V100_RANKS:
                end2_off_why = f"the board rank {self.rank} is not a V100's {END2_V100_RANKS}"
                log(f"FORMHP-PF2B-END2 OFF rank {self.rank}: the board rank is not a V100's {END2_V100_RANKS} (RANKS[card]) -- pf2b_end2=0, the "
                    "episodes run A11")
                end2_page = None
            self._ss = SS
            # H1: the host names this card's FIXED layer split in the offer ("boot_spec"); set it BEFORE install_seat, whose boot_capture hook reads it
            from flliper.srt import formhp_pf2b_compute_1cat as _C1b
            _spec, _why = _C1b.boot_spec_from_offer(cfg)
            _C1b.set_boot_spec(_spec)
            log(f"FORMHP-PF2B BOOT-SPEC rank {self.rank}: " + (f"from the host offer, layers={_spec.get('layers')}" if _spec else f"none -- {_why}; boot_capture refuses 'no boot spec' by name, the stage is refused at every ARM (no capture at run time)"))
            self.stage_svc = SS.install_seat(rank=self.rank, host_rank=int(self.g.host_rank), device=self.dev, geometry=dataclasses.asdict(self.g),
                                             bdfs={self.rank: self.bdf}, quiet=self.request_quiet)
            if self.stage_svc is None:
                raise V100PeerError("the stage service is switched off (FLLIPER_FORMHP_PF2B_STAGESVC=0)")
            # A1: "pf2b_stage": 1 only now -- KIND_STAGE is recognised (_apply_stage) and the service stands
            self.reply["pf2b_stage"] = 1
            # "pf2b_lease": 1 + "pf2b_lease_ver": 2 -- this seat answers the LEND record (op 0) with a region of its own (the SAME protocol as a 3080: PinDriver
            # on sm70) and reads the ARM's region / part cells; without the version the host refuses a V100 stage episode by name ("update the peer tree")
            self.reply["pf2b_lease"] = 1
            self.reply["pf2b_lease_ver"] = 2
            # A12 (A12.2): "pf2b_end2": 1 -- this seat answers an END with the END2 flag in two phases; only with the board's page, the shared module and a V100
            # board rank. Without it the host refuses a END2 episode by name before any LEND (v100_end2_capable)
            self.reply["pf2b_end2"] = 1 if (end2_page is not None and self.stage_svc._end2_ready()) else 0
            reply_end2_version(self.reply, getattr(self, "board", None), end2_page, end2_off_why)
            self.reply["pf2b_stage_info"] = self.stage_svc.reply_info()
            # S5a step 4: the OWNER service of this card -- the experts of the other stage cards' MoE are answered by THIS card's expert library, through the same owner
            # service as a 3080's (the profile hook replaces ``peer_tier_partial(rt)``); the capability field is the same one every card reports
            from flliper.srt import formhp_pf2b_compute_1cat as _C1

            _C1.set_expert_tier(lambda layer, h, ids, w: self._partial(layer, h, ids, w, True))
            self.reply[_C1.OWNER_FIELD] = _C1.owner_capability(self.stage_svc, device=self.dev)
            # formhp-pf2b-v100fixed-1125 (192): the stage layers' experts stand whole on this card from the boot on (no record is read in an episode)
            _t0 = time.perf_counter()
            _why = _C1.boot_fixed_layers(self, _spec, self.dev, card=str(getattr(self.stage_svc, "card", "?")))
            log(f"FORMHP-PF2B-V100FIXED BOOT rank {self.rank}: " + (f"the stage layers {list(_spec.get('layers'))} stand whole on this card "
                f"({(time.perf_counter() - _t0) * 1e3:.0f} ms)" if not _why else f"not loaded at the boot -- {_why}; the first ARM loads them"))
        except Exception as exc:  # noqa: BLE001 -- named; the decode loop is not the stage's
            self.stage_svc = None
            self.reply["pf2b_owner"] = 0
            self.reply["pf2b_stage"] = 0
            self.reply["pf2b_lease"] = 0
            self.reply["pf2b_end2"] = 0
            reply_end2_version(self.reply, getattr(self, "board", None), None, f"the stage did not start ({type(exc).__name__})")
            self.reply["pf2b_stage_info"] = {"state": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
            log(f"PF2B-V100-STAGE NOT STARTED rank {self.rank}: {type(exc).__name__}: {exc} -- the decode loop serves on")

    # -- v100lend-peer-1110: the ROWS protocol of a V100 (contract v2 5.3 - 5.5). The Wächter (guard on the ingest's slot states, slots -> LENT) runs HERE at the round
    # boundary in microseconds; the VMM un-map / re-map runs on the lend thread inside a quiet window (the round thread is not armed); the ack goes out at its
    # completion (the stage's pattern). Nothing else on the round thread, no tick, no poll.
    def _build_lend(self) -> None:
        self.lend, self.rows_mod = None, None
        _vm = getattr(getattr(self, "lib", None), "vmm", None)
        if _vm is not None and getattr(_vm, "demand", False) and hasattr(_vm, "attach_ring") and getattr(self, "shm_dir", None):
            _vm.attach_ring(self.shm_dir, self.rank)    # arena3: ONE ack stream for this card (epoch + ev=boot first), every event of the arena in seq order, whatever the host reads
        geo = self.lib.vmm_geometry() if hasattr(self.lib, "vmm_geometry") else {"v": 2, "backend": "none", "why": "this expert form has no VMM arena"}
        try:   # the BACKEND is the card profile's (arena_backend): a profile that lends by pool is not a release card, whatever the arena looks like
            from flliper.srt import formhp_card_profile as _CP

            _prof = _CP.current(self.dev) if torch.cuda.is_available() else None     # no CUDA = a CPU test double: no card to ask
            if _prof is not None and geo.get("backend") == "release" and _prof.arena_backend != "release":
                geo = {"v": 2, "backend": "none", "why": f"card profile {_prof.name} lends by '{_prof.arena_backend}', not by release"}
        except Exception as exc:  # noqa: BLE001 -- no profile = no verdict on the backend: named, the card lends nothing
            geo = {"v": 2, "backend": "none", "why": f"card profile unreadable ({type(exc).__name__})"}
        if geo.get("backend") == "release" and self.ing is None:
            geo = {"v": 2, "backend": "none", "why": "no swap lane (static experts): no slot table for the lend guard"}
        self.lend_geometry = geo
        if geo.get("backend") != "release":
            log(f"FORMHP-PEER-ROWS V100 rank {self.rank} OFF: geometry.backend=none ({geo.get('why')}) -- a ROWS LEND of this tier is refused NO_GEOMETRY (the host bans the "
                "card for the boot), this card lends no room")
            return
        R = load_rows_lib()
        rows = {int(L): self.lib.field_rows(L) for L in self.lib.layers}
        rows = {L: r for L, r in rows.items() if r}
        vm = self.lib.vmm
        backend = R.ReleaseBackend(vm.arena, {f: (vm.va(f), vm.offsets[f], vm.sizes[f]) for f in vm.sizes}, demand=bool(getattr(vm, "demand", False)),
                                   events=getattr(vm, "event", None))
        self.lend = R.ReleaseLend(backend, {L: (0, R.SimpleLayout(r)) for L, r in rows.items()}, self.tier, self.ing,
                                  layers={int(a): (int(b), int(c)) for a, b, c in geo["layers"]}, nsh=int(geo["nsh"]),
                                  per_sub_vmm={f: int(d["per_sub"]) for f, d in geo["fields"].items() if d["vmm"]}, logf=log)
        R.register_release(self.lend, self.tier)
        self.rows_mod = R
        self._lend_q: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._lend_thread: Optional[threading.Thread] = None
        log(f"FORMHP-PEER-ROWS V100 rank {self.rank} tier {self.tier} ON: backend=release, {len(rows)} layer(s), granule {geo['granule'] >> 10} KiB, expert {geo['expert_bytes']} B, "
            f"{vm.arena.backed_bytes >> 20} MiB backed on the fixed VMM reservation -- ROWS LEND un-maps the lent tails' chunks (replacement page 0xFF), RETURN maps them again at "
            "the same address; guard = the ingest's slot states; nacks by code (boot codes 0xF001 / 0xF002 / 0xF004 only ban the card)")

    def lend_status(self) -> Dict[str, Any]:
        """The M1 fields (contract 5.3): released_mib, lent_layers, lend_state (+ the stage's measured graph_need_mib when the stage service has one)."""
        st = self.lend.status() if getattr(self, "lend", None) is not None else {"released_mib": 0.0, "lent_layers": 0, "lend_state": "idle"}
        svc = getattr(self, "stage_svc", None)
        st["graph_need_mib"] = float(getattr(svc, "graph_need_mib", 0.0) or 0.0)
        return st

    def _apply_rows(self, seq: int, fp_after: bytes, cells: Any, job: int) -> int:
        """A KIND_ROWS record (LEND / RETURN / LEND_ROOM). Other tiers' cells: acked unchanged. Refused by code (NACK detail (layer, code, a, b)) or IN FLIGHT like a LAND."""
        op = job & 3
        mine = [tuple(int(x) for x in r) for r in cells if int(r[2]) == self.tier]
        if not mine:
            self._ack(seq, fp_after, f"ROWS {op} for other tiers ({len(cells)} cells), map unchanged")
            return 1
        lend = getattr(self, "lend", None)
        if lend is None:
            why = (self.lend_geometry or {}).get("why", "not built") if getattr(self, "lend_geometry", None) else "not built"
            self._ack(seq, fp_after, f"ROWS {op} job {job} REFUSED (NACK) NO_GEOMETRY: this V100 seat has no lendable arena ({why}) ({len(mine)} cells)",
                      nack=(mine[0][0], 0xF001, 0, 0))
            return 1
        plan, res = lend.plan(np.asarray(mine, dtype=np.int64).reshape(-1, 5), job)
        if plan is None:
            if res.nack is not None:
                self._ack(seq, fp_after, f"ROWS {op} job {job} REFUSED (NACK): {res.nack}", nack=res.detail)
            else:
                self._ack(seq, fp_after, f"ROWS {op} job {job}: nothing to do on this card ({len(mine)} cells), map unchanged")
            return 1
        h = _SwapJob("ROWS", job, [])
        # in flight BEFORE the lend thread sees the record (as a LAND / the stage): a fast job that finishes at once finds its in-flight entry
        self.n_applied += 1
        self._inflight = (seq, fp_after, h)
        if getattr(self, "_lend_thread", None) is None:
            self._lend_thread = threading.Thread(target=self._lend_worker, name=f"v100-lend-r{self.rank}", daemon=True)
            self._lend_thread.start()
        self._lend_q.put((h, plan))
        log(f"table record {seq}: ROWS op {op} job {job} -> {len(plan['layers'])} layer(s) to {'un-map' if op != 2 else 're-map'}; slots guarded here, VMM work on the lend "
            "thread in a quiet window (acked at its completion)")
        return 1

    def _lend_worker(self) -> None:
        torch.cuda.set_device(self.dev)
        while True:
            item = self._lend_q.get()
            if item is None:
                return
            h, plan = item
            t0 = time.perf_counter()
            try:
                with self.request_quiet("rows-return" if (int(plan["op"]) & 3) == 2 else "rows-lend"):
                    res = self.lend.execute(plan)
                if res.nack is not None:
                    h.nack, h.nack_detail = res.nack, res.detail
                h.released_mib = res.released_mib
            except BaseException as exc:  # noqa: BLE001 -- the quiet window was not granted / a defect: the record is REFUSED by name, nothing stays LENT that was not un-mapped
                why = self.lend.abort(plan, f"{type(exc).__name__}: {exc}")
                h.nack, h.nack_detail = why, (min(plan["layers"]) if plan["layers"] else 0, 0xF010, 0, 0)
                log(f"ROWS job {h.job} on the lend thread failed: {why}")
            finally:
                t_done = time.perf_counter()
                h.ms = (t_done - t0) * 1e3
                h.done.set()
                self._ack_at_completion(h, t_done)
                self._release_idle_for_done_job()

    def _apply_stage(self, seq: int, fp_after: bytes, cells: Any, job: int) -> int:
        """pf2b-v100stage-1109: a KIND_STAGE record (ARM / GO / END, formhp_pf2b_order) -> the stage service. Ack now (None), NACK (a reason),
        or IN FLIGHT like a LAND (ARM builds / END tears down on the stage's order thread; ``_stage_done`` acks at its completion). No service
        in this process: ARM is refused by name, GO / END ack unchanged. The map never changes."""
        op = int(job) & 3
        svc = getattr(self, "stage_svc", None)
        if svc is None:
            if op == 1 and not arm_names_rank(cells, getattr(self, "rank", -1)):
                # pf2bfix2-1110 (1): the broadcast ARM of a plan that does not use this seat (5090 + 3080 plan): nothing to build here, nothing to refuse
                self._ack(seq, fp_after, f"STAGE ARM job {job}: names no segment of rank {self.rank} (not used by this plan), no stage service needed -- acked")
            elif op == 1:
                self._ack(seq, fp_after, f"STAGE ARM job {job} REFUSED (NACK): no stage service in this peer", nack=(op, 0, 0, 0))
            else:
                self._ack(seq, fp_after, f"STAGE op {op} job {job}: no stage here, map unchanged")
            return 1
        h = _SwapJob("STAGE", job, [])
        # in flight BEFORE the service sees the record (as a LAND): a fast END / ARM that finishes at once finds its in-flight entry
        self.n_applied += 1
        self._inflight = (seq, fp_after, h)
        res = self._ss.peer_apply(cells, job)    # S5a: the 3080's path (formhp_pf2b_order.peer_apply -> WorkerStageService.handler)
        if res is not None and hasattr(res, "done"):
            def finish() -> None:   # the deferred answer (a StageBuild): acked at ITS completion, from this thread, like the swap thread's
                t0 = time.perf_counter()
                res.done.wait()
                h.nack, h.nack_detail = res.nack_reason, tuple(res.nack_detail)
                h.ms = (time.perf_counter() - t0) * 1e3
                h.done.set()
                self._stage_done(h, time.perf_counter())

            threading.Thread(target=finish, name="pf2b-v100-stage-ack", daemon=True).start()
            log(f"table record {seq}: STAGE op {op} job {job} -> the stage service (acked at its completion)")
            return 1
        self._inflight = None
        self.n_applied -= 1
        if res is not None:
            self._ack(seq, fp_after, f"STAGE op {op} job {job} REFUSED (NACK): {res}", nack=(op, 0, 0, 0))
            return 1
        self._ack(seq, fp_after, f"STAGE op {op} job {job}, map unchanged")
        return 1

    def _stage_done(self, h: Any, t_done: float) -> None:
        """The stage's order thread finished an ARM / END: ack it at once and release an idle armed wait (as the swap thread's completion)."""
        self._ack_at_completion(h, t_done)
        self._release_idle_for_done_job()

    # -- QUIET WINDOWS for the PF2b stage (re-review 0e966ff34, H3): every allocation / free of the stage happens while this round thread is
    # NOT armed -- the stage asks (request_quiet), the armed idle wait is released softly (or the in-flight round ends), the round edge grants
    # the window and holds the round thread until the stage leaves it; then the next round arms. Event-driven, no tick.
    def request_quiet(self, reason: str) -> "_QuietWindow":
        return _QuietWindow(self, reason)

    def _release_idle_for_quiet(self) -> None:
        if self._idle_ctx is None:   # formhp-idleloop-1112 I3B5: no armed wait to release -- a round thread BLOCKED in its idle wait must run its edge for the stage's window (``_wait_round`` itself calls this with ctx set: no wake step per round)
            self._wake_poke()
        try:
            with self._idle_lk:
                ctx = self._idle_ctx
                if ctx is None:
                    return
                want, seq0 = ctx
                if int(self.words_np[1]) == want or int(self.words_np[0]) != 0:
                    return
                self.words_np[0] = (self.K.soft_reason << 56) | (self.K.soft_ctrl << 48) | seq0
        except Exception:  # noqa: BLE001 -- the next round edge grants it
            pass

    # -- formhp-idleloop-1112 I3B5: the V100's idle wait driven by the host's events (the 3080 peer's step W, formhp_peer_graph / formhp_worker_forward, on the V100 round loop) ------------------
    #: set by :meth:`_wake_start` once the listener is up and the switch is on; a class value so a test peer built without ``__init__`` is simply "off"
    _wake_on = False

    def _wake_start(self) -> None:
        """Once, at the start of the serve loop (before the first armed round -- the host's first connect must find the listener): bind the peer's address, hook the host's IDLE to
        the soft release of the armed spin, start the idle figure (FORMHP-IDLEKPI + the TICK line, the V100 ceiling of formhp_power_probe). Every failure is a NAMED line and the V100 keeps the old armed
        spin -- the wake is an optimisation of the idle, never a precondition of serving. The TICK line (card watts, host state NOWAKE) runs in those cases too."""
        try:
            self._wake_listen()
        finally:
            self._start_idle_figure()

    def _start_idle_figure(self) -> None:
        try:
            from flliper.srt import formhp_idle_kpi as _kpi

            _bridge_wake_logging()
            _kpi.start_for_peer(_peerwake.peer_wake() if self._wake_on else None, int(self.rank), getattr(self, "dev", None), log=log)
        except Exception as exc:  # noqa: BLE001 -- an instrument never stops the peer
            log(f"FORMHP-IDLEKPI V100 rank {self.rank}: not started ({type(exc).__name__}: {exc})")

    def _wake_listen(self) -> None:
        if not idle_wake_on():
            log(f"FORMHP-PEERWAKE V100 rank {self.rank}: OFF (FLLIPER_FORMHP_PEERWAKE_V100 / FLLIPER_FORMHP_PEER_BELL) -- the idle armed spin stays until a request comes")
            return
        try:
            _bridge_wake_logging()
            pw = _peerwake.ensure_peer(int(self.rank))
            if pw is None:
                log(f"FORMHP-PEERWAKE V100 rank {self.rank}: the listener is not up (cannot bind the abstract address) -- the idle armed spin stays until a request comes")
                return
            pw.hook("idle", id(self), self._release_idle_for_wake)
            self._wake_on = True
            log(f"FORMHP-PEERWAKE V100 rank {self.rank}: listening key={pw.key} -- when the host says IDLE (and has announced the idle edge + the control publish) the armed spin is released "
                "at once and this round thread BLOCKS (no timeout, no poll); the host's BUSY / a control record / the end of its connection bring it back")
        except Exception as exc:  # noqa: BLE001 -- the old armed spin stays
            log(f"FORMHP-PEERWAKE V100 rank {self.rank}: not started ({type(exc).__name__}: {exc}) -- the idle armed spin stays until a request comes")

    def _wake_poke(self) -> None:
        """A local event the blocked round thread has to see (a swap job / stage job done, a quiet window asked): one generation step of the wake. No-op when no wake runs. Never raises."""
        try:
            pw = _peerwake.peer_wake()
            if pw is not None and self._wake_on:
                pw.poke()
        except Exception:  # noqa: BLE001
            pass

    def _release_idle_for_wake(self) -> None:
        """The host's IDLE (the wake's reader thread, CUDA-free): release the armed idle spin softly -- the same soft CTRL word the quiet window and the done-job release use; the round
        edge then applies nothing (no record pending), and the next loop pass BLOCKS (``_idle_block``) instead of arming again. Nothing when no idle wait is in progress (layer 0 started,
        another word already in the mirror, no ctx: ``_wait_round`` checks the state once right after it armed). Never raises."""
        try:
            with self._idle_lk:
                ctx = self._idle_ctx
                if ctx is None:
                    return
                want, seq0 = ctx
                if int(self.words_np[1]) == want or int(self.words_np[0]) != 0:
                    return
                self.words_np[0] = (self.K.soft_reason << 56) | (self.K.soft_ctrl << 48) | seq0
                self.stats["idle_release"] = self.stats.get("idle_release", 0) + 1
        except Exception:  # noqa: BLE001 -- the host's next BUSY / the request ends the spin as before
            pass

    def _wake_refusal(self) -> Optional[str]:
        """Why this round thread must NOT block now (None = it may): work that only its own round edge can do. A pending control record, a finished swap job whose boundary has not run, a
        quiet window of the stage, a stage pass in progress. Unsure = refuse (the old armed loop is always safe)."""
        try:
            inf = self._inflight
            if inf is not None and inf[2].done.is_set():
                return "job done, boundary not run"
            if inf is None and seq_not_older(self.win.read_u32(self.ctl["inbox_flag"]), (self.cb + self.n_applied + 1) % SEQ_MODULUS):
                return "control record pending"
            q = getattr(self, "_quiet_q", None)
            if q is not None and not q.empty():
                return "quiet window asked"
            sv = getattr(self, "stage_svc", None)
            if sv is not None and (bool(getattr(sv, "go", False)) or bool(sv.seat_pass_running())):
                return "stage pass"
            return None
        except Exception as exc:  # noqa: BLE001
            return f"unsure ({type(exc).__name__})"

    def _idle_block(self) -> bool:
        """The round edge's idle wait: the host said IDLE (and no BUSY since, a complete ringer, no stop source) -- arming now would put a resident spin kernel on the card for nothing.
        Take the wake's mark FIRST, check the work that needs this thread, then block in ``wait_change`` (no timeout). True = it waited (the caller re-runs the whole edge: stop reason,
        control, quiet windows, stage -- then blocks again or arms); False = it did not block (switch off, wake incomplete / BUSY, or work pending: the old arm)."""
        if not self._wake_on:
            return False
        pw = _peerwake.peer_wake()
        if pw is None:
            return False
        mark = pw.mark()
        if not pw.idle_signalled():
            return False
        why = self._wake_refusal()
        st = self.stats
        if why is not None:
            ref = st.setdefault("idle_block_refused", {})
            ref[why] = ref.get(why, 0) + 1
            return False
        w = self.__dict__.get("_rec_watch")
        if w is None:
            w = self.__dict__["_rec_watch"] = _peerwake.RecordWatch()
        if w.nap(pw, None if self._inflight is not None else (self.cb + self.n_applied) % SEQ_MODULUS, 2e-4):
            return True     # qwen-1224: the host rang for a record that is not in the window yet -- the whole edge again (it applies the record), no block
        n = st["idle_blocks"] = st.get("idle_blocks", 0) + 1
        if n == 1 or n % IDLELOAD_LOG_EVERY == 0:
            log(f"FORMHP-PEERWAKE V100 rank {self.rank}: idle block #{n} -- the host said IDLE, no armed spin, this round thread waits for the host's next event "
                f"(releases of an armed spin by IDLE so far: {st.get('idle_release', 0)}; refused: {st.get('idle_block_refused', {})})")
        from flliper.srt.pdflip import gc_instrument as _gci

        _gci.partner_idle(pw, mark)   # FORMHP-GC-QUIET: the garbage collector's full pass belongs here
        pw.wait_change(mark)
        return True

    def _quiet_boundary(self) -> None:
        """The round edge: grant every pending quiet window in turn; the round thread sleeps until the stage leaves it (named per window)."""
        q = getattr(self, "_quiet_q", None)
        while q is not None and not q.empty():
            r = q.get_nowait()
            t0 = time.perf_counter()
            r.ok.set()
            r.done.wait()
            log(f"PF2B-V100-STAGE QUIET rank {self.rank} reason={r.reason!r} wait_ms={(t0 - r.t_req) * 1e3:.1f} "
                f"held_ms={(time.perf_counter() - t0) * 1e3:.1f} (round thread not armed while the stage allocated / freed)")

    def _build_lane(self, sw0: Dict[str, Any], bdf: str, shm_dir: str) -> None:
        """formhp-v100-lane-1107 (review A2): the lane's staging + UP mapping; a failure is NAMED and leaves ``self.lane`` None (no ``swap_lane`` in the
        reply, the host swaps this seat through the mailbox) -- a lane-only seat (kind 'lane') has no mailbox to fall back to and stops by name."""
        try:
            self.lane = LaneStaging(sw0["lane"], bdf, shm_dir, self.dev)
            self.lane_up = LaneUp(sw0["lane"], shm_dir, self.dev)
        except Exception as exc:  # noqa: BLE001
            if sw0["kind"] == "lane":
                raise V100PeerError(f"swap lane could not be built ({type(exc).__name__}: {exc}) and this seat has no mailbox (kind 'lane')") from exc
            log(f"FORMHP-V100-LANE NOT built on rank {self.rank} ({type(exc).__name__}: {exc}) -- no swap_lane in the reply: this seat's halves go "
                "through the host mailbox")
            self.lane, self.lane_up = None, None

    # ---------------------------------------------------------------------------------------------------------------- setup
    def _init_window(self) -> None:
        g, w = self.g, self.win
        D = g.buffer_depth
        n_flag = g.peer_flag_bytes // 4
        words = struct.pack(f"<{n_flag}I", *([self.cb] * n_flag))
        w.write_dev(0, words, self.stream)
        w.write_dev(self.ctl["inbox_flag"], struct.pack("<I", self.cb), self.stream)
        w.write_dev(w.probe_off, w.probe, self.stream)
        self.stream.synchronize()

    def _endpoint(self) -> PeerEndpointC:
        """R2 (Ein Code): the endpoint is the SHARED builder's (``formhp_peer_graph.peer_endpoint``) over this seat's exchange adapter -- no second copy of the
        arithmetic. What stays the V100's own: the readback switch (FLLIPER_V100_READBACK, default on), the deadline of the handshake, d_state set later (_capture)."""
        from flliper.srt.formhp_peer_graph import peer_endpoint
        from flliper.srt.layers.moe.formhp_v100_exchange import make_v100_exchange

        # R2b: the exchange is the REAL FormhpExchangeV2 over a Bar1ExchangeTransport over the Bar1Like shim of the host window (layers/moe/formhp_v100_exchange.py)
        ex = self.ex = make_v100_exchange(self.g, self.rank, self.win.t, self.host.dptr, self.host.t, self.cb, lambda p, n: device_tensor(p, n, self.dev), self.dev)
        rb = os.environ.get("FLLIPER_V100_READBACK", "1") != "0"
        ep = peer_endpoint(ex, 0, deadline_ns=int(self.v["deadline_s"] * 1e9), readback=rb, probe_mask=255, src_bf16=False)
        # NAMED PROFILE DIFFERENCE: the shared builder's readback word also carries FENCE_ONCE (default on: one system fence of thread 0, measured on the 3080s,
        # formb192); the V100's put kernels keep the per-thread membar.sys they always had (word 1 / 0) until FENCE_ONCE is measured on sm_70 / BAR1 pins.
        ep.readback = 1 if rb else 0
        return ep

    def _sync_g2l(self, layers) -> None:
        """The library's g2l follows the tier map: a loaded expert counts only while the map gives it this card's tier. With swaps the
        slot table of formhp_arena_1cat decides (landed / live experts, free slots skipped)."""
        try:
            self._sync_g2l_decode(layers)
        finally:
            self._sync_g2l_pf(layers)

    def _pf_row(self, L: int) -> torch.Tensor:
        """The PREFILL row of layer ``L`` (a CPU int32 tensor): the decode row + the held experts of ``pf_tiers``, from the CURRENT slot table / tier map. One derivation for the in-place view
        (``_sync_g2l_pf``) and the eager pass's own copy (``_partial``, review H-a).
        formhp-einecode V1 (review 12.11.): built from the HOST tables only (``ing.state`` / ``ing.owner`` + the tier map: the decode row is exactly the arena's LIVE
        slots -- ``g2l[L, e] = l`` is what makes a slot LIVE) -- it used to read the decode row back from the device (``g2l[li].cpu()``: a synchronous D2H against the round stream, per layer and chunk). A
        slot counts as held when LANDED or LIVE, like ``sync_g2l`` (a LENT slot's rows are un-mapped: a view must never name it)."""
        E = int(self.lib.g2l.shape[1])
        row = np.full(E, -1, dtype=np.int32)
        if self.ing is not None:
            sta, own = self.ing.state[L], self.ing.owner[L]
            for l in np.nonzero(sta == _ARENA_LIVE)[0]:   # LIVE = ``g2l[L, e] = l`` (arena.publish / sync_g2l): exactly what the decode row routes
                e = int(own[l])
                if e >= 0:
                    row[e] = int(l)
            pairs = [(int(l), int(own[l])) for l in np.nonzero((sta == _ARENA_LANDED) | (sta == _ARENA_LIVE))[0]]
        else:
            pairs = list(enumerate(self.lib.experts[L]))
            for l, e in pairs:
                if e >= 0 and int(self.tier_of[L, e]) == int(self.tier):
                    row[e] = l
        for l, e in pairs:
            if e >= 0 and int(self.tier_of[L, e]) in self.pf_tiers:
                row[e] = l
        return torch.from_numpy(row)

    def _sync_g2l_pf(self, layers) -> None:
        """S5d PREFILL MIRROR: the PREFILL view = the decode view + the held experts of ``pf_tiers`` (the x4 V100's, mirrored here). The
        prefill pass reads it (``_partial``); decode graphs keep the decode view (tier ``self.tier`` only)."""
        if not self.pf_tiers:
            return
        if self.g2l_pf is None:
            if getattr(self.dev, "type", "") == "cuda" and "_pf_ring" not in self.__dict__:
                self._pf_ring = _PinRing(int(self.lib.g2l.shape[1]))   # V1: the staging of the prefill rows, pinned once, before serving
            self.g2l_pf = torch.full_like(self.lib.g2l, -1)
            # Review H-a: the eager prefill pass reads a PASS-OWN copy of its layer's row (made on the calling stream), never the in-place view a publish rewrites on the round stream; allocated
            # with the view (n_layers x n_experts int32, ~100 KB on this model -- the same small lazy allocation as g2l_pf itself)
            self.g2l_pass = torch.full_like(self.lib.g2l, -1)
        for L in layers:
            li = self.lib.li[L]
            _pf_upload(self, self.g2l_pf[li], self._pf_row(L))

    def _wire_arena_free_hook(self) -> None:
        """formhp-v100arena-1112 (H3): a ROLLBACK / DISCARD of the arena gives slots back without a table record, so ``_sync_g2l`` never runs for them; the prefill mirror view
        (``g2l_pf``) must follow at once, else it names a FREE slot (the arena's readers trust the view: a free slot may be unmapped, Xid 31 class)."""
        io = getattr(self, "arena_io", None)
        if io is not None and hasattr(io, "on_freed"):
            io.on_freed = self._resync_pf_after_free
        ing = getattr(self, "ing", None)
        if ing is not None and hasattr(ing, "before_unclaim"):
            ing.before_unclaim = self._pf_sync_before_unclaim      # Review A2: queued BEFORE the slot's memory may go

    def _pf_sync_before_unclaim(self, L: int, stream: Any) -> list:
        """Review A2 (12.11.): called by the arena's ``release`` / ``release_many`` AFTER the slot is FREE and its ``g2l`` clear is queued, BEFORE ``_unclaim`` lets the slot's granules go. The
        prefill mirror view of layer ``L`` is re-synced on the ROUND stream NOW and an event recorded behind it; the event joins the fence ``_unclaim`` waits for -- so a prefill piece
        already queued on that stream never reads a slot the view still names after its memory was released (and may be re-sunk / re-mapped: Xid 31 class). -> [event]."""
        # formhp-einecode V2 (+ review: the lock): the streams of the eager passes join the fence whatever the view is. A pass records its event AFTER ``lib.partial``, under
        # ``_PARTIAL_LOCK``; the arena's ``release`` / ``release_many`` do not take that lock -- so the events are read UNDER it here: a pass in flight (its kernels launched, its event not
        # recorded yet) is waited for (the launch part of ``lib.partial`` only, nothing waits on the device) and its event is in the fence, never missing from it.
        with _PARTIAL_LOCK:
            eager = _eager_events(self)
            if not self.pf_tiers or self.g2l_pf is None:
                return eager
            st = stream or getattr(self, "stream", None)
            on_card = st is not None and getattr(self.dev, "type", "") == "cuda"
            with (torch.cuda.stream(st) if on_card else contextlib.nullcontext()):
                self._sync_g2l_pf([L])
                if not on_card:
                    return eager
                ev = torch.cuda.Event()
                ev.record(st)
            return [ev] + eager

    def _resync_pf_after_free(self, layers) -> None:
        if not self.pf_tiers:
            return
        st = getattr(self, "stream", None)
        on_card = st is not None and getattr(self.dev, "type", "") == "cuda"
        with (torch.cuda.stream(st) if on_card else contextlib.nullcontext()):   # on the round stream, like the COMMIT's own resync: ordered behind the rounds launched so far
            self._sync_g2l_pf(layers)

    def _partial(self, layer: int, h, ids, w, prefill: bool):
        """The expert pass of one chunk: a PREFILL chunk of a mirror holder through the prefill view (S5d), else the library as is.
        formhp-einecode V2 (review 12.11.): behind EVERY pass an event is recorded on the stream the pass ran on (:func:`_note_eager_pass`) -- the arena's release fence
        (``before_unclaim`` -> :func:`_eager_events`) waits for it, so a slot's memory never goes while a pass on ANOTHER thread's stream may still read it."""
        with _PARTIAL_LOCK:
            try:
                return V100Peer._partial_locked(self, layer, h, ids, w, prefill)   # (an explicit call: a test stand-in of the peer has no bound method)
            finally:
                _note_eager_pass(self)

    def _partial_locked(self, layer: int, h, ids, w, prefill: bool):
        if not (prefill and self.pf_tiers and self.g2l_pf is not None):
            return self.lib.partial(layer, h, ids, w)
        keep = self.lib.g2l
        # Review H-a: the eager pass can run on ANOTHER stream than the round stream (the stage thread's), while a publish rewrites ``g2l_pf`` on the round stream -- a row read between
        # two such writes is a silent wrong answer. So the pass copies ITS layer's row (host truth: the slot table at this moment) into the pass-own static buffer on the CALLING
        # stream and reads that: no cross-stream ordering is left to get wrong. Never queued on the round stream (an armed idle wait there would block it).
        pb = getattr(self, "g2l_pass", None)
        if pb is not None:
            _pf_upload(self, pb[self.lib.li[layer]], self._pf_row(layer))
            self.lib.g2l = pb
        else:
            self.lib.g2l = self.g2l_pf  # (a stub without the pass buffer: the in-place view as before)
        try:
            return self.lib.partial(layer, h, ids, w)
        finally:
            self.lib.g2l = keep

    def _sync_g2l_decode(self, layers) -> None:
        if self.ing is not None:
            self.ing.sync_g2l(list(layers), self.tier_of, self.tier, stream=torch.cuda.current_stream(self.dev))
            return
        for L in layers:
            li = self.lib.li[L]
            row = torch.full((self.n_experts,), -1, dtype=torch.int32)
            for l, e in enumerate(self.lib.experts[L]):
                if e >= 0 and self.tier_of[L, e] == self.tier:
                    row[e] = l
            self.lib.g2l[li].copy_(row.to(self.dev))

    #: v100-1225 (FORMHP-ROUND-TALLY): set before the rounds are recorded (a peer made without its constructor has none)
    count: Any = None

    def _count_layer(self, layer: int, ids, w) -> None:
        """What this layer's pass was handed: the experts of its rows, by the table that says which of them lie on this card."""
        if self.count is None:
            return
        try:
            self.count.launch(layer, [[(ids, w, self.lib.g2l[self.lib.li[layer]])]])
        except Exception as exc:  # noqa: BLE001 -- an instrument: nothing was launched, the round goes on without it
            self.count = None
            log(f"FORMHP-ROUND-TALLY OFF rank={self.rank}: layer {layer}: {type(exc).__name__}: {exc}")

    def _round_body(self, R: int) -> None:
        K, ep, st = self.K, self.ep, self.stream
        wk = self.lib.work_for(R)
        h, ids, w = self.h_buf[:R], self.ids_buf[:R], self.w_buf[:R]
        for layer in range(self.g.layers_per_round):
            if layer == 0:
                K.arm_wait(ep, h, ids, w, R, self.arm, self.words.data_ptr() + 8, st)
            else:
                K.wait(ep, layer, h, ids, w, R, st)
            out = self.lib.decode_into(wk, layer, h, ids, w)
            K.put(ep, layer, out, R, st)
            self._count_layer(layer, ids, w)
        self.h_state.copy_(self.d_state, non_blocking=True)

    def _arm_body(self, R: int) -> None:
        """formhp-idleloop-1112, the ARM half of the cold split: layer 0's armed wait with EXACTLY the arguments ``_round_body`` gives it, plus the
        state snapshot. A cold round replays this graph while no window has arrived; when layer 0 passes, the device has set the started word
        (words[1] = round + 1) and the snapshot lets Python read the verdict the same way it reads it after the hot round."""
        ep, st = self.ep, self.stream
        h, ids, w = self.h_buf[:R], self.ids_buf[:R], self.w_buf[:R]
        self.K.arm_wait(ep, h, ids, w, R, self.arm, self.words.data_ptr() + 8, st)
        self.h_state.copy_(self.d_state, non_blocking=True)

    def _cold_body(self, R: int) -> None:
        """formhp-idleloop-1112, the BODY half of the cold split: like ``_round_body``, only that layer 0 waits PLAIN (``K.wait``): it re-reads the same
        unconsumed request the armed wait saw -- same buffers, bit-identical (the shape of the 3080 driver's PeerRoundProgram) -- then decode_into +
        put per layer and the snapshot. Replayed only after layer 0 STARTED the round, so the GEMM chain never runs over zeros."""
        K, ep, st = self.K, self.ep, self.stream
        wk = self.lib.work_for(R)
        h, ids, w = self.h_buf[:R], self.ids_buf[:R], self.w_buf[:R]
        for layer in range(self.g.layers_per_round):
            K.wait(ep, layer, h, ids, w, R, st)
            out = self.lib.decode_into(wk, layer, h, ids, w)
            K.put(ep, layer, out, R, st)
            self._count_layer(layer, ids, w)
        self.h_state.copy_(self.d_state, non_blocking=True)

    def _memop_setup(self) -> None:
        """formhp-spinwait-1110 (E2') + formhp-ctxcas-1111 U6 (DECIDED 11.11.): the memop switch for THIS card. ``FLLIPER_FORMHP_MEMOP_CTX_V100_PATH`` names the mapping way of
        the CAS context: ``alloc`` (default, the decided way -- probe ctxcost_g0_1111 on r3 + r4: the plain cuMemAlloc window answers in ctx 2 of the same process by its UVA pointer,
        310 MiB per card) runs the shared switch exactly like the 3080; ``undecided`` keeps the spin loop with the named line "memop-ctx path undecided"; ``vmm`` answers named
        "path 'vmm' not implemented (code 15)". Nothing is ever silently off: every branch ends in the MEMOP line below."""
        mm = load_peermemop_lib()
        path = mm.v100_ctx_map_path()
        if path == "undecided":
            on, why = False, "memop-ctx path undecided"
        elif path == "vmm":
            on, why = False, "path 'vmm' not implemented (code 15)"
        else:                                   # alloc (default): the SAME switch as the 3080; ctx 2 takes this card's window pointer directly (UVA) -- the way is DECLARED (B1), the switch never guesses
            on, why = mm.peerwait_memop_setup(self.K, self.ep, self.dev, ctx_path="alloc")
        self.memop_on, self.memop_why = on, why
        if on:
            # ONE flip of the parked node by the host; the nodes of the later layers of a dead round are let go by the wait kernels (the device drain)
            cas = mm.cas_io(self.K.lib, int(self.dev.index or 0), int(self.win.dptr) + int(self.ep.req_flag_off))
            self.memop_release = mm.PeerWaitRelease(cas, int(self.ep.max_uses_per_window), name=f"rank{self.rank}", emit=log,
                                                    on_dead=self._memop_poisoned,
                                                    expect=mm.peerwait_expect(int(self.ep.counter_base), int(self.ep.layers_per_round),
                                                                              int(self.ep.max_uses_per_window)),
                                                    geom=(int(self.ep.counter_base), int(self.ep.layers_per_round), int(self.ep.max_uses_per_window)))
            self.words_np.release = self.memop_release
        log(f"{mm.PEERWAIT_TAG} MEMOP {'on' if on else 'off'} rank={self.rank} seat={self.seat} why={why} counter_base={int(self.ep.counter_base):#x} "
            f"L={int(self.ep.layers_per_round)} M={int(self.ep.max_uses_per_window)} req_flag_off={int(self.ep.req_flag_off)} (in-round + pre-armed "
            f"peer wait = stream memop on the request flag's parity bit + the kernel's loop as net; FLLIPER_FORMHP_PEERWAIT_MEMOP=0 = the loop only)")

    def _memop_poisoned(self, exc) -> None:
        """formhp-spinwait-1110 (review A4): EIN Code für alle Karten -- the V100 release dies exactly like the 3080 one: ONE ERROR line per boot, then the memop is switched OFF
        for every further capture. Host-side flags only (B1): the switch skips the device-side write while captured graphs still hold their nodes, so the drain of the graphs
        on this card keeps working; parked nodes are ended by the guard / the deadline, not by the release."""
        if getattr(self, "_memop_poison_logged", False):
            return
        self._memop_poison_logged = True
        mm = load_peermemop_lib()
        log(f"{mm.PEERWAIT_TAG} POISON rank={self.rank}: the release's compare-and-swap is dead ({type(exc).__name__}: {exc}) -- the memop is switched OFF for the captures from now "
            "on; graphs already captured keep their nodes, a parked node is then ended by the guard / the deadline, not by the release")
        en = getattr(getattr(self.K, "lib", None), "formhp_xchg_peerwait_memop_enable", None)
        if en is not None:
            try:
                en(int(self.dev.index or 0), None, 0, 0, 0, 0, None, 0)
            except BaseException:  # noqa: BLE001 -- the poison already spoke; a dying CUDA call must not hide it
                pass
        self.memop_on = False

    def _memop_report(self) -> None:
        if not self.memop_on:
            return
        mm = load_peermemop_lib()
        st = mm.peerwait_memop_state(self.K)
        if st is None:
            return
        on, nodes, err = st
        if err != 0 or not on:
            self.memop_on, self.memop_why = False, f"the driver refused cuStreamWaitValue32 (code {err}) at capture: loop only"
            log(f"{mm.PEERWAIT_TAG} MEMOP off rank={self.rank} why={self.memop_why}")
        else:
            log(f"{mm.PEERWAIT_TAG} MEMOP nodes rank={self.rank}: {nodes} memop node(s) queued in front of the in-round wait kernels")

    def _capture(self, buckets: Sequence[int]) -> None:
        self.ep.d_state = self.d_state.data_ptr()
        self.ep.abort_mirror = self.words.data_ptr()
        dry = self.K.K["FORMHP_ABORT_HOST_RELEASE"] << 56
        self._memop_setup()
        t0 = time.time()
        pool = None
        # formhp-v100eager-1109 (b1): what the buckets cost this card, MEASURED (free memory before / after each bucket's DecodeWork instance + graph, outside
        # any capture): the graph pool and the instances the capture creates; the instances made at init are in the expert plan (vram_plan decode term)
        free0 = free_prev = torch.cuda.mem_get_info(self.dev)[0]
        per_bucket: Dict[int, int] = {}
        mm = load_peermemop_lib()
        # formhp-idleloop-1112: the arm/body split is captured ONLY on the hot single-graph path -- memop ON keeps its wait nodes inside the round
        # graph, and the split exists to read a verdict BETWEEN the armed wait and the GEMM chain. The switch is the peer's own (module header).
        split_wanted = bool(getattr(self, "idle_split_on", False)) and not self.memop_on
        if bool(getattr(self, "idle_split_on", False)) and self.memop_on:
            self.idle_split_on, self.idle_split_why = False, "memop on"
        if getattr(self, "idle_split_on", False):
            self.idle_split_why = ""
        if not split_wanted:
            log(f"V100-IDLELOAD split off ({getattr(self, 'idle_split_why', '') or 'not decided'}): every bucket keeps the single hot round graph")
        with torch.cuda.stream(self.stream):
            for R in buckets:
                self.d_state.fill_(0)
                self.d_state[1] = dry  # DRY: every exchange kernel drains, the expert pass runs on zeros
                with mm.memop_gate_off(self.K):   # formhp-spinwait-1110: the eager warm-up queues no memop node (nobody sends it a request)
                    self._round_body(R)
                self.stream.synchronize()
                g = torch.cuda.CUDAGraph()
                with capture_guard(), torch.cuda.graph(g, pool=pool, stream=self.stream):
                    self._round_body(R)
                pool = g.pool()
                self.graphs[R] = g
                if self.memop_on:
                    pass   # the dry replay would run the captured memop nodes, which wait for a request: skipped (named once below), the eager dry run above passed
                else:
                    g.replay()  # dry replay: nothing communicated
                    self.stream.synchronize()
                    if int(self.hs_np[1]) != dry:
                        raise V100PeerError(f"dry replay of the rows-{R} graph left abort word {int(self.hs_np[1]):#x}")
                if split_wanted:
                    # formhp-idleloop-1112: the cold split of THIS bucket -- the SAME pattern as the round graph above (eager warm-up under the memop
                    # gate, capture into the shared pool, dry replay with the abort-word check), and INSIDE the same measurement window, so the
                    # V100-GRAPH-POOL line below counts the two extra graphs per bucket exactly like the hot one (their cost is not hidden).
                    try:
                        with mm.memop_gate_off(self.K):   # the eager warm-ups queue no memop node (nobody sends them a request)
                            self._arm_body(R)
                            self._cold_body(R)
                        self.stream.synchronize()
                        ga = torch.cuda.CUDAGraph()
                        with capture_guard(), torch.cuda.graph(ga, pool=pool, stream=self.stream):
                            self._arm_body(R)
                        pool = ga.pool()
                        gb = torch.cuda.CUDAGraph()
                        with capture_guard(), torch.cuda.graph(gb, pool=pool, stream=self.stream):
                            self._cold_body(R)
                        pool = gb.pool()
                        ga.replay()   # dry replays: split_wanted implies memop off, so the nodes run and drain on the dry word
                        self.stream.synchronize()
                        if int(self.hs_np[1]) != dry:
                            raise V100PeerError(f"dry replay of the rows-{R} arm graph left abort word {int(self.hs_np[1]):#x}")
                        gb.replay()
                        self.stream.synchronize()
                        if int(self.hs_np[1]) != dry:
                            raise V100PeerError(f"dry replay of the rows-{R} body graph left abort word {int(self.hs_np[1]):#x}")
                        self.arm_graphs[int(R)] = ga
                        self.body_graphs[int(R)] = gb
                    except Exception as exc:  # noqa: BLE001 -- the split is an addition: a failing capture names itself and the hot path serves on (no dead boot)
                        from flliper.srt.formhp_swallowed import note_poison

                        note_poison("formhp_v100_peer split capture", exc)
                        self.arm_graphs.clear()
                        self.body_graphs.clear()
                        self.idle_split_on = False
                        self.idle_split_why = f"capture failed at rows {int(R)}: {type(exc).__name__}: {exc}"[:200]
                        split_wanted = False
                        log(f"V100-IDLELOAD split off ({self.idle_split_why}): every bucket keeps the single hot round graph")
                _free = torch.cuda.mem_get_info(self.dev)[0]
                per_bucket[int(R)] = int(free_prev - _free)
                free_prev = _free
        self._memop_report()
        if self.memop_on:
            log(f"{mm.PEERWAIT_TAG} MEMOP rank={self.rank}: the dry replay of the captured round graphs is skipped (their memop nodes wait for a request); "
                f"the eager dry run of every bucket passed")
        self.graph_bytes = int(free0 - free_prev)
        self.graph_bucket_bytes = per_bucket
        self.graph_pool = pool   # v100-prefill-graph-1109: the prefill pieces are captured into THIS pool (never the PF2b stage's)
        log(f"captured {len(self.graphs)} round graphs (rows {sorted(self.graphs)}) in {time.time() - t0:.1f}s")
        top = sorted(per_bucket)[-4:]
        log(f"V100-GRAPH-POOL rank {self.rank} seat {self.seat}: {len(per_bucket)} buckets cost {self.graph_bytes / 2**20:.1f} MiB of the card (free memory "
            f"before/after the captures, graph pool + capture-time instances); the top rungs " + ", ".join(f"{r}: {per_bucket[r] / 2**20:.2f} MiB" for r in top)
            + " (formhp-v100eager-1109: the ladder's cost, measured; the plan's DecodeWork term is booked at init; "
            + f"formhp-v100vramconst2-1110: planned pool {int((getattr(self.lib, 'plan', None) or {}).get('graph_decode', 0)) >> 20} MiB)")

    # ---------------------------------------------------------------------------------------------------------------- prefill pieces
    # v100-prefill-graph-1109: the PREFILL PASS under CUDA graphs. A piece = the graph of (layer L, bucket B): piece wait -> prefill_into(B) -> put_pf. All
    # 48 x C pieces of a window are enqueued at once (PrefillGraphs.enqueue); the device spins gate the order. eager only as the NAMED defect path.
    def _pf_g2l(self) -> torch.Tensor:
        """The expert map the prefill pieces read: the PREFILL view of a mirror holder (S5d; updated IN PLACE by ``_sync_g2l_pf``, so a captured piece
        follows swaps), else the decode map. Capturing the decode map on a mirror holder would drop the mirrored experts from every prefill pass."""
        if self.pf_tiers:
            if self.g2l_pf is None:
                raise V100PeerError("prefill pieces: a mirror holder (prefill_tiers) without its prefill g2l view")
            return self.g2l_pf
        return self.lib.g2l

    def _pf_off_reason(self) -> Tuple[Optional[str], bool]:
        """(why the prefill pieces are not built, whether that is EXPECTED): expected = a prefill=False seat (no window ever comes); anything else is a
        defect path named at the boot and counted at every window."""
        if not self.prefill:
            return "prefill=False seat: no prefill window is ever sent here (the eager round refuses one by name)", True
        if not self.pfg.ladder:
            return "no prefill ladder: prefill_sub_chunk_rows <= max_decode_rows", False
        fmt, form = getattr(self.sel, "format", "?"), getattr(self.sel, "form", "?")
        if fmt == "nvfp4" and form == "grouped":
            return "form=grouped: ptrs rebuilt on swap (a captured piece would hold stale pointers); V1 gives the grouped form no prefill graph", False
        if not callable(getattr(self.lib, "prefill_into", None)) or not getattr(self.lib, "pf_graph", False):
            return f"form {fmt}/{form}: the experts class has no prefill_into (V1 covers nvfp4 fast)", False
        return None, False

    def _pf_attach(self) -> Any:
        """The kernel strand's module (the normal import) bound to this library; raises when the library or the module lacks the piece kernels, or when a number
        this file holds as a Python constant (state words, phases) differs from the kernel source's FORMHP_PF_* defines (read by ``protocol_constants``)."""
        pfk = load_pfkern_lib()
        self.pfk = pfk
        pf = pfk.attach(self.K.lib)
        for name, mine in (("FORMHP_PF_STATE_WORDS", PF_STATE_WORDS), ("FORMHP_PF_K", PF_K), ("FORMHP_PF_RDY", PF_RDY), ("FORMHP_PF_ERR", PF_ERR),
                           ("FORMHP_PF_REREADS", PF_REREADS), ("FORMHP_PF_REREAD_OK", PF_REREAD_OK), ("FORMHP_PF_PIECES", PF_PIECES),
                           ("FORMHP_PF_WINDOWS", PF_WINDOWS), ("FORMHP_PF_PREV_USE0", PF_PREV_USE0), ("FORMHP_PF_NCHUNKS", PF_NCHUNKS),
                           ("FORMHP_PF_PHASE_FULL", pfk.PF_PHASES["full"]), ("FORMHP_PF_PHASE_SPIN", pfk.PF_PHASES["spin"]), ("FORMHP_PF_PHASE_COPY", pfk.PF_PHASES["copy"])):
            if name in self.K.K and int(self.K.K[name]) != int(mine):
                raise V100PeerError(f"prefill piece constants drift: {name} is {self.K.K[name]} in the kernel source, this peer restates {mine}")
        return pf

    def _pf_endpoint(self) -> Any:
        """The piece endpoint: the decode endpoint's slot-0 offsets as ``_endpoint()`` set them (+ d_state / abort mirror from ``_capture``), the prefill partial
        width, no trace slots (a piece must not overwrite the decode round's trace), a deadline of at least 2 s (a chunk gap is 0.7-1.8 s); the slot strides
        and the credit flag of the eager layout come from ``g=`` (the kernel module's ``strides_from_geometry``)."""
        base = PeerEndpointC.from_buffer_copy(self.ep)
        base.part_bytes, base.src_bf16, base.trace = self.g.prefill_partial_bytes, 0, None
        base.deadline_ns = max(int(base.deadline_ns), PF_MIN_DEADLINE_NS)
        return self.pf.endpoint(base, pf_state_ptr=self.pf_state.data_ptr(), g=self.g, compact=self.pf_compact, hdr_rereads=3, consume_in_put=False)

    def _piece_body(self, L: int, B: int) -> None:
        """One piece: receive chunk k (the chunk index lives on the device, PF_K), the expert pass at the fixed width B on the static buffers, send."""
        pf, ep, st, lib = self.pf, self.ep_pf, self.stream, self.lib
        h, ids, w = lib.pf_h[:B], lib.pf_ids[:B], lib.pf_w[:B]
        self.pfk.wait_piece(pf, ep, L, h, ids, w, lib.pf_n, B, st, self.pf_phase)   # the shared piece wait (full | spin + FLUSH node)
        out = lib.prefill_into(L, h, ids, w, lib.pf_n, self._pf_g2l())
        pf.put_pf(ep, L, out, lib.pf_n, st)

    def _pf_dry_word(self) -> int:
        return self.K.K["FORMHP_ABORT_HOST_RELEASE"] << 56

    def _pf_dry_prepare(self) -> None:
        self.d_state.fill_(0)
        self.d_state[1] = self._pf_dry_word()   # DRY: every kernel drains (n_dev 0), the pass runs on masked rows
        self.pf_state.zero_()

    def _pf_dry_check(self, L: int, B: int) -> None:
        if int(self.d_state[1].item()) != self._pf_dry_word():
            raise V100PeerError(f"dry replay of the prefill piece (layer {L}, bucket {B}) left abort word {int(self.d_state[1].item()):#x}")

    @contextlib.contextmanager
    def _pf_capture_ctx(self, g: Any, pool: Any):
        """Capture on the round stream into the shared pool. The low-level begin / end (not ``torch.cuda.graph``): that one runs gc + empty_cache on every
        entry -- 288 times for the ladder; the peer does it once per bucket (``after_bucket``)."""
        with capture_guard():
            g.capture_begin(pool) if pool is not None else g.capture_begin()
            cause: Optional[BaseException] = None
            try:
                yield
            except BaseException as exc:  # noqa: BLE001 -- re-raised below; a failing capture_end must not hide it (review D5)
                cause = exc
                raise
            finally:
                try:
                    g.capture_end()
                except BaseException:  # noqa: BLE001
                    if cause is None:
                        raise

    def _pf_after_bucket(self, B: int) -> None:
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        # formhp-v100vramconst2-1110: the card's free memory before and after THIS bucket's capture (all its layers; after the warm-up temporaries went back
        # with empty_cache, never inside a capture), so the next boot shows whether the pool grows linearly with the piece count
        free = int(torch.cuda.mem_get_info(self.dev)[0])
        prev = getattr(self, "_pf_free_prev", None)
        if prev is None:
            return
        grow = (int(prev) - free) / 2**20
        self._pf_free_prev = free
        seen = getattr(self, "_pf_bucket_growth", None)
        if seen is None:
            seen = self._pf_bucket_growth = {}
        seen[int(B)] = grow
        n = self.g.layers_per_round
        log(f"V100-PF-BUCKET rank {self.rank}: bucket {B}: free {int(prev) >> 20} -> {free >> 20} MiB, growth {grow:.1f} MiB over {n} pieces "
            f"({grow / max(1, n):.3f} MiB per piece; plan {getattr(self.X, 'PF_POOL_MIB_PER_PIECE', 0.0)} per piece); buckets so far {len(seen)} of {len(self.pfg.ladder)}, "
            f"sum {sum(seen.values()):.1f} MiB")

    def _capture_prefill(self) -> None:
        """v100-prefill-graph-1109: right after the decode graphs (their pool is handed on), before the PF2b stage starts and before SERVING."""
        g = self.g
        self.pf, self.pf_state, self.ep_pf, self.pf_phase, self.pf_phase_why = None, None, None, "full", ""
        self._pf_last_round: Optional[int] = None
        self.pfg = PrefillGraphs(g.layers_per_round, self.v.get("prefill_buckets") or (), g.prefill_sub_chunk_rows, rank=self.rank, emit=log)
        why, expected = self._pf_off_reason()
        if why is None:
            try:
                self.pf = self._pf_attach()
                self.pf_state = torch.zeros(PF_STATE_WORDS, dtype=torch.int64, device=self.dev)
                self.pf_phase, self.pf_phase_why = self.pfk.phase_choice(can_flush=self.pfk.can_flush_remote_writes(int(self.dev.index or 0)))
                self.ep_pf = self._pf_endpoint()
                self._pf_g2l()
            except Exception as exc:  # noqa: BLE001 -- named, the defect path (eager, counted) serves
                why = f"kernels: {type(exc).__name__}: {exc}"[:300]
        if why is not None:
            self.pfg.off(why, expected=expected)
            return
        planned = self.X.prefill_graph_plan(self.lib.slab)
        self.pfg.static_mib = planned["static"] >> 20
        # formhp-v100vramconst2-1110: the plan's own pool estimate (layers x THIS seat's ladder x per piece), not the default ladder's
        planned_pool = int((getattr(self.lib, "plan", None) or {}).get("graph_prefill", planned["pool_est"]))
        self._pf_free_prev = int(torch.cuda.mem_get_info(self.dev)[0])   # the free memory before the first bucket (the per-bucket growth lines)
        self._pf_bucket_growth: Dict[int, float] = {}
        with torch.cuda.stream(self.stream):
            self.graph_pool = self.pfg.capture(
                self._piece_body, new_graph=torch.cuda.CUDAGraph, capture_ctx=self._pf_capture_ctx, prepare=self._pf_dry_prepare,
                sync=self.stream.synchronize, check=self._pf_dry_check, free_mib=lambda: torch.cuda.mem_get_info(self.dev)[0] >> 20,
                pool=self.graph_pool, after_bucket=self._pf_after_bucket)
            self.d_state.fill_(0)
            self.pf_state.zero_()
            self.stream.synchronize()
        refusal = self.pfg.join_refusal()   # formhp-v100eagerlive-1110: the biggest bucket missing = no fallback: refused by name, not eager
        if refusal is not None:
            log(f"{PFGRAPH_MARK} REFUSED rank={self.rank} seat={self.seat}: {refusal}")
            raise V100PeerError(f"{PFGRAPH_MARK} REFUSED: {refusal}")
        log(f"{PFGRAPH_MARK} ON rank={self.rank} seat={self.seat}: prefill pieces for buckets {list(self.pfg.ladder)} x {g.layers_per_round} layers; piece wait variant "
            f"'{self.pf_phase}' -- {self.pf_phase_why} ({self.pfk.PF_PHASE_ENV} overrides; spin = SPIN + cuStreamWaitValue32 FLUSH node + COPY), static buffers "
            f"{self.pfg.static_mib} MiB (booked), pool {self.pfg.pool_mib} MiB measured vs {planned_pool >> 20} MiB planned; "
            f"the effect line name=v100-pf-graph follows by window count (eager_prefill must stay 0)")
        if self.pf_phase == "full" and not self.pf_phase_why.startswith("forced"):
            log(f"{PFGRAPH_MARK} VISIBILITY rank={self.rank}: no receiver flush, payload visibility relies on writer fence (G6 open) -- {self.pf_phase_why}")

    def _pf_arm_words(self, round_no: Optional[int] = None, n_chunks: Optional[int] = None) -> None:
        """Before every WINDOW (not every round), on the round stream: the soft decline of the pre-armed layer-0 wait must go (a sticky ABORT would drain
        every piece), the chunk index and the shared-phase word start at 0. d_state[ROUND] already is the window's round. The credit memory
        (PF_PREV_USE) stays across CONSECUTIVE windows; when decode rounds (or an eager window) lay between, the host has collected every partial of the
        last window and the memory is dropped (review D2: it would age past the serial compare's half space after ~10 h of pure decode)."""
        self.d_state[1].fill_(0)
        self.pf_state[PF_K].fill_(0)
        self.pf_state[PF_RDY].fill_(0)
        if n_chunks is not None:   # review D1: the C enqueued below; the device compares it with the header of chunk 0 of every layer (0 = no check)
            self.pf_state[PF_NCHUNKS].fill_(int(n_chunks))
        last = getattr(self, "_pf_last_round", None)
        if round_no is not None and last is not None and int(round_no) != int(last) + 1:
            self.pf_state[PF_PREV_USE0: PF_PREV_USE0 + int(self.g.buffer_depth)].fill_(0)

    def _pieces_serve(self, dense0: int, n_chunks: int) -> bool:
        """Does a prefill piece serve this declined window? One verdict -- the geometry's ``is_prefill``, which since formhp-pfrefuse-v100-1110 IS the host's rule
        (wire rule + ``formhp_rows.window_class`` over the handshake's ladder): such a window is PREFILL on BOTH sides, the pieces take it and the partial rides the prefill
        format the geometry already names. The old per-side extras (own ``window_class`` call over ``self.graphs``, the ``partial_bytes_unequal`` escape) are gone --
        S4 removed that cause on the host's send entry too, so both sides agree without a second check."""
        return self.g.is_prefill(dense0, n_chunks)

    def _serve_prefill_window(self, round_no: int, hdr_word: int, hdr_chunk: int, n_chunks: int) -> bool:
        """The serve loop's soft branch for a window the armed decode graph declined (chunks / rows): True = this window was served under the prefill
        graph pieces (the round is consumed); False = the caller runs the eager round (a decode window without a graph -- not ours -- or the named
        DEFECT PATH, which is counted here: eager_prefill)."""
        dense0, _n0, _compact = split_prefill_header(hdr_word)
        if not self._pieces_serve(dense0, n_chunks):
            return False            # a decode-class window without a graph: the serve loop names it rows_gt_buckets
        from flliper.srt import formhp_fresh_fill as _fresh

        _fresh.begin(dense0, f"rank {self.rank}")            # FORMHP-FRESH-FILL: nothing unless the switch is on (this card's pieces run from recordings: only the page behind its rows without memory)
        pfg = self.pfg
        if pfg is None:
            self._eager_cause = "prefill_defect:no_pfg"
            return False
        if not self.prefill:
            self._eager_cause = "prefill_defect:seat_prefill_off"
            return False            # a prefill=False seat: the eager round refuses the window by name
        if hdr_chunk != 0:
            raise V100PeerError(f"prefill window round {round_no}: the declined request is chunk {hdr_chunk}, expected chunk 0")
        if n_chunks < 1 or (n_chunks - 1) // self.g.buffer_depth >= self.g.max_uses_per_window:
            # review D3: a header that announces more chunks than the use counter holds is refused BEFORE a million replays are enqueued; the eager round
            # raises it by name (Geometry.use) and the window is counted as a defect-path window
            self._eager_cause = "prefill_defect:n_chunks_budget"   # formhp-v100eagerlive-1110: the serve loop's live line names it
            pfg.note_eager(f"n_chunks {n_chunks} outside the window's use budget (buffer_depth {self.g.buffer_depth}, max_uses_per_window "
                           f"{self.g.max_uses_per_window})", dense0, n_chunks)
            self._eager_noted = True   # the shared note_eager wrote this window's live line: _eager_live only counts it (no second line)
            return False
        B, why = pfg.route(dense0, n_chunks)
        if B is None:
            self._eager_cause = f"prefill_defect:{pfg.route_key}"
            pfg.note_eager(why, dense0, n_chunks)
            self._eager_noted = True   # (as above)
            return False
        if pfg.route_up_from:
            pfg.note_up(pfg.route_up_from, B)   # formhp-v100eagerlive-1110: served in a larger captured bucket (counted, named once per own bucket)
        t0 = time.perf_counter()
        pieces = self._prefill_window(round_no, B, n_chunks)
        t1 = self._t_done_prev = time.perf_counter()   # the next peer-round-gap starts here, not at the decode round before the window
        self._pf_last_round = round_no
        _d, n0, compact0 = split_prefill_header(hdr_word)
        line = pfg.note_window(B, dense0, n_chunks, pieces, win_ms=(t1 - t0) * 1e3, hit0=n0 if compact0 else dense0)
        if line:
            log(line)
        return True

    def _prefill_window(self, round_no: int, B: int, n_chunks: int) -> int:
        """Enqueue every piece of one window (layers x chunks, in the host's order) behind the declined round, one event, ONE wait. No per-layer or
        per-chunk Python: the spins in the pieces gate the order and the credit."""
        self.words_np[0] = 0
        # review B1: the armed layer-0 wait DECLINED, so ``started`` was never set -- without it ``_wait_round`` would answer a requested shutdown with a SOFT stop
        # that the in-window waits ignore (a 300 s hang, then an error instead of the orderly end). Marked in-round, it writes the hard PEER_GONE word.
        self.words_np[1] = round_no + 1
        with torch.cuda.stream(self.stream):
            self._pf_arm_words(round_no, n_chunks)
            n = self.pfg.enqueue(B, n_chunks)
            self.h_state.copy_(self.d_state, non_blocking=True)
            ev = torch.cuda.Event(blocking=True)
            ev.record(self.stream)
        gone = self._wait_round(round_no, ev)
        st = [int(x) for x in self.hs_np[:8]]
        if st[1] != 0:
            self._pf_window_failed(round_no, st, gone, n_chunks)
        return n

    def _pf_window_failed(self, round_no: int, st: Sequence[int], gone: Optional[str], n_chunks: Optional[int] = None) -> None:
        """A window that ended with an abort word: the host going away is an orderly end (as in the eager round's waits), anything else names itself."""
        K = self.K
        ab = st[1]
        reason = ab >> 56
        if gone is not None and reason in (K.K["FORMHP_ABORT_PEER_GONE"], K.K["FORMHP_ABORT_HOST_RELEASE"]):
            if gone == SHUTDOWN_REASON:
                raise V100PeerStop(f"prefill window round {round_no}: {gone}")
            raise V100PeerError(f"prefill window round {round_no}: host gone while waiting ({gone})")
        names = {v: k for k, v in K.K.items() if k.startswith("FORMHP_ABORT_") and k not in ("FORMHP_ABORT_MIRROR_BYTES", "FORMHP_ABORT_MAX_PARTICIPANTS")}
        raise V100PeerError(f"prefill window round {round_no} aborted on the device: {names.get(reason, reason)} who={(ab >> 48) & 0xFF} seq={ab & ((1 << 48) - 1)} "
                            f"last_code={st[2]} last_value={st[3]:#x} wait_ns={st[4]} hdr={st[K.st_hdr]:#x} piece_error={self._pf_err_name()}"
                            + self._pf_drift_text(st, n_chunks) + (f" (host: {gone})" if gone else ""))

    def _pf_drift_text(self, st: Sequence[int], n_chunks: Optional[int]) -> str:
        """NCHUNKS_DRIFT names the C this peer enqueued and the C the header announced (the diagnostic word ``hdr`` = chunk << 32 | n_chunks)."""
        if self._pf_err_name() != "NCHUNKS_DRIFT":
            return ""
        return f" expected_C={n_chunks if n_chunks is not None else '?'} reported_C={int(st[self.K.st_hdr]) & 0xFFFFFFFF}"

    def _pf_err_name(self) -> str:
        """The first piece error the kernels wrote into pf_state[PF_ERR] (FORMHP_PF_ERR_*, named by the kernel module's ``err_names``); '-' when none."""
        try:
            code = int(self.pf_state[PF_ERR].item())
        except Exception:  # noqa: BLE001 -- a diagnostic never hides the abort
            return "unreadable"
        return "-" if code == 0 else f"{getattr(self.pf, 'err_names', {}).get(code, code)}"

    def _pf_device_counters(self) -> None:
        """At the end of the peer (never on the round path): the device-side counters of the pieces into the FEATURE-EFFECT line -- finished pieces / windows
        (must equal the host's own counts), header re-reads and the re-reads that saved a window, the first piece error."""
        pfg = getattr(self, "pfg", None)
        if pfg is None or getattr(self, "pf_state", None) is None:
            return
        try:
            w = [int(x) for x in self.pf_state.cpu()]
            pfg.dev = {"pieces": w[PF_PIECES], "windows": w[PF_WINDOWS], "hdr_rereads": w[PF_REREADS], "hdr_reread_ok": w[PF_REREAD_OK], "err": self._pf_err_name()}
        except Exception:  # noqa: BLE001 -- the instrument never stops the peer
            pass

    # ---------------------------------------------------------------------------------------------------------------- control
    def _ctl_record_due(self, round_no: Optional[int] = None) -> bool:
        """Is the pending record flagged AND due at THIS seat's round count (formhp-round-stamp-1111)? A COMMIT whose stamp
        lies ahead holds: it is not applied, not acked, and it holds no round -- the next boundary re-checks. A seat without
        a round count (``round_no`` None) applies immediately."""
        c = self.ctl
        if not seq_not_older(self.win.read_u32(c["inbox_flag"]), (self.cb + self.n_applied + 1) % SEQ_MODULUS):
            return False
        h = c["inbox_header"]
        stamp = self.win.read_u32(h + 24) | (self.win.read_u32(h + 28) << 32)
        return stamp_due(stamp, round_no)[0]

    def _ctl_arm_off(self, round_no: Optional[int]) -> int:
        """formhp-round-stamp-1111 (review A1): arm[0] for the next arming. The kernel reads ONLY flag + kind word, never the stamp
        (``formhp_xchg_kernels.cu`` request path: any flagged non-PREPARE record declines with SOFT_CTRL) -- while a STAMPED record
        still holds, arm blind (-1 = "no control", the kernel's idle convention): the rounds below R run instead of declining into
        a dead loop until ``FormhpPeerDeadline``. Nothing pending: the plain flag (the ack-event watch stays armed). At round R the
        boundary applies the record before the next arming (``_apply_control`` runs at the loop head, ahead of the arm words)."""
        c = self.ctl
        flag = int(c["inbox_flag"])
        if not seq_not_older(self.win.read_u32(flag), (self.cb + self.n_applied + 1) % SEQ_MODULUS):
            return flag
        h = c["inbox_header"]
        stamp = self.win.read_u32(h + 24) | (self.win.read_u32(h + 28) << 32)
        return flag if stamp_due(stamp, round_no)[0] else -1

    def _apply_control(self, round_no: Optional[int] = None) -> int:
        """`round_no` = the serve loop's own round count (after ``_skipped_rounds`` catch-up -- the count that matches the
        host cursor). formhp-round-stamp-1111: apply only records due at THIS round; a held record waits for its boundary.
        formhp-einecode R3c: with ``self.control`` (the default) the records are applied by the 3080's ``PeerControl`` over this seat's CPU mapping of its window
        (:class:`formhp_v100_exchange.V100ControlExchange`), the V100's own steps behind ``V100ControlHooks``; ``FLLIPER_FORMHP_V100_PEERCONTROL=0`` = the V100's own path below,
        the named fallback."""
        c = self.__dict__.get("control")
        if c is None:
            return V100Peer._apply_control_own(self, round_no)   # (an explicit call: a test stand-in of the peer has no bound method)
        if round_no is not None:
            self._ctl_round = round_no
        try:   # formhp-buffer-swap-1119 7.2: the load thread and the control records never interleave
            from flliper.srt.layers.moe import formhp_bufswap_peer as _bsp_l

            with _bsp_l._PEER_LOCK:
                n = c.apply_pending()
        except ImportError:
            n = c.apply_pending()
        try:   # formhp-buffer-swap-1119 S5c: this member's buffer-swap loads (the round boundary is the event, no thread)
            from flliper.srt.layers.moe import formhp_bufswap_peer as _bsp

            _bsp.v100_tick(self)
        except Exception as exc:  # noqa: BLE001 -- named once per kind, never a round's failure
            _said = self.__dict__.setdefault("_bufswap_said", set())
            if type(exc).__name__ not in _said:
                _said.add(type(exc).__name__)
                log(f"FORMHP-BUFSWAP V100 tick failed: {type(exc).__name__}: {exc}")
        return n

    def _apply_control_own(self, round_no: Optional[int] = None) -> int:
        """The V100's OWN control application (the fallback ``FLLIPER_FORMHP_V100_PEERCONTROL=0``): ``_apply_one`` / ``_ack`` / ``_settle`` below."""
        n = self._finish_inflight()
        while self._inflight is None and self._ctl_record_due(round_no):
            n += self._apply_one(round_no)
        return n

    # ---- state shared with PeerControl: the applied count and the record in flight live in ONE place -- the control when there is one, the seat's own attributes otherwise
    @property
    def n_applied(self) -> int:
        c = self.__dict__.get("control")
        return int(c.n_applied) if c is not None else int(self.__dict__.get("_n_applied_own", 0))

    @n_applied.setter
    def n_applied(self, v: int) -> None:
        c = self.__dict__.get("control")
        if c is not None:
            c.n_applied = int(v)
        else:
            self.__dict__["_n_applied_own"] = int(v)

    @property
    def _inflight(self):
        c = self.__dict__.get("control")
        return c._inflight if c is not None else self.__dict__.get("_inflight_own")

    @_inflight.setter
    def _inflight(self, v) -> None:
        c = self.__dict__.get("control")
        if c is not None:
            c._inflight = v
        else:
            self.__dict__["_inflight_own"] = v

    def _pop_jumped(self) -> bool:
        """``PeerControl.ctl_jumped``: the seat skipped rounds in a catch-up since the last stamped record (read AND cleared: the marker belongs to ONE application)."""
        v = bool(getattr(self, "_ctl_jumped_since_apply", False))
        self._ctl_jumped_since_apply = False
        return v

    def _arm_want(self) -> int:
        """formhp-ackevent-1107: arm word 1 = the next record wanted, plus the kernel's idle-control-event bit (the armed spin watches the inbox
        itself and leaves softly on a pending COMMIT / LAND -- ``FORMHP_PEER_ARM_EVENT_SHIFT``). Off: a library without the event, the switch
        FLLIPER_FORMHP_PEER_ACK_RELEASE=0, or a swap job in flight (its record is the outstanding one: nothing new can be pending). With a job
        in flight the swap thread acks it AT ITS COMPLETION (``_ack_at_completion``) and releases the idle wait (``_release_idle_for_done_job``); the
        boundary that follows clears ``_inflight`` and re-arms with the bit -- the next COMMIT is then seen by the kernel itself.

        formhp-v100ack-1111: the SECOND bit (``FORMHP_PEER_ARM_PREPARE_SHIFT``) rides INSIDE the same conditions -- capability, the state checks
        and the R2 loop brake are shared -- and adds its own switch FLLIPER_FORMHP_V100_IDLE_PREPARE (default on): with it the idle spin also
        leaves on a pending PREPARE, so the swap job starts on the record's arrival (its ack still goes at the job's end)."""
        want = (self.cb + self.n_applied + 1) % SEQ_MODULUS
        ev = self.K.idle_ctrl_event
        if ev is not None and self._inflight is None and ack_release_on() and want != self._ev_suppress_want:
            want |= 1 << ev[0]
            pb = getattr(self.K, "idle_prepare_bit", None)
            if pb is not None and idle_prepare_on():
                want |= 1 << int(pb)
        return want

    def _armed_without_event_bit(self) -> bool:
        """formhp-einecode-a1-1112: the round now armed was armed WITHOUT the kernel's idle-control-event bit (a job was in flight at arm time) although the
        next arm would carry it: ``arm_h[1]`` is the word the serve loop armed with and stays untouched until the wait returns. False without the
        capability / with the switch off / under the R2 suppression of the wanted record (those arms never carry the bit, a release would loop)."""
        try:
            ev = self.K.idle_ctrl_event
            if ev is None or not ack_release_on():
                return False
            if (self.cb + self.n_applied + 1) % SEQ_MODULUS == self._ev_suppress_want:
                return False
            return not ((int(self.arm_h[1]) >> int(ev[0])) & 1)
        except Exception:  # noqa: BLE001 -- a release is an optimisation of the wait, the boundary of the next round acks anyway
            return False

    def _armed_blind(self) -> bool:
        """formhp-nohalt-1120: the round now armed was armed with arm[0] = -1 (``_ctl_arm_off``: a stamped record held at arm time), so the kernel's
        idle spin does not watch the control inbox. False when unreadable."""
        try:
            return int(self.arm_h[0]) == -1
        except Exception:  # noqa: BLE001
            return False

    def _release_idle_for_done_job(self) -> None:
        """formhp-ackevent-1107 (review R1): a LAND / PREPARE finished on the swap thread and its ack waits for the boundary -- release the idle armed
        wait softly (CTRL; an in-round wait ignores a soft mirror word) BY EVENT (the swap thread calls this at its completion, ``_wait_round`` once
        right after it armed: a job that finished before the wait has no completion left). The kernel cannot see this case (nothing is pending in
        the inbox: the record counts as applied). Under ``_idle_lk``; nothing when no idle wait is in progress, the layer 0 started, or another
        word (stop / gone / an earlier release) is already in the mirror. Never raises.

        formhp-idleloop-1112 I3B5: also the wake of a round thread BLOCKED in its idle wait (``_idle_block``): the job's boundary (``_finish_inflight``) must run, nothing is armed to release."""
        if self._idle_ctx is None:   # nothing armed to release: a BLOCKED round thread is what this completion has to bring back (ctx set = ``_wait_round`` / the release below does it, no wake step per round)
            self._wake_poke()
        try:
            with self._idle_lk:
                ctx, inf = self._idle_ctx, self._inflight
                if ctx is None:
                    return
                if inf is None:
                    # formhp-einecode-a1-1112: the job's early ack (waiter thread, ``_ack_at_completion`` -> ``PeerControl._finish_inflight``) has
                    # ALREADY cleared ``_inflight``; the spin was armed while the job ran, i.e. WITHOUT the event bit, so the COMMIT that follows
                    # its LAND lies in the inbox unseen by the kernel until the next request (held decode: "peer-ack decode is held"). Release softly
                    # then too -- the boundary re-arms WITH the bit (``_arm_want``) and the kernel sees the next record itself. Only when that re-arm
                    # WILL carry the bit (event capability, switch on, no R2 suppression), else the release would be a relaunch loop.
                    if not self._armed_without_event_bit():
                        return
                elif not inf[2].done.is_set():
                    return
                want, seq0 = ctx
                if int(self.words_np[1]) == want or int(self.words_np[0]) != 0:
                    return
                self.words_np[0] = (self.K.soft_reason << 56) | (self.K.soft_ctrl << 48) | seq0
        except Exception:  # noqa: BLE001 -- the boundary of the next round acks it
            pass
    def _ctl_ack_due(self) -> bool:
        """formhp-ackfrist-1107: is a record pending that this peer would ack at once if its boundary ran now (a COMMIT / LAND, not a
        PREPARE -- ``kind_holds_rounds``)? Two reads of the own window through the CPU mapping (no CUDA call), the 3080s'
        ``PeerControl.ack_due``. Boot 230v5m 07.11.: the 3080s acked record 501 at once (``FORMHP-SWAP-PEER commit ... ``) but the
        V100 waited armed for the next request -- three minutes later the host died on ``table record 501 not acked``."""
        if self._inflight is not None or not ack_release_on():
            return False
        c = self.ctl
        if not seq_not_older(self.win.read_u32(c["inbox_flag"]), (self.cb + self.n_applied + 1) % SEQ_MODULUS):
            return False
        # formhp-round-stamp-1111: held records (stamp ahead of this seat's round) are due NOT and release nothing
        h = c["inbox_header"]
        stamp = self.win.read_u32(h + 24) | (self.win.read_u32(h + 28) << 32)
        if not stamp_due(stamp, getattr(self, "_ctl_round", None))[0]:
            return False
        return kind_holds_rounds(self.win.read_u32(h + 8))

    def _note_pending_prepare(self, rec: int) -> Optional[float]:
        """formhp-v100ack-1111: the idle spin of THIS peer also left on a PENDING PREPARE (second opt-in bit; boot 4: record 490 / Job 84 waited
        ~4.5 s for the next request while the same jobs before took 83-92 ms). Is the pending record a PREPARE (header kind read like
        :meth:`_ctl_ack_due`)? Stamp the moment the exit was SEEN (CLOCK_MONOTONIC seconds -- the same clock the ACK-TS carries) and return it;
        None for every other case (no record pending, COMMIT / LAND, a job in flight). Never raises."""
        try:
            if self._inflight is not None:
                return None
            c = self.ctl
            if not seq_not_older(self.win.read_u32(c["inbox_flag"]), rec):
                return None
            if int(self.win.read_u32(c["inbox_header"] + 8)) != KIND_PREPARE:
                return None
            return time.monotonic()
        except Exception:  # noqa: BLE001 -- the instrument never stops the boundary
            return None

    def _log_prepare_event(self, rec: int, t_seen: float) -> None:
        """formhp-v100ack-1111: one line per PREPARE the idle spin took by EVENT, seen/applied around the boundary's ``_apply_control()`` (the
        job goes to the swap thread there, its ack follows at the job's end as always). ~75 lines per run -- no rate limit, same ``log()`` as
        the ACK-EVENT line."""
        t_applied = time.monotonic()
        self.stats["prepare_event"] = self.stats.get("prepare_event", 0) + 1
        log(f"FORMHP-V100-PREPARE-EVENT rank={self.rank} seat={getattr(self, 'seat', '?')} record={rec} seen={t_seen:.6f} "
            f"applied={t_applied:.6f} apply_ms={(t_applied - t_seen) * 1e3:.2f} (CLOCK_MONOTONIC s, dieselbe Uhr wie der ACK-TS; "
            "the idle spin left on the pending PREPARE itself, no host tick)")

    def _finish_inflight(self) -> int:
        """formhp_control.PeerControl._finish_inflight: close a LAND / PREPARE whose swap-thread job finished (the record already counts
        as applied: the host keeps it outstanding until the ack, the map did not change); its error is raised by name.
        formhp-v100-room-1106: a job the card could not serve (``h.nack``) is acked as REFUSED (NACK_FP + detail) -- the peer serves on,
        its map unchanged, and the host leaves the experts where they are.
        formhp-v100-t2events-1107 (Takt-Audit point 3): the ack itself is normally GONE already -- the swap thread wrote it at the job's completion
        (:meth:`_ack_at_completion`, event, not boundary); this boundary then only clears the in-flight record. It acks here (as before) when the
        swap thread could not (no stream yet, a library without it) -- :meth:`_settle` books and acks exactly once."""
        inf = self._inflight
        if inf is None or not inf[2].done.is_set():
            return 0
        seq, fp_after, h = inf
        self._inflight = None
        if getattr(h, "nack", None) is None and h.error is not None:
            raise V100PeerError(f"{h.kind} job {h.job} (record {seq}) failed on the swap thread: {type(h.error).__name__}: {h.error}") \
                from h.error
        self._settle(seq, fp_after, h)   # waits for the swap thread's settle (same lock) when it is mid-ack: False then, but ack_exc is set
        exc = getattr(h, "ack_exc", None)   # review A1: read AFTER the settle -- before it the swap thread may not have stored its error yet
        if exc is not None:   # the swap thread's ack failed (fingerprint mismatch / copy error): raised by name here, as the boundary ack did
            raise exc
        return 1

    def _settle(self, seq: int, fp_after: bytes, h: Any, stream: Any = None) -> bool:
        """Book and ack a finished LAND / PREPARE EXACTLY once (the swap thread at its completion or the boundary, whoever comes first; one lock).
        ``stream`` = the stream the ack travels on: the swap thread passes ITS stream (the round stream is busy inside a graph replay, and an
        idle armed round never ends on its own -- synchronizing it from here would block); the boundary passes None (the round stream, as before).
        False = nothing done (acked already, or a job error the boundary raises). An error of the swap thread's own ack is kept in ``h.ack_exc``."""
        with self._settle_lk:
            if getattr(h, "acked", False):
                return False
            if getattr(h, "nack", None) is None and h.error is not None:
                return False
            h.acked = True
            try:
                if h.kind == "STAGE":   # pf2b-v100stage-1109: no ack bell (taktfix B2 rings for PREPARE only), its own counter
                    V100Peer._settle_book(self, h)
                    self._ack(seq, fp_after, f"STAGE job {h.job}" + (f" REFUSED (NACK): {h.nack}" if h.nack is not None else
                                                                    f" done in {h.ms:.1f} ms on the stage's order thread"),
                              count=False, nack=(h.nack_detail if h.nack is not None else None), stream=stream, prepare=False)
                    return True
                if h.kind == "ROWS":   # v100lend-peer-1110: the lend thread's record -- no ack bell kind of its own, its own counters
                    V100Peer._settle_book(self, h)
                    self._ack(seq, fp_after, f"ROWS job {h.job}" + (f" REFUSED (NACK): {h.nack}" if h.nack is not None else
                                                                   f" done in {h.ms:.1f} ms on the lend thread (released_mib={getattr(h, 'released_mib', 0.0):.1f})"),
                              count=False, nack=(h.nack_detail if h.nack is not None else None), stream=stream, prepare=False)
                    return True
                if getattr(h, "nack", None) is not None:
                    self._ack(seq, fp_after, f"{h.kind} job {h.job} REFUSED (NACK): {h.nack}", count=False, nack=h.nack_detail, stream=stream,
                              prepare=h.kind != "LAND")
                    return True
                V100Peer._settle_book(self, h)
                self._ack(seq, fp_after, f"{h.kind} job {h.job}, {len(h.items)} expert(s) of tier {self.tier} in {h.ms:.1f} ms on the swap thread"
                          + (f" ({len(h.reuse)} reused)" if h.reuse else ""), count=False, stream=stream, prepare=h.kind != "LAND")
            except BaseException as exc:  # noqa: BLE001
                if stream is None:
                    raise
                h.ack_exc = exc   # the swap thread cannot raise into the serve loop: the boundary does, by name
            return True

    def _settle_book(self, h: Any) -> None:
        """The bookkeeping of a finished job that is NOT its answer (formhp-einecode R3c: one body for the V100's own ``_settle`` and for ``PeerControl.settle_hook``): the STAGE / ROWS
        counters, the swap counters of a served LAND / PREPARE and the landed-copy book. A job refused (``nack``) books nothing here (the answer counts the NACK); a job that raised
        books nothing (the boundary raises it by name)."""
        if h.kind == "STAGE":
            sg = self.stats.setdefault("stage", {"acks": 0, "nacks": 0, "ms": 0.0})
            sg["nacks" if h.nack is not None else "acks"] += 1
            sg["ms"] = round(sg["ms"] + float(h.ms), 3)
            return
        if h.kind == "ROWS":
            rw = self.stats.setdefault("rows", {"acks": 0, "nacks": 0, "ms": 0.0})
            rw["nacks" if h.nack is not None else "acks"] += 1
            rw["ms"] = round(rw["ms"] + float(h.ms), 3)
            return
        if getattr(h, "nack", None) is not None:
            return
        sw = self.stats["swap"]
        sw["landed" if h.kind == "LAND" else "prepared"] += len(h.items) - len(h.reuse)
        sw["reused"] += len(h.reuse)
        sw["land_ms" if h.kind == "LAND" else "prepare_ms"] += round(h.ms, 3)
        if h.kind == "LAND":
            for L, e in list(h.landed) + sorted(h.reuse):
                self._landed_by[(int(L), int(e))] = int(h.job)

    def _swap_done(self, h: Any, t_done: float) -> None:
        """PeerSwapData's ``on_done``, on the swap thread right after a job's ``done``: the completion acks the job (the EVENT, not the next boundary) and releases
        the idle armed wait (formhp-ackevent-1107 review R1: the wait would sleep on until a request came, the host waits for this ack)."""
        self._ack_at_completion(h, t_done)
        self._release_idle_for_done_job()

    def _job_effect_lines(self, h: Any) -> None:
        """The FEATURE-EFFECT / instrument lines of a finished job (the lane's halves, the vis flushes, the exact-table landing, a refusal) -- NOT its answer. One body for the V100's own
        ``_ack_at_completion`` (at the job's end, on its thread) and for ``PeerControl.settle_hook`` (right before the answer)."""
        n_lane = int(getattr(h, "n_bar", 0))
        ing_ = getattr(self, "ing", None)
        if n_lane and getattr(h, "nack", None) is None and getattr(h, "error", None) is None and getattr(self, "lane", None) is not None:
            # FEATURE-EFFECT formhp-v100-lane-1107: the halves that crossed the lane in this job, bytes and rate
            nb, ms = n_lane * self.lane.nb, max(float(h.ms), 1e-9)
            sw, d = self.stats["swap"], "down" if h.kind == "LAND" else "up"
            sw["lane_landed" if h.kind == "LAND" else "lane_prepared"] = sw.get("lane_landed" if h.kind == "LAND" else "lane_prepared", 0) + n_lane
            sw[f"lane_bytes_{d}"] = sw.get(f"lane_bytes_{d}", 0) + nb
            sw["lane_land_ms" if h.kind == "LAND" else "lane_prepare_ms"] = round(sw.get("lane_land_ms" if h.kind == "LAND" else "lane_prepare_ms", 0.0) + ms, 3)
            log(f"FORMHP-V100-LANE-EFFECT rank {self.rank} seat {self.seat} {h.kind} job {h.job}: {n_lane} half(s) over the lane ({d}, {nb / 2**20:.1f} MiB in {ms:.1f} ms = "
                f"{nb / 2**20 / max(ms / 1e3, 1e-9):.0f} MiB/s); totals landed={sw.get('lane_landed', 0)} prepared={sw.get('lane_prepared', 0)} bytes down={sw.get('lane_bytes_down', 0)} "
                f"up={sw.get('lane_bytes_up', 0)} checksum_nacks={sw.get('lane_checksum_nacks', 0)}")
            if self.vis is not None:  # formhp-v100-visibility-1107 FEATURE-EFFECT: flushes / re-reads (and what they saved) of this card
                log(self.vis.effect_line())
        if h.kind == "LAND" and callable(getattr(ing_, "exact_effect_line", None)):
            # formhp-relocfast-1109 FEATURE-EFFECT: how this job's experts landed (exact table vs per-expert checkpoint read) and at what rate
            line = ing_.exact_effect_line(f"rank={self.rank} seat={self.seat} job={h.job} n={len(h.items)} ms_per_expert={float(h.ms) / max(1, len(h.items)):.1f}")
            if line:
                log(line)
        if getattr(h, "nack", None) is not None:
            log(f"swap thread: {h.kind} job {h.job} REFUSED: {h.nack}")

    def _ctl_settle(self, h: Any) -> None:
        """``PeerControl.settle_hook`` (R3c): the V100's bookkeeping of a finished job, once, right before its answer -- the instrument lines, then the counters and the landed-copy book
        (the next COMMIT's ``pre_commit`` reads ``_landed_by``: it is set before the host can see the ack). A job that raised books nothing (the boundary raises it by name)."""
        if getattr(h, "nack", None) is None and getattr(h, "error", None) is not None:
            return
        V100Peer._job_effect_lines(self, h)   # (explicit: a test stand-in of the peer has no bound method)
        V100Peer._settle_book(self, h)

    def _vis_flush(self, path: str) -> bool:
        """formhp-v100-visibility-1107: the receiver's VISIBILITY step (Fix A of pdflip/bar1_lanes, part 2) -- after the record / flag that announces
        bytes the 5090 wrote into this card's BAR1 (its fence read made them ARRIVE) and before the first read of them. No-op without ``vis``."""
        v = self.vis
        return bool(v is not None and v.flush(path))

    def _ack_at_completion(self, h: Any, t_done: float) -> None:
        """formhp-v100-t2events-1107 (Takt-Audit point 3): the swap thread acks the job it just finished -- the EVENT (``h.done``),
        not the next round boundary (up to one round, 18-45 ms busy; on an idle peer the release of the armed wait plus a kernel exit). Only the
        in-flight job of THIS record; anything that stops it (no swap stream, a stub) leaves the ack to the boundary, named.
        formhp-einecode R3c: with ``self.control`` the answer is PeerControl's (its waiter thread at ``h.done``; the bookkeeping = ``settle_hook``) -- nothing here."""
        if self.__dict__.get("control") is not None:
            return
        V100Peer._job_effect_lines(self, h)   # (explicit: a test stand-in of the peer has no bound method)
        try:
            inf = self._inflight
            if inf is None or inf[2] is not h:
                return
            if self._settle(inf[0], inf[1], h, stream=self.swap_stream):
                us = (time.perf_counter() - t_done) * 1e6
                ev_note("peer-ack-at-completion", us / 1e3)
                try:   # formhp-relocev-1109 S1b: the same FORMHP-PEER-ACKNOW line the 3080 writes (an instrument: never part of the ack; only for an ack that really went out)
                    if getattr(h, "ack_exc", None) is not None:
                        return
                    n = self.stats["swap"]["acknow"] = self.stats["swap"].get("acknow", 0) + 1
                    if n <= 4 or n % 256 == 0:
                        log(f"FORMHP-PEER-ACKNOW seat={getattr(self, 'seat', '?')} kind={getattr(h, 'kind', '?')} seq={inf[0]} done_to_ack_us={us:.0f} cache=n/a (the V100 digests "
                            f"its host-side map: no device read; acked from the swap thread at the job's end) acknow={n}")
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001 -- the boundary acks it (as before this change)
            log(f"swap thread: ack at completion not possible for {getattr(h, 'kind', '?')} job {getattr(h, 'job', '?')} "
                f"({type(exc).__name__}: {exc}) -- the round boundary acks it")

    def _nack_detail(self, L: int, e: int) -> Tuple[int, int, int, int]:
        """(layer, expert, local capacity, held) of a refusal -- 0 where the ingest is absent."""
        try:
            cap = int(self.ing.capacity(int(L))) if self.ing is not None else 0
            held = len(self.ing.holds(int(L))) if self.ing is not None else 0
        except Exception:  # noqa: BLE001 -- a layer outside the card: the detail without the counts
            cap = held = 0
        return int(L), int(e), cap, held

    def _release_orphans(self, job: int, keep: Optional[set] = None) -> int:
        """formhp-v100-room-1106: the copies a LAND of an OLDER cascade job left here without a COMMIT (the host dropped that job) are
        released when a record of a later cascade job (``job`` > 0, another id) arrives -- the host runs one cascade job at a time, so
        that job is over. A KV-elastic record (job 0) never releases anything (it may come between a job's LAND and its COMMIT)."""
        if int(job) <= 0 or not self._landed_by or self.ing is None:
            return 0
        n = 0
        for (L, e), j in list(self._landed_by.items()):
            if int(j) == int(job) or (keep and (L, e) in keep):
                continue  # this job's own copy / one this very record names for this tier again (reused, not copied twice)
            if is_fill_job(j):
                continue  # shadow-card-1111 (T1.3): a FILL job's copy is no orphan -- it stays valid over jobs, unpublished (PeerSwapData.commit flips onto it)
            del self._landed_by[(L, e)]
            t = int(self.tier_of[L, e])
            if t == self.tier or t in self.pf_tiers or self.ing.local_of(L, e) is None:
                continue  # committed here meanwhile / a mirror copy / gone already
            with torch.cuda.stream(self.stream):
                self.ing.release(L, e, stream=self.stream)
            n += 1
        if n:
            self.stats["swap"]["orphans"] += n
            self.stats["swap"]["released"] += n
            log(f"ORPHANS: {n} copy(ies) of an older cascade job without COMMIT released (job {job} arrived)")
        return n

    def _apply_one(self, round_no: Optional[int] = None) -> int:
        c = self.ctl
        flag = self.win.read_u32(c["inbox_flag"])
        hdr = self.win.read(c["inbox_header"], 32)
        seq, ncell, kind, job = struct.unpack("<4I", hdr[:16])
        fp_after = hdr[16:24]
        stamp = read_stamp(hdr)
        if stamp:
            # formhp-round-stamp-1111: reached here only when due (_ctl_record_due / the caller's boundary); a PASSED stamp is counted + named.
            # formhp-round-stamp-1111 (review A4): a PASSED stamp that only got stale INSIDE a ``_skipped_rounds`` catch-up (the seat was
            # not part of those rounds -- resync S4c) is coherent, not a missed agreement: it counts ``stamp_skip``, never ``stamp_late``.
            # Late stays the case where round R ran HERE without the record being applied.
            jumped = bool(getattr(self, "_ctl_jumped_since_apply", False))
            self._ctl_jumped_since_apply = False
            _due, late = stamp_due(stamp, round_no)
            if late:
                if jumped:
                    self.stats["stamp_skip"] = self.stats.get("stamp_skip", 0) + 1
                    if self.stats["stamp_skip"] <= 3 or self.stats["stamp_skip"] % 32 == 0:
                        log(f"FORMHP-ROUND-STAMP skip: record {seq} applies at round {round_no}, its stamp {stamp} lies in the rounds "
                            f"this seat skipped (rank {self.rank}; resync keeps the count coherent)")
                else:
                    self.stats["stamp_late"] = self.stats.get("stamp_late", 0) + 1
                    if self.stats["stamp_late"] <= 3 or self.stats["stamp_late"] % 32 == 0:
                        log(f"FORMHP-ROUND-STAMP late: record {seq} applies at round {round_no} although its stamp said {stamp} "
                            f"(rank {self.rank})")
        want = (self.cb + self.n_applied + 1) % SEQ_MODULUS
        if seq != flag:
            raise V100PeerError(f"torn table record: header seq {seq} != flag {flag}")
        if seq != want:
            raise V100PeerError(f"table record {seq} arrived, this peer expected {want}")
        if not 0 <= ncell <= c["max_cells"]:
            raise V100PeerError(f"table record {seq} announces {ncell} cells, capacity {c['max_cells']}")
        cells = np.frombuffer(self.win.read(c["inbox_cells"], ncell * CELL_WORDS * 4), dtype="<i4").reshape(ncell, CELL_WORDS)
        if kind == KIND_ROWS:
            # formhp-vramhaus-1108 S5b -- BEFORE _release_orphans: a ROWS record's job word is op | n << 2, no cascade job (it must not release a
            # landed copy of an open job). No map change, no copy.
            return self._apply_rows(seq, fp_after, cells, int(job))
        if kind == KIND_STAGE:   # pf2b-v100stage-1109 (A1): BEFORE the cascade branches -- a stage record names no expert, releases nothing
            return self._apply_stage(seq, fp_after, cells, int(job))
        self._release_orphans(int(job), keep={(int(r[0]), int(r[1])) for r in cells if int(r[2]) == self.tier})
        if kind in (KIND_PREPARE, KIND_LAND):
            # formhp_control.HostControl.send puts EVERY record to EVERY peer: a cascade among the other cards (PREPARE = copy-out
            # from the cell's tier, LAND = copy-in to the cell's tier) changes no map -> acked with the unchanged fingerprint.
            nm = "PREPARE" if kind == KIND_PREPARE else "LAND"
            mine = [tuple(int(x) for x in r) for r in cells if int(r[2]) == self.tier]
            if not mine:
                self._ack(seq, fp_after, f"{nm} job {job}, {ncell} cells of other tiers, map unchanged", prepare=kind == KIND_PREPARE)
                return 1
            if self.ing is None:
                why = (f"table record {seq} is a cascade {nm} (job {job}) naming {len(mine)} cells of tier {self.tier} (this V100, rank "
                       f"{self.rank}; first {[m[:2] for m in mine[:4]]}): this seat was started without a swap lane (handshake 'swap' "
                       "absent: static experts) -- the host's swap plan must leave it out")
                self._ack(seq, fp_after, f"{nm} job {job} REFUSED (NACK): {why}", nack=self._nack_detail(mine[0][0], mine[0][1]),
                          prepare=kind == KIND_PREPARE)
                return 1
            # formhp-v100-1106 S7 / einecode S5a: the copies run on the swap thread beside the rounds -- the 3080's land_async / prepare_async (PeerSwapData),
            # the V100's arena behind its arena_io hook. The record counts as applied now, its ack goes out at the job's completion (on_done) or at the first boundary
            if any(not (0 <= int(m[0]) < self.g.layers_per_round and 0 <= int(m[1]) < self.n_experts) for m in mine):
                self._ack(seq, fp_after, f"{nm} job {job} REFUSED (NACK): a cell lies outside the {self.g.layers_per_round} x {self.n_experts} map",
                          nack=(0, 0, 0, 0), prepare=kind == KIND_PREPARE)
                return 1
            try:
                h = (self.data.land_async if kind == KIND_LAND else self.data.prepare_async)(cells, int(job))
            except Exception as exc:   # refused at the boundary (no copy started): the map stays, the peer serves on
                if not (isinstance(exc, FormhpControlError) or getattr(exc, "swap_refusal", False)):
                    raise
                self._ack(seq, fp_after, f"{nm} job {job} REFUSED (NACK): {exc}", nack=getattr(exc, "detail", None) or self._nack_detail(mine[0][0], mine[0][1]),
                          prepare=kind == KIND_PREPARE)
                return 1
            self.n_applied += 1
            self._inflight = (seq, fp_after, h)
            log(f"table record {seq}: {nm} job {job}, {len(h.items)} expert(s) of tier {self.tier} -> swap thread "
                f"(first {[it[1:3] for it in h.items[:4]]})")
            return 1
        if kind != KIND_COMMIT:
            raise V100PeerError(f"table record {seq} has unknown kind {kind} (job {job})")
        plan = self._commit_plan(seq, cells, int(job))
        if plan.refused is not None:
            self._ack(seq, fp_after, f"COMMIT job {job} REFUSED (NACK): {plan.refused[0]}", nack=plan.refused[1])
            return 1
        for (L, e), row in plan.last.items():
            self.tier_of[L, e], self.slot_of[L, e], self.cpu_row[L, e] = int(row[2]), int(row[3]), int(row[4])
        self._map_moved()   # R3b touch rule: the numpy tables moved behind the tier-map view's back
        self._commit_after(plan)
        self._ack(seq, fp_after, f"COMMIT job {job}, {len(plan.last)} cells ({len(plan.incoming)} in / {len(plan.outgoing)} out of tier {self.tier})")
        return 1

    # ---- formhp-einecode R3c: the V100's record handling as OUTCOMES for ``PeerControl`` (``V100ControlHooks.pre_record``). The same decisions as ``_apply_one`` / ``_apply_rows`` /
    # ``_apply_stage`` above (the named fallback), returned instead of acted on: ("ack", what) | ("nack", what, detail) | ("inflight", handle, what[, start]). ``start`` runs AFTER PeerControl
    # registered the handle (the lend / stage thread must find its in-flight entry, as before). A differential test runs the SAME records through both.
    def _cascade_outcome(self, kind: int, seq: int, cells: Any, job: int):
        nm = "PREPARE" if kind == KIND_PREPARE else "LAND"
        mine = [tuple(int(x) for x in r) for r in cells if int(r[2]) == self.tier]
        if not mine:
            return ("ack", f"{nm} job {job}, {len(cells)} cells of other tiers, map unchanged")
        if self.ing is None:
            why = (f"table record {seq} is a cascade {nm} (job {job}) naming {len(mine)} cells of tier {self.tier} (this V100, rank "
                   f"{self.rank}; first {[m[:2] for m in mine[:4]]}): this seat was started without a swap lane (handshake 'swap' "
                   "absent: static experts) -- the host's swap plan must leave it out")
            return ("nack", f"{nm} job {job} REFUSED (NACK): {why}", self._nack_detail(mine[0][0], mine[0][1]))
        if any(not (0 <= int(m[0]) < self.g.layers_per_round and 0 <= int(m[1]) < self.n_experts) for m in mine):
            return ("nack", f"{nm} job {job} REFUSED (NACK): a cell lies outside the {self.g.layers_per_round} x {self.n_experts} map", (0, 0, 0, 0))
        try:
            h = (self.data.land_async if kind == KIND_LAND else self.data.prepare_async)(cells, int(job))
        except Exception as exc:   # refused at the boundary (no copy started): the map stays, the peer serves on
            if not (isinstance(exc, FormhpControlError) or getattr(exc, "swap_refusal", False)):
                raise
            return ("nack", f"{nm} job {job} REFUSED (NACK): {exc}", tuple(getattr(exc, "detail", None) or self._nack_detail(mine[0][0], mine[0][1])))
        log(f"table record {seq}: {nm} job {job}, {len(h.items)} expert(s) of tier {self.tier} -> swap thread "
            f"(first {[it[1:3] for it in h.items[:4]]})")
        return ("inflight", h, f"{nm} job {job}")

    def _rows_outcome(self, seq: int, cells: Any, job: int):
        op = job & 3
        mine = [tuple(int(x) for x in r) for r in cells if int(r[2]) == self.tier]
        if not mine:
            return ("ack", f"ROWS {op} for other tiers ({len(cells)} cells), map unchanged")
        lend = getattr(self, "lend", None)
        if lend is None:
            why = (self.lend_geometry or {}).get("why", "not built") if getattr(self, "lend_geometry", None) else "not built"
            return ("nack", f"ROWS {op} job {job} REFUSED (NACK) NO_GEOMETRY: this V100 seat has no lendable arena ({why}) ({len(mine)} cells)", (mine[0][0], 0xF001, 0, 0))
        plan, res = lend.plan(np.asarray(mine, dtype=np.int64).reshape(-1, 5), job)
        if plan is None:
            if res.nack is not None:
                return ("nack", f"ROWS {op} job {job} REFUSED (NACK): {res.nack}", tuple(res.detail))
            return ("ack", f"ROWS {op} job {job}: nothing to do on this card ({len(mine)} cells), map unchanged")
        h = _SwapJob("ROWS", job, [])

        def start() -> None:   # after the handle is in flight: the lend thread may finish at once and finds its entry
            if getattr(self, "_lend_thread", None) is None:
                self._lend_thread = threading.Thread(target=self._lend_worker, name=f"v100-lend-r{self.rank}", daemon=True)
                self._lend_thread.start()
            self._lend_q.put((h, plan))
            log(f"table record {seq}: ROWS op {op} job {job} -> {len(plan['layers'])} layer(s) to {'un-map' if op != 2 else 're-map'}; slots guarded here, VMM work on the lend "
                "thread in a quiet window (acked at its completion)")

        return ("inflight", h, f"ROWS op {op} job {job}", start)

    def _stage_outcome(self, seq: int, cells: Any, job: int):
        op = int(job) & 3
        svc = getattr(self, "stage_svc", None)
        if svc is None:
            if op == 1 and not arm_names_rank(cells, getattr(self, "rank", -1)):
                # pf2bfix2-1110 (1): the broadcast ARM of a plan that does not use this seat (5090 + 3080 plan): nothing to build here, nothing to refuse
                return ("ack", f"STAGE ARM job {job}: names no segment of rank {self.rank} (not used by this plan), no stage service needed -- acked")
            if op == 1:
                return ("nack", f"STAGE ARM job {job} REFUSED (NACK): no stage service in this peer", (op, 0, 0, 0))
            return ("ack", f"STAGE op {op} job {job}: no stage here, map unchanged")
        h = _SwapJob("STAGE", job, [])
        res = self._ss.peer_apply(cells, job)    # S5a: the 3080's path (formhp_pf2b_order.peer_apply -> WorkerStageService.handler)
        if res is not None and hasattr(res, "done"):
            def start() -> None:   # the deferred answer (a StageBuild): the handle finishes at ITS completion, from this thread
                def finish() -> None:
                    t0 = time.perf_counter()
                    res.done.wait()
                    h.nack, h.nack_detail = res.nack_reason, tuple(res.nack_detail)
                    h.ms = (time.perf_counter() - t0) * 1e3
                    h.done.set()
                    self._stage_done(h, time.perf_counter())

                threading.Thread(target=finish, name="pf2b-v100-stage-ack", daemon=True).start()
                log(f"table record {seq}: STAGE op {op} job {job} -> the stage service (acked at its completion)")

            return ("inflight", h, f"STAGE op {op} job {job}", start)
        if res is not None:
            return ("nack", f"STAGE op {op} job {job} REFUSED (NACK): {res}", (op, 0, 0, 0))
        return ("ack", f"STAGE op {op} job {job}, map unchanged")

    # ---- the answer's transport and bookkeeping for PeerControl (the V100's own staging: pinned host + device buffers allocated ONCE, ``_ack_stage``; never a device read, never the round stream)
    def _ack_stream(self):
        return self.__dict__.get("ack_stream") or self.stream

    def _ack_put(self, off: int, data: bytes) -> None:
        """The fingerprint (+ ACK-TS / NACK detail) into the host's window at ``off`` -- through the card's mapping of it, on the ack stream, synchronised (``PeerControl._put_payload``)."""
        hw, dw, hs, ds = self._ack_stage()
        n = len(data)
        st = self._ack_stream()
        with self._ack_lk:
            hw.numpy()[:n] = np.frombuffer(data, dtype=np.uint8)
            with torch.cuda.stream(st):
                dw[:n].copy_(hw[:n], non_blocking=True)
                self.host.t[off: off + n].copy_(dw[:n])
            st.synchronize()

    def _ack_flag(self, off: int, seq: int) -> None:
        """The sequence flag LAST (``PeerControl._write_flag``); with a bell on the board the flag is read back (a non-posted read returns after the posted writes before it landed)."""
        hw, dw, hs, ds = self._ack_stage()
        st = self._ack_stream()
        board = getattr(self, "board", None)
        bell = getattr(board, "bell_addr", None) is not None
        with self._ack_lk:
            hs.numpy()[:] = np.frombuffer(struct.pack("<I", int(seq)), dtype=np.uint8)
            with torch.cuda.stream(st):
                ds.copy_(hs, non_blocking=True)
                self.host.t[off: off + 4].copy_(ds)
                if bell:
                    ds.copy_(self.host.t[off: off + 4])
            st.synchronize()

    def _ack_ring(self, kind: str) -> None:
        """``ring_after_ack``: the flag is in the host's window -- wake its ack wait (the board's bell page; formhp-taktfix-1108 ACK-BELL). Counted by the kind of the record."""
        board = getattr(self, "board", None)
        if getattr(board, "bell_addr", None) is None:
            return
        board.post_bell()
        bk = self.stats.setdefault("bell_by_kind", {})
        bk[kind] = bk.get(kind, 0) + 1

    def _ctl_ack_note(self, seq: int, kind: str, nack: Any, digest: Any, what: str = "") -> None:
        """``PeerControl.ack_note``: the record counter and the log lines of every answer (as ``_ack`` wrote them)."""
        self.stats["records"] += 1
        what = what or (getattr(self, "_commit_what", "") if kind == "COMMIT" else "") or kind
        board = getattr(self, "board", None)
        if nack is not None:
            sw = self.stats["swap"]
            sw["nacks"] = sw.get("nacks", 0) + 1
            mine = tier_map_digest_np(self.tier_of, self.slot_of, self.cpu_row)
            log(f"NACK table record {seq} ({what}): layer {nack[0]} expert {nack[1]} capacity {nack[2]} held {nack[3]} -- map unchanged "
                f"(fingerprint {mine.hex()}), serving on (nacks={sw['nacks']})")
            return
        bell = getattr(board, "bell_addr", None) is not None
        log(f"table record {seq} applied ({what}): fingerprint {digest.hex()}"
            + (f" ackbell posts={board.bell_posts} fails={board.bell_fails} by_kind={self.stats.get('bell_by_kind', {})}" if bell else ""))

    def _build_control(self) -> None:
        """formhp-einecode R3c: ``PeerControl`` over this seat's CPU mapping of its window. ``FLLIPER_FORMHP_V100_PEERCONTROL`` (default ON; 0 = the V100's own control path, the named
        fallback). The V100's own steps are the hooks (``V100ControlHooks``); the answer travels through the seat's own staging (``_ack_put`` / ``_ack_flag`` / ``_ack_ring``)."""
        if os.environ.get("FLLIPER_FORMHP_V100_PEERCONTROL", "1") in ("0", "false", "False", "off"):
            self.control = None
            log("FORMHP-V100-PEERCONTROL OFF (FLLIPER_FORMHP_V100_PEERCONTROL=0): the V100's own control path (_apply_one / _ack / _settle) serves -- the named fallback")
            return
        from flliper.srt.layers.moe.formhp_control import ControlLayout, PeerControl
        from flliper.srt.layers.moe.formhp_v100_exchange import V100ControlExchange

        adapter = V100ControlExchange(self.g, self.rank, self.cb, self.win, put_fn=self._ack_put, flag_fn=self._ack_flag, ring_fn=self._ack_ring, init_fn=self._init_flag_words)
        lay = ControlLayout.of(self.g, int(self.ctl["max_cells"]))
        seat = self.g.seat_of(self.rank)
        for name, mine, theirs in (("inbox_flag", lay.inbox_flag, self.ctl["inbox_flag"]), ("inbox_header", lay.inbox_header, self.ctl["inbox_header"]),
                                   ("inbox_cells", lay.inbox_cells, self.ctl["inbox_cells"]), ("ack_flag", lay.ack_flag(seat), self.ctl["ack_flag"]),
                                   ("ack_fp", lay.ack_fp(seat), self.ctl["ack_fp"])):
            if int(mine) != int(theirs):
                raise V100PeerError(f"control layout: PeerControl's {name} is {int(mine)}, the handshake's {int(theirs)} -- the host and this seat compute the control tail differently")
        pc = PeerControl(adapter, self.tier_map, int(self.ctl["max_cells"]), data=self.data)
        hooks = V100ControlHooks(self)
        pc.commit_hooks = pc.record_hooks = hooks
        pc.settle_hook = self._ctl_settle
        pc.ack_note = self._ctl_ack_note
        pc.ctl_jumped = self._pop_jumped
        pc.round_fn = lambda: getattr(self, "_ctl_round", None)
        pc.inflight_done_hooks.append(self._release_idle_for_done_job)
        pc.tier = self.tier
        n0 = self.__dict__.get("_n_applied_own", 0)
        self.control = pc
        pc.n_applied = int(n0)
        log(f"FORMHP-V100-PEERCONTROL ON rank={self.rank} seat={seat}: the control records are applied by the 3080's PeerControl over this seat's CPU mapping of its window (no device read), "
            "the V100's steps behind V100ControlHooks; the answer through the seat's own staging")

    def _init_flag_words(self, off: int, value: int) -> None:
        """``V100ControlExchange`` init: the inbox flag word must hold the counter base (``_init_window`` wrote it) -- named when it does not."""
        if int(self.win.read_u32(off)) != int(value):
            raise V100PeerError(f"control window: the inbox flag at {off} reads {int(self.win.read_u32(off))}, the counter base is {int(value)} (the seat's _init_window did not run)")

    def _map_moved(self) -> None:
        """formhp-einecode R3b (the touch rule): the numpy tables were edited directly -- the tier-map view's version moves, or ``PeerControl``'s digest cache would answer for the map
        before the edit. A stand-in map without ``touch`` (a test double) has no cache."""
        t = getattr(getattr(self, "tier_map", None), "touch", None)
        if t is not None:
            t()

    # ---- the COMMIT in two steps (formhp-einecode R3b): ONE body for the V100's own ``_apply_one`` (the named fallback) and for ``PeerControl`` through ``V100CommitHooks``.
    def _commit_plan(self, seq: int, cells: np.ndarray, job: int) -> "_CommitPlan":
        """Everything of a COMMIT that happens BEFORE the map changes: the cells (the last write of a cell wins), what comes in / goes out / is a mirror gap, the bytes of the incoming
        experts (``PeerSwapData.commit``: from the job's DOWN rows) and the WHOLE-record refusal. The tables are NOT written here. A refusal leaves nothing applied (the rows this
        record landed are given back by ``PeerSwapData.commit`` -> rollback): ``plan.refused = (why, (layer, expert, capacity, held))``."""
        last: Dict[Tuple[int, int], np.ndarray] = {}
        for row in cells:
            L, e = int(row[0]), int(row[1])
            if not (0 <= L < self.g.layers_per_round and 0 <= e < self.n_experts):
                raise V100PeerError(f"table record {seq}: cell ({L}, {e}) outside the {self.g.layers_per_round} x {self.n_experts} map")
            last[(L, e)] = row
        incoming = [(L, e) for (L, e), row in last.items() if int(row[2]) == self.tier and int(self.tier_of[L, e]) != self.tier]
        # an expert held here leaves when its new tier is neither this seat's nor a mirrored prefill tier (S5d): own experts that
        # moved away AND mirror copies whose expert left the mirrored tier (else their slots would stay taken for good)
        keep_tiers = (self.tier, *self.pf_tiers)
        # formhp-collectstall-1108: a KV-elastic record (job 0) that names an expert a still open cascade job LANDED here (not committed yet:
        # formhp-nocpu-1108 keeps a staged room 'out' job through the KV grow -- "the grow takes their host slots, the COMMIT re-reads their
        # homes") leaves that copy alone, as _release_orphans already promises for job 0. Released here, the job's COMMIT re-ingested every
        # one of them on THIS serve thread from the checkpoint (230v7p: ~96 experts, 2-4 s, the
        # prefill pass waited for this seat, FORMHP-PFSEAT seat2 spin 2244-3183 ms). The job's own COMMIT takes the copy; a dropped job's copy is
        # an orphan of the next cascade record.
        pending = ({(L, e) for (L, e) in last if (L, e) in self._landed_by and int(self.tier_of[L, e]) != self.tier}
                   if int(job) == 0 and self._landed_by else set())
        outgoing = [(L, e) for (L, e), row in last.items() if int(row[2]) not in keep_tiers and (L, e) not in pending
                    and (int(self.tier_of[L, e]) == self.tier or (self.ing is not None and self.ing.local_of(L, e) is not None))]
        gaps = [(L, e) for (L, e), row in last.items() if int(row[2]) in self.pf_tiers and int(self.tier_of[L, e]) != int(row[2])
                and (self.ing is None or self.ing.local_of(L, e) is None)]
        # formhp-v100-room-1106 NACK: every incoming expert must be here BEFORE the map changes -- a COMMIT this card cannot take (an expert neither landed nor in
        # this job's DOWN slot, no free row for the one that is) is refused WHOLE: the rows it landed for this record are given back (PeerSwapData.commit ->
        # io.rollback), no cell is applied, the ack carries NACK_FP. (The host sends a COMMIT without a LAND to a V100 seat only in the non-flip form.)
        refused: Optional[Tuple[str, Tuple[int, int, int, int]]] = None
        if self.ing is None:
            for (L, e), row in last.items():
                if int(row[2]) == self.tier and e not in set(self.lib.experts[L]):
                    refused = (f"table record {seq}: layer {L} expert {e} assigned to tier {self.tier} (this V100, rank {self.rank}) but "
                               "not loaded here -- the V100 experts are static", self._nack_detail(L, e))
                    break
        else:
            # what is held here already (an earlier LAND of this job, a mirror copy of S5d) needs no bytes; PeerSwapData lands the rest from the job's DOWN rows
            need = [r for r in last.values() if int(r[2]) == self.tier and self.ing.local_of(int(r[0]), int(r[1])) is None]
            if need:
                try:
                    self.data.leaving = set(outgoing)   # formhp-nospare-b5-1113 (NS4B5): a staged expert's home must be the home of an expert that LEAVES here (the arena hook checks it)
                    self.data.round_stream = self.stream   # formhp-nospare-b5-1113 (NS6B5, review N1): the staged copy runs on the swap stream -- ordered against THIS stream (the rounds')
                    self.data.commit(np.asarray(need, np.int32).reshape(-1, CELL_WORDS), int(job))
                    self.stats["swap"]["committed_in"] += len(need)
                    self.data.leaving = None
                    self.data.round_stream = None
                except Exception as exc:
                    self.data.leaving = None
                    self.data.round_stream = None
                    if not (isinstance(exc, FormhpControlError) or getattr(exc, "swap_refusal", False)):
                        raise
                    refused = (f"table record {seq} (COMMIT job {job}): {exc}", getattr(exc, "detail", None) or self._nack_detail(int(need[0][0]), int(need[0][1])))
        if refused is None and gaps:  # S5d mirror: an expert entering a mirrored tier that this seat does not hold -- prefill must compute it elsewhere
            self.stats["mirror_gaps"] = self.stats.get("mirror_gaps", 0) + len(gaps)
            log(f"MIRROR-GAP table record {seq}: {len(gaps)} expert(s) enter mirrored tier(s) {self.pf_tiers} without a copy here "
                f"(first {gaps[:4]}): the host's prefill must route them to their CPU copy")
        return _CommitPlan(seq, int(job), last, incoming, outgoing, gaps, pending, refused)

    def _commit_after(self, plan: "_CommitPlan") -> None:
        """What happens right AFTER the tables took the cells: the landed-copy book, the g2l rows of every layer the record touched (queued behind every round launched so far), then
        the outgoing slots freed with an event on the round stream (a later LAND into them waits for it)."""
        for (L, e) in plan.last:
            if (L, e) not in plan.pending:   # formhp-collectstall-1108: a job-0 record leaves an open job's landed copy its own
                self._landed_by.pop((L, e), None)  # committed (here or elsewhere): no orphan any more
        with torch.cuda.stream(self.stream):
            self._sync_g2l(sorted({L for L, _ in plan.last}))
            if self.ing is not None:
                for L, e in plan.outgoing:
                    if self.ing.local_of(L, e) is not None:
                        self.ing.release(L, e, stream=self.stream)
                        self.stats["swap"]["released"] += 1

    _ack_lk = threading.Lock()

    def _ack_stage(self):
        """formhp-v100-t2events-1107 (review L2): the ack's staging, allocated ONCE (before serving): pinned host + device buffers of 16 B (fingerprint +
        ACK-TS / NACK detail) and 4 B (the seq flag). The per-ack ``torch.frombuffer(...).to(dev)`` allocated a device segment per ack, and a
        cudaMalloc / cudaFree of a new segment can synchronize against the armed spin of an idle round."""
        stg = self.__dict__.get("_ackbuf")
        if stg is None:
            pin = bool(torch.cuda.is_available())
            dev = getattr(self, "dev", torch.device("cpu"))
            # formhp-pinsites-1108b: NOT through flliper's capture gate (formhp_capture_gate). The gate guards a foreign thread's graph recording in
            # the HOST process; the peer is its own process, and _ack_stage is built once before the first armed round (before the peer's own
            # round-graph capture), so there is no foreign recording to invalidate. Named in capgate_pinsites_1103.
            stg = self._ackbuf = (torch.zeros(16, dtype=torch.uint8, pin_memory=pin), torch.zeros(16, dtype=torch.uint8, device=dev),
                                  torch.zeros(4, dtype=torch.uint8, pin_memory=pin), torch.zeros(4, dtype=torch.uint8, device=dev))
        return stg

    def _ack(self, seq: int, fp_after: bytes, what: str, count: bool = True,
             nack: Optional[Tuple[int, int, int, int]] = None, stream: Any = None, prepare: bool = False) -> None:
        """formhp_control.PeerControl._ack: fingerprint first, flag last (ordered on one stream into the host window).
        formhp-v100-room-1106: ``nack`` = (layer, expert, capacity, held) of a REFUSED record -- the fingerprint word carries NACK_FP and
        the 8 bytes behind it the detail (4 x u16); the map is unchanged (nothing of the record was applied)."""
        c = self.ctl
        mine = tier_map_digest_np(self.tier_of, self.slot_of, self.cpu_row)
        if count:
            self.n_applied += 1
        # formhp-ackfrist-1107 ACK-TS: a normal ack carries this process's CLOCK_MONOTONIC ns in the 8 bytes behind the fingerprint (system-wide
        # clock: the host subtracts its own send time -> the ack latency from sending); a NACK keeps its detail there
        word = (mine + struct.pack("<Q", time.monotonic_ns())) if nack is None else NACK_FP + struct.pack("<4H", *(max(0, min(0xFFFF, int(x))) for x in nack))
        st = self.stream if stream is None else stream   # formhp-v100-t2events-1107: the swap thread's ack travels on the swap stream
        hw, dw, hs, ds = self._ack_stage()
        board = getattr(self, "board", None)
        # formhp-taktfix-1108 (review B2): only a PREPARE's ack posts -- the host sleeps on the bell only while a PREPARE is the record in flight
        # A12 (A12.5 / A12.16) + formhp-relocev-1109 S1a: EVERY kind of control ack posts (ONE switch FLLIPER_FORMHP_ACK_BELL_ALL, default on; 0 = only a
        # PREPARE's ack posts, as after the taktfix review B2) -- the host's A15 dispatcher wakes the scheduler for the END resend and the household return
        bell = (bool(prepare) or ack_bell_all_on()) and getattr(board, "bell_addr", None) is not None
        with self._ack_lk:   # the staging is shared by the boundary and the swap thread (never at the same time in practice; the lock makes it certain)
            hw.numpy()[: len(word)] = np.frombuffer(word, dtype=np.uint8)
            hs.numpy()[:] = np.frombuffer(struct.pack("<I", seq), dtype=np.uint8)
            with torch.cuda.stream(st):
                dw[: len(word)].copy_(hw[: len(word)], non_blocking=True)
                ds.copy_(hs, non_blocking=True)
                self.host.t[c["ack_fp"]: c["ack_fp"] + len(word)].copy_(dw[: len(word)])
                self.host.t[c["ack_flag"]: c["ack_flag"] + 4].copy_(ds)
                if bell:   # formhp-taktfix-1108: read the flag word back (a non-posted read returns after the posted writes before it landed)
                    ds.copy_(self.host.t[c["ack_flag"]: c["ack_flag"] + 4])
            st.synchronize()
        if bell:
            board.post_bell()   # the flag is in the host's window: wake the host's ack wait (formhp-taktfix-1108 ACK-BELL)
            bk = self.stats.setdefault("bell_by_kind", {})   # formhp-relocev-1109 S1a: the posts by the kind of the record they acked
            kn = what.split(" ", 1)[0].split(",", 1)[0] if what else "?"
            bk[kn] = bk.get(kn, 0) + 1
        self.stats["records"] += 1
        if nack is not None:
            self.stats["swap"]["nacks"] = self.stats["swap"].get("nacks", 0) + 1
            log(f"NACK table record {seq} ({what}): layer {nack[0]} expert {nack[1]} capacity {nack[2]} held {nack[3]} -- map unchanged "
                f"(fingerprint {mine.hex()}), serving on (nacks={self.stats['swap']['nacks']})")
            return
        log(f"table record {seq} applied ({what}): fingerprint {mine.hex()}"
            + (f" ackbell posts={board.bell_posts} fails={board.bell_fails} by_kind={self.stats.get('bell_by_kind', {})}" if bell else ""))
        if mine != fp_after:
            raise V100PeerError(f"after table record {seq} this peer's map fingerprint is {mine.hex()}, the host announced {fp_after.hex()}")

    # ---------------------------------------------------------------------------------------------------------------- serve
    def _stop_reason(self) -> Optional[str]:
        return self.board.host_stop_reason(self.g.host_rank, self.v["host_timeout_s"])

    def serve_forever(self) -> str:
        try:
            self._wake_start()   # formhp-idleloop-1112 I3B5: the listener of the host's BUSY / IDLE / CTRL events, BEFORE the first armed round (and before SERVING is announced)
            return self._serve_loop()
        finally:   # review L5: no waiter thread stays behind a stopped / failed serve loop
            rw = self.__dict__.get("_rw")
            if rw is not None:
                rw.close()

    def _notify_serving(self) -> None:
        """formhp-einecode-rangstart-b: the server that started this rank (v100_rank.py rank-entry mode) waits for its ready message; the event line is the notice module (no poll).
        A peer started the old way (v100_init.sh) has no hook registered: nothing happens. A notification never stops the serve loop."""
        try:
            from flliper.srt.layers.moe import formhp_v100_rank_notice as _notice

            _notice.fire(_notice.SERVING, rank=self.rank, graphs=sorted(self.graphs))
        except Exception as exc:  # noqa: BLE001
            log(f"RANK-NOTICE serving raised {type(exc).__name__}: {exc}")

    def _serve_loop(self) -> str:
        self._ack_stage()   # review L2: the ack's staging buffers exist BEFORE the first armed round (an allocation there can sync against the spin)
        self.board.set_state(STATE_SERVING, f"V100 peer rank {self.rank} serving (graphs {sorted(self.graphs)})")
        write_json_atomic(reply_path(self.shm_dir, self.rank), dict(self.reply, t_ns=time.time_ns()))
        log(f"SERVING rank {self.rank}: graphs {sorted(self.graphs)}, prefill={self.prefill}")
        self._notify_serving()   # formhp-einecode-rangstart-b: the server's ready message (below); a method, so the loop's own text stays what its pins read
        round_no, rows = 0, min(self.graphs)
        K = self.K
        # formhp-idleloop-1112: the cold/hot split is decided PER ROUND EDGE by choose_round_mode (pure state -- no timer, no poll); the two
        # switches are read once for the loop (the environment is the whole interface), the idle measure rides the round's own end time.
        split_on = getattr(self, "idle_split_on", None)
        split_on = cold_split_on() if split_on is None else bool(split_on)
        cold_after = cold_after_s()
        t_last_served = getattr(self, "_t_last_served", 0.0)
        from flliper.srt.pdflip import gc_instrument as _gci

        while True:
            why = self._stop_reason()
            if why is not None:
                return why
            self._ctl_round = round_no   # formhp-round-stamp-1111: the stamp gate (_ctl_ack_due outside the loop) reads this seat's current round here
            self._apply_control(round_no)
            self._quiet_boundary()   # pf2b-v100stage-1109 H3: a stage's quiet window is granted HERE, never while a round is armed
            _gci.round_tick()        # FORMHP-GC-QUIET: the pass under load, when there is work all the time
            # formhp-idleloop-1112 I3B5: the host is IDLE -- no armed spin; blocked until its next event, then the whole edge again (stop, control, quiet, stage). Placed BEFORE the stage block
            # on purpose: that block must fall through to the round (test_formhp_v100_peer_stage_1110); a pending GO / a running pass refuses the block (``_wake_refusal``), so the stage
            # start below is reached on the next pass of the loop.
            if self._idle_block():
                continue
            _sv = getattr(self, "stage_svc", None)      # a peer without the attribute (a scripted device in the tests, a start that failed before _start_stage) serves the decode as before
            if _sv is not None and _sv.go and _sv.built is not None:   # S5a: a GO was applied -- the pass runs BESIDE this loop (own thread), the loop keeps serving its rounds
                try:
                    # Uebergang, wird durch H4 (Owner unter Graph) ersetzt: a Python thread beside the round loop (see stagesvc.start_seat_pass)
                    self._ss.detached_round_async(_sv.rt)
                except Exception as exc:  # noqa: BLE001 -- the service names and ends its own failures (END2 FAILED / KEPT); the decode loop serves on
                    log(f"PF2B-V100-STAGE pass start raised {type(exc).__name__}: {exc} -- the decode loop serves on"[:300])
            # arm words: d_state round/abort, mirror, started, control inbox
            with torch.cuda.stream(self.stream):
                self.d_state[0].fill_(round_no)
                self.d_state[1].fill_(0)
                # formhp-round-stamp-1111 (A1): arm[0] blind (-1) while a stamped record still holds -- see _ctl_arm_off
                self.arm_h[0], self.arm_h[1], self.arm_h[2] = (self._ctl_arm_off(round_no), self._arm_want(), self.ctl["inbox_header"])
                self.arm.copy_(self.arm_h, non_blocking=True)
            self.words_np[0] = 0
            self.words_np[1] = 0
            rc = self.rclk
            sample = rc is not None and self.trace is not None and rc.sample_due(round_no)
            # formhp-idleloop-1112: HOT = today's launch, byte-for-byte; COLD = arm graph, verdict at the edge, body graph only after layer 0 started
            mode = choose_round_mode(time.perf_counter(), t_last_served, cold_after, split_on,
                                     rows in getattr(self, "arm_graphs", {}) and rows in getattr(self, "body_graphs", {}))
            cold = mode == "cold"
            if cold:
                # review 11.12. (hint 6): a cold round is not sampled -- the body's plain layer-0 wait would overwrite the arm's layer-0 trace slots (FLAG_SEEN and the real wait
                # time would be lost); the first round after an idle stretch is not representative for the round clock anyway. The two ``peer-round-handoff`` entries
                # a cold round appends (arm end, body end) are both truthful.
                sample = False
                gone, t_launch, t_done = self._serve_cold_round(round_no, rows, sample)
            else:
                with torch.cuda.stream(self.stream):
                    if sample:
                        self.trace.zero_()  # formhp-roundclock-1107: a sampled round starts from zeros (an aborted layer reads as invalid)
                    t_launch = time.perf_counter()
                    self.graphs[rows].replay()
                    tp = self._t_done_prev
                    if tp:   # the re-arm gap (previous round done -> this launch), drained by the waiter thread
                        self._rt_buf.append(("peer-round-gap", (t_launch - tp) * 1e3))
                    if sample:
                        self.h_trace.copy_(self.trace, non_blocking=True)  # behind the round, before its event: read after the event
                    ev = torch.cuda.Event(blocking=True)
                    ev.record(self.stream)
                gone = self._wait_round(round_no, ev)
                t_done = self._t_done_prev = time.perf_counter()
            _ps = getattr(self, "_round_split", None)
            if _ps is not None:    # FORMHP-V100-ROUND: O(1) per round from the stamps above (t_launch .. t_done, the wait for the host's request included); the line is written at a pass END, never inside a round
                _on = bool(_sv is not None and _sv.seat_pass_running())
                _ps.note(_on, (t_done - t_launch) * 1e3)
                if self._split_prev_on and not _on:
                    for _ln in _ps.lines(self.rank, getattr(_sv, "episode", None)):
                        log(_ln)
                self._split_prev_on = _on
            st = [int(x) for x in self.hs_np[:8]]
            ab = st[1]
            if ab == 0:
                if rc is not None:
                    try:
                        if sample:
                            rc.note_trace(self.h_trace)
                        rc.note_round(rows, (t_done - t_launch) * 1e3)
                    except Exception:  # noqa: BLE001 -- an instrument never stops the peer
                        pass
                round_no += 1
                self.stats["rounds"] += 1
                self.stats["graph_rounds"] += 1
                t_last_served = self._t_last_served = t_done   # formhp-idleloop-1112: served -- the next edge measures its idle stretch from THIS moment (a stamp, no timer)
                if cold:
                    self._idleload_note("cold_rounds")
                if self.stats["rounds"] >= self._eff_next:   # formhp-v100eager-1109: one compare at the round edge, the line itself is rare
                    self._eager_effect()
                continue
            if cold:   # formhp-idleloop-1112: the armed arm of a cold round ended before the body graph -- the whole point of the split, counted by name
                self._idleload_note("cold_declines")
            if (ab >> 56) == K.soft_reason:
                code = (ab >> 48) & 0xFF
                name = {K.soft_rows: "rows", K.soft_chunks: "chunks", K.soft_ctrl: "ctrl", K.soft_stop: "stop"}.get(code, str(code))
                self.stats["soft"][name] = self.stats["soft"].get(name, 0) + 1
                if code == K.soft_stop:
                    return gone or "stopped while idle"
                if code == K.soft_ctrl:
                    if (st[self.K.st_hdr] & ((1 << 64) - 1)) == K.K["FORMHP_PEER_IDLE_CTRL_MAGIC"]:
                        # formhp-ackevent-1107: the armed kernel left its idle spin on the pending record itself (device exit, no tick)
                        n_ev = self.stats["ctrl_event"] = self.stats.get("ctrl_event", 0) + 1
                        if n_ev <= 4 or n_ev % 256 == 0:
                            log(f"ACK-EVENT #{n_ev}: the armed kernel left its idle spin on the pending table record itself (device exit, "
                                "no host tick); applied + acked at the boundary (formhp-ackevent-1107)")
                        w_exit = (self.cb + self.n_applied + 1) % SEQ_MODULUS
                        if w_exit == self._ev_last_exit_want:
                            # review R2: the same wanted record twice in a row -- the boundary did not apply it; armed again it would exit again at
                            # once (a relaunch loop). The event bit stays off for this record (the request path declines on it as before).
                            self._ev_suppress_want = w_exit
                            log(f"ACK-EVENT LOOP: the armed kernel left its idle spin twice on the same pending record (next wanted {w_exit}) "
                                "and the boundary did not apply it -- the event bit stays off for this record (formhp-ackevent-1107)")
                        self._ev_last_exit_want = w_exit
                    # formhp-v100ack-1111: a soft-CTRL exit whose pending record is a PREPARE (second idle bit) is named by its own line, timed
                    # around the boundary's apply (the job itself runs on the swap thread; the ack stays at the job's end)
                    rec = (self.cb + self.n_applied + 1) % SEQ_MODULUS
                    t_prep = self._note_pending_prepare(rec)
                    self._apply_control(round_no)
                    if t_prep is not None:
                        self._log_prepare_event(rec, t_prep)
                    continue
                hdr_rows = st[3] & 0xFFFFFFFF
                chunk, n_chunks = st[self.K.st_hdr] >> 32, st[self.K.st_hdr] & 0xFFFFFFFF
                if code == K.soft_chunks and n_chunks == 0 and chunk == 0:
                    self._sit_out_round(round_no)
                    round_no += 1
                    continue
                if code == K.soft_rows and hdr_rows in self.graphs:
                    rows = hdr_rows
                    continue
                if self._serve_prefill_window(round_no, hdr_rows, chunk, n_chunks):
                    # v100-prefill-graph-1109: a PREFILL window ran under the graph pieces (a decode window without a graph / the named defect path falls through)
                    round_no += 1
                    self.stats["rounds"] += 1
                    continue
                # formhp-v100eager-1109: the cause of this eager round, stores only (rows with no graph vs. any other soft code)
                stt = self.stats
                # formhp-v100set-1110 (review of eagerlive E1): a PREFILL DEFECT (the cause _serve_prefill_window named) is counted under its own cause, not as rows_gt_buckets /
                # soft -- so eager_rows_gt_buckets equals eager_by_reason["rows_gt_buckets"], and eager_rounds = rows_gt_buckets + eager_soft + eager_prefill_defect
                cause = self._eager_cause_take()
                if cause:
                    stt["eager_prefill_defect"] = stt.get("eager_prefill_defect", 0) + 1
                elif code == K.soft_rows:
                    stt["eager_rows_gt_buckets"] += 1
                    if hdr_rows > stt["eager_rows_max"]:
                        stt["eager_rows_max"] = hdr_rows
                else:
                    stt["eager_soft"] += 1
                # formhp-v100eagerlive-1110: the live line, by NAMED reason (1st + every EAGER_LIVE_EVERY-th event of that reason; no timer). The reason is the
                # prefill defect named by _serve_prefill_window, else the soft code. Before the round, so a round that dies or hangs is already on the log.
                self._eager_live(cause or ("rows_gt_buckets" if code == K.soft_rows else "soft_chunks" if code == K.soft_chunks
                                           else "soft_other"), hdr_rows, n_chunks, quiet=bool(self.__dict__.pop("_eager_noted", False)))
                self._eager_round(round_no)
                round_no += 1
                self.stats["rounds"] += 1
                self.stats["eager_rounds"] += 1
                if self.stats["rounds"] >= self._eff_next:
                    self._eager_effect()
                continue
            reason, who, seq = ab >> 56, (ab >> 48) & 0xFF, ab & ((1 << 48) - 1)
            if gone is not None and reason in (K.K["FORMHP_ABORT_PEER_GONE"], K.K["FORMHP_ABORT_HOST_RELEASE"]):
                return gone  # the host is gone / stopping: an orderly exit (state exited), not this peer's error
            skip = self._skipped_rounds(round_no, st)
            if skip:
                # formhp-v100-1106 S4c: the host advanced its round counter without putting to this seat -- a prefill round of lane P
                # goes to the prefill seats only (FormhpExchangeV2.set_prefill_peers; the x4 V100 is prefill=False). The armed
                # layer-0 wait saw the request of a LATER round's layer 0 and stopped before consuming it (PROTOCOL, nothing put):
                # follow the host's counter and replay the same request.
                self.stats["resync_rounds"] = self.stats.get("resync_rounds", 0) + skip
                self.stats["resyncs"] = self.stats.get("resyncs", 0) + 1
                if self.stats["resyncs"] <= 8 or self.stats["resyncs"] % 1000 == 0:
                    log(f"round {round_no}: the host's request is round {round_no + skip} layer 0 -- {skip} round(s) without this seat "
                        f"(prefill={self.prefill}); following (resync #{self.stats['resyncs']})")
                round_no += skip
                # formhp-round-stamp-1111 (review A4): the jump itself is coherent -- a stamp passed INSIDE the jumped rounds counts
                # stamp_skip at the next application, not stamp_late (see _apply_one)
                self._ctl_jumped_since_apply = True
                continue
            names = {v: k for k, v in self.K.K.items() if k.startswith("FORMHP_ABORT_") and k not in ("FORMHP_ABORT_MIRROR_BYTES",
                                                                                                         "FORMHP_ABORT_MAX_PARTICIPANTS")}
            raise V100PeerError(f"round {round_no} aborted on the device: {names.get(reason, reason)} who={who} seq={seq} "
                                f"last_code={st[2]} last_value={st[3]:#x} wait_ns={st[4]} hdr={st[self.K.st_hdr]:#x}"
                                + (f" (host: {gone})" if gone else ""))

    def _serve_cold_round(self, round_no: int, rows: int, sample: bool) -> Tuple[Any, float, float]:
        """formhp-idleloop-1112, the cold round of the arm/body split: replay the ARM graph (layer 0's armed wait + snapshot), end the wait ON ITS
        EVENT (``_wait_round``, unchanged), and read the verdict exactly the way the hot path reads it after its single graph. Layer 0 passed AND
        started the round (no abort word, started word = round + 1) -> replay the BODY graph (plain layer-0 wait re-reads the same unconsumed
        request: same buffers, bit-identical). Any soft/hard exit -> no body graph at all, the caller's aftermath declines. Returns
        ``(gone, t_launch, t_done)`` for the shared instruments."""
        with torch.cuda.stream(self.stream):
            if sample:
                self.trace.zero_()  # the sampled round starts from zeros here too (formhp-roundclock-1107)
            t_launch = time.perf_counter()
            self.arm_graphs[rows].replay()
            tp = self._t_done_prev
            if tp:   # the re-arm gap (previous round done -> this launch), the same instrument as the hot launch
                self._rt_buf.append(("peer-round-gap", (t_launch - tp) * 1e3))
            ev = torch.cuda.Event(blocking=True)
            ev.record(self.stream)
        gone = self._wait_round(round_no, ev)
        if int(self.hs_np[1]) == 0 and int(self.words_np[1]) != round_no + 1:
            # review 11.12. (hint 4): the armed kernel ends either with an abort word (decline / stop / gone) or with the started word -- never with neither (formhp_xchg_kernels.cu
            # arm kernel, rows >= 1). If it ever did, counting the round as served would advance round_no without a window: a DEFECT, named, never a silent round.
            raise V100PeerError(f"cold round {round_no}: the arm graph ended with no abort word and without the started word (words[1]={int(self.words_np[1])}, "
                                f"want {round_no + 1}) -- a window nobody consumed; refusing to count it as served")
        if int(self.hs_np[1]) == 0 and int(self.words_np[1]) == round_no + 1:
            # layer 0 passed and STARTED: the window is in the slot, the body graph's plain waits find it
            with torch.cuda.stream(self.stream):
                self.body_graphs[rows].replay()
                if sample:
                    self.h_trace.copy_(self.trace, non_blocking=True)  # behind the round, before its event: read after the event
                ev = torch.cuda.Event(blocking=True)
                ev.record(self.stream)
            gone = self._wait_round(round_no, ev)
        t_done = self._t_done_prev = time.perf_counter()
        return gone, t_launch, t_done

    def _idleload_note(self, key: str) -> None:
        """Counts one cold event (``cold_rounds`` / ``cold_declines``) and writes the V100-IDLELOAD line at the FIRST and every
        ``IDLELOAD_LOG_EVERY``-th cold event -- an event count at the round edge, never a timer."""
        s = self.stats
        s[key] = s.get(key, 0) + 1
        n = s.get("cold_rounds", 0) + s.get("cold_declines", 0)
        if n == 1 or n % IDLELOAD_LOG_EVERY == 0:
            split = "on" if getattr(self, "idle_split_on", cold_split_on()) else \
                f"off({getattr(self, 'idle_split_why', '') or 'switch FLLIPER_V100_COLD_SPLIT'})"
            log(f"V100-IDLELOAD rank={self.rank} cold_rounds={s.get('cold_rounds', 0)} declines={s.get('cold_declines', 0)} split={split}")

    def _sit_out_round(self, round_no: int) -> None:
        """qwen-uebertrag-1223 (q14): the host runs round ``round_no`` without this card (``FormhpExchangeV2.sit_out``: one header with ``n_chunks = 0`` -- the partner cards compute every
        expert it holds). Nothing to compute, nothing to answer: only the count moves on. A table record due AT this round is applied and acked now, before the count moves -- one round later
        its stamp would have passed and its ack would name the wrong round."""
        self._apply_control(round_no)
        self._t_done_prev = 0.0             # the gap until the next request is the host's pass, not a re-arm gap
        n = self.stats["sat_out_rounds"] = self.stats.get("sat_out_rounds", 0) + 1
        self.stats["rounds"] += 1
        if n <= 3 or n % 256 == 0:
            log(f"SIT-OUT #{n}: the host runs prefill round {round_no} without this card (its experts are computed by the partner cards); no request, no answer (q14)")

    def _skipped_rounds(self, round_no: int, st: Sequence[int]) -> int:
        """How many whole rounds the host skipped this seat, from a PROTOCOL abort of the armed layer-0 wait (d_state SEQ = this
        round's layer-0 seq, LAST_VALUE = header seq << 32 | rows): the header is the layer-0 window of a LATER round (the seq
        difference a positive multiple of layers_per_round in the half space). 0 = a real protocol violation."""
        if (st[1] >> 56) != self.K.K["FORMHP_ABORT_PROTOCOL"]:
            return 0
        L = self.g.layers_per_round
        seq0 = seq_of(round_no, 0, L)
        if (st[5] & 0xFFFFFFFF) != seq0:
            return 0
        d = ((st[3] >> 32) - seq0) % SEQ_MODULUS
        if 0 < d < SEQ_MODULUS // 2 and d % L == 0:
            return d // L
        return 0

    #: formhp-v100eager-1109: round count of the next eager-counter FEATURE-EFFECT line (set per boot in __init__; the class value serves stubs)
    _eff_next = EAGER_EFFECT_EVERY_ROUNDS
    #: the liveness DEADLINE of the round wait (seconds): how often the armed/idle round is checked for a stop request, a dead host and a pending
    #: record (the ack-release fallback). It is NOT how the end of the round is found -- that is the waiter thread's wake-up on the CUDA event.
    LIVENESS_S = 0.002

    def _rt_flush(self) -> None:
        """Drain the round instrument's samples (the waiter thread, after it woke the driver): ``peer-round-gap`` = next launch - previous round
        done (the re-arm gap the host's next request meets), ``peer-round-handoff`` = event done in the waiter -> the driver running again."""
        q = self.__dict__.get("_rt_buf")
        while q:
            try:
                name, ms = q.popleft()
            except IndexError:
                return
            ev_note(name, ms, every=8192)

    def _wait_round(self, round_no: int, ev: torch.cuda.Event) -> Optional[str]:
        """Wait for the round's CUDA event ON ITS EVENT: a waiter thread sleeps in ``cudaEventSynchronize`` and wakes this thread (formhp-v100-
        t2events-1107; before: ``ev.query()`` + ``time.sleep(0.0001)``, up to 100 us plus timer slack on every round end). Every
        ``LIVENESS_S`` (2 ms, the named liveness deadline) ask the board (stop request, host state, host heartbeat). A stop request
        while the round is still idle (layer 0 not passed) releases the armed wait SOFTLY (STOP); any other host-gone verdict -- or a
        stop that comes in-round -- writes PEER_GONE into the mirror, which also ends an in-round wait (no 10 s device deadline
        on a dead host)."""
        want = round_no + 1
        seq0 = seq_of(round_no, 0, self.g.layers_per_round)
        gone = None
        released = False
        rw = self.__dict__.get("_rw")
        if rw is None:
            from collections import deque

            self._rt_buf = deque(maxlen=4096)
            rw = self._rw = _RoundWaiter(getattr(self, "dev", None), f"v100-roundwait-r{getattr(self, 'rank', 0)}", self._rt_flush)
        fin, failed, box = threading.Event(), [], [0]
        rw.post(ev, fin, failed, box)
        with self._idle_lk:
            self._idle_ctx = (want, seq0)
        try:
            self._release_idle_for_done_job()  # a job that finished before this wait armed (formhp-ackevent-1107, review R1)
            if self._wake_on:   # formhp-idleloop-1112 I3B5: an IDLE that came BEFORE this wait armed found no idle ctx to release -- one state read closes the window (a condition, not a poll)
                _pw = _peerwake.peer_wake()
                if _pw is not None and _pw.idle_signalled():
                    self._release_idle_for_wake()
            q = getattr(self, "_quiet_q", None)
            if q is not None and not q.empty():
                self._release_idle_for_quiet()   # pf2b-v100stage-1109: a quiet window asked before this wait armed
            while not fin.is_set():
                if gone is None:
                    if not released and self.K.idle_ctrl_event is None and int(self.words_np[1]) != want and self._ctl_ack_due():
                        # formhp-ackfrist-1107: a COMMIT / LAND is pending in the inbox -- it is applied and acked NOW (the boundary), not with
                        # the next request, which may be minutes away and then finds the host's ack deadline long run out. The 3080s' release
                        # of the same rule (formhp_peer_graph._run_prearmed, every liveness tick); same soft word, same boundary.
                        # formhp-ackevent-1107: only the FALLBACK of a library without the kernel's idle control event.
                        with self._idle_lk:
                            if int(self.words_np[0]) == 0:
                                self.words_np[0] = (self.K.soft_reason << 56) | (self.K.soft_ctrl << 48) | seq0
                        released = True
                        self.stats["ack_release"] = self.stats.get("ack_release", 0) + 1
                        if self.stats["ack_release"] <= 4 or self.stats["ack_release"] % 256 == 0:
                            log(f"ACK-RELEASE #{self.stats['ack_release']}: a table record is pending in the inbox -- the idle armed wait is "
                                "released, the boundary applies and acks it now (formhp-ackfrist-1107)")
                    if (not released and self.K.idle_ctrl_event is not None and int(self.words_np[1]) != want and self._armed_blind()
                            and self._ctl_ack_due()):
                        # formhp-nohalt-1120 (P2B93: prefill rooms refused once behind a published switch, granted ~500 ms later): this round was
                        # armed BLIND (arm[0] = -1: a stamped COMMIT held, ``_ctl_arm_off``) -- the kernel does not watch the inbox. The host made
                        # that record due at once (its RUN ended before the stamped head: the stamp was rewritten to 0); applied and acked NOW, not
                        # with the next request. ``_ctl_ack_due`` reads the stamp at every look: a record that still holds releases nothing.
                        with self._idle_lk:
                            if int(self.words_np[0]) == 0:
                                self.words_np[0] = (self.K.soft_reason << 56) | (self.K.soft_ctrl << 48) | seq0
                        released = True
                        self.stats["stamp_release"] = self.stats.get("stamp_release", 0) + 1
                        if self.stats["stamp_release"] <= 4 or self.stats["stamp_release"] % 256 == 0:
                            log(f"STAMP-RELEASE #{self.stats['stamp_release']}: the held stamped record became due at once (the host's boundary) -- the "
                                "blind armed wait is released, the boundary applies and acks it now (formhp-nohalt-1120)")
                    why = self._stop_reason()
                    if why is not None:
                        gone = why
                        with self._idle_lk:
                            if why == SHUTDOWN_REASON and int(self.words_np[1]) != want:
                                self.words_np[0] = (self.K.soft_reason << 56) | (self.K.soft_stop << 48) | seq0
                            else:
                                self.words_np[0] = (self.K.K["FORMHP_ABORT_PEER_GONE"] << 56) | (0 << 48) | seq0
                if fin.wait(self.LIVENESS_S):
                    break
            self._rt_buf.append(("peer-round-handoff", (time.perf_counter_ns() - box[0]) / 1e6))
        finally:
            with self._idle_lk:
                self._idle_ctx = None
        if failed:
            raise failed[0]
        return gone

    # -- eager round (prefill windows, rows without a graph): FormhpExchangeV2.await_request / send_partial, one poll per chunk
    def _spin(self, ready: Callable[[], bool], what: str) -> None:
        t0 = time.monotonic()
        nxt = t0
        while not ready():
            now = time.monotonic()
            if now >= nxt:
                nxt = now + 0.002
                why = self._stop_reason()
                if why == SHUTDOWN_REASON:  # formhp-v100-1106: a requested shutdown mid-round is an orderly end (rc 0, EXITED)
                    raise V100PeerStop(f"{what}: {why}")
                if why is not None:
                    raise V100PeerError(f"{what}: host gone while waiting ({why})")
            if now - t0 > self.v["deadline_s"]:
                raise V100PeerError(f"{what}: deadline {self.v['deadline_s']} s passed")

    def _eager_fields(self) -> str:
        """formhp-v100eager-1109: the eager-round counters by cause as ``k=v`` words (appended to the FEATURE-EFFECT line). ``eager_rows_gt_buckets`` =
        windows whose row count has no graph, ``eager_soft`` = every other soft decline (chunks of a prefill, unknown codes), ``eager_prefill_defect`` = the
        named prefill defects (``prefill_defect:<key>``, formhp-v100set-1110), ``prefill_passes`` = eager expert passes of prefill windows (layer x chunk);
        ``eager_by`` = ``reason:n,...`` the same eager rounds by named live reason; ``eager_pct`` = eager rounds of all rounds."""
        s = self.stats
        n = max(1, int(s["rounds"]))
        # formhp-v100set-1110 (review of eagerlive E2): the breakdown by NAMED reason rides the line too (an EXIT-less SIGTERM stop leaves no EXIT stats)
        by = ",".join(f"{k}:{v}" for k, v in sorted((s.get("eager_by_reason") or {}).items())) or "-"
        return (f"eager_rounds={s['eager_rounds']} eager_rows_gt_buckets={s['eager_rows_gt_buckets']} eager_rows_max={s['eager_rows_max']} "
                f"eager_soft={s['eager_soft']} eager_prefill_defect={s.get('eager_prefill_defect', 0)} eager_by={by} prefill_passes={s['prefill_passes']} rounds={s['rounds']} "
                f"graph_rounds={s['graph_rounds']} eager_pct={100.0 * s['eager_rounds'] / n:.2f} graphs_max={max(self.graphs) if self.graphs else 0}")

    def _grouped_window(self) -> str:
        """formhp-v100grouped-1110 (K1d): the grouped decode pass's live numbers for the window just flushed. Returns the words appended to the FEATURE-EFFECT name=peer-roundclock
        line (``path=grouped|lookup packs_per_layer= packs_per_lookup= us_per_pack=``) and, as a side effect, writes the separate ``FEATURE-EFFECT name=v100-grouped`` line (the
        Nutzenmass: us per pack and packs per lookup). The counters are the plan kernel's own, read once per window by ``V100Experts.grouped_fields`` (24 bytes). A seat whose
        lib has no grouped pass (other forms) returns ''. An instrument never stops the peer."""
        f = getattr(self.lib, "grouped_fields", None)
        if f is None:
            return ""
        try:
            comp = None
            vals = sorted(getattr(self.rclk, "_v", {}).get("compute", [])) if self.rclk is not None else []
            if vals:
                comp = float(vals[len(vals) // 2])
            words, fe = f(compute_ms_p50=comp, layers=int(self.g.layers_per_round), rounds=int(self.stats.get("rounds", 0)))
            log(f"FEATURE-EFFECT name=v100-grouped rank={self.rank} seat={self.seat} {fe}")
            return words
        except Exception:  # noqa: BLE001 -- an instrument never stops the peer
            return ""

    def _window_fields(self) -> str:
        """The words the roundclock flush appends to its FEATURE-EFFECT line: the eager counters (formhp-v100eager-1109) and the grouped pass (formhp-v100grouped-1110)."""
        g = self._grouped_window()
        return self._eager_fields() + (" " + g if g else "")

    def _eager_effect(self) -> None:
        """formhp-v100eager-1109: every ``EAGER_EFFECT_EVERY_ROUNDS`` rounds (a round-boundary event, no timer). A seat WITH the roundclock needs nothing
        here: its own flush (every FLLIPER_FORMHP_PEER_ROUNDCLOCK-th round, 256) carries the counters as the last fields of the FEATURE-EFFECT
        name=peer-roundclock line (``extra_fn``) -- no second line, no window cut short (review G1). Only a seat WITHOUT it (switch off) writes the same
        words as one FEATURE-EFFECT name=v100-eager line."""
        self._eff_next = int(self.stats["rounds"]) + EAGER_EFFECT_EVERY_ROUNDS
        try:
            if self.rclk is None:
                log(f"FEATURE-EFFECT name=v100-eager rank={self.rank} seat={self.seat} active=1 metric=eager_pct {self._eager_fields()}")
                self._grouped_window()   # formhp-v100grouped-1110: a seat without the roundclock still writes its own name=v100-grouped line
        except Exception:  # noqa: BLE001 -- an instrument never stops the peer
            pass

    def _eager_cause_take(self) -> str:
        """formhp-v100eagerlive-1110: the prefill-defect name ``_serve_prefill_window`` left for THIS eager round ("" = none: a decode window / a plain soft
        code); read once and cleared, so a cause never carries into the next round."""
        return self.__dict__.pop("_eager_cause", "")

    def _eager_live(self, reason: str, hdr_word: int, n_chunks: int, quiet: bool = False) -> None:
        """formhp-v100eagerlive-1110: count one eager round under ``reason`` (stats eager_by_reason, the breakdown of eager_rounds) and write
        ``V100 EAGER reason=<r> bs=- rows=<dense rows> chunks=<n> n=<events of this reason> total=<all eager rounds, this one included> rank= seat=`` at the
        1st and then every ``EAGER_LIVE_EVERY``-th event of that reason. Event-driven (called once per eager round): an integer increment and a modulo
        compare; the string is built only when the line is due. ``bs`` is not known to the peer (the header names rows and chunks only) and reads ``-``.
        ``quiet`` (formhp-v100set-1110, review of pf3080 B1: no double live lines): the window's defect was already written by the shared ``PrefillGraphs.note_eager`` (its own
        1st / 64th line, with the full text) -- the event is COUNTED here (eager_by_reason, eager_by on the effect line) and no second line is written."""
        # formhp-pf3080-1110 "ein Code": the counter and the line are the shared pattern module's (the 3080 peers use the same function, label "3080 EAGER")
        try:
            line = _pfpieces.eager_live_line(self.stats.setdefault("eager_by_reason", {}), reason, split_prefill_header(hdr_word)[0], n_chunks,
                                             int(self.stats["eager_rounds"]) + 1, rank=self.rank, seat=self.seat, label="V100 EAGER", every=EAGER_LIVE_EVERY,
                                             quiet=quiet)
            if line is not None:
                log(line)
        except Exception:  # noqa: BLE001 -- an instrument never stops the peer
            pass

    def _eager_round(self, round_no: int) -> None:
        g = self.g
        D = g.buffer_depth
        stride = g.stride_rows
        last_part: Dict[int, Tuple[int, int]] = {}
        with torch.cuda.stream(self.stream):
            for layer in range(g.layers_per_round):
                seq = seq_of(round_no, layer, g.layers_per_round)
                k, n = 0, 1
                while k < n:
                    slot = k % D
                    use = g.use(self.cb, round_no, layer, k)
                    self._spin(lambda: seq_not_older(self.win.read_u32(g.peer_req_arrive_flag(slot)), use), f"request round {round_no} layer {layer} chunk {k}")
                    base = g.peer_req_slot(slot)
                    # formhp-v100-visibility-1107: the request flag is in (ARRIVAL was the 5090's read-back fence); the VISIBILITY step comes
                    # before the first read of the header / payload -- Fix A, part 2. Eager path = a host thread here, so the host call is legal.
                    self._vis_flush("eager-request")
                    h_seq, h_chunk, h_n, h_word = struct.unpack("<4I", self.win.read(base, 16))
                    if (h_seq != seq or h_chunk != k) and self.vis is not None and self.vis.rereads_on:
                        # a header that is not this chunk's would kill the peer (V100PeerError below): look ONCE more behind a flush first
                        self._vis_flush("eager-request-hdr-reread")
                        h2 = struct.unpack("<4I", self.win.read(base, 16))
                        self.vis.note_reread("eager-request-hdr", h2[0] == seq and h2[1] == k, ctx=f"round {round_no} layer {layer} chunk {k}",
                                             on_ok="chunk served", on_bad="V100PeerError")
                        h_seq, h_chunk, h_n, h_word = h2
                    # formhp-pfcompact-1106: a compact header = bit 31 | dense rows << 16 | n (n hit rows follow, 0 <= n <= dense)
                    compact = bool(h_word & 0x80000000)
                    if compact and not self.pf_compact:
                        raise V100PeerError(f"compact prefill header (word {h_word:#x}) at round {round_no} layer {layer} chunk {k}, "
                                            "but the handshake agreed prefill_rows=full")
                    h_rows = (h_word >> 16) & 0x7FFF if compact else h_word  # the chunk's DENSE rows (plan checks, partial dtype)
                    n_rows = (h_word & 0xFFFF) if compact else h_word  # the rows in the slot
                    if compact and n_rows > h_rows:
                        raise V100PeerError(f"compact header: {n_rows} rows of {h_rows} at round {round_no} layer {layer} chunk {k}")
                    if h_seq != seq or h_chunk != k or not 1 <= h_rows <= stride:
                        raise V100PeerError(f"request header (seq {h_seq}, chunk {h_chunk}, n {h_n}, rows {h_rows}) at round {round_no} "
                                            f"layer {layer} chunk {k}, expected seq {seq} chunk {k}")
                    if k == 0:
                        n = h_n
                    elif h_n != n:
                        raise V100PeerError(f"chunk {k} of window ({round_no}, {layer}) announces {h_n} chunks, chunk 0 said {n}")
                    if g.is_prefill(h_rows, n) and not self.prefill:
                        raise V100PeerError(f"prefill window (round {round_no}, layer {layer}, {n} chunks, {h_rows} rows) sent to rank "
                                            f"{self.rank} seat {self.seat}, a prefill=False seat (V100 Gen3 x4): the host's placement "
                                            "must keep prefill rows off this card")
                    if k < n - 1 and h_rows != g.prefill_sub_chunk_rows:
                        raise V100PeerError(f"non-final chunk {k} has {h_rows} rows, the plan says {g.prefill_sub_chunk_rows}")
                    nh, ni = n_rows * g.hidden_size * 2, n_rows * g.top_k * 4
                    body = self.win.t[base + 16: base + 16 + nh + 2 * ni].clone()
                    h = body[:nh].view(torch.bfloat16).view(n_rows, g.hidden_size)
                    ids = body[nh:nh + ni].view(torch.int32).view(n_rows, g.top_k)
                    w = body[nh + ni:].view(torch.float32).view(n_rows, g.top_k)
                    self.host.t[g.host_req_consumed_flag(slot): g.host_req_consumed_flag(slot) + 4].copy_(_u32_dev(use, self.dev))  # request consumed (after the clone, stream order)
                    if n_rows:
                        # the expert pass of the n rows; its kernel configuration must follow the per-expert rows (unchanged by the
                        # compaction), not the chunk's total rows -- pass h_rows as the size hint where the library picks a config by M
                        _pf = g.is_prefill(h_rows, n)
                        if _pf:
                            self.stats["prefill_passes"] = self.stats.get("prefill_passes", 0) + 1   # formhp-v100eager-1109: one eager expert pass of a prefill window (layer x chunk)
                        part = self._partial(layer, h, ids, w, _pf)
                    else:
                        part = torch.zeros((0, g.hidden_size), dtype=torch.float32, device=self.dev)  # no hit row: nothing to compute
                    if compact:
                        self.stats["compact_rows"] = self.stats.get("compact_rows", 0) + n_rows
                        self.stats["compact_dense_rows"] = self.stats.get("compact_dense_rows", 0) + h_rows
                    # credit for the partial slot
                    if k >= D:
                        self._spin(lambda: seq_not_older(self.win.read_u32(g.peer_part_consumed_flag(slot)), (use - 1) % SEQ_MODULUS),
                                   f"partial credit round {round_no} layer {layer} chunk {k}")
                    elif g.is_prefill(h_rows, n):
                        prev = last_part.get(slot)
                        if prev is not None and prev[0] == layer - 1:
                            self._spin(lambda: seq_not_older(self.win.read_u32(g.peer_part_consumed_flag(slot)), prev[1]),
                                       f"xwin credit round {round_no} layer {layer} chunk {k}")
                    pb = g.partial_bytes(h_rows, n)
                    payload = (part if pb == 4 else part.to(torch.bfloat16)).contiguous().view(torch.uint8).view(-1)
                    dst = g.host_part_slot(self.seat, slot)
                    self.host.t[dst: dst + 16].copy_(_u32s_dev((seq, k, n, h_word), self.dev))  # compact: the same word back
                    self.host.t[dst + 16: dst + 16 + payload.numel()].copy_(payload)
                    flag_off = g.host_part_arrive_flag(self.seat, slot)
                    self.host.t[flag_off: flag_off + 4].copy_(_u32_dev(use, self.dev))
                    self.stream.synchronize()
                    last_part[slot] = (layer, use)
                    k += 1

    def close(self, state: int, reason: str, code: int = 0) -> None:
        if getattr(self, "stage_svc", None) is not None:
            try:
                self.stage_svc.close()
            except Exception:  # noqa: BLE001
                pass
        self.board.set_state(state, reason, code)
        if getattr(self, "_round_split", None) is not None:
            for _ln in self._round_split.lines(self.rank):
                log(_ln)
        if getattr(self, "pfg", None) is not None:
            self._pf_device_counters()
            log(self.pfg.effect_line())  # v100-prefill-graph-1109 FEATURE-EFFECT at the end of the peer: prefill_graph_pieces / eager_prefill / pad_ratio / pool_mib
        if getattr(self, "vis", None) is not None:
            log(self.vis.effect_line())  # formhp-v100-visibility-1107 FEATURE-EFFECT at the end of the peer (also when no lane job ran)
            if isinstance(getattr(self, "stats", None), dict):
                self.stats["vis"] = self.vis.snapshot()  # the visibility counters in the final reply
        self.reply.update(state=STATE_NAME[state] if state != STATE_ERROR else "error", error=reason if state == STATE_ERROR else None,
                          reason=reason, stats=getattr(self, "stats", None))
        try:
            write_json_atomic(reply_path(self.shm_dir, self.rank), dict(self.reply, t_ns=time.time_ns()))
        except OSError:
            pass
        if getattr(self, "vramask", None) is not None:   # formhp-v100vramask-1110: wake + join the asking thread, last line of the ask side
            try:
                log(self.vramask.effect_line())
                self.vramask.close()
            except Exception:  # noqa: BLE001
                pass
        self.board.stop_heartbeat()


def _u32s_dev(vals: Sequence[int], dev: torch.device) -> torch.Tensor:
    return torch.frombuffer(bytearray(struct.pack(f"<{len(vals)}I", *[v % SEQ_MODULUS for v in vals])), dtype=torch.uint8).to(dev)


def _u32_dev(v: int, dev: torch.device) -> torch.Tensor:
    return _u32s_dev((v,), dev)


def _fresh_handshake(hp: str, shm_dir: str, rank: int) -> Any:
    """The handshake at ``hp`` if it belongs to a LIVE host (dict); a str naming why it is stale; None when there is none yet.

    Boot 230v5e restart (06.11.): a handshake left by a dead boot (its board gone, or its host EXITED / ERROR / silent)
    killed freshly started peers with FileNotFoundError. A stale handshake is skipped and the peer keeps waiting; it is not
    deleted here (the host's files are the starter's to clean). The host liveness is the board's host slot (state + heartbeat,
    CLOCK_MONOTONIC is one clock for the container and this process), not the file's timestamp: a peer restarted while a
    live host waits must still take that host's (older) handshake."""
    if not os.path.exists(hp):
        return None
    try:
        with open(hp) as f:
            hs = json.load(f)
        bd = hs.get("board") or {}
        bpath = map_path(bd["path"], shm_dir) if bd.get("path") else ""
        if not bpath or not os.path.exists(bpath):
            return f"boot {hs.get('boot_id')}: its board {bpath or '?'} does not exist"
        b = Board(bpath, int(bd["world"]), int(rank))
        why = b.host_stop_reason(int(hs["geometry"]["host_rank"]), float(hs.get("host_timeout_s", 60.0)))
        if why:
            return f"boot {hs.get('boot_id')}: {why}"
        return hs
    except (OSError, ValueError, KeyError, TypeError, V100PeerError) as exc:   # torn file / foreign board: look again next time
        return f"unreadable ({type(exc).__name__}: {exc})"


def wait_handshake(hp: str, shm_dir: str, rank: int, wait_s: float, t0: Optional[float] = None, fresh: Optional[Callable[..., Any]] = None):
    """The live host's handshake (dict), or None after ``wait_s``.

    formhp-v100-t2events-1107 (Takt-Audit point 5): the handshake is found on its FILE EVENT (inotify on the shm directory: the host writes it by
    tmp + os.replace), not by a 0.2 s poll. Armed BEFORE the first look, so a file that lands between the look and the wait stays queued. The
    host's heartbeat is on before it writes the handshake (begin_early_join), so a fresh file is a live host's; ``HS_DEADLINE_S`` is the brake
    (named when it, not an event, found the file). Without inotify: the old 0.2 s interval, named."""
    fresh = fresh or _fresh_handshake
    t0 = time.time() if t0 is None else t0
    stale_seen = None
    watch = None
    try:
        watch = ev_stat() and _EVSTAT["lib"].DirWatch(shm_dir)
    except Exception as exc:  # noqa: BLE001
        log(f"no inotify watch on {shm_dir} ({type(exc).__name__}: {exc})")
    if watch is not None and not watch.usable:
        log(f"no inotify on {shm_dir} ({watch.why}) -- the handshake wait falls back to a 0.2 s interval")
        watch.close()
        watch = None
    if watch is None:
        log("handshake wait: INTERVAL FALLBACK 0.2 s (no file event available)")
    waited, braked = False, False
    try:
        while True:
            if time.time() - t0 > wait_s:
                log(f"no handshake after {wait_s:.0f} s")
                return None
            hs = fresh(hp, shm_dir, rank)
            if isinstance(hs, dict):
                if watch is not None and waited:
                    try:
                        if braked and watch.wait(0.0):
                            braked = False   # an event was queued meanwhile: it found it, not the deadline
                        if braked:
                            ev_deadline("peer-handshake", "the handshake file was there but no file event woke the wait")
                        else:
                            ev_note("peer-handshake", max(0.0, (time.time() - os.stat(hp).st_mtime) * 1e3))
                    except OSError:
                        pass
                return hs
            if hs is not None and hs != stale_seen:   # a stale one: name it once, keep waiting (boot 230v5e restart)
                log(f"stale handshake {hp} skipped ({hs}); waiting for a fresh one")
                stale_seen = hs
            if watch is not None:
                waited = True
                braked = not watch.wait(max(0.0, min(HS_DEADLINE_S, wait_s - (time.time() - t0))))
            else:
                time.sleep(0.2)
    finally:
        if watch is not None:
            watch.close()


# =====================================================================================================================================
def onecard_strict() -> bool:
    """FLLIPER_V100_ONECARD (default ON): a rank that sees more than one card refuses; 0 = named warning only."""
    return str(os.environ.get("FLLIPER_V100_ONECARD", "1")).strip().lower() not in ("0", "false", "off", "no")


def onecard_violation(n_visible: int, cuda_visible_devices: Optional[str]) -> Optional[str]:
    """None when this rank sees exactly the one card it serves (or none yet counted); else the named reason. Pure."""
    if int(n_visible) <= 1:
        return None
    return (f"this rank sees {int(n_visible)} cards (CUDA_VISIBLE_DEVICES={cuda_visible_devices!r}): one card per rank is the rule -- the first torch.cuda call and every thread without "
            f"set_device would put a context on device 0, another rank's card. Start the rank with CUDA_VISIBLE_DEVICES=<the UUID of its card> (v100_init.sh / foreign_rank do)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    _args = list(sys.argv[1:] if argv is None else argv)
    if "--graphlib" in _args:   # formhp-einecode B1: build / check of the prebuilt sm70 library; no handshake, no card
        return graphlib_cli(_args)
    ap = argparse.ArgumentParser(description="Form B V100 experts peer (run under nvv)")
    ap.add_argument("--shm-dir", required=True, help="host path of FLLIPER_FORMHP_SHM_DIR (handshake / reply / board / shm windows)")
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--bdf", required=True, help="PCI address of this V100, e.g. 0000:14:00.0")
    ap.add_argument("--wait-s", type=float, default=3600.0, help="how long to wait for the handshake file")
    ap.add_argument("--model-dir", default=None, help="override the handshake's model_dir (host path)")
    a = ap.parse_args(argv)
    return serve_rank(a.shm_dir, a.rank, a.bdf, a.wait_s, model_dir=a.model_dir)


def serve_rank(shm_dir: str, rank: int, bdf: str, wait_s: float = 3600.0, *, model_dir: Optional[str] = None) -> int:
    """The V100 card profile's RUNNER (``CardProfile.rank_peer_module`` -> this function): wait for the host's handshake, register on the detach board, serve the exchange until the host
    goes. ``main`` is only its argparse shell; the scheduler entry of a foreign card (``flliper.srt.formhp_scheduler_rank.run_scheduler_process``) calls it directly. Returns the exit code
    (0 = served and ended, 1 = error, 2 = no handshake)."""
    import faulthandler

    faulthandler.enable(all_threads=True)  # boot 230v5e #2: a native crash names its Python stacks in /var/log/v100-peer-r<rank>.log
    hp = handshake_path(shm_dir, rank)
    log(f"rank {rank} on {bdf}: waiting for {hp}")
    t0 = time.time()
    hs = wait_handshake(hp, shm_dir, rank, wait_s, t0)
    if hs is None:
        return 2
    peer = None
    try:
        peer = V100Peer(hs, shm_dir, bdf, model_dir=model_dir)
        why = peer.serve_forever()
        log(f"EXIT rank {rank}: {why}; stats {peer.stats}")
        peer.close(STATE_EXITED, why)
        return 0
    except V100PeerStop as exc:  # formhp-v100-1106: requested shutdown that arrived mid-round
        log(f"EXIT rank {rank}: {exc}; stats {getattr(peer, 'stats', None)}")
        if peer is not None:
            peer.close(STATE_EXITED, str(exc))
        return 0
    except BaseException as exc:
        msg = f"{type(exc).__name__}: {exc}"
        log(f"ERROR rank {rank}: {msg}")
        rc = EXIT_STATIC if isinstance(exc, V100PrebuiltMissing) else 1   # a static fault: rc 78, the starter does not restart-loop on it
        if rc == EXIT_STATIC:
            log(f"EXIT-STATIC rank {rank} rc={rc}: no restart cures a missing prebuilt library (v100_init.sh refuses the start by name)")
        if peer is not None:
            peer.close(STATE_ERROR, msg, rc)
        else:
            try:
                write_json_atomic(reply_path(shm_dir, rank), {"schema": REPLY_SCHEMA, "version": SCHEMA_VERSION, "rank": rank,
                                                              "boot_id": hs.get("boot_id"), "state": "error", "error": msg,
                                                              "t_ns": time.time_ns()})
                bd = hs.get("board", {})
                b = Board(map_path(bd["path"], shm_dir), int(bd["world"]), rank)
                b.set_state(STATE_ERROR, msg, 1)
            except Exception:  # noqa: BLE001
                pass
        return rc


if __name__ == "__main__":
    sys.exit(main())
