# SPDX-License-Identifier: MIT AND Apache-2.0
"""FORMHP-KVSTREAM: the QSA layers' K/V of the Form B host live in pinned host RAM; the 5090 holds a resident ring (formhp-kvstream-1102).

(02.11.2026) Basalt's way of streaming the K/V is taken over.
Default ON, emergency switch ``FLLIPER_FORMHP_KV_STREAM=0`` (K/V whole on the card as before).

WHY (Basalt issue #52, same model Qwen3.8-Flash-Next on 16 GB cards): ``--kv-resident 32768`` keeps 2.3 GiB of KV on the card at 1M tokens and the
rest of the VRAM for experts; Basalt's elastic KV took the expert cache 3431 -> 799 slots at depth, prefill 3083 -> 721 t/s; one card at 510k:
1293 t/s elastic against 4309 t/s resident-ring. Our 230x: the KV stage took the 5090 from 77 to 14 expert slots per layer. Here: stage 720896 = 8.77 GiB of K/V
and keys on the card -> ~1.67 GiB (the ring + the indexer's compressed keys), +57 expert slots per layer (port map kv-stream-portmap-1102.md).

THE MECHANISM (Basalt kv_stream.cu, MIT; kernels in layers/moe/formhp_csrc/formhp_kvstream_kernels.cuh): per QSA layer a pinned device-mapped
host copy of the pool's K and V (identity layout, row r = token slot r), a resident arena of ``n_slots`` pages (one page = 4 cells = one indexer block),
and a residency map ``page_table[block] = slot | -1``. :meth:`LayerStream.resolve` makes every block a selection names resident, on device, capturable,
and returns the selection TRANSLATED into arena rows -- so the readers (``sparse_attn_rows_triton`` ...) run UNCHANGED on the arena.
:meth:`LayerStream.append` writes a cell to the host copy always and to its slot only if resident: no slot is ever stale, nothing is invalidated
after a rejected draft. Anything that writes the host copy WITHOUT the slots (a prefill unstage, a HiCache load-back, KV-BACK) calls :meth:`reset`
(Basalt #52 lesson, commit b1d1710).

SIZING (:func:`safe_slots`): the arena must hold the distinct blocks of ONE call: ``n_q x (ceil(cap / 4) + 2)`` -- 48 verify rows (6 seats x 8) x 515 =
24720 slots per layer. An overflow is never silent: the call COUNTS it (``ctl[3]``), releases the claim and masks the row (-1), and the runtime logs an
ERROR line. ``max_need`` (ctl[12]) is the largest count of MISSED blocks of one call; what the ring must hold is the call's WORKING SET (its distinct hit
slots + its missed blocks: a victim is never a slot the call itself uses), measured as ``max_set`` (ctl[23], formhp-ringset-1102) -- the only bound a
shrink by the OOM rule (only as much as needed, stepwise) may use. A size change at run time also invalidates the captured decode graphs (``n_slots`` and
the ring pointers are kernel arguments): ``FLLIPER_FORMHP_KV_STREAM_SLOTS`` sizes it at boot.

Fremdprojekte: Basalt (jesdga95/basalt @ b9f9b125, MIT): resolve / copy / reset kernel source 1:1 with the six named changes (kernels header), the
host-simulation test pattern is ours (formhp_host_sim.h), the build + ctypes pattern is layers/moe/formhp_zc.py's."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import logging
import math
import os
import sys
import threading
import time
import weakref
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from flliper.srt import formhp_pf_line as _pfline  # qwen-1223: the named steps of a marked wide pass (FORMHP-PFLINE)

logger = logging.getLogger(__name__)

MARK = "FORMHP-KVSTREAM"
RT = 1024  # the resolve block: fewer slots than this are refused (the clock sweep would see a slot twice)
CELLS_PER_BLOCK = 4
CTL_INTS = 48  # v100-1224: + the running call's own words (kCtlTicket ..) of the resolve on many blocks; before: formhp-d2b1-1104: 24 -> 34 (+5 u64 pairs for the H5a instrument, see the ctl comment in the kernels header); formhp-seats-1109: +1 (kCtlLive); formhp-kvs-oob-1111: +4 ([35] append_oob, [36] oob_t, [37] oob_row, [38] oob_first -- the APPEND-OOB instrument)
CTL_CALL = 39  # v100-1224: kCtlTicket, kCtlGo, kCtlDone, kCtlMiss, kCtlSet -- a running call's own words, zero between two calls but for the second
CTL_LIVE = 34  # formhp-seats-1109 (2b): the live ring size, a device word the resolve's clock sweep reads (0 = n_slots)
RING_CAP = 1 << 18  # pending writes of other streams the ring holds before it drops the whole map at the next resolve
RING_SLACK = 16384  # kRingSlack of the kernels header
RESIDENT_MIN_SLOTS = RT

#: formhp-kvs-oob-1111: host-side bookkeeping for the RUN-end context line (:func:`append_oob_context`), as counters_read()
#: saw it: {"count", "layer", "t", "row", "pool_rows", "last_n"} -- ``count`` the summed append_oob word, ``last_n`` the count
#: the LAST context line was written at (the line only fires when count ROSE since then). None = no read yet.
_OOB_STASH: Optional[Dict[str, int]] = None


def _host_int(req: Any, name: str) -> int:
    """One host integer of a request: 0 stays 0, None becomes -1."""
    v = getattr(req, name, None)
    return -1 if v is None else int(v)


def append_oob_context(reqs: Sequence[Any], req_to_token_pool: Any = None) -> Optional[str]:
    """ONE context line for the RUN-end: the host integers behind the APPEND-OOB counter word for the RUN that just
    ended -- context, not proof that one of these requests was the writer. Fires ONLY while ``append_oob`` keeps
    rising: with no new case since the last line it returns None (every further RUN-end would otherwise repeat the
    first case's words with ever-younger requests). The >=7 field names its source honestly: ``seat_row>=7`` with
    ``src=seat`` when a real seat hint exists (``req.seat_row`` or ``req_to_token_pool.seat_row_of``), else
    ``row>=7`` with ``src=pool_idx`` -- that one is the request's OWN pool index (the req_to_token seat row of the
    slot), not a measured seat. Pure host reads (getattr with defaults): no device access, no sync, never raises out."""
    stash = _OOB_STASH
    if stash is None:
        return None
    n = int(stash["count"])
    last = int(stash["last_n"])
    if n <= last:
        return None                                      # no NEW case since the last line: stay quiet
    stash["last_n"] = n
    seat_fn = getattr(req_to_token_pool, "seat_row_of", None) if req_to_token_pool is not None else None
    items = []
    seat_used = False
    for req in reqs:
        rid = getattr(req, "rid", "?")
        rpi = _host_int(req, "req_pool_idx")
        kc = _host_int(req, "kv_committed_len")
        ka = _host_int(req, "kv_allocated_len")
        sr = getattr(req, "seat_row", None)
        if sr is None and callable(seat_fn):
            try:
                sr = seat_fn(rpi)
            except Exception:  # noqa: BLE001 -- host hint only
                sr = None
        if sr is not None:
            seat_used = True
            row_ok = int(sr) >= 7
        else:
            row_ok = rpi >= 7
        items.append((rid, rpi, kc, ka, row_ok))
    src = "seat" if seat_used else "pool_idx"
    field = "seat_row>=7" if seat_used else "row>=7"
    return (f"{MARK} APPEND-OOB-CTX n={n} new={n - last} t={int(stash['t'])} row={int(stash['row'])} {field}: "
            f"reqs={items} (context of the RUN that just ended, not proven to be the writer; src={src})")


def _capture_collision(exc: BaseException) -> bool:
    """True when ``exc`` is a CUDA-graph-capture COLLISION (the operation was refused because a capture runs in this process), not a real fault.
    formhp-kvstream-moncap-1105 (the addendum to formhp-oom230ce-1105): the gate exclusion keeps the monitor's reads out of every capture that
    parallel_state.graph_capture wraps -- a collision that still lands (a global-mode capture bypassing that wrapper, a TMS pause, a window
    between check and call) must cost one TICK, not the monitor: boot 230ce lost its H5a counters for the rest of the boot to exactly such a
    death. Matches the CUDA runtime's own wording (cudaErrorStreamCaptureUnsupported: "operation not permitted when stream is capturing")."""
    try:
        m = str(exc).lower()
    except Exception:  # noqa: BLE001
        return False
    return "when stream is capturing" in m or "streamcaptureunsupported" in m.replace(" ", "") or "capture mode" in m

def _csrc():
    from flliper.srt.layers.moe import formhp_zc as zc

    return zc


def switch_on() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_KV_STREAM.get())


def wanted() -> bool:
    """The switch (default ON) under ``--formhp``; the caller adds the model condition (a QSA profile) and the rank role (the host)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_KV_STREAM.get()) and bool(envs.FLLIPER_FORMHP.get())


def rows_in_host_ram(mr: Any) -> bool:
    """nemochonk-1219 (k22): the K/V ROWS of ``mr``'s pool live in pinned host RAM -- the decision the pool build takes
    (model_executor/model_runner_kv_cache_mixin: a QSA profile, or a token-exact sparse-MQA indexer (Mistral Large 5), not the
    draft pool, not a Form A worker, the switch on). The ring and the per-token keys stay on the card."""
    if not wanted():
        return False
    if bool(getattr(mr, "is_draft_pool_worker", False)) or bool(getattr(mr, "is_draft_worker", False)):
        return False
    try:
        from flliper.srt.rank_role import this_rank_is_form_a_worker

        if this_rank_is_form_a_worker():
            return False
    except Exception:  # noqa: BLE001 -- no role registry: as the pool build would (it reads the same function)
        return False
    hf = getattr(getattr(mr, "model_config", None), "hf_config", None)
    if hf is None:
        return False
    if getattr(hf, "sparse_mqa_index_head_dim", None) is not None:
        return True
    try:
        from flliper.srt.layers.attention.qsa.config import parse_qsa_profile

        return parse_qsa_profile(hf) is not None
    except Exception:  # noqa: BLE001 -- no QSA profile readable: not streamed
        return False


def card_cell_only(mr: Any) -> bool:
    """nemochonk-1219 (k22): size ``mr``'s K/V pool by its CARD bytes a token -- the rows are in host RAM (:func:`rows_in_host_ram`), the ring
    is its own plan post (``kv_ring_bytes``) -- when the pool has a FIXED size. Under the K/V ladder (``formhp_kv_elastic.armed``: Qwen's group
    D) the stages size themselves and the boot stage keeps the cell it always had. Without this a fixed streamed pool was cut to
    available / (rows + keys): the plan books only the keys and the ring, so Mistral Large 5 at 1 048 576 tokens (11 520 B a token with
    the rows, 3 328 B on the card) would have been cut near 370 000."""
    if not rows_in_host_ram(mr):
        return False
    try:
        from flliper.srt import formhp_kv_elastic as _fke

        return not _fke.armed()
    except Exception:  # noqa: BLE001 -- the ladder module unreadable: no ladder
        return True


def safe_slots(n_q_max: int, cap: int) -> int:
    """Slots per layer that can hold the distinct blocks of one call at ``n_q_max`` rows of ``cap`` selected cells (Basalt: n_q x (cap / page + 2))."""
    return max(RESIDENT_MIN_SLOTS, int(n_q_max) * ((int(cap) + CELLS_PER_BLOCK - 1) // CELLS_PER_BLOCK + 2))


#: formhp-ringplan-1110: the seats / draft rows the ring builder assumes when the server args name none (``max_running_requests`` unset -> 6,
#: ``speculative_num_draft_tokens`` unset or 0 -> 1). ONE rule for the ring build (model_runner_kv_cache_mixin) AND the VRAM plan
#: (formhp_plan.FormHPPosts.measured_formb), so the plan books the ring the pool will build -- the 7xc 8-seat boot built 1.56 GiB against a
#: plan line of 1195 MiB (the plan priced 6 seats whatever the boot asked for).
DEFAULT_SEATS = 6
DEFAULT_DRAFT_ROWS = 1


def n_q_max_of(max_running_requests: Any, speculative_num_draft_tokens: Any) -> int:
    """Rows of one resolve call = seats x draft rows (``max_running_requests`` x ``speculative_num_draft_tokens``), the ``n_q_max`` of :func:`configure`."""
    return max(1, int(max_running_requests or DEFAULT_SEATS)) * max(1, int(speculative_num_draft_tokens or DEFAULT_DRAFT_ROWS))


def n_q_max_of_server_args(sa: Any) -> int:
    """:func:`n_q_max_of` read off a server-args object (the ring build's own call)."""
    return n_q_max_of(getattr(sa, "max_running_requests", None), getattr(sa, "speculative_num_draft_tokens", None))


# ------------------------------------------------------------------------------------------------------------------ the library
class KvsMap(ctypes.Structure):
    _fields_ = [
        ("page_table", ctypes.c_void_p),
        ("slot_block", ctypes.c_void_p),
        ("slot_stamp", ctypes.c_void_p),
        ("slot_ref", ctypes.c_void_p),
        ("ctl", ctypes.c_void_p),
        ("miss_block", ctypes.c_void_p),
        ("miss_slot", ctypes.c_void_p),
        ("ring", ctypes.c_void_p),
        ("ring_cap", ctypes.c_int64),
        ("n_blocks", ctypes.c_int64),
        ("n_slots", ctypes.c_int64),
        ("block_stamp", ctypes.c_void_p),  # formhp-d2b1-1104: (n_blocks,) epoch of the block's last eviction; 0 = counter off
        ("recent_win", ctypes.c_int32),    # the H5a window k in resolve epochs (set once per layer, survives ctl resets)
    ]


class KvsRuns(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_void_p * 4),
        ("dst", ctypes.c_void_p * 4),
        ("len", ctypes.c_int32 * 4),
        ("n", ctypes.c_int32),
    ]



class KvsPick(ctypes.Structure):
    """v100-1224 (formhp_kvstream_many.cuh): what a selection's lanes name -- rows of the pool, or (``r2t`` set) positions of the query's request."""
    _fields_ = [("lanes", ctypes.c_void_p), ("len", ctypes.c_void_p), ("req", ctypes.c_void_p), ("r2t", ctypes.c_void_p), ("stride", ctypes.c_int64), ("n_q", ctypes.c_int32),
                ("cap", ctypes.c_int32), ("max_col", ctypes.c_int32), ("len8", ctypes.c_int32), ("req8", ctypes.c_int32), ("pad", ctypes.c_int32)]


class KvsOwn(ctypes.Structure):
    """The rows this pass has stored: their packed bytes on the card."""
    _fields_ = [("loc", ctypes.c_void_p), ("src", ctypes.c_void_p * 2), ("n", ctypes.c_int32), ("loc8", ctypes.c_int32)]


class KvsCells(ctypes.Structure):
    """A pass's new cells for the one store kernel."""
    _fields_ = [("loc", ctypes.c_void_p), ("x", ctypes.c_void_p * 2), ("card", ctypes.c_void_p * 2), ("host", ctypes.c_void_p * 2), ("cell_step", ctypes.c_int64 * 2),
                ("head_step", ctypes.c_int64 * 2), ("n", ctypes.c_int32), ("loc8", ctypes.c_int32), ("heads", ctypes.c_int32), ("head_dim", ctypes.c_int32), ("row_bytes", ctypes.c_int32),
                ("pad", ctypes.c_int32)]


#: rows of a pass whose packed bytes stay on the card until its resolve (eight sessions' decode rows and room); a pass with more has them read back from the host copy, as before
OWN_ROWS = 128
#: the simulation (CPU tests) runs a block's 256 threads as real ones, 25 ms a cell: a wide store there goes through the quantiser and the append
SIM_STORE_ROWS = 16
#: why the selection is found on ONE block and the cells are stored in six launches although the switch is on (the boot's check), None = they are not
_MANY_OFF: List[Optional[str]] = [None]


def many_on() -> bool:
    """v100-1224: FLLIPER_FORMHP_KVS_MANY (default ON; read when a graph is recorded): the resolve spread over many blocks, a decode pass's positions looked up by it directly, and the
    new cells quantised, written to the host copy and announced in one launch (layers/moe/formhp_csrc/formhp_kvstream_many.cuh)."""
    from flliper.srt.environ import envs

    return _MANY_OFF[0] is None and bool(envs.FLLIPER_FORMHP_KVS_MANY.get())


SOURCES = ("formhp_kvstream.cu", "formhp_kvstream_kernels.cuh", "formhp_kvstream_many.cuh")
SIM_SOURCES = ("formhp_kvstream_sim.cpp", "formhp_kvstream_kernels.cuh", "formhp_kvstream_many.cuh", "formhp_host_sim.h", "formhp_door_common.h")

_LIB: Optional[ctypes.CDLL] = None
_SIM: Optional[ctypes.CDLL] = None


def _paths(names: Sequence[str]) -> List[str]:
    zc = _csrc()
    out = [os.path.join(zc.CSRC_DIR, n) for n in names]
    out.append(os.path.join(os.path.dirname(zc.CSRC_DIR), "formhp_door_protocol.h"))  # the sim's Makefile dependency, part of the build tag
    return [p for p in out if os.path.exists(p)]


def build_library(force: bool = False) -> str:
    """``libformhp_kvstream.so`` (nvcc sm_86 + sm_120, -Werror) once per source hash, serialised on a file lock."""
    return _csrc()._make("KVS_SO", "libformhp_kvstream", _paths(SOURCES), force, True)


def prebuild(out_dir: str) -> str:
    """Image build (``docker/delta_apply.sh``, rule JIT-BUILD=0): build ``libformhp_kvstream`` (nvcc sm_86 + sm_120, no GPU needed) into ``out_dir`` under the
    source-hash name ``formhp_zc._make`` looks for in the prebuilt dir at boot. Returns the path."""
    prev = os.environ.get("FLLIPER_FORMHP_ZC_LIB_DIR")
    os.environ["FLLIPER_FORMHP_ZC_LIB_DIR"] = out_dir
    try:
        return build_library(force=True)
    finally:
        if prev is None:
            os.environ.pop("FLLIPER_FORMHP_ZC_LIB_DIR", None)
        else:
            os.environ["FLLIPER_FORMHP_ZC_LIB_DIR"] = prev


def build_sim(force: bool = False) -> str:
    """``libformhp_kvstream_sim.so`` (g++): the same kernel source over the host simulation (CPU tests)."""
    return _csrc()._make("KVS_SIM_SO", "libformhp_kvstream_sim", _paths(SIM_SOURCES), force, False)


def _many_abi(L: ctypes.CDLL, prefix: str) -> None:
    fn = getattr(L, prefix + "many_abi")
    fn.argtypes, fn.restype = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int], ctypes.c_int
    buf = (ctypes.c_uint64 * 3)()
    fn(buf, 3)
    want = (ctypes.sizeof(KvsPick), ctypes.sizeof(KvsOwn), ctypes.sizeof(KvsCells))
    if tuple(buf) != want:
        raise RuntimeError(f"{MARK}: ABI drift (many): library {tuple(buf)} python {want}")


def _abi_check(L: ctypes.CDLL, name: str) -> None:
    u64 = ctypes.c_uint64
    fn = getattr(L, name)
    fn.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    fn.restype = ctypes.c_int
    buf = (u64 * 4)()
    fn(buf, 4)
    want = (ctypes.sizeof(KvsMap), ctypes.sizeof(KvsRuns), RT, CTL_INTS)
    if tuple(buf) != want:
        raise RuntimeError(f"{MARK}: ABI drift: library {tuple(buf)} python {want}")


def lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(build_library())
        _abi_check(L, "formhp_kvs_abi")
        _many_abi(L, "formhp_kvs_")
        vp, i32 = ctypes.c_void_p, ctypes.c_int
        L.formhp_kvs_reset.argtypes = [ctypes.POINTER(KvsMap), vp]
        L.formhp_kvs_request_drop.argtypes = [ctypes.POINTER(KvsMap), vp]
        L.formhp_kvs_set_live.argtypes = [ctypes.POINTER(KvsMap), i32, vp]
        L.formhp_kvs_resolve.argtypes = [ctypes.POINTER(KvsMap), vp, vp, i32, i32, ctypes.POINTER(KvsRuns), vp]
        L.formhp_kvs_append.argtypes = [ctypes.POINTER(KvsMap), vp, vp, vp, i32, i32, vp, vp, vp]
        L.formhp_kvs_resolve_many.argtypes = [ctypes.POINTER(KvsMap), ctypes.POINTER(KvsRuns), ctypes.POINTER(KvsPick), ctypes.POINTER(KvsOwn), vp, vp]
        L.formhp_kvs_store.argtypes = [ctypes.POINTER(KvsMap), ctypes.POINTER(KvsCells), vp]
        L.formhp_kvs_gather.argtypes = [vp, vp, vp, i32, i32, vp]
        L.formhp_kvs_gather_beside.argtypes = [vp, vp, vp, i32, i32, i32, vp]
        L.formhp_kvs_invalidate.argtypes = [ctypes.POINTER(KvsMap), vp, i32, vp]
        L.formhp_kvs_counters.argtypes = [ctypes.POINTER(KvsMap), ctypes.POINTER(ctypes.c_uint64)]
        L.formhp_kvs_host_alloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        L.formhp_kvs_host_alloc.restype = ctypes.c_uint64
        L.formhp_kvs_host_free.argtypes = [ctypes.c_uint64]
        _LIB = L
    return _LIB


_LIB_GIL: Optional[ctypes.PyDLL] = None


def gil_view(L: ctypes.CDLL, names: Sequence[str]) -> ctypes.PyDLL:
    """The same loaded library as a ``ctypes.PyDLL``: its calls keep the GIL (a CDLL call releases it and takes it back). For SHORT calls
    a side thread makes in a row -- a kernel launch, no wait: formhp-l3d-1221, the disk tier's restore drops every layer's ring blocks per
    batch, and each CDLL call would hand the GIL to the busy scheduler thread and wait up to the switch interval for it back. ``names``:
    the functions whose argtypes / restype are copied from ``L``."""
    G = ctypes.PyDLL(L._name)
    for n in names:
        f, g = getattr(L, n), getattr(G, n)
        g.argtypes, g.restype = f.argtypes, f.restype
    return G


def lib_gil() -> ctypes.PyDLL:
    """:func:`lib` with the GIL held across formhp_kvs_invalidate (see :func:`gil_view`)."""
    global _LIB_GIL
    if _LIB_GIL is None:
        _LIB_GIL = gil_view(lib(), ("formhp_kvs_invalidate",))
    return _LIB_GIL


def sim_lib() -> ctypes.CDLL:
    global _SIM
    if _SIM is None:
        S = ctypes.CDLL(build_sim())
        _abi_check(S, "formhp_kvs_sim_abi")
        _many_abi(S, "formhp_kvs_sim_")
        vp, i32 = ctypes.c_void_p, ctypes.c_int
        S.formhp_kvs_sim_reset.argtypes = [ctypes.POINTER(KvsMap)]
        S.formhp_kvs_sim_request_drop.argtypes = [ctypes.POINTER(KvsMap)]
        S.formhp_kvs_sim_set_live.argtypes = [ctypes.POINTER(KvsMap), i32]
        S.formhp_kvs_sim_resolve.argtypes = [ctypes.POINTER(KvsMap), vp, vp, i32, i32, ctypes.POINTER(KvsRuns), i32]
        S.formhp_kvs_sim_append.argtypes = [ctypes.POINTER(KvsMap), vp, vp, vp, i32, i32, vp, vp]
        S.formhp_kvs_sim_resolve_many.argtypes = [ctypes.POINTER(KvsMap), ctypes.POINTER(KvsRuns), ctypes.POINTER(KvsPick), ctypes.POINTER(KvsOwn), vp, i32]
        S.formhp_kvs_sim_store.argtypes = [ctypes.POINTER(KvsMap), ctypes.POINTER(KvsCells)]
        S.formhp_kvs_sim_gather.argtypes = [vp, vp, vp, i32, i32]
        S.formhp_kvs_sim_gather_beside.argtypes = [vp, vp, vp, i32, i32, i32]
        S.formhp_kvs_sim_invalidate.argtypes = [ctypes.POINTER(KvsMap), vp, i32]
        S.formhp_kvs_sim_counters.argtypes = [ctypes.POINTER(KvsMap), ctypes.POINTER(ctypes.c_uint64)]
        _SIM = S
    return _SIM


# ------------------------------------------------------------------------------------------------------------------ one layer
class LayerStream:
    """The residency machinery of ONE QSA layer. ``host_k`` / ``host_v``: ``[rows, row_bytes]`` uint8 (pinned for the device library: their device-mapped
    pointers are ``host_dev_k`` / ``host_dev_v``; a CPU test passes plain tensors and the simulation); ``arena_k`` / ``arena_v``: ``[n_slots * 4, row_bytes]``
    uint8 on the card. ``row_bytes`` = one cell of K (or V) of this layer: 512 B fp8 (2 heads x 256), 528 B int8 packed."""

    def __init__(self, host_k, host_v, arena_k, arena_v, n_slots: int, *, host_dev_k: Optional[int] = None, host_dev_v: Optional[int] = None,
                 sim: Optional[bool] = None, layer: int = -1):
        import torch

        self.layer = int(layer)
        rows, rb = int(host_k.shape[0]), int(host_k.shape[-1])
        if int(n_slots) < RESIDENT_MIN_SLOTS:
            raise ValueError(f"{MARK}: {n_slots} slots is fewer than the resolve block ({RESIDENT_MIN_SLOTS}): the clock sweep would take a slot twice")
        if rows % CELLS_PER_BLOCK:
            raise ValueError(f"{MARK}: the pool has {rows} rows, not a multiple of {CELLS_PER_BLOCK} (a page is 4 cells)")
        if (CELLS_PER_BLOCK * rb) % 16:
            raise ValueError(f"{MARK}: a block's K run ({CELLS_PER_BLOCK * rb} B) must be a multiple of 16 B (the copy moves 16 B per thread)")
        if rb % 16:
            # Review 14 e2e (poisoned host rows): the single-row refresh in append_kernel and gather_kernel move ``row_bytes / 16`` uint4 words from a row
            # start that must be 16 B aligned -- a row of e.g. 132 B (int8, 2 kv heads x head_dim 64: codes + fp16 scales) lost its last 4 B (the scale) in the
            # slot and would fault on a misaligned load on the card. The packed int8 cell of the production model (2 x 256 -> 528 B) and every fp8 cell are fine.
            raise ValueError(f"{MARK}: a K / V row is {rb} B, not a multiple of 16 B (the refresh / staging copies move 16 B per thread from an aligned row start); "
                             "FLLIPER_FORMHP_KV_STREAM=0 keeps the K/V whole on the card (or --kv-cache-dtype fp8_e4m3 for the fp8 cell)")
        self.rows, self.row_bytes, self.n_slots, self.n_blocks = rows, rb, int(n_slots), rows // CELLS_PER_BLOCK
        self.live_slots = int(n_slots)  # formhp-seats-1109 (2b): the live ring size (the device word ctl[CTL_LIVE]; 0 there = n_slots)
        self.asked = 0                  # the most places a call may need (safe_slots) since somebody set this to 0: speculative/formhp_wide_round, what its recording asks for
        self.sim = (not arena_k.is_cuda) if sim is None else bool(sim)
        dev = arena_k.device
        i32 = dict(dtype=torch.int32, device=dev)
        self.page_table = torch.full((self.n_blocks,), -1, **i32)
        self.slot_block = torch.full((self.n_slots,), -1, **i32)
        self.slot_stamp = torch.full((self.n_slots,), -1, **i32)
        self.slot_ref = torch.zeros((self.n_slots,), **i32)
        self.miss_block = torch.zeros((self.n_slots,), **i32)
        self.miss_slot = torch.zeros((self.n_slots,), **i32)
        self.ctl = torch.zeros((CTL_INTS,), **i32)
        self.ring = torch.zeros((RING_CAP + RING_SLACK,), **i32)  # the pending writes of other streams (append / invalidate): drained by the next resolve
        # formhp-d2b1-1104 (H5a counter): the per-block stamp of the last eviction ("Block war vor <= k Calls resident"), one int32 per block --
        # rows/4 x 4 B = ~1 MiB per layer at 1M rows, next to the layer's ~1 KiB-per-row host copy. The switch is default ON (rule 14.10.);
        # 0 leaves the pointer null and the kernel skips the classification entirely. The window k lives in the Map (by value), not in ctl,
        # so a whole-map reset never loses it.
        from flliper.srt.environ import envs as _envs

        self._miss_win = max(1, int(_envs.FLLIPER_FORMHP_KV_STREAM_MISS_K.get()))
        if bool(_envs.FLLIPER_FORMHP_KV_STREAM_MISS.get()):
            self.block_stamp = torch.full((self.n_blocks,), -1, **i32)
        else:
            self.block_stamp = None
        self.host_k, self.host_v, self.arena_k, self.arena_v = host_k, host_v, arena_k, arena_v
        self._hk = int(host_dev_k if host_dev_k is not None else host_k.data_ptr())
        self._hv = int(host_dev_v if host_dev_v is not None else host_v.data_ptr())
        m = KvsMap()
        m.page_table, m.slot_block, m.slot_stamp, m.slot_ref = (t.data_ptr() for t in (self.page_table, self.slot_block, self.slot_stamp, self.slot_ref))
        m.ctl, m.miss_block, m.miss_slot = (t.data_ptr() for t in (self.ctl, self.miss_block, self.miss_slot))
        m.ring, m.ring_cap = self.ring.data_ptr(), RING_CAP
        m.n_blocks, m.n_slots = self.n_blocks, self.n_slots
        m.block_stamp = self.block_stamp.data_ptr() if self.block_stamp is not None else 0
        m.recent_win = self._miss_win
        self._map = m
        r = KvsRuns()
        r.n = 2
        r.src[0], r.src[1] = self._hk, self._hv
        r.dst[0], r.dst[1] = arena_k.data_ptr(), arena_v.data_ptr()
        r.len[0] = r.len[1] = CELLS_PER_BLOCK * rb
        self._runs = r
        #: nemochonk-1222 (v100): the prompt arena's write of the next store's packed cells (``ArenaUse.write``), armed by the backend for ONE store, disarmed by it
        self.arena_sink = None
        #: v100-1224: (rows, packed K, packed V) of the pass's own store, for the ONE resolve that follows it: every store sets or clears it, every resolve takes it
        self.own = None
        self.reset()

    def _stream(self) -> int:
        import torch

        return int(torch.cuda.current_stream().cuda_stream) if not self.sim else 0

    def reset(self, force: bool = False) -> None:
        """Every block evicted: the map all -1, the slots free, the counters zero, the ring empty. BOOT / TEST ONLY while nothing runs (the constructor, the boot
        selftest, tests): the zeroing kernel must never run beside a resolve that may be draining the same words (a hang or a wrong read -- re-review 9).
        Once a resolve has run on this layer (``_live``) a reset is only a REQUEST: ``ctl[18]`` is set and the next resolve drops the whole map, the same path as a
        full ring; ``force=True`` is the boot selftest's reset after its own scribbling (no producer exists yet)."""
        if getattr(self, "_live", False) and not force:
            if self.sim:
                sim_lib().formhp_kvs_sim_request_drop(ctypes.byref(self._map))
                return
            err = lib().formhp_kvs_request_drop(ctypes.byref(self._map), self._stream())
            if err:
                raise RuntimeError(f"{MARK}: request_drop failed (CUDA error {err})")
            return
        if force:
            self._live = False
        if self.sim:
            sim_lib().formhp_kvs_sim_reset(ctypes.byref(self._map))
            return
        err = lib().formhp_kvs_reset(ctypes.byref(self._map), self._stream())
        if err:
            raise RuntimeError(f"{MARK}: reset failed (CUDA error {err})")

    def set_live_slots(self, n_live: int) -> int:
        """formhp-seats-1109 (2b): the ring's LIVE size in slots (``n_live`` 0 or >= ``n_slots`` = the whole ring) as a DEVICE WORD the resolve reads: the
        captured graphs keep their Map (``n_slots`` and every pointer are unchanged -- no graph is re-recorded). Enqueued on the CURRENT stream, which has to be the
        resolve's: stream order is the fence (the scheduler thread at a seat event, formhp_seats.SeatRuntime._ring_live). A shrink evicts every block resident in a slot at or
        above ``n_live`` (the next resolve fetches it again from the host copy). -> the live size now."""
        n = int(n_live)
        if n < 0 or (0 < n < RESIDENT_MIN_SLOTS):
            raise ValueError(f"{MARK}: a live ring of {n} slots is fewer than the resolve block ({RESIDENT_MIN_SLOTS})")
        n = 0 if n >= self.n_slots else n
        if self.sim:
            rc = sim_lib().formhp_kvs_sim_set_live(ctypes.byref(self._map), n)
        else:
            rc = lib().formhp_kvs_set_live(ctypes.byref(self._map), n, self._stream())
        if rc:
            raise RuntimeError(f"{MARK}: set_live failed (rc {rc})")
        self.live_slots = n or self.n_slots
        return self.live_slots

    def resolve(self, rows, rows_out=None, translate: bool = True, one_block: bool = False):
        """``rows`` ``[n_q, cap]`` int32 physical pool rows (-1 = not attended) -> ``rows_out`` the same shape, the cells' rows in the ARENA (-1 stays -1
        and so does a block that could not be placed). Capturable; the arena then holds every named block.

        formhp-kvsattn-1103: ``translate=False`` makes the same blocks resident (same map, same counters, same copies) but skips the kernel's
        translation pass and returns None -- for a reader that goes through ``page_table`` itself (the xqa pack).

        v100-1224: on many blocks (:func:`many_on`); ``one_block=True`` = the kernel of 02.11. whatever the switch says (the boot's comparison)."""
        import torch

        if rows.dtype != torch.int32 or not rows.is_contiguous():
            raise ValueError(f"{MARK}: rows must be a contiguous int32 [n_q, cap]")
        n_q, cap = int(rows.shape[0]), int(rows.shape[1])
        self.asked = max(self.asked, safe_slots(n_q, cap))
        if rows_out is not None and not translate:
            raise ValueError(f"{MARK}: rows_out given with translate=False (nothing would be written into it)")
        self._live = True  # from the first resolve on, the map is the resolve stream's alone (reset becomes a request)
        out = (torch.empty_like(rows) if rows_out is None else rows_out) if translate else None
        out_ptr = out.data_ptr() if out is not None else None  # NULL: the kernel skips phase 4
        if many_on() and not one_block:
            p = KvsPick(lanes=rows.data_ptr(), n_q=n_q, cap=cap)
            self._many(p, out_ptr)
            return out
        self.own = None
        if self.sim:
            rc = sim_lib().formhp_kvs_sim_resolve(ctypes.byref(self._map), rows.data_ptr(), out_ptr, n_q, cap, ctypes.byref(self._runs), 128)
        else:
            rc = lib().formhp_kvs_resolve(ctypes.byref(self._map), rows.data_ptr(), out_ptr, n_q, cap, ctypes.byref(self._runs), self._stream())
        if rc:
            raise RuntimeError(f"{MARK}: resolve refused / failed (rc {rc}; 1 = fewer slots than the resolve block)")
        return out

    def resolve_lanes(self, logical, seq_lens, req_rows, req_to_token) -> None:
        """v100-1224: the blocks of a decode pass's selection resident, straight from what the indexer gives: ``logical`` ``[n_q, cap]`` positions, attended where
        ``0 <= position < seq_lens[q]``, in the pool row ``req_to_token[req_rows[q], position]``. One launch and the misses' copy; the reader goes through ``page_table`` and leaves
        out a lane without a page (qsa/verify_direct._lane_slots). Capturable."""
        import torch

        if logical.dtype != torch.int32 or logical.dim() != 2 or not logical.is_contiguous():
            raise ValueError(f"{MARK}: the selection must be a contiguous int32 [n_q, cap]")
        if req_to_token.dtype != torch.int32 or req_to_token.dim() != 2:
            raise ValueError(f"{MARK}: req_to_token must be int32 [lines, positions], got {tuple(req_to_token.shape)} {req_to_token.dtype}")
        n_q, cap = int(logical.shape[0]), int(logical.shape[1])
        self.asked = max(self.asked, safe_slots(n_q, cap))
        for name, t in (("lengths", seq_lens), ("request rows", req_rows)):
            if t.dtype not in (torch.int32, torch.int64) or int(t.numel()) < n_q or not t.is_contiguous():
                raise ValueError(f"{MARK}: {name} must be contiguous int32 / int64, one a query row ({n_q}), got {tuple(t.shape)} {t.dtype}")
        self._live = True
        self._many(KvsPick(lanes=logical.data_ptr(), len=seq_lens.data_ptr(), req=req_rows.data_ptr(), r2t=req_to_token.data_ptr(), stride=int(req_to_token.stride(0)), n_q=n_q, cap=cap,
                           max_col=int(req_to_token.shape[1]) - 1, len8=int(seq_lens.dtype == torch.int64), req8=int(req_rows.dtype == torch.int64)), None)

    def _many(self, pick: KvsPick, out_ptr) -> None:
        import torch

        own, self.own = self.own, None
        o = KvsOwn()
        if own is not None:
            loc, kb, vb = own
            o.loc, o.src[0], o.src[1], o.n, o.loc8 = loc.data_ptr(), kb.data_ptr(), vb.data_ptr(), int(loc.numel()), int(loc.dtype == torch.int64)
        args = (ctypes.byref(self._map), ctypes.byref(self._runs), ctypes.byref(pick), ctypes.byref(o), out_ptr)
        rc = sim_lib().formhp_kvs_sim_resolve_many(*args, 128) if self.sim else lib().formhp_kvs_resolve_many(*args, self._stream())
        if rc:
            raise RuntimeError(f"{MARK}: resolve (many blocks) refused / failed (rc {rc}; 1 = fewer slots than the resolve block)")

    def store(self, loc, k, v, geo):
        """v100-1224: a pass's new cells ``k`` / ``v`` (BF16 ``[n, heads, head_dim]``, views are fine) as int8 cells (formhp_kvint8) into the host copy, onto the card and into the ring:
        one launch for the six of :func:`formhp_kvint8.pack_rows` and :meth:`append`. -> the packed rows on the card (K, V), or None where that kernel does not fit."""
        import torch

        n = int(k.shape[0])
        fits = (n > 0 and k.dtype == v.dtype == torch.bfloat16 and k.dim() == v.dim() == 3 and tuple(k.shape[1:]) == tuple(v.shape[1:]) == (int(geo.kv_heads), int(geo.head_dim))
                and k.stride(2) == v.stride(2) == 1 and int(geo.head_dim) % 64 == 0 and int(geo.kv_heads) * int(geo.head_dim) % 128 == 0    # (a warp compares two groups of 64 at once)
                and int(geo.row_bytes) == self.row_bytes and loc.dtype in (torch.int32, torch.int64)
                and loc.is_contiguous() and int(loc.numel()) == n)
        if not fits or (self.sim and n > SIM_STORE_ROWS):
            return None
        self._live = True   # a ring producer (see append)
        kb, vb = (torch.empty((n, self.row_bytes), dtype=torch.uint8, device=k.device) for _ in range(2))
        c = KvsCells(loc=loc.data_ptr(), n=n, loc8=int(loc.dtype == torch.int64), heads=int(geo.kv_heads), head_dim=int(geo.head_dim), row_bytes=self.row_bytes)
        for i, (x, b, h) in enumerate(((k, kb, self._hk), (v, vb, self._hv))):
            c.x[i], c.card[i], c.host[i], c.cell_step[i], c.head_step[i] = x.data_ptr(), b.data_ptr(), h, int(x.stride(0)), int(x.stride(1))
        rc = sim_lib().formhp_kvs_sim_store(ctypes.byref(self._map), ctypes.byref(c)) if self.sim else lib().formhp_kvs_store(ctypes.byref(self._map), ctypes.byref(c), self._stream())
        if rc:
            raise RuntimeError(f"{MARK}: store failed (CUDA error {rc})")
        return kb, vb

    def append(self, loc, k_rows, v_rows) -> None:
        """Write the cells ``loc`` (token slots, int32) of ``k_rows`` / ``v_rows`` (``[n, row_bytes]`` uint8): the host copy always, the slot if resident."""
        import torch

        n = int(loc.shape[0])
        if n == 0:
            return
        # From the first append on the ring has a producer on the write stream: a later reset from another stream would zero the ring / ctl words beside it
        # (re-review 9 SHOULD), so it is only a request from here on -- the same as after the first resolve. ``force=True`` (boot selftest) still resets.
        self._live = True
        loc = loc.to(torch.int32).contiguous()
        k_rows, v_rows = k_rows.contiguous(), v_rows.contiguous()
        args = (ctypes.byref(self._map), loc.data_ptr(), k_rows.data_ptr(), v_rows.data_ptr(), n, self.row_bytes, self._hk, self._hv)
        if self.sim:
            sim_lib().formhp_kvs_sim_append(*args)
        else:
            rc = lib().formhp_kvs_append(*args, self._stream())
            if rc:
                raise RuntimeError(f"{MARK}: append failed (CUDA error {rc})")

    def invalidate_rows(self, rows) -> None:
        """Evict the blocks of the host-copy rows ``rows`` (int32) from the ring: a writer that touched them WITHOUT the slots (HiCache's load-back). Stream
        order is the caller's: on the load stream, before the layer's load-complete event."""
        import torch

        n = int(rows.shape[0])
        if n == 0:
            return
        rows = ring_rows_to(rows, self.arena_k.device)
        self.invalidate_rows_ready(int(rows.data_ptr()), n, self._stream())

    def invalidate_rows_ready(self, rows_ptr: int, n: int, stream: int, hold_gil: bool = False) -> None:
        """:meth:`invalidate_rows` with the rows already the ring's index (int32, contiguous, on the arena's device: ``ring_rows_to``) at
        ``rows_ptr`` and the stream handle given: no torch call, ONE native call (formhp-l3d-1221: the disk tier's restore drops every
        layer's blocks per batch from a side thread, where each torch call hands the GIL to the busy scheduler thread and waits up to the
        switch interval for it back). The caller keeps the rows alive until the call is ordered on ``stream``. ``hold_gil``: the launch
        keeps the GIL (:func:`lib_gil`) -- a side thread's run of these calls hands it over once at most, not once a layer."""
        if n <= 0:
            return
        self._live = True  # a ring producer too (see append)
        if self.sim:
            sim_lib().formhp_kvs_sim_invalidate(ctypes.byref(self._map), rows_ptr, n)
        else:
            rc = (lib_gil() if hold_gil else lib()).formhp_kvs_invalidate(ctypes.byref(self._map), rows_ptr, n, stream)
            if rc:
                raise RuntimeError(f"{MARK}: invalidate failed (CUDA error {rc})")

    def gather_rows(self, idx, half: str, count_bytes: bool = True, out=None, beside: int = 0):
        """``[n, row_bytes]`` uint8 on the card: the host copy's rows ``idx`` (int32; < 0 gives a zero row) of K (``half='k'``) or V -- the prefill's staging of one
        sequence's prefix (its rows are scattered through the global pool, ``idx`` = its req_to_token row) and the move / offload copies.

        nemochonk-1222 (v100, a CORRECTION of formhp_kvstream_kernels.cuh's gather_kernel comment, which is left unchanged here only because the
        prebuilt library is keyed by that source's hash -- rule JIT-BUILD=0 -- and goes with the next real change of it): Basalt v0.10 does NOT stage from host
        memory. Its cache lives in VRAM (include/basalt/core/pooled_kv.hpp PooledKv, "reserved on the current device and backed on demand"; cells_copy only saves /
        loads a session) and its attend reads the picked rows by position there (src/models/mistral5/kernels/sdsa.cu:484-503). Our counterpart for the prefill is
        the prompt arena (:class:`ArenaUse`): this gather then loads only a prompt's cached prefix, once per layer. ``count_bytes`` False:
        the caller books the uplink bytes itself (the compact staging: only its named rows cross the uplink, counted at the take from the device count).

        formhp-stagepersist-1103: ``out`` = a caller-owned persistent buffer (``[cap, row_bytes]`` uint8 on the card, ``cap >= n``): the rows are gathered into
        ``out[:n]`` and that view is returned (every one of the ``n`` rows is written, the -1 lanes as zero rows, so a buffer reused by the next layer holds no
        stale byte). A buffer that cannot take the gather (too few rows, another width / dtype / device, not contiguous) raises a NAMED error -- never a silent
        write past it or into a stale shape.

        ``beside`` > 0: with that many blocks of the card, for a load on a stream of its own while the card works (``gather_beside_kernel``)."""
        import torch

        n = int(idx.shape[0])
        if out is None:
            from flliper.srt import formhp_oom_retry as _oomr   # §78: an OOM here waits (bounded by a quarter of the peer deadline) for the room coming back

            out = _oomr.alloc(lambda: torch.empty((n, self.row_bytes), dtype=torch.uint8, device=self.arena_k.device), n * self.row_bytes,
                              "kvstream.gather_rows", self.arena_k.device)
        else:
            if out.dtype != torch.uint8 or out.dim() != 2 or int(out.shape[1]) != self.row_bytes or out.device != self.arena_k.device or not out.is_contiguous():
                raise ValueError(f"{MARK}: gather_rows(out=...) needs a contiguous uint8 [cap, {self.row_bytes}] buffer on {self.arena_k.device}, got "
                                 f"{tuple(out.shape)} {out.dtype} on {out.device} (contiguous={out.is_contiguous()})")
            if int(out.shape[0]) < n:
                raise ValueError(f"{MARK}: gather_rows(out=...) buffer holds {int(out.shape[0])} rows, the gather needs {n} (a stale persistent staging buffer "
                                 f"after a longer prompt: it must be re-made, never written past)")
            out = out[:n]
        if n == 0:
            return out
        idx = idx.to(torch.int32).contiguous()
        if count_bytes:
            _STAGE["bytes_total"] += n * self.row_bytes  # the uplink bytes of this staging (host -> card), for the periodic line
        src = self._hk if half == "k" else self._hv
        if self.sim:
            if beside > 0:
                sim_lib().formhp_kvs_sim_gather_beside(src, idx.data_ptr(), out.data_ptr(), n, self.row_bytes, int(beside))
            else:
                sim_lib().formhp_kvs_sim_gather(src, idx.data_ptr(), out.data_ptr(), n, self.row_bytes)
        else:
            rc = (lib().formhp_kvs_gather_beside(src, idx.data_ptr(), out.data_ptr(), n, self.row_bytes, int(beside), self._stream()) if beside > 0
                  else lib().formhp_kvs_gather(src, idx.data_ptr(), out.data_ptr(), n, self.row_bytes, self._stream()))
            if rc:
                raise RuntimeError(f"{MARK}: gather failed (CUDA error {rc})")
        return out

    def selftest(self, sample_blocks: int = 48) -> None:
        """The reader selftest at boot (the pool is EMPTY then, so scribbling and clearing rows is safe): known bytes appended to ``sample_blocks`` blocks spread
        over the pool, resolved in two calls (one more distinct block than the second call can hold at once is NOT used: the ring is big), every translated
        row compared with the host copy byte for byte, the map checked, the rows zeroed again and the ring reset. Raises RuntimeError naming the first
        difference -- a boot that cannot trust its ring must not serve (FLLIPER_FORMHP_KV_STREAM=0 is the way out, named in the message)."""
        import torch

        dev = self.arena_k.device
        # formhp-hostram-1111: with the staged host copy the probe blocks may only sit on MAPPED rows (a read above the mapped
        # prefix would hit unmapped VA); without the stage the sample still spreads over the whole pool as before.
        nb_full = self.n_blocks
        try:
            from flliper.srt import formhp_hostkv as _hk

            if _hk.active():
                mr = int(_hk.mapped_rows())
                if mr <= 0:  # A-A4: no mapped row at all -- say it named, do not force block 0 onto an empty prefix
                    raise RuntimeError(f"{MARK}: selftest refused -- the staged host copy mapped nothing (mapped_rows=0); "
                                       f"FLLIPER_FORMHP_KV_STREAM=0 boots the whole pinned copy")
                nb_full = min(nb_full, max(1, mr // CELLS_PER_BLOCK))
        except ImportError:
            pass
        nb = min(int(sample_blocks), nb_full)
        blocks = torch.linspace(0, nb_full - 1, steps=nb).round().to(torch.int64).unique()
        cells = (blocks.unsqueeze(1) * CELLS_PER_BLOCK + torch.arange(CELLS_PER_BLOCK).unsqueeze(0)).reshape(-1).to(torch.int32)
        rb = self.row_bytes
        pat = (torch.arange(cells.numel(), dtype=torch.int64).unsqueeze(1) * 131 + torch.arange(rb, dtype=torch.int64).unsqueeze(0) * 7) % 251
        k_rows = pat.to(torch.uint8).to(dev)
        v_rows = ((pat + 3) % 251).to(torch.uint8).to(dev)
        cells_dev = cells.to(dev)
        self.append(cells_dev, k_rows, v_rows)  # host copy; nothing is resident yet
        half = cells.numel() // 2
        sel = torch.full((2, max(half, cells.numel() - half)), -1, dtype=torch.int32)
        sel[0, :half] = cells[:half]
        sel[1, : cells.numel() - half] = cells[half:]
        out = self.resolve(sel.to(dev))
        out_c = out.cpu()
        # formhp-seats-1109 (boot blocker 7xc): the arena is a PrefixArena whose VA covers the whole ring but whose pages are mapped only up to the LIVE ring (the floor seats'
        # pages); a whole-arena ``.cpu()`` reads unmapped VA (cudaErrorInvalidValue). Only the rows the resolve translated to are read -- they lie inside the live ring by construction.
        o_valid = out_c[out_c >= 0].to(torch.int64).unique()
        o_pos = {int(o): i for i, o in enumerate(o_valid.tolist())}
        o_dev = o_valid.to(dev)
        ak, av = self.arena_k.index_select(0, o_dev).cpu(), self.arena_v.index_select(0, o_dev).cpu()
        want_k, want_v = k_rows.cpu(), v_rows.cpu()
        idx = {int(c): i for i, c in enumerate(cells.tolist())}
        try:
            for q in range(2):
                for j in range(sel.shape[1]):
                    r = int(sel[q, j])
                    if r < 0:
                        if int(out_c[q, j]) != -1:
                            raise RuntimeError(f"row {r}: an invalid lane came back as {int(out_c[q, j])}")
                        continue
                    o = int(out_c[q, j])
                    if o < 0 or (o & 3) != (r & 3):
                        raise RuntimeError(f"row {r}: translated to {o}")
                    i = idx[r]
                    if not torch.equal(ak[o_pos[o]], want_k[i]) or not torch.equal(av[o_pos[o]], want_v[i]):
                        raise RuntimeError(f"row {r}: the arena row {o} differs from the host copy")
            if not self.consistent():
                raise RuntimeError("the residency map and the slot table do not invert each other")
            c = self.counters()
            if c["overflow"] or c["bad_ids"]:
                raise RuntimeError(f"counters after the selftest: {c}")
        except RuntimeError as exc:
            raise RuntimeError(f"{MARK}: layer {self.layer} selftest FAILED ({exc}); start with FLLIPER_FORMHP_KV_STREAM=0 for the K/V whole on the card") from exc
        finally:
            self.append(cells_dev, torch.zeros_like(k_rows), torch.zeros_like(v_rows))
            self.reset(force=True)  # boot: no producer exists yet; the pool and the ring start empty

    def selftest_many(self, geo=None, sizes: Sequence[Tuple[int, int]] = ((8, 2112), (64, 2112)), seed: int = 1224, clock: bool = True) -> Dict[Tuple[int, int], Tuple[float, float]]:
        """v100-1224, at boot on this layer's own (still empty) ring: two requests with a common beginning, their cells stored by the one kernel, then decode rounds of ``sizes`` (query
        rows, selected cells) as the round makes them -- the new cells stored, the selection's blocks found, each selected cell read the way the attention reads it (position -> row ->
        page) and its BYTES held against its row's. Raises RuntimeError naming the first difference. -> {size: (us on many blocks, us on one)} by the kernels' own clocks."""
        import torch

        dev, rb = self.arena_k.device, self.row_bytes
        gen = torch.Generator().manual_seed(seed + self.layer)
        mapped = self.n_blocks
        try:
            from flliper.srt import formhp_hostkv as _hk

            if _hk.active():
                mapped = min(mapped, int(_hk.mapped_rows()) // CELLS_PER_BLOCK)
        except ImportError:
            pass
        n = min(1536, mapped * CELLS_PER_BLOCK, (self.live_slots - 64) * CELLS_PER_BLOCK) // 64 * 64   # rows used: two requests' cells, all of them fit on the card at once
        if n < 256:
            raise RuntimeError(f"{MARK}: only {n} rows to check with (mapped blocks {mapped}, pages {self.live_slots})")
        pages = torch.randperm(mapped * CELLS_PER_BLOCK // 64, generator=gen)[: n // 64]
        rows = (pages.unsqueeze(1) * 64 + torch.arange(64)).reshape(-1)                                  # the pool hands rows out 64 at a time, in no order
        own = n // 4 // 64 * 64
        r2t = torch.zeros((2, n), dtype=torch.int32)                                                     # request 0: all but the last quarter; request 1: the first half and the last quarter
        r2t[0, : n - own], r2t[1, : n // 2], r2t[1, n // 2: n // 2 + own] = rows[: n - own].int(), rows[: n // 2].int(), rows[n - own:].int()
        ends = [n - own, n // 2 + own]
        want = [torch.zeros((n, rb), dtype=torch.uint8) for _ in range(2)]
        index = {int(r): i for i, r in enumerate(rows.tolist())}
        r2t_dev = r2t.to(dev)

        def put(which) -> None:
            """New values for the rows ``rows[which]``: stored as a pass stores them, and what the quantiser of 02.11. makes of them kept to compare."""
            loc = rows[which].to(dev)
            if geo is None:
                k, v = (torch.randint(0, 251, (len(which), rb), generator=gen, dtype=torch.uint8) for _ in range(2))
                self.append(loc, k.to(dev), v.to(dev))
                self.own = (loc, k.to(dev), v.to(dev))
            else:
                from flliper.srt import formhp_kvint8 as _ki

                x = torch.randn((2, len(which), int(geo.kv_heads), int(geo.head_dim)), generator=gen)
                x[:, ::5, :, :64] *= 30.0
                x[:, 2::7, :, 64:128] = 0.0
                k_dev, v_dev = x.to(torch.bfloat16).to(dev)
                got = self.store(loc, k_dev, v_dev, geo)
                k, v = ((_ki.quantize_rows(t, _ki.align_of(geo)) if self.sim else _ki.pack_rows(t, geo.kv_heads, geo.head_dim, _ki.align_of(geo))).reshape(len(which), rb) for t in (k_dev, v_dev))
                if got is None:
                    if not self.sim or len(which) <= SIM_STORE_ROWS:
                        raise RuntimeError("the one store kernel does not take this pool's cells")
                    self.append(loc, k, v)
                    got = (k, v)
                k, v = k.cpu(), v.cpu()
                self.own = (loc, *got)
                values, words = int(geo.kv_heads) * int(geo.head_dim), 2 * int(geo.kv_heads) * int(geo.groups)
                for name, a, half in (("K", k, "k"), ("V", v, "v")):
                    host = self.gather_rows(loc.to(torch.int32), half, count_bytes=False).cpu()
                    if not torch.equal(host, got[0 if half == "k" else 1].cpu()):
                        raise RuntimeError(f"{name}: a stored cell is not the same on the card and in the host copy")
                    code = (host[:, :values].view(torch.int8).int() - a[:, :values].view(torch.int8).int()).abs().max()
                    scale = (host[:, values: values + words].contiguous().view(torch.int16).int() - a[:, values: values + words].contiguous().view(torch.int16).int()).abs().max()
                    if int(code) > 1 or int(scale) > 1:
                        raise RuntimeError(f"{name}: a stored cell is {int(code)} code steps and {int(scale)} scale steps from the quantiser's")
            want[0][which], want[1][which] = k, v

        def pick(n_q: int, cap: int):
            """The rounds' selection: whole blocks, sorted, more of the recent ones, the row's own end, then nothing; one row that has ended, lanes behind a row's end."""
            who = torch.arange(n_q) % 2
            lens = torch.tensor([ends[int(w)] - (n_q - 1 - q) // 2 for q, w in enumerate(who)], dtype=torch.int64)
            lens[n_q // 2] = 0
            top = torch.full((n_q, cap), -1, dtype=torch.int32)
            for q in range(n_q):
                ln = int(lens[q]) or 200
                b = torch.randperm(ln // 4, generator=gen)[: min(ln // 4, max(1, cap // 4 - 2))].sort().values
                p = torch.cat(((b.unsqueeze(1) * 4 + torch.arange(4)).reshape(-1), torch.arange(ln // 4 * 4, ln), torch.arange(ln, ln + 3)))[:cap]
                top[q, : len(p)] = p.int()
            return top, lens, who

        def check(top, lens, who, how: str) -> None:
            live = (top >= 0) & (top < lens.unsqueeze(1))
            row = torch.gather(r2t[who], 1, top.clamp(0, n - 1).long())[live].long().unique()
            page = self.page_table[(row // CELLS_PER_BLOCK).to(dev)].cpu()
            if int(page.min()) < 0 or int(page.max()) >= self.live_slots:
                raise RuntimeError(f"{how}: a selected cell's block has no page ({int((page < 0).sum())} of {len(page)})")
            slot = (page.long() * CELLS_PER_BLOCK + row % CELLS_PER_BLOCK).to(dev)
            i = torch.tensor([index[int(r)] for r in row.tolist()])
            for name, arena, w in (("K", self.arena_k, want[0]), ("V", self.arena_v, want[1])):
                got, ref = arena.index_select(0, slot).cpu(), w[i]
                if geo is None:
                    bad = (got != ref).any(1)
                else:
                    values = int(geo.kv_heads) * int(geo.head_dim)
                    bad = (got[:, :values].view(torch.int8).int() - ref[:, :values].view(torch.int8).int()).abs().max(1).values > 1
                    words = 2 * int(geo.kv_heads) * int(geo.groups)
                    bad |= (got[:, values: values + words].contiguous().view(torch.int16).int() - ref[:, values: values + words].contiguous().view(torch.int16).int()).abs().max(1).values > 1
                if bool(bad.any()):
                    raise RuntimeError(f"{how}: the card holds other bytes for {name} of row {int(row[bad][0])} ({int(bad.sum())} of {len(row)} selected rows)")
            if not self.consistent():
                raise RuntimeError(f"{how}: the residency map and the slot table do not invert each other")
            if int(self.ctl[CTL_CALL:CTL_CALL + 5].abs().sum()) - int(self.ctl[CTL_CALL + 1].abs()):
                raise RuntimeError(f"{how}: the call left its own words behind: {self.ctl[CTL_CALL:CTL_CALL + 5].tolist()}")

        out: Dict[Tuple[int, int], Tuple[float, float]] = {}
        try:
            for i in range(0, n, 512):
                put(torch.arange(i, min(n, i + 512)))
                self.own = None
            for n_q, cap in sizes:
                top, lens, who = pick(n_q, cap)
                top_dev, lens_dev, who_dev = top.to(dev), lens.to(dev), who.to(torch.int32).to(dev)
                for turn in range(3):                    # cold; with the round's own cells handed over on the card; the same without the hint
                    if turn:
                        put(torch.randperm(n, generator=gen)[:n_q])
                        if turn == 2:
                            self.own = None
                    self.resolve_lanes(top_dev, lens_dev, who_dev, r2t_dev)
                    check(top, lens, who, f"{n_q} x {cap} cells, turn {turn}")
                c = self.counters()
                if c["overflow"] or c["bad_ids"]:
                    raise RuntimeError(f"{n_q} x {cap} cells: counters {c}")
                if clock and not self.sim:
                    live = (top >= 0) & (top < lens.unsqueeze(1))
                    flat = torch.where(live, torch.gather(r2t[who], 1, top.clamp(0, n - 1).long()), torch.full_like(top, -1)).contiguous().to(dev)
                    us = []
                    for one in (False, True):
                        a = self.counters()["resolve_ns"]
                        for _ in range(8):
                            if one:
                                self.resolve(flat, translate=False, one_block=True)
                            else:
                                self.resolve_lanes(top_dev, lens_dev, who_dev, r2t_dev)
                        us.append((self.counters()["resolve_ns"] - a) / 8e3)
                    out[(n_q, cap)] = (us[0], us[1])
        except RuntimeError as exc:
            raise RuntimeError(f"layer {self.layer}: {exc}") from exc
        finally:
            zero = torch.zeros((n, rb), dtype=torch.uint8, device=dev)
            self.append(rows.to(torch.int32).to(dev), zero, zero)
            self.own = None
            self.reset(force=True)                       # boot: no producer yet; the pool and the ring start empty
        return out

    def counters(self) -> Dict[str, int]:
        """Synchronous read: misses, lookups, calls, overflow, max_need (largest count of MISSED blocks of one call), bad_ids, ring_drops, refreshed,
        invalidated, max_set (largest working set of one call: distinct hit slots + missed blocks -- what the ring must hold). Debug / the periodic line."""
        import torch

        out = (ctypes.c_uint64 * 19)()  # formhp-ringset-1102: + max_set; formhp-d2b1-1104: + misses_new / misses_evicted / resolve_ns / copy_ns / working_set_sum; formhp-kvs-oob-1111: + append_oob / oob_t / oob_row / oob_first
        if self.sim:
            sim_lib().formhp_kvs_sim_counters(ctypes.byref(self._map), out)
        else:
            torch.cuda.synchronize()
            lib().formhp_kvs_counters(ctypes.byref(self._map), out)
        return dict(zip(("misses", "lookups", "calls", "overflow", "max_need", "bad_ids", "ring_drops", "refreshed", "invalidated", "max_set",
                         "misses_new", "misses_evicted", "resolve_ns", "copy_ns", "wset_sum",
                         "append_oob", "oob_t", "oob_row", "oob_first"),
                        (int(x) for x in out)))

    def poll_buffers(self) -> None:
        """formhp-unwind2-1105 (SOLL a, oom230ce review (a) rest window): make the side stream and the pinned ctl buffer of a
        monitor pass HERE -- idempotent, and a sim layer needs neither. The monitor calls this at start_monitor, inside the
        capture exclusion, so a pass is only the short copy + wait on the side stream. Making these (cudaStream + pin_memory)
        INSIDE the first pass could stretch that pass past barlink_abort_gate's PAUSE_WAIT_S, and a capture that waited the
        2 s out starts beside it anyway; as a pre-make on the monitor thread's first line it is outside every pass."""
        import torch

        if self.sim or getattr(self, "_side", None) is not None:
            return
        self._side = torch.cuda.Stream(device=self.arena_k.device)
        self._ctl_host = torch.zeros(CTL_INTS, dtype=torch.int32).pin_memory()
        try:  # formhp-xid-door-1111 (b): the readers' out-of-range word has its side stream made here too (outside every poll pass)
            from flliper.srt.layers.attention.qsa import oob_door as _qoob

            _qoob.prepare(self.arena_k.device)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def counters_async(self) -> Dict[str, int]:
        """The counters WITHOUT syncing the forward: a device build copies ``ctl`` to pinned memory on a private stream and waits for that stream only
        (the values are monotonic statistics; a read racing a kernel's write is acceptable). The simulation reads them directly."""
        import torch

        if self.sim:
            return self.counters()
        self.poll_buffers()  # made at start_monitor normally (formhp-unwind2-1105); this is the lazy fallback for callers without the monitor
        with torch.cuda.stream(self._side):
            self._ctl_host.copy_(self.ctl, non_blocking=True)
        self._side.synchronize()
        c = self._ctl_host
        u = c[4:10].contiguous().view(torch.int64)
        h = c[24:34].contiguous().view(torch.int64)  # formhp-d2b1-1104 (H5a): the five new ctl pairs (%globaltimer ns on device AND in the sim, review G3)
        return {"misses": int(u[0]), "lookups": int(u[1]), "calls": int(u[2]), "overflow": int(c[3]), "max_need": int(c[12]), "bad_ids": int(c[13]),
                "ring_drops": int(c[20]), "refreshed": int(c[21]), "invalidated": int(c[22]), "max_set": int(c[23]),
                "misses_new": int(h[0]), "misses_evicted": int(h[1]), "resolve_ns": int(h[2]), "copy_ns": int(h[3]), "wset_sum": int(h[4]),
                "append_oob": int(c[35]), "oob_t": int(c[36]), "oob_row": int(c[37]), "oob_first": int(c[38])}

    def consistent(self) -> bool:
        """The residency map and the slot table invert each other (the invariant Basalt's parity test checks after every call)."""
        pt, sb = self.page_table, self.slot_block           # (on the card: the boot asks per layer and round, a million cells' table is 262 144 entries)
        used = (sb >= 0).nonzero().flatten()
        if int((pt < -1).sum()) or int((pt >= int(sb.shape[0])).sum()) or int((sb >= int(pt.shape[0])).sum()) or int((pt >= 0).sum()) != int(used.numel()):
            return False                                    # a claim left behind, a value outside, or not as many blocks with a page as pages with a block
        return bool((pt[sb[used].long()] == used).all())


def alloc_pinned(shape, dtype=None):
    """Pinned, device-mapped host memory for the host copy: returns ``(tensor, device_pointer)`` -- the tensor is the CPU view, the pointer is what the
    kernels use (UVA). On a machine without CUDA it is a plain CPU tensor and its own pointer (the simulation)."""
    import torch

    dtype = dtype or torch.uint8
    nbytes = 1
    for d in shape:
        nbytes *= int(d)
    nbytes *= torch.empty(0, dtype=dtype).element_size()
    if not torch.cuda.is_available():
        t = torch.zeros(shape, dtype=dtype)
        return t, int(t.data_ptr())
    dev = ctypes.c_uint64(0)
    from flliper.srt.formhp_capture_gate import foreign_cuda_gate as _fgate  # formhp-capgate-cover-1103: cudaHostAlloc beside a recording
    with _fgate("kvstream.host_alloc"):
        host = lib().formhp_kvs_host_alloc(nbytes, ctypes.byref(dev))
    if not host:
        raise RuntimeError(f"{MARK}: cannot pin {nbytes / 2**30:.2f} GiB of host RAM for the KV copy (lower --max-total-tokens or FLLIPER_FORMHP_KV_STREAM=0)")
    buf = (ctypes.c_ubyte * nbytes).from_address(host)
    t = torch.frombuffer(buf, dtype=torch.uint8).view(dtype).reshape(shape)
    return t, int(dev.value)


def _host_copy_boot_rows(rows: int, page: int) -> int:
    """Rows the BOOT stage of the KV ladder needs from the host copy: EXACTLY what ``pdflip.d_seat_vram.kv_stage_boot_cap``
    sets as the boot cap -- ``stage_form().tokens[0]`` plus two pages of slack, capped at the pool's rows (one source for
    the cap and for the mapped prefix). No stage form / no elastic: the boot stage the pool budget really held, from
    ``formhp_kv_elastic.boot_tokens()``; neither -> 65536 rows, NOT the whole pool."""
    try:
        from flliper.srt.pdflip import d_seat_vram as _dv

        form = _dv.stage_form()
        if form is not None and getattr(form, "tokens", None):
            return min(int(rows), int(form.tokens[0]) + 2 * max(1, int(page)))
    except Exception:  # noqa: BLE001 -- no form: the elastic's own boot stage decides, as before
        pass
    try:
        from flliper.srt import formhp_kv_elastic as _ke

        bt = int(_ke.boot_tokens())
    except Exception:  # noqa: BLE001 -- no elastic: the small boot stage, the pool grows by event like every lean form
        return min(int(rows), 65536)
    return min(int(rows), bt + 2 * max(1, int(page)))


def _pinned_whole_booked(shape):
    """nemochonk-1219 (k23): the WHOLE pinned host copy of one K/V buffer, booked at the host sub-account (``formhp_host_konto``, post
    ``kv_host``) BEFORE it is pinned -- room first, exactly as the staged copy books every step it maps (``formhp_hostkv._grow_step``
    through ``formhp_hostkv._bk``). A failed pinning books the bytes back without a relief event (``formhp_hostkv`` F3) and raises as before.

    Device 20.12. (ks1, Mistral Large 5 with the stream, boot 2de6dc385b): "FORMHP-KVSTREAM ON: the QSA layers' K/V live in
    pinned host RAM (1.13 GiB for 147457 rows x 8 layers ...)" and 0 x "book kv_host" -- without a stage form (no K/V ladder) the copy
    is pinned whole through :func:`alloc_pinned`, which books nothing: 1.13 GiB at 147 456 tokens, 8 GiB at 1 048 576 the account never
    saw (every allocation outside the distributor is the distributor's fault).

    Only PINNED memory is booked (CUDA live, :func:`alloc_pinned`'s ``formhp_kvs_host_alloc``): without CUDA the copy is the simulation's plain CPU tensor
    (a CPU test), which the process account of a server never holds -- a booking there stayed in the account singleton and moved the next test's
    figures (hi3 regression 20.12.: test_formhp_kv_stage_lean_run_1111 / test_formhp_hostram2_1027 red only behind a test that built a streamed pool)."""
    import torch

    nbytes = 1
    for d in shape:
        nbytes *= int(d)
    from flliper.srt import formhp_hostkv as _hkv

    book = nbytes > 0 and torch.cuda.is_available()
    if book:
        _hkv._bk("kv_host", nbytes, "whole pinned K/V host copy (formhp_kvstream, no stage form)")
    try:
        return alloc_pinned(shape)
    except BaseException:
        if book:
            _hkv._bk("kv_host", -nbytes, "refused: whole pinned K/V host copy", notify=False)
        raise


def _host_copy_alloc(shape, boot_rows: int):
    """The host copy of one K/V buffer (formhp-hostram-1111): staged (:mod:`formhp_hostkv`, the VA reserved at boot, pages follow
    the KV stage) when the switch is on and CUDA is live; otherwise :func:`alloc_pinned` exactly as before, booked at the host
    sub-account (:func:`_pinned_whole_booked`, k23). Never raises out of the staged path: a staged failure falls back to the plain
    pinned copy with one WARN line."""
    import torch

    # pd-v100 (21.12., vi variant S): the host copy SHARED with the V100 prefill group -- a /dev/shm file per buffer, pinned
    # whole, booked as kv_host (formhp_pdv100_kvshm; FLLIPER_PDV100_KVSHM=<prefix>, empty = the two forms below as before)
    from flliper.srt import formhp_pdv100_kvshm as _kvshm

    if _kvshm.on():
        return _kvshm.alloc(shape)
    try:
        from flliper.srt import formhp_hostkv as _hk

        if _hk.staged_on() and torch.cuda.is_available():
            try:
                # A-B1: the staged form needs a cap that WITHHOLDS the rows above the stage -- without a stage form
                # (``pdflip.d_seat_vram.stage_form()`` None) no allocator caps, so the copy must cover ALL rows: the old whole pinned form.
                from flliper.srt.pdflip import d_seat_vram as _dv

                if _dv.stage_form() is None:
                    from flliper.srt import formhp_kv_index_vmm as _kix

                    first = _kix.host_boot_rows(int(shape[0]))   # nemochonk-422b-1223: the index cap (FORMHP-KVINDEX) withholds the rows the copy has not mapped
                    return _pinned_whole_booked(shape) if first is None else _hk.alloc_host_staged(shape, first)
                return _hk.alloc_host_staged(shape, boot_rows)
            except Exception as exc:  # noqa: BLE001 -- the staged form must not cost the boot: the full pinned copy is the way out
                logger.warning("%s HOSTSTAGE: staged host copy failed (%s); the host copy is pinned whole as before", MARK, exc)
    except ImportError:
        pass
    return _pinned_whole_booked(shape)


# ------------------------------------------------------------------------------------------------------------------ the pool
class StreamPlan(object):
    """What the pool construction needs besides the stock arguments: the ring per layer, set once by the mixin before the pool is built."""

    def __init__(self, n_slots: int, n_q_max: int, cap: int, int8_geometry=None):
        self.n_slots, self.n_q_max, self.cap = int(n_slots), int(n_q_max), int(cap)
        self.int8 = int8_geometry  # formhp-kvint8-1102: the packed int8 cell the pool is built over (None = fp8 / 16-bit rows as they are)


_PLAN: Optional[StreamPlan] = None


def configure(n_q_max: int, cap: int, n_slots: int = 0, int8_geometry=None) -> StreamPlan:
    """The ring per layer: ``n_slots`` (FLLIPER_FORMHP_KV_STREAM_SLOTS) or the safe rule for ``n_q_max`` rows of ``cap`` selected cells."""
    global _PLAN
    from flliper.srt.environ import envs

    if int8_geometry is not None and int(int8_geometry.row_bytes) % 16:
        raise RuntimeError(f"{MARK}: the packed int8 row is {int(int8_geometry.row_bytes)} B, not a multiple of 16 B, so it has no streamed form (the refresh / staging "
                           "copies move 16 B per thread); start with FLLIPER_FORMHP_KV_STREAM=0 (int8 whole on the card) or --kv-cache-dtype fp8_e4m3")
    explicit = int(n_slots or envs.FLLIPER_FORMHP_KV_STREAM_SLOTS.get() or 0)
    _PLAN = StreamPlan(explicit if explicit > 0 else safe_slots(n_q_max, cap), n_q_max, cap, int8_geometry)
    return _PLAN


def current_plan() -> Optional[StreamPlan]:
    return _PLAN


def _reset_for_tests() -> None:
    global _PLAN
    _PLAN = None


def pool_streamed(pool) -> bool:
    """Is this KV pool (or the full pool a hybrid / QSA pool delegates to) the streamed one?"""
    for p in (pool, getattr(pool, "full_kv_pool", None)):
        if getattr(p, "kv_streamed", False):
            return True
    return False


def ring_rows_to(rows, dev):
    """``rows`` as the ring's index (int32, contiguous) on ``dev`` WITHOUT a host wait (formhp-kvissue-1102). A host tensor crosses
    through pinned memory with ``non_blocking`` on the current stream -- the stream the invalidate kernel then runs on, so the order is
    the same. MEASURED (boot 862730a3c 1102_193243, PDFLIP-START-LOADING kv=147-308 ms for 176-199k tokens): the pageable ``.to(dev)``
    it replaces is a blocking H2D, and CUDA synchronises the stream before a pageable copy -- the load stream, which carries the
    forward fence and the L2 pointer-kernel copy of every layer queued a moment earlier, so the scheduler thread waited for the whole
    copy at the first invalidation. A tensor already on ``dev`` keeps the old ``.to`` (a device cast or a no-op)."""
    import torch

    dev = torch.device(dev)
    if rows.device.type == "cpu" and dev.type == "cuda":
        from flliper.srt.formhp_pin_fallback import to_card

        return to_card(rows.to(dtype=torch.int32).contiguous(), dev, "kvstream.ring_rows")
    return rows.to(device=dev, dtype=torch.int32).contiguous()


def ring_rows_begin_load(sp) -> None:
    """A new load starts (layer 0 of the per-layer loop): the ring index of the previous load is dropped (review 69 MUST 1)."""
    if sp is not None:
        sp._kvs_ring_rows = None


def ring_rows_once(sp, di, reuse: bool):
    """The ring index of ``di`` for ``sp``'s layer streams, converted ONCE per load (formhp-kvissue-1102). The cache lives for ONE load
    only (review 69 MUST 1): the per-layer wrapper clears it before layer 0 of every load (:func:`ring_rows_begin_load`), the
    all-layer loaders (``reuse=False``: called inside layer 0, or on their own) always convert and store, and only the per-layer calls of
    the same load reuse it for the SAME index object. No content heuristic: a reused index buffer refilled through a raw pointer or a
    numpy view does not bump ``_version``, and a stale ring index would invalidate the wrong blocks (stale KV). The per-layer loops
    (``HybridCacheController.start_loading`` over ``range(transfer_layer_domain)``, the host pools' own loops) always start at 0."""
    lss = getattr(sp, "layer_streams", None) or []
    ak = getattr(lss[0], "arena_k", None) if lss else None
    if ak is None:
        return di
    c = getattr(sp, "_kvs_ring_rows", None)
    if reuse and c is not None and c[0] is di:
        return c[1]
    rows = ring_rows_to(di, ak.device)
    sp._kvs_ring_rows = (di, rows)
    return rows


def pool_streams(pool):
    """The streamed pool itself (the hybrid / QSA pool's full pool), or None."""
    for p in (pool, getattr(pool, "full_kv_pool", None)):
        if getattr(p, "kv_streamed", False):
            return p
    return None


def layer_stream(pool, layer_id: int):
    """formhp-kvstream-layerid-1102: the LayerStream of a GLOBAL layer id, or None (no streamed pool). The hybrid pool (QSA
    attention layers inside a GDN model) maps a global layer id to its full pool's local slot (``_transfer_full_attention_id``)
    for its own get/set calls; a caller that reaches the streamed full pool directly must map the same way (230z4:
    ``stream(layer.layer_id)`` with a global id -> IndexError in the first prefix extend; the selftest and the parity script use
    local ids and a bare pool, so they did not see it)."""
    sp = pool_streams(pool)
    if sp is None:
        return None
    lid = int(layer_id)
    if sp is not pool:
        tr = getattr(pool, "_transfer_full_attention_id", None)
        if callable(tr):
            lid = int(tr(lid))
    return sp.stream(lid)


# ------------------------------------------------------------------------------------------------------------------ the prefill staging transient (CHUNK-FIT)
#: formhp-kvstage-price-1102. A prefill extend WITH a prefix stages each sequence's whole K/V of ONE layer at a time on the card
#: (``_forward_streamed_prefix_extend``): ``seq_len x 2 x row_bytes`` (K and V, the cell width of the pool: 512 B fp8, 528 B int8). That is 0.53 GiB at 518k
#: cells and ~1 GiB at 1M, and it is a pass transient CHUNK-FIT must book (it depends on the context, not on the chunk rows). The PRICE is exact from the
#: geometry (``staging_bytes``); the MEASUREMENT is the bytes of the staged tensors themselves (``note_staged``, read back by the next ``_collect`` and taken
#: OUT of every measured peak, so the sample / demand hull / outside learning never see it twice); a forecast below what ran is logged by name.
_STAGE = {"row_bytes": 0, "peak": 0, "rem": None, "priced": 0, "bytes_total": 0, "reqs": (), "topk_cells": 0, "priced_cpr": 0,
          "last_cap": 0, "last_credit": 0, "priced_cap": 0, "priced_credit": 0,
          # nemochonk-1222 (v100): the prompt arena -- its layers on this card, the cells CHUNK-FIT admitted for the decided pass (0 = not admitted) and
          # whether a live arena paid them (credit), the reason of the last refusal
          "arena_layers": 0, "arena_cap": 0, "arena_credit": 0, "arena_why": "", "arena_backend": False,
          "arena_roll": False,   # qwen-vorlauf-1223: the backend's arena holds ONE layer that rolls through the QSA layers (note_arena_backend(roll=True))
          "all": False}  # nemochonk-1222: the backend stages EVERY request of a pass (note_stages_all). bytes_total: the uplink bytes the staging has taken so far (the periodic line)


def note_geometry(row_bytes: int, layers: int = 0) -> None:
    """The streamed pool's cell width (K or V row bytes), set when the pool is built (0 = nothing streamed: no staging price). ``layers`` = its QSA layers on
    this card (the prompt arena holds one K / V pair each; 0 = no arena)."""
    _STAGE["row_bytes"] = max(0, int(row_bytes))
    _STAGE["arena_layers"] = max(0, int(layers))
    _STAGE["topk_cells"] = 0  # formhp-attnstage-compact-1103: a new geometry = the index width of the extend is unknown again until its first call (priced whole until then)
    _STAGE["priced_cpr"] = 0  # formhp-attncompact-always-1103: and no pass has been priced with a width of this geometry yet
    _STAGE["last_cap"] = _STAGE["last_credit"] = _STAGE["priced_cap"] = _STAGE["priced_credit"] = 0  # formhp-stagepersist-1103: nothing priced with a capacity yet


def staging_cell_bytes() -> int:
    return 2 * int(_STAGE["row_bytes"])


def staging_bytes(seq_len: int) -> int:
    """Card bytes of staging ONE sequence of ``seq_len`` cells for one layer (K + V); 0 when nothing is streamed."""
    return max(0, int(seq_len)) * staging_cell_bytes()


def set_pass(first_rem) -> None:
    """CHUNK-FIT hands the rows the pass's first request still has to prefill (None = unknown: the pass's rows)."""
    _STAGE["rem"] = None if first_rem is None else max(0, int(first_rem))


def set_pass_requests(reqs) -> None:
    """The scheduler hook hands the requests that may be seated in the coming pass: ``[(prefix, rows_left), ...]`` (the chunked request, then the waiting ones the
    seats allow). () = unknown: the first request alone (``set_pass`` + the pass prefix)."""
    _STAGE["reqs"] = tuple((max(0, int(p)), max(0, int(r))) for p, r in (reqs or ()))


def compact_on() -> bool:
    """``FLLIPER_FORMHP_KV_STAGE_COMPACT`` (default ON): the staged extend stages only the cells its top-k indices name."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_KV_STAGE_COMPACT.get())
    except Exception:  # noqa: BLE001 -- the env layer is not up (a CPU test): the default
        return True


def note_topk_cells(cells_per_row: int) -> None:
    """The backend: how many index cells one query row of the extend names (top-k x the kv-group axis when the indices carry one). Known only from the first call; 0
    means unknown, and the staging is then priced as the whole sequence (the safe side)."""
    if int(cells_per_row) > 0:
        _STAGE["topk_cells"] = int(cells_per_row)


def staged_cells(n: int, m: int, cells_per_row: Optional[int] = None) -> int:
    """Cells of the staging BUFFER of one sequence of ``n`` cells (``m`` query rows this pass) for one layer: ``min(n, m x cells_per_row)`` once the index width is
    known and the switch is on, else the whole sequence.

    formhp-attncompact-always-1103: the buffer is a VRAM bound, NOT the uplink bytes. The compact path names at most ``count`` (the unique cells of the indices,
    ``count <= min(n, m c)``) rows; the rest of the buffer is -1 lanes, for which ``formhp_kvs_gather`` writes a zero row WITHOUT reading the host copy
    (``formhp_kvstream_kernels.cuh`` ``gather_kernel``). So the uplink carries ``count x 1 KiB`` whatever the buffer, and the old gate ``2 m c <= n`` (it kept
    compaction off whenever the BUFFER was over half the sequence -- at 182 rows x 2051 against 406k cells always, boot 230au: ``eligible=0`` of 264 calls) is gone.
    Monotone in ``n`` now, so the price at a forecast prefix bounds every shorter actual prefix (review F1) by itself."""
    n, m = max(0, int(n)), max(0, int(m))
    cpr = int(_STAGE["topk_cells"] if cells_per_row is None else cells_per_row)
    if cpr > 0 and compact_on():
        return min(n, m * cpr)
    return n


def priced_cells(n: int, m: int) -> int:
    """The CHUNK-FIT price of one sequence's staging buffer (formhp-attnstage-price-1103, review F1): an UPPER BOUND of ``staged_cells`` over every prefix up to the
    forecast one. Since formhp-attncompact-always-1103 ``staged_cells`` is ``min(n, m c)`` (monotone in ``n``), so the bound is ``staged_cells`` itself: a forecast
    prefix that is too high (L2/L3 evicted part of the match, a shorter second request of the pass) never under-books."""
    return staged_cells(n, m)


def compact_topk(indices, n: int):
    """The unique cells of ``indices`` (any shape, positions in a sequence of ``n`` cells; < 0 or >= n = not attended) as a FIXED-size list, and the indices
    renumbered to their place in it. Returns ``(uniq, new_indices, count)``: ``uniq`` int64 ``[indices.numel()]``, ascending, padded with -1 (the first ``count`` entries
    are the cells); ``new_indices`` has the shape and dtype of ``indices`` with -1 where the input was not attended; ``count`` a 0-d int64 tensor (the number of unique
    cells). Device-side sort + cumsum + scatter with static shapes: no ``unique`` (data-dependent size), no ``.item()``, no host wait -- the kernel then reads the same
    values in the same order from the compact buffer as from the whole sequence. Invalid lanes sort last behind a sentinel and never enter the list."""
    import torch

    flat = indices.reshape(-1).to(torch.int64)
    big = int(n)
    valid = (flat >= 0) & (flat < big)
    key = torch.where(valid, flat, torch.full_like(flat, big))
    sv, order = torch.sort(key)
    is_new = torch.ones_like(sv, dtype=torch.bool)
    if sv.numel() > 1:
        is_new[1:] = sv[1:] != sv[:-1]
    is_new &= sv < big
    rank = torch.cumsum(is_new.to(torch.int64), 0) - 1
    total = int(flat.numel())
    uniq = torch.full((total + 1,), -1, dtype=torch.int64, device=flat.device)
    uniq.scatter_(0, torch.where(is_new, rank, torch.full_like(rank, total)), sv)  # a repeated value writes the trash slot [total]
    new_flat = torch.empty_like(flat)
    new_flat[order] = torch.where(sv < big, rank, torch.full_like(rank, -1))
    return uniq[:total], new_flat.reshape(indices.shape).to(indices.dtype), is_new.sum()


#: formhp-attncompact-always-1103: index lanes per step of the bitmap compaction's two lane loops -- the per-lane temporaries (``_bitmap_scratch``) are bounded by
#: this, not by ``m x cells_per_row``. 1M lanes = <= 27 MiB of temporaries and ~5 steps at a 2287-row chunk (4.7M lanes), 1 step at a 182-row pass.
BITMAP_CHUNK = 1 << 20


def compact_topk_bitmap(indices, n: int, n_buf: int, chunk: Optional[int] = None):
    """``compact_topk`` with O(n) scratch instead of O(lanes) (formhp-attncompact-always-1103): (1) mark every named cell in a flag vector over the ``n`` cells
    (scatter of a constant: duplicates write the same value -- deterministic), (2) ``rank = cumsum(flag) - 1`` gives each marked cell the number of marked cells
    below it, (3) scatter the marked cells' positions to their rank, (4) renumber each lane by the rank of its cell. Ascending, the same list and the same
    renumbering as ``compact_topk`` (rank of a cell = number of distinct named cells below it, in both), so the kernel sees the same values in the same order.
    Returns ``(cells, new_indices, count)``: ``cells`` int64 ``[n_buf]`` (``n_buf >= count``, i.e. ``>= min(n, lanes)`` is always enough), padded with -1;
    ``new_indices`` shape / dtype of ``indices``; ``count`` 0-d int64. Static shapes, lane loops in host steps of ``chunk`` lanes fixed by the SHAPE (never by data),
    no ``.item()``, no host wait. The scratch is ``_bitmap_scratch`` (enumerated there)."""
    import torch

    flat = indices.reshape(-1)
    lanes = int(flat.numel())
    big = int(n)
    nb = max(0, int(n_buf))
    dev = flat.device
    step = max(1, int(BITMAP_CHUNK if chunk is None else chunk))
    new_flat = torch.empty_like(flat)
    if big <= 0:
        new_flat.fill_(-1)
        return torch.full((nb,), -1, dtype=torch.int64, device=dev), new_flat.reshape(indices.shape), torch.zeros((), dtype=torch.int64, device=dev)
    flag = torch.zeros(big + 1, dtype=torch.int32, device=dev)  # [big] = the trash cell of the invalid lanes
    for c0 in range(0, lanes, step):
        x = flat[c0 : c0 + step].to(torch.int64)
        t = torch.where((x >= 0) & (x < big), x, big)
        flag.index_fill_(0, t, 1)
        del x, t
    pos = torch.cumsum(flag[:big], 0, dtype=torch.int32)
    count = pos[big - 1].to(torch.int64)
    pos.sub_(1)  # the rank of every marked cell (an unmarked cell's value is never read: no valid lane names it)
    fb = flag[:big] != 0
    tgt = torch.where(fb, pos, nb).to(torch.int64)  # an unmarked cell writes the trash slot [nb]
    del fb, flag
    cells = torch.full((nb + 1,), -1, dtype=torch.int64, device=dev)
    cells.scatter_(0, tgt, torch.arange(big, dtype=torch.int64, device=dev))
    del tgt
    for c0 in range(0, lanes, step):
        x = flat[c0 : c0 + step].to(torch.int64)
        valid = (x >= 0) & (x < big)
        g = pos.index_select(0, x.clamp(0, big - 1))
        new_flat[c0 : c0 + step] = torch.where(valid, g, -1)
        del x, valid, g
    return cells[:nb], new_flat.reshape(indices.shape), count


def _sort_scratch(lanes: int, index_itemsize: int, n_buf: int, slot_itemsize: int) -> int:
    """The sort path's device scratch (``compact_topk`` + the backend's slot conversion), exact from shapes and dtypes. Inside ``compact_topk`` at its peak:
    ``flat`` int64 8, ``valid`` bool 1, ``key`` int64 8, ``sv`` int64 8, ``order`` int64 8, ``is_new`` bool 1, ``rank`` int64 8, ``uniq`` int64 8, ``new_flat`` int64 8
    (= 58) + the renumbering ``where`` (bool 1, ``full_like`` int64 8, result int64 8 = 17) + the return cast to the index dtype (``index_itemsize`` when not int64)
    per lane, + the trash slot 8. Then ``_slot_scratch`` (the cell list is ``lanes`` long here)."""
    L = max(0, int(lanes))
    inside = (75 + (int(index_itemsize) if int(index_itemsize) != 8 else 0)) * L + 8
    return max(inside, _slot_scratch(L, index_itemsize, n_buf, slot_itemsize))


def _bitmap_scratch(lanes: int, index_itemsize: int, n: int, n_buf: int, slot_itemsize: int) -> int:
    """The bitmap path's device scratch (``compact_topk_bitmap`` + the slot conversion), exact from shapes and dtypes, the max over its phases (``c`` = the lanes of
    one step, ``xa`` = 8 for the int64 copy of an int32 lane, 0 when the lanes are int64 already):

    * marking: ``flag`` int32 4(n+1); per step lane copy xa, the two compares + their AND 3 bools, the ``where`` int64 8;
    * ranking: ``flag`` 4(n+1), ``pos`` int32 4n, ``count`` 8, ``fb`` bool n, the ``where`` int32 4n and its int64 copy 8n (= 21n + 12); then (``fb``, the int32
      ``where`` freed) ``flag`` 4(n+1), ``pos`` 4n, ``count`` 8, the int64 target 8n, ``cells`` 8(n_buf+1), ``arange`` int64 8n (= 24n + 8 n_buf + 20);
    * renumbering (``flag`` freed): ``pos`` 4n, ``cells`` 8(n_buf+1), ``count`` 8, ``new_flat`` lanes x index_itemsize; per step lane copy xa, 3 bools, the clamp int64 8,
      the ``index_select`` int32 4, the ``where`` int32 4;
    * then ``_slot_scratch``. ``new_flat`` (the renumbered indices the kernel reads) is the one lane-proportional term: it is an output, not a temporary."""
    L, nn, nb = max(0, int(lanes)), max(0, int(n)), max(0, int(n_buf))
    isz = int(index_itemsize)
    c = min(int(BITMAP_CHUNK), L)
    xa = 8 if isz != 8 else 0
    mark = 4 * (nn + 1) + c * (xa + 3 + 8)
    rank_a = 4 * (nn + 1) + 4 * nn + 8 + nn + 4 * nn + 8 * nn
    rank_b = 4 * (nn + 1) + 4 * nn + 8 + 8 * nn + 8 * (nb + 1) + 8 * nn
    renum = 4 * nn + 8 * (nb + 1) + 8 + L * isz + c * (xa + 3 + 8 + 4 + 4)
    return max(mark, rank_a, rank_b, renum, _slot_scratch(nb, index_itemsize, nb, slot_itemsize, new_lanes=L))


def _slot_scratch(cell_list: int, index_itemsize: int, n_buf: int, slot_itemsize: int, new_lanes: Optional[int] = None) -> int:
    """After the compaction, alive beside its outputs: the cell list (int64, ``cell_list`` + the trash slot), the renumbered indices (``new_lanes`` x index_itemsize;
    ``cell_list`` lanes on the sort path), ``count`` 8, and the slot conversion of the ``n_buf`` buffer cells: the clamp int64 8 + the ``index_select`` result
    (``slot_itemsize``), then its ``masked_fill_`` condition bool 1 (the clamp is freed by then). During the gather only the renumbered indices, the slots and
    ``count`` stay (the cell list is dropped first) -- below this term."""
    lanes = int(cell_list if new_lanes is None else new_lanes)
    base = 8 * (int(cell_list) + 1) + lanes * int(index_itemsize) + 8
    return base + int(n_buf) * (8 + int(slot_itemsize))


def compact_path(lanes: int, n: int, index_itemsize: int = 4) -> str:
    """``'sort'`` or ``'bitmap'``: the path with the smaller scratch for ``lanes`` index lanes over ``n`` cells (both give the same cells / renumbering; ties keep
    the sort). A function of the shapes only, so the backend and the CHUNK-FIT price take the same path."""
    L, nn = max(0, int(lanes)), max(0, int(n))
    nb = min(nn, L)
    return "bitmap" if _bitmap_scratch(L, index_itemsize, nn, nb, 4) < _sort_scratch(L, index_itemsize, nb, 4) else "sort"


def compact_cells(indices, n: int, n_buf: int):
    """The backend's compaction: ``(cells [n_buf] int64 padded with -1, new_indices, count, path)`` through the path ``compact_path`` picks for the shapes."""
    lanes = int(indices.numel())
    path = compact_path(lanes, n, int(indices.element_size()))
    if path == "bitmap":
        cells, new, count = compact_topk_bitmap(indices, n, n_buf)
        return cells, new, count, path
    uniq, new, count = compact_topk(indices, n)
    return uniq[: int(n_buf)], new, count, path


def compact_scratch_bytes(lanes: int, index_itemsize: int = 4, n: Optional[int] = None, slot_itemsize: int = 4) -> int:
    """Device bytes of the INDEX temporaries the compact staging allocates for ``lanes`` index lanes (``m x cells_per_row``) over a sequence of ``n`` cells (review F2
    of formhp-attnstage-compact-1103; formhp-attncompact-always-1103 adds the bitmap path and ties the slot conversion to the buffer cells ``min(n, lanes)``).
    Exact from the shapes and dtypes, no blanket surcharge: the scratch of the path ``compact_path`` takes (``_sort_scratch`` / ``_bitmap_scratch``, every term
    enumerated there). ``n`` None = the sort path with a buffer of ``lanes`` cells (the pre-1103 reading, kept for callers without the sequence length).
    Monotone in ``n`` (both paths grow with it, the minimum of two growing terms grows), so the price at a forecast prefix bounds every shorter one."""
    L = max(0, int(lanes))
    if L == 0:
        return 0
    if n is None:
        return _sort_scratch(L, index_itemsize, L, slot_itemsize)
    nn = max(0, int(n))
    nb = min(nn, L)
    return min(_sort_scratch(L, index_itemsize, nb, slot_itemsize), _bitmap_scratch(L, index_itemsize, nn, nb, slot_itemsize))


def stage_plan(n: int, m: int, cells_per_row: int, index_itemsize: int = 4, slot_itemsize: int = 4):
    """The backend's choice for one sequence: ``(buffer_cells, compact, scratch_bytes)``. Compact whenever the width is known and the switch is on -- the uplink then
    carries only the named cells (``staged_cells``) -- AS LONG AS the pass's booking covers it: the CHUNK-FIT price of this pass knew the width (``priced_cpr``,
    snapshot at ``note_priced``) and at least this one, or the compact buffer + its scratch is not above the whole sequence (what a pass priced without a width
    booked). The first pass of a geometry (priced whole, width learned in its first call) therefore never stages above its booking."""
    n, m, cpr = max(0, int(n)), max(0, int(m)), max(0, int(cells_per_row))
    if cpr <= 0 or not compact_on() or n <= 0:
        return n, False, 0
    lanes = m * cpr
    nb = min(n, lanes)
    scr = compact_scratch_bytes(lanes, index_itemsize, n, slot_itemsize)
    cell = staging_cell_bytes()
    if int(_STAGE.get("priced_cpr", 0)) >= cpr or nb * cell + scr <= n * cell:
        return nb, True, scr
    return n, False, 0


def extend_meta(device, sequence_lens, extend_lens):
    """formhp-attncompact-always-1103 (P5): the staged extend's per-sequence kernel metadata as ONE ``[S, 4]`` int32 tensor on ``device``: row i =
    ``(0, m_i, 0, n_i)`` -- ``cu_q`` = ``[i, 0:2]``, ``cu_k`` = ``[i, 2:4]``, ``kv_lens`` = ``[i, 3:4]`` (contiguous views, the same int32 values the three
    ``torch.tensor(..., device=cuda)`` calls built). Built on the host in a PINNED tensor and copied with ``non_blocking`` (the caching host allocator holds the
    pinned block until the copy ran): no stream sync, where each pageable ``torch.tensor(..., device=cuda)`` synchronized the stream -- per sequence and layer,
    behind that layer's staging (230au: ``attn_launch`` host 192.6 ms = the staging's card 191.5 ms). A CPU device gets the host tensor itself."""
    import torch

    rows = [(0, int(m), 0, int(n)) for n, m in zip(sequence_lens, extend_lens)]
    host = torch.tensor(rows, dtype=torch.int32).reshape(len(rows), 4)
    dev = torch.device(device)
    if dev.type != "cuda":
        return host
    from flliper.srt.formhp_capture_gate import pinned_empty as _pinned_empty  # formhp-capgate-cover-1103: a cudaHostAlloc beside a recording is capture-unsafe
    pinned = _pinned_empty(host.shape, torch.int32, "kvstream.extend_meta")
    pinned.copy_(host)
    return pinned.to(dev, non_blocking=True)


def extend_meta_for(forward_batch, device, sequence_lens, extend_lens):
    """``extend_meta`` once per forward pass: every QSA layer of the pass stages the same sequences with the same lengths, so the tensor is kept on the forward
    batch (``_formhp_kvs_meta``) under the key (device, lengths) and the other layers reuse it -- one pinned copy per pass instead of one per layer. A batch
    object that refuses the attribute gets a fresh tensor every call."""
    key = (str(device), tuple(int(x) for x in sequence_lens), tuple(int(x) for x in extend_lens))
    hit = getattr(forward_batch, "_formhp_kvs_meta", None)
    if hit is not None and hit[0] == key:
        return hit[1]
    meta = extend_meta(device, sequence_lens, extend_lens)
    try:
        setattr(forward_batch, "_formhp_kvs_meta", (key, meta))
    except Exception:  # noqa: BLE001 -- a frozen / slotted batch: no cache, still correct
        pass
    return meta


def staging_need_bytes(rows: int, prefix: int) -> int:
    """The staging a pass of ``rows`` rows takes. The staged extend runs EVERY sequence of the batch -- as soon as ANY request of the pass has a prefix -- one at
    a time (each released before the next), so the transient is the LARGEST sequence: ``max over the pass's requests of (prefix + its rows of this pass)``
    (formhp-kvstream-review9-1102 MUST 2: a second request with a 900k prefix beside a short first one is ~0.9 GiB, not the first request's). 0 with nothing
    streamed or no prefix at all (a prefix-free extend attends on the chunk's own K/V and stages nothing) -- unless the backend stages every request
    (:func:`note_stages_all`, nemochonk-1222). With no request list (a caller without the scheduler hook): the first request alone, ``prefix`` and ``set_pass``'s
    rows."""
    _STAGE["last_cap"] = _STAGE["last_credit"] = 0  # the capacity (cells) this call books and whether a live holder paid it: ``note_priced`` takes them for the decided pass
    if int(_STAGE["row_bytes"]) <= 0 or int(rows) <= 0:
        return 0
    reqs = _STAGE.get("reqs") or ()
    persist = persist_on()
    every = bool(_STAGE.get("all"))
    if reqs:
        if not every and not any(p > 0 for p, _ in reqs):
            return 0
        if persist:  # formhp-stagepersist-1103: the persistent buffer of a prompt is booked at its CAPACITY (the end length), not at this pass's n
            return _persist_pass_price([(p, r) for p, r in reqs], int(rows))
        return max(_seq_price_bytes(p + min(int(rows), r), min(int(rows), r)) for p, r in reqs)
    if int(prefix) <= 0 and not every:
        return 0
    rem = _STAGE["rem"]
    if persist and rem is not None:
        return _persist_pass_price([(int(prefix), int(rem))], int(rows))
    first = int(rows) if rem is None else min(int(rows), int(rem))
    return _seq_price_bytes(int(prefix) + first, first)


def _persist_pass_price(reqs, rows: int) -> int:
    """formhp-stagepersist-1103: the price of a pass with the persistent buffer: the largest of the requests' ``_seq_price_persist``. The pass makes ONE buffer for the
    largest capacity of its requests (``stage_acquire`` / ``pass_capacity_cells``), so that capacity is booked once.

    W1 CREDIT (review of package 1): from the second chunk of a prompt the buffer is a LIVE block of the kept pass pool -- not in the pool's free-bytes credit, yet booked
    again here although the pass allocates nothing new for it. The capacity term is therefore dropped (the index scratch stays) ONLY when a live holder of the kept pool
    holds at least the booked capacity and the pass is known to run in that pool and stream without a drop (``formhp_pfpool.pass_stays_in_kept_pool``: rows within the
    lend's widest pass, no SHRINK-DROP wanted or assumed, the pool's stream = the holder's). Anything else books the capacity in full, the safe direction; a buffer
    made under a credit anyway (freed between the decision and the pass) is named UNBOOKED by ``stage_acquire``."""
    caps = [capacity_cells(p + r, r) for p, r in reqs]
    top = max(caps) if caps else 0
    credit = bool(top > 0 and _held_credit(top, int(rows)))
    _STAGE["last_cap"], _STAGE["last_credit"] = int(top), int(credit)
    # the pass holds the ONE buffer of the largest capacity from its first call on, and each request's index scratch lives beside it during that request's call: the peak is the
    # capacity + the largest scratch (not the largest of capacity_i + scratch_i: the buffer is made at the first request, whose scratch is its own)
    scratch = max(_seq_price_persist(p, r, int(rows), credit=True) for p, r in reqs)
    return scratch + (0 if credit else staging_bytes(top))


def _held_credit(cap_cells: int, rows: int) -> bool:
    """A live, idle holder of the kept pass pool with ``cap >= cap_cells`` whose pool the pass of ``rows`` rows stays in (see ``_persist_pass_price``)."""
    with _HOLD_LOCK:
        live = [int(h.stream) for h in _HOLD.values() if h.k is not None and not h.in_use and not h.release_pending and h.in_pool and int(h.cap) >= int(cap_cells)
                and (h.roll or not h.arena)]   # nemochonk-1222: a prompt arena never pays a classic pair (``_arena_credit``); qwen-vorlauf-1223: the rolling one is that pair -- the pass
        # attends on it, or it goes back at the admission and the pair takes its blocks. Booked again beside it, a prompt's passes behind the first would have cost the experts its size
    if not live:
        return False
    try:
        from flliper.srt import formhp_pfpool as _pp

        return any(_pp.pass_stays_in_kept_pool(int(rows), st) for st in live)
    except Exception:  # noqa: BLE001 -- no pool module: no credit
        return False


def _seq_price_bytes(n: int, m: int) -> int:
    """One sequence's staged buffer bytes PLUS its index scratch (review F2): with the width known and the switch on, the buffer ``min(n, m c)`` and the scratch of
    the path the backend takes for these shapes (``compact_scratch_bytes(m c, 4, n)``: the extend's indices are int32, ``topk_indices.to(torch.int32)``); else the
    whole sequence and no scratch (its ``slots`` stay a view). Both terms are monotone in ``n`` (formhp-attncompact-always-1103), so the price at the forecast prefix
    is never below what a shorter actual prefix of the same pass allocates (review F1)."""
    n, m = max(0, int(n)), max(0, int(m))
    b = staging_bytes(priced_cells(n, m))
    cpr = int(_STAGE["topk_cells"])
    if cpr > 0 and compact_on() and n > 0 and m > 0:
        b += compact_scratch_bytes(m * cpr, 4, n)
    return b


def _seq_price_persist(prefix: int, rows_left: int, rows: int, credit: bool = False) -> int:
    """formhp-stagepersist-1103: one sequence's staging price with the PERSISTENT buffer: the buffer of the prompt is allocated once for its END length, so the
    pass books its CAPACITY (``capacity_cells(prefix + rows_left, rows_left)`` x K+V cell bytes) -- not the cells of this pass's ``n`` -- plus the index scratch of
    this pass's compaction (the same exact term as ``_seq_price_bytes``: this pass's lanes over this pass's ``n``). ``priced >= ran`` holds by construction: the
    backend allocates ``max(capacity, n_buf)`` and ``n_buf <= capacity`` for every chunk of the prompt (monotone in ``n`` and ``m``). A pass that fits in one chunk
    (``rows_left <= rows``) prices exactly as the per-call buffer did."""
    prefix, rows_left, rows = max(0, int(prefix)), max(0, int(rows_left)), max(0, int(rows))
    end = prefix + rows_left
    m = min(rows, rows_left)
    n_now = prefix + m
    b = 0 if credit else staging_bytes(capacity_cells(end, rows_left))  # ``credit``: a live holder of the kept pool already holds it (``_persist_pass_price``)
    cpr = int(_STAGE["topk_cells"])
    if cpr > 0 and compact_on() and n_now > 0 and m > 0:
        b += compact_scratch_bytes(m * cpr, 4, n_now)
    return b


def note_priced(nbytes: int) -> None:
    """CHUNK-FIT: the staging it booked for the pass it just decided (compared with what ran in ``_collect``), and the index width that booking used
    (``stage_plan``: a pass priced with the width may compact up to its booking)."""
    _STAGE["priced"] = int(nbytes)
    _STAGE["priced_cpr"] = int(_STAGE["topk_cells"])
    # formhp-stagepersist-1103 (G1): the capacity (cells) the decided pass booked (the last ``staging_need_bytes`` call is the decided width's) and whether a live holder paid it:
    # ``stage_acquire`` never makes a buffer larger than what was booked, so ``priced >= ran`` holds by construction
    _STAGE["priced_cap"] = int(_STAGE.get("last_cap", 0))
    _STAGE["priced_credit"] = int(_STAGE.get("last_credit", 0))


def priced() -> int:
    return int(_STAGE["priced"])


def note_staged(nbytes: int) -> None:
    """The backend: bytes of the K/V one sequence's staging just allocated (from the tensors' shapes: exact, no sync), INCLUDING the index scratch of the compact
    path (``compact_scratch_bytes`` -- the backend knows the lane count and the real dtype there, so it adds the exact term; the CHUNK-FIT price books the same
    term, so ``priced >= ran`` keeps its meaning). The pass's value is the largest."""
    if int(nbytes) > int(_STAGE["peak"]):
        _STAGE["peak"] = int(nbytes)


def note_arena_made(nbytes: int) -> None:
    """nemochonk-1222: the bytes of the prompt arena the pass made -- they lie BESIDE the classic staging of the pass's other requests, not in its place."""
    _STAGE["arena_ran"] = max(int(_STAGE.get("arena_ran", 0)), int(nbytes))


def note_priced_arena(nbytes: int) -> None:
    """CHUNK-FIT, after the admission: what it booked for the arena beside the classic staging already noted (:func:`note_priced`) -- the price a pass is held
    against is the whole of it (c11: 42 of 43 warnings "priced 102 MiB, ran 671 MiB" were passes whose arena WAS booked, only left out of this comparison)."""
    _STAGE["priced"] = int(_STAGE["priced"]) + max(0, int(nbytes))


def peek_staged_peak() -> int:
    """The largest staging of the pass so far WITHOUT resetting it (the pool pass's scope reads it at the pass end; CHUNK-FIT's ``_collect`` takes it), and the
    arena it made."""
    return int(_STAGE["peak"]) + int(_STAGE.get("arena_ran", 0))


def take_staged_peak() -> int:
    """CHUNK-FIT's ``_collect``: the largest staging of the pass that just ran and the arena it made, reset for the next."""
    v = int(_STAGE["peak"]) + int(_STAGE.get("arena_ran", 0))
    _STAGE["peak"] = _STAGE["arena_ran"] = 0
    return v


# ------------------------------------------------------------------------------------------------------------------ the persistent staging buffer (1a)
#: formhp-stagepersist-1103 (Basalt prefill.cpp ``take_stage`` :586-604, MIT): the staged extend used to allocate ``torch.empty((n, row_bytes))`` twice (K, V) per
#: sequence, QSA layer and chunk (``LayerStream.gather_rows``). In the kept pass pool that crept by ctx x 1 KiB per pass (463-470 MiB at a 471k prefix, boot 230av,
#: PFPOOL PASS ``creep_mib``). Basalt takes ONE stage per prompt, sized for the longest read, and every layer and chunk re-uses it. Here: one holder per (device, thread)
#: with two uint8 tensors K and V of ``cap`` cells, made when a prompt first stages, for the END length of the prompt (``capacity_cells``: ForwardBatch.kvs_end_lens, from
#: the requests' fill length), for a pass with several requests at once for the LARGEST capacity of its requests (``pass_capacity_cells``), never larger than the
#: capacity CHUNK-FIT booked for the pass (``note_priced``: priced >= ran by construction). Re-made only when something needs more (the old tensors are freed FIRST),
#: freed at the prompt's end, at an abort / error, at a scheduler tick without a live prompt, and before the kept pass pool is dropped (a live block would pin the dropped
#: pool's segments: formhp_pfpool._widen / release / shutdown call :func:`stage_release_all`). Never two users at once (``in_use``: a second taker gets the per-call buffer,
#: named ``busy``); never across streams (a changed current stream re-makes the buffer on the new one); never in a thread wavefront's child (``thread-wavefront``: one
#: holder per thread would be K buffers for one booking) nor outside a model pass scope (``no-pass-scope``: nothing would free it at the pass end). An unknown end length,
#: a capture, a failed allocation: the per-call buffer of before, counted and named with its reason and inputs -- never a refusal of the pass.
HOLD_LOG_PERIOD_S = 30.0


def persist_on() -> bool:
    """``FLLIPER_FORMHP_KVSTREAM_STAGE_PERSIST`` (default ON; 0 = the per-call buffers as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_KVSTREAM_STAGE_PERSIST.get())
    except Exception:  # noqa: BLE001 -- the env layer is not up (a CPU test): the default
        return True


def capacity_cells(end_len: int, rows_left: int, cells_per_row: Optional[int] = None) -> int:
    """Cells of the persistent buffer of a prompt of ``end_len`` cells whose chunk about to run still has ``rows_left`` rows to prefill (this chunk included): the
    largest buffer any chunk of the rest can need -- ``staged_cells(end_len, rows_left)`` = ``min(end, rows_left x cells_per_row)`` once the width is known and the
    switch is on, else ``end``. Every later chunk has ``n <= end`` and ``m <= rows_left``, and ``staged_cells`` is monotone in both, so one allocation covers them."""
    end = max(0, int(end_len))
    return staged_cells(end, max(0, min(int(rows_left), end)), cells_per_row)


def pass_capacity_cells(end_lens, sequence_lens, extend_lens, cells_per_row: int) -> int:
    """The capacity of the ONE buffer a pass makes: the largest ``capacity_cells`` over its requests (their end length, the rows left from this chunk's start =
    end - prefix). 0 when no request has an end length. ``stage_acquire`` makes the buffer for this at its first call of the pass, so a later, larger request of the
    same pass never frees and re-makes it (the pool would hold both); CHUNK-FIT books exactly this maximum."""
    best = 0
    if not end_lens:
        return 0
    for i, end in enumerate(end_lens):
        if end is None or i >= len(sequence_lens) or i >= len(extend_lens):
            continue
        prefix = int(sequence_lens[i]) - int(extend_lens[i])
        best = max(best, capacity_cells(int(end), int(end) - prefix, int(cells_per_row) if cells_per_row else None))
    return best


def req_end_len(req) -> int:
    """The END length (cells) of one request: its whole fill (``full_untruncated_fill_ids``: origin + output; the extent the admission chunks against), never below
    origin + output. ONE function for the price side (``formhp_scheduler_hooks.pass_staging_forecast``) and the backend side (``end_lens_of``), so both book the same cells."""
    full = getattr(req, "full_untruncated_fill_ids", None)
    out = getattr(req, "output_ids", None)
    return int(max(len(full) if full is not None else 0, len(req.origin_input_ids) + (len(out) if out is not None else 0)))


class StageHolder:
    """The K / V staging pair of one (device, thread): ``k`` / ``v`` ``[cap, row_bytes]`` uint8. ``owners`` = the prompts in progress that use it,
    ``{rid: (end_len, longest n seen)}``; ``in_use`` = a lease is out; ``in_pool`` = it was made while the kept pass pool routed the caller."""

    __slots__ = ("key", "k", "v", "cap", "row_bytes", "stream", "in_use", "release_pending", "owners", "allocs", "in_pool", "kept_credit", "layers",
                 "arena", "arena_rid", "arena_req", "valid", "roll", "roll_layer", "main", "load_ev", "heads")

    def __init__(self, key, layers: int = 1, arena: bool = False):
        self.key = key
        self.k = self.v = None
        self.cap = 0
        #: nemochonk-1222 (v100): 1 = the classic staging pair; L = a PROMPT ARENA (``k`` / ``v`` [L x cap, row_bytes], layer i's cell p at row i x cap + p),
        #: owned by ``arena_rid``, rows [0, valid[i]) of layer i holding the sequence's cells
        self.layers = max(1, int(layers))
        self.arena = bool(arena)
        self.arena_rid: Any = None
        self.arena_req: Any = None                             # .. and the request itself (a weak reference): a caller may give the same id to another text
        self.valid: List[int] = [0] * self.layers
        self.row_bytes = 0
        self.stream = 0
        self.in_use = False
        self.release_pending = False
        self.owners: Dict[Any, Tuple[int, int]] = {}
        self.allocs = 0
        self.in_pool = False
        self.kept_credit = False  # kept through a pool drop / release because the pass about to run was priced with it credited (``stage_release_all(keep_credited=True)``)
        #: qwen-vorlauf-1223: ``roll`` = the arena's ONE place goes round the QSA layers; ``roll_layer`` = the layer whose cells it holds (or is getting), ``main`` = the stream the attention
        #: runs on, ``load_ev`` = the end of a load ahead that ``main`` has not waited for yet, ``heads`` = where the cells before the running pass lie in the host copy
        #: (:class:`PageHeads`; of an earlier pass: not looked at)
        self.roll = False
        self.roll_layer = -1
        self.main: Any = None
        self.load_ev: Any = None
        self.heads: Any = None

    def join(self) -> None:
        """The attention's stream waits, on the card, for a load ahead still on its way: before anybody reads, writes over or gives back the rows it writes."""
        ev, self.load_ev = self.load_ev, None
        if ev is not None and self.main is not None:
            self.main.wait_event(ev)

    def nbytes(self) -> int:
        return 2 * int(self.layers) * int(self.cap) * int(self.row_bytes) if self.k is not None else 0


class StageLease:
    """One use of a holder: ``k`` / ``v`` are the FULL capacity tensors (``gather_rows(out=...)`` takes the first n rows). ``release()`` ends the use."""

    __slots__ = ("holder", "k", "v", "cap", "new_bytes", "reason", "_open")

    def __init__(self, holder, new_bytes: int, reason: Optional[str]):
        self.holder = holder
        self.k, self.v, self.cap = holder.k, holder.v, int(holder.cap)
        self.new_bytes = int(new_bytes)  # K + V bytes THIS take allocated (0 = the buffer of an earlier chunk / layer was re-used)
        self.reason = reason
        self._open = True

    def release(self) -> None:
        if not self._open:
            return
        self._open = False
        h = self.holder
        self.k = self.v = None
        with _HOLD_LOCK:
            h.in_use = False
            pending = h.release_pending
        if pending:
            _free(h, "deferred release (a pool drop / prompt end came while the buffer was in use)")


_HOLD_LOCK = threading.Lock()
_HOLD: Dict[Tuple[str, int, int], StageHolder] = {}
#: rids whose buffer was freed in the middle of their prompt (pool drop / gc / error): their next buffer is a REMAKE within a prompt (G4), not a new prompt's
_LOST: List[Any] = []
_LOST_CAP = 256
#: counters (``take_hold_stats`` reads the since-last-take part, the ``_t`` ones): allocs = buffers made, grows = made again for a legitimate reason (a longer prompt than the
#: held one, another stream / width), bound_gaps = made again because the end length did NOT bound the chunk (reason n-over-capacity: a real gap), remakes = made again
#: within a prompt after a free (pool drop, gc, error), unbooked = made although the pass was priced with a credit for a live holder (W1), fallbacks = per-call buffers by
#: reason in ``fb``; ``pad_cells`` = the largest (capacity - n_buf) of the round (the price's pad over the cells the call stages)
_HSTAT: Dict[str, Any] = {"allocs": 0, "grows": 0, "bound_gaps": 0, "remakes": 0, "unbooked": 0, "fallbacks": 0, "releases": 0, "fb": {}, "pad_cells": 0,
                          "allocs_t": 0, "grows_t": 0, "bound_gaps_t": 0, "remakes_t": 0, "unbooked_t": 0, "fallbacks_t": 0, "cap_t": 0, "on_said": False, "kept_credit": 0}
_HSAID: Dict[str, float] = {}
_PASS_DEPTH = {"n": 0}
_TLS_SCOPE = threading.local()
#: the pass scope of a decode / capture / non-formhp forward: nothing to do (shared, so the decode path allocates nothing)
_NULL_SCOPE = contextlib.nullcontext()


def holders_live() -> bool:
    """True when any holder object exists (made, not yet dropped by ``_free``): the scheduler tick's cheap precheck before it reads the live requests."""
    return bool(_HOLD)


def _log_rl(key: str, level: int, msg: str, *args) -> None:
    """First line of a kind always, the same kind again at most every HOLD_LOG_PERIOD_S (the counters in the periodic line carry the rest)."""
    now = time.monotonic()
    last = _HSAID.get(key)
    if last is None or now - last >= HOLD_LOG_PERIOD_S:
        _HSAID[key] = now
        logger.log(level, msg, *args)


def _dev_key(device) -> Tuple[str, int]:
    import torch

    d = torch.device(device)
    idx = d.index
    if idx is None:
        idx = int(torch.cuda.current_device()) if d.type == "cuda" and torch.cuda.is_available() else 0
    return d.type, int(idx)


def _cur_stream(device) -> int:
    import torch

    d = torch.device(device)
    if d.type != "cuda":
        return 0
    try:
        return int(torch.cuda.current_stream(d).cuda_stream)
    except Exception:  # noqa: BLE001
        return 0


def _capturing_now() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _thread_wavefront() -> bool:
    """True in a wavefront range that runs as a real THREAD (no greenlet baton: the module is missing or FLLIPER_FORMHP_PF_GREENLET=0). The greenlet baton runs the ranges on
    the calling thread, so they share its one holder; a thread child would get a holder of its own -- K buffers, one booking (W3)."""
    try:
        from flliper.srt import formhp_pf_overlap as _pfo

        cur = _pfo.current()
        return cur is not None and not bool(getattr(cur[0], "_green", False))
    except Exception:  # noqa: BLE001
        return False


def _routes_here() -> bool:
    try:
        from flliper.srt import formhp_pfpool as _pp

        return bool(_pp.routes_here())
    except Exception:  # noqa: BLE001
        return False


def _fallback(reason: str, inputs: str) -> None:
    _HSTAT["fallbacks"] += 1
    _HSTAT["fallbacks_t"] += 1
    _HSTAT["fb"][reason] = int(_HSTAT["fb"].get(reason, 0)) + 1
    _log_rl("fb:" + reason, logging.INFO,
            "%s stage-buffer per-call fallback: reason=%s (the extend allocates its K/V per sequence, layer and chunk as before) | %s | fallbacks=%d by reason %s "
            "(FLLIPER_FORMHP_KVSTREAM_STAGE_PERSIST=%d)", MARK, reason, inputs, int(_HSTAT["fallbacks"]), dict(_HSTAT["fb"]), int(persist_on()))


#: formhp-chunkhold-1104: the host card ledger's scope of the persistent K/V staging pairs held between the passes of a prompt (a LENT use, like the chunk need
#: it was part of)
KV_LEDGER_SCOPE = "kv staging held (FORMHP-KVSTREAM)"


def live_stage_bytes() -> int:
    """formhp-chunkhold-1104: the K + V bytes of every staging pair that exists now (all threads / devices of this process) OUTSIDE the kept pass pool -- a pair
    made while the pool routed the caller (``in_pool``) sits in the pool's segments, which the ledger books as 'kept pass pool' already."""
    with _HOLD_LOCK:
        return sum(h.nbytes() for h in _HOLD.values() if not h.in_pool)


def ledger_kv_live() -> None:
    """formhp-chunkhold-1104: book the live staging pairs under ``KV_LEDGER_SCOPE`` (0 drops it) -- at a pass end (``formhp_pfpool._ledger_pass_end``, after
    the CHUNK-FIT need that priced them left) and after every free. No-op without an armed ledger; never raises."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        live = live_stage_bytes()
        if live <= 0 and _fvl.held_mib(KV_LEDGER_SCOPE) is None:
            return
        _fvl.hold(KV_LEDGER_SCOPE, live / 2**20, lent=True)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _free(h: StageHolder, why: str, midprompt: bool = True) -> int:
    """Free the pair (K and V together) and forget its owners; a holder with nothing left is dropped from ``_HOLD`` (G3). ``midprompt``: the owners still in progress
    (a pool drop / gc / error) are remembered, their next buffer is counted as a REMAKE (G4). Returns the bytes freed."""
    h.join()                                  # qwen-vorlauf-1223: the block goes back to the attention's stream; what comes next into it runs behind the load
    with _HOLD_LOCK:
        nb, cap = h.nbytes(), int(h.cap)
        lost = list(h.owners) if midprompt else []
        h.k = h.v = None
        h.cap = 0
        h.owners.clear()
        h.release_pending = False
        for rid in lost:
            if rid not in _LOST:
                _LOST.append(rid)
        del _LOST[:-_LOST_CAP]
        if not h.in_use and _HOLD.get(h.key) is h:
            del _HOLD[h.key]
    if nb:
        _HSTAT["releases"] += 1
        _log_rl("free:" + why.split(" ")[0], logging.INFO, "%s stage-buffer released: %s (cap_cells=%d, %.1f MiB K+V freed; allocs of this holder=%d, releases=%d)", MARK,
                why, cap, nb / 2**20, int(h.allocs), int(_HSTAT["releases"]))
        ledger_kv_live()  # formhp-chunkhold-1104: the held scope follows the free
    return nb


def stage_acquire(device, need_cells: int, end_len: Optional[int], prefix: int, rows: int, row_bytes: int, rid: Any = None, n_seq: int = 0,
                  compact: bool = False, cpr: int = 0, pass_cap: int = 0) -> Optional[StageLease]:
    """The persistent K/V pair for a sequence of ``n_seq`` cells (``prefix`` + ``rows`` of this chunk) of a prompt of ``end_len`` cells whose staged buffer needs ``need_cells``
    cells this call. Returns a lease (``k`` / ``v`` = the full capacity tensors) or None = the per-call buffer (the reason is logged and counted). Allocates only when the
    holder has no buffer, or one that is too short / of another width / made on another stream: the old tensors are freed FIRST, then the new pair is made with
    ``max(need_cells, min(capacity, priced capacity))`` cells -- ``capacity`` = this prompt's ``capacity_cells`` or the pass's ``pass_cap`` (the largest of its requests),
    ``priced capacity`` = what CHUNK-FIT booked for the pass (``note_priced``; 0 = nothing priced: just ``need_cells``). Once for the whole prompt (every layer and chunk re-uses
    it), and never more than the booking."""
    import torch

    inp = (f"end_len={end_len} prefix={int(prefix)} rows={int(rows)} n={int(n_seq)} need_cells={int(need_cells)} compact={int(bool(compact))} cpr={int(cpr)} "
           f"row_bytes={int(row_bytes)} rid={rid} dev={device}")
    if not persist_on():
        _fallback("switch-off", inp)
        return None
    if end_len is None or int(end_len) <= 0:
        _fallback("no-end-len", inp)
        return None
    if _capturing_now():
        _fallback("capturing", inp)
        return None
    if _thread_wavefront():
        _fallback("thread-wavefront", inp + " (a wavefront range on its own thread would get a holder of its own: K buffers for one booking; the greenlet baton shares the caller's)")
        return None
    if int(getattr(_TLS_SCOPE, "depth", 0)) <= 0:
        _fallback("no-pass-scope", inp + " (not inside a model extend pass scope: MIXED / an eager break of the piecewise graph -- nothing would free the buffer at the pass end)")
        return None
    dkey = _dev_key(device)
    key = (dkey[0], dkey[1], threading.get_ident())
    stream = _cur_stream(device)
    with _HOLD_LOCK:
        h = _HOLD.get(key)
        if h is None:
            h = _HOLD[key] = StageHolder(key)
        if h.in_use:
            busy = True
        else:
            busy = False
            h.in_use = True
    if busy:
        _fallback("busy", inp + " (a second user of the same holder: never two users of one buffer)")
        return None
    end = int(end_len)
    cap_hint = max(capacity_cells(end, max(0, end - int(prefix)), int(cpr) if cpr else None), int(pass_cap or 0))
    priced_cap = int(_STAGE.get("priced_cap", 0))
    credited = int(_STAGE.get("priced_credit", 0)) > 0
    want = max(int(need_cells), min(cap_hint, priced_cap))
    reason: Optional[str] = None
    new_bytes = 0
    in_pool = _routes_here()
    try:
        if h.k is None:
            if _HSTAT["allocs"] == 0:
                reason = "first"
            elif rid is not None and rid in _LOST:
                reason = "after-release"
            else:
                reason = "new-prompt"
        elif h.row_bytes != int(row_bytes):
            reason = "row-bytes"
        elif h.stream != stream:
            reason = "stream"
        elif h.cap < want:
            reason = "longer-prompt" if int(need_cells) <= min(cap_hint, priced_cap) else "n-over-capacity"  # the bound covers this call's need: a longer prompt; else the bound failed
        if reason is not None:
            if credited:
                # W1: the pass was priced with a live holder's capacity credited, yet the holder is gone (freed between the decision and the pass: a gc, a drop, another
                # stream): what is made now is not booked. Named once -- the buffer is made at its capacity (every later layer of the pass re-uses it; a smaller one would be
                # grown again at the next layer and named again).
                _HSTAT["unbooked"] += 1
                _HSTAT["unbooked_t"] += 1
                logger.error("%s stage-buffer UNBOOKED: made (reason=%s) although the pass was priced with the capacity of a live holder credited (priced_cap_cells=%d, "
                             "priced %d KiB) -- the holder was freed between the decision and the pass; this %d cells (%.1f MiB K+V) are not in the booking | %s | unbooked=%d",
                             MARK, reason, priced_cap, int(_STAGE.get("priced", 0)) >> 10, want, 2 * want * int(row_bytes) / 2**20, inp, int(_HSTAT["unbooked"]))
            old_cap = int(h.cap)
            with _HOLD_LOCK:  # the old pair FIRST: its content is re-gathered for every layer, nothing in it is needed
                h.k = h.v = None
                h.cap = 0
            try:
                from flliper.srt import formhp_oom_retry as _oomr   # §78

                h.k = _oomr.alloc(lambda: torch.empty((want, int(row_bytes)), dtype=torch.uint8, device=device), want * int(row_bytes), "kvstream.stage_buffer.k", device)
                h.v = _oomr.alloc(lambda: torch.empty((want, int(row_bytes)), dtype=torch.uint8, device=device), want * int(row_bytes), "kvstream.stage_buffer.v", device)
            except Exception as exc:  # noqa: BLE001 -- an OOM or a bad device: the per-call buffer takes over, named
                h.k = h.v = None
                with _HOLD_LOCK:
                    h.in_use = False
                _fallback("alloc-failed", inp + f" want_cells={want} ({type(exc).__name__}: {str(exc)[:120]})")
                return None
            h.cap, h.row_bytes, h.stream, h.in_pool = want, int(row_bytes), stream, bool(in_pool)
            h.allocs += 1
            new_bytes = 2 * want * int(row_bytes)
            _HSTAT["allocs"] += 1
            _HSTAT["allocs_t"] += 1
            if reason == "after-release":
                _HSTAT["remakes"] += 1
                _HSTAT["remakes_t"] += 1
                if rid in _LOST:
                    _LOST.remove(rid)
            elif reason == "n-over-capacity":
                _HSTAT["bound_gaps"] += 1
                _HSTAT["bound_gaps_t"] += 1
            elif reason in ("longer-prompt", "row-bytes", "stream"):
                _HSTAT["grows"] += 1
                _HSTAT["grows_t"] += 1
            if not _HSTAT["on_said"]:
                _HSTAT["on_said"] = True
                logger.info("%s stage-buffer on: persistent per prompt (Basalt take_stage) cap_cells=%d mib=%.1f (K+V, %d B per cell) dev=%s stream=%#x in_pool=%d | inputs: %s "
                            "capacity_hint=%d priced_cap_cells=%d credited=%d pass_cap=%d | the first prompt that staged; FLLIPER_FORMHP_KVSTREAM_STAGE_PERSIST=0 = per-call",
                            MARK, want, new_bytes / 2**20, 2 * int(row_bytes), device, stream, int(in_pool), inp, cap_hint, priced_cap, int(credited), int(pass_cap or 0))
            else:
                _log_rl("alloc:" + reason, logging.INFO, "%s stage-buffer made: reason=%s cap_cells=%d (was %d) mib=%.1f in_pool=%d | %s | allocs=%d grows=%d bound_gaps=%d "
                        "remakes=%d", MARK, reason, want, old_cap, new_bytes / 2**20, int(in_pool), inp, int(_HSTAT["allocs"]), int(_HSTAT["grows"]),
                        int(_HSTAT["bound_gaps"]), int(_HSTAT["remakes"]))
        _HSTAT["cap_t"] = max(int(_HSTAT["cap_t"]), int(h.cap))
        _HSTAT["pad_cells"] = max(int(_HSTAT["pad_cells"]), int(h.cap) - int(need_cells))
        if rid is not None:
            prev = h.owners.get(rid)
            h.owners[rid] = (end, max(int(n_seq), prev[1] if prev else 0))
        return StageLease(h, new_bytes, reason)
    except BaseException:
        with _HOLD_LOCK:
            h.in_use = False
        raise


def stage_release_all(why: str, keep_credited: bool = False) -> int:
    """The pool is about to be dropped / the process ends / a test cleans up: free every holder not in use now (one in use is freed at its lease's release). Returns the
    bytes freed. Must run BEFORE a kept pass pool is dropped -- a live block of it would pin the dropped pool's segments.

    ``keep_credited`` (the pool's ``release`` and ``_widen``; review v2 of package 1): the pass CHUNK-FIT decided was priced with a live holder's capacity CREDITED
    (``_STAGE["priced_credit"]``). Freeing that holder between the decision and the pass -- the give-back ``prefill-done`` after the last chunk, ``release("room-credit")``
    from the KV's stage_fallback_grow, a WIDEN -- hands its bytes to another user (the KV maps them) and the pass then makes the buffer anew with nothing booked: an OOM at
    15-219 MiB free (230av). A holder with a live owner is therefore KEPT (it pins only its own two segments; every wholly free segment of the dropped pool still goes
    back), marked ``in_pool=False`` so the next pass books the capacity in full again, and freed as always at its prompt's end (``stage_pass_end``). Never for the process exit
    (``shutdown``: why = "process exit") and never for a holder without a live owner (nothing will run on it)."""
    freed = 0
    with _HOLD_LOCK:
        holders = list(_HOLD.values())
    credited = bool(keep_credited and (int(_STAGE.get("priced_credit", 0)) > 0 or int(_STAGE.get("arena_credit", 0)) > 0)
                    and not why.startswith("process exit"))
    for h in holders:
        with _HOLD_LOCK:
            if credited and h.k is not None and h.owners and not h.release_pending:
                h.in_pool = False
                h.kept_credit = True
                kept = True
            else:
                kept = False
            if not kept and h.in_use:
                h.release_pending = True
                continue
        if kept:
            _HSTAT["kept_credit"] = int(_HSTAT.get("kept_credit", 0)) + 1
            _log_rl("keep:" + why.split(" ")[0], logging.INFO, "%s stage-buffer kept through: %s (the pass was priced with its capacity credited: cap_cells=%d, %.1f MiB K+V stay "
                    "allocated; in_pool=0 from now, the next pass books the capacity in full; freed at its prompt's end) | kept=%d", MARK, why, int(h.cap), h.nbytes() / 2**20,
                    int(_HSTAT["kept_credit"]))
            continue
        freed += _free(h, why)
    return freed


def releasable_holder_bytes() -> int:
    """Card bytes (K + V) of the holders that ``formhp_pfpool._widen`` PROVABLY frees at the next pass: the kept pool is dropped (a WIDEN / SHRINK-DROP) and
    ``stage_release_all(keep_credited=True)`` finds no credited pass to keep them for. A holder counts when it is allocated, was made inside the kept pool (``in_pool``: its two
    segments are the dropped pool's, so they go back at the empty after the drop), is idle (not ``in_use``), not ``release_pending`` (an in-use buffer is freed later, at its
    lease's end) and not ``kept_credit`` (it stays through the drop). 0 while the decided pass carries a credit (``priced_credit``: that pass keeps its holder, ``_widen`` does
    not free it -- no credit may be given for bytes that stay allocated).

    CHUNK-FIT books the new pass's buffer in full after a WIDEN, while the WIDEN credit (``formhp_pfpool.kept_credit``) counted only segments WHOLLY free at the decision --
    the old buffer's segments still carry a live block then and were missing: the capacity was booked twice (Boot A: ~768 MiB per WIDEN, 4-6 % narrower chunks, 100-330k)."""
    if int(_STAGE.get("priced_credit", 0)) > 0 or int(_STAGE.get("arena_credit", 0)) > 0:
        return 0
    with _HOLD_LOCK:
        return sum(h.nbytes() for h in _HOLD.values()
                   if h.k is not None and h.in_pool and not h.in_use and not h.release_pending and not h.kept_credit)


def kept_credited_bytes() -> int:
    """Card bytes (K + V) of the holders that ``stage_release_all(keep_credited=True)`` kept: still allocated, so a pool release must not report them as returned."""
    with _HOLD_LOCK:
        return sum(h.nbytes() for h in _HOLD.values() if h.kept_credit and h.k is not None)


def stage_pass_end(error: bool = False) -> None:
    """The model forward of an extend pass ended on this thread: a prompt whose whole length has now been staged is complete (owner removed); with no prompt left in
    progress the buffer is freed. ``error`` (the pass raised: an abort, an OOM) frees it whatever the owners say."""
    # the decision's booking belongs to THIS pass: a pass without a decision of its own (or the next one) must not inherit its credit / cap (review v2)
    _say_way()
    _STAGE["priced_credit"] = 0
    _STAGE["priced_cap"] = 0
    _STAGE["arena_cap"] = 0            # nemochonk-1222: the arena's admission too
    _STAGE["arena_credit"] = 0
    tid = threading.get_ident()
    with _HOLD_LOCK:
        holders = [h for k, h in _HOLD.items() if k[2] == tid]
        for h in holders:
            h.kept_credit = False
            if h.arena and h.in_use:
                # nemochonk-1222: an arena lease is taken before the layer's store and returned after its attention -- one still out at the pass end was left by a
                # raise in between (no layer call is in flight on this thread any more): it is dead, the holder is idle again
                h.in_use = False
    for h in holders:
        with _HOLD_LOCK:
            if h.in_use:
                h.release_pending = True
                continue
            if not error:
                for rid in [r for r, (end, n) in h.owners.items() if n >= end]:
                    h.owners.pop(rid, None)
                keep = bool(h.owners)
            else:
                keep = False
        if not keep:
            _free(h, "error in the pass" if error else "prompt end: every prompt that used it has been staged to its end length", midprompt=bool(error))


def stage_gc(live_rids) -> int:
    """The scheduler tick (``formhp_scheduler_hooks.round_tick``, no pass in flight): owners that are no longer a live request (an aborted prompt) are dropped, and a buffer
    without a live owner is freed -- an abort between two chunks must not hold the card's bytes through the decode. Returns the bytes freed."""
    if not _HOLD or _PASS_DEPTH["n"] > 0:
        return 0
    live = set(live_rids or ())
    freed = 0
    with _HOLD_LOCK:
        holders = list(_HOLD.values())
    for h in holders:
        with _HOLD_LOCK:
            if h.in_use:
                continue
            for rid in [r for r in h.owners if r not in live]:
                h.owners.pop(rid, None)
            keep = bool(h.owners)
        if not keep:
            freed += _free(h, "no live prompt owns it (aborted or finished between two passes)", midprompt=False)
    return freed


def live_rids_of(scheduler) -> list:
    """The request ids that may still stage: the chunked request and the waiting queue (a request that finished its prefill left the owners at its last pass)."""
    out = []
    try:
        cr = getattr(scheduler, "chunked_req", None)
        if cr is not None:
            out.append(cr.rid)
        out.extend(r.rid for r in (getattr(scheduler, "waiting_queue", None) or ()))
    except Exception:  # noqa: BLE001 -- unreadable: nothing is claimed live, the owners of the buffer are dropped at the next tick (it is re-made on demand)
        return []
    return out


@contextlib.contextmanager
def _pass_scope_real():
    with _HOLD_LOCK:
        _PASS_DEPTH["n"] += 1
    _TLS_SCOPE.depth = int(getattr(_TLS_SCOPE, "depth", 0)) + 1
    if _TLS_SCOPE.depth == 1:
        _TLS_SCOPE.no = _pass_no() + 1
    ok = False
    try:
        yield
        ok = True
    finally:
        _TLS_SCOPE.depth = int(getattr(_TLS_SCOPE, "depth", 1)) - 1
        with _HOLD_LOCK:
            _PASS_DEPTH["n"] -= 1
        try:
            stage_pass_end(error=not ok)
        except Exception:  # noqa: BLE001 -- the free path never breaks the pass
            logger.exception("%s stage-buffer pass end failed", MARK)


def stage_pass_scope(active: bool):
    """Around the model forward of one pass (``Qwen4ExpModel.forward``): ``active`` = an extend pass of the Form B host. Anything else (decode, capture) gets the shared null
    scope -- the decode path runs no line of this module. Ends the pass for the holder of this thread (:func:`stage_pass_end`), also when the pass raises."""
    if not active or not persist_on():
        return _NULL_SCOPE
    return _pass_scope_real()


def end_lens_of(batch) -> Optional[List[int]]:
    """The END length (cells) of every request of a ScheduleBatch -- the persistent buffer's capacity source (``ForwardBatch.kvs_end_lens``), ``req_end_len`` of each. None = unreadable."""
    try:
        return [req_end_len(r) for r in batch.reqs]
    except Exception:  # noqa: BLE001
        return None


def take_hold_stats() -> Dict[str, Any]:
    """The since-last-take figures of the persistent buffer for the periodic line / the FEATURE-EFFECT line (zeroed): buffers made, per-call fallbacks, the held capacity
    (largest this round), the pad over the staged cells, grows / bound gaps / remakes / unbooked makes."""
    with _HOLD_LOCK:
        held = sum(int(h.cap) for h in _HOLD.values() if h.k is not None)
    out = {"allocs": int(_HSTAT["allocs_t"]), "fallbacks": int(_HSTAT["fallbacks_t"]), "cap_cells": int(_HSTAT["cap_t"]), "held_cells": int(held),
           "pad_cells": int(_HSTAT["pad_cells"]), "grows": int(_HSTAT["grows_t"]), "bound_gaps": int(_HSTAT["bound_gaps_t"]), "remakes": int(_HSTAT["remakes_t"]),
           "unbooked": int(_HSTAT["unbooked_t"]), "releases": int(_HSTAT["releases"])}
    _HSTAT.update(allocs_t=0, fallbacks_t=0, cap_t=0, pad_cells=0, grows_t=0, bound_gaps_t=0, remakes_t=0, unbooked_t=0)
    return out


def reset_holders_for_tests() -> None:
    stage_release_all("test reset")
    with _HOLD_LOCK:
        _HOLD.clear()
        del _LOST[:]
    _HSTAT.update(allocs=0, grows=0, bound_gaps=0, remakes=0, unbooked=0, fallbacks=0, releases=0, fb={}, pad_cells=0, allocs_t=0, grows_t=0, bound_gaps_t=0, remakes_t=0,
                  unbooked_t=0, fallbacks_t=0, cap_t=0, on_said=False, kept_credit=0)
    _HSAID.clear()
    _PASS_DEPTH["n"] = 0
    _TLS_SCOPE.depth = 0


# ===================================================================================================================================================================
# nemochonk-1222 (v100): THE PROMPT ARENA
#
# The prefill's staged attention gathers each chunk's whole prefix again from the HOST copy (``gather_rows`` -> formhp_kvstream_kernels.cuh gather_kernel, a
# zero-copy read over the one 4.0 x16 uplink): the cold 59k took ~2.2 GB over the uplink and 3.4 ms/1k of SM time for it, while its cells had just been written
# by the same prompt. Basalt keeps its cache in VRAM (include/basalt/core/pooled_kv.hpp:65-90 PooledKv) and its attend reads the picked rows by position from it
# (src/models/mistral5/kernels/sdsa.cu:484-503). The arena does that for ONE prompt on the host card: a K and a V buffer PER QSA LAYER in identity layout (the
# sequence's cell p at row p), the chunk's packed cells written into it by the pool's writer beside the host copy (``LayerStream.arena_sink``), the cached prefix
# (cells the prompt did not write: a continued conversation) loaded ONCE per prompt and layer from the host copy, the attention reading its picks by position --
# no compaction, no gather a chunk. The same int8 cells as the classic staging, so the attention's inputs are the same bytes.
#
# Booked by CHUNK-FIT in the pass's hold (``arena_admit``): admitted only BESIDE the width it decided -- the arena never costs a row; a pass it does not fit
# beside runs the classic staging, named. A holder of the classic machinery (``StageHolder`` with ``layers`` = L): the pass end frees it once its prompt is staged
# to its end, the gc when the prompt is gone, a pool drop like any pair (kept when the pass was priced with it credited). Out of scope, named: passes of
# several requests, PF2b stage passes, prompts longer than FLLIPER_FORMHP_KVS_ARENA_MAX_CELLS (the 1-Mio. prefixes), a capture, a threaded wavefront range.
# ===================================================================================================================================================================
ARENA_MARK = "FORMHP-KVS-ARENA"
#: counters of the arena (the periodic line / tests): admitted / refused passes by reason, uses, prefix cells loaded from the host, owner changes, fallbacks by reason
_ASTAT: Dict[str, Any] = {"admitted": 0, "refused": {}, "uses": 0, "prefix_cells": 0, "owner_changes": 0, "fallbacks": {}, "selftest": "pending"}


def arena_on() -> bool:
    """``FLLIPER_FORMHP_KVS_ARENA`` (default ON) -- and the persistent staging it is built on; OFF for the process after a failed self-test."""
    if _ARENA_OFF:
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_KVS_ARENA.get()) and persist_on()
    except Exception:  # noqa: BLE001 -- the env layer is not up (a CPU test): the default
        return persist_on()


def arena_max_cells() -> int:
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_KVS_ARENA_MAX_CELLS.get()))
    except Exception:  # noqa: BLE001
        return 262144


def note_arena_backend(on: bool, roll: bool = False) -> None:
    """The attention backend that reads the prompt arena (sparse_mqa_backend, Mistral Large 5) says so at its construction: CHUNK-FIT admits -- and books -- the
    arena only for such a backend. ``roll`` (qwen_sparse_attn_backend, qwen-vorlauf-1223): ONE place for all QSA layers, see the ROLLING ARENA below."""
    _STAGE["arena_backend"] = bool(on)
    _STAGE["arena_roll"] = bool(on and roll)
    if _STAGE["arena_roll"]:
        WAY_COSTS.v.update(ROLL_START)


def note_stages_all(on: bool) -> None:
    """nemochonk-1222 (v100): the attention backend stages EVERY request of a pass, also one without a cached prefix (sparse_mqa_backend: its attention reads a
    prefill's keys and values from the staged buffer only). The rule "no prefix = nothing staged" is Qwen's, whose prefix-free extend attends on the chunk's own
    K/V; with it a Mistral pass of seven short requests was "priced 0 MiB, ran 1 MiB  <-- UNDER-PRICED" (c12), and up to 90 MiB stood
    unbooked for the same pass at 8192 rows."""
    _STAGE["all"] = bool(on)


def arena_bytes(end_cells: int, layers: Optional[int] = None) -> int:
    """Card bytes of one prompt's arena: L layers x K and V x ``end_cells`` cells."""
    L = _arena_places() if layers is None else int(layers)
    return max(0, int(L)) * max(0, int(end_cells)) * staging_cell_bytes()


def _arena_credit(end_cells: int, rows: int) -> bool:
    """A live, idle ARENA holding at least ``end_cells`` cells: the pass allocates nothing new for it -- its bytes are allocated already (inside the kept pass
    pool or kept through its drop), so ``avail`` has them off; booking them again counts them twice.

    nemochonk-1222 (v100, device 3966f2b9c4): the first form copied the classic W1 rule and gave the credit only while the pass
    STAYS in the kept pool (``pass_stays_in_kept_pool``). CHUNK-FIT asks at the width it decided BEFORE the even split (8127 rows behind passes of 7082:
    a WIDEN for that rule), so the live 244 MiB arena of the cold 59k was priced in full again, "room ... 0 MiB are left", refused and freed -- the
    deepest four passes staged from the host again. A credited arena survives the pool drop (``stage_release_all(keep_credited=True)`` keeps a holder with
    a live owner while the pass is priced with ``arena_credit``), and a WIDEN that frees it anyway is named UNBOOKED by ``arena_for``."""
    with _HOLD_LOCK:
        return any(h.k is not None and h.arena and not h.in_use and not h.release_pending and int(h.cap) >= int(end_cells)
                   and int(h.layers) == _arena_places() for h in _HOLD.values())


class WayCosts:
    """nemochonk-1222 (v100): what a layer of the two ways costs that bring a prompt's
    cached keys and values to the attention -- PICKS (the classic staging: find the cells the pass's picks name, move those) and ARENA (move the whole cached
    prefix, once a prompt) --, in ms, learned from the passes themselves:

      find       card ms of finding the named cells (the compaction), whatever they weigh
      mb         card ms a MB moved from the host copy (one gather kernel serves both ways; learned from the arena's loads)
      picks      the cells a layer's picks name, against 5200 x rows^(1/4) (41 rows 12.4k, 153 17.6k, 763 29.6k, 1475 42.8k of 59k cells)
      thread     this thread's ms in the staging of a pass of up to 2048 rows; ``wide`` of a wider one (its launches wait for the card's queue)
      load       this thread's ms in an arena's load

    The start values are the line through 5414 passes of the 5090 with the classic staging (20.-22.12.: card ms a layer = 0.95 + 0.0532 a MB). Each observation
    moves its value by a quarter of the difference and by no more than a factor of four: one odd pass decides nothing."""

    START = {"find": 0.95, "mb": 0.0532, "picks": 1.2, "thread": 0.77, "wide": 4.2, "load": 0.15}

    def __init__(self) -> None:
        self.v: Dict[str, float] = dict(self.START)
        self.n: Dict[str, int] = {k: 0 for k in self.START}

    def learn(self, what: str, x: float) -> None:
        now = self.v[what]
        if not x > 0.0:
            return
        self.v[what] = now + 0.25 * (min(max(float(x), now / 4.0), now * 4.0) - now)
        self.n[what] += 1

    @staticmethod
    def _mb(cells: float) -> float:
        return float(cells) * staging_cell_bytes() / 1e6

    def picked(self, rows: int, n: int) -> int:
        """The cells a layer's picks of ``rows`` rows over ``n`` cells name, as passes of that many rows did."""
        return int(min(float(n), self.v["picks"] * 5200.0 * max(1, int(rows)) ** 0.25))

    def picks_ms(self, rows: int, n: int) -> float:
        return self.v["find"] + self.v["mb"] * self._mb(self.picked(rows, n)) + self.v["thread" if int(rows) <= 2048 else "wide"]

    def load_ms(self, cells: int) -> float:
        return self.v["mb"] * self._mb(cells) + self.v["load"]

    def note_picks(self, rows: float, n: float, cells: float, card_ms: float, thread_ms: float) -> None:
        """A pass that staged its picks, a layer: ``cells`` named of ``n`` by ``rows`` rows (0 = not counted), card and thread ms (< 0 = not resolved)."""
        if cells > 0 and rows >= 1:
            if cells < 0.9 * n:                                                  # a pass that names nearly all says nothing about how many it would
                self.learn("picks", cells / (5200.0 * rows ** 0.25))
            if card_ms > 0:
                self.learn("find", max(0.05, card_ms - self.v["mb"] * self._mb(cells)))
        self.learn("thread" if rows <= 2048 else "wide", thread_ms)

    def note_load(self, cells: float, card_ms: float, thread_ms: float) -> None:
        """An arena's load of ``cells`` cells, a layer."""
        if card_ms > 0 and self._mb(cells) >= 4.0:                               # below, the launch itself is what was measured
            self.learn("mb", card_ms / self._mb(cells))
        self.learn("load", thread_ms)

    def text(self) -> str:
        return (f"a MB {self.v['mb']:.4f} ms (n {self.n['mb']}), finding {self.v['find']:.2f} (n {self.n['find']}), thread {self.v['thread']:.2f} / wide "
                f"{self.v['wide']:.2f} against {self.v['load']:.2f} (n {self.n['thread']} / {self.n['wide']} / {self.n['load']}), picks x{self.v['picks']:.2f} (n {self.n['picks']})")


WAY_COSTS = WayCosts()


class WideWays:
    """FORMHP-KVS-WIDE-WAY: what bringing the earlier keys and values has cost the WIDE passes of this boot, by the way they took and how deep they were -- the card's own time on the
    attention's stream between a layer's call and its kernel, summed over the pass: for the picks finding and fetching the cells, for the whole prefix what is left to wait for of a copy that ran
    beside the layers before.

    WHY. The way was told from one factor, how many cells a pass's picks name (:meth:`WayCosts.picked`), and every pass taught it. Hundreds of short questions over
    10 000 to 17 000 cells pulled it from 4.0 to 0.64; for a wide pass that means "its picks name little", so from 63 000 cells on the picks were taken. Such a pass names 55 to 93 % of the cells in
    EACH of its two to four ranges: 3 728 to 4 957 MiB over the uplink instead of 1 188 to 2 175, 284 to 321 ms on the card instead of 89 to 130 (114 000 to 196 000 cells), up to 540 ms at 473 000.
    It raised the factor by a quarter, enough for exactly one pass over the whole prefix, then the depth had outgrown it again: 40 of 78 wide passes over a cached prefix went the slow way, every other one.

    The rule now: a wide pass brings the whole prefix, unless passes of its kind at its depth have run BOTH ways here and the picks were the quicker one."""

    KEEP, OLD_S = 4, 900.0

    def __init__(self) -> None:
        self.t: Dict[Tuple[str, int, int], Any] = {}

    @staticmethod
    def _class(cells: int, rows: int) -> Tuple[int, int]:
        """Half octaves of depth, 8 192 rows of width."""
        return int(round(2.0 * math.log2(max(1, int(cells)) / 16384.0))), (int(rows) + 4096) // 8192

    def note(self, way: str, cells: int, rows: int, card_ms: float, now: Optional[float] = None) -> None:
        if int(rows) < ROLL_WIDE_ROWS or not card_ms >= 0.0:
            return
        self.t.setdefault((way, *self._class(cells, rows)), collections.deque(maxlen=self.KEEP)).append((time.monotonic() if now is None else now, float(card_ms)))

    def ms(self, way: str, cells: int, rows: int, now: Optional[float] = None) -> Optional[float]:
        """The median of the last passes of that kind, two at least and none older than :data:`OLD_S`; None = not known here."""
        now = time.monotonic() if now is None else now
        v = sorted(m for t, m in self.t.get((way, *self._class(cells, rows)), ()) if now - t <= self.OLD_S)
        return None if len(v) < 2 else 0.5 * (v[(len(v) - 1) // 2] + v[len(v) // 2])

    def why_picks(self, cells: int, rows: int) -> str:
        """"" = the whole prefix."""
        p, w = self.ms("picks", cells, rows), self.ms("whole", cells, rows)
        return "" if p is None or w is None or w <= p else f"passes of {rows} rows at {cells} cells have waited {p:.0f} ms for their picks and {w:.0f} for the whole prefix"

    def text(self, cells: int, rows: int) -> str:
        p, w = self.ms("picks", cells, rows), self.ms("whole", cells, rows)
        return f"a pass like it has waited {'-' if p is None else f'{p:.0f} ms'} for its picks, {'-' if w is None else f'{w:.0f} ms'} for the whole prefix"


WIDE_WAYS = WideWays()


def wide_way_on() -> bool:
    """``FLLIPER_FORMHP_KVS_WIDE_WAY`` (default 1; also in the runtime switch file): 0 = the cells ALL passes' picks have named tell a wide pass's way, short questions included, as before."""
    return os.environ.get("FLLIPER_FORMHP_KVS_WIDE_WAY", "1").strip() != "0"

# ===================================================================================================================================================================
# qwen-vorlauf-1223: THE ROLLING ARENA (the normal reading-in of a prompt is to get faster)
#
# Qwen's prompt attention over a prefix, a pass of 14 336 rows at 57-72k cells, twelve QSA layers in two ranges, card ms on the 5090 (runs 7 and 8, PREFILLCLOCK / PFDENSE): 60-88 to find the
# cells the picks name -- 92-100 % of all there are --, 95-110 to bring them from the host copy at 15 GB/s, 187-193 the attention itself. Both ranges of a pass did both, so the same prefix came
# twice a layer. December (eleven days, 558 wide passes): the picks of a pass of 12 000 rows or more name 86-100 % of the prefix up to 300k cells.
#
# So for a wide pass the prefix of a layer comes ONCE a pass, whole, in identity layout (cell p at row p, no search), into the arena's buffer of ONE layer: the classic pair's size, no more VRAM at
# any depth. The pass's own cells are laid into it by the pool's writer. When the last range has attended, the next QSA layer's prefix is copied into the same place by the card's copy engine on a
# stream of its own, while the three linear layers and the experts between compute; the attention waits for it on the card. (Basalt copies the whole prefix a layer too, prefill/qsa.cpp:79
# kv_stage_from_host, in pieces of up to 65 536 rows and on the attention's own stream.) The copy engine takes stretches that lie in one piece in the host copy, so this thread has to know them:
# the first cell of every page, read off the page table at the pass's first QSA layer, without a wait (:class:`PageHeads`). That layer itself, a layer the word came too late for, and pages in too
# many pieces: the gather kernel brings the prefix when the layer comes, once a pass all the same.
# ===================================================================================================================================================================
#: what the two ways cost a Qwen layer on the 5090 before the passes have said it (:class:`WayCosts`): runs 7 / 8 and December
ROLL_START = {"find": 3.0, "mb": 0.07, "picks": 4.0, "wide": 3.6}
#: a narrower pass stages its picks as before: at depth they name a fifth to a half of the prefix
ROLL_WIDE_ROWS = 4096
#: more stretches than this and the gather kernel brings the prefix (each stretch is a copy call for K and one for V)
ROLL_MAX_RUNS = 96
#: ... beyond that, or while nobody knows yet where the pages lie, a kernel of so many blocks reads the cells by the page table's row (``gather_beside_kernel``): the pieces do not matter to it. Every copy
#: costs the pass's thread 1.6 us, and a pool that is full makes a long prompt of what small leaves leave behind, one to three pages each
AHEAD_BLOCKS = 32


def _arena_places() -> int:
    """The layers the arena holds at a time: every QSA layer of this card, or ONE that rolls through them."""
    return 1 if _STAGE.get("arena_roll") else int(_STAGE.get("arena_layers", 0))


def roll_on() -> bool:
    """``FLLIPER_FORMHP_KVS_ROLL`` (default 1; also in the runtime switch file): 0 = every range of a pass stages its picks, as before."""
    return os.environ.get("FLLIPER_FORMHP_KVS_ROLL", "1").strip() != "0"


def roll_ahead_on() -> bool:
    """``FLLIPER_FORMHP_KVS_ROLL_AHEAD`` (default 1; also in the runtime switch file): 0 = the prefix comes when its layer attends (the comparison)."""
    return os.environ.get("FLLIPER_FORMHP_KVS_ROLL_AHEAD", "1").strip() != "0"


def ahead_gather_on() -> bool:
    """``FLLIPER_FORMHP_KVS_AHEAD_GATHER`` (default 1; also in the runtime switch file): 0 = a prefix in more than :data:`ROLL_MAX_RUNS` pieces comes with its layer."""
    return os.environ.get("FLLIPER_FORMHP_KVS_AHEAD_GATHER", "1").strip() != "0"


def roll_why_not(prefix: int, rows: int) -> str:
    """Why the coming pass of ``rows`` rows over ``prefix`` cached cells stages its picks range by range ("" = the rolling arena). A wide pass takes the whole prefix unless both ways were measured here
    and the picks were quicker (:class:`WideWays`). With ``FLLIPER_FORMHP_KVS_WIDE_WAY=0``: the whole prefix as long as it is not more cells than two ranges' picks together, by what the picks of all
    passes have named on this card."""
    prefix, rows = int(prefix), max(1, int(rows))
    if rows < ROLL_WIDE_ROWS:
        return f"a pass of {rows} rows names a part of the prefix"
    if wide_way_on():
        return WIDE_WAYS.why_picks(prefix + rows, rows)
    moved = 2 * WAY_COSTS.picked(rows // 2, prefix + rows)
    return "" if prefix <= moved else f"{rows} rows on {prefix} cached cells: the picks of their two ranges name {moved} cells a layer"


class PageHeads:
    """Where the cells before a pass lie in the host copy: the host row of every page's first cell, for this thread. Taken from the page table's row on the card WITHOUT a wait (an asynchronous
    copy, read once its event is through), beside the card's own word that every page is one piece. ``runs()`` = ``[(first cell, first host row, cells), ...]``, the stretches that are one copy
    each; [] = a page is not in one piece, None = not here yet.

    Good for the ONE pass that asked (``no``, :func:`_pass_no`). Between two passes a running prompt's row may be written anew -- another prompt put the same tokens into the tree first, the row
    then names the tree's pages and the prompt's own go back to the pool; a prompt set aside comes back from the hierarchical cache on other pages --, during a pass it is not."""

    __slots__ = ("no", "n", "page", "rows", "_host", "_ev", "_runs")

    def __init__(self, no: int, slots, page: int):
        import torch

        self.no, self.n, self.page = int(no), int(slots.shape[0]), max(1, int(page))
        self.rows = slots                                      # (on the card: the host row of every cell)
        self._runs: Optional[List[Tuple[int, int, int]]] = None
        first = slots[:: self.page]
        whole = torch.repeat_interleave(first, self.page)[: self.n] + torch.arange(self.n, device=slots.device, dtype=slots.dtype) % self.page
        both = torch.cat([first.to(torch.int64), (whole == slots).all().to(torch.int64).reshape(1)])
        self._ev = None
        if slots.is_cuda:
            from flliper.srt.formhp_capture_gate import pinned_empty

            self._host = pinned_empty(int(both.shape[0]), torch.int64, "kvstream.page_heads")
            self._host.copy_(both, non_blocking=True)
            self._ev = torch.cuda.Event()
            self._ev.record()
        else:
            self._host = both

    def runs(self) -> Optional[List[Tuple[int, int, int]]]:
        if self._runs is None:
            if self._ev is not None and not self._ev.query():
                return None
            v = self._host.tolist()
            self._ev, self._host, out = None, None, []
            for i, row in enumerate(v[:-1] if v[-1] else ()):
                a = i * self.page
                k = min(self.page, self.n - a)
                if out and out[-1][1] + out[-1][2] == row:
                    out[-1] = (out[-1][0], out[-1][1], out[-1][2] + k)
                else:
                    out.append((a, int(row), k))
            self._runs = out
        return self._runs


def _pass_no() -> int:
    """The running number of this thread's pass (:func:`stage_pass_scope`: both ranges of a wavefront are one pass)."""
    return int(getattr(_TLS_SCOPE, "no", 0))


def _range_here() -> Tuple[bool, bool]:
    """(first, last): which of the wavefront's token ranges this layer call is -- both when the pass runs its layers in one piece. A layer is attended range by range, first to last, before the
    first range reaches the next QSA layer."""
    try:
        from flliper.srt import formhp_pf_overlap as _pfo

        cur = _pfo.current()
        return (True, True) if cur is None else (int(cur[1]) == 0, int(cur[1]) == int(getattr(cur[0], "K", 2)) - 1)
    except Exception:  # noqa: BLE001 -- no wavefront module: one piece
        return True, True


_DRIVER: Any = None


def _copy_rows(ls, half: str, dst, a: int, row: int, k: int, stream) -> None:
    """``k`` rows of the host copy (K or V) from host row ``row`` into rows [a, a + k) of the card's ``dst``: ONE asynchronous copy on ``stream`` by the card's copy engine. ``cuMemcpyAsync``, not
    torch's ``copy_``: the staged host copy is memory the driver mapped on the host's NUMA node (formhp_hostkv, cuMemCreate), and the driver tells from the two addresses what they are, where
    torch's copy has to name a direction. Raises when the driver refuses it."""
    global _DRIVER
    a, row, k, rb = int(a), int(row), int(k), int(ls.row_bytes)
    if a < 0 or row < 0 or k <= 0 or row + k > int(ls.rows) or a + k > int(dst.shape[0]) or int(dst.shape[1]) != rb:
        raise ValueError(f"rows [{row}, {row + k}) of {int(ls.rows)} into [{a}, {a + k}) of {tuple(dst.shape)}, {rb} B a row")
    if not dst.is_cuda:
        dst[a: a + k].copy_((ls.host_k if half == "k" else ls.host_v)[row: row + k])
        return
    if _DRIVER is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuMemcpyAsync.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        lib.cuMemcpyAsync.restype = ctypes.c_int
        _DRIVER = lib
    rc = _DRIVER.cuMemcpyAsync(int(dst.data_ptr()) + a * rb, int(ls._hk if half == "k" else ls._hv) + row * rb, k * rb, int(stream.cuda_stream))
    if rc:
        raise RuntimeError(f"cuMemcpyAsync refused {k} rows (CUDA error {rc})")


def _main_stream(device):
    """The stream the attention runs on now; None without a card."""
    import torch

    return torch.cuda.current_stream(device) if torch.device(device).type == "cuda" else None


def _side_stream(device):
    """The loads' own stream of ``device`` (one a process, made by the driver: none of torch's pool streams the forward could be on)."""
    from flliper.srt import formhp_devorder as _do

    return _do.named_stream(device, "kvs-roll", priority="high")      # (its few blocks go first when the card has room for a block: behind the work beside them they would wait for every block of it)


#: the pass's prompt and its way, from the admission to the pass's end (:func:`_say_way`); None = nothing to say (no cached prefix, a live arena serves it)
_WAY: Dict[str, Any] = {}


def arena_short_turn(prefix: int, rows_left: int, rows: int) -> str:
    """Why the coming pass stages its picks instead of filling the arena ("" = the arena).

    Finding (nemochonk-1222, c11, turns of 34 to 361 rows at 155-162k tokens): the arena holds a prompt's WHOLE sequence, so a turn of ONE pass
    first loaded every cell of its cached prefix, 644-675 MiB over the link in each turn, for picks that name a sixth of them. The arena is for a prompt of
    several passes (its prefix is loaded once, each pass picks from it) and for one without a prefix; a prompt that ends in this pass takes the way that costs
    less by what both have cost on this card (:class:`WayCosts`). FLLIPER_FORMHP_KVS_SHORT_TURN=0 = the arena for every prompt, as before (also in the
    runtime switch file)."""
    prefix, rows_left = int(prefix), int(rows_left)
    if _STAGE.get("arena_roll"):
        return roll_why_not(prefix, min(rows_left, int(rows)))
    if prefix <= 0 or rows_left > max(1, int(rows)) or os.environ.get("FLLIPER_FORMHP_KVS_SHORT_TURN", "1").strip() == "0":
        return ""
    with _HOLD_LOCK:                            # the prompt's last pass: the arena its earlier passes filled holds the prefix already
        if any(h.arena and h.k is not None and not h.in_use and h.valid and min(int(v) for v in h.valid) == prefix for h in _HOLD.values()):
            return ""
    p, w = WAY_COSTS.picks_ms(rows_left, prefix + rows_left), WAY_COSTS.load_ms(prefix)
    if w <= p:
        return ""
    return f"one pass of {rows_left} rows on {prefix} cached cells: its picks {p:.2f} ms a layer, the whole prefix {w:.2f}"


def _say_way() -> None:
    """The pass's end: ONE line a turn on a cached prefix -- the way its keys and values took and the MiB they moved (the arena's from its load; the picks' from the
    cells the card has counted by now, the layers still running at the counted ones' mean, "~"), beside what the measured costs said of both."""
    w = dict(_WAY)
    _WAY.clear()
    if not w or not w.get("prefix"):
        return
    try:
        L = max(1, int(_STAGE.get("arena_layers", 0)))
        rows, prefix, cell = int(w["rows"]), int(w["prefix"]), staging_cell_bytes()
        if w["loaded"] > 0:
            way, moved = "whole prefix (arena)", f"{w['loaded'] * cell / 2**20:.0f} MiB"
        else:
            got = [int(h.item()) for h, e in w["counts"] if e.query()]
            way, moved = "picks", "not counted yet"
            if got:
                moved = f"{'' if len(got) >= L else '~'}{sum(got) / len(got) * L * cell / 2**20:.0f} MiB ({sum(got) // len(got)} cells a layer, {len(got)} of {L} counted)"
        logger.info("%s WAY rows=%d prefix=%d way=%s moved=%s | by the costs measured here, a layer: picks %.2f ms, whole prefix %.2f ms%s | %s%s", ARENA_MARK, rows, prefix, way,
                    moved, WAY_COSTS.picks_ms(rows, prefix + rows), WAY_COSTS.load_ms(prefix), f" | {w['why']}" if w.get("why") else "", WAY_COSTS.text(),
                    f" | wide: {WIDE_WAYS.text(prefix + rows, rows)}" if _STAGE.get("arena_roll") and rows >= ROLL_WIDE_ROWS else "")
    except Exception as exc:  # noqa: BLE001 -- a log line never ends a pass
        logger.debug("%s WAY not said: %s", ARENA_MARK, exc)


def _arena_refuse(why: str, detail: str = "") -> int:
    _STAGE["arena_cap"] = 0
    _STAGE["arena_credit"] = 0
    _STAGE["arena_why"] = why
    if _WAY:
        _WAY["why"] = why
    # an idle arena the coming pass will not use goes back now: it would hold its prompt's cells through a pass that did not book them (the next admitted pass
    # of that prompt loads them again, once, from the host copy)
    with _HOLD_LOCK:
        idle = [h for h in _HOLD.values() if h.arena and h.k is not None and not h.in_use]
    for h in idle:
        if h.roll:
            _STAGE["priced_credit"] = 0            # the pair this pass makes is paid by the place that goes back here (:func:`_held_credit`), nobody's room was freed behind its price
        _free(h, f"arena not admitted for the coming pass ({why})", midprompt=False)
    _ASTAT["refused"][why] = int(_ASTAT["refused"].get(why, 0)) + 1
    _log_rl("arena-refused:" + why, logging.INFO, "%s not admitted for the coming pass: %s%s -- the pass stages from the host copy as before | refused by reason %s",
            ARENA_MARK, why, (" (" + detail + ")") if detail else "", dict(_ASTAT["refused"]))
    return 0


def arena_admit(rows: int, left_bytes: int, classic_bytes: int, pf2b: bool = False, soft_bytes: int = 0) -> int:
    """CHUNK-FIT, once it decided the width ``rows`` of the coming pass: whether that pass keeps its prompt in the arena. ``left_bytes`` = the room the decided
    width leaves above the plan line (avail - its need - the plan line: the swap book's rule), ``classic_bytes`` = the classic staging that need holds for the pass
    (``_kv_staging(rows)``; the arena replaces it for the prompt). Returns the EXTRA bytes to book (0 = not admitted, or a live arena pays them): the arena of the
    pass's ONE request -- L x its end length x K + V cell bytes -- less the classic staging, admitted when it fits in ``left_bytes`` + ``soft_bytes`` (what may be
    taken below the plan line: a target, not a gate at runtime; ``left_bytes`` < 0 = the pass itself lies below it). An arena that needs nothing
    more than the pass is never refused for room (device 23.12.: 0 MiB more, refused because the pass lay below the line)."""
    _STAGE["arena_cap"] = 0
    _STAGE["arena_credit"] = 0
    if not arena_on():
        return _arena_refuse("switch-off")
    L, cell = int(_STAGE.get("arena_layers", 0)), staging_cell_bytes()
    if L <= 0 or cell <= 0:
        return _arena_refuse("not-streamed")
    if not _STAGE.get("arena_backend"):
        return _arena_refuse("backend", "the boot's attention backend does not read the arena")
    roll = bool(_STAGE.get("arena_roll"))
    if roll and not roll_on():
        return _arena_refuse("roll-off", "FLLIPER_FORMHP_KVS_ROLL=0")
    if pf2b:
        return _arena_refuse("pf2b", "a PF2b stage pass keeps its own path")
    reqs = [tuple(int(v) for v in r) for r in (_STAGE.get("reqs") or ())]
    if not reqs:
        return _arena_refuse("requests", "no request forecast")
    # nemochonk-1222: the arena holds the pass's LONGEST prompt, every other request stages
    # the classic way -- device: a 1-token HEALTH_CHECK seated beside kalt59-2's first chunk refused the arena for the whole prompt
    own = max(range(len(reqs)), key=lambda i: reqs[i][0] + reqs[i][1])
    prefix, rows_left = reqs[own]
    others = [r for i, r in enumerate(reqs) if i != own]
    end = prefix + rows_left
    if end <= 0:
        return _arena_refuse("empty")
    _WAY.clear()
    _WAY.update(prefix=prefix, rows=min(int(rows), rows_left), loaded=0, counts=[], why="")
    if end > arena_max_cells() and not roll:                                     # one rolling place is the classic pair's size: no limit of its own
        return _arena_refuse("too-long", f"end {end} cells > FLLIPER_FORMHP_KVS_ARENA_MAX_CELLS {arena_max_cells()}: the long prefixes keep the staging")
    short = arena_short_turn(prefix, rows_left, int(rows))
    if short:
        return _arena_refuse("short-turn", short)
    if roll:
        L = 1
    credit = _arena_credit(end, int(rows))
    need = 0 if credit else arena_bytes(end, L)
    # the classic staging the pass's price holds is the LONGEST request's; with the arena the classic pair serves the others only (their own capacity and
    # scratch, the classic rule -- 0 when none of them stages, as staging_need_bytes says)
    classic_rest = top = 0
    if others and (_STAGE.get("all") or any(p > 0 for p, _ in others)):
        top = max(capacity_cells(p + r, r) for p, r in others)
        classic_rest = staging_bytes(top) + max(_seq_price_persist(p, r, int(rows), credit=True) for p, r in others)
    extra = max(0, need - max(0, int(classic_bytes)) + classic_rest)
    replaced: List[StageHolder] = []
    if roll and not others:
        # the staged pair an earlier pass of this prompt left (that pass was narrow, or had no room for a place beside its width): the place takes its room, two of them are not held. Its bytes
        # are off ``left_bytes`` already
        with _HOLD_LOCK:
            replaced = [h for h in _HOLD.values() if not h.arena and h.k is not None and not h.in_use]
        extra = max(0, extra - sum(h.nbytes() for h in replaced))
    if extra > 0 and extra > int(left_bytes) + max(0, int(soft_bytes)):
        return _arena_refuse("room", f"the arena needs {extra / 2**20:.0f} MiB more than the pass, {int(left_bytes) / 2**20:.0f} MiB are left above the plan line and "
                                     f"{max(0, int(soft_bytes)) / 2**20:.0f} below it at {int(rows)} rows (end {end} cells x {L} layers)")
    _STAGE["arena_cap"] = int(end)
    _STAGE["arena_credit"] = int(credit)
    _STAGE["arena_why"] = ""
    for h in replaced:
        _free(h, "the prompt goes on in the rolling arena", midprompt=False)
    if replaced:
        _STAGE["priced_credit"] = 0             # nobody is left whose capacity could pay a staged pair
    if others:
        # nemochonk-1222: the pair of the OTHER requests is made for THEIR capacity, the one ``classic_rest`` books. ``note_priced`` left the whole pass's here,
        # the arena prompt's: a one-token request beside a 150k prompt on its arena would have made 78 MiB of it, in no booking
        _STAGE["priced_cap"] = int(top)
    if credit:
        _WAY.clear()                                                             # a later pass of a prompt on its arena
    _ASTAT["admitted"] += 1
    _log_rl("arena-admitted", logging.INFO, "%s admitted: end %d cells x %d layers = %.1f MiB K+V (%s), booked %.1f MiB beside the pass of %d rows (the classic staging "
            "%.1f MiB it replaces, %.1f MiB of it kept for %d other request(s); %.0f MiB were left above the plan line) | admitted=%d", ARENA_MARK, end, L,
            arena_bytes(end, L) / 2**20, "a live arena holds it" if credit else "made at the prompt's first chunk", extra / 2**20, int(rows),
            max(0, int(classic_bytes)) / 2**20, classic_rest / 2**20, len(others), max(0, int(left_bytes)) / 2**20, int(_ASTAT["admitted"]))
    return int(extra)


def arena_in_pool_bytes() -> int:
    """The bytes of the prompts' arenas that lie in the kept pass pool: booked for their prompt (:func:`arena_admit`), beside what its passes are booked with."""
    with _HOLD_LOCK:
        return sum(int(h.nbytes()) for h in _HOLD.values() if h.arena and h.k is not None and h.in_pool)


def arena_none() -> None:
    """The coming pass goes without a decision (FORMHP-SHORT-REST): nothing is booked for an arena. A decision whose pass never launched leaves its admission standing (only a pass that ends takes it away), and this one could make
    an arena of up to that many cells by it: 620 MiB at 100 000 tokens of the 422B, 1.6 GiB at the longest. Said where a decision would begin with the same (:func:`arena_admit`)."""
    _STAGE["arena_cap"] = 0
    _STAGE["arena_credit"] = 0


def arena_admitted() -> int:
    """The cells the coming pass's prompt may hold in its place on the card (:func:`arena_admit`); 0 = it stages the classic way."""
    return int(_STAGE.get("arena_cap", 0))


def _arena_fallback(why: str, detail: str = "") -> None:
    _ASTAT["fallbacks"][why] = int(_ASTAT["fallbacks"].get(why, 0)) + 1
    _log_rl("arena-fb:" + why, logging.INFO, "%s not used for this call: %s%s -- the classic staging serves it | fallbacks by reason %s", ARENA_MARK, why,
            (" (" + detail + ")") if detail else "", dict(_ASTAT["fallbacks"]))


class ArenaUse:
    """ONE layer's use of the prompt arena in one pass (built by :func:`arena_for` before the layer's store). ``write`` = the pool writer's sink: the chunk's packed
    K / V cells into the arena rows of their positions. ``stage`` = the attention's K / V: the arena's rows [0, n) of this layer (the cached prefix the prompt did
    not write is loaded first, once) and the picks UNCHANGED (positions). ``release`` ends the lease. A failed write leaves the use broken: ``stage`` returns None
    and the classic staging serves the call."""

    __slots__ = ("lease", "h", "li", "ls", "sp", "rid", "p0", "m", "end", "written", "broken", "served", "b", "r0", "place", "how")

    def __init__(self, lease, li: int, ls, sp, rid, p0: int, m: int, end: int, b: int = 0, r0: int = 0):
        self.lease, self.h = lease, lease.holder
        self.li, self.ls, self.sp, self.rid = int(li), ls, sp, rid
        self.place = 0 if lease.holder.roll else self.li       # which of the holder's layers is this one's (the rolling arena has one)
        self.p0, self.m, self.end = int(p0), int(m), int(end)
        #: nemochonk-1222: the owner request's index in the pass and its first row among the pass's rows (the store hands every request's cells)
        self.b, self.r0 = int(b), int(r0)
        self.written = False
        self.broken = False
        self.served = False
        self.how = "own"                                       # where :meth:`stage` found the cells before the chunk: "own" (a range / pass before laid them), "ahead", "load"

    def _rows(self, buf, a: int, b: int):
        base = self.place * int(self.h.cap)
        return buf[base + int(a): base + int(b)]

    def write(self, loc, kb, vb) -> None:
        """The streamed pool's writer (``set_kv_buffer``) hands the chunk's packed cells (``kb`` / ``vb`` [m, row_bytes] uint8, the bytes it appends to the host
        copy) -- into rows [p0, p0 + m) of this layer."""
        try:
            n = int(kb.shape[0])
            if n < self.r0 + self.m or int(kb.shape[-1]) != int(self.h.row_bytes):
                raise ValueError(f"the writer handed {n} rows of {int(kb.shape[-1])} B, the owner's chunk is rows [{self.r0}, {self.r0 + self.m}) of "
                                 f"{int(self.h.row_bytes)} B")
            m, r0 = self.m, self.r0
            self._rows(self.h.k, self.p0, self.p0 + m).copy_(kb.reshape(n, -1)[r0:r0 + m])
            self._rows(self.h.v, self.p0, self.p0 + m).copy_(vb.reshape(n, -1)[r0:r0 + m])
            self.written = True
        except Exception as exc:  # noqa: BLE001 -- the classic staging serves this call
            self.broken = True
            _arena_fallback("write", f"{type(exc).__name__}: {exc}")

    def stage(self, sel, slots, n: int):
        """-> (K, V, picks, release) as the classic ``stage`` returns them, or None (the classic staging serves the call)."""
        import torch

        if self.broken or not self.written:
            _arena_fallback("not-written" if not self.broken else "broken")
            return None
        if int(n) != self.p0 + self.m:
            _arena_fallback("length", f"n {int(n)} != prefix {self.p0} + rows {self.m}")
            return None
        h, li = self.h, self.place
        self.how = "ahead" if h.load_ev is not None else "own"
        _pfline.step("cells0")
        h.join()
        v0 = int(h.valid[li])
        if v0 < self.p0:
            self.how = "load"
            # the cells before the chunk that this arena does not hold yet (the prompt's cached prefix, or an owner change): ONCE from the host copy
            t0, ev = time.perf_counter(), compact_events(h.k)
            ev_record(ev, 0)
            idx = slots[v0:self.p0].to("cpu" if not self.ls.arena_k.is_cuda else self.ls.arena_k.device)
            self.ls.gather_rows(idx, "k", out=self._rows(h.k, v0, self.p0))
            self.ls.gather_rows(idx, "v", out=self._rows(h.v, v0, self.p0))
            ev_record(ev, 1)
            _ASTAT["prefix_cells"] += self.p0 - v0
            note_arena_load(self.p0 - v0, (time.perf_counter() - t0) * 1e3, ev)
        _pfline.step("cells1")
        if int(self.lease.new_bytes) > 0:
            # the pass that made the arena: CHUNK-FIT's ``_collect`` takes it out of the measured peak like any staging (it is booked as the arena)
            note_arena_made(int(self.lease.new_bytes))
        # rows [0, p0) hold the sequence's cells now and [p0, p0 + m) this chunk's: valid up to its end -- never beyond (a re-prefilled request may write other
        # cells behind it than the arena held)
        h.valid[li] = self.p0 + self.m
        sp = self.sp
        shape = (int(n), int(sp.head_num), -1)
        k = self._rows(h.k, 0, n).view(sp.store_dtype).reshape(shape)
        v = self._rows(h.v, 0, n).view(sp.store_dtype).reshape(shape)
        if sp.store_dtype != sp.dtype:
            k, v = k.view(sp.dtype), v.view(sp.dtype)
        prev = h.owners.get(self.rid)
        h.owners[self.rid] = (self.end, max(int(n), prev[1] if prev else 0))
        _ASTAT["uses"] += 1
        self.served = True
        return k, v, sel.to(torch.int32).contiguous(), self.release

    def stored(self) -> None:
        """A prompt's first rows attend on their own K / V (nothing is staged for them): what the writer laid into the place stands for the range and the passes that come behind."""
        h, li = self.h, self.place
        if self.broken or not self.written or int(h.valid[li]) < self.p0:
            return
        if int(self.lease.new_bytes) > 0:
            note_arena_made(int(self.lease.new_bytes))
        h.valid[li] = self.p0 + self.m
        prev = h.owners.get(self.rid)
        h.owners[self.rid] = (self.end, max(self.p0 + self.m, prev[1] if prev else 0))
        self.served = True

    def pages(self, row, page: int) -> None:
        """At the first QSA layer of a pass, its first range: ask where the cells before the pass lie (``row`` = the page table's row of the prompt), for the loads ahead of this pass."""
        if self.h.roll and self.li == 0 and self.p0 > 0 and roll_ahead_on() and _range_here()[0]:
            self.h.heads = PageHeads(_pass_no(), row[:self.p0], page)

    def onward(self, streams, wait=None, ids: Optional[Mapping[int, int]] = None) -> bool:
        """This layer's attention is launched. Was it the pass's last one here (the last range, or a pass in one piece), the place is free for the pass's next QSA layer: its prefix comes now
        (:meth:`ahead`). ``ids`` = the layers' ids in the model, as far as the backend has seen them: what ``wait`` (the pool's) asks for; a layer not seen yet is not loaded ahead."""
        nxt = self.li + 1
        if not self.h.roll or not _range_here()[1] or nxt >= len(streams):
            return False
        if not self.served or self.h.k is None:
            return _not_ahead("unserved")
        if wait is not None and (ids is None or nxt not in ids):
            return _not_ahead("layer_unknown")
        try:
            return self.ahead(streams[nxt], nxt, None if wait is None else (lambda: wait(ids[nxt])))
        except Exception as exc:  # noqa: BLE001 -- the layer brings its prefix itself
            _arena_fallback("ahead", f"{type(exc).__name__}: {str(exc)[:160]}")
            return _not_ahead("error")

    def ahead(self, ls, li: int, wait=None) -> bool:
        """The cells before the pass of QSA layer ``li`` (its stream ``ls``) into the place now, by the copy engine, on the loads' own stream -- behind everything launched so far (this layer's
        attention reads the place; the cells of the passes before were written to the host copy by it), before that layer's own attention (:meth:`stage` joins it). ``wait`` = the pool's word that a
        load-back of that layer from the hierarchical cache has landed, asked on the same stream. A prefix in few pieces comes by the copy engine, any other by :func:`ahead_gather_on`'s kernel. False = not
        ahead: switched off, nothing to bring."""
        h, heads = self.h, self.h.heads
        if not roll_ahead_on() or heads is None or heads.no != _pass_no() or h.main is None:
            return self.p0 > 0 and _not_ahead("switch" if not roll_ahead_on() else "not_asked" if heads is None or heads.no != _pass_no() else "no_stream")
        runs, cells = heads.runs(), heads.n
        by_kernel = not runs or len(runs) > ROLL_MAX_RUNS
        if by_kernel and not ahead_gather_on():
            why = "not_yet" if runs is None else "pieces"
            _ASTAT[why] = int(_ASTAT.get(why, 0)) + 1
            return _not_ahead("not_yet" if runs is None else "pieces" if runs else "torn_page", len(runs or ()))
        _ATT["ld_pieces"] = max(int(_ATT.get("ld_pieces", 0)), len(runs or ()))
        import torch

        t0 = time.perf_counter()
        side = _side_stream(h.k.device)
        here, done = torch.cuda.Event(), torch.cuda.Event()
        here.record(h.main)
        h.join()
        h.roll_layer, h.valid = int(li), [0]              # what the place held is gone from here on, whatever becomes of the copy
        ev = compact_events(h.k)
        try:
            with torch.cuda.stream(side):
                side.wait_event(here)
                if callable(wait):
                    wait()
                ev_record(ev, 0)
                if by_kernel:
                    for half, place in (("k", h.k), ("v", h.v)):
                        ls.gather_rows(heads.rows, half, count_bytes=False, out=place[:cells], beside=AHEAD_BLOCKS)      # (the bytes are booked below)
                else:
                    for a, row, k in runs:
                        _copy_rows(ls, "k", h.k, a, row, k, side)
                        _copy_rows(ls, "v", h.v, a, row, k, side)
                ev_record(ev, 1)
        finally:
            done.record(side)                              # also behind half a copy: nobody writes these rows beside it
            h.load_ev = done
        h.valid = [int(cells)]
        _ASTAT["ahead"] = int(_ASTAT.get("ahead", 0)) + 1
        _ATT["ld_ahead"] = int(_ATT.get("ld_ahead", 0)) + 1
        _ATT["ld_gather"] = int(_ATT.get("ld_gather", 0)) + int(by_kernel)
        _ASTAT["prefix_cells"] += int(cells)
        _STAGE["bytes_total"] += int(cells) * staging_cell_bytes()
        note_arena_load(int(cells), (time.perf_counter() - t0) * 1e3, ev)
        return True

    def release(self) -> None:
        self.lease.release()
        if _ARENA_OFF and not self.h.in_use:
            _free(self.h, "the arena is off", midprompt=False)      # nobody reads it any more: the staging of the pass's further layers takes its room


def _request_of(forward_batch, b: int, rid) -> Any:
    """The request whose cells are the pass's ``b``-th (None: the pass does not say)."""
    reqs = getattr(forward_batch, "reqs", None)
    r = reqs[b] if reqs is not None and len(reqs) > b else None
    return r if r is not None and getattr(r, "rid", None) == rid else None


def _weak(x) -> Any:
    try:
        return None if x is None else weakref.ref(x)
    except TypeError:                                          # a stand-in that takes none: its id alone, as before
        return None


def arena_for(forward_batch, ls, sp, bounds, n_ctx, end_lens, rids) -> Optional[ArenaUse]:
    """The backend (``sparse_mqa_backend._streamed``), once per layer and eager pass: the arena use of this layer when the decided pass was admitted (``arena_admit``)
    and runs ONE request whose end length the admission covers; else None (named). Acquires the arena (made / grown at the request's end length, or the live one
    re-used) and, for a new owner, forgets what the arena held (its rows are another prompt's)."""
    import torch

    cap_ok = int(_STAGE.get("arena_cap", 0))
    if cap_ok <= 0:
        return None
    try:
        nreq = len(bounds) - 1
        if nreq < 1 or end_lens is None or len(end_lens) < nreq:
            _arena_fallback("requests", f"{nreq} requests, end lengths {None if end_lens is None else len(end_lens)}")
            return None
        # nemochonk-1222: the pass's LONGEST prompt owns the arena (the admission priced that one); the others stage the classic way
        b = max(range(nreq), key=lambda i: int(end_lens[i] or 0))
        m = int(bounds[b + 1]) - int(bounds[b])
        n = int(n_ctx[b])
        p0 = n - m
        end = int(end_lens[b] or 0)
        rid = rids[b] if rids is not None and len(rids) > b else None
        L = int(_STAGE.get("arena_layers", 0))
        roll = bool(_STAGE.get("arena_roll"))
        li = int(getattr(ls, "layer", -1))
        if roll and end != cap_ok:
            _arena_fallback("other-request", f"end {end} cells, the arena is the prompt's of {cap_ok}")
            return None
        if rid is None or end <= 0 or m <= 0 or p0 < 0 or n > end:
            _arena_fallback("inputs", f"rid={rid} end={end} rows={m} n={n}")
            return None
        if end > cap_ok:
            _arena_fallback("unbooked", f"end {end} cells > the admitted {cap_ok}")
            return None
        if not 0 <= li < L:
            _arena_fallback("layer", f"layer stream {li} of {L}")
            return None
        if roll:
            L = 1
        if _capturing_now():
            _arena_fallback("capturing")
            return None
        if _thread_wavefront():
            _arena_fallback("thread-wavefront")
            return None
        if int(getattr(_TLS_SCOPE, "depth", 0)) <= 0:
            _arena_fallback("no-pass-scope")
            return None
        dev = ls.arena_k.device
        rb = int(ls.row_bytes)
        dkey = _dev_key(dev)
        key = (dkey[0], dkey[1], threading.get_ident(), "arena")
        stream = _cur_stream(dev)
        with _HOLD_LOCK:
            h = _HOLD.get(key)
            if h is None:
                h = _HOLD[key] = StageHolder(key, layers=L, arena=True)
            if h.in_use:
                busy = True
            else:
                busy = False
                h.in_use = True
        if busy:
            _arena_fallback("busy")
            return None
        try:
            new_bytes = 0
            reason = None
            if h.k is None:
                reason = "first" if int(_ASTAT.get("allocs", 0)) == 0 else "new-prompt"
            elif int(h.layers) != L or int(h.row_bytes) != rb:
                reason = "geometry"
            elif int(h.stream) != stream:
                reason = "stream"
            elif int(h.cap) < end:
                reason = "longer-prompt"
            if reason is not None:
                if int(_STAGE.get("arena_credit", 0)) > 0:
                    logger.error("%s UNBOOKED: made (reason=%s) although the pass was admitted with a live arena credited -- this %.1f MiB are not in the booking",
                                 ARENA_MARK, reason, arena_bytes(end, L) / 2**20)
                h.join()
                with _HOLD_LOCK:   # the old buffers FIRST
                    h.k = h.v = None
                    h.cap = 0
                from flliper.srt import formhp_oom_retry as _oomr   # §78

                try:
                    h.k = _oomr.alloc(lambda: torch.empty((L * end, rb), dtype=torch.uint8, device=dev), L * end * rb, "kvstream.arena.k", dev)
                    h.v = _oomr.alloc(lambda: torch.empty((L * end, rb), dtype=torch.uint8, device=dev), L * end * rb, "kvstream.arena.v", dev)
                except Exception as exc:  # noqa: BLE001 -- the classic staging serves the prompt, named
                    h.k = h.v = None
                    with _HOLD_LOCK:
                        h.in_use = False
                    _arena_fallback("alloc-failed", f"{type(exc).__name__}: {str(exc)[:120]}")
                    return None
                h.cap, h.row_bytes, h.stream, h.layers, h.in_pool = end, rb, stream, L, bool(_routes_here())
                h.valid = [0] * L
                h.arena_rid = h.arena_req = None
                h.roll, h.roll_layer, h.heads = roll, -1, None
                h.main = _main_stream(dev)
                h.allocs += 1
                _ASTAT["allocs"] = int(_ASTAT.get("allocs", 0)) + 1
                new_bytes = h.nbytes()
                _log_rl("arena-made:" + reason, logging.INFO, "%s made: reason=%s cap_cells=%d x %d layers = %.1f MiB K+V in_pool=%d (the prompt's cells stay on the card "
                        "until its last chunk; FLLIPER_FORMHP_KVS_ARENA=0 = the per-chunk staging)", ARENA_MARK, reason, end, L, new_bytes / 2**20, int(h.in_pool))
            who = _request_of(forward_batch, b, rid)
            if h.arena_rid != rid or (who is not None and (h.arena_req is None or h.arena_req() is not who)):
                if h.arena_rid is not None:
                    _ASTAT["owner_changes"] += 1
                    h.owners.pop(h.arena_rid, None)
                h.join()
                h.arena_rid, h.arena_req = rid, _weak(who)
                h.valid = [0] * L
                h.roll_layer, h.heads = -1, None
            if roll and h.roll_layer != li:
                h.join()
                h.roll_layer, h.valid = li, [0]
            lease = StageLease(h, new_bytes, reason)
        except BaseException:
            with _HOLD_LOCK:
                h.in_use = False
            raise
        return ArenaUse(lease, li, ls, sp, rid, p0, m, end, b=b, r0=int(bounds[b]) - int(bounds[0]))
    except Exception as exc:  # noqa: BLE001 -- the classic staging serves the call
        _arena_fallback("error", f"{type(exc).__name__}: {exc}")
        return None


#: the boot self-test compares the attention on the arena with the classic staging once, at a call of at most this many cells (the classic buffer it makes for the
#: comparison is then at most ARENA_SELFTEST_MAX_CELLS x K + V cell bytes, ~4.4 MiB, outside the pass's booking: once a process)
ARENA_SELFTEST_MAX_CELLS = 8192
_ARENA_OFF: Dict[str, str] = {}


#: qwen-vorlauf-1223: the rolling arena is judged once for every way its cells come (``ArenaUse.how``), at a call of at most this many cells (72k: 73 MiB beside it, once each)
ROLL_SELFTEST_MAX_CELLS = 73728


def arena_selftest_due(n: int, how: str = "") -> bool:
    """The attention of the first arena call of at most ARENA_SELFTEST_MAX_CELLS cells is computed twice (arena, classic staging) and judged (``arena_selftest_judge``). ``how``: the rolling
    arena's, once for each way the cells before the chunk came."""
    if how:
        return not _ARENA_OFF and how not in _ASTAT.get("judged", {}) and 0 < int(n) <= ROLL_SELFTEST_MAX_CELLS
    return _ASTAT.get("selftest") == "pending" and 0 < int(n) <= ARENA_SELFTEST_MAX_CELLS


@contextlib.contextmanager
def arena_selftest_scope(rows: int, cells_per_row: int, n: int):
    """The self-test's classic staging beside the arena, once a boot: at the distributor before it allocates, and in the price its pass is held against. Gives
    False when the distributor has no room for it now: the test stays due for a later call."""
    b = staging_bytes(min(int(n), int(rows) * int(cells_per_row))) + compact_scratch_bytes(int(rows) * int(cells_per_row), 4, int(n))
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        cm = _fvl.scope("prompt arena selftest (the classic staging beside it)", b / float(1 << 20))
        cm.__enter__()
    except Exception as exc:  # noqa: BLE001 -- refused by name
        logger.info("%s SELFTEST later: %s", ARENA_MARK, exc)
        yield False
        return
    note_priced_arena(b)
    try:
        yield True
    finally:
        cm.__exit__(None, None, None)


def arena_selftest_judge(got, ref, n: int, layer: int, how: str = "") -> bool:
    """The ONE tolerance contract (layers/formhp_tolerance.tol_pair) between the attention on the arena (``got``) and on the classic staging (``ref``, the reference),
    with the share of bit-equal values named. The arena holds the same int8 cells as the classic pair, so the expectation is every value bit-equal. A violation turns
    the arena off for the process (named; FLLIPER_FORMHP_KVS_ARENA=0 is the switch) -- the caller then serves this call with ``ref``. True = passed."""
    from flliper.srt.layers.formhp_tolerance import tol_pair

    ok, why, worst = tol_pair(ref, got)
    a, b = got.float(), ref.float()
    same = int(((a == b) | (torch_isnan(a) & torch_isnan(b))).sum())
    total = int(a.numel())
    if how:
        _ASTAT.setdefault("judged", {})[how] = "OK" if ok else "FAILED"
    if not ok:
        _ASTAT["selftest"] = "FAILED"
        _ARENA_OFF["why"] = f"selftest: {why}"
        _STAGE["arena_cap"] = 0                                # qwen-vorlauf-1223: the pass's further layers too, not only the passes behind (they went on reading the arena)
        logger.error("%s SELFTEST FAILED layer=%d n=%d: the attention on the arena against the classic staging: %s (%d of %d values bit-equal) -- the arena is OFF "
                     "for this process, the classic staging serves every prompt", ARENA_MARK, int(layer), int(n), why, same, total)
        return False
    _ASTAT["selftest"] = "OK"
    logger.info("%s SELFTEST OK layer=%d n=%d%s: the attention on the arena against the classic staging -- %d of %d values bit-equal (worst deviation %.2e; the "
                "tolerance contract of layers/formhp_tolerance)", ARENA_MARK, int(layer), int(n), f" prefix={how}" if how else "", same, total, float(worst))
    return True


def torch_isnan(t):
    import torch

    return torch.isnan(t)


def take_arena_stats() -> Dict[str, Any]:
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in _ASTAT.items()}


def reset_arena_for_tests() -> None:
    _ARENA_OFF.clear()
    _ASTAT.update(admitted=0, refused={}, uses=0, prefix_cells=0, owner_changes=0, fallbacks={}, selftest="pending", allocs=0, judged={}, ahead=0, not_yet=0, pieces=0)
    _STAGE["arena_cap"] = 0
    _STAGE["arena_credit"] = 0
    _STAGE["arena_why"] = ""
    _STAGE["all"] = False
    WAY_COSTS.__init__()
    WIDE_WAYS.t.clear()
    _WAY.clear()


#: formhp-attnstage-1103 (instrument, decision-free): what the staged extend (``QwenSparseAttnBackend._forward_streamed_prefix_extend``) costs per pass -- host ms
#: and CARD ms (CUDA events, resolved at the take, never waited for) of the K/V staging (``gather_rows``) vs the sparse kernel launch, the calls, the longest
#: sequence staged (cells) and the staged bytes. The boot 230ap2 (02:22) showed the attention break at ~25 ms per call for a ~525k prefix and ~6 ms at ~130k:
#: whole-prefix staging over the uplink (seq x 1 KiB per layer), not metadata. ``take_attn_stage`` is read by FORMHP-PREFILLCLOCK rank 0.
#: formhp-attncompact-always-1103: ``n_sum`` = the sequence cells of every call, ``n_full`` = those of the calls staged WHOLE (their uplink cells; a compact call's are
#: its device count, ``cmp_cnt``).
#: formhp-p1instr-1103 (1-I): the compact calls split by the lane count L = m x cells_per_row against the sequence's n cells: ``_ge`` = L >= n (a big chunk: the buffer is the
#: whole sequence), ``_lt`` = L < n (a short turn: the buffer is L cells). Per set the calls, the sequence cells, (count buffer, event, n) of every call and the (start, end)
#: events around ``compact_cells`` -- U/n (unique cells over n) and the compaction's card ms, each read only from events that completed (an undercount, never an overcount).
_ATT: Dict[str, Any] = {"calls": 0, "stage_h": 0.0, "launch_h": 0.0, "n_max": 0, "m_sum": 0, "bytes": 0, "ev": [], "cmp_calls": 0, "cmp_n": 0, "cmp_buf": 0, "cmp_cnt": [], "elig": 0,
                        "n_sum": 0, "n_full": 0,
                        "cmp_ge": 0, "cmp_lt": 0, "n_ge": 0, "n_lt": 0, "cnt_ge": [], "cnt_lt": [], "cev_ge": [], "cev_lt": [], "scratch_max": 0,
                        "ld_calls": 0, "ld_cells": 0, "ld_h": 0.0, "ld_ev": []}   # nemochonk-1222: the arena's loads of a cached prefix (layers, cells, host ms, events)
#: formhp-pdcurve-1103: the last emitted take's longest staged sequence (cells) and its staging card ms -- read once by
#: formhp_pdconc.note_prefill_round (same round: FORMHP-PREFILLCLOCK takes the stage before ``end_window``); empty = no take since
ATT_LAST: Dict[str, float] = {}
#: review F4: at most this many timing-event triples / pinned count buffers are held between two takes (a round has ~layers x sequences of them).
_ATT_CAP = 4096


def attn_events(q):
    """Three timing events for one staged sequence, or None when CUDA is not usable here (a CPU test, a fake device): an instrument never breaks the pass."""
    try:
        import torch

        if getattr(q, "is_cuda", False) and torch.cuda.is_available():
            return tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
    except Exception:  # noqa: BLE001
        pass
    return None


def ev_record(ev, i: int) -> None:
    """Record event ``i`` of ``ev`` on the current stream; never raises, never waits."""
    if ev is None:
        return
    try:
        ev[i].record()
    except Exception:  # noqa: BLE001
        pass


def note_attn_stage(n: int, m: int, nbytes: int, stage_h_ms: float, launch_h_ms: float, ev=None, eligible: Optional[bool] = None,
                    compacted: bool = False) -> None:
    """One staged sequence of the extend: ``n`` cells staged for ``m`` query rows, ``nbytes`` staged, host ms of the staging / of the kernel launch, and the
    (e0, e1, e2) CUDA events around them (None on CPU). Counts the call ELIGIBLE for compaction -- review F3: the FEATURE-EFFECT verdict may only rest on those
    calls. ``eligible``: the backend's own word (``stage_plan`` let it compact); None = the rule of ``staged_cells`` (width known, switch on) -- since
    formhp-attncompact-always-1103 without the old ``2 m c <= n`` gate (that gate made every 182-row call at a 406k prefix ineligible)."""
    _ATT["calls"] += 1
    if eligible is None:
        eligible = int(_STAGE["topk_cells"]) > 0 and compact_on() and int(n) > 0
    if eligible:
        _ATT["elig"] += 1
    _ATT["n_sum"] += int(n)
    if not compacted:
        _ATT["n_full"] += int(n)
    _ATT["stage_h"] += float(stage_h_ms)
    _ATT["launch_h"] += float(launch_h_ms)
    _ATT["n_max"] = max(int(_ATT["n_max"]), int(n))
    _ATT["m_sum"] += int(m)
    _ATT["bytes"] += int(nbytes)
    if ev is not None and len(_ATT["ev"]) < _ATT_CAP:  # review F4: bounded between takes (the take runs only under PREFILLCLOCK with T > max_rows)
        _ATT["ev"].append(ev)


def _not_ahead(why: str, pieces: int = 0) -> bool:
    """The next layer's prefix does not come ahead of its attention but with it, and the card waits for it: why, how often, and in how many pieces it lies in the host copy (the pass's line,
    ``arena_ahead_off=pieces:11 arena_pieces=812``). A prompt of 524 915 tokens on 5ef74690f2: none of its 32 passes with a prefix had one ahead, 5.1 s of 72 went into the loads, and no line said why."""
    off = _ATT.setdefault("ld_off", {})
    off[why] = off.get(why, 0) + 1
    _ATT["ld_pieces"] = max(int(_ATT.get("ld_pieces", 0)), int(pieces))
    return False


def note_arena_load(cells: int, host_ms: float, ev=None) -> None:
    """nemochonk-1222: one layer's load of ``cells`` cached cells into the prompt arena, ``ev`` = the (start, end) events around it."""
    if _WAY:
        _WAY["loaded"] += int(cells)
    _ATT["ld_calls"] += 1
    _ATT["ld_cells"] += int(cells)
    _ATT["ld_h"] += float(host_ms)
    if ev is not None and len(_ATT["ld_ev"]) < _ATT_CAP:
        _ATT["ld_ev"].append((ev, int(cells)))


def _note_wide_way(a: Mapping[str, Any]) -> None:
    """A wide pass of ONE prompt that went one way in all its layers: what its attention has waited for the cells, as :data:`WIDE_WAYS` keeps it. Its events must have come through, all of them or -- a
    pass has more calls than are kept -- the kept ones, then by their share."""
    L, calls = int(_STAGE.get("arena_layers", 0)), int(a["calls"])
    if not _STAGE.get("arena_roll") or L <= 0 or calls < L or len(_STAGE.get("reqs") or ()) != 1:
        return
    rows, picks = int(a["m_sum"]) // L, int(a["cmp_calls"])
    if rows < ROLL_WIDE_ROWS or not (picks == calls or (picks == 0 and int(a["ld_calls"]) >= L)):       # (neither: a prompt's first pass on its own cells)
        return
    ms = 0.0
    try:
        for e0, e1, _e2 in a["ev"]:
            if not e1.query():
                return
            ms += float(e0.elapsed_time(e1))
    except Exception:  # noqa: BLE001 -- an instrument
        return
    if a["ev"]:
        WIDE_WAYS.note("picks" if picks else "whole", int(a["n_max"]), rows, ms * calls / len(a["ev"]))


def _learn_ways(a: Mapping[str, Any]) -> str:
    """The round's staging as :data:`WAY_COSTS` learns it, a layer; `` arena_load=host/card/layers arena_load_mib=..`` when an arena loaded a prefix."""
    txt = ""
    if a["ld_calls"]:
        ms = cells = done = 0
        for (e0, e1), c in a["ld_ev"]:
            try:
                if e1.query():
                    ms, cells, done = ms + float(e0.elapsed_time(e1)), cells + c, done + 1
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        k = int(a["ld_calls"])
        WAY_COSTS.note_load(cells / done if done else a["ld_cells"] / k, ms / done if done else -1.0, a["ld_h"] / k)
        txt = f"arena_load={a['ld_h']:.1f}/{f'{ms:.1f}' if done else '-'}/{k} arena_load_mib={int(a['ld_cells']) * staging_cell_bytes() >> 20} arena_ahead={int(a.get('ld_ahead', 0))}/{k}"
        if a.get("ld_off"):
            txt += " arena_ahead_off=" + ",".join(f"{w}:{n}" for w, n in sorted(a["ld_off"].items()))
        txt += f" arena_pieces={int(a['ld_pieces'])}" if a.get("ld_pieces") else ""
        txt += f" arena_ahead_gather={int(a['ld_gather'])}" if a.get("ld_gather") else ""
        again = sys.modules.get("flliper.srt.formhp_same_again")
        if again is not None:
            again.note_pieces(int(a.get("ld_pieces") or 0), int(a.get("ld_ahead", 0)), k)        # one line a prompt
    _note_wide_way(a)
    calls = int(a["cmp_calls"])
    if calls and calls == int(a["calls"]):                                        # every call staged its picks
        uniq = got = 0
        for h, e in a["cmp_cnt"]:
            try:
                if e.query():
                    uniq, got = uniq + int(h.item()), got + 1
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        ms = done = 0
        for e0, e1, e2 in a["ev"]:
            try:
                if e1.query():
                    ms, done = ms + float(e0.elapsed_time(e1)), done + 1
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        WAY_COSTS.note_picks(a["m_sum"] / calls, a["n_sum"] / calls, uniq / got if got else 0.0, ms / done if done else -1.0, a["stage_h"] / calls)
    return txt


def count_to_host(q, count):
    """The device count of unique cells as ``(pinned host int64[1], event)`` -- an async copy, read at the take only when the event completed -- or None when CUDA is not
    usable here. Never raises, never waits."""
    try:
        import torch

        if getattr(q, "is_cuda", False) and torch.cuda.is_available():
            from flliper.srt.formhp_capture_gate import pinned_empty as _pinned_empty  # formhp-capgate-cover-1103: a cudaHostAlloc beside a recording is capture-unsafe
            h = _pinned_empty(1, torch.int64, "kvstream.count_to_host")
            h.copy_(count.reshape(1), non_blocking=True)
            e = torch.cuda.Event()
            e.record()
            return h, e
    except Exception:  # noqa: BLE001
        pass
    return None


def compact_events(q):
    """Two timing events (start, end) around ``compact_cells`` of one staged sequence, or None when CUDA is not usable here (an instrument never breaks the pass)."""
    if len(_ATT["cev_ge"]) + len(_ATT["cev_lt"]) >= _ATT_CAP:  # bounded between takes: no events are made that nothing would keep (G5)
        return None
    try:
        import torch

        if getattr(q, "is_cuda", False) and torch.cuda.is_available():
            return tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    except Exception:  # noqa: BLE001
        pass
    return None


def note_compact(n: int, buf_cells: int, cnt=None, lanes: Optional[int] = None, scratch: int = 0, cev=None) -> None:
    """One COMPACT staging (formhp-attnstage-compact-1103): a sequence of ``n`` cells staged into a buffer of ``buf_cells`` cells; ``cnt`` = (pinned host int64[1], event) of the
    device-side count of unique cells (read at the take only when the event completed).

    formhp-p1instr-1103 (1-I): ``lanes`` = the call's index lanes ``m x cells_per_row`` -- the call joins the set ``ge`` when ``lanes >= n`` (the buffer is the whole sequence: a big
    chunk, K4) and ``lt`` otherwise (the buffer is ``lanes`` cells: a short turn, K3); None = derived from the buffer (``buf_cells = min(n, lanes)``, so ``buf_cells >= n`` is
    ``lanes >= n``). ``cev`` = the (start, end) events around ``compact_cells``; ``scratch`` = the call's index scratch bytes (``compact_scratch_bytes``)."""
    if _WAY and cnt is not None and int(n) == int(_WAY["prefix"]) + int(_WAY["rows"]):
        _WAY["counts"].append(cnt)                                               # the pass's own prompt, not another request's beside it
    _ATT["cmp_calls"] += 1
    _ATT["cmp_n"] += int(n)
    _ATT["cmp_buf"] += int(buf_cells)
    if cnt is not None and len(_ATT["cmp_cnt"]) < _ATT_CAP:  # review F4: bounded between takes
        _ATT["cmp_cnt"].append(cnt)
    ge = (int(buf_cells) >= int(n)) if lanes is None else (int(lanes) >= int(n))
    sfx = "ge" if ge else "lt"
    _ATT["cmp_" + sfx] += 1
    _ATT["n_" + sfx] += int(n)
    if cnt is not None and len(_ATT["cnt_" + sfx]) < _ATT_CAP:
        _ATT["cnt_" + sfx].append((cnt[0], cnt[1], int(n)))
    if cev is not None and len(_ATT["cev_" + sfx]) < _ATT_CAP:
        _ATT["cev_" + sfx].append(cev)
    _ATT["scratch_max"] = max(int(_ATT["scratch_max"]), int(scratch))


def _set_resolved(cnts, cevs):
    """One lane set's resolved figures from the events that completed: ``(uniq, n_of_those, count_resolved, compact_ms, events_resolved)``. An unresolved count / event is left
    out (an undercount of the time, a U/n over the resolved calls only -- never an overcount)."""
    uniq = nn = got = 0
    for h, e, n in cnts:
        try:
            if e.query():
                uniq += int(h.item())
                nn += int(n)
                got += 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    ms = 0.0
    done = 0
    for e0, e1 in cevs:
        try:
            if e1.query():
                ms += float(e0.elapsed_time(e1))
                done += 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    return uniq, nn, got, ms, done


def take_attn_stage(emit: bool = True) -> str:
    """``attn_stage=host/card/calls attn_launch=host/card prefix=n_max stage_mib=..`` of the extend calls since the last take (empty: none ran), zeroed.
    Card ms only from events that already completed (``query()``): no wait is ever added."""
    a = dict(_ATT)
    _ATT.update(calls=0, stage_h=0.0, launch_h=0.0, n_max=0, m_sum=0, bytes=0, ev=[], cmp_calls=0, cmp_n=0, cmp_buf=0, cmp_cnt=[], elig=0, n_sum=0, n_full=0,
                cmp_ge=0, cmp_lt=0, n_ge=0, n_lt=0, cnt_ge=[], cnt_lt=[], cev_ge=[], cev_lt=[], scratch_max=0, ld_calls=0, ld_cells=0, ld_h=0.0, ld_ev=[], ld_ahead=0, ld_off={}, ld_pieces=0, ld_gather=0)
    ways = _learn_ways(a) if emit else ""        # nemochonk-1222: a round of the clock only, as every other observation here
    if emit and not a["calls"]:  # formhp-pdcurve-1103: no staged extend this round -- depth 0, no staging
        ATT_LAST.clear()
        ATT_LAST.update(n_max=0, stage_card_ms=0.0)
    if not emit:  # review F4: the layer-0 discard take drops the leftovers of rounds outside the clock, never as one round's observation
        take_hold_stats()  # formhp-stagepersist-1103 (G6): ... and the persistent buffer's round counters with them, not into the next round
        return ""
    if not a["calls"]:
        return ways
    st_c = ln_c = 0.0
    done = 0
    for e0, e1, e2 in a["ev"]:
        try:
            if e2.query():
                st_c += float(e0.elapsed_time(e1))
                ln_c += float(e1.elapsed_time(e2))
                done += 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    card = f"{st_c:.1f}/{ln_c:.1f}" if done else "-/-"
    # formhp-pdcurve-1103: the round's staged prefix depth and its staging card ms (-1 = not every event resolved) for the decode deadline's
    # pass curve (formhp_pdconc.note_prefill_round, same round)
    ATT_LAST.clear()
    ATT_LAST.update(n_max=int(a["n_max"]), stage_card_ms=(st_c if done and done == len(a["ev"]) else -1.0))
    uniq = got = 0
    for h, e in a["cmp_cnt"]:
        try:
            if e.query():
                uniq += int(h.item())
                got += 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    # formhp-attncompact-always-1103: the compact gathers booked no uplink bytes themselves (their buffer is mostly -1 lanes that read nothing): the named
    # cells cross the uplink, K and V each -- counted here from the resolved device counts (an unresolved count is left out: an undercount, never an overcount)
    _STAGE["bytes_total"] += uniq * staging_cell_bytes()
    cmp_txt = ""
    all_got = got == a["cmp_calls"]
    # the cells that crossed the uplink this round: the whole-staged calls' sequences + the compact calls' named cells (known only when every count resolved)
    up_cells = (int(a["n_full"]) + uniq) if all_got else -1
    # formhp-p1instr-1103 (1-I): the two lane sets (ge: m x c >= n, a big chunk; lt: m x c < n, a short turn), each its calls, U/n and the compaction's card ms
    ge_u, ge_n, ge_got, ge_ms, ge_ev = _set_resolved(a["cnt_ge"], a["cev_ge"])
    lt_u, lt_n, lt_got, lt_ms, lt_ev = _set_resolved(a["cnt_lt"], a["cev_lt"])
    uon_ge = (ge_u / float(ge_n)) if (ge_got and ge_n) else -1.0
    uon_lt = (lt_u / float(lt_n)) if (lt_got and lt_n) else -1.0
    ms_ge = ge_ms if ge_ev else -1.0            # the SUM over the round's resolved calls (every layer and sequence), not ms per call
    ms_lt = lt_ms if lt_ev else -1.0
    msc_ge = (ge_ms / ge_ev) if ge_ev else -1.0  # ... and per resolved call
    msc_lt = (lt_ms / lt_ev) if lt_ev else -1.0
    if a["cmp_calls"]:
        cmp_txt = (f" attn_compact={int(a['cmp_calls'])}/{int(a['calls'])} attn_buf_cells={int(a['cmp_buf'])}/{int(a['cmp_n'])}"
                   f" attn_uniq={uniq if got else '-'}/{got}"
                   f" attn_uplink_mib={(up_cells * staging_cell_bytes()) >> 20 if up_cells >= 0 else '-'}"
                   f" ge={int(a['cmp_ge'])}/{'%.3f' % uon_ge if uon_ge >= 0 else '-'}/{'%.1f' % ms_ge if ms_ge >= 0 else '-'}/{'%.2f' % msc_ge if msc_ge >= 0 else '-'}"
                   f" lt={int(a['cmp_lt'])}/{'%.3f' % uon_lt if uon_lt >= 0 else '-'}/{'%.1f' % ms_lt if ms_lt >= 0 else '-'}/{'%.2f' % msc_lt if msc_lt >= 0 else '-'}"
                   f" cmp_scratch_mib={int(a['scratch_max']) >> 20}")
    try:  # formhp-attnstage-compact-1103: the FEATURE-EFFECT line attn-stage-compact (one observation per round)
        from flliper.srt import feature_effect_lines as _fel

        _fel.attn_stage_compact(int(a["calls"]), int(a["cmp_calls"]), int(a["cmp_n"]), int(a["cmp_buf"]),
                                (uniq / float(a["cmp_n"])) if (got and all_got and a["cmp_n"]) else -1.0, int(a["n_max"]),
                                float(a["stage_h"]), float(a["launch_h"]), (st_c if done else -1.0), int(a["elig"]),
                                uplink_over_seq=(up_cells / float(a["n_sum"])) if (up_cells >= 0 and a["n_sum"]) else -1.0,
                                calls_ge=int(a["cmp_ge"]), calls_lt=int(a["cmp_lt"]), uniq_over_n_ge=uon_ge, uniq_over_n_lt=uon_lt,
                                compact_ms_ge=ms_ge, compact_ms_lt=ms_lt, compact_ms_call_ge=msc_ge, compact_ms_call_lt=msc_lt, scratch_mib=int(a["scratch_max"]) >> 20)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    hold_txt = ""
    try:  # formhp-stagepersist-1103: the persistent buffer's round figures + its FEATURE-EFFECT line (kv-stage-buffer)
        hold_txt = _hold_round_text()
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return (f"attn_stage={a['stage_h']:.1f}/{card.split('/')[0]}/{int(a['calls'])} attn_launch={a['launch_h']:.1f}/{card.split('/')[1]} "
            f"attn_prefix={int(a['n_max'])} attn_rows={int(a['m_sum'])} attn_stage_mib={int(a['bytes']) >> 20} attn_ev={done}/{len(a['ev'])}" + cmp_txt + hold_txt
            + (" " + ways if ways else ""))


_KSB_PASS = {"id": 0}


def _pfpool_creep() -> Tuple[int, float]:
    """(id of the last pool pass, its CREEP in MiB) from formhp_pfpool, (0, 0.0) without it."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        lp = _pp.last_pass()
        return int(lp.get("id", 0)), float(lp.get("creep", 0)) / 2**20
    except Exception:  # noqa: BLE001
        return 0, 0.0


def _hold_round_text() -> str:
    """`` stage_buf=allocs/cap_mib/fallbacks remakes=N`` of the round (buffers made since the last take / the largest capacity held / per-call fallbacks; N = buffers made
    again within a prompt after a free) and the FEATURE-EFFECT line kv-stage-buffer. ``stage_buf=off`` with the switch off."""
    if not persist_on():
        return " stage_buf=off"
    st = take_hold_stats()
    cell = staging_cell_bytes()
    cap_mib = (st["cap_cells"] * cell) / 2**20
    pad_mib = (st["pad_cells"] * cell) / 2**20
    pid, creep = _pfpool_creep()
    fresh_pass = pid > 0 and pid != _KSB_PASS["id"]
    if fresh_pass:
        _KSB_PASS["id"] = pid
    try:
        from flliper.srt import feature_effect_lines as _fel

        _fel.kv_stage_buffer(st["allocs"], st["fallbacks"], cap_mib, pad_mib, creep if fresh_pass else -1.0, st["bound_gaps"], st["remakes"], st["unbooked"], st["grows"])
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    extra = f" unbooked={st['unbooked']}" if st["unbooked"] else ""
    return f" stage_buf={st['allocs']}/{int(cap_mib)}/{st['fallbacks']} remakes={st['remakes']}{extra}"


def staging_line(forecast: int, ran: int) -> str:
    # instr-1103: a pass counts as UNDER-PRICED only from a REAL overshoot: ran - forecast >= one staged row of K+V OR 1 MiB, whichever is larger
    # (measured 230as: "priced 588 MiB, ran 588 MiB  <-- UNDER-PRICED" for a few-KiB drift -- the MiB shift of the old rule fired on rounding). When both
    # numbers look equal at MiB precision, the line shows them at KiB precision instead, so the true drift stays readable without the warning.
    f, r = int(forecast), int(ran)
    tol = max(staging_cell_bytes(), 1 << 20)
    ok = r - f < tol
    if (f >> 20) == (r >> 20):
        nums = f"priced {f >> 10} KiB, ran {r >> 10} KiB"
    else:
        nums = f"priced {f >> 20} MiB, ran {r >> 20} MiB"
    return f"{MARK} staging {nums}" + ("" if ok else "  <-- UNDER-PRICED: another request of the pass carried the longer sequence (its prefix is not forecast)")


def ring_bytes(plan: StreamPlan, layers: int, row_bytes_k: int) -> int:
    """Card bytes of the arenas: K and V, ``n_slots x 4`` rows each, per layer (the plan books exactly this; the maps add ~1.2 MB per layer)."""
    return int(layers) * 2 * int(plan.n_slots) * CELLS_PER_BLOCK * int(row_bytes_k)


def ring_plan_line(planned_bytes: int, built_bytes: int, n_q_max: int) -> str:
    """formhp-ringplan-1110: the VRAM plan's ``kv_ring_bytes`` post against the ring the pool just built (the plan books the ring from the same
    ``n_q_max`` rule, :func:`n_q_max_of`). A difference is named, never silent (OOM rule 24.10.: demand booked or named); it gates nothing."""
    planned, built = int(planned_bytes), int(built_bytes)
    head = f"{MARK} RINGPLAN n_q_max {int(n_q_max)}: plan booked {planned} B ({planned / 2**20:.0f} MiB), built {built} B ({built / 2**20:.0f} MiB)"
    if planned == built:
        return head + " -- equal"
    return head + (f" -- UNDER-BOOKED by {(built - planned) / 2**20:.0f} MiB on the card (an OOM risk: the plan's seats / draft rows differ from the build's)"
                   if built > planned else f" -- over-booked by {(planned - built) / 2**20:.0f} MiB (the plan's seats / draft rows differ from the build's)")


def miss_stamp_bytes(layers: int, pool_rows: int) -> int:
    """Card bytes the H5a counter adds (formhp-d2b1-1104, review G4): the stamp array is one int32 per block per layer = ``pool_rows / 4`` x 4 B =
    ``pool_rows`` B per layer, so ``layers x pool_rows`` bytes for the rank (12 layers x 1 M rows = 12 MiB). ``on_line`` names the number next to
    the ring figure -- it is a resolve side quantity the slot-count knob does not move, and the ring may not shrink past it (OOM rule 24.10.:
    demand booked or named, never silent)."""
    return int(layers) * int(pool_rows)


def host_copy_gib(layers: int, row_bytes_k: int, pool_rows: int) -> float:
    """GiB of PINNED HOST RAM the streamed K/V of one rank holds: ``layers`` x (K + V) x ``pool_rows`` rows x ``row_bytes_k``.

    The same product :func:`on_line` prints, split out so the host RAM ledger (``formhp_plan.host_ram_ledger``) books exactly what the boot
    measures instead of a second, hand-written estimate. Measured reference boot ``boot_weg2_dkrnfnvfp4bbar1sw311021758_..._175900.D.log``
    line 819: 12 layers x 2 x 1048640 rows x 512 B = 12.00 GiB."""
    return int(layers) * 2 * int(pool_rows) * int(row_bytes_k) / 2**30


def host_copy_is_primary(pool=None) -> bool:
    """True when this PROCESS keeps the K/V of its attention layers in pinned host RAM as the pool's own buffers.

    That is the whole point of streaming (:class:`LayerStream`: the host copy is the writer's target for EVERY cell, the card only holds the
    resident ring), so for those layers a second host-side byte copy is a duplicate, not a cache. Consumers that hold a host tier for the same
    rows (``hicache_storage._arena_for`` for the KV arena width) read this to size their own tier from what is NOT already resident here.

    ``pool`` (optional) narrows the answer to one device pool; without a pool the switch decides, which is what a launcher-side or planner-side
    reader has. A read-only question: nothing here allocates."""
    if pool is not None and not pool_streamed(pool):
        return False
    return wanted()


def on_line(plan: StreamPlan, layers: int, row_bytes_k: int, pool_rows: int, kv_fmt: str) -> str:
    ring = ring_bytes(plan, layers, row_bytes_k)
    host = int(layers) * 2 * int(pool_rows) * int(row_bytes_k)
    # formhp-d2b1-1104 (review G4): the H5a stamp array's card bytes, named next to the ring figure (the plan's kv_ring_bytes post is geometry-owned;
    # the switch-off case adds nothing and is named as such -- demand named, never silent, OOM rule 24.10.)
    from flliper.srt.environ import envs as _envs

    stp = miss_stamp_bytes(layers, pool_rows) if bool(_envs.FLLIPER_FORMHP_KV_STREAM_MISS.get()) else 0
    stp_txt = (f" + H5a miss stamps {stp / 2**20:.1f} MiB (one int32 per block per layer, formhp-d2b1-1104, ON)" if stp
               else " | H5a miss stamps off (FLLIPER_FORMHP_KV_STREAM_MISS=0, no bytes)")
    # formhp-hostram-1111: when the host copy is staged, the ON line names it (the ledger's standing post is then the BOOT stage,
    # not the full copy -- the line says so; without the stage the line is unchanged).
    extra = ""
    try:
        from flliper.srt import formhp_hostkv as _hk

        if _hk.active():
            extra = (f" | host copy staged (formhp-hostram-1111): grows with the KV stage, {int(_hk.mapped_rows())} rows mapped now, "
                     "the booked GiB is the boot stage's prefix")
    except ImportError:
        pass
    return (
        f"{MARK} ON: the QSA layers' K/V live in pinned host RAM ({host / 2**30:.2f} GiB for {pool_rows} rows x {layers} layers, {kv_fmt}), the card holds a "
        f"resident ring of {plan.n_slots} pages (= {plan.n_slots * CELLS_PER_BLOCK} cells) per layer = {ring / 2**30:.2f} GiB (n_q_max {plan.n_q_max} x "
        f"(ceil({plan.cap}/4)+2) is the safe rule: an overflow is impossible; max_set in the periodic line (the working set of one call, hits + misses; max_need counts misses only) is the measured bound a shrink may use)"
        + (f" -- n_q_max = the rows of ONE resolve call (a backend that resolves per request, sparse_mqa_kv_pool.ring_slots: the exact floor "
           f"{safe_slots(plan.n_q_max, plan.cap)} pages, the rest of the ring holds the other seats' working sets for the hit rate, formhp-ringscope-1220)"
           if plan.n_slots > safe_slots(plan.n_q_max, plan.cap) else "")
        + f"{stp_txt}. Resolve (Basalt kv_stream.cu) "
        f"between the selection and the attention, translated rows, the readers unchanged. FLLIPER_FORMHP_KV_STREAM=0 = the K/V whole on the card as before"
        # formhp-hostram-1102 (task 3): the SAME line that names the bytes books them. The plan's host RAM ledger prints ~40 s EARLIER than this
        # line (it runs at plan time, the pool at build time), so without the booking here the largest host post of a streamed boot sits in no
        # ledger at all -- measured: ledger total 63.01 GiB against a container charge of 75 GiB, the difference is exactly this copy.
        f" | host RAM ledger: kv_stream_gib={host / 2**30:.2f} booked as a standing post (class shmem); the KV arena (L2) still keeps its own "
        f"copy of the pages it holds -- the measured overlap is FEATURE-EFFECT r1_dedup (variant C)"
        + extra
    )


# ------------------------------------------------------------------------------------------------------------------ foreign writers: every host pool loader
#: formhp-kvstream-review9-1102 (review 9 SHOULD, the guard): every code path that writes the pool's K/V rows OTHER than the pool's own writer must tell the ring.
#: The HiCache loaders (L2 -> pool, per layer, and the arena pool's whole-layer disk / owner-lane bulk paths) are the Form B host's: they are wrapped HERE, once,
#: at the host pool classes, so every caller (cache_controller, hybrid_cache_controller, unified_radix_cache, HostPoolGroup) is covered; each wrapper pushes the
#: loaded rows after the loader returned (on the loader's own stream, before the layer's load-complete event). The remaining writers are named, with the reason
#: they cannot reach a Form B host's streamed pool, in test_formhp_kvstream_1102.py::test_every_writer_of_the_pool_buffers_is_classified.


def wrap_host_pool_loaders(cls, per_layer=("load_to_device_per_layer",), all_layers=()) -> None:
    """Wrap ``cls``'s own loader methods so a load into a STREAMED device pool pushes the written rows into the ring (a no-op for every other device pool)."""
    import functools
    import inspect

    for names, one_layer in ((per_layer, True), (all_layers, False)):
        for name in names:
            orig = cls.__dict__.get(name)
            if orig is None or getattr(orig, "_kvs_wrapped", False):
                continue
            sig = inspect.signature(orig)

            def make(orig=orig, sig=sig, one_layer=one_layer):
                @functools.wraps(orig)
                def wrapped(self, *args, **kwargs):
                    if one_layer:
                        # Review 69 MUST 1: layer 0 opens a load -> the ring index cache of the previous load is gone
                        # before this load (and the all-layer loader nested in its layer 0) converts its own
                        try:
                            b0 = sig.bind(self, *args, **kwargs).arguments
                            if int(b0.get("layer_id", 0)) == 0:
                                ring_rows_begin_load(pool_streams(b0.get("device_pool")))
                        except Exception:  # noqa: BLE001 -- the same bind below raises by name
                            pass
                    out = orig(self, *args, **kwargs)
                    try:
                        bound = sig.bind(self, *args, **kwargs).arguments
                        sp = pool_streams(bound.get("device_pool"))
                        di = bound.get("device_indices")
                        if sp is not None and di is not None and int(di.shape[0]) > 0:
                            di = ring_rows_once(sp, di, reuse=one_layer)  # formhp-kvissue-1102: one non-blocking crossing per load, not one blocking per layer
                            if one_layer:
                                # review 15 MUST: the host-pool loaders pass the full pool's LOCAL layer id (unified_radix_cache
                                # layer_mapping.values(), hybrid_cache_controller range(transfer_layer_domain)); a membership test
                                # against the GLOBAL mapping keys collided (local 3/7/11 = global QSA ids) -> never remapped here
                                sp.invalidate_layer_rows(int(bound["layer_id"]), di)
                            else:
                                for ls in sp.layer_streams:
                                    ls.invalidate_rows(di)
                    except Exception as exc:  # noqa: BLE001 -- NOT swallowed silently: a missed invalidation is a stale read
                        logger.error("%s: the load into the streamed pool could not tell the ring (%s: %s) -- stale slots possible", MARK, type(exc).__name__, exc)
                        raise
                    return out

                wrapped._kvs_wrapped = True
                return wrapped

            setattr(cls, name, make())


_POOL_CLS = None


def _pool_class():
    global _POOL_CLS
    if _POOL_CLS is not None:
        return _POOL_CLS
    import torch

    from flliper.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc

    class MHATokenToKVPoolStreamed(MHATokenToKVPool):
        """The stock MHA pool whose per-layer K/V buffers are the HOST copy (pinned, device-mapped: ``k_buffer`` / ``v_buffer`` stay the lists every generic
        consumer -- HiCache's kvcacheio pointers, the PD registration -- reads, and UVA pointers equal device pointers) and whose READ view is the resident
        ARENA: ``get_key_buffer`` / ``get_value_buffer`` return the arena, ``stream(layer)`` the :class:`LayerStream` that resolves into it. The writer appends
        to the host copy always and to the arena if the block is resident; ``move_kv_cache`` / the CPU offload copies go through the same kernels."""

        kv_streamed = True

        def __init__(self, *args, **kwargs):
            plan = current_plan()
            if plan is None:
                raise RuntimeError(f"{MARK}: configure(n_q_max, cap) must run before the pool is built")
            if kwargs.get("post_capture_active") or kwargs.get("swappable_backing"):
                raise NotImplementedError(f"{MARK}: the post-capture / swappable VMM backing has no streamed form; FLLIPER_FORMHP_KV_STREAM=0 for it")
            self._stream_plan = plan
            self.layer_streams = []
            super().__init__(*args, **kwargs)
            if plan.int8 is not None:
                # formhp-kvint8-1102 composed with the streaming: the pool rows are the packed int8 cells (head_num 1 x head_dim row_bytes, uint8); the host
                # copy, the arena, the copy / append / gather kernels and the HiCache bytes are all byte rows already -- only the writer packs, the readers dequantise
                if int(self.head_num) != 1 or int(self.head_dim) != int(plan.int8.row_bytes) or self.dtype != torch.uint8:
                    raise ValueError(f"{MARK}: the streamed int8 pool needs head_num 1 x head_dim {plan.int8.row_bytes} (uint8), got head_num {self.head_num} x "
                                     f"head_dim {self.head_dim} {self.dtype}")
                self.kv_int8_geometry = plan.int8
                from flliper.srt import formhp_kvint8 as _ki

                _ki.mark_built(True)

        def _create_buffers_normal(self):
            rows = int(self.size) + int(self.page_size)
            rows += (-rows) % CELLS_PER_BLOCK
            rb_k = int(self.head_num) * int(self.head_dim) * self.store_dtype.itemsize
            rb_v = int(self.head_num) * int(self.v_head_dim) * self.store_dtype.itemsize
            if rb_k != rb_v:
                raise NotImplementedError(f"{MARK}: K and V rows of different widths ({rb_k} / {rb_v}) have no streamed form")
            note_geometry(rb_k, int(self.layer_num))  # the CHUNK-FIT staging price (formhp-kvstage-price-1102); the arena's layers (nemochonk-1222)
            boot_rows = _host_copy_boot_rows(rows, getattr(self, "page_size", 1))  # the staged host copy's start level (formhp-hostram-1111)
            self.k_buffer, self.v_buffer, self.layer_streams = [], [], []
            for i in range(self.layer_num):
                hk, dk = _host_copy_alloc((rows, rb_k), boot_rows)
                hv, dv = _host_copy_alloc((rows, rb_k), boot_rows)
                # formhp-seats-1109 (2b): with the seats dynamic the arenas are PrefixArena tensors (virtual range at the cap, pages follow the seats); else torch.zeros as before
                from flliper.srt import formhp_seats as _fseats

                ak, av = _fseats.make_arenas(self._stream_plan.n_slots * CELLS_PER_BLOCK, rb_k, self.device, i, _fseats.n_q_per_seat(self._stream_plan),
                                             int(self._stream_plan.cap))
                self.layer_streams.append(LayerStream(hk, hv, ak, av, self._stream_plan.n_slots, host_dev_k=dk, host_dev_v=dv, layer=i))
                # the generic consumers see the host copy as [rows, heads, dim] of the store dtype
                self.k_buffer.append(hk.view(self.store_dtype).reshape(rows, self.head_num, self.head_dim))
                self.v_buffer.append(hv.view(self.store_dtype).reshape(rows, self.head_num, self.v_head_dim))
            _fseats.register_ring_streams(self.layer_streams, _fseats.n_q_per_seat(self._stream_plan), int(self._stream_plan.cap))  # formhp-seats-1109 (2b): the seat runtime moves the layers' live ring size
            from flliper.srt import formhp_hostkv as _hostkv

            _hostkv.note_maps(self)                        # main-1226: a trim of the host copy tells these maps first (:meth:`drop_noted`)

        def stream(self, layer_id: int) -> "LayerStream":
            return self.layer_streams[self.local_slot(layer_id)]

        def _get_key_buffer(self, layer_id: int):
            a = self.stream(layer_id).arena_k.view(self.store_dtype).reshape(-1, self.head_num, self.head_dim)
            return a.view(self.dtype) if self.store_dtype != self.dtype else a

        def _get_value_buffer(self, layer_id: int):
            a = self.stream(layer_id).arena_v.view(self.store_dtype).reshape(-1, self.head_num, self.v_head_dim)
            return a.view(self.dtype) if self.store_dtype != self.dtype else a

        def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, k_scale=None, v_scale=None, layer_id_override=None, dcp_kv_mask=None):
            if dcp_kv_mask is not None:
                raise NotImplementedError(f"{MARK}: the DCP-masked KV write has no streamed form (Form B runs dcp 1); FLLIPER_FORMHP_KV_STREAM=0 for it")
            loc, _, _ = unwrap_write_loc(loc_info)
            layer_id = layer.layer_id if layer_id_override is None else layer_id_override
            if cache_k.dtype != self.dtype and getattr(self, "kv_int8_geometry", None) is None:
                if k_scale is not None:
                    cache_k.div_(k_scale)
                if v_scale is not None:
                    cache_v.div_(v_scale)
                cache_k = cache_k.to(self.dtype)
                cache_v = cache_v.to(self.dtype)
            n = int(cache_k.shape[0])
            geo = getattr(self, "kv_int8_geometry", None)
            ls = self.stream(layer_id)
            ls.own = None                                    # whatever an earlier pass stored is not this pass's
            one = ls.store(loc.reshape(-1), cache_k, cache_v, geo) if geo is not None and many_on() else None
            if one is not None:
                kb, vb = one
            elif geo is not None:
                from flliper.srt import formhp_kvint8 as _ki

                kb = _ki.pack_rows(cache_k, geo.kv_heads, geo.head_dim, _ki.align_of(geo)).reshape(n, -1)  # the Triton quantiser, then the packed rows stream as bytes
                vb = _ki.pack_rows(cache_v, geo.kv_heads, geo.head_dim, _ki.align_of(geo)).reshape(n, -1)
            else:
                kb = cache_k.contiguous().view(self.store_dtype if self.store_dtype != self.dtype else self.dtype).reshape(n, -1).view(torch.uint8)
                vb = cache_v.contiguous().view(self.store_dtype if self.store_dtype != self.dtype else self.dtype).reshape(n, -1).view(torch.uint8)
            if one is None:
                ls.append(loc.reshape(-1), kb, vb)
            elif n <= OWN_ROWS:
                ls.own = (loc.reshape(-1), kb, vb)
            sink = ls.arena_sink
            if sink is not None:
                # nemochonk-1222 (v100): the prompt arena takes the SAME packed cells (one shot: disarmed before the call)
                ls.arena_sink = None
                sink(loc.reshape(-1), kb, vb)

        def move_kv_cache(self, tgt_loc, src_loc):
            for ls in self.layer_streams:
                k = ls.gather_rows(src_loc, "k")
                v = ls.gather_rows(src_loc, "v")
                ls.append(tgt_loc, k, v)

        def get_cpu_copy(self, indices, mamba_indices=None):
            out = []
            chunk = self.cpu_offloading_chunk_size
            for ls in self.layer_streams:
                out.append([])
                for i in range(0, len(indices), chunk):
                    idx = indices[i : i + chunk]
                    out[-1].append([ls.gather_rows(idx, "k").cpu(), ls.gather_rows(idx, "v").cpu()])
            return out

        def load_cpu_copy(self, kv_cache_cpu, indices, mamba_indices=None):
            chunk = self.cpu_offloading_chunk_size
            for layer_id, ls in enumerate(self.layer_streams):
                for i in range(0, len(indices), chunk):
                    k_cpu, v_cpu = kv_cache_cpu[layer_id][i // chunk]
                    ls.append(indices[i : i + chunk], k_cpu.to(ls.arena_k.device), v_cpu.to(ls.arena_k.device))

        def set_kv_buffer_prefix_valid(self, *a, **k):
            raise NotImplementedError(f"{MARK}: set_kv_buffer_prefix_valid has no streamed form (only the dspark model uses it)")

        set_kv_buffer_prefix_valid_layers = set_kv_buffer_prefix_valid

        def selftest(self) -> None:
            """Every layer's ring, once at boot (see LayerStream.selftest); one line when all passed."""
            for ls in self.layer_streams:
                ls.selftest()
            logger.info("%s selftest=PASSED: %d layers, host copy -> resolve -> translated rows -> arena bytes equal, map consistent, no overflow", MARK,
                        len(self.layer_streams))
            self.selftest_many()

        def selftest_many(self) -> None:
            """v100-1224: the finding on many blocks and the one store, on every layer's own ring (see LayerStream.selftest_many). A difference puts the kernels of 02.11. back, by name."""
            from flliper.srt.environ import envs

            if not bool(envs.FLLIPER_FORMHP_KVS_MANY.get()):
                logger.info("%s MANY=0 (FLLIPER_FORMHP_KVS_MANY): the selection is found on one block of the card, a pass's cells are stored in six launches", MARK)
                return
            from flliper.srt import formhp_vram_ledger as _fvl

            geo, clocks = getattr(self, "kv_int8_geometry", None), []
            try:
                with _fvl.scope("KV stream selftest (two requests' cells, a round's selection)", 24.0):
                    for ls in self.layer_streams:
                        clocks.append(ls.selftest_many(geo, ((4, 600),)) if ls.sim else ls.selftest_many(geo))   # (the CPU's threads: a small round)
            except Exception as exc:  # noqa: BLE001 -- the kernels of 02.11. have passed their own check above and serve
                _MANY_OFF[0] = f"{type(exc).__name__}: {exc}"
                logger.error("%s MANY=0, selftest FAILED: %s -- the selection is found on one block and the cells are stored in six launches, as before", MARK, _MANY_OFF[0])
                return
            med = {k: tuple(sorted(c[k][i] for c in clocks if k in c)[len([c for c in clocks if k in c]) // 2] for i in range(2)) for k in (clocks[0] if clocks else {})}
            logger.info("%s MANY=1 selftest=PASSED: %d layers, a round's cells stored in one launch and found on many blocks, every selected cell's bytes on the card are its row's | "
                        "finding them, us by the kernel's own clock, many blocks / one: %s", MARK, len(self.layer_streams),
                        ", ".join(f"{q} x {c} cells {a:.1f} / {b:.1f}" for (q, c), (a, b) in med.items()) or "not measured")

        def invalidate_layer_rows(self, layer_slot: int, rows) -> None:
            """After a HiCache load-back wrote ``rows`` of layer ``layer_slot`` into the host copy (the pool's ``k_buffer`` pointers): drop their resident blocks."""
            self.layer_streams[layer_slot].invalidate_rows(rows)

        def invalidate_layers_rows(self, layer_slots, rows) -> None:
            """:meth:`invalidate_layer_rows` for several layers: the rows converted and the stream looked up ONCE, then one native launch per
            layer with the GIL kept across them (formhp-l3d-1221: the disk tier's restore, from a side thread). Layers on another device
            than the first: one by one."""
            slots = [int(x) for x in layer_slots]
            n = int(rows.shape[0])
            if n == 0 or not slots:
                return
            first = self.layer_streams[slots[0]]
            conv = ring_rows_to(rows, first.arena_k.device)
            ptr, stream = int(conv.data_ptr()), first._stream()
            for s in slots:
                ls = self.layer_streams[s]
                if ls.arena_k.device == first.arena_k.device and ls.sim == first.sim:
                    ls.invalidate_rows_ready(ptr, n, stream, hold_gil=True)    # a launch each, the GIL kept across the run
                else:
                    ls.invalidate_rows(rows)

        def counters_read(self) -> Dict[str, int]:
            """The summed counters of every layer (private-stream ctl reads, no sync of the forward). Review G5 (formhp-d2b1-1104): this is ALL the
            monitor poll does every <= 2 s; the line itself -- rates, FEATURE-EFFECT, the uplink bookkeeping -- is built by counters_line(tot),
            which the monitor calls only when it actually prints."""
            tot = {"misses": 0, "lookups": 0, "calls": 0, "overflow": 0, "max_need": 0, "bad_ids": 0, "ring_drops": 0, "refreshed": 0, "invalidated": 0,
                   "max_set": 0, "misses_new": 0, "misses_evicted": 0, "resolve_ns": 0, "copy_ns": 0, "wset_sum": 0,
                   "append_oob": 0, "oob_t": 0, "oob_row": 0, "oob_first": 0}
            best = None  # FIRST case: smallest layer with a case of its own (formhp-kvs-oob-1111)
            for ls in self.layer_streams:
                c = ls.counters_async()
                for key in ("misses", "lookups", "calls", "bad_ids", "ring_drops", "refreshed", "invalidated",
                            "misses_new", "misses_evicted", "resolve_ns", "copy_ns", "wset_sum", "append_oob"):
                    tot[key] += c[key]
                tot["overflow"] += c["overflow"]
                tot["max_need"] = max(tot["max_need"], c["max_need"])
                tot["max_set"] = max(tot["max_set"], int(c.get("max_set", 0)))
                if int(c.get("oob_first", 0)):
                    cand = (int(ls.layer), int(c.get("oob_t", 0)), int(c.get("oob_row", 0)), int(ls.n_blocks) * CELLS_PER_BLOCK)
                    best = cand if best is None or cand[0] < best[0] else best
            self._oob_first = best
            new, self._overflow_said = tot["overflow"] - getattr(self, "_overflow_said", 0), tot["overflow"]
            if new > 0:                                  # (a reset takes the count back to 0)
                logger.error("%s OVERFLOW #%d: %d call(s) of an attention layer found too few places in the ring since the last look, the blocks without one were left out of the attention (largest call since the "
                             "start %d blocks, places now %d)", MARK, tot["overflow"], new, tot["max_set"], min(int(ls.live_slots) for ls in self.layer_streams))
            global _OOB_STASH                            # host-side bookkeeping for append_oob_context (RUN-end)
            if _OOB_STASH is None:
                _OOB_STASH = {"count": 0, "layer": -1, "t": 0, "row": 0, "pool_rows": 0, "last_n": 0}
            st = _OOB_STASH
            st["count"] = int(tot["append_oob"])         # last_n SURVIVES the read: only the printed line moves it
            if best is not None:                         # the FIRST case names itself once and keeps its words
                st["layer"], st["t"], st["row"], st["pool_rows"] = int(best[0]), int(best[1]), int(best[2]), int(best[3])
            try:  # formhp-xid-door-1111 (b): the QSA readers' range check (qsa/oob_door.py), one device word per device, read without a sync of the forward
                from flliper.srt.layers.attention.qsa import oob_door as _qoob

                tot["qsa_oob"] = int(_qoob.total())
                tot["qsa_oob_first"] = _qoob.first_case() if tot["qsa_oob"] else None
                _qoob.note_first_for_hook(tot["qsa_oob_first"])   # the scheduler hook aborts the request of the first case by name (formhp_alloc_sentinel)
            except Exception:  # noqa: BLE001 -- an instrument
                tot["qsa_oob"] = 0
            try:  # v100-1225 (FORMHP-QSA-TOPK): rows of the selection with more candidates in one bin than room
                from flliper.srt.layers.attention.qsa import topk_room as _room

                _room.tick()
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            return tot

        def counters_line(self, tot: Optional[Dict[str, int]] = None) -> Optional[str]:
            """One line summed over the layers (None before any call): the periodic FORMHP-KVSTREAM instrument. formhp-d2b1-1104: the line carries the
            H5a miss split (misses_new / misses_evicted), the average working set per call (avg_set -- the ring need of ONE request) and the
            resolve / copy windows in ~µs per call (kernel %globaltimer ns / 1e3, review G3: ns on device AND in the sim, no SM-clock conversion);
            it stashes the calls total in ``_last_line_calls``. ``tot`` = an already-read counters_read() sum (the monitor's poll); without it,
            a fresh read. Rate windows and the FEATURE-EFFECT feed are taken HERE, once per printed line (review G5) -- kvstream-miss additionally
            judges on the DIFF to the previous line, not on boot sums (review H1). formhp-unwind2-1105 (SOLL a) adds the monitor's two capture
            numbers: ``capture_skips`` (ticks the capture exclusion ate) and ``poll_ms_max`` (the slowest counter-read pass since boot, ms --
            the entering capture's wait PAUSE_WAIT_S = 2 s is judged against this measurement, a max over it is the review's rest window)."""
            tot = self.counters_read() if tot is None else tot
            if tot["calls"] == 0:
                return None
            self._last_line_calls = tot["calls"]
            hit = 100.0 * (1.0 - tot["misses"] / max(1, tot["lookups"]))
            slots = self._stream_plan.n_slots
            # UPLINK (review 9 SHOULD): the bytes the streaming puts on the shared host link -- the ring's miss copies (misses x one block of K and V) and the prefill
            # staging (the whole prefix re-read per chunk and layer: O(n^2)) -- as bytes per second since the last line, next to the cold-expert stream's FORMHP-ZC /
            # PREFILLBW numbers, so the boot measures both against the same link
            import time as _t

            now = _t.monotonic()
            blk = 2 * CELLS_PER_BLOCK * int(self.layer_streams[0].row_bytes) if self.layer_streams else 0
            miss_b = tot["misses"] * blk
            stg_b = int(_STAGE["bytes_total"])
            prev = getattr(self, "_uplink_prev", None)
            self._uplink_prev = (now, miss_b, stg_b)
            rate = ""
            if prev is not None and now > prev[0]:
                dt = now - prev[0]
                rate = (f" uplink resolve {max(0, miss_b - prev[1]) / dt / 2**20:.1f} MiB/s + staging {max(0, stg_b - prev[2]) / dt / 2**20:.1f} MiB/s "
                        f"(cumulative {miss_b / 2**30:.2f} + {stg_b / 2**30:.2f} GiB)")
            else:
                rate = f" uplink cumulative resolve {miss_b / 2**30:.2f} GiB + staging {stg_b / 2**30:.2f} GiB"
            # nemochonk-1222 (v100): the prompt arena's counters since boot (its prefix loads are inside the staging bytes above)
            _a = _ASTAT
            rate += (f" | arena admitted={_a['admitted']} uses={_a['uses']} prefix_cells={_a['prefix_cells']} owner_changes={_a['owner_changes']} "
                     f"selftest={_a['selftest']} fallbacks={dict(_a['fallbacks'])} refused={dict(_a['refused'])}")
            # formhp-d2b1-1104 (H5a): the miss split answers "grosserer Ring oder Pipeline-Overlap?" -- ev_share is the share a bigger ring would
            # take away, the rest only overlapping copy+attention removes. avg_set = the ring need of one request (working-set sum / calls).
            # The ~us fields are kernel clock windows per layer-call (cumulative since boot, as every counter on this line).
            calls = max(1, tot["calls"])
            h5 = (f"misses_new={tot['misses_new']} misses_evicted={tot['misses_evicted']} "
                  f"ev_share={100.0 * tot['misses_evicted'] / max(1, tot['misses']):.0f}% "
                  f"avg_set={tot['wset_sum'] / calls:.1f} of {slots} slots "
                  f"resolve~{tot['resolve_ns'] / calls / 1e3:.1f}us/call copy~{tot['copy_ns'] / calls / 1e3:.1f}us/call")
            try:  # formhp-feffect-1102 (strand 6): FEATURE-EFFECT name=kv-stream; formhp-d2b1b: name=kvstream-miss beside it (the H5a reading;
                # the hook takes the deltas to its previous call itself -- review H1, the window must not be a boot mean)
                from flliper.srt import feature_effect_lines as _fel

                _fel.kvstream(hit, tot["max_need"], slots, tot["overflow"], tot["ring_drops"], tot["misses"], miss_b, stg_b)
                _fel.kvstream_miss(tot["misses"], tot["misses_evicted"], tot["calls"], tot["wset_sum"], tot["resolve_ns"], tot["copy_ns"])
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            msg = (
                f"{MARK} calls={tot['calls']} (all layers) lookups={tot['lookups']} misses={tot['misses']} hit={hit:.1f}% max_need={tot['max_need']} (misses of one call) "
                f"max_set={tot['max_set']} of {slots} slots ({100.0 * tot['max_set'] / slots:.1f}% of the ring: the working set of one call, hits + misses "
                f"-- the ring may shrink only to this, formhp-ringset-1102) overflow={tot['overflow']} bad_ids={tot['bad_ids']} "
                f"ring_drops={tot['ring_drops']} refreshed={tot['refreshed']} invalidated={tot['invalidated']} "
                f"capture_skips={int(getattr(self, '_capture_skips', 0))} poll_ms_max={float(getattr(self, '_poll_ms_max', 0.0)):.1f} {h5}{rate}"
                + ("  <-- OVERFLOW: blocks were masked, the ring is too small for this load" if tot["overflow"] else "")
            )
            n_oob = int(tot.get("append_oob", 0))
            if n_oob > 0:  # formhp-kvs-oob-1111: a named defect line, never silent -- first at ERROR level, then inside every periodic line
                first = getattr(self, "_oob_first", None)
                if first is None:
                    first = (-1, int(tot.get("oob_t", 0)), int(tot.get("oob_row", 0)), 0)
                lay, t_o, r_o, pool_rows = first
                msg += (f" | APPEND-OOB n={n_oob} first: layer={lay} t={t_o} row={r_o} row%64={r_o % 64} row/64={r_o // 64} pool_rows={pool_rows}")
                if not getattr(self, "_oob_err_said", False):
                    self._oob_err_said = True
                    logger.error("%s", msg)
            n_q = int(tot.get("qsa_oob", 0))
            if n_q > 0:  # formhp-xid-door-1111 (b): a QSA reader met a slot outside the pool and treated its lane as unplaced -- named, never a death
                fc = tot.get("qsa_oob_first")
                fc_txt = (f" first: slot={fc['slot']} (slot%64={fc['slot'] % 64} slot/64={fc['slot'] // 64}) req_pool_idx={fc['req']} pos={fc['pos']} reader={fc['src_name']}"
                          if fc else "")
                msg += (f" | QSA-OOB n={n_q}{fc_txt} (lanes / writes the QSA readers and the indexer refused: a slot outside the pool in req_to_token, the lane was dropped "
                        f"before the page-table load, an indexer write went to the inert slot 0; the source is the allocator door / the witness)")
                if not getattr(self, "_qoob_err_said", False):
                    self._qoob_err_said = True
                    logger.error("%s", msg)
            return msg

        def start_monitor(self, period_s: Optional[float] = None):
            """The periodic line on a daemon thread. Two triggers (formhp-d2b1-1104): every N DECODE ROUNDS -- calls per layer,
            FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS, default 64 -- or when FLLIPER_FORMHP_KV_STREAM_LOG_S seconds passed with new calls anyway
            (the ceiling for sparse traffic; rounds = 0 restores the pure time-based line). LOG_S <= 0 = no monitor. Returns the thread or None."""
            import threading
            import time as _t

            from flliper.srt.environ import envs

            period = float(envs.FLLIPER_FORMHP_KV_STREAM_LOG_S.get() if period_s is None else period_s)
            if period <= 0:
                return None
            rounds = int(envs.FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS.get())
            # formhp-z4d-1114 (Z4D point 4): SET = poll, CLEAR = parked at the host's idle; a stop also wakes a parked thread (the stop event sets it)
            _active = threading.Event()
            _active.set()

            class _StopEv(threading.Event):
                def set(self) -> None:  # noqa: A003
                    super().set()
                    _active.set()

            stop = _StopEv()

            # formhp-oom230ce-1105: the poll's device calls (side-stream copy, Stream.synchronize, pin_memory) run ONLY inside
            # barlink_abort_gate's capture exclusion -- the pattern of the barlink watchdog and formhp_round_record's
            # _device_pass. Torch captures in cudaStreamCaptureModeGlobal; a synchronizing call in this thread while another
            # thread captures fails here ("operation not permitted when stream is capturing") AND invalidates that capture:
            # 230ce (boot_..._5e615ec481_1105_031943.D.log l.1552-1554, decode graph) and the 8820b248d re-boot
            # (boot_..._8820b248d4_1105_032413.D.log l.1735-1750, prefill graph). parallel_state.graph_capture enters
            # pause_polling(); a pass registered here makes a capture that begins now wait for it. Outside a capture the poll
            # is unchanged; inside one it is skipped this tick (an instrument, nothing is lost but one sample).
            # The MODULE is imported here (a light module: threading + lockstep_sentinel), at monitor start BEFORE the thread
            # exists -- strictly earlier than the run() body, which is what formhp-unwind2-1105's pre-make of the pass buffers
            # below needs; graph_capture imports the module lazily just before pause_polling(), so an even later import could
            # leave a first tick inside its read when the first capture begins. The two gate FUNCTIONS are read through the
            # module every tick (formhp-kvstream-moncap-1105): the exclusion is a live state, and a rebound pass function (a
            # test pinning the gate closed, a later hotfix) must take effect on the next tick, not only after a restart.
            try:
                from flliper.srt.distributed.device_communicators import barlink_abort_gate as _gate
            except Exception as exc:  # noqa: BLE001 -- no gate in this process (a unit context): the poll runs ungated, by name
                logger.warning("%s monitor without the capture exclusion (%r): polls are not excluded from graph captures", MARK, exc)
                _gate = None

            # formhp-unwind2-1105 (SOLL a): make every layer's pass buffers NOW, not in the first poll -- as a REGISTERED pass
            # (the creation itself contains pin_memory, a device call that would invalidate an open capture exactly like a
            # poll's), so a concurrent capture waits for it and it never starts inside a capture that is open right now. A
            # pass is then only the short copy + wait on the side stream; its duration shows on the line as poll_ms_max, and
            # PAUSE_WAIT_S (2 s: how long an entering capture waits) can be judged against the measurement, not against a
            # guess. Deferring here means the lazy path in counters_async makes the buffers in the first real pass.
            if _gate is None or _gate._enter_poll_pass():
                try:
                    for ls in self.layer_streams:
                        ls.poll_buffers()
                except Exception as exc:  # noqa: BLE001 -- counters_async's lazy path still covers; the monitor runs, by name
                    logger.warning("%s monitor: pass buffers not pre-made (%r): the first poll makes them (one long pass)", MARK, exc)
                finally:
                    if _gate is not None:
                        _gate._leave_poll_pass()
            else:
                logger.info("%s monitor starts while a capture is open: the pass buffers wait for the first poll", MARK)

            # formhp-z4d-1114 (Z4D point 4): the host's idle edge pair (formhp_peerwake: the idle sleeper's IDLE / BUSY) parks / resumes the poll; FLLIPER_FORMHP_IDLE_POLLER_PARK=0 = the old timer loop
            def _on_edge(idle: bool) -> None:
                if idle:
                    _active.clear()
                else:
                    _active.set()

            try:
                from flliper.srt import formhp_peerwake as _pw_park

                _pw_park.on_idle_edge(_on_edge)
            except Exception:  # noqa: BLE001 -- no edge source: the monitor keeps its timer
                pass

            def run():
                # review G5 (formhp-d2b1-1104): a poll READS the counters only (a private-stream copy of ctl, no sync of the forward); the line --
                # its rate windows and the FEATURE-EFFECT feeds -- is built once, when it prints. The LINE prints when rounds accumulated or the
                # clock ceiling came due -- plan v8 D2b-1: one line per N rounds.
                wait = max(0.25, min(period, 2.0)) if rounds > 0 else max(period, 0.25)
                prev_calls, prev_t = 0, None
                n_layers = max(1, len(self.layer_streams))
                _flushed = False   # formhp-z4e-1114 (review Z4D Auflage 8): the partial window is printed ONCE at the parking edge
                _force = False
                while not stop.wait(wait):
                    if not _active.is_set():
                        if not _flushed:
                            _flushed = True
                            _force = True   # ONE read at the edge (no timer): the pass below prints the window that was still open, then the thread parks
                        else:
                            # formhp-z4d-1114 (Z4D point 4): the host is idle -- no device read (a private-stream copy + wait per pass, 6.5 passes/s in the Z4C17 perf count): the thread BLOCKS here with no
                            # timeout until the host's busy edge (or the stop); ``_park_waits`` counts the parks
                            self._park_waits = int(getattr(self, "_park_waits", 0)) + 1
                            _active.wait()   # blocked, no timeout: the busy edge or the stop sets it
                            _flushed = False
                            _force = False
                            if stop.is_set():
                                return
                            prev_t = None   # the rate window restarts after the park
                            continue
                    if _gate is not None and not _gate._enter_poll_pass():
                        # a capture is open in some thread: no device call now. Counted (capture_skips= on the line) -- an uncounted skip leaves
                        # the boot blind to how often the monitor yielded, which is exactly the number the H5a reading needs to trust its gaps.
                        self._capture_skips = int(getattr(self, "_capture_skips", 0)) + 1
                        continue
                    try:
                        _t0 = _t.monotonic()
                        try:
                            tot = self.counters_read()
                            if _force:       # v100-1225 (FORMHP-QSA-TOPK): the last look before this thread sleeps
                                from flliper.srt.layers.attention.qsa import topk_room as _room

                                _room.tick(last=True)
                        finally:
                            _pass_ms = (_t.monotonic() - _t0) * 1e3
                            if _gate is not None:
                                _gate._leave_poll_pass()  # the gate's own clamp keeps an attribute-swap imbalance harmless
                            # formhp-unwind2-1105 (SOLL a): the pass is what an entering capture waits out (PAUSE_WAIT_S = 2 s);
                            # a poll_ms_max over that on the line IS the rest window the oom230ce review named -- measured, not
                            # guessed. Cumulative max, like every counter on this line.
                            self._poll_ms_max = max(float(getattr(self, "_poll_ms_max", 0.0)), _pass_ms)
                        calls = int(tot["calls"])
                        if calls == 0:
                            _force = False
                            continue
                        now = _t.monotonic()
                        if rounds > 0 and prev_t is not None and calls >= prev_calls and not _force:
                            if (calls - prev_calls) / n_layers < rounds and now - prev_t < period:
                                continue
                        if _force and calls <= prev_calls:
                            _force = False
                            continue   # nothing new since the last printed line: nothing to flush
                        _force = False
                        line = self.counters_line(tot)
                        if not line:
                            continue
                        prev_calls, prev_t = calls, now
                        (logger.error if "OVERFLOW" in line else logger.info)(line)
                    except Exception as exc:  # noqa: BLE001 -- an instrument never takes the server down
                        if _capture_collision(exc):
                            # the belt: a collision the gate could not pre-empt (a capture path outside graph_capture's wrapper) costs the tick,
                            # not the monitor -- 230ce died here, and the boot ran the rest of its life without the counters
                            self._capture_skips = int(getattr(self, "_capture_skips", 0)) + 1
                            if int(self._capture_skips) == 1 or int(self._capture_skips) % 10 == 0:  # the rest is counted, not printed
                                logger.info("%s monitor tick skipped (capture collision), capture_skips=%d", MARK, int(self._capture_skips))
                            continue
                        logger.warning("%s monitor stopped: %r", MARK, exc)
                        return

            t = threading.Thread(target=run, name="kvstream-monitor", daemon=True)
            t._stop_event = stop
            t.start()
            return t

        def reset_residency(self) -> None:
            """After a writer that touched the host copy without the slots (a HiCache load-back, KV-BACK): every map empty."""
            for ls in self.layer_streams:
                ls.reset()

        def maps_used(self) -> List["LayerStream"]:
            """The maps anybody has looked up or stored a row in since the start's self-tests put them back: only they can have a row noted."""
            return [ls for ls in self.layer_streams if getattr(ls, "_live", False)]

        def drop_noted(self) -> int:
            """In front of a trim of the host copy (formhp_hostkv._drop_noted): every map that anybody has used forgets the rows noted for it and what it holds. -> maps told"""
            used = self.maps_used()
            for ls in used:
                ls.reset()                                 # a request, taken by the next resolve
            return len(used)

    _POOL_CLS = MHATokenToKVPoolStreamed
    return _POOL_CLS


def __getattr__(name):
    if name == "MHATokenToKVPoolStreamed":
        return _pool_class()
    raise AttributeError(name)


def pool_class():
    return _pool_class()


if __name__ == "__main__":  # ``python -m flliper.srt.formhp_kvstream --prebuild DIR`` (the image build)
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--prebuild":
        print(prebuild(sys.argv[2]))
    else:
        raise SystemExit("usage: python -m flliper.srt.formhp_kvstream --prebuild DIR")
