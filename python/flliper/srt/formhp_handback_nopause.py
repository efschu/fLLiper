# SPDX-License-Identifier: Apache-2.0
"""formhp-handbacknopause-1108 HAND-BACK WITHOUT A ROUND-BOUNDARY PAUSE (FLLIPER_FORMHP_HANDBACK_NOPAUSE, default on).

The lend only in the prefill pause, the return as a COPY at the prefill end -- the decode never stops for it. Until now a
return that finished inside a C++ decode RUN (the gate releases the decode without waiting, the map thread / the fill thread end later) asked the
engine for its round-boundary PAUSE (``formhp_round_run_sched.loop_step`` -> ``_ask_pause_for_handback``) and committed the map-up and landed the
fill THERE (``HostKvElastic.handback_serve``), plus up to SERVE_LAND_RETRIES re-asks when the land found the record channel busy. Boot
_1108_154743 (3c1fe87c1): in_run_pauses handback 150 / 769 ms, hb_serve_ms 738, FEATURE-EFFECT handback-return serve_pauses 51 =
2.12 per close, 242 ms/min of Python inside the paused boundary; every pipelined land (map-up commit + land) was one such pause.

Here the same steps run on the scheduler thread BESIDE the running decode, and only their device edits wait for a round boundary -- the one
the C++ engine passes anyway: a ROUND-HEAD POST (``RunDriver.post``, the NATIVE op ``formhp_rl_native_post`` behind the steady gate):

  map-up commit   ``mapup_finish`` as before (rows_on, floors, k, the fill); its readers' bound (READGUARD ``live_map.host_slot_rows``) is a staged
                  H2D item of the post instead of a synchronous copy
  land            ``_fill_land`` as before up to the map edit (the plan's checks, torn rows, scale words); the device edit of ``apply_cells`` -- the
                  cells' H2D + the three ``index_put`` of the live map (and of the prefill view) -- is a staged item: a pinned block H2D'd onto a fixed
                  device block, then a CUDA graph CAPTURED ONCE (outside any RUN) of exactly those three ``index_put`` launched behind it; the
                  cascade's numpy mirror (the planners' view) and the record to the peers (digest of the map AFTER the cells, from the host copy)
                  go at once, as at the pause
  sichtbar        the engine issues the post at its next round head on its own stream (between the previous round's ops and this round's: the
                  place a pause gives) and records the post's event. The HOST mirrors that a round in flight still reads (``note_cells``: the live
                  CPU rows the cold stream streams, the host tables, the provenance) and the land's books (holder, the lend ledger, ``fills``, the
                  record's close) follow only once that EVENT has completed on the card -- an event, never an assumption. Until then the hand-back
                  stays open, ``fill_free`` starts nothing, ``handback_check`` closes nothing (the 230v7r lesson: no memory is reused before the
                  copy that frees it has landed).

Where no engine op can run, Python issues a pending post itself (the same C function): at a pause the swap commit (§14) still asks for -- before
its own map edit -- and at every RUN end, before any Python map edit. A land that finds the channel busy is tried again at the next CONSUMED round
(the peers ack at their round start), never a pause. Not covered (the pause stays, named ``way=pause why=..``): the side result (room()'s second
phase), a map-up with guard rows, a land larger than the staged block, no post op / no captured graph (yet).

Instrument (§3b): ``FORMHP-HANDBACK-NOPAUSE`` once per posted step (way=nopause, items, cells, bytes, rounds_to_issue = consumed round at submit -> issuing round head, land_ms submit ->
card done, serve_ms, decode_pauses = the in-RUN hand-back pauses of this hand-back, Soll 0) and once per pause fallback by reason (first 3, then every
32nd); FEATURE-EFFECT ``handback-nopause`` counts posts / flushes / fallbacks / busy retries. FLLIPER_FORMHP_HANDBACK_NOPAUSE=0 = the pause way as
before (Notaus)."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-HANDBACK-NOPAUSE"
FE = "handback-nopause"


def on() -> bool:
    """FLLIPER_FORMHP_HANDBACK_NOPAUSE (default on; 0/false/no/off = the round-boundary pause as before)."""
    return str(os.environ.get("FLLIPER_FORMHP_HANDBACK_NOPAUSE", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


STATS: Dict[str, Any] = {"posts": 0, "confirmed": 0, "flushed": 0, "fallback": {}, "busy_retries": 0, "deferred": 0, "post_wait": 0,
                         "prepared": 0, "prepare_failed": 0, "lines": 0, "pause_lines": 0, "late_mirror": 0}

#: tests: ``fn(kind, target, cap) -> sink`` (kind "cells" with an ExpertTierMap, "bound" with the readers' bound tensor); None = the CUDA sinks
SINK_FACTORY: Optional[Callable[[str, Any, int], Any]] = None
_SINKS: Dict[str, Any] = {}
#: review handbacknopause-1108 B1 (memory): sinks ``prepare`` replaced while a post may still reference them -- a post issued from Python at a RUN end is
#: confirmed WITHOUT waiting for its event, a stale post may even be unissued. Their pinned block (the raw H2D is not recorded in torch's pinned cache), device
#: block, graph exec and the map tables the graph scatters into stay alive here until a later post has LANDED (posts are serial: then every older one has
#: completed on the card) -- ``release_retired``
_RETIRED: List[Any] = []
#: the executor whose post is in flight (``loop_step`` confirms per iteration only while this is set: one attribute read otherwise)
PENDING: Dict[str, Any] = {"ex": None}


def reset_for_tests() -> None:
    _SINKS.clear()
    _RETIRED.clear()
    PENDING["ex"] = None
    STATS.update({"posts": 0, "confirmed": 0, "flushed": 0, "fallback": {}, "busy_retries": 0, "deferred": 0, "post_wait": 0, "prepared": 0,
                  "prepare_failed": 0, "lines": 0, "pause_lines": 0, "late_mirror": 0})


def _fe_count(key: str, n: float = 1.0) -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE, "decode_pauses_per_return", 0.0, 0.0, cost="one round-head post (H2D + a captured scatter graph) per commit / land",
                    lower_is_better=True, physics_src="0: the copy needs no stopped round")
        fe.count(FE, key, n)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


# ---------------------------------------------------------------------------------------------------------------------------------------------
# sinks: a pinned host block H2D'd onto a fixed device block (+ a graph behind it)
# ---------------------------------------------------------------------------------------------------------------------------------------------
_CELL_FIELDS = ("layer", "expert", "tier", "slot", "row")


def _layout(cap: int, itemsizes: Sequence[int]) -> Tuple[List[int], int]:
    offs, o = [], 0
    for sz in itemsizes:
        offs.append(o)
        o += ((int(cap) * int(sz) + 63) // 64) * 64
    return offs, o


class CellSink:
    """One ExpertTierMap's cell scatter: ``stage(cells)`` writes the cells (padded with copies of the first one -- the same value written twice) into the
    pinned block and returns the post item (device block, pinned block, bytes, graph). ``host`` / ``dev_addr`` / ``graph`` come from the builder."""

    def __init__(self, cap: int, dtypes: Sequence[Any], host_u8: np.ndarray, src_addr: int, dev_addr: int, graph: int, keep: Sequence[Any] = (),
                 ptrs: Tuple[int, ...] = ()):
        self.cap = int(cap)
        self.dtypes = [np.dtype(d) for d in dtypes]
        self.offs, self.nbytes = _layout(self.cap, [d.itemsize for d in self.dtypes])
        self.host = host_u8
        self.views = [host_u8[o:o + self.cap * d.itemsize].view(d) for o, d in zip(self.offs, self.dtypes)]
        self.src, self.dst, self.graph = int(src_addr), int(dev_addr), int(graph)
        self.keep = list(keep)
        self.ptrs = tuple(ptrs)

    def stage(self, cells: np.ndarray) -> Tuple[int, int, int, int]:
        n = int(cells.shape[0])
        if n < 1 or n > self.cap:
            raise ValueError(f"{n} cells for a sink of {self.cap}")
        for j, v in enumerate(self.views):
            col = cells[:, j].astype(v.dtype)
            v[:n] = col
            v[n:] = col[0]
        return (self.dst, self.src, self.nbytes, self.graph)


class BoundSink:
    """The readers' bound (``live_map.host_slot_rows``): an H2D of the whole small vector, no graph."""

    def __init__(self, n: int, dtype: Any, host: np.ndarray, src_addr: int, dev_addr: int, keep: Sequence[Any] = (), ptrs: Tuple[int, ...] = ()):
        self.n, self.host = int(n), host
        self.dtype = np.dtype(dtype)
        self.src, self.dst = int(src_addr), int(dev_addr)
        self.nbytes = self.n * self.dtype.itemsize
        self.keep = list(keep)
        self.ptrs = tuple(ptrs)

    def stage(self, rows: np.ndarray) -> Tuple[int, int, int, int]:
        self.host[: self.n] = np.asarray(rows).reshape(-1)[: self.n].astype(self.dtype)
        return (self.dst, self.src, self.nbytes, 0)


def _tm_ptrs(tm: Any) -> Tuple[int, ...]:
    try:
        return tuple(int(t.data_ptr()) for t in (tm.tier_of, tm.slot_of, tm.cpu_row))
    except Exception:  # noqa: BLE001
        return ()


def _cuda_cell_sink(tm: Any, cap: int) -> CellSink:
    """Pinned + device blocks and the CAPTURED graph of ``apply_cells``' three ``index_put_`` on ``tm`` (thread-local capture on a private stream under the
    capture gate; the kernels loaded by a warm-up on scratch tensors of the same dtypes -- the live map is never written outside the graph)."""
    import torch

    from flliper.srt.formhp_capture_gate import CAPTURE_GATE, gated_pin
    from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph
    from flliper.srt.speculative.formhp_round_record import graph_exec

    dev = tm.tier_of.device
    tdt = [torch.int64, torch.int64, tm.tier_of.dtype, tm.slot_of.dtype, tm.cpu_row.dtype]
    ndt = [np.int64, np.int64, torch.empty(0, dtype=tdt[2]).numpy().dtype, torch.empty(0, dtype=tdt[3]).numpy().dtype,
           torch.empty(0, dtype=tdt[4]).numpy().dtype]
    offs, nbytes = _layout(cap, [np.dtype(d).itemsize for d in ndt])
    host = gated_pin(torch.zeros, (nbytes,), dtype=torch.uint8, what="hbnp.cells")
    dbuf = torch.zeros(nbytes, dtype=torch.uint8, device=dev)
    dv = [dbuf[o:o + cap * np.dtype(d).itemsize].view(t) for o, d, t in zip(offs, ndt, tdt)]
    li, ei, tv, sv, rv = dv
    zi = torch.zeros(cap, dtype=torch.int64, device=dev)  # warm-up: the same kernels on scratch tables (never the live map outside the graph)
    for t, v in ((tm.tier_of, tv), (tm.slot_of, sv), (tm.cpu_row, rv)):
        torch.zeros((1, 1), dtype=t.dtype, device=dev).index_put_((zi, zi), v)

    def _scatter() -> None:
        tm.tier_of.index_put_((li, ei), tv)
        tm.slot_of.index_put_((li, ei), sv)
        tm.cpu_row.index_put_((li, ei), rv)

    # review handbacknopause-1108 B4: the repo's recovering capture (formhp_commit_graph._TorchGraph: private side stream, thread-local mode, the anchored
    # shared pool) -- a raw CUDAGraph whose body or begin raises leaves the capture open on the scheduler thread (thread-local mode then refuses its unsafe
    # calls) and the default generator in capture mode (pytorch#171263: the draft graph's next replay raises, formb174); _TorchGraph ends / recovers both
    tg = _TorchGraph()
    with CAPTURE_GATE.capture():
        tg.capture(_scatter)
    h = graph_exec(tg._g)
    # the map tables ride in ``keep``: a graph does not own the tensors it scatters into -- a retired sink (moved map) keeps them until its post landed
    return CellSink(cap, ndt, host.numpy(), int(host.data_ptr()), int(dbuf.data_ptr()), h,
                    keep=[host, dbuf, zi, tg, *dv, tm.tier_of, tm.slot_of, tm.cpu_row], ptrs=_tm_ptrs(tm))


def _cuda_bound_sink(t: Any) -> BoundSink:
    import torch

    from flliper.srt.formhp_capture_gate import gated_pin

    if not t.is_contiguous():
        raise ValueError("host_slot_rows is not contiguous")
    host = gated_pin(torch.zeros, (int(t.numel()),), dtype=t.dtype, what="hbnp.bound")
    return BoundSink(int(t.numel()), host.numpy().dtype, host.numpy(), int(host.data_ptr()), int(t.data_ptr()), keep=[host, t], ptrs=(int(t.data_ptr()),))


def _make(kind: str, target: Any, cap: int) -> Any:
    if SINK_FACTORY is not None:
        return SINK_FACTORY(kind, target, cap)
    if kind == "cells":
        return _cuda_cell_sink(target, cap)
    return _cuda_bound_sink(target)


def _pf_view(tm: Any) -> Any:
    return getattr(tm, "_pf_view", None)


def prepare(ex: Any) -> Optional[str]:
    """Outside any RUN (the hand-back gate before the decode batch, scheduler thread): the sinks for the executor's live map, its prefill view and the
    readers' bound -- built once (the graph capture), rebuilt when a table moved. None = ready, else why not (the pause way stays)."""
    if not on():
        return "off"
    try:
        tm = getattr(ex, "live_map", None)
        if tm is None:
            return "no live map"
        cap = max(64, int(getattr(ex, "max_cells", 0) or 0))
        if _SINKS.get("tm") is not tm or _SINKS.get("cap") != cap or getattr(_SINKS.get("cells"), "ptrs", ()) != _tm_ptrs(tm):
            _retire_all()
            _SINKS.update({"tm": tm, "cap": cap, "cells": _make("cells", tm, cap)})
            STATS["prepared"] += 1
        pfv = _pf_view(tm)
        if pfv is None:
            _retire(_SINKS.pop("pf", None))
            _SINKS.pop("pfv", None)
        elif _SINKS.get("pfv") is not pfv or getattr(_SINKS.get("pf"), "ptrs", ()) != _tm_ptrs(pfv):
            _retire(_SINKS.get("pf"))
            _SINKS["pfv"], _SINKS["pf"] = pfv, _make("cells", pfv, cap)
        hs = getattr(tm, "host_slot_rows", None)
        if hs is None:
            _retire(_SINKS.pop("bound", None))
        elif getattr(_SINKS.get("bound"), "ptrs", ()) != (int(hs.data_ptr()),):
            _retire(_SINKS.get("bound"))
            _SINKS["bound"] = _make("bound", hs, cap)
        return None
    except Exception as exc:  # noqa: BLE001 -- the pause way stays, named once
        STATS["prepare_failed"] += 1
        _retire_all()
        if STATS["prepare_failed"] == 1:
            logger.warning("%s prepare failed (%s: %s): the hand-back keeps the round-boundary pause (named once)", MARK, type(exc).__name__, exc)
        return f"prepare failed: {type(exc).__name__}"


def _retire(sink: Any) -> None:
    if sink is not None:
        _RETIRED.append(sink)


def _retire_all() -> None:
    for k in ("cells", "pf", "bound"):
        _retire(_SINKS.get(k))
    _SINKS.clear()


def release_retired(drv: Any) -> int:
    """Free the sinks ``prepare`` replaced, once ``drv``'s last post has LANDED (issued and its event complete; posts are serial, so every post that could
    reference a retired sink has completed on the card). Returns how many were freed."""
    if not _RETIRED or not drv.post_landed():
        return 0
    n = len(_RETIRED)
    _RETIRED.clear()
    return n


def _sinks_valid(ex: Any) -> Optional[str]:
    tm = getattr(ex, "live_map", None)
    if _SINKS.get("tm") is not tm or _SINKS.get("cells") is None:
        return "unprepared"
    if getattr(_SINKS["cells"], "ptrs", ()) != _tm_ptrs(tm):
        return "map moved"
    pfv = _pf_view(tm)
    if pfv is not None and (_SINKS.get("pfv") is not pfv or getattr(_SINKS.get("pf"), "ptrs", ()) != _tm_ptrs(pfv)):
        return "prefill view unprepared"
    hs = getattr(tm, "host_slot_rows", None)
    if hs is not None and getattr(_SINKS.get("bound"), "ptrs", ()) != (int(hs.data_ptr()),):
        return "bound unprepared"
    return None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the route of one serve: staged items + what follows the card
# ---------------------------------------------------------------------------------------------------------------------------------------------
class Route:
    """What one nopause serve stages: post items (in order) and the confirms (host mirrors, books) that follow the post's EVENT."""

    def __init__(self, drv: Any):
        self.drv = drv
        self.items: List[Tuple[int, int, int, int]] = []
        self.confirms: List[Callable[[], Any]] = []
        self.used: set = set()
        self.cells = 0
        self.h2d_bytes = 0
        self.fill_bytes = 0
        self.what: List[str] = []
        self.need_pause: Optional[str] = None   # a step this post cannot carry (the pause way serves it)
        #: review A2: the edits as Python would make them -- the way out when the post can never be issued (a driver error): applied at a boundary
        self.edits: List[Tuple[Any, ...]] = []
        self.state: Dict[str, bool] = {"python": False}

    def can_land(self, n_cells: int, pf: bool = True, rows: Sequence[Tuple[int, int]] = ()) -> Optional[str]:
        """Why a land of ``n_cells`` cannot go into this post (None = it can): "used" = a land is already staged (defer to the next post), else a pause reason.

        ``rows`` (v100-1225): the (layer, CPU row) its experts come from. The record of a land goes to the cards at once, the 5090's own table follows at the head of the next round the engine has not launched: for the
        rounds between, the cards are ahead. That is nothing to them as long as they have no part in an expert in host RAM. One that a 3080 computes out of it (FORMHP-ZC) would be computed by nobody then: the 5090
        leaves his row to the card, the card finds him on the 5090. Such a land takes the round boundary: record and table before the same round (test_formhp_return_in_run_1225)."""
        if "cells" in self.used:
            return "used"
        if rows:
            from flliper.srt.layers.moe import formhp_zc as _zc

            if _zc.partner_rows(rows):
                return _zc.PARTNER_ROWS_WHY
        cap = int(_SINKS.get("cap", 0) or 0)
        if n_cells > cap:
            return f"land of {n_cells} cells > staged block {cap}"
        if len(self.items) + 2 > 8:
            return "post items full"
        return None

    def bound(self, rows: np.ndarray) -> None:
        sk = _SINKS.get("bound")
        if sk is None or "bound" in self.used:
            raise RuntimeError("readers' bound: no sink / staged twice")
        self.used.add("bound")
        self.edits.append(("bound", np.array(rows, copy=True)))
        it = sk.stage(rows)
        self.items.append(it)
        self.h2d_bytes += int(it[2])
        self.what.append("bound")

    def cells_edit(self, tm: Any, cells: np.ndarray) -> Callable[[], None]:
        """``apply_cells(tm, cells, non_blocking=True)`` split: the checks now (same refusals), the device edit of ``tm`` and its prefill view staged, the host
        side (note_cells of both, the provenance) returned as the confirm."""
        from flliper.srt.layers.moe.formhp_control import CELL_WORDS, FormhpControlError, _prov_note, check_row_bound, dedupe_last

        cells = dedupe_last(np.asarray(cells, np.int32).reshape(-1, CELL_WORDS))
        check_row_bound(tm, cells)
        if int(cells[:, 0].min()) < 0 or int(cells[:, 0].max()) >= tm.num_layers or int(cells[:, 1].min()) < 0 \
                or int(cells[:, 1].max()) >= tm.num_experts:
            raise FormhpControlError(f"a published cell lies outside the {tm.num_layers} x {tm.num_experts} map")
        self.used.add("cells")
        self.edits.append(("cells", tm, np.array(cells, copy=True)))
        it = _SINKS["cells"].stage(cells.astype(np.int64))
        self.items.append(it)
        self.h2d_bytes += int(it[2])
        pfv = _pf_view(tm)
        pf_cells = None
        if pfv is not None:
            copies = getattr(tm, "_pf_copies", {}) or {}
            keep = np.asarray([int(c[1]) not in copies.get(int(c[0]), {}) for c in cells], dtype=bool)
            if not keep.all() and not getattr(tm, "_pf_moved_said", False):
                tm._pf_moved_said = True
                logging.getLogger("flliper.srt.layers.moe.formhp_control").warning(
                    "FORMHP-CONTROL a table record moves an expert that has a prefill copy: its prefill hits stay on the copy (the V100 seats are static; "
                    "named once)")
            if keep.any():
                pf_cells = cells[keep]
                it2 = _SINKS["pf"].stage(pf_cells.astype(np.int64))
                self.items.append(it2)
                self.h2d_bytes += int(it2[2])
        self.cells += int(cells.shape[0])
        self.what.append("cells")

        state = self.state

        drv = self.drv

        def _host() -> None:
            try:
                if state["python"]:
                    return   # review A2: apply_cells of the way out noted them already
                note = getattr(tm, "note_cells", None)
                if note is not None:
                    note(cells)
                if pf_cells is not None:
                    n2 = getattr(pfv, "note_cells", None)
                    if n2 is not None:
                        n2(pf_cells)
                _prov_note(cells, int(tm.num_layers))
            finally:
                # formhp-tiermap-1109 F3: the host tables hold the cells now -- the record this land announced (publish_after) is no longer posted. A
                # flushed confirm (stream order, the event may be out: confirm(flushed=True)) leaves the overlay open until the post's event completes
                # (idempotent -- open longer costs a later COMMIT only); the way out of a failed post (Python applied the cells) and the event-gated
                # confirm close at once
                from flliper.srt.layers.moe.formhp_control import post_close

                landed = None if state["python"] else getattr(drv, "post_landed", None)
                post_close(tm, landed)

        return _host


def digest_after(tm: Any, cells: np.ndarray) -> Optional[bytes]:
    """``tier_map_digest(tm, prefer_host=True)`` of the map AFTER ``cells`` -- from a copy of the host tables (no device read, the host tables untouched until
    the confirm). None = no host copy yet / host digests off (then the pause way: the device is not at the new map yet).
    formhp-tiermap-1109 F1: ONE hash code -- ``formhp_control.tier_map_digest(.., extra=cells)`` (the same function every other sender digests with, which
    also includes a record whose host edit is still posted)."""
    try:
        from flliper.srt.layers.moe.formhp_control import _host_digest_on, tier_map_digest

        if not _host_digest_on() or getattr(tm, "_host_tabs", None) is None:
            return None
        return tier_map_digest(tm, prefer_host=True, extra=np.asarray(cells, np.int64).reshape(-1, 5))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the serve (loop_step, inside a RUN, instead of the pause)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _consumed(drv: Any) -> int:
    try:
        return int(drv.consumed.value)
    except Exception:  # noqa: BLE001
        return -1


def pause_reason(ex: Any, drv: Any) -> Optional[str]:
    """Why the ready step of the return needs the round-boundary pause NOW (None = it can go beside the decode). Reads only."""
    if not on():
        return "off"
    if getattr(drv, "post", None) is None:
        return "no post op"
    from flliper.srt import formhp_handback_side as _hbs

    if _hbs.pending() and _hbs.result_for_pending():
        return "side result"           # room()'s second phase (the shrink, the map-up submit): stage 2, still the pause
    if ex.__dict__.get("_alias_wake") and getattr(ex, "serve_open", lambda: True)():   # Review A low: a wake left behind with nothing open to serve forces no pause
        return "alias wake"            # formhp-alias-busy-1112 F3: room()'s decision again after a pool-side event (the give-back stood on the alias): the pause way serves it
    why = _sinks_valid(ex)
    if why:
        return why
    if getattr(ex, "publish_after", None) is None:
        return "no digest-after publish"
    if getattr(getattr(ex, "live_map", None), "_host_tabs", None) is None:
        return "no host tables"
    try:
        from flliper.srt.layers.moe.formhp_control import _host_digest_on

        if not _host_digest_on():
            return "host digest off"
    except Exception:  # noqa: BLE001
        return "no host digest"
    m = ex.__dict__.get("_mapup")
    if m is not None and ex._mapup_commit_ready(m):
        has_g = getattr(getattr(ex, "arena", None), "has_guards", None)
        if callable(has_g) and has_g():
            return "map-up with guard rows"
    if not ex._fill_async_ok():
        return "synchronous fill"
    return None


def try_serve(ex: Any, drv: Any) -> Tuple[bool, str]:
    """``loop_step`` with a flagged return step inside a RUN: (True, what) = handled WITHOUT a pause (served into a post, or nothing to do until an event:
    the post's card completion, the next consumed round after a busy land); (False, why) = the pause way."""
    pend = ex.__dict__.get("_land_post")
    if pend is not None:
        confirm(ex)
        if ex.__dict__.get("_land_post") is not None:
            return True, "post in flight"
    busy_at = ex.__dict__.get("_np_busy_round")
    if busy_at is not None and getattr(drv, "post", None) is not None and on():
        if _consumed(drv) <= int(busy_at):
            return True, "busy: waits for the next round"   # (first: two reads per iteration while a busy land waits for its round)
        rn = getattr(ex, "ready_nowait", None)
        if callable(rn):
            # review A4: the channel is asked FIRST (no wait) -- fill_free's head (ahead_stop_nowait: the KV-AHEAD / room copies' stop flags) runs only for a
            # land that can go; a busy channel waits for the next consumed round without touching the copies (the relocation is never braked)
            b = rn()
            if b and not str(b).startswith(("lane gate", "a round is in flight")):
                ex._np_busy_round = _consumed(drv)
                STATS["busy_checks"] = int(STATS.get("busy_checks", 0)) + 1
                return True, "busy: the channel is still taken"
    why = pause_reason(ex, drv)
    if why is not None:
        return False, why
    if not drv.post_landed():
        STATS["post_wait"] += 1
        return True, "post landing"
    release_retired(drv)   # review B1: the replaced sinks go only now (the last post that could reference them has landed)
    route = Route(drv)
    t0 = time.perf_counter()
    ex._np_route = route
    err: Optional[BaseException] = None
    did = None
    try:
        did = ex.handback_serve_nopause()
    except BaseException as exc:  # noqa: BLE001 -- what was staged before it is posted (a committed bound must reach the card), then raised
        err = exc
    finally:
        ex._np_route = None
    need = getattr(route, "need_pause", None)
    if route.items:
        # formhp-round-stamp-1111 step 2 + review B1' : the post carries horizon(1) -- the head AFTER the next one, unstRICT. A healthy post
        # meets that head exactly (no late count); a missed head (GIL, engine elsewhere) still gets the post out at the head it reaches --
        # counted late there -- and never strands. With horizon(0) nearly every post would read late and the late/deferred counters would be worthless.
        hp = getattr(drv, "post_stamp_horizon", None)
        seq = drv.post_submit(route.items, hp(1) if callable(hp) else 0)
        if seq is None:
            # post_landed() was checked above and nothing else submits on this thread: a refusal here is a defect (the books would run ahead of the card)
            logger.error("%s DEFECT post refused after the serve staged %s: the edit is issued from the books' confirm path at the next pause / RUN end", MARK,
                         ",".join(route.what))
        ex._land_post = {"seq": seq, "drv": drv, "confirms": list(route.confirms), "t_submit": time.perf_counter(), "round_submit": _consumed(drv), "serve_ms": (time.perf_counter() - t0) * 1e3,
                         "what": ",".join(route.what), "cells": route.cells, "h2d_bytes": route.h2d_bytes, "fill_bytes": route.fill_bytes,
                         "items": len(route.items), "items_list": list(route.items), "orphan": seq is None, "edits": list(route.edits),
                         "state": route.state, "errors0": int(drv.post.errors)}
        PENDING["ex"] = ex
        STATS["posts"] += 1
        _fe_count("posts")
        if seq is None:
            confirm(ex)  # issued by the next flush (pause / RUN end); the books stay with it
    elif route.confirms:
        for fn in route.confirms:
            fn()
    if err is not None:
        raise err
    if need:
        return False, str(need)
    return True, did or "nothing ready"


def _fallback(why: str) -> None:
    fb = STATS["fallback"]
    fb[why] = fb.get(why, 0) + 1
    _fe_count("pause_fallbacks")


def note_busy(ex: Any) -> None:
    """A land inside a nopause serve found the record channel busy: the next try is at the next consumed round (the peers ack at their round start)."""
    route = ex.__dict__.get("_np_route")
    if route is None:
        return
    ex._np_busy_round = _consumed(route.drv)
    STATS["busy_retries"] += 1
    _fe_count("busy_retries")


def confirm(ex: Any, *, flushed: bool = False) -> bool:
    """The pending post's books and host mirrors. Inside a RUN: once the card has done the edit (``post_landed``: issued AND its event complete). At a pause /
    a RUN end (``flushed``: Python issued it there, or the engine did earlier): after STREAM ORDER, not the event -- every reader of the map runs on the forward
    stream behind the post (review A1), the next memory withdrawal (lend -> demotion by apply_cells in the forward context -> fence -> unmap) is stream-ordered
    after it, and no round is in flight that could still read the old host mirrors. A map reader on ANOTHER stream must wait for the post's event
    (``RunDriver._post_ev``). A post that can never be issued (a driver error, review A2) is applied by Python at the boundary instead (``_python_apply``) --
    never a return held open for good. True = confirmed now."""
    pend = ex.__dict__.get("_land_post")
    if pend is None:
        return False
    from flliper.srt.speculative.formhp_round_run import at_rest

    drv = pend["drv"]
    if pend.get("seq") is None:
        # never reached the post words: issue it by the books' own route -- only where no engine op runs
        if not at_rest(drv):
            return False
        if not drv.post_submit(_restage(ex, pend)):
            return False
        pend["seq"] = int(drv.post.seq)
        drv.post_flush("orphan")
        flushed = True
    if int(drv.post.done) < int(pend["seq"]):
        at_bnd = at_rest(drv)      # (at a pause with rounds still under way the host mirrors below would change under them)
        if at_bnd:
            # formhp-round-stamp-1111 step 2: the stamp missed its head (the engine counted 'late') -- the boundary issues it by name
            drv.post_flush("late" if getattr(drv, "post_late", None) is not None and drv.post_late() else "confirm")
            flushed = True
        if int(drv.post.done) < int(pend["seq"]):
            if not (at_bnd and int(drv.post.errors) > int(pend.get("errors0", 0)) and _python_apply(ex, pend, drv)):
                return False
    if not flushed and not drv.post_landed():
        return False
    ex._land_post = None
    PENDING["ex"] = None
    t_c = time.perf_counter()
    for fn in pend["confirms"]:
        fn()
    STATS["confirmed"] += 1
    if flushed:
        STATS["flushed"] += 1
        _fe_count("flushed")
    _line(ex, pend, drv, (t_c - pend["t_submit"]) * 1e3, flushed)
    try:
        if getattr(ex, "_handback", None) is not None:
            ex.handback_check()
        elif getattr(ex, "_owed_tail", None) is not None:
            ex.owed_tail_check()
    except Exception as exc:  # noqa: BLE001 -- the next safe point checks again
        logger.warning("%s check after the confirm failed: %s: %s", MARK, type(exc).__name__, exc)
    return True


def _python_apply(ex: Any, pend: Dict[str, Any], drv: Any) -> bool:
    """review A2: the post failed on the driver (``post.errors`` rose since its submit) and no engine op can run: its edits go the way Python makes them
    (the readers' bound, then ``apply_cells`` -- live map, prefill view, host notes), the post words are closed (done = seq) and the books follow. Named."""
    try:
        from flliper.srt.layers.moe.formhp_control import apply_cells

        for ed in pend.get("edits") or ():
            if ed[0] == "bound":
                t = getattr(_SINKS.get("tm"), "host_slot_rows", None)
                if t is not None:
                    import torch

                    t.copy_(torch.from_numpy(np.asarray(ed[1]).copy()).to(t.dtype))
            elif ed[0] == "cells":
                apply_cells(ed[1], ed[2])
        st = pend.get("state")
        if isinstance(st, dict):
            st["python"] = True
        drv.post.done = int(drv.post.seq)
        STATS["python_apply"] = int(STATS.get("python_apply", 0)) + 1
        _fe_count("python_apply")
        logger.error("%s DEFECT post_failed seq=%s errors=%d last_rc=%d: the post could not be issued -- its edits applied by Python at the boundary, the books "
                     "follow (n=%d)", MARK, pend.get("seq"), int(drv.post.errors), int(drv.post.last_rc), STATS["python_apply"])
        return True
    except Exception as exc:  # noqa: BLE001 -- named; the return stays open, the next boundary tries again
        logger.error("%s DEFECT post_failed and the Python way out raised %s: %s", MARK, type(exc).__name__, exc)
        return False


def _restage(ex: Any, pend: Dict[str, Any]) -> List[Tuple[int, int, int, int]]:
    return list(pend.get("items_list") or [])


def iteration() -> None:
    """``loop_step``, every iteration inside a RUN: the post in flight is confirmed the iteration its event has completed. One dict read while none is."""
    ex = PENDING["ex"]
    if ex is not None:
        if ex.__dict__.get("_land_post") is None:
            PENDING["ex"] = None
        else:
            confirm(ex)


def at_boundary(drv: Any, why: str) -> None:
    """A pause boundary of ``drv`` (the engine waits at its pause op, before the post op) or its RUN's end: a pending post goes out from Python BEFORE any
    other map edit of the scheduler thread (the swap commit §14, the mapper §17, the next pass) and its books / host mirrors follow at once -- no round is in
    flight on the card that could still read the old host mirrors (every issued round is consumed)."""
    try:
        if getattr(drv, "post", None) is not None and drv.post_pending():
            drv.post_flush(why)
        ex = PENDING["ex"]
        if ex is not None and (ex.__dict__.get("_land_post") or {}).get("drv") is drv:
            confirm(ex, flushed=True)
    except Exception as exc:  # noqa: BLE001 -- named; the next settle confirms
        logger.error("%s DEFECT at_boundary(%s) raised %s: %s", MARK, why, type(exc).__name__, exc)


def settle(ex: Any) -> Optional[str]:
    """Any Python map edit / books of the executor first: a pending post is issued (where no engine op runs) and confirmed. Returns "pending" while it is in
    flight beside a running round (the caller defers), None when nothing is pending any more."""
    if ex.__dict__.get("_land_post") is None:
        return None
    if confirm(ex):
        return None
    return "pending"


def hb_pauses(ex: Any) -> int:
    hb = getattr(ex, "_handback", None)
    return int(hb.get("np_pauses", 0)) if isinstance(hb, dict) else 0


def note_pause(ex: Any, why: str) -> None:
    """A round-boundary pause served the return (``why`` = the last reason :func:`try_serve` gave): counted per reason, on the open hand-back (the line's
    decode_pauses) and named (first 3, then every 32nd)."""
    _fallback(why)
    hb = getattr(ex, "_handback", None)
    if isinstance(hb, dict):
        hb["np_pauses"] = int(hb.get("np_pauses", 0)) + 1
        hb.setdefault("np_pause_why", {})
        hb["np_pause_why"][why] = hb["np_pause_why"].get(why, 0) + 1
    STATS["pause_lines"] += 1
    n = STATS["pause_lines"]
    if n <= 3 or n % 32 == 0:
        logger.info("%s way=pause why=%s n=%d (the return's step needs the round-boundary pause: %s; fallbacks %s)", MARK, why, n,
                    "switch off" if why == "off" else "not covered by the round-head post", _fb_str())


def _fb_str() -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(STATS["fallback"].items())) or "-"


def _line(ex: Any, pend: Dict[str, Any], drv: Any, land_ms: float, flushed: bool) -> None:
    STATS["lines"] += 1
    p = drv.post
    rnd = int(p.round) if p is not None else 0
    # review handbacknopause-1108 B5: rounds from the submit to the issuing round head (the post's wait for the engine; -1 = issued by Python) and the
    # post words' error count / last code (-1017 or the driver's) -- before, neither was in any line
    rs = int(pend.get("round_submit", -1) if pend.get("round_submit") is not None else -1)
    r2i = (rnd - 1 - rs) if (rnd and rs >= 0) else -1
    logger.info("%s way=nopause what=%s seq=%s issued_at=%s rounds_to_issue=%d post_errors=%d last_rc=%d items=%d cells=%d h2d_bytes=%d fill_bytes=%d "
                "serve_ms=%.1f land_ms=%.1f decode_pauses=%d "
                "(Soll 0) posts=%d confirmed=%d flushed=%d busy_retries=%d fallbacks=%s post_ns_max=%d (formhp-handbacknopause-1108: the commit / land "
                "beside the decode, its device edit issued by the engine at a round head; FLLIPER_FORMHP_HANDBACK_NOPAUSE=0 = the pause)", MARK, pend["what"],
                pend["seq"], ("round %d" % (rnd - 1)) if rnd else ("python:" + ("flush" if flushed else "?")), r2i,
                int(p.errors) if p is not None else 0, int(p.last_rc) if p is not None else 0, int(pend["items"]), int(pend["cells"]),
                int(pend["h2d_bytes"]), int(pend["fill_bytes"]), float(pend["serve_ms"]), land_ms, hb_pauses(ex), STATS["posts"], STATS["confirmed"],
                STATS["flushed"], STATS["busy_retries"], _fb_str(), int(p.ns_max) if p is not None else 0)
    try:
        from flliper.srt import feature_effect as fe

        _fe_count("confirmed")
        fe.observe(FE, float(hb_pauses(ex)))
        fe.observe(FE, land_ms, key="land_ms")
        fe.observe(FE, float(pend["serve_ms"]), key="serve_ms")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def stats_str() -> str:
    return (f"posts={STATS['posts']} confirmed={STATS['confirmed']} flushed={STATS['flushed']} busy_retries={STATS['busy_retries']} "
            f"post_wait={STATS['post_wait']} fallbacks={_fb_str()}")
