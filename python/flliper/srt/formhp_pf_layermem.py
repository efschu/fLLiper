# SPDX-License-Identifier: Apache-2.0
"""formhp-paket-b-1104 FORMHP-PF-LAYERMEM: what a prefill pass really holds per row, layer by layer.

At the entry of every MoE window of a prefill pass (``formhp_worker_forward._window``, T wider than the door) the caching allocator's host-side
counters are read -- ``memory_allocated`` and ``max_memory_allocated`` (no device sync, no stream wait: the allocator books at allocation time).
One line per pass (at most every LINE_EVERY_S) against the geometry:

  FORMHP-PF-LAYERMEM rows=T layers=L held_across_layers=<alloc(entry L-1) - alloc(entry 0)> MiB (<per row>) peak_over_start=<running peak at the
  last entry - allocated at entry 0> MiB (<per row>) step_p50=<median per-layer allocated step> MiB physics=<0.05-0.15> MiB/row

* ``held_across_layers`` > 0 per row = buffers a layer leaves alive for the next (never reused): the first suspect;
* ``peak_over_start`` per row = the tensors of the pass (one layer live + what is held) -- the measured counterpart of the geometry's 0.05-0.15
  MiB/row (Qwen3.8-Flash-Next config.json, bf16, one layer live);
* the reserved growth of the same pass is on FORMHP-PFPOOL PASS (pool_after / active_peak / pending_free): the allocator's share is the
  difference.

formhp-pfree-1104 (Paket pfree, the step that decides it): every STATS_EVERY-th prefill pass also reads ``torch.cuda.memory_stats`` (host
counters, no sync) at each window entry -- ``active - allocated`` (blocks freed but held by record_stream events: PENDING), ``inactive_split``
(free bytes inside segments that hold live blocks: the FRAGMENTATION) and ``reserved``. 230bj's 130 fresh passes priced 0.765 MiB/row against
0.400 allocated: 0.252 pending + 0.113 split. A pending figure that GROWS with the layer index is host lead over the consuming stream (the
record_stream sites of formhp_exchange / worker_forward hold a layer's buffers until the compute stream passes them); a FLAT one is a per-layer
transient on a side stream; a large split with little pending is the allocator's segment cutting. The line names which -- and so whether an
event-ordered buffer ring (same lifetime, exact fit: only the split shrinks) or a bounded host lead (shorter lifetime: the pending shrinks) is
the fix. ``FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY`` (default 4; 0 = no stats).

Switch ``FLLIPER_FORMHP_PF_LAYERMEM`` (default ON). Cost: one raw read of the host counters per layer of a prefill pass (:func:`_two`), one line per pass at most
every LINE_EVERY_S. Fremdprojekte: torch.cuda.memory_stats / memory._record_memory_history (BSD-3, PyTorch) -- the snapshot path exists here
(formhp_owed_alloc) but costs a stack walk per allocation; the two counters are the cheap subset this question needs.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF-LAYERMEM"
MIB = float(1 << 20)
LINE_EVERY_S = 10.0
#: the geometry's one-layer activation transient per row, bf16 (lower / upper end)
PHYS_LO_MIB_PER_ROW, PHYS_HI_MIB_PER_ROW = 0.05, 0.15

_REC: Dict[str, Any] = {"rows": 0, "round": None, "alloc": [], "peak": [], "said_t": -1e18, "lines": 0, "passes": 0, "stats": [],
                        "sampled": False, "stats_ns": 0, "full": False, "sampled_n": 0, "layers": 0}
STATS_EVERY_DEFAULT = 4
#: formhp-statsus-1104: window entries a sampled pass reads ``memory_stats`` at (first / middle / last layer)
STATS_POINTS_DEFAULT = 3
#: formhp-statsus-v2-1104 (review harmfloor-review-1104 stats_us FIX): every Nth SAMPLED pass reads the FULL profile (every window entry); the first
#: sampled pass of a boot is a full one. pending_kind is judged from full profiles only -- with 3 points the maxima are lower bounds and the verdict
#: can flip (reviewer repros s1 rise-then-fall: per_layer_side -> host_lead; s2 split peak between the points: fragmentation -> per_layer_side)
STATS_FULL_EVERY_DEFAULT = 8
#: the clock the stats reads are timed with (a hook for the tests)
_now_ns = time.perf_counter_ns
#: a pending figure whose rise over the pass's layers is at least this share of its maximum "grows with the layers" (host lead)
PENDING_GROW_FRAC = 0.5


def on() -> bool:
    raw = str(os.environ.get("FLLIPER_FORMHP_PF_LAYERMEM", "") or "").strip().lower()
    return not raw or raw not in ("0", "false", "off", "no")


def stats_every() -> int:
    try:
        return max(0, int(str(os.environ.get("FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY", "") or STATS_EVERY_DEFAULT).strip()))
    except ValueError:
        return STATS_EVERY_DEFAULT


def _alloc_stats(torch_cuda: Any) -> Optional[Dict[str, int]]:
    """The allocator's host counters this instrument needs (``memory_stats``: no device call). None when unreadable."""
    try:
        st = torch_cuda.memory_stats()
        return {"active": int(st.get("active_bytes.all.current", 0)), "alloc": int(st.get("allocated_bytes.all.current", 0)),
                "split": int(st.get("inactive_split_bytes.all.current", 0)), "reserved": int(st.get("reserved_bytes.all.current", 0))}
    except Exception:  # noqa: BLE001
        return None


def _two(torch_cuda: Any) -> Tuple[int, int]:
    """(allocated, its peak) of the current card: one raw read (qwen-1224: the two public readers were 0.24 ms a window entry, 11.7 ms of a 225 ms pass of 200 rows), a stand-in's own readers elsewhere."""
    t = sys.modules.get("torch")
    if t is not None and torch_cuda is getattr(t, "cuda", None):
        from flliper.srt import formhp_side_mem as _sm

        raw = _sm.raw_counters(t)
        if raw is not None:
            try:                                             # FORMHP-POOL-TIME: when, and what torch holds of the driver by now, out of the same read
                from flliper.srt import formhp_pool_time as _pt

                _pt.look(int(raw["reserved_bytes"]["all"]["current"]))
            except Exception:  # noqa: BLE001 -- another instrument's fault is not this one's
                pass
            v = raw["allocated_bytes"]["all"]
            return int(v["current"]), int(v["peak"])
    return int(torch_cuda.memory_allocated()), int(torch_cuda.max_memory_allocated())


def stats_summary(rows: int, stats: List[Dict[str, int]], stats_ns: int = 0) -> Optional[Dict[str, float]]:
    """``pending`` (active - allocated) and ``split`` per window entry of one sampled pass: first / last / max (MiB, per row), the rise over the
    layers and the reserved growth; None with fewer than two readings."""
    if int(rows) <= 0 or len(stats) < 2:
        return None
    pend = [max(0, s["active"] - s["alloc"]) / MIB for s in stats]
    split = [max(0, s["split"]) / MIB for s in stats]
    pmax = max(pend)
    rise = pend[-1] - pend[0]
    grows = pmax > 0 and rise >= PENDING_GROW_FRAC * pmax
    return {"pend_first": pend[0], "pend_last": pend[-1], "pend_max": pmax, "pend_max_row": pmax / rows, "pend_rise": rise,
            "pend_grows": float(grows), "split_max": max(split), "split_max_row": max(split) / rows,
            "reserved_growth": (stats[-1]["reserved"] - stats[0]["reserved"]) / MIB,
            "stats_us": float(stats_ns) / 1e3, "stats_reads": float(len(stats))}


def stats_text(s: Dict[str, float]) -> str:
    full = bool(s.get("full", 1.0))
    kind = ("lower-bound (3 read points: pending_max / inactive_split_max are lower bounds, the verdict comes from the profile=full lines)"
            if not full else
            "host_lead (pending grows with the layers: bound the lead)" if s["pend_grows"] else
            "per_layer_side (flat pending)" if s["pend_max_row"] >= s["split_max_row"] else "fragmentation (split > pending)")
    entries, layers = int(s.get("entries", 0) or 0), int(s.get("layers", 0) or 0)
    # review (nachrangig): in the wavefront form the layer index repeats per range -- first / last of a 3pt profile are range-mixed
    ranges = (f" ranges={entries / layers:.1f} (wavefront: the layer index repeats per range, first / last are range-mixed)"
              if layers > 0 and entries > layers else "")
    return (f" pending_first={s['pend_first']:.0f} pending_last={s['pend_last']:.0f} pending_max={s['pend_max']:.0f} MiB "
            f"({s['pend_max_row']:.3f}/row) inactive_split_max={s['split_max']:.0f} MiB ({s['split_max_row']:.3f}/row) "
            f"reserved_growth={s['reserved_growth']:.0f} MiB profile={'full' if full else '3pt'}{ranges} pending_kind={kind} stats_us={s.get('stats_us', 0.0):.0f} "
            f"({int(s.get('stats_reads', 0))} reads, {s.get('stats_us', 0.0) / max(1.0, s.get('stats_reads', 1.0)):.1f} us each: the price of this "
            f"instrument on the scheduler thread) (memory_stats at the first / middle / last window entry of every "
            f"{stats_every()}th pass, at EVERY entry of every {stats_full_every()}th sampled pass: profile=full; formhp-pfree-1104, "
            f"formhp-statsus-v2-1104)")


def summary(rows: int, alloc: List[int], peak: List[int]) -> Optional[Dict[str, float]]:
    """The figures of one pass from its per-layer readings (None with fewer than two layers)."""
    if int(rows) <= 0 or len(alloc) < 2 or len(peak) != len(alloc):
        return None
    held = float(alloc[-1] - alloc[0])
    pk = float(max(peak) - alloc[0])
    steps = sorted(float(b - a) for a, b in zip(alloc[:-1], alloc[1:]))
    med = steps[len(steps) // 2]
    return {"rows": float(rows), "layers": float(len(alloc)), "held_mib": held / MIB, "held_per_row": held / MIB / rows,
            "peak_mib": pk / MIB, "peak_per_row": pk / MIB / rows, "step_p50_mib": med / MIB}


def line(s: Dict[str, float]) -> str:
    verdict = ("held_across_layers" if s["held_per_row"] > PHYS_HI_MIB_PER_ROW else
               "above_physics" if s["peak_per_row"] > PHYS_HI_MIB_PER_ROW else "within_physics")
    return (f"{MARK} rows={int(s['rows'])} layers={int(s['layers'])} held_across_layers={s['held_mib']:.0f} MiB ({s['held_per_row']:.3f}/row) "
            f"peak_over_start={s['peak_mib']:.0f} MiB ({s['peak_per_row']:.3f}/row) step_p50={s['step_p50_mib']:.1f} MiB "
            f"physics={PHYS_LO_MIB_PER_ROW}-{PHYS_HI_MIB_PER_ROW} MiB/row verdict={verdict} (allocator host counters at each MoE window entry, no "
            f"sync; the pool's reserved growth: FORMHP-PFPOOL PASS; formhp-paket-b-1104)")


def _flush(now: float) -> Optional[str]:
    s = summary(int(_REC["rows"]), list(_REC["alloc"]), list(_REC["peak"]))
    ss = stats_summary(int(_REC["rows"]), list(_REC["stats"]), int(_REC["stats_ns"])) if _REC["sampled"] else None
    if ss is not None:
        ss["full"] = float(bool(_REC["full"]))
        ss["entries"], ss["layers"] = float(len(_REC["alloc"])), float(int(_REC["layers"] or 0))
    _REC["alloc"], _REC["peak"], _REC["rows"], _REC["stats"], _REC["sampled"], _REC["stats_ns"] = [], [], 0, [], False, 0
    _REC["full"], _REC["layers"] = False, 0
    if s is None or (ss is None and now - float(_REC["said_t"]) < LINE_EVERY_S):
        return None  # formhp-pfree-1104: a sampled pass always gets its line (they are every STATS_EVERY-th pass already)
    _REC["said_t"] = float(now)
    _REC["lines"] = int(_REC["lines"]) + 1
    text = line(s) + (stats_text(ss) if ss is not None else "")
    logger.info(text)
    if ss is not None:  # formhp-pendfree-1104: FEATURE-EFFECT pendfree from this sampled pass's pending profile
        try:
            from flliper.srt import formhp_pendfree as _pfr

            _pfr.note_pass_profile(int(s["rows"]), ss)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    return text


def stats_layer(layer: int, layers: int) -> bool:
    """formhp-statsus-1104 (230bq: ``stats_us=5088 (48 reads, 106.0 us each)``, up to 45 ms per sampled pass on the scheduler thread): a sampled
    pass reads ``memory_stats`` at THREE window entries -- the first, the middle and the last layer of the pass (``layers`` = the round's layers);
    first / last carry the pending rise (host lead vs flat), the three the max of pending and split. ``layers`` <= 0 (unknown): every entry, as
    before. ``FLLIPER_FORMHP_PF_LAYERMEM_STATS_POINTS`` (default 3; 0 = every entry)."""
    pts = stats_points()
    if int(layers) <= 0 or pts <= 0 or int(layers) <= pts:
        return True
    last = int(layers) - 1
    if pts == 1:
        return int(layer) == last
    marks = {round(i * last / (pts - 1)) for i in range(pts)}
    return int(layer) in marks


def stats_full_every() -> int:
    """formhp-statsus-v2-1104: every Nth sampled pass reads every window entry (``FLLIPER_FORMHP_PF_LAYERMEM_STATS_FULL_EVERY``, default 8;
    1 = every sampled pass full; 0 = never full -- then every sampled line says ``pending_kind=lower-bound``)."""
    try:
        return max(0, int(float(str(os.environ.get("FLLIPER_FORMHP_PF_LAYERMEM_STATS_FULL_EVERY", "") or STATS_FULL_EVERY_DEFAULT).strip())))
    except ValueError:
        return STATS_FULL_EVERY_DEFAULT


def stats_points() -> int:
    try:
        return max(0, int(str(os.environ.get("FLLIPER_FORMHP_PF_LAYERMEM_STATS_POINTS", "") or STATS_POINTS_DEFAULT).strip()))
    except ValueError:
        return STATS_POINTS_DEFAULT


def note_layer(torch_cuda: Any, round_no: int, layer: int, rows: int, now: Optional[float] = None, layers: int = 0) -> Optional[str]:
    """One MoE window entry of a prefill pass. Layer 0 closes the previous pass (its line) and opens this one. Never raises.
    ``layers``: the pass's layer count (the round's ``layers_per_round``) -- a sampled pass reads ``memory_stats`` at 3 of them (:func:`stats_layer`)."""
    if not on():
        return None
    try:
        t = time.monotonic() if now is None else float(now)
        out = None
        if int(layer) == 0 or _REC["round"] != round_no:
            out = _flush(t) if _REC["alloc"] else None
            _REC["round"], _REC["rows"] = round_no, int(rows)
            _REC["passes"] = int(_REC["passes"]) + 1
            ev = stats_every()
            _REC["sampled"] = bool(ev > 0 and int(_REC["passes"]) % ev == 0)
            _REC["layers"] = int(layers)
            full = False
            if _REC["sampled"]:
                fe = stats_full_every()
                # the first sampled pass of a boot is full, then every fe-th; POINTS 0 or an unknown layer count reads every entry anyway
                full = (fe > 0 and int(_REC["sampled_n"]) % fe == 0) or stats_points() <= 0 or int(layers) <= 0
                _REC["sampled_n"] = int(_REC["sampled_n"]) + 1
            _REC["full"] = bool(full)
        now_b, peak_b = _two(torch_cuda)
        _REC["alloc"].append(now_b)
        _REC["peak"].append(peak_b)
        if _REC["sampled"] and (_REC["full"] or stats_layer(int(layer), int(layers))):
            t0 = _now_ns()
            st = _alloc_stats(torch_cuda)
            _REC["stats_ns"] = int(_REC["stats_ns"]) + (_now_ns() - t0)  # the instrument's own price (stats_us on the line)
            if st is not None:
                _REC["stats"].append(st)
        return out
    except Exception:  # noqa: BLE001 -- an instrument never breaks the forward
        return None


def reset_for_tests() -> None:
    _REC.update(rows=0, round=None, alloc=[], peak=[], said_t=-1e18, lines=0, passes=0, stats=[], sampled=False, stats_ns=0, full=False,
                sampled_n=0, layers=0)
