"""FEATURE-EFFECT chunk-width (strand 4, formhp-widenfit-1102; review 70): does CHUNK-FIT's width search find the widest chunk its
own price allows, and what binds the next wider width?

``fit_rows`` binary-searches its price (one split at the demand hull's widest forward). The price is not built monotone across the kept
pass pool's widest pass ``rows_max`` (the kept-pool credit is min(free, pool) up to it, the wholly free bytes x the WIDEN return share above),
so the search can land narrower than a width the same price admits -- never wider (every width it returns passed the budget), so no OOM
direction (review 70). The line measures it: ``metric`` = search_rows / scan_rows, where scan_rows is the widest page multiple a full
scan of the same price and budget admits (at most every SCAN_EVERY_S, so the scan stays off most decisions). Extra fields: the final width
(after the guards, the drop option, the even split), the reason the next wider width is refused (cap / widen_floor / fresh_pool /
kept_pool / peer_cap -- the binding peer card's cap from formhp_peer_vram, applied last, so it wins over the host-card floor) and the fresh
floor's source (line / comparable / max). Switch ``FLLIPER_FORMHP_CHUNKWIDTH_EFFECT`` (default on)."""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, Optional, Tuple

from flliper.srt import feature_effect as fe

NAME = "chunk-width"
ENV = "FLLIPER_FORMHP_CHUNKWIDTH_EFFECT"
SCAN_EVERY_S = 5.0
#: the width the R1 boot 193243 ran its 248772-row prompt at before formhp-widenfit (the comparison the effect is judged against)
PREBOOT_ROWS = 1792
_ST: Dict[str, float] = {"t": -1e18}
#: formhp-paket-b-1104 B3: the physics of a width -- persistent bytes per row of a wavefront window (hidden + 4 HC streams + residual + PLE state,
#: formhp_layerpf DEFAULT_PERSIST_MIB_PER_ROW) and the geometry's one-layer activation transient per row (Qwen3.8-Flash-Next config.json, bf16,
#: one layer live: residual/norm 15 KB + GDN 70-100 KB or attention 40 KB + MoE gate/up/act/permuted 50-100 KB + router/shared 5 KB = 0.05-0.15
#: MiB; the upper end is the soll's divisor). The width is judged against avail / these, never against its own price.
PHYS_PERSIST_MIB_PER_ROW = 0.03
PHYS_TRANSIENT_MIB_PER_ROW = 0.15
#: a width below this share of its physics width is an IMPL_GAP (plan v7 B acceptance: width / physics width p50 >= 0.7)
PHYS_MIN_SHARE = 0.7


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    reasons = ",".join(f"{k[2:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("r_")) or "-"
    floors = ",".join(f"{k[2:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("f_")) or "-"
    fin = f.samples.get("final_rows", [])
    scn = f.samples.get("scan_rows", [])
    pof = f.samples.get("peak_over_floor", [])
    noom = f.samples.get("near_oom_width_free", [])   # v6: only the NEAR-OOMs of prefill rounds after the first ones (the width's)
    nall = int(c.get("near_oom", 0))
    nout = f.samples.get("near_oom_outside", [])
    ndel = f.samples.get("near_oom_delta", [])
    extra = (f"final_rows_p50={fe.fmt(fe.pct(fin, 0.5))} preboot_rows={PREBOOT_ROWS} scan_rows_p50={fe.fmt(fe.pct(scn, 0.5))} "
             f"search_short={int(c.get('short', 0))} scans={int(c.get('scans', 0))} next_refused_by={reasons} widen_floor_src={floors} "
             f"fresh_peaks={len(pof)} peak_over_floor_max={fe.fmt(max(pof) if pof else 0.0)} "
             f"near_oom={nall} near_oom_width={len(noom)} near_oom_first_rounds={int(c.get('near_oom_first_rounds', 0))} "
             f"near_oom_not_prefill={int(c.get('near_oom_not_prefill', 0))} near_oom_free_min={fe.fmt(min(noom) if noom else 0.0)} "
             f"near_oom_delta_max={fe.fmt(max(ndel) if ndel else 0.0)} near_oom_outside_torch_max={fe.fmt(max(nout) if nout else 0.0)} "
             f"room_ratchet_clamps={int(c.get('room_ratchet', 0))}")
    if noom:
        # formhp-widenfit-1103: a NEAR-OOM of the host card (CUDA free at the peak < 400 MiB, the hard line) in a
        # prefill round is HARM of the width the chunk fit chose -- named with its unbooked delta and the bytes outside torch. v6 (review
        # of v5, 3): not one of the first ROUNDS prefill rounds (230an / 230ao3 / 230ap2: round 0, outside-torch 1292-1438 MiB =
        # not the fresh pool; FORMHP-OUTSIDE-TORCH measures that window) and not a decode / serve phase -- those are counted, not HARM
        return "HARM", f"{len(noom)} NEAR-OOM in prefill rounds (free at the peak min {fe.fmt(min(noom))} MiB < 400)", extra
    if pof and max(pof) > 1.0:
        # Review 70b: a fresh pass took more than the floor that priced it -- the floor under-priced it (OOM evidence)
        return "HARM", f"a fresh pass took {fe.fmt(max(pof))} x its floor", extra
    phys = f.samples.get("width_over_physics", [])
    soll = f.samples.get("soll_rows", [])
    extra += (f" physics_rows_p50={fe.fmt(fe.pct(f.samples.get('physics_rows', []), 0.5))} soll_rows_p50={fe.fmt(fe.pct(soll, 0.5))} "
              f"width_over_physics_p50={fe.fmt(fe.pct(phys, 0.5))} width_over_physics_n={len(phys)} "
              f"tensor_mib_per_row_p50={fe.fmt(fe.pct(f.samples.get('tensor_mib_per_row', []), 0.5))} "
              f"(physics width = (avail - fixed) / (persistent {PHYS_PERSIST_MIB_PER_ROW} + measured tensor MiB/row / K); soll = (avail - fixed) / "
              f"{PHYS_TRANSIENT_MIB_PER_ROW} MiB/row of the geometry, both capped at the cap; formhp-paket-b-1104)")
    if phys and fe.pct(phys, 0.5) < PHYS_MIN_SHARE:
        top = max(((k[2:], v) for k, v in c.items() if k.startswith("r_")), key=lambda kv: kv[1], default=("-", 0))
        return ("IMPL_GAP", f"width p50 {fe.fmt(fe.pct(phys, 0.5))} x its physics width (binding: {top[0]} {int(top[1])} of "
                f"{int(sum(v for k, v in c.items() if k.startswith('r_')))})", extra)
    m = f.samples.get("metric", [])
    if not m:
        return "OK", "no scan in the window", extra
    low = fe.pct(m, 0.1)
    if low >= 1.0:
        return "OK", "the search found the scan's width", extra
    return "IMPL_GAP", f"p10 search/scan {fe.fmt(low)} < 1 (the binary search landed narrower than its own price admits)", extra


def _reg() -> None:
    fe.register(NAME, "width_use=search_rows/scan_rows", 1.0, 1.0, cost="scan<=1/5s", lower_is_better=False,
                physics_src="full_scan_of_the_same_price_and_budget+physics_width_on_the_line", verdict_fn=_verdict)


def physics_rows(avail_bytes: int, fixed_bytes: int, tensor_mib_per_row: Optional[float], k: int, cap: int) -> Tuple[int, int]:
    """formhp-paket-b-1104 B3: ``(physics width, soll width)`` of a pass -- the rows ``avail - fixed`` holds at the persistent bytes per row plus the
    MEASURED tensor transient per row over the window's K ranges (the geometry's 0.15 MiB/row while unmeasured), and at the geometry's transient
    (the soll the figure gives: 4.6 GiB free -> 16k-30k rows); both at most ``cap``."""
    free_mib = max(0.0, (int(avail_bytes) - int(fixed_bytes)) / float(1 << 20))
    t = float(tensor_mib_per_row) if tensor_mib_per_row and tensor_mib_per_row > 0 else PHYS_TRANSIENT_MIB_PER_ROW
    per = PHYS_PERSIST_MIB_PER_ROW + t / max(1, int(k))
    phys = int(free_mib / per) if per > 0 else int(cap)
    soll = int(free_mib / (PHYS_PERSIST_MIB_PER_ROW + PHYS_TRANSIENT_MIB_PER_ROW))
    return min(int(cap), phys), min(int(cap), soll)


def note_physics(final_rows: int, avail_bytes: int, fixed_bytes: int, tensor_mib_per_row: Optional[float], k: int, cap: int,
                 work_rows: Optional[int] = None) -> None:
    """formhp-paket-b-1104 B3: one pass's width against its physics width (``physics_rows``). ``work_rows`` = the rows the pass could carry at all
    (the rest of its requests): a pass bounded by its work is no width defect and is not judged (counted)."""
    if not enabled():
        return
    try:
        _reg()
        phys, soll = physics_rows(int(avail_bytes), int(fixed_bytes), tensor_mib_per_row, int(k), int(cap))
        if work_rows is not None and int(work_rows) <= int(final_rows):
            fe.count(NAME, "work_bound")
            return
        bound = min(int(phys), int(work_rows)) if work_rows is not None else int(phys)
        fe.observe(NAME, float(phys), key="physics_rows")
        fe.observe(NAME, float(soll), key="soll_rows")
        if tensor_mib_per_row:
            fe.observe(NAME, float(tensor_mib_per_row), key="tensor_mib_per_row")
        if bound > 0:
            fe.observe(NAME, min(1.0, float(final_rows) / float(bound)), key="width_over_physics")
    except Exception:  # noqa: BLE001 -- an instrument never breaks the decision
        pass


def note(search_rows: int, final_rows: int, scan: Callable[[], int], reason: str, floor_src: str,
         now: Optional[float] = None) -> Optional[int]:
    """One CHUNK-FIT decision. ``scan`` is called at most every SCAN_EVERY_S; returns the scan's rows when it ran."""
    if not enabled():
        return None
    try:
        _reg()
        fe.count(NAME, "r_" + str(reason))
        if floor_src:
            fe.count(NAME, "f_" + str(floor_src))
        fe.observe(NAME, float(final_rows), key="final_rows")
        t = time.monotonic() if now is None else float(now)
        if t - _ST["t"] < SCAN_EVERY_S:
            return None
        _ST["t"] = t
        sr = int(scan())
        fe.count(NAME, "scans")
        fe.observe(NAME, float(sr), key="scan_rows")
        if sr > 0:
            fe.observe(NAME, float(search_rows) / float(sr))
            if int(search_rows) < sr:
                fe.count(NAME, "short")
        return sr
    except Exception:  # noqa: BLE001 -- an instrument never breaks the decision
        return None


def note_peak(net_mib: float, floor_mib: float) -> None:
    """formhp-widenfit-1102 v2 (review 70b): a fresh pass's measured pool peak (WIDEN-PEAK net) over the floor that priced it."""
    if not enabled() or not floor_mib or floor_mib == float("inf"):
        return
    try:
        _reg()
        fe.count(NAME, "peaks")   # a counter: the window reports a fresh peak even without a width decision in it
        fe.observe(NAME, float(net_mib) / float(floor_mib), key="peak_over_floor")
    except Exception:  # noqa: BLE001
        pass


def note_near_oom(free_mib: float, delta_mib: float, outside_mib: float, phase: str = "prefill") -> None:
    """formhp-widenfit-1103: one host-card NEAR-OOM of the ledger (``formhp_vram_ledger`` CardLedger._evaluate). v6: classed -- a prefill
    round after the first ROUNDS (``formhp_outside_torch.in_first_rounds``) is the width's (``near_oom_width``, HARM); the first rounds
    (``near_oom_first_rounds``) and a decode / serve phase (``near_oom_not_prefill``) are counted only."""
    if not enabled():
        return
    try:
        _reg()
        fe.count(NAME, "near_oom")   # a counter: the window reports it even without a width decision in it
        if str(phase) != "prefill":
            fe.count(NAME, "near_oom_not_prefill")
        else:
            try:
                from flliper.srt import formhp_outside_torch as _ot

                first = bool(_ot.in_first_rounds())
            except Exception:  # noqa: BLE001 -- no instrument: the width's
                first = False
            if first:
                fe.count(NAME, "near_oom_first_rounds")
            else:
                fe.observe(NAME, float(free_mib), key="near_oom_width_free")
        fe.observe(NAME, float(free_mib), key="near_oom_free")
        fe.observe(NAME, float(delta_mib), key="near_oom_delta")
        fe.observe(NAME, float(outside_mib), key="near_oom_outside")
    except Exception:  # noqa: BLE001
        pass


def note_room_clamp() -> None:
    """formhp-widenfit-1103 v5 (review A2): the chunk room was priced at the WIDEN ratchet's widest width, not at its full target
    (``ChunkFit._room_ratchet_target``) -- counted on the line (how often the ratchet, not the card, sized a room)."""
    if not enabled():
        return
    try:
        _reg()
        fe.count(NAME, "room_ratchet")
    except Exception:  # noqa: BLE001
        pass


def reset_for_tests() -> None:
    _ST["t"] = -1e18
