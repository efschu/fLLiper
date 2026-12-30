"""formhp-l3read-1102 (strand 5, L3 prefetch follow-up): the effect line of the KV-DURCHLAUF
disk read that still runs on TP0's scheduler thread, per START-LOADING (one merged load op; review 72) (``ArenaMHAHostPool._load_disk_pages_all_layers``: per block of
``kv_passthrough.block_pages`` pages a wait on the stage's CUDA event, the blocking ``kv_passthrough.read_pages`` and the scatter into the
device rows / the streamed pool's host copy), on the FEATURE-EFFECT framework:

  FEATURE-EFFECT name=r1_l3read metric=l3_read_sched_ms_per_start_loading ... target=10 physics=unknown physics_src=... verdict=OK|IMPL_GAP
                 loads= failed= pages= gb= rows_p50= rows_p90= read_ms_p50= read_ms_p90= wait_ms_p90= rest_ms_p90= read_share= read_gbps_p50= read_gbps_p90=
                 scatter_hostcopy= scatter_torch=

Hypothesis (before the deferred read is built): the scheduler thread only plans a load; a prefix
whose pages sit in L3 waits in the queue while a reader thread brings its bytes, so the time on the scheduler thread per load with
disk pages is <= 10 ms (the planning budget of a prefill pass; the deferred read's target). MEASURED BEFORE (boot 190234, 75da6f968):
START-LOADING 7.2-15.6 s for 197k-558k tokens with 8086 disk pages read synchronously in that boot (mixed with the host memcpy R1 has
removed since). Physics unknown for the scheduler-thread share (it belongs to zero: the read is the device's, ``read_gbps`` = bytes /
read ms is that rate). Price: none (two clock reads per block). IMPL_GAP while the read is synchronous: this line names how much."""
from __future__ import annotations

import logging
from typing import Any, Tuple

logger = logging.getLogger(__name__)

NAME = "r1_l3read"
TARGET_MS = 10.0
PHYSICS_SRC = "unknown(the_read_belongs_off_the_scheduler_thread;_its_device_rate_is_read_gbps)"


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "l3_read_sched_ms_per_start_loading", TARGET_MS, None, cost="two_clock_reads_per_block", lower_is_better=True,
                        physics_src=PHYSICS_SRC, verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def failed() -> None:
    """A load that stopped on a failed L3 read (READ FAILED / short page): counted, the raise stays the caller's (review 72)."""
    fe = _fe()
    if fe is not None:
        try:
            fe.count(NAME, "failed")
        except Exception:  # noqa: BLE001
            pass


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    m = f.samples.get("metric", [])
    rd = f.samples.get("read_ms", [])
    c = f.counters
    share = (sum(rd) / sum(m)) if m and sum(m) > 0 else 0.0
    rows = f.samples.get("rows", [])
    extra = (f"loads={int(c.get('loads', 0))} failed={int(c.get('failed', 0))} pages={int(c.get('pages', 0))} "
             f"gb={c.get('bytes', 0.0) / 1e9:.2f} rows_p50={fe.pct(rows, 0.5):.0f} rows_p90={fe.pct(rows, 0.9):.0f} "
             f"read_ms_p50={fe.pct(rd, 0.5):.1f} read_ms_p90={fe.pct(rd, 0.9):.1f} "
             f"wait_ms_p90={fe.pct(f.samples.get('wait_ms', []), 0.9):.1f} rest_ms_p90={fe.pct(f.samples.get('rest_ms', []), 0.9):.1f} "
             f"read_share={share:.3f} read_gbps_p50={fe.pct(f.samples.get('read_gbps', []), 0.5):.2f} "
             f"read_gbps_p90={fe.pct(f.samples.get('read_gbps', []), 0.9):.2f} "
             f"scatter_hostcopy={int(c.get('scatter_hostcopy', 0))} scatter_torch={int(c.get('scatter_torch', 0))}")
    p90 = fe.pct(m, 0.9)
    if m and p90 > TARGET_MS:
        return "IMPL_GAP", f"l3 read on the scheduler thread p90 {p90:.1f} ms > target {TARGET_MS:.0f} (read share {share:.2f})", extra
    return "OK", f"l3 read on the scheduler thread p90 {p90:.1f} ms <= target {TARGET_MS:.0f}", extra


def load(total_ms: float, wait_ms: float, read_ms: float, pages: int, nbytes: int, hostcopy_blocks: int, torch_blocks: int,
         rows: int = 0) -> None:
    """One ``_load_disk_pages_all_layers`` call (scheduler thread) = the disk part of ONE START-LOADING (one merged load op; the unit
    of the PDFLIP-START-LOADING line, whose ``tokens=`` compares with ``rows`` here; review 72): its wall, the stage-event waits, the
    blocking reads, the pages / bytes / disk rows and how the blocks were scattered (pointer kernel into the host copy vs torch)."""
    fe = _fe()
    if fe is None:
        return
    try:
        fe.count(NAME, "loads")
        fe.count(NAME, "pages", pages)
        fe.count(NAME, "bytes", nbytes)
        fe.count(NAME, "scatter_hostcopy", hostcopy_blocks)
        fe.count(NAME, "scatter_torch", torch_blocks)
        fe.observe(NAME, float(read_ms), key="read_ms")
        fe.observe(NAME, float(wait_ms), key="wait_ms")
        # rest = launches + unique / index plans + index H2D on the scheduler thread (the copies themselves are async on the stream)
        fe.observe(NAME, max(0.0, float(total_ms) - float(read_ms) - float(wait_ms)), key="rest_ms")
        fe.observe(NAME, float(rows), key="rows")
        if read_ms > 0:
            fe.observe(NAME, nbytes / (read_ms * 1e-3) / 1e9, key="read_gbps")
        fe.observe(NAME, float(total_ms))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the load
        pass
