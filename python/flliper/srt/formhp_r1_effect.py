"""formhp-r1effect-1102 (= HiCache L2/L3 copies off the scheduler thread, 862730a3c +
formhp-kvissue-1102): the effect line of R1 on the FEATURE-EFFECT framework (``feature_effect.py``; review 69 MUST 2):

  FEATURE-EFFECT name=r1_hostcopy metric=kv_issue_ms_per_load ... target=10 physics=unknown physics_src=... verdict=OK|IMPL_GAP|HARM
                 load_ms_p50= load_ms_p90= save_ms_p50= save_ms_p90= disk_ms_p90= kernel_load= torch_load= kernel_save= torch_save=
                 kernel_disk= torch_disk= share_kernel= stream_gbps_p50= stream_gbps_p90= stream_n= stream_gb=

Hypothesis (before the build): a load-back costs the scheduler thread only the enqueueing -- index plans of HOSTCOPY_CHUNK_PAGES pages
per launch, one pinned non-blocking index crossing, the ring invalidation kernels -- target <= 10 ms per START-LOADING at ~200k tokens
(the ``kv`` component of PDFLIP-START-LOADING). Physics unknown: no measured floor of the enqueue exists (review 65 forbids a chosen
number). The copies run on the load / write stream; ``stream_gbps`` = K+V cell bytes / device time between two timing events around the
launches (each byte crosses the shared uplink twice: arena -> card -> host copy). Price: two timing events per call, no VRAM / host
slots. HARM = a torch fallback on a streamed pool (the host memcpy on the scheduler thread is back); IMPL_GAP = kv issue p90 > target."""
from __future__ import annotations

import logging
import threading
from typing import Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

NAME = "r1_hostcopy"
TARGET_MS = 10.0
PHYSICS_SRC = "unknown(no_measured_floor_of_the_enqueue)"
MAX_PENDING = 64
KINDS = ("load", "save", "disk")


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        if NAME not in fe._FEATURES:
            fe.register(NAME, "kv_issue_ms_per_load", TARGET_MS, None, cost="two_timing_events_per_call", lower_is_better=True,
                        physics_src=PHYSICS_SRC, verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    c = f.counters
    m = f.samples.get("metric", [])
    kern = {k: int(c.get(f"kernel_{k}", 0)) for k in KINDS}
    torch_n = {k: int(c.get(f"torch_{k}", 0)) for k in KINDS}
    kn, tn = sum(kern.values()), sum(torch_n.values())
    g = f.samples.get("stream_gbps", [])
    extra = (f"load_ms_p50={fe.pct(f.samples.get('load_ms', []), 0.5):.1f} load_ms_p90={fe.pct(f.samples.get('load_ms', []), 0.9):.1f} "
             f"save_ms_p50={fe.pct(f.samples.get('save_ms', []), 0.5):.1f} save_ms_p90={fe.pct(f.samples.get('save_ms', []), 0.9):.1f} "
             f"disk_ms_p90={fe.pct(f.samples.get('disk_ms', []), 0.9):.1f} "
             + " ".join(f"kernel_{k}={kern[k]} torch_{k}={torch_n[k]}" for k in KINDS)
             + f" share_kernel={kn / max(1, kn + tn):.3f} stream_gbps_p50={fe.pct(g, 0.5):.1f} stream_gbps_p90={fe.pct(g, 0.9):.1f} "
             f"stream_n={len(g)} stream_gb={c.get('stream_bytes', 0.0) / 1e9:.2f}")
    if tn:
        return "HARM", f"torch fallback {tn} call(s) on a streamed pool", extra
    p90 = fe.pct(m, 0.9)
    if m and p90 > TARGET_MS:
        return "IMPL_GAP", f"kv issue p90 {p90:.1f} ms > target {TARGET_MS:.0f}", extra
    return "OK", f"kv issue p90 {p90:.1f} ms <= target {TARGET_MS:.0f}", extra


class R1Feed:
    """The feeds (scheduler thread). The framework holds the samples and closes the window; this keeps only the in-flight timing events
    and the monotonic load-call counter START-LOADING keys its feed on."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pending: List[tuple] = []  # (kind, ev0, ev1, bytes)
        self.load_calls_total = 0       # monotonic, never reset

    def issue(self, ms: float) -> None:
        """One START-LOADING's ``kv`` issue ms (all layers of the anchor KV pool, incl. the ring invalidation)."""
        fe = _fe()
        if fe is not None:
            self._harvest(fe)
            fe.observe(NAME, float(ms))

    def call(self, kind: str, ms: float, via: str) -> None:
        """One host-copy call of ``kind``: ``via`` 'kernel' (``ms`` = its scheduler-thread time) or 'torch' (fallback on a streamed pool)."""
        if kind == "load":
            self.load_calls_total += 1
        fe = _fe()
        if fe is None:
            return
        self._harvest(fe)
        fe.count(NAME, f"{via}_{kind}")
        if via == "kernel":
            fe.observe(NAME, float(ms), key=f"{kind}_ms")

    def stream_begin(self):
        """A timing event recorded on the current stream before the launches (None without CUDA)."""
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        except Exception:  # noqa: BLE001 -- an instrument never breaks its caller
            return None

    def stream_end(self, kind: str, ev0, nbytes: int) -> None:
        if ev0 is None:
            return
        try:
            import torch

            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            with self._lock:
                self.pending.append((kind, ev0, ev1, int(nbytes)))
                del self.pending[:-MAX_PENDING]
        except Exception:  # noqa: BLE001
            pass

    def _harvest(self, fe) -> None:
        """Completed event pairs only (``query()``, never a wait) -> stream_gbps samples."""
        with self._lock:
            pend, keep = self.pending, []
            self.pending = []
        done: List[Tuple[float, int]] = []
        for kind, ev0, ev1, nb in pend:
            try:
                if not ev1.query():
                    keep.append((kind, ev0, ev1, nb))
                    continue
                ms = float(ev0.elapsed_time(ev1))
                if ms > 0:
                    done.append((nb / (ms * 1e-3) / 1e9, nb))
            except Exception:  # noqa: BLE001
                pass
        if keep:
            with self._lock:
                self.pending = keep + self.pending
        for gbps, nb in done:
            fe.observe(NAME, gbps, key="stream_gbps")
            fe.count(NAME, "stream_bytes", nb)


LEDGER = R1Feed()
