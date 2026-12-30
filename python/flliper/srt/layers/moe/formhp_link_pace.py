# SPDX-License-Identifier: Apache-2.0
"""formhp-linkpace-1028: the swap staging's pace beside the decode follows the MEASURED PCIe link use, not a wall share.

The cards reach each other over the switch at x16 4.0 and the 3080s' BAR1 maps
32 GB; in decode the 3080s' links are nearly idle (TX/RX), the 5090 has much RX and little TX -- that free TX is what the
cascade should move experts over. formb169 (1b67d81a2): moves_per_round 0.9-1.2 (~70 MB/s), FORMHP-SWAP-TUNE
bw_host_peer_gbps 6.82, deferred up to 1411: the staging waited for round boundaries (``_paced``: one measured window
time of work per boundary, FLLIPER_FORMHP_SWAP_PACE_WALL_FRAC 0.25 of the wall round) while the link sat free.

This module samples ``nvmlDeviceGetPcieThroughput`` (TX / RX KB/s over NVML's own ~20 ms window) per card on ONE daemon
thread (never on the scheduler thread) and answers "is every link direction this stage uses below
FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC of its capacity" -- True / False / None (unmeasured: the caller keeps the old pace).
Capacity = the trained PCIe generation x width (highest seen, ``planner.live_metrics._nvml_pcie_ceiling``).

Directions (a stage's needs): DOWN (5090 -> 3080 BAR1 / mailbox / CPU rows) = the 5090's TX; UP (3080 / mailbox / CPU ->
5090) = the 5090's RX and every 3080's TX. Cards are found by PCI bus id (torch ``pci_*`` of the host's own device), then
UUID -- never by torch's enumeration order (rig rule); the peers are the other NVML cards, named in the line.

Prior art: Basalt (serve/util/telemetry.py:113) reads the same NVML counter for telemetry only; its swaps are paced by
``adapt_every`` rounds (generate.cpp:4319), not by the link. The NVML readers are this repo's planner.live_metrics.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: the sampler's period (s); NVML's throughput window is ~20 ms, a faster read returns the same window
SAMPLE_S = 0.05
#: a sample older than this is no measurement (the thread stalled / NVML hung): the caller keeps the old pace
STALE_S = 0.5



def _env(name: str, default: str) -> str:
    return str(os.environ.get(name, default)).strip()


def link_pace_on() -> bool:
    """``FLLIPER_FORMHP_SWAP_LINK_PACE`` (default on): beside the decode the staging skips its per-boundary pace wait while
    every link direction it uses is measured free; busy or unmeasured = the old pace. 0 = the old pace always."""
    return _env("FLLIPER_FORMHP_SWAP_LINK_PACE", "1").lower() not in ("0", "false", "off", "no", "")


def link_free_frac() -> float:
    """``FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC`` (default 0.5): a direction is free below this share of its capacity."""
    try:
        v = float(_env("FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC", "0.5"))
    except ValueError:
        return 0.5
    return min(1.0, max(0.0, v)) if v == v else 0.5


class LinkSampler:
    """Per card the latest (tx, rx) GB/s with its time, the capacity (GB/s per direction), and running sums for the line.

    ``read(handle) -> (tx_gbs | None, rx_gbs | None)`` and ``ceiling(handle, key) -> gbs | None`` are injected (NVML in
    production, stubs in tests); ``cards`` = {"host": h, "peer1": h, ...} in that order."""

    def __init__(self, cards: Dict[str, Any], read: Callable[[Any], Tuple[Optional[float], Optional[float]]],
                 ceiling: Callable[[Any, str], Optional[float]], *, period_s: float = SAMPLE_S,
                 clock: Callable[[], float] = time.monotonic, names: Optional[Dict[str, str]] = None):
        self.cards = dict(cards)
        self.read, self.ceiling, self.clock = read, ceiling, clock
        self.period_s = max(0.02, float(period_s))
        self.names = dict(names or {})
        self.latest: Dict[str, Tuple[Optional[float], Optional[float], float]] = {}
        self.cap: Dict[str, Optional[float]] = {}
        self._lock = threading.Lock()
        self._sum: Dict[str, List[float]] = {}  # card -> [tx_sum, rx_sum, n]
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        #: formhp-z4c-1114 (Z4C17): SET = sample, CLEAR = parked. The thread BLOCKS on it with no timeout while the host is idle (no NVML read, no timer
        #: wake-up); the host's BUSY edge sets it. A parked sampler's last sample ages past STALE_S, so ``free`` answers None (unmeasured = the old pace).
        self._active = threading.Event()
        self._active.set()
        self.parks = 0
        self._edge_cb: Optional[Callable[[bool], None]] = None
        self.errors = 0
        peers = [c for c in self.cards if c != "host"]
        self.needs: Dict[str, Tuple[Tuple[str, str], ...]] = {
            "down": (("host", "tx"),),
            "up": (("host", "rx"),) + tuple((p, "tx") for p in peers),
        }
        #: formhp-p1cascade-1107 (Plan 5K T2 #12): called (no argument) on the sampler thread when a stage's links turn from not-free to FREE
        #: -- the staging that waits for the next round boundary wakes on that edge instead of on the boundary. None = no waiter.
        self.wake: Optional[Callable[[], None]] = None
        self._was_free: Dict[str, Optional[bool]] = {}
        self.wakes = 0

    # -- sampling (daemon thread) -------------------------------------------------------------------------------------
    def sample_once(self) -> None:
        t = float(self.clock())
        for card, h in self.cards.items():
            try:
                tx, rx = self.read(h)
                cap = self.ceiling(h, card)
            except Exception:  # noqa: BLE001 -- a failed read is no measurement
                self.errors += 1
                continue
            with self._lock:
                self.latest[card] = (tx, rx, t)
                if cap:
                    self.cap[card] = float(cap)
                if tx is not None and rx is not None:
                    s = self._sum.setdefault(card, [0.0, 0.0, 0.0])
                    s[0] += float(tx)
                    s[1] += float(rx)
                    s[2] += 1.0
        self._edge(t)

    def _edge(self, t: float) -> None:
        """formhp-p1cascade-1107: fire ``wake`` once per stage whose links turned free since the last sample (the edge, not the level)."""
        for stage in self.needs:
            now = self.free(stage, t)
            was, self._was_free[stage] = self._was_free.get(stage), now
            if now is True and was is not True and self.wake is not None:
                self.wakes += 1
                try:
                    self.wake()
                except Exception:  # noqa: BLE001 -- a wake-up is an optimisation, the round boundary still comes
                    pass

    def start(self) -> None:
        if self._thread is not None:
            return

        def loop() -> None:
            while not self._stop.is_set():
                if not self._active.is_set():
                    self.parks += 1
                    self._active.wait()   # parked: blocked, no timeout (formhp-z4c-1114); stop() sets it too
                    continue
                self.sample_once()
                self._stop.wait(self.period_s)

        self._thread = threading.Thread(target=loop, name="formhp-swap-link", daemon=True)
        self._thread.start()
        self._register_park()

    def set_idle(self, idle: bool) -> None:
        """formhp-z4c-1114 (Z4C17): the host's idle edge (True = park, False = sample again). Parking takes effect after the sample in flight."""
        if idle:
            self._active.clear()
        else:
            self._active.set()

    @property
    def parked(self) -> bool:
        return not self._active.is_set()

    def _register_park(self) -> None:
        """Park on the host's idle edge, resume on its busy edge (``formhp_peerwake.on_idle_edge``; ``FLLIPER_FORMHP_IDLE_POLLER_PARK=0`` = the old timer loop)."""
        try:
            from flliper.srt import formhp_peerwake as _pw

            if _pw.on_idle_edge(self.set_idle):
                self._edge_cb = self.set_idle
        except Exception:  # noqa: BLE001 -- no edge source = the sampler simply keeps sampling
            self._edge_cb = None

    def stop(self) -> None:
        self._stop.set()
        self._active.set()   # a parked thread wakes and sees the stop
        cb, self._edge_cb = self._edge_cb, None
        if cb is not None:
            try:
                from flliper.srt import formhp_peerwake as _pw

                _pw.off_idle_edge(cb)
            except Exception:  # noqa: BLE001
                pass

    # -- the question (staging thread) ---------------------------------------------------------------------------------
    def free(self, stage: str, now: Optional[float] = None) -> Optional[bool]:
        """True = every direction ``stage`` ("down" / "up") uses is measured below link_free_frac of its capacity; False =
        one is busy; None = one is unmeasured (no sample, stale, unsupported counter or no capacity)."""
        needs = self.needs.get(stage)
        if not needs:
            return None
        t = float(self.clock()) if now is None else float(now)
        frac = link_free_frac()
        busy = False
        with self._lock:
            for card, d in needs:
                lt = self.latest.get(card)
                cap = self.cap.get(card)
                if lt is None or not cap or t - lt[2] > STALE_S:
                    return None
                v = lt[0] if d == "tx" else lt[1]
                if v is None:
                    return None
                if float(v) >= frac * float(cap):
                    busy = True
        return not busy

    def take_means(self) -> Dict[str, Tuple[float, float, Optional[float]]]:
        """{card: (mean tx GB/s, mean rx GB/s, cap)} since the last take (the line's window); resets the sums."""
        with self._lock:
            out = {c: (s[0] / s[2], s[1] / s[2], self.cap.get(c)) for c, s in self._sum.items() if s[2] > 0}
            self._sum = {}
        return out


def _bus_id(props: Any) -> Optional[str]:
    try:
        return f"{int(props.pci_domain_id):08x}:{int(props.pci_bus_id):02x}:{int(props.pci_device_id):02x}.0"
    except Exception:  # noqa: BLE001
        return None


def build_sampler(device: Any) -> Tuple[Optional[LinkSampler], str]:
    """The production sampler for the host's ``device`` (a torch cuda device): NVML handles by PCI bus id (then UUID),
    peers = every other NVML card. Returns (sampler | None, note) -- None names why (the caller keeps the old pace)."""
    try:
        import pynvml as nvml
        import torch

        from flliper.srt.planner import live_metrics as lm

        nvml.nvmlInit()
        idx = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        host = None
        bid = _bus_id(props)
        if bid:
            try:
                host = nvml.nvmlDeviceGetHandleByPciBusId_v2(bid.encode())
            except Exception:  # noqa: BLE001
                host = None
        if host is None:
            host = nvml.nvmlDeviceGetHandleByUUID(f"GPU-{props.uuid}".encode())
        hbus = nvml.nvmlDeviceGetPciInfo(host).busId
        cards: Dict[str, Any] = {"host": host}
        names: Dict[str, str] = {}

        def nm(h: Any) -> str:
            n = nvml.nvmlDeviceGetName(h)
            b = nvml.nvmlDeviceGetPciInfo(h).busId
            n = n.decode() if isinstance(n, bytes) else str(n)
            b = b.decode() if isinstance(b, bytes) else str(b)
            return f"{n}@{b}"

        names["host"] = nm(host)
        k = 0
        for i in range(int(nvml.nvmlDeviceGetCount())):
            h = nvml.nvmlDeviceGetHandleByIndex(i)
            if nvml.nvmlDeviceGetPciInfo(h).busId == hbus:
                continue
            k += 1
            cards[f"peer{k}"] = h
            names[f"peer{k}"] = nm(h)
        keys = {c: names[c] for c in cards}
        s = LinkSampler(cards, read=lambda h: lm._nvml_pcie_gbs(nvml, h),
                        ceiling=lambda h, c: lm._nvml_pcie_ceiling(nvml, h, keys.get(c, c))[0], names=names)
        s.start()
        return s, "cards " + " ".join(f"{c}={names[c]}" for c in cards)
    except Exception as exc:  # noqa: BLE001
        return None, f"no NVML link sampler ({type(exc).__name__}: {exc})"


def line(sampler: Optional[LinkSampler], *, skips: int, waits: int, busy: int, unmeasured: int, rounds: int, pairs: int,
         deferred: Any) -> str:
    """The FORMHP-SWAP-LINK line (one per summary window)."""
    parts = []
    if sampler is not None:
        for c, (tx, rx, cap) in sampler.take_means().items():
            parts.append(f"{c} tx={tx:.2f} rx={rx:.2f} cap={cap:.1f}" if cap else f"{c} tx={tx:.2f} rx={rx:.2f} cap=-")
    checks = skips + busy + unmeasured
    free_pct = 100.0 * skips / checks if checks else float("nan")
    return ("FORMHP-SWAP-LINK " + ("; ".join(parts) or "unmeasured") + f" GB/s (NVML, mean over the window) | "
            f"pace checks={checks} skipped_free={skips} busy={busy} unmeasured={unmeasured} free_pct={free_pct:.0f} "
            f"pace_waits={waits} | rounds={rounds} pairs={pairs} moves_per_round="
            f"{(2.0 * pairs / rounds) if rounds else float('nan'):.2f} deferred={deferred} "
            f"(FLLIPER_FORMHP_SWAP_LINK_PACE, free below {link_free_frac():g} x cap)")
