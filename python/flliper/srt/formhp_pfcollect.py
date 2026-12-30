# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PFCOLLECT (formhp-pfcollect-1107): the host's prefill collect in READY order -- instrument + FEATURE-EFFECT pf-collect-ready.

Finding (live boot 230v7e, FORMHP-PREFILLCLOCK rank 0): a 15-16k-token pass took ~5 s, ``collect_ms`` 1.3-1.5 s of it. The collect ran
SERIAL in seat order 0, 1, 2, 3 (``pull=False``, push seats): ``coll_spin`` is exactly the sum of the seats' spins (3080a 612 ms / 3080b 64 /
V100 x16 286 / V100 x4 285) and the 3080 peers stood ~900 ms a pass in ``send_credit`` because the host handed their slots back only when the
serial loop reached them. No link was saturated at pass level; a round trip per chunk window costs ~0.9 ms (3080), ~1.7 ms (x16), ~2.9 ms (x4).

Change (layers/moe/formhp_exchange.py ``_collect_chunk_ready``, one C++ multi-flag wait ``formhp_pf_wait_any_u32``): the host waits for the
FIRST open seat's flag, reads that seat, hands its slot back (the consumed flag) AT ONCE, then asks again for the seats still open. The host's
spin per window goes from the SUM over the seats toward the LATEST arrival, and a peer sees its credit as soon as its own rows are read.
Unchanged: the rows and the contributions in the accumulator (every seat exactly once), the credit values / sequences the peers see. Changed:
the order of the additions over seats (arrival order; the order of the adds is not a precision matter -- the rule 1104).

This module is the instrument: one accumulator per exchange, one text per pass (appended to the host's FORMHP-PREFILLCLOCK line as
``pfcollect=...``) and the FEATURE-EFFECT ``pf-collect-ready`` (metric = collect_ms per 1k tokens of a pass, against the prior of ~90 ms/1k of the
serial collect). Per chunk window the exchange hands in, per seat (in seat order): ``spin_ms`` = host-thread ms blocked waiting for that
seat's flag (what ended the wait); ``arr_ms`` = ms from the collect's start until the seat's flag was SEEN (serial mode: includes the reads of
the seats served before it, which is the serial collect's real latency); ``hold_ms`` = ms from the flag SEEN until the consumed flag was written
(the host-side part of the peer's credit stall: in the serial mode a ready seat is only seen when the loop reaches it, so there it UNDER-states the
stall; the peers' own ``send_credit_ms`` in their FORMHP-PFPY line is the whole stall). Fields of the pass text:

  windows=N (chunk windows collected) mode=ready:A,serial:B
  spin_ms=<sum> seat_spin=<seat>:<ms>,... max_spin=<the largest seat share of the pass> win_max_spin=<sum over windows of the largest seat spin>
  last_flag_ms=<sum over windows of the latest flag's arr_ms: the collect's critical path>
  nonfirst_bottleneck=K/W (windows in which a seat other than the first of the seat order stalled the host most; W = windows with a stall
  >= 0.1 ms) first_served_not_seat0=M (windows whose first-served seat was not the first of the seat order)
  credit_hold_ms=<sum> credit_hold_max=<largest single hold>
  scan=cpp:N,py:M  (waits served by the C++ multi-flag wait / by the PYTHON scan: py > 0 in a live boot is a defect -- the GIL is held while the host
  spins -- and is named by one FORMHP-PFCOLLECT WARN line per boot)
  crit_seat=<seat>:<windows in which it was the seat seen last>,...  (the absolute per-seat arrivals of every window go into the PFPY round info, key
  "arrivals": formhp_pfpy.PfPyClock.note_arrivals)

``FLLIPER_FORMHP_PFCOLLECT_CLOCK=0`` switches the instrument off (the collect itself is switched by ``FLLIPER_FORMHP_COLLECT_READY``)."""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Sequence, Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFCOLLECT"
NAME = "pf-collect-ready"
ENV = "FLLIPER_FORMHP_PFCOLLECT_CLOCK"
ENV_EFFECT = "FLLIPER_FORMHP_PFCOLLECT_EFFECT"
#: the prior: collect_ms per 1k tokens of the serial collect (230v7e: 1.3-1.5 s of a 15-16k pass)
PRIOR_MS_PER_1K = 90.0
#: the design aim (not measured): the spin goes from the sum of the seats to ~the latest one -- a fifth below the prior
GOAL_MS_PER_1K = 70.0
#: a pass under this many tokens is booked as small, not judged
MIN_TOKENS = 4096
#: a seat's spin below this is no stall (windows without one are not asked "who was the bottleneck")
STALL_MIN_MS = 0.1


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def effect_enabled() -> bool:
    return str(os.environ.get(ENV_EFFECT, "1")).strip().lower() not in ("0", "false", "no", "off")


class PfCollectClock:
    """The pass accumulator of one host exchange. ``window`` once per collected chunk window, ``take_round`` once per pass."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.windows = 0
        self.mode: Dict[str, int] = {}
        self.spin_sum = 0.0
        self.seat_spin: Dict[int, float] = {}
        self.win_max_spin = 0.0
        self.last_flag = 0.0
        self.stalled = 0
        self.nonfirst = 0
        self.first_not_seat0 = 0
        self.hold_sum = 0.0
        self.hold_max = 0.0
        self.crit: Dict[int, int] = {}
        self.scan_cpp = 0
        self.scan_py = 0

    def window(self, mode: str, seats: Sequence[int], spin_ms: Sequence[float], arr_ms: Sequence[float], hold_ms: Sequence[float],
               first_served: int, last_seat: int = -1, scan_cpp: int = 0, scan_py: int = 0) -> None:
        """One chunk window. ``seats`` / ``spin_ms`` / ``arr_ms`` / ``hold_ms`` in seat order (aligned); ``first_served`` = the seat served first."""
        self.windows += 1
        self.mode[mode] = self.mode.get(mode, 0) + 1
        mx, who = 0.0, -1
        for i, s in enumerate(seats):
            sp = float(spin_ms[i])
            self.spin_sum += sp
            self.seat_spin[s] = self.seat_spin.get(s, 0.0) + sp
            if sp > mx:
                mx, who = sp, i
            h = float(hold_ms[i])
            self.hold_sum += h
            if h > self.hold_max:
                self.hold_max = h
        self.win_max_spin += mx
        if arr_ms:
            self.last_flag += max(float(a) for a in arr_ms)
        if mx >= STALL_MIN_MS:
            self.stalled += 1
            if who > 0:
                self.nonfirst += 1
        if seats and first_served != seats[0]:
            self.first_not_seat0 += 1
        self.scan_cpp += int(scan_cpp)
        self.scan_py += int(scan_py)
        if last_seat >= 0:
            self.crit[last_seat] = self.crit.get(last_seat, 0) + 1   # the seat seen last = the critical seat of the window

    def landed(self, mode: str, windows: int, spread_ms: float, last: Dict[int, int], first_not_seat0: int, seats: Sequence[int] = ()) -> None:
        """nemochonk-1223: ``windows`` chunk windows at once, collected by the card alone (nobody waited on the host): ``spread_ms`` = the sum of (latest - first answer landed), ``last`` = seat ->
        the windows whose latest answer was its."""
        self.windows += int(windows)
        self.mode[mode] = self.mode.get(mode, 0) + int(windows)
        self.last_flag += float(spread_ms)
        self.first_not_seat0 += int(first_not_seat0)
        for s in seats:                                     # (every seat that answered has its place in the line, as :meth:`window` gives it one)
            self.seat_spin.setdefault(int(s), 0.0)
        for s, n in last.items():
            self.seat_spin.setdefault(int(s), 0.0)
            self.crit[int(s)] = self.crit.get(int(s), 0) + int(n)

    def take_round(self, tokens: int = 0, collect_ms: Optional[float] = None) -> str:
        """The pass text (appended to FORMHP-PREFILLCLOCK), the FEATURE-EFFECT observation; resets. '' = no window collected in this pass."""
        if self.windows == 0:
            return ""
        w = self.windows
        text = (f"pfcollect=windows:{w},mode:{','.join(f'{k}:{n}' for k, n in sorted(self.mode.items()))},spin_ms:{self.spin_sum:.1f},"
                f"seat_spin:{','.join(f'{s}:{v:.1f}' for s, v in sorted(self.seat_spin.items()))},"
                f"max_spin:{max(self.seat_spin.values()) if self.seat_spin else 0.0:.1f},win_max_spin:{self.win_max_spin:.1f},"
                f"last_flag_ms:{self.last_flag:.1f},nonfirst_bottleneck:{self.nonfirst}/{self.stalled},"
                f"first_served_not_seat0:{self.first_not_seat0}/{w},credit_hold_ms:{self.hold_sum:.1f},credit_hold_max:{self.hold_max:.2f},"
                f"crit_seat:{','.join(f'{s}:{n}' for s, n in sorted(self.crit.items())) or '-'},scan=cpp:{self.scan_cpp},py:{self.scan_py}")
        snap = dict(windows=w, ready=self.mode.get("ready", 0), spin=self.spin_sum, win_max=self.win_max_spin, last_flag=self.last_flag,
                    nonfirst=self.nonfirst, stalled=self.stalled, hold=self.hold_sum, scan_py=self.scan_py, scan_cpp=self.scan_cpp)
        self.reset()
        if collect_ms is not None and tokens:
            note_pass(int(tokens), float(collect_ms), snap)
        return text


# ---------------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT pf-collect-ready
# ---------------------------------------------------------------------------------------------------------------------------
def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    m = f.samples.get("metric", [])
    c = f.counters
    p = lambda k: fe.fmt(fe.pct(f.samples.get(k, []), 0.5))  # noqa: E731
    extra = (f"passes={len(m)} small_passes={int(c.get('small', 0))} serial_passes={int(c.get('serial_pass', 0))} collect_ms_per_1k_p50={fe.fmt(fe.pct(m, 0.5))} "
             f"p90={fe.fmt(fe.pct(m, 0.9))} max={fe.fmt(max(m) if m else 0.0)} collect_ms_p50={p('collect_ms')} spin_ms_p50={p('spin_ms')} "
             f"win_max_spin_ms_p50={p('win_max_spin_ms')} last_flag_ms_p50={p('last_flag_ms')} credit_hold_ms_p50={p('credit_hold_ms')} "
             f"scan_cpp={int(c.get('scan_cpp', 0))} scan_py={int(c.get('scan_py', 0))} nonfirst_bottleneck_frac_p50={p('nonfirst_frac')} serial_per_1k_p50={p('serial_per_1k')} prior={PRIOR_MS_PER_1K:.0f}ms/1k goal={GOAL_MS_PER_1K:.0f}ms/1k "
             f"(prior = the serial seat-order collect of 230v7e; a pass with mode serial>0 is booked apart)")
    if int(c.get("scan_py", 0)):
        return "HARM", (f"{int(c.get('scan_py', 0))} wait(s) of the ready-order collect ran in the PYTHON scan (the GIL is held while the host spins) -- see the "
                        "FORMHP-PFCOLLECT WARN line for the reason (the C++ wait_any not loaded / refused)"), extra
    if not m:
        return "OK", f"no ready-order pass of >= {MIN_TOKENS} tokens in the window", extra
    p50 = fe.pct(m, 0.5)
    if p50 > PRIOR_MS_PER_1K:
        return "HARM", (f"collect p50 {fe.fmt(p50)} ms per 1k tokens is no better than the serial prior {PRIOR_MS_PER_1K:.0f} -- the flags' arrival, not the "
                        "seat order, bounds the collect (see last_flag_ms / seat spin in pfcollect=)"), extra
    if p50 > GOAL_MS_PER_1K:
        return "OK", (f"collect p50 {fe.fmt(p50)} ms per 1k tokens, under the prior {PRIOR_MS_PER_1K:.0f} but above the aim {GOAL_MS_PER_1K:.0f}"), extra
    return "OK", f"collect p50 {fe.fmt(p50)} ms per 1k tokens (prior {PRIOR_MS_PER_1K:.0f}, aim {GOAL_MS_PER_1K:.0f})", extra


def _reg() -> None:
    fe.register(NAME, "collect_ms_per_1k_tokens", GOAL_MS_PER_1K, None, cost="a_multi_flag_wait_per_chunk_window_(C++:_acquire_loads_of_a_host_window_or_ONE_device_copy_of_the_flag_block_per_scan_on_a_device_window,_GIL_released;_a_Python_scan_holds_the_GIL:_scan=py)",
                lower_is_better=True, physics_src="serial seat-order collect of 230v7e: ~90 ms per 1k tokens (1.3-1.5 s of a 15-16k pass)",
                verdict_fn=_verdict)


def note_pass(tokens: int, collect_ms: float, snap: Dict[str, float]) -> None:
    """One host prefill pass (called from the take_round of the PREFILLCLOCK end)."""
    if not effect_enabled():
        return
    try:
        _reg()
        fe.count(NAME, "scan_cpp", float(snap.get("scan_cpp", 0)))
        fe.count(NAME, "scan_py", float(snap.get("scan_py", 0)))
        if tokens < MIN_TOKENS:
            fe.count(NAME, "small")
            return
        if snap.get("ready", 0) < snap.get("windows", 0):
            fe.count(NAME, "serial_pass")   # a pass with a serial window (the flag off, one seat): no verdict on the ready order, kept as the A/B reference
            fe.observe(NAME, collect_ms / (tokens / 1000.0), key="serial_per_1k")
            return
        fe.observe(NAME, collect_ms / (tokens / 1000.0))
        fe.observe(NAME, collect_ms, key="collect_ms")
        fe.observe(NAME, float(snap["spin"]), key="spin_ms")
        fe.observe(NAME, float(snap["win_max"]), key="win_max_spin_ms")
        fe.observe(NAME, float(snap["last_flag"]), key="last_flag_ms")
        fe.observe(NAME, float(snap["hold"]), key="credit_hold_ms")
        fe.observe(NAME, float(snap["nonfirst"]) / max(1.0, float(snap["stalled"])), key="nonfirst_frac")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def reset_for_tests() -> None:
    pass
