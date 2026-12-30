# SPDX-License-Identifier: Apache-2.0
"""§90 FORMHP-PEEREARLY: the 3080 stages its cold share the moment the host STAMPS it -- not when the request lands (L4 / RTSPLIT: launch 4.5-5 ms per window for 0.2 ms of GPU tail).

What 230ej says (FORMHP-RTSPLIT, boot_..._1106_191253.D.log, small passes, per 3080 and window): land 1.1-1.2 ms (p90 8.4-8.5), launch 4.5-4.7 ms (p90 6.9-7.4), the host
waiting for the partials (slack -1.4 ms). The peer's own clock for the same windows (FORMHP-PREFILLBW rank=1, a 256-token pass, wall 631 ms): the compute stream is busy 234 ms =
resident 70 + gemm of the cold share 70.5 + convert 33.6 + **wait_copy 59.7** (stalled on a late copy: the copy itself is 113 ms at 7.6 GB/s, ~2.4 ms a window), idle 326 ms (it
spins, C++, GIL-free, no nap: formhp_exchange._spin_flag -> wait_u32_hdr). The 4.7 ms of "launch" are that chain: the cold copy (link-bound) -> convert -> grouped gemm; the resident
experts run beside the copy. FORMHP-PREFILLCLOCK rank=1 prefetch_hits is 0 in every small pass: the host's routed split knows a window's cold rows only after its router, so
``PeerColdExecutor.prefetch_next`` (which needs the NEXT window's owners already stamped) never fires -- every window copies at its first request.

The order on the host is: classify -> ``assign`` (writes the owners stamp ``share.owners[layer, 0] = seq + 1`` and the rows) -> the requests are PUT. The put is stream-ordered behind the 5090's
dense layer (``rows_ready``), so the request lands after the card's GPU backlog -- ``land`` -- while the stamp is already in host memory. The 3080 can issue the copy (and the
ggml -> Marlin convert, which needs only the copy) from the STAMP:

  * before it waits for window ``layer``'s request (previous window of the same prefill round was a prefill window), the peer polls the stamp for at most
    ``FLLIPER_FORMHP_PEER_EARLY_POLL_MS`` (50 ms; no stamp = the old order, counted ``timeout``);
  * stamp seen: its rows -> ``stage_copy`` ONLY (the copy on the side stream); the PENDING copy is kept for the window (review 90-1: ``stage_finish`` hangs the compute stream's
    wait_event + convert behind it, which would make the window's RESIDENT experts wait for the copy -- it stays where it was, after the resident experts);
  * the window's ``_cold_begin`` takes the pending copy when its rows are exactly the window's owners (``take``, as ``take_prefetched``); anything else (other rows, another seq) is
    dropped as ``stale`` and the old order runs.

Bit-identical: the same bytes are copied by the same code, earlier. Memory: only the raw blobs of the next window are staged early (as ``prefetch_next`` does); the previous window's
Marlin share is consumed before the next stamp can exist (its partial was sent). Nothing here runs in a decode round: the first window of a round, a decode window and the
round's last window never poll. Sitzneutral: the stager only uses ``stage_copy`` / ``stage_finish`` / ``share.owners`` / ``card`` of the cold executor; a V100 peer's own loop calls
``EarlyStager.prestage`` / ``take`` the same way.

Effect line ``FORMHP-PEEREARLY`` every 20 s on each peer rank, FEATURE-EFFECT ``pf-peer-early`` (metric lead_ms = request arrival - copy issued, target >= 2.5 ms = the copy of a
small window). Never raises."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PEEREARLY"
FE_NAME = "pf-peer-early"
POLL_MS_DEFAULT = 50.0
LOG_EVERY_S = 20.0
#: lead (request arrival - copy issued) that covers the copy of a small window (113 ms / 48 windows at 7.6 GB/s)
TARGET_LEAD_MS = 2.5
MAX_SAMPLES = 2048
BACKOFF_ROUNDS = 4

#: formhp-fewirkung-1108b (7): the stagers of this process (the window collector aggregates them), the named BOOT reason of a
#: rank that can never stage (set by :func:`note_inactive`: the peer cold share did not open -- the one thing PEEREARLY hangs on,
#: ``cold.share.active`` -- or the knob is off), and the ZC seat's state as an extra field only (:func:`note_zc_seat`: the ZC
#: CPU-tier seat can be off while the cold share is open and PEEREARLY stages; review B-4). The effect line closes ONCE per boot
#: also without rounds (boot marker, review B-2) and windows with staging as before; an empty window grades nothing (B-1/B-3).
_STAGERS: List[Any] = []
_STATE: Dict[str, Any] = {"reason": "", "zc_seat": "", "boot_said": False}
_ARMED = [False]


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the knob missing (tests with a stub env): the default
        return default


def enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_PEER_EARLY", True))


def poll_s() -> float:
    v = float(_env("FLLIPER_FORMHP_PEER_EARLY_POLL_MS", POLL_MS_DEFAULT))
    return (v if v > 0 else POLL_MS_DEFAULT) / 1000.0


def _p(v: Sequence[float], q: float) -> float:
    if not v:
        return 0.0
    s = sorted(v)
    return float(s[min(len(s) - 1, int(round(q * (len(s) - 1))))])


class EarlyStager:
    """One per peer runtime (one cold executor)."""

    def __init__(self, *, rank: int = -1, card: int = -1, budget_s: Optional[float] = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, emit=None, log_every_s: float = LOG_EVERY_S, fe_on: bool = True):
        self.rank, self.card = int(rank), int(card)
        self.budget_s = poll_s() if budget_s is None else float(budget_s)
        self._clock, self._sleep = clock, sleep
        self.emit = emit if emit is not None else logger.info
        self.log_every_s = float(log_every_s)
        self.fe_on = bool(fe_on)
        self._pre: Optional[Tuple[int, int, Tuple[int, ...], Any]] = None
        self._off_until = -1
        self.round_staged = 0
        self._t_issue: Optional[float] = None
        self._t_emit = clock()
        self.n: Dict[str, int] = {"windows": 0, "staged": 0, "timeout": 0, "empty": 0, "ring": 0, "error": 0, "stale": 0, "taken": 0, "mismatch": 0, "backoff": 0}
        self.poll_ms: List[float] = []
        self.prep_ms: List[float] = []
        self.lead_ms: List[float] = []
        self.wait_early: List[float] = []
        self.wait_late: List[float] = []
        self.resident: List[float] = []
        self.lines = 0
        self.last_line = ""
        self._fe_ready = False
        self._said_on = False
        #: formhp-fewirkung-1108b (7): the window collector's per-instance cursor + the process-wide registry.
        self._fe_n = dict(self.n)
        _STAGERS.append(self)
        _arm()

    # -- before the window's request wait --------------------------------------------------------------------------------------
    def prestage(self, cold: Any, layer: int, seq: int, layers: int, round_no: int = 0) -> str:
        """Poll the host's owners stamp of (layer, seq); when it is there, copy + convert this card's rows. Returns the outcome (a counted word).
        A stamp that does not come within the budget switches the polling off for the next ``BACKOFF_ROUNDS`` rounds (a host that does not stamp ahead of its
        requests must not cost every window the budget)."""
        self._on_line()
        if int(round_no) < self._off_until:
            self.n["backoff"] += 1
            return "backoff"
        self.n["windows"] += 1
        out = self._prestage(cold, int(layer), int(seq), int(layers))
        if out == "timeout":
            self._off_until = int(round_no) + BACKOFF_ROUNDS
        if out in self.n:
            self.n[out] += 1
        self._maybe_emit()
        return out

    def _prestage(self, cold: Any, layer: int, seq: int, layers: int) -> str:
        sh = getattr(cold, "share", None)
        if sh is None or getattr(cold, "stager", None) is not None or not getattr(cold, "cuda", False) or layer >= int(getattr(sh, "L", 0)) or layer >= layers:
            return "skip"
        try:
            bad = sh.header_mismatch() if hasattr(sh, "header_mismatch") else ""
        except Exception:  # noqa: BLE001
            bad = "unreadable"
        if bad:
            return "mismatch"
        t0 = self._clock()
        want = int(seq) + 1
        while int(sh.owners[layer, 0]) != want:
            if self._clock() - t0 > self.budget_s:
                return "timeout"
            self._sleep(0)
        t1 = self._clock()
        self.poll_ms.append((t1 - t0) * 1000.0)
        if len(self.poll_ms) > MAX_SAMPLES:
            del self.poll_ms[: MAX_SAMPLES // 2]
        rows = [int(r) for r in np.flatnonzero(sh.owners[layer, 1:] == cold.card)]
        if not rows:
            self._pre = (layer, int(seq), (), None)
            return "empty"
        if len(rows) > int(getattr(cold, "ring_max", 1 << 30)):
            return "ring"
        if getattr(cold, "_next", None) is not None and cold._next[0] == layer and cold._next[1] == int(seq):
            return "skip"      # the host pre-assigned this window and prefetch_next already queued its copy: the old order is as early
        try:
            pend = cold.stage_copy(layer, rows)
        except Exception as exc:  # noqa: BLE001 -- the window then runs the old order (and reports a real failure itself)
            self._pre = None
            try:  # review 90-3: a caught OOM is no OOM step (formhp_vram_ledger.oom_caught), as prefetch_next
                from flliper.srt import formhp_vram_ledger as _fvl

                _fvl.oom_caught("FORMHP-PEEREARLY prestage (copied at the request)", exc)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            try:
                logger.warning("%s card %s layer %d: early stage failed (%s: %s) -- the window stages at its request", MARK, self.card, layer, type(exc).__name__, exc)
            except Exception:  # noqa: BLE001
                pass
            return "error"
        t2 = self._clock()
        self.prep_ms.append((t2 - t1) * 1000.0)
        if len(self.prep_ms) > MAX_SAMPLES:
            del self.prep_ms[: MAX_SAMPLES // 2]
        self._pre = (layer, int(seq), tuple(rows), pend)
        self._t_issue = t1
        self.round_staged += 1
        return "staged"

    # -- at the window's request ------------------------------------------------------------------------------------------------
    def note_request(self) -> None:
        """The request of the window arrived: the lead of the early copy (request - copy issued)."""
        t = self._t_issue
        if t is None:
            return
        self._t_issue = None
        self.lead_ms.append((self._clock() - t) * 1000.0)
        if len(self.lead_ms) > MAX_SAMPLES:
            del self.lead_ms[: MAX_SAMPLES // 2]
        if self.fe_on:
            try:
                from flliper.srt import feature_effect as fe

                self._fe_register(fe)
                fe.observe(FE_NAME, self.lead_ms[-1])
            except Exception:  # noqa: BLE001 -- an instrument
                pass

    def _fe_register(self, fe) -> None:
        if not self._fe_ready:
            _register_fe(fe)
            self._fe_ready = True

    def take(self, layer: int, seq: int, rows: Sequence[int]) -> Optional[Any]:
        """The PENDING copy staged from the stamp when its rows are exactly ``rows``; else None (a mismatch is dropped; the copy's buffers die with it, the stream order
        keeps them alive until the copy ran)."""
        pre, self._pre = self._pre, None
        if pre is None:
            return None
        if pre[0] == int(layer) and pre[1] == int(seq) and pre[2] == tuple(int(r) for r in rows) and pre[3] is not None:
            self.n["taken"] += 1
            return pre[3]
        if pre[3] is not None:
            self.n["stale"] += 1
        return None

    def drop_pre(self) -> None:
        """Review 90-4: a window / round end leaves no early copy behind (it belongs to a window that did not come, or was consumed)."""
        pre, self._pre = self._pre, None
        if pre is not None and pre[3] is not None:
            self.n["stale"] += 1

    def note_round(self, bw_line: str = "") -> None:
        """The peer's round ended: the compute stream's stall on a late copy (``wait_copy_ms`` of the round's FORMHP-PREFILLBW line) and the resident experts' ms --
        the cost review 90-1 is about -- beside the rounds that staged early (``wait_copy_early``) and those that did not (``wait_copy_late``: back-off, timeouts)."""
        self.drop_pre()
        early = self.round_staged > 0
        self.round_staged = 0
        import re

        m = re.search(r"wait_copy_ms=([0-9.]+)", bw_line or "")
        r = re.search(r"resident_ms=([0-9.]+)", bw_line or "")
        if m is None:
            return
        wc = float(m.group(1))
        (self.wait_early if early else self.wait_late).append(wc)
        for lst in (self.wait_early, self.wait_late):
            if len(lst) > MAX_SAMPLES:
                del lst[: MAX_SAMPLES // 2]
        if r is not None:
            self.resident.append(float(r.group(1)))
        if self.fe_on:
            try:
                from flliper.srt import feature_effect as fe

                self._fe_register(fe)
                fe.observe(FE_NAME, wc, key="wait_copy_early" if early else "wait_copy_late")
            except Exception:  # noqa: BLE001 -- an instrument
                pass

    # -- the line ---------------------------------------------------------------------------------------------------------------
    def _on_line(self) -> None:
        if self._said_on:
            return
        self._said_on = True
        try:
            logger.info("%s ON=1 rank=%s card=%s poll_ms=%.0f (the cold share is copied + converted from the host's owners STAMP, before the request lands; effect line every %.0f s; "
                        "FEATURE-EFFECT name=%s lead_ms target >= %.1f; FLLIPER_FORMHP_PEER_EARLY=0 = the old order)", MARK, self.rank, self.card, self.budget_s * 1000.0,
                        self.log_every_s, FE_NAME, TARGET_LEAD_MS)
        except Exception:  # noqa: BLE001
            pass

    def _maybe_emit(self) -> None:
        now = self._clock()
        if now - self._t_emit < self.log_every_s:
            return
        self._t_emit = now
        n = self.n
        line = (f"{MARK} rank={self.rank} card={self.card} windows={n['windows']} staged={n['staged']} taken={n['taken']} stale={n['stale']} timeout={n['timeout']} "
                f"empty={n['empty']} ring={n['ring']} error={n['error']} mismatch={n['mismatch']} backoff={n['backoff']} poll_ms=p50:{_p(self.poll_ms, .5):.2f},p90:{_p(self.poll_ms, .9):.2f} "
                f"prep_ms=p50:{_p(self.prep_ms, .5):.2f},p90:{_p(self.prep_ms, .9):.2f} lead_ms=p50:{_p(self.lead_ms, .5):.2f},p90:{_p(self.lead_ms, .9):.2f} "
                f"wait_copy_ms(round)=early:{_p(self.wait_early, .5):.1f}(n={len(self.wait_early)}),late:{_p(self.wait_late, .5):.1f}(n={len(self.wait_late)}) "
                f"resident_ms(round)={_p(self.resident, .5):.1f} "
                f"(soll lead >= {TARGET_LEAD_MS:.1f}; staged = windows whose copy + convert started at the stamp, taken = used by the window, lead = request arrival - copy issued; §90)")
        self.last_line = line
        self.lines += 1
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass


def _graded_verdict(f, win_s):
    """The graded window rule (review 90-1): lead >= target, HARM when the early rounds stalled the compute stream MORE."""
    from flliper.srt import feature_effect as fe

    v = fe.pct(f.samples.get("metric", []), 0.5) if f.samples.get("metric") else 0.0
    n = int(f.seen.get("metric", 0))
    we = fe.pct(f.samples.get("wait_copy_early", []), 0.5) if f.samples.get("wait_copy_early") else None
    wl = fe.pct(f.samples.get("wait_copy_late", []), 0.5) if f.samples.get("wait_copy_late") else None
    extra = f"wait_copy_early_p50={fe.fmt(we) if we is not None else '-'} wait_copy_late_p50={fe.fmt(wl) if wl is not None else '-'}"
    # review 90-1: the early copy must not make the round WORSE than the old order (wait_copy is the compute stream's stall; a resident expert queued behind a convert shows here)
    if we is not None and wl is not None and we > wl * 1.1 + 1.0:
        return "HARM", f"rounds that staged early stalled the compute stream {fe.fmt(we)} ms vs {fe.fmt(wl)} ms without (wait_copy p50)", extra
    if v >= TARGET_LEAD_MS:
        return "OK", f"lead p50 {fe.fmt(v)} ms >= {TARGET_LEAD_MS:.1f} ms: the cold copy of a small window is ahead of its request", extra
    return "IMPL_GAP", f"lead p50 {fe.fmt(v)} ms < {TARGET_LEAD_MS:.1f} ms: the stamp comes too close to the request to hide the copy", extra


def _counts_str(f) -> str:
    """The per-window intervention counts of the line (how often did the feature grip): the stagers' outcome counters."""
    return " ".join(f"{k}={int(f.counters.get(k, 0))}" for k in ("windows", "staged", "taken", "stale", "timeout", "backoff"))


def _fe_verdict(f, win_s):
    """The window line of FEATURE-EFFECT ``pf-peer-early``: counts + graded rule. A window WITHOUT any staging grades nothing
    (review B-1, FINDING labels): ``inactive: <boot reason>`` when the boot established that this rank can never stage (no shared
    board / knob off), ``idle`` with the window's own reading otherwise -- the stager backed off (a real state, named) or no
    prefill window staged in THIS window (review B-3: window scope, not "in this profile")."""
    counts = _counts_str(f) + (f" zc_seat={_STATE['zc_seat']}" if _STATE["zc_seat"] else "")
    graded = _graded_verdict(f, win_s)
    if not f.samples.get("metric") and int(f.counters.get("staged", 0)) == 0:
        if _STATE["reason"]:
            return "inactive", f"inactive: {_STATE['reason']}", counts
        nb = int(f.counters.get("backoff", 0))
        if nb > 0:
            return "idle", f"idle: the stager backed off {nb} time(s) in this window (lead too short), nothing staged early", counts
        return "idle", "idle: no prefill window was staged early in this window", counts
    _v, why, extra = graded
    return graded[0], why, (counts + (" " + extra if extra else ""))


def _register_fe(fe) -> None:
    """The shared hypothesis record (instances and the window collector register the SAME one; first holds)."""
    fe.register(FE_NAME, "lead_ms=request_arrival_minus_cold_copy_issued", TARGET_LEAD_MS, None,
                cost="a 3080 window's cold copy (113 ms a small pass at 7.6 GB/s) is off the critical path only when the lead covers it; the resident experts must not wait for it "
                     "(wait_copy_early against wait_copy_late, PREFILLBW)", lower_is_better=False,
                physics_src="unknown(the stamp-to-request gap decides)", verdict_fn=_fe_verdict)


def _collect() -> None:
    """FEATURE-EFFECT collector (side thread every ``collect_s`` / inline close): books the stagers' outcome-counter deltas and,
    ONCE per process, the boot marker (review B-2: not per collector run) -- the boot's first window closes a line also without
    rounds; later windows without staging stay silent."""
    try:
        from flliper.srt import feature_effect as fe

        if not fe.on():
            return
        _register_fe(fe)
        if not _STATE["boot_said"]:
            _STATE["boot_said"] = True
            fe.count(FE_NAME, "boot_status")
        for st in list(_STAGERS):
            snap = getattr(st, "_fe_n", None)
            if snap is None:
                continue
            for k, v in st.n.items():
                last = snap.get(k, 0)
                if v != last:
                    snap[k] = v
                    fe.count(FE_NAME, k, float(v - last))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the close
        pass


def _arm() -> None:
    """Attach :func:`_collect` to the existing FEATURE-EFFECT close. Decides once per process (the flag is set first; boot-time
    callers only: stager init, the ZC seat setup, :func:`from_env`); :func:`reset_for_tests` stands for a fresh process."""
    if _ARMED[0]:
        return
    _ARMED[0] = True
    try:
        from flliper.srt import feature_effect as fe

        if fe.on():
            fe.add_collector(_collect)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the caller
        pass


def note_inactive(reason: str) -> None:
    """Name why this rank can NEVER stage in this boot (review B-4: only causes PEEREARLY really hangs on -- the peer cold share
    did not open, ``no_shared_board``; the knob off). Arms the collector so the reason closes once even without rounds."""
    _STATE["reason"] = str(reason)
    _arm()


def note_zc_seat(state: str) -> None:
    """The ZC CPU-tier seat's state of this peer (``attached`` / ``off:<why>``) -- an extra field of the line, NEVER the reason:
    the cold share (PEEREARLY's condition) can be open while the ZC seat is off (review B-4). Arms the collector (boot time)."""
    _STATE["zc_seat"] = str(state)
    _arm()


def reset_for_tests() -> None:
    _STAGERS[:] = []
    _STATE.update(reason="", zc_seat="", boot_said=False)
    _ARMED[0] = False


def from_env(rank: int = -1, card: int = -1) -> Optional[EarlyStager]:
    if not enabled():
        note_inactive("FLLIPER_FORMHP_PEER_EARLY=0 (knob off: the cold copy is staged at the request as before)")
        return None
    return EarlyStager(rank=rank, card=card)
