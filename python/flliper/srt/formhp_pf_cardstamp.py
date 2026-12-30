# SPDX-License-Identifier: Apache-2.0
"""§89 FORMHP-PFCARD (budget-architekt-1106 L4): the 5090's card span of a SMALL prefill pass, partitioned to 100 % by the host's own window order.

The gap (K3 = the small agent pass, 31 % of the 230eh wall, 1109 ms at 811 tokens): ``moe_card_ms`` (FORMHP-PREFILLCLOCK: the card's event timeline over the 48
MoE windows) = 847 ms, of which ``h2d_exposed`` 275 and ``host_tier + cold_convert + cold_compute`` 79 were named -- **~490 ms were not** ("resident compute and / or the
card waiting for the CPU join / the peers": nobody could say which).

Method (no new kind of instrument): PrefillClock already records one CUDA event at each window's start and end on the compute stream. The window's HOST order is
fixed, so five more events at its seams cut the same card timeline into six contiguous segments -- they add up to ``moe_card`` exactly:

    A  prep      window start -> after the peers' requests are put (classify, door submit, put)
    B  tier      -> after the host tier's resident experts + the cold stream's issue are queued (the card's own MoE work: host_tier, cold convert / compute, the stall on a
                 late cold copy = ``h2d_exposed``)
    C  cpu       -> after the CPU light part / hybrid residual ran on the host thread (the card runs what is queued, else idles)
    D  collect   -> after every peer's partial is read and added (the host spins on the flags -- the card idles --, reads, adds)
    E  join      -> after the CPU tier's door join and the cold / light partials are added (the host waits for the AVX2 engine)
    F  tail      -> window end (the layer's output cast, the collector, the cold stream's round end)

with the host's ``perf_counter`` at the same seams. Per segment: ``card`` = the events' elapsed ms, ``host`` = the thread's ms, and ``q`` = how far the card's timeline lags the
host's enqueue time at the segment's end (0 = the card had caught up: it waited for the host; > 0 = the card still had queued work: device-bound). What the line then
states, per small pass (sums over the 48 windows; the identity ``sum(card) = moe_card`` is checked against PREFILLCLOCK's own number):

    * B card = known work (host_tier + cold_convert + cold_compute, PREFILLCLOCK) + stall on cold copies (h2d_exposed) + ``b_rest`` = the card idle between queued work (the
      host thread issuing the cold stream: ``issue``);
    * D card = the host's spin on the peers' flags (``coll_spin``) + read / add (``coll_read``) + ``d_rest``;
    * E card = the host's wait at the door join (``door_wait`` + ``light_wait``) + ``e_rest``;
    * A, C, F as measured; ``unexplained`` = the sum of the ``*_rest`` parts over ``moe_card`` -- the FEATURE-EFFECT ``pf-card`` metric (target <= 10 %).

Cost: five ``Event.record`` + ``perf_counter`` per window (the line prints ``stamp_cost_ms`` per pass). Events are read after PrefillClock's own sync (the round end), on the side
thread (``feature_effect.add_collector``); without it the round end joins the older rounds inline. Nothing in the decode round path (section 3c).

Fremdprojekte: CUPTI / Nsight Systems timelines (proprietary / NVIDIA EULA) give per-kernel gaps but need a profiler run, not a line in the serving process -- not taken; Basalt's
per-layer events (prefill.cpp, MIT) were the pattern for events at the seams. Never raises."""

from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFCARD"
FE_NAME = "pf-card"
SEGS = ("prep", "tier", "cpu", "collect", "join", "tail")
LOG_EVERY_S = 20.0
PROCESS_AGE_S = 0.03
#: a segment end whose card timeline lags the host's enqueue time by less than this had CAUGHT UP (the card waited for the host)
CAUGHT_UP_MS = 0.3
SMALL_ROWS_DEFAULT = 1024
#: FE target: the parts no named host or card time explains, over moe_card
TARGET_UNEXPLAINED_PCT = 10.0
MAX_SAMPLES = 4096


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the knob missing (tests with a stub env): the default
        return default


def enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_PFCARD", True))


def small_rows() -> int:
    v = int(_env("FLLIPER_FORMHP_PFCARD_SMALL_ROWS", SMALL_ROWS_DEFAULT))
    return v if v > 0 else SMALL_ROWS_DEFAULT


class WindowStamps:
    """The seams of ONE window: ``marks`` = [(host perf_counter, event)] for the five inner seams, then ``close`` adds the window's own start / end (PrefillClock's)."""

    __slots__ = ("marks", "spin_ms", "read_ms", "door_ms", "light_ms", "tier_in_loop")

    def __init__(self) -> None:
        self.marks: List[Tuple[float, Any]] = []
        self.spin_ms = self.read_ms = self.door_ms = self.light_ms = 0.0
        self.tier_in_loop = False


class Recorder:
    def __init__(self, *, small: Optional[int] = None, log_every_s: float = LOG_EVERY_S, emit=None, fe_on: bool = True, new_event=None, clock=time.perf_counter):
        self.small = int(small) if small else small_rows()
        self.log_every_s = float(log_every_s)
        self.emit = emit if emit is not None else logger.info
        self.fe_on = bool(fe_on)
        self._new_event = new_event
        self._clock = clock
        self._wins: List[Tuple[Any, ...]] = []
        self.queue: Deque[Tuple[Any, ...]] = collections.deque(maxlen=8)
        self._lock = threading.Lock()
        self._t_emit = time.monotonic()
        self.cost_s = 0.0
        self.lines = 0
        self.last_line = ""
        self.acc = _Acc()
        self._fe_ready = False

    # -- stamps (scheduler thread, prefill windows only) ------------------------------------------------------------------------
    def window(self) -> WindowStamps:
        return WindowStamps()

    def mark(self, ws: WindowStamps) -> None:
        t0 = self._clock()
        ev = None
        if self._new_event is not None:
            ev = self._new_event()
            ev.record()
        ws.marks.append((self._clock(), ev))
        self.cost_s += self._clock() - t0

    def close(self, ws: WindowStamps, host_start: float, ev_start: Any, host_end: float, ev_end: Any) -> None:
        if len(ws.marks) != len(SEGS) - 1:   # a window that skipped a seam is not partitioned (named in the line as 'incomplete')
            self.acc.incomplete += 1
            return
        if len(self._wins) >= 4096:
            self._wins.clear()
        self._wins.append(((host_start, ev_start), tuple(ws.marks), (host_end, ev_end), ws.spin_ms, ws.read_ms, ws.door_ms, ws.light_ms, bool(ws.tier_in_loop)))

    def round_end(self, round_no: int, tokens: int, ms: Dict[str, float], moe_card_ref: float, side_alive: bool = False) -> None:
        wins, self._wins = self._wins, []
        cost, self.cost_s = self.cost_s, 0.0
        if wins:
            self.queue.append((int(round_no), int(tokens), dict(ms), float(moe_card_ref), wins, cost * 1000.0, time.monotonic()))
        if not side_alive:
            self.process(min_age_s=PROCESS_AGE_S)

    def collect(self) -> None:
        self.process(min_age_s=PROCESS_AGE_S)

    # -- the partition (side thread; inline only without it) --------------------------------------------------------------------
    def process(self, min_age_s: float = 0.0, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            while self.queue and now - self.queue[0][6] >= min_age_s:
                try:
                    ent = self.queue.popleft()
                except IndexError:
                    break
                try:
                    self._partition(ent)
                except Exception:  # noqa: BLE001 -- an instrument never breaks the server
                    logger.exception("%s: a round could not be partitioned", MARK)
            if now - self._t_emit >= self.log_every_s:
                self._t_emit = now
                self._summarize(self.log_every_s)

    def _partition(self, ent: Tuple[Any, ...]) -> None:
        round_no, tokens, ms, ref, wins, cost_ms, _t = ent
        acc = self.acc
        if tokens > self.small:
            acc.large += 1
            return
        card = [0.0] * len(SEGS)
        host = [0.0] * len(SEGS)
        q_end = [0.0] * len(SEGS)
        caught = [0] * len(SEGS)
        spin = read = door = light = 0.0
        n = 0
        tier_loop = 0
        for (h0, e0), marks, (h1, e1), w_spin, w_read, w_door, w_light, in_loop in wins:
            evs = [e0] + [m[1] for m in marks] + [e1]
            hs = [h0] + [m[0] for m in marks] + [h1]
            g = 0.0
            for k in range(len(SEGS)):
                d = float(evs[k].elapsed_time(evs[k + 1])) if (evs[k] is not None and evs[k + 1] is not None) else 0.0
                g += d
                card[k] += d
                host[k] += (hs[k + 1] - hs[k]) * 1000.0
                q = g - (hs[k + 1] - hs[0]) * 1000.0
                q_end[k] += q
                if q <= CAUGHT_UP_MS:
                    caught[k] += 1
            spin += w_spin
            read += w_read
            door += w_door
            light += w_light
            tier_loop += 1 if in_loop else 0
            n += 1
        if not n:
            return
        moe = sum(card)
        known = float(ms.get("host_tier", 0.0)) + float(ms.get("cold_convert", 0.0)) + float(ms.get("cold_compute", 0.0))
        exposed = float(ms.get("cold_wait", 0.0))
        if "cold_h2d" in ms:   # PFOVERLAP's h2d_exposed: the stall on a cold copy cannot exceed the copy
            exposed = min(exposed, float(ms.get("cold_h2d", 0.0)))
        tier_seg = 3 if tier_loop * 2 > n else 1     # the host tier ran inside the collect loop (D) instead of the issue seam (B)
        b = SEGS.index("tier")
        d = SEGS.index("collect")
        e = SEGS.index("join")
        c = SEGS.index("cpu")
        rest = {"b_rest": 0.0, "d_rest": 0.0, "e_rest": 0.0}
        k_b = known + exposed if tier_seg == 1 else 0.0
        k_d = known + exposed if tier_seg == 3 else 0.0
        rest["b_rest"] = card[b] - k_b
        rest["d_rest"] = card[d] - k_d - spin - read
        rest["e_rest"] = card[e] - door - light
        # a negative rest = the named time overlapped (the card's event stages ran beside the host's): kept signed in 'overlap', the rest is clamped at 0
        overlap = -sum(min(0.0, v) for v in rest.values())
        rest = {k: max(0.0, v) for k, v in rest.items()}
        unexplained = sum(rest.values())
        acc.passes += 1
        acc.add("moe_card", moe)
        acc.add("moe_ref", ref)
        for k, name in enumerate(SEGS):
            acc.add("card_" + name, card[k])
            acc.add("host_" + name, host[k])
            acc.add("q_" + name, q_end[k] / n)
            acc.add("caught_" + name, 100.0 * caught[k] / n)
        for k, v in rest.items():
            acc.add(k, v)
        for k, v in (("known", known), ("exposed", exposed), ("spin", spin), ("read", read), ("door", door), ("light", light), ("overlap", overlap),
                     ("unexplained", unexplained), ("windows", float(n)), ("stamp_cost", cost_ms), ("tokens", float(tokens))):
            acc.add(k, v)
        pct = 100.0 * unexplained / moe if moe > 0 else 0.0
        acc.add("unexplained_pct", pct)
        self._fe(pct, rest)

    def _fe(self, pct: float, rest: Dict[str, float]) -> None:
        if not self.fe_on:
            return
        try:
            from flliper.srt import feature_effect as fe

            if not self._fe_ready:
                fe.register(FE_NAME, "unexplained_pct=card_idle_not_named_by_a_host_wait_over_moe_card_per_small_prefill_pass", TARGET_UNEXPLAINED_PCT, None,
                            cost="the 5090's MoE card span of the small agent pass (K3, 31 % of the 230eh wall) is cut into prep / tier / cpu / collect / join / tail by event seams",
                            physics_src="unknown(the segments decide)", verdict_fn=_fe_verdict)
                self._fe_ready = True
            fe.observe(FE_NAME, float(pct))
            for k, v in rest.items():
                fe.observe(FE_NAME, float(v), key=k)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _summarize(self, window_s: float) -> None:
        acc, self.acc = self.acc, _Acc()
        if not acc.passes and not acc.large and not acc.incomplete:
            return
        p = acc.p50
        segs = " ".join(f"{s}=card:{p('card_' + s):.1f},host:{p('host_' + s):.1f},q:{p('q_' + s):.1f},caught_pct:{p('caught_' + s):.0f}" for s in SEGS)
        moe, ref = p("moe_card"), p("moe_ref")
        line = (f"{MARK} window_s={window_s:.0f} small_passes={acc.passes} large_passes={acc.large} incomplete_windows={acc.incomplete} tokens_p50={p('tokens'):.0f} "
                f"windows_p50={p('windows'):.0f} moe_card_ms={moe:.1f} (PREFILLCLOCK {ref:.1f}, identity {100.0 * moe / ref if ref > 0 else 0.0:.1f} %) | {segs} | "
                f"tier: known={p('known'):.1f} (host_tier+cold_convert+cold_compute) h2d_exposed={p('exposed'):.1f} b_rest={p('b_rest'):.1f} | "
                f"collect: peer_spin={p('spin'):.1f} read_add={p('read'):.1f} d_rest={p('d_rest'):.1f} | join: door_wait={p('door'):.1f} light_wait={p('light'):.1f} "
                f"e_rest={p('e_rest'):.1f} | overlap={p('overlap'):.1f} unexplained={p('unexplained'):.1f} ms = {p('unexplained_pct'):.1f} % of moe_card (soll <= "
                f"{TARGET_UNEXPLAINED_PCT:.0f} %) stamp_cost_ms={p('stamp_cost'):.2f} (per segment, p50 of the passes' sums over the windows, ms: card = the event timeline, host = the "
                f"thread, q = the card's lag behind the host's enqueue at the segment's end, caught_pct = windows whose card had caught up = waited for the host; "
                f"b_rest = the card idle between queued work in the tier seam; d_rest / e_rest as b_rest; §89, L4)")
        self.last_line = line
        self.lines += 1
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass


class _Acc:
    def __init__(self) -> None:
        self.v: Dict[str, List[float]] = {}
        self.passes = 0
        self.large = 0
        self.incomplete = 0

    def add(self, k: str, x: float) -> None:
        lst = self.v.setdefault(k, [])
        if len(lst) < MAX_SAMPLES:
            lst.append(float(x))

    def p50(self, k: str) -> float:
        lst = sorted(self.v.get(k, []))
        return lst[len(lst) // 2] if lst else 0.0


def _fe_verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    pct = fe.pct(f.samples.get("metric", []), 0.5) if f.samples.get("metric") else 0.0
    n = int(f.seen.get("metric", 0))
    parts = {k: fe.pct(f.samples.get(k, []), 0.5) for k in ("b_rest", "d_rest", "e_rest") if f.samples.get(k)}
    big = max(parts.items(), key=lambda kv: kv[1])[0] if parts else "-"
    extra = " ".join(f"{k}_p50={fe.fmt(v)}" for k, v in parts.items()) + f" passes={n}"
    if pct <= TARGET_UNEXPLAINED_PCT:
        return "OK", f"p50 {fe.fmt(pct)} % of moe_card unexplained <= {TARGET_UNEXPLAINED_PCT:.0f} % (the small pass is partitioned)", extra
    return "UNEXPLAINED", f"p50 {fe.fmt(pct)} % of moe_card is card idle no host wait names; largest part {big}", extra


# ---------------------------------------------------------------------------------------------------------------------------------
# the process-wide recorder
# ---------------------------------------------------------------------------------------------------------------------------------
_REC: Dict[str, Any] = {"obj": None, "tried": False}


def recorder() -> Optional[Recorder]:
    """The recorder of this process (created on the first CUDA prefill window; None when the knob is off)."""
    if _REC["tried"]:
        return _REC["obj"]
    _REC["tried"] = True
    if not enabled():
        try:
            logger.info("%s ON=0 (FLLIPER_FORMHP_PFCARD=0)", MARK)
        except Exception:  # noqa: BLE001
            pass
        return None
    try:
        import torch

        r = Recorder(new_event=lambda: torch.cuda.Event(enable_timing=True))
        try:
            from flliper.srt import feature_effect as fe

            fe.add_collector(r.collect)
        except Exception:  # noqa: BLE001
            pass
        _REC["obj"] = r
        logger.info("%s ON=1 small_rows=%d seams=%d (prep|tier|cpu|collect|join|tail; 5 events + host stamps per MoE window, read after the round's sync on the side thread) "
                    "line every %.0f s; FEATURE-EFFECT name=%s unexplained_pct target %.0f %% (FLLIPER_FORMHP_PFCARD=0 = off)", MARK, r.small, len(SEGS) - 1,
                    r.log_every_s, FE_NAME, TARGET_UNEXPLAINED_PCT)
        return r
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s ON=0: %s: %s", MARK, type(exc).__name__, exc)
        return None


def side_alive() -> bool:
    try:
        from flliper.srt import feature_effect as fe

        return bool(fe.side_alive())
    except Exception:  # noqa: BLE001
        return False


def reset_for_tests() -> None:
    _REC["obj"] = None
    _REC["tried"] = False
