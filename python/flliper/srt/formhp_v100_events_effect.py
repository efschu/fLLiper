"""FEATURE-EFFECT v100-events (formhp-v100-t2events-1107): the V100 transitions that used to wait for a clock now run on their event -- how fast, and
how often did the emergency brake (a deadline at the event wait) have to take over?

BEFORE (Takt-Audit 07.11.): a V100 partner's NACK held its (layer, tier) for a fixed 30 s whatever happened meanwhile
(``V100_NACK_HOLD_S``); the host waited for the peer's reply file by sleeping 50 ms between reads, and for the board slots by sleeping 50 ms; the peer
looked for the host's handshake file every 200 ms; the peer's ack of a finished LAND / PREPARE went out at the next round boundary.
NOW each of them is triggered by the thing that ends the wait: the hold is lifted by the commit / grow that changes the host's view of the held
(layer, tier); the reply and the handshake are inotify events on the shm directory; the peer acks from the swap thread at the job's completion (its
own side prints the same line from the peer process: ``FEATURE-EFFECT name=v100-events side=peer``).

Review D1: the NACK itself reconciles the host's free-home count with the card's (capacity / held) and needs no hold (``reconciled``, counted against the
deadline hits); ``nack-hold-lift-fn`` is only the runtime of the lift function, the hold's age is ``hold_age_s``.

HYPOTHESIS: per transition the time from the event to the transition is <= ``SOLL_MS`` (p50 and max) and the deadline hit count is 0. METRIC = ms from
the event to the transition, p50 and max per transition; extras: the hold's age when it was lifted by an event, deadline hits per transition (the named
emergency brake: ``V100_NACK_HOLD_DEADLINE_S`` for the hold, ``FS_DEADLINE_S`` at an event wait). HARM = any deadline hit (an event that did not come, or a
hold that nothing ended -- the cause is named in the line that booked it) or a p50 above the Soll. No on/off switch (instrument of a removed clock)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from flliper.srt import feature_effect as fe

NAME = "v100-events"
SOLL_MS = 5.0
#: running count per transition (this process, since its start): the V100 peer logs the first notes and every N-th one
_N: Dict[str, int] = {}


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    names = sorted({k.split(":", 1)[1] for k in f.samples if k.startswith("ms:")} | {k[len("deadline_"):] for k in c if k.startswith("deadline_")})
    parts, bad, dl = [], [], 0
    for n in names:
        v = f.samples.get("ms:" + n, [])
        h = int(c.get("deadline_" + n, 0))
        dl += h
        if v:
            p50, mx = fe.pct(v, 0.5), max(v)
            parts.append(f"{n}[n={len(v)} p50={fe.fmt(p50)}ms max={fe.fmt(mx)}ms deadline={h}]")
            if p50 > SOLL_MS:
                bad.append(f"{n} p50 {fe.fmt(p50)} ms (Soll {SOLL_MS:g})")
        else:
            parts.append(f"{n}[n=0 deadline={h}]")
    age = f.samples.get("hold_age_s", [])
    wh = f.samples.get("withheld_total", [])
    rec, rel, rn = int(c.get("reconciled", 0)), int(c.get("released", 0)), int(c.get("released_then_nack", 0))
    extra = (" ".join(parts) + f" nack_reconciled={rec} nack_released={rel} nack_released_then_nack={rn}"
             + (f" release_storm_quota={rn / rel:.2f}" if rel else "")
             + (f" nack_withheld_now={int(wh[-1])} nack_withheld_max={int(max(wh))}" if wh else "") + f" nack_deadline={int(c.get('deadline_nack-hold', 0))}"
             + (f" hold_age_p50_s={fe.fmt(fe.pct(age, 0.5))}" if age else ""))
    if dl:
        return "HARM", f"{dl} deadline hit(s): an event did not come or a hold nothing ended (emergency brake took over)", extra
    if bad:
        return "HARM", "; ".join(bad), extra
    if not names:
        return "OK", "no V100 transition in the window", extra
    return "OK", f"{len(names)} transition(s) on their event, no deadline hit", extra


def _reg() -> None:
    fe.register(NAME, "event_to_transition_ms", SOLL_MS, None, cost="one_inotify_fd_per_wait_and_one_dict_compare_per_commit",
                verdict_fn=_verdict, main_key="ms:*")   # formhp-fefix-1109: the latencies are booked per transition under 'ms:<name>'


def note(name: str, ms: float) -> int:
    """One transition ``name`` ran ``ms`` after its event. -> the running count of this transition in this process (0 when the instrument failed)."""
    try:
        _reg()
        fe.observe(NAME, max(0.0, float(ms)), key="ms:" + str(name))
        _N[str(name)] = _N.get(str(name), 0) + 1
        return _N[str(name)]
    except Exception:  # noqa: BLE001 -- an instrument
        return 0


def deadline(name: str) -> int:
    """The emergency brake (a deadline at the event wait) took over for ``name``. -> the deadline hits of this window (0 when the instrument failed)."""
    try:
        _reg()
        fe.count(NAME, "deadline_" + str(name))
        g = fe.peek(NAME)
        return int(g.counters.get("deadline_" + str(name), 0)) if g is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def snapshot(name: str) -> Dict[str, float]:
    """The open window's figures of transition ``name`` (n, p50 / max ms, deadline hits) -- the V100 peer's and the tests' read of the one instrument."""
    g = fe.peek(NAME)
    v = list(g.samples.get("ms:" + str(name), ())) if g is not None else []
    return {"n": float(len(v)), "p50_ms": fe.pct(v, 0.5) if v else float("nan"), "max_ms": max(v) if v else 0.0,
            "deadline_hits": float(g.counters.get("deadline_" + str(name), 0)) if g is not None else 0.0}


def line() -> Optional[str]:
    """The FEATURE-EFFECT line of the open window (the very evaluator of the window close: HARM on a deadline hit or a p50 above the Soll); None = no data."""
    return fe.peek_line(NAME)


def reconciled(n: int = 1) -> None:
    """A NACK corrected the host's view of the card's free homes at the refusal itself (review D1): no hold, no brake -- counted against the deadline hits."""
    try:
        _reg()
        fe.count(NAME, "reconciled", float(n))
    except Exception:  # noqa: BLE001
        pass


def withheld(n: int) -> None:
    """The total of homes the NACK reconcile withholds now (review B3), booked at every change."""
    try:
        _reg()
        fe.observe(NAME, float(n), key="withheld_total")
    except Exception:  # noqa: BLE001
        pass


def released(n: int = 1) -> None:
    """A withheld home went back to the planner after a clean commit on its (layer, tier) (D1 addendum)."""
    try:
        _reg()
        fe.count(NAME, "released", float(n))
    except Exception:  # noqa: BLE001
        pass


def released_then_nack(n: int = 1) -> None:
    """A NACK came on a (layer, tier) right after a release there: the probe failed (the storm quota = this / released)."""
    try:
        _reg()
        fe.count(NAME, "released_then_nack", float(n))
    except Exception:  # noqa: BLE001
        pass


def hold_age(seconds: float) -> None:
    """A NACK hold was lifted by an event after ``seconds`` (the 30 s of the old clock, for comparison)."""
    try:
        _reg()
        fe.observe(NAME, float(seconds), key="hold_age_s")
    except Exception:  # noqa: BLE001
        pass
