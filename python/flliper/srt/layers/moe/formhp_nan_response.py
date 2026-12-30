# SPDX-License-Identifier: Apache-2.0
"""formhp-e1fix-1103 v5b (3) + (6), review e1fix v4: a known-corrupt live expert never computes on -- the nan-guard and the live-slot
audit ACT at the next round boundary: assign, check, rescue, or halt the server by name.

Why (boot 230bf, 03.11.): ``[nan-guard] FIRST non-finite mlp_out at layer 47`` came in the same second as job 1199's commit;
the guard only logged, the cascade disabled itself 14 s later, and the corrupt expert (47, 296) on peer1 computed for 20 more
minutes (58 DISCRIMINATE lines, greedy ``elif n == !1:``). A log line alone violates the rule and
the order of 02.11.

What, per incident (scheduler thread, at round boundaries, ``tick`` from ``CascadeSwapDriver.tick`` -- also while the cascade is
disabled):

1. ASSIGN -- the incident's layer L (the guard's hit). Candidates: every live expert of L on a card or the CPU tier, those landed by
   the most recent commits first (``CascadeSwapDriver._recent_moves``). The guard sees the layer's summed MoE output, not the tier
   partials: every tier of L is a suspect.
2. CHECK -- the candidates' scale words read back (3080 slots: ``landed_scale_gate`` over the raw slot addresses; 5090 slots:
   ``tensor_rows_scale_gate``; CPU rows: their scales), ONE pass; then, ``AUDIT_PER_TICK`` per boundary, the most recent candidates
   compared bit-exact with host storage (``LiveAudit._compare``). A non-finite scale or a difference = CONFIRMED.
3. RESCUE -- each confirmed expert re-homed on the CPU tier from host storage in one commit (the live-corrupt rescue of F4, into a
   free CPU row of L). The cascade plans nothing while an incident is open (``skips['nan_incident']``).
4. HALT -- nothing confirmed and rescued within ``FLLIPER_FORMHP_NAN_RESPONSE_S`` (2 s) AND ``MIN_TICKS`` (3) boundaries, or a rescue
   impossible: the server is stopped BY NAME (``FORMHP-NAN-RESPONSE HALT`` line, ``host_exit(error=True)`` on the detach board, SIGQUIT
   to the launcher -> the container exits -> Docker restarts it, ``os._exit(1)``; F-b1). Running on non-finite rows is never an outcome.
5. KV (F-b2, review e1fix v5) -- from the first incident on, no KV page reaches the persistent L3 store for the rest of the boot
   (``kv_l3_blocked``, checked in ``HiCacheStorage._l3_pair_gate``: every L3 KV writer passes it); device and L2 copies die with the
   restart a halt causes. Aborting the requests that computed with the corrupt expert and dropping their device / L2 / GDN nodes is
   ``formhp_nan_purge`` (formhp-nanpurge-1104, Fix D): queued at RESOLVED, applied by the scheduler's ``round_tick``.

Confirmed findings of the live-slot audit (a finding seen twice, or a non-finite scale) enter step 3 directly (``confirmed``).

Price: only during an incident (rare): one engine read of a few hundred scale words + one stream wait per pass, and up to
``AUDIT_PER_TICK`` store comparisons (~5-15 ms each) per boundary on the scheduler thread -- bounded by the 2 s deadline.

Switches: ``FLLIPER_FORMHP_NAN_RESPONSE`` (default ON), ``FLLIPER_FORMHP_NAN_RESPONSE_S`` (2.0), ``FLLIPER_FORMHP_NAN_HALT`` (default ON:
0 = log the halt decision only, for a diagnosis boot -- never the production setting).

formhp-nanlong-1104 (230bn +, 230bl):
* KIND: the guard also checks every MoE layer's INPUT (``mlp_in``, qwen4_exp + the prefill-graph MoE break). The incident's first hit
  decides the kind: ``expert`` (an MoE OUTPUT went non-finite while its input was finite -- an expert of that layer) or ``upstream``
  (an MoE INPUT was the first non-finite tensor of the forward -- attention / GDN state / KV pages computed in an earlier poisoned
  pass, not an expert of the layer). 230bn incident 2 (layer 44, confirmed=0, HALT) was ``upstream``: request f2e8044d carried the
  GDN / KV state of incident 1's pass through three graph-replayed passes (unchecked before this change) into pass 24.
* RIDS: every hit carries the forward's request ids; OPEN / RESOLVED / HALT name them, and an incident whose requests already ran in an
  earlier incident's forward says ``carried`` (the state those requests computed beside the corrupt expert is still in use).
* SCAN, second read: a 5090 slot whose scale word reads non-finite is read again after a device sync (N1's rule for the 3080 slots):
  both reads non-finite = confirmed; the values are logged (FORMHP-NAN-RESPONSE SCAN), with the slot's last map edit
  (``formhp_control.slot_provenance``: who placed the expert there, how long ago).
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-NAN-RESPONSE"
AUDIT_PER_TICK = 2
#: v5b review: an incident gets at least this many round boundaries (scale pass + store comparisons) before it may halt
MIN_TICKS = 3

_LOCK = threading.Lock()
_HITS: Deque[Tuple[int, float, str, Tuple[str, ...]]] = deque(maxlen=256)   # (layer, monotonic, tag, rids) from the guard (any thread)
_CONFIRMED: Deque[Tuple[int, int, int, int, str]] = deque(maxlen=256)   # (layer, expert, tier, home, why) from the audit
#: the ONE live cascade driver this process answers for (``arm`` from ``formhp_construct``, right after the driver is built): unarmed
#: = no hit is recorded and no tick acts (a test process, a unit test's driver, a peer rank)
_ARMED: Dict[str, Any] = {"drv": None}
#: formhp-e1fix-1103 v5b F-b2: once an incident opened, no KV page reaches the PERSISTENT L3 store for the rest of this boot -- KV
#: computed with the corrupt expert sits in device / L2 nodes and must not survive the restart (``kv_l3_blocked``)
_POISON: Dict[str, Any] = {"since": None, "blocked": 0, "rids": set()}


def kv_l3_blocked() -> bool:
    """True from the first incident of this boot on (``HiCacheStorage._l3_pair_gate`` writes no KV page then). formhp-nanpurge-1104:
    from the first nan-guard HIT on (``note_hit``, ``hit_t``) -- one boundary before the incident's OPEN, so a chunk the poisoned
    forward computed cannot reach the persistent store in between (FLLIPER_FORMHP_NAN_PURGE). qwen-1224: and from the moment
    K/V was found written at positions that are not its writer's (``formhp_pool_rebuild.wrong_cells``)."""
    return _POISON["since"] is not None or _POISON.get("hit_t") is not None or _POISON.get("held", 0) > 0 or _wrong_cells()


def _wrong_cells() -> bool:
    m = sys.modules.get("flliper.srt.formhp_pool_rebuild")
    return m is not None and m.disk_closed()


def note_l3_blocked(n: int) -> None:
    _POISON["blocked"] = int(_POISON["blocked"]) + int(n)


def _blocked_line(now: float, restart_due: Optional[str]) -> None:
    """v5b2 (review): ONE line per minute while L3 is closed -- the KV pages held back, since when, whether the orderly restart is due."""
    if _POISON["since"] is None or now - float(_POISON.get("line_t", -1e18)) < 60.0:
        return
    _POISON["line_t"] = now
    n, n0 = int(_POISON["blocked"]), int(_POISON.get("line_n", 0))
    _POISON["line_n"] = n
    logger.warning("%s L3-BLOCKED nan_blocked=%d (+%d this minute) since=%.0fs restart=%s (KV computed beside the corrupt expert "
                   "never reaches the persistent store; L3 opens again with the next boot)", MARK, n, n - n0,
                   now - float(_POISON["since"]), restart_due or "-")
    try:
        from flliper.srt import feature_effect as fe  # noqa: PLC0415

        if "nan-response" not in fe._FEATURES:
            fe.register("nan-response", "l3_blocked_pages", 0.0, 0.0, cost="L3_closed_until_the_next_boot", lower_is_better=True,
                        physics_src="0_(no_incident)")
        fe.observe("nan-response", float(n - n0))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def sched_fully_idle(sched: Any) -> bool:
    """v5b3 (review): the scheduler's own full-idle test (``Scheduler.is_fully_idle``: running batch, chunked_req, anchor tails, the
    last batch and the overlap result queue, waiting / grammar queues, vision inflight ...); a scheduler without it: running batch
    and waiting queue only."""
    f = getattr(sched, "is_fully_idle", None)
    if callable(f):
        try:
            return bool(f())
        except Exception:  # noqa: BLE001 -- unreadable = not idle (never restart beside a request)
            return False
    rb = getattr(sched, "running_batch", None)
    running = rb is not None and (not rb.is_empty() if hasattr(rb, "is_empty") else bool(getattr(rb, "reqs", None)))
    return not running and not (getattr(sched, "waiting_queue", None) or ())


def restart_deadline_s() -> float:
    """``FLLIPER_FORMHP_NAN_RESTART_MAX_S`` (600): after a resolved incident without a full idle this long, the restart is OVERDUE
    (one line + FEATURE-EFFECT nan-response HARM); the restart itself still comes ONLY at a full idle."""
    return max(0.0, _env_f("FLLIPER_FORMHP_NAN_RESTART_MAX_S", 600.0))


def _restart_count_bump() -> str:
    """The planned restarts of this container (a counter file on the persistent store volume): Docker's on-failure:N counts EVERY
    non-zero exit, a planned restart spends one attempt -- named in the line. -> the count after this restart, or 'unknown'."""
    # v5b4 (review): on a BIND MOUNT (survives the container restart); /var/lib/htsglang itself is not one
    path = os.environ.get("FLLIPER_FORMHP_NAN_RESTART_COUNT_FILE", "") or "/var/lib/htsglang/arb/formhp-nan-restarts.count"
    try:
        n = 0
        if os.path.exists(path):
            with open(path) as f:
                n = int((f.read() or "0").strip() or 0)
        n += 1
        with open(path + ".tmp", "w") as f:
            f.write(str(n))
        os.replace(path + ".tmp", path)
        return str(n)
    except Exception:  # noqa: BLE001 -- the count is an instrument
        return "unknown"


def idle_restart(drv: Any, now: Optional[float] = None, idle: bool = True) -> bool:
    """v5b2..v5b4 (review): from ``scheduler_idle_tick`` -- a RESOLVED incident ends in an ORDERLY restart (host_exit on the board,
    SIGQUIT to the launcher, Docker restarts the container), so L3 does not stay closed for the rest of the boot and every node
    computed beside the corrupt expert (device, L2) is gone. ONLY at a FULL idle (``idle``).
    Under endless load (agent seats never empty the server) the restart is OVERDUE after ``restart_deadline_s``: one
    line + FEATURE-EFFECT nan-response HARM -- PRICE: L3 stays closed until the first full idle. NOT built (follow-up, form a):
    holding new admissions while overdue (a gate in get_new_batch_prefill / PrefillAdder on ``drv._nan_draining``) so the server
    empties. True = the restart was started."""
    if _ARMED["drv"] is not drv:
        return False
    now = time.monotonic() if now is None else now
    due = getattr(drv, "_nan_restart_due", None)
    _blocked_line(now, due)
    if not due:
        return False
    t_res = float(getattr(drv, "_nan_restart_t", now) or now)
    if not hasattr(drv, "_nan_restart_t"):
        drv._nan_restart_t = now
    late = now - t_res
    if not idle:
        if late >= restart_deadline_s() and not getattr(drv, "_nan_overdue_said", False):
            drv._nan_overdue_said = True
            drv._nan_draining = True   # the flag a future admission gate (form a) reads
            logger.error("%s OVERDUE: no full idle within %.0f s of the resolved incident (%s) -- the restart waits for the first "
                         "full idle (never in the middle of a request); L3 stays closed until then", MARK, restart_deadline_s(), due)
            try:
                from flliper.srt import feature_effect as fe  # noqa: PLC0415

                if "nan-response" not in fe._FEATURES:
                    fe.register("nan-response", "l3_blocked_pages", 0.0, 0.0, cost="L3_closed_until_the_next_boot",
                                lower_is_better=True, physics_src="0_(no_incident)")
                fe.count("nan-response", "overdue")
                f = fe._FEATURES.get("nan-response")
                if f is not None:
                    f.verdict_fn = lambda f_, w: ("HARM", f"restart overdue {late:.0f}s: L3 closed, no full idle", "overdue=1")
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        return False
    count = _restart_count_bump()
    logger.error("%s RESTART at the first full idle %.0f s after the resolved incident (%s): host_exit on the board, SIGQUIT to the "
                 "launcher, the container restarts -- L3 opens again with the next boot; planned_restart_count=%s (each spends one "
                 "docker on-failure attempt)", MARK, late, due, count)
    drv._nan_restart_due = None
    _halt_restart(f"restart after a resolved incident: {due}")
    return True


def _default_halt(why: str, error: bool = True) -> None:
    """formhp-e1fix-1103 v5b F-b1 (review e1fix v5): the halt follows ``run_scheduler_process``'s own death path -- the scheduler children
    run under ``spawn`` WITHOUT a SIGQUIT handler (SIGQUIT there = end with a core dump, no ``finally``): (1) the Form B detach board
    hears the host's exit (``host_exit(error=True)``: the peers leave instead of waiting for their door deadline), (2) SIGQUIT to the
    PARENT (the launcher's handler kills the process tree -> the container exits -> Docker's restart policy), (3) ``os._exit(1)``
    (no core dump of a process with ~100 GB of mappings, no Python teardown racing the peers)."""
    try:
        from flliper.srt import formhp_detach as _fd

        out = _fd.host_outcome()
        if out is not None:
            out.host_exit(f"{MARK} {'HALT' if error else 'RESTART'}: {why}"[:400], error=bool(error))
    except Exception as exc:  # noqa: BLE001 -- the halt goes on whatever the board does
        logger.error("%s HALT: host_exit raised %s: %s", MARK, type(exc).__name__, exc)
    try:
        os.kill(os.getppid(), signal.SIGQUIT)
    except Exception as exc:  # noqa: BLE001
        logger.error("%s HALT: SIGQUIT to the parent raised %s: %s", MARK, type(exc).__name__, exc)
    os._exit(1)


#: the halt action (tests replace it)
_halt: Callable[[str], None] = _default_halt
#: the orderly restart after a resolved incident (tests replace it)
_halt_restart: Callable[[str], None] = lambda why: _default_halt(why, error=False)


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_NAN_RESPONSE", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def halt_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_NAN_HALT", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def deadline_s() -> float:
    return max(0.1, _env_f("FLLIPER_FORMHP_NAN_RESPONSE_S", 2.0))


def arm(drv: Any) -> None:
    """The live server's cascade driver (``formhp_construct``): from now on a nan-guard hit is acted on (default ON)."""
    if not on():
        logger.info("%s off (FLLIPER_FORMHP_NAN_RESPONSE=0): a nan-guard hit is only logged", MARK)
        return
    _ARMED["drv"] = drv
    logger.info("%s ON: a nan-guard hit / a confirmed audit finding opens an incident at the next round boundary -- assign, check, "
                "rescue from host storage, else halt by name after %.1f s (halt=%s)", MARK, deadline_s(), "on" if halt_on() else "LOG ONLY")
    try:  # formhp-nanpurge-1104 (Fix D): the purge of a resolved incident's requests and nodes names its switch once
        from flliper.srt.layers.moe import formhp_nan_purge as _np

        _np.on_line()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_hit(layer: Any, tag: str = "", rids: Any = (), starts: Any = None) -> None:
    """From the nan-guard (``nan_guard._record_hit``), any thread: a non-finite MoE output (``mlp_out``) or input (``mlp_in``) of
    ``layer``; ``rids`` = the request ids of that forward (formhp-nanlong-1104); ``starts`` = their extend starts, aligned with
    ``rids`` (formhp-nanpurge-1104: the poison depth of each request), or None (a decode)."""
    if _ARMED["drv"] is None:
        return
    try:
        r = tuple(str(x) for x in (rids or ()))
        st = None
        if starts is not None:
            try:
                st = tuple(int(x) for x in starts)
                if len(st) != len(r):
                    st = None
            except (TypeError, ValueError):
                st = None
        with _LOCK:
            _HITS.append((int(layer) if layer is not None else -1, time.monotonic(), str(tag), r, st))
        if _POISON.get("hit_t") is None and _purge_on():
            _POISON["hit_t"] = time.monotonic()   # formhp-nanpurge-1104: L3 closes at the first hit, not one boundary later
        if r and _purge_on():   # review v4 s3: the hit's requests insert nothing into the tree until their purge lands
            from flliper.srt.layers.moe import formhp_nan_purge as _np

            _np.note_suspect(r)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def close_disk() -> None:
    """v100-1225 (formhp_answer_guard): the persistent store takes nothing any more until the next start, as from the first hit of the nan-guard on (:func:`kv_l3_blocked`)."""
    if _POISON.get("hit_t") is None:
        _POISON["hit_t"] = time.monotonic()


def hold_disk(n: int) -> None:
    """(formhp_wrong_sum.disk_stands, any thread) +1: the persistent store takes nothing meanwhile (:func:`kv_l3_blocked`); -1 by the same caller, once what is wrong is out of the tree and the RAM."""
    with _LOCK:
        _POISON["held"], _POISON["turn"] = max(0, int(_POISON.get("held", 0)) + int(n)), disk_turn() + 1


def disk_turn() -> int:
    """Another number each time the store stands and each time it goes on: who noted something for the disk under another one may have it from what was wrong, and leaves it."""
    return int(_POISON.get("turn", 0))


def _purge_on() -> bool:
    try:
        from flliper.srt.layers.moe import formhp_nan_purge as _np

        return bool(_np.on())
    except Exception:  # noqa: BLE001 -- the module absent: no purge
        return False


def confirmed(layer: int, expert: int, tier: int, home: int, why: str) -> None:
    """From the live-slot audit: a CONFIRMED corrupt live home (rescued at the next boundary)."""
    with _LOCK:
        _CONFIRMED.append((int(layer), int(expert), int(tier), int(home), str(why)))


def _reset_for_tests() -> None:
    _ARMED["drv"] = None
    _POISON["since"] = None
    _POISON["blocked"] = 0
    _POISON["rids"] = set()
    _POISON.pop("hit_t", None)
    _POISON.pop("held", None)
    _SWEEP.update(prev="-", seen=set(), n=0, bad=0)
    try:  # formhp-nanpurge-1104: its queued purges / purged rids go with the incident state
        from flliper.srt.layers.moe import formhp_nan_purge as _np

        _np._reset_for_tests()
    except Exception:  # noqa: BLE001
        pass
    _POISON.pop("line_t", None)
    _POISON.pop("line_n", None)
    with _LOCK:
        _HITS.clear()
        _CONFIRMED.clear()
    # formhp-nanlong-1104 v2/v3: the lagged sweep's queue, buffers and cost / lag counters (own line: the nanpurge diff edits above)
    _SWEEP.update(q=deque(), free=[], ms_sum=0.0, ms_max=0.0, last_ms=0.0, lag_max=0, lags=deque(maxlen=256), lag_ms_max=0.0,
                  waits=0, wait_ms=0.0, act=False)


class Incident:
    def __init__(self, layer: int, t0: float, why: str):
        self.layer, self.t0, self.why = int(layer), float(t0), why
        self.kind = "expert"            # formhp-nanlong-1104: "expert" | "upstream"
        self.rids: set = set()
        self.carried: set = set()
        self.scanned = False
        self.audited: List[Tuple[int, int, int]] = []
        self.confirmed: List[Tuple[int, int, int, int, str]] = []   # (layer, expert, tier, home, why)
        self.rescued: List[Tuple[int, int]] = []
        self.done = False


def _candidates(drv: Any, layer: int) -> List[Tuple[int, int, int]]:
    """(expert, tier, home) of every live expert of ``layer`` off the 5090's resident set first: recent commits first, then the
    rest of the cards / CPU, then the 5090 slots."""
    from flliper.srt.layers.moe.formhp_swap_cascade import TIER_CPU, TIER_HOST  # noqa: PLC0415

    tt = drv.executor.tables
    tier_of = np.asarray(tt.tier_of)[layer]
    slot_of = np.asarray(tt.slot_of)[layer]
    cpu_row = np.asarray(tt.cpu_row)[layer]
    live = {}
    for e in range(int(tier_of.shape[0])):
        t = int(tier_of[e])
        live[e] = (t, int(cpu_row[e]) if t == TIER_CPU else int(slot_of[e]))
    order: List[int] = []
    for l, e, t, h, _job in reversed(list(getattr(drv, "_recent_moves", ()) or ())):
        if int(l) == layer and int(e) in live and live[int(e)] == (int(t), int(h)) and int(e) not in order:
            order.append(int(e))
    rest = sorted((e for e in live if e not in order), key=lambda e: (live[e][0] == TIER_HOST, e))
    return [(e, live[e][0], live[e][1]) for e in order + rest]


def _scan_scales(drv: Any, layer: int, cands: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int, int, str]]:
    """ONE pass over the candidates' scale words -> the confirmed (non-finite) ones."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: PLC0415
    from flliper.srt.layers.moe.formhp_swap_direct import landed_scale_gate  # noqa: PLC0415

    out: List[Tuple[int, int, int, int, str]] = []
    st = drv.store
    blk = st.host.blocks[layer]
    g = getattr(blk, "gs13", None)
    dbar = getattr(getattr(drv, "mailbox", None), "bar", None)
    from flliper.srt.formhp_placement import is_peer_tier, peer_seat, peer_tier  # noqa: PLC0415 -- formhp-v100-1106: any partner

    peer = [(int(peer_seat(t)), layer, e, h) for e, t, h in cands if is_peer_tier(int(t))]
    if peer and dbar is not None and g is not None:
        bad: List[Tuple[int, int, int, int]] = []
        landed_scale_gate(dbar, peer, g.dtype, g.device, -1, bad_out=bad)
        out += [(layer, e, peer_tier(s), h, "3080 slot scale non-finite") for s, _l, e, h in bad]
    host = []
    for e, t, h in cands:
        if t == sc.TIER_HOST:
            for f in ("gs13", "gs2"):
                tf = getattr(blk, f, None)
                if isinstance(tf, torch.Tensor):
                    host.append((tf, h, f"layer={layer} expert={e} host_slot={h} {f}"))
    if host:
        bad_h: List[str] = []
        sc.tensor_rows_scale_gate(host, f"{MARK} layer {layer}", bad_out=bad_h)
        seen = set()
        for name in bad_h:
            e = int(name.split()[1].split("=")[1])
            h = int(name.split()[2].split("=")[1])
            if e not in seen:
                seen.add(e)
                # formhp-nanlong-1104: a second, independent read of the slot's two words after a device sync (N1's rule) --
                # both non-finite = confirmed; the values and the slot's last map edit go into the line
                second = _host_words(blk, h)
                prov = _provenance(layer, h)
                if second is not None and all(np.isfinite(second)):
                    logger.error("%s SCAN layer=%d expert=%d home=%d first read non-finite, second read finite %s -- a read fault, "
                                 "not the slot (not confirmed)%s", MARK, layer, e, h, tuple(second), prov)
                    continue
                logger.error("%s SCAN layer=%d expert=%d home=%d 5090 slot scale words non-finite in two reads: gs13,gs2=%s%s",
                             MARK, layer, e, h, tuple(second) if second is not None else "?", prov)
                if not out or all(c[2] != sc.TIER_HOST for c in out):
                    logger.error("%s", layer_words_line(blk, layer))   # once per scan: the whole layer's words
                out.append((layer, e, sc.TIER_HOST, h, "5090 slot scale non-finite"))
    for e, t, h in cands:
        if t == sc.TIER_CPU:
            row = st.cpu[layer][h]
            sc3 = (float(getattr(row, "sg", 1.0)), float(getattr(row, "su", 1.0)), float(getattr(row, "sd", 1.0)))
            if not all(np.isfinite(sc3)):
                out.append((layer, e, t, h, f"CPU row scales {sc3}"))
    return out


def _host_words(blk: Any, h: int) -> Optional[Tuple[float, float]]:
    """formhp-nanlong-1104: (gs13, gs2) of 5090 slot ``h`` read through torch after a device sync -- the second, independent read."""
    try:
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE  # noqa: PLC0415

        vals = []
        for f in ("gs13", "gs2"):
            t = getattr(blk, f, None)
            if not isinstance(t, torch.Tensor):
                vals.append(float("nan"))
                continue
            with CAPTURE_GATE.foreign("nan_response.second_read"):
                if t.is_cuda:
                    torch.cuda.synchronize(t.device)
                vals.append(float(t.reshape(int(t.shape[0]), -1)[int(h), 0].float().item()))
        return (vals[0], vals[1])
    except Exception:  # noqa: BLE001 -- unreadable: no second read (the first one decides, as before)
        return None


def layer_words_line(blk: Any, layer: int) -> str:
    """formhp-nanlong-1104: the processed global-scale words of EVERY 5090 slot of ``layer`` at once (two small tensors, after a
    device sync): how many are non-finite, how many finite ones lie far from the layer's median (|log2(v / median)| > 8: a finite
    GARBAGE scale -- silently wrong, the nan-guard never sees it), and the raw bf16 bits of the first bad ones. Tells an all-ones
    pattern (0xffff: a read that returned nothing / a NaN prefill copied in) from random bytes (an overwrite: then finite garbage
    sits beside the NaN ones)."""
    try:
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE  # noqa: PLC0415

        parts = []
        for f in ("gs13", "gs2"):
            t = getattr(blk, f, None)
            if not isinstance(t, torch.Tensor):
                continue
            with CAPTURE_GATE.foreign("nan_response.layer_words"):   # review nanfix 1104: the device reads under the gate
                if t.is_cuda:
                    torch.cuda.synchronize(t.device)
                v = t.reshape(int(t.shape[0]), -1)[:, 0].float().cpu().numpy()
                bits = t.reshape(int(t.shape[0]), -1)[:, 0].contiguous().cpu().view(torch.int16).numpy().astype(np.uint16) \
                    if t.element_size() == 2 else None
            fin = np.isfinite(v)
            pos = v[fin & (v > 0)]
            med = float(np.median(pos)) if pos.size else float("nan")
            far = np.zeros_like(fin)
            if pos.size and med > 0:
                with np.errstate(divide="ignore", invalid="ignore"):
                    far = fin & ((v <= 0) | (np.abs(np.log2(np.where(v > 0, v, 1.0) / med)) > 8))
            bad = np.nonzero(~fin | far)[0][:8].tolist()
            hexs = ",".join(f"{i}:{int(bits[i]):04x}" for i in bad) if bits is not None else ",".join(f"{i}:{v[i]!r}" for i in bad)
            parts.append(f"{f}: n={v.size} nonfinite={int((~fin).sum())} far_from_median={int(far.sum())} median={med:.3g} "
                         f"bad=[{hexs}]")
        return f"{MARK} LAYER-WORDS layer={int(layer)} " + " | ".join(parts)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f"{MARK} LAYER-WORDS layer={int(layer)} unreadable: {type(exc).__name__}"


def _provenance(layer: int, slot: int, tier: int = 0) -> str:
    """formhp-nanlong-1104: '' or ' last_map_edit=<age>s by <caller>' of a slot (``formhp_control.slot_provenance``)."""
    try:
        from flliper.srt.layers.moe.formhp_control import slot_provenance  # noqa: PLC0415

        got = slot_provenance(int(tier), int(layer), int(slot))
        if got is None:
            return " last_map_edit=none-recorded"
        age, who, e = got
        return f" last_map_edit={age:.1f}s_ago by={who} expert_then={e}"
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def _rids_short(rids: Any) -> str:
    r = sorted({str(x) for x in (rids or ())})
    return ",".join(x[:8] for x in r[:6]) + (f",+{len(r) - 6}" if len(r) > 6 else "") if r else "-"


_SWEEP: Dict[str, Any] = {"prev": "-", "seen": set(), "n": 0, "bad": 0, "q": deque(), "free": [], "ms_sum": 0.0, "ms_max": 0.0,
                          "last_ms": 0.0, "lag_max": 0, "lags": deque(maxlen=256), "lag_ms_max": 0.0, "waits": 0, "wait_ms": 0.0}
SWEEP_QUEUE_CAP = 64   # sweeps in flight; above it the oldest is waited for (a stuck stream must not grow the queue)


def sweep_on() -> bool:
    """``FLLIPER_FORMHP_SLOT_SWEEP`` (formhp-nanlong-1104, default ON): after every KV-elastic change (grow / shrink / fill /
    refill: ``HostKvElastic._done``) the processed global-scale words of every LIVE 5090 slot are checked finite."""
    return str(os.environ.get("FLLIPER_FORMHP_SLOT_SWEEP", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def sweep_stats() -> str:
    """``sweep_ms=<this call> (n=<sweeps> sum=<ms> max=<ms> lag_max=<queue>)`` -- the scheduler-thread cost of the sweep (review
    nanfix 1104 MUSS-2), for the FORMHP-KVELASTIC line."""
    lags = sorted(_SWEEP["lags"])
    p90 = lags[min(len(lags) - 1, int(0.9 * len(lags)))] if lags else 0.0
    return (f"sweep_ms={_SWEEP['last_ms']:.2f}(n={_SWEEP['n']},sum={_SWEEP['ms_sum']:.1f},max={_SWEEP['ms_max']:.2f},"
            f"lag_max={_SWEEP['lag_max']},lag_ms_p90={p90:.1f},lag_ms_max={_SWEEP['lag_ms_max']:.1f},"
            f"pre_prefill_waits={_SWEEP['waits']}/{_SWEEP['wait_ms']:.1f}ms)")


def _sweep_host_buf(n: int, cuda: bool) -> torch.Tensor:
    """A pinned bool buffer of at least ``n`` flags from the free list (a buffer goes back only after its event completed)."""
    for i, t in enumerate(_SWEEP["free"]):
        if int(t.numel()) >= int(n):
            return _SWEEP["free"].pop(i)
    if not cuda:
        return torch.empty(max(int(n), 1024), dtype=torch.bool)
    from flliper.srt.formhp_capture_gate import gated_pin  # noqa: PLC0415

    return gated_pin(torch.empty, max(int(n), 4096), dtype=torch.bool, what="nan_response.slot_sweep")


def sweep_live_host_slots(tables: Any, blocks: Any, why: str, sync: bool = False) -> List[Tuple[int, int, int, int, str]]:
    """formhp-nanlong-1104 SLOT-SWEEP: every live 5090 expert's two scale words, finite? Review nanfix 1104 v2:

    * ENQUEUE (this call, the change's thread): under ``CAPTURE_GATE.foreign("slot_sweep")`` ONE ``torch.cat`` of the layers' small
      gs13 / gs2 tensors in their own dtype, ONE ``isfinite``, ONE non-blocking copy into a pinned flag buffer + an event -- three
      launches, no host wait (MUSS-1, SOLL lagged). The live (tier, slot) tables are snapshotted on the host with it.
    * DRAIN (here and at every NaN-response tick, :func:`sweep_drain`): a sweep whose event completed is read from pinned memory.
      A live slot found non-finite for the first time is CONFIRMED (rescued at the next cascade boundary) if the expert still lives
      there, named with the change that came before (``prev``: swept clean) and the slot's last map edit. ``seen`` keeps only the
      slots non-finite NOW (n1: a slot rescued and corrupted again is confirmed again).
    * COST: ``sweep_stats()`` (ms of this call, sum / max over the boot, the deepest queue) -- printed on the FORMHP-KVELASTIC line.
    A CPU block (tests, CPU build) is evaluated at once. ``sync`` (review MUSS-v2-2: after a change that fenced the device itself,
    a grow) waits for this sweep's event and reads it now: the pass the grow made room for does not compute before the finding.
    ``lag_ms`` (enqueue -> read) per sweep in ``sweep_stats``. -> the confirmed items of every sweep drained by this call."""
    out = sweep_drain()
    if not sweep_on() or tables is None or blocks is None:
        return out
    t0 = time.perf_counter()
    try:
        tier = np.array(tables.tier_of, copy=True)
        slot = np.array(tables.slot_of, copy=True)
        parts, meta = [], []
        for l in range(int(tier.shape[0])):
            try:
                blk = blocks[l]
            except (KeyError, IndexError):
                continue
            for f in ("gs13", "gs2"):
                t = getattr(blk, f, None)
                if isinstance(t, torch.Tensor) and t.numel():
                    parts.append(t.reshape(-1))
                    meta.append((l, f, int(t.numel())))
        if parts:
            dev = parts[0].device
            if any(p.device != dev for p in parts):
                parts = []
        if parts:
            from flliper.srt.formhp_capture_gate import CAPTURE_GATE  # noqa: PLC0415

            cuda = dev.type == "cuda"
            n = sum(m[2] for m in meta)
            with CAPTURE_GATE.foreign("slot_sweep"):
                same = all(p.dtype == parts[0].dtype for p in parts)
                flags = torch.isfinite(torch.cat(parts) if same else torch.cat([p.float() for p in parts]))
                host = _sweep_host_buf(n, cuda)
                ev = None
                if cuda:
                    host[:n].copy_(flags, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record()
                else:
                    host[:n].copy_(flags)
            _SWEEP["q"].append((ev, host, n, meta, tier, slot, tables, blocks, str(why), _SWEEP["prev"], time.monotonic()))
            _SWEEP["prev"] = str(why)
            _SWEEP["lag_max"] = max(int(_SWEEP["lag_max"]), len(_SWEEP["q"]))
            if len(_SWEEP["q"]) > SWEEP_QUEUE_CAP:
                out += sweep_drain(block_oldest=True)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks a change
        logger.warning("%s SLOT-SWEEP skipped: %s: %s", MARK, type(exc).__name__, str(exc)[:160])
    ms = (time.perf_counter() - t0) * 1e3
    _SWEEP["last_ms"] = ms
    _SWEEP["ms_sum"] = float(_SWEEP["ms_sum"]) + ms
    _SWEEP["ms_max"] = max(float(_SWEEP["ms_max"]), ms)
    out += sweep_drain(wait_all=bool(sync))
    return out


def sweep_pending() -> int:
    return len(_SWEEP["q"])


def sweep_wait_pending(why: str = "prefill start") -> List[Tuple[int, int, int, int, str]]:
    """Review MUSS-v2-2: before a PREFILL pass starts, an open sweep is waited for and read (its event only: the sweep's three
    launches, queued behind the change). Counted in ``sweep_stats`` (pre_prefill_waits=n/ms). -> the confirmed items."""
    if not _SWEEP["q"]:
        return []
    t0 = time.perf_counter()
    out = sweep_drain(wait_all=True)
    _SWEEP["waits"] = int(_SWEEP["waits"]) + 1
    _SWEEP["wait_ms"] = float(_SWEEP["wait_ms"]) + (time.perf_counter() - t0) * 1e3
    return out


def sweep_drain(block_oldest: bool = False, wait_all: bool = False) -> List[Tuple[int, int, int, int, str]]:
    """Every queued sweep whose event completed (``event.query()``, no wait; ``block_oldest`` waits for the oldest, ``wait_all`` for
    every one) is evaluated. -> the confirmed items."""
    out: List[Tuple[int, int, int, int, str]] = []
    q = _SWEEP["q"]
    while q:
        ev, host, n, meta, tier, slot, tables, blocks, why, prev = q[0][:10]
        t_q = q[0][10] if len(q[0]) > 10 else None
        if ev is not None:
            try:
                from flliper.srt.formhp_capture_gate import CAPTURE_GATE  # noqa: PLC0415

                with CAPTURE_GATE.foreign("slot_sweep_query"):
                    if block_oldest or wait_all:
                        ev.synchronize()
                        block_oldest = False
                    done = bool(ev.query())
            except Exception as _gone:  # noqa: BLE001 -- a broken event: drop this sweep (named once below)
                from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                note_poison("formhp_nan_response.sweep_drain", _gone)
                done = None
            if done is False:
                break
            if done is None:
                q.popleft()
                logger.warning("%s SLOT-SWEEP after %s dropped: its event is unreadable", MARK, why)
                continue
        q.popleft()
        if t_q is not None:
            lag = (time.monotonic() - float(t_q)) * 1e3
            _SWEEP["lags"].append(lag)
            _SWEEP["lag_ms_max"] = max(float(_SWEEP["lag_ms_max"]), lag)
        try:
            out += _sweep_eval(host[:n].numpy().copy(), meta, tier, slot, tables, blocks, why, prev)
        finally:
            _SWEEP["free"].append(host)
    return out


def _sweep_eval(fin: np.ndarray, meta: List[Tuple[int, str, int]], tier: np.ndarray, slot: np.ndarray, tables: Any, blocks: Any,
                why: str, prev: str) -> List[Tuple[int, int, int, int, str]]:
    out: List[Tuple[int, int, int, int, str]] = []
    _SWEEP["n"] += 1
    off = 0
    bad: Dict[Tuple[int, int, int], List[str]] = {}
    for l, f, n in meta:
        live = np.nonzero(tier[l] == 0)[0]
        ss = slot[l][live]
        ok = (ss >= 0) & (ss < n)
        for e, s_ in zip(live[ok].tolist(), ss[ok].tolist()):
            if not fin[off + int(s_)]:
                bad.setdefault((l, int(e), int(s_)), []).append(f)
        off += n
    new = [k for k in bad if k not in _SWEEP["seen"]]
    _SWEEP["seen"] = set(bad)   # n1 (review nanfix 1104): only what is non-finite NOW stays named
    if not new:
        return out
    _SWEEP["bad"] += len(new)
    moved = []
    try:
        cur_t, cur_s = np.asarray(tables.tier_of), np.asarray(tables.slot_of)
    except Exception:  # noqa: BLE001
        cur_t = cur_s = None
    for k in new:
        l, e, s_ = k
        if cur_t is not None and not (int(cur_t[l][e]) == 0 and int(cur_s[l][e]) == s_):
            moved.append(k)   # the expert left the slot since the sweep was queued: nothing live to rescue there
            continue
        out.append((l, e, 0, s_, f"SLOT-SWEEP after {why}: live 5090 slot scale non-finite ({','.join(bad[k])}; the sweep "
                                f"after '{prev}' was clean){_provenance(l, s_)}"))
    logger.error("%s SLOT-SWEEP after %s (previous change '%s' swept clean): %d live 5090 slot(s) newly non-finite: %s%s -- "
                 "confirmed, rescued at the next boundary (sweeps=%d bad_total=%d %s; FLLIPER_FORMHP_SLOT_SWEEP)", MARK, why, prev,
                 len(new), "; ".join(f"layer={c[0]} expert={c[1]} slot={c[3]}{_provenance(c[0], c[3])}" for c in out[:6]),
                 (" moved_since=" + ",".join(f"({l},{e})@{s_}" for l, e, s_ in moved[:6])) if moved else "",
                 _SWEEP["n"], _SWEEP["bad"], sweep_stats())
    for l in sorted({k[0] for k in new}):
        try:
            logger.error("%s", layer_words_line(blocks[l], l))
        except Exception:  # noqa: BLE001
            pass
    for c in out:
        confirmed(*c)
    if out:
        _SWEEP["act"] = True   # the prefill start acts on it (formhp_scheduler_hooks._sweep_before_prefill), not a pass later
    return out


def _rescue(drv: Any, inc: Incident) -> bool:
    """Every confirmed, not yet rescued expert of the incident -> the F4 rescue into a free CPU row of its layer. True = all done."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: PLC0415

    left = [c for c in inc.confirmed if (c[0], c[1]) not in inc.rescued]
    if not left:
        return True
    if getattr(drv, "_run_hold_commit", False):
        # v100-1225: rounds of a decode RUN are on the cards, more are launched already. A switch now changes the 5090's table under them and reaches the partners before rounds the 5090 still computes by the old
        # one. It goes out where every other switch of a RUN without a stamp does: at the pause the RUN is asked for (its boundary tick comes here with the hold off; the deadline goes on counting)
        drv._run_commit_wanted = True
        inc.held = int(getattr(inc, "held", 0)) + 1
        if inc.held == 1:
            logger.warning("%s layer %d: %d confirmed expert(s) are re-homed at the decode RUN's next round boundary, not beside its rounds (its pause is asked for)", MARK, inc.layer, len(left))
        return False
    taken = set()
    job = getattr(drv, "job", None)
    for (l, e), dst in ((getattr(job, "flip_dst", None) or {}).items() if job is not None else ()):
        taken.add((int(l), int(dst[0]), int(dst[1])))
    items = []
    for l, e, t, h, _why in left:
        # a corrupt CPU row is re-homed to a FREE row too (refilling it in place would write into a live row)
        free = drv._spares(int(l), sc.TIER_CPU, taken)
        if not free:
            logger.error("%s layer=%d expert=%d: no free CPU row to re-home it", MARK, l, e)
            return False
        r = int(free[0])
        taken.add((int(l), sc.TIER_CPU, r))
        sc._seq_open(drv.store, [(int(l), r)])
        items.append((int(l), int(e), r, int(t), int(h)))
    rj = type("NanJob", (), {"id": -1})()
    ok = sc.CascadeSwapDriver._rescue_live_corrupt(drv, rj, items)
    if ok:
        inc.rescued += [(l, e) for l, e, _r, _t, _h in items]
    return ok


def tick(drv: Any, now: Optional[float] = None) -> None:
    """From ``CascadeSwapDriver.tick`` (scheduler thread, every boundary, also while the cascade is disabled)."""
    if not on() or _ARMED["drv"] is not drv:
        return
    now = time.monotonic() if now is None else now
    try:  # formhp-nanlong-1104 v2: the lagged SLOT-SWEEPs whose events completed (their findings join this boundary's confirmed)
        sweep_drain()
        _SWEEP["act"] = False   # acted on at this boundary
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    inc: Optional[Incident] = getattr(drv, "_nan_incident", None)
    _blocked_line(now, getattr(drv, "_nan_restart_due", None))
    with _LOCK:
        hits = list(_HITS)
        _HITS.clear()
        conf = list(_CONFIRMED)
        _CONFIRMED.clear()
    if hits:
        try:  # formhp-nanpurge-1104: a hit of a request the purge aborted (its launched passes still run) opens no incident
            from flliper.srt.layers.moe import formhp_nan_purge as _np

            hits = _np.absorb(hits, now)
        except Exception as exc:  # noqa: BLE001 -- unabsorbed: the incident opens as before
            logger.warning("%s purge absorb failed: %s: %s", MARK, type(exc).__name__, exc)
    if inc is None and (hits or conf):
        if hits:
            inc = Incident(hits[0][0], now, f"nan-guard {hits[0][2]} layer {hits[0][0]}")   # the deadline runs from this boundary
            # formhp-nanlong-1104: the first non-finite tensor of the forward decides the kind; the requests of every hit are named
            inc.kind = "upstream" if hits[0][2] == "mlp_in" else "expert"
        else:
            inc = Incident(conf[0][0], now, f"live-slot audit: {conf[0][4]}")
            inc.scanned = True   # the audit already compared it with host storage
            inc.kind = "expert"
        inc.rids = {r for h in hits for r in (h[3] if len(h) > 3 else ())}
        inc.carried = inc.rids & set(_POISON.get("rids") or ())
        drv._nan_incident = inc
        drv._nan_incident_busy = True
        first = _POISON["since"] is None
        if first:
            _POISON["since"] = now
        logger.error("%s OPEN %s kind=%s rids=%s carried=%s -- the cascade plans nothing until it is resolved; deadline %.1f s and >= "
                     "%d boundaries%s", MARK, inc.why, inc.kind, _rids_short(inc.rids), _rids_short(inc.carried), deadline_s(),
                     MIN_TICKS, "; L3 receives no KV page for the rest of this boot (KV computed with the corrupt expert must not "
                     "survive a restart)" if first else "")
        if inc.kind == "upstream":
            logger.error("%s UPSTREAM layer %d: the MoE INPUT was the first non-finite tensor of the forward (every earlier MoE output "
                         "finite) -- attention / GDN state / KV pages, not an expert of this layer%s", MARK, inc.layer,
                         (f"; requests {_rids_short(inc.carried)} computed in an earlier incident's forward: their GDN / KV state "
                          "carries the earlier corruption") if inc.carried else "")
        _POISON["rids"] = set(_POISON.get("rids") or ()) | inc.rids
    if inc is None:
        return
    if hits and inc.rids is not None:
        inc.rids |= {r for h in hits for r in (h[3] if len(h) > 3 else ())}
    inc.ticks = int(getattr(inc, "ticks", 0)) + 1
    if hits:
        try:  # formhp-nanpurge-1104: the poison depth per request (the smallest extend start of its hit forwards)
            from flliper.srt.layers.moe import formhp_nan_purge as _np

            _np.collect(inc, hits)
        except Exception:  # noqa: BLE001 -- without it the purge falls back to the prompt end per request
            pass
    for c in conf:
        if (c[0], c[1]) not in {(x[0], x[1]) for x in inc.confirmed}:
            inc.confirmed.append(c)
    try:
        if not inc.scanned and inc.layer >= 0:
            inc.scanned = True
            cands = _candidates(drv, inc.layer)
            inc.cands = cands
            for c in _scan_scales(drv, inc.layer, cands):
                inc.confirmed.append(c)
        if not inc.confirmed and inc.layer >= 0:
            aud = getattr(drv, "_live_audit", None)
            if aud is not None:
                k = 0
                for e, t, h in getattr(inc, "cands", []):
                    if (e, t, h) in inc.audited or k >= AUDIT_PER_TICK:
                        continue
                    inc.audited.append((e, t, h))
                    k += 1
                    v, why = aud._compare(t, inc.layer, e, h)
                    if v in ("differ", "nonfinite"):
                        inc.confirmed.append((inc.layer, e, t, h, f"host storage: {v} {why}"))
        if inc.confirmed and _rescue(drv, inc):
            logger.error("%s RESOLVED %s: %d expert(s) re-homed from host storage in %.0f ms: %s kind=%s rids=%s (these requests "
                         "computed beside the corrupt expert: their GDN / KV state is still non-finite)", MARK, inc.why,
                         len(inc.rescued), (now - inc.t0) * 1e3,
                         "; ".join(f"layer={c[0]} expert={c[1]} tier={c[2]} home={c[3]} ({c[4]})" for c in inc.confirmed[:8]),
                         inc.kind, _rids_short(inc.rids))
            drv._nan_incident = None
            drv._nan_incident_busy = False
            # v5b2 (review): resolved -> an ORDERLY restart at the first idle (scheduler_idle_tick: no running / waiting request)
            drv._nan_restart_due = f"{inc.why}: {len(inc.rescued)} rescued"
            drv._nan_restart_t = now
            try:  # formhp-nanpurge-1104 (Fix D): its requests are aborted and their poisoned nodes purged at the next round_tick
                from flliper.srt.layers.moe import formhp_nan_purge as _np

                _np.note_resolved(inc, now)
            except Exception as exc:  # noqa: BLE001 -- named; the orderly restart still clears the nodes
                logger.error("%s purge not queued: %s: %s", MARK, type(exc).__name__, exc)
            return
    except Exception as exc:  # noqa: BLE001 -- the response itself failing is a halt reason, never a silent pass
        logger.error("%s step failed: %s: %s", MARK, type(exc).__name__, exc)
        inc.failed = f"{type(exc).__name__}: {exc}"
    # v5b review: the deadline counts in BOUNDARIES too -- a 2 s wall-clock deadline inside a 1.7-2.5 s prefill pass gave one tick
    if (now - inc.t0 >= deadline_s() and inc.ticks >= MIN_TICKS) or getattr(inc, "failed", None):
        why = (f"{inc.why}: nothing confirmed and rescued within {deadline_s():.1f} s (confirmed={len(inc.confirmed)} "
               f"rescued={len(inc.rescued)} audited={len(inc.audited)}{' failed=' + inc.failed if getattr(inc, 'failed', None) else ''}"
               f" kind={getattr(inc, 'kind', 'expert')} rids={_rids_short(getattr(inc, 'rids', ()))} "
               f"carried={_rids_short(getattr(inc, 'carried', ()))})")
        logger.error("%s HALT %s -- the server stops BY NAME (SIGQUIT to this rank, the container restarts it): no round runs on "
                     "non-finite rows", MARK, why)
        drv._nan_incident = None
        if halt_on():
            _halt(why)
