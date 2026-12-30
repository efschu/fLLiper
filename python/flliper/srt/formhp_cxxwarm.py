# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXWARM (cxx-dauerschleife-1105 §12.3): every C++ round-engine key is recorded and self-tested at BOOT, before READY.
A decode key
that first appeared under load used to learn live: warm-up rounds, the recording round, the self-test rounds -- Python rounds after
READY (230cx: python=1024). Now the boot drives those rounds itself.

How. Not a synthetic tensor batch beside the scheduler, but the REAL decode path with dummy requests: the server's warmup (after its
own warmup request, before ``ServerStatus.Up`` / "fired up and ready") sends batched ``/generate`` requests with rid prefix
``formhp-cxxwarm-`` through the tokenizer manager -> scheduler -> DFlash worker, exactly the path the load takes (batch construction,
KV / draft-window reservation, FutureMap relay, PLE stage, the tail / prep recordings and their self-tests, the draft-chain self-test,
then RUNs). That is the pattern of the existing graph captures carried one level up: every shape the load can bring is run once on
purpose. Phases (``plan``):
  * ``grow``     ONE request with a prompt of the chunked-prefill size and 1 new token: every growable workspace (fused draft-KV helper,
                 accept slots, block buffers) reaches its serving size BEFORE any recording -- a later re-allocation would invalidate a
                 recording (REARM -> a live learning round -> DEFECT);
  * per batch size k = 1 .. max_running (every bs: the keys carry the real batch size; bs32-1110 (a)): k distinct prompts of draft-window + 64 tokens (the chain's launch gate wants every length >=
    the window), ``ignore_eos``, ``max_new_tokens`` = ROUNDS_PER_KEY * block / 2 (>= warm-up + recording + self-tests of tail, prep and
    chain, then RUN rounds), in three variants: greedy; sampling (temperature / top-p: the DFlash2 selector sampling key); narrow (the
    adaptive-K window forced narrow for the requests named ``-narrow-``: the narrow tail key). The prompts are reused across phases
    (radix hits: only the first phase pays the prefill).
Then ``GET /get_server_info`` -> the scheduler's ``formhp_cxxloop`` status (managers/scheduler.get_internal_state <- :func:`status`):
every recorded tail key armed, every prep key PASS, the chain armed, every batch size 1..max_running with an armed tail key and a PASS
prep key, RUN rounds > 0. A miss is a BOOT FAILURE by name (``FORMHP-CXXWARM BOOT FAIL key=.. by=..``) -- the server does not go READY
(``FLLIPER_FORMHP_CXXWARM_STRICT``, default on); never a later fallback.

Switch ``FLLIPER_FORMHP_CXXWARM`` (default on; only with FLLIPER_FORMHP and a DFlash drafter -- nemochonk-1219 d1: or the MTP drafter,
``drafter_kind`` / ``plan_mtp`` / ``run_mtp`` / ``verdict_mtp`` below). Instruments: ``FORMHP-CXXWARM ON``,
one line per phase (wall, requests), ``FORMHP-CXXWARM BOOT OK keys=.. armed=.. pass=..`` or the FAIL lines.

Fremdprojekte: the warmup request of the server itself (sglang ``_execute_server_warmup``) and torch / sglang CUDA-graph capture per batch
size are the pattern; Basalt captures its verify windows per shape at startup (MIT, verify.cpp run_begin) -- the shape, no code.
"""

from __future__ import annotations

import inspect
import logging
import threading
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-CXXWARM"
RID_PREFIX = "formhp-cxxwarm-"
NARROW_TAG = "-narrow-"
ROUNDS_PER_KEY = 24  # tail: warm-up 4 + record/self-test; prep: warm-up 4 + record + 2 checks; chain self-test; RUN rounds after


def _on(name: str, default: str = "1") -> bool:
    return str(os.environ.get(name, default) or default).strip().lower() not in ("0", "false", "no", "off")


def enabled() -> bool:
    return _on("FLLIPER_FORMHP_CXXWARM") and _on("FLLIPER_FORMHP", "0")


def strict() -> bool:
    return _on("FLLIPER_FORMHP_CXXWARM_STRICT")


def phase_timeout_s() -> float:
    """Wall limit of ONE warm phase (``FLLIPER_FORMHP_CXXWARM_PHASE_S``, default 180 s: a phase is 96 tokens of at most 6 requests)."""
    try:
        return max(10.0, float(os.environ.get("FLLIPER_FORMHP_CXXWARM_PHASE_S", "180")))
    except ValueError:
        return 180.0


def _safe_status(get_status: Callable[[], Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    try:
        return get_status()
    except Exception as exc:  # noqa: BLE001 -- the per-phase check is a belt; the verdict reads the status again
        logger.warning("%s status after a phase unavailable: %s: %s", MARK, type(exc).__name__, exc)
        return None


def dead_keys(st: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Keys that FAILED for good (tail ``dead``, prep ``fail`` / ``dead``), with their reason when the status carries one."""
    if not st:
        return []
    out: List[Tuple[str, str]] = []
    why = st.get("dead_why") or {}
    for k, s in sorted((st.get("tail") or {}).items()):
        if s == "dead":
            out.append((f"tail:{k}", str(why.get(k, "dead"))))
    for k, s in sorted((st.get("prep") or {}).items()):
        if s in ("fail", "dead"):
            out.append((f"prep:{k}", str(s)))
    return out


CATCHUP_ATTEMPTS = int(float(os.environ.get("FLLIPER_FORMHP_CXXWARM_CATCHUP", "3") or 3))


#: nemochonk-1224: the front of a DFlash tail key whose rounds apply and count penalties (speculative/formhp_penalties, formhp_cxx_tail._key_str)
PEN = "pen/"


def _key_bs_narrow(key: str) -> Tuple[Optional[int], bool]:
    """``[pen/]bs<k>/...[/narrow]...`` (a tail key) or ``bs<k>/block../..`` (a prep key) -> (k, narrow)."""
    head = key[len(PEN) if key.startswith(PEN) else 0:].split("/", 1)[0]
    try:
        bs = int(head[2:]) if head.startswith("bs") else None
    except ValueError:
        bs = None
    return bs, "/narrow" in key


def warm_keys(st: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Keys not recorded / passed yet that may still arm: tail ``warm``, prep ``warm`` / ``checking``."""
    if not st:
        return []
    out: List[Tuple[str, str]] = []
    for k, s in sorted((st.get("tail") or {}).items()):
        if s == "warm":
            out.append(("tail", k))
    for k, s in sorted((st.get("prep") or {}).items()):
        if s in ("warm", "checking"):
            out.append(("prep", k))
    return out


def skip_ungranted(warm: List[Tuple[str, str]], st: Optional[Dict[str, Any]]) -> Tuple[List[Tuple[str, str]], List[int]]:
    """formhp-seathold-1110 (7xc3c: three CATCHUPs of 8.3 min for bs 7/8 whose seats were never granted -- more tokens per phase make it longer, never wider): the keys of a
    batch size ABOVE the most seats the runtime ever granted (``status['seats_peak']``) are left out of the catch-up. -> (the warm keys that can still arm, the skipped batch
    sizes). Peak unknown (0 / absent): nothing is skipped."""
    peak = int((st or {}).get("seats_peak", 0) or 0)
    if peak <= 0:
        return list(warm), []
    keep: List[Tuple[str, str]] = []
    skipped = set()
    for kind, key in warm:
        bs, _n = _key_bs_narrow(key)
        if bs is not None and bs > peak:
            skipped.add(int(bs))
            continue
        keep.append((kind, key))
    return keep, sorted(skipped)


def catchup_phases(base: List[Phase], warm: List[Tuple[str, str]], attempt: int) -> List[Phase]:
    """§14d: the phases that bring each still-warm key's rounds again -- every planned phase of its batch size and narrowness (a prep key:
    the greedy phase of its batch size), with more new tokens on every attempt (more rounds per phase)."""
    want: List[Phase] = []
    seen = set()
    for kind, key in warm:
        bs, narrow = _key_bs_narrow(key)
        if bs is None:
            continue
        if kind == "seg":   # CX1B3: a rung whose sweep left variants out: the variant phases of the bs (real rows, the first real round of each variant captures it)
            sw = [ph for ph in base if ph.bs == bs and ph.name.startswith("default-")]
            n = sw[0].prompt_len if sw else 2112
            for ph in variant_phases(bs, n, 8):
                if ph.name not in seen:
                    seen.add(ph.name)
                    want.append(Phase(f"catchup{attempt}-{ph.name}", ph.bs, ph.prompt_len, ph.max_new * (attempt + 1), per_req=ph.per_req))
            continue
        for ph in base:
            if ph.bs != bs or ph.name.startswith(("grow", "padcheck")) or ph.name == "prewarm":
                continue
            if kind == "tail" and ph.narrow != narrow and not masked_form():
                continue  # §19: in the masked form every tail key carries "/narrow" while no phase is narrow -- narrowness is data
            if kind == "prep" and not ph.name.startswith("greedy"):
                continue
            if ph.name.startswith("penalty-") != key.startswith(PEN):
                continue
            if ph.name in seen:
                continue
            seen.add(ph.name)
            want.append(Phase(f"catchup{attempt}-{ph.name}", ph.bs, ph.prompt_len, ph.max_new * (attempt + 1), temperature=ph.temperature,
                              top_p=ph.top_p, narrow=ph.narrow, per_req=ph.per_req))
    return want


def is_warm_rid(rid: Any) -> bool:
    return isinstance(rid, str) and rid.startswith(RID_PREFIX)


#: this start's name for its warm phases' texts in the cache
_START: List[str] = []


def _start_name() -> str:
    """The same in every process one launcher started, another one at the next start: the launcher's pid and when it began (its clock ticks since the machine came up)."""
    if not _START:
        pid = os.getppid()
        try:
            with open(f"/proc/{pid}/stat") as f:
                began = f.read().rsplit(")", 1)[1].split()[19]
        except (OSError, IndexError):   # no /proc: by the clock, each process for itself
            pid, began = os.getpid(), str(time.time_ns())
        _START.append(f"{RID_PREFIX}{pid}-{began}")
    return _START[0]


def own_texts(rid: Any, extra_key: Any) -> Any:
    """The namespace of a request's text in the cache, asked for every request at the scheduler's intake: the warm phases' prompts belong to THIS start, everybody else's keep what they came with.

    Their tokens are the same at every start, and the disk store outlives one: on the Qwen the widest warm prompt came back from there but for 1 664 of its 16 384 tokens, no wide pass ran in front of the first
    real question, and that one's took 2.1 s for 12 000 tokens instead of 1.2. Within a start the phases find each other's prompts as before (only the first one pays the prefill)."""
    return _start_name() if extra_key is None and is_warm_rid(rid) else extra_key


# ---- §19: foreign requests wait while the warm phases run ------------------------------------------------------------------------
# 230dg restart: Qwen-agent requests (/v1/messages over the router) reached the server during CXXWARM, joined the
# greedy phases' batches (sampling + greedy = the ONE sampling key of the bs) -- no greedy tail key was recorded (tail=6 instead of 12,
# BOOT OK anyway: the verdict counted any armed key per bs) and the phases took 252 s instead of 148 s (the agents' prefills between them).
_WARMING = threading.Event()
_HELD = {"n": 0, "said": False}
HOLD_POLL_S = 0.05


def warming() -> bool:
    """The warm phases are running (this process: the HTTP server's tokenizer side, where they are posted) -- or the boot's hold stands
    because they are about to (``boot_hold_begin``, formhp-boothold-1129)."""
    if _WARMING.is_set():
        return True
    return _boot_hold_standing()


# ---- (364) formhp-boothold-1129: the hold stands BEFORE the server accepts its first request -------------------------------------
# THE METAL. Z1E11 (0d54a32fd7, chain g25zr38k) 29.11.: "Uvicorn running on http://0.0.0.0:30032", "FORMHP-CXXWARM ON
# (scheduler-side recording ...)" -- the standalone route (http_server._formhp_cxxwarm_standalone) sleeps 1 s, polls
# /model_info and only THEN run_rec sets ``_WARMING``. A "POST /v1/chat/completions" of 307 tokens from outside the container passed
# ``generate_request`` in that second: "FORMHP-SEATS HOLD warmup released_at=foreign_rid rid=2b05e2e5... held=2106 MiB
# held_for_s=5.0" (c boot: held_for_s=142.6, AFTER the verdict), the warm phases lost their 8 held seats, 144 x "FORMHP-KVELASTIC
# grow" / 313 x "FORMHP-ROOM-HANDBACK" / 43 x "SEAT-PHYS wait" until "REC FAILED kind=timeout by=phase growbs-sampling-bs8: seats not
# granted after 183 s" and "BOOT FAIL: 7 key(s) not recorded" -- a server without its decode graphs for bs 3..8, and the next 125k
# request hung ("FORMHP-DRVROOM REFUSED ... (refusals=...)", 5090 driver-free 124 MiB for ten minutes).
# THE RULE. On the route that runs the warm phases without the HTTP warm-up (``--skip-server-warmup``, the Form B launcher), the hold is
# set in the lifespan BEFORE the server accepts a request and ends when the route returns (verdict + smoke over). The boot's own requests
# carry warm rids / health rids and pass as before. A hold that nobody ended is ended by its own deadline, by name -- never a server that
# holds every request for ever.
_BOOT_HOLD = threading.Event()
_BOOT_HOLD_T = {"t0": 0.0, "limit": 0.0, "expired": False}
#: /model_info wait of the standalone route (600 x 1 s) on top of the recording's whole limit and one fallback run of the HTTP phases
BOOT_HOLD_SLACK_S = 1200.0


def boot_hold_on() -> bool:
    """``FLLIPER_FORMHP_CXXWARM_BOOT_HOLD`` (default ON): the foreign-request hold stands from before the server's first accept."""
    return _on("FLLIPER_FORMHP_CXXWARM_BOOT_HOLD")


def boot_hold_limit_s() -> float:
    """The hold's own deadline: the recording's whole limit (``FLLIPER_FORMHP_CXXREC_TOTAL_S``) + ``BOOT_HOLD_SLACK_S``."""
    return float(rec_total_timeout_s()) + BOOT_HOLD_SLACK_S


def boot_hold_begin(server_args: Any, clock: Optional[Callable[[], float]] = None) -> bool:
    """Called in the HTTP process BEFORE the server accepts requests (the lifespan, right before the warm-up thread starts). True = the
    hold stands. Only where :func:`_formhp_cxxwarm_standalone` will run the warm phases: CXXWARM on, a DFlash drafter, and
    ``--skip-server-warmup`` (with the HTTP warm-up the warm-up's own request is a foreign rid and must pass)."""
    if not boot_hold_on() or not enabled():
        return False
    if drafter_kind(server_args) is None or not bool(getattr(server_args, "skip_server_warmup", False)):
        return False
    now = time.monotonic if clock is None else clock
    _BOOT_HOLD_T["t0"], _BOOT_HOLD_T["limit"], _BOOT_HOLD_T["expired"] = float(now()), boot_hold_limit_s(), False
    _BOOT_HOLD.set()
    logger.info("%s BOOT-HOLD ON: foreign requests wait from the server's first accept until the warm phases are over (the hold used to "
                "begin a second after the port opened: Z1E11 14:07:21Z, one request slipped in and the warm phases lost their seats); "
                "own deadline %.0f s (formhp-boothold-1129, FLLIPER_FORMHP_CXXWARM_BOOT_HOLD)", MARK, _BOOT_HOLD_T["limit"])
    return True


def boot_hold_end(why: str = "the warm phases are over") -> bool:
    """The route returned (verdict, smoke, or its failure): the boot's hold is over. Idempotent; True = a standing hold was ended."""
    if not _BOOT_HOLD.is_set():
        return False
    _BOOT_HOLD.clear()
    logger.info("%s BOOT-HOLD released (%s): %d foreign request(s) waited since the boot", MARK, str(why)[:120], _HELD["n"])
    return True


def _boot_hold_standing(clock: Optional[Callable[[], float]] = None) -> bool:
    """The boot's hold stands and is inside its deadline. Past the deadline it ends itself, once, by name (a hold nobody ended)."""
    if not _BOOT_HOLD.is_set():
        return False
    now = time.monotonic if clock is None else clock
    if float(now()) - _BOOT_HOLD_T["t0"] <= _BOOT_HOLD_T["limit"]:
        return True
    _BOOT_HOLD.clear()
    if not _BOOT_HOLD_T["expired"]:
        _BOOT_HOLD_T["expired"] = True
        logger.error("%s BOOT-HOLD EXPIRED after %.0f s: nobody ended the boot's hold (the warm-up thread never returned) -- %d foreign "
                     "request(s) are let through, the warm verdict of this boot is open (formhp-boothold-1129)", MARK,
                     _BOOT_HOLD_T["limit"], _HELD["n"])
    return False


async def hold_foreign(rid: Any) -> None:
    """A generate request that is not a warm phase (nor a health probe) waits until the warm phases are over -- the batches of the
    phases carry exactly the keys they plan; the request then runs as after READY."""
    import asyncio

    rids = rid if isinstance(rid, list) else [rid]
    if all(is_warm_rid(r) or (isinstance(r, str) and r.startswith(_health_prefix())) for r in rids):
        return
    _HELD["n"] += 1
    if not _HELD["said"]:
        _HELD["said"] = True
        logger.info("%s HOLD: a foreign request (rid %s) waits until the warm phases are over (they plan their batches' keys exactly; "
                    "230dg: agent requests in the greedy phases left no greedy key)", MARK, str(rids[0])[:40])
    while warming():   # the warm phases, or the boot's hold before them (formhp-boothold-1129)
        await asyncio.sleep(HOLD_POLL_S)


def _health_prefix() -> str:
    try:
        from flliper.srt.constants import HEALTH_CHECK_RID_PREFIX

        return str(HEALTH_CHECK_RID_PREFIX)
    except Exception:  # noqa: BLE001
        return "HEALTH_CHECK"


#: CX1B3 (formhp-cxxwarm-direkt-b3-1113): the rungs the boot records when the padded round makes every in-between bs ride a rung's key (None = every bs 1..max_bs, the package-(a) form)
_LADDER: List[Optional[Tuple[int, ...]]] = [None]


def set_warm_ladder(ladder: Optional[Any]) -> None:
    """Set (or clear with None / empty) the rungs ``warm_bs`` returns."""
    _LADDER[0] = tuple(sorted({int(b) for b in ladder if int(b) >= 1})) if ladder else None


def warm_ladder() -> Optional[Tuple[int, ...]]:
    return _LADDER[0]


def rungs_on() -> bool:
    """``FLLIPER_FORMHP_CXXWARM_RUNGS`` (default ON): record the ladder rungs only, while FORMHP-ROUNDPAD is on and proves itself at the boot (``padcheck`` phase)."""
    return _on("FLLIPER_FORMHP_CXXWARM_RUNGS") and _on("FLLIPER_FORMHP_ROUNDPAD")


def ladder_for(server_args: Any, max_bs: int) -> Optional[Tuple[int, ...]]:
    """The captured decode ladder of this launch cut to ``max_bs`` with ``max_bs`` as its top rung (``formhp_rows._capture_bs``, the same list ``formhp_roundpad.worker_ladder`` pads
    to); None when the rung form is off, the ladder is unreadable, or it is dense (nothing to pad: every bs is a rung)."""
    if not rungs_on():
        return None
    try:
        from flliper.srt import formhp_rows as _fr

        lad = {int(b) for b in _fr._capture_bs(server_args) if 1 <= int(b) <= int(max_bs)}
    except Exception:  # noqa: BLE001 -- no ladder, every bs
        return None
    lad.add(int(max_bs))
    if len(lad) >= int(max_bs):
        return None
    return tuple(sorted(lad))


def warm_bs(max_bs: int, ladder: Optional[Any] = None) -> Tuple[int, ...]:
    """The batch sizes the boot warms and the verdict demands. bs32-1110 (a): EVERY bs 1..max_bs -- the tail / prep keys carry the REAL batch size (``len(batch.seq_lens)``, the recording
    binds the shapes of that many rows), so a bs between two ladder rungs (9, 11, 13 ...) has a key of its own; a key that is not recorded at boot would learn live in Python after READY
    (nothing in the round path in Python). CX1B3: with FORMHP-ROUNDPAD proven at the boot (``set_warm_ladder``) the keys sit on the RUNGS (``formhp_roundpad.key_bs``: bs 9
    runs on the rung-10 key) and this list is the ladder again (15 rungs at 32 seats)."""
    lad = _LADDER[0] if ladder is None else ladder
    if lad:
        return tuple(sorted({int(b) for b in lad if 1 <= int(b) <= max(1, int(max_bs))}))
    return tuple(range(1, max(1, int(max_bs)) + 1))


def missing_families(st: Optional[Dict[str, Any]], max_bs: int) -> List[Tuple[str, str]]:
    """§19: per batch size the two tail key families the phases plan -- greedy (no sampling tuple) and sampling -- that have NO key in the
    status at all (never seen: the catch-up brings their phases again; the verdict names them). nemochonk-1224: and the family of the rounds with a penalty,
    where the boot warmed it (status ``penalty_key``)."""
    if not st:
        return []
    tail = st.get("tail") or {}
    out: List[Tuple[str, str]] = []
    for bs in warm_bs(max_bs):
        keys = [k for k in tail if _key_bs_narrow(k)[0] == bs and not k.startswith(PEN)]
        narrow = "/narrow" if masked_form() else ""
        if st.get("penalty_key") and not any(k.startswith(PEN) and _key_bs_narrow(k)[0] == bs for k in tail):
            out.append(("tail", f"{PEN}bs{bs}/track=True/interval=256{narrow}/sampling=selacc"))
        if not any("/sampling=" not in k for k in keys):
            out.append(("tail", f"bs{bs}/track=True/interval=256{narrow}"))
        if not any("/sampling=" in k for k in keys):
            out.append(("tail", f"bs{bs}/track=True/interval=256{narrow}/sampling=selacc"))
    return out


def missing_variants(st: Optional[Dict[str, Any]], max_bs: int) -> List[Tuple[int, int, int]]:
    """CX1B3: (rung, captured, expected) of every warm rung whose selector-accept family holds fewer variants than the sweep plans. Empty when the status does not carry the count
    (no selacc segment yet / sweep off: ``selacc_expected`` 0)."""
    if not st:
        return []
    want = int(st.get("selacc_expected", 0) or 0)
    if want <= 0:
        return []
    have = st.get("selacc_variants") or {}
    out: List[Tuple[int, int, int]] = []
    for bs in warm_bs(max_bs):
        n = int(have.get(bs, have.get(str(bs), 0)) or 0)
        if n < want:
            out.append((int(bs), n, want))
    return out


def segment_cap(server_args: Any = None, max_bs: Optional[int] = None) -> int:
    """CX1B3 (review b2): the entry cap of the selacc SegmentGraph, sized from the census, not the stock 64 (``SegmentGraph.max_keys``: the oldest entry is dropped WITH its graph, so an undersized cap
    drops swept variants, the gates append phases that drop again, and ``switch_selacc`` returns ``selacc_capture`` after READY = a graph captured at run time). Rule: (every bs 1..max_bs --
    the cap must also hold the fallback form without rungs) x (variants per family + 1) x families (``FLLIPER_FORMHP_SELACC_FAMILIES``, default 2: the guard on / off key) + 64 spare.
    ``FLLIPER_FORMHP_SELACC_MAX_KEYS`` overrides. 8 seats 8 x 13 x 2 + 64 = 272; 16: 480; 32: 896."""
    try:
        ov = int(float(os.environ.get("FLLIPER_FORMHP_SELACC_MAX_KEYS", "0") or 0))
    except ValueError:
        ov = 0
    if ov > 0:
        return ov
    mb = max_bs if max_bs is not None else int(getattr(server_args, "max_running_requests", None) or 1)
    try:
        fams = max(1, int(float(os.environ.get("FLLIPER_FORMHP_SELACC_FAMILIES", "2") or 2)))
    except ValueError:
        fams = 2
    per = (SELACC_SWEEP_COUNT if sweep_on() else 1 + 9) + 1
    return max(64, int(mb) * per * fams + 64)


def budget_s() -> float:
    """The bound for a whole recording (13.11.: C++ recordings of bs32 in less than five minutes): ``FLLIPER_FORMHP_CXXREC_BUDGET_S``, default 300 s."""
    try:
        return max(1.0, float(os.environ.get("FLLIPER_FORMHP_CXXREC_BUDGET_S", "300")))
    except ValueError:
        return 300.0


#: how many selector-accept variants the sweep captures per rung (``dflash_worker_v2.SELACC_SWEEP_BASE``; a test pins the two equal -- this module stays free of the worker's imports)
SELACC_SWEEP_COUNT = 12


def key_census(max_bs: int, ladder: Optional[Any] = None, sampling: bool = True, sweep_variants: Optional[int] = None) -> Dict[str, int]:
    """CX1B3: the DISTINCT keys a boot to ``max_bs`` seats records, counted from the plan's own rules: per rung one tail key greedy, one tail key sampling (``sampling=selacc``), one for penalties, one prep
    key; the one draft chain; and the selector-accept variants (a variant graph per rung and variant: ``sweep_variants`` per rung with the sweep, else the default phase's plus one per variant phase)."""
    rungs = warm_bs(max_bs, ladder)
    tail = len(rungs) * ((3 if penalty_warm() else 2) if sampling else 1)   # nemochonk-1224: one more for the rounds with a penalty
    sv = (SELACC_SWEEP_COUNT if sweep_on() else 0) if sweep_variants is None else int(sweep_variants)
    variants = 0
    if sampling:
        variants = sum((sv if sv else 1 + len(variant_mixes(b))) for b in rungs)
    return {"rungs": len(rungs), "tail": tail, "prep": len(rungs), "chain": 1, "variants": variants, "keys": tail + len(rungs) + 1 + variants}


def project_s(points: Any, fixed_s: float, rungs: Any, scaling_s: float = 0.0, scale: float = 1.0) -> Optional[float]:
    """CX1B3 (review e): the projected wall of a boot with ``rungs`` -- ``fixed_s`` (the phases that do not scale with the rung count: prewarm / grow / prime / growbs / padcheck, as measured) plus,
    per target rung, the seconds a rung costs, fitted LINEARLY (least squares) on the measured (bs, seconds) points of this boot (all phases of that bs: seat wait + run). One point: its
    value for every rung; none: None. A projection from the measured phases, not a measurement. CX4B5: ``scaling_s`` = the measured seconds of the phases that grow with the seat count (prime: max_bs prompts
    prefilled; growbs-*: max_bs rows decoded -- BS16F boot 11:30-11:31: growbs-sampling-bs16 54.9 s against 1.4 s at 8 seats), multiplied by ``scale`` (target seats / measured seats);
    ``fixed_s`` stays constant (prewarm / grow / padcheck). Linear in the seats -- an ASSUMPTION: the 8 -> 16 step measured ~39x, not 2x (a host stall of 23 s inside it is unexplained)."""
    pts = [(float(b), float(t)) for b, t in points]
    if not pts:
        return None
    n = len(pts)
    mx = sum(b for b, _ in pts) / n
    my = sum(t for _, t in pts) / n
    sxx = sum((b - mx) ** 2 for b, _ in pts)
    slope = 0.0 if sxx <= 0 else sum((b - mx) * (t - my) for b, t in pts) / sxx
    icpt = my - slope * mx
    return float(fixed_s) + float(scaling_s) * float(scale) + sum(max(0.0, icpt + slope * float(r)) for r in rungs)


def padding_live(st: Optional[Dict[str, Any]]) -> bool:
    """CX1B3: the padded round ran at the boot and is not switched off (``roundpad`` of the status): rounds > 0 and no ``off`` reason. A status without the field (old worker) = not live."""
    rp = (st or {}).get("roundpad") or {}
    return int(rp.get("rounds", 0) or 0) > 0 and not rp.get("off")


def is_narrow_rid(rid: Any) -> bool:
    return is_warm_rid(rid) and NARROW_TAG in rid


@dataclass
class Phase:
    name: str
    bs: int
    prompt_len: int
    max_new: int
    temperature: Optional[float] = 0.0   # None: the request names no sampling parameter (the model's generation-config defaults)
    top_p: Optional[float] = None
    narrow: bool = False
    per_req: Optional[List[Dict[str, Any]]] = None  # §15: explicit sampling parameters per request (a variant / mixed phase)
    prompt_base: int = 0  # §29: the prompt index of request 0 (a phase that must not share a radix prefix with the others)


#: §29: the prewarm prefill's prompt length floor and its prompt index (far from the phases' 0 .. max_bs - 1)
PREWARM_MIN_ROWS = 1024
PREWARM_PROMPT_BASE = 997


def prewarm_on() -> bool:
    """§29 ``FLLIPER_FORMHP_CXXWARM_PREWARM`` (default on): a short prefill runs the long-prefill kernels once before the wide grow phase."""
    return _on("FLLIPER_FORMHP_CXXWARM_PREWARM")


def selacc_family() -> bool:
    """§15: the selector accept's sampling flags as variants of one family (``FLLIPER_FORMHP_SELACC_FAMILY``, default on)."""
    return os.environ.get("FLLIPER_FORMHP_SELACC_FAMILY", "1").strip().lower() not in ("0", "false", "off", "no")


#: §15: sampling parameter sets of the variant phases (default, top_p 0.9 / 0.95, top_k 20 / 40, min_p, top_k + top_p,
#: greedy mixed; plus the agents' load: model defaults top_k 20 / top_p 0.95, and those mixed with greedy rows = top_k 20 non-uniform).
#: Every restriction is named explicitly (the model's generation-config defaults cannot move the flags); top_p 0.95 is the same variant as
#: 0.9 (a value is data), so it rides in the mixed batch.
_P_ALL = {"top_k": -1, "top_p": 1.0, "min_p": 0.0}
VARIANT_SETS: List[Tuple[str, Dict[str, Any]]] = [
    ("topp", {"temperature": 0.7, **_P_ALL, "top_p": 0.9}),
    ("topk20", {"temperature": 0.7, **_P_ALL, "top_k": 20}),
    ("topk40", {"temperature": 0.7, **_P_ALL, "top_k": 40}),
    ("minp", {"temperature": 0.7, **_P_ALL, "min_p": 0.05}),
    ("topk20topp", {"temperature": 0.7, **_P_ALL, "top_k": 20, "top_p": 0.9}),
    ("temp", {"temperature": 0.7, **_P_ALL}),
]
_GREEDY = {"temperature": 0.0}
_DEFAULT: Dict[str, Any] = {}


def variant_mixes(bs: int) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """The per-request parameter lists of the variant phases of batch size ``bs``: each homogeneous set, then mixed batches -- default
    with greedy rows (top_k 20 non-uniform, the agents' common mix) and everything mixed (all flags at once)."""
    out = [(name, [dict(p) for _ in range(bs)]) for name, p in VARIANT_SETS]
    if bs > 1:
        out.append(("mixgreedy", [dict(_GREEDY) if i % 2 else dict(_DEFAULT) for i in range(bs)]))
        pool = [dict(_DEFAULT), dict(_GREEDY), *[dict(p) for _n, p in VARIANT_SETS], {"temperature": 0.7, **_P_ALL, "top_p": 0.95}]
        out.append(("mixall", [pool[i % len(pool)] for i in range(bs)]))
        # §62 (230ea -- the one variant captured AFTER READY: bs6 (True, True, False, 20, None, True, 'joint') = rows with top_k 20 + top_p 0.95
        # beside greedy rows (top_k 1)): the agents' explicit parameters mixed with greedy rows. ``mixgreedy`` only mixed the request-WITHOUT-parameters
        # default (top_k off here) with greedy rows, ``mixall`` has a min_p row; this is the missing flag combination, a short phase per bs > 1
        agent = {"temperature": 0.7, **_P_ALL, "top_k": 20, "top_p": 0.95}
        out.append(("mixagent", [dict(_GREEDY) if i % 2 else dict(agent) for i in range(bs)]))
    return out


def masked_form() -> bool:
    """§15: adaptive-K's masked accept form (formhp_adaptive_k_rt, ``FLLIPER_FORMHP_AK_MASKED_FORM``, default on)."""
    return os.environ.get("FLLIPER_FORMHP_AK_MASKED_FORM", "1").strip().lower() not in ("0", "false", "off", "no")


_SWEEP_GROUP: List[Optional[bool]] = [None]


def set_sweep_group(on: Optional[bool]) -> None:
    """CX1B3 (review d): the sweep decision of the GROUP (the recorder votes once at the start: every rank plans the same phases whatever its own env says). None = the env decides."""
    _SWEEP_GROUP[0] = None if on is None else bool(on)


def sweep_local() -> bool:
    """This rank's own reading of ``FLLIPER_FORMHP_SELACC_SWEEP`` (default ON) and the selacc family switch -- what it votes with."""
    return _on("FLLIPER_FORMHP_SELACC_SWEEP") and selacc_family()


def sweep_on() -> bool:
    """CX1B3: the selector-accept variants of a family are captured in one step by the first sampling round of the family (``SegmentGraph.sweep``), so the plan carries no variant phases. Off: one
    decode phase per variant (the old form). The group decision (``set_sweep_group``) wins once the recorder has voted; before that / without a recorder this rank's env decides
    (``FLLIPER_FORMHP_SELACC_SWEEP``, default ON)."""
    g = _SWEEP_GROUP[0]
    return sweep_local() if g is None else bool(g)


def variant_phases(k: int, n: int, block: int) -> List[Phase]:
    """The variant phases of batch size ``k``: each homogeneous sampling set, then the mixed batches (:func:`variant_mixes`)."""
    v_new = max(8, 3 * int(block))
    return [Phase(f"var{vname}-bs{k}", k, n, v_new, per_req=per) for vname, per in variant_mixes(k)]


def penalty_warm() -> bool:
    """FORMHP-PENALTY: rounds of requests with a penalty have a recording of their own per batch size (speculative/formhp_penalties, the key's ``pen``). Some clients send one with every request, so the boot makes
    them, too: nobody's first answer learns. On: FLLIPER_FORMHP_PENALTY and FLLIPER_FORMHP_CXXWARM_PENALTY (both by default)."""
    from flliper.srt.speculative.formhp_penalties import switch_on

    return switch_on() and _on("FLLIPER_FORMHP_CXXWARM_PENALTY")


#: what the penalty phases' requests bring: every kind is the same recording (which of them a seat has stands in its tables). Mild ones: the random prompt's answer has to run its length
PENALTIES = {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.05, "frequency_penalty": 0.05}


def penalty_phase(k: int, n: int, new: int, prompt_base: int = 0) -> Phase:
    """``k`` requests with penalties, half the rounds of the other phases: warm-up, recording and the checks need five to ten."""
    return Phase(f"penalty-bs{k}", k, n, max(8, int(new) // 2), per_req=[dict(PENALTIES) for _ in range(k)], prompt_base=prompt_base)


def padcheck_bs(max_bs: int) -> int:
    """The smallest bs that is NOT a rung of the warm ladder (0 = every bs is a rung / no ladder): the padcheck phase runs there."""
    lad = _LADDER[0]
    if not lad:
        return 0
    return next((b for b in range(2, int(max_bs)) if b not in lad), 0)


def plan(max_bs: int, window: int, block: int, chunk: int, sampling: bool = True, narrow: bool = True) -> List[Phase]:
    """The boot's warm phases (see the module docstring)."""
    out = [Phase("grow", 1, max(int(chunk), int(window) + 64), 1)]
    if prewarm_on():
        # §29 (230dl: the boot's FIRST long prefill chunk -- 3584 rows of the grow phase, priced 3329 MiB by the plan -- took
        # torch allocated +3428 MiB and OOMed at the next 356 MiB; 230dk's steady chunks measured 0.6-0.7 MiB / row: the first use of the
        # long-prefill kernels -- Triton cold loads, autotune and workspaces -- rides on that chunk, unbooked): ONE short prefill before
        # the wide grow phase runs those kernels once, before READY (no serving width changes). Its own prompt (no radix prefix shared
        # with the grow prompt: the grow phase stays a full-width prefill). FORMHP-CHUNK-FIT FIRST-CHUNK names the effect.
        out.insert(0, Phase("prewarm", 1, max(PREWARM_MIN_ROWS, int(window) + 64), 1, prompt_base=PREWARM_PROMPT_BASE))
    new = max(8, ROUNDS_PER_KEY * int(block) // 2)
    n = int(window) + 64
    if int(max_bs) > 1:
        # §14d (230db: 7 keys REARMed back to "warm" after their phase -- ``worker.round_buffers`` / ``fused_kv_helper`` workspaces /
        # the re-allocation generation moved when a LATER phase brought a bigger batch): the decode-side buffers that grow with the batch
        # (draft block, accept slots, fused KV workspaces, the selector's dense q, the narrow row masks) reach their serving size FIRST, at
        # the seat count, before any key records
        g_new = max(8, 4 * int(block))
        out.append(Phase(f"growbs-sampling-bs{max_bs}", int(max_bs), n, g_new, temperature=0.7, top_p=0.9))
        if narrow:
            out.append(Phase(f"growbs-narrow-bs{max_bs}", int(max_bs), n, g_new, narrow=True))
        pc = padcheck_bs(max_bs)
        if pc:
            # CX1B3: ONE short phase at the first in-between bs BEFORE the rung phases: its rounds run padded to the rung (FORMHP-ROUNDPAD) or the boot knows it cannot record the rungs only
            out.append(Phase(f"padcheck-bs{pc}", pc, n, max(8, 3 * int(block))))
    for k in warm_bs(max_bs):   # bs32-1110 A4: the ladder rungs, not 1..max_bs
        out.append(Phase(f"greedy-bs{k}", k, n, new))
        if sampling and selacc_family():
            # §15 (sampling as data, design (b)): ONE sampling key per bs, recorded by the model-default phase (the agents' parameters:
            # 230bw / 230cz served sampling=True,True,False,20,20 = generation-config temperature 1.0 / top_p 0.95 / top_k 20); every
            # other flag combination is a VARIANT of the selector-accept family -- a short phase each captures its graph (2 eager rounds +
            # the segment's self-test capture), no tail recording
            out.append(Phase(f"default-bs{k}", k, n, new, temperature=None))
            if not sweep_on():   # CX1B3: with the sweep the default phase's first sampling round captures every variant of the family in one step
                out.extend(variant_phases(k, n, block))
        elif sampling:
            # the sampling key carries the sampling flags / top-k values: the model's defaults (what a request without parameters gets,
            # e.g. the agents') and one explicit temperature / top-p pair
            out.append(Phase(f"default-bs{k}", k, n, new, temperature=None))
            out.append(Phase(f"sampling-bs{k}", k, n, new, temperature=0.7, top_p=0.9))
        if sampling and penalty_warm():
            out.append(penalty_phase(k, n, new))
        if narrow and not masked_form():
            # §15: with adaptive-K's masked accept form (default) a narrowed window IS the wide key (narrow = data): no narrow phases
            out.append(Phase(f"narrow-bs{k}", k, n, new, narrow=True))
            if sampling:
                out.append(Phase(f"narrowdefault-bs{k}", k, n, new, temperature=None, narrow=True))
    return out


def prompt_ids(i: int, n: int, vocab: int = 32000, lo: int = 100) -> List[int]:
    """Deterministic distinct prompt ``i`` (no special ids: ``lo`` .. vocab-1; lo = 100 for the Qwen vocabulary, the first text id of a
    tokenizer whose control ids reach further -- Mistral's Tekken keeps 0..999 for them)."""
    lo = max(0, int(lo))
    span = max(1000, int(vocab) - 100 - lo)
    return [lo + (i * 7919 + j * 104729 + (j * j) % 977) % span for j in range(int(n))]


def payload(ph: Phase, vocab: int, lo: int = 100) -> Dict[str, Any]:
    rids = [f"{RID_PREFIX}{ph.name}{NARROW_TAG if ph.narrow else '-'}{i}-{int(time.time() * 1e3) % 10**9}" for i in range(ph.bs)]
    ids = [prompt_ids(int(ph.prompt_base) + i, ph.prompt_len, vocab, lo) for i in range(ph.bs)]
    sp: Dict[str, Any] = {"max_new_tokens": ph.max_new, "ignore_eos": True}
    if ph.temperature is not None:
        sp["temperature"] = ph.temperature
    if ph.top_p is not None:
        sp["top_p"] = ph.top_p
    if ph.per_req:
        sps = [{"max_new_tokens": ph.max_new, "ignore_eos": True, **p} for p in ph.per_req[: ph.bs]]
        return {"input_ids": ids if ph.bs > 1 else ids[0], "rid": rids if ph.bs > 1 else rids[0],
                "sampling_params": sps if ph.bs > 1 else sps[0]}
    return {"input_ids": ids if ph.bs > 1 else ids[0], "rid": rids if ph.bs > 1 else rids[0], "sampling_params": sp}


def verdict(st: Optional[Dict[str, Any]], max_bs: int) -> List[Tuple[str, str]]:
    """The misses of the scheduler's status (``status``) as (key, by); [] = every key armed / passed."""
    if not st:
        return [("-", "no formhp_cxxloop status from the scheduler")]
    miss: List[Tuple[str, str]] = []
    det = st.get("tail_detail") or {}
    for k, s in sorted((st.get("tail") or {}).items()):
        if s != "armed":
            d = det.get(k) or {}
            why = s if not d else (f"{s} (last={d.get('last', '-')} seen={d.get('seen', '-')} tests={d.get('tests', '-')} "
                                   f"defers={d.get('defers', '-')} waits={d.get('waits', '-')}"
                                   + (f" dead={d.get('dead')}" if d.get("dead") else "") + ")")
            miss.append((f"tail:{k}", why))
    pdet = st.get("prep_detail") or {}
    for k, s in sorted((st.get("prep") or {}).items()):
        if s != "pass":
            d = pdet.get(k) or {}
            # §15b (230dd: "prep:bs4 by=checking" said nothing about why): seen rounds, checks left, waits, defers, the reason
            why = s if not d else (f"{s} (seen={d.get('seen', '-')} checks_left={d.get('checks_left', '-')} waits={d.get('waits', '-')} "
                                   f"defers={d.get('defers', '-')}" + (f" dead={d.get('dead')}" if d.get("dead") else "") + ")")
            miss.append((f"prep:{k}", why))
    if st.get("chain") != "armed":
        miss.append(("chain", str(st.get("chain"))))
    for bs in warm_bs(max_bs):
        if bs not in set(int(x) for x in (st.get("tail_bs_armed") or [])):
            miss.append((f"tail:bs{bs}", "no armed key"))
        if bs not in set(int(x) for x in (st.get("prep_bs_pass") or [])):
            miss.append((f"prep:bs{bs}", "no passed key"))
    if int(st.get("run_rounds", 0) or 0) <= 0:
        miss.append(("run", "no RUN round during the warm phases"))
    for _kind, key in missing_families(st, max_bs):  # §19: a planned key family with no key at all would learn live
        miss.append((f"tail:{key}", "no key of this family (its phases never ran alone)"))
    for bs, have, want in missing_variants(st, max_bs):  # CX1B3: a rung whose selector-accept variants are not all captured would learn them live
        miss.append((f"seg:bs{bs}", f"{have} of {want} selacc variants captured"))
    if int(st.get("selacc_evicted", 0) or 0) > 0:  # CX1B3 (review b2): the cap dropped graphs -- they capture again at run time
        miss.append(("seg:evict", f"{int(st['selacc_evicted'])} selacc entries evicted by the cap {st.get('selacc_cap', '?')} (FORMHP-SEGGRAPH EVICT)"))
    return miss


def _say_selftests(st: Optional[Dict[str, Any]]) -> None:
    """nemochonk-1222: the boot's end says how many ways a failed self-test turned off on the host, also when it is none (formhp_selftest_report). Never raises."""
    try:
        from flliper.srt import formhp_selftest_report as _sr

        _sr.say_of(st)
    except Exception as exc:  # noqa: BLE001 -- a line less never decides a boot
        logger.warning("BOOT-SELFTESTS line not written: %s: %s", type(exc).__name__, str(exc)[:200])


def status(worker: Any) -> Dict[str, Any]:
    """The scheduler side (managers/scheduler.get_internal_state): the round engine's key states of this DFLASH worker."""
    from flliper.srt.speculative import formhp_cxx_tail as ct

    key_str = ct._key_str
    out: Dict[str, Any] = {"tail": {}, "prep": {}, "chain": "none", "tail_bs_armed": [], "prep_bs_pass": [], "run_rounds": 0}
    t = worker.__dict__.get("_cxx_tail_stage") or None  # formhp_cxx_tail.for_worker's cache (False = off)
    if t is None:
        # nemochonk-1219 (d1): the MTP worker's stage (formhp_mtp_cxx_tail.for_worker's cache) -- the same entries, keys ``mtp/w<W>/bs<k>/...``
        t = worker.__dict__.get("_cxx_tail_stage_mtp") or None
        if t is not None:
            out["spec"] = "mtp"
            out["python_by"] = dict(getattr(t, "counts", {}) or {})
            out["sampling_key"] = bool(mtp_sampling_key())   # d2: the verdict asks for an armed sampling key per batch size
            out["tol_hits"] = int(getattr(t, "tol_hits", 0) or 0)   # d6: self-test rounds whose head arithmetic differed within the tolerance contract
            # G2: the mask kernel is in every recording -- check rounds WITH a request's mask that cuts, by key family, and the rest of its counts
            out["grammar"] = bool(ct.GRAMMAR.usable())
            out["mask_checks"] = dict(ct.GRAMMAR.mask_checks)
            out["grammar_line"] = ct.GRAMMAR.describe()
    del ct
    if t is not None:
        from flliper.srt.speculative import formhp_penalties as _pen

        out["penalty_key"] = bool(penalty_warm() and _pen.active() is not None and (out.get("spec") != "mtp" or mtp_sampling_key()))   # nemochonk-1224: the verdict asks for a key that serves penalties per batch size, where the card counts them
        for key, e in t.entries.items():
            out["tail"][key_str(key)] = e.state
            out.setdefault("tail_detail", {})[key_str(key)] = {
                "seen": int(getattr(e, "seen", 0)), "tests": int(getattr(e, "tests", 0)), "defers": int(getattr(e, "defers", 0)),
                "waits": int(getattr(e, "waits", 0)), "last": str(getattr(e, "last_why", "") or "-"),
                "dead": str(getattr(e, "dead", "") or "")[:200]}
            if e.state == "dead":
                out.setdefault("dead_why", {})[key_str(key)] = str(getattr(e, "dead", "") or "dead")[:300]
            if e.state == "armed" and "pen" not in str(key[5] if len(key) > 5 else "").split("/"):
                out["tail_bs_armed"].append(int(key[0]))
        out["engine_rounds"], out["python_rounds"] = int(t.engine_rounds), int(t.python_rounds)
    d = worker.__dict__.get("_cxx_df_full") or None
    if d is not None:
        for key, e in d.entries.items():
            out["prep"][f"bs{key[0]}/block{key[1]}/{key[2]}"] = e.state
            out.setdefault("prep_detail", {})[f"bs{key[0]}/block{key[1]}/{key[2]}"] = {
                "seen": int(getattr(e, "seen", 0)), "checks_left": int(getattr(e, "checks_left", 0)),
                "waits": int(getattr(e, "check_waits", 0)), "defers": int(getattr(e, "defers", 0)),
                "dead": str(getattr(e, "dead", "") or "")[:200]}
            if e.state == "pass":
                out["prep_bs_pass"].append(int(key[0]))
    ch = worker.__dict__.get("_draft_chain")
    if ch is not None:
        out["chain"] = str(getattr(ch, "mode", "none"))
    r = worker.__dict__.get("_cxx_df_run") or None
    if r is not None:
        out["run_rounds"] = int(getattr(r, "rounds", 0))
        out["run_counts"] = dict(getattr(r, "counts", {}) or {})
    out["tail_bs_armed"] = sorted(set(out["tail_bs_armed"]))
    out["prep_bs_pass"] = sorted(set(out["prep_bs_pass"]))
    wd = worker.__dict__
    out["roundpad"] = {"on": bool(wd.get("_roundpad_on")), "off": str(wd.get("_roundpad_off") or ""), "rounds": int(wd.get("_roundpad_rounds", 0) or 0)}   # CX1B3: did the padding run
    seg = wd.get("_selacc_seg")
    if seg is not None:   # CX1B3: captured selector-accept variants per family (the key_extra batch size = the rung) and how many the sweep plans
        try:
            from flliper.srt.speculative import dflash_worker_v2 as _w2

            out["selacc_variants"] = {int(b): int(n) for b, n in seg.family_counts().items()}
            out["selacc_evicted"] = int(getattr(seg, "evicted", 0))
            out["selacc_cap"] = int(getattr(seg, "_max_keys", 0))
            out["selacc_sweep_mib"] = round(float(getattr(seg, "sweep_mib", 0.0)), 1)
            out["selacc_sweep_refused"] = int(getattr(seg, "sweep_refused", 0))
            fs = getattr(seg, "family_stats", None)
            if fs is not None:
                out["selacc_families"], out["selacc_families_max_per_bs"] = (int(x) for x in fs())
            out["selacc_sweep_ms"] = round(float(getattr(seg, "sweep_ms", 0.0)), 1)
            out["selacc_expected"] = len(_w2.SELACC_SWEEP_BASE) if _w2.selacc_sweep_on() else 0
        except Exception:  # noqa: BLE001 -- a reading only
            pass
    try:  # formhp-seathold-1110: the most decode seats this process ever granted (0 = no seat runtime: unknown) -- CATCHUP skips batch sizes above it
        from flliper.srt import formhp_seats as _fs

        out["seats_peak"] = int(_fs.seats_peak())
    except Exception:  # noqa: BLE001 -- a reading only
        out["seats_peak"] = 0
    try:  # nemochonk-1222: what a failed self-test turned off on this rank, for the line beside the boot's verdict
        from flliper.srt import formhp_selftest_report as _sr

        out["selftests"] = _sr.snapshot()
    except Exception:  # noqa: BLE001 -- a reading only: the line then says it has none
        pass
    return out


# ---- nemochonk-1219 (d1): the warm phases of the MTP drafter -------------------------------------------------------------------------
# THE METAL. The Mistral boots of 19.12. (drafter=mtp, --speculative-algorithm NEXTN) wrote no CXXWARM line at all: every gate here asked
# for "DFLASH". The server went READY cold -- the FIRST request paid the Triton cold loads and the round engine's learning rounds:
# 'FORMHP-CXXLOOP DEFECT python_round reason=warmup' (8 Python rounds a key, then the recording + 2 check rounds), DECODE-HOST-SPLIT of the
# first 64 rounds 'wall_ms=20.5/1264.0 ... launch_ms=0.7/944.3 accept_ms=0.0/492.4', the first 14k prefill 937 / 957 tok/s against ~3 000
# warm (bench_betrieb.py, three boots), 'Prefill rank batch, #new-token: 29 ... gpu-ms: 1749.9'. Qwen's boot runs those rounds itself and
# holds foreign requests until its verdict ('FORMHP-CXXWARM BOOT OK ... no live learning round after READY').
# THE RULE. The same boot stage for the MTP drafter, on the HTTP phase route (the MTP worker has no scheduler-side recorder): one short and
# one chunk-wide prefill (the prefill kernels' first use), then per batch size 1 .. max_running a greedy phase long enough for the key's
# warm-up + recording + cross-round checks + engine rounds, and a short sampling phase (the sampling round's kernels: under MTP a sampling
# round runs the Python stretch, it has no key). Verdict: every recorded tail key armed, an armed key for every batch size, engine rounds
# > 0 -- else BOOT FAIL by name and no READY (FLLIPER_FORMHP_CXXWARM_STRICT), exactly the DFlash rule. Foreign requests wait (the hold
# above). What the DFlash verdict asks beyond that (prep keys, the chain, RUN rounds) belongs to stages the MTP worker does not have.
MTP_PROMPT = 64          # tokens of a decode phase's prompt (the MTP round has no draft-window launch gate)
MTP_SAMPLING_ROUNDS = 8  # a sampling phase WITHOUT a sampling key (FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING=0): the kernels' first use only


def mtp_sampling_key() -> bool:
    """nemochonk-1219 (d2): the MTP tail stage records sampling rounds (formhp_mtp_cxx_tail._sampling_key; default on) -- the boot then
    gives every batch size a sampling phase as long as the greedy one and the verdict asks for an armed sampling key too."""
    return _on("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING")


def drafter_kind(server_args: Any) -> Optional[str]:
    """The Form B drafter whose round engine the boot warms: ``dflash`` | ``mtp`` | None (no stage for this server)."""
    algo = str(getattr(server_args, "speculative_algorithm", "") or "").upper()
    if "DFLASH" in algo:
        return "dflash"
    if ("NEXTN" in algo or algo.endswith("EAGLE")) and str(os.environ.get("FLLIPER_FORMHP_DRAFTER", "") or "").strip().lower().startswith("mtp"):
        return "mtp"
    return None


def first_text_id(server_args: Any) -> int:
    """The first token id a warm prompt may use: behind the tokenizer's control ids. Mistral's tokenizers keep 0..999 for them and the
    256 byte ids follow (tekken.json ``default_num_special_tokens``); everything else keeps the old floor."""
    return 1300 if str(getattr(server_args, "load_format", "") or "").lower() == "mistral" else 100


#: nemochonk-1219 (G2): the response format of the constrained warm request -- at least 64 integers in an array, so every round of the
#: phase (ROUNDS_PER_KEY rounds of at most ``width`` tokens) is inside the constrained text and its mask CUTS: digits, comma, bracket.
MTP_GRAMMAR_SCHEMA = '{"type": "array", "items": {"type": "integer"}, "minItems": 64}'


def mtp_grammar_warm(server_args: Any) -> bool:
    """nemochonk-1219 (G2): the boot gives each key FAMILY (greedy / sampling) one constrained phase BEFORE its plain bs1 phase. The MTP
    tail stage holds the grammar's bit-mask kernel in every recording (formhp_cxx_tail.GrammarMask); on the plain phases its mask is
    all ones, so the kernel would arm without ever having been compared with the Python stretch on a mask that cuts. With this phase
    first, the bs1 key of the family records and runs its cross-round checks on constrained rounds; the verdict asks for at least one
    such check per family. On: the stage's switch (FLLIPER_FORMHP_CXXLOOP_GRAMMAR), FLLIPER_FORMHP_CXXWARM_GRAMMAR (both default on)
    and a server with a grammar backend."""
    if not (_on("FLLIPER_FORMHP_CXXLOOP_GRAMMAR") and _on("FLLIPER_FORMHP_CXXWARM_GRAMMAR")):
        return False
    return str(getattr(server_args, "grammar_backend", None) or "none").strip().lower() not in ("none", "")


def plan_mtp(max_bs: int, width: int, chunk: int, sampling: bool = True, grammar: bool = False, penalty: bool = False) -> List[Phase]:
    """The MTP drafter's warm phases (the block comment above). ``grammar`` (G2, :func:`mtp_grammar_warm`): a constrained request in
    front of each family's bs1 phase. ``penalty`` (:func:`penalty_warm`): a sampling phase with penalties behind each batch size's plain ones."""
    out: List[Phase] = []
    if prewarm_on():
        out.append(Phase("prewarm", 1, PREWARM_MIN_ROWS, 1, prompt_base=PREWARM_PROMPT_BASE))
    out.append(Phase("grow", 1, max(int(chunk), MTP_PROMPT), 1, prompt_base=PREWARM_PROMPT_BASE + 1))
    new = max(8, ROUNDS_PER_KEY * max(1, int(width)))   # a round commits 1 .. width tokens: at least ROUNDS_PER_KEY rounds
    s_new = new if mtp_sampling_key() else max(8, MTP_SAMPLING_ROUNDS * max(1, int(width)))
    for k in range(1, int(max_bs) + 1):
        if grammar and k == 1:
            out.append(Phase("grammar-greedy-bs1", 1, MTP_PROMPT, new, per_req=[{"temperature": 0.0, "json_schema": MTP_GRAMMAR_SCHEMA}],
                             prompt_base=PREWARM_PROMPT_BASE + 2))
        out.append(Phase(f"greedy-bs{k}", k, MTP_PROMPT, new))
        if sampling:
            if grammar and k == 1 and mtp_sampling_key():
                out.append(Phase("grammar-sampling-bs1", 1, MTP_PROMPT, s_new,
                                 per_req=[{"temperature": 0.7, "top_p": 0.9, "json_schema": MTP_GRAMMAR_SCHEMA}], prompt_base=PREWARM_PROMPT_BASE + 3))
            out.append(Phase(f"sampling-bs{k}", k, MTP_PROMPT, s_new, temperature=0.7, top_p=0.9))
            if penalty:
                out.append(penalty_phase(k, MTP_PROMPT, s_new, prompt_base=PREWARM_PROMPT_BASE + 8 * k))
    return out


#: the family of a key that serves requests with a penalty (:func:`_mtp_families`): no plain one, whatever else it is
PENALTY_FAMILY = "penalty"


def _mtp_families(st: Optional[Dict[str, Any]], state: str) -> set:
    """``(bs, is_sampling)`` of the MTP tail keys in ``state`` (key names ``mtp/w<W>/bs<k>/...[/sampling=..]``), ``(bs, "penalty")`` of those with ``/pen`` (nemochonk-1224)."""
    import re

    out = set()
    for k, s in ((st or {}).get("tail") or {}).items():
        m = re.search(r"(?:^|/)bs(\d+)(?:/|$)", str(k))
        if m and s == state:
            out.add((int(m.group(1)), PENALTY_FAMILY if "/pen" in str(k) else "/sampling=" in str(k)))
    return out


def mtp_missing(st: Optional[Dict[str, Any]], max_bs: int) -> List[Tuple[int, Any]]:
    """``(bs, is_sampling)`` without an armed key: every batch size 1 .. max_bs needs its greedy key, and -- when the stage records
    sampling rounds (status ``sampling_key``, d2) -- its sampling key; ``(bs, "penalty")`` when the boot warmed those (status ``penalty_key``)."""
    armed = _mtp_families(st, "armed")
    want = [(bs, False) for bs in range(1, int(max_bs) + 1)]
    if (st or {}).get("sampling_key"):
        want += [(bs, True) for bs in range(1, int(max_bs) + 1)]
    if (st or {}).get("penalty_key"):
        want += [(bs, PENALTY_FAMILY) for bs in range(1, int(max_bs) + 1)]
    return [f for f in sorted(want, key=lambda f: (f[0], str(f[1]))) if f not in armed]


def _mtp_family_name(f: Any) -> str:
    return f if f == PENALTY_FAMILY else "sampling" if f else "greedy"


def verdict_mtp(st: Optional[Dict[str, Any]], max_bs: int, grammar: bool = False) -> List[Tuple[str, str]]:
    """The misses of the MTP worker's status as (key, by); [] = every key armed, every batch size has one, the engine ran.
    ``grammar`` (G2: the boot ran the constrained phases): each key family whose keys are recorded needs at least one self-test check
    round with a request's mask that cuts."""
    if not st:
        return [("-", "no formhp_cxxloop status from the scheduler")]
    miss: List[Tuple[str, str]] = []
    det = st.get("tail_detail") or {}
    for k, s in sorted((st.get("tail") or {}).items()):
        if s != "armed":
            d = det.get(k) or {}
            miss.append((f"tail:{k}", s if not d else f"{s} (last={d.get('last', '-')} seen={d.get('seen', '-')} tests={d.get('tests', '-')} "
                                                       f"defers={d.get('defers', '-')} waits={d.get('waits', '-')}"
                                                       + (f" dead={d.get('dead')}" if d.get("dead") else "") + ")"))
    by = f" (python rounds by {st.get('python_by')})" if st.get("python_by") else ""
    for bs, samp in mtp_missing(st, max_bs):
        miss.append((f"tail:mtp/bs{bs}" + (f"/{_mtp_family_name(samp)}" if samp else ""), (f"no armed {_mtp_family_name(samp)} key" if samp else "no armed key") + by))
    if int(st.get("engine_rounds", 0) or 0) <= 0:
        miss.append(("engine", "no engine round during the warm phases"))
    if grammar and st.get("grammar"):
        mc = st.get("mask_checks") or {}
        for fam in ["greedy"] + (["sampling"] if st.get("sampling_key") else []):
            if int(mc.get(fam, 0) or 0) <= 0:
                miss.append((f"grammar:{fam}", "no self-test check round with a request's mask that cuts: the mask kernel of the "
                                               f"{fam} keys was never compared with the Python stretch ({st.get('grammar_line', '-')})"))
    return miss


def run_mtp(server_args: Any, post: Callable[[Dict[str, Any]], Any], get_status: Callable[[], Optional[Dict[str, Any]]],
            vocab: int = 32000) -> bool:
    """The MTP drafter's warm phases through ``post`` (one batched /generate per phase), the verdict, one smoke request. True = BOOT OK
    (or not strict); False = BOOT FAIL (the caller does not go READY)."""
    max_bs = int(getattr(server_args, "max_running_requests", None) or 1)
    width = int(getattr(server_args, "speculative_num_draft_tokens", None) or 4)
    chunk = int(getattr(server_args, "chunked_prefill_size", None) or 0)
    if chunk <= 0:
        chunk = 4096
    lo = first_text_id(server_args)
    gram = mtp_grammar_warm(server_args)
    phases = plan_mtp(max_bs, width, chunk, grammar=gram, penalty=penalty_warm() and mtp_sampling_key() and bool((_safe_status(get_status) or {}).get("penalty_key")))
    phase_s = phase_timeout_s()
    t_all = time.monotonic()
    try:
        takes_timeout = "timeout" in inspect.signature(post).parameters
    except (TypeError, ValueError):
        takes_timeout = False

    def _phase(ph: Phase) -> bool:
        t0 = time.monotonic()
        try:
            if takes_timeout:
                post(payload(ph, vocab, lo), timeout=phase_s)
            else:
                post(payload(ph, vocab, lo))
        except Exception as exc:  # noqa: BLE001 -- a phase that does not come back is a BOOT FAILURE by name at once (§14)
            logger.error("%s BOOT FAIL phase=%s by=%s: %s (wall_s=%.1f, phase timeout %.0f s FLLIPER_FORMHP_CXXWARM_PHASE_S)", MARK, ph.name,
                         type(exc).__name__, str(exc)[:300], time.monotonic() - t0, phase_s)
            return not strict()
        logger.info("%s phase=%s bs=%d prompt=%d new=%d wall_s=%.1f", MARK, ph.name, ph.bs, ph.prompt_len, ph.max_new, time.monotonic() - t0)
        dead = dead_keys(_safe_status(get_status))
        if dead:
            for key, by in dead:
                logger.error("%s BOOT FAIL key=%s by=%s (after phase %s)", MARK, key, by, ph.name)
            if strict():
                return False
        return True

    _WARMING.set()
    try:
        logger.info("%s ON spec=mtp: %d phases (prefill %d + %d tokens, then bs 1..%d x greedy %d new / sampling, prompt %d tokens from id %d) before READY "
                    "(FLLIPER_FORMHP_CXXWARM; strict=%s)", MARK, len(phases), PREWARM_MIN_ROWS if prewarm_on() else 0, max(chunk, MTP_PROMPT), max_bs,
                    phases[-1].max_new if not phases[-1].name.startswith("sampling") else max(8, ROUNDS_PER_KEY * width), MTP_PROMPT, lo, strict())
        for ph in phases:
            if not _phase(ph):
                return False
        # a key still learning (a REARM behind a later phase's bigger batch, a closed launch gate) gets its batch size's greedy rounds again,
        # with more tokens per attempt, until armed or its learning budget locks it -- only then the verdict (§14d)
        for attempt in range(1, CATCHUP_ATTEMPTS + 1):
            st_c = _safe_status(get_status)
            dead = _mtp_families(st_c, "dead")   # a key that failed its self-test: more rounds cannot heal it
            again = [f for f in mtp_missing(st_c, max_bs) if f not in dead]
            if st_c is None or not again:
                break
            logger.info("%s CATCHUP attempt=%d/%d spec=mtp without an armed key: %s (tail %s)", MARK, attempt, CATCHUP_ATTEMPTS,
                        ",".join(f"bs{b}{f'/{_mtp_family_name(sm)}' if sm else ''}" for b, sm in again), (st_c or {}).get("tail"))
            for bs, samp in again:
                ph = Phase(f"{_mtp_family_name(samp)}-bs{bs}-again{attempt}", bs, MTP_PROMPT, max(8, ROUNDS_PER_KEY * width) * (attempt + 1),
                           temperature=0.7 if samp else 0.0, top_p=0.9 if samp else None, prompt_base=100 * attempt,
                           per_req=[dict(PENALTIES) for _ in range(bs)] if samp == PENALTY_FAMILY else None)
                if not _phase(ph):
                    return False
        st = get_status()
        miss = verdict_mtp(st, max_bs, grammar=gram)
        try:   # formhp-bootwindow-1125 (191): the boot is decided -- the peers go back to their serving deadline
            from flliper.srt import formhp_boot_window as _bw

            _bw.close("CXXWARM verdict " + ("OK" if not miss else "FAIL"))
        except Exception:  # noqa: BLE001 -- the marker ages out by its cap
            pass
        _say_selftests(st)
        if miss:
            for key, by in miss:
                logger.error("%s BOOT FAIL key=%s by=%s", MARK, key, by)
            logger.error("%s BOOT FAIL: %d key(s) not recorded / self-tested at boot (status %s) -- %s", MARK, len(miss), st,
                         "the server does not go READY (FLLIPER_FORMHP_CXXWARM_STRICT=1)" if strict() else "strict off: they would learn live (DEFECT)")
            ok = not strict()
        else:
            # nemochonk-1219 (d6c): the line said '(greedy; a sampling round runs the Python stretch under MTP)' -- true before d2, wrong since:
            # the verdict asks for an armed sampling key per batch size when the sampling keys are on. It says what it judged, and how
            # often the head's arithmetic was taken in tolerance (d6).
            logger.info("%s BOOT OK spec=mtp keys tail=%d armed_bs=%s engine_rounds=%d python_rounds=%d wall_s=%.1f -- no live learning round after READY "
                        "(%s; self-test: %d check round(s) took the head's arithmetic in tolerance; %s)", MARK, len((st or {}).get("tail") or {}),
                        ",".join(str(b) for b in (st or {}).get("tail_bs_armed") or []), int((st or {}).get("engine_rounds", 0) or 0),
                        int((st or {}).get("python_rounds", 0) or 0), time.monotonic() - t_all,
                        "greedy + sampling keys" if mtp_sampling_key() else "greedy keys; the sampling keys are switched off: a sampling round runs the Python stretch",
                        int((st or {}).get("tol_hits", 0) or 0),
                        # G2: what the constrained phases proved (or that there were none: a constrained round then runs untested / in Python)
                        ("constrained rounds in the engine: " + str((st or {}).get("grammar_line", "-"))) if gram
                        else "no constrained warm phase (FLLIPER_FORMHP_CXXLOOP_GRAMMAR / FLLIPER_FORMHP_CXXWARM_GRAMMAR off or no grammar backend)")
            ok = True
    finally:
        _WARMING.clear()
        if _HELD["n"]:
            logger.info("%s HOLD released: %d foreign request(s) waited for the warm phases", MARK, _HELD["n"])
    if ok:
        smoke = {"input_ids": prompt_ids(1, 32, vocab, lo), "rid": f"{RID_PREFIX}smoke-{int(time.time() * 1e3) % 10**9}",
                 "sampling_params": {"max_new_tokens": 16, "temperature": 0.0}}
        try:
            post(smoke)
        except Exception as exc:  # noqa: BLE001
            logger.error("%s BOOT FAIL phase=smoke by=%s: %s", MARK, type(exc).__name__, str(exc)[:300])
            ok = not strict()
        else:
            logger.info("%s SMOKE OK", MARK)
    return ok


def status_worker(sched: Any) -> Any:
    """The worker whose round-engine state the boot's verdict reads: the DFlash worker (it offers RUNs) or the MTP worker (it carries the
    MTP tail stage); None = neither."""
    from flliper.srt.speculative import formhp_round_run_sched as _cxs

    w = _cxs._worker_of(sched)
    if w is not None:
        return w
    for name in ("draft_worker", "model_worker"):
        w = getattr(sched, name, None)
        if w is not None and callable(getattr(w, "_mtp_round_tail", None)):
            return w
    return None


def run(server_args: Any, post: Callable[[Dict[str, Any]], Any], get_status: Callable[[], Optional[Dict[str, Any]]],
        vocab: int = 32000) -> bool:
    """The boot's warm phases through ``post`` (one batched /generate per phase), then the verdict. True = every key armed (or not
    strict); False = BOOT FAIL (the caller does not go READY)."""
    max_bs = int(getattr(server_args, "max_running_requests", None) or 1)
    window = int(getattr(server_args, "speculative_draft_window_size", None) or 2048)
    block = int(getattr(server_args, "speculative_num_draft_tokens", None) or 8)
    chunk = int(getattr(server_args, "chunked_prefill_size", None) or 8192)
    if chunk <= 0:
        chunk = 8192
    set_warm_ladder(ladder_for(server_args, max_bs))   # CX1B3: the HTTP route records the same rungs
    phases = plan(max_bs, window, block, chunk)
    _WARMING.set()
    try:
        return _run(server_args, post, get_status, vocab, phases, max_bs)
    finally:
        _WARMING.clear()
        if _HELD["n"]:
            logger.info("%s HOLD released: %d foreign request(s) waited for the warm phases", MARK, _HELD["n"])


def _run(server_args: Any, post: Callable[[Dict[str, Any]], Any], get_status: Callable[[], Optional[Dict[str, Any]]], vocab: int,
         phases: List["Phase"], max_bs: int) -> bool:
    window = int(getattr(server_args, "speculative_draft_window_size", None) or 2048)
    logger.info("%s ON: %d phases (bs %s up to %d x greedy / model-default sampling / explicit sampling / narrow / narrow+default, prompt %d tokens, "
                "%d new) before READY "
                "(FLLIPER_FORMHP_CXXWARM; strict=%s)", MARK, len(phases), list(warm_bs(max_bs)), max_bs, window + 64, phases[-1].max_new, strict())
    t_all = time.monotonic()
    phase_s = phase_timeout_s()
    try:
        takes_timeout = "timeout" in inspect.signature(post).parameters
    except (TypeError, ValueError):
        takes_timeout = False
    def _phase(ph: Phase) -> bool:
        t0 = time.monotonic()
        try:
            if takes_timeout:
                post(payload(ph, vocab), timeout=phase_s)
            else:
                post(payload(ph, vocab))
        except Exception as exc:  # noqa: BLE001
            # §14 (230cz: the greedy-bs2 phase hung silently until the load gate killed the server): a phase that does not come back is a
            # BOOT FAILURE by name at once -- never a silent wait
            logger.error("%s BOOT FAIL phase=%s by=%s: %s (wall_s=%.1f, phase timeout %.0f s FLLIPER_FORMHP_CXXWARM_PHASE_S)", MARK, ph.name,
                         type(exc).__name__, str(exc)[:300], time.monotonic() - t0, phase_s)
            return not strict()
        logger.info("%s phase=%s bs=%d prompt=%d new=%d wall_s=%.1f", MARK, ph.name, ph.bs, ph.prompt_len, ph.max_new, time.monotonic() - t0)
        # §14: a key that FAILED (dead) during a phase is a BOOT FAILURE at once, named -- not only in the verdict after the last phase
        dead = dead_keys(_safe_status(get_status))
        if dead:
            for key, by in dead:
                logger.error("%s BOOT FAIL key=%s by=%s (after phase %s)", MARK, key, by, ph.name)
            if strict():
                return False
        return True

    for ph in phases:
        if not _phase(ph):
            return False
    # CX1B3 (the HTTP route of the same two gates the scheduler-side recorder votes on): the padded round must have run at the padcheck phase, else every bs is recorded; a rung whose
    # selector-accept variants the sweep did not all capture gets its variant phases
    if warm_ladder():
        st_p = _safe_status(get_status)
        if st_p is not None and not padding_live(st_p):
            lad = warm_ladder() or ()
            logger.error("%s ROUNDPAD NOT LIVE after the padcheck phase: every bs 1..%d is recorded (package (a))", MARK, max_bs)
            set_warm_ladder(None)
            for ph in [p for p in plan(max_bs, window, int(getattr(server_args, "speculative_num_draft_tokens", None) or 8),
                                       int(getattr(server_args, "chunked_prefill_size", None) or 8192) or 8192)
                       if p.bs not in lad and not p.name.startswith("padcheck")]:
                if not _phase(ph):
                    return False
    if sweep_on():
        miss = [bs for bs, _h, _w in missing_variants(_safe_status(get_status), max_bs)]
        if miss:
            logger.info("%s SWEEP left selacc variants out at bs %s -> their variant phases run", MARK, ",".join(str(b) for b in miss))
            for bs in miss:
                for ph in variant_phases(bs, window + 64, int(getattr(server_args, "speculative_num_draft_tokens", None) or 8)):
                    if not _phase(ph):
                        return False
    # §14d (230db: 7 tail keys still "warm" after the 31 phases -> BOOT FAIL): every key still warm gets its rounds again -- its batch
    # size's phases once more, with more tokens per attempt -- until armed or its learning budget (formhp_cxx_tail MAX_TESTS / _DEFERS /
    # _WAITS) locks it; only then the verdict
    for attempt in range(1, CATCHUP_ATTEMPTS + 1):
        st_c = _safe_status(get_status)
        warm = warm_keys(st_c) + missing_families(st_c, max_bs)  # §19: a family never seen gets its phases again too
        warm, skipped_bs = skip_ungranted(warm, st_c)
        if skipped_bs:
            logger.info("%s CATCHUP skipped bs%s: seats not granted (the runtime never granted more than %d seats) -- more tokens per phase cannot widen the batch "
                        "(formhp-seathold-1110)", MARK, ",".join(str(b) for b in skipped_bs), int((st_c or {}).get("seats_peak", 0) or 0))
        if not warm:
            break
        extra = catchup_phases(phases, warm, attempt)
        logger.info("%s CATCHUP attempt=%d/%d warm=%d (%s) -> %d phase(s)", MARK, attempt, CATCHUP_ATTEMPTS, len(warm),
                    ", ".join(f"{k}:{n}" for k, n in warm[:8]), len(extra))
        if not extra:
            break
        for ph in extra:
            if not _phase(ph):
                return False
    return verdict_and_log(get_status, max_bs, t_all)


def verdict_and_log(get_status: Callable[[], Optional[Dict[str, Any]]], max_bs: int, t_all: float) -> bool:
    """The verdict over the scheduler's status with its log lines (BOOT OK / BOOT FAIL by name); True = every key armed or not strict.
    Shared by the HTTP phase runner (:func:`_run`) and the scheduler-side recording path (:func:`run_rec`)."""
    st = get_status()
    miss = verdict(st, max_bs)
    try:   # formhp-bootwindow-1125 (191): the boot is decided -- the peers go back to their serving deadline
        from flliper.srt import formhp_boot_window as _bw

        _bw.close("CXXWARM verdict " + ("OK" if not miss else "FAIL"))
    except Exception:  # noqa: BLE001 -- the marker ages out by its cap
        pass
    _say_selftests(st)
    if not miss:
        logger.info("%s BOOT OK keys tail=%d prep=%d chain=%s run_rounds=%d wall_s=%.1f -- no live learning round after READY", MARK,
                    len((st or {}).get("tail") or {}), len((st or {}).get("prep") or {}), (st or {}).get("chain"), int((st or {}).get("run_rounds", 0)),
                    time.monotonic() - t_all)
        return True
    for key, by in miss:
        logger.error("%s BOOT FAIL key=%s by=%s", MARK, key, by)
    logger.error("%s BOOT FAIL: %d key(s) not recorded / self-tested at boot (status %s) -- %s", MARK, len(miss), st,
                 "the server does not go READY (FLLIPER_FORMHP_CXXWARM_STRICT=1)" if strict() else "strict off: they would learn live (DEFECT)")
    return not strict()


def rec_enabled() -> bool:
    """``FLLIPER_FORMHP_CXXREC`` (default on): the recording runs scheduler-side (formhp_cxxrec) instead of the HTTP phases; the
    DFlash / FORMHP gate stays with :func:`enabled`."""
    return _on("FLLIPER_FORMHP_CXXREC")


def rec_total_timeout_s() -> float:
    """Wall limit of the WHOLE recording wait (``FLLIPER_FORMHP_CXXREC_TOTAL_S``, default 3600 s, floor 60 s)."""
    try:
        return max(60.0, float(os.environ.get("FLLIPER_FORMHP_CXXREC_TOTAL_S", "3600")))
    except ValueError:
        return 3600.0


def fallback_on() -> bool:
    """``FLLIPER_FORMHP_CXXREC_FALLBACK`` (default on): a scheduler-side recording failure that MORE rounds could heal (seats / feed /
    timeout) falls back to the HTTP phases; a dead key never falls back (they cannot heal it)."""
    return _on("FLLIPER_FORMHP_CXXREC_FALLBACK")


def _post_ctl(post: Callable[[Dict[str, Any]], Any], kind: str, vocab: int) -> bool:
    """Best effort: one steering request for the scheduler-side recorder (GO / ABORT shape). Every exception is swallowed with a
    warning -- the steering is a courtesy, never a BOOT FAIL of its own. Returns whether the post went through."""
    body = {"input_ids": prompt_ids(2, 8, vocab),
            "rid": f"{RID_PREFIX}rec-{kind}-{int(time.time() * 1e3) % 10**9}",
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}}
    try:
        takes_timeout = "timeout" in inspect.signature(post).parameters
    except (TypeError, ValueError):
        takes_timeout = False
    try:
        if takes_timeout:
            post(body, timeout=min(30.0, phase_timeout_s()))
        else:
            post(body)
        return True
    except Exception as exc:  # noqa: BLE001 -- best effort by design
        logger.warning("%s %s request missed: %s: %s", MARK, kind, type(exc).__name__, str(exc)[:300])
        return False


def abort_rec(post: Callable[[Dict[str, Any]], Any], vocab: int = 32000) -> bool:
    """Tell the scheduler-side machine (rid formhp-cxxwarm-rec-abort-) that the boot takes over; the scheduler then ends its state
    as a named BOOT FAIL (fail_kind "abort") instead of running its remaining phases beside the fallback."""
    return _post_ctl(post, "abort", vocab)


def _call_post(fn: Callable[..., Any], body: Dict[str, Any], timeout: float) -> Any:
    """``fn(body, timeout=..)`` when ``fn`` takes a timeout, else ``fn(body)`` (the test seams are plain one-argument callables)."""
    try:
        takes_timeout = "timeout" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        takes_timeout = False
    return fn(body, timeout=timeout) if takes_timeout else fn(body)


#: (379) formhp-cxxrec-catchup-1129 ``FLLIPER_FORMHP_CXXREC_CATCHUP`` (default ON): the scheduler-side recording path gives a key that is WARM again when the
#: recorder is done (its recording went stale behind the recorder: FORMHP-CXXLOOP REARM) its phases once more before the verdict, as the HTTP route does
#: (section 14d). 0 = the verdict at once, as before (A/B)
REC_CATCHUP_ENV = "FLLIPER_FORMHP_CXXREC_CATCHUP"


def rec_catchup_on() -> bool:
    return str(os.environ.get(REC_CATCHUP_ENV, "1")).strip().lower() not in ("0", "false", "off", "no", "")


def rec_catchup(server_args: Any, post: Callable[[Dict[str, Any]], Any], get_status: Callable[[], Optional[Dict[str, Any]]], vocab: int,
                max_bs: int) -> bool:
    """(379) formhp-cxxrec-catchup-1129 -- THE METAL (Z1E22 ca2ed345aa, boot 29.11.): the recorder ran its phases without a failure;
    " FORMHP-CXXLOOP SELFTEST PASS stage=tail key=bs1/track=True/interval=256/narrow", then " FORMHP-CXXLOOP REARM stage=tail
    key=bs1/track=True/interval=256/narrow: the recording is stale -- moved since it was made: fused_kv_helper._proj_workspace,
    fused_kv_helper._k_workspace,fused_kv_helper._v_workspace,realloc_generation -> the key records again", in the SAME second "FORMHP-CXXWARM BOOT
    FAIL key=tail:bs1/track=True/interval=256/narrow by=warm (last=fingerprint seen=0 tests=1 defers=0 waits=0)", and one second later "SELFTEST
    PASS stage=tail key=bs1/..." again. Eight REARM lines in that boot's warm phases (the good boots of the day: 1-2, after the verdict; Z1E16:
    15, the last one 8 s before a green verdict). A key that re-arms behind the recorder is WARM, not dead: its rounds bring it back.

    The HTTP route gives every key still warm its phases again before the verdict (:func:`_run`, section 14d); the recording path read the
    status once and judged. Here: the same catch-up (the keys that can still arm, ``warm_keys`` less ``skip_ungranted``; ``catchup_phases`` of
    their batch size, more tokens per attempt, at most ``CATCHUP_ATTEMPTS``) through ``post`` -- the boot's own rids, inside the hold. A dead key
    is not touched (the verdict names it). -> False only for a phase that did not come back while strict (the named BOOT FAIL is logged here)."""
    if not rec_catchup_on():
        return True
    st0 = _safe_status(get_status)
    warm0, _sk0 = skip_ungranted(warm_keys(st0), st0)
    if not warm0:
        return True
    window = int(getattr(server_args, "speculative_draft_window_size", None) or 2048)
    block = int(getattr(server_args, "speculative_num_draft_tokens", None) or 8)
    chunk = int(getattr(server_args, "chunked_prefill_size", None) or 8192)
    if chunk <= 0:
        chunk = 8192
    phases = plan(max_bs, window, block, chunk)
    phase_s = phase_timeout_s()
    try:
        takes_timeout = "timeout" in inspect.signature(post).parameters
    except (TypeError, ValueError):
        takes_timeout = False
    logger.info("%s REC done, but %d key(s) are warm again (%s): a recording went stale behind the recorder (FORMHP-CXXLOOP REARM) -> their phases once "
                "more before the verdict (formhp-cxxrec-catchup-1129; %s=0 = the verdict at once)", MARK, len(warm0),
                ", ".join(f"{k}:{n}" for k, n in warm0[:8]), REC_CATCHUP_ENV)
    for attempt in range(1, CATCHUP_ATTEMPTS + 1):
        st_c = _safe_status(get_status)
        warm, _sk = skip_ungranted(warm_keys(st_c), st_c)
        if not warm:
            break
        extra = catchup_phases(phases, warm, attempt)
        logger.info("%s REC-CATCHUP attempt=%d/%d warm=%d (%s) -> %d phase(s)", MARK, attempt, CATCHUP_ATTEMPTS, len(warm),
                    ", ".join(f"{k}:{n}" for k, n in warm[:8]), len(extra))
        if not extra:
            break
        for ph in extra:
            t0 = time.monotonic()
            try:
                if takes_timeout:
                    post(payload(ph, vocab), timeout=phase_s)
                else:
                    post(payload(ph, vocab))
            except Exception as exc:  # noqa: BLE001 -- a phase that does not come back is a BOOT FAILURE by name, never a silent wait
                logger.error("%s BOOT FAIL phase=%s by=%s: %s (rec catch-up, wall_s=%.1f, phase timeout %.0f s)", MARK, ph.name, type(exc).__name__,
                             str(exc)[:300], time.monotonic() - t0, phase_s)
                if strict():
                    return False
                break
            logger.info("%s phase=%s bs=%d prompt=%d new=%d wall_s=%.1f (rec catch-up)", MARK, ph.name, ph.bs, ph.prompt_len, ph.max_new,
                        time.monotonic() - t0)
    return True


def run_rec(server_args: Any, post: Callable[[Dict[str, Any]], Any], get_status: Callable[[], Optional[Dict[str, Any]]],
            get_rec_status: Callable[[], Optional[Dict[str, Any]]], vocab: int = 32000, clock: Optional[Callable[[], float]] = None,
            post_wait: Optional[Callable[..., Any]] = None) -> bool:
    """The scheduler-side recording path (module formhp_cxxrec): ONE GO request wakes the recorder, the scheduler runs the phases itself,
    and ONE WAIT request (rid ``formhp-cxxwarm-rec-wait-``) is the end signal: the scheduler PARKS it while the recording runs and answers it
    when the recording is over (done, or failed and drained) -- event, no poll. Then ONE read of ``get_rec_status()`` (ok / fail_kind), the
    same verdict (:func:`verdict_and_log`) and -- on a green verdict, after the hold is over -- ONE smoke request as a coherence probe.
    A failure that more rounds can heal (seats / feed / timeout / abort / error, a WAIT that never answered, a recorder that never armed)
    falls back to the HTTP phases (:func:`run`, ``FLLIPER_FORMHP_CXXREC_FALLBACK``); a dead key never does. True = READY; False = BOOT FAIL
    (unless strict is off). ``post_wait`` carries the WAIT request without the HTTP side's warm-up cap (None = ``post``); ``clock`` is a test
    seam (None = time.monotonic)."""
    max_bs = int(getattr(server_args, "max_running_requests", None) or 1)
    now = time.monotonic if clock is None else clock
    waiter = post_wait if post_wait is not None else post
    _WARMING.set()
    ok = False
    try:
        logger.info("%s ON (scheduler-side recording, FLLIPER_FORMHP_CXXREC): bs 1..%d, no HTTP phases; strict=%s", MARK, max_bs, strict())
        t_all = now()
        go = {"input_ids": prompt_ids(0, 8, vocab),
              "rid": f"{RID_PREFIX}rec-go-{int(time.time() * 1e3) % 10**9}",
              "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}}
        try:
            _call_post(post, go, phase_timeout_s())
        except Exception as exc:  # noqa: BLE001 -- the GO request itself is the wake-up: a miss is a BOOT FAILURE by name at once
            logger.error("%s BOOT FAIL phase=go by=%s: %s", MARK, type(exc).__name__, str(exc)[:300])
            return not strict()
        total = rec_total_timeout_s()
        wait = {"input_ids": prompt_ids(2, 8, vocab),
                "rid": f"{RID_PREFIX}rec-wait-{int(time.time() * 1e3) % 10**9}",
                "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}}
        failed, kind, why = False, "", ""
        try:
            _call_post(waiter, wait, total)  # answered by the scheduler when the recording is over
        except Exception as exc:  # noqa: BLE001
            failed = True
            kind = "timeout" if "timeout" in type(exc).__name__.lower() else "error"
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
            if kind == "timeout":
                logger.error("%s BOOT FAIL key=cxxrec by=timeout after %.0f s (FLLIPER_FORMHP_CXXREC_TOTAL_S)", MARK, total)
            else:
                logger.error("%s BOOT FAIL key=cxxrec by=the wait request failed: %s", MARK, why)
            abort_rec(post, vocab)  # the machine must stop beside the fallback, not after it
        else:
            st_rec: Optional[Dict[str, Any]] = None
            try:
                st_rec = get_rec_status()
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s rec status unavailable: %s: %s", MARK, type(exc).__name__, str(exc)[:300])
            if not isinstance(st_rec, dict):
                failed, kind, why = True, "status", "no formhp_cxxrec status after the wait"
                abort_rec(post, vocab)  # belt: the machine's state is unknown -- an idempotent ABORT, so it cannot run on beside the fallback
            elif not st_rec.get("done"):
                failed = True
                if st_rec.get("state") == "idle" and not st_rec.get("go"):
                    kind, why = "no_arm", "the scheduler never armed the recording (the GO request was ignored: FLLIPER_FORMHP_CXXREC off there, or no DFlash worker)"
                else:
                    kind, why = "not_done", f"the wait answered while the recorder was in state {st_rec.get('state')}"
                    abort_rec(post, vocab)
            elif not st_rec.get("ok", True):
                failed = True
                kind = str(st_rec.get("fail_kind", "") or "")
                why = str(st_rec.get("fail", "-"))[:300]
        if not failed:
            if not rec_catchup(server_args, post, get_status, vocab, max_bs):       # (379): a key warm again behind the recorder gets its rounds first
                return False
            ok = verdict_and_log(get_status, max_bs, t_all)
        elif kind != "dead_key" and fallback_on():
            # a failure that MORE rounds can heal: the unchanged HTTP phase runner takes over (inside the try, so the finally still
            # clears the hold); a dead key does not -- more requests cannot heal it
            logger.error("%s REC FAILED kind=%s by=%s -> falling back to the HTTP phases (FLLIPER_FORMHP_CXXREC_FALLBACK)",
                         MARK, kind or "-", why)
            ok = bool(run(server_args, post, get_status, vocab=vocab))
        else:
            logger.error("%s BOOT FAIL key=cxxrec by=%s", MARK, why)
            return not strict()
    finally:
        _WARMING.clear()
        if _HELD["n"]:
            logger.info("%s HOLD released: %d foreign request(s) waited for the warm phases", MARK, _HELD["n"])
    if ok:
        # The hold is over (the finally above already cleared _WARMING): ONE request on the served path as a coherence probe
        smoke = {"input_ids": prompt_ids(1, 32, vocab),
                 "rid": f"{RID_PREFIX}smoke-{int(time.time() * 1e3) % 10**9}",
                 "sampling_params": {"max_new_tokens": 16, "temperature": 0.0}}
        try:
            post(smoke)
        except Exception as exc:  # noqa: BLE001
            logger.error("%s BOOT FAIL phase=smoke by=%s: %s", MARK, type(exc).__name__, str(exc)[:300])
            ok = not strict()
        else:
            logger.info("%s SMOKE OK", MARK)
    return ok
