"""formhp-pf2b-qsarunner-1109: the HOST / RUNNER side of the V100 QSA interface (review, R1-R7)
-- so that a V100 really gets its QSA attention layers in the PF2b prefill.

The planner (formhp_pf2b_stages) PRICES QSA on a V100 and excludes it only for correctness; the V100 stage (formhp_pf2b_compute_1cat) computes it and
refuses by name. This module is the glue between them on the host. Everything here is an EVENT: nothing blocks, nothing polls, nothing touches a
device; the scheduler thread only reads two request lists it already walks (O(seats)) and a flag.

R1  gate       ``note_scheduler`` (scheduler thread, before the room decision) records what the gate cannot see itself -- the episode's requests:
               text-only or not (``Req.multimodal_inputs``), the cached prefix, the request count. ``begin_episode`` (the gate's ``episode_begin``)
               hands them to the planner call ``S.plan(rows, prefix0, v100_qsa=X, requests=n)``. X = True only when EVERY request of the episode is
               known text; a request with image / mRoPE positions makes X False (``image``); no facts -> None (``mm-unknown``). An episode is
               NEVER rejected: X False / None means the planner puts no QSA layer on a V100 and the episode runs the way it did before, named.
R2  chunk_fit  the same facts reach ``note_episode(prefix0=, requests=, v100_qsa=)`` (the price line) -- ``episode_facts``.
R3  handshake  ``refresh_capability`` reads the V100 seats' replies (``pf2b_stage_info.qsa == 1`` and the ring payload) and calls
               ``S.set_qsa_capable`` with the WHOLE current set every time -- the planner's call REPLACES the set, so a per-peer call would drop the
               other V100 (review B7). A change is logged (an event, not a tick).
R4  YaRN       ``configure_rope_limit`` once before the first plan: the staged-YaRN stage-1 limit (``yarn_staged.active_geometry()[0]``) or none.
R5  exec check ``precheck`` (formhp_pf2b_exec, at the first forward of the attempt, before the booking): the plan's V100 QSA layers against the
               facts NOW (capability, image in this batch, YaRN limit, a prefix end beyond what was booked) -- a hit runs the episode today's way
               at once, named, instead of waiting for the V100's NACK at the ARM (a lost pass).
R6  booking    needs no code of its own: the V100's need (``plan.need_mib``: KV hold, KV_IN buffer, RoPE table, select workspace + weights) rides in
               the episode's ONE ask per card through the Hauptverteiler (formhp_pf2b_book.begin) and goes back at the episode's end
               (formhp_pf2b_book.end) -- never at boot. ``episode_line`` names the MiB.
R7  data       KV_IN (prefix K/V int8_g64 + ``pf2b_qsa_ck``), the key-state ring (``pf2b_qsa_ks`` / ``n_ks`` / ``ks_loc``) and the RoPE positions are the
               executor's existing remote-QSA-segment paths (``_first_appearance`` / ``_collect`` / ``_tail_rope``), identical for a 3080 and a V100;
               what a V100 additionally needs is the ARM's QSA cell (formhp_pf2b_order ``_H_QSA``): ``arm_args``.

Every episode logs ONE line (``episode_line``: v100_qsa=X, the reason when X is False / None, the layers, the booked MiB, the outcome) and
books FEATURE-EFFECT ``pf2b-v100-qsa``. Default ON; the emergency switch is the planner's ``FLLIPER_FORMHP_PF2B_V100_QSA=0``.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
import weakref
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-QSA"
EFFECT_NAME = "pf2b-v100-qsa"
from flliper.srt.formhp_pf2b_program import EXTERNAL_CARDS as V100_CARDS  # noqa: E402,F401 -- formhp-pf2b-world-1121: the world's external cards in rank order (was the pair by name)
#: facts older than this at the episode's begin are not trusted (the scheduler records them in the same call chain as the begin: ms apart)
FACT_MAX_AGE_S = 2.0
#: a prefix end beyond the planned one by more than this (tokens) is a booking the V100's KV hold may not fit (R5); a page-aligned slack. FLOOR only: the effective tolerance is
#: :func:`prefix_tol` -- at least the chunk quantum (formhp-einecode, decision 12.11.: the offset between the plan and the start of a chunked prefill is one chunk, a tolerance gap,
#: not physics: 21 of the 22 refusals of hf7d5 were multi-chunk episodes planned 2688 .. 42432 tokens short of their end)
PREFIX_TOL = 2048
#: the chunk quantum when the server args do not say (``--chunked-prefill-size`` of the NF boot: 16384)
CHUNK_QUANTUM_DEFAULT = 16384


def chunk_quantum() -> int:
    """The chunked-prefill size of this server (tokens), the unit a prefix end moves by between the plan and the episode's start."""
    try:
        from flliper.srt.runtime_context import get_server_args

        v = int(getattr(get_server_args(), "chunked_prefill_size", 0) or 0)
    except Exception:  # noqa: BLE001 -- no global server args (unit test / early): the default
        v = 0
    return v if v > 0 else CHUNK_QUANTUM_DEFAULT


def prefix_tol() -> int:
    """The tolerance of the prefix-end check: at least the chunk quantum, never below ``PREFIX_TOL``."""
    return max(int(PREFIX_TOL), int(chunk_quantum()))

_MISSING = object()
_UNSET = object()


@dataclasses.dataclass(frozen=True)
class Facts:
    """What the gate cannot see: the episode's requests (scheduler thread, one record per pass)."""

    text_only: Optional[bool]    # True = every request is known text; False = an image / mRoPE request; None = not known
    why: str                     # "" when True; the named reason otherwise
    prefix0: int                 # the largest cached prefix among the requests (the planner's prefix0)
    requests: int
    src: str                     # "scheduler" | "none"
    t: float = 0.0
    warm: bool = False           # pf5l3m5-1114: a request of the pass is a boot WARM-UP request (rid prefix ``formhp-cxxwarm-``): no PF2b episode (the executor never starts one on it)
    rope_stage: int = 1          # (406) the highest staged-YaRN stage among the requests (1 = the original context); the planner prices by it


_NO_FACTS = Facts(None, "mm-unknown (no scheduler facts)", 0, 1, "none")
_STATE: Dict[str, Any] = {"facts": _NO_FACTS, "cap": None, "rope": None, "said": set(), "lines": 0}
_LOCK = threading.Lock()

#: formhp-pf2b-factsfresh-1202 (472): a record older than FACT_MAX_AGE_S at the episode's begin is READ AGAIN from the scheduler that wrote it (the
#: begin runs on the scheduler thread, over the two lists ``note_scheduler`` reads), not thrown away. Default ON; 0 = the rule of 1109 (stale ->
#: mm-unknown, no V100 QSA for the episode).
#: Device, 02.12., the FIRST long request of a boot in 3 of 6 boots -- hand-set chain and derived cut alike: Z1E91 (e21b28c637, g25zr38ks),
#: Z1E92 (404e78f581), Z1E93 (7cf29133c1) "episode=1 v100_qsa=None reason=mm-unknown (scheduler facts stale)" -> "plan uses no
#: V100", READY over three cards. In the three boots where the record was young enough the same request ran
#: over five cards. READ FROM THE CODE AND THE ORDER OF THE LINES (the log has whole seconds; the age itself is measured only since this line
#: exists -- "facts read again ... the record was N s old"): the gate's selftest starts with that first request (" FORMHP-PF2B-RUNNER ON
#: switch=1 active=1"); the hook records the facts once, before its first ``fit.room``; ``room`` asks the gate BEFORE its lend; the gate was not
#: active at that ask, and the begin fell to a room decision behind the lend ("host expert slots give 12556 MiB (was 0)" -> "ROWS-BOOK episode
#: begin" -> "(was 12104) ... converge step 1").
FACTS_REFRESH_ENV = "FLLIPER_FORMHP_PF2B_FACTS_REFRESH"
FACTS_STATS: Dict[str, int] = {"reread": 0, "stale": 0}
_SRC: Dict[str, Any] = {"sched": None, "forecast": None, "seats": None}


#: (472) the age a record is trusted without asking again (seconds; default FACT_MAX_AGE_S). A switch so that the device can show the re-read on
#: every episode of ONE boot (0 = every begin asks again): the natural case comes once a boot at most, and not in every boot.
FACT_MAX_AGE_ENV = "FLLIPER_FORMHP_PF2B_FACT_MAX_AGE_S"


def facts_refresh_on() -> bool:
    return str(os.environ.get(FACTS_REFRESH_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def fact_max_age_s() -> float:
    try:
        v = float(str(os.environ.get(FACT_MAX_AGE_ENV, "") or "").strip() or FACT_MAX_AGE_S)
    except ValueError:
        return float(FACT_MAX_AGE_S)
    return v if v >= 0.0 else float(FACT_MAX_AGE_S)


def reset_for_tests() -> None:
    with _LOCK:
        _STATE.update(facts=_NO_FACTS, cap=None, rope=None, said=set(), lines=0)
    _SRC.update(sched=None, forecast=None, seats=None)
    FACTS_STATS.update(reread=0, stale=0)


def _planner():
    from flliper.srt import formhp_pf2b_stages as S

    return S


# ---------------------------------------------------------------------------------------------------------------------------------------------
# R1 / R2: the episode's facts
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _v100_yarn_on() -> bool:
    try:
        return bool(_planner().v100_yarn_switch())
    except Exception:  # noqa: BLE001 -- no planner / an older one: the port is not there
        return False


def stage_of_reqs(reqs: Iterable[Any]) -> int:
    """(406) The highest staged-YaRN stage among the requests (1 = the original context)."""
    return max([1] + [int(getattr(r, "rope_stage", 1) or 1) for r in reqs])


def text_only_of(reqs: Iterable[Any]) -> Tuple[Optional[bool], str]:
    """X over the requests of an episode: (True, "") only when EVERY request has ``multimodal_inputs is None``; (False, "image") at the first one
    that has any (images / video -> mRoPE positions, which the V100 stage does not compute); (None, ...) when a request does not say or there is none
    (P4: in doubt no V100 QSA -- the episode still runs)."""
    n = 0
    for r in reqs:
        n += 1
        mm = getattr(r, "multimodal_inputs", _MISSING)
        if mm is _MISSING:
            return None, "mm-unknown (a request without multimodal_inputs)"
        if mm is not None:
            return False, "image"
        # formhp-pf2b-yarnstage-1129 (403) step 3 / (406) step 4: a request of a staged-YaRN stage >= 2 is no reason against V100 QSA any more --
        # the V100 computes the stage's RoPE from the host's angles (the ARM's -17 / -18 cells). With the port switched off
        # (formhp_pf2b_stages.V100_YARN_ENV=0) it is one again: the episode still runs, without V100 QSA.
        st = int(getattr(r, "rope_stage", 1) or 1)
        if st > 1 and not _v100_yarn_on():
            return False, f"yarn-stage-{st}"
    if n == 0:
        return None, "mm-unknown (no request)"
    return True, ""


def _episode_running() -> bool:
    """A PF2b episode of the scheduler runs (household mode: ``PF2B_HAUS_EP``; long-rest mode: ``LONGREST_EP``) -- two dict reads; the facts of its
    begin stand until it ends."""
    import sys

    cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
    if cf is None:
        return False
    ep = (getattr(cf, "PF2B_HAUS_EP", None) or {}).get("ep")
    if ep is not None and not getattr(ep, "ended", False):
        return True
    return bool((getattr(cf, "LONGREST_EP", None) or {}).get("on"))


def note_scheduler(sched: Any, rest: int, *, forecast: Optional[Callable[[Any], Sequence[Tuple[int, int]]]] = None,
                   seats: Optional[Callable[[Any], int]] = None, min_rows: Optional[int] = None) -> None:
    """The scheduler thread's hook (formhp_scheduler_hooks, before ``fit.room``): record the facts of the requests the coming pass may seat. O(1)
    when an episode runs (the facts of its begin stand) or when the rest is too short for an episode; else O(seats) over lists the hook walks anyway.
    Never raises; no device access."""
    try:
        _remember(sched, forecast, seats)          # (472) whom a late begin asks again -- before the O(1) returns
        if _episode_running():
            return
        if min_rows is None:
            from flliper.srt.formhp_chunk_fit import longrest_min_rows

            min_rows = int(longrest_min_rows())
        if int(rest) < int(min_rows):
            return
        _STATE["facts"] = _facts_of(sched, forecast, seats)
    except Exception as exc:  # noqa: BLE001 -- an instrument of the gate: no facts -> mm-unknown, the episode runs today's way
        _STATE["facts"] = _NO_FACTS
        _say_once("facts", f"{MARK} facts not readable ({type(exc).__name__}: {str(exc)[:120]}): V100 QSA stays off for the episode (mm-unknown), the episode itself runs")


def _facts_of(sched: Any, forecast: Optional[Callable[[Any], Sequence[Tuple[int, int]]]] = None, seats: Optional[Callable[[Any], int]] = None) -> Facts:
    """The facts of the requests the coming pass may seat, read from the scheduler NOW (scheduler thread; O(seats)). Raises what the lists raise."""
    if forecast is None or seats is None:
        from flliper.srt import formhp_scheduler_hooks as _h

        forecast = forecast or _h.pass_staging_forecast
        seats = seats or _h.room_seats
    cr = getattr(sched, "chunked_req", None)
    wq = list(getattr(sched, "waiting_queue", None) or ())
    take = max(0, int(seats(sched))) if cr is not None else max(1, int(seats(sched)))   # the rule of pass_staging_forecast
    reqs = ([cr] if cr is not None else []) + wq[:take]
    x, why = text_only_of(reqs)
    fc = list(forecast(sched) or ())
    prefix0 = max([int(p) for p, _r in fc] + [0])
    n_req = max(1, len(fc) or len(reqs))
    if n_req > 1 and _others_wait():
        n_req = 1                              # (295) the episode's stage passes carry ONE request: the others wait ((291))
    return Facts(x, why, prefix0, n_req, "scheduler", time.monotonic(), warm=_any_warm(reqs), rope_stage=stage_of_reqs(reqs))


def _remember(sched: Any, forecast: Any, seats: Any) -> None:
    """(472) The scheduler of the last hook call and the two readers it was called with (None = the hooks' own). A weak reference where the object
    takes one. Never raises."""
    try:
        ref: Any = weakref.ref(sched)
    except TypeError:
        ref = (lambda _s=sched: _s)
    _SRC.update(sched=ref, forecast=forecast, seats=seats)


def _reread() -> Optional[Facts]:
    """(472) The facts read again from the remembered scheduler; None = nobody to ask (no hook call yet, the scheduler is gone) or the lists are
    not readable (said once) -- the caller then keeps the rule of 1109."""
    ref = _SRC.get("sched")
    sched = ref() if callable(ref) else None
    if sched is None:
        return None
    try:
        return _facts_of(sched, _SRC.get("forecast"), _SRC.get("seats"))
    except Exception as exc:  # noqa: BLE001 -- the rule of 1109 stands for this begin
        _say_once("reread", f"{MARK} stale facts not readable again ({type(exc).__name__}: {str(exc)[:120]}): mm-unknown for this episode, as before (472)")
        return None


def _others_wait() -> bool:
    """formhp-pf2b-onerequest-1127 (295): do the other requests wait while a PF2b attempt stands (formhp_pf2b_exec.others_hold_on, (291))? Then
    an episode's stage passes carry exactly one request, and the plan is made for one.

    Z1D73 (84c3746501): a short request seated in the SAME first pass as a long one ("Prefill batch, #new-seq: 2") made the
    gate count two -- "REGION PARTS MiB (plan ...; width 2048, requests 2 ...): 5090: ... state 97.8 ... = 294.4" where every other episode
    says "requests 1 ... state 48.9 ... = 245.5" -- although the short one is through with that pass and never reaches a stage pass. The
    host's region changed its size from episode to episode, and the V100s' kept mapping of it went with each change ("BAR1 map of
    0000:15:00.0 kept from the episode before is not the slice asked now (kept 0x600000 + 257624064 B, asked 0x600000 + 308938752 B)",
    "host map 822.8 for 245.7 MiB"). The count is checked where a stage pass is taken (the executor's ``max_reqs``): a second request
    in a READY forward still ends the episode by name. The switch of (291) off = the count of before. Unknown = the count of before."""
    try:
        import sys as _sys

        x = _sys.modules.get("flliper.srt.formhp_pf2b_exec")
        return bool(x is not None and x.others_hold_on())
    except Exception:  # noqa: BLE001
        return False


WARM_RID_PREFIX = "formhp-cxxwarm-"   # = formhp_pf2b_exec.WARM_RID_PREFIX = formhp_cxxwarm.RID_PREFIX


def _any_warm(reqs: Iterable[Any]) -> bool:
    """pf5l3m5-1114: is any request of the coming pass a boot warm-up request (the C++ engine's recording / replay phases, before READY)?"""
    try:
        return any(str(getattr(r, "rid", "") or "").startswith(WARM_RID_PREFIX) for r in reqs)
    except Exception:  # noqa: BLE001
        return False


def peek() -> Facts:
    """The facts as they stand (chunk_fit's ``_longrest_begin``: for the price line when the gate is inactive)."""
    return _STATE["facts"]


def begin_episode(prefix0: Any = _UNSET, v100_qsa: Any = _UNSET, requests: Any = _UNSET) -> Facts:
    """The gate's ``episode_begin``: the episode's facts (explicit arguments win; else the scheduler's record, if fresh)."""
    f = _STATE["facts"]
    age = time.monotonic() - float(f.t)
    lim = fact_max_age_s()
    if f.src == "scheduler" and age > lim:
        g = _reread() if facts_refresh_on() else None
        if g is not None:
            FACTS_STATS["reread"] = int(FACTS_STATS["reread"]) + 1
            logger.info("%s facts read again at the episode's begin (#%d): the record was %.1f s old (trusted up to %.1f s) -- text_only %s -> %s%s, "
                        "prefix0 %d -> %d, requests %d -> %d, rope_stage %d -> %d (%s=0 = stale means mm-unknown, the episode without V100 QSA; "
                        "formhp-pf2b-factsfresh-1202)", MARK, int(FACTS_STATS["reread"]), age, lim, f.text_only, g.text_only,
                        f" ({g.why})" if g.why else "", f.prefix0, g.prefix0, f.requests, g.requests, f.rope_stage, g.rope_stage, FACTS_REFRESH_ENV)
            _STATE["facts"] = f = g
        else:
            FACTS_STATS["stale"] = int(FACTS_STATS["stale"]) + 1
            f = Facts(None, "mm-unknown (scheduler facts stale)", f.prefix0, f.requests, "none", rope_stage=f.rope_stage)
    p0 = f.prefix0 if prefix0 is _UNSET else max(0, int(prefix0))
    rq = f.requests if requests is _UNSET else max(1, int(requests))
    if v100_qsa is _UNSET:
        x, why = f.text_only, f.why
    else:
        x = None if v100_qsa is None else bool(v100_qsa)
        why = "" if x else ("image" if x is False else "mm-unknown (not given)")
    return Facts(x, why, p0, rq, f.src, f.t, f.warm, f.rope_stage)


def episode_facts(longrest_ep: Optional[Mapping[str, Any]]) -> Tuple[int, int, Optional[bool]]:
    """(prefix0, requests, v100_qsa) of a finished episode for the price line (chunk_fit's ``_longrest_end``, R2): the gate's Episode when there
    was one (``LONGREST_EP["pf2b"]``), else the facts recorded at the episode's begin (``LONGREST_EP["pf2b_facts"]``), else the facts as they stand."""
    d = longrest_ep or {}
    ep = d.get("pf2b")
    if ep is not None and hasattr(ep, "v100_qsa"):
        return int(getattr(ep, "prefix0", 0) or 0), int(getattr(ep, "requests", 1) or 1), getattr(ep, "v100_qsa", None)
    f = d.get("pf2b_facts") or peek()
    return int(f.prefix0), int(f.requests), f.text_only


# ---------------------------------------------------------------------------------------------------------------------------------------------
# R3: the V100 seats' capability (handshake)
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _card_of_rank() -> Dict[int, str]:
    from flliper.srt import formhp_pf2b_order as OR

    return {int(v): k for k, v in OR.RANKS.items()}


def capable_cards(replies: Optional[Iterable[Mapping[str, Any]]]) -> Tuple[frozenset, Dict[str, str]]:
    """(V100 cards that REPORT QSA, card -> why not). A V100 is capable only when its handshake says so: ``pf2b_stage == 1`` (it speaks STAGE),
    ``pf2b_stage_info.qsa == 1`` (the compression has a form, D1 is fixed, V1) and the ring payload on its wire (``qsa_ring`` != 0 where given).
    A V100 that sent no reply is not capable (P3: no report = no QSA there)."""
    by_rank = _card_of_rank()
    ok: List[str] = []
    why: Dict[str, str] = {c: "no reply" for c in V100_CARDS}
    for rep in replies or ():
        rep = rep or {}
        try:
            card = by_rank.get(int(rep.get("rank", -1)))
        except (TypeError, ValueError):
            card = None
        if card not in V100_CARDS:
            continue
        info = rep.get("pf2b_stage_info")
        info = info if isinstance(info, Mapping) else {}
        try:
            stage = int(rep.get("pf2b_stage", 0) or 0)
            qsa = int(info.get("qsa", 0) or 0)
            ring = int(info.get("qsa_ring", 1))
        except (TypeError, ValueError):
            stage, qsa, ring = 0, 0, 1
        if stage != 1:
            why[card] = "no stage service (pf2b_stage != 1)"
        elif qsa != 1:
            why[card] = f"qsa=0 ({str(info.get('qsa_why', 'no reason given'))[:100]})"
        elif ring == 0:
            why[card] = "ring payload pf2b_qsa_ks not on the wire (qsa_ring=0)"
        else:
            ok.append(card)
            why.pop(card, None)
    return frozenset(ok), why


def _peer_replies() -> Optional[List[Dict[str, Any]]]:
    try:
        from flliper.srt.layers.moe import formhp_v100_host as _vh

        return _vh.pf2b_peer_replies()
    except Exception:  # noqa: BLE001 -- no V100 join in this process
        return None


def refresh_capability(replies: Any = _UNSET) -> frozenset:
    """Event (the gate's planner worker, before every plan -- never the scheduler thread): read the seats' replies and replace the planner's
    capable set with the WHOLE current one (``S.set_qsa_capable``; the planner call REPLACES, so every call carries every capable V100). A change
    of the set is logged once. -> the set."""
    if replies is _UNSET:
        replies = _peer_replies()
    cards, why = capable_cards(replies)
    _planner().set_qsa_capable(cards)
    # S5b (H9): the byte tables the stage cards REPORT (pf2b_stage_info.stage_bytes) -- the planner prices a card's activations from them, the same table the stage allocates from
    try:
        from flliper.srt.formhp_pf2b_program import RANKS as _RK

        card_of = {int(r): c for c, r in _RK.items()}
        rep = {card_of[int((r or {}).get("rank", -1))]: ((r or {}).get("pf2b_stage_info") or {}).get("stage_bytes")
               for r in (replies or ()) if int((r or {}).get("rank", -1)) in card_of}
        if hasattr(_planner(), "set_reported_stage_bytes"):
            _planner().set_reported_stage_bytes({c: t for c, t in rep.items() if isinstance(t, dict)})
    except Exception as exc:  # noqa: BLE001 -- no report = the seed rows
        logger.warning("%s stage_bytes of the replies not read: %s: %s (the planner keeps its seed rows)", MARK, type(exc).__name__, exc)
    # pf2bspec-b2-1113: the layer range each seat CAPTURED AT BOOT (pf2b_stage_info.boot_layers): the planner's chain gives that card exactly this range (its graphs fit no other)
    try:
        from flliper.srt.formhp_pf2b_program import RANKS as _RK2

        card_of2 = {int(r): c for c, r in _RK2.items()}
        pins = {card_of2[int((r or {}).get("rank", -1))]: ((r or {}).get("pf2b_stage_info") or {}).get("boot_layers")
                for r in (replies or ()) if int((r or {}).get("rank", -1)) in card_of2}
        if hasattr(_planner(), "set_boot_ranges"):
            _planner().set_boot_ranges({c: v for c, v in pins.items() if v})
        if hasattr(_planner(), "set_boot_width"):   # pf5d-1113: the width the seats captured at (reported; else the host's own boot spec width, the one it wrote)
            ws = sorted({int(((r or {}).get("pf2b_stage_info") or {}).get("boot_width") or 0) for r in (replies or ())
                         if int((r or {}).get("rank", -1)) in card_of2 and ((r or {}).get("pf2b_stage_info") or {}).get("boot_layers")} - {0})
            if not ws and any(v for v in pins.values()):
                from flliper.srt import formhp_pf2b_bootspec as _bs

                ws = [_bs.boot_width()]
            _planner().set_boot_width(ws[0] if ws else None)
        if hasattr(_planner(), "set_boot_caps"):    # pf5e-1113: the pools the seats' boot capture was sized for (reported; else the host's own boot spec capacity, the one it wrote)
            caps = {card_of2[int((r or {}).get("rank", -1))]: ((r or {}).get("pf2b_stage_info") or {}).get("boot_cap")
                    for r in (replies or ()) if int((r or {}).get("rank", -1)) in card_of2 and ((r or {}).get("pf2b_stage_info") or {}).get("boot_layers")}
            if any(v is None for v in caps.values()):
                from flliper.srt import formhp_pf2b_bootspec as _bs

                dflt = _bs.boot_capacity()
                caps = {c: (v if v is not None else dflt) for c, v in caps.items()}
            _planner().set_boot_caps(caps)
    except Exception as exc:  # noqa: BLE001 -- no report = the free cut
        logger.warning("%s boot_layers of the replies not read: %s: %s (the planner cuts free)", MARK, type(exc).__name__, exc)
    # pf2bplan-1110: a V100 without a stage service (no reply / ``pf2b_stage`` != 1) gets no stage at all: the planner builds the chain from the other
    # cards (it stays an expert owner in the price). Before, every plan carried it ("require_all") and ``exec._v100_check`` refused the episode after the
    # household had been asked. A V100 that speaks STAGE but not QSA keeps its (GDN-only) stage.
    _ns = {c: w for c, w in why.items() if w == "no reply" or w.startswith("no stage service")}
    if hasattr(_planner(), "set_no_stage_cards"):
        _planner().set_no_stage_cards(_ns)
    with _LOCK:
        prev = _STATE["cap"]
        _STATE["cap"] = cards
    if prev != cards:
        miss = ",".join(f"{c}={w}" for c, w in sorted(why.items())) or "-"
        logger.info("%s CAPABLE v100=%s%s not_capable=[%s] (handshake pf2b_stage_info.qsa; the planner's set is REPLACED by the whole current one; "
                    "no report = no V100 QSA there, the episodes run without it)", MARK, ",".join(sorted(cards)) or "none",
                    "" if prev is None else f" (was {','.join(sorted(prev)) or 'none'})", miss)
    return cards


# ---------------------------------------------------------------------------------------------------------------------------------------------
# R4: staged YaRN
# ---------------------------------------------------------------------------------------------------------------------------------------------


def rope_limit(geometry: Any = _UNSET, rope_type: Any = _UNSET) -> Tuple[Optional[int], str]:
    """(stage-1 limit in tokens or None, source): staged YaRN active -> its ORIGINAL context (the V100's plain-theta RoPE is right up to it); no
    staged YaRN and a plain default / mRoPE rope -> None (no bound); a scaled rope that is not staged (plain YaRN, linear, dynamic ...) -> 1: the V100
    has no port for it, so no position is right (named, V100 QSA stays off)."""
    if geometry is _UNSET:
        try:
            from flliper.srt.layers.rotary_embedding.yarn_staged import active_geometry

            geometry = active_geometry()
        except Exception:  # noqa: BLE001
            geometry = None
    if geometry:
        return int(geometry[0]), f"staged YaRN (original={int(geometry[0])}, stages={int(geometry[1])})"
    if rope_type is _UNSET:
        try:
            from flliper.srt import formhp_pf2b_boot as _bt

            rope_type = _bt._HOST.get("rope_type")
        except Exception:  # noqa: BLE001
            rope_type = None
    if rope_type is not None and str(rope_type).lower() not in ("default", "mrope", "none", ""):
        return 1, f"rope scaling '{rope_type}' without staged YaRN: no V100 port"
    return None, "no staged YaRN"


def configure_rope_limit(force: bool = False, **kw: Any) -> Optional[int]:
    """Once per process, before the first plan (the gate's worker / selftest; the model is built by then): ``S.set_rope_stage1_limit``."""
    with _LOCK:
        if _STATE["rope"] is not None and not force:
            return _STATE["rope"][0]
        n, src = rope_limit(**kw)
        _STATE["rope"] = (n, src)
    _planner().set_rope_stage1_limit(n)
    logger.info("%s YARN rope_stage1=%s (%s): a V100 carries QSA only while the request's end <= it (formhp_pf2b_stages.set_rope_stage1_limit; "
                "the ARM tells the V100 the same limit, its own refusal stays the safety net)", MARK, "none" if n is None else n, src)
    return n


def ensure_configured() -> None:
    """The one-time configuration the first plan needs (R4); idempotent, cheap."""
    if _STATE["rope"] is None:
        try:
            configure_rope_limit()
        except Exception as exc:  # noqa: BLE001 -- the planner keeps its conservative default (262144)
            _say_once("rope", f"{MARK} rope limit not configured ({type(exc).__name__}: {str(exc)[:120]}): the planner's default stands")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# R5: the executor's check before the booking
# ---------------------------------------------------------------------------------------------------------------------------------------------


def v100_attn_layers(plan: Any) -> Dict[str, int]:
    """V100 card -> the number of QSA layers the plan puts on it."""
    out: Dict[str, int] = {}
    for s in getattr(plan, "stages", ()) or ():
        if s.card in V100_CARDS and int(getattr(s, "attn", 0) or 0) > 0:
            out[s.card] = out.get(s.card, 0) + int(s.attn)
    return out


def precheck(plan: Any, *, prefix_end: int, x: Optional[bool], requests: Optional[int] = None, planned_requests: Optional[int] = None,
             rope_stage: int = 1) -> Optional[str]:
    """R5: None = the plan's V100 QSA layers (if any) are still allowed; else the named reason the episode runs today's way. ``x`` = the episode's
    text-only fact NOW (the planned X, False when this batch has multimodal inputs). ``requests`` = the first batch's request count, ``planned_requests`` =
    the count the plan was priced with (``ep.requests``): a batch with MORE requests than the plan priced puts more KV pages on the V100 (its pages are
    sized per request of the ARM's max_reqs) than the booking holds -> refused by name. Pure and O(stages)."""
    layers = v100_attn_layers(plan)
    if not layers:
        return None
    # formhp-pf2b-qsastage-1201 (448): the episode's staged-YaRN stage, as the planner and the V100 itself count it (stage-1 limit x stage).
    # Z1E76 (acb24a3846) 01.12., 523 697 tokens (stage 2), the planner's five-card plan "v100_layers={'v100a': 1} ... gain +20.8 %":
    # "outcome=precheck-refused (V100 QSA planned but no longer allowed: v100a:yarn>262144)" -- this call asked without the stage, the request
    # ran today's way (167.7 s). Unseen so far: above 270 336 tokens a V100 left the plan for its boot pools, and the crossing 1 -> 2 re-prefills
    # a prompt just below 262 144. Stage 1 = the call of before.
    _st448 = max(1, int(rope_stage or 1))
    reasons = _planner().no_qsa_reasons(int(prefix_end), x) if _st448 == 1 else _planner().no_qsa_reasons(int(prefix_end), x, _st448)
    hit = {c: reasons[c] for c in layers if c in reasons}
    if hit:
        return "V100 QSA planned but no longer allowed: " + ",".join(f"{c}:{w}" for c, w in sorted(hit.items()))
    if requests is not None and planned_requests is not None and int(requests) > int(planned_requests):
        return (f"V100 QSA planned for {int(planned_requests)} request(s), the first batch has {int(requests)}: the V100's KV pages (per request of the ARM's "
                "max_reqs) would exceed what the plan priced and the ask booked")
    planned = int(getattr(plan, "prefix0", 0) or 0) + int(getattr(plan, "tokens", 0) or 0)
    tol = prefix_tol()
    if planned > 0 and int(prefix_end) > planned + tol:
        return (f"V100 QSA planned for a prefix end {planned}, the episode ends at {int(prefix_end)} (> +{tol}: the chunk quantum {chunk_quantum()}, floor {PREFIX_TOL}): the V100's KV hold "
                "was booked for the planned end")
    return None


def arm_args(plan: Any, x: Optional[bool]) -> Dict[str, Any]:
    """R7 / R-D: the ARM's QSA cell arguments for ``order_from_plan`` -- only when a V100 holds a QSA layer (else {}: the ARM is today's)."""
    if not v100_attn_layers(plan):
        return {}
    lim = getattr(_planner(), "_ROPE_STAGE1", None)
    return {"qsa_text_only": bool(x), "rope_stage1_max": 0 if lim is None else int(lim)}


#: the NACK detail word 1 a V100 sets when it refuses its QSA layers BY NAME (formhp_pf2b_compute_1cat.NACK_QSA); word 2 = the reason, word 3 = the limit // 1024
NACK_QSA = 0x5153
NACK_QSA_REASON = {1: "yarn", 2: "mrope"}
#: pf2bfix2-1110 (pf2bv100lazy-1110): the NACK detail word 1 of an ARM a V100 refuses FOR VRAM (formhp_pf2b_compute_1cat.NACK_VRAM, "reason=vram need=<MiB> free=<MiB>
#: floor=400"): (op, 0x564D, need MiB, free MiB) -> read by the control channel as layer / expert / capacity / held. It means "this episode without a V100 stage": no
#: card error, no ban, no request rejected (the peer allocated and pinned nothing)
NACK_VRAM = 0x564D


def qsa_nack(episode: int, plan: Any, nacks: Sequence[Mapping[str, Any]]) -> str:
    """The ARM was NACKed. A V100's named QSA refusal (``expert`` = detail word 1 == 0x5153; ``capacity`` = reason, ``held`` = limit // 1024: the control
    channel's ``_note_nack`` reads the four u16 as layer / expert / capacity / held) -> the text the executor refuses with (the episode runs today's
    way, no request is rejected; the episode's QSA line says it and FEATURE-EFFECT books it lost); any other NACK keeps the old text."""
    hits = [n for n in nacks or () if int(n.get("expert", -1)) == NACK_QSA]
    vram = [n for n in nacks or () if int(n.get("expert", -1)) == NACK_VRAM]
    if vram and not hits:
        v = vram[0]
        why = (f"V100 refused its stage for VRAM (need {int(v.get('capacity', 0))} MiB, free {int(v.get('held', 0))} MiB, peer {v.get('peer')}): the episode runs "
               "without a V100 stage, no request is rejected (not a card error)")
        try:
            logger.warning("%s episode=%d v100 stage REFUSED-FOR-VRAM need=%d free=%d MiB peer=%s: the peer allocated and pinned nothing; not a card error, no ban",
                           MARK, int(episode), int(v.get("capacity", 0)), int(v.get("held", 0)), v.get("peer"))
            from flliper.srt import feature_effect as fe

            fe.count(EFFECT_NAME, "v100_vram_refused")
            fe.count(EFFECT_NAME, "lost")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return why
    if not hits:
        return "ARM refused by a peer (NACK)"
    n = hits[0]
    reason = NACK_QSA_REASON.get(int(n.get("capacity", 0)), f"code {int(n.get('capacity', 0))}")
    limit = int(n.get("held", 0)) * 1024
    why = f"V100 QSA refused by the V100 (reason={reason} limit~{limit} tokens, peer {n.get('peer')}): the episode runs without it, no request is rejected"
    try:
        logger.warning("%s episode=%d v100_qsa REFUSED-BY-V100 reason=%s limit~%d peer=%s (the V100 stage's own safety net; the planner's facts said it was allowed -- "
                       "a defect of the facts if it repeats)", MARK, int(episode), reason, limit, n.get("peer"))
        from flliper.srt import feature_effect as fe

        fe.count(EFFECT_NAME, "v100_refused")
        fe.count(EFFECT_NAME, "lost")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return why


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the episode's line + FEATURE-EFFECT (R6: the booked MiB)
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _say_once(key: str, text: str) -> None:
    with _LOCK:
        if key in _STATE["said"]:
            return
        _STATE["said"].add(key)
    logger.warning("%s", text)


def episode_line(episode: int, plan: Any, x: Optional[bool], why: str, outcome: str, booked: Optional[Mapping[int, float]] = None,
                 prefix_end: int = 0, requests: int = 1, arm_requests: int = 0) -> str:
    layers = v100_attn_layers(plan) if plan is not None else {}
    nq = dict(getattr(plan, "no_qsa", {}) or {})
    nq_v = ",".join(f"{c}:{w}" for c, w in sorted(nq.items()) if c in V100_CARDS) or "-"
    try:
        names = _card_of_rank()
    except Exception:  # noqa: BLE001
        names = {3: "v100a", 4: "v100b"}
    bk = ",".join(f"{names.get(int(r), r)}={float(m):.0f}" for r, m in sorted(dict(booked or {}).items()) if names.get(int(r)) in V100_CARDS) or "-"
    cap = ",".join(sorted(_STATE["cap"] or ())) or "none"
    lim = getattr(_planner(), "_ROPE_STAGE1", None)
    reason = "-" if x else (why or ("image" if x is False else "mm-unknown"))
    return (f"{MARK} episode={int(episode)} v100_qsa={x} reason={reason} v100_layers=v100a:{layers.get('v100a', 0)}/v100b:{layers.get('v100b', 0)} "
            f"no_qsa={nq_v} capable={cap} rope_stage1={'none' if lim is None else lim} prefix_end={int(prefix_end)} requests={int(requests)} arm_max_reqs={int(arm_requests) or '-'} "
            f"booked_mib[{bk}] outcome={outcome} (v100_qsa True = every request of the episode is known text; False / None = the planner puts no QSA "
            f"layer on a V100, the episode runs the way it did before -- an episode is never rejected; the V100's MiB are ONE ask per episode at the "
            f"Hauptverteiler and go back at its end, nothing is held at boot)")


def _fe_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = dict(f.counters)
    n, planned, lost = int(c.get("episodes", 0)), int(c.get("planned", 0)), int(c.get("lost", 0))
    if n == 0:
        return "idle", "no stage episode in this window", "-"
    extra = f"episodes={n} v100_qsa_planned={planned} lost={lost} text_only_false={int(c.get('image', 0))} unknown={int(c.get('unknown', 0))} refused_by_v100={int(c.get('v100_refused', 0))}"
    if planned == 0:
        return "unknown", "no episode planned a V100 QSA layer (not capable / not text / not cheaper) -- the V100 still runs its GDN layers", extra
    if lost * 4 > planned:
        return "harm", f"{lost} of {planned} planned V100-QSA episodes fell back to today's path (precheck / booking)", extra
    return "good", f"{planned - lost} of {planned} planned V100-QSA episodes went on to the booking", extra


def fe_episode(layers: int, outcome: str, x: Optional[bool]) -> None:
    """FEATURE-EFFECT ``pf2b-v100-qsa``: per episode -- planned (a V100 holds QSA layers), lost (that episode fell back before / at the booking),
    why not (image / unknown)."""
    try:
        from flliper.srt import feature_effect as fe

        fe.register(EFFECT_NAME, "v100_qsa_layers_per_episode", 0.0, None, cost="episodes_lost_to_precheck_or_booking", lower_is_better=False,
                    physics_src="planner v100_qsa_gain (formhp_pf2b_stages)", verdict_fn=_fe_verdict)
        fe.count(EFFECT_NAME, "episodes")
        if x is False:
            fe.count(EFFECT_NAME, "image")
        elif x is None:
            fe.count(EFFECT_NAME, "unknown")
        if int(layers) > 0:
            fe.count(EFFECT_NAME, "planned")
            fe.observe(EFFECT_NAME, float(layers))
            if outcome != "booked":
                fe.count(EFFECT_NAME, "lost")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_episode(episode: int, plan: Any, x: Optional[bool], why: str, outcome: str, booked: Optional[Mapping[int, float]] = None,
                 prefix_end: int = 0, requests: int = 1, arm_requests: int = 0) -> None:
    """One line + one FEATURE-EFFECT booking per episode (the executor calls it once: at the booking's result or at the precheck's refusal)."""
    try:
        _STATE["lines"] += 1
        logger.info("%s", episode_line(episode, plan, x, why, outcome, booked, prefix_end, requests, arm_requests))
        fe_episode(sum(v100_attn_layers(plan).values()) if plan is not None else 0, outcome, x)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the episode
        logger.warning("%s line failed: %s: %s", MARK, type(exc).__name__, str(exc)[:160])
