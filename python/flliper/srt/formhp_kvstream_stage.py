# SPDX-License-Identifier: Apache-2.0
"""formhp-kvstreamstage-1105 (FORMHP-KVSTREAM-STAGE): under FORMHP-KVSTREAM the KV stage is fixed at the top -- KV-DOWN, KV-BACK and the
KV elastic's stage machine do not run at all (order A2a, design rules §3c).

WHAT A STAGE STILL BOUGHT UNDER KVSTREAM (measured, 230cq boot_..._729175d9e7_1105_075934.D.log, code at 5563c0fd2):
  * the QSA layers' K/V live in pinned host RAM (``FORMHP-KVSTREAM ON ... 12.38 GiB for 1048640 rows x 12 layers``), reserved WHOLE at
    boot -- a stage change frees no host RAM; the card's resident ring is fixed (12360 pages per layer) -- a stage change frees no ring
    slot. ``kv_stage_born`` trims exactly ONE tensor (``#251c KV-STAGE ... born=1 mapped=98.0/770.0 MiB``): the QSA compressed index keys
    (``qsa_kv_pool.qsa_compressed_flat``, one slot per ``qsa_compress_ratio`` tokens). That is the only VRAM a stage moves: <= 672 MiB
    between the boot stage and the top (the 14 real stage changes of 230cq: kv_mib +48 .. +192, i.e. 0..1 host expert slot per layer;
    the other 67 FORMHP-KVELASTIC lines with ``kv_mib=+0.0`` are chunk-room lends, not the stage);
  * its price on the scheduler thread (same boot): KV-BACK ``move ... mib=1620.9 ms=2909.9`` (the full host K/V of 1976 pages copied
    to free 192 MiB of index keys), ``move ... ms=85.7``; 41 KV-DOWN passes (L2/L3 demotion of the tree, host -> host under KVSTREAM:
    nothing is freed by it), 29 steers + 10 steer-skips (free-list device reads), 20 move-refused, and ``max_live_page`` 18 % of the
    thread (the floor of the pending shrink, mirrored since A1 but still a side job per pending shrink).
So the stage under KVSTREAM is a 672 MiB question on the index keys paid with seconds of round path. Here it goes to the top ONCE (the
index keys mapped whole, as a boot without the stage form would hold them; in 230cq the stage stood at >= 786432 of 1048576 from the
2nd minute on anyway) and stays: no ``MemSched.step``, no census for the stage, no floor read, no compactor (KV-DOWN pass / steer /
KV-BACK move), no ``max_live_page``. What stays per tick: land / fill_free / release / room copy and KV-AHEAD for the CHUNK ROOM (its
stage term is ``max(need, mapped)`` = the top either way: the room's target is bit-identical).

NOTHING ELSE NEEDS THE STAGE UNDER KVSTREAM (checked): L2/L3 demotion of the tree for a host-RAM bound -- the host copy is reserved
whole, a demotion copies host -> host and frees nothing; HiCache L2 keeps its own eviction. The ring -- KVSTREAM's own residency
(resolve per call), never touched by KV-DOWN. The allocator cap -- at the top it is the whole host copy (the scheduler's own LRU peel
under allocation pressure, unchanged). The extend / decode relief providers grow to a stage that holds a shortfall: at the top no-op.

Live KV: nothing is moved, demoted or re-pointed by this path -- a live page cannot be lost by it (test with random sequences).
Output tokens: the KV math does not depend on page ids; the one-time grow demotes the coldest experts to the CPU tier exactly as a
stage grow did before (placement, not format -- the precision rule of 04.11.).

LEAN STAGE -- formhp-kv-stage-lean-1111. With
``FLLIPER_FORMHP_KV_STAGE_LEAN`` (default ON) the FIXED top above is OFF and the NORMAL stage machine runs under KVSTREAM again: the
ladder (4096 doubling to 65536, then 65536 steps) grows by event and shrinks only when nothing lives above -- but WITHOUT the KV-DOWN
/ KV-BACK / compaction side jobs: only the QSA index keys grow on the card (48 MiB per 65536 stage), the K/V itself stands fixed in
host RAM. The boot books the START stage only (``formhp_construct.kv_top_booking`` returns 0 -- the stage grows by use). ``on()``
reports False as soon as ``lean_on()`` holds, so every caller of the fixed form (``active``, ``kv_top_booking``,
``formhp_kv_elastic``) behaves as "the stage machine runs"; ``lean_active()`` (the switch AND a live KVSTREAM plan) is what the lean
side reads. Lines: ``say_lean`` once per process, counters ``lean_grow`` / ``lean_shrink`` / ``lean_held`` (``note_lean``).
``=0`` restores the fixed top described above.

Switch ``FLLIPER_FORMHP_KVSTREAM_STAGE_FIXED`` (default ON; 0 = the stage machine, KV-DOWN and KV-BACK run under KVSTREAM as before).
Lines: one ``FORMHP-KV-DOWN/BACK OFF`` line (the named OFF of the order), one ``FORMHP-KVSTREAM-STAGE ON`` line with the top and the
index-key MiB, one ``FORMHP-KVSTREAM-STAGE top`` line when the one-time grow went through (deferred grows named, rate-limited);
FEATURE-EFFECT ``kvstream-stage-fixed``: metric = host ms of the stage part per tick (Soll 0.05, physics 0; 230cq paid 0.2-20.6 ms
per KV-DOWN pass, 86-2910 ms per KV-BACK move, 10-13 ms per round for the floor), counters skipped (ticks whose stage part did not
run) / grow / grow_refused. ROUNDGAP span ``rt_kv_stage``.

Fremdprojekte: Basalt (jesdga95/basalt, MIT; Basalt include/basalt/program/conv_cache.hpp): one fixed KV arena, no runtime
KV <-> expert trade -- the pattern taken (a fixed arena under the streamed KV); nothing ported.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

__all__ = ["ENV", "MARK", "OFF_MARK", "FE_NAME", "LEAN_ENV", "LEAN_MARK", "on", "active", "say", "lean_on", "lean_active",
           "say_lean", "note_lean", "note_tick", "note_grow", "stats", "reset_for_tests"]

ENV = "FLLIPER_FORMHP_KVSTREAM_STAGE_FIXED"
MARK = "FORMHP-KVSTREAM-STAGE"
OFF_MARK = "FORMHP-KV-DOWN/BACK OFF"
FE_NAME = "kvstream-stage-fixed"
TARGET_MS = 0.05

LEAN_ENV = "FLLIPER_FORMHP_KV_STAGE_LEAN"
LEAN_MARK = "FORMHP-KV-STAGE-LEAN"
LEAN_KINDS = ("lean_grow", "lean_shrink", "lean_held")

_on: Optional[bool] = None
_lean: Optional[bool] = None
_S: Dict[str, Any] = {"said": False, "skipped": 0, "grow": 0, "grow_refused": 0, "ms": 0.0, "top_said": False,
                      "lean_said": False, "lean_grow": 0, "lean_shrink": 0, "lean_held": 0}


def lean_on() -> bool:
    """``FLLIPER_FORMHP_KV_STAGE_LEAN`` (formhp-kv-stage-lean-1111, default ON): the lean stage -- the normal ladder runs under
    KVSTREAM again (grow by event, shrink only when nothing lives above), but without KV-DOWN / KV-BACK / compaction; the boot books
    the START stage only. Cached like :func:`on`; ``reset_for_tests`` drops the cache."""
    global _lean
    if _lean is None:
        _lean = str(os.environ.get(LEAN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _lean


def lean_active() -> bool:
    """The lean switch AND a live KVSTREAM plan (the same plan check as :func:`active`): what the lean side of the elastic reads."""
    if not lean_on():
        return False
    try:
        from flliper.srt import formhp_kvstream as _ks

        return _ks.current_plan() is not None
    except Exception:  # noqa: BLE001 -- no KVSTREAM module: the lean stage as before
        return False


def on() -> bool:
    """The fixed-top form. With the lean stage (LEAN_ENV, default ON) the fixed top is OFF: False -- every caller then behaves as
    "the stage machine runs" (the ladder without the KV-DOWN/BACK side jobs, which the lean side keeps off by itself)."""
    if lean_on():
        return False
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


def active() -> bool:
    """The switch AND a live KVSTREAM plan (the K/V in pinned host RAM). Two attribute reads per tick."""
    if not on():
        return False
    try:
        from flliper.srt import formhp_kvstream as _ks

        return _ks.current_plan() is not None
    except Exception:  # noqa: BLE001 -- no KVSTREAM module: the stage form as before
        return False


def say(ex: Any, stage_tokens: Any) -> None:
    """Once per process: the named OFF line and the ON line (top stage, the index keys it maps)."""
    if _S["said"]:
        return
    _S["said"] = True
    top = int(stage_tokens[-1]) if stage_tokens else int(getattr(ex, "tokens", 0) or 0)
    keys = "?"
    try:
        kv = getattr(ex, "kv", None)
        if kv is not None:
            keys = "%.1f" % ((kv.mapped(top) - kv.mapped(int(getattr(ex, "boot_tokens", 0) or 0))) / 2 ** 20)
    except Exception:  # noqa: BLE001 -- a log value
        pass
    logger.info("%s: the KV lives in host RAM (FORMHP-KVSTREAM) -- no KV-DOWN pass / steer, no KV-BACK move, no floor read, no "
                "max_live_page on the round path; %s=0 restores them", OFF_MARK, ENV)
    logger.info("%s ON: the KV stage is fixed at the top %d tokens (one grow, then no stage machine): it maps only the QSA index keys "
                "(+%s MiB over the boot stage); the stage part of the tick costs ~0 (FEATURE-EFFECT %s)", MARK, top, keys, FE_NAME)


def say_lean(ex: Any, stage_tokens: Any) -> None:
    """Once per process: the named OFF line (no KV-DOWN / KV-BACK / compaction under the lean stage either) and the lean ON line
    (the start stage the boot books, the ladder, the index keys a stage maps)."""
    if _S["lean_said"]:
        return
    _S["lean_said"] = True
    start = int(stage_tokens[0]) if stage_tokens else int(getattr(ex, "boot_tokens", 0) or 0)
    top = int(stage_tokens[-1]) if stage_tokens else start
    keys = "?"
    try:
        kv = getattr(ex, "kv", None)
        if kv is not None:
            keys = "%.1f" % ((kv.mapped(top) - kv.mapped(start)) / 2 ** 20)
    except Exception:  # noqa: BLE001 -- a log value
        pass
    logger.info("%s: the KV lives in host RAM (FORMHP-KVSTREAM) -- no KV-DOWN pass / steer, no KV-BACK move, no compaction; the lean "
                "stage machine moves only the QSA index keys (%s=0 restores the fixed top)", OFF_MARK, LEAN_ENV)
    logger.info("%s ON: the KV stage grows by use (boot books the START stage %d tokens only): ladder %d->%d, a stage maps only the "
                "QSA index keys (+%s MiB start->top, the K/V stays in host RAM); grow per event, shrink only when nothing lives above "
                "(the async floor, no max_live_page device read on the round path); the allocator cap follows every stage",
                LEAN_MARK, start, start, top, keys)


def _verdict(f, win_s):
    """formhp-kvtop-plan-1106: the default verdict on stage_ms, plus the plan's top booking -- with the KV booked up to the top in the plan
    (``formhp_kv_elastic.plan_top``) a deferred one-time grow is an IMPL_GAP (the booking did not reach the runtime)."""
    from flliper.srt import feature_effect as fe

    try:
        from flliper.srt import formhp_kv_elastic as _fke

        top = _fke.plan_top()
    except Exception:  # noqa: BLE001
        top = None
    deferred = int(f.counters.get("grow_refused", 0))
    extra = (f"plan_top={top if top is not None else '-'} deferred={deferred} grows={int(f.counters.get('grow', 0))} "
             f"skipped={int(f.counters.get('skipped', 0))} (companions: FEATURE-EFFECT chunk-width final_rows_p50, chunk-room rows_fit_p50)")
    if top is not None and deferred:
        return "IMPL_GAP", f"the plan booked the KV up to the top {top} but {deferred} one-time grow(s) were deferred", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "stage_ms", TARGET_MS, 0.0, cost="one plan check per tick",
                    physics_src="under KVSTREAM the stage frees no host RAM and no ring slot: nothing to decide per round",
                    verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001
        return None


def note_tick(ms: float) -> None:
    """One tick whose stage part did not run: its host ms (the usefulness measure) and the skip count."""
    _S["skipped"] += 1
    _S["ms"] += float(ms)
    fe = _fe()
    if fe is not None:
        try:
            fe.observe(FE_NAME, float(ms))
            fe.count(FE_NAME, "skipped")
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def note_grow(ok: bool, tokens_from: int, tokens_to: int, why: str = "") -> None:
    key = "grow" if ok else "grow_refused"
    _S[key] += 1
    fe = _fe()
    if fe is not None:
        try:
            fe.count(FE_NAME, key)
        except Exception:  # noqa: BLE001
            pass
    if ok:
        logger.info("%s top %d->%d tokens: the stage stands at the top for this boot (no shrink, no KV-DOWN/BACK)", MARK, int(tokens_from),
                    int(tokens_to))
        return
    n = _S["grow_refused"]
    if n <= 4 or (n & (n - 1)) == 0:
        logger.info("%s deferred %d->%d: %s (refused=%d; retried at the next tick, the admission waits on the mapped stage)", MARK,
                    int(tokens_from), int(tokens_to), why, n)


def note_lean(kind: str) -> None:
    """The lean stage's event counters (``LEAN_KINDS``): a grow / shrink that went through, a shrink the deadband or the live floor
    holds. Grows and shrinks carry their own FORMHP-KVELASTIC lines; the held summary line is rate-limited (powers of two)."""
    if kind not in LEAN_KINDS:
        return
    _S[kind] += 1
    if kind == "lean_held":
        n = _S[kind]
        if n <= 8 or (n & (n - 1)) == 0:
            logger.info("%s held: the shrink waits (live pages above the wanted stage or the deadband; held=%d grow=%d shrink=%d)",
                        LEAN_MARK, n, _S["lean_grow"], _S["lean_shrink"])


def stats() -> Dict[str, Any]:
    return dict(_S)


def reset_for_tests() -> None:
    global _on, _lean
    _on = None
    _lean = None
    _S.update(said=False, skipped=0, grow=0, grow_refused=0, ms=0.0, top_said=False,
              lean_said=False, lean_grow=0, lean_shrink=0, lean_held=0)
