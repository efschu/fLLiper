# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2brun-b5-1113: the SOLL-KENNZAHL of the forced PF2b test, one FEATURE-EFFECT line (``name=pf2b-forced-run``).

Why: in the five boots hf5 / B4 / Z4 / BS2 / Q1B2 every FORMHP-PF2B-RUN summary ended ``stages=- passes=0 tok_s=0``: a PLANNED episode was
never a RAN one, and nothing said so in one place. The forced test (``formhp_pf2b_gate._maybe_force``: the first N long episodes run as PF2b whatever the planner says, the first
three with 5090 + 3080a + 3080b only) is only worth a boot when the boot answers ONE question with numbers: did a forced episode RUN?

SOLL (set before the boot): at least ONE forced episode has ``passes >= 1`` and ``tok_s > 0`` (RAN), and the share RAN / PLANNED of the boot's forced episodes is >= ``SOLL_RAN_SHARE``
(0.5). The metric is that share, booked at every outcome. Components on the line (boot-cumulative, not per window): planned, ran, refused, unplanned (a slot was used and no forced plan
came out of it), unresolved (planned, no outcome line yet), passes of the RAN episodes, tok_s p50 of the RAN episodes against today's path, the first RAN episode, RAN of the
three-card episodes and of the all-card ones, and the refusals counted by CLASS (ended in phase X / V100 reading / graph / place swap / break / abort / other).
Verdict: idle (nothing planned yet / nothing resolved), OK (RAN >= 1 and share >= Soll), IMPL_GAP (RAN >= 1, share below Soll), NO_EFFECT (episodes resolved, none RAN).
Also ONE plain ``FORMHP-PF2B-FORCED SUMMARY`` log line when the last forced slot of the boot is resolved. Switch ``FLLIPER_FORMHP_PF2B_FORCE_EFFECT`` (default ON).

The numbers come from two lines that already exist: the gate's ``FORMHP-PF2B-FORCED forced #n PLANNED`` and the executor's ``FORMHP-PF2B-FORCED episode=... result=RAN|REFUSED``; this module only
counts them. It never raises into its caller and holds no thread."""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

NAME = "pf2b-forced-run"
ENV = "FLLIPER_FORMHP_PF2B_FORCE_EFFECT"
#: the Soll: RAN / PLANNED of the boot's forced episodes
SOLL_RAN_SHARE = 0.5
SUMMARY_MARK = "FORMHP-PF2B-FORCED SUMMARY"

_LOCK = threading.Lock()
_ST: Dict[str, Any] = {}


def _fresh() -> Dict[str, Any]:
    return {"planned": {}, "unplanned": {}, "outcome": {}, "left_after": None, "said": False, "on_said": False}


_ST.update(_fresh())


def reset_for_tests() -> None:
    with _LOCK:
        _ST.clear()
        _ST.update(_fresh())


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


_CLASSES: Tuple[Tuple[str, str], ...] = (
    (r"^episode ended in phase (\w+)", "ended_in_phase"),
    (r"V100 reading too old|V100 fresh ask at the booking failed", "v100_reading"),
    (r"graph not measured", "graph"),
    (r"place swap refused", "place_swap"),
    (r"V100 QSA planned for a prefix end", "qsa_prefix"),
    (r"^break:", "break"),
    (r"^abort", "abort"),
    (r"episode ended before its plan", "ended_before_plan"),
    (r"planner verdict", "planner_verdict"),
)


def reason_class(err: str) -> str:
    """The refusal's CLASS (``ended_in_phase:<phase>`` keeps the phase: it says how far the episode got) -- ``other`` when none of the known texts matches."""
    e = str(err or "-")
    for pat, name in _CLASSES:
        m = re.search(pat, e)
        if m:
            return f"{name}:{m.group(1)}" if name == "ended_in_phase" else name
    return "other"


def _reg() -> None:
    fe.register(NAME, "forced_ran_share", SOLL_RAN_SHARE, None, cost="the_forced_episodes_(first_N_after_READY)_run_PF2b_whatever_the_planner_says", lower_is_better=False,
                physics_src="Soll: >= 1 forced episode with passes>=1 and tok_s>0, share RAN/PLANNED >= 0.5", verdict_fn=_verdict, main_key="metric")


def on_line() -> str:
    return (f"FORMHP-PF2B-FORCED ON (Soll): FEATURE-EFFECT {NAME} counts the boot's forced episodes -- Soll: at least ONE with passes>=1 and tok_s>0 (RAN) and RAN/PLANNED >= {SOLL_RAN_SHARE:.2f}; "
            f"the first FORCE_THREE_FIRST forced episodes run with 5090 + 3080a + 3080b only; {ENV}=0 drops this line, not the test")


def _say_on() -> None:
    if not _ST["on_said"]:
        _ST["on_said"] = True
        logger.info("%s", on_line())


def note_planned(n: int, cards: Sequence[str], tokens: int, tok_s: float, pf2a_tok_s: float, left_after: Optional[int] = None, early_ms: Optional[float] = None) -> None:
    """The gate planned forced episode ``n`` (cards = its set). Never raises."""
    if not enabled():
        return
    try:
        _reg()
        with _LOCK:
            _say_on()
            _ST["planned"][int(n)] = {"cards": tuple(cards), "tokens": int(tokens), "tok_s": float(tok_s), "pf2a": float(pf2a_tok_s), "early_ms": early_ms}
            if left_after is not None:
                _ST["left_after"] = int(left_after)
        fe.count(NAME, "planned")
        fe.observe(NAME, _share())
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_unplanned(n: int, cards: Sequence[str], tokens: int, why: str, left_after: Optional[int] = None) -> None:
    """A forced slot was used up and no forced plan came out (the planner's verdict stood). Never raises."""
    if not enabled():
        return
    try:
        _reg()
        with _LOCK:
            _say_on()
            _ST["unplanned"][int(n)] = {"cards": tuple(cards), "tokens": int(tokens), "why": str(why)}
            if left_after is not None:
                _ST["left_after"] = int(left_after)
        fe.count(NAME, "unplanned")
        _maybe_summary()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_outcome(forced_n: int, went: bool, passes: int, tok_s: float, today_tok_s: float, err: str, episode: Any = None) -> None:
    """The executor's outcome of forced episode ``forced_n``: RAN = at least one finished pass with a rate. Never raises."""
    if not enabled():
        return
    try:
        _reg()
        ran = int(passes) >= 1 and float(tok_s) > 0.0
        with _LOCK:
            _say_on()
            _ST["outcome"][int(forced_n)] = {"ran": ran, "went": bool(went), "passes": int(passes), "tok_s": float(tok_s), "today": float(today_tok_s), "gain": ((float(tok_s) / float(today_tok_s) - 1.0) if (ran and float(today_tok_s) > 0.0) else None), "class": "-" if ran else reason_class(err),
                                             "episode": episode}
        fe.count(NAME, "ran" if ran else "refused")
        if ran:
            fe.observe(NAME, float(tok_s), key="ran_tok_s")
            fe.observe(NAME, float(passes), key="ran_passes")
        fe.observe(NAME, _share())
        _maybe_summary()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def summary() -> Dict[str, Any]:
    """The boot-cumulative numbers (a copy)."""
    with _LOCK:
        pl, up, oc = dict(_ST["planned"]), dict(_ST["unplanned"]), dict(_ST["outcome"])
    ran = {n: o for n, o in oc.items() if o["ran"]}
    refused = {n: o for n, o in oc.items() if not o["ran"]}
    classes: Dict[str, int] = {}
    for o in refused.values():
        classes[o["class"]] = classes.get(o["class"], 0) + 1
    from flliper.srt.formhp_pf2b_program import is_external as _is_ext   # formhp-pf2b-world-1121: by the world's description

    three = lambda cards: not any(_is_ext(c) for c in cards)  # noqa: E731
    p3 = [n for n, p in pl.items() if three(p["cards"])]
    pa = [n for n, p in pl.items() if not three(p["cards"])]
    return {"planned": len(pl), "ran": len(ran), "refused": len(refused), "unplanned": len(up), "unresolved": len([n for n in pl if n not in oc]),
            "share": (len(ran) / float(len(pl))) if pl else 0.0, "passes": sum(o["passes"] for o in ran.values()),
            "tok_s": sorted(o["tok_s"] for o in ran.values()), "today": sorted(o["today"] for o in ran.values() if o["today"] > 0), "gain": sorted(o["gain"] for o in ran.values() if o.get("gain") is not None),
            "first_ran": min(ran) if ran else None, "ran3": len([n for n in p3 if n in ran]), "planned3": len(p3), "ranA": len([n for n in pa if n in ran]), "plannedA": len(pa),
            "classes": classes, "left_after": _ST["left_after"], "early_ms": sorted(p["early_ms"] for p in pl.values() if p.get("early_ms") is not None),
            "late_plan": len([n for n, p in pl.items() if p.get("early_ms") is None])}


def _share() -> float:
    with _LOCK:
        npl = len(_ST["planned"])
        nran = len([1 for o in _ST["outcome"].values() if o["ran"]])
    return (nran / float(npl)) if npl else 0.0


def _p50(v: Sequence[float]) -> float:
    return float(v[len(v) // 2]) if v else 0.0


def _extra(s: Dict[str, Any]) -> str:
    cls = ",".join(f"{k}:{v}" for k, v in sorted(s["classes"].items())) or "-"
    return (f"scope=boot forced_planned={s['planned']} ran={s['ran']} refused={s['refused']} unplanned={s['unplanned']} unresolved={s['unresolved']} soll_ran_share>={SOLL_RAN_SHARE:.2f} "
            f"ran_three_card={s['ran3']}/{s['planned3']} ran_all_card={s['ranA']}/{s['plannedA']} first_ran_forced=#{s['first_ran'] if s['first_ran'] is not None else '-'} "
            f"early_published={len(s['early_ms'])}/{s['planned']} early_ms_p50={_p50(s['early_ms']):.0f} "
            f"ran_passes={s['passes']} ran_tok_s_p50={_p50(s['tok_s']):.0f} today_tok_s_p50={_p50(s['today']):.0f} "
            f"ran_gain_p50={('%+.1f%%' % (100.0 * _p50(s['gain']))) if s['gain'] else '?'} ran_gain_measured={len(s['gain'])}/{s['ran']} refusals={cls}")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    s = summary()
    extra = _extra(s)
    resolved = s["ran"] + s["refused"] + s["unplanned"]
    if s["planned"] == 0 and s["unplanned"] == 0:
        return "idle", "idle: no forced episode was planned in this boot yet", extra
    if s["ran"] >= 1 and s["share"] >= SOLL_RAN_SHARE:
        return "OK", f"{s['ran']} forced episode(s) RAN (passes>={1}), share {s['share']:.2f} >= Soll {SOLL_RAN_SHARE:.2f}", extra
    if s["ran"] >= 1:
        return "IMPL_GAP", f"{s['ran']} forced episode(s) RAN but the share {s['share']:.2f} is below Soll {SOLL_RAN_SHARE:.2f}", extra
    if resolved == 0:
        return "idle", "idle: forced episodes are planned, none has an outcome yet", extra
    return "NO_EFFECT", f"no forced episode RAN ({s['refused']} refused, {s['unplanned']} unplanned): refusals {','.join(f'{k}:{v}' for k, v in sorted(s['classes'].items())) or '-'}", extra


def _maybe_summary() -> None:
    """ONE plain line when the boot's last forced slot is resolved (no slot left, every planned episode has its outcome)."""
    s = summary()
    with _LOCK:
        if _ST["said"] or _ST["left_after"] is None or int(_ST["left_after"]) > 0:
            return
        if s["unresolved"] > 0:
            return
        _ST["said"] = True
    v, why, extra = _verdict(None, 0.0)   # type: ignore[arg-type]
    logger.info("%s verdict=%s why=%s %s", SUMMARY_MARK, v, why.replace(" ", "_"), extra)
