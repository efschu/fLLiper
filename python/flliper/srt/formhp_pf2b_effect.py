"""FEATURE-EFFECT pf2b-owners-price (formhp-pf2b-1107, plan 5k "PF2b"): what would the prefill cost with tokens going to the expert owners and the
dense layers cut over the 5090 / 3080 A / 3080 B -- against the Soll wanted?

STATE: a PRICE, not an executed path. ``formhp_prompt_split.price_owners`` prices every long-rest episode from the boot's own measurement lines
(dense fit, per-card resident expert rate, P2P rate); the stage runner (dense weights on the 3080s, a forward split over the cards) is not built.
This effect books the PRICED tok/s per pass-size class so the first boot says, with numbers, whether PF2b can reach the Soll at all and which
card/term binds (``bound=`` of the episode line) -- the decision whether to build the runner.

HYPOTHESIS (plan 5k, design numbers, not measured): PF1 + PF2a ~9.5k tok/s (5090 dense bound); PF2b 11-13k (dense balanced 56/22/22 %).
METRIC = priced prefill tok/s per episode, judged per size class: 4k-8k >= 5000, 8k-12k >= 5000, 12k+ >= 9000 tok/s. HARM = a class p50 below its
Soll (the model says the owners pipeline cannot reach it on these rates). Switch ``FLLIPER_FORMHP_PF2B_EFFECT`` (default on).

formhp-fewirkung-1108b (8): the Episodesummen-Zeile closes at least ONCE PER BOOT, also with zero episodes (audit 1108: a boot
without episodes carried no effect line at all and the silence meant two things). The window collector on the existing
feature-effect close books a boot marker ONCE per process (review B-2: not per collector run, so an idle boot does not write a
line every 60 s); windows with priced episodes close as before. A window without episodes grades nothing (review B-1): ``idle``
(window scope: no priced episode >= 4k in this window) or ``inactive: FLLIPER_FORMHP_PF2B_OWNERS_PRICE=0`` (read once at the
arm). Arm point: the first FORMHP-PFGAP extend pass (formhp_pfgap keeps its own once-flag, nothing per later pass) or the
first priced episode -- no timer, no new thread. With ``FLLIPER_FORMHP_PF2B_EFFECT=0`` the arm decides once and stays off."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

NAME = "pf2b-owners-price"
ENV = "FLLIPER_FORMHP_PF2B_EFFECT"
OWNERS_ENV = "FLLIPER_FORMHP_PF2B_OWNERS_PRICE"
CLASSES = ((8192, "4k-8k", 5000.0), (12288, "8k-12k", 5000.0), (1 << 60, "12k+", 9000.0))
_STATE: Dict[str, Any] = {"said": False, "armed": False, "boot_said": False, "owners_off": False}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def owners_on() -> bool:
    """The segment's own switch (formhp_prompt_split.owners_on reads the same env; kept local so the instrument never imports the split)."""
    return str(os.environ.get(OWNERS_ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def reset_for_tests() -> None:
    _STATE.update(said=False, armed=False, boot_said=False, owners_off=False)


def class_of(tokens: int) -> Tuple[str, float]:
    for hi, name, soll in CLASSES:
        if int(tokens) < hi:
            return name, soll
    return CLASSES[-1][1], CLASSES[-1][2]


def on_line() -> str:
    return ("FORMHP-PF2B ON (owners price): every long-rest episode is priced with tokens going to the expert owners (no expert weight streams), dense "
            "layers cut over the 5090 / 3080 A / 3080 B, micro-batches of 4096 in a pipeline; a PRICE -- the stage runner is not built; FEATURE-EFFECT "
            "pf2b-owners-price books the priced tok/s per pass size against the Soll (4k-12k >= 5000, 12k+ >= 9000); FLLIPER_FORMHP_PF2B_OWNERS_PRICE=0 "
            "drops the segment of the FORMHP-PROMPT-SPLIT line, FLLIPER_FORMHP_PF2B_EFFECT=0 the effect")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    parts, bad = [], []
    episodes = 0
    for _hi, name, soll in CLASSES:
        v = f.samples.get("tok_s:" + name, [])
        episodes += len(v)
        if not v:
            continue
        p50 = fe.pct(v, 0.5)
        parts.append(f"{name}[n={len(v)} priced_tok_s_p50={fe.fmt(p50)} soll={soll:.0f}]")
        if p50 < soll:
            bad.append(f"{name} priced p50 {fe.fmt(p50)} tok/s (Soll {soll:.0f})")
    extra = (f"episodes={episodes} " + (" ".join(parts) or "-")
             + " (price from this boot's measurement lines; the runner is not built)")
    if bad:
        return "HARM", "; ".join(bad), extra
    if not parts:
        # formhp-fewirkung-1108b (8, review B-1/B-3): zero episodes close the boot's Episodesummen-Zeile -- a FINDING label,
        # not the graded NO_EFFECT; window scope unless the reason was read at the boot's arm
        if _STATE["owners_off"]:
            return "inactive", f"inactive: {OWNERS_ENV}=0 (the owners price is not computed in this boot)", extra
        return "idle", "idle: no long-rest episode >= 4k tokens was priced in this window", extra
    return "OK", "priced tok/s p50 at or above the Soll in every size class", extra


def _reg() -> None:
    fe.register(NAME, "priced_prefill_tok_s_owners", 5000.0, None, cost="a_cost_model_call_per_long_rest_episode_(worker_thread,_host_arithmetic)",
                lower_is_better=False, physics_src="plan 5k: 5090 dense ~20k tok/s alone; PF2a 9.5k, PF2b 11-13k (design numbers)", verdict_fn=_verdict)


def _arm() -> None:
    """Attach the window collector to the existing FEATURE-EFFECT close. Decides ONCE per process (review B-5): the flag is set
    before the switch is read, so with ``FLLIPER_FORMHP_PF2B_EFFECT=0`` no later call reads the environment again; with the
    switch off nothing is registered (that silence is the named, explicit choice). The owners switch is read here, once.
    A test reset (:func:`reset_for_tests`) stands for a fresh process."""
    if _STATE["armed"]:
        return
    _STATE["armed"] = True
    if not enabled():
        return
    try:
        _STATE["owners_off"] = not owners_on()
        _reg()
        fe.add_collector(_collect)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the pass
        pass


def _collect() -> None:
    """FEATURE-EFFECT collector (side thread every ``collect_s`` / inline close): books the boot marker ONCE per process
    (review B-2), so the first window closes the Episodesummen-Zeile even without episodes; afterwards a no-op -- the episodes
    themselves are booked by :func:`note_price`. Never raises."""
    if _STATE["boot_said"]:
        return
    try:
        if not fe.on():
            return
        _reg()
        _STATE["boot_said"] = True
        fe.count(NAME, "boot_status")
    except Exception:  # noqa: BLE001 -- an instrument never breaks the close
        pass


def note_price(tokens: int, tok_s: float, soll: float) -> None:
    """One priced episode (called from the worker thread of formhp_prompt_split)."""
    if not enabled():
        return
    try:
        _reg()
        _arm()
        if not _STATE["said"]:
            _STATE["said"] = True
            logger.info("%s", on_line())
        name, _ = class_of(int(tokens))
        fe.observe(NAME, float(tok_s), key="tok_s:" + name)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
