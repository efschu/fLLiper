# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PEER-LINK (FLLIPER_FORMHP_PEER_LINK_PROBE, read at the start): the link of every partner card behind the second driver is measured at the start, not taken from the profile.

WHY. The profile says ``link=3.3`` for a card and gives one price for a partner on a slow link. That card's slot came up with two lanes for days (1.65 GB/s) and with four after the machine had been off
(3.30 GB/s): price and share of the experts were those of the other width, and the next restart may turn it round again.

WHAT. Before the first rank starts, one card after the other: 32 MiB of pinned host RAM to the card and back, five times (formhp_v100_container/link_probe.py, about half a second a card), in the namespace of
the card's own rank. The rate goes into ``FLLIPER_FORMHP_PEER_LINKS`` (``<PCI address>=<GB/s>,..``), which every rank inherits alike; ``formhp_topology.peer_cards_from_env`` puts it over the profile's
``link=``, ``formhp_class_cost`` takes the class price at that rate. A card that cannot be measured keeps the profile's numbers, by name; nothing here ends a start.

The SLOWER of the two directions counts: a partner card gets its rows over the one and sends its partial sums over the other."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from typing import Callable, Dict, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

MARK = "FORMHP-PEER-LINK"
ENV_PROBE = "FLLIPER_FORMHP_PEER_LINK_PROBE"
ENV_LINKS = "FLLIPER_FORMHP_PEER_LINKS"
#: seconds a card may take (its context, 2 x 6 copies of 32 MiB: half a second at two lanes); a rate outside of these GB/s is no link
TIMEOUT_S, LEAST, MOST = 20.0, 0.1, 130.0

Runner = Callable[[Sequence[str], Mapping[str, str]], str]


def probe_on(environ: Optional[Mapping[str, str]] = None) -> bool:
    """``FLLIPER_FORMHP_PEER_LINK_PROBE`` (default 1): 0 = the profile's ``link=`` and class prices as written."""
    e = os.environ if environ is None else environ
    return str(e.get(ENV_PROBE, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _run(argv: Sequence[str], env: Mapping[str, str]) -> str:
    p = subprocess.run(list(argv), capture_output=True, text=True, timeout=TIMEOUT_S, env=dict(env), stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode}: {(p.stderr or p.stdout).strip()[-240:]}")
    return p.stdout


def probe_path() -> str:
    from flliper.srt.entrypoints.foreign_rank import _tree_container_dir

    return os.path.join(_tree_container_dir(), "link_probe.py")


def measure_card(spec, runner: Optional[Runner] = None, environ: Optional[Mapping[str, str]] = None) -> Dict[str, object]:
    """One card, in the namespace and with the interpreter of its rank ``spec`` (bound: foreign_rank_cards.bind). -> the probe's own numbers; raises when they are none."""
    from flliper.srt.entrypoints.foreign_rank import child_env

    e = child_env(spec, dict(os.environ if environ is None else environ))      # what the rank itself will get
    e.pop("FLLIPER_V100_TMS_SO", None)                      # (the wrapper would preload the stage graphs' hook)
    if not e.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("the spec names no card of its own (CUDA_VISIBLE_DEVICES)")
    out = (runner or _run)(([spec.wrapper] if spec.wrapper else []) + [spec.python, "-I", probe_path(), spec.bdf], e)
    got = json.loads(out.strip().splitlines()[-1])
    if not all(LEAST <= float(got[k]) <= MOST for k in ("to_gbs", "back_gbs")):
        raise RuntimeError(f"no rate of a link: {got}")
    return got


def measure(specs: Mapping[int, object], environ: Optional[Dict[str, str]] = None, runner: Optional[Runner] = None) -> Dict[str, float]:
    """Every card of ``specs`` ({rank: bound spec}), one after the other (two V100 on one supply never start up together). Writes :data:`ENV_LINKS` into ``environ`` for the ranks. -> {PCI address: GB/s}"""
    e = os.environ if environ is None else environ
    e.pop(ENV_LINKS, None)                                      # a rate of another start says nothing about this one
    if not specs:
        return {}
    if not probe_on(e):
        logger.info("%s off (%s=0): %d partner card(s) behind the second driver keep the profile's link rate and price", MARK, ENV_PROBE, len(specs))
        return {}
    out: Dict[str, float] = {}
    for rank in sorted(specs):
        spec, t0 = specs[rank], time.monotonic()
        try:
            got = measure_card(spec, runner, e)
        except Exception as exc:  # noqa: BLE001 -- an instrument: the start goes on with the profile's numbers
            logger.warning("%s rank %d %s NOT measured (%s: %s): the profile's link rate and price stand", MARK, rank, spec.bdf or "?", type(exc).__name__, str(exc)[:300])
            continue
        out[spec.bdf] = min(float(got["to_gbs"]), float(got["back_gbs"]))
        logger.info("%s rank %d %s: %.2f GB/s to the card, %.2f back%s, in %.0f ms -- this rate stands over the profile's link=", MARK, rank, spec.bdf, float(got["to_gbs"]), float(got["back_gbs"]),
                    f" (x{got['width']} at {got['gts']:g} GT/s)" if got.get("width") else "", (time.monotonic() - t0) * 1e3)
    if out:
        e[ENV_LINKS] = ",".join(f"{b}={g:g}" for b, g in sorted(out.items()))
    return out


def parse_links(text: str) -> Dict[str, float]:
    """``<PCI address>=<GB/s>,..`` -> {address: rate}; an entry that is none is named and left out."""
    out: Dict[str, float] = {}
    for part in (p.strip() for p in str(text or "").split(",") if p.strip()):
        try:
            bdf, rate = part.split("=", 1)
            if not LEAST <= float(rate) <= MOST:
                raise ValueError("no rate of a link")
            out[bdf.strip().lower()] = float(rate)
        except ValueError as exc:
            logger.warning("%s %s: %r left out (%s)", MARK, ENV_LINKS, part, exc)
    return out
