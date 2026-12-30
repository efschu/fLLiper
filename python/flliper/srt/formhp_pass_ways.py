# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PASS-WAYS (qwen-1226): the switches that change what a prompt pass holds of the host card -- and no pass is priced by what one took another way.

WHY. A pass is priced by what the last passes of this server took (formhp_chunk_need, FORMHP-TOOK-PRICE, FORMHP-CHUNK-SHORT), and the price of the last start is handed to the next. Several switches of the running server
bring back a way that holds more: the recurrent layers' chain in front of the prompt kernels keeps some ten tensors of a row's width where those keep three. On 5ef74690f2 nine such switches were turned in the running server;
the next pass of 15 936 rows was priced at the 3 938 MiB the prompt kernels had taken, 4 877 MiB were there, and the chain asked for 188 MiB more than was left (``chunk_fwd_o``): the server ended.

WHAT HOLDS NOW. What was measured belongs to the ways it ran. At the first decision behind a turn it is put away, and

* ways that ran before in this server: priced by what passes took then;
* fewer of the dearer ways than before: priced by the last ones, which held more;
* ways nobody ran yet: as a start that has only the last start's price -- the last one times :data:`DEAR`, nothing known about narrow passes, and the gigabyte of the plan line stays free (no FORMHP-SOFT-LINE) up to the widest
  pass that was measured since. The first pass that says its whole need takes over (formhp_chunk_need).

Turned back, everything stands where it stood. Nothing of a turned way is written down for the next start, and a START with other ways than its model's own keeps its figures under a name of its own (:func:`suffix`).

WHAT IS IN THE TABLE. Only ways that hold more by the megabyte a thousand rows, or for the whole pass; a switch that is not here holds the same or less, or is priced from its own figures (the keys' and values' staging, the
loaded experts' ring, a model's formhp_pass_price).

Fremdprojekte: none; vLLM and SGLang profile one way at the start and have no switch that turns it in the running server."""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PASS-WAYS"
#: the first price of ways nobody ran yet, against the last one's (the pass that ended the server needed 1.25 times its price or more)
DEAR = 1.6
_PRE = "FLLIPER_FORMHP_"


def _off(v: str) -> bool:
    return v.strip().lower() in ("0", "off", "false", "no")


def _above(n: int) -> Callable[[str], bool]:
    return lambda v: v.strip().isdigit() and int(v) > n


def _wide(v: str) -> bool:
    """FORMHP-COLLECT-WINDOW: 1 = every pass, above 1 = the passes of up to so many rows. The landing areas of a narrow one are small."""
    return v.strip() == "1" or _above(4096)(v)


#: switch -> (does this value hold more, what it holds)
WAYS: Dict[str, Tuple[Callable[[str], bool], str]] = {
    _PRE + "GDN_PROMPT": (_off, "the recurrent layers' chain: some 160 to 200 KiB a row of its range instead of about 60"),
    _PRE + "HC_PROMPT": (_off, "the hyper-connections one kernel behind the other, their sums between them"),
    _PRE + "HC_DOWN": (_off, "the mixed rows between the hyper-connections and the mixer's product"),
    _PRE + "QSA_PROMPT": (_off, "the attention's kernel of before with its workspace, no rows in place"),
    _PRE + "DRAFT_TAIL": (_off, "the features of all rows for the draft, for the whole pass: 30 KiB a row"),
    _PRE + "PF_OVERLAP": (_off, "one range instead of two or three: every layer's own tensors for all rows at once"),
    _PRE + "PF_OVERLAP_RANGES": (_above(0), "another number of ranges than the pass's width asks for"),
    _PRE + "KVS_ROLL": (_off, "every range stages the cells its rows name"),
    _PRE + "COLLECT_WINDOW": (_wide, "a landing area for every row and partner: 5 KiB a row each"),
    _PRE + "COLLECT_LEAD": (_above(1), "the request rows of more windows: 5 KiB a row each"),
}


def heavier(env: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The switches of the table that stand where a pass holds more, as ``NAME=value``."""
    env = os.environ if env is None else env
    return tuple(sorted(f"{n[len(_PRE):]}={str(env.get(n)).strip()}" for n, (more, _what) in WAYS.items() if env.get(n) is not None and more(str(env.get(n)))))


def suffix(model_dir: Any, env: Optional[Mapping[str, str]] = None) -> str:
    """For the name a start's figures are kept under: "" = its ways are the model's own (formhp_model_switches), else the others. Never raises."""
    try:
        from flliper.srt import formhp_model_switches as ms

        own = heavier(ms.DEFAULTS.get(ms.family_of(model_dir) or "", {}))
        more = [w for w in heavier(env) if w not in own]
        return "/ways:" + ",".join(more) if more else ""
    except Exception as exc:  # noqa: BLE001 -- the figures are a help
        logger.warning("%s: the start's ways could not be named (%s: %s)", MARK, type(exc).__name__, exc)
        return ""
