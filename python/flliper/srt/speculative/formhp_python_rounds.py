# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PYROUNDS (nemochonk-1224): which of a request's decode rounds ran outside the C++ round engine, and what it was.

A round runs in Python because of something ONE of its requests brings (a penalty, a processor of its own, log probabilities, a grammar the recorded kernel cannot take) or because of the round
itself (a recording still being made, a batch size without one). Until now the log named the reason once and then every 64th time, never the field or the request, and a request's own last line said
nothing.

* ``FORMHP-CXXLOOP DEFECT python_round ... what=<field or class or value> rid=<request that brought it>[+n]``
* ``FORMHP-REQ-DONE ... python_rounds=1343/1360 why=penalty``: rounds in Python of all its rounds, and the reason most of them had. ``why=batch_peer``: another request of the same rounds brought it.

Cost: nothing in a round the engine runs. A round that runs in Python counts one dictionary step a request; the texts are made when a line is printed. Names, values and numbers only: no content of a
request, of a logit bias never the tokens."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PEER = "batch_peer"
_ATTR = "_python_rounds"
#: the tensors of the batch a penalty shows up as (sampling_batch_info), and what they are made of
PENALTY_FIELDS = ("acc_additive_penalties", "acc_scaling_penalties", "logit_bias")


def penalties(req: Any) -> List[str]:
    """What steers this request's answer away from tokens, by name; a value that does nothing is none."""
    sp = getattr(req, "sampling_params", None)

    def val(name: str, none: float) -> float:
        v = getattr(sp, name, None)
        return none if v is None else float(v)

    out = [n for n, none in (("repetition", 1.0), ("frequency", 0.0), ("presence", 0.0)) if val(f"{n}_penalty", none) != none]
    if val("min_new_tokens", 0.0) > 0:
        out.append("min_new_tokens")
    bias = getattr(sp, "logit_bias", None)
    if isinstance(bias, dict) and any(bias.values()):
        out.append("logit_bias")
    return out


#: reason -> does this request bring it? A reason that is not here belongs to the round, not to one of its requests
_BRINGS: Dict[str, Callable[[Any], bool]] = {
    "penalty": lambda r: bool(penalties(r)),
    "logit_processor": lambda r: getattr(r, "custom_logit_processor", None) is not None,
    "logprob": lambda r: bool(getattr(r, "return_logprob", False)),
    "hidden": lambda r: bool(getattr(r, "return_hidden_states", False)),
    "sampling_seed": lambda r: getattr(getattr(r, "sampling_params", None), "sampling_seed", None) is not None,
    "grammar": lambda r: getattr(r, "grammar", None) is not None,
}


def _rule(why: str) -> Optional[Callable[[Any], bool]]:
    return _BRINGS.get(why) or (_BRINGS["grammar"] if why.startswith("grammar") else None)


def _bringers(why: str, reqs: Sequence[Any]) -> Optional[List[bool]]:
    """One flag a request, or None where the reason is the round's own (also when no request can be made out)."""
    rule = _rule(why)
    if rule is None:
        return None
    flags = [bool(rule(r)) for r in reqs]
    return flags if any(flags) else None


def note(why: str, batch: Any) -> None:
    """A decode round of ``batch`` runs in Python because of ``why``."""
    reqs = getattr(batch, "reqs", None) or ()
    flags = _bringers(why, reqs)
    for i, r in enumerate(reqs):
        d = r.__dict__.get(_ATTR)
        if d is None:
            d = r.__dict__[_ATTR] = {}
        w = why if flags is None or flags[i] else PEER
        d[w] = d.get(w, 0) + 1


def text(req: Any) -> Optional[str]:
    """``1343/1360 why=penalty`` of a finished request, None = every round ran in the engine. The round that was under way when the answer ended is noted at its start and counted by nobody
    (935/934 at the Nano, 24.12.): never more than there were."""
    d = getattr(req, "__dict__", {}).get(_ATTR)
    if not d:
        return None
    n, of = sum(d.values()), int(getattr(req, "spec_verify_ct", 0) or 0)
    return f"{min(n, of) if of else n}/{of} why={max(sorted(d), key=d.get)}"


def what(why: str, batch: Any, worker: Any = None, grammar: Any = None) -> Tuple[str, str]:
    """(what it is, whose it is) for the DEFECT line."""
    reqs = getattr(batch, "reqs", None) or ()
    si = getattr(batch, "sampling_info", None)
    flags = _bringers(why, reqs)
    mine = [r for r, f in zip(reqs, flags or ()) if f]
    rid = f"{getattr(mine[0], 'rid', '-')}" + (f"+{len(mine) - 1}" if len(mine) > 1 else "") if mine else "-"
    if why == "penalty":
        fields = [a for a in PENALTY_FIELDS if getattr(si, a, None) is not None]
        kinds = sorted({k for r in mine for k in penalties(r)})
        return ",".join(fields or ["-"]) + (f"({','.join(kinds)})" if kinds else ""), rid
    if why == "logit_processor":
        procs = getattr(si, "custom_logit_processor", None) or {}
        return ",".join(sorted({type(p[0] if isinstance(p, tuple) else p).__name__ for p in procs.values()})) or "-", rid
    if why.startswith("grammar"):
        g = grammar if grammar is not None else (getattr(mine[0], "grammar", None) if mine else None)
        return type(g).__name__ if g is not None else "-", rid
    if why == "topk":
        return str(getattr(worker, "topk", "-")), rid
    if why == "bs":
        return str(len(reqs)), rid
    return "-", rid
