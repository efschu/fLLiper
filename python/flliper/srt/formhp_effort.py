"""The reasoning effort a
chat request SENT and the one the model was GIVEN (the Mistral tokenizer maps a value outside the model's set to the nearest allowed one,
utils/hf_transformers/mistral_utils.py; a request without one renders with the model's default) -- per request in its FORMHP-REQ-DONE line
(``effort=<sent>-><given>``, sent ``-`` = none sent) and counted per given level for /v1/loads (``effort_counts``: low / high / max ...,
``missing`` = no effort sent; ``effort_pairs`` = sent -> given). Observation only: nothing about the request changes. The tokenizer
process's state (the chat layer, the tokenizer manager and the HTTP server share it)."""
from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple

_TLS = threading.local()
_LOCK = threading.Lock()
COUNTS: Dict[str, int] = {}
PAIRS: Dict[str, int] = {}


def _norm(v) -> str:
    return "-" if v is None else str(getattr(v, "value", v)).strip().lower() or "-"


def note(sent, given) -> None:
    """The chat template's call (mistral_utils._safe_apply_chat_template, the request's thread): what was sent, what was given."""
    _TLS.last = (_norm(sent), _norm(given))


def take() -> Optional[Tuple[str, str]]:
    """The chat layer, right after its template ran: this request's (sent, given) -- None for a template that never noted one."""
    v = getattr(_TLS, "last", None)
    _TLS.last = None
    return v


def count(effort: Optional[Tuple[str, str]]) -> None:
    """A finished chat request: counted under its given level, or ``missing`` when it sent none (it got the model's default)."""
    if effort is None:
        return
    sent, given = effort
    key = "missing" if sent == "-" else given
    with _LOCK:
        COUNTS[key] = COUNTS.get(key, 0) + 1
        pk = f"{sent}->{given}"
        PAIRS[pk] = PAIRS.get(pk, 0) + 1


def field(effort: Optional[Tuple[str, str]]) -> str:
    """The FORMHP-REQ-DONE field ("" without an effort: a completions request)."""
    return "" if effort is None else f"effort={effort[0]}->{effort[1]}"


def snapshot() -> Dict[str, Dict[str, int]]:
    with _LOCK:
        return {"effort_counts": dict(COUNTS), "effort_pairs": dict(PAIRS)}
