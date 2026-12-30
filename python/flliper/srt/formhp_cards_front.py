# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARDS, the end of the HTTP process: ``GET /cards`` and ``POST /cards {"in": [0, 1, 2, 4]}`` (``formhp_cards`` decides and does it).

The state is read from a small file the server writes whenever something changes, so it is answered at once, in the middle of a long round as well. A question goes to the server's own thread for this and comes back when it is
decided (202: begun), not when it is done.

WHO MAY ASK FOR A CHANGE. Whoever may see the state may not yet take cards away: that takes the word in the file ``FLLIPER_CARDS_KEY_FILE`` names (one line, read anew each time), sent as ``X-Cards-Key``. Without such a file nobody can, from this
machine as little as from elsewhere: a proxy here passes on what comes from outside, and that looks like this machine. The server's admin key has no part in this."""
from __future__ import annotations

import hmac
import json
import os
import threading
import time
from typing import Any, Dict, Mapping, Tuple

KEY_ENV, HEADER = "FLLIPER_CARDS_KEY_FILE", "x-cards-key"
#: s a question may take: the cards are asked what is free on them
ASK_S = 30.0
_BORN = time.time()
_ASK: Dict[str, Any] = {"orders": None}
_LOCK = threading.Lock()


def _directory() -> str:
    from flliper.srt.formhp_card_orders import directory

    return directory()


def state() -> Tuple[int, Dict[str, Any]]:
    """404 = no card of this server can leave, or not yet: "why" says which."""
    from flliper.srt.formhp_cards import state_path

    path = state_path(_directory())
    try:
        if os.stat(path).st_mtime < _BORN:                   # (an earlier server's)
            raise FileNotFoundError(path)
        with open(path) as f:
            got = json.load(f)
        return (200 if "cards" in got else 404), got
    except (OSError, ValueError):
        return 404, {"why": "no card of this server can be taken out while it runs, or it is still starting"}


def allowed(headers: Mapping[str, str]) -> str:
    """"" = he may; else why not."""
    path = os.environ.get(KEY_ENV, "").strip()
    try:
        with open(path) as f:
            key = f.read().strip()
    except OSError:
        key = ""
    if not key:
        return f"no key is set for changing cards ({KEY_ENV}): nobody can, from this machine either"
    word = str(headers.get(HEADER) or "").strip()
    return "" if hmac.compare_digest(word.encode(), key.encode()) else f"the key for changing cards ({HEADER}) is missing or wrong"


def ask(body: Any) -> Tuple[int, Dict[str, Any]]:
    """One question at a time; comes back when it is decided."""
    from flliper.srt.formhp_card_orders import Orders
    from flliper.srt.formhp_cards import asks_path

    code, now = state()
    if code != 200:
        return code, now
    if not isinstance(body, dict) or "in" not in body:
        return 400, {"why": 'the cards that are to be in: {"in": [0, 1, 2]}'}
    with _LOCK:
        if _ASK["orders"] is None:
            _ASK["orders"] = Orders({0: asks_path(_directory())})
        a = _ASK["orders"].all((0,), "want", ASK_S, seats=body["in"])[0]
    if not a["ok"]:
        return 503, {"why": f"the server has not answered: {a['why']}"}
    got = dict(a["got"])
    return int(got.pop("code")), got
