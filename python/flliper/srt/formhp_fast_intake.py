# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): is the short way of a request from the chat handler
to the scheduler on?

``FLLIPER_FORMHP_FAST_INTAKE`` (default 1). On: a conversation's ids travel as one ``array('q')`` (serving_chat, the image processor of Mistral Large 5, the tokenizer
manager, the scheduler's padding), a tool's schema is checked once, the messages are not copied for nobody. ``0``: every one of these steps runs the code it had
before -- lists of Python ints, the second copy in the image packet, the check on every request.

Two processes ask: the front and the scheduler. The runtime switch file reaches the ranks' environment by a poll thread the front does not run
(formhp_pf2b_switches), so the file is looked at here, at most once a second and read only when it changed: ``{"FLLIPER_FORMHP_FAST_INTAKE": "0"}`` holds from the next
request on, without a restart; a file that does not name it leaves the boot's value. One log line a process says which way runs, and each change.

qwen-1224: ``FLLIPER_FORMHP_FRONT_QUICK`` (default 1, :func:`quick`), the same file, the front alone: a long new piece's parts are encoded beside each other in threads of our own (pdflip.front_tokens; 0 = as one batch,
which waits for the library's workers), and the text of a conversation whose ids go on as they are is not made (serving_chat; 0 = made on every turn, read by nobody). The ids are the same either way."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_FAST_INTAKE"
MARK = "FORMHP-FAST-INTAKE"
LOOK_S = 1.0
QUICK = "FLLIPER_FORMHP_FRONT_QUICK"
_ST: Dict[str, Any] = {"t": None, "sig": None, "file": None, "quick": None, "said": None, "said_quick": None}


def _from_file(key: str = "file") -> Optional[str]:
    """The switch file's word, None = it has none for this switch (``key``: "file" = this module's first switch, "quick" = the second)."""
    now = time.monotonic()
    if _ST["t"] is not None and now - _ST["t"] < LOOK_S:
        return _ST[key]
    _ST["t"] = now
    from flliper.srt import formhp_pf2b_switches as sw

    p = sw.path()
    try:
        st = os.stat(p) if p else None
    except OSError:
        st = None
    sig = None if st is None else (st.st_mtime_ns, st.st_size)
    if sig != _ST["sig"]:
        _ST["sig"] = sig
        if sig is None:
            _ST["file"] = _ST["quick"] = None
        else:
            try:
                with open(p, encoding="utf-8") as f:
                    obj = json.load(f)
                v, q = obj.get(ENV), obj.get(QUICK)
                _ST["file"], _ST["quick"] = None if v is None else str(v), None if q is None else str(q)
            except (OSError, ValueError, AttributeError):      # caught half written: what was known holds until it changes again
                pass
    return _ST[key]


def on() -> bool:
    v = _from_file()
    src = "switch file"
    if v is None:
        v, src = os.environ.get(ENV, "1"), "boot"
    yes = v.strip().lower() not in ("0", "off", "false", "no")
    if yes is not _ST["said"]:
        _ST["said"] = yes
        logger.info("%s %s (%s): %s", MARK, "on" if yes else "OFF", src,
                    "a conversation's ids travel as one array, a tool's schema is checked once" if yes else
                    "every step as before -- ids as lists of Python ints, each tool's schema checked on every request")
    return yes


def quick() -> bool:
    """qwen-1224: the two short cuts of the front (the module's text). Asked at every request and at every new piece."""
    v = _from_file("quick")
    src = "switch file"
    if v is None:
        v, src = os.environ.get(QUICK, "1"), "boot"
    yes = v.strip().lower() not in ("0", "off", "false", "no")
    if yes is not _ST["said_quick"]:
        _ST["said_quick"] = yes
        logger.info("FORMHP-FRONT-QUICK %s (%s): %s", "on" if yes else "OFF", src, "a long new piece is encoded in threads of our own, ids that go on make no text" if yes else
                    "a long new piece goes to the library as one batch, every conversation's text is made")
    return yes


def reset_for_tests() -> None:
    _ST.update(t=None, sig=None, file=None, quick=None, said=None, said_quick=None)
