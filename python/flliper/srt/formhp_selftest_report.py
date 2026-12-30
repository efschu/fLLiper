# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the boot's last word on its self-tests -- how many ways a failed one turned off, and which; also when it is none.


A kernel or a path that fails its boot self-test is turned off, and the server runs on the way before it: about forty places in this tree, each with its own switch. Each says so once, in the
middle of some thousand boot lines. This tally reads those records while they are logged -- a handler on the tree's logger, as ``pdflip.rankstats.ErrorTally`` counts errors -- so a self-test
written tomorrow is counted without an entry here. It decides nothing. What it takes for "the way NAME is off" (NAME = the capitals the message starts with):

  * NAME ... SELFTEST FAIL[ED] / self-test FAILED ...        at any level (some of the places say it at INFO)
  * a WARNING or ERROR that speaks of a self-test and of OFF, "is off" or a MISMATCH

  BOOT-SELFTESTS off=0 names=- passed=31                      every rank before it serves; the host once more at the boot's end, beside FORMHP-CXXWARM BOOT OK
  BOOT-SELFTESTS off=1 names=ML5-INDEX-PERSIST passed=30 | ML5-INDEX-PERSIST: <its message>      (ERROR)

A way that goes off later (a recording whose check fails under load) writes the line again: the last line of a rank is its state. A key (``key=...``) that fails and passes afterwards is no
finding. ``passed=0`` says the tally is blind, not that all is well."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "BOOT-SELFTESTS"
#: characters of each finding's message in the line
REASON_CHARS = 200

_WORD = re.compile(r"(?i)self-?test")
_FAIL = re.compile(r"(?i:self-?test)\b.{0,60}?\bFAIL(?:ED)?\b", re.S)
_OFF = re.compile(r"\bOFF\b|\bis off\b|\bMISMATCH\b")
_PASS = re.compile(r"(?i:self-?test)\b.{0,30}?\b(?:OK|ok|PASS(?:ED)?)\b", re.S)
_KEY = re.compile(r"\bkey=(\S+)")
_CAPS = re.compile(r"[A-Z0-9#][A-Z0-9#_./+-]*")


def name_of(msg: str, fallback: str = "?") -> str:
    """The way a self-test message names: the words in capitals it starts with, up to the self-test word."""
    out = []
    for tok in msg.split()[:5]:
        tok = tok.strip(":,;()[]")
        m = _WORD.search(tok)
        if m is not None:
            head = tok[: m.start()].rstrip("-_")
            if head and _CAPS.fullmatch(head):
                out.append(head)
            break
        if tok in ("OFF", "ON", "FAIL", "FAILED", "MISMATCH", "FALLBACK") or not _CAPS.fullmatch(tok):
            break
        out.append(tok)
    return " ".join(out) or fallback


def verdict(msg: str, level: int = logging.INFO) -> Optional[bool]:
    """False = this message turns a way off, True = a self-test passed, None = neither."""
    if _WORD.search(msg) is None:
        return None
    if _FAIL.search(msg) is not None or (level >= logging.WARNING and _OFF.search(msg) is not None):
        return False
    return True if _PASS.search(msg) is not None else None


class SelfTestTally(logging.Handler):
    """The self-test records of this process. Until the rank serves it looks at INFO records too; afterwards at WARNING and above only (:func:`say` raises its level), so the serving path's
    lines never reach it."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.off: Dict[Tuple[str, str], str] = {}
        self.passed: set = set()
        self.said = False

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.name == __name__:
                return
            msg = record.getMessage()
            v = verdict(msg, record.levelno)
            if v is None:
                return
            key = _KEY.search(msg)
            who = (name_of(msg, record.name.rsplit(".", 1)[-1]), key[1].rstrip(":,;)") if key else "")
            if v:
                self.passed.add(who[0])
                if who[1]:
                    self.off.pop(who, None)
                return
            new = who[0] not in {n for n, _ in self.off}
            self.off.setdefault(who, " ".join(msg.split())[:REASON_CHARS])
            if new and self.said:
                _write(self.snapshot())
        except Exception:  # noqa: BLE001 -- a tally never breaks logging
            pass

    def snapshot(self) -> Dict[str, Any]:
        off: Dict[str, str] = {}
        for (name, _key), why in list(self.off.items()):
            off.setdefault(name, why)
        return {"off": off, "passed": len(self.passed - set(off))}


def install(logger_name: str = "flliper") -> SelfTestTally:
    """One tally a process, on the tree's logger (idempotent). Before the model loads."""
    lg = logging.getLogger(logger_name)
    for h in lg.handlers:
        if isinstance(h, SelfTestTally):
            return h
    h = SelfTestTally()
    lg.addHandler(h)
    return h


def _tally(logger_name: str = "flliper") -> Optional[SelfTestTally]:
    return next((h for h in logging.getLogger(logger_name).handlers if isinstance(h, SelfTestTally)), None)


def snapshot(logger_name: str = "flliper") -> Optional[Dict[str, Any]]:
    """{"off": {name: message}, "passed": n} of this process, None without a tally."""
    t = _tally(logger_name)
    return None if t is None else t.snapshot()


def line(snap: Optional[Dict[str, Any]]) -> str:
    """The one line. ``None`` (no tally reached the caller) is named as such, never as a zero."""
    if not isinstance(snap, dict) or not isinstance(snap.get("off"), dict):
        return f"{MARK} off=? names=? passed=? -- no tally of this rank's self-tests (formhp_selftest_report.install has not run there)"
    off = snap["off"]
    return (f"{MARK} off={len(off)} names={','.join(n.replace(' ', '_') for n in off) or '-'} passed={int(snap.get('passed', 0) or 0)}"
            + "".join(f" | {n}: {w}" for n, w in off.items()))


def _write(snap: Optional[Dict[str, Any]]) -> None:
    (logger.info if isinstance(snap, dict) and not snap.get("off") else logger.error)("%s", line(snap))


def say(logger_name: str = "flliper") -> None:
    """This rank's line, before it serves; from here on the tally looks at WARNING and above only, and a new finding writes the line again."""
    t = _tally(logger_name)
    _write(None if t is None else t.snapshot())
    if t is not None:
        t.said = True
        t.setLevel(logging.WARNING)


def say_of(status: Optional[Dict[str, Any]]) -> None:
    """The boot's end, in the process that decides it: the host's line out of the status it gave (``formhp_cxxwarm.status`` carries :func:`snapshot`)."""
    _write((status or {}).get("selftests"))


__all__ = ["MARK", "SelfTestTally", "install", "line", "name_of", "say", "say_of", "snapshot", "verdict"]
