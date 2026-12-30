# SPDX-License-Identifier: Apache-2.0
"""FORMHP-REGISTERED (p2p-rest-1228): how much memory this card's driver has registered, how much comes, how much it takes. A refusal is an error.

WHY. What a card copies from by itself, rows in host memory as well as another card's BAR1, has to be registered with its driver, and the driver takes only so much. Whoever asks last goes without: in start 58 of
DeepSeek-V4.1 (28.12.) the 5090 had mapped both V100s' arenas besides the 3080s', and for 22.5 of 81.8 GiB of the experts in RAM there was no room left; every copy of those went through a buffer of the driver, and the first
prompt stood still. The log said so in eleven warnings a minute later, and nobody had added up beforehand.

    FORMHP-REGISTERED RTX 5090 (rank 0): 38.2 GiB so far (other cards' memory 35.5, rings and boards 1.3, CUDA's own blocks 1.4), now the experts in RAM with 81.8: 120.0 of 125.7 GiB, 5.7 are left
    FORMHP-REGISTERED ERROR RTX 5090 (rank 0): the experts in RAM: 2.07 GiB refused (CUDA error 2) with 124.9 GiB registered: <what follows from it>

HOW MUCH IS REGISTERED nobody keeps a book of, two dozen places register something: the process's own map is read, and CUDA is asked of every mapping whether it knows it as page-locked (the question
``formhp_pin_lock`` asks). HOW MUCH THE DRIVER TAKES is written nowhere; it goes with the host's RAM. On a host with 125.7 GiB driver 595 (a 5090, two 3080s) refused at 123 to 126 GiB, driver 580 (a V100) at 87, whatever the
memory was. So: all of the RAM, and seven tenths for a card its last driver no longer supports. A refusal says better; ``FLLIPER_FORMHP_REGISTER_LIMIT_GIB`` says it for good."""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)
MARK, ENV_LIMIT = "FORMHP-REGISTERED", "FLLIPER_FORMHP_REGISTER_LIMIT_GIB"
GIB = float(1 << 30)
#: a mapping is asked at every STEP, one that is larger at MOST places
STEP, MOST, SMALL = 2 << 20, 4096, 64 << 10
_MAPPING = re.compile(rb"^([0-9a-f]+)-([0-9a-f]+) .w.. [0-9a-f]+ \S+ \d+ *([^\n]*)$", re.M)
#: what a mapping's name says about it, the first that fits
KINDS: Tuple[Tuple[bytes, str], ...] = ((b"/resource", "other cards' memory"), (b"memfd:formhp-peercold", "the experts in RAM"), (b"/dev/shm/", "rings and boards"), (b"/dev/zero", "CUDA's own blocks"),
                                        (b"memfd:", "other shared memory"), (b"", "private memory"))
_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {"took": None, "refused": []}


def look(maps: Optional[bytes] = None, known: Optional[Callable[[int], bool]] = None) -> Dict[str, int]:
    """{kind: bytes} this process has registered now. Some ms."""
    if known is None:
        from flliper.srt.formhp_pin_lock import _cuda_up, pinned_by_cuda

        if not _cuda_up():
            return {}
        known = pinned_by_cuda
    if maps is None:
        with open("/proc/self/maps", "rb") as fh:
            maps = fh.read()
    out: Dict[str, int] = {}
    for m in _MAPPING.finditer(maps):
        a, b, name = int(m[1], 16), int(m[2], 16), m[3]
        if b - a < SMALL:
            continue
        step = max(STEP, -(-(b - a) // MOST // STEP) * STEP)
        n = sum(min(step, b - p) for p in range(a, b, step) if known(p))
        if n:
            kind = next(k for part, k in KINDS if part in name)
            out[kind] = out.get(kind, 0) + n
    return out


def _ram() -> int:
    with open("/proc/meminfo") as fh:
        return int(next(ln for ln in fh if ln.startswith("MemTotal:")).split()[1]) << 10


def _said() -> float:
    try:
        return float(os.environ.get(ENV_LIMIT, "") or 0)
    except ValueError:
        return 0.0


def limit() -> int:
    """Bytes the driver of this process's card registers, as far as anybody knows."""
    said = _said()
    if said > 0:
        return int(said * GIB)
    import torch

    old = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8
    most = int(_ram() * (0.7 if old else 1.0))
    return most if _STATE["took"] is None else min(most, _STATE["took"])


def _who() -> str:
    import torch.distributed as dist

    from flliper.srt.formhp_way_guard import card_name

    return f"{card_name()} (rank {dist.get_rank() if dist.is_available() and dist.is_initialized() else 0})"


def _kinds(have: Dict[str, int]) -> str:
    some = [f"{k} {n / GIB:.1f}" for k, n in sorted(have.items(), key=lambda kn: -kn[1]) if n >= GIB / 20]
    return f" ({', '.join(some)})" if some else ""


def before(what: str, nbytes: int) -> bool:
    """In front of a large registration, in one line: what this card has, what comes, what its driver takes. -> does it all fit? Never raises."""
    try:
        have, most = look(), limit()
        total = sum(have.values()) + int(nbytes)
        text = f"{_who()}: {sum(have.values()) / GIB:.1f} GiB so far{_kinds(have)}, now {what} with {nbytes / GIB:.1f}: {total / GIB:.1f} of {most / GIB:.1f} GiB"
        if total > most:
            logger.error("%s ERROR %s: %.1f more than the driver takes, whoever asks last goes without", MARK, text, (total - most) / GIB)
        else:
            logger.info("%s %s, %.1f are left", MARK, text, (most - total) / GIB)
        return total <= most
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s not reckoned: %s: %s", MARK, type(exc).__name__, exc)
        return True


#: how far below the host's RAM a driver has refused already, as a part of it: at 122.4 to 124.9 of 125.7 GiB. What is planned for later is planned below that, unless :data:`ENV_LIMIT` says the limit
UNSURE = 0.03


def to_come() -> Dict[str, int]:
    """{what: bytes} of page-locked memory that is not there yet and grows while the server runs, at most: the K/V in host RAM up to the whole context, the states of all the seats. Whoever registers the
    largest piece of all leaves it to them: what they are refused is a conversation that finds no place, and the driver's last bytes are the next copy buffer's of a few MiB."""
    import sys

    out: Dict[str, int] = {}
    for mod, fn, what in (("flliper.srt.formhp_hostkv", "bytes_to_come", "the K/V in host RAM"), ("flliper.srt.formhp_statecache", "anchor_bytes_to_come", "the states in host RAM"),
                          ("flliper.srt.models.deepseek_v41_keep", "bytes_to_come", "the conversations' rows in host RAM"),
                          ("flliper.srt.models.deepseek_v41_server", "prompt_bytes_to_come", "a prompt's copy buffers"),
                          ("flliper.srt.layers.moe.formhp_peer_cold", "places_to_come", "places for rows nobody registered")):
        m = sys.modules.get(mod)
        try:
            n = int(getattr(m, fn)()) if m is not None else 0
        except Exception as exc:  # noqa: BLE001 -- one that cannot say it leaves the others in the sum: without it nothing at all was left to anybody
            logger.error("%s %s: %s cannot say what is still to come (%s.%s: %s: %s), the rest is reckoned without", MARK, _who(), what, mod.rsplit(".", 1)[-1], fn, type(exc).__name__, exc)
            n = 0
        if n > 0:
            out[what] = n
    return out


def leave(least: int, coming: int = 0) -> int:
    """Behind the largest registration: how much of it has to go back, ``least`` at any rate, so that what :func:`to_come` still finds its place; or in front of it, ``coming`` = its bytes. Never raises."""
    try:
        come = to_come()
        if not come:
            return int(least)
        have, most = sum(look().values()) + int(coming), limit()
        plan = most if _said() > 0 else int(most * (1 - UNSURE))
        n = max(int(least), have + sum(come.values()) + int(least) - plan)
        logger.info("%s %s: %.1f GiB with all the experts in RAM, up to %.1f are still to come%s, %.1f are planned with (of %.1f): %.2f GiB of the experts stay out", MARK, _who(), have / GIB,
                    sum(come.values()) / GIB, _kinds(come), plan / GIB, most / GIB, n / GIB)
        return n
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s what is still to come is not reckoned: %s: %s", MARK, type(exc).__name__, exc)
        return int(least)


def beside(what: str, nbytes: int, coming: Mapping[str, int]) -> str:
    """May this card register ``nbytes`` more for something it can do without, so that all it cannot do without still finds its place? ``coming`` = {what: bytes} the caller knows of, :func:`to_come` the rest; reckoned
    against what a driver has taken for certain (:data:`UNSURE`). "" = yes, else why not; said in one line either way."""
    try:
        come = {k: int(n) for k, n in {**coming, **to_come()}.items() if int(n) > 0}
        have, most = look(), limit()
        plan = most if _said() > 0 else int(most * (1 - UNSURE))
        total = sum(have.values()) + int(nbytes) + sum(come.values())
        text = (f"{nbytes / GIB:.1f} GiB beside {sum(have.values()) / GIB:.1f} registered{_kinds(have)} and {sum(come.values()) / GIB:.1f} still to come{_kinds(come)}: {total / GIB:.1f}, "
                f"and {plan / GIB:.1f} are planned with (of {most / GIB:.1f})")
        logger.info("%s %s: %s %s: %s", MARK, _who(), what, "find their place" if total <= plan else "do NOT find their place", text)
        return "" if total <= plan else f"there is no room for them among what the driver registers for this card: {text}"
    except Exception as exc:  # noqa: BLE001 -- nobody knows: then without it
        logger.warning("%s %s not reckoned: %s: %s", MARK, what, type(exc).__name__, exc)
        return f"what this card's driver has registered is not known: {type(exc).__name__}: {exc}"[:200]


def _whose(at: int) -> str:
    """What the mapping an address lies in is, by its name."""
    with open("/proc/self/maps", "rb") as fh:
        for m in _MAPPING.finditer(fh.read()):
            if int(m[1], 16) <= at < int(m[2], 16):
                return next(k for part, k in KINDS if part in m[3])
    return "memory at %#x" % at


def refused(what: Any, nbytes: int, code: int, then: str = "") -> None:
    """The driver did not take it. ``what``: a name, or an address (then its mapping says what it is); ``then`` = what follows from it. Never raises."""
    try:
        now, what = sum(look().values()), _whose(what) if isinstance(what, int) else what
        with _LOCK:
            _STATE["refused"].append((str(what), int(nbytes)))
            if int(code) == 2 and now:                       # (the smallest sum that was too much)
                _STATE["took"] = min(now + int(nbytes), _STATE["took"] or 1 << 62)
        logger.error("%s ERROR %s: %s: %.2f GiB refused (CUDA error %d) with %.1f GiB registered%s", MARK, _who(), what, nbytes / GIB, code, now / GIB, f": {then}" if then else "")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.error("%s ERROR %s: %.2f GiB refused (CUDA error %s)%s (%s: %s)", MARK, what, nbytes / GIB, code, f": {then}" if then else "", type(exc).__name__, exc)


def refused_growth(what: str, nbytes: int, n: int, exc: Any) -> None:
    """Something that grows was refused for the ``n``-th time: the sum it was refused at, the first time and every 256th (it asks again every round)."""
    if (int(n) == 1 or int(n) % 256 == 0) and "OUT_OF_MEMORY" in str(exc).upper().replace(" ", "_"):
        refused(what, nbytes, 2, f"it grows no further for now (n={int(n)})")


def say(when: str) -> List[Tuple[str, int]]:
    """What this card's driver holds, and what it did not take. -> the refusals"""
    try:
        have, most = look(), limit()
        with _LOCK:
            lost = list(_STATE["refused"])
        bad = f"; REFUSED {sum(n for _w, n in lost) / GIB:.1f} GiB in {len(lost)} pieces: {', '.join(sorted({w for w, _n in lost}))}" if lost else ", nothing refused"
        logger.log(logging.ERROR if lost else logging.INFO, "%s%s %s %s: %.1f of %.1f GiB%s%s", MARK, " ERROR" if lost else "", _who(), when, sum(have.values()) / GIB, most / GIB, _kinds(have), bad)
        return lost
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s not reckoned: %s: %s", MARK, type(exc).__name__, exc)
        return []


def forget() -> None:
    """For the tests."""
    with _LOCK:
        _STATE.update(took=None, refused=[])
