"""#108 ERSTBOOT-ADOPTION: D takes P's bytes instead of fetching them from disk again.

The rule is of 22.09.


TWO GAINS, and the second is the bigger one. Measured fnFL2w51: P
loads in 28,24 s, D afterwards loads the SAME checkpoint again in 71,69 s, although P
already has the bytes on the cards and in the store. More important, though: whoever
uses the flip path on the FIRST load sees its errors in the
first minute instead of after the fifth. The night of 22.09. is the
evidence -- eight boots (w42-w49) at ~5 min load time, and the defect showed
itself each time only at the end.

THE PATH: D loads with ``--load-format dummy``. ``DummyModelLoader`` calls
``initialize_dummy_weights`` and afterwards ``process_weights_after_loading``
per module -- so the Marlin repacks, the presplit and the pool geometry
arise IDENTICALLY to the disk path, just without bytes from disk. Into
this finished structure the first flip injects P's real bytes.

TWO LATCHES WITHOUT WHICH THIS WOULD BE DANGEROUS:

(1) D MUST NOT WRITE INTO THE SHARED STORE UNDER ADOPTION.
    The host store is ONE file per layer/attribute for both groups
    (#107). If D spilled its dummy presplit into it, it would overwrite
    P's real expert bytes with random numbers -- data loss, and
    a silent one: the file size would stay correct. :func:`store_writes_denied`
    is this latch.

(2) D MUST NOT ANSWER WHILE THE WEIGHTS ARE RANDOM.
    Between the dummy load and the verified first flip, D's tensors
    hold random values. A request in this window would receive
    syntactically valid nonsense -- the worst failure case, because it looks
    like a result. :func:`weights_are_placeholder` holds the
    state, and it is cleared ONLY by :func:`mark_adopted`, which
    the first flip calls after a successful inject.
"""

from __future__ import annotations

import os
from typing import Optional

#: Published by the launcher to the D group (like all pdflip decisions
#: over `build_env`, never over a second channel).
ADOPT_ENV = "FLLIPER_PDFLIP_D_ADOPT"

ADOPT_ON = "on"
ADOPT_OFF = "off"

#: Process-local: does D still stand on the dummy weights?
_PLACEHOLDER = {"pending": False, "reason": ""}

REFUSAL_MARKER = "W115 PdFlipAdoptWeightsArePlaceholder"


class PdFlipAdoptWeightsArePlaceholder(RuntimeError):
    """W115 -- a request hit D before the first flip brought the bytes."""


def adopt_armed(explicit: Optional[str] = None) -> bool:
    """Does this rank drive the first-boot adoption?

    Like ``inject_mode``/``weights_cpu_backup``: the launcher process has
    the flag on its argv (``explicit``), a rank does not have it and
    reads the env. Two readers, one answer -- the separation exists
    because a launcher caller without ``explicit`` would otherwise silently
    read its own (unset) environment; S6 Fix E measured exactly that.
    """
    raw = explicit if explicit is not None else os.environ.get(ADOPT_ENV, "")
    return str(raw).strip().lower() == ADOPT_ON


def arm_placeholder(reason: str = "dummy-load") -> None:
    """D has loaded with placeholders -- no generation from now on."""
    _PLACEHOLDER["pending"] = True
    _PLACEHOLDER["reason"] = str(reason)


def mark_adopted(filled: int, expected: int) -> None:
    """The first flip brought the bytes. ONLY with complete coverage.

    ``filled``/``expected`` come from the holder card: it says which
    tensors this rank must hold. If the inject does not cover all of them,
    the guard stays standing -- a half-filled model is more dangerous
    than an empty one, because it computes.
    """
    if int(filled) < int(expected) or int(expected) <= 0:
        _PLACEHOLDER["reason"] = (
            f"First flip covered {filled} of {expected} expected tensors")
        return
    _PLACEHOLDER["pending"] = False
    _PLACEHOLDER["reason"] = ""


def weights_are_placeholder() -> bool:
    """Does this rank still have dummy weights?"""
    return bool(_PLACEHOLDER["pending"])


def placeholder_reason() -> str:
    return str(_PLACEHOLDER["reason"])


def refuse_if_placeholder() -> None:
    """The guard on the generation path. Throws, instead of computing nonsense."""
    if weights_are_placeholder():
        raise PdFlipAdoptWeightsArePlaceholder(
            f"{REFUSAL_MARKER}: this rank holds PLACEHOLDER-weights "
            f"({placeholder_reason() or 'dummy-load'}). The first flip has them "
            f"not (completely) replaced. A response would be syntactically "
            f"valid nonsense -- the error case that looks like a result "
            f"aussieht.")


def store_writes_denied() -> bool:
    """May this rank write to the SHARED host store?

    Under adoption NO, as long as the weights are placeholders: the store
    is ONE file for both groups, and a dummy presplit
    would overwrite P's real expert bytes with randomness, without
    size or structure changing. Reading stays allowed -- that is
    exactly what adoption lives on.
    """
    return adopt_armed() and weights_are_placeholder()
