# SPDX-License-Identifier: Apache-2.0
"""Per-card VRAM lending for prefill-time transients (formhp-peerring-1027).

Decision 27.10.: a 3080's grown cold ring borrows its VRAM from that card's expert slots for the prefill
(the CHUNK-ROOM pattern on the host) -- no fixed reserve. The VRAM part (wip/formhp-vramfill-1027) builds the lending API per
card: ``lend(mib, why) -> granted MiB`` and ``give_back(why) -> returned MiB``. Until it is installed (``install``), the
:class:`AvailLender` adapter with the same signature grants only VRAM the card has above the 1-GB plan line
(~1 GB free is the PLAN target, < 400 MiB the hard line) and releases nothing (there is nothing to map back).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

MIB = 1 << 20
#: the 1-GB plan line (corridor 1024/1104 MiB) -- only without an armed VRAM ledger (formhp-vramledger-1029)
PLAN_LINE_MIB = 1104

_installed: Optional[Any] = None


def install(lender: Optional[Any]) -> None:
    """The VRAM part installs its per-card lender here (an object with ``lend(mib, why)`` and ``give_back(why)``)."""
    global _installed
    _installed = lender


def installed() -> Optional[Any]:
    return _installed


class AvailLender:
    """The stand-in with the API's signature: grants at most the card's avail above the plan line, less what its borrower
    already holds in use (``in_use_fn``, bytes); ``give_back`` returns the grant's bookkeeping (no memory to map back)."""

    def __init__(self, avail_fn: Callable[[], int], in_use_fn: Callable[[], int] = lambda: 0,
                 plan_line_mib: Optional[int] = None):
        self.avail_fn = avail_fn
        self.in_use_fn = in_use_fn
        #: None = the card's line at each lend: the VRAM ledger's runtime line when armed (formhp-vramledger-1029: floor +
        #: measured remainder + transient side items), else the 1-GB plan line
        self._line = None if plan_line_mib is None else int(plan_line_mib)
        self.lent_mib = 0

    @property
    def plan_line_mib(self) -> int:
        if self._line is not None:
            return self._line
        try:
            from flliper.srt import formhp_vram_ledger as _fvl

            return int(_fvl.runtime_line_mib(PLAN_LINE_MIB))
        except Exception:  # noqa: BLE001
            return PLAN_LINE_MIB

    def lend(self, mib: int, why: str = "") -> int:
        room = (int(self.avail_fn()) - int(self.in_use_fn())) // MIB - self.plan_line_mib - self.lent_mib
        # review Q1 MUSS 1 (formb192: the ring lent the peer's booked prefill transient while it sat in the allocator cache,
        # ~126 MiB free at the next peak): with an armed VRAM ledger a lend never takes more than entries + lends <= NVML
        # total - floor leave -- the physical room above the line AND the booking both have to hold it
        cap = _ledger_lendable()
        if cap is not None:
            room = min(int(room), int(cap) - self.lent_mib)
        got = max(0, min(int(mib), int(room)))
        self.lent_mib += got
        _ledger_hold(self.lent_mib)
        return got

    def give_back(self, why: str = "") -> int:
        n, self.lent_mib = self.lent_mib, 0
        _ledger_hold(0)
        return n


#: this lender's hold in the card's VRAM ledger
LEDGER_HOLD = "lender above the runtime line (peer cold ring)"


def _ledger_lendable() -> Optional[int]:
    """The VRAM ledger's lendable MiB on this card (this lender's own hold excluded: ``lend`` subtracts it), None without
    an armed ledger (the 1-GB plan line alone, as before)."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        v = _fvl.lendable_mib(LEDGER_HOLD)
        return None if v is None else int(v)
    except Exception:  # noqa: BLE001
        return None


def _ledger_hold(mib: int) -> None:
    """formhp-vramledger-1029: what the stand-in lender granted above the line is an OPPORTUNISTIC booking of this card's
    ledger (named at runtime, never learned into the plan's remainder)."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.hold(LEDGER_HOLD, int(mib), opportunistic=True)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
