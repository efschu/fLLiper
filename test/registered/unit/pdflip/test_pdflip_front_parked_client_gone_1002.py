# SPDX-License-Identifier: Apache-2.0
"""N3t: a client-gone abort of a PARKED request must leave the
front's D ledger too.

PDFLIP-CLIENT-GONE rid=pdflip-0-1 state=parked action=abort-d-park popped the rid
from ``_d_parked`` but NOT from ``D.outstanding``: the flip ledger
(outstanding minus parked) then counted it as RUNNING while D was idle ->
"W3 PdFlipDrainWitnessDisagreement -- rank idle, front still holds requests",
STOP, 6 x 503. handle_abort already pops both; the parked client-gone branch
now does the same.
"""

from __future__ import annotations

import pathlib

_SRC = (pathlib.Path(__file__).resolve().parents[4] / "python" / "flliper" /
        "srt" / "pdflip" / "front.py").read_text()


def test_parked_client_gone_leaves_both_ledgers_together():
    """The rid stays parked while D is told to drop it, and the end of its leg takes it out of both ledgers at once: dropped from one of them
    in front of the call it counted as running for a tenth of a second, and that was enough for the same stop."""
    i = _SRC.index('elif state == "parked":')
    j = _SRC.index('action = f"abort-d-park status={code}"', i)
    block = "\n".join(ln for ln in _SRC[i:j].splitlines() if not ln.strip().startswith("#"))
    assert "/abort_request" in block and ".pop(" not in block
    leg2 = _SRC[_SRC.index("    async def leg2("):]
    end = leg2[leg2.index("        finally:\n            if _adm[2] is None:"):][:2500]
    assert "g.outstanding.pop(rid, None)" in end and '(getattr(self, "_d_parked", None) or {}).pop(rid, None)' in end
