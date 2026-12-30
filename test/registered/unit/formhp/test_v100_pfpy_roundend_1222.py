# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100).

The host window's round-end block on the device-ordered collects (``exchange.devcollect_round_end``) is booked as ``coll_spin``.
The window's ``tail`` section ran from a section start that lay BEFORE that block, so it counted the block a second time, as
orchestration. Device fa1ac3b105, the cold 59k's 7090-row rounds: tail 56.0 ms = coll_spin 54.3 + 2, so py_ms was ~54 ms too high.
The rig (test_formhp_worker_forward_wp11, CPU, peers in threads) runs a prefill round with a 60 ms round-end block: coll_spin holds it,
tail does not."""
from __future__ import annotations

import re
import time

import test_formhp_worker_forward_wp11 as wp11

from flliper.srt import formhp_pfpy as PF


def _round_line(block_s: float) -> str:
    rig = wp11.Rig()
    try:
        lines = []
        rig.host.pfpy = PF.PfPyClock(0, "host", PF.HOST_SECTIONS, emit=lines.append)
        ex = rig.host.exchange

        def round_end():
            time.sleep(block_s)
            return None

        ex.devcollect_round_end = round_end
        rig.host.prefillclock.emit = lambda line: None
        rig.forward(12)              # one prefill round: 2 sub-chunks of 8 / 4 rows, every layer against the dense reference
    finally:
        rig.close()
    got = [ln for ln in lines if ln.startswith(PF.MARK) or "FORMHP-PFPY" in ln]
    assert got, lines
    return got[-1]


def _ms(line: str, key: str) -> float:
    m = re.search(rf" {key}_ms=([\d.]+)", line)
    return float(m.group(1)) if m else 0.0


def test_the_round_end_block_is_coll_spin_once_and_not_tail():
    line = _round_line(0.060)
    assert _ms(line, "coll_spin") >= 55.0, line           # the block, booked as a wait
    assert _ms(line, "tail") < 40.0, line                 # MUTANT (the old accounting): tail >= 60 ms, the block a second time
    assert _ms(line, "wait") >= 55.0 and _ms(line, "py") < _ms(line, "wall"), line
