"""formhp-pf2b-runner-1108 S1f part 4: the MoE cursor walks a stage's layer range (formhp_worker_forward._Cursor.set_range).

* without a range: 0..L-1 in order, exactly as before (a skipped layer raises);
* with a stage range (several segments, e.g. [3..15] + [31..39]): exactly those layers in order, a round ends after the last; a layer outside
  the range or out of order raises the named order error (a peer hang otherwise);
* the range changes only on a round boundary; bad ranges are refused.
"""

from __future__ import annotations

import pytest

from flliper.srt import formhp_worker_forward as WF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_default_walk_is_unchanged():
    c = WF._Cursor(4)
    for _ in range(2):
        for l in range(4):
            c.expect(l, "t")
            c.advance()
    assert c.round == 2 and c.next_layer == 0
    with pytest.raises(WF.FormhpLayerOrderError):
        c.expect(1, "t")


def test_stage_range_walk_and_errors():
    c = WF._Cursor(48)
    rng = list(range(3, 16)) + list(range(31, 40))
    c.set_range(rng)
    for _ in range(2):
        for l in rng:
            c.expect(l, "stage")
            c.advance()
    assert c.round == 2 and c.next_layer == 3
    with pytest.raises(WF.FormhpLayerOrderError, match="stage layers"):
        c.expect(16, "stage")
    c.expect(3, "stage")
    c.advance()
    with pytest.raises(WF.FormhpLayerOrderError, match="round boundary"):
        c.set_range(None)
    for bad in ([5, 4], [], [47, 48], [2, 2]):
        d = WF._Cursor(48)
        with pytest.raises(WF.FormhpLayerOrderError):
            d.set_range(bad)
    e = WF._Cursor(48)
    e.set_range([0, 1])
    e.advance_round()
    e.set_range(None)
    e.expect(0, "t")
