"""formhp-pf2b-runner-1108 S1g part 2: the DEVICE driver (formhp_pf2b_runner.DeviceDriver) -- the code the 2-stage card smoke runs -- on the CPU
(every op at enqueue time, in the simulator's topological order), against the sequential torch toy (formhp_pf2b_toy). Coherence (allclose):

* 2 stages 5090 + 3080a (the card smoke's layout) and 5 cards with a re-entered card, 1 and 2 micro-batches in flight;
* the final hidden of every micro-batch equals the sequential run; the host holds the sum of every QSA layer's KV rows and every GDN state;
* the enqueue order comes from the simulator: a wait whose producer was not enqueued first is a named error, never a silent pass.
"""

from __future__ import annotations

import pytest
import torch

from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_runner as R
from flliper.srt import formhp_pf2b_toy as TY
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L = 8
LAYOUTS = {
    "two_stages": (["5090", "3080a"], [("5090", 0, 4), ("3080a", 4, 8)]),
    "five_reentrant": (["5090", "3080a", "3080b", "v100a", "v100b"],
                       [("v100a", 0, 3), ("5090", 3, 4), ("3080a", 4, 5), ("v100b", 5, 7), ("5090", 7, 8)]),
}


def _model(rows, cards):
    return TY.TorchToy(rows, layers=L, dim=16, experts=8, topk=2, owners=cards, devices={c: torch.device("cpu") for c in cards}, seed=3)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("in_flight", [1, 2])
def test_device_driver_on_cpu_equals_sequential(layout, in_flight):
    cards, segs = LAYOUTS[layout]
    rows = [7, 5, 6, 4]
    m = _model(rows, cards)
    prog = P.compose(segs, rows, owners=cards, qsa=m.qsa, dense_ms=lambda c, l, r, j: 1.0, expert_ms=lambda c, r: 1.0,
                     link_gbps={c: 10.0 for c in cards}, in_flight=in_flight)
    P.check_program(prog)
    res = R.DeviceDriver(prog, m, qsa=m.qsa, devices={c: torch.device("cpu") for c in cards}).run()
    ref = _model(rows, cards)
    ref_out = TY.sequential(ref, cards[0], len(rows))
    for j in range(len(rows)):
        assert torch.allclose(res.out[j], ref_out[j], rtol=1e-4, atol=1e-3), f"mb {j}"
    for l in range(L):
        if m.qsa[l]:
            home = sum(res.kv_home[(l, j)].sum(dim=0) for j in range(len(rows)))
            assert torch.allclose(home, ref.kv_total(cards[0], l), rtol=1e-4, atol=1e-3), f"KV of layer {l}"
        else:
            assert torch.allclose(res.state_home[l], ref.state(cards[0], l), rtol=1e-4, atol=1e-3), f"GDN state of layer {l}"


def test_broken_enqueue_order_is_named():
    cards, segs = LAYOUTS["two_stages"]
    m = _model([4, 4], cards)
    prog = P.compose(segs, [4, 4], owners=cards, qsa=m.qsa, dense_ms=lambda c, l, r, j: 1.0, expert_ms=lambda c, r: 1.0,
                     link_gbps={c: 10.0 for c in cards})
    drv = R.DeviceDriver(prog, m, qsa=m.qsa, devices={c: torch.device("cpu") for c in cards})
    first_wait = next(op for op in prog.ops[("3080a", P.COMPUTE)] if op.kind == P.WAIT and op.flag.startswith("hand:"))
    with pytest.raises(R.RunnerDeadlock, match="enqueue order"):
        drv._op(first_wait)
