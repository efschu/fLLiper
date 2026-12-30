"""formhp-pf2b-runner-1108 S1e part 2: the owner service (formhp_pf2b_owner.OwnerService) on DevOrderChain, host form (CPU).

* one chain per FOREIGN sender (the owner never serves itself), windows served in each sender's order;
* every window: experts only after its request arrived, the partial put only after the sender consumed the previous use of that slot
  (credit rule of the partial ring) -- checked against the word values at the moment of each callback;
* the windows of a real program (5 cards, segments) for one owner come out with the program's own (slot, use) and the right senders.
"""

from __future__ import annotations

import pytest
import torch

from flliper.srt import formhp_pf2b_owner as OW
from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

# vramask-1110: these planner cases reason about plans WITH V100 cards -> they say so, explicitly (conftest ``v100_measured``: a measured free figure stands in for the seat's answer)
pytestmark = pytest.mark.usefixtures("v100_measured")


def _ms():
    g = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=8,
                               prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=48, window_bytes=1 << 20,
                               prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    return MultiSenderGeometry(base=g, senders=(0, 1, 2))


def _word(win, off):
    return win[off:off + 4].view(torch.int32)


def test_owner_serves_each_foreign_sender_in_order_with_the_credit_rules():
    ms = _ms()
    owner = 1
    win = torch.zeros(ms.required_owner_window_bytes(owner), dtype=torch.uint8)
    log = []

    def experts(w):
        assert int(_word(win, ms.owner_req_arrive_flag(owner, w.sender, w.slot))) >= w.use      # the request is in
        log.append(("experts", w.sender, w.slot, w.use))

    def put_partial(w):
        assert int(_word(win, ms.owner_part_consumed_flag(owner, w.sender, w.slot))) >= w.use - 1  # the previous partial was consumed
        log.append(("put", w.sender, w.slot, w.use))

    svc = OW.OwnerService(ms, owner, win, experts=experts, put_partial=put_partial)
    assert sorted(svc.chains) == [0, 2] and svc.host_mode
    # the senders' side, as it would be after their puts / collects (host form: the words must hold before arming)
    wins = []
    for s in (0, 2):
        for i in range(6):
            k, u = i % 2, i // 2 + 1
            _word(win, ms.owner_req_arrive_flag(owner, s, k)).fill_(u)
            _word(win, ms.owner_part_consumed_flag(owner, s, k)).fill_(u - 1)
            wins.append(OW.Window(sender=s, slot=k, use=u, rows=16))
    assert svc.arm(wins) == 12
    for s in (0, 2):
        mine = [x for x in log if x[1] == s]
        assert [x[0] for x in mine] == ["experts", "put"] * 6
        assert [(x[2], x[3]) for x in mine if x[0] == "put"] == [(0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
    with pytest.raises(KeyError):
        svc.arm([OW.Window(sender=1, slot=0, use=1, rows=1)])    # the owner never serves itself


def test_windows_of_a_real_program():
    ms = _ms()
    rs, fam = S.rates(), S.families()
    segs = [("v100a", 0, 3), ("5090", 3, 16), ("v100b", 16, 19), ("3080a", 19, 28), ("v100a", 28, 31), ("5090", 31, 40), ("3080b", 40, 48)]
    mbs = S.micro_batches([8192], 4096)
    prog = P.compose(segs, mbs, owners=list(S.OWNERS), qsa=fam, dense_ms=lambda c, l, m, j: 1.0, expert_ms=lambda c, m: 1.0,
                     link_gbps={c: rs[c].link_gbps for c in S.OWNERS})
    svc = OW.OwnerService.__new__(OW.OwnerService)
    svc.owner = 1
    w = svc.windows_from_program(prog, P.RANKS, mbs)
    senders = {x.sender for x in w}
    assert senders == {0, 2, 3, 4}                    # 3080a answers the 5090, the 3080b and both V100 (S2 stages)
    for s in senders:
        seq = [(x.slot, x.use) for x in w if x.sender == s]
        assert seq == [(i % 2, i // 2 + 1) for i in range(len(seq))]
