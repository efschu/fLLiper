# SPDX-License-Identifier: Apache-2.0
"""An expert of a GGUF model that two cards compute, or none: the answer of the round is wrong by exactly that expert, nothing in it shows it, and FORMHP-ROUND-TALLY names him.

The tables every card finds its experts in, the format's own tier call that is handed them and the kernel that counts them are the server's (the kernel's source run on the processor, the blocks unpacked by gguf-py). Of two
cards one has not taken over a switch of the tier table yet, as in the 95B's wrong answers of December. Layers of three sizes, as DeepSeek-V4.1 in UD-IQ1_S has them."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_gguf_exchange_1229 as G
import test_formhp_v100_formats_1107 as FT
import test_v100_round_tally_1225 as TT
import torch
from test_v100_round_tally_1225 import _env, lib  # noqa: F401

from flliper.srt import expfmt as EF
from flliper.srt import formhp_round_tally as T
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, E, K, ROWS = len(G.TYPES), 6, 2, 4


class Server:
    """The 5090, a 3080 and the RAM, two experts each and a free row; every card has its own copy of the tables."""

    def __init__(self, lib, bank):  # noqa: F811
        rng = np.random.default_rng(7)
        self.tier = np.stack([rng.permutation([TIER_HOST, TIER_HOST, TIER_PEER1, TIER_PEER1, TIER_CPU, TIER_CPU]) for _ in range(L)])
        self.at = np.stack([[int((t[:e] == t[e]).sum()) for e in range(E)] for t in self.tier])
        self.ids = torch.from_numpy(np.stack([np.stack([rng.permutation(E)[:K] for _ in range(ROWS)]) for _ in range(L)]).astype(np.int32))
        self.w = torch.from_numpy(rng.dirichlet(np.ones(K), (L, ROWS)).astype(np.float32))
        self.h = torch.from_numpy(rng.standard_normal((ROWS, G.H)).astype(np.float32)) * .5
        self.whole = G._blocks_of(bank, G.TYPES)
        self.rows = {(t, l): [next(e for e in range(E) if self.tier[l, e] == t and self.at[l, e] == r) for r in (0, 1)] + [0] for t in (TIER_HOST, TIER_PEER1, TIER_CPU) for l in range(L)}
        self.maps = {r: self._map(self.tier, self.at) for r in (0, 1)}
        self.state = {r: torch.zeros(8, dtype=torch.int64) for r in (0, 1)}
        make = lambda r, parts, ids: T.Counter(lib, r, layers=L, parts=parts, max_rows=8, topk=K, ids=ids, round_ptr=self.state[r].data_ptr(), abort_ptr=self.state[r].data_ptr() + 8, stream_fn=lambda: 0)  # noqa: E731
        self.host, self.partner = T.HostCounter(make(0, 4, True), (1,)), make(1, 1, False)
        assert self.look() == (0, 0, 0)                               # (the first look finds the partner's file and says the switch)

    def _map(self, tier, at):
        ram = torch.from_numpy(tier == TIER_CPU)
        at = torch.from_numpy(at)
        return ExpertTierMap(torch.from_numpy(tier.astype(np.uint8)), torch.where(ram, -1, at).to(torch.int16), torch.where(ram, at, -1).to(torch.int32), device="cpu")

    def moves(self, l, e, to, told):
        """Expert ``e`` of layer ``l`` has been loaded into the free row of card ``to``; ``told``: the cards that have taken over the switch."""
        tier, at = self.tier.copy(), self.at.copy()
        self.rows[to, l][2], tier[l, e], at[l, e] = e, to, 2
        for r in told:
            self.maps[r] = self._map(tier, at)

    def compute(self, t, l, places):
        """What the format's call makes of a card's table."""
        block = self.whole[l] if t is None else type(self.whole[l])(t1=self.whole[l].t1, t3=self.whole[l].t3, t2=self.whole[l].t2, **{f: getattr(self.whole[l], f)[self.rows[t, l]] for f in ("w13", "w2")})
        return ga.masked_moe(self.h, block, places.contiguous(), self.w[l].contiguous(), out_fp32=True)

    def round(self, n):
        """-> the layers' sums, each card's part by its own table"""
        out = []
        for r in self.state:
            self.state[r][0] = n
        for l in range(L):
            mine, his = (self.maps[r].classify(l, self.ids[l]) for r in (0, 1))
            nobody = torch.full_like(self.ids[l], -1)
            of = lambda c, t: torch.where(c.masks[t], c.cpu_row if t == TIER_CPU else c.local_slot.to(torch.int32), nobody).contiguous()  # noqa: E731
            own, ram, there = of(mine, TIER_HOST), of(mine, TIER_CPU), of(his, TIER_PEER1)
            out.append(self.compute(TIER_HOST, l, own) + self.compute(TIER_PEER1, l, there) + self.compute(TIER_CPU, l, ram))
            w = self.w[l].contiguous()
            self.partner.launch(l, [[(there, w)]])
            self.host.layer(l, ((self.ids[l].contiguous(), w), (own, w), (ram, w), (nobody, w)))
        return out

    def right(self, l, only=None):
        ids = self.ids[l]
        return self.compute(None, l, ids if only is None else torch.where(ids == only, ids, -1))

    def look(self):
        self.host.watch.look()
        w = self.host.watch
        return w.good, w.wrong, w.alone


@pytest.fixture
def server(lib, tmp_path, monkeypatch):  # noqa: F811
    d, bank = FT._mk_dir(tmp_path / "m" if (tmp_path / "m").mkdir() is None else None, G.TYPES, G.H, G.I, E, K)
    monkeypatch.delenv("FLLIPER_FORMHP_EXPERT_FORMAT", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ARITH", "a16")
    monkeypatch.setattr(ga, "_dequant_f32", lambda x, t, _rows, _cols: FT.deq(x.numpy(), FT.QT(int(t))).float())
    EF.set_current(EF.FORMATS["gguf"])
    fg.set_boot_checkpoint(d)
    yield Server(lib, bank)
    EF.set_current(None)
    fg.set_boot_checkpoint(None)


def _same(a, b):
    return float((a - b).norm()) < 1e-4 * float(b.norm())


def test_a_right_round_is_counted_as_one(server, caplog):
    out = server.round(5)
    assert all(_same(out[l], server.right(l)) for l in range(L)) and server.look() == (1, 0, 0)
    assert "round=5 rows=4: every lookup computed once (rounds looked at: 1 good, 0 wrong, 0 left out" in TT.once(caplog, TT.GOOD)


@pytest.mark.parametrize("layer", range(L))
@pytest.mark.parametrize("fault", ["computed twice", "computed by nobody"])
def test_an_expert_too_many_or_too_few_is_found(server, caplog, fault, layer):
    twice, l = fault == "computed twice", layer
    frm, to = (TIER_PEER1, TIER_HOST) if twice else (TIER_HOST, TIER_PEER1)      # (the 5090 goes by the new table, the 3080 still by the old one)
    e = next(int(x) for x in server.ids[l].reshape(-1) if server.tier[l, int(x)] == frm)
    server.moves(l, e, to, told=[0])
    out, his = server.round(6), server.right(l, only=e)
    assert float(his.norm()) > 1e-2 * float(server.right(l).norm()) and _same(out[l], server.right(l) + (his if twice else -his)) and torch.isfinite(out[l]).all()
    assert all(_same(out[x], server.right(x)) for x in range(L) if x != l)
    assert server.look() == (0, 1, 0)
    msg = TT.once(caplog, TT.WRONG)
    row, j = next((r, j) for r, j in torch.nonzero(server.ids[l] == e).tolist())
    assert f"layer={l} row={row} counted={K + 1 if twice else K - 1} expected={K}: lookup {j} (expert {e}) " + ("2 times (own,r1.own)" if twice else "0 times (nobody)") in msg
    server.moves(l, e, to, told=[0, 1])                                          # .. and once the 3080 has it, too, everything is right again
    assert _same(server.round(7)[l], server.right(l)) and server.look() == (1, 1, 0)
