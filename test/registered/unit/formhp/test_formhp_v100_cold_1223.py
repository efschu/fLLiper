"""nemochonk-422b-1223: a V100 computes its share of a prefill's streamed experts with the sm_70 kernels (host simulation of the unmodified source)."""
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_v100_exl3_1121 as B
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.layers.moe import formhp_v100_exl3 as V
from flliper.srt.layers.moe import formhp_v100_experts_exl3 as X

H, I, K = 256, 128, 3


@pytest.fixture(scope="module")
def sim():
    return V.Exl3SimLib()


def _card(sim, rows, runs_for):
    return NS(H=H, I=I, lib=sim, codebook="mul1", work_max=V.Exl3Work(3, K, H, I, "cpu"),
              work_pf=V.Exl3Work(rows, K, H, I, "cpu", runs_for=runs_for) if runs_for else None, run_rows=V.run_rows)


@pytest.mark.parametrize("runs_for,T", [(8, 9), (3, 9), (0, 5)])          # the block fits / is cut into parts / no grouped work area
def test_the_streamed_share_is_the_formats_own_result(sim, runs_for, T):
    n = 7
    blk = B._arena(4, n, H, I, 3, 3)
    g = torch.Generator().manual_seed(T)
    pos = torch.stack([torch.randperm(n + 5, generator=g)[:K] for _ in range(T)]).to(torch.int32)
    pos[pos >= n] = -1                                                       # another card's rows
    w = torch.rand((T, K), generator=g)
    h = (torch.randn((T, H), generator=g) * 0.5).to(torch.bfloat16)
    x = _card(sim, 6, runs_for)                                              # (T > the work area: several steps)
    out = X.cold_tier_fn(x)(blk, h, pos, w)
    ref = XA.masked_moe(h.float(), blk, pos, w, out_fp32=True).double()
    assert float((out.double() - ref).norm() / ref.norm()) < 5e-3
    foreign = (pos < 0).all(1)
    assert not foreign.any() or float(out[foreign].abs().max()) == 0.0
    if runs_for == 8:
        assert float(X.cold_tier_fn(x)(blk, h[:2], torch.full_like(pos[:2], -1), w[:2]).abs().max()) == 0.0


def test_the_v100s_converter_offers_no_views_and_asks_for_the_layer(monkeypatch):
    from flliper.srt import formhp_expert_format as EF

    seen = []
    base = lambda a, b, sg, sd, layer=None: seen.append(layer) or "fields"
    base.views = lambda *a, **k: "raw rows"
    monkeypatch.setattr(EF, "current", lambda: NS(cold_convert=lambda: base))
    c = X.cold_convert()
    assert c.wants_layer and not hasattr(c, "views") and c(1, 2, 3, 4, layer=9) == "fields" and seen == [9]
    monkeypatch.setenv(X.ENV_COLD, "0")
    assert not X.cold_on()


def test_a_compact_seats_request_carries_the_rows_of_its_streamed_experts():
    import numpy as np

    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.layers.moe import formhp_prefill_compact as CP

    E, R, seat, seq = 12, 6, 3, 41
    own = np.full((2, 1 + R), PC.NO_OWNER, np.int64)
    own[1, 0] = seq + 1
    own[1, 1 + 2], own[1, 1 + 5], own[1, 1 + 0] = 1 + seat, 1 + seat, 1          # rows 2 and 5 are this card's, row 0 a 3080's
    rows = np.full((2, E), -1, np.int64)
    rows[1, 4], rows[1, 7], rows[1, 9], rows[1, 10] = 2, 5, 0, 3                 # experts 4 and 7 lie in those rows
    pc = object.__new__(PC.HostPeerCold)
    pc.share, pc.expert_rows_fn = NS(owners=own), lambda: rows
    m = pc.compact_cold_mask(seat, 1, seq, "cpu")
    assert m.nonzero().reshape(-1).tolist() == [4, 7]
    assert pc.compact_cold_mask(seat, 1, seq, "cpu") is m                       # one upload a window
    assert pc.compact_cold_mask(seat, 1, seq + 1, "cpu") is None                # another window's stamp: nothing
    tier = torch.zeros(E, dtype=torch.uint8)
    tier[1] = 5                                                                 # expert 1 is resident on the seat's tier
    ids = torch.tensor([[0, 2, 3], [1, 2, 3], [9, 4, 0], [10, 9, 0], [7, 1, -1]])
    hit = CP.rows_hit(tier, ids, 5) | CP.rows_hit(m, ids, 1)
    assert hit.tolist() == [False, True, True, False, True]
    pc.expert_rows_fn = None
    pc.__dict__.pop("_cold_masks")
    assert pc.compact_cold_mask(seat, 1, seq, "cpu") is None
