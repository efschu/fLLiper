"""nemochonk-422b-1223: a V100 computes CPU-tier experts straight out of the shared host arena in a decode window (the unmodified sm_70 source on the host)."""
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

import test_formhp_v100_exl3_1121 as B
from flliper.srt.expfmt.formats import exl3 as FX
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_v100_exl3 as V
from flliper.srt.layers.moe import formhp_v100_zc as VZ
from flliper.srt.layers.moe import formhp_zc as Z

H, I, KB, K, R, L = 256, 128, 3, 3, 9, 2


@pytest.fixture
def world(monkeypatch):
    from flliper.srt import formhp_expert_format as EF
    from flliper.srt.expfmt import entry as E

    entry = E.entry_named("exl3")
    monkeypatch.setattr(EF, "current", lambda: entry)
    monkeypatch.setitem(FX._BOOT, "bits", {l: (KB, KB) for l in range(L)})
    monkeypatch.setitem(FX._BOOT, "geometry", (H, I))
    monkeypatch.setitem(FX._BOOT, "codebook", "mul1")
    blk = {l: B._arena(20 + l, R, H, I, KB, KB) for l in range(L)}
    arenas = {}
    for l, b in blk.items():
        gu, dn = XR.rows_from_block(b)
        arenas[l] = [XR.Exl3CpuRows(gu[r].clone(), dn[r].clone(), KB, KB, H, I) for r in range(R)]
    sh = PC.create_local(PC.ColdShare.layout_for(arenas, n_cards=5))
    PC.relocate_into_share(sh, arenas, threads=1)
    sim = V.Exl3SimLib()
    x = NS(H=H, I=I, K=K, dev=torch.device("cpu"), lib=sim, codebook="mul1", fmt="exl3", work_max=V.Exl3Work(4, K, H, I, "cpu"))
    return NS(sh=sh, arenas=arenas, blk=blk, x=x, sim=sim)


def _window(T, seed=3):
    g = torch.Generator().manual_seed(seed)
    s = torch.stack([torch.randperm(R, generator=g)[:K] for _ in range(T)]).to(torch.int32)
    return s, torch.rand(T, K, generator=g), (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)


def test_the_share_is_the_announced_rows_and_nothing_else(world):
    w = world
    z = VZ.V100Zc(w.sh, w.x, seat=2, max_rows=4, z_max=3)
    assert z.me == 4 and not z.activate()                                             # not published yet
    w.sh.publish(w.arenas)
    assert z.activate(), z.failed
    word = lambda i: int(w.sh.zc_ctl[PC.zc_seat_word(2, i, 5)])
    assert (word(0), word(1), word(4)) == (Z.ZC_READY, L * R, 3) and word(5) >= 1
    s, wt, h = _window(4)
    mine = [int(v) for v in s.reshape(-1)[[0, 4, 7]].tolist()]
    w.sh.zc_owner[1, 1, mine] = z.me
    w.sh.zc_owner[1, 1, [r for r in range(R) if r not in mine][:1]] = 2                # a 3080's row
    rt = torch.tensor([70], dtype=torch.int64)
    part = torch.full((4, H), 0.5)
    z.layer(1, h, s, wt, part, rt)
    assert float((part - 0.5).abs().max()) == 0.0                                      # round 70 is not announced: nothing
    w.sh.zc_ring[70 % Z.ZC_RING] = ((70 + 1) << 1) | 1
    z.layer(1, h, s, wt, part, rt)
    pos = torch.where(torch.isin(s, torch.tensor(mine)), s, torch.full_like(s, -1))
    ref = XA.masked_moe(h.float(), w.blk[1], pos, wt, out_fp32=True)
    got = part - 0.5
    assert float((got - ref).norm() / ref.norm()) < 5e-3
    assert z.meta[1, :3].tolist() == [len(set(mine)), 0, int((pos >= 0).sum())]
    b16 = torch.zeros(4, H, dtype=torch.bfloat16)
    z.layer_bf16(1, h, s, wt, b16, rt)
    assert float((b16.float() - ref).norm() / ref.norm()) < 1e-2
    res = w.x.work_max.out.clone()                                                     # the resident pass' result is not written
    z.layer(1, h, s, wt, part, rt)
    assert torch.equal(res, w.x.work_max.out)


def test_rows_beyond_the_stage_are_counted_never_computed_as_another_row(world):
    w = world
    z = VZ.V100Zc(w.sh, w.x, seat=3, max_rows=4, z_max=2)
    w.sh.publish(w.arenas)
    w.sh.zc_owner[0, 0, :5] = z.me
    w.sh.zc_ring[1] = (1 + 1) << 1
    s = torch.tensor([[0, 1, 2], [3, 4, 0]], dtype=torch.int32)
    _s, wt, h = _window(2)
    z.share_of(0, h, s, wt, torch.tensor([1], dtype=torch.int64))
    assert z.meta[0, :3].tolist() == [2, 3, 6] and z.item_row.tolist() == [0, 1] and z.ids[:6].tolist() == [0, 1, 2, 2, 2, 0]


def _host(w):
    return Z.ZcHost(w.arenas, device="cpu", layers=L, hidden=H, top_k=K, max_rows=4, lib_obj=None, ptr_fn=lambda p: int(p), z_max=8, share=w.sh)


def test_the_plan_knows_every_seat_its_stage_and_its_link(world, monkeypatch):
    w = world
    monkeypatch.setattr(Z, "mapped_view", lambda ptr, shape, strides, device: w.sh.flat.as_strided(shape, strides, int(ptr) - w.sh.base_ptr()))
    monkeypatch.setattr(Z, "zc_mode", lambda dev: 1)
    zc = _host(w)
    e = w.arenas[0][0]
    assert zc.model.expert_bytes == e.gu.numel() + e.down.numel()                      # (was 2.76 MB for every model)
    w.sh.publish(w.arenas)
    fast, slow = VZ.V100Zc(w.sh, w.x, seat=2, max_rows=4, z_max=3), VZ.V100Zc(w.sh, w.x, seat=3, max_rows=4, z_max=3)
    assert fast.activate() and slow.activate()
    assert zc.peers_ready() == (False, False, True, True)
    w.sh.zc_ctl[PC.zc_seat_word(2, 5, 5)], w.sh.zc_ctl[PC.zc_seat_word(3, 5, 5)] = 12000, 1500
    zc._read_links(zc.peers_ready())
    o2, o3 = Z.owner_of_seat(2), Z.owner_of_seat(3)
    assert zc.model.link_gbps[o2] == 12.0 and zc.model.link_gbps[o3] == 1.5 and zc._z_of(o2) == 3 and zc._z_of(Z.OWNER_HOST) == 8
    md = zc.model
    md.expert_bytes = 8_292_352
    md.available.update({o2: True, o3: True})
    md.compute_us[Z.OWNER_CPU] = 330.0
    counts, fin = Z.plan_owners(12, md)
    assert counts[o2] >= 1 and counts[o3] == 0 and sum(counts.values()) == 12           # 5.5 ms a row over x2: the layer would end later
    c2, _f = zc._probe_peers(counts, fin, 1)
    assert c2[o3] == 0                                                                 # ... and no probe row either
