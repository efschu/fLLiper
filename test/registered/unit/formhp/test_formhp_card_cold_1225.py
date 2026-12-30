# SPDX-License-Identifier: Apache-2.0
"""The cold experts of a wide pass on the card for tests (``formhp_card_sim``): the stream's ring with its copies made ahead, the layer's block computed in the tier's own call, the experts left to the
processor and those of them that are fetched after all, the kept converted experts. Every access of one stream to bytes another stream has in hand must be ordered, whatever the timing; and the sum of
the layer is the one of a plain computation."""

from __future__ import annotations

import os
import random
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_card_sim as cs
from flliper.srt import formhp_pendfree as PF
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_pfhyb as HY
from flliper.srt.layers.moe import formhp_row_gen as RG
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, R, T, K, H, W = 5, 26, 40, 5, 12, 4


def convert(a13, a2, sg, sd):
    """A stand-in for the format's converter: every expert's block is a function of its own bytes and scales alone."""
    n = a13.shape[0]
    w13 = a13.reshape(n, -1).to(torch.int32) * 3 + 1
    w2 = a2.reshape(n, -1).to(torch.int32) * 5 + 2
    return nl.MarlinExpertBlock(w13=w13, w2=w2, s13=(w13 & 7).to(torch.float32), s2=(w2 & 7).to(torch.float32), gs13=sg.view(n, 1).clone(), gs2=sd.view(n, 1).clone(), fmt="nvfp4")


convert.grouped = convert.grouped_scales = True          # NVFP4's: a layer's waves are gathered into one block and converted once


def tier(b, h, slots, w):
    """Weighted sum over the lookups: expert e adds h * f(e's bytes)."""
    f = (b.w13.sum(1).float() + b.s13.sum(1)) * b.gs13[:, 0] + (b.w2.sum(1).float() + b.s2.sum(1)) * b.gs2[:, 0]
    s = slots.long()
    g = torch.where(s >= 0, f[s.clamp(min=0)] * w, torch.zeros((), device=w.device))
    return h.float() * g.sum(1, keepdim=True)


class World:
    def __init__(self, c, seed):
        self.c, self.rng, g = c, random.Random(seed), torch.Generator().manual_seed(seed)
        self.arenas = {}
        for l in range(L):
            self.arenas[l] = [SimpleNamespace(gu=c.pin(torch.randint(0, 9, (2, 3), dtype=torch.uint8, generator=g)), down=c.pin(torch.randint(0, 9, (3, 2), dtype=torch.uint8, generator=g)),
                                              sg=0.5 + 0.25 * (r % 3), su=0.5 + 0.25 * (r % 3), sd=1.0 + 0.5 * (r % 2)) for r in range(R)]
        for rows in self.arenas.values():
            for e in rows:
                RG.stamp(e)
        self.cold = CS.GpuStreamColdWave(self.arenas, device="cuda:0", wave=W, stream_all_min=8, sub_chunk_rows=16, convert=convert, tier_fn=tier, pin=False, ring_slots=6 * W, ring_slots_deep=8 * W,
                                         side_wave=3)
        self.io = HY.ResidualIO()
        self.cold.next_rows = lambda l, t=None: list(self.host[l]) if l in self.host else None
        self.g = g

    def plan(self):
        """Who computes which row in this pass: this card's stream, the processor (left out), somebody else."""
        self.host, self.left = {}, {}
        for l in range(L):
            rows = list(range(R))
            self.rng.shuffle(rows)
            a, b = self.rng.randint(0, 20), self.rng.randint(0, 5)
            self.host[l], self.left[l] = sorted(rows[:a]), sorted(rows[a:a + b])

    def exchange(self):
        """Between two passes the exchange writes other experts into some rows: the card is through with them, as at a round's boundary."""
        self.c.sync.sync_all_streams()
        for l in range(L):
            for r in self.rng.sample(range(R), 6):
                e = self.arenas[l][r]
                RG.busy(e)
                e.gu.copy_(torch.randint(0, 9, (2, 3), dtype=torch.uint8, generator=self.g))
                e.down.copy_(torch.randint(0, 9, (3, 2), dtype=torch.uint8, generator=self.g))
                RG.stamp(e)

    def expect(self, l, h, slots, w, rows):
        e = [self.arenas[l][r] for r in range(R)]
        b = convert(torch.stack([x.gu for x in e]), torch.stack([x.down for x in e]), torch.tensor([x.sg for x in e]), torch.tensor([x.sd for x in e]))
        keep = torch.tensor([r in rows for r in range(R)] + [False])
        return tier(b, h, torch.where(keep[slots.long()], slots, torch.full_like(slots, -1)), w)

    def layer(self, l, beside, fetch_when):
        c, g, rng = self.c, self.g, self.rng
        h0 = torch.randn(T, H, generator=g)
        s0 = torch.randint(-1, R, (T, K), dtype=torch.int32, generator=g)
        w0 = torch.rand(T, K, generator=g)
        with _plain():
            want = self.expect(l, h0, s0, w0, set(self.host[l]) | set(self.left[l]))
        h, s, w = c.card(h0) + 0, c.card(s0) + 0, c.card(w0) + 0          # (what the layer before computed, on the compute stream)
        total = torch.zeros((T, H), dtype=torch.float32, device="cuda:0")
        io = self.io.begin(s, w, h) if self.left[l] else None
        self.pump(rng)
        if self.host[l]:
            got = self.cold(l, h, s, w, rows=self.host[l], as_block=beside)
            if isinstance(got, CS.ColdBlock):
                for a in range(0, T, 16):
                    total[a:a + 16] += tier(got.block, h[a:a + 16], got.slots[a:a + 16], w[a:a + 16])
                got.done()
            else:
                total += got
        self.pump(rng)
        if io is not None:
            slots_h, w_h, h_h = HY.ResidualIO.finish(io)
            cnt = {r: int((slots_h == r).sum()) for r in self.left[l]}
            heavy = [r for r in self.left[l] if cnt[r] >= 6]
            light = [r for r in self.left[l] if cnt[r] and r not in heavy]
            if fetch_when == "late":
                self.pump(rng, capped=False)
            if heavy:
                total += self.cold(l, h, s, w, rows=heavy)
            if light:
                with _plain():
                    m = torch.isin(slots_h, torch.tensor(light, dtype=torch.int32))
                    tok = m.any(1).nonzero().flatten()
                    part = self.expect(l, h_h.clone(), slots_h.clone(), w_h.clone(), set(light))[tok]
                self.io.upload(part, tok, T, H, "cuda:0").add_into(total)
        self.pump(rng, capped=False)
        out = total.to(torch.float32) + 0
        assert torch.allclose(out.cpu(), want, rtol=1e-5, atol=1e-4), f"layer {l}: the sum is another one"

    def pump(self, rng, capped=True):
        if rng.random() < 0.6:
            self.cold.pump(capped=capped)


def _plain():
    """The test's own arithmetic, off the card."""
    from torch.utils._python_dispatch import _disable_current_modes

    return _disable_current_modes()


@pytest.fixture()
def fresh(monkeypatch):
    PF.reset_for_tests()
    yield
    PF.reset_for_tests()


@pytest.mark.parametrize("kept", [False, True])
@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_a_pass_and_the_next(monkeypatch, fresh, seed, beside, kept):
    monkeypatch.setattr(CS.GpuStreamColdWave, "_MCP_ARM_RATE", 0.0 if kept else 9.0)
    monkeypatch.setattr(CS.GpuStreamColdWave, "_MCP_MIN_ROWS", 0)
    with cs.card(monkeypatch, lag=seed % 3) as c:
        w = World(c, seed)
        for p in range(3):
            w.plan()
            for l in range(L):
                w.layer(l, beside, "late" if (seed + p) % 2 else "early")
            w.cold.end_round()
            w.exchange()
        stats = dict(w.cold.stats)
        c.check()
    assert stats["prefetch_hits"] and stats["side_calls"], "copies made ahead, experts fetched after all"
    assert stats["grouped_calls"] and bool(stats.get("beside")) is beside
    assert bool(stats.get("mcp_hits") or stats.get("mcp_miss")) is kept, stats


def test_the_stand_in_sees_a_missing_wait(monkeypatch, fresh):
    """Without the wait for a wave's copies the same passes are named."""
    real = cs.Stream.wait_event
    with cs.card(monkeypatch) as c:
        monkeypatch.setattr(cs.Stream, "wait_event", lambda self, ev: None if self is c.main else real(self, ev))
        w = World(c, 1)
        w.plan()
        with pytest.raises((cs.Race, AssertionError)):
            for l in range(L):
                w.layer(l, False, "late")
            c.check()
