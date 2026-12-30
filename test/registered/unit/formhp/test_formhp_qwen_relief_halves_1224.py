# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PFRELIEF-HALVES: a 3080's block of relieved experts for 96 a share, laid as two halves, takes 394 MiB of the card and not 450.

With 96 experts a layer and card both V100s can sit a wide pass out (measured at a full cache, the 5090 waited for V100a in 13.8 of the 13.9 us a row it stood). In one piece no weight field of 192 slots fits the
119 idle MiB of the exchange window; half a field does. The 3080s had 587 MiB free at a full cache: 404 would be left, now 460.

  * the figures at the device's sizes, from the real codec and the real choice of fields; 144 slots stay as they were, the switch gives the old layout;
  * the real partner side (:class:`PfReliefPeer`) over the real lander: every expert of every layer is read as it was landed, also while the next layer's share lands beside it; no share lies across
    the middle; a release, a rebuild, the booking and the guard page work as before;
  * the real host and three partner cards: the pass's sum is the unrelieved one, bit for bit;
  * how many cold experts the 5090 may keep so that both V100s sit out is a number of its own, turned in the running server;
  * the price of a pass on a 3080 leaves the whole width;
  * counter-checks: slots counted through the whole block, shares placed one behind the other, one half's plan for both -- each fails these assertions."""
from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_pf_relief_1121 as rt
import test_formhp_qwen_first_wide_prompt_1223 as W
import test_formhp_qwen_relief_wavefront_1223 as q9
import test_formhp_qwen_sit_out_part_1223 as S
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.srt.layers.moe.formhp_swap_codec import MarlinPayloadCodec
from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_peervram_1102 import _clean  # noqa: F401 -- the module's reset, also here
from test_formhp_qwen_first_wide_prompt_1223 import nvfp4  # noqa: F401 -- the fixture
from test_formhp_qwen_sit_out_part_1223 import rigs  # noqa: F401 -- the fixture

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")
MIB = 1 << 20
IDLE = 119 * MIB                                                  # what lies idle in a 3080's exchange window with four partners (the boot's line)


def _codec(h, i):
    f8 = torch.float8_e4m3fn
    return MarlinPayloadCodec.from_block(MarlinExpertBlock(
        w13=torch.zeros(1, h // 16, 4 * i, dtype=torch.int32), w2=torch.zeros(1, i // 16, 2 * h, dtype=torch.int32), s13=torch.zeros(1, h // 16, 2 * i, dtype=f8),
        s2=torch.zeros(1, i // 16, h, dtype=f8), gs13=torch.zeros(1, 1, dtype=torch.float32), gs2=torch.zeros(1, 1, dtype=torch.float32)))


# ---------------------------------------------------------------------------------------------------------------------
# the figures at the device's sizes
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("slots, halves, half, own", [(144, "1", 0, 267), (168, "1", 84, 328), (192, "1", 96, 394), (168, "0", 0, 394), (192, "0", 0, 450)])
def test_what_a_block_takes_of_a_3080(nvfp4, monkeypatch, slots, halves, half, own):  # noqa: F811
    monkeypatch.setenv(pr.ENV_HALVES, halves)
    codec = _codec(2560, 640)
    la = pr.MarlinLander(torch.device("cpu"), slots, torch.zeros(IDLE, dtype=torch.uint8))
    la.share = slots // 2
    la.ensure(codec)                                              # (the fields are not touched: address space, no memory)
    total = slots * sum(int(nb) for _o, nb in codec.offsets.values())
    assert la.half == half and abs(la.own_bytes() / MIB - own) < 1.0
    assert abs(la.own_bytes() + la.laid_bytes() - total) <= 16 * slots and 0 < la.laid_bytes() <= IDLE
    lo, hi = la.spare.data_ptr(), la.spare.data_ptr() + la.spare.numel()
    seen = []
    for k, blk in enumerate(la.blocks or (la.block,)):
        assert blk.num_experts == (half or slots) and blk.hidden == 2560 and blk.inter == 640
        for f in codec.fields:
            t = getattr(blk, f)
            a, b = t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()
            assert t.is_contiguous() and ((lo + 4096 <= a and b <= hi - 4096) == ((f"{f}.{k}" if half else f) in la.in_spare))
            seen.append((a, b))
    seen.sort()
    assert all(b <= c for (_a, b), (c, _d) in zip(seen, seen[1:]))                             # no two fields share a byte


def test_a_share_that_may_be_larger_than_a_half_leaves_the_block_whole(nvfp4):  # noqa: F811
    for share, slots, half in ((96, 192, 96), (97, 192, 0), (0, 192, 0), (96, 191, 0)):        # (0: nobody said how large a share gets -- the host card's own block)
        la = pr.MarlinLander(torch.device("cpu"), slots, torch.zeros(IDLE, dtype=torch.uint8))
        la.share = share
        la.ensure(_codec(2560, 640))
        assert la.half == half and len(la.blocks) == (2 if half else 0)


def test_the_block_of_96_a_share_leaves_a_3080_its_whole_width(monkeypatch):
    """Card 1 at a full cache: 587 MiB free with 144 slots (267 MiB of its own)."""
    more = 394 - 267
    rows, _amax = W._boot(monkeypatch, free=587 - more, block=394)
    assert rows == 14336 and 587 - more >= 450
    assert 587 - (450 - 267) < 410                                                             # in one piece: at the hard line


# ---------------------------------------------------------------------------------------------------------------------
# the real partner side over the real lander
# ---------------------------------------------------------------------------------------------------------------------
SHARES = {0: [1, 2, 3], 1: [4, 5], 2: [6, 7, 8, 9], 3: [0, 10, 11, 1]}


def _window():
    """The idle part of a window that holds of a block of 8 small experts what the 3080's holds of 192: the second weight field not in one piece, half of it and the scales."""
    return int(8 * int(W._codec().offsets["w2"][1]) * 119 / 150) + 2 * 4096


def _value(blk, slot):
    """What a block holds in one slot, field by field."""
    return sum((k + 1) * int(getattr(blk, f)[slot].reshape(-1).view(torch.uint8).to(torch.int64).sum()) for k, f in enumerate(("w13", "w2", "s13", "s2"))) % 100_003


def _tier_fn(blk, h, slots, w):
    out = torch.zeros(h.shape[0], h.shape[1], dtype=torch.float32)
    for r in range(slots.shape[0]):
        for c in range(slots.shape[1]):
            if int(slots[r, c]) >= 0:
                out[r] += float(w[r, c]) * _value(blk, int(slots[r, c]))
    return out


def _run(monkeypatch, halves, window_bytes, passes=2):
    """Two passes over four layers -> per window: the sums before and behind the look ahead."""
    monkeypatch.setenv(pr.ENV_HALVES, halves)
    p, row = W._peer(monkeypatch, W._Led(), torch.zeros(window_bytes, dtype=torch.uint8), slots=8)
    p.tier_fn = _tier_fn
    out, at = [], []
    for rnd in range(1, 1 + passes):
        for layer, exps in SHARES.items():
            p.table.write_row(layer, p._seq(rnd, layer), 1, [(e, 1, e) for e in exps])
            p.table.arm_row(layer, p._seq(rnd, layer))
        for layer, exps in SHARES.items():
            st = p.begin(rnd, layer)
            ids = torch.tensor([exps, exps[::-1]], dtype=torch.int32)
            w = torch.arange(1, ids.numel() + 1, dtype=torch.float32).view(ids.shape)
            a = p.apply(st, torch.zeros(2, 4), ids, w)                                         # behind it the next layer's share lands
            b = p.apply(st, torch.zeros(2, 4), ids, w)
            out.append((a, b))
            at.append((st.first, st.end))
            p.end_window(rnd, layer)
    return p, out, at


def test_every_expert_is_read_as_it_was_landed_while_the_next_share_lands_beside_it(nvfp4, monkeypatch):  # noqa: F811
    window = _window()
    p, got, at = _run(monkeypatch, "1", window)
    q, want, _at = _run(monkeypatch, "0", window)
    assert p.lander.half == 4 and len(p.lander.blocks) == 2 and q.lander.half == 0 and q.lander.blocks == ()
    for (a, b), (c, d) in zip(got, want):
        assert torch.equal(a, b) and torch.equal(a, c) and torch.equal(c, d) and float(a.abs().sum()) > 0
    codec = W._codec()                                                                         # ... and against the records themselves
    recs = W._records(codec, 12, 2)
    one = {e: sum((k + 1) * int(r[codec.offsets[f][0]: codec.offsets[f][0] + codec.offsets[f][1]].to(torch.int64).sum()) for k, f in enumerate(("w13", "w2", "s13", "s2"))) % 100_003
           for e, r in enumerate(recs)}
    exps = SHARES[2]
    assert float(got[2][0][0, 0]) == sum((i + 1) * one[e] for i, e in enumerate(exps))
    assert all(a // 4 == (b - 1) // 4 for a, b in at) and {a for a, _b in at} == {0, 4}        # each share in one half, the halves in turn
    assert p.stats["beside"] == p.stats["ahead"] == 2 * 3                                      # every share but a pass's first was loaded beside the one before
    assert p.lander.in_spare and all(n[-2:] in (".0", ".1") for n in p.lander.in_spare)


def test_release_rebuild_booking_and_guard(nvfp4, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setenv(pr.ENV_HALVES, "1")
    monkeypatch.setattr(pr, "LOG_EVERY_S", 0.0)
    led = W._Led()
    window = torch.zeros(_window(), dtype=torch.uint8)
    p, row = W._peer(monkeypatch, led, window, slots=8)
    p.tier_fn = _tier_fn
    for layer, exps in SHARES.items():
        row(layer, exps)
    with caplog.at_level("INFO", logger=pr.logger.name):
        assert p.begin(1, 0) is not None
    own = p._block_mib()
    assert "BLOCK 8 slots in two halves" in caplog.text and p.lander.half == 4
    assert abs(own - p.lander.own_bytes() / MIB) < 1e-9 and abs(led.entries[pr.COLD_RING_ITEM].mib + own - 506.0) < 1e-9
    p.end_window(1, 0)
    assert p.release_block("a stage") > 0.0 and p.lander.block is None and p.lander.blocks == () and p.lander.half == 0 and led.entries[pr.COLD_RING_ITEM].mib == 506.0
    assert p.begin(1, 1) is not None and p.lander.half == 4 and p._staged.first == 0           # a new block, from its first half on
    p.end_window(1, 1)
    window[7] = 1                                                                              # somebody reaches into its guard page
    with caplog.at_level("ERROR", logger=pr.logger.name):
        for layer in (2, 3):
            p.begin(1, layer)
            p.end_window(1, layer)
    assert "GUARD: 1 bytes" in caplog.text and p.lander.spare is None and p.lander.block is None
    row(0, SHARES[0])
    assert p.begin(1, 0) is not None and p.lander.half == 0 and p.lander.in_spare == ()        # the card's own memory, in one piece


def test_a_share_across_the_middle_is_refused_by_name(nvfp4):  # noqa: F811
    codec = W._codec()
    la = pr.MarlinLander(torch.device("cpu"), 8, torch.zeros(_window(), dtype=torch.uint8))
    la.share = 4
    la.ensure(codec)
    recs = W._records(codec, 3, 1)
    assert la.half == 4 and la.block_at(5) == (la.blocks[1], 1) and la.land(recs, codec, 5) == la.land(recs, codec, 0) > 0
    with pytest.raises(pr.PfReliefError, match="across the middle"):
        la.land(recs, codec, 2)


@pytest.mark.parametrize("fault", ["global slots", "one behind the other", "one plan"])
def test_counter_check(nvfp4, monkeypatch, fault):  # noqa: F811
    """Each fault would compute with a wrong expert; the assertions above see it (or the lander refuses it by name)."""
    window = _window()
    _q, want, _at = _run(monkeypatch, "0", window)
    if fault == "global slots":                                                                # the kernel is given the second half's experts by their number in the whole block
        real = pr.PfReliefPeer.apply

        def apply(self, st, h, ids, w):
            if st.first:
                st.lut = torch.where(st.lut >= 0, (st.lut + 1) % 4, st.lut)
            return real(self, st, h, ids, w)

        monkeypatch.setattr(pr.PfReliefPeer, "apply", apply)
    elif fault == "one behind the other":                                                      # as in a block in one piece
        monkeypatch.setattr(pr.PfReliefPeer, "_place", lambda self, n: (0, True) if self._staged is None else ((self._staged.end, True) if self._staged.end + n <= self.slots else (0, False)))
    else:                                                                                      # both halves land with the first one's addresses
        ensure = pr.MarlinLander.ensure

        def spoil(self, codec):
            blk = ensure(self, codec)
            if self.half:
                self.plans = (self.plans[0], self.plans[0])
            return blk

        monkeypatch.setattr(pr.MarlinLander, "ensure", spoil)
    try:
        _p, got, _at = _run(monkeypatch, "1", window)
    except pr.PfReliefError as exc:
        assert fault == "one behind the other" and "across the middle" in str(exc)
        return
    assert not all(torch.equal(a, c) and torch.equal(b, c) for (a, b), (c, _d) in zip(got, want))


# ---------------------------------------------------------------------------------------------------------------------
# the real host and three partner cards
# ---------------------------------------------------------------------------------------------------------------------
class _Halves(rt._Lander):
    """The rig's stand-in block, laid as two."""

    def __init__(self, slots):
        super().__init__(slots)
        self.half, self.share, self.used = slots // 2, 0, set()

    def ensure(self, codec):
        if self.block is None:
            self.blocks = ([None] * self.half, [None] * self.half)
            self.block = self.blocks[0]
        return self.block

    def block_at(self, first):
        return self.blocks[int(first) // self.half], int(first) % self.half

    def land(self, recs, codec, first=0):
        blk, at = self.block_at(first)
        assert at + len(recs) <= self.half
        blk[at: at + len(recs)] = [(int(r[0]), int(r[1])) for r in recs]
        self.used.add(int(first) // self.half)
        self.lands += 1
        return 2 * len(recs)


@pytest.mark.parametrize("T, cuts", [(21, [8]), (40, [16]), (61, [16, 32])])
def test_the_pass_has_the_same_sum_with_the_partners_block_in_two_halves(rigs, monkeypatch, T, cuts):  # noqa: F811
    monkeypatch.setenv(pr.ENV_SIT_OUT_COLD, "0")
    toy, x, want = S._reference(rigs, T)
    r = rigs(slots=8)
    r.rp.lander, r.rp.slots = _Halves(16), 16
    for _ in range(2):
        assert torch.equal(q9._wave(r, toy, x, cuts), want) and not r.errors
    assert r.rl.promised(r.rl._pass[0]) == (S.FAST, S.SLOW) and r.looked[S.FAST] == r.looked[S.SLOW] == []
    assert r.rp.lander.used == {0, 1} and r.rp.stats["windows"] == 2 * S.L


# ---------------------------------------------------------------------------------------------------------------------
# how many cold experts the 5090 may keep
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("few, sat", [("1", (S.SLOW,)), ("2", (S.FAST, S.SLOW)), (None, (S.FAST, S.SLOW)), ("x", (S.FAST, S.SLOW))])
def test_a_few_cold_experts_with_the_host_do_not_bring_the_fast_seat_back(rigs, monkeypatch, few, sat):  # noqa: F811
    """Six places a layer for 3 + 2 relieved experts and 2 cold ones: one a layer stays with the host when both sit out."""
    T, cuts = 40, [16]
    toy, x, want = S._reference(rigs, T)
    r = rigs(slots=6)
    monkeypatch.delenv(pr.ENV_SIT_OUT_COLD_N, raising=False)
    if few is not None:
        monkeypatch.setenv(pr.ENV_SIT_OUT_COLD_N, few)
    assert torch.equal(q9._wave(r, toy, x, cuts), want) and not r.errors
    assert r.rl.promised(r.rl._pass[0]) == sat and (sum(ln[1] for ln in r.host.cold_stream.calls) > 0) == (len(sat) == 2)
    monkeypatch.setenv(pr.ENV_SIT_OUT_COLD_N, "1")                                             # turned between two passes
    assert torch.equal(q9._wave(r, toy, x, cuts), want) and r.rl.promised(r.rl._pass[0]) == (S.SLOW,)


def test_the_switches():
    from flliper.srt import environ, formhp_pf2b_switches as sw

    assert {pr.ENV_HALVES, pr.ENV_SIT_OUT_COLD_N} <= set(sw.NAMES)
    assert pr.sit_out_cold_n({}) == environ.envs.FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD_N.get() == 8 and pr.sit_out_cold_n({pr.ENV_SIT_OUT_COLD_N: "0"}) == 1
    assert pr.halves_on({}) and not pr.halves_on({pr.ENV_HALVES: "0"}) and math.isclose(192 * 2_764_800 / MIB, 506.25)
