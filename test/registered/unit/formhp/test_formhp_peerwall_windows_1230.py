# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PFBAL ``peer_wall_scale`` in a pass whose windows two rules have split.

A partner measures its time over the whole pass. DeepSeek-V4.1 computes all rows of a prompt in the first half of its layers and a few in the second, and FORMHP-PFLEVEL splits the wide windows of a short prompt: the
prediction covered the 20 narrow windows, the measurement all 40. On the card: 22 ms foretold, 170 measured, a factor of 7.8, held at 3 -- the partners' price for the prompts that came next.

The way here is the server's: ``HostPeerCold.assign`` hands out every window, half of them by a real ``Level.plan``. What the partners "measure" is reckoned beside it, from the same rates. CPU only, one file, plain pytest.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.srt.layers.moe import formhp_pflevel as LV
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

LAYERS, WIDE, T, FEW, ROWS = 40, 20, 2549, 65, 60
PARTNERS = (PC.CARD_P1, PC.CARD_P2)
#: ms: a resident row, an expert's conversion, its wait for the copy, a lookup
RES, CONV, STALL, LOOK = 0.003, 0.05, 0.4, 0.0005


class _E:
    def __init__(self):
        self.sg = self.su = self.sd = 1.0


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (LV.ENV, "FLLIPER_FORMHP_PF_PEER_WALL_SCALE", "FLLIPER_FORMHP_PFBAL_PEER_WORK"):
        monkeypatch.delenv(k, raising=False)


class Rig:
    """A server's host side with two partners whose rates a wide pass has measured."""

    def __init__(self):
        sh = PC.create_local({"layers": LAYERS, "rows": ROWS, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 11_106_816})
        sh.offs[:] = 0
        for c in PARTNERS:
            sh.stats[c, PC.ST_CAP] = 36
        for c in range(3):
            row = sh.stats[c]
            row[PC.ST_VALID] = row[PC.ST_N] = 1.0
            row[PC.ST_H2D], row[PC.ST_CONV], row[PC.ST_STALL], row[PC.ST_COMP], row[PC.ST_RES], row[PC.ST_CET] = 0.5, CONV, STALL, LOOK, RES, 1e-4
        self.sh, self.pc, self.arena = sh, PC.HostPeerCold(sh, layers=LAYERS, stream_all_min=1 << 30), [_E() for _ in range(ROWS)]
        self.pc.bal = PB.PfBal(cuda=False, emit=lambda line: None, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=False)
        self.pc.level = LV.Level(self.pc.n_cards, emit=lambda line: None)
        self.no, self.rng = 0, np.random.default_rng(7)

    def one_pass(self, slower: float = 1.0, *, rows: int = T, wide_by_level: bool = True, empty=(), unsplit=()) -> None:
        """One pass and its end; behind it every partner says what it took: ``slower`` times what the rates give for ALL its windows."""
        pc, bal, self.no = self.pc, self.pc.bal, self.no + 1
        took, total = dict.fromkeys(PARTNERS, 0.0), dict.fromkeys(("host", "peer1", "peer2"), 0)
        for layer in range(LAYERS):
            t = rows if layer < WIDE else FEW
            hit = np.sort(self.rng.choice(ROWS, 40 if layer < WIDE else 6, replace=False))
            cnt = self.rng.integers(1, 200 if layer < WIDE else 4, hit.size)
            counts = {int(r): float(n) for r, n in zip(hit, cnt)}
            if layer in empty:
                counts = {}
            elif layer < WIDE and wide_by_level:
                assert pc.level_on(self.no)
                p = pc.level_plan(layer, hit, cnt, 5.0 + 0.0 * cnt)                    # (a processor too slow to take any: the cards have them all)
                counts = {r: counts[r] for v in p.split.values() for r in v}
            slots = torch.full((4, 2), -1, dtype=torch.int32)
            host = pc.assign(layer, self.no, slots, self.arena, t, stream=bool(counts), n_cold=len(counts), counts_host=counts)
            split = pc.last[layer]
            if host is not None and layer not in unsplit:
                tm = pc.terms_of(layer)
                bal.window(layer, 0.0, 0.010, 0.010, pc.finish_of(layer), tm.rt if tm is not None else 0.0, tm)
            for c in PARTNERS:
                mine = split.get(c, ())
                took[c] += RES * t + len(mine) * (CONV + STALL) + LOOK * sum(counts[r] for r in mine)
            for c, name in enumerate(total):
                total[name] += len(split.get(c, ()))
        assert all(total[f"peer{c}"] >= PC.MIN_RATE_EXPERTS for c in PARTNERS) or rows < PC.MIN_RATE_ROWS
        kw = {"windows": LAYERS} if "windows" in PB.PfBal.end_round.__kwdefaults__ else {}
        self.line = bal.end_round(round_no=self.no, tokens=rows, wall_ms=100.0, mode="routed", split=total, resident={}, host_meas_ms=1.0, host_ingress_ms=1.0, rates=pc._tab, blob_bytes=11_106_816,
                                  peers_cold_room=0, **kw)
        for c in PARTNERS:                                                              # (the host reads it with the next pass's rates)
            row = self.sh.stats[c]
            row[PC.ST_M_RES], row[PC.ST_M_COLD], row[PC.ST_M_TOK] = 0.7 * slower * took[c], 0.3 * slower * took[c], rows
            row[PC.ST_M_N] += 1

    @property
    def factor(self):
        return [self.pc.bal.peer_scale[c] for c in PARTNERS]

    @property
    def samples(self):
        return [self.pc.bal.peer_scale_n[c] for c in PARTNERS]


def test_a_pass_of_which_this_split_saw_half_the_windows_leaves_the_factor_at_one():
    """RED before: the factor stands at its bound of 3 after the second pass."""
    rig = Rig()
    rig.one_pass()
    assert sum(1 for l in range(LAYERS) if rig.pc.terms_of(l) is not None) == LAYERS - WIDE      # the case itself: a prediction of this split for 20 of 40
    for _ in range(6):
        rig.one_pass()
    assert rig.samples == [6, 6]
    assert rig.factor == pytest.approx([1.0, 1.0], abs=0.01)
    assert [rig.pc.bal.peer_ratio[c] for c in PARTNERS] == pytest.approx([1.0, 1.0], abs=0.01)


def test_short_passes_alone_bring_a_wrong_factor_down():
    rig = Rig()
    rig.pc.bal.peer_scale = [1.0, 3.0, 3.0]
    seen = []
    for _ in range(12):
        rig.one_pass()
        seen.append(rig.factor[0])
    assert seen == sorted(seen, reverse=True) and rig.samples == [11, 11]
    assert rig.factor == pytest.approx([1.0, 1.0], abs=0.06)


def test_a_partner_that_is_slower_is_still_found_out_by_short_passes():
    rig = Rig()
    for _ in range(16):
        rig.one_pass(slower=2.0)
    assert rig.factor == pytest.approx([2.0, 2.0], abs=0.05)


def test_a_window_that_streams_nothing_counts_with_what_the_partners_have_themselves():
    rig = Rig()
    for _ in range(4):
        rig.one_pass(empty=(3, 11, 25))
    assert rig.samples == [3, 3] and rig.factor == pytest.approx([1.0, 1.0], abs=0.01)


def test_a_pass_with_a_window_nobody_priced_is_no_sample(monkeypatch):
    rig = Rig()
    for _ in range(3):
        rig.one_pass(unsplit=(30,))
    assert rig.samples == [0, 0] and rig.factor == [1.0, 1.0] and not rig.pc.bal._work_pred
    whole = rig.pc.bal.terms

    def terms(tab, t, counts, **kw):
        if t == T:
            raise ValueError("no price")
        return whole(tab, t, counts, **kw)

    monkeypatch.setattr(rig.pc.bal, "terms", terms)
    for _ in range(3):
        rig.one_pass()                                                                  # the pass goes on, the factor stays
    assert rig.samples == [0, 0] and rig.factor == [1.0, 1.0]


def test_a_pass_of_a_few_rows_prices_nothing_and_nothing_of_a_pass_that_broke_off_is_left():
    rig = Rig()
    rig.one_pass(rows=PC.MIN_RATE_ROWS - 1)
    assert rig.pc.bal._others_at is None and rig.samples == [0, 0]
    rig.one_pass()
    rig.pc.bal._others[39] = [0.0, 1e6, 1e6]                                            # a pass that never came to its end
    rig.one_pass()
    rig.one_pass()
    assert rig.factor == pytest.approx([1.0, 1.0], abs=0.01) and not rig.pc.bal._others


def test_the_partners_own_clock_is_held_against_the_mean_of_all_windows():
    """``_work_pred``: the stamps are a mean over the layers, so the price beside them is one, too, without the extra time it teaches."""
    rig = Rig()
    rig.one_pass()
    plain = rig.pc.bal._work_pred[1]
    more = Rig()
    more.pc.bal._cards(3)
    more.pc.bal.work_extra = [0.0, 2.0, 2.0]
    more.one_pass()
    for c in PARTNERS:
        ms = float(rig.sh.stats[c, PC.ST_M_RES] + rig.sh.stats[c, PC.ST_M_COLD]) / LAYERS
        assert plain[c][0] == pytest.approx(ms, rel=0.01)
        ms = float(more.sh.stats[c, PC.ST_M_RES] + more.sh.stats[c, PC.ST_M_COLD]) / LAYERS
        assert more.pc.bal._work_pred[1][c][0] == pytest.approx(ms, rel=0.01)


def test_a_pass_split_by_one_rule_alone_is_what_it_was():
    rig = Rig()
    for _ in range(4):
        rig.one_pass(slower=1.5, wide_by_level=False)
    assert rig.samples == [3, 3] and all(1.3 < f <= 1.5 for f in rig.factor)
