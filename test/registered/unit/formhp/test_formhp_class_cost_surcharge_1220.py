# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 v11: the class balance of the external cards, with the numbers of the two boots of 20.12.2026.

1-Mio boot e4e2e99101 (x4 = 1069 expert-layers, 38.18 a layer): ``FORMHP-PFSEAT ... seat3[sm70_nvfp4_fp16/fp16/slowlink]=rows:6862/109900,...,
host_ms:67.7+35.4,arr_ms:345.8,marg_ms:103.1*`` and ``FORMHP-PFSEAT-FIT ... slowlink: seed 1.42 us/row -> fit 10.76 us/row + 3045 us/chunk (n=1172 t=14.2
PASS) ... share seed 0.15 -> measured 0.909``. The next plan (c20bfdd17a) priced the x4 per hit row with it: ``before [(0.45, 0.0), (0.31, 11.27)]
-> after [(0.61, 0.0), (0.0, 0.6)]; chosen expert-layers [1666, 44] (neutral [855, 855])``. Measured afterwards: ``seat3[...slowlink]=rows:152/96852,
...,host_ms:77.1+23.0,arr_ms:393.2,marg_ms:100.1*`` -- 45x fewer hit rows, the same marginal: the seat costs per ROUND, not per row.

(b) the compact seat is priced by its measured round surcharge (mean ``marg_ms`` per prefill round) -- placement-independent, so shown and never weighed;
(c) the step limit bounds the outflow of EVERY external card per plan (before: only the first card's). CPU only."""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt.formhp_topology import PeerCard  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

X16, X4 = "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
CARDS = [PeerCard(link_gbs=20.45), PeerCard(link_gbs=20.45), PeerCard(kernel="sm70_nvfp4_fp16", act_dtype="fp16", link_gbs=11.1, compute_gbs=40.0),
         PeerCard(kernel="sm70_nvfp4_fp16", act_dtype="fp16", link_gbs=3.3, compute_gbs=40.0)]
L, E = 28, 512
#: the c20bfdd17a plan: the TP cards hold 1454 + 2 x 5586 expert-layers, the two V100s 1710 of the 3430 each buys (FORMHP-V100-SLOT x1.1765)
START, TAKE, CAPS = 1454 + 2 * 5586, 1710, (3430, 3430)
#: FORMHP-CLASS-COST ON of c20bfdd17a: the measured class costs per lookup
COSTS = [cc.ClassCost(X16, 132.4, 2.772, "lookups", 490.0, "c20bfdd17a", "measured"), cc.ClassCost(X4, 199.9, 2.921, "lookups", 360.0, "c20bfdd17a", "measured")]
#: the c20bfdd17a plan's per-row prefill price of the x4 (from the 1-Mio boot's fit): what (b) replaces
OLD_PRICE = dict(us_per_row=[None, 10.76], chunk_tokens=4096, share=0.90894, round_us=26600.0, tok_s=1891.0)


@pytest.fixture(autouse=True)
def _isolate_live_terms():
    cc.PF_TERMS[:] = [{}]
    cc.PF_LIVE[:] = []
    yield
    cc.PF_TERMS[:] = [{}]
    cc.PF_LIVE[:] = []


def _heat(seed=7):
    return np.random.default_rng(seed).gamma(0.5, 1.0, size=(L, E)) + 0.01


def _boot(path, *, x4_rows, x4_spin, x4_pull, x16_rows, x16_spin, x16_pull, tokens, rounds=16, npl=1.57, seed=0, persist=True):
    """A boot's PFSEAT rounds as the two boots logged them (serial collect: the x16 is read first, the x4 last -- the critical seat)."""
    rng = np.random.default_rng(seed)
    clock = cc.PrefillClock(CARDS, 2, "k", bytes_row=2 * 768 + 80 + 4 * 768, persist=persist, path=path, counts_fn=lambda: {2: 59.5, 3: npl}, layers=L)
    clock.side = False
    for r in range(rounds):
        j = float(rng.normal(0.0, 1.0))
        clock.on_round({"round": r, "tokens": tokens, "chunks": 56, "wall_ms": 600.0,
                        "seat_ms": {2: {"spin_ms": x16_spin, "pull_ms": x16_pull, "full_rows": float(x16_rows)},
                                    3: {"spin_ms": x4_spin + j, "pull_ms": x4_pull, "hit_rows": float(x4_rows * (1.0 + 0.02 * j)), "dense_rows": float(x16_rows)}}})
    clock.dec_busy_s, clock.dec_rounds = 30.0, 1200
    return clock


def _boot_1mio(path=None, **kw):
    return _boot(path, x4_rows=6862, x4_spin=67.7, x4_pull=35.4, x16_rows=108948, x16_spin=91.6, x16_pull=32.3, tokens=3891, npl=38.18, **kw)


def _boot_c20(path=None, **kw):
    return _boot(path, x4_rows=152, x4_spin=77.1, x4_pull=23.0, x16_rows=96852, x16_spin=104.3, x16_pull=27.3, tokens=3459, npl=1.57, **kw)


def test_the_compact_seat_costs_per_round_with_the_numbers_of_both_boots_and_is_priced_by_its_round_surcharge(tmp_path):
    path = str(tmp_path / "seed.json")
    a = _boot_1mio(persist=False).measured()["round_surcharge"][X4]
    b_clock = _boot_c20(path)
    b = b_clock.measured()["round_surcharge"][X4]
    assert abs(a["marg_ms"] - 103.1) < 1.0 and abs(a["hit_rows"] - 6862) < 0.02 * 6862 and a["rounds"] == 16
    assert abs(b["marg_ms"] - 100.1) < 1.0 and abs(b["hit_rows"] - 152) < 5
    # the model against the measurement: the surcharge measured at 45x the hit rows prices the other placement within 5 % -- the per-row price of the 1-Mio
    # boot's fit (10.76 us per hit row, PASS t=14.2) predicted the two placements 72 ms apart, they were 3 ms apart
    assert abs(a["marg_ms"] - b["marg_ms"]) / b["marg_ms"] < 0.05
    per_row_gap_ms = 10.76 * (a["hit_rows"] - b["hit_rows"]) / 1e3
    assert per_row_gap_ms > 70.0 and abs(per_row_gap_ms - (a["marg_ms"] - b["marg_ms"])) > 60.0
    lines = []
    b_clock.emit = lines.append
    b_clock._fit_line()                                                         # the FIT line names the price and writes the store
    assert re.search(r"slowlink: PRICE round surcharge (99|100)\.\d ms per prefill round \(16 rounds", lines[0]) and "placement-independent: shown, not weighed" in lines[0], lines[0]
    pp = cc.prefill_price_for(CARDS, 2, hidden=768, top_k=10, chunk_tokens=4096, key="k", path=path)
    assert pp is not None and pp.active()
    assert pp.us_per_row[1] is None and abs(pp.surcharge_ms[1] - 100.1) < 1.0 and abs(pp.surcharge_tokens[1] - 3459) < 1.0   # no price per hit row any more
    assert pp.seed_us_per_row[1] is not None                                    # the link seed stays shown
    assert "MEASURED round surcharge" in pp.describe() and "compact seats [3]: measured round surcharge" in pp.src["rows"]


def test_a_round_surcharge_never_moves_an_expert_it_is_shown_not_weighed(tmp_path):
    path = str(tmp_path / "seed.json")
    _boot_c20(path)._fit_line()
    pp = cc.prefill_price_for(CARDS, 2, hidden=768, top_k=10, chunk_tokens=4096, key="k", path=path)
    wm = cc.WindowModel(_heat(), top_k=10, rows=4)
    base = [855, 855]
    for step in (0.25, 1.0):
        with_pp = cc.ExternalBalance(wm, COSTS, step=step, prefill=pp)
        without = cc.ExternalBalance(wm, COSTS, step=step, prefill=None)
        assert with_pp.prefill is not None
        assert with_pp.split(CAPS, TAKE, START, scale=float(L), seq=base) == without.split(CAPS, TAKE, START, scale=float(L), seq=base)
    a0 = START / float(L)
    n4 = 855 / float(L)
    assert with_pp.prefill_us(1, a0, n4) == 0.0                                 # not in the minimax
    parts = with_pp.parts_us(a0, [855 / float(L), n4])
    assert parts[1][1] > 0.0 and parts[0][1] == 0.0                             # shown: the x4 carries its surcharge, the x16 (full, unmeasured) nothing


def test_the_step_limit_bounds_the_outflow_of_every_external_card():
    """c20bfdd17a "chosen expert-layers [1666, 44] (neutral [855, 855])": with the per-row price the x4 lost 95 % in one plan -- the bound held only the FIRST card.
    Now every card keeps at least (1 - step) of its neutral count per plan, both directions; step 1.0 shows what the bound holds back."""
    wm = cc.WindowModel(_heat(), top_k=10, rows=4)
    base = [855, 855]
    old = cc.PrefillPrice(**OLD_PRICE, hit_q=[None, 0.002533], full=[False, False])
    free = cc.ExternalBalance(wm, COSTS, step=1.0, prefill=old).split(CAPS, TAKE, START, scale=float(L), seq=base)
    held = cc.ExternalBalance(wm, COSTS, step=0.25, prefill=old).split(CAPS, TAKE, START, scale=float(L), seq=base)
    assert sum(free) == sum(held) == TAKE
    assert free[1] < 0.75 * 855 - 28                                            # unbounded the x4 drains (the c20bfdd17a plan: 44)
    assert held[1] >= int(0.75 * 855) - 1 and held[0] <= 855 + int(0.25 * 855) + 1   # bounded: at most a quarter of its neutral count leaves the x4
    # the other direction stays bounded as before: an expensive x16 gives up at most a quarter
    rev = [cc.ClassCost(X16, 199.9, 2.921, "lookups", 360.0, "swapped", "measured"), cc.ClassCost(X4, 60.0, 0.5, "lookups", 490.0, "swapped", "measured")]
    r = cc.ExternalBalance(wm, rev, step=0.25, prefill=None).split(CAPS, TAKE, START, scale=float(L), seq=base)
    assert r[0] >= int(0.75 * 855) - 1 and sum(r) == TAKE
    assert "both directions" in (cc.step_limit.__doc__ or "")


def test_a_boot_without_enough_rounds_keeps_the_previous_surcharge(tmp_path):
    path = str(tmp_path / "seed.json")
    _boot_c20(path)._fit_line()
    short = _boot_c20(path, rounds=3, persist=False)                            # too few rounds this boot: the previous boot's surcharge stays
    m = short.measured()
    assert m["round_surcharge"][X4]["kept"] is True and abs(m["round_surcharge"][X4]["marg_ms"] - 100.1) < 1.0
