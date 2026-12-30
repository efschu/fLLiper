"""formhp-central-1118 ii (P2B52 a5ab78fa77 breitdec: V100 x4 2280 free rows, yet 30 CPU experts in
every decode round, short_layers=1 short_rows=35): the heat ladder took the globally coldest 5090 experts and emptied one layer below what the partners'
rows of that layer hold. The ladder now keeps per layer at least the experts the partners cannot take (``floors``)."""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

import test_formhp_roomprice_1103 as rp  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402


def _costs(ar, cheap_layer):
    rng = random.Random(1)
    return {l: [(0.0 if l == cheap_layer else 10.0) + rng.random() for _ in range(200)] for l in ar.layer_rows}


def test_ii_without_a_floor_the_cheap_layer_is_emptied_with_it_it_keeps_its_floor_at_every_level():
    ar = rp._arena(L=8)
    ar.set_ladder(_costs(ar, 0))
    low = min(ar._ladder)
    assert ar.rows_of(0, low) <= ke.MIN_HOST_SLOTS + 1          # the old ladder: layer 0 gives everything first
    ar.set_ladder(None)
    fl = {0: 50}
    assert ar.set_ladder(_costs(ar, 0), floors=fl) is None
    boot_total = sum(int(b) for b in ar.layer_rows.values())
    spare = sum(max(0, int(b) - ke.MIN_HOST_SLOTS) for l, b in ar.layer_rows.items() if l != 0) + max(0, ar.layer_rows[0] - 50)
    held = 0
    for k in sorted(ar._ladder):
        drop = boot_total - sum(ar.uniform_rows_of(l, k) for l in ar.layer_rows)
        if drop <= spare:                                       # the other layers can pay this level: layer 0 keeps its floor
            assert ar.rows_of(0, k) >= min(50, ar.layer_rows[0]), k
            held += 1
    assert held >= len(ar._ladder) // 2
    for k in sorted(ar._ladder):                                 # every level gives up EXACTLY the uniform depth's rows (P2B55 OOM: the byte arithmetic needs it)
        assert sum(ar.rows_of(l, k) for l in ar.layer_rows) == sum(ar.uniform_rows_of(l, k) for l in ar.layer_rows), k


def test_ii_a_floor_no_level_can_keep_is_priced_last_and_the_totals_stay_exact():
    ar = rp._arena(L=8)
    big = {l: 10 ** 6 for l in ar.layer_rows}                   # every layer's floor = its boot rows: the ladder may not forbid them
    assert ar.set_ladder(_costs(ar, 0), floors=big) is None
    for k in sorted(ar._ladder):
        assert sum(ar.rows_of(l, k) for l in ar.layer_rows) == sum(ar.uniform_rows_of(l, k) for l in ar.layer_rows), k


def test_ii_the_driver_floor_is_experts_less_usable_partner_rows():
    import test_formhp_central_1118 as ct

    SC = ct.SC
    tier = [[ct.H] * 4 + [ct.P1] * 2 + [ct.V1] * 2]
    d = ct._drv(tier, [[0, 1, 2, 3, 0, 1, 0, 1]], [[1.0] * 8], {ct.H: 5, ct.P1: 3, ct.V1: 3})
    assert SC.CascadeSwapDriver.host_floor_rows(d) == {0: 8 - (3 - 1) - (3 - 1)}
    d._nackq = {(0, ct.V1): frozenset({2})}                     # a withheld V100 home is no usable row
    assert SC.CascadeSwapDriver.host_floor_rows(d) == {0: 5}


def test_ii_switch_and_wiring():
    assert ke.ladder_peer_floor_on()
    os.environ["FLLIPER_FORMHP_LADDER_PEER_FLOOR"] = "0"
    try:
        assert not ke.ladder_peer_floor_on()
    finally:
        del os.environ["FLLIPER_FORMHP_LADDER_PEER_FLOOR"]
    import inspect

    assert "ex.peer_floor = drv.host_floor_rows" in inspect.getsource(ke)
    assert "floors=floors" in inspect.getsource(ke.HostKvElastic.refresh_ladder)


def test_nemochonk_1223_below_every_floor_the_layers_give_alike():
    """The price "last" was one number for every row (1e300 + i == 1e300): with every layer below its floor the ladder emptied them one after the other from layer 0 (Qwen 23.12.:
    layers 0-6 without a 5090 row, 478 of 766 experts without a place on a partner card of THEIR layer). MUTANT: the old price -> the first layers at MIN_HOST_SLOTS."""
    ar = rp._arena(L=8)
    big = {l: 10 ** 6 for l in ar.layer_rows}
    assert ar.set_ladder(_costs(ar, 0), floors=big) is None
    boot = ar.layer_rows
    for k in sorted(ar._ladder):
        gone = [int(boot[l]) - ar.rows_of(l, k) for l in boot]
        room = [int(boot[l]) - min(ke.MIN_HOST_SLOTS, int(boot[l])) for l in boot]
        assert max(gone) - min(g for g, r in zip(gone, room) if g < r or r == max(room)) <= 1 or all(g == r for g, r in zip(gone, room)), (k, gone)
    # some layers above their floor: they pay first, down to it; the rest is shared
    fl = {l: (0 if l < 4 else 10 ** 6) for l in boot}
    ar.set_ladder(None)
    assert ar.set_ladder(_costs(ar, 7), floors=fl) is None
    k = max(ar._ladder) - 5                                     # 40 rows: the four free layers have them
    assert all(ar.rows_of(l, k) == boot[l] for l in range(4, 8)) and sum(int(boot[l]) - ar.rows_of(l, k) for l in range(4)) == 40
