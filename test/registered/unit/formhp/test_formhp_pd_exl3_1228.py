# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the experts' kernel of the format exl3 (formhp_pd_exl3): an expert with few rows goes through the packed kernel, the others are unpacked, everybody once and at his own rows; and from how many rows
on that pays is measured. The kernels themselves are played here (test_formhp_pd_card_1228 has them on a card)."""
import logging
import types

import pytest
import torch
from test_formhp_pd_supply_1228 import routing

from flliper.srt import formhp_pd_exl3 as X
from flliper.srt.formhp_pd_supply import Lanes

HID, INTER = 32, 48
TILES = ((33, 256, 64), (17, 32, 32), (1, 16, 16))


def kernel(slots, launched):
    """``Together`` over a played module: an expert multiplies by the number that stands at his slot in every one of the nine tables."""
    def exl3_moe(x, out, counts, tok, w, sg, su, ig, iu, act, kg, ku, kd, *rest):
        tables, flags, (limit, limit2, active, scratch, base, lo, hi, tile, order) = rest[:9], rest[9:15], rest[15:]
        assert (sg, act, kg, kd, limit, limit2, active, scratch, base, order) == ("sg", 7, 2.5, 2.0, 10.0, 0.0, -1, None, None, None) and flags == (False, True) * 3 and (lo, hi, tile) in TILES
        assert int(counts[-1]) == 0 and int(counts.sum()) == len(tok) == len(w) and len(counts) == len(tables[0]) + 1 and all(torch.equal(t, tables[0]) for t in tables) and w.dtype == torch.float16
        at = 0
        for scale, n in zip(tables[0].tolist(), counts.tolist()):
            if lo <= n <= hi:
                rows = tok[at: at + n]
                out.index_add_(0, rows, x[rows].float() * scale * w[at: at + n, None].float())
                launched.append((scale, n))
            at += n

    k = X.Together.__new__(X.Together)
    k.G = types.SimpleNamespace(row_tiles=lambda dev, mul1: TILES, has_act_limit2=lambda m: True, _FUSED={("cpu", HID, INTER, 6): dict(sg="sg", su="su", ig="ig", iu="iu")}, _fused_buffers=None)
    k.ext, k.device, k.size, k.act, k.limit, k.few, k.mine = types.SimpleNamespace(exl3_moe=exl3_moe), torch.device("cpu"), (HID, INTER, True), 7, 10.0, 0, False
    block = types.SimpleNamespace(k13=2.5, k2=2.0, num_experts=slots)
    k.tables = {id(block): (torch.arange(100, 100 + slots),) * 9}
    return k, block


@pytest.mark.parametrize("few", [0, 6, 40, 257])
def test_everybody_once_at_his_own_rows(few, monkeypatch):
    launched, unpacked, rows = [], [], 300
    k, block = kernel(40, launched)
    g = torch.Generator().manual_seed(few)
    asked = torch.rand((rows, 60), generator=g) * torch.linspace(0.3, 1.0, 60)                  # (some experts have a handful of rows, some a hundred, some none)
    asked[:, :3] = -1.0
    ids, w = asked.topk(5).indices, torch.rand((rows, 5), generator=g) + 0.1
    w[::9, 1] = 0.0
    lanes, x, where = Lanes(ids, w, 60), torch.randn((rows, HID), generator=g).half(), [(e, 39 - i) for i, e in enumerate(range(0, 60, 2))]

    def whole(out, x_, block_, some, lanes_):
        assert x_ is x and block_ is block and lanes_ is lanes
        for e, s in some:
            on, r = (lanes.ids == e) & (lanes.weights != 0), None
            r, c = on.nonzero(as_tuple=True)
            out.index_add_(0, r, x[r].float() * (100 + s) * lanes.weights[r, c, None].float())
            unpacked.append(e)

    k.unpacked = whole
    monkeypatch.setenv(X.ENV_FEW, str(few))
    out, start = torch.ones((rows, HID)), torch.ones((rows, HID))
    k(out, x, block, where, lanes)
    for e, s in where:
        for t, c in ((lanes.ids == e) & (lanes.weights != 0)).nonzero().tolist():
            start[t] += x[t].float() * (100 + s) * lanes.weights[t, c].float()
    assert torch.allclose(out, start, rtol=1e-4) and lanes.count[0] == 0 and min(lanes.count[3:]) < 6 < max(lanes.count) and max(lanes.count) > 40
    assert sorted(unpacked) == [e for e, _s in where if lanes.count[e] >= max(1, few)] and any(not lanes.count[e] for e, _s in where), "who has no row is not unpacked"
    assert sorted(launched) == sorted((100 + s, lanes.count[e]) for e, s in where if 0 < lanes.count[e] < few)


def test_a_card_without_the_packed_kernel_unpacks_everybody(monkeypatch, caplog):
    """A V100: the switch, which every card reads, broke its stage off at the first expert with few rows. It says once that it does nothing there."""
    k, block = kernel(8, [])
    k.ext, k.device, seen = types.SimpleNamespace(), torch.device("cuda", 7), []
    k.unpacked = lambda out, x, block, some, lanes: seen.append([e for e, _s in some])
    monkeypatch.setattr(X, "_SAID", set())
    ids, w = routing(50, 8, 3, 1)
    lanes = Lanes(ids, w, 8)
    with caplog.at_level(logging.WARNING):
        for few in ("0", "257", "40"):
            monkeypatch.setenv(X.ENV_FEW, few)
            k(torch.zeros((50, HID)), torch.zeros((50, HID)), block, [(e, e) for e in range(8)], lanes)
            assert k.few_rows() == 0
    assert seen == [[e for e in range(8) if lanes.count[e]]] * 3 and sum("has no effect on cuda:7" in r.getMessage() for r in caplog.records) == 1


def test_a_partner_cards_places_take_the_unpacked_way(monkeypatch):
    k, block = kernel(8, [])
    seen = []
    k.unpacked = lambda out, x, block, some, lanes: seen.append(some)
    k.few = 100
    ids, w = routing(50, 8, 3, 1)
    k(types.SimpleNamespace(index_add_=None), torch.zeros((50, HID)), block, [(e, e) for e in range(8)], Lanes(ids, w, 8))
    assert seen == [[(e, e) for e in range(8)]]


def test_the_lanes_by_expert():
    ids, w = routing(200, 11, 4, 5)
    w[::3, 2] = 0.0
    lanes = Lanes(ids, w, 11)
    tok, weights, start = lanes.by_expert()
    assert lanes.by_expert()[0] is tok and len(tok) == lanes.n and len(start) == 11
    for e in range(11):
        r, c = ((ids == e) & (w != 0)).nonzero(as_tuple=True)
        a = slice(start[e], start[e] + lanes.count[e])
        assert torch.equal(tok[a], r) and torch.equal(weights[a], w[r, c].half())


@pytest.mark.parametrize("packed,unpacked,few", [((10, 1.0), (115, 0.3), 150), ((10, 2.0), (50, 0.4), 25), ((60, 1.0), (50, 0.4), 0), ((10, 0.3), (115, 0.4), 257), ((10, 0.5), (115, 0.3), 257)])
def test_from_how_many_rows_on_unpacking_pays(monkeypatch, caplog, packed, unpacked, few):
    """us an expert and us a row either way. ``FLLIPER_FORMHP_PD_FEW_ROWS`` overrules it."""
    k, block = kernel(30, [])
    k.open, k.close, asked = lambda: None, lambda: None, []
    k._ms = lambda way, b, n, r: asked.append((way, n, r)) or n * sum(a * c for a, c in zip({"packed": packed, "unpacked": unpacked}[way], (1, r))) / 1e3 * (1.5 if len(asked) % 4 == 1 else 1.0)
    with caplog.at_level(logging.INFO):
        assert abs(k.learn(block) - few) <= 1 and k.few_rows() == k.few
    assert {(w, r) for w, _n, r in asked} == {(w, r) for w in ("packed", "unpacked") for r in X.PROBE} and any(f"fewer than {k.few} rows" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv(X.ENV_FEW, "33")
    assert k.few_rows() == 33


def test_a_card_that_cannot_say_it_unpacks_everybody(caplog):
    k, block = kernel(30, [])
    closed = []
    k.open, k.close, k.few = lambda: None, lambda: closed.append(1), 99
    k._ms = lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
    with caplog.at_level(logging.WARNING):
        assert k.learn(block) == 0 and closed == [1]
    assert any("every expert is unpacked" in r.getMessage() for r in caplog.records)
