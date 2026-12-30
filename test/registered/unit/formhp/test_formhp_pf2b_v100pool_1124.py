# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100pool-1124 (144): the pool of a V100 stage card -- a stage layer's experts in its own arena view plus the views of pool layers
whose residents left for the episode; planned as plain lists, placed and taken back through the arena's own calls, and the sum of the library's
call over the views is the layer. The stand-ins are the probe test's (a view answers only for the experts that stand in it, with the bytes of
their rows)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_v100pool as VO  # noqa: E402
from test_formhp_pf2b_v100probe_1124 import CAP, E, H, K, LAYERS, _picture, _rec, _same_picture, _world  # noqa: E402


def _plan(ing, form, stage, **kw):
    return VO.plan(ing.owner, ing.state, stage, n_experts=E, has=form.has, **kw)


def _inputs(T=20, seed=3):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(T, H, generator=g).to(torch.float16)
    ids = torch.rand(T, E, generator=g).topk(K, dim=1).indices.to(torch.int32)
    w = torch.softmax(torch.randn(T, K, generator=g), dim=1)
    return h, ids, w


def _direct(layer, h, ids, w):
    out = torch.zeros(h.shape[0], H)
    for t in range(h.shape[0]):
        for k in range(K):
            out[t] += float(w[t, k]) * _rec(layer, int(ids[t, k])) * float(h[t].float().mean().abs() + 1.0)
    return out


def test_1_the_plan_of_one_stage_layer():
    lib, ing, form = _world()                               # 8 layers, 32 experts, 8 rows a layer, 6 residents each
    pl = _plan(ing, form, [7])
    assert pl.stage == (7,) and len(pl.land) == 26 and all(p.rec_layer == 7 for p in pl.land)
    assert len(pl.views[7]) == 1 + 5 and pl.views[7][0] == 7 and set(pl.views[7][1:]) == set(pl.pool_layers) and 7 not in pl.pool_layers
    held = {int(e) for e in ing.owner[7] if e >= 0}
    assert {p.expert for p in pl.land} == set(range(E)) - held, "exactly the experts the layer's own view does not hold"
    assert len({(p.view, p.slot) for p in pl.land}) == 26 and all(int(ing.owner[p.view][p.slot]) >= 0 for p in pl.land), "one row each, a row that carried an expert"
    assert len(pl.home) == 30 and all(int(ing.owner[p.view][p.slot]) == p.expert and p.rec_layer == p.view for p in pl.home)
    assert all(pl.live.values()) and sum(len(v) for v in pl.release.values()) == 30
    assert "26 expert(s) = 0.07 GiB" in pl.line(2764880) and "7<-" in pl.line()


def test_2_several_stage_layers_share_no_pool_view():
    lib, ing, form = _world()
    with pytest.raises(VO.PoolRefused) as ei:
        _plan(ing, form, [6, 7])                             # two stage layers want 2 x 5 pool views, the card has 6 other layers
    assert "used up" in str(ei.value)
    lib, ing, form = _world()
    for L in range(LAYERS):                                   # a fuller arena: 8 residents a layer -> 24 missing = 3 pool views a stage layer
        for slot in (6, 7):
            e = next(x for x in range(E) if ing.local_of(L, x) is None)
            ing.owner[L][slot], ing.state[L][slot] = e, 2
            lib.rows[L][slot] = _rec(L, e)
            lib.g2l[L, e] = slot
    pl = _plan(ing, form, [6, 7])
    assert len(pl.views[6]) == 4 and len(pl.views[7]) == 4 and not (set(pl.views[6][1:]) & set(pl.views[7][1:]))
    assert not ({6, 7} & set(pl.pool_layers)) and len(pl.land) == 48


def test_3_place_whole_back(monkeypatch):
    lib, ing, form = _world()
    pic = _picture(lib, ing)
    pl = _plan(ing, form, [7])
    h, ids, w = _inputs()
    own_only = lib._prefill(7, h, ids, w)
    touched = []
    got = VO.place(pl, ing, form, lib.dev, touched=touched)
    assert got["released"] == 30 and got["bytes"] == 26 * H and touched == list(pl.pool_layers) and not form.busy
    full = VO.whole(lib, pl, 7, h, ids, w)
    assert torch.allclose(full, _direct(7, h, ids, w), atol=1e-5), "the sum over the views is the layer's expert pass"
    assert not torch.allclose(own_only, full, atol=1e-5) and torch.equal(lib._prefill(7, h, ids, w), own_only), "its own view is untouched"
    assert VO.proof(pl, ing) is not None, "during the episode the pool layers carry other experts"
    res = VO.back(pl, ing, form, lib.dev, touched=touched)
    assert res["restored"] == 30 and VO.proof(pl, ing) is None and _same_picture(pic, _picture(lib, ing)) and not form.busy


def test_4_back_restores_after_a_placement_that_failed_half_way():
    lib, ing, form = _world()
    pic = _picture(lib, ing)
    pl = _plan(ing, form, [7])
    form.none_for = {(7, pl.land[10].expert)}                # the eleventh record cannot be read
    touched = []
    with pytest.raises(VO.PoolRefused):
        VO.place(pl, ing, form, lib.dev, touched=touched)
    assert touched and not _same_picture(pic, _picture(lib, ing))
    form.none_for = set()
    VO.back(pl, ing, form, lib.dev, touched=touched)
    assert VO.proof(pl, ing) is None and _same_picture(pic, _picture(lib, ing))


def test_5_refusals_touch_nothing():
    lib, ing, form = _world()
    pic = _picture(lib, ing)
    ing.state[2][1] = VO.LENT
    with pytest.raises(VO.PoolRefused) as ei:
        _plan(ing, form, [7])
    assert "not at rest" in str(ei.value)
    ing.state[2][1] = VO.LIVE
    with pytest.raises(VO.PoolRefused):
        _plan(ing, form, [99])
    with pytest.raises(VO.PoolRefused):
        _plan(ing, form, [7, 7])
    form_has = lambda L, e: not (L == 7 and e == 31)         # noqa: E731 -- one record of the stage layer is not served
    with pytest.raises(VO.PoolRefused) as ei:
        VO.plan(ing.owner, ing.state, [7], n_experts=E, has=form_has)
    assert "serves no record of 1 expert(s)" in str(ei.value) or ing.local_of(7, 31) is not None
    assert _same_picture(pic, _picture(lib, ing)) and form.calls == 0


def test_6_spare_rows_and_a_published_flag_that_comes_back():
    lib, ing, form = _world()
    ing.state[0][0] = VO.FREE                                 # one row of the arena is empty at the plan: never used
    e0 = int(ing.owner[0][0])
    ing.owner[0][0] = -1
    lib.g2l[0, e0] = -1
    pl = _plan(ing, form, [7], spare=1)
    assert len(pl.spare) >= 1 and all((p.view, p.slot) != (0, 0) for p in pl.land + pl.home)
    assert all(row not in {(p.view, p.slot) for p in pl.land} for row in pl.spare)
    assert CAP == 8 and all(slot < 6 for _v, slot in pl.spare)


def test_7_the_layer_bound_stages_routed_part_is_the_pool_sum(monkeypatch, caplog):
    """(145) formhp_pf2b_compute_1cat.lb_pool_routed: plan -> the way back into the build's teardown -> place -> routed_fn; the teardown restores
    and proves; a way back that fails is fatal for the member (here: only raised, the switch off)."""
    import logging
    from types import SimpleNamespace

    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_stagesvc as SS

    lib, ing, form = _world()
    pic = _picture(lib, ing)
    rt = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing, form=form))))
    b = SimpleNamespace(teardown=[])
    with caplog.at_level(logging.INFO):
        fn = C1.lb_pool_routed(b, rt, [7], lib.dev, episode=4, card="v100a")
    assert len(b.teardown) == 1 and "computed on this card alone" in caplog.text and "26 expert(s)" in caplog.text
    h, ids, w = _inputs()
    out = torch.zeros(h.shape[0], H, dtype=torch.float64)
    fn(7, h, ids, w, out)
    assert torch.allclose(out.float(), _direct(7, h, ids, w), atol=1e-5), "the stage's routed part = the layer's whole expert pass, in the out buffer's dtype"
    assert not _same_picture(pic, _picture(lib, ing))
    with caplog.at_level(logging.INFO):
        b.teardown[0]()                                       # the episode's end
    assert _same_picture(pic, _picture(lib, ing)) and "BACK: 30 resident(s)" in caplog.text
    # refusals at the ARM are named, and a refusal leaves nothing behind
    lib2, ing2, form2 = _world(residents=3)
    rt2 = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing2, form=form2))))
    pic2 = _picture(lib2, ing2)
    with pytest.raises(SS._ArmRefused) as ei:
        C1.lb_pool_routed(SimpleNamespace(teardown=[]), rt2, [7], lib2.dev)
    assert "ARM step stage pool" in str(ei.value) and _same_picture(pic2, _picture(lib2, ing2))
    with pytest.raises(SS._ArmRefused) as ei:
        C1.lb_pool_routed(SimpleNamespace(teardown=[]), SimpleNamespace(control=None), [7], lib.dev)
    assert "no arena io" in str(ei.value)
    # a placement that fails half-way: the build's release takes it back
    lib3, ing3, form3 = _world()
    pic3 = _picture(lib3, ing3)
    form3.none_for = {(7, e) for e in range(E) if ing3.local_of(7, e) is None and e > 24}
    b3 = SimpleNamespace(teardown=[])
    rt3 = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing3, form=form3))))
    with pytest.raises(SS._ArmRefused):
        C1.lb_pool_routed(b3, rt3, [7], lib3.dev)
    form3.none_for = set()
    assert len(b3.teardown) == 1
    b3.teardown[0]()
    assert _same_picture(pic3, _picture(lib3, ing3))
    # the way back fails: named; with the switch off it only raises (the default ends the member)
    lib4, ing4, form4 = _world()
    b4 = SimpleNamespace(teardown=[])
    rt4 = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing4, form=form4))))
    C1.lb_pool_routed(b4, rt4, [7], lib4.dev)
    ing4.fail_ingest_after = ing4.n_ingest + 3
    monkeypatch.setenv(C1.POOL_FATAL_ENV, "0")
    caplog.clear()
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        b4.teardown[0]()
    assert "way BACK failed" in caplog.text and "differs from the host's tables" in caplog.text
