# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (2): the placement plan of a layer-bound PF2b episode (formhp_pf2b_layerbound.plan_episode).

User: every card computes its block alone; its experts are the experts of ITS layers; foreign experts come
card -> card where the formats match, host -> device from the form copy otherwise;
room comes from the coldest experts the card does not need. Pure arithmetic, pinned for X = 2, 3, 5 stage cards:
every cell has exactly one role, no card uses more rows than it has, the hottest are fetched and the coldest given up.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace

import numpy as np
import pytest

from flliper.srt import formhp_pf2b_layerbound as LB

CPU = 3
L, E = 12, 40
TIERS = {"5090": 0, "3080a": 1, "3080b": 2, "v100a": 4, "v100b": 5}
FMT = {0: "marlin", 1: "marlin", 2: "marlin", 4: "sm70", 5: "sm70"}
SLOTS = {0: [9] * L, 1: [11] * L, 2: [11] * L, 4: [6] * L, 5: [3] * L}          # 40 per layer: every expert on a card, like the decode
SPLITS = {
    2: [("3080a", 0, 5), ("5090", 5, 12)],
    3: [("3080a", 0, 4), ("3080b", 4, 8), ("5090", 8, 12)],
    5: [("3080a", 0, 3), ("3080b", 3, 6), ("v100a", 6, 8), ("v100b", 8, 9), ("5090", 9, 12)],
}


def _tables(seed=0, slots=SLOTS):
    return LB.decode_like_tables(slots, E, seed=seed)


def _plan(x, **kw):
    T, H = _tables()
    kw.setdefault("format_of_tier", FMT)
    return LB.plan_episode(SPLITS[x], T, H, TIERS, cpu_tier=CPU, expert_mib=2.0, **kw), T, H


def _set(a):
    return {tuple(int(v) for v in r[:2]) for r in np.asarray(a).reshape(-1, a.shape[1] if a.ndim == 2 else 2)}


@pytest.mark.parametrize("x", sorted(SPLITS))
@pytest.mark.parametrize("dense", [0.0, 6.0])
def test_every_cell_has_exactly_one_role_and_no_card_uses_more_rows_than_it_has(x, dense):
    cards = {c for c, _a, _b in SPLITS[x]}
    p, T, H = _plan(x, dense_mib={c: dense for c in cards}, transient_mib={c: 2.0 for c in cards})
    seen = {}
    for c in p.cards:
        t = c.tier
        roles = [_set(c.keep), _set(c.fetch), _set(c.stream_p2p), _set(c.stream_h2d)]
        cells = {(l, e) for l in c.layers for e in range(E)}
        assert set().union(*roles) == cells and sum(len(r) for r in roles) == len(cells), f"{c.card}: a cell of its layers has no role or two"
        for cell in cells:
            assert cell not in seen, f"layer of {cell} planned on two cards"
            seen[cell] = c.card
        other = {(int(l), int(e)) for l, e in zip(*np.nonzero(T == t)) if int(l) not in c.layers}
        src = [_set(c.leave), _set(c.stay), _set(c.drop)]
        own_given_up = _set(c.drop) & cells
        assert (set().union(*src) - own_given_up) == other and sum(len(r) for r in src) - len(own_given_up) == len(other)
        assert c.used_rows <= c.rows, f"{c.card}: {c.used_rows} rows planned, {c.rows} there are"
        assert all(int(T[l, e]) == t for l, e in _set(c.keep))
    assert len(seen) == L * E
    tot = p.totals()
    assert tot["place"] == sum(len(c.fetch) for c in p.cards) and tot["back"] == tot["place"] + sum(len(c.drop) for c in p.cards)
    assert tot["ram"] == tot["stream_h2d"] == sum(len(c.stream_h2d) for c in p.cards)


@pytest.mark.parametrize("x", sorted(SPLITS))
def test_the_hottest_foreign_experts_are_fetched_and_the_coldest_residents_given_up(x):
    cards = {c for c, _a, _b in SPLITS[x]}
    p, T, H = _plan(x, dense_mib={c: 8.0 for c in cards})
    for c in p.cards:
        if len(c.fetch):
            hf = H[c.fetch[:, 0], c.fetch[:, 1]]
            assert np.all(np.diff(hf) <= 0), "fetch is not hottest first"
            rest = np.concatenate([c.stream_p2p[:, :2], c.stream_h2d]) if c.stream else np.zeros((0, 2), np.int64)
            rest = np.array([r for r in rest.tolist() if int(T[r[0], r[1]]) != c.tier]).reshape(-1, 2)        # the foreign rest
            if len(rest):
                assert H[rest[:, 0], rest[:, 1]].max() <= hf.min() + 1e-12, "a streamed expert is hotter than a fetched one"
        # what is given up: the rows another format's stage card can not read go before the rows a same-format stage card streams from, and
        # inside each kind the coldest go first
        owner = {l: cc for cc in p.cards for l in cc.layers}

        def kind(cell):
            return FMT[owner[cell[0]].tier] == FMT[c.tier]

        stay = [tuple(r) for r in c.stay.tolist()]
        drop = [tuple(r) for r in c.drop.tolist() if r[0] not in c.layers]
        if any(kind(r) for r in drop):
            assert not any(not kind(r) for r in stay), f"{c.card}: a readable source was given up while an unreadable row stayed"
        for k in (True, False):
            hd = [H[r] for r in drop if kind(r) is k]
            hs = [H[r] for r in stay if kind(r) is k]
            if hd and hs:
                assert max(hd) <= min(hs) + 1e-12, f"{c.card}: a hotter row was given up than one that stayed"


def test_a_cap_on_the_pool_limits_the_fetch_and_zero_places_nothing():
    cards = {c for c, _a, _b in SPLITS[3]}
    free, _T, _H = _plan(3)
    capped, _T, _H = _plan(3, want_pool={c: 5 for c in cards})
    none, _T, _H = _plan(3, want_pool={c: 0 for c in cards})
    assert all(len(c.fetch) <= 5 for c in capped.cards) and sum(len(c.fetch) for c in free.cards) > 15
    assert none.totals()["place"] == 0 and all(len(c.leave) == 0 for c in none.cards)
    assert none.totals()["resident_pct"] < capped.totals()["resident_pct"] < free.totals()["resident_pct"]


def test_card_to_card_only_inside_one_format_else_the_form_copy():
    """Two cards, one layer each side: the 5090 streams what the 3080 keeps -- p2p when both compute Marlin, h2d when the other card is a V100."""
    slots = {0: [10, 10], 1: [30, 30]}
    T, H = LB.decode_like_tables(slots, 40, seed=2)
    st = [("5090", 0, 1), ("other", 1, 2)]
    kw = dict(cpu_tier=CPU, expert_mib=1.0, want_pool={"5090": 4, "other": 4})
    same = LB.plan_episode(st, T, H, {"5090": 0, "other": 1}, format_of_tier={0: "marlin", 1: "marlin"}, **kw).card("5090")
    cross = LB.plan_episode(st, T, H, {"5090": 0, "other": 1}, format_of_tier={0: "marlin", 1: "sm70"}, **kw).card("5090")
    one = LB.plan_episode(st, T, H, {"5090": 0, "other": 1}, **kw).card("5090")
    assert len(same.fetch) == len(cross.fetch) == 4
    assert same.fetch_h2d == 0 and len(same.stream_p2p) == 26 and len(same.stream_h2d) == 0
    assert cross.fetch_h2d == 4 and len(cross.stream_p2p) == 0 and len(cross.stream_h2d) == 26
    assert one.fetch_h2d == 0 and len(one.stream_p2p) == 26                       # no table given: one format for all
    assert set(int(x) for x in same.stream_p2p[:, 2]) == {1} and same.fetch_by_source() == {1: 4}


def test_an_expert_on_the_cpu_tier_comes_host_to_device():
    T, H = LB.decode_like_tables({0: [10, 10], 1: [20, 20], CPU: [10, 10]}, 40, seed=3)
    p = LB.plan_episode([("5090", 0, 1), ("3080a", 1, 2)], T, H, {"5090": 0, "3080a": 1}, cpu_tier=CPU, expert_mib=1.0,
                        format_of_tier={0: "marlin", 1: "marlin"}, want_pool={"5090": 0, "3080a": 0})
    c = p.card("5090")
    assert len(c.stream_h2d) == 10 and len(c.stream_p2p) == 20 and all(int(T[l, e]) == CPU for l, e in c.stream_h2d.tolist())


def test_a_source_that_has_no_room_gives_the_row_up_and_its_stage_card_streams_from_the_form_copy():
    T, H = LB.decode_like_tables({0: [20, 20], 1: [20, 20]}, 40, seed=4)
    st = [("5090", 0, 1), ("3080a", 1, 2)]
    roomy = LB.plan_episode(st, T, H, {"5090": 0, "3080a": 1}, cpu_tier=CPU, expert_mib=1.0, want_pool={"5090": 0, "3080a": 0})
    tight = LB.plan_episode(st, T, H, {"5090": 0, "3080a": 1}, cpu_tier=CPU, expert_mib=1.0, want_pool={"5090": 0, "3080a": 0},
                            dense_mib={"3080a": 12.0})
    assert len(roomy.card("3080a").drop) == 0 and len(roomy.card("5090").stream_h2d) == 0
    a = tight.card("3080a")
    assert len(a.drop) == 12 and len(a.stay) == 8 and a.used_rows == a.rows == 40
    hd, hs = H[a.drop[:, 0], a.drop[:, 1]], H[a.stay[:, 0], a.stay[:, 1]]
    assert hd.max() <= hs.min() and np.all(np.diff(hd) >= 0), "the coldest sources go first"
    h = tight.card("5090")
    assert _set(h.stream_h2d) == _set(a.drop) and len(h.stream_p2p) == 8 and tight.totals()["ram"] == 12 and tight.totals()["back"] == 12


def test_a_card_too_small_for_its_own_residents_beside_the_dense_gives_up_its_coldest_and_streams_them():
    T, H = LB.decode_like_tables({0: [20, 20], 1: [20, 20]}, 40, seed=5)
    p = LB.plan_episode([("5090", 0, 1), ("3080a", 1, 2)], T, H, {"5090": 0, "3080a": 1}, cpu_tier=CPU, expert_mib=1.0, dense_mib={"3080a": 30.0})
    a = p.card("3080a")
    assert len(a.keep) == 10 and len(a.fetch) == 0 and len(a.stay) == 0 and a.used_rows == 40
    own = [(l, e) for l, e in a.drop.tolist() if l == 1]
    assert len(own) == 10 and set(own) <= _set(a.stream_h2d) and len(a.stream_h2d) == 30
    assert H[1][[e for _l, e in own]].max() <= H[a.keep[:, 0], a.keep[:, 1]].min()


def test_a_card_that_holds_no_stage_keeps_everything_and_is_a_source():
    T, H = _tables()
    p = LB.plan_episode(SPLITS[3], T, H, TIERS, cpu_tier=CPU, expert_mib=2.0, format_of_tier=FMT)
    assert [c.card for c in p.cards] == ["3080a", "3080b", "5090"]            # the V100s are not in the plan: nothing of theirs moves or drops
    v100_cells = int(((T == 4) | (T == 5)).sum())
    from_v100 = sum(int(np.isin(T[c.fetch[:, 0], c.fetch[:, 1]], (4, 5)).sum()) for c in p.cards)
    assert from_v100 == sum(c.fetch_h2d for c in p.cards) and from_v100 <= v100_cells          # across formats: the form copy, never card -> card


def test_stage_objects_and_several_segments_per_card_are_one_stage():
    T, H = _tables()
    segs = [SimpleNamespace(card="3080a", l0=0, l1=3), SimpleNamespace(card="5090", l0=3, l1=9), SimpleNamespace(card="3080a", l0=9, l1=12)]
    p = LB.plan_episode(segs, T, H, TIERS, cpu_tier=CPU, expert_mib=2.0)
    assert p.card("3080a").layers == (0, 1, 2, 9, 10, 11) and p.card("5090").layers == tuple(range(3, 9))
    with pytest.raises(KeyError):
        p.card("v100a")


def test_the_plan_is_a_function_of_its_inputs_ties_included():
    T, _H = _tables()
    flat = np.ones((L, E))                                                   # every heat equal: the order must not depend on a sort's mood
    a = LB.plan_episode(SPLITS[5], T, flat, TIERS, cpu_tier=CPU, expert_mib=2.0, format_of_tier=FMT)
    b = LB.plan_episode(SPLITS[5], T.copy(), flat.copy(), dict(TIERS), cpu_tier=CPU, expert_mib=2.0, format_of_tier=dict(FMT))
    for ca, cb in zip(a.cards, b.cards):
        for f in ("keep", "fetch", "stream_p2p", "stream_h2d", "leave", "stay", "drop"):
            assert np.array_equal(getattr(ca, f), getattr(cb, f))
        k = ca.keep
        assert np.array_equal(k, k[np.lexsort((k[:, 1], k[:, 0]))])           # ties in (layer, expert) order


@pytest.mark.parametrize("stages, text", [
    ([("3080a", 0, 4), ("5090", 5, 12)], "layer 4 belongs to no stage"),
    ([("3080a", 0, 6), ("5090", 5, 12)], "layer 5 belongs to two stages (3080a and 5090)"),
    ([("3080a", 0, 6), ("5090", 6, 13)], "outside the 12 layers"),
    ([("3080a", 0, 6), ("titan", 6, 12)], "stage card titan has no tier code"),
])
def test_a_split_that_is_no_split_is_refused_by_name(stages, text):
    T, H = _tables()
    with pytest.raises(ValueError) as ei:
        LB.plan_episode(stages, T, H, TIERS, cpu_tier=CPU, expert_mib=2.0)
    assert text in str(ei.value)


def test_two_cards_with_one_tier_code_or_the_cpu_tiers_code_are_refused():
    T, H = _tables()
    for bad in ({"3080a": 1, "5090": 1}, {"3080a": CPU, "5090": 0}):
        with pytest.raises(ValueError):
            LB.plan_episode(SPLITS[2], T, H, bad, cpu_tier=CPU, expert_mib=2.0)
    with pytest.raises(ValueError):
        LB.plan_episode(SPLITS[2], T, np.ones((L, E + 1)), TIERS, cpu_tier=CPU, expert_mib=2.0)


def test_the_line_names_the_switch_overs_price():
    p, _T, _H = _plan(5)
    line = p.line(7)
    t = p.totals()
    assert line.startswith("FORMHP-PF2B-LAYERBOUND PLAN episode=7 place=") and "p2p +" in line and "ram_copies=" in line
    assert all(f"{c.card}[L={len(c.layers)} " in line for c in p.cards)
    assert abs(t["place_gib"] - t["place"] * 2.0 / 1024) < 1e-9 and t["place_p2p"] + t["place_h2d"] == t["place"]
    assert 0.0 < t["resident_pct"] <= 100.0
