# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-workdepth-1202 (463) / formhp-pf2b-cutfit-1202 (464): a partner card's stage is sized from the card and the episode, not from two fixed
numbers (1536 MiB of working memory at every depth; "9 layers a partner card").


The device case (Z1E88 e0dab1aabb, Kette g25zr38kg = no hand-set cut, 02.12.): 523 695 tokens ran over three cards (88.4 / 89.0 s),
1 008 556 tokens did not -- "CUT ... -> 5090 0-29, 3080b 30-38, 3080a 39-47 (... cap 9 layers per partner card ...)", "card=3080a episode=2 ARM refused:
... ARM step pools: OutOfMemoryError: CUDA out of memory. Tried to allocate 510.00 MiB" (three QSA layers in 39-47: six pieces of 510 MiB), the request
ran today's way in 270-277 s against 158-167 s as a stage episode. The hand-set cut of the operating chain (8 layers a 3080) runs at every depth.

The numbers below are the rig's own (a 3080: 48 layers x 138 expert rows of 2.65 MiB, 512 experts a layer; K and V of one QSA layer 529 B a token row;
~145 MiB of dense weights a layer) -- the RULE must give 8 layers at 1 M tokens and refuse 9, and it must give MORE on a card with more rows.
Every danger direction has a mutant. CPU only. Fremdprojekte: none -- the pools' own constructors and plan_card's own arithmetic are USED.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_lbswap as LS  # noqa: E402
from flliper.srt import formhp_pf2b_pools as PO  # noqa: E402
from flliper.srt import formhp_pf2b_program as P  # noqa: E402
from flliper.srt import formhp_pf2b_stages as ST  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
L, E = 48, 512
ROW_B = 2776474                       # one expert row of a 3080's born arena (17 539 MiB / 6624 rows)
OWN = 138                             # experts of every layer the card holds
DENSE = 145 * MIB                     # dense weights of one stage layer
KV_ROW = (1, 529)                     # the int8 K / V row: 510.0 MiB at 1 010 625 token rows
GEO = PO.HostGeometry(kv_row=KV_ROW, kv_dtype=torch.uint8, qsa_ck_row=(2, 64), qsa_ck_dtype=torch.bfloat16, qsa_ratio=4, qsa_ks_rows_per_req=64,
                      state_fields=(("s", (48, 128, 128), torch.float32),))
NAMES = {r: c for c, r in P.RANKS.items()}
HOST, A, B = NAMES[0], NAMES[1], NAMES[2]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for e in (LS.WORK_DEPTH_ENV, LS.CUT_FIT_ENV, LS.CUT_ENV, LS.MAX_LAYERS_ENV, LS.WORK_MIB_ENV, LS.CHAIN_SIDE_MIB_ENV):
        monkeypatch.delenv(e, raising=False)
    yield


def shape(end, width=2048, model=None):
    lim = 262144
    return {"geo": GEO, "tokens": LS.stage_token_rows(end, width), "max_ctx": int(end), "requests": 1, "fam": tuple(ST.families(L)),
            "rope_window": end > lim, "model": model}


def rope_model(row_bytes=256):
    rot = types.SimpleNamespace(cos_sin_cache=torch.zeros((1, row_bytes // 4), dtype=torch.float32))
    return types.SimpleNamespace(layers=[types.SimpleNamespace(rotary_emb=rot) for _ in range(L)])


def ing_of(own=OWN, rows=OWN):
    """A partner card's arena as the host sees it: ``rows`` rows a layer, the first ``own`` experts of every layer are the card's."""
    tier = np.zeros((L, E), np.int64)
    tier[:, :own] = 1
    arena = X.CardArena(card=1, tier=1, fields={l: {"w": X.Field(0, ROW_B, rows)} for l in range(L)},
                        slot_of={(l, e): e for l in range(L) for e in range(own)})
    return dict(lanes=object(), live_map=types.SimpleNamespace(host_tables=lambda: (tier, tier)), tiers={1: 1, 2: 2}, seat_of={1: 0, 2: 1},
                arenas_fn=lambda ranks: [arena], dense_need_fn=lambda by: ({r: [("k", DENSE * len(ls))] for r, ls in by.items()}, {}))


# ---- (463) the pools' bytes are counted by the pools' own constructors ----------------------------------------------------------------------------
def check_pool_bytes():
    rows = LS.stage_token_rows(1008556, 2048)
    assert rows == 1008576 + 2048 + 1
    b = PO.stage_pool_bytes(3, 6, GEO, tokens=rows, requests=1)
    piece = rows * 529
    assert b["kv"] == 2 * 3 * piece, "K AND V of every QSA layer"
    assert b["largest"] == piece and abs(piece / MIB - 510.0) < 0.5, piece / MIB           # the piece the device asked for: 510.00 MiB
    ck = -(-rows // 4) * 2 * 64 * 2
    ring = (1 + 2) * 64 * 2 * 64 * 2
    assert b["qsa"] == 3 * (ck + ring) + (1 + 2) * 64 * 3 * 8, b["qsa"]                     # compressed keys + the pending ring a layer, one coordinate table
    assert b["state"] == 6 * 2 * 48 * 128 * 128 * 4 and b["total"] == b["kv"] + b["qsa"] + b["state"]
    assert PO.stage_pool_bytes(0, 9, GEO, tokens=rows, requests=1)["kv"] == 0


def test_463_the_pool_bytes_are_the_constructors_own():
    check_pool_bytes()


def test_mutant_463_a_count_that_forgets_the_v_buffers_is_red(monkeypatch):
    real = PO.StagePools._kv

    def k_only(self, kv_pool):
        g = self.geo
        for _ in range(len(self.attn)):
            self.alloc((self.tokens,) + tuple(g.kv_row), g.kv_dtype)
        return None

    monkeypatch.setattr(PO.StagePools, "_kv", k_only)
    with pytest.raises(AssertionError):
        check_pool_bytes()
    assert real is not k_only


def test_463_the_count_is_what_bind_allocates():
    """The same constructors over a recording allocator: every piece ``_kv`` / ``_qsa`` take is in the count."""
    got = []
    p = PO.StagePools(range(2), range(0), GEO, tokens=4096, requests=1, alloc=lambda shape, dt: got.append(int(np.prod(shape)) * torch.empty((), dtype=dt).element_size()))
    p._kv(types.SimpleNamespace(full_kv_pool=types.SimpleNamespace()))
    p._qsa()
    b = PO.stage_pool_bytes(2, 0, GEO, tokens=4096, requests=1)
    assert sum(got) == b["kv"] + b["qsa"] and max(got) == b["largest"]


def check_work_extra():
    m = rope_model()
    base, how = LS.work_extra_mib(range(39, 48), shape(LS.WORK_BASE_TOKENS, 0, m))
    assert base == 0.0, (base, how)                                                          # the depth the fixed figure covers: nothing on top
    two, _ = LS.work_extra_mib(range(40, 48), shape(1008556, 2048, m))                       # layers 43, 47 are QSA
    three, how3 = LS.work_extra_mib(range(39, 48), shape(1008556, 2048, m))                  # 39, 43, 47
    assert 1900 < two < 2300 and 2800 < three < 3300, (two, three)
    assert three - two > 900, "a third QSA layer is two more pieces of 510 MiB less their base"
    assert "3 QSA" in how3 and "largest piece 510" in how3 and "RoPE window" in how3
    half, _ = LS.work_extra_mib(range(40, 48), shape(523695, 2048, m))
    assert 800 < half < 1100 and half < two
    gdn_only, _ = LS.work_extra_mib(range(28, 29), shape(1008556, 2048, m))
    assert gdn_only < 1.0, "a GDN-only range has no K/V pieces and no RoPE window"
    below, _ = LS.work_extra_mib(range(40, 48), shape(200000, 2048, m))
    win, _ = LS.work_extra_mib(range(40, 48), dict(shape(200000, 2048, m), rope_window=True))
    assert win - below == pytest.approx(200001 * 256 / MIB, abs=0.01), "the RoPE window only on a staged-YaRN stage >= 2"


def test_463_the_working_memory_grows_with_the_depth_and_the_qsa_layers():
    check_work_extra()


def test_mutant_463_a_fixed_figure_is_red(monkeypatch):
    monkeypatch.setenv(LS.WORK_DEPTH_ENV, "0")
    assert LS.work_extra_mib(range(39, 48), shape(1008556))[0] == 0.0
    with pytest.raises(AssertionError):
        check_work_extra()


def test_463_an_unknown_shape_is_the_fixed_figure_named():
    n0 = LS.WORK_DEPTH_STATS["unknown"]
    assert LS.work_extra_mib(range(39, 48), None) == (0.0, "episode shape unknown: the fixed figure") and LS.WORK_DEPTH_STATS["unknown"] == n0 + 1
    mib, how = LS.work_extra_mib(range(39, 48), {"fam": ()})
    assert mib == 0.0 and "not counted" in how and "the fixed figure" in how


def test_463_episode_shape_reads_the_plan_and_never_raises(monkeypatch):
    monkeypatch.setattr(PO, "host_geometry", lambda cfg, sa: GEO)
    mr = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=None), server_args=None)
    plan = types.SimpleNamespace(prefix0=4096, tokens=1004460, width=2048, requests=1)
    sh = LS.episode_shape(plan, mr, model="m")
    assert sh["max_ctx"] == 1008556 and sh["tokens"] == 1008576 + 2048 + 1 and sh["rope_window"] is True and sh["model"] == "m" and sh["geo"] is GEO
    assert LS.episode_shape(types.SimpleNamespace(prefix0=0, tokens=0, width=0), mr) is None
    assert LS.episode_shape(plan, object()) is None


# ---- (464) what a partner card holds is counted from the card ---------------------------------------------------------------------------------------
def check_the_rigs_cards():
    ing, m = ing_of(), rope_model()
    ok8, why8 = LS.partner_fits(A, range(40, 48), shape(1008556, 2048, m), 2, ing=ing)
    assert ok8 is True, why8
    assert "2992 expert(s) to place take 22 of 40 foreign layer(s)" in why8, why8          # 8 x 374 -> 22 pool layers, 18 lent: the device's own plan line
    ok9, why9 = LS.partner_fits(A, range(39, 48), shape(1008556, 2048, m), 2, ing=ing)
    assert ok9 is False and "25 of 39 foreign layer(s)" in why9, why9                       # 9 x 374 -> 25 pool layers, 14 lent: not enough at 1 M tokens
    assert LS.partner_fits(A, range(40, 48), shape(1008556, 2048, m), 4, ing=ing)[0] is True, "five cards (three blocks behind): 8 layers hold"
    assert LS.partner_fits(A, range(40, 48), shape(523695, 2048, m), 4, ing=ing)[0] is True


def test_464_the_rigs_cards_hold_eight_layers_at_a_million_tokens_and_not_nine():
    check_the_rigs_cards()


def test_mutant_464_a_fit_that_ignores_the_depth_is_red(monkeypatch):
    monkeypatch.setattr(LS, "work_extra_mib", lambda layers, shape_: (0.0, "fixed"))
    with pytest.raises(AssertionError):
        check_the_rigs_cards()


def test_464_a_larger_card_holds_more_a_smaller_one_less():
    m = rope_model()
    big = ing_of(own=200, rows=200)                                                         # a card with 200 expert rows a layer (~26 GiB of arena)
    assert LS.partner_fits(A, range(37, 48), shape(1008556, 2048, m), 2, ing=big)[0] is True, "11 layers where the rig's card holds 8"
    small = ing_of(own=80, rows=80)                                                         # ~10 GiB of arena
    assert LS.partner_fits(A, range(40, 48), shape(1008556, 2048, m), 2, ing=small)[0] is False
    assert LS.partner_fits(A, range(45, 48), shape(1008556, 2048, m), 2, ing=small)[0] is True


def test_464_no_ingredients_is_unknown_not_a_refusal():
    ok, why = LS.partner_fits(A, range(40, 48), shape(1008556), 2, ing={})
    assert ok is None and "no swap ingredients" in why
    ok, why = LS.partner_fits(A, range(40, 48), shape(1008556), 2, ing=dict(ing_of(), arenas_fn=lambda r: 1 / 0))
    assert ok is None and "not countable" in why


def plan_of(segs, tokens=1004460, prefix0=4096):
    fam = ST.families(L)
    stages = [ST.Stage(c, a, b, sum(1 for x in range(a, b) if fam[x])) for c, a, b in segs]
    return ST.StagePlan(verdict="stages", reason="", width=2048, micro_batches=4, stages=stages, steady_ms=1.0, wall_ms=1.0, pf2a_ms=2.0, tokens=tokens,
                        prefix0=prefix0, bound="", swap_mib={}, need_mib={}, limit_mib={}, vram_ok=True, src="test")


def segs(plan):
    return [(s.card, int(s.l0), int(s.l1)) for s in plan.stages]


def check_the_cut(monkeypatch):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    monkeypatch.setattr(SB, "_ING", ing_of())
    m = rope_model()
    # the device's own plan of the 1 M episode: the planner's 13 segments merged to 13 / 13 layers a 3080
    p = plan_of([(B, 0, 13), (HOST, 13, 35), (A, 35, 48)])
    q, note = LS.recut(p, shape=shape(1008556, 2048, m))
    assert segs(q) == [(HOST, 0, 32), (B, 32, 40), (A, 40, 48)], (segs(q), note)             # 8 / 8: what the operating chain sets by hand
    assert "as many layers as it holds at this episode" in note and "taken back" in note and "cap 9" not in note
    # a shallow episode on the rig's cards: 10 layers do not fit either (3740 experts to place leave 10 lent layers), 9 do -- what ran over three cards at 524k
    p2 = plan_of([(HOST, 0, 28), (B, 28, 38), (A, 38, 48)], tokens=60000, prefix0=0)
    q2, _ = LS.recut(p2, shape=shape(60000, 2048, m))
    assert segs(q2) == [(HOST, 0, 30), (B, 30, 39), (A, 39, 48)], segs(q2)
    # a card with more rows: no cap of 9 any more -- the planner's 10 / 10 are not taken back ((469): and it takes what it holds beyond them)
    monkeypatch.setattr(SB, "_ING", ing_of(own=200, rows=200))
    q3, note3 = LS.recut(plan_of([(HOST, 0, 28), (B, 28, 38), (A, 38, 48)]), shape=shape(1008556, 2048, m))
    n3 = {c: b2 - a2 for c, a2, b2 in segs(q3)}
    assert n3[A] >= 10 and n3[B] >= 10 and "taken back" not in note3, (segs(q3), note3)


def test_464_the_cut_gives_each_partner_card_what_it_holds_at_this_episode(monkeypatch):
    check_the_cut(monkeypatch)


def test_mutant_464_the_fixed_cap_is_red(monkeypatch):
    monkeypatch.setenv(LS.CUT_FIT_ENV, "0")                                                  # the form before: 9 / 9 at every depth -- the ARM's OOM
    with pytest.raises(AssertionError):
        check_the_cut(monkeypatch)


def test_464_a_size_set_by_hand_is_not_touched(monkeypatch):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    monkeypatch.setattr(SB, "_ING", ing_of())
    monkeypatch.setenv(LS.CUT_ENV, f"{B}:9,{A}:9")
    q, note = LS.recut(plan_of([(B, 0, 13), (HOST, 13, 35), (A, 35, 48)]), shape=shape(1008556, 2048, rope_model()))
    assert segs(q) == [(HOST, 0, 30), (B, 30, 39), (A, 39, 48)] and LS.CUT_ENV in note, "the setting decides (and the ARM names what does not fit)"


def test_464_a_host_that_cannot_count_keeps_the_cap_of_before(monkeypatch):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    monkeypatch.setattr(SB, "_ING", {})
    q, note = LS.recut(plan_of([(B, 0, 13), (HOST, 13, 35), (A, 35, 48)]), shape=shape(1008556))
    assert segs(q) == [(HOST, 0, 30), (B, 30, 39), (A, 39, 48)] and "cap 9" in note and "the fit is unknown" in note
