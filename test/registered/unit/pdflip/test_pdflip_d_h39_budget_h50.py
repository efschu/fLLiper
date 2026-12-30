# SPDX-License-Identifier: Apache-2.0
"""fnFL2 H50 -- the D planner carries the H39 state, measured, not pinned.

THE FINDING, black and white: H39 (d6b7d4a1d3, Dense-Marlin repack outside the
tag pools) freed up 4,3 GiB on D-TP0 (5090) at the metal -- fnFL2x150 (before
H39) 'weights + runtime state' 21.996 GiB, private_free 4993 MiB; fnFL2x151 /
fnFL2x158 (H39) 17.744 GiB, private_free 625 MiB. The dry run of x155
(SCRATCH_D 130) computed TP0 anyway with the references BEFORE H39 (fixed
rank items x98-x100 13732 MiB, card headroom x141/x144 with privat_frei
4993) and refused with W122 "3591 MiB too much" and W130 "headroom -4961".

The fix: one MEASURED reference per tree state (x151 + x158 in the H39 state),
chosen according to FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL of the D group; the state
of a log is the EFFECT ("checkpoint-format pool RELEASED"), not the
switch. Same for the third guard with the same item
(W126 P->D, reference fnFL2x158).

The physical edge here is 133 rows (SCRATCH_D 121 at f 0.06), not
142: one row is 48 layers x 2.417 MiB = 116 MiB (not ~75), and in
the x158 decode 5399 MiB are free -- 48 more rows (5569 MiB) do not fit on
the card, even without any limit. SCRATCH_D 130 therefore stays refused
(W130), now for the correct item.

All numbers are log rows: ``fixtures/d_h39_h50/`` are literal rows from
/srv/flliper/evidence-665-f1/boot_weg2_fnFL2x{150,151,158}_*.D.log.
"""

import json
import os
import types

import msgspec
import pytest

from flliper.srt.planner import expert_residency as er
from flliper.srt.pdflip import wake_credit_pd as pd
from flliper.srt.pdflip import wake_credit_pd_refs as refs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "d_h39_h50")
MODEL = "Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist"
SLOT_BYTES = 1297637376 / 512
N_LAYERS = 48
LAYER_MIB = N_LAYERS * SLOT_BYTES / (1 << 20)
RATIOS = (183, 137, 168)
DRY_BUDGETS = (29368, 18184, 17784)  # dry_fnFL2x155.log "budget D(dry, expectation)"
EDGE_K = (0.06, 0.51, 0.48)
VOCAB_MIB = er.draft_vocab_mib(vocab_size=248320, hidden_size=2560)
NEAR_OOM = 400.0
BAND_FLOOR = 819.0
KW = dict(n_ranks=3, n_layers=N_LAYERS, slot_bytes=SLOT_BYTES, model=MODEL,
          rank_tp_ratio="1,0,0")


def _text(name):
    with open(os.path.join(FIX, name + ".D.lines")) as fh:
        return fh.read()


def _boots(*names):
    return [(n, _text(n)) for n in names]


def _solve(scratch0, rank_ref, card_ref, *, fr=EDGE_K):
    fits = er.solve_d_rank_residency(
        budgets_mib=DRY_BUDGETS, fractions=fr, ratios=RATIOS,
        scratch_rows=(scratch0, 48, 48), staging_rows=12, num_experts=512, pad_rows=1,
        n_layers=N_LAYERS, slot_bytes=SLOT_BYTES, reference=rank_ref,
        vocab_mib=VOCAB_MIB, share_embed=True, kv_tokens=262144)
    cards = er.solve_d_card(fits=fits, reference=card_ref, vocab_mib=VOCAB_MIB,
                            share_embed=True, near_oom_mib=NEAR_OOM,
                            band_floor_mib=BAND_FLOOR)
    return fits, cards


OLD = (er.D_RESIDENCY_REFERENCE_FNFL2, er.D_CARD_REFERENCE_FNFL2)
NEW = (er.D_RESIDENCY_REFERENCE_FNFL2_H39, er.D_CARD_REFERENCE_FNFL2_H39)


# ---------------------------------------------------------------------------
# 1. the measurement: which item did not know the H39 gain
# ---------------------------------------------------------------------------


def test_the_h39_marker_is_the_effect_in_the_log():
    assert not er.boot_dense_repack_outside_pool(_text("fnFL2x150"))
    assert er.boot_dense_repack_outside_pool(_text("fnFL2x151"))
    assert er.boot_dense_repack_outside_pool(_text("fnFL2x158"))
    with pytest.raises(ValueError, match="mixes trees before and after H39"):
        er.d_card_reference_from_logs(_boots("fnFL2x150", "fnFL2x158"), **KW)
    with pytest.raises(ValueError, match="mixes trees before and after H39"):
        er.d_rank_reference_from_logs(_boots("fnFL2x150", "fnFL2x158"), **KW)


def test_the_shipped_h39_references_are_the_logs_own_measurement():
    assert er.d_rank_reference_from_logs(
        _boots("fnFL2x151", "fnFL2x158"), **KW) == er.D_RESIDENCY_REFERENCE_FNFL2_H39
    assert er.d_card_reference_from_logs(
        _boots("fnFL2x151", "fnFL2x158"), **KW) == er.D_CARD_REFERENCE_FNFL2_H39
    assert er.D_RESIDENCY_REFERENCE_FNFL2_H39.dense_repack_outside_pool
    assert not er.D_RESIDENCY_REFERENCE_FNFL2.dense_repack_outside_pool
    assert not er.D_CARD_REFERENCE_FNFL2.dense_repack_outside_pool


def _weight_tags_tp0(text):
    """PDFLIP-DC-BREAKDOWN (kv_cache/cuda_graph abgegeben) TP0: weight tags without draft."""
    import ast
    import re

    from flliper.srt.name_compat import has_marker

    for ln in text.splitlines():
        # fixture logs are evidence from before the rename: either spelling (name_compat 1a)
        if has_marker(ln, "TP0] PDFLIP-DC-BREAKDOWN stage=release tags=['kv_cache', 'cuda_graph']"):
            d = ast.literal_eval(re.search(r"tms_resident \d+ (\{[^}]*\})", ln).group(1))
            return sum(v for k, v in d.items() if k.startswith("weights") and k != "weights_draft")
    raise AssertionError("no DC-BREAKDOWN row")


def test_the_item_is_the_same_4354_mib_in_two_independent_instruments():
    """Indicator in both directions: the fixed rank item (KV budget posts)
    and the weight tags (PDFLIP-DC-BREAKDOWN) sink on TP0 by the SAME 4354
    MiB; TP1/TP2 (no Dense-Marlin-Linears) stay the same. The card item
    privat_frei sinks by 4368 MiB (4993 -> 625)."""
    old = er.d_rank_reference_from_logs(_boots("fnFL2x150"), **KW)
    new = er.D_RESIDENCY_REFERENCE_FNFL2_H39
    assert old.fixed_mib[0] - new.fixed_mib[0] == pytest.approx(4354.0, abs=1.0)
    assert old.fixed_mib[1:] == new.fixed_mib[1:]
    tags = _weight_tags_tp0(_text("fnFL2x150")) - _weight_tags_tp0(_text("fnFL2x158"))
    assert tags == pytest.approx(old.fixed_mib[0] - new.fixed_mib[0], abs=2.0)
    oc = er.d_card_reference_from_logs(_boots("fnFL2x150"), **KW)
    nc = er.D_CARD_REFERENCE_FNFL2_H39
    assert (oc.private_free_mib[0], nc.private_free_mib[0]) == (4993.0, 625.0)
    assert nc.headroom0_mib[0] - oc.headroom0_mib[0] == pytest.approx(4326.0, abs=1.0)
    # the built-in pre-H39 references carry the same old item
    assert er.D_CARD_REFERENCE_FNFL2.private_free_mib[0] == pytest.approx(4993.1)
    assert (er.D_RESIDENCY_REFERENCE_FNFL2.fixed_mib[0] - VOCAB_MIB
            == pytest.approx(old.fixed_mib[0], abs=320.0))


# ---------------------------------------------------------------------------
# 2. the fixtures: x150 refuses, x158 fits at the edge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scratch0", [130, 121])
def test_x150_state_still_refuses(scratch0):
    for rank_ref, card_ref in (
        OLD,
        (er.d_rank_reference_from_logs(_boots("fnFL2x150"), **KW),
         er.d_card_reference_from_logs(_boots("fnFL2x150"), **KW)),
    ):
        fits, cards = _solve(scratch0, rank_ref, card_ref)
        assert fits[0].refused  # W122
        assert cards[0].refused  # W130
        assert cards[0].ceiling_max_rows == 95  # the old edge: SCRATCH <= 83


def test_x158_state_passes_the_edge_and_names_it():
    fits, cards = _solve(121, *NEW)
    assert fits[0].buffer_rows == 133
    assert not any(f.refused for f in fits) and not any(c.refused for c in cards)
    assert fits[0].ceiling_max_rows == 145  # Budget Edge
    assert cards[0].ceiling_max_rows == 133  # card edge, binding
    assert er.scratch_edge(local_experts=193, fraction=0.06, max_rows=133) == (133, 121)
    assert cards[0].headroom_mib == pytest.approx(4944.0 - 39 * LAYER_MIB, abs=1.0)
    # Decode-free is finding, not stopper: x151 held 3485 MiB general
    # Cache (card_free 2429 at 94 rows) -- at 133 rows the allocator must
    # give it up (alloc retry); x158 (488 MiB cache) would be at 874 MiB free.
    assert cards[0].verdict.startswith("PASST")
    assert 5399.0 - 39 * LAYER_MIB == pytest.approx(874.0, abs=1.0)
    line = er.describe_card(cards[0], NEW[1])
    assert "KARTEN-KANTE bei f 0.060: <= 133 Zeilen = SCRATCH <= 121" in line


@pytest.mark.parametrize("scratch0", [122, 130])
def test_x158_state_refuses_beyond_the_card(scratch0):
    """130 is not viable: 48 rows x 116 MiB = 5569 MiB > 5399 MiB, which are
    free on the card in x158-decode. The budget (W122) now lets it
    through -- the refusal comes from the card's item, not from the old one."""
    fits, cards = _solve(scratch0, *NEW)
    assert not fits[0].refused
    assert cards[0].refused and cards[0].verdict == "STIRBT AN DER KARTE"
    if scratch0 == 130:
        assert 48 * LAYER_MIB > 5399.0


def test_mutant_without_the_h39_item_refuses_x158_and_with_it_passes_x150():
    """The item is load-bearing, in both directions."""
    rank_new, card_new = NEW
    gone_card = msgspec.structs.replace(
        card_new, headroom0_mib=(card_new.headroom0_mib[0] - 4368.0,) + card_new.headroom0_mib[1:])
    gone_rank = msgspec.structs.replace(
        rank_new, fixed_mib=(rank_new.fixed_mib[0] + 4354.0,) + rank_new.fixed_mib[1:])
    fits, cards = _solve(121, gone_rank, gone_card)
    assert fits[0].refused and cards[0].refused
    rank_old, card_old = OLD
    given_card = msgspec.structs.replace(
        card_old, headroom0_mib=(card_old.headroom0_mib[0] + 4368.0,) + card_old.headroom0_mib[1:])
    given_rank = msgspec.structs.replace(
        rank_old, fixed_mib=(rank_old.fixed_mib[0] - 4354.0,) + rank_old.fixed_mib[1:])
    fits, cards = _solve(121, given_rank, given_card)
    assert not fits[0].refused and not cards[0].refused


# ---------------------------------------------------------------------------
# 3. the choice: switch of the D group, explicit logs, P->D guard
# ---------------------------------------------------------------------------


def test_the_env_mirror_matches_environ(monkeypatch):
    from flliper.srt.environ import envs

    # UNIFY S2: environ's default is resolved per profile (pdflip/form.py); with
    # no published form it is the NF default this mirror names.
    monkeypatch.delenv("FLLIPER_PDFLIP_FORM", raising=False)
    assert er.DENSE_REPACK_OUTSIDE_POOL_DEFAULT is envs.FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL._resolve_default()
    assert er.dense_repack_outside_pool({}) is True
    assert er.dense_repack_outside_pool({er.DENSE_REPACK_OUTSIDE_POOL_ENV: "0"}) is False
    with pytest.raises(ValueError):
        er.dense_repack_outside_pool({er.DENSE_REPACK_OUTSIDE_POOL_ENV: "vielleicht"})


def test_the_state_picks_the_builtin_and_foreign_logs_are_named(tmp_path):
    for state, want in ((True, NEW), (False, OLD)):
        r, _ = er._reference_for(model_path="/m/" + MODEL, rank_tp_ratio="1,0,0",
                                 reference_logs="", dense_repack=state, **{
                                     k: KW[k] for k in ("n_ranks", "n_layers", "slot_bytes")})
        c, _ = er._card_reference_for(model_path="/m/" + MODEL, rank_tp_ratio="1,0,0",
                                      card_reference_logs="", dense_repack=state, **{
                                          k: KW[k] for k in ("n_ranks", "n_layers", "slot_bytes")})
        assert (r, c) == want
    log = os.path.join(FIX, "fnFL2x150.D.lines")
    c, why = er._card_reference_for(model_path="/m/" + MODEL, rank_tp_ratio="1,0,0",
                                    card_reference_logs=log, dense_repack=True,
                                    n_ranks=3, n_layers=N_LAYERS, slot_bytes=SLOT_BYTES)
    assert c is None and "H39 off" in why and "H39 on" in why


def _p_to_d(scratch0, dense_repack, draft_on_p=False):
    E_D = (193, 145, 177)
    S = (scratch0, 48, 48)
    return pd.plan_wake_credit_pd(
        model=MODEL, p_split=(29, 11, 8), chunk_layers=3, n_layers=N_LAYERS, p_card=(1, 0, 2),
        d_ratio="183,137,168", draft_on_p=draft_on_p, p_rows=(166, 263, 408),
        d_rows=[er.buffer_rows(local_experts=e, fraction=f, scratch_rows=s)
                for e, f, s in zip(E_D, EDGE_K, S)],
        slot_mib=LAYER_MIB / N_LAYERS, label="D(dry)", apply=False,
        p_resident=[er.resident_rows(512, f) for f in (0.26, 0.45, 0.733887)],
        d_resident=[er.resident_rows(e, f) for e, f in zip(E_D, EDGE_K)],
        dense_repack=dense_repack)


def test_the_p_to_d_guard_carries_the_same_item():
    """W126 P->D: with the pre-H39 reference x144 (D TP0 books 20720 MiB tags at
    94 rows) the wake stands at SCRATCH 121 -- with x158 (16366 MiB) not."""
    old, new = _p_to_d(121, False), _p_to_d(121, True)
    assert old.refusal and old.refusal.startswith("W126") and "D TP0" in old.refusal
    assert new.refusal is None
    assert any("fnFL2x158/1" in ln for ln in new.lines[:1])
    assert _p_to_d(82, True).refusal is None
    ent = _p_to_d(121, True, draft_on_p=True)
    assert ent.refusal is None and "ENTFAELLT" in ent.lines[0] and "dense_repack" in ent.lines[0]
    assert refs.FORM_KEYS["fnFL2x158"]["dense_repack"] is True


# ---------------------------------------------------------------------------
# 4. the launcher seam: the dry run of the x155 form
# ---------------------------------------------------------------------------


def _launcher_ns(tmp_path, scratch0, h39=None):
    cfg = {"text_config": {"num_hidden_layers": 48, "vocab_size": 248320, "hidden_size": 2560}}
    (tmp_path / MODEL).mkdir(parents=True)
    (tmp_path / MODEL / "config.json").write_text(json.dumps(cfg))
    env = ("FLLIPER_MOE_POOL_STAGING=12;FLLIPER_MOE_SCRATCH_SLOTS=%d,48,48;"
           "FLLIPER_UNEVEN_MOE_EXPERT_SHARD=1;FLLIPER_PDFLIP_DRAFT_SHARE_EMBED=1" % scratch0)
    if h39 is not None:
        env += ";FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL=%d" % int(h39)
    return types.SimpleNamespace(
        model=str(tmp_path / MODEL),
        profile="qwen27b",  # Q-694: the extend-rate reader takes ns.profile (the launcher's default --profile row)
        extra_d="--rank-tp-ratio 1,0,0 --rank-moe-ratio 183,137,168 "
                "--rank-moe-resident-fraction 0.06,0.51,0.48",
        env_d=env, extra_p="", env_p="FLLIPER_MOE_SCRATCH_SLOTS=32",
        pp_cut_expert_device_fraction="0.26,0.45,0.733887", pp_cut_expert_lru_rows="32",
        d_foreign_context_mib="1446,896,894", d_nontorch_mib="1981,528,524",
        d_reserve_mib="", d_residency_reference_logs="", d_card_reference_logs="",
        wake_credit_reference_logs="")


def test_the_dry_run_of_the_x155_form(tmp_path, monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.planner import pp_cut
    from flliper.srt.pdflip import launcher

    monkeypatch.setattr(
        pp_cut, "checkpoint_weight_terms",
        lambda _p: types.SimpleNamespace(expert_layer_weight_bytes=1297637376.0,
                                         num_experts=512, n_layers=48))
    cards = [launcher.Card(1, "u1", "RTX 5090", 32607),
             launcher.Card(0, "u0", "RTX 3080", 20480),
             launcher.Card(2, "u2", "RTX 3080", 20480)]

    def run(name, scratch0, h39=None):
        lines = []
        with envs.FLLIPER_PDFLIP_DRAFT_ON_P.override(False):
            launcher.log_d_rank_vram_solve(
                _launcher_ns(tmp_path / name, scratch0, h39), cards, DRY_BUDGETS,
                lines.append, "D(dry, expectation)", p_split=[29, 11, 8], chunk_layers=3)
        return lines

    lines = run("edge", 121)  # FITS: no W122/W130/W126
    head = [ln for ln in lines if "KARTE D(dry, expectation) (H33" in ln]
    assert head and "rows [133, 138, 136] = SCRATCH <= [121, 64, 51]" in head[0], lines
    assert "fnFL2x151 + fnFL2x158" in head[0] and "H39 on" in head[0]
    assert any("P->D D(dry, expectation) card1" in ln and "FERTIG" in ln for ln in lines)
    with pytest.raises(launcher.PdFlipLaunchRefused, match=r"^W130 PdFlipDCardNearOom"):
        run("x155", 130)
    with pytest.raises(launcher.PdFlipLaunchRefused, match=r"^W122 .*W130 "):
        run("old", 121, h39=False)
