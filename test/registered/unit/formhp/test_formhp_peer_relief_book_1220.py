# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v17): a Marlin partner card BOOKS its prefill relief block where its runtime post holds no cold ring.

Device 20.12. (B''') 03cdc8f5e1 (= 889901c842 + v15 + v16 + v15t), TP1 (3080a): "FORMHP-PEER-VRAM card=peer1 ... free_mib=747 ...
allocated_mib=18411" "FORMHP-PFRELIEF PEER card=1 windows=1 experts=1 (1.0/window) mib=3 ... slots=96" (its FIRST relieved window: the
MarlinLander makes its 96-slot block and keeps it) "free_mib=421 ... allocated_mib=18717" (+306 MiB = 96 x 3.19). From every
prefill chunk was ONE row: "FORMHP-CHUNK-FIT rows=1 ... peer1 binds 1 rows (free 421 + trimmable 65 - HARD line ... = 86 MiB; measured price 307 +
0.0117 MiB/row ...; BELOW ONE PAGE ...)" (4897 of 4899 such lines), bench b's 14k cold request at one row per 178 ms. The executor's docstring puts the
block "inside the card's booked runtime: cold ring post" -- Mistral Large 5's measured peer items (formhp_construct.ML5_POOL_PEER_RUNTIME_ITEMS_MIB)
have no cold ring, and their boots never relieved a window (the relief died at its first window before v15; without v13 no record was wanted).
Pinned:
  * ``formhp_plan.peer_relief_block_mib``: peer_slots x the boot format's expert-layer bytes for a model profile with its own peer items, the relief and
    its partners on, a compact seat in the form and a MARLIN seat; 0 for the Qwen peer post (the cold ring holds it), relief off, partners off, no compact
    seat, a V100 seat (it builds no executor);
  * the real path (solve_boot_plan of the five-card form): each Marlin partner's ledger booking carries the item (phase serve), its expert space is
    96 x the expert-layer bytes smaller, the host's and the V100s' are not; MUTANT (the code before: no relief post) keeps the partners' expert space
    the device then spent at its first relieved window.
"""

from __future__ import annotations

import json
import math
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt import formhp_vram_ledger as fvl  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=40, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

L, E = 48, 512
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=14500,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,swaps=0,lane_d=0,pull=0,vram=14500,bdf=0000:11:00.0")
CARDS_NO_COMPACT = CARDS.replace(",rows=compact", ",rows=full")
#: Mistral Large 5's expert-layer on the 3080 (the device's 306 MiB / 96 slots = 3.1875 MiB)
ELB = 3342336
PROFILE = {"peer_runtime_items": tuple(fc.ML5_POOL_PEER_RUNTIME_ITEMS_MIB)}


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    for k in (cc.ENV, cc.ENV_US, cc.ENV_STEP, cc.ENV_HITS, fc.KV_TOP_AT_PLAN_ENV, kss.ENV, "FLLIPER_FORMHP_PF_RELIEF", "FLLIPER_FORMHP_PF_RELIEF_PEERS",
              "FLLIPER_FORMHP_PF_RELIEF_PEER_SLOTS", "FLLIPER_FOREIGN_RANKS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", str(tmp_path / "tier-cost.json"))
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    for k, v in {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D", topo.PEER_CARDS_ENV: CARDS, topo.EXTERNAL_PEERS_ENV: "2"}.items():
        monkeypatch.setenv(k, v)
    kss.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.set_plan_top(None)
    fe.reset_for_tests()
    fp.set_model_profile(None)
    yield
    fp.set_model_profile(None)
    kss.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.set_plan_top(None)
    fe.reset_for_tests()


def _cards(spec=CARDS):
    return topo.peer_cards_from_env(4, {topo.PEER_CARDS_ENV: spec})


# -- the booking rule ---------------------------------------------------------------------------------------------------------------------------
def test_a_marlin_partner_of_a_profile_without_a_cold_ring_books_its_relief_block(monkeypatch):
    monkeypatch.setattr(fp, "expert_layer_bytes", lambda *a, **k: ELB)
    fp.set_model_profile(PROFILE)
    mib, why = fp.peer_relief_block_mib(_cards(), seat=0)
    assert mib == math.ceil(96 * ELB / 2**20) == 306 and "96 slots" in why       # the device's +306 MiB at TP1
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RELIEF_PEER_SLOTS", "48")
    assert fp.peer_relief_block_mib(_cards(), seat=1)[0] == 153                    # the slot count is the executor's (FLLIPER_FORMHP_PF_RELIEF_PEER_SLOTS)


def test_no_block_where_the_card_holds_none_or_its_post_already_has_room(monkeypatch):
    monkeypatch.setattr(fp, "expert_layer_bytes", lambda *a, **k: ELB)
    mib, why = fp.peer_relief_block_mib(_cards(), seat=0)                          # the Qwen peer post: the cold ring holds the block
    assert mib == 0.0 and "cold ring" in why
    fp.set_model_profile(PROFILE)
    assert fp.peer_relief_block_mib(_cards(), seat=2)[0] == 0.0                      # a V100 seat builds no relief executor
    assert fp.peer_relief_block_mib(_cards(CARDS_NO_COMPACT), seat=0)[0] == 0.0     # no compact seat: nothing is relieved
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RELIEF", "off")
    assert fp.peer_relief_block_mib(_cards(), seat=0)[0] == 0.0
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RELIEF")
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RELIEF_PEERS", "0")                       # the host holds the block then (its own post)
    mib, why = fp.peer_relief_block_mib(_cards(), seat=0)
    assert mib == 0.0 and "host card holds the block" in why
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RELIEF_PEERS")
    assert fp.peer_relief_block_mib(None)[0] == 306.0                                # the form's cards not known: booked


def test_the_ledger_books_it_on_each_marlin_partner_at_serve(monkeypatch, tmp_path):
    monkeypatch.setattr(fp, "expert_layer_bytes", lambda *a, **k: ELB)
    fp.set_model_profile(PROFILE)
    led = fvl.plan_ledger(key="k", totals_mib=(32607, 20480, 20480, 14500, 14500), user_reserve_mib=(0,) * 5,
                          roles=("host", "peer", "peer", "peer", "peer"), path=str(tmp_path / "led.json"))
    for i in (1, 2):
        assert led.card(i).side_mib.get(fp.PEER_RELIEF_ITEM) == 306, (i, led.card(i).side_mib)
        assert led.card(i).extra_terms_gib()[fp.PEER_RELIEF_ITEM] == pytest.approx(306 / 1024.0)
    for i in (0, 3, 4):
        assert fp.PEER_RELIEF_ITEM not in led.card(i).side_mib, (i, led.card(i).side_mib)
    assert fvl._TERM_PHASE[fp.PEER_RELIEF_ITEM] == "serve"                          # real at the first relieved window, not at the load
    line = "\n".join(led.lines())
    assert fp.PEER_RELIEF_ITEM in line


# -- the real path: the five-card boot plan ---------------------------------------------------------------------------------------------------
def _heat(seed=7):
    rng = np.random.default_rng(seed)
    alpha = np.linspace(0.8, 2.0, L)[rng.permutation(L)]
    h = np.stack([rng.pareto(a, size=E) for a in alpha]) + 1e-3
    return h / h.sum(axis=1, keepdims=True) * 1e6


def _plan5(tmp_path, monkeypatch):
    # the boot's expert format set as a boot sets it (formhp_expert_format.set_current): the solve prices the slots with it -- a test before this one
    # in the same process may have left the registry's default unresolvable ("KeyError: 'nvfp4'" in _per_layer_expert_geometry, on the base tree too)
    from flliper.srt.expfmt import entry as _efe

    fmt = _efe.FORMATS.get("nvfp4") or _efe.FORMATS.get("grouped") or next(iter(_efe.FORMATS.values()), None)
    if fmt is None:
        pytest.skip("no expert format registered in this process")
    monkeypatch.setattr(_efe, "_CURRENT", fmt)
    path = os.path.join(str(tmp_path), "heat.json")
    if not os.path.exists(path):
        h = _heat()
        with open(path, "w") as fh:
            json.dump({str(l): h[l].tolist() for l in range(L)}, fh)
    monkeypatch.setattr(fc, "_ml5_plan_profile", lambda inputs: fp.set_model_profile(PROFILE))   # a model whose peer post is its own measured items
    ext = topo.external_cards(2)
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                            prefill_mirror=fc._mirror_cards(3, ext), heat_prior=path))


def test_the_boot_plan_gives_each_marlin_partner_the_block_and_less_expert_space(monkeypatch, tmp_path):
    booked = _plan5(tmp_path, monkeypatch)
    with monkeypatch.context() as m:                                               # MUTANT: the code before -- no relief post
        m.setattr(fp, "peer_relief_block_mib", lambda cards=None, seat=None: (0.0, "mutant"))
        before = _plan5(tmp_path, monkeypatch)
    want = math.ceil(96 * int(fp.expert_layer_bytes()) / 2**20)
    elb = int(booked.plan.geometry.expert_layer_bytes)
    for i in (1, 2):
        assert booked.plan.card_terms[i][fp.PEER_RELIEF_ITEM] == pytest.approx(want / 1024.0)
        assert fp.PEER_RELIEF_ITEM not in before.plan.card_terms[i]
        lost = int(before.plan.expert_layers[i]) - int(booked.plan.expert_layers[i])
        assert lost >= 1 and lost * elb >= (want - 1) * 2**20 * 0.99, (i, lost, elb, want)   # the block's MiB left the card's expert space
    for i in (0, 3, 4):
        assert fp.PEER_RELIEF_ITEM not in booked.plan.card_terms[i]
    assert any(fp.PEER_RELIEF_ITEM in ln for ln in fc.plan_lines(booked))
