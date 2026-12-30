# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223: a partner card that builds no cold ring books none.

Since the V100s are out of the cold split (``formhp_construct.cards_without_cold_kernel``) no byte of their ``runtime: cold ring`` post is ever taken: 64 rows x 3 blobs x 2.64 MiB = 506 MiB on
each of them (FORMHP-VRAMLEDGER INVENTORY rank=3 / rank=4, 18.12. and 23.12.: free_min 2843 / 4953 MiB over a whole night). The plan gives them to experts; every other card's post is as before.

  * the whole boot plan of the Qwen's five cards: the V100s' lump and ledger without the ring, their places more, the 5090's and the 3080s' plan untouched, the plan says it by name;
  * booked stays the sum of the lump, no negative entry, no peak that never comes;
  * a boot of Marlin cards, a model with its own partner items and a caller's own posts: nothing changes."""
from __future__ import annotations

import dataclasses
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")
RING = "runtime: cold ring"


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    monkeypatch.setenv("FLLIPER_FORMHP_EXTERNAL_PEERS", "2")
    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", json.dumps([{"tp_rank": 3}, {"tp_rank": 4}]))
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    yield
    vl.set_plan(None)


def _boot(**kw):
    ext = topo.external_cards(2)
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2, prefill_mirror=fc._mirror_cards(3, ext),
                                            card_names=("5090", "3080a", "3080b", "v100a", "v100b"), vram_ledger=True, **kw))


def _entries(boot, card):
    return {e.name: e.mib for e in vl.entries_for_card(boot, card)}


def test_the_v100s_book_no_ring_and_hold_more_experts(monkeypatch):
    now = _boot()
    with monkeypatch.context() as m:
        m.setattr(fc, "cards_without_cold_kernel", lambda n: {})                                      # the plan of before
        old = _boot()
    ring = fp.peer_cold_ring_mib()
    assert ring == pytest.approx(64 * 3 * fp.expert_layer_bytes() / 2**20) and 500 < ring < 512
    more = int(ring * 2**20 // now.inputs.geometry.expert_layer_bytes)
    for c in (3, 4):
        assert now.plan.card_terms[c]["runtime"] * 1024 == pytest.approx(old.plan.card_terms[c]["runtime"] * 1024 - ring)
        assert now.plan.expert_layers[c] - old.plan.expert_layers[c] in (more, more + 1)
        a, b = _entries(now, c), _entries(old, c)
        assert RING in b and RING not in a and all(v >= 0 for v in a.values())
        lump = [n for n in a if n.startswith("runtime: ")]
        assert sum(a[n] for n in lump) == pytest.approx(now.plan.card_terms[c]["runtime"] * 1024)       # the entries are the lump
        assert {n: a[n] for n in lump} == pytest.approx({n: b[n] for n in lump if n != RING})            # and nothing else in it moved
        total = lambda e, boot: sum(v for n, v in e.items())                                             # noqa: E731
        assert abs(total(a, now) - total(b, old)) < 2 * now.inputs.geometry.expert_layer_bytes / 2**20   # the card is as full as before, with experts
    for c in (0, 1, 2):
        assert now.plan.card_terms[c] == old.plan.card_terms[c] and now.plan.expert_layers[c] == old.plan.expert_layers[c]
    note = [n for n in now.notes if n.startswith("cold ring: none booked")]
    assert len(note) == 1 and "3 (v100a, sm70_nvfp4_fp16), 4 (v100b, sm70_nvfp4_fp16)" in note[0] and f"= {more} expert places more each" in note[0]
    assert not [n for n in old.notes if n.startswith("cold ring")]


def test_nothing_changes_without_such_a_card(monkeypatch):
    monkeypatch.delenv(topo.PEER_CARDS_ENV)
    monkeypatch.setenv("FLLIPER_FORMHP_EXTERNAL_PEERS", "0")
    monkeypatch.delenv("FLLIPER_FOREIGN_RANKS")
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), vram_ledger=True))
    assert all(c.cold_ring for c in boot.plan.cards) and not [n for n in boot.notes if n.startswith("cold ring")]
    for c in (1, 2):
        assert _entries(boot, c)[RING] == pytest.approx(fp.peer_cold_ring_mib())


def test_posts_without_a_ring_lose_nothing():
    """The spec's posts and a model's own measured partner items name no ring: a card that builds none books them whole."""
    spec = fp.FormHPPosts.section_2_3(mtp_gib=2.5)
    assert spec.peer_cold_ring_gib == 0.0
    cards = [fp.FormHPCard(0, "host", 32607, role="host"), fp.FormHPCard(1, "a", 20480), fp.FormHPCard(2, "b", 16144, cold_ring=False)]
    plan = fp.solve_form_hp(cards, spec, fp.QWEN38_FLASH_NEXT_GEOMETRY)
    assert plan.card_terms[1]["runtime"] == plan.card_terms[2]["runtime"] == spec.peer_runtime_gib
    withring = dataclasses.replace(spec, peer_cold_ring_gib=0.5)
    plan = fp.solve_form_hp(cards, withring, fp.QWEN38_FLASH_NEXT_GEOMETRY)
    assert plan.card_terms[1]["runtime"] == spec.peer_runtime_gib and plan.card_terms[2]["runtime"] == pytest.approx(spec.peer_runtime_gib - 0.5)
    import inspect

    assert "peer_cold_ring_gib=0.0" in inspect.getsource(fc)                                            # Mistral Large 5's own items replace the lump: no ring in it


def test_the_switch_that_turns_the_ring_off_turns_the_credit_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD", "0")
    boot = _boot()
    assert boot.plan.posts.peer_cold_ring_gib == 0.0 and RING not in _entries(boot, 1) and RING not in _entries(boot, 3)
    assert not [n for n in boot.notes if n.startswith("cold ring")]
