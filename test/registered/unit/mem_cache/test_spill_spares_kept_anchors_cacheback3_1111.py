"""formhp-cacheback3-1111: the spill that makes room for a new anchor takes a NON-kept anchor first.

hf6g C1, ANCHOR-KEPT-LEAVES: 5 kept anchors (anchored, not capped) left the host through
``_pdflip_flush_spill_room`` / the last resort (``l3_present=1 host_after=0 device=0``: secured, only in L3 afterwards) -- the picker never looked at the
two-anchor rule. The 61 device-side leaves of that boot all kept their host copy (``host_after=1``): plain tiering, no loss. Now: kept anchors go LAST
(only when every candidate is kept does the old choice stand)."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import mamba_arena_displace as MAD  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as URCMOD  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC  # noqa: E402


def _node(nid, kept):
    return SimpleNamespace(id=nid, _pdflip_anchored=kept, _pdflip_capped=False)


def _anchor(nid, depth, kept):
    return MAD.OwnedAnchor(node=_node(nid, kept), depth=depth, rid="", slots=(nid,))


def _fake(cands, picked):
    def pick(cs, **kw):
        picked.append([a.node.id for a in cs])
        return cs[0] if cs else None

    return SimpleNamespace(
        __dict__={}, root_node=None, _pdflip_anchor_of=lambda n, mp, allow_end=False: None,
        _r12_anchor_deletable=lambda a: a, _pdflip_park_chain=lambda: set(), _pdflip_claim_lane=lambda node, park=False: 0), pick


def _run(monkeypatch, cands):
    picked = []
    fake, pick = _fake(cands, picked)
    monkeypatch.setattr(MAD, "tree_anchors", lambda **kw: list(cands))
    monkeypatch.setattr(MAD, "pick_last_resort_victim", pick)
    monkeypatch.setattr(URCMOD.envs.FLLIPER_PDFLIP_MAMBA_SPILL_LAST_RESORT, "get", lambda: True)
    URC._pdflip_last_resort_victim(fake, SimpleNamespace(id=999), SimpleNamespace())
    return picked[0]


def test_the_last_resort_offers_non_kept_anchors_before_kept_ones(monkeypatch):
    """RED before: the picker saw the kept anchors too (and took the shallowest of all)."""
    got = _run(monkeypatch, [_anchor(1, 100, True), _anchor(2, 200, False), _anchor(3, 150, True)])
    assert got == [2], "only the non-kept anchor is offered while one exists"


def test_when_every_candidate_is_kept_the_old_choice_stands(monkeypatch):
    got = _run(monkeypatch, [_anchor(1, 100, True), _anchor(3, 150, True)])
    assert got == [1, 3]


def test_a_capped_anchor_counts_as_non_kept(monkeypatch):
    capped = _anchor(4, 300, True)
    object.__setattr__(capped.node, "_pdflip_capped", True)
    got = _run(monkeypatch, [_anchor(1, 100, True), capped])
    assert got == [4]


def test_mutant_without_the_kept_filter_offers_all(monkeypatch):
    """MUTANT: if is_kept always said False nothing is spared (the first test is red)."""
    monkeypatch.setattr(URCMOD._mamba_evict_probe, "is_kept", lambda n: True)   # every anchor kept -> old choice
    got = _run(monkeypatch, [_anchor(1, 100, True), _anchor(2, 200, False)])
    assert got == [1, 2]
