# SPDX-License-Identifier: Apache-2.0
"""formhp-hf6z-1112: an anchor released by ANY spill (flush_spill / K15 evict spill -- not only turn_end_spill and the K2B spills) carries the ``pdflip_anchor_secured`` mark, so the match's
anchor fallback (``_pdflip_aor_fallback``) asks L3 for it.

hf6y 08:19-08:25 (boot_weg2_*fe335e8409*.D.log): round 1 of a session ended at 23546 (RESUMABLE depth=23488 last_track=23552); ``DISPLACE why=flush_spill ... node=1134 depth=23552 copy=L3``
and ``node=1130 depth=23488`` took both anchors out of the arena with their L3 copy; round 2 (rid b357b26c) found ``refused reached=23616 accepted=0 ...
MambaComponent:absent=3968`` and recomputed 23552 tokens from 0 -- no ANCHOR-RESUME-L3 line: the fallback's candidates need the mark, and ``_pdflip_release_anchor`` (the funnel of flush_spill)
set none. The REAL ``_pdflip_release_anchor`` and the REAL ``pdflip_anchor_only_read`` + fallback (the harness of test_anchor_l3_resume_1101).
"""
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.environ import envs
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.pdflip import mamba_arena_displace as mad

import test_anchor_l3_resume_1101 as R


def _spill(monkeypatch, why):
    """``_pdflip_release_anchor`` over a stub tree whose store holds the victim's anchor (anchor_held True) and whose L3 record says secured."""
    t = object.__new__(urc.UnifiedRadixCache)
    t.components = {ComponentType.MAMBA: object()}
    t._evict_component_and_detach_lru = lambda node, c, target=None, tracker=None: None
    t._update_evictable_leaf_sets = lambda node: None
    mp = types.SimpleNamespace(arena=object(), _backend=object(), drop_unreferenced=lambda slots: len(slots), anchor_held=lambda h: True)
    t._pdflip_mamba_pool = lambda: mp
    monkeypatch.setattr(l3s, "secured", lambda arena, slots, backend=None, evicting_ok=False: np.array([True] * len(slots)))
    base = urc.BASE_COMPONENT_TYPE
    node = types.SimpleNamespace(id=1134, evicted=False, children={}, component_data={base: types.SimpleNamespace(host_value=None)}, hash_value=[11, 12],
                                 _pdflip_end_anchor=False, pdflip_anchor_secured=False)
    victim = mad.OwnedAnchor(node=node, depth=23552, rid="", slots=(3, 4))
    st = types.SimpleNamespace(displaced_share=0, displaced_full=0, dropped=0)
    return t, victim, mp, st, node


def test_every_release_marks_the_node_secured_flush_spill_included(monkeypatch):
    for why in ("flush_spill", "turn_end_spill", "park_first_spill", "full"):
        t, v, mp, st, node = _spill(monkeypatch, why)
        assert t._pdflip_release_anchor(v, mp, st, why=why, for_rid="flush") == 2
        assert node.pdflip_anchor_secured is True, why


def test_the_mark_needs_the_store_to_hold_the_anchor_no_blind_mark(monkeypatch):
    t, v, mp, st, node = _spill(monkeypatch, "flush_spill")
    mp.anchor_held = lambda h: False                                   # the index does not hold it: no mark (the fallback would only miss)
    t._pdflip_release_anchor(v, mp, st, why="flush_spill", for_rid="flush")
    assert node.pdflip_anchor_secured is False


def _scenario(monkeypatch, switch_on):
    """Round 1 anchored the nodes of 3 and 4 pages; the flush spill releases them through the REAL funnel ``_pdflip_release_anchor`` (stateless nodes, L3 holds the bytes); round 2's match ends one
    node past them (an unanchored KV node). Returns (tree, resumed depth of round 2's anchor read)."""
    if not switch_on:
        monkeypatch.setenv("FLLIPER_PDFLIP_RELEASE_MARKS_SECURED", "0")
    store = R._Store({"p3", "p2"})
    t, (n1, n2, n3, n4, n5) = R._tree(monkeypatch, store, [(1, False), (2, False), (3, False), (4, False), (5, False)])
    mp = types.SimpleNamespace(arena=object(), _backend=object(), drop_unreferenced=lambda slots: len(slots), anchor_held=lambda h: True)
    monkeypatch.setattr(t, "_pdflip_mamba_pool", lambda: mp, raising=False)
    monkeypatch.setattr(l3s, "secured", lambda arena, slots, backend=None, evicting_ok=False: np.array([True] * len(slots)))
    monkeypatch.setattr(t, "_evict_component_and_detach_lru", lambda node, c, target=None, tracker=None: None, raising=False)
    t.components = dict(getattr(t, "components", {}) or {})
    st = types.SimpleNamespace(displaced_share=0, displaced_full=0, dropped=0)
    monkeypatch.setattr(t, "_update_evictable_leaf_sets", lambda node: None, raising=False)
    for i, n in enumerate((n3, n4)):
        n.id, n.evicted = 1130 + i, False
        n.component_data[ComponentType.MAMBA].host_value = None
        if not getattr(n, "hash_value", None):
            n.hash_value = [10 + i]
        n.pdflip_anchor_secured = False                                     # what the flush_spill route left before the fix
        v = mad.OwnedAnchor(node=n, depth=(3 + i) * R.PAGE, rid="", slots=(3 + i,))
        assert t._pdflip_release_anchor(v, mp, st, why="flush_spill", for_rid="flush") == 1   # the REAL funnel
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        return t, t.pdflip_anchor_only_read(R._req(5 * R.PAGE, sad=0, rid="b357b26c")), (n3, n4)


def test_scenario_b357b26c_round_two_resumes_from_the_flush_spilled_anchor(monkeypatch, caplog):
    """THROUGH the real funnel: the release marks the node, the fallback (which now asks ``_pdflip_anchor_secured_holds``, memory only) reads the deepest anchor back -- 1 page recomputed instead of 5."""
    with caplog.at_level(logging.INFO):
        t, resumed, (n3, n4) = _scenario(monkeypatch, True)
    assert resumed == 4 * R.PAGE and n4.pdflip_anchor_secured is True
    assert any("ANCHOR-RESUME-L3" in r.getMessage() for r in caplog.records)


def test_scenario_mutant_the_release_funnel_without_the_mark_leaves_round_two_at_zero(monkeypatch):
    """MUTANT = hf6y: the funnel sets no mark, the fallback has no candidate, the read resumes at 0 (5 pages recomputed)."""
    t, resumed, (n3, n4) = _scenario(monkeypatch, False)
    assert resumed == 0 and n4.pdflip_anchor_secured is False


def test_the_fallback_skips_a_stale_mark_without_reading_the_store(monkeypatch):
    """review 1.3: the mark stands but the bytes are gone (anchor_held False) -> no candidate, no synchronous store read on the scheduler thread."""
    store = R._Store({"p3", "p2"})
    t, (n1, n2, n3, n4, n5) = R._tree(monkeypatch, store, [(1, False), (2, False), (3, False), (4, False), (5, False)])
    mp = types.SimpleNamespace(arena=object(), _backend=object(), anchor_held=lambda h: False)
    monkeypatch.setattr(t, "_pdflip_mamba_pool", lambda: mp, raising=False)
    reads = []
    monkeypatch.setattr(t, "_pdflip_aor_read_attach", lambda *a, **k: reads.append(a) or 0)
    for i, n in enumerate((n3, n4)):
        n.id = 1130 + i
        n.component_data[ComponentType.MAMBA].host_value = None
        n.hash_value = n.hash_value or [1]
        n.pdflip_anchor_secured = True
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        t.pdflip_anchor_only_read(R._req(5 * R.PAGE, sad=0))
    assert len(reads) == 1, "only the exact read at the KV end; the stale-marked ancestors are not tried"
    assert n4.pdflip_anchor_secured is False, "the holds-check cleared the stale mark"


def test_mutant_switch_off_leaves_the_flush_spill_node_unmarked(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_RELEASE_MARKS_SECURED", "0")
    t, v, mp, st, node = _spill(monkeypatch, "flush_spill")
    t._pdflip_release_anchor(v, mp, st, why="flush_spill", for_rid="flush")
    assert node.pdflip_anchor_secured is False, "the hf6y behaviour: the fallback never asks L3 for this anchor"


def test_the_write_ack_path_calls_note_write_ack_after_the_cap_drain_and_never_fails_without_it():
    """formhp-ackcompact-1112 hook (seat implementer's request): ``_finish_write_through_ack`` calls ``formhp_seats.note_write_ack()`` right after ``_pdflip_cap_drain()``, inside try/except
    (the module may be absent on a line without the seat work)."""
    import inspect

    src = inspect.getsource(urc.UnifiedRadixCache._finish_write_through_ack)
    i, j = src.index("self._pdflip_cap_drain()"), src.index('getattr(_formhp_seats, "note_write_ack", None)')
    assert i < j < src.index("staging_write_ring is not None") and "except Exception" in src[j:j + 400]


# ------------------------------------------------------------------------------------------- review B2: the read costs ms, named in the lines
def test_the_anchor_read_lines_carry_ms_and_the_running_sums_and_the_clock_closes(monkeypatch, caplog):
    t, resumed, (n3, n4) = _scenario(monkeypatch, True)
    assert "_aor_t0" not in t.__dict__, "the clock is closed after the admission's reads (no stale start)"
    st = urc._AOR_STATS
    assert st["reads"] >= 1 and st["ms_max"] >= 0.0


def test_ms_text_and_every_read_line_name_ms(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        t, resumed, _n = _scenario(monkeypatch, True)
    lines = [r.getMessage() for r in caplog.records if "ANCHOR-ONLY-READ" in r.getMessage() or "ANCHOR-RESUME-L3" in r.getMessage()]
    assert lines and all(" ms=" in ln and "read_ms_sum=" in ln and "reads=" in ln for ln in lines), lines


def test_the_hook_checks_for_the_function_instead_of_swallowing_an_attribute_error(monkeypatch):
    """review of linec: getattr(_formhp_seats, 'note_write_ack', None) -- absent = no call; an AttributeError raised INSIDE the call is a real error, named once (the ack goes on)."""
    import inspect

    src = inspect.getsource(urc.UnifiedRadixCache._finish_write_through_ack)
    assert 'getattr(_formhp_seats, "note_write_ack", None)' in src and "except (AttributeError" not in src
