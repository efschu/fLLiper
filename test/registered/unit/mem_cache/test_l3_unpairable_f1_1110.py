"""EVICT-SPILL 1110 F1 (boot 7xc3c, 1c): the terminal state "unpairable" ends the write-behind livelock.

METAL: ~9k KV pages whose QSA index twin was in NEITHER tier were "pending" for ever: every spill popped their 772 leaves and
``request``ed all their slots again (WAKE each time), the write-behind served them first (urgent), spent its 25 ms slice on their stat / pair
checks and re-requested what it did not reach (``hicache_storage`` ``_l3s.request(arena, slots[new[pos:...]])``). ``written_total`` stood at 85254
from 04:15 to 04:18, the pass rate went 7 -> 37 per second (``cont=1``), half the GIL went to it, prep_ms 14-32 s.

THE RULE: the pair gate (write-behind form, ``copy_sidecars=False``) records a KV page whose twin is in neither tier as UNPAIRABLE for this
(slot, generation) (``l3_secured.mark_unpairable``, the ``decline_stems`` form: memory only, a reused slot is new again) -- at the SECOND sighting
at least ``UNP_CONFIRM_S`` after the first (a KV page and its index are published one after the other: the first sighting is a strike only). The write-behind takes
such a slot out of ``new`` and out of the urgent set, never re-requests it, never counts it ``deferred`` (``cont`` falls back to 0), and
``request`` ignores it and wakes the writer only when it ADDED a slot.

Real C arenas (the QS pair-writer scaffolding of ``test_l3_qsa_pair_writers_0930``); gcc needed.

MUTANTS (each must turn this file red): ``mark_unpairable`` a no-op (the gate never makes it final), ``unpairable_mask`` None (the pass /
``request`` never see it), ``request`` waking on every call.
"""
from __future__ import annotations

import os
import shutil
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as _fe  # noqa: E402
from flliper.srt.mem_cache import l3_secured as l3s  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import PoolName  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_l3_qsa_pair_writers_0930 import (  # noqa: E402,F401  (_awake_gate stays imported: it is autouse there)
    KV_TOTAL,
    PAGES,
    Q_TOTAL,
    _awake_gate,
    _boot,
    _hashes,
    _put,
)

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")


@pytest.fixture(autouse=True)
def _confirm_window_zero(monkeypatch):
    """The second sighting is enough here; ``test_a_first_sighting_is_only_a_strike_...`` runs with a real window."""
    monkeypatch.setattr(l3s, "UNP_CONFIRM_S", 0.0)


def _final(be, passes=2):
    """The write-behind's passes until a page whose twin is in neither tier is FINAL (strike, then confirm). Returns the last pass's totals."""
    tot = None
    for _ in range(passes):
        tot = be.l3_write_behind_pass()
    return tot


def _prefill_gaps(be, hashes, gaps):
    """The prefix in L2: every KV page COMPLETE, the QSA index of the pages in ``gaps`` in neither tier."""
    for i, h in enumerate(hashes):
        _put(be._arenas[KV_TOTAL], be._get_suffixed_key(h), KV_TOTAL, 0x40 + i)
        if i not in gaps:
            _put(be._arenas[Q_TOTAL], be._get_suffixed_key(f"{h}.{PoolName.QSA_INDEXER}"), Q_TOTAL, 0x80 + i)


def _final_at(kv, slot):
    """True when (slot, current generation) is final; None (nothing marked in the arena) reads as False."""
    m = l3s.unpairable_mask(kv, [slot])
    return bool(m is not None and m[0])


def _slot(be, h):
    s = int(be._arenas[KV_TOTAL].find_slots([be._get_suffixed_key(h)])[0][0])
    assert s >= 0
    return s


def _livelock_shape(be, hs, passes=6):
    """The shape: every page's index is gone. Returns the per-pass totals and whether the requested set / WAKE stayed quiet."""
    kv = be._arenas[KV_TOTAL]
    slots = [_slot(be, h) for h in hs]
    outs, woke, queued = [], [], []
    for _ in range(passes):
        l3s.WAKE.clear()
        l3s.request(kv, slots)                       # what every spill call does for its pending leaves
        woke.append(l3s.WAKE.is_set())
        queued.append(l3s.has_urgent(kv))
        outs.append(be.l3_write_behind_pass())
    return outs, woke, queued


def _livelock_asserts(outs, woke, queued):
    """The acceptance of F1: from the third pass on (strike, confirm, final) nothing is re-asked, re-visited, deferred or woken for."""
    assert not any(woke[2:]), "request woke the write-behind for a set it already marked final: %r" % woke
    assert not any(queued[2:]), "the requested set holds slots that can never be written"
    for k, t in enumerate(outs[2:], start=3):
        assert t["unpaired"] == 0, "pass %d re-ran the pair gate over final pages" % k
        assert t["deferred"] == 0 and not t["sliced"], "pass %d defers / continues for final pages (cont)" % k
        assert t["new"] == 0 and t["written"] == 0
        assert t.get("unpairable_skipped", 0) == PAGES


def test_the_gate_marks_a_page_whose_twin_is_in_neither_tier_final(tmp_path, monkeypatch):
    be = _boot(tmp_path, monkeypatch, "f1a")
    hs = _hashes("a")
    _prefill_gaps(be, hs, gaps={3})
    kv = be._arenas[KV_TOTAL]
    first = be.l3_write_behind_pass()
    assert not first.get("unpairable_marked"), "the first sighting is a strike, not a verdict"
    tot = be.l3_write_behind_pass()
    assert tot.get("unpairable_marked") == 1
    m = l3s.unpairable_mask(kv, [_slot(be, h) for h in hs])
    assert m is not None and [bool(x) for x in m] == [i == 3 for i in range(PAGES)]
    # the others went to L3 (index first, then KV) in the first pass, the final one did not
    assert first["written"] == 2 * (PAGES - 1)
    assert not l3s.secured(kv, [_slot(be, hs[3])])[0]


def test_a_page_whose_twin_waits_in_the_qsa_arena_is_not_final(tmp_path, monkeypatch):
    """Danger direction: ``qsa_pending`` (the twin is in the QSA arena, not copied yet) is NOT unpairable -- only a twin in neither tier is."""
    be = _boot(tmp_path, monkeypatch, "f1b")
    hs = _hashes("b")
    _prefill_gaps(be, hs, gaps=set())
    # a zero budget for the QSA arena's copy: the index waits in L2, the KV pages are asked behind it
    be.l3_write_behind_pass(budget_bytes=1)
    m = l3s.unpairable_mask(be._arenas[KV_TOTAL], [_slot(be, h) for h in hs])
    assert m is None or not m.any(), "a twin that still waits in L2 must never make its KV page final"


def test_the_livelock_shape_ends_after_the_first_pass(tmp_path, monkeypatch):
    be = _boot(tmp_path, monkeypatch, "f1c")
    hs = _hashes("c")
    _prefill_gaps(be, hs, gaps=set(range(PAGES)))
    outs, woke, queued = _livelock_shape(be, hs)
    assert not outs[0].get("unpairable_marked") and outs[1].get("unpairable_marked") == PAGES, "strike, then final"
    _livelock_asserts(outs, woke, queued)


def test_request_ignores_final_slots_and_wakes_only_for_a_new_slot(tmp_path, monkeypatch):
    be = _boot(tmp_path, monkeypatch, "f1d")
    hs = _hashes("d")
    _prefill_gaps(be, hs, gaps={1})
    kv = be._arenas[KV_TOTAL]
    _final(be)
    final, other = _slot(be, hs[1]), _slot(be, hs[2])
    l3s.WAKE.clear()
    assert l3s.request(kv, [final]) == 0
    assert not l3s.has_urgent(kv) and not l3s.WAKE.is_set()
    l3s.request(kv, [other])
    assert l3s.has_urgent(kv) and l3s.WAKE.is_set(), "a NEW slot wakes the writer"
    l3s.WAKE.clear()
    l3s.request(kv, [other])
    assert not l3s.WAKE.is_set(), "the same slot again adds nothing: no wake-up (before: every spill woke it)"


def test_a_reused_slot_is_new_again(tmp_path, monkeypatch):
    be = _boot(tmp_path, monkeypatch, "f1e")
    hs = _hashes("e")
    _prefill_gaps(be, hs, gaps={3})
    kv = be._arenas[KV_TOTAL]
    _final(be)
    s = _slot(be, hs[3])
    assert l3s.unpairable_mask(kv, [s])[0]
    kv.free_slots([s], reason="test")
    reused = False
    for k in range(40):                               # new pages until the freed slot is handed out again
        stem = be._get_suffixed_key("%08x" % (0xf0000000 + k) + "ab" * 28)
        _put(kv, stem, KV_TOTAL, 9)
        if int(kv.find_slots([stem])[0][0]) == s:
            reused = True
            break
    assert reused, "fixture: the freed slot was handed out again"
    assert not _final_at(kv, s), "a reused slot carries another generation: new again"


def test_void_all_clears_the_final_state(tmp_path, monkeypatch):
    be = _boot(tmp_path, monkeypatch, "f1f")
    hs = _hashes("f")
    _prefill_gaps(be, hs, gaps={2})
    kv = be._arenas[KV_TOTAL]
    _final(be)
    assert l3s.unpairable_mask(kv, [_slot(be, hs[2])])[0]
    l3s.void_all(kv)
    assert not _final_at(kv, _slot(be, hs[2]))
    _final(be, passes=1)       # the strike went with the verdict: one pass is a first sighting again
    assert not _final_at(kv, _slot(be, hs[2]))


def test_log_line_and_feature_effect_name_the_effect(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "100000")
    be = _boot(tmp_path, monkeypatch, "f1g")
    hs = _hashes("g")
    _prefill_gaps(be, hs, gaps={0, 1})
    with caplog.at_level(logging.INFO):
        be.l3_write_behind_pass()
        be.l3_write_behind_pass()
        be.l3_write_behind_pass()
    assert any("unpairable_marked=" in m and "unpairable_skipped=" in m for m in caplog.messages), "the pass line names the final state"
    assert l3s.UNP_STATS["marked"] >= 2
    f = _fe._FEATURES.get("l3wb-unpairable")
    assert f is not None and f.counters.get("marked", 0) >= 2
    v, why, extra = f.verdict_fn(f, 60.0)
    assert v == "OK" and "marked=" in extra


def test_a_first_sighting_is_only_a_strike_and_a_twin_that_appears_in_between_never_makes_the_page_final(tmp_path, monkeypatch):
    """The publish race: a KV page and its index are published one after the other. A pass between the two sees the page without its twin
    (first sighting: a STRIKE, the page is asked again as before); the index lands; the next pass finds it and writes the pair -- the page
    must never have become final (it would never reach L3 again)."""
    be = _boot(tmp_path, monkeypatch, "f1h")
    hs = _hashes("h")
    _prefill_gaps(be, hs, gaps={3})
    kv = be._arenas[KV_TOTAL]
    be.l3_write_behind_pass()                                           # strike for page 3
    assert l3s.UNP_STATS["struck"] >= 1
    assert not _final_at(kv, _slot(be, hs[3]))
    _put(be._arenas[Q_TOTAL], be._get_suffixed_key(f"{hs[3]}.{PoolName.QSA_INDEXER}"), Q_TOTAL, 0x99)   # the index lands
    be.l3_write_behind_pass()
    be.l3_write_behind_pass()
    assert not _final_at(kv, _slot(be, hs[3])), "a page whose twin showed up is never final"
    assert be._stat_stems([be._get_suffixed_key(hs[3])]), "the page was written with its index"


def test_the_confirm_window_is_a_real_window(tmp_path, monkeypatch):
    """With a real window two quick passes are still no verdict; once it has passed the next sighting is."""
    monkeypatch.setattr(l3s, "UNP_CONFIRM_S", 30.0)
    be = _boot(tmp_path, monkeypatch, "f1i")
    hs = _hashes("i")
    _prefill_gaps(be, hs, gaps={2})
    kv = be._arenas[KV_TOTAL]
    for _ in range(3):
        be.l3_write_behind_pass()
    assert not _final_at(kv, _slot(be, hs[2])), "no verdict inside the window"
    monkeypatch.setattr(l3s, "UNP_CONFIRM_S", 0.0)                       # the window has passed
    be.l3_write_behind_pass()
    assert l3s.unpairable_mask(kv, [_slot(be, hs[2])])[0]


def test_mark_unpairable_unit_semantics(monkeypatch):
    monkeypatch.setattr(l3s, "UNP_CONFIRM_S", 5.0)

    class A:
        slots = 8

        def slot_gens_np(self, s):
            import numpy as _np
            return _np.arange(8, dtype=_np.int64)[_np.asarray(s)] + 1

    a = A()
    assert l3s.unpairable_mask(a, [1, 2]) is None, "nothing marked: the caller pays nothing"
    assert l3s.mark_unpairable(a, [1], [2], now=100.0) == 0                 # first sighting: a strike
    assert l3s.unpairable_mask(a, [1], [2]) is None, "a strike records no verdict"
    assert l3s.mark_unpairable(a, [1], [2], now=102.0) == 0                 # inside the window
    assert l3s.mark_unpairable(a, [1], [2], now=105.0) == 1                 # confirmed
    assert l3s.unpairable_mask(a, [1], [2])[0]
    assert not l3s.unpairable_mask(a, [1], [3])[0], "another generation of the slot is new again"
    assert l3s.mark_unpairable(a, [4], [5], final=True) == 1 and l3s.unpairable_mask(a, [4], [5])[0]
    assert l3s.unpairable_mask(a, [4])[0], "gens=None reads the arena's current generation (slot 4 -> 5)"
    assert l3s.mark_unpairable(a, [9], [1], final=True) == 0, "a slot out of range is nothing"


def _heal_scenario(be, hs):
    """Page 3 is FINAL (its twin was in neither tier); then the twin comes back to the QSA arena (a re-hit recomputed the index) and goes to L3."""
    _prefill_gaps(be, hs, gaps={3})
    _final(be)
    kv = be._arenas[KV_TOTAL]
    assert _final_at(kv, _slot(be, hs[3])) and not be._stat_stems([be._get_suffixed_key(hs[3])])
    _put(be._arenas[Q_TOTAL], be._get_suffixed_key(f"{hs[3]}.{PoolName.QSA_INDEXER}"), Q_TOTAL, 0x99)   # the twin returns
    healed = 0
    for _ in range(3):
        healed += int(be.l3_write_behind_pass().get("unpairable_healed", 0))
    return kv, healed


def _heal_asserts(be, hs, kv, healed):
    assert healed >= 1, "the pass line must count the heal (unpairable_healed)"
    assert not _final_at(kv, _slot(be, hs[3])), "A1: the final mark is gone once the twin's copy reached L3"
    assert be._stat_stems([be._get_suffixed_key(hs[3])]), "the healed page is new again and written with its index"


def test_a1_a_twin_that_returns_heals_the_final_page(tmp_path, monkeypatch):
    """Review A1 (c): the one real remainder of F1 -- a page stayed final although its twin came back later (capacity leak in L2)."""
    be = _boot(tmp_path, monkeypatch, "a1")
    hs = _hashes("j")
    kv, healed = _heal_scenario(be, hs)
    _heal_asserts(be, hs, kv, healed)
    assert l3s.UNP_STATS["healed"] >= 1


def test_a1_clear_unpairable_unit():
    class A:
        slots = 8

    a = A()
    assert l3s.clear_unpairable(a, [1], [2]) == 0, "nothing marked: nothing to clear"
    l3s.mark_unpairable(a, [1, 2], [2, 3], final=True)
    assert l3s.clear_unpairable(a, [1], [9]) == 0, "another generation: the mark stays"
    assert l3s.unpairable_mask(a, [1], [2])[0]
    assert l3s.clear_unpairable(a, [1], [2]) == 1
    assert not l3s.unpairable_mask(a, [1], [2])[0] and l3s.unpairable_mask(a, [2], [3])[0]


def test_a1_mutant_without_the_heal_is_red(tmp_path, monkeypatch):
    from flliper.srt.mem_cache.hicache_storage import HiCacheFile

    be = _boot(tmp_path, monkeypatch, "a1m")
    hs = _hashes("k")
    with mock.patch.object(HiCacheFile, "_l3wb_heal_unpairable", lambda self, arena, stems: 0):
        kv, healed = _heal_scenario(be, hs)
    with pytest.raises(AssertionError):
        _heal_asserts(be, hs, kv, healed)


# ------------------------------------------------------------------------------------------------------------------ mutants
def _run_mutant(tmp_path, monkeypatch, name, patch):
    be = _boot(tmp_path, monkeypatch, name)
    hs = _hashes("m")
    _prefill_gaps(be, hs, gaps=set(range(PAGES)))
    with patch:
        outs, woke, queued = _livelock_shape(be, hs)
    return outs, woke, queued


@pytest.mark.parametrize("label,patch", [
    ("mark_is_a_no_op", mock.patch.object(l3s, "mark_unpairable", lambda *a, **k: 0)),
    ("mask_is_blind", mock.patch.object(l3s, "unpairable_mask", lambda *a, **k: None)),
])
def test_mutant_no_final_state_is_red(tmp_path, monkeypatch, label, patch):
    """The livelock asserts MUST fail when the final state is not kept / not seen -- the behaviour comes back."""
    outs, woke, queued = _run_mutant(tmp_path, monkeypatch, "mut_" + label, patch)
    with pytest.raises(AssertionError):
        _livelock_asserts(outs, woke, queued)


def test_mutant_request_waking_on_every_call_is_red(tmp_path, monkeypatch):
    be = _boot(tmp_path, monkeypatch, "mut_wake")
    hs = _hashes("w")
    _prefill_gaps(be, hs, gaps={2})
    kv = be._arenas[KV_TOTAL]
    be.l3_write_behind_pass()
    other = _slot(be, hs[1])
    l3s.request(kv, [other])

    def wake_always(arena, slots):
        l3s.WAKE.set()
        return len(list(slots))

    l3s.WAKE.clear()
    with mock.patch.object(l3s, "request", wake_always):
        l3s.request(kv, [other])
    with pytest.raises(AssertionError):
        assert not l3s.WAKE.is_set(), "the same slot again adds nothing: no wake-up"
