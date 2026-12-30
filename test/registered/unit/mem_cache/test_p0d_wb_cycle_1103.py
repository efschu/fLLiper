"""P0D Fix 1 (230az): the L3 write-behind cycle ends again, QSA and KV are written.

THE METAL. ``cont=1`` in 6997 of 7022 passes on: the anchor arena (two 115 MB anchors per pass, 130-240 ms against a 25 ms slice) was
cut every pass and its own cut set ``sliced``, so the cycle never ended; the QSA arena stayed ``done`` since the cycle before -- the QSA pages the L3
cap had taken (S109-A5 declares them new) were never written again, every KV page waited on the pair gate (``L3-SIDECAR-COUPLE kv=256
qsa_on_disk=0 qsa_pending=256``): kv_pages 0 for 22 minutes. Ordinary arenas were cut by the anchor slices before their first slice (3002 of 3470 passes
``slices=1 deferred=16428``). ``has_urgent`` at the sort and ``take_urgent`` at the visit raced (13 % of the passes lost their request).

Pinned on the real C arenas (the 540 / F3 scaffolding): (c) a cycle ends although anchors arrive in every pass, (b) a request lifts ``done`` of the
requested arena and of its QSA twin, (a) a request that arrives after the order was decided stays queued. DANGER DIRECTION: more L3 writes, never
a page freed without its copy; anchors are still written every pass. Mutants: the anchor cut still sets ``sliced``; ``done`` lifted without the
twin; the snapshot taken at the visit (the race).
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")

import os
import shutil

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.mem_cache import hicache_storage as HS  # noqa: E402
from flliper.srt.mem_cache import l3_secured as l3s  # noqa: E402
from flliper.srt.mem_cache.canonical_page_store import CanonicalExtentWindow  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import PoolName  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402

from test_l3wb_anchor_first_540 import A_TOTAL, SLICE_S, STEM_S, TOTAL, _awake_gate, _backend, _Clock, _no_quiet, _put  # noqa: E402,F401
from test_p0b_l3wb_urgent_first_1103 import _fresh_anchors, _pass, _slow  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

Q_TOTAL = 32


def _setup(tmp_path, monkeypatch, kv_backlog=0, q_slots=2048):
    be, kv, an = _backend(tmp_path, monkeypatch)
    be.canonical_qsa_page = CanonicalExtentWindow(Q_TOTAL, ((0, Q_TOTAL),), label="qsa")
    be._canonical_probe_mismatch = lambda: None
    q = ShmArena(str(tmp_path / "shm" / f"arena-q-{Q_TOTAL}.bin"), Q_TOTAL, q_slots)
    be._arenas = {TOTAL: kv, Q_TOTAL: q, A_TOTAL: an}
    clock = _Clock()
    monkeypatch.setattr(HS, "time", clock)
    _slow(be, clock, monkeypatch)
    for i in range(kv_backlog):                       # an ordinary KV backlog with no QSA index: it stays pair-gated, the cycle has work
        _put(kv, be._get_suffixed_key(f"b{i:05d}" + "ee" * 30), TOTAL, i)
    return be, kv, q, an


def _pair(be, kv, q, tag, n):
    """n new (QSA index, KV page) pairs; returns (kv stems, qsa stems)."""
    hs = [f"{tag}{i:05d}" + "ab" * 30 for i in range(n)]
    ks = [be._get_suffixed_key(h) for h in hs]
    qs = [be._get_suffixed_key(f"{h}.{PoolName.QSA_INDEXER}") for h in hs]
    for i in range(n):
        _put(q, qs[i], Q_TOTAL, i)
        _put(kv, ks[i], TOTAL, i)
    return ks, qs


def test_the_cycle_ends_although_the_anchor_arena_is_cut_in_every_pass(tmp_path, monkeypatch):
    """Fix 1c. Pass 1 secures cycle 1. Then 40 new pairs arrive while two new anchors arrive in EVERY pass (each cut by the slice): the cycle
    must end (a pass with ``sliced`` False), the next cycle visits QSA before KV, and every new pair ends on disk. Before: ``sliced`` in every pass,
    QSA ``done``, the KV pages pair-gated."""
    be, kv, q, an = _setup(tmp_path, monkeypatch)
    ks0, qs0 = _pair(be, kv, q, "a", 10)
    cont, ended = False, 0
    for _ in range(6):                                   # cycle 1
        _fresh_anchors(be, an, "c1_")
        tot, cont = _pass(be, cont)
        ended += 0 if cont else 1
        if ended:
            break
    assert ended and all(be._stem_exists(s) for s in ks0 + qs0)
    ks, qs = _pair(be, kv, q, "n", 40)                    # new pages after the cycle: QSA is ``done`` now
    cycles_ended, own_cut = 0, 0
    for k in range(40):
        _fresh_anchors(be, an, f"c2_{k}_")
        tot, cont = _pass(be, cont)
        own_cut += int(tot.get("own_cut", 0))
        cycles_ended += 0 if cont else 1
        if all(be._stem_exists(s) for s in ks + qs):
            break
    assert cycles_ended >= 1, "a cycle ended although the anchors keep coming"
    assert all(be._stem_exists(s) for s in qs), "the QSA index pages were written (they were 'done' for good)"
    assert all(be._stem_exists(s) for s in ks), "the KV pages passed the pair gate once their index was on disk"


def test_an_anchor_cut_does_not_set_sliced_an_ordinary_cut_does(tmp_path, monkeypatch):
    be, kv, q, an = _setup(tmp_path, monkeypatch)
    _fresh_anchors(be, an, "x_")
    tot, cont = _pass(be, False)                          # anchors only: the anchor slice is far over the budget
    assert tot["anchor_written"] == 2 and tot.get("own_cut", 0) >= 0
    assert not tot["sliced"], "the anchor arena's own cut must not hold the cycle open"
    be2_kv = [be._get_suffixed_key(f"z{i:05d}" + "dd" * 30) for i in range(400)]
    for i, st in enumerate(be2_kv):
        _put(kv, st, TOTAL, i)
    tot, cont = _pass(be, False)
    assert tot["sliced"], "an ordinary arena's cut (400 stems of backlog against the slice) still continues the cycle"


def test_the_ordinary_arena_is_not_cut_by_the_anchor_slices_before_it(tmp_path, monkeypatch):
    """Fix 1c: the budget of an ordinary arena starts after the preferred arenas -- it gets its slice although the anchor slices alone are 3x the deadline."""
    be, kv, q, an = _setup(tmp_path, monkeypatch)
    ks, qs = _pair(be, kv, q, "o", 8)
    _fresh_anchors(be, an, "y_")
    tot, _c = _pass(be, False)
    assert tot["anchor_written"] == 2
    assert all(be._stem_exists(s) for s in qs), "the QSA arena got its slice behind the anchor arena"


def test_a_request_lifts_done_of_the_arena_and_of_its_qsa_twin(tmp_path, monkeypatch):
    """Fix 1b. QSA is ``done`` in an open cycle (a big ordinary backlog keeps it open); new pairs arrive and their KV slots are requested (what F1 /
    the claim census do): both the KV arena and the QSA twin are lifted, QSA is written first, the requested KV pages pass the pair gate."""
    be, kv, q, an = _setup(tmp_path, monkeypatch, kv_backlog=600)
    ks0, qs0 = _pair(be, kv, q, "a", 10)
    cont = False
    tot, cont = _pass(be, cont)
    assert cont, "precondition: the cycle stays open (the backlog)"
    assert getattr(q, "_l3wb_done", False), "precondition: the QSA arena is done for this cycle"
    ks, qs = _pair(be, kv, q, "u", 10)
    for st in ks:
        slot = int(kv.find_slots([st])[0][0])
        l3s.request(kv, [slot])
    for _ in range(3):
        tot, cont = _pass(be, cont)
        if all(be._stem_exists(s) for s in ks):
            break
    assert all(be._stem_exists(s) for s in qs), "the QSA twin was visited again (done lifted)"
    assert all(be._stem_exists(s) for s in ks), "the requested KV pages were written behind their index"


def test_a_request_that_arrives_after_the_order_was_decided_stays_queued(tmp_path, monkeypatch):
    """Fix 1a (the race): ``request`` lands after the snapshot but before the arena is visited. It must NOT be drained by this pass (before: the
    visit's ``take_urgent`` took it, and the cut that followed lost it)."""
    be, kv, q, an = _setup(tmp_path, monkeypatch)
    ks, qs = _pair(be, kv, q, "r", 3)          # few pairs: the KV arena IS visited in the same pass (a big backlog ends the pass before it)
    _fresh_anchors(be, an, "r_")
    slots = [int(kv.find_slots([st])[0][0]) for st in ks]
    real = an.complete_census
    fired = []

    def census_then_request():
        if not fired:
            fired.append(1)
            l3s.request(kv, slots)          # the scheduler thread's request, after the pass chose its order
        return real()

    monkeypatch.setattr(an, "complete_census", census_then_request)
    _pass(be, False)
    left = set(l3s.peek_urgent(kv).tolist())
    assert set(slots) <= left, "the late request was drained by a pass that did not decide on it"
    monkeypatch.setattr(an, "complete_census", real)
    tot, _c = _pass(be, False)
    assert tot["urgent_arenas"] >= 1, "the next pass decides on the request (its snapshot names the KV arena)"
    assert not l3s.peek_urgent(kv).shape[0], "and drains exactly what it decided on"


def test_urgent_slots_a_cut_did_not_reach_are_requested_again(tmp_path, monkeypatch):
    be, kv, q, an = _setup(tmp_path, monkeypatch)
    ks, qs = _pair(be, kv, q, "k", 300)
    for st in ks:
        l3s.request(kv, [int(kv.find_slots([st])[0][0])])
    tot, _c = _pass(be, False)
    # 300 requested pages cost more than one slice: the unserved rest is back in the set, not lost
    rest = l3s.peek_urgent(kv)
    served_or_left = tot.get("urgent", 0) + int(rest.shape[0])
    assert int(rest.shape[0]) > 0 and served_or_left >= 300 - 20


def test_switch_zero_is_the_pre_0d_pass_the_ordinary_arena_is_cut_by_the_anchor_slices(tmp_path, monkeypatch):
    """Red side: with FLLIPER_PDFLIP_L3WB_URGENT_FIRST=0 the one global deadline is used up by the anchor slice: the QSA / KV arenas get no slice
    behind it (``slices == 1``, the boot A shape); with the switch on they get theirs in the same pass."""
    res = {}
    for on in (False, True):
        sub = tmp_path / ("on" if on else "off")
        sub.mkdir()
        with envs.FLLIPER_PDFLIP_L3WB_URGENT_FIRST.override(on):
            be, kv, q, an = _setup(sub, monkeypatch)
            _pair(be, kv, q, "s", 8)
            _fresh_anchors(be, an, "off_")
            tot, _c = _pass(be, False)
        res[on] = tot["slices"]
    assert res[False] == 1 and res[True] >= 2, res


def test_an_anchor_arena_cut_in_its_own_budget_does_not_hold_the_cycle_open(tmp_path, monkeypatch):
    """Fix 1c, the cut itself: the anchor arena is forced to slice stem by stem (the metal: 2 anchors x 130-240 ms against 25 ms, step 4 -> cut after
    the first). Its own cut is counted (``own_cut``) and must not set ``sliced`` -- before, it kept ``cont`` True in 6997 of 7022 passes."""
    be, kv, q, an = _setup(tmp_path, monkeypatch)
    _fresh_anchors(be, an, "cut_")
    an._l3wb_step = 1
    tot, _c = _pass(be, False)
    assert tot.get("own_cut", 0) >= 1, tot
    assert not tot["sliced"], "the anchor arena's own cut held the cycle open"
    assert tot["anchor_written"] >= 1


def _evict_like_the_evictor(be, stems, policy):
    """The L3 evictor's unlink of an anchor: the file, the index entry (``_l3sec_on_evict`` voids the record) and, for a POLICY victim
    (path cap / share / past the grace), the hook that tells the write-behind not to write it again."""
    for st in stems:
        os.remove(be._existing_path(st))
        be._l3sec_on_evict(st)
        if policy:
            be._l3sec_on_policy_evict(st)


def test_a_policy_evicted_anchor_is_not_written_again_a_lru_evicted_one_is_P0D_fix2(tmp_path, monkeypatch):
    """P0D Fix 2, the anchor ping-pong: S109-A5 declares a page the L3 evictor took 'new' while it sits COMPLETE in L2 and writes it again at once
    (115 MB, a fresh file, a fresh book time). For an anchor the evictor took BY POLICY (path cap / share / past the grace) that rewrite is the
    ping-pong the policy exists to end: not written again. Control: an anchor the plain LRU took is still rewritten (S109-A5 unchanged), and a
    policy victim a claim asks for (``request``) is written anyway (the claim needs room from that slot)."""
    be, kv, q, an = _setup(tmp_path, monkeypatch)
    pol = _fresh_anchors(be, an, "pol_", n=2)
    tot, _c = _pass(be, False)
    assert tot["anchor_written"] == 2 and all(be._stem_exists(s) for s in pol)
    _evict_like_the_evictor(be, pol, policy=True)
    assert not any(be._stem_exists(s) for s in pol)
    tot, _c = _pass(be, False)
    assert tot["anchor_written"] == 0 and tot.get("declined", 0) == 2, "a policy-evicted anchor was written again (the ping-pong): %r" % (tot,)
    assert not any(be._stem_exists(s) for s in pol)
    # a claim asks for one of the declined slots: written anyway
    slot = int(an.find_slots([pol[0]])[0][0])
    l3s.request(an, [slot])
    tot, _c = _pass(be, False)
    assert tot["anchor_written"] == 1 and be._stem_exists(pol[0]) and not be._stem_exists(pol[1]), "a requested slot must be written even if declined"
    # control: an LRU-evicted anchor (no policy hook) is rewritten as before
    lru = _fresh_anchors(be, an, "lru_", n=2)
    tot, _c = _pass(be, False)
    assert tot["anchor_written"] == 2
    _evict_like_the_evictor(be, lru, policy=False)
    tot, _c = _pass(be, False)
    assert tot["anchor_written"] == 2 and tot.get("declined", 0) == 0, "S109-A5 for an LRU-evicted anchor must be unchanged"


def test_the_policy_hook_is_wired_into_the_evictor_P0D_fix2():
    """The evictor of a real HiCacheFile is given the hook (``__init__`` builds it; a source pin: the evictor needs a store directory and rank
    identity that a unit test does not stand up) and the evictor class carries the attribute and calls it on a policy victim."""
    import inspect

    from flliper.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

    src = inspect.getsource(HS.HiCacheFile.__init__)
    assert "self._evictor._on_policy_evict = self._l3sec_on_policy_evict" in src
    assert "_on_policy_evict" in inspect.getsource(LRUFileEvictor.__init__)
    assert "_hook(_ov)" in inspect.getsource(LRUFileEvictor._policy_evict_one_locked)
