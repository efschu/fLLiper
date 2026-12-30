"""P0E LB-EVICT-BUDGET (Paket 0e, 03.11.): the load-back's room eviction runs against a closed scheduler-thread budget per pass.

THE METAL (boot 230bc, D TP0): ``FORMHP-PFGAP pass=230 sched_ms=3104.2 other_ms=2295.4`` -- three requests refused
``gate=loadback_no_room`` after their load-back evictions; per refusal ``local_pp_room`` evicted the shortfall and the xsn285 drain asked
for EVERY evictable row on top (``PDFLIP-LOADBACK-EVICT ... requested=249600 evicted=6720``), each ``evict()`` ending in the blocking
drain of every in-flight write (``#1465 WRITE-BACK DRAIN ... own=all`` 118-125 ms). Stack at 2076 ms: ``load_back:11760 -> evict ->
drive_eviction -> _peel -> _peel_heap``.

Every test drives the REAL code (``UnifiedRadixCache.load_back`` / ``evict`` / ``_evict_device_leaf``, ``FullComponent._peel`` /
``_peel_heap``) on stand-ins; time is a fake clock in ``lb_evict_budget``.

DANGER DIRECTIONS pinned here: (a) the order of the evictions is the unchanged LRU heap -- a budget only cuts it short; (b) a walk always
takes its first leaf (progress), a deferred load-back is refused like the floor (locks unwound, ``_h105e_floor_refused``); (c) a Form A
group, the switch off, an agreed room keep the old path byte for byte; (d) a stopped walk runs no fallback pass (no UD-LAST drop, no
blocking pass 3); (e) the xsn184 all-writes drain is never taken inside a budgeted walk, the leaf is left untouched.
Mutants (each red here): no deadline check in the heap loop; deadline before the first leaf; the full drain not skipped; DEFER
ignored; tail drain always blocking; xsn184 drain inside the walk; eligibility without the solo check; fallback pass not gated.
"""
from __future__ import annotations

import logging
import os
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_detach as fd  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as URCM  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.full_component import FullComponent  # noqa: E402
from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402
from flliper.srt.pdflip import ud_last as udl  # noqa: E402

URC = URCM.UnifiedRadixCache


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def adv_ms(self, ms):
        self.t += ms / 1000.0


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(lbb.time, "perf_counter", c)
    return c


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    fe.reset_for_tests()
    lbb.reset_for_tests()
    monkeypatch.delenv(lbb.ENV, raising=False)
    monkeypatch.setenv(SF.ENV, "1")
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    yield
    fe.reset_for_tests()
    lbb.reset_for_tests()


# ------------------------------------------------------------------------------------------------ the switch and its scope
def test_budget_default_on_and_off_values(monkeypatch):
    assert lbb.budget_ms({}) == 20.0
    for off in ("0", "off", "false", "no"):
        assert lbb.budget_ms({lbb.ENV: off}) == 0.0
    assert lbb.budget_ms({lbb.ENV: "35"}) == 35.0
    assert lbb.budget_ms({lbb.ENV: "garbage"}) == 20.0


def test_eligible_only_on_the_solo_host_local_floor_without_agreed_room(monkeypatch):
    t = SimpleNamespace()
    setattr(t, SF.FLOOR_LOCAL_PP_ATTR, True)
    assert lbb.eligible(t)
    monkeypatch.setattr(fd, "host_is_detached", lambda: False)   # a Form A group: a time-based stop is rank-local
    assert not lbb.eligible(t)
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    setattr(t, SF.FLOOR_LOCAL_PP_ATTR, False)                     # a group floor
    assert not lbb.eligible(t)
    setattr(t, SF.FLOOR_LOCAL_PP_ATTR, True)
    monkeypatch.setattr(SF, "agreed_room", lambda tree: 5000)     # an agreed room raises on a short eviction
    assert not lbb.eligible(t)
    monkeypatch.setattr(SF, "agreed_room", lambda tree: None)
    monkeypatch.setenv(lbb.ENV, "0")
    assert not lbb.eligible(t)


# ------------------------------------------------------------------------------------------------ the real load_back
KV = 27095


class _Alloc:
    def __init__(self, avail):
        self.avail = avail

    def available_size(self):
        return self.avail


class _Params:
    def to_dec_params(self):
        return None


class _LockRes(_Params):
    delta = 0


class _KvXfer:
    def __init__(self, n):
        self.host_indices = list(range(n))
        self.nodes_to_load = ()
        self.device_indices = None


class _BaseComp:
    def build_hicache_transfers(self, node, phase, req=None):
        return [_KvXfer(KV)]

    def commit_hicache_transfer(self, node, phase, xfers):
        pass


class _Controller:
    def __init__(self, tree):
        self.tree = tree
        self.loads = 0

    def load(self, host_indices, node_id, extra_pools=None):
        n = len(host_indices)
        if self.tree.token_to_kv_pool_allocator.avail < n:
            return None
        self.tree.token_to_kv_pool_allocator.avail -= n
        self.loads += 1
        return list(range(n))


def _tree(avail, evictable, *, pay_cap=None, clock=None, ms_per_call=0.0):
    """The real ``load_back`` on a stand-in (the b23 shape, test_pdflip_pp_slot_fidelity_b23_0927). ``evict`` pays at most
    ``pay_cap`` per call (the real peel ends short when the arena refuses backups) and costs ``ms_per_call`` on the fake clock."""

    class _T:
        load_back = URC.load_back

        def _1424_verify_load_chain(self, kv_xfer, req=None):
            return None

        def __init__(self):
            self.token_to_kv_pool_allocator = _Alloc(avail)
            self._evictable = evictable
            self.uniform_avail_floor = avail
            self.cache_controller = _Controller(self)
            self.components = {URCM.BASE_COMPONENT_TYPE: _BaseComp()}
            self._components_tuple = ()
            self.load_back_threshold = 10
            self.ongoing_load_back = {}
            self.metrics_collector = None
            self.evict_calls = []
            self.walk_seen = []
            self.locks = {"dev": 0, "host": 0}
            setattr(self, SF.FLOOR_LOCAL_PP_ATTR, True)

        def inc_host_lock_ref(self, node):
            self.locks["host"] += 1
            return _Params()

        def dec_host_lock_ref(self, node, params=None):
            self.locks["host"] -= 1

        def inc_lock_ref(self, node):
            self.locks["dev"] += 1
            return _LockRes()

        def dec_lock_ref(self, node, params=None):
            self.locks["dev"] -= 1

        def _build_sidecar_transfers(self, phase, kv, comp):
            return []

        def evictable_size(self):
            return self._evictable

        def evict(self, params):
            want = int(params.num_tokens)
            n = min(want, self._evictable, pay_cap if pay_cap is not None else want)
            self._evictable -= n
            self.token_to_kv_pool_allocator.avail += n
            self.evict_calls.append((want, n))
            self.walk_seen.append(getattr(self, "_p0e_walk", None) is not None)
            if clock is not None:
                clock.adv_ms(ms_per_call)
            return SimpleNamespace(num_tokens_evicted=n)

        def _record_store_event(self, node, medium=None):
            pass

        def _update_evictable_leaf_sets(self, node):
            pass

    return _T()


def _req(rid="r1"):
    return SimpleNamespace(rid=rid)


def _admit(t, adder, req):
    with lbb.pass_scope(t, adder, req):
        return t.load_back(SimpleNamespace(id=7), req=req)


def test_residual_the_full_drain_does_not_run_on_top_of_the_shortfall(clock):
    """230bc: shortfall walk paid 25792 of 123328, then the drain asked for requested=249600 (evicted=6720)."""
    t = _tree(1000, 200000, pay_cap=3000, clock=clock, ms_per_call=5)
    assert _admit(t, SimpleNamespace(), _req()) is False
    assert t.evict_calls == [(KV - 1000, 3000)], "only the shortfall walk -- no evict(num_tokens=evictable_size()) on top"
    assert t.locks == {"dev": 0, "host": 0}
    assert lbb.N["drain_skipped"] == 1


def test_residual_switch_off_keeps_the_full_drain(clock, monkeypatch):
    monkeypatch.setenv(lbb.ENV, "0")
    t = _tree(1000, 200000, pay_cap=3000)
    assert _admit(t, SimpleNamespace(), _req()) is False
    assert t.evict_calls == [(KV - 1000, 3000), (197000, 3000)], "the old path: shortfall, then the xsn285 full drain"


def test_a_form_a_group_keeps_the_old_path(clock, monkeypatch):
    monkeypatch.setattr(fd, "host_is_detached", lambda: False)
    t = _tree(1000, 200000, pay_cap=3000)
    _admit(t, SimpleNamespace(), _req())
    assert len(t.evict_calls) == 2 and t.evict_calls[1][0] == 197000


def test_a_spent_pass_defers_the_next_load_back_without_a_walk(clock):
    """The first walk of the pass costs 50 ms (> 20): the second request's load-back is refused WITHOUT any eviction, like the
    floor; the next pass (a new adder) walks again."""
    adder = SimpleNamespace()
    t = _tree(1000, 200000, pay_cap=3000, clock=clock, ms_per_call=50)
    r1, r2 = _req("r1"), _req("r2")
    assert _admit(t, adder, r1) is False
    n_calls = len(t.evict_calls)
    assert _admit(t, adder, r2) is False
    assert len(t.evict_calls) == n_calls, "deferred: no walk in a spent pass"
    assert r2._h105e_floor_refused is True and t.locks == {"dev": 0, "host": 0}
    assert lbb.N["deferred"] == 1
    assert _admit(t, SimpleNamespace(), r2) is False          # next pass: the budget is fresh
    assert len(t.evict_calls) == n_calls + 1


def test_a_payable_first_walk_loads_in_this_pass(clock):
    """The budget never refuses a walk that made the room: the load runs in THIS pass (b23 same-pass)."""
    t = _tree(13035, 218004, clock=clock, ms_per_call=80)
    assert _admit(t, SimpleNamespace(), _req()) is True
    assert t.evict_calls == [(KV - 13035, KV - 13035)] and t.cache_controller.loads == 1


def test_no_scope_no_budget(clock):
    """A load-back outside an adder's scope (no pass) is the old path."""
    t = _tree(1000, 200000, pay_cap=3000)
    assert t.load_back(SimpleNamespace(id=7), req=_req()) is False
    assert len(t.evict_calls) == 2


# ------------------------------------------------------------------------------------------------ the peel (real _peel_heap)
class _Leaf:
    def __init__(self, i):
        self.id, self.size, self.parent = i, 100, None


def _peel_comp(monkeypatch, ids, clock, ms_per_leaf):
    from flliper.srt.pdflip import evict_fit

    monkeypatch.setattr(evict_fit, "fit", lambda cache, x, need: None)
    leaves = [_Leaf(i) for i in ids]
    order = []
    cache = SimpleNamespace(evictable_device_leaves=set(leaves),
                            eviction_strategy=SimpleNamespace(get_priority=lambda n: n.id))

    def _evict_leaf(x, tracker):
        cache.evictable_device_leaves.discard(x)
        tracker[ComponentType.FULL] += x.size
        order.append(x.id)
        clock.adv_ms(ms_per_leaf)

    cache._evict_device_leaf = _evict_leaf
    comp = SimpleNamespace(cache=cache, component_type=ComponentType.FULL)
    return comp, cache, order


def _walk(cache, budget=20.0, spent=0.0, walks=0):
    rec = lbb._Pass(budget)
    rec.spent_ms, rec.walks = spent, walks
    cache._p0e_lb_pass = rec
    setattr(cache, SF.FLOOR_LOCAL_PP_ATTR, True)
    return lbb.walk_begin(cache)


def test_the_walk_stops_at_its_deadline_in_lru_order_and_the_next_pass_continues(monkeypatch, clock):
    comp, cache, order = _peel_comp(monkeypatch, [5, 3, 1, 4, 2], clock, 15)
    w = _walk(cache)
    tr = {ComponentType.FULL: 0}
    FullComponent._peel_heap(comp, list(cache.evictable_device_leaves), 500, tr)
    lbb.walk_end(cache, w)
    assert order == [1, 2], "15 ms per leaf, 20 ms budget: two leaves, the LRU head first"
    assert w.stopped == "deadline" and tr[ComponentType.FULL] == 200
    w2 = _walk(cache)                                          # the next pass
    FullComponent._peel_heap(comp, list(cache.evictable_device_leaves), 500, {ComponentType.FULL: 0})
    lbb.walk_end(cache, w2)
    assert order == [1, 2, 3, 4], "the next pass continues in the same order"


def test_unbudgeted_peel_is_unchanged(monkeypatch, clock):
    comp, cache, order = _peel_comp(monkeypatch, [5, 3, 1, 4, 2], clock, 15)
    tr = {ComponentType.FULL: 0}
    FullComponent._peel_heap(comp, list(cache.evictable_device_leaves), 500, tr)
    assert order == [1, 2, 3, 4, 5]


def test_the_first_leaf_of_a_walk_always_runs(monkeypatch, clock):
    """Progress: a walk that starts with its pass's budget spent (the first walk of a pass may overrun) still takes one leaf."""
    comp, cache, order = _peel_comp(monkeypatch, [1, 2, 3], clock, 15)
    w = _walk(cache, budget=20.0, spent=25.0, walks=0)
    FullComponent._peel_heap(comp, list(cache.evictable_device_leaves), 300, {ComponentType.FULL: 0})
    lbb.walk_end(cache, w)
    assert order == [1]


def test_a_stopped_walk_runs_no_fallback_pass(monkeypatch, clock):
    """UD-LAST pass 2 (drops un-backed fresh leaves) and evict-nowait pass 3 (blocking joins) never run after a budget stop."""
    comp, cache, order = _peel_comp(monkeypatch, [1, 2, 3], clock, 30)
    held = _Leaf(9)   # a leaf pass 1 held (UD-LAST): off the evictable set until its write lands
    calls = []
    real = FullComponent._peel_heap

    def spy(self, leaves, request, tracker):
        calls.append(len(leaves))
        return real(self, leaves, request, tracker)

    comp._peel_heap = types.MethodType(spy, comp)
    monkeypatch.setattr(FullComponent, "_peel_heap", spy)
    monkeypatch.setattr(udl, "begin", lambda tree: None)
    monkeypatch.setattr(udl, "take", lambda tree: [held])
    monkeypatch.setattr(udl, "end", lambda tree, prev: None)
    monkeypatch.setattr(udl, "note", lambda *a, **k: None)
    w = _walk(cache)
    FullComponent._peel(comp, 400, {ComponentType.FULL: 0})
    assert lbb.stopped(cache) and lbb.stopped(cache), "drive_eviction's EF gate asks again after the peel"
    lbb.walk_end(cache, w)
    assert len(calls) == 1, "pass 1 only"
    assert 9 not in order
    assert lbb.N["skipped_fallback"] == 1, "counted once per walk, not once per caller"
    # without a budget the same peel runs pass 2
    comp2, cache2, order2 = _peel_comp(monkeypatch, [1, 2, 3], clock, 30)
    calls.clear()
    FullComponent._peel(comp2, 400, {ComponentType.FULL: 0})
    assert len(calls) == 2


# ------------------------------------------------------------------------------------------------ evict()'s tail and xsn184
def _evict_stub():
    t = SimpleNamespace(disable=False, tree_components=(ComponentType.FULL,), _components_tuple=(),
                        cache_controller=SimpleNamespace(write_policy="write_back"), drains=[],
                        eviction_strategy=SimpleNamespace(note_eviction_run=lambda: None))   # qevict (9ea5bf8b6)
    t.writing_check = lambda write_back=False, only=None: t.drains.append(bool(write_back))
    t.update_eviction_metrics = lambda n, t0: None
    return t


def test_evict_tail_polls_inside_a_budgeted_walk(monkeypatch, clock):
    monkeypatch.setattr(URC, "_pdflip_l3_drain_budget_reset", lambda self: None)
    t = _evict_stub()
    w = _walk(t)
    URC.evict(t, SimpleNamespace(num_tokens=10))
    lbb.walk_end(t, w)
    assert t.drains == [False], "the non-blocking ack poll, never the blocking drain of every write"
    # formhp-drainwait-1108: outside the walk the Form B host's tail is GPU-ordered (no writing_check at all; nothing in flight
    # here); FLLIPER_FORMHP_DRAIN_GPU_WAIT=0 is the old blocking drain this test pinned
    t.ongoing_write_through = {}
    URC.evict(t, SimpleNamespace(num_tokens=10))
    assert t.drains == [False], "the GPU-ordered tail takes no blocking drain"
    monkeypatch.setenv("FLLIPER_FORMHP_DRAIN_GPU_WAIT", "0")
    URC.evict(t, SimpleNamespace(num_tokens=10))
    assert t.drains == [False, True], "switch 0: outside the walk the old blocking drain"


def _leaf_stub(monkeypatch):
    from flliper.srt.pdflip import evict_rewrite_effect as ere

    monkeypatch.setattr(URC, "_pdflip_l3_drop", lambda self, node, tracker: False)
    monkeypatch.setattr(ere, "measured_write_backup", lambda tree, node: 0)   # the arena refused the backup
    t = SimpleNamespace(cache_controller=SimpleNamespace(write_policy="write_back"), ongoing_write_through={3: object()},
                        drains=[])
    t._is_device_leaf = lambda node: True

    class _Stop(Exception):
        pass

    def _wc(write_back=False, only=None):
        t.drains.append(bool(write_back))
        raise _Stop()   # the old path is reached: stop the stand-in here

    t.writing_check = _wc
    node = SimpleNamespace(id=1, backuped=False, children={}, evicted=False)
    return t, node, _Stop


def test_xsn184_drain_is_not_taken_inside_a_walk(monkeypatch, clock):
    t, node, _Stop = _leaf_stub(monkeypatch)
    w = _walk(t)
    w.leaves = 1                                               # past the walk's first leaf
    URC._evict_device_leaf(t, node, {ComponentType.FULL: 0})
    assert t.drains == [] and w.stopped == "drain", "no blocking drain of every write; the walk stops, the leaf untouched"
    lbb.walk_end(t, w)
    with pytest.raises(_Stop):
        URC._evict_device_leaf(t, node, {ComponentType.FULL: 0})
    assert t.drains == [True], "outside a walk: the old xsn184 drain"


# ------------------------------------------------------------------------------------------------ the ON line and the FEATURE-EFFECT
def test_on_line_and_feature_effect(monkeypatch, clock, caplog):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = _tree(1000, 200000, pay_cap=3000, clock=clock, ms_per_call=5)
    with caplog.at_level(logging.INFO, logger=lbb.logger.name):
        _admit(t, SimpleNamespace(), _req())
    on = [r.getMessage() for r in caplog.records if "P0E LB-EVICT-BUDGET ON" in r.getMessage()]
    assert len(on) == 1 and "budget_ms=20.0" in on[0] and "solo=1" in on[0]
    f = fe._FEATURES.get(lbb.FE_NAME)
    assert f is not None and f.samples.get("metric"), "one sample per budgeted admission"
    line = fe.line_for(f, 60.0)
    assert "FEATURE-EFFECT name=p0e_lb_budget" in line and "metric=loadback_sched_ms_per_admission" in line
    for k in ("walks=1", "drain_skipped=1", "deferred=0", "budget_ms=20"):
        assert k in line, k


def test_feature_effect_harm_on_a_starved_deferral(monkeypatch, clock):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    adder = SimpleNamespace()
    t = _tree(1000, 200000, pay_cap=3000, clock=clock, ms_per_call=50)
    r1, r2 = _req("r1"), _req("r2")
    _admit(t, adder, r1)
    _admit(t, adder, r2)                    # deferred at t0
    clock.adv_ms(45000)
    t.token_to_kv_pool_allocator.avail = 10 ** 6
    t.uniform_avail_floor = 10 ** 6
    assert _admit(t, SimpleNamespace(), r2) is True
    f = fe._FEATURES[lbb.FE_NAME]
    verdict, why, _extra = lbb._verdict(f, 60.0)
    assert verdict == "HARM" and "starved" in why


# ------------------------------------------------------------------------------------------------ v2 (review 0e)
def test_v2_the_first_leaf_of_a_walk_may_take_the_xsn184_drain(monkeypatch, clock):
    """(ii) a walk always frees at least one leaf: at its FIRST leaf the old drain runs (stand-in stops there)."""
    t, node, _Stop = _leaf_stub(monkeypatch)
    w = _walk(t)
    assert w.leaves == 0
    with pytest.raises(_Stop):
        URC._evict_device_leaf(t, node, {ComponentType.FULL: 0})
    assert t.drains == [True] and w.stopped is None and lbb.N["first_leaf_drains"] == 1
    lbb.walk_end(t, w)


def test_v3_escape_is_an_unbudgeted_shortfall_walk_without_the_full_drain(clock):
    """(i) after escape_s the oldest refused request gets ONE unbudgeted shortfall walk -- no deadline, NO xsn285 full drain --
    booked into the pass; its escape clock restarts, the next pass is budgeted again."""
    t = _tree(1000, 200000, pay_cap=3000, clock=clock, ms_per_call=5)
    r = _req("big")
    assert _admit(t, SimpleNamespace(), r) is False
    assert len(t.evict_calls) == 1 and lbb.N["refused"] == 1 and t.walk_seen == [True]
    clock.adv_ms(3100)
    n = len(t.evict_calls)
    adder = SimpleNamespace()
    assert _admit(t, adder, r) is False
    assert len(t.evict_calls) == n + 1, "the shortfall walk only -- never evict(num_tokens=evictable_size())"
    assert t.evict_calls[-1][0] == KV - t.token_to_kv_pool_allocator.avail + 3000
    assert t.walk_seen[-1] is False, "unbudgeted: no deadline, the xsn184 drain and the fallback passes may run"
    assert lbb.N["escapes"] == 1 and adder._p0e_lb_pass.spent_ms >= 4.99, "booked into the pass"
    n = len(t.evict_calls)
    assert _admit(t, SimpleNamespace(), r) is False             # the escape clock restarted: budgeted again
    assert len(t.evict_calls) == n + 1 and t.walk_seen[-1] is True and lbb.N["escapes"] == 1
    assert t.locks == {"dev": 0, "host": 0}


def test_v3_no_escape_by_count(clock):
    """(2) ESCAPE_N is gone: many refusals inside escape_s never open the exit."""
    t = _tree(1000, 200000, pay_cap=1, clock=clock, ms_per_call=1)   # the room never comes
    r = _req("many")
    for _ in range(20):
        _admit(t, SimpleNamespace(), r)
        clock.adv_ms(100)                                      # 2 s in all
    assert lbb.N["escapes"] == 0 and lbb.N["refused"] == 20


def test_v3_harm_with_the_default_values_despite_escapes(monkeypatch, clock):
    """(5) a request refused for > 30 s is HARM with the DEFAULTS although escapes restart its escape clock: t_first is never reset.
    An entry not refused again for STALE_S leaves the book."""
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = _tree(1000, 10 ** 9, pay_cap=1, clock=clock, ms_per_call=1)   # the room never comes
    r = _req("starved")
    for _ in range(64):
        _admit(t, SimpleNamespace(), r)
        clock.adv_ms(500)                                       # 32 s
    assert lbb.N["escapes"] >= 9, "escapes happened (one per 3 s)"
    f = fe._FEATURES[lbb.FE_NAME]
    verdict, why, extra = lbb._verdict(f, 60.0)
    assert verdict == "HARM" and "open=1" in extra and "starved" in why
    clock.adv_ms(lbb.STALE_S * 1000 + 1000)
    lbb.note_refused("other")
    assert "starved" not in lbb._DEFER_T0 and lbb.N["pruned"] == 1


def test_v3_harm_on_a_long_emergency_walk(monkeypatch, clock):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = _tree(1000, 200000, pay_cap=3000, clock=clock, ms_per_call=600)
    r = _req("big")
    _admit(t, SimpleNamespace(), r)
    clock.adv_ms(3100)
    _admit(t, SimpleNamespace(), r)                             # the escape walk costs 600 ms
    verdict, why, _extra = lbb._verdict(fe._FEATURES[lbb.FE_NAME], 60.0)
    assert lbb.N["escapes"] == 1 and verdict == "HARM" and "emergency_walk" in why


def test_v3_worst_case_bs6_six_starving_requests(clock):
    """The bs6 worst case of the review: 6 starving load-backs, one pass every 60 ms for 12 s. Per pass at most ONE budgeted walk and
    at most ONE emergency walk; for the whole process at most one emergency walk per 3 s, oldest first -- the blockade per round is
    capped (before v3: up to 6 x 0.7-2 s per 3 s)."""
    walk_ms = 700.0                                             # a pessimistic leaf (drain) and an old-path emergency walk alike
    t = _tree(1000, 10 ** 9, pay_cap=1, clock=clock, ms_per_call=walk_ms)
    rids = [_req("r%d" % i) for i in range(6)]
    per_pass, escapes_at = [], []
    t_end = clock.t + 12.0
    while clock.t < t_end:
        adder = SimpleNamespace()
        n0, e0, t0 = len(t.evict_calls), lbb.N["escapes"], clock.t
        for r in rids:
            _admit(t, adder, r)
        calls = len(t.evict_calls) - n0
        esc = lbb.N["escapes"] - e0
        assert esc <= 1, "at most one emergency walk per pass"
        assert calls - esc <= 1, "at most one budgeted walk per pass (the first; the others defer)"
        per_pass.append((clock.t - t0) * 1000.0)
        if esc:
            escapes_at.append(t0)
        clock.adv_ms(60)
    assert max(per_pass) <= 2 * walk_ms + 1e-6, "blockade per pass <= one budgeted walk + one emergency walk"
    gaps = [b - a for a, b in zip(escapes_at, escapes_at[1:])]
    assert gaps and min(gaps) >= lbb.DEFAULT_ESCAPE_S - 1e-6, "at most one emergency walk per 3 s for the whole process"
    assert len(escapes_at) <= int(12.0 / lbb.DEFAULT_ESCAPE_S) + 1


def test_v3_at_most_one_escape_per_pass_even_without_the_time_limit(monkeypatch, clock):
    """(1) one emergency walk per pass is its own bound (escape_s = 0 leaves only it)."""
    monkeypatch.setenv(lbb.ESCAPE_ENV, "0")
    t = _tree(1000, 10 ** 9, pay_cap=1, clock=clock, ms_per_call=1)
    rids = [_req("a"), _req("b"), _req("c")]
    for r in rids:                                              # every one refused once
        _admit(t, SimpleNamespace(), r)
    for _ in range(5):
        adder = SimpleNamespace()
        e0 = lbb.N["escapes"]
        for r in rids:
            _admit(t, adder, r)
        assert lbb.N["escapes"] - e0 <= 1


def test_v3_escapes_rotate_oldest_first(monkeypatch, clock):
    """(1) oldest first, rotating: a hopeless first request does not keep the exit -- the next one goes to the other."""
    t = _tree(1000, 10 ** 9, pay_cap=1, clock=clock, ms_per_call=1)
    r0, r1 = _req("r0"), _req("r1")
    order = []
    real = lbb._escape_due

    def spy(rec, rid, e):
        ok = real(rec, rid, e)
        if ok:
            order.append(rid)
        return ok

    monkeypatch.setattr(lbb, "_escape_due", spy)
    t_end = clock.t + 7.0
    while clock.t < t_end:
        adder = SimpleNamespace()
        for r in (r0, r1):
            _admit(t, adder, r)
        clock.adv_ms(60)
    assert order[:2] == ["r0", "r1"], order
