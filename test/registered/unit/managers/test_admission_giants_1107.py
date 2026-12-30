"""formhp-admission-giants-1107: large requests starve in the admission (boot 230v7d / 230v7c, rids a7a852a0 / 1df59d86).

THE METAL. Two agent requests, a 761481-token context each (uncached 6793 / 6628), pool 1048576 rows, were refused 802 times in one boot
(lifetime 298, lifetime_locked 344, loadback_no_room 133), waited 145-657 s and were aborted by their client. Three causes, each pinned here:

 1. THE FIRST LIFETIME GATE WAS TOO GENEROUS BY THE REQUEST'S OWN PREFIX. ``add_one_req`` compares price against ``rem_total_tokens`` BEFORE
    ``_lock_node(req.last_node)``; the lock moves the request's matched device prefix from evictable to protected, so the second gate
    (``lifetime_locked``) reads budget - prefix (boot: 392016.7 vs 601616.7, difference = prefix 209600). The first gate lets through what the
    second refuses -- the room grow / load-back eviction in between is paid for nothing. ``admission_budget.own_lock_rows`` is the read-only
    peek of the lock; the first gate subtracts it.
 2. THE D-HOL BACKFILL IS FOREVER. ``hol_overtake`` lets every later request that fits run past the refused head; the SEAT-AGE displacement that
    protects the oldest exists on the flip form only. A 761k context and a 460k one do not fit one 1M pool together, so the head ran only when the
    pool was EMPTY -- and the next agent request was always admitted first. ``admission_starvation``: after 20 s the oldest KV-refused request
    that fits the pool alone becomes the head; a non-tiny request that does not fit beside it waits (gate=starve_hold).
 3. THE LOAD-BACK BUDGET IS FLAT. 20 ms per pass freed ~640 rows (``evicted=640``) of the 530k a giant needs. The per-pass budget of a request
    refused for 5 s doubles per further 5 s (busy cap 250 ms, idle cap 1500 ms), and the rows / ms per 1k rows / progress are instrumented.

Every test drives the REAL code (``FullComponent.acquire_component_lock`` / ``peek_lock_delta``, ``PrefillAdder.add_one_req``,
``admission_starvation``, ``lb_evict_budget``); the clock is a fake. Mutants (each red here): peek without the lock_ref test; gate subtracts the
whole prefix instead of the unlocked part; OWNLOCK off; the guard holds tiny requests; holds a request that fits beside the head; no expiry;
head not released on admission; scaling without the cap; scaling that lowers the budget.
"""
from __future__ import annotations

import logging
import os
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.managers import admission_budget as AB  # noqa: E402
from flliper.srt.managers import admission_starvation as AS  # noqa: E402
from flliper.srt.managers.schedule_batch import Req  # noqa: E402
from flliper.srt.managers.schedule_policy import AddReqResult, PrefillAdder  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import DecLockRefResult, IncLockRefResult  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.full_component import FullComponent  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402
from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler  # noqa: E402

FULL = ComponentType.FULL
POOL = 1048576


# ---------------------------------------------------------------------------------------------------------------- fake clock
class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def adv(self, s):
        self.t += s


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()
    for k in (AS.ENV, AS.AGE_ENV, AS.TINY_ENV, AS.MAX_ENV, AS.COOLDOWN_ENV, AS.X_ENV, AS.LOG_ENV, AB.ENV_OWN_LOCK,
              lbb.SCALE_ENV, lbb.SCALE_AFTER_ENV, lbb.CAP_BUSY_ENV, lbb.CAP_IDLE_ENV, lbb.ENV):
        monkeypatch.delenv(k, raising=False)
    yield
    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()


# ===================================================================================================== 1. the lock peek
class _N:
    """a tree node double (hashable, unlike a SimpleNamespace: the lock puts it into ``evictable_device_leaves.discard``)"""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _chain(lens, locked=(), evicted_bottom=0):
    """root -> n0 -> n1 ... (n_last = the matched node). ``locked`` = indices with lock_ref 1; ``evicted_bottom`` = the last k nodes have no
    device value (a host-only tail)."""
    root = _N(parent=None, component_data={FULL: SimpleNamespace(value=None, lock_ref=0)})
    nodes = []
    parent = root
    for i, n in enumerate(lens):
        val = None if i >= len(lens) - evicted_bottom else list(range(n))
        nd = _N(id=i + 1, parent=parent, component_data={FULL: SimpleNamespace(value=val, lock_ref=1 if i in locked else 0)})
        nodes.append(nd)
        parent = nd
    return root, nodes


def _component(root, evictable):
    cache = SimpleNamespace(root_node=root, component_evictable_size_={FULL: evictable}, component_protected_size_={FULL: 0},
                            evictable_device_leaves=set())
    fc = FullComponent.__new__(FullComponent)
    fc.component_type = FULL
    fc.cache = cache
    return fc, cache


@pytest.mark.parametrize("lens,locked,evicted", [
    ((100, 200, 300), (), 0),                  # all unlocked: 600
    ((100, 200, 300), (1,), 0),                # a running request holds the middle: 400 (shared prefix is not ours to lose)
    ((100, 200, 300), (0, 1, 2), 0),           # all locked: 0
    ((100, 200, 300), (), 1),                  # host-only tail: only 100 + 200
    ((64, 64, 64, 64), (0,), 2),               # evicted tail, locked head
])
def test_peek_equals_what_the_lock_takes(lens, locked, evicted):
    """THE PEEK IS THE LOCK WITHOUT THE WRITE: same number as ``acquire_component_lock``'s ``delta``, and it writes nothing."""
    root, nodes = _chain(lens, locked, evicted)
    fc, cache = _component(root, sum(lens))
    last = nodes[-1]
    before = (dict(cache.component_evictable_size_), dict(cache.component_protected_size_), [n.component_data[FULL].lock_ref for n in nodes])
    peek = fc.peek_lock_delta(last)
    assert before == (dict(cache.component_evictable_size_), dict(cache.component_protected_size_),
                      [n.component_data[FULL].lock_ref for n in nodes]), "the peek wrote"
    res = fc.acquire_component_lock(last, IncLockRefResult())
    assert peek == res.delta
    assert cache.component_evictable_size_[FULL] == sum(lens) - res.delta


def test_own_lock_rows_reads_the_base_component_and_is_zero_without_one():
    root, nodes = _chain((200, 300))
    fc, _ = _component(root, 500)
    tree = SimpleNamespace(components={FULL: fc})
    assert AB.own_lock_rows(tree, nodes[-1]) == 500
    assert AB.own_lock_rows(tree, None) == 0
    assert AB.own_lock_rows(SimpleNamespace(), nodes[-1]) == 0           # a radix / chunk cache: the old reading
    assert AB.own_lock_rows(SimpleNamespace(components={FULL: SimpleNamespace()}), nodes[-1]) == 0
    assert AB.own_lock_rows(MagicMock(), nodes[-1]) == 0                 # a mock tree answers with mocks: never a number


# ===================================================================================== 2. the stable budget interface
def test_budget_for_req_is_rem_total_minus_the_own_lock_before_the_lock_and_rem_total_after(monkeypatch):
    root, nodes = _chain((197056,))
    fc, _ = _component(root, 197056)
    adder = SimpleNamespace(rem_total_tokens=594280.77, tree_cache=SimpleNamespace(components={FULL: fc}))
    req = SimpleNamespace(last_node=nodes[-1])
    assert AB.rem_total_tokens(adder) == pytest.approx(594280.77)
    assert AB.budget_for_req(adder, req) == pytest.approx(594280.77 - 197056)          # the boot's lifetime_locked 397224.77
    assert AB.budget_for_req(adder, req, locked=True) == pytest.approx(594280.77)
    monkeypatch.setenv(AB.ENV_OWN_LOCK, "0")
    assert AB.budget_for_req(adder, req) == pytest.approx(594280.77)                    # switch off = the old reading


def test_a_tree_without_the_unified_components_uses_the_room_gates_walk_once(monkeypatch):
    """The (hi-)mamba radix tree has no components: the room gate's ``own_lock_drop`` (formhp-dstall-1107) is the one reading -- never
    added to a peek, never counted twice."""
    from flliper.srt import formhp_room_gate as RG

    monkeypatch.setattr(RG, "own_lock_drop", lambda sched, req: 4242, raising=False)
    assert AB.own_lock_rows(SimpleNamespace(), "node") == 4242
    root, nodes = _chain((200, 300))
    fc, _ = _component(root, 500)
    assert AB.own_lock_rows(SimpleNamespace(components={FULL: fc}), nodes[-1]) == 500      # the peek, not 500 + 4242
    monkeypatch.setattr(RG, "own_lock_drop", lambda sched, req: "garbage", raising=False)
    assert AB.own_lock_rows(SimpleNamespace(), "node") == 0


def test_footprint_and_pool_rows():
    req = SimpleNamespace(full_untruncated_fill_ids=list(range(761481)), output_ids=[], sampling_params=SimpleNamespace(max_new_tokens=100000))
    ctx, foot = AB.footprint_rows(req, clip=4096)
    assert (ctx, foot) == (761481, 761481 + 4096)
    assert AB.pool_rows(SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(size=POOL))) == POOL


# ========================================================================= 3. the first lifetime gate through the real adder
def _tree_with_own_prefix(prefix, evictable_incl_prefix):
    """The evictable count drops by the prefix when ``inc_lock_ref`` runs (the real lock's effect on the count)."""
    st = {"ev": evictable_incl_prefix, "locks": 0}
    tc = MagicMock()
    tc.supports_mamba.return_value = False
    tc.evictable_size.side_effect = lambda: st["ev"]
    tc.full_evictable_size.side_effect = lambda: st["ev"]
    tc.swa_evictable_size.return_value = 0
    tc.disable = False
    tc.uniform_avail_floor = None

    def inc(node):
        st["ev"] -= prefix
        st["locks"] += 1
        return IncLockRefResult()

    tc.inc_lock_ref.side_effect = inc
    tc.dec_lock_ref.return_value = DecLockRefResult()
    tc.components = {FULL: SimpleNamespace(peek_lock_delta=lambda node: prefix)}
    return tc, st


def _giant_req(extend, prefix, rid="a7a852a0"):
    req = MagicMock(spec=Req)
    req.rid = rid
    req.priority = 0
    req.prefix_indices = list(range(prefix))
    req.full_untruncated_fill_ids = list(range(extend + prefix))
    req.output_ids = []
    req.sampling_params = SimpleNamespace(max_new_tokens=64, ignore_eos=False)
    req.time_stats = SimpleNamespace(wait_queue_entry_time=0)
    req.retracted_stain = False
    req.finished.return_value = False
    req.needs_host_load_back.return_value = False
    req.host_hit_length = 0
    req.last_node = MagicMock()
    req.born_spilled = False
    req.born_spilled_deep = False
    return req


def _adder(tc, available):
    alloc = MagicMock()
    alloc.available_size.return_value = available
    alloc.full_available_size.return_value = available
    alloc.swa_available_size.return_value = 0
    running = MagicMock()
    running.reqs = []
    return PrefillAdder(page_size=1, tree_cache=tc, token_to_kv_pool_allocator=alloc, running_batch=running, new_token_ratio=1.0,
                        rem_input_tokens=10**9, rem_chunk_tokens=None, num_mixed_decode_tokens=0,
                        priority_scheduling_preemption_threshold=0)


def _gate_of(adder):
    st = getattr(adder, DAR.STAMP_ATTR)
    return st[1], st[3]


def test_the_first_gate_agrees_with_the_second_a_budget_the_lock_would_cut_refuses_before_the_lock():
    """The boot's shape: price 500065 against evictable 600000 INCLUDING the request's own 200000 prefix. Before: the first gate reads
    601000 and lets it through (room grow, load-back, the lock), the second reads 401000 and refuses ``lifetime_locked``. Now the first gate
    refuses ``lifetime`` with the lock's rows named and the lock is never taken."""
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    tc, st = _tree_with_own_prefix(200000, 600000)
    adder = _adder(tc, 1000)
    res = adder.add_one_req(_giant_req(500000, 200000), truncation_align_size=None)
    assert res == AddReqResult.NO_TOKEN
    gate, nums = _gate_of(adder)
    assert gate == "lifetime"
    assert nums["own_lock"] == 200000
    assert nums["budget"] == pytest.approx(601000 - 200000)
    assert st["locks"] == 0, "the refusal came after the lock: the expensive way was taken for nothing"


def test_mutant_ownlock_off_reaches_lifetime_locked_the_boots_defect(monkeypatch):
    monkeypatch.setenv(AB.ENV_OWN_LOCK, "0")
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    tc, st = _tree_with_own_prefix(200000, 600000)
    adder = _adder(tc, 1000)
    assert adder.add_one_req(_giant_req(500000, 200000), truncation_align_size=None) == AddReqResult.NO_TOKEN
    assert _gate_of(adder)[0] == "lifetime_locked" and st["locks"] == 1


def test_a_request_the_budget_carries_even_after_its_lock_is_not_refused():
    """No false refusal: price 150065 fits 601000 - 200000 = 401000; the gate lets it into the lock and beyond (a mocked load-back path is
    not needed: ``host_hit_length`` 0)."""
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    tc, st = _tree_with_own_prefix(200000, 600000)
    adder = _adder(tc, 1000)
    res = adder.add_one_req(_giant_req(150000, 200000), truncation_align_size=None)
    assert res != AddReqResult.NO_TOKEN or _gate_of(adder)[0] not in ("lifetime", "lifetime_locked")


def test_a_prefix_shared_with_a_running_request_is_not_subtracted():
    """The prefix nodes a running request already locks are not in the evictable count: the peek says 0 and the gate is as it was."""
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    tc, st = _tree_with_own_prefix(0, 600000)       # the lock takes nothing
    adder = _adder(tc, 1000)
    res = adder.add_one_req(_giant_req(550000, 200000), truncation_align_size=None)   # 550065 < 601000
    assert not (res == AddReqResult.NO_TOKEN and _gate_of(adder)[0].startswith("lifetime"))


# ==================================================================================================== 4. the starvation guard
def _sched(book=None, running=(), queue=(), pool=POOL):
    s = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(size=pool, available_size=lambda: 0),
                        tree_cache=SimpleNamespace(), chunked_req=None)
    s.__dict__[DAR.STATE_ATTR] = book if book is not None else {}
    s.waiting_queue = list(queue)
    s.running_batch = SimpleNamespace(reqs=list(running), is_empty=lambda: not running)
    return s


def _r(rid, ctx, max_new=4096):
    return SimpleNamespace(rid=rid, full_untruncated_fill_ids=list(range(ctx)), output_ids=[],
                           sampling_params=SimpleNamespace(max_new_tokens=max_new))


def _ent(t0, gates=None, last="lifetime", k=10, nums=None):
    return {"t0": t0, "k": k, "gates": dict(gates or {last: k}), "last": (last, "NO_TOKEN"), "nums": dict(nums or {})}


GIANT = 761481


def test_head_is_chosen_only_after_the_age_for_a_kv_refused_request_that_fits_the_pool_alone(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    g = _r("giant", GIANT)
    s = _sched({"giant": _ent(clk.t)}, queue=[g])
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None          # waited 0 s
    clk.adv(19.0)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None          # 19 s < 20 s
    clk.adv(2.0)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "giant"
    assert AS.state_of(s).head_foot == GIANT + 4096


def test_no_head_when_the_refusals_are_not_the_kv_rows_or_the_request_is_tiny_or_cannot_fit_the_pool(monkeypatch, caplog):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    other = _ent(clk.t - 100, gates={"lbv_unreleased": 9, "lifetime": 1}, last="lbv_unreleased")
    s = _sched({"a": other, "b": _ent(clk.t - 100), "c": _ent(clk.t - 100)}, queue=[_r("a", GIANT), _r("b", 3000), _r("c", POOL)])
    with caplog.at_level(logging.INFO, logger=AS.logger.name):
        assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None
        assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None
    inf = [r for r in caplog.messages if "INFEASIBLE" in r]
    assert len(inf) == 1 and "c" in inf[0], "a request that does not fit the pool alone is named ONCE, never a guard"


def _engaged(monkeypatch, running=()):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    g = _r("giant", GIANT)
    s = _sched({"giant": _ent(clk.t - 25)}, queue=[g], running=running)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "giant"
    return s, clk


def test_a_non_tiny_request_that_does_not_fit_beside_the_head_is_held_and_named(monkeypatch):
    s, _ = _engaged(monkeypatch, running=[_r("run", 460000)])
    adder = SimpleNamespace(can_run_list=[])
    v = AS.verdict(s, adder, _r("agent2", 460000), s.running_batch)
    assert v is not None and v[0] == AS.GATE == "starve_hold"
    assert v[1]["head"] == "giant" and v[1]["running"] == 460000 + 4096 and v[1]["head_need"] == GIANT + 4096
    assert AS.verdict(s, adder, _r("giant", GIANT), s.running_batch) is None          # the head itself goes on


def test_tiny_requests_pass_and_so_does_one_that_fits_beside_the_head(monkeypatch):
    s, _ = _engaged(monkeypatch, running=[_r("run", 460000)])
    adder = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s, adder, _r("small", 9000), s.running_batch) is None            # tiny (<= 16384 incl. reserve? 9000 + 4096)
    # nothing running: head 765577 + own must fit the pool -> up to 1048576 - 765577 = 282999 rows
    s2, _ = _engaged(monkeypatch, running=[])
    adder2 = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s2, adder2, _r("mid", 200000), s2.running_batch) is None        # co-fits
    assert AS.verdict(s2, adder2, _r("mid2", 290000), s2.running_batch) is not None   # does not


def test_what_this_pass_already_admitted_counts_as_running(monkeypatch):
    s, _ = _engaged(monkeypatch, running=[])
    first = _r("first", 200000)
    adder = SimpleNamespace(can_run_list=[first])
    assert AS.verdict(s, adder, _r("second", 100000), s.running_batch) is not None    # 765577 + 204096 + 104096 > pool


def test_the_guard_is_off_by_its_switch(monkeypatch):
    s, _ = _engaged(monkeypatch, running=[_r("run", 460000)])
    monkeypatch.setenv(AS.ENV, "0")
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None
    assert AS.state_of(s).head is None
    assert AS.verdict(s, SimpleNamespace(can_run_list=[]), _r("agent2", 460000), s.running_batch) is None


def test_the_guard_expires_after_max_s_and_the_head_sits_out_the_cooldown(monkeypatch):
    s, clk = _engaged(monkeypatch)
    clk.adv(301.0)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None        # expired -> small ones get their window
    clk.adv(30.0)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None        # inside the 60 s cooldown
    clk.adv(40.0)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "giant"      # engaged again
    assert AS.STATS["expired"] == 1 and AS.STATS["engaged"] == 2


def test_the_head_is_released_when_admitted_or_gone(monkeypatch):
    s, clk = _engaged(monkeypatch)
    AS.note_admitted_wait(s, "giant", 31.0)
    assert AS.state_of(s).head is None and AS.STATS["released"] == 1
    s, clk = _engaged(monkeypatch)
    s.waiting_queue = []                                                    # aborted
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None
    assert AS.state_of(s).head is None


def test_the_head_is_not_a_group_decision(monkeypatch):
    """``on=False`` (not the solo host / not group D): nothing is held, no head."""
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    s = _sched({"giant": _ent(clk.t - 99)}, queue=[_r("giant", GIANT)])
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue, on=False) is None


# ---------------------------------------------------------------- the metal as a simulation: the guard against the D-HOL backfill
def _simulate(guard_on: bool, monkeypatch, horizon=900.0, step=0.5):
    """One 1M pool. A 460k request runs and is replaced by the next arriving agent request the moment it ends (the metal: a stream of
    agent requests, 'queue-req 2'); the giant (761k) is queued at t=0. The pass: queue order = giant first (refused), then the agent
    requests (admitted when they fit the free rows, the D-HOL backfill). Returns (t of the giant's admission or None, tiny admissions)."""
    import flliper.srt.managers.admission_starvation as A

    clk = Clock(0.0)
    monkeypatch.setattr(A, "_now", clk)
    giant = _r("giant", GIANT)
    running = [{"req": _r("agent0", 460000), "end": 100.0}]
    arrivals = [(t, _r(f"agent{i + 1}", 460000)) for i, t in enumerate(range(20, int(horizon), 40))]
    tinies = [(t, _r(f"tiny{t}", 3000)) for t in range(10, int(horizon), 90)]
    waiting = [giant]
    s = _sched({}, queue=waiting)
    s.running_batch = SimpleNamespace(reqs=[], is_empty=lambda: False)
    admitted_giant, tiny_adm = None, 0
    book = s.__dict__[DAR.STATE_ATTR]
    while clk.t < horizon and admitted_giant is None:
        clk.adv(step)
        for t, r in list(arrivals):
            if t <= clk.t:
                waiting.append(r)
                arrivals.remove((t, r))
        for t, r in list(tinies):
            if t <= clk.t:
                waiting.append(r)
                tinies.remove((t, r))
        running[:] = [x for x in running if x["end"] > clk.t]
        s.running_batch.reqs = [x["req"] for x in running]
        s.waiting_queue = waiting
        A.pass_begin(s, s.running_batch, waiting, on=guard_on)
        adder = SimpleNamespace(can_run_list=[])
        for req in list(waiting):
            foot = AB.footprint_rows(req)[1]
            used = sum(AB.footprint_rows(x["req"])[1] for x in running)
            v = A.verdict(s, adder, req, s.running_batch) if guard_on else None
            if v is not None:
                gate = v[0]
            elif used + foot > POOL:
                gate = "lifetime"
            else:
                gate = None
            if gate is None:
                waiting.remove(req)
                running.append({"req": req, "end": clk.t + (30.0 if req.rid.startswith("tiny") else 100.0)})
                adder.can_run_list.append(req)
                ent = book.pop(req.rid, None)
                if ent is not None:
                    A.note_admitted_wait(s, req.rid, clk.t - ent["t0"])
                if req.rid == "giant":
                    admitted_giant = clk.t
                if req.rid.startswith("tiny"):
                    tiny_adm += 1
            else:
                ent = book.setdefault(req.rid, {"t0": clk.t, "k": 0, "gates": {}, "last": None, "nums": {}})
                ent["k"] += 1
                ent["gates"][gate] = ent["gates"].get(gate, 0) + 1
                ent["last"] = (gate, "NO_TOKEN")
    return admitted_giant, tiny_adm


def test_simulation_the_giant_starves_under_the_backfill_and_is_admitted_with_the_guard(monkeypatch):
    off, _ = _simulate(False, monkeypatch)
    assert off is None, "without the guard the backfill admits the next agent request every time the pool empties: the giant starves"
    AS.reset_for_tests()
    on, tiny = _simulate(True, monkeypatch)
    assert on is not None, "with the guard the giant gets the pool when what runs has ended"
    assert on <= 20.0 + 100.0 + 5.0 + 1.0, f"admitted at {on:.1f} s: age 20 s + the running request's remaining decode"
    assert tiny >= 1, "the small ones are not blocked"


# ---------------------------------------------------------------------------------------------------------- the instrument
def test_starved_line_after_x_seconds_throttled_with_gate_why_and_loadback_progress(monkeypatch, caplog):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    monkeypatch.setattr(lbb.time, "perf_counter", clk)
    g = _r("1df59d86faed", GIANT)
    s = _sched({"1df59d86faed": _ent(clk.t - 31, gates={"lifetime": 5, "loadback_no_room": 7}, last="loadback_no_room", k=12,
                                     nums={"price": 568585, "budget": 397224.77})}, queue=[g])
    lbb.note_refused("1df59d86faed", 532544, 12608)
    with caplog.at_level(logging.INFO, logger=AS.logger.name):
        AS.pass_end(s, s.waiting_queue)
        AS.pass_end(s, s.waiting_queue)                               # throttled: one line per 30 s per rid
        clk.adv(31.0)
        AS.pass_end(s, s.waiting_queue)
    lines = [m for m in caplog.messages if m.startswith(AS.MARK_STARVED)]
    assert len(lines) == 2
    assert "gate=loadback_no_room" in lines[0] and "lb=12608/532544@" in lines[0] and "price=568585" in lines[0]
    assert re.search(r"waited_s=3[1-2]\.", lines[0])


def test_no_starved_line_below_x(monkeypatch, caplog):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    s = _sched({"r": _ent(clk.t - 5)}, queue=[_r("r", 5000)])
    with caplog.at_level(logging.INFO, logger=AS.logger.name):
        AS.pass_end(s, s.waiting_queue)
    assert not [m for m in caplog.messages if m.startswith(AS.MARK_STARVED)]


def test_admission_wait_feature_effect_p50_max_and_harm_on_an_open_wait(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    s = _sched({"old": _ent(clk.t - 90)}, queue=[_r("old", GIANT)])
    AS.pass_begin(s, s.running_batch, s.waiting_queue, on=False)         # books the open wait
    AS.note_admitted_wait(s, "x1", 2.0)
    AS.note_admitted_wait(s, "x2", 4.0)
    f = fe._FEATURES[AS.FE_NAME]
    verdict, why, extra = AS._verdict(f, 60.0)
    assert verdict == "HARM" and "90" in why
    assert "wait_s_p50=" in extra and "wait_s_max=90" in extra and "open=1" in extra
    s.waiting_queue = []
    AS.pass_begin(s, s.running_batch, s.waiting_queue, on=False)
    verdict, why, extra = AS._verdict(f, 60.0)
    assert verdict == "OK" and "open=0" in extra


def test_d_admit_refusal_keeps_the_numbers_and_reports_the_wait_to_the_guard(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    s = SimpleNamespace()
    adder = SimpleNamespace(token_to_kv_pool_allocator=None)
    DAR.stamp(adder, SimpleNamespace(rid="r1"), "lifetime", AddReqResult.NO_TOKEN, dict(price=7, budget=3.0))
    DAR.note_not_added(s, adder, SimpleNamespace(rid="r1"), AddReqResult.NO_TOKEN, site="t", now=10.0)
    assert s.__dict__[DAR.STATE_ATTR]["r1"]["nums"] == {"price": 7, "budget": 3.0}
    AS.state_of(s).head = "r1"
    DAR.note_admitted(s, SimpleNamespace(rid="r1"), now=50.0)
    assert AS.state_of(s).head is None and AS.STATS["released"] == 1


def test_the_scheduler_loop_holds_through_the_deferral_path_and_never_stops_the_loop():
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[4] / "python/flliper/srt/managers/scheduler.py").read_text()
    i_v = src.index("_sv_hold = _astarve.verdict(")
    i_add = src.index("res = adder.add_one_req(", i_v)
    assert i_v < i_add
    seg = src[i_v:i_add]
    assert "_sv_held = True" in seg and "AddReqResult.OTHER" in seg and "_sv_hold[0]" in seg
    tail = src[src.index("if _sv_held:"):]
    assert tail.index("_note_skip(GATE_SV, req.rid)") < tail.index("continue") < tail.index("break"), "a hold is a deferral, never a stop"
    assert "_astarve_on = bool(_hol.on and self._formhp_solo is True)" in src, "a group must never decide by a rank-local clock"
    assert "_astarve.pass_end(self, self.waiting_queue)" in src


# ===================================================================================================== 5. load-back budget scaling
def _lbb_tree(avail=None, idle=False):
    a = {"v": 100 if avail is None else avail}
    t = SimpleNamespace(_p0e_decode_idle=idle, token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: a["v"]))
    return t, a


def test_the_budget_of_a_refused_request_doubles_per_five_seconds_up_to_the_busy_cap(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(lbb.time, "perf_counter", clk)
    tree, _ = _lbb_tree()
    assert lbb.scaled_budget_ms(tree, "r") == 20.0                          # not in the book
    lbb.note_refused("r")
    assert lbb.scaled_budget_ms(tree, "r") == 20.0
    clk.adv(4.9)
    assert lbb.scaled_budget_ms(tree, "r") == 20.0                          # < 5 s: the flat budget
    clk.adv(0.2)
    assert lbb.scaled_budget_ms(tree, "r") == 40.0
    clk.adv(5.0)
    assert lbb.scaled_budget_ms(tree, "r") == 80.0
    clk.adv(5.0)
    assert lbb.scaled_budget_ms(tree, "r") == 160.0
    clk.adv(5.0)
    assert lbb.scaled_budget_ms(tree, "r") == 250.0                         # 320 -> busy cap
    clk.adv(500.0)
    assert lbb.scaled_budget_ms(tree, "r") == 250.0


def test_idle_decode_lifts_the_cap_and_the_switch_and_flat_off_hold(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(lbb.time, "perf_counter", clk)
    tree, _ = _lbb_tree(idle=True)
    lbb.note_refused("r")
    clk.adv(60.0)
    assert lbb.scaled_budget_ms(tree, "r") == 1500.0
    monkeypatch.setenv(lbb.SCALE_ENV, "0")
    assert lbb.scaled_budget_ms(tree, "r") == 20.0
    monkeypatch.delenv(lbb.SCALE_ENV)
    monkeypatch.setenv(lbb.ENV, "0")
    assert lbb.scaled_budget_ms(tree, "r") == 0.0                           # budget off stays off


def test_walk_begin_raises_the_pass_budget_never_lowers_it_and_books_rows_and_progress(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(lbb.time, "perf_counter", clk)
    monkeypatch.setattr(lbb, "eligible", lambda tree: True)
    tree, avail = _lbb_tree(avail=1000)
    tree._p0e_lb_pass = lbb._Pass(20.0)
    lbb.note_refused("g", 530000, 1000)
    clk.adv(12.0)
    lbb._ESC["last"] = clk.t                                                # an emergency walk just ran: this is the budgeted walk                                                           # 12 s waited -> 80 ms
    w = lbb.walk_begin(tree, rid="g")
    assert isinstance(w, lbb._Walk) and tree._p0e_lb_pass.budget_ms == 80.0
    assert w.deadline == pytest.approx(clk.t + 0.080)
    clk.adv(0.07)
    avail["v"] = 1000 + 2240                                                # the walk freed 2240 rows in 70 ms
    lbb.walk_end(tree, w)
    assert lbb.N["rows"] == 2240 and lbb.N["rows_ms"] == pytest.approx(70.0)
    # a later request of the same pass with no wait keeps the raised budget (never lowered)
    w2 = lbb.walk_begin(tree, rid="fresh")
    assert tree._p0e_lb_pass.budget_ms == 80.0
    lbb.walk_end(tree, w2)
    lbb.note_refused("g", 530000, 3240)
    assert lbb.progress_of("g")[:2] == (530000, 3240)
    assert "g:3240/530000" in lbb._progress_str()


def test_the_escape_walk_books_rows_too(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(lbb.time, "perf_counter", clk)
    monkeypatch.setattr(lbb, "eligible", lambda tree: True)
    tree, avail = _lbb_tree(avail=0)
    tree._p0e_lb_pass = lbb._Pass(20.0)
    lbb.note_refused("g", 1000, 0)
    clk.adv(4.0)                                                            # escape clock 3 s, scaling not yet
    w = lbb.walk_begin(tree, rid="g")
    assert isinstance(w, lbb._Escape)
    clk.adv(0.25)
    avail["v"] = 7000
    lbb.walk_end(tree, w)
    assert lbb.N["rows"] == 7000
