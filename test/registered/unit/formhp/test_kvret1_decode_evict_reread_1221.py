# SPDX-License-Identifier: Apache-2.0
"""kvret1 (nemochonk-1221): after an eviction that freed anything, the pool headroom is RE-READ before the decision compares against it.

Measured on 105d88e0f8 (12x, every one at bs1):
  "Decode batch, #running-req: 1, #full token: 5450, full token usage: 0.00"
  "retract_decode: retracted the last remaining request mx3ab-f61341203c1a41f0 (solo-OOM #1/8) ... the pool could not fit even one
   request's next decode step"
The radix tree held the 2M-token pool as evictable prefixes; ``update_running_batch`` evicted (``evict_from_tree_cache``) and then compared
the PRE-evict snapshot (``#1045 FLOOR PUBLISHED ... floor=291``), so the step the eviction had just paid for retracted the only request.

Pinned (CPU, stub scheduler / batch, the real ``evict_from_tree_cache`` against a stub tree):
  * the decode decision: an eviction that makes room means NO retract; the MUTANT without the re-read retracts (the measured defect);
  * an eviction that pays too little keeps the flag; no eviction needed reads nothing new;
  * a group (reduce group > 1) keeps the published value (the named gap, K4's collective form) and counts it;
  * session offload, rank-alone: the manager's ``dcp_min_avail`` is re-read too; on a group it is not;
  * ``ScheduleBatch.check_decode_mem`` (retract_decode's loop and last-survivor test) re-reads on rank-alone, keeps the floor on a group;
  * the admission relief ladder: its trigger spends rung 0 (one eviction pays the chunk -> no rung entered); rung 1 sees its own spill;
  * source guards: both decode branches decide through ``_decode_kv_short`` and no longer evict-then-compare inline; every floor site
    sets ``uniform_avail_live`` from the one predicate.
"""

from __future__ import annotations

import ast
import inspect
import logging
import textwrap
import types

import pytest

from flliper.srt.managers import scheduler as S
from flliper.srt.managers.kv_session_offload import KVSessionOffloadManager as KvSessionOffload
from flliper.srt.managers.schedule_batch import ScheduleBatch
from flliper.srt.managers.scheduler import Scheduler
from flliper.srt.mem_cache import common as C
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

LADDER_ENV = "FLLIPER_ADMISSION_RELIEF_LADDER"


@pytest.fixture(autouse=True)
def _fresh_relief_registry(monkeypatch):
    """The rank-alone publish registers the SF-X relief provider (pp > 1) into a process-global list; keep each test's stub out of it."""
    monkeypatch.setattr(C, "_extend_relief_providers", [])


class _Grab(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture
def sched_log():
    """The scheduler's own logger, read directly (independent of propagation / caplog wiring)."""
    h, old = _Grab(), S.logger.level
    S.logger.addHandler(h)
    S.logger.setLevel(logging.INFO)
    try:
        yield h.lines
    finally:
        S.logger.removeHandler(h)
        S.logger.setLevel(old)


class _Alloc:
    def __init__(self, n):
        self.n = n

    def available_size(self):
        return self.n


class _Tree:
    """Just enough radix tree for the real ``evict_from_tree_cache``: ``evict`` moves rows from the evictable store into the pool."""

    def __init__(self, alloc, evictable):
        self.token_to_kv_pool_allocator = alloc
        self.evictable = evictable
        self.asked = []

    def is_chunk_cache(self):
        return False

    def evict(self, params):
        want = int(params.num_tokens)
        self.asked.append(want)
        got = min(want, self.evictable)
        self.evictable -= got
        self.token_to_kv_pool_allocator.n += got
        return types.SimpleNamespace(num_tokens_evicted=got)


_BOUND = (
    "uniform_min_avail", "_refresh_uniform_min_avail_local", "_formhp_decode_relief", "_publish_rank_alone_evict_floor",
    "_publish_uniform_evict_floor", "_kvret1_evict_reread", "_decode_kv_short", "_uniform_avail_is_local",
    "_maybe_spend_admission_relief", "_admission_relief_ladder", "_log_ladder", "_kvret1_reread_quiet",
)


def _stub(snapshot, live=None, evictable=0, *, offload=None, group=None):
    """A scheduler at the decode check of one iteration: the iteration published ``snapshot``; the allocator holds ``live`` now."""
    s = types.SimpleNamespace()
    alloc = _Alloc(snapshot if live is None else live)
    s.token_to_kv_pool_allocator = alloc
    s.tree_cache = _Tree(alloc, evictable)
    s.kv_session_offload = offload
    s.tp_cpu_group = group
    s.server_args = types.SimpleNamespace(pp_size=2, chunked_prefill_size=4096)  # rank_alone_floor(): True on the Form B host
    s._KVRET1_LOG_FIRST = Scheduler._KVRET1_LOG_FIRST
    s._KVRET1_LOG_EVERY = Scheduler._KVRET1_LOG_EVERY
    s._LADDER_PREFIX = Scheduler._LADDER_PREFIX
    for name in _BOUND:
        setattr(s, name, types.MethodType(getattr(Scheduler, name), s))
    # the iteration's own publish (_update_uniform_pool_budget, world-size-1 branch)
    s._uniform_min_avail = snapshot
    s.tree_cache.uniform_avail_floor = snapshot
    s.tree_cache.uniform_admitted_since_floor = 0
    return s


def _mutant_without_reread():
    """``_kvret1_evict_reread`` with the re-read cut out -- the code as it stood before kvret1 (evict, then read the snapshot)."""
    src = textwrap.dedent(inspect.getsource(Scheduler._kvret1_evict_reread))
    cut = "refreshed = bool(self._refresh_uniform_min_avail_local())"
    assert cut in src, "the mutant's anchor moved -- re-anchor it, a no-op mutant proves nothing"
    ns = {}
    exec(compile(src.replace(cut, "refreshed = False"), "<kvret1-mutant>", "exec"), vars(S), ns)
    return ns["_kvret1_evict_reread"]


# -- the decode decision ---------------------------------------------------------------------------------------------------------------


def test_an_eviction_that_makes_room_means_no_retract(sched_log):
    s = _stub(snapshot=10, evictable=100_000)          # 105d88e0f8: floor=291, the tree holding the rest of the 2M pool
    assert s._decode_kv_short(64) is False              # the step fits after the eviction: no retract
    assert s.tree_cache.asked == [64]
    assert s.uniform_min_avail() == 74 and s.tree_cache.uniform_avail_floor == 74
    assert s._kvret1_stats == {"n": 1, "refreshed": 1, "rescued": 1, "group_gap": 0, "evicted": 64}
    line = [m for m in sched_log if "FORMHP-KVRET1" in m]
    assert line and "site=decode" in line[0] and "rescued" in line[0] and "avail 10 -> 74" in line[0]


def test_mutant_without_the_reread_retracts():
    s = _stub(snapshot=10, evictable=100_000)
    s._kvret1_evict_reread = types.MethodType(_mutant_without_reread(), s)
    assert s._decode_kv_short(64) is True               # the measured defect: the eviction paid, the snapshot said short
    assert s.tree_cache.asked == [64] and s.token_to_kv_pool_allocator.n == 74 and s.uniform_min_avail() == 10


def test_an_eviction_that_pays_too_little_keeps_the_flag():
    s = _stub(snapshot=10, evictable=20)
    assert s._decode_kv_short(64) is True
    assert s.uniform_min_avail() == 30 and s._kvret1_stats["rescued"] == 0


def test_a_pool_that_grows_evicts_nobody_and_means_no_retract(monkeypatch):
    """FORMHP-KVINDEX: the ids above the cap come before a kept prefix goes, and the published snapshot knows nothing of them."""
    from flliper.srt.pdflip import pp_slot_fidelity as FS

    s = _stub(snapshot=10, evictable=100_000)
    a = s.token_to_kv_pool_allocator
    a._kv_room_hook = lambda n: setattr(a, "n", max(a.n, n)) or True
    monkeypatch.setattr(FS, "formhp_host_alone", lambda tree: False)     # a group: nobody grows on his own
    assert C._room_of_a_rank_alone(s.tree_cache, a) is None
    monkeypatch.setattr(FS, "formhp_host_alone", lambda tree: True)
    assert s._decode_kv_short(64) is False and s.tree_cache.asked == []
    assert s.uniform_min_avail() == 64 and s._kvret1_stats["evicted"] == 0 and s._kvret1_stats["rescued"] == 1


def test_a_pool_that_cannot_grow_evicts_and_what_was_at_rest_counts_at_once(monkeypatch):
    from flliper.srt.pdflip import pp_slot_fidelity as FS

    s, held = _stub(snapshot=10), [0]
    a = s.token_to_kv_pool_allocator

    def room(n):
        a.n, held[0] = a.n + held[0], 0
        return True

    a._kv_room_hook = room
    s.tree_cache.evict = lambda params: held.__setitem__(0, 64) or types.SimpleNamespace(num_tokens_evicted=64)     # free, and in nobody's list yet
    monkeypatch.setattr(FS, "formhp_host_alone", lambda tree: True)
    assert s._decode_kv_short(64) is False and s.uniform_min_avail() == 74


def test_no_eviction_needed_reads_nothing_new():
    s = _stub(snapshot=100, evictable=100_000)
    assert s._decode_kv_short(64) is False
    assert s.tree_cache.asked == [] and not hasattr(s, "_kvret1_stats")


def test_a_group_keeps_the_published_value_and_counts_the_gap(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)
    s = _stub(snapshot=10, evictable=100_000, group=object())
    assert s._decode_kv_short(64) is True               # the reduce decides next iteration (collective form: K4)
    assert s.uniform_min_avail() == 10 and s.tree_cache.uniform_avail_floor == 10
    assert s._kvret1_stats["group_gap"] == 1 and s._kvret1_stats["refreshed"] == 0
    assert s._uniform_avail_is_local() is False


def _kvso(sched, snapshot, spill=None):
    m = types.SimpleNamespace(scheduler=sched, allocator=sched.token_to_kv_pool_allocator, _dcp_min_avail=snapshot)
    m.dcp_min_avail = types.MethodType(KvSessionOffload.dcp_min_avail, m)
    m.refresh_min_avail_local = types.MethodType(KvSessionOffload.refresh_min_avail_local, m)
    if spill is not None:
        m.try_spill = spill
    return m


def test_session_offload_rank_alone_rereads_the_managers_value():
    s = _stub(snapshot=10, evictable=100_000)
    s.kv_session_offload = _kvso(s, 10)
    assert s._decode_kv_short(64) is False
    assert s.kv_session_offload.dcp_min_avail() == 74 and s.uniform_min_avail() == 74


def test_session_offload_on_a_group_is_not_reread(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)
    s = _stub(snapshot=10, evictable=100_000, group=object())
    s.kv_session_offload = _kvso(s, 10)
    assert s._decode_kv_short(64) is True
    assert s.kv_session_offload.dcp_min_avail() == 10


def test_a_manager_without_the_reread_is_left_alone():
    s = _stub(snapshot=10, evictable=100_000, offload=object())
    assert s._refresh_uniform_min_avail_local() is False and s._uniform_avail_is_local() is False


# -- retract_decode's loop and last-survivor test (ScheduleBatch.check_decode_mem) ------------------------------------------------------


def _batch(floor, live, evictable, need, live_flag):
    alloc = _Alloc(live)
    b = types.SimpleNamespace(token_to_kv_pool_allocator=alloc, tree_cache=_Tree(alloc, evictable),
                              uniform_avail_floor=floor, uniform_avail_live=live_flag)
    b.tree_cache.uniform_avail_floor = floor
    b.tree_cache.uniform_admitted_since_floor = 0
    b.new_tokens_required_next_decode = lambda selected_indices=None: need
    for name in ("check_decode_mem", "decode_mem_avail"):
        setattr(b, name, types.MethodType(getattr(ScheduleBatch, name), b))
    return b


def test_batch_check_rereads_after_eviction_and_released_victims_rank_alone():
    b = _batch(floor=10, live=10, evictable=100_000, need=64, live_flag=True)
    assert b.check_decode_mem() is True and b.uniform_avail_floor == 74          # the eviction it ran
    b2 = _batch(floor=10, live=5000, evictable=0, need=64, live_flag=True)       # a victim released 4990 rows in the loop
    assert b2.check_decode_mem() is True and b2.uniform_avail_floor == 5000


def test_batch_check_keeps_the_groups_floor():
    b = _batch(floor=10, live=5000, evictable=100_000, need=64, live_flag=False)
    assert b.check_decode_mem() is False and b.uniform_avail_floor == 10         # unchanged where the floor is the group's reduce


def test_batch_default_is_the_groups_behaviour():
    assert ScheduleBatch.__dataclass_fields__["uniform_avail_live"].default is False


# -- the admission relief ladder ----------------------------------------------------------------------------------------------------


def test_ladder_trigger_spends_rung0_first(monkeypatch):
    monkeypatch.setenv(LADDER_ENV, "1")
    s = _stub(snapshot=10, evictable=100_000)
    s.chunked_req = object()
    s._admission_relief_ladder = lambda rb, need: pytest.fail("a rung was spent although one eviction paid the chunk")
    assert s._maybe_spend_admission_relief(types.SimpleNamespace()) == 0
    assert s.tree_cache.asked == [4096] and s.uniform_min_avail() == 4106


def test_ladder_trigger_sees_a_pool_that_grew(monkeypatch):
    from flliper.srt.pdflip import pp_slot_fidelity as FS

    monkeypatch.setenv(LADDER_ENV, "1")
    monkeypatch.setattr(FS, "formhp_host_alone", lambda tree: True)
    s = _stub(snapshot=10, evictable=100_000)
    s.chunked_req, a = object(), s.token_to_kv_pool_allocator
    a._kv_room_hook = lambda n: setattr(a, "n", max(a.n, n)) or True
    s._admission_relief_ladder = lambda rb, need: pytest.fail("a rung was spent although the pool grew")
    assert s._maybe_spend_admission_relief(types.SimpleNamespace()) == 0 and s.tree_cache.asked == []


def test_ladder_trigger_still_enters_the_ladder_when_eviction_cannot_pay(monkeypatch):
    monkeypatch.setenv(LADDER_ENV, "1")
    s = _stub(snapshot=10, evictable=0)
    s.chunked_req = object()
    asked = []
    s._admission_relief_ladder = lambda rb, need: asked.append(need) or 0
    assert s._maybe_spend_admission_relief(types.SimpleNamespace()) == 0
    assert asked == [4086]


def test_ladder_rung1_sees_its_own_spill(monkeypatch):
    monkeypatch.setenv(LADDER_ENV, "1")
    s = _stub(snapshot=10, evictable=0)

    def spill(running_batch, need):
        s.token_to_kv_pool_allocator.n += need             # the spill moved a session's tail to host
        return True

    s.kv_session_offload = _kvso(s, 10, spill=spill)
    monkeypatch.setattr(S, "throttle_before_retract", lambda *a, **k: pytest.fail("rung 2 after a spill that paid"))
    s._retract_decode_and_requeue = lambda *a, **k: pytest.fail("rung 3 after a spill that paid")
    rb = types.SimpleNamespace(is_empty=lambda: False, batch_size=lambda: 1)
    assert s._admission_relief_ladder(rb, 500) == 500


def test_ladder_rung3_reports_what_its_retract_freed(monkeypatch, sched_log):
    monkeypatch.setenv(LADDER_ENV, "1")
    monkeypatch.setenv("FLLIPER_ADMISSION_RELIEF_RETRACT", "1")
    s = _stub(snapshot=10, evictable=0)
    monkeypatch.setattr(S, "throttle_before_retract", lambda *a, **k: False)
    s.admission_limiter = None
    rb = types.SimpleNamespace(is_empty=lambda: False, batch_size=lambda: 2)

    def retract(batch, kv_full_retract_flag):
        assert batch.uniform_avail_live is True and batch.uniform_avail_floor == 10   # rank-alone: the batch re-reads in its loop
        s.token_to_kv_pool_allocator.n += 300               # the victim's rows went back to the pool
        return 300

    s._retract_decode_and_requeue = retract
    assert s._admission_relief_ladder(rb, 500) == 300       # the snapshot alone said +0
    assert any("available 10 -> 310 (+300)" in m for m in sched_log)


# -- source guards -------------------------------------------------------------------------------------------------------------------


def _calls(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            out.append(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None))
    return out


def test_both_decode_branches_decide_through_one_implementation():
    calls = _calls(Scheduler.update_running_batch)
    assert calls.count("_decode_kv_short") == 2
    assert "evict_from_tree_cache" not in calls             # no evict-then-compare-the-snapshot left inline
    assert "_kvret1_evict_reread" in _calls(Scheduler._maybe_spend_admission_relief)


def test_every_floor_site_sets_the_live_flag_from_the_one_predicate():
    src = inspect.getsource(Scheduler)
    floors = src.count("uniform_avail_floor = self.uniform_min_avail()")
    lives = src.count("uniform_avail_live = _kvret1_avail_is_local(self)")
    assert floors == lives == 3
