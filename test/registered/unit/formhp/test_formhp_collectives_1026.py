"""formhp-collectives-1026: collectives the DETACHED Form B host could still issue on the request path.

CPU only (CUDA_VISIBLE_DEVICES=""). After peer detach the host is a world of one; peers 1 and 2 sit in serve_forever and
never answer a collective. The coordinators are collapsed in place and the scheduler's own handles are rebound
(formhp-t); what was left are the copies one level further down and the calls the guard could not see. Pinned here,
each test biting before its fix:
  * component copies: ``grammar_manager.grammar_sync_group`` (old dp_tp cpu group) + ``grammar_sync_size`` (3) -- the
    first structured-output request raised FormhpDetachedCollective, and with only the handle rebound the
    size-3 gather list breaks ``set.intersection``; ``weight_updater.tp_cpu_group`` (a slots dataclass, invisible to the
    ``__dict__`` scan); the init-time ``ps`` copies (tp_size 3) of frozen slotted components (dp_attn_adapter);
  * the guard also reaches ``from torch.distributed import barrier`` aliases in flliper modules (scheduler.py,
    request_receiver.py) -- before, such a call on WORLD HUNG instead of raising by name;
  * ``Scheduler.handle_rpc_request`` skips its WORLD ``barrier()`` on the detached host (and only there).
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from flliper.srt import formhp_detach as d
from flliper.srt.distributed.parallel_state_wrapper import ParallelState
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _Coord:
    """A GroupCoordinator stand-in with the identity fields the call sites read."""

    def __init__(self, world, rank=0):
        self.world_size, self.rank_in_group, self.ranks = world, rank, list(range(world))
        self.rank = rank
        self.first_rank, self.is_first_rank = 0, rank == 0
        self.cpu_group = object()
        self.device_group = object()


def _ps(n):
    return ParallelState(tp_rank=0, tp_size=n, pp_rank=0, pp_size=1, dp_rank=None, dp_size=1, attn_tp_rank=0,
                         attn_tp_size=n, attn_cp_rank=0, attn_cp_size=1, attn_dp_rank=0, attn_dp_size=1,
                         moe_ep_rank=0, moe_ep_size=1, moe_dp_rank=0, moe_dp_size=1, gpu_id=0)


def _grammar_manager(coord, ps):
    """A real GrammarManager with exactly the fields __init__ copies out of the scheduler (no grammar backend build)."""
    from flliper.srt.constrained.grammar_manager import GrammarManager

    gm = object.__new__(GrammarManager)
    gm.grammar_queue = []
    gm.grammar_backend = SimpleNamespace(set_cache=lambda *a, **k: None)
    gm.grammar_sync_group = coord.cpu_group
    gm.grammar_sync_size = coord.world_size
    gm.grammar_sync_entry = coord.first_rank
    gm.is_grammar_sync_entry = coord.is_first_rank
    gm.pp_rank, gm.pp_size, gm.pp_group = 0, 1, None
    gm.grammar_pp_sync_work_list = []
    gm.FLLIPER_GRAMMAR_POLL_INTERVAL = 0.001
    gm.FLLIPER_GRAMMAR_MAX_POLL_ITERATIONS = 10**6
    return gm


def _queue_one(gm):
    req = SimpleNamespace(finished=lambda: False, grammar=None, grammar_wait_ct=0)
    gm.grammar_queue = [req]
    return req


def test_component_copies_rebound_grammar_weight_updater_ps(monkeypatch):
    import torch.distributed as dist

    from flliper.srt.managers.scheduler_components.dp_attn import SchedulerDPAttnAdapter
    from flliper.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

    coord = _Coord(3)
    old_cpu = coord.cpu_group
    old_ps = _ps(3)
    gm = _grammar_manager(coord, old_ps)
    wu = object.__new__(SchedulerWeightUpdaterManager)  # slots dataclass: no __dict__
    wu.tp_cpu_group = old_cpu
    dpa = object.__new__(SchedulerDPAttnAdapter)  # frozen + slots
    object.__setattr__(dpa, "ps", old_ps)
    object.__setattr__(dpa, "tp_group", coord)

    # single-rank all_gather_object semantics: only slot 0 is written (what torch does on the twin group)
    def ago(out, obj, group=None):
        out[0] = obj

    monkeypatch.setattr(dist, "all_gather_object", ago)
    guard = d.DetachedCollectiveGuard([old_cpu], dist=dist).install()
    try:
        _queue_one(gm)
        with pytest.raises(d.FormhpDetachedCollective, match="pre-detach multi-rank group"):
            gm.get_ready_grammar_requests()  # bites: the first structured-output request after detach

        twin = _Coord(1)
        d.collapse_group(coord, twin)
        sched = SimpleNamespace(ps=old_ps, tp_group=coord, tp_cpu_group=old_cpu, attn_tp_group=coord,
                                attn_tp_cpu_group=old_cpu, tp_worker=SimpleNamespace(), draft_worker=None,
                                grammar_manager=gm, weight_updater=wu, dp_attn_adapter=dpa)

        # the handle alone is not enough: the cached size 3 leaves two None slots in the gather list
        sites: list = []
        d._rebind_components((("scheduler", sched),), {old_cpu}, set(), twin, sites)
        assert gm.grammar_sync_group is twin.cpu_group and gm.grammar_sync_size == 3
        _queue_one(gm)
        with pytest.raises(TypeError):
            gm.get_ready_grammar_requests()

        gm.grammar_sync_group, sched.ps = old_cpu, old_ps
        wu.tp_cpu_group = old_cpu
        sites = d.rebind_host_scheduler(sched, twin, {old_cpu}, set())
        assert gm.grammar_sync_group is twin.cpu_group and gm.grammar_sync_size == 1
        req = _queue_one(gm)
        assert gm.get_ready_grammar_requests() == [req]  # no collective at all on a world of one
        assert wu.tp_cpu_group is twin.cpu_group
        assert dpa.ps.tp_size == 1 and dpa.ps.attn_tp_size == 1 and sched.ps.tp_size == 1
        assert "scheduler.grammar_manager.grammar_sync_group: cpu group -> single-rank" in sites
        assert "scheduler.grammar_manager.grammar_sync_size: 3 -> 1" in sites
        assert "scheduler.weight_updater.tp_cpu_group: cpu group -> single-rank" in sites
        assert "scheduler.dp_attn_adapter.ps: tp_size 3 -> 1" in sites
    finally:
        guard.uninstall()


def test_component_pass_skips_foreign_and_coordinator_objects():
    from flliper.srt.distributed.parallel_state import GroupCoordinator

    assert not d._is_fork_component(SimpleNamespace(a=1))  # not a fork class
    assert not d._is_fork_component([object()]) and not d._is_fork_component(None) and not d._is_fork_component(3)
    gc = object.__new__(GroupCoordinator)
    assert not d._is_fork_component(gc)  # collapsed in place, never rescanned


def test_guard_reaches_from_imported_aliases(monkeypatch):
    calls = []
    fake_dist = SimpleNamespace(group=SimpleNamespace(WORLD="WORLD"))
    fake_dist.barrier = lambda group=None: calls.append(group) or "ran"
    fake_dist.get_world_size = lambda group=None: 3
    mod = types.ModuleType("flliper._formhp_alias_probe")
    mod.barrier = fake_dist.barrier  # what `from torch.distributed import barrier` leaves in a module
    foreign = types.ModuleType("not_flliper_probe")
    foreign.barrier = fake_dist.barrier
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setitem(sys.modules, foreign.__name__, foreign)
    assert mod.barrier() == "ran"  # bites: an attribute patch alone never reaches the alias

    g = d.DetachedCollectiveGuard([], dist=fake_dist)
    g._is_pg = lambda obj: False
    g.install()
    try:
        with pytest.raises(d.FormhpDetachedCollective, match="WORLD"):
            mod.barrier()
        assert foreign.barrier() == "ran"  # only flliper modules are rewritten
    finally:
        g.uninstall()
    assert mod.barrier() == "ran" and mod.barrier is foreign.barrier


def test_guard_wraps_the_real_scheduler_barrier_alias():
    import torch.distributed as dist

    from flliper.srt.managers.scheduler_components import request_receiver as rr

    orig = dist.barrier
    assert rr.barrier is orig
    g = d.DetachedCollectiveGuard([], dist=dist).install()
    try:
        assert rr.barrier is dist.barrier and getattr(rr.barrier, "_formhp_guarded", False)
    finally:
        g.uninstall()
    assert rr.barrier is orig and dist.barrier is orig


@pytest.mark.parametrize("detached", [False, True])
def test_rpc_world_barrier_skipped_only_on_the_detached_host(monkeypatch, detached):
    from flliper.srt.managers import scheduler as sm

    calls = []
    monkeypatch.setattr(sm, "barrier", lambda *a, **k: calls.append("barrier"))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(d, "_HOST_DETACHED", detached)
    me = SimpleNamespace(flush_cache=lambda: calls.append("rpc"))
    out = sm.Scheduler.handle_rpc_request(me, sm.RpcReqInput(method="flush_cache", parameters=None))
    assert out.success and calls == (["rpc"] if detached else ["rpc", "barrier"])
    if not detached:
        return
    monkeypatch.setenv("FLLIPER_FORMHP", "0")  # a classic boot keeps its barrier whatever the flag says
    calls.clear()
    sm.Scheduler.handle_rpc_request(me, sm.RpcReqInput(method="flush_cache", parameters=None))
    assert calls == ["rpc", "barrier"]
