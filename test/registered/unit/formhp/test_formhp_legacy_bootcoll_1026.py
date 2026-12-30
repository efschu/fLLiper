# SPDX-License-Identifier: Apache-2.0
"""formhp-legacy-1026, category 1: Form B boot collectives before the detach.

Inherited from Form A (lockstep TP3 schedulers), these world-group reduces paired the peers with the host at boot
points the host does not reach in step any more (it captures its graphs rank-locally, the peers do not):

  * the HiCache fixed-size host pool reduces (pool_host/base.py: two MIN + one MAX on the world group) -- formb13's host
    wedged in exactly this one, silently;
  * the KV token capacity world MIN (model_runner_kv_cache_mixin._apply_token_constraints);
  * the uneven-TP mamba slot count world MIN (_sync_uneven_mamba_cache_size).

Form B holds KV and GDN state on the host only, so the host's own count is the group's: under FLLIPER_FORMHP no rank
issues them (the env is group-uniform). The boot gathers Form B DOES need (plan totals, transport vote, swap mailbox,
construct and detach agreement) are now bounded (formhp_transport.bounded_gather_object): a named error, not a silent
wedge. One test per item; red without the gate where the gate removes a collective.
"""

from __future__ import annotations

import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.mem_cache.pool_host import base as hb
from flliper.srt.model_executor import model_runner_kv_cache_mixin as kvm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Unpaired(RuntimeError):
    pass


def _no_collective(*_a, **_k):
    raise _Unpaired("boot world collective issued under FLLIPER_FORMHP")


def _dist_up():
    return mock.patch.multiple("torch.distributed", is_available=lambda: True, is_initialized=lambda: True,
                               all_reduce=_no_collective)


def _world(n=3):
    return types.SimpleNamespace(world_size=n, cpu_group=object())


# --------------------------------------------------------------------------- HiCache host pool reduces
def test_hicache_size_reduce_not_issued_under_formhp_and_peer_sentinel_is_finite():
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1"}), _dist_up():
        assert hb.sync_fixed_hicache_size(4069, 4) == 4069                      # the host keeps its own count
        assert hb.sync_fixed_hicache_size(hb.NO_KV_RANK_TOKENS, 4) == hb.FORMHP_NO_KV_PEER_SLOTS  # a peer: small, finite
        assert hb.sync_fixed_hicache_floor(2, 300) == 2                         # MAX floor: own floor


def test_hicache_size_reduce_red_without_formhp():
    """Form A path unchanged: the reduce IS issued (over the world group under uneven TP)."""
    import flliper.srt.distributed.parallel_state as ps
    import flliper.srt.distributed.utils as du

    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0"}), _dist_up(), \
            mock.patch.object(du, "get_tp_partition_ratios", lambda: (1, 0, 0)), \
            mock.patch.object(ps, "get_world_group", lambda: _world(3)):
        with pytest.raises(_Unpaired):
            hb.sync_fixed_hicache_size(4069, 4)


# --------------------------------------------------------------------------- KV token capacity world MIN
def _kv_stub():
    sa = types.SimpleNamespace(max_total_tokens=262144, kv_reshard_vectors=None, enable_vram_dial=False,
                               uneven_memory_budgets_active=lambda: True)
    return types.SimpleNamespace(
        server_args=sa, pp_size=1, dcp_size=1, tp_rank=1,
        _hybrid_kv_token_cap=lambda: None, _swa_hybrid_kv_token_cap=lambda: None,
        _apply_hybrid_kv_token_cap=lambda cap, _c, _k: cap,
    )


def test_kv_token_capacity_min_reduce_not_issued_under_formhp():
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1"}), _dist_up(), \
            mock.patch.object(kvm, "get_world_group", lambda: _world(3)):
        assert kvm.ModelRunnerKVCacheMixin._apply_token_constraints(_kv_stub(), 1048576) == 262144


def test_kv_token_capacity_min_reduce_red_without_formhp():
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0"}), _dist_up(), \
            mock.patch.object(kvm, "get_world_group", lambda: _world(3)):
        with pytest.raises(_Unpaired):
            kvm.ModelRunnerKVCacheMixin._apply_token_constraints(_kv_stub(), 1048576)


# --------------------------------------------------------------------------- uneven mamba slot count world MIN
def _mamba_stub():
    sa = types.SimpleNamespace(max_mamba_cache_size=7, uneven_memory_budgets_active=lambda: True)
    return types.SimpleNamespace(server_args=sa, pp_size=1)


def test_uneven_mamba_min_reduce_not_issued_under_formhp():
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1"}), _dist_up(), \
            mock.patch.object(kvm, "get_world_group", lambda: _world(3)):
        kvm.ModelRunnerKVCacheMixin._sync_uneven_mamba_cache_size(_mamba_stub())


def test_uneven_mamba_min_reduce_red_without_formhp():
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0"}), _dist_up(), \
            mock.patch.object(kvm, "get_world_group", lambda: _world(3)):
        with pytest.raises(_Unpaired):
            kvm.ModelRunnerKVCacheMixin._sync_uneven_mamba_cache_size(_mamba_stub())


# --------------------------------------------------------------------------- bounded Form B boot gathers
class _Work:
    def __init__(self, done):
        self.done = done
        self.waited = False

    def is_completed(self):
        return self.done

    def wait(self):
        self.waited = True


def test_boot_gather_deadline_names_the_gather():
    clock = iter([0.0, 0.0, 5.0, 11.0])
    with pytest.raises(ft.FormhpBootGatherTimeout, match="formhp detach agreement"):
        ft._wait_work(_Work(False), "formhp detach agreement", 10.0, clock=lambda: next(clock), sleep=lambda _s: None)


def test_bounded_gather_same_result_as_all_gather_object():
    """The two async all_gathers (sizes, padded payload) return what all_gather_object would, in rank order."""
    objs = [{"rank": 0, "role": "host"}, {"rank": 1, "role": "peer1", "x": list(range(40))}, ("peer2", None)]
    import pickle

    def fake_all_gather(outs, inp, group=None, async_op=False):
        if inp.dtype == torch.int64:
            for i, o in enumerate(outs):
                o.copy_(torch.tensor([len(pickle.dumps(objs[i]))], dtype=torch.int64))
        else:
            for i, o in enumerate(outs):
                p = pickle.dumps(objs[i])
                o.zero_()
                o[: len(p)] = torch.frombuffer(bytearray(p), dtype=torch.uint8)
        return _Work(True)

    group = types.SimpleNamespace(world_size=3, rank_in_group=1, cpu_group=object(),
                                  all_gather_object=lambda o: pytest.fail("unbounded all_gather_object used"))
    with mock.patch.multiple("torch.distributed", is_available=lambda: True, is_initialized=lambda: True,
                             all_gather=fake_all_gather):
        assert ft.GroupRendezvous(group, "t").gather(objs[1]) == objs


def test_bounded_gather_world_of_one_takes_the_coordinator_path():
    group = types.SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=None, all_gather_object=lambda o: [o])
    assert ft.bounded_gather_object(group, 5, "t") == [5]
