"""formhp-peeraudit-1026 fix 2 -- no uneven-TP family self-calibration under Form B.

After b9d62c837 the peers pass DefaultPoolConfigurator and all three ranks enter _maybe_suggest_mlp_rebalance's world
all_gather (formb7: the host waited there while both peers died in the configurator). The gather compares the host's
real KV capacity (~201k tokens) with the peers' KV-less table (2**20, cell 0) and the solver prints
"uneven TP: restart with FLLIPER_UNEVEN_MOE_VECTOR=..." -- a hint no Form B tier module obeys (tier_module_scope sets
moe_tp_size 1). Form B returns before the gather on every rank (group-D env: rank-uniform)."""

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.model_executor import model_runner_kv_cache_mixin as mx
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _runner():
    return SimpleNamespace(server_args=SimpleNamespace(uneven_memory_budgets_active=lambda: True))


def _no_world():
    raise AssertionError("reached the world group: the gather would run")


def test_form_b_returns_before_any_collective(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(mx, "_dcp_speed_advisory", lambda r: pytest.fail("Form B must return before this"))
    monkeypatch.setattr(mx, "get_world_group", _no_world)
    assert mx.ModelRunnerKVCacheMixin._maybe_suggest_mlp_rebalance(_runner(), 1 << 30) is None


def test_off_form_b_the_old_path_runs(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    seen = []
    monkeypatch.setattr(mx, "_dcp_speed_advisory", lambda r: seen.append(r) or True)
    mx.ModelRunnerKVCacheMixin._maybe_suggest_mlp_rebalance(_runner(), 1 << 30)
    assert len(seen) == 1
