# SPDX-License-Identifier: Apache-2.0
"""formhp-q-1025: Form B host path -- FORMHP-HOSTCLOCK, the fused classify read, the eager target carve,
the one-read range check and the launcher's host-path env defaults. CPU only."""

from __future__ import annotations

import argparse
import contextlib
import os
from unittest import mock

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_hostclock as hc
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import TIER_CPU
from flliper.srt.layers.moe.formhp_tier_map import TierMapError
from flliper.srt.pdflip import formhp_launch as F
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L = kit.L


# --------------------------------------------------------------------------
# device->host read counter (the thing the cuts remove)
# --------------------------------------------------------------------------
@contextlib.contextmanager
def count_reads():
    """Counts Tensor.tolist / item / __bool__ / __int__ / __float__ calls -- every one of them is a
    device->host read (a stream drain) on a CUDA tensor."""
    n = {"reads": 0}
    saved = {}
    for name in ("tolist", "item", "__bool__", "__int__", "__float__"):
        orig = getattr(torch.Tensor, name)
        saved[name] = orig

        def wrap(self, *a, _orig=orig, **k):
            n["reads"] += 1
            return _orig(self, *a, **k)

        setattr(torch.Tensor, name, wrap)
    try:
        yield n
    finally:
        for name, orig in saved.items():
            setattr(torch.Tensor, name, orig)


# --------------------------------------------------------------------------
# FormhpHostClock
# --------------------------------------------------------------------------
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _drive(clk, fake, *, rows, phase_ms, span_ms, gap_ms, round_no):
    clk.begin_window(round_no, rows)
    for p, ms in phase_ms.items():
        clk.add(p, ms)
    clk.note_sync()
    fake.t += span_ms / 1000.0
    line = clk.end_window()
    fake.t += gap_ms / 1000.0
    return line


def test_hostclock_writes_one_line_per_n_decode_windows_with_the_split():
    fake = FakeClock()
    split = {"v": 0.0}

    def source():
        return {k: split["v"] for k in hc.SCHED_FIELDS} | {"bcast_n": split["v"] / 10.0}

    lines = []
    clk = hc.FormhpHostClock(4, rank=0, decode_rows_max=4, split_source=source, device_events=False,
                             emit=lines.append, clock=fake)
    out = []
    for r in range(9):
        split["v"] += 10.0  # every scheduler span grows 10 ms per window
        rows = 21 if r == 4 else 4  # one prefill window in the middle
        out.append(_drive(clk, fake, rows=rows, phase_ms={"classify": 1.0, "put": 0.5, "collect": 2.0},
                          span_ms=6.0, gap_ms=4.0, round_no=r))
    assert len(lines) == 2 and lines[0] == out[3] and lines[1] == out[8]
    rec = hc.parse_hostclock_line(lines[0])
    assert rec["n"] == "4" and rec["prefill_windows"] == "0" and rec["rows"] == "4"
    assert rec["moe_span_ms"] == "6.00/6.00" and rec["moe_host_ms"] == "3.50/3.50" and rec["dense_ms"] == "2.50/2.50"
    assert rec["classify_ms"] == "1.00/1.00" and rec["put_ms"] == "0.50/0.50" and rec["route_ms"] == "0.00/0.00"
    assert rec["wall_ms"] == "10.00/10.00"  # span 6 + gap 4, consecutive decode windows only (3 of 4)
    assert rec["sched_ms"] == "10.00/10.00" and rec["bcast_n"] == "1.0" and rec["syncs"] == "1.0"
    assert rec["gpu_moe_span_ms"] == "-" and rec["gpu_n"] == "0"
    rec2 = hc.parse_hostclock_line(lines[1])
    # the prefill window is counted apart and breaks the wall chain once (window 5 has no wall)
    assert rec2["prefill_windows"] == "1" and rec2["n"] == "4"


def test_hostclock_off_and_unopened_are_noops():
    clk = hc.FormhpHostClock(0, split_source=None, device_events=False, emit=pytest.fail)
    clk.begin_window(0, 4)
    clk.add("put", 1.0)
    assert not clk.is_open and clk.end_window() is None
    on = hc.FormhpHostClock(1, split_source=None, device_events=False, emit=lambda s: None)
    assert on.end_window() is None  # never begun


def test_hostclock_env_default_is_on():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("FLLIPER_FORMHP_HOSTCLOCK_EVERY", None)
        assert hc.hostclock_every() == 64
        assert hc.hostclock_from_env() is not None
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_HOSTCLOCK_EVERY": "0"}):
        assert hc.hostclock_from_env() is None


def test_parse_rejects_other_lines():
    with pytest.raises(ValueError):
        hc.parse_hostclock_line("FORMHP-ROUND round=1")


# --------------------------------------------------------------------------
# the fused classify read and the one-read range check
# --------------------------------------------------------------------------
def test_classify_range_check_is_one_read_and_names_the_bad_id():
    tmap = kit.make_tier_map()
    ids = torch.randint(0, kit.E, (4, kit.K), dtype=torch.int32)
    with count_reads() as n:
        tmap.classify(0, ids)
    assert n["reads"] == 1
    with count_reads() as n:
        tmap.classify(0, ids, check=False)
    assert n["reads"] == 0
    bad = ids.clone()
    bad[1, 2] = kit.E
    with pytest.raises(TierMapError, match=f"max {kit.E}"):
        tmap.classify(0, bad)


class _HostOnly:
    """Just enough of FormhpHostRuntime for _classify_fused."""

    def __init__(self, tmap):
        self.tier_map = tmap

    _classify_fused = fw.FormhpHostRuntime._classify_fused


@pytest.mark.parametrize("seed", range(6))
def test_fused_classify_equals_the_old_chain_with_one_read(seed):
    tmap = kit.make_tier_map(seed % 2)
    g = torch.Generator().manual_seed(seed)
    T = (1, 3, 4, 13, 21, 2)[seed]
    ids = torch.randint(0, kit.E, (T, kit.K), generator=g, dtype=torch.int32)
    rt = _HostOnly(tmap)
    with count_reads() as n:
        n_cold, cls, none = rt._classify_fused(seed % kit.L, ids)
    assert n["reads"] == 1 and none is None
    with count_reads() as n:
        n_cold2, _cls2, ids_host = rt._classify_fused(seed % kit.L, ids, want_ids=True)
    assert n["reads"] == 1 and n_cold2 == n_cold  # the observer's ids ride the same read
    assert ids_host.dtype == torch.int32 and torch.equal(ids_host, ids)
    ref = tmap.classify(seed % kit.L, ids)
    cold_mask = ref.masks[TIER_CPU]
    want = int(torch.unique(ids[cold_mask]).numel()) if bool(cold_mask.any()) else 0
    assert n_cold == want
    for t in ref.masks:
        assert torch.equal(cls.masks[t], ref.masks[t])
    assert torch.equal(cls.local_slot, ref.local_slot) and torch.equal(cls.cpu_row, ref.cpu_row)
    assert torch.equal(cls.tier_of_ids, ref.tier_of_ids)


def test_fused_classify_refuses_out_of_range_ids_by_name():
    rt = _HostOnly(kit.make_tier_map())
    ids = torch.zeros((2, kit.K), dtype=torch.int32)
    ids[0, 0] = -1
    with pytest.raises(TierMapError, match="min -1"):
        rt._classify_fused(0, ids)
    empty = torch.zeros((0, kit.K), dtype=torch.int32)
    assert rt._classify_fused(0, empty)[0] == 0


# --------------------------------------------------------------------------
# the real host runtime emits FORMHP-HOSTCLOCK and stays exact
# --------------------------------------------------------------------------
@pytest.fixture
def world(tmp_path):
    made = []

    def make(**kw):
        w = cw.World(tmp_path, **kw)
        made.append(w)
        return w

    yield make
    for w in made:
        w.world.stop.set()
        for t in w.world.threads:
            t.join(10.0)
        w.world.host.close()


def test_host_runtime_writes_hostclock_lines_and_stays_exact(world):
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_HOSTCLOCK_EVERY": "2"}):
        w = world()
    clk = w.host.hostclock
    assert clk is not None and clk.every == 2
    lines = []
    clk.emit = lines.append
    clk.split_source = None
    for T in (3, 3, 21, 2, 4):  # decode, decode, prefill, decode, decode
        w.forward(T)  # each layer checked against the dense reference inside
    w.close()
    assert len(lines) == 2
    first, second = (hc.parse_hostclock_line(x) for x in lines)
    assert first["n"] == "2" and second["prefill_windows"] == "1"
    for rec in (first, second):
        assert rec["syncs"] == f"{float(L):.1f}"  # ONE device read per MoE window
        assert rec["moe_span_ms"] != "-" and rec["collect_ms"] != "-" and rec["host_tier_ms"] != "-"


# --------------------------------------------------------------------------
# eager target carve (boot blocker) and launcher defaults
# --------------------------------------------------------------------------
def test_target_graph_refusal_only_for_formhp_target_runners():
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0"}):
        assert fw.formhp_target_graph_refusal(False) is None
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1"}):
        assert fw.formhp_target_graph_refusal(True) is None  # solo draft keeps its graphs
        reason = fw.formhp_target_graph_refusal(False)
        assert reason is not None and reason.startswith("FORMHP-GRAPH") and "EAGER" in reason


def test_model_runner_calls_the_carve_before_the_harmonize_collective():
    import inspect

    from flliper.srt.model_executor import model_runner as mr

    src = inspect.getsource(mr.ModelRunner.init_cuda_graphs)
    i_carve = src.index("formhp_target_graph_refusal(")
    i_harm = src.index("self._harmonize_cuda_graph_plan()")
    i_draft = src.index("should_capture_draft_graphs(self.server_args)")
    assert i_draft < i_carve < i_harm


def _apply_formhp(env_d):
    ns = argparse.Namespace(
        formhp=True, teardown=False, formhp_drafter="dflash2", formhp_dense_quant="fp8", formhp_head_quant=None,
        formhp_kld_report="on", formhp_draft_path="", model="", formhp_heat_prior="", env_d=env_d,
        extra_d="--speculative-algorithm DFLASH --speculative-draft-model-quantization unquant "
                "--linear-attn-decode-backend triton --speculative-draft-model-path /d --speculative-num-draft-tokens 4",
        dual_layout=False, dual_share=False, form_draft=None, spec_form=None,
    )
    F.apply_formhp(ns, [], {})
    return F.parse_env_spec(ns.env_d)


def test_launcher_sets_the_drain_cadence_default_and_an_explicit_value_wins():
    env = _apply_formhp("FLLIPER_MOE_SCRATCH_SLOTS=66,48,48")
    assert env["FLLIPER_HICACHE_DRAIN_AGREE_EVERY"] == "8" and env["FLLIPER_FORMHP"] == "1"
    assert env["FLLIPER_MOE_SCRATCH_SLOTS"] == "66,48,48"
    env = _apply_formhp("FLLIPER_HICACHE_DRAIN_AGREE_EVERY=1")
    assert env["FLLIPER_HICACHE_DRAIN_AGREE_EVERY"] == "1"
