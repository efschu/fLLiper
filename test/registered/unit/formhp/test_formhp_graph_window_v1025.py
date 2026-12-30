# SPDX-License-Identifier: Apache-2.0
"""formhp-v-1025 (WP15): the Form B host window as a graph-capturable, device-only program. CPU only.

What is pinned:
  * the captured window program performs ZERO host reads / syncs (HostSyncGuard around the whole forward; the emulated kernels run
    in ``kernel_scope`` -- device code on a GPU -- and are counted separately, so the guard demonstrably sees real work);
  * the op sequence and every shape are DATA-INDEPENDENT (same trace for different routings / different cold counts) and depend only on
    the bucket (rows);
  * mask semantics equal the eager runtime: the captured program and ``FormhpHostRuntime._window`` produce byte-identical outputs on the
    same fabric (host + two threaded peers + the CPU door), both equal the dense fp32 reference, rounds alternate between the two paths;
  * a dead tier (no cold lookup) and an all-cold row are just masks: same program, still exact;
  * DRY mode (warm-up): the program runs, nothing is put, the cursor does not move, outputs have the host-tier + shared part only;
  * out-of-range router ids are clamped for the lookup, counted on the device and raised (named) after the round, never inside;
  * a capture failure is a named refusal with the failing op; a bucket over the door slot is refused by name;
  * the round counter lives on the device: a prefill round in between (eager runtime) is followed by ``before_replay`` resync.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_graph_guard import HostSyncGuard, HostSyncViolation, as_device_kernel, kernel_scope
from flliper.srt.formhp_placement import TIER_CPU
from flliper.srt.layers.moe.formhp_tier_map import TierMapError
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, E, K, H = kit.L, kit.E, kit.K, kit.H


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


def attach(w, **kw):
    rt = w.host
    g = rt.exchange.geometry
    state = gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state, deadline_s=5.0)
    # the host tier's numerics are a DEVICE call (Marlin) on a card; its CPU reference is device code for the guard
    rt.host_experts = as_device_kernel(rt.host_experts)
    return gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False, **kw), be


def ref_out(w, layer, h, ids, wt):
    ref = kit.dense_reference(w.W, layer, h, ids, wt)
    return ref


def check_layer(w, out, layer, h, ids, wt):
    ref = ref_out(w, layer, h, ids, wt)
    assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), layer


def run_round(w, graph, T, rnd, *, guard=None):
    outs = []
    for layer in range(L):
        h = kit.make_h(rnd, layer, T)
        ids, wt = kit.make_route(rnd, layer, T)
        sh = kit.shared_out(w.W, h)
        out = graph.moe_forward(layer, h, ids, wt, shared_out=sh)
        check_layer(w, out, layer, h, ids, wt)
        outs.append(out)
    return outs


# --------------------------------------------------------------------------------------------------------------------------
def test_captured_program_is_exact_against_the_dense_reference_with_zero_host_syncs(world):
    w = world()
    graph, be = attach(w)
    T = 3
    # route / shared / h are produced OUTSIDE the guard (they are the model's own ops); the window is inside
    inputs = []
    for layer in range(L):
        h = kit.make_h(0, layer, T)
        ids, wt = kit.make_route(0, layer, T)
        inputs.append((h, ids, wt, kit.shared_out(w.W, h)))
    outs = []
    with HostSyncGuard() as g:
        for layer, (h, ids, wt, sh) in enumerate(inputs):
            outs.append(graph.moe_forward(layer, h, ids, wt, shared_out=sh))
    assert g.violations == [], g.summary()
    assert g.kernel_reads > 0, "the emulated kernels must have done real work inside kernel_scope"
    for layer, (h, ids, wt, _sh) in enumerate(inputs):
        check_layer(w, outs[layer], layer, h, ids, wt)
    assert [k for k, _ in be.launches].count("put_request") == L
    assert [k for k, _ in be.launches].count("round_advance") == 1
    assert w.host.round_no == 1 and graph.state.round_value() == 1


def test_the_guard_does_catch_a_host_read(world):
    t = torch.arange(4)
    with HostSyncGuard() as g:
        t.sum().item()
        _ = t.tolist()
        with kernel_scope():
            t.sum().item()
    assert g.summary() == {"Tensor.item": 1, "Tensor.tolist": 1} and g.kernel_reads == 1
    with pytest.raises(HostSyncViolation):
        with HostSyncGuard(raise_on_violation=True):
            bool(t.sum() > 0)


def test_the_eager_window_is_NOT_graph_safe_which_is_why_this_exists(world):
    """Control experiment: the same guard flags the eager runtime (so the zero above is a property of the program, not of the guard)."""
    w = world()
    h = kit.make_h(0, 0, 3)
    ids, wt = kit.make_route(0, 0, 3)
    with HostSyncGuard() as g:
        w.host.moe_forward(0, h, ids, wt, shared_out=kit.shared_out(w.W, h))
    assert g.summary().get("Tensor.tolist", 0) >= 1 or g.summary().get("Tensor.item", 0) >= 1 or g.summary().get("Tensor.cpu", 0) >= 1


def test_op_sequence_and_shapes_are_data_independent(world):
    w = world()
    graph, _be = attach(w)
    T = 4
    traces = []
    for rnd in range(3):  # different ids, weights, cold counts every time
        for layer in range(L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
            traces.append(tuple(graph.window.trace) if layer < L - 1 else tuple(graph.window.trace[:-1]))
    first = [t for t in traces[: L]]
    for i in range(0, len(traces), L):
        assert traces[i : i + L] == first, "the op trace differs between routings: a data-dependent branch"
    names = [n for n, _ in graph.window.trace]
    assert names == ["cast", "classify", "put_request", "door_submit", "host_tier", "collect_peers", "door_collect", "cast_out",
                     "round_advance"]


def test_two_buckets_share_the_op_names_and_differ_in_shapes_only(world):
    w = world()
    graph, _ = attach(w)
    seen = {}
    for rnd, T in enumerate((2, 4)):
        for layer in range(L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
        seen[T] = list(graph.window.trace)
    assert [n for n, _ in seen[2]] == [n for n, _ in seen[4]]
    assert seen[2] != seen[4]


def test_captured_program_equals_the_eager_runtime_byte_for_byte_on_alternating_rounds(world):
    w = world()
    graph, _ = attach(w)
    # round 0: eager runtime (prefill-style entry), round 1: captured program, round 2: eager, round 3: captured ...
    for rnd in range(4):
        T = 3
        ins = [(kit.make_h(rnd, l, T),) + kit.make_route(rnd, l, T) for l in range(L)]
        shared = [kit.shared_out(w.W, h) for (h, _i, _w) in ins]
        outs = []
        for layer, (h, ids, wt) in enumerate(ins):
            if rnd % 2 == 0:
                outs.append(w.host.moe_forward(layer, h, ids, wt, shared_out=shared[layer]))
            else:
                outs.append(graph.moe_forward(layer, h, ids, wt, shared_out=shared[layer]))
        for layer, (h, ids, wt) in enumerate(ins):
            check_layer(w, outs[layer], layer, h, ids, wt)
    assert w.host.round_no == 4
    assert graph.state.round_value() == 4  # captured round 3 ran at device round 3 and advanced it


def test_same_inputs_through_both_paths_are_bit_identical(world):
    """Two worlds, identical inputs; the real-weights ('swiglu') kind so sums are order-sensitive: any change of sum order shows."""
    outs = {}
    for name in ("eager", "graph"):
        w = world(kind="swiglu")
        graph, _ = attach(w)
        T = 3
        o = []
        for rnd in range(2):
            for layer in range(L):
                h = kit.make_h(rnd, layer, T)
                ids, wt = kit.make_route(rnd, layer, T)
                sh = kit.shared_out(w.W, h)
                f = (w.host.moe_forward if name == "eager" else graph.moe_forward)
                o.append(f(layer, h, ids, wt, shared_out=sh))
        outs[name] = o
    for a, b in zip(outs["eager"], outs["graph"]):
        assert torch.equal(a, b)


def test_dead_tier_and_all_cold_are_masks_not_branches(world):
    w = world()
    graph, be = attach(w)
    tmap = w.host.tier_map
    T = 2
    for layer in range(L):
        cold = torch.nonzero(tmap.tier_of[layer] == TIER_CPU).reshape(-1)
        hot = torch.nonzero(tmap.tier_of[layer] != TIER_CPU).reshape(-1)
        h = kit.make_h(0, layer, T)
        wt = torch.full((T, K), 1.0 / K)
        sh = kit.shared_out(w.W, h)
        # all routed lookups cold (E cold >= K? the kit has 3 cold experts per layer, K = 3)
        ids_cold = cold[:K].repeat(T, 1)
        ids_hot = hot[:K].repeat(T, 1)
        ids = ids_cold if layer % 2 == 0 else ids_hot
        out = graph.moe_forward(layer, h, ids, wt, shared_out=sh)
        check_layer(w, out, layer, h, ids, wt)
    # the cold stat is a device value of the same program
    assert int(graph.stats.cold[0]) == 3 and int(graph.stats.cold[1]) == 0


def test_dry_mode_runs_the_program_without_communication_and_without_moving_the_cursor(world):
    w = world()
    state = gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(w.host.exchange, w.host.cpu_tier, state, deadline_s=5.0)
    graph = gw.FormhpGraphRuntime(w.host, be, state=state, heat=False, capture_mode=lambda: True, capturing=lambda: False)
    T = 3
    for layer in range(L):
        h = kit.make_h(0, layer, T)
        ids, wt = kit.make_route(0, layer, T)
        sh = kit.shared_out(w.W, h)
        out = graph.moe_forward(layer, h, ids, wt, shared_out=sh)
        assert tuple(out.shape) == (T, H)
    assert state.dry and state.abort_word() == gw.DRY_WORD
    assert w.host.round_no == 0 and w.host.next_layer == 0 and state.round_value() == 0
    assert not w.world.fabric.puts, "a dry window must not put anything"
    # leaving capture mode and replaying: before_replay clears the sentinel, the live program is exact
    graph._capture_mode = lambda: False
    graph.before_replay()
    assert not state.dry and state.abort_word() == 0
    run_round(w, graph, T, 0)


def test_capture_failure_is_a_named_refusal_with_the_failing_op(world):
    w = world()
    graph, be = attach(w)
    graph._capturing = lambda: True

    def boom(layer, h, slots, wt):
        raise RuntimeError("sync inside the marlin call")

    graph.rt.host_experts = boom
    h = kit.make_h(0, 0, 2)
    ids, wt = kit.make_route(0, 0, 2)
    with pytest.raises(gw.FormhpGraphCaptureRefused) as ei:
        graph.moe_forward(0, h, ids, wt)
    assert ei.value.op == "host_tier" and ei.value.layer == 0 and "sync inside the marlin call" in str(ei.value)
    assert "never falls back" in str(ei.value)


def test_a_bucket_over_the_door_slot_is_refused_by_name_in_capture_and_runs_eager_otherwise(world):
    w = world(door_rows=4)
    graph, be = attach(w)
    big = kit.make_h(0, 0, 6)
    ids, wt = kit.make_route(0, 0, 6)
    assert not graph.eligible(6) and graph.eligible(4)
    graph._capture_mode = lambda: True
    with pytest.raises(gw.FormhpGraphCaptureRefused) as ei:
        graph.moe_forward(0, big, ids, wt)
    assert ei.value.op == "bucket"
    graph._capture_mode = lambda: False
    out = run_big = None
    for layer in range(L):  # a prefill-size window takes the unchanged eager runtime (cold waves), exact
        h = kit.make_h(0, layer, 6)
        ids, wt = kit.make_route(0, layer, 6)
        out = graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
        check_layer(w, out, layer, h, ids, wt)
    assert graph.rounds_eager == 0 and w.host.round_no == 1


def test_out_of_range_ids_are_clamped_counted_and_raised_after_the_round(world):
    w = world()
    graph, _ = attach(w)
    ids = torch.tensor([[0, 1, 2], [E + 5, -1, 3]], dtype=torch.int32)
    with HostSyncGuard() as g:  # clamped lookup, counted on the device, no read, no fault
        cls, safe = graph.window._classify(1, ids)
    assert g.violations == [] and int(safe.max()) == E - 1 and int(safe.min()) == 0
    assert int(graph.stats.err[0]) == 2
    graph.stats.snapshot_async()
    with pytest.raises(TierMapError, match="2 router id"):
        graph.drain(force=True)


def test_stats_mirror_feeds_round_line_and_heat_one_round_late(world):
    w = world()
    graph, _ = attach(w)
    graph.stats.heat = torch.zeros((L, E), dtype=torch.int32)
    graph.stats._h_heat = torch.zeros((L, E), dtype=torch.int32)
    got = {}
    graph.rt.observe = type("O", (), {"counts": staticmethod(lambda layer, c: got.__setitem__(layer, c.clone()))})()
    lines = []
    orig = w.host.collector.finish_round
    w.host.collector.finish_round = lambda: lines.append(orig()) or lines[-1]
    T = 3
    ids_all = []
    for layer in range(L):
        h = kit.make_h(0, layer, T)
        ids, wt = kit.make_route(0, layer, T)
        ids_all.append(ids)
        graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
    assert w.host.collector is not None
    tmap = w.host.tier_map
    snap = graph.drain(force=True)
    assert snap is not None and snap["err"] == 0
    for layer in range(L):
        want_cold = len({int(e) for e in ids_all[layer].reshape(-1).tolist() if int(tmap.tier_of[layer, e]) == TIER_CPU})
        assert snap["cold"][layer] == want_cold
        assert torch.equal(got[layer].long(), torch.bincount(ids_all[layer].reshape(-1), minlength=E))
    assert len(lines) == 1  # one FORMHP-ROUND line for the captured round, emitted by the drain
    assert graph.drain() is None  # nothing pending


def test_before_replay_resyncs_the_device_round_after_eager_prefill_rounds(world):
    w = world()
    graph, _ = attach(w)
    # an eager prefill-size round advances the Python cursor only
    for layer in range(L):
        h = kit.make_h(0, layer, 6)
        ids, wt = kit.make_route(0, layer, 6)
        graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
    assert w.host.round_no == 1 and graph.state.round_value() == 0
    graph.before_replay()
    assert graph.state.round_value() == 1
    graph.after_replay()  # a replay launched: the cursor moves one round (the window kernels are not launched in this test)
    assert w.host.round_no == 2


def test_tier_map_must_be_updated_in_place(world):
    w = world()
    graph, _ = attach(w)
    graph.check_tier_map_unmoved()
    w.host.tier_map.tier_of = w.host.tier_map.tier_of.clone()
    with pytest.raises(gw.FormhpGraphCaptureRefused) as ei:
        graph.check_tier_map_unmoved()
    assert ei.value.op == "tier_map"


def test_the_env_default_is_on():
    assert gw.graph_enabled()
    os.environ["FLLIPER_FORMHP_GRAPH"] = "0"
    try:
        assert not gw.graph_enabled()
    finally:
        del os.environ["FLLIPER_FORMHP_GRAPH"]


def test_dry_scope_runs_warmup_forwards_dry_and_zero_fills_shapes_no_graph_covers(world):
    w = world(door_rows=4)
    graph, _ = attach(w)
    old = fw._HOST_RT
    fw._HOST_RT = w.host
    try:
        h4 = kit.make_h(0, 0, 3)
        ids4, wt4 = kit.make_route(0, 0, 3)
        h6 = kit.make_h(0, 0, 6)
        ids6, wt6 = kit.make_route(0, 0, 6)
        with fw.formhp_dry_scope():
            assert graph.state.dry and graph.dry_depth == 1
            out = graph.moe_forward(0, h4, ids4, wt4)  # eligible: the program runs, nothing is communicated
            assert tuple(out.shape) == (3, H)
            big = graph.moe_forward(0, h6, ids6, wt6)  # no graph covers 6 rows: shape-preserving dummy, nothing communicated
            assert tuple(big.shape) == (6, H) and float(big.abs().sum()) == 0.0
        assert not graph.state.dry and graph.dry_depth == 0
        assert not w.world.fabric.puts and w.host.round_no == 0
        # outside any scope the identity: with no host graph installed the scope is a no-op
        fw._HOST_RT = None
        with fw.formhp_dry_scope():
            pass
    finally:
        fw._HOST_RT = old


def test_the_runner_warmup_wraps_its_dummy_forward_in_the_dry_scope():
    import inspect

    from flliper.srt.model_executor.runner import base_runner

    src = inspect.getsource(base_runner.BaseRunner.warmup)
    assert src.index("with formhp_dry_scope():") < src.index("self._flashinfer_autotune(")

