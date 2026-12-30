# SPDX-License-Identifier: Apache-2.0
"""formhp-v-1025: wiring of the captured host window into the rank and the model runner, everything that needs no GPU.

  * which process captures: the host (role from the boot plan, FLLIPER_FORMHP_GRAPH default ON, CUDA); peers and the solo draft keep their
    behaviour (peers eager with a reason line, draft graphs untouched); off-path unchanged;
  * the capture-size cap (only buckets that fit the door slot), named refusal when none fits;
  * model-runner seams, pinned by source order: construct (rank-uniform) -> refusal -> rank-local flag -> harmonize; prefill routed eager;
    replay hooks around ``backend.replay``; capture sizes capped in get_batch_sizes_to_capture;
  * the peers' row check allows the host's graph bucket (rows >= tokens) and nothing else;
  * the dense C++ door: a prefill-size window sends an EMPTY request (the eager window keeps the door's seq dense), the Python tier of the GPU
    door refuses a decode-sized submit by name, deadline / abort are named;
  * ``build_graph_door``: experts placed once into the door's pool and registered per (layer, cpu row), engine shares the pool, poller
    started; empty arenas refused; a failure closes the runtime.
"""

from __future__ import annotations

import inspect
import os
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_graph_wiring as wiring
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_door_runtime as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, E, K, H = kit.L, kit.E, kit.K, kit.H


# --------------------------------------------------------------------------------------------------------------------------
# who captures
# --------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def role_env():
    saved = fc._PROCESS_BOOT

    def put(role, env=None, cuda=True):
        fc._PROCESS_BOOT = (object(), role) if role else None
        p1 = mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1", **(env or {})})
        p2 = mock.patch.object(torch.cuda, "is_available", lambda: cuda)
        p1.start(), p2.start()
        return p1, p2

    started = []

    def factory(*a, **k):
        started.append(put(*a, **k))

    yield factory
    for ps in started:
        for p in ps:
            p.stop()
    fc._PROCESS_BOOT = saved


def test_only_the_host_with_cuda_and_the_default_on_flag_captures(role_env):
    role_env("host")
    assert fw.formhp_host_graph_wanted(False) is True
    assert fw.formhp_target_graph_refusal(False) is None  # the carve is lifted for the host target runner
    assert fw.formhp_target_graph_refusal(True) is None  # solo draft: graphs untouched, as before
    assert fw.formhp_host_graph_wanted(True) is False


def test_peers_stay_eager_with_a_reason_line(role_env):
    role_env("peer1")
    assert fw.formhp_host_graph_wanted(False) is False
    reason = fw.formhp_target_graph_refusal(False)
    assert reason is not None and reason.startswith("FORMHP-GRAPH") and "EAGER" in reason and "peer" in reason


def test_the_host_stays_eager_when_graph_is_switched_off_or_no_cuda(role_env):
    role_env("host", {"FLLIPER_FORMHP_GRAPH": "0"})
    assert fw.formhp_host_graph_wanted(False) is False and fw.formhp_target_graph_refusal(False) is not None


def test_no_cuda_no_capture(role_env):
    role_env("host", cuda=False)
    assert fw.formhp_host_graph_wanted(False) is False


def test_off_path_without_formhp_is_untouched():
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0"}):
        assert fw.formhp_host_graph_wanted(False) is False
        assert fw.formhp_target_graph_refusal(False) is None


def test_before_the_boot_plan_exists_nobody_captures(role_env):
    role_env(None)
    assert fw.formhp_host_graph_wanted(False) is False


# --------------------------------------------------------------------------------------------------------------------------
# capture sizes + hooks
# --------------------------------------------------------------------------------------------------------------------------
class _G:
    max_rows = 8


class _Rt:
    graph = _G()


def test_capture_sizes_are_capped_to_the_door_slot_and_identity_elsewhere():
    mr = type("MR", (), {"is_draft_worker": False})()
    old = fw._HOST_RT
    try:
        fw._HOST_RT = None
        assert fw.formhp_capture_bs_cap(mr, [1, 2, 3, 4, 8], 4) == [1, 2, 3, 4, 8]  # not a host graph process: identity
        fw._HOST_RT = _Rt()
        assert fw.formhp_capture_bs_cap(mr, [1, 2, 3, 4, 8], 4) == [1, 2]  # 4 and 8 rows fit, 12+ do not
        assert fw.formhp_capture_bs_cap(mr, [1, 2, 3, 4, 8], 1) == [1, 2, 3, 4, 8]
        with pytest.raises(fw.FormhpGraphCaptureUnsupported, match="no decode capture size fits"):
            fw.formhp_capture_bs_cap(mr, [3, 4], 4)
        draft = type("MR", (), {"is_draft_worker": True})()
        assert fw.formhp_graph_hooks(draft) is None and fw.formhp_graph_hooks(mr) is fw._HOST_RT.graph
    finally:
        fw._HOST_RT = old


def test_model_runner_seams_by_source_order():
    from flliper.srt.model_executor import model_runner as mr
    from flliper.srt.model_executor.runner import base_cuda_graph_runner as bg
    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as dg

    src = inspect.getsource(mr.ModelRunner.init_cuda_graphs)
    i_draft = src.index("should_capture_draft_graphs(self.server_args)")
    i_construct = src.index("self._run_formhp_construct()")
    i_refuse = src.index("formhp_target_graph_refusal(")
    i_flag = src.index("self.spec_solo_rank_local_graphs = True")
    i_harm = src.index("self._harmonize_cuda_graph_plan()")
    assert i_draft < i_construct < i_refuse < i_flag < i_harm
    assert "formhp_host_graph_wanted(" in src[i_refuse:i_harm]
    pre = inspect.getsource(mr.ModelRunner.init_prefill_cuda_graph)
    assert pre.index('getattr(self, "formhp_host_graph", False)') < pre.index("form_a_role_plan_installed")
    ex = inspect.getsource(dg.DecodeCudaGraphRunner.execute)
    assert ex.index("before_replay()") < ex.index("self.backend.replay(self._replay_graph_key, forward_batch)") < ex.index("after_replay()")
    assert "formhp_capture_bs_cap(" in inspect.getsource(bg.get_batch_sizes_to_capture)


def test_construct_is_idempotent_and_runs_for_every_formhp_target_rank():
    from flliper.srt.model_executor import model_runner as mr

    src = inspect.getsource(mr.ModelRunner._run_formhp_construct)
    assert "_formhp_construct_done" in src  # the first-forward call and the init_cuda_graphs call share one construction


# --------------------------------------------------------------------------------------------------------------------------
# peers' row check
# --------------------------------------------------------------------------------------------------------------------------
class _FakePeer:
    def __init__(self, rows):
        self.rows = rows

    def serve_round(self, stop=None):
        return self.rows


@pytest.fixture
def peer_runtime():
    saved = fw._PEER_RT

    def put(rows):
        fw._PEER_RT = _FakePeer(rows)

    yield put
    fw._PEER_RT = saved


def test_peers_accept_the_bucket_rows_and_nothing_else(peer_runtime):
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1"}):
        peer_runtime(4)
        assert fw.formhp_worker_route(None, None, 4) == 4  # equal: as always
        assert fw.formhp_worker_route(None, None, 3) == 4  # captured bucket 4, 3 real tokens
        with pytest.raises(fw.FormhpSequenceDisagreement):
            fw.formhp_worker_route(None, None, 5)  # the host carries FEWER rows than this rank's batch: a real disagreement
        with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_GRAPH": "0"}):
            with pytest.raises(fw.FormhpSequenceDisagreement):
                fw.formhp_worker_route(None, None, 3)  # graph off: exact match is the rule


# --------------------------------------------------------------------------------------------------------------------------
# the dense door
# --------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def block():
    blk = R.DoorBlock(door.MailboxLayout(max_rows=4, hidden=H, topk=K), 1, L, backend="mmap")
    yield blk
    blk.close()


def _tier(blk, **kw):
    return wiring.GraphDoorTier(blk.doors[0], max_rows=4, layers_per_round=L, **kw)


def test_decode_sized_submit_reaches_the_python_door_never(block):
    t = _tier(block)
    with pytest.raises(fw.FormhpForwardError, match="graph program"):
        t.submit(0, 0, torch.zeros(2, H), torch.zeros(2, K, dtype=torch.int32), torch.zeros(2, K))
    assert t.dense is True and t.max_rows == 4


def _serve_empty(blk, seq):
    d = blk.doors[0]
    base = d.base + d.layout.resp_slot_off(seq) + d.layout.resp_trailer_off
    R.store_u64(base, 0)
    R.store_u64(base + door.WORD_BYTES, seq)
    R.store_u64(d.base + door.OFF_DONE, seq)


def test_empty_request_is_a_complete_door_request_and_collect_returns_none(block):
    t = _tier(block)
    d = block.doors[0]
    for round_no, layer in ((0, 0), (0, 1), (3, L - 1)):
        tk = t.submit_empty(round_no, layer)
        seq = door.door_seq(round_no, layer, L)
        assert tk.seq == seq and d.req() == seq
        trailer = d.base + d.layout.req_slot_off(seq) + d.layout.req_trailer_off
        assert R.load_u64(trailer) == 0 and R.load_u64(trailer + door.WORD_BYTES) == seq  # n_rows 0, stamp
        _serve_empty(block, seq)
        assert t.collect(tk) is None
    assert t.collect(None) is None


def test_collect_names_a_deadline_an_abort_and_a_contradicting_response(block):
    clock = iter(range(0, 10**9, 10**8))
    t = _tier(block, deadline_ns=10**8, clock_ns=lambda: next(clock))
    tk = t.submit_empty(0, 0)
    with pytest.raises(fw.FormhpCpuTierDeadline, match="did not answer the empty door request"):
        t.collect(tk)
    # the poller (or the watchdog) aborted: the host mirror carries the word, DONE the release sentinel -> a named abort
    word = door.abort_word(door.ABORT_DEADLINE_REQ, door.C["FORMHP_PARTICIPANT_CPU"], 1)
    R.store_u64(block.mirror_ptr(door.C["FORMHP_PARTICIPANT_HOST"]), word)
    tk2 = t.submit_empty(0, 1)
    R.store_u64(block.doors[0].base + door.OFF_DONE, door.RELEASE_WORD)
    with pytest.raises(fw.FormhpCpuTierAborted, match="aborted while a prefill window waited.*deadline_req"):
        _tier(block).collect(tk2)
    R.store_u64(block.mirror_ptr(0), 0)
    R.store_u64(block.doors[0].base + door.OFF_DONE, 0)
    tk3 = t.submit_empty(1, 0)
    d = block.doors[0]
    seq = tk3.seq
    base = d.base + d.layout.resp_slot_off(seq) + d.layout.resp_trailer_off
    R.store_u64(base, 2)  # a response claiming 2 rows for an empty request
    R.store_u64(base + door.WORD_BYTES, seq)
    R.store_u64(d.base + door.OFF_DONE, seq)
    with pytest.raises(fw.FormhpCpuTierAborted, match="contradict the empty request"):
        _tier(block).collect(tk3)


class _DenseFake(fw.CpuTier):
    dense = True
    max_rows = 4

    def __init__(self):
        self.empty = []
        self.collected = 0

    def submit(self, *a):
        raise AssertionError("a prefill window must not carry rows through the dense door")

    def submit_empty(self, round_no, layer):
        self.empty.append((round_no, layer))
        return fw._DoorTicket(seq=door.door_seq(round_no, layer, L), rows=0, layer=layer)

    def collect(self, ticket):
        self.collected += 1
        return None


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


def test_prefill_windows_keep_a_dense_door_dense_and_stay_exact(world):
    w = world(door_rows=4)
    dense = _DenseFake()
    w.host.cpu_tier = dense
    T = 6  # > the door slot: cold lookups go to the wave path, the door gets an empty request per layer
    for rnd in range(2):
        for layer in range(L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            out = w.host.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
            ref = kit.dense_reference(w.W, layer, h, ids, wt)
            assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref)
    assert dense.empty == [(r, l) for r in range(2) for l in range(L)], "one empty request per window, in seq order: the door stays dense"
    assert dense.collected == 2 * L


# --------------------------------------------------------------------------------------------------------------------------
# build_graph_door
# --------------------------------------------------------------------------------------------------------------------------
class _FakePool:
    def __init__(self):
        self.placed = []

    def place(self, experts, pin=False):
        self.placed.append(list(experts))
        return [("placed", e) for e in experts]


class _FakeTier:
    def __init__(self):
        self.tier = _FakePool()
        self.registered = {}

    def register_layer(self, layer, experts):
        self.registered[layer] = dict(experts)


class _FakeDoorRt:
    def __init__(self, cfg, n_layers, n_experts):
        self.cfg, self.n_layers, self.n_experts = cfg, n_layers, n_experts
        self.tiers = [_FakeTier()]
        self.doors = [object()]
        self.started = False
        self.closed = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class _FakeEngine:
    def __init__(self, cpu_arenas, pool=None):
        self.pool = pool
        self.arenas = {l: pool.place(v) for l, v in cpu_arenas.items()}


def test_build_graph_door_places_once_registers_per_layer_row_and_starts():
    arenas = {0: ["a0", "a1", "a2"], 1: ["b0", "b1"]}
    made = []

    def factory(cfg, n_layers, n_experts):
        rt = _FakeDoorRt(cfg, n_layers, n_experts)
        made.append(rt)
        return rt

    svc = wiring.build_graph_door(arenas, hidden=H, topk=K, layers=L, door_rows=4, runtime_factory=factory, engine_factory=_FakeEngine)
    rt = made[0]
    assert rt.n_experts == 3 and rt.n_layers == L and rt.started
    assert rt.cfg.layout.max_rows == 4 and rt.cfg.layout.hidden == H and rt.cfg.layout.topk == K and rt.cfg.layers_per_round == L
    assert len(rt.tiers[0].tier.placed) == 2, "each layer placed exactly once (the engine shares the door's pool: no second copy)"
    assert svc.engine.pool is rt.tiers[0].tier
    assert rt.tiers[0].registered == {0: {0: ("placed", "a0"), 1: ("placed", "a1"), 2: ("placed", "a2")}, 1: {0: ("placed", "b0"), 1: ("placed", "b1")}}
    assert svc.tier.max_rows == 4 and svc.tier.dense and svc.start() is svc
    svc.stop()
    assert rt.stopped and rt.closed


def test_build_graph_door_wires_an_empty_cpu_tier_and_closes_on_failure(caplog):
    # formhp-v100-1106 S5c: every expert in VRAM -> the CPU tier is empty, the door stays wired (no FormhpColdTierUnavailable, no
    # eager fallback); its row table has min_rows rows per layer and takes a runtime registration (a room lease's demoted expert)
    import logging

    made = []

    def factory0(cfg, n_layers, n_experts):
        made.append(_FakeDoorRt(cfg, n_layers, n_experts))
        return made[-1]

    with caplog.at_level(logging.INFO):
        svc = wiring.build_graph_door({}, hidden=H, topk=K, layers=L, door_rows=4, runtime_factory=factory0,
                                      engine_factory=_FakeEngine, min_rows=512)
    rt0 = made[0]
    assert rt0.n_experts == 512 and rt0.started and rt0.tiers[0].registered == {}
    assert "cpu_tier=empty door=wired" in caplog.text
    rt0.tiers[0].register_layer(3, {7: ("placed", "lent-host-expert")})  # the lease's demoted host expert, registered at runtime
    assert rt0.tiers[0].registered == {3: {7: ("placed", "lent-host-expert")}}
    svc.stop()
    made = []

    def factory(cfg, n_layers, n_experts):
        made.append(_FakeDoorRt(cfg, n_layers, n_experts))
        return made[-1]

    class Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("placement failed")

    with pytest.raises(RuntimeError, match="placement failed"):
        wiring.build_graph_door({0: ["a"]}, hidden=H, topk=K, layers=L, door_rows=4, runtime_factory=factory, engine_factory=Boom)
    assert made[0].closed and not made[0].started


def test_attach_graph_runtime_uses_the_door_spec_the_state_pointer_and_installs_rt_graph(world):
    w = world()
    blk = R.DoorBlock(door.MailboxLayout(max_rows=4, hidden=H, topk=K), 1, L, backend="mmap")
    try:
        svc = type("S", (), {"runtime": type("RT", (), {"doors": blk.doors})()})()
        seen = {}

        def backend_factory(exchange, spec, state_ptr, deadline_ns=None):
            seen.update(spec=spec, ptr=state_ptr, deadline=deadline_ns)
            return gw.ReferenceGraphBackend(exchange, w.host.cpu_tier, gw.GraphState("cpu"))

        g = wiring.attach_graph_runtime(w.host, svc, device="cpu", backend_factory=backend_factory, deadline_ns=123)
        assert w.host.graph is g and seen["deadline"] == 123 and seen["spec"]["door"] == blk.doors[0].dev_base
        assert seen["spec"]["deadline_ns"] == 123 and seen["ptr"] == g.state.ptr
    finally:
        blk.close()


def test_executor_observer_counts_row_feeds_the_executor():
    got = {}
    ex = type("Ex", (), {"observe_counts": lambda self, layer, c: got.update({layer: c})})()
    obs = fc.ExecutorObserver(ex, 6)
    obs.counts(2, torch.tensor([0, 3, 0, 1, 0, 0]))
    assert got == {2: {1: 3, 3: 1}}
    obs(1, torch.tensor([[0, 0, 5]]))
    assert got[1] == {0: 2, 5: 1}
