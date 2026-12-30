# SPDX-License-Identifier: Apache-2.0
"""formhp-v2-1026: the captured Form B host window (formhp-v, WP15) on the line that has since received t (peer detach), u (host-only
heads), w (Marlin repack in place), x (pool budget). CPU only. One test per ADAPTATION:

  A1  who captures: the host captures only where its forward is collective-free (host-only heads, u); sharded vocabulary heads, a host
      runtime built without the graph runtime, a failed construction -> eager BY NAME (a blocker line), never a rank-local capture of a
      TP collective / of the Python window;
  A2  a failing decode capture (named refusal, bucket ladder that does not fit, any error inside the capture) is a ``FORMHP-GRAPH
      FALLBACK eager`` line and the eager runner, never a dead boot; the runtime then serves exact windows through the same device program;
  A3  a failing graph construction (kernel library, door, backend attach) is the same named fall-back to the Python window;
  A4  peer detach x captured window: a dead peer (detach board) is named by the graph path -- before a replay / eager round and when the
      device abort word blames a peer -- as ``FormhpPeerGone`` (the type the eager window raises), and no ``torch.distributed`` collective
      is issued by the graph path with detached peers serving the exchange;
  A5  the early construction of v (``init_cuda_graphs``) and t's construction at the detach seam are ONE construction (idempotent, order
      pinned), and the launcher's runtime-module gate lists the graph modules.
"""

from __future__ import annotations

import inspect
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from test_formhp_peer_detach_t1025 import detached_world  # noqa: F401  (fixture: real tiny Form B world, detached peers)

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_detach as d
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_graph_wiring as wiring
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe.formhp_exchange import FormhpPeerGone
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

L, E, K, H = kit.L, kit.E, kit.K, kit.H
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


# --------------------------------------------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def role_env():
    saved_boot, saved_rt = fc._PROCESS_BOOT, fw._HOST_RT

    def put(role, env=None, cuda=True):
        fc._PROCESS_BOOT = (object(), role) if role else None
        p1 = mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1", **(env or {})})
        p2 = mock.patch.object(torch.cuda, "is_available", lambda: cuda)
        p1.start(), p2.start()
        started.extend([p1, p2])

    started = []
    yield put
    for p in started:
        p.stop()
    fc._PROCESS_BOOT, fw._HOST_RT = saved_boot, saved_rt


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


def new_graph(w, **kw):
    state = gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(w.host.exchange, w.host.cpu_tier, state, deadline_s=5.0)
    return gw.FormhpGraphRuntime(w.host, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False, **kw), be


def check_layer(w, out, layer, h, ids, wt):
    ref = kit.dense_reference(w.W, layer, h, ids, wt)
    assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), layer


def run_round(w, graph, T, rnd):
    for layer in range(L):
        h = kit.make_h(rnd, layer, T)
        ids, wt = kit.make_route(rnd, layer, T)
        out = graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
        check_layer(w, out, layer, h, ids, wt)


# --------------------------------------------------------------------------------------------------------------------------
# A1: who captures
# --------------------------------------------------------------------------------------------------------------------------
def test_a1_default_host_captures_with_host_only_heads(role_env):
    role_env("host")
    assert fw.formhp_host_graph_blocker(False) is None
    assert fw.formhp_host_graph_wanted(False) is True


def test_a1_sharded_vocabulary_heads_keep_the_host_eager_by_name(role_env):
    role_env("host", {"FLLIPER_FORMHP_HOST_ONLY_HEADS": "0"})
    why = fw.formhp_host_graph_blocker(False)
    assert why is not None and "vocabulary heads are sharded" in why and "all-gather" in why
    assert fw.formhp_host_graph_wanted(False) is False
    line = fw.formhp_target_graph_refusal(False)
    assert line is not None and line.startswith("FORMHP-GRAPH target runner EAGER (the vocabulary heads are sharded")
    # u's predicate is the one the model builds its heads by: same answer, no module probe
    from flliper.srt.formhp_heads import vocab_is_unsharded

    assert vocab_is_unsharded() is False


def test_a1_a_host_runtime_without_the_graph_runtime_is_never_captured(role_env):
    role_env("host")
    fw._HOST_RT = SimpleNamespace(graph=None)
    why = fw.formhp_host_graph_blocker(False)
    assert why is not None and "FALLBACK" in why
    assert fw.formhp_host_graph_wanted(False) is False and fw.formhp_target_graph_refusal(False) is not None
    fw._HOST_RT = SimpleNamespace(graph=object())
    assert fw.formhp_host_graph_blocker(False) is None


def test_a1_construct_asks_the_same_verdict_for_the_graph_door():
    src = inspect.getsource(fc.construct_for_model_runner)
    assert "fw.formhp_host_graph_blocker(False) is None" in src and "graph_enabled()" not in src


# --------------------------------------------------------------------------------------------------------------------------
# A2: a failing decode capture is a named fall-back
# --------------------------------------------------------------------------------------------------------------------------
class _Stub:
    """The attributes of ModelRunner that ``_init_decode_cuda_graph_formhp_guarded`` touches."""

    def __init__(self, host_graph, exc=None):
        self.formhp_host_graph = host_graph
        self.spec_solo_rank_local_graphs = host_graph
        self.eager_runner = object()
        self.decode_cuda_graph_runner = None
        self.graph_mem_usage = 7.0
        self.is_draft_worker = False
        self.exc = exc
        self.calls = 0

    def init_decode_cuda_graph(self):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        self.decode_cuda_graph_runner = "graph-runner"


def _guarded(stub):
    from flliper.srt.model_executor.model_runner import ModelRunner

    return ModelRunner._init_decode_cuda_graph_formhp_guarded(stub)


@pytest.mark.parametrize("exc", [
    gw.FormhpGraphCaptureRefused("host_tier", 3, "RuntimeError: sync inside the marlin call"),
    fw.FormhpGraphCaptureUnsupported("no decode capture size fits the Form B window: capture sizes [3] x 4 tokens"),
    RuntimeError("CUDA error: operation not permitted when stream is capturing"),
    Exception("Capture cuda graph failed: boom"),
])
def test_a2_a_failed_capture_falls_back_to_the_eager_runner_by_name(exc, caplog, role_env):
    role_env("host", cuda=False)
    state = SimpleNamespace(dry=True, clear=0)
    state.clear_dry = lambda: setattr(state, "clear", state.clear + 1)
    fw._HOST_RT = SimpleNamespace(graph=SimpleNamespace(dry_depth=2, state=state))
    stub = _Stub(True, exc)
    with caplog.at_level(logging.ERROR):
        _guarded(stub)  # does not raise
    assert stub.calls == 1
    assert stub.decode_cuda_graph_runner is stub.eager_runner
    assert stub.formhp_host_graph is False and stub.graph_mem_usage == 0
    assert stub.spec_solo_rank_local_graphs is True  # still rank-local: no runner-level barrier may start waiting for the eager peers
    assert fw._HOST_RT.graph.dry_depth == 0 and state.clear == 1  # the warm-up's dry sentinel does not leak into eager rounds
    assert fw._HOST_RT.graph.capture_failed.startswith(type(exc).__name__)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-GRAPH FALLBACK eager" in msg and type(exc).__name__ in msg and str(exc).splitlines()[0][:40] in msg


def test_a2_other_runners_and_successful_captures_are_untouched():
    ok = _Stub(True)
    _guarded(ok)
    assert ok.decode_cuda_graph_runner == "graph-runner" and ok.formhp_host_graph is True and ok.calls == 1
    plain = _Stub(False, RuntimeError("an ordinary capture failure of a non-Form-B runner"))
    with pytest.raises(RuntimeError, match="ordinary capture failure"):  # identity: every other runner keeps its behaviour
        _guarded(plain)


def test_a2_a_stream_still_capturing_after_the_failure_is_not_a_fallback(role_env):
    role_env("host")
    fw._HOST_RT = SimpleNamespace(graph=SimpleNamespace(dry_depth=0, state=SimpleNamespace(clear_dry=lambda: None)))
    exc = RuntimeError("capture invalidated")
    with mock.patch.object(torch.cuda, "is_available", lambda: True), \
            mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
        with pytest.raises(RuntimeError, match="capture invalidated"):
            _guarded(_Stub(True, exc))


def test_a2_after_the_fallback_the_runtime_serves_exact_windows_through_the_same_program(world, role_env):
    role_env("host", cuda=False)
    w = world()
    graph, be = new_graph(w)
    fw._HOST_RT = w.host
    # the capture of layer 0 fails inside the program (before anything is communicated): named refusal, cursor untouched
    graph._capturing = lambda: True
    real_classify = graph.window._classify

    def boom(layer, ids32):
        raise RuntimeError("a host sync inside the classify chain")

    graph.window._classify = boom
    h = kit.make_h(0, 0, 2)
    ids, wt = kit.make_route(0, 0, 2)
    with pytest.raises(gw.FormhpGraphCaptureRefused) as ei:
        graph.moe_forward(0, h, ids, wt)
    assert not w.world.fabric.puts and w.host.round_no == 0 and w.host.next_layer == 0
    # the runner's fallback
    line = fw.formhp_graph_capture_fallback(SimpleNamespace(is_draft_worker=False), ei.value)
    assert line.startswith("FORMHP-GRAPH FALLBACK eager") and "classify" in line and "(no graph replay)" in line
    assert graph.capture_failed and not graph.state.dry and graph.dry_depth == 0
    # then ordinary decode: the same device program, launched eagerly, exact vs the dense reference, rounds advance
    graph._capturing = lambda: False
    graph.window._classify = real_classify
    for rnd in range(3):
        run_round(w, graph, 2, rnd)
    assert graph.rounds_eager == 3 and w.host.round_no == 3 and graph.state.round_value() == 3


def test_a2_model_runner_seams_by_source_order():
    from flliper.srt.model_executor import model_runner as mr

    src = inspect.getsource(mr.ModelRunner.init_cuda_graphs)
    assert src.count("self._init_decode_cuda_graph_formhp_guarded()") == 2 and "self.init_decode_cuda_graph()" not in src
    assert "_formhp_prior_rank_local_graphs" not in src
    g = inspect.getsource(mr.ModelRunner._init_decode_cuda_graph_formhp_guarded)
    assert g.index('getattr(self, "formhp_host_graph", False)') < g.index("except Exception") < g.index("import formhp_graph_capture_fallback")


# --------------------------------------------------------------------------------------------------------------------------
# A3: a failing graph construction is a named fall-back
# --------------------------------------------------------------------------------------------------------------------------
class _Svc:
    def __init__(self):
        self.engine, self.stopped = "door-engine", 0

    def stop(self):
        self.stopped += 1


class _Host:
    def __init__(self, service):
        self.cpu_service, self.closed = service, 0

    def close(self):
        self.closed += 1
        if self.cpu_service is not None:
            self.cpu_service.stop()


def _drive(fail_at, caplog):
    made = {"svc": None, "hosts": []}

    def preflight():
        if fail_at == "kernels":
            raise wiring.fw.FormhpForwardError("nvcc not found")

    def build_service():
        if fail_at == "door":
            raise RuntimeError("door runtime create failed\nsecond line")
        made["svc"] = _Svc()
        return made["svc"]

    def make_host(engine, service):
        h = _Host(service)
        h.engine = engine
        made["hosts"].append(h)
        return h

    def attach(host, service):
        if fail_at == "attach":
            raise OSError("no device pointer for the BAR1 window")
        return "graph-runtime"

    with caplog.at_level(logging.ERROR):
        out = wiring.host_with_graph_or_eager(build_service=build_service, make_host=make_host, make_eager_engine=lambda: "eager-engine",
                                              attach=attach, preflight=preflight)
    return out, made


def test_a3_success_builds_the_graph_host_and_logs_nothing(caplog):
    (host, graph, why), made = _drive(None, caplog)
    assert graph == "graph-runtime" and why is None and host.engine == "door-engine" and host.cpu_service is made["svc"]
    assert not [r for r in caplog.records if "FALLBACK" in r.getMessage()]


@pytest.mark.parametrize("stage,cause", [("kernels", "nvcc not found"), ("door", "door runtime create failed"),
                                         ("attach", "no device pointer for the BAR1 window")])
def test_a3_every_graph_only_stage_falls_back_by_name(stage, cause, caplog):
    (host, graph, why), made = _drive(stage, caplog)
    assert graph is None and f"stage {stage}" in why and cause in why and "second line" not in why
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-GRAPH FALLBACK eager (construction)" in msg and f"stage {stage}" in msg and cause in msg
    assert host.engine == "eager-engine" and host.cpu_service is None  # the Python-mailbox door, not the C++ one
    if stage in ("door", "kernels"):
        assert [h.engine for h in made["hosts"]] == ["eager-engine"]
    else:  # attach failed after a graph host existed: it and its door were closed before the eager host was built
        assert [h.engine for h in made["hosts"]] == ["door-engine", "eager-engine"]
        assert made["hosts"][0].closed == 1 and made["svc"].stopped == 1


def test_a3_construct_rank_routes_the_host_through_the_fallback_seam():
    src = inspect.getsource(fc.construct_rank)
    assert "host_with_graph_or_eager(" in src and "make_eager_engine=lambda: Avx2CpuEngine(cpu_arenas)" in src
    assert wiring.FALLBACK_TAG == "FORMHP-GRAPH FALLBACK eager"


def test_a3_the_preflight_names_a_missing_toolchain_before_any_door_exists():
    from flliper.srt.layers.moe.formhp_transport import FormhpTransportUnavailable

    def loader():
        raise FormhpTransportUnavailable("the captured Form B window needs nvcc to build libformhp_graph_kernels.so; nvcc not found")

    with pytest.raises(FormhpTransportUnavailable, match="nvcc not found"):
        wiring.preflight_graph_kernels(loader)
    assert wiring.preflight_graph_kernels(lambda: "lib") == "lib"


# --------------------------------------------------------------------------------------------------------------------------
# A4: peer detach x captured window
# --------------------------------------------------------------------------------------------------------------------------
def test_a4_detached_peers_serve_the_graph_windows_exact_without_any_collective(detached_world):  # noqa: F811
    w = detached_world()
    graph, _be = new_graph(w)
    with fw.CollectiveTrace(forbid=True).active():
        for rnd in range(3):  # eager rounds of the device program (what a batch no graph covers runs)
            run_round(w, graph, 2, rnd)
        # a replay's hooks around it: device round counter, lagged drain, cursor -- no collective, no board call that blocks
        graph.before_replay()
        graph.after_replay()
    assert w.world.peers[1].rounds_served == 3 == w.world.peers[2].rounds_served
    assert w.boards[0].state(1) == d.STATE_SERVING == w.boards[0].state(2)


def test_a4_a_dead_peer_is_named_before_a_replay_and_before_an_eager_round(detached_world):  # noqa: F811
    w = detached_world()
    graph, _be = new_graph(w)
    run_round(w, graph, 2, 0)
    w.monitor.failures[2] = "pid 4242 is gone (killed/OOM/...)"
    with pytest.raises(FormhpPeerGone, match=r"rank 2 is gone \(pid 4242 is gone") as ei:
        graph.before_replay()
    assert isinstance(ei.value, gw.FormhpGraphPeerGone) and ei.value.counterparty == 2 and graph.errors
    assert "before a replay" in str(ei.value)
    h = kit.make_h(1, 0, 2)
    ids, wt = kit.make_route(1, 0, 2)
    with pytest.raises(FormhpPeerGone, match="before an eager round"):
        graph.moe_forward(0, h, ids, wt, shared_out=kit.shared_out(w.W, h))
    assert w.host.next_layer == 0, "nothing was launched into the dead peer"


def _abort_word(reason_name: str, who: int, seq: int = 7) -> int:
    reason = {v: k for k, v in door.ABORT_REASON_NAMES.items()}[reason_name]
    return (reason << 56) | (who << 48) | seq


@pytest.mark.parametrize("seat,rank", [(0, 1), (1, 2)])
def test_a4_a_device_deadline_on_a_dead_peer_is_named_by_the_board(detached_world, seat, rank):  # noqa: F811
    w = detached_world()
    graph, _be = new_graph(w)
    word = _abort_word("deadline_done", door.C["FORMHP_PARTICIPANT_PEER0"] + seat)
    graph.state.d_state[gw.ST_ABORT].fill_(word)
    graph.stats.snapshot_async()
    # peers alive -> the device word is reported as before (a deadline against a LIVE peer is a real, unexplained abort)
    with pytest.raises(gw.FormhpGraphWindowAborted, match="deadline_done"):
        graph.drain(force=True)
    # the board says that peer is gone -> the same abort is a FormhpPeerGone naming it
    graph.state.d_state[gw.ST_ABORT].fill_(word)
    graph.stats.snapshot_async()
    w.monitor.failures[rank] = "heartbeat silent for 6.1 s"
    with pytest.raises(FormhpPeerGone, match=rf"rank {rank} is gone \(heartbeat silent for 6.1 s\)") as ei:
        graph.drain(force=True)
    assert "device abort" in str(ei.value) and "deadline_done" in str(ei.value)


def test_a4_the_door_participant_is_not_blamed_on_a_peer(detached_world):  # noqa: F811
    w = detached_world()
    graph, _be = new_graph(w)
    w.monitor.failures[1] = "pid 1 is gone"
    graph.state.d_state[gw.ST_ABORT].fill_(_abort_word("deadline_done", 0))  # participant 0 = the door
    graph.stats.snapshot_async()
    with pytest.raises(gw.FormhpGraphWindowAborted):
        graph.drain(force=True)


def test_a4_without_a_board_the_liveness_hooks_are_inert(world):
    w = world()
    graph, _be = new_graph(w)
    assert w.host.exchange.liveness is None
    graph.check_peers_alive("before a replay")  # no board: scheduler-rank peers, the device deadline alone (pre-detach behaviour)
    assert graph._abort_names_a_dead_peer(_abort_word("deadline_done", 2)) is None
    run_round(w, graph, 2, 0)


# --------------------------------------------------------------------------------------------------------------------------
# A5: one construction, the gate lists the modules
# --------------------------------------------------------------------------------------------------------------------------
def test_a5_the_early_construction_and_the_detach_seam_construct_once():
    from flliper.srt.model_executor.model_runner import ModelRunner

    calls = []
    stub = SimpleNamespace()
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1"}), \
            mock.patch.object(fc, "construct_for_model_runner", lambda mr: calls.append(mr)):
        ModelRunner._run_formhp_construct(stub)  # init_cuda_graphs (v: the host captures, every target rank constructs here)
        ModelRunner._run_formhp_construct(stub)  # formhp_detach.detach_after_scheduler_init (t)
        ModelRunner._run_formhp_construct(stub)  # the first forward
    assert calls == [stub]


def test_a5_construction_order_across_init_and_detach_seams():
    from flliper.srt.model_executor import model_runner as mr

    init = inspect.getsource(mr.ModelRunner.init_cuda_graphs)
    assert init.index("self._run_formhp_construct()") < init.index("self._init_decode_cuda_graph_formhp_guarded()")
    detach = inspect.getsource(d.detach_after_scheduler_init)
    assert "mr._run_formhp_construct()" in detach and "the first forward's _run_formhp_construct is then a no-op" in detach
    with open(os.path.join(REPO, "python", "flliper", "srt", "managers", "scheduler.py"), encoding="utf-8") as fh:
        text = fh.read()
    run = text[text.index("def run_scheduler_process("):]
    assert run.index("detach_after_scheduler_init(scheduler)") < run.index("pipe_writer.send(scheduler.get_init_info())")


def test_a5_the_launcher_runtime_gate_lists_the_graph_modules():
    from flliper.srt.pdflip import formhp_launch as fl

    mods = [m for m, _ in fl.RUNTIME_MODULES]
    for m in ("flliper.srt.formhp_graph_window", "flliper.srt.formhp_graph_wiring", "flliper.srt.layers.moe.formhp_graph_ops"):
        assert m in mods
        import importlib.util

        assert importlib.util.find_spec(m) is not None, m
    assert fl.runtime_gaps() == [] or all("graph" not in g for g in fl.runtime_gaps())


# --------------------------------------------------------------------------------------------------------------------------
# A6: default ON in the register and in the group env (new features on)
# --------------------------------------------------------------------------------------------------------------------------
def test_a6_default_on_in_environ_and_in_group_d_env_and_the_launch_line():
    import shlex
    from types import SimpleNamespace

    from flliper.srt.environ import envs
    from flliper.srt.pdflip import formhp_launch as fl

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("FLLIPER_FORMHP_GRAPH", None)
        assert gw.graph_enabled() is True and envs.FLLIPER_FORMHP_GRAPH.get() is True
    assert fl.FORMHP_ENV_DEFAULTS["FLLIPER_FORMHP_GRAPH"] == "1"
    words = shlex.join(fl.drafter_words(fl.FormHpOptions()))
    base = dict(formhp=True, teardown=False, extra_d=words, dual_layout=False, dual_share=False,
                formhp_drafter="dflash2", formhp_dense_quant="fp8", formhp_head_quant="fp8", formhp_kld_report="on",
                formhp_heat_prior="", model_path="")

    def run(env_d):
        ns = SimpleNamespace(**base, env_d=env_d)
        try:
            return ns, fl.apply_formhp(ns, ["--formhp"], {})
        except AttributeError as exc:  # the parsed namespace of this tree has more fields
            pytest.skip(f"namespace field missing for apply_formhp: {exc}")

    ns, line = run("")
    assert "host_graph=on" in line and fl.parse_env_spec(ns.env_d)["FLLIPER_FORMHP_GRAPH"] == "1"
    ns2, line2 = run("FLLIPER_FORMHP_GRAPH=0")  # an explicit --env-d wins (the A/B switch)
    assert "host_graph=off" in line2 and fl.parse_env_spec(ns2.env_d)["FLLIPER_FORMHP_GRAPH"] == "0"


# --------------------------------------------------------------------------------------------------------------------------
# A7: cudaHostRegister idempotent and error-clean (GPU smoke 26.10.: cudaErrorHostMemoryAlreadyRegistered surfaced in torch.zeros)
# --------------------------------------------------------------------------------------------------------------------------
class _FakeCudart:
    def __init__(self, register_codes=(0,), unregister_code=0):
        self.codes = list(register_codes)
        self.unregister_code = unregister_code
        self.calls = []

    def cudaHostRegister(self, ptr, n, flags):
        self.calls.append(("register", ptr, n, flags))
        return SimpleNamespace(value=self.codes.pop(0) if self.codes else 0)

    def cudaHostUnregister(self, ptr):
        self.calls.append(("unregister", ptr))
        return SimpleNamespace(value=self.unregister_code)


@pytest.fixture
def clean_registry():
    from flliper.srt.layers.moe import formhp_transport as T

    saved = dict(T._REGISTERED)
    T._REGISTERED.clear()
    yield T
    T._REGISTERED.clear()
    T._REGISTERED.update(saved)


def test_a7_a_range_is_registered_once_and_reused(clean_registry):
    T = clean_registry
    rt, drained = _FakeCudart(), []
    assert T.register_host_range(0x1000, 4096, cudart=rt, drain=lambda: drained.append(1)) is True
    assert T.register_host_range(0x1000, 4096, cudart=rt, drain=lambda: drained.append(1)) is True  # second world: no second cuda call
    assert rt.calls == [("register", 0x1000, 4096, 3)] and drained == []


def test_a7_a_stale_registration_at_the_same_address_is_replaced(clean_registry):
    T = clean_registry
    rt, drained = _FakeCudart(register_codes=(T.CUDA_ERR_HOST_MEMORY_ALREADY_REGISTERED, 0)), []
    assert T.register_host_range(0x2000, 8192, cudart=rt, drain=lambda: drained.append(1)) is True
    assert [c[0] for c in rt.calls] == ["register", "unregister", "register"]
    assert drained == [1], "the 712 left by the first call is consumed before anything else runs"
    assert T._REGISTERED[0x2000] == 8192


def test_a7_unrecoverable_failures_leave_the_range_unpinned_and_the_error_consumed(clean_registry):
    T = clean_registry
    for rt in (_FakeCudart(register_codes=(T.CUDA_ERR_HOST_MEMORY_ALREADY_REGISTERED,), unregister_code=1),  # cannot replace
               _FakeCudart(register_codes=(2,)),  # out of memory etc.
               type("Raising", (), {"cudaHostRegister": staticmethod(lambda *a: (_ for _ in ()).throw(RuntimeError("no cudart")))})()):
        drained = []
        assert T.register_host_range(0x3000, 4096, cudart=rt, drain=lambda: drained.append(1)) is False
        assert drained, "a failed register must not leave its code as the last error for the next torch call"
        assert 0x3000 not in T._REGISTERED


def test_a7_unregister_is_idempotent_and_only_for_own_ranges(clean_registry):
    T = clean_registry
    rt = _FakeCudart()
    T.unregister_host_range(0x4000, cudart=rt)  # never registered here: no call
    assert rt.calls == []
    assert T.register_host_range(0x4000, 4096, cudart=rt)
    T.unregister_host_range(0x4000, cudart=rt)
    T.unregister_host_range(0x4000, cudart=rt)
    assert [c[0] for c in rt.calls] == ["register", "unregister"] and 0x4000 not in T._REGISTERED
    # re-registering after the unregister is a real call again (the next world of the process)
    assert T.register_host_range(0x4000, 4096, cudart=rt) and [c[0] for c in rt.calls][-1] == "register"


def test_a7_transport_and_smoke_use_the_helper_and_the_eager_world_unregisters():
    from flliper.srt.layers.moe import formhp_transport as T

    assert "register_host_range(tensor.data_ptr(), layout.total)" in inspect.getsource(T.open_shared_windows)
    assert "unregister_host_range(" in inspect.getsource(T.SharedWindows.close)
    with open(os.path.join(REPO, "scripts", "formhp", "formhp_graph_smoke.py"), encoding="utf-8") as fh:
        smoke = fh.read()
    assert "register_host_range(tensor.data_ptr(), lay.total)" in smoke and "self.windows.close()" in smoke
    assert "cudart().cudaHostRegister" not in smoke
    # the production path (one world per process) is unchanged: pinned stays False without CUDA, True only when the register took
    sw = T.SharedWindows(None, torch.zeros(8, dtype=torch.uint8), False, "x")
    sw.close()
    assert sw.pinned is False


# --------------------------------------------------------------------------------------------------------------------------
# A8: the launch contract (GPU smoke 26.10.: formhp_xchg_launch_put returned cudaErrorInvalidValue at layer 0)
# --------------------------------------------------------------------------------------------------------------------------
def _smoke_geometry(rows=4):
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    base = dict(host_rank=0, peers=(1, 2), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=max(rows, 8),
                prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=48, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def test_a8_every_payload_slot_starts_16_byte_aligned_in_every_geometry():
    """Root cause: host_flag_bytes was 24 at buffer_depth 2, so the partial slots sat at 24 and 327736 (== 8 mod 16) and the kernels'
    16 B loads / stores (and check_xep) refused them. The flag block is padded to 16 B now."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
    from flliper.srt import formhp_construct as fcm

    geos = [_smoke_geometry(4), _smoke_geometry(8)]
    for depth in (1, 2, 3, 4):
        for sub in (8, 16, 2048):
            base = dict(host_rank=0, peers=(1, 2), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                        prefill_sub_chunk_rows=sub, buffer_depth=depth, layers_per_round=48, window_bytes=1)
            probe = FormhpExchangeGeometry(**base)
            base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
            geos.append(FormhpExchangeGeometry(**base))
    for g in geos:
        assert g.host_flag_bytes % 16 == 0 and g.peer_flag_bytes % 16 == 0
        for seat in range(2):
            for slot in range(g.buffer_depth):
                assert g.host_part_slot(seat, slot) % 16 == 0, (g.buffer_depth, seat, slot)
        for slot in range(g.buffer_depth):
            assert g.peer_req_slot(slot) % 16 == 0
        # the flags stay inside the (padded) flag block and word aligned; nothing overlaps
        assert max(g.host_part_arrive_flag(1, g.buffer_depth - 1), g.host_req_consumed_flag(g.buffer_depth - 1)) + 4 <= g.host_flag_bytes
        assert max(g.peer_part_consumed_flag(g.buffer_depth - 1), g.peer_req_arrive_flag(g.buffer_depth - 1)) + 4 <= g.peer_flag_bytes
    # the production construction geometry (formhp_construct.EXCHANGE_KW) as well
    tiny = fcm.EXCHANGE_KW
    assert tiny["max_decode_rows"] == 8


def test_a8_the_endpoint_of_the_smoke_and_production_geometry_passes_the_python_twin_of_check_xep():
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    for rows in (4, 8):
        g = _smoke_geometry(rows)
        ep = ops.XchgEndpointC()
        ep.peer_win[0], ep.peer_win[1] = 0x7F0000200000, 0x7F0000400000
        ep.host_win, ep.d_state = 0x7F0000000000, 0x7F1000000000
        ep.layers_per_round, ep.max_uses_per_window = g.layers_per_round, g.max_uses_per_window
        ep.peer_req_flag_off, ep.peer_req_slot_off, ep.peer_consumed_flag_off = g.peer_req_arrive_flag(0), g.peer_req_slot(0), g.peer_part_consumed_flag(0)
        for seat in range(2):
            ep.host_part_flag_off[seat], ep.host_part_slot_off[seat] = g.host_part_arrive_flag(seat, 0), g.host_part_slot(seat, 0)
        ep.hidden, ep.topk, ep.part_bytes = g.hidden_size, g.top_k, 4  # part_bytes: formhp-peerrtt-1026 G (was pad_)
        assert ops.xchg_endpoint_violation(ep) is None, ops.xchg_endpoint_violation(ep)
        # the old 24-byte flag block is exactly what the twin names
        ep.host_part_slot_off[0], ep.host_part_slot_off[1] = 24, 327736
        code, msg = ops.xchg_endpoint_violation(ep)
        assert code == 1004 and "SLOT_OFF_ALIGN" in msg and "327736" in msg and "pads its flag block" in msg


def test_a8_the_twin_names_every_check_in_the_order_of_the_cuda_source():
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    def good():
        ep = ops.XchgEndpointC()
        ep.peer_win[0], ep.peer_win[1], ep.host_win, ep.d_state = 0x1000, 0x2000, 0x3000, 0x4000
        ep.layers_per_round, ep.max_uses_per_window, ep.hidden, ep.topk = 48, 64, 2560, 10
        ep.peer_req_slot_off, ep.host_part_slot_off[0], ep.host_part_slot_off[1] = 16, 32, 64
        ep.part_bytes = 4  # formhp-peerrtt-1026 G
        return ep

    assert ops.xchg_endpoint_violation(good()) is None
    cases = [(1001, lambda e: setattr(e, "d_state", 0)), (1002, lambda e: setattr(e, "layers_per_round", 0)),
             (1003, lambda e: setattr(e, "hidden", 2561)), (1004, lambda e: e.host_part_slot_off.__setitem__(1, 40)),
             (1005, lambda e: e.peer_win.__setitem__(0, 0x1008)), (1006, lambda e: setattr(e, "peer_consumed_flag_off", 6)),
             (1007, lambda e: setattr(e, "part_bytes", 3))]
    for code, mut in cases:
        e = good()
        mut(e)
        assert ops.xchg_endpoint_violation(e)[0] == code, code


def test_a8_the_python_table_and_the_cuda_enum_agree_both_ways():
    import re

    from flliper.srt.layers.moe import formhp_graph_ops as ops

    with open(os.path.join(REPO, "python", "flliper", "srt", "layers", "moe", "formhp_csrc", "formhp_xchg_kernels.cu"), encoding="utf-8") as fh:
        src = fh.read()
    enum = {int(v): n for n, v in re.findall(r"FORMHP_XC_([A-Z_]+)\s*=\s*(\d+)", src)}
    assert set(enum) == set(ops.XCHG_CONTRACT_NAMES)
    for code, name in enum.items():
        assert ops.XCHG_CONTRACT_NAMES[code].startswith(name + ":"), (code, name)
    # every launcher return path of the contract uses a named code, never a bare cudaErrorInvalidValue
    body = src[src.index("static cudaError_t check_xep"):src.index("#endif  // FORMHP_HOST_SIM")]
    assert "cudaErrorInvalidValue" not in body


class _RcLib:
    def __init__(self, rc):
        self.rc = rc

    def __getattr__(self, name):
        return (lambda *a: self.rc) if name.startswith("formhp_") else (_ for _ in ()).throw(AttributeError(name))


def _backend(rc):
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    be = ops.CudaGraphBackend.__new__(ops.CudaGraphBackend)
    be.lib, be.stream_fn, be.xchg_ep, be.door_ep, be.launches = _RcLib(rc), (lambda: 0), None, None, 0
    be.hidden, be.max_rows, be.copy_threads, be.copy_unroll, be.xchg_unroll = 2560, 8, 256, 2, 2
    return be


def test_a8_a_refused_launch_names_the_check_and_prints_the_argument_tuple():
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    h, ids, w = torch.zeros(4, 16, dtype=torch.bfloat16), torch.zeros(4, 3, dtype=torch.int32), torch.zeros(4, 3)
    with pytest.raises(ops.GraphLaunchError) as ei:
        _backend(1004).put_request(0, h, ids, w)
    m = str(ei.value)
    assert "formhp_xchg_launch_put (layer 0) returned 1004" in m and "SLOT_OFF_ALIGN" in m and "n_rows=4" in m and "h_ptr=0x" in m and "topk=3" in m
    with pytest.raises(ops.GraphLaunchError) as ei:  # a bare 1 is the launch itself or a stale error, and says so
        _backend(1).put_request(0, h, ids, w)
    assert "cudaErrorInvalidValue" in str(ei.value) and "pending error of an earlier call" in str(ei.value)
    _backend(0).put_request(0, h, ids, w)  # success is silent
    with pytest.raises(ops.GraphLaunchError, match="TOTAL_ALIGN.*total_ptr=0x"):
        _backend(1013).collect_peers(3, torch.zeros(4, 16))


def test_a8_register_uses_portable_and_mapped():
    from flliper.srt.layers.moe import formhp_transport as T

    assert T.HOST_REGISTER_FLAGS == 3
    rt = _FakeCudart()
    T._REGISTERED.pop(0x5000, None)
    try:
        assert T.register_host_range(0x5000, 4096, cudart=rt, drain=lambda: None)
        assert rt.calls[0] == ("register", 0x5000, 4096, 3)
    finally:
        T._REGISTERED.pop(0x5000, None)
