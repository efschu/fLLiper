"""cxx-dauerschleife-1105 S2b part (1): the DFlash verify start recorded once per key, its PREP self-tested on later rounds WITHOUT a
second verify replay (the Form B verify is a protocol round of the 3080 peers). CPU: host-simulated engine, a recorder stand-in (the
real one needs CUDA capture) whose ops are the real engine's; the comparison, the put-back and the key handling are the real ones.

Pinned here:
  * record -> two check rounds -> PASS; the verify (the nested graph op) is NEVER run by the engine in a check; Python's replay runs
    exactly once per round;
  * a prep that baked a record-time value (the cross-round case): check FAIL named with the buffer, the Python bytes are put back
    BEFORE the replay (the replay reads Python's inputs), the key dies, other keys are untouched;
  * named refusals (grammar / logprob / sampling / ple_stage / adaptk / eager), recording failures (no nested verify graph, an
    exception inside, per-round words) cost only the key;
  * the source wiring: the runner skips the window host halves and the post-replay hook while recording and calls the check hook after
    load_batch; the worker records after its own verify launch with the GPU-only overrides.
"""

from __future__ import annotations

import inspect
import logging
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_df_full as dff  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_record as rrec  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=15, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


@pytest.fixture(scope="module")
def L():
    return rl.lib()


class FakeRec:
    """Recorder stand-in: the stretch adds engine ops through ``active()`` instead of being captured."""

    def __init__(self, name, round_no, ring, **_k):
        self.name, self.prog, self.words, self.keep = name, rl.Program(), [], []

    def __enter__(self):
        rrec._TLS.rec = self
        return self

    def __exit__(self, *exc):
        rrec._TLS.rec = None
        return False

    def program(self):
        p = rl.Program(keep=[self.keep])
        for op in self.prog.ops:
            p.add(op)
        return p

    def describe(self):
        return f"{self.name}: {len(self.prog.ops)} ops"

    def undo_host_sets(self):
        pass


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(rrec, "Recorder", FakeRec)
    from flliper.srt.speculative import formhp_record_reads as rrd

    class NoFence:
        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

    monkeypatch.setattr(rrd, "HostInputFence", NoFence)
    monkeypatch.setattr(dff, "_SNAP_DEVICE", "cpu")
    dff._PENDING.clear()
    yield
    dff._PENDING.clear()


class World:
    def __init__(self, L, baked=False, words=False, nested=True, raise_in=False):
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=8, L=L, spin_timeout_ns=int(5e9))
        self.runner = types.SimpleNamespace(
            buffers=types.SimpleNamespace(input_ids=torch.zeros(4, dtype=torch.int64), positions=torch.zeros(4, dtype=torch.int64)),
            attn_backend=types.SimpleNamespace(meta=torch.zeros(2, dtype=torch.int32)))
        self.batch = types.SimpleNamespace(seq_lens=torch.tensor([10, 20]), req_pool_indices=torch.tensor([0, 1]), has_grammar=False,
                                           return_logprob=False, seq_lens_cpu=[10, 20])
        self.reads = []
        self.engine_verify_runs = 0
        self.baked, self.words, self.nested, self.raise_in = baked, words, nested, raise_in
        self.stage = dff.DfFull(types.SimpleNamespace(), lambda: self.eng)
        self.stage.warmup = 1

    def prep_from(self, seq_lens, rpi):
        b = self.runner.buffers
        b.input_ids.copy_(torch.arange(4) + int(seq_lens.sum()))
        b.positions.copy_(torch.tensor([int(seq_lens[0]), int(seq_lens[0]) + 1, int(seq_lens[1]), int(seq_lens[1]) + 1]))
        self.runner.attn_backend.meta.copy_((seq_lens + rpi).to(torch.int32))

    def record_fn(self):
        rec = rrec.active()
        if self.raise_in:
            raise RuntimeError("host read inside the recording")
        if self.words:
            rec.words.append(types.SimpleNamespace(name="epoch:3"))
        sl, rpi = self.batch.seq_lens, self.batch.req_pool_indices  # the STATICS while recording
        assert self.batch.seq_lens_cpu is None  # the GPU-only override reached the stretch
        if self.baked:
            frozen = (sl.clone(), rpi.clone())
            fn = lambda: self.prep_from(*frozen)  # noqa: E731 -- a record-time value baked in
        else:
            fn = lambda: self.prep_from(sl, rpi)  # noqa: E731
        rec.prog.add(rl.Op(rl.OP_GRAPH, a=self.drv.register(fn), name="seg0"))
        if self.nested:
            def verify():
                self.engine_verify_runs += 1
            rec.prog.add(rl.Op(rl.OP_GRAPH, a=self.drv.register(verify), name="graph.verify"))

    def round(self, k, key=("bs2",)):
        self.batch.seq_lens = torch.tensor([10 + 3 * k, 20 + 2 * k])  # a new tensor every round (FutureMap)
        self.prep_from(self.batch.seq_lens, self.batch.req_pool_indices)  # Python's load_batch
        st = dff.active_for(self.runner)
        if st is not None:
            st.after_load(self.runner, self.batch)
        b = self.runner.buffers
        self.reads.append((b.input_ids.clone(), b.positions.clone(), self.runner.attn_backend.meta.clone()))  # Python's replay (once)
        self.stage.after_verify(key, self.batch, self.runner, self.record_fn, 0,
                                overrides=[(self.batch, "seq_lens_cpu", None)])

    def expected(self, k):
        sl = torch.tensor([10 + 3 * k, 20 + 2 * k])
        return torch.arange(4) + int(sl.sum())

    def close(self):
        self.eng.close()


def test_record_then_two_checks_pass_and_the_verify_never_runs_twice(L, caplog):
    caplog.set_level(logging.INFO)
    w = World(L)
    try:
        for k in range(5):
            w.round(k)
        e = w.stage.entries[("bs2",)]
        assert e.state == "pass" and e.passes == 2, (e.state, e.dead)
        assert w.engine_verify_runs == 0  # the engine ran the PREP program only
        assert len(w.reads) == 5 and all(torch.equal(r[0], w.expected(k)) for k, r in enumerate(w.reads))
        prep, verify, keep, statics = w.stage.parts(("bs2",))
        assert [op.name for op in prep] == ["seg0"] and [op.name for op in verify] == ["graph.verify"]
        assert w.batch.seq_lens_cpu == [10, 20]  # overrides put back
        assert any("stage=full SELFTEST PASS" in m for m in caplog.messages)
        assert not dff._PENDING
    finally:
        w.close()


def test_a_baked_record_time_value_fails_the_check_and_python_bytes_are_put_back_before_the_replay(L, caplog):
    caplog.set_level(logging.INFO)
    w = World(L, baked=True)
    try:
        for k in range(4):
            w.round(k)
        e = w.stage.entries[("bs2",)]
        assert e.state == "dead" and "check FAIL" in e.dead and any(n in e.dead for n in ("buffers.input_ids", "buffers.positions", "attn.meta")), e.dead
        assert all(torch.equal(r[0], w.expected(k)) for k, r in enumerate(w.reads))  # every replay read Python's inputs
        assert w.stage.parts(("bs2",)) is None and w.engine_verify_runs == 0
        assert any("stage=full SELFTEST FAIL" in m for m in caplog.messages)
        w.round(4, key=("bs3",))
        w.round(5, key=("bs3",))
        assert w.stage.entries[("bs3",)].state == "checking"  # another key records on its own
    finally:
        w.close()


@pytest.mark.parametrize("kw,why", [({"nested": False}, "no_verify_graph"), ({"raise_in": True}, "record: RuntimeError"),
                                    ({"words": True}, "per-round words")])
def test_recording_failures_cost_only_the_key(L, kw, why):
    w = World(L, **kw)
    try:
        for k in range(3):
            w.round(k)
        e = w.stage.entries[("bs2",)]
        assert e.state == "dead" and why in e.dead, e.dead
        assert all(torch.equal(r[0], w.expected(k)) for k, r in enumerate(w.reads))
    finally:
        w.close()


def test_named_refusals(L, caplog):
    caplog.set_level(logging.INFO)
    st = dff.DfFull(types.SimpleNamespace(), lambda: None)
    b = types.SimpleNamespace(has_grammar=False, return_logprob=False)
    assert st.refusal(b) is None
    assert st.refusal(types.SimpleNamespace(has_grammar=True)) == "grammar"
    assert st.refusal(types.SimpleNamespace(has_grammar=False, return_logprob=True)) == "logprob"
    # S2b (§3d): sampling without logits adjustments, the autonomous PLE stage and a narrowed adaptive-K window are the boot profile's
    # normal case -- no refusal; only host-driven adjustments (penalties ...) and a host-staged PLE round are
    assert st.refusal(b, adjust_noop=False) == "sampling_adjust"
    assert st.refusal(b, ple_stage=object()) == "ple_host"
    assert st.refusal(b, ple_stage=types.SimpleNamespace(autonomous=True)) is None
    assert st.refusal(b, ak_widths=[3, 8]) is None
    assert st.refusal(b, can_graph=False) == "eager"
    for by in ("grammar", "logprob", "sampling_adjust", "ple_host", "eager"):
        assert any(f"stage=full OFF by={by}" in m for m in caplog.messages), by


def test_source_wiring_runner_and_worker():
    from flliper.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    src = inspect.getsource(DecodeCudaGraphRunner.execute)
    i_load = src.index("self.load_batch(forward_batch, pp_proxy_tensors)")
    i_skip = src.index("if _cxx_rec is not None:\n                _formhp_graph = None")
    i_chk = src.index("_dff.after_load(self, forward_batch)")
    i_rep = src.index("output = self.backend.replay(")
    assert i_load < i_skip < i_chk < i_rep
    assert "if _cxx_rec is None:\n                post_replay_hook.fire(self.model_runner)" in src
    wsrc = inspect.getsource(DFlashWorkerV2.forward_batch_generation)
    i_launch = wsrc.index("target_out = self.target_worker.forward_batch_generation(")
    i_rec = wsrc.index("_dff.after_verify(")
    i_tail = wsrc.index("def _round_tail(")
    assert i_launch < i_rec < i_tail
    assert '(batch, "seq_lens_cpu", None)' in wsrc and '(draft_input, "nxt_kv_lens_cpu", None)' in wsrc


# ---------------------------------------------------------------------------------------------------------------------------------
# §14c (230da: "record: RecordDeferred: capture gate busy" killed prep:bs2 -> CXXWARM BOOT FAIL): a busy capture gate DEFERS the
# prep recording (the key stays warm and records on a later round), within a budget; the gate names the call in flight
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_busy_capture_gate_defers_the_prep_recording_and_the_next_round_passes(L, monkeypatch, caplog):
    import threading

    from flliper.srt import formhp_capture_gate as cg

    caplog.set_level(logging.INFO)
    gate = cg.CaptureGate() if hasattr(cg, "CaptureGate") else cg.CAPTURE_GATE
    monkeypatch.setattr(cg, "CAPTURE_GATE", gate)
    msgs = []

    def enter(self):  # the real recorder's gate step (formhp_round_record.Recorder._take_capture_gate) before the capture
        try:
            gate.acquire_writer(timeout_s=0.1)
        except cg.GateBusy as exc:
            msgs.append(str(exc))
            raise rrec.RecordDeferred(f"capture gate busy: {exc}") from exc
        rrec._TLS.rec = self
        return self

    def exit_(self, *exc):
        rrec._TLS.rec = None
        gate.release_writer()
        return False

    monkeypatch.setattr(FakeRec, "__enter__", enter)
    monkeypatch.setattr(FakeRec, "__exit__", exit_)
    hold, done = threading.Event(), threading.Event()

    def side_job():  # a side thread's capture-unsafe call (cudaHostRegister of the reserve pin) in flight across the recording round
        with gate.foreign("cudaHostRegister"):
            hold.set()
            done.wait(10.0)

    th = threading.Thread(target=side_job, name="formhp-reserve-pin", daemon=True)
    th.start()
    assert hold.wait(5.0)
    w = World(L)
    try:
        w.round(0)
        w.round(1)  # past the warm-up: the recording round -- the gate is busy
        e = w.stage.entries[("bs2",)]
        assert e.state == "warm" and e.defers == 1, (e.state, e.dead)
        assert msgs and "cudaHostRegister@formhp-reserve-pin" in msgs[0], msgs
        assert any("stage=full DEFERRED" in m for m in caplog.messages)
        done.set()
        th.join(5.0)
        for k in range(2, 6):
            w.round(k)
        assert e.state == "pass" and e.passes == 2, (e.state, e.dead)
        assert all(torch.equal(r[0], w.expected(k)) for k, r in enumerate(w.reads))
    finally:
        done.set()
        w.close()


def test_deferred_prep_recordings_are_bounded(L, monkeypatch):
    def enter(self):
        raise rrec.RecordDeferred("capture gate busy: capture gate: 1 foreign CUDA call(s) still in flight after 0.1 s")

    monkeypatch.setattr(FakeRec, "__enter__", enter)
    monkeypatch.setattr(dff, "MAX_DEFERS", 3)
    w = World(L)
    try:
        for k in range(1 + 3):
            w.round(k)
        e = w.stage.entries[("bs2",)]
        assert e.state == "warm" and e.defers == 3
        w.round(4)
        assert e.state == "dead" and "locked: 3 deferred recordings" in e.dead, e.dead
    finally:
        w.close()


def test_an_invalidated_prep_capture_gets_one_retry(L, monkeypatch):
    """§15 (230dc prep:bs1: CUresult 901 'previous error during capture' right behind the first-use Triton module loads): one
    retry on a later round, then dead as before."""
    w = World(L)
    calls = {"n": 0}
    real = w.record_fn

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("FORMHP-WINDOW-CPP copies: fwl_copies: input D2D: CUresult 901 (operation failed due to a previous error during capture)")
        return real()

    w.record_fn = flaky
    try:
        for k in range(2):
            w.round(k)
        e = w.stage.entries[("bs2",)]
        assert e.state == "warm" and e.retried, (e.state, e.dead)
        for k in range(2, 6):
            w.round(k)
        assert e.state == "pass", (e.state, e.dead)
    finally:
        w.close()
    w2 = World(L)

    def bad():
        raise RuntimeError("CUresult 901 (operation failed due to a previous error during capture)")

    w2.record_fn = bad
    try:
        for k in range(4):
            w2.round(k)
        e2 = w2.stage.entries[("bs2",)]
        assert e2.state == "dead" and "previous error during capture" in e2.dead
    finally:
        w2.close()
