# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc1b-ts-1029: two forwards at once in the Form B host process (stage 1b-T of PD-GLEICHZEITIG-ENTWURF-1029 s.4).

CPU tests (no card): the ForwardFlags plain-slot overlay (two threads write ``is_extend_in_batch`` at the same time and each reads
only its own; byte-identical outside a side scope; torch.compile fullgraph still traces after the overlay was armed), the pfgraph
live-PLE context variable, ``run_in_side_thread`` / ``side_context`` (context variables incl. the MoE phase carried over, the side
lane, the forward context and ``model_runner.attn_backend`` overridden for thread B only, while thread A reads its own), the
backend factory (a separate float workspace through the REAL ``RuntimeContext.get_buffer``, refused when the lanes are collapsed;
the #50 zeroing registry of the real flashinfer module keeps the side bucket apart), the side wavefront child set, the named
refusal of the draft mapper's rebind on thread B, the switch (off = refusal + the device sync as before), and the sync
replacement at every runtime site: ``torch.cuda.synchronize`` is monkeypatched to a raising counter, the current stream to a
counting stand-in (CUDA stand-ins: FlashInfer kernels and CUDA streams do not run on the CPU -- named as such).
"""

from __future__ import annotations

import contextvars
import inspect
import os
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_pdconc_tsafe as TS
from flliper.srt import formhp_pf_overlap  # noqa: E402,F401  test-leaks-1103: bind the real torch at collection (see stagepersist)
from flliper.srt.runtime_context import current_lane_id, get_buffer, get_forward, reset_context
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_PDCONC_TSAFE", "FLLIPER_LANE_SHARED_ATTN_WORKSPACE"):
        monkeypatch.delenv(k, raising=False)
    reset_context()
    TS.reset_for_tests()
    yield
    TS.reset_for_tests()
    reset_context()


def _two_threads(fa, fb):
    """Run fa / fb on two threads that interleave at a barrier (both are inside their scope at the same time)."""
    bar = threading.Barrier(2, timeout=10)
    out, err = {}, []

    def wrap(key, fn):
        try:
            out[key] = fn(bar)
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            bar.abort()

    ts = [threading.Thread(target=wrap, args=("a", fa)), threading.Thread(target=wrap, args=("b", fb))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    if err:
        raise err[0]
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. ForwardFlags plain slots
# ---------------------------------------------------------------------------------------------------------------------------------
class TestForwardFlagsOverlay:
    def test_two_threads_each_see_only_their_own(self):
        fwd = get_forward()
        fwd.set("is_extend_in_batch", False)

        def side(bar):
            with fwd.side_scope():
                fwd.set("is_extend_in_batch", True)  # a ForwardBatch build of the prefill
                with fwd.scoped(fuse_mlp_allreduce=True):
                    bar.wait()  # A writes now
                    bar.wait()
                    return (fwd.is_extend_in_batch, fwd.fuse_mlp_allreduce)

        def main(bar):
            bar.wait()
            fwd.set("is_extend_in_batch", False)  # the decode's ForwardBatch build
            seen = (fwd.is_extend_in_batch, fwd.fuse_mlp_allreduce)
            bar.wait()
            return seen

        out = _two_threads(main, side)
        assert out["b"] == (True, True)  # the side thread kept its own value through A's write
        assert out["a"] == (False, False)  # A never saw B's writes
        assert fwd.is_extend_in_batch is False and fwd.fuse_mlp_allreduce is False

    def test_overlay_seeded_from_current_and_restored(self):
        fwd = get_forward()
        fwd.set("is_extend_in_batch", True)
        with fwd.side_scope():
            assert fwd.is_extend_in_batch is True  # copy semantics, like contextvars.copy_context
            fwd.set("is_extend_in_batch", False)
            assert fwd.is_extend_in_batch is False
        assert fwd.is_extend_in_batch is True

    def test_single_thread_byte_identical_outside_side_scope(self):
        """Arm the overlay, leave it, and the plain slots behave exactly as before: process-visible across threads, scoped restore."""
        fwd = get_forward()
        with fwd.side_scope():
            pass
        seen = {}
        with fwd.scoped(attn_input_scattered=True):
            t = threading.Thread(target=lambda: seen.setdefault("v", get_forward().attn_input_scattered))
            t.start()
            t.join()
            assert fwd.attn_input_scattered is True
        assert seen["v"] is True  # the documented process-global behaviour is unchanged
        assert fwd.attn_input_scattered is False

    def test_compiled_code_still_traces_after_arming(self):
        fwd = get_forward()
        with fwd.side_scope():
            pass

        @torch.compile(fullgraph=True, backend="eager", dynamic=False)
        def probe(x):
            f = get_forward()
            if f.is_extend_in_batch:
                x = x + 2
            if f.fuse_mlp_allreduce:
                x = x + 4
            return x

        assert probe(torch.zeros(())).item() == 0
        fwd.set("is_extend_in_batch", True)
        assert probe(torch.zeros(())).item() == 2
        fwd.set("is_extend_in_batch", False)


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. pfgraph per-forward state
# ---------------------------------------------------------------------------------------------------------------------------------
class TestPfgraphLivePle:
    def test_single_thread_semantics(self, monkeypatch):
        from flliper.srt import formhp_pfgraph as pf

        built, committed = [], []
        import flliper.srt.models.qwen4_exp as q

        monkeypatch.setattr(q, "_prepare_ple_batch", lambda ids, fb, **kw: built.append(1) or ("batch", len(built)), raising=False)
        monkeypatch.setattr(q, "_commit_ple_batch", lambda b, fb: committed.append(b), raising=False)
        monkeypatch.setattr(pf, "_context_forward_batch", lambda: None)
        fb = type("FB", (), {"input_ids": torch.arange(4)})()
        ref = pf.PfPleRef(None, None)
        pf.reset_live_ple()
        b1 = pf._live_ple_batch(fb, ref, 4)
        assert pf._live_ple_batch(fb, ref, 4) is b1 and len(built) == 1  # built once per forward
        pf._pf_ple_commit(ref)
        assert committed == [b1]
        pf._pf_ple_commit(ref)  # nothing left: no second commit
        assert committed == [b1]
        b2 = pf._live_ple_batch(fb, ref, 4)
        assert b2 != b1
        pf.reset_live_ple()
        assert pf._LIVE_PLE.get() is None

    def test_two_threads_isolated(self):
        from flliper.srt import formhp_pfgraph as pf

        def a(bar):
            pf._LIVE_PLE.set("A")
            bar.wait()
            bar.wait()
            return pf._LIVE_PLE.get()

        def b(bar):
            bar.wait()
            seen = pf._LIVE_PLE.get()
            pf._LIVE_PLE.set("B")
            bar.wait()
            return seen

        out = _two_threads(a, b)
        assert out == {"a": "A", "b": None}

    def test_live_ple_scope_fresh_and_restored(self):
        from flliper.srt import formhp_pfgraph as pf

        pf._LIVE_PLE.set("outer")
        with pf.live_ple_scope():
            assert pf._LIVE_PLE.get() is None
            pf._LIVE_PLE.set("inner")
        assert pf._LIVE_PLE.get() == "outer"
        pf.reset_live_ple()


# ---------------------------------------------------------------------------------------------------------------------------------
# 1 + 5. side context, thread B, backend override
# ---------------------------------------------------------------------------------------------------------------------------------
class _FakeBackend:
    def __init__(self):
        self.workspace_buffer = get_buffer("flashinfer_workspace", lambda: torch.empty(64, dtype=torch.uint8))
        self.lane = current_lane_id()
        self.forward_metadata = None


class _FakeRunner:
    def __init__(self):
        self.prefill_attention_backend_str = "flashinfer"
        self.decode_attention_backend_str = "flashinfer"
        self.attn_backend = None
        self.attn_backend = self._get_attention_backend()

    def _get_attention_backend(self, init_new_workspace: bool = False):
        return _FakeBackend()


class TestSideThread:
    def test_context_vars_and_phase_carried_over(self):
        from flliper.srt.layers.moe import formhp_phase as ph

        mine = contextvars.ContextVar("t_mine", default="unset")
        mine.set("from-A")

        class _Mode:
            def is_extend(self):
                return True

            def is_target_verify(self):
                return False

        def body():
            got = (mine.get(), ph.current_phase(), TS.in_side_context(), current_lane_id(), threading.current_thread().name)
            mine.set("set-in-B")
            return got

        with ph.host_prefill_phase_scope(_Mode()):
            job = TS.run_in_side_thread(body)
            got = job.result(10)
        assert got[0] == "from-A" and got[1] == ph.PREFILL and got[2] is True
        assert got[3] == TS.SIDE_LANE_ID and got[4] == "formhp-pdconc-side"
        assert mine.get() == "from-A"  # B's write stayed in its copy
        assert TS.in_side_context() is False and current_lane_id() is None

    def test_exception_is_handed_back_and_thread_survives(self):
        def boom():
            raise ValueError("chunk failed")

        with pytest.raises(ValueError, match="chunk failed"):
            TS.run_in_side_thread(boom).result(10)
        assert TS.side_inflight() == 0
        assert TS.run_in_side_thread(lambda: 7).result(10) == 7  # the persistent thread lives on

    def test_one_job_at_a_time(self):
        gate = threading.Event()
        job = TS.run_in_side_thread(lambda: gate.wait(10))
        with pytest.raises(TS.SideThreadRefused):
            TS.run_in_side_thread(lambda: None)
        gate.set()
        job.result(10)

    def test_backend_factory_separate_workspace_and_override(self):
        from flliper.srt.model_executor.forward_context import get_forward_context, has_forward_context

        mr = _FakeRunner()
        main = mr.attn_backend
        side = TS.side_prefill_backend(mr)
        assert side is not main and side.lane == TS.SIDE_LANE_ID and main.lane is None
        assert side.workspace_buffer.data_ptr() != main.workspace_buffer.data_ptr()
        assert TS.side_prefill_backend(mr) is side  # built once
        assert isinstance(mr, _FakeRunner) and mr.attn_backend is main  # override installed, A unchanged

        def a(bar):
            bar.wait()
            seen = (mr.attn_backend, has_forward_context())
            bar.wait()
            return seen

        def b(bar):
            def body():
                bar.wait()
                seen = (mr.attn_backend, get_forward_context().attn_backend)
                mr.attn_backend.forward_metadata = "prefill-metadata"  # init_forward_metadata of the side forward
                bar.wait()
                return seen

            return TS.run_in_side_thread(body, model_runner=mr).result(10)

        out = _two_threads(a, b)
        assert out["a"] == (main, False)
        assert out["b"] == (side, side)
        assert main.forward_metadata is None and side.forward_metadata == "prefill-metadata"
        mr.attn_backend = "replaced"  # the setter still writes the stored attribute
        assert mr.attn_backend == "replaced" and mr.__dict__["attn_backend"] == "replaced"

    def test_backend_factory_refuses_shared_workspace(self, monkeypatch):
        monkeypatch.setenv("FLLIPER_LANE_SHARED_ATTN_WORKSPACE", "1")  # the falsifier: lanes collapsed onto None
        mr = _FakeRunner()
        with pytest.raises(TS.SideThreadRefused, match="shares float workspace"):
            TS.side_prefill_backend(mr)

    def test_zeroing_registry_keeps_side_bucket_apart(self):
        """The REAL flashinfer registry (#50): a request-finish zeroing on thread A (lane None) does not touch thread B's
        workspace; zero_side_workspaces zeroes the side lane's only."""
        from flliper.srt.layers.attention import flashinfer_backend as fb
        from flliper.srt.runtime_context import lane_scope

        a_ws = fb.register_flashinfer_workspace_buffer(torch.full((32,), 7, dtype=torch.uint8))
        with lane_scope(TS.SIDE_LANE_ID):
            b_ws = fb.register_flashinfer_workspace_buffer(torch.full((32,), 9, dtype=torch.uint8))
        try:
            fb.zero_flashinfer_workspaces()  # thread A's request finish
            assert int(a_ws.sum()) == 0 and int(b_ws.min()) == 9
            a_ws.fill_(7)
            assert TS.zero_side_workspaces() >= 1
            assert int(b_ws.sum()) == 0 and int(a_ws.min()) == 7
        finally:
            for lane in (None, TS.SIDE_LANE_ID):
                bucket = fb._WORKSPACE_BUFFERS.get(lane)
                if bucket is not None:
                    for k in [k for k, v in list(bucket.items()) if v is a_ws or v is b_ws]:
                        bucket.pop(k, None)

    def test_side_wavefront_children_on_side_lane(self):
        from flliper.srt import formhp_pf_overlap as pfo

        mr = _FakeRunner()
        pfo.set_backend_factory(mr._get_attention_backend)
        try:
            main_set, why = pfo.child_backends(2)
            assert why is None and all(b.lane is None for b in main_set)
            side_set, why2 = TS.run_in_side_thread(lambda: pfo.child_backends(2), model_runner=mr).result(10)
            assert why2 is None and all(b.lane == TS.SIDE_LANE_ID for b in side_set)
            ptrs_main = {b.workspace_buffer.data_ptr() for b in main_set}
            ptrs_side = {b.workspace_buffer.data_ptr() for b in side_set}
            assert not (ptrs_main & ptrs_side)
            assert pfo.child_backends(2)[0] == main_set  # the main set is unchanged
        finally:
            pfo.set_backend_factory(None)

    def test_pfgraph_refused_on_side_thread_only(self):
        from flliper.srt import formhp_pfgraph as pf

        assert pf._on_side_thread() is False
        assert TS.run_in_side_thread(pf._on_side_thread).result(10) is True

    def test_draft_mapper_rebind_refused_on_side_thread(self):
        TS.assert_not_side("x")  # thread A: nothing
        with pytest.raises(RuntimeError, match="scheduler thread only"):
            TS.run_in_side_thread(lambda: TS.assert_not_side("the draft mapper bind")).result(10)

    def test_side_stream_prefers_the_prefill_partition(self, monkeypatch):
        """The green-context partition (formhp_pdconc.prefill_side_stream, 7ab7acaf1) is thread B's stream when it
        exists and returns one; the own low-priority stream otherwise (stand-in object: no CUDA here)."""
        from flliper.srt import formhp_pdconc as P

        part = object()
        monkeypatch.setattr(P, "prefill_side_stream", lambda: part, raising=False)
        assert TS.side_stream() is part
        own = object()
        monkeypatch.setattr(P, "prefill_side_stream", lambda: None, raising=False)
        monkeypatch.setattr(torch.cuda, "Stream", lambda device=None, priority=0: (own, priority)[0])
        assert TS.side_stream() is own and TS.side_stream() is own  # one per process

    def test_switch_off_refuses(self, monkeypatch):
        monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_TSAFE", "0")
        with pytest.raises(TS.SideThreadRefused):
            TS.run_in_side_thread(lambda: None)
        with pytest.raises(TS.SideThreadRefused):
            with TS.side_context():
                pass
        with pytest.raises(TS.SideThreadRefused):
            TS.side_prefill_backend(_FakeRunner())


# ---------------------------------------------------------------------------------------------------------------------------------
# 6. sync replacement (CUDA stand-ins)
# ---------------------------------------------------------------------------------------------------------------------------------
class _Stream:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


@pytest.fixture
def fake_cuda(monkeypatch):
    calls = {"device_sync": 0, "empty_cache": 0}
    stream = _Stream()

    def dev_sync(*a, **k):
        calls["device_sync"] += 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", dev_sync)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stream)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.__setitem__("empty_cache", calls["empty_cache"] + 1))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1 << 30, 1 << 34))
    return calls, stream


class TestStreamSync:
    @pytest.fixture(autouse=True)
    def _side_chunk_running(self, monkeypatch):
        # Q1 pdconc1b S2: stream-local only while a side chunk runs on thread B -- these tests are that case
        monkeypatch.setattr(TS, "side_inflight", lambda: 1)

    def test_no_side_chunk_is_the_device_sync(self, fake_cuda, monkeypatch):
        """S2: without a running side chunk the replaced call sites sync the device as before (PrefillClock / ChunkFit measure
        every stream of the round)."""
        calls, stream = fake_cuda
        monkeypatch.setattr(TS, "side_inflight", lambda: 0)
        TS.stream_sync()
        assert calls["device_sync"] == 1 and stream.syncs == 0

    def test_pdconc_kill_switch_turns_tsafe_off(self, fake_cuda, monkeypatch):
        calls, stream = fake_cuda
        monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
        assert not TS.enabled()
        TS.stream_sync()
        assert calls["device_sync"] == 1 and stream.syncs == 0

    def test_on_waits_for_current_stream_only(self, fake_cuda):
        calls, stream = fake_cuda
        TS.stream_sync()
        assert calls["device_sync"] == 0 and stream.syncs == 1
        other = _Stream()
        TS.stream_sync(other)
        assert other.syncs == 1 and calls["device_sync"] == 0

    def test_off_is_the_device_sync(self, fake_cuda, monkeypatch):
        calls, stream = fake_cuda
        monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_TSAFE", "0")
        TS.stream_sync()
        assert calls["device_sync"] == 1 and stream.syncs == 0

    def test_prefill_clock_end_window(self, fake_cuda):
        from flliper.srt.layers.moe.formhp_cold_stream import PrefillClock

        calls, stream = fake_cuda
        lines = []
        clk = PrefillClock(rank=0, emit=lines.append)
        clk.emit_bw = lambda s: None
        clk.begin_window(1, 64, None)
        clk.cuda = True  # the CUDA branch, with no events recorded (stand-in)
        clk.spans = None
        clk.end_window()
        assert calls["device_sync"] == 0 and stream.syncs == 1

    def test_pfdense_end(self, fake_cuda):
        from flliper.srt import formhp_pfdense as pd

        calls, stream = fake_cuda
        cls = next(v for v in vars(pd).values() if isinstance(v, type) and hasattr(v, "span_begin") and hasattr(v, "end"))
        obj = cls.__new__(cls)
        obj.__dict__.update(active=True, cuda=True, _rec=[], rows=64, layers=1, sampled=0, passes=1)
        try:
            obj.end(64)
        except Exception:  # noqa: BLE001 -- the line formatting past the sync is not what this test checks
            pass
        assert calls["device_sync"] == 0 and stream.syncs == 1

    @pytest.mark.parametrize("modname,func", [
        ("flliper.srt.layers.moe.formhp_cold_stream", "PrefillClock.end_window"),
        ("flliper.srt.formhp_pfdense", "end"),
        ("flliper.srt.speculative.dflash_worker_v2", "DFlashWorkerV2._audit_round_end"),
    ])
    def test_no_device_sync_left_at_runtime_sites(self, modname, func):
        import importlib

        mod = importlib.import_module(modname)
        if "." in func:
            owner, name = func.split(".")
            obj = getattr(getattr(mod, owner, None) or next(v for v in vars(mod).values()
                                                            if isinstance(v, type) and hasattr(v, name)), name)
        else:
            obj = getattr(mod, func, None) or next(getattr(v, func) for v in vars(mod).values()
                                                   if isinstance(v, type) and hasattr(v, func) and hasattr(v, "span_begin"))
        src = inspect.getsource(obj)
        assert "torch.cuda.synchronize()" not in src and "stream_sync()" in src

    def test_chunk_fit_handback_site(self):
        """Source check (the hand-back is a 300-line method on a live scheduler; its behaviour is covered by the chunk-fit tests):
        the sync before the give-back's empty_cache is the stream sync, and a device-syncing empty_cache beside a side forward
        is named."""
        from flliper.srt import formhp_chunk_fit as cf

        src = inspect.getsource(cf)
        i = src.index("_ts.stream_sync()")
        block = src[i - 600:i + 900]  # formhp-restore-1030: the holder2 stage drop sits between the sync and the empty_cache
        assert "torch.cuda.synchronize()" not in block
        assert "note_device_sync_beside_side(\"chunk-room give-back empty_cache\")" in block
        assert block.index("_ts.stream_sync()") < block.index("torch.cuda.empty_cache()")
