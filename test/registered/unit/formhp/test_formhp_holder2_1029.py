# SPDX-License-Identifier: Apache-2.0
"""formhp-holder2-1029: the second holder after the give-back -- named and released.

formb188 (902af4c93, boot_..._1029_085421, TP0): after the latte bench torch allocated stayed +1047 MiB over the boot (35375 ->
36422 MiB, PDFLIP-VRAM-PEAK with 29-64-row requests only), the arena at 147 of 156 slots/layer with the card at the
physical floor (FORMHP-ARENA-REGROW card_free 1063-1070 MiB, floor 1040, owed 742 MiB). FORMHP-OWED-ALLOC after a
give-back: dflash_completed_layer_capture 10 blocks 200.9 MiB, hc_combine 2 blocks 160.7 MiB, embedding 40.2 MiB -- all born in
the finished wavefront forward -- held by the persistent wavefront child's loop-local job. The instrument itself printed
slot_mib=28 (top slot only; KVELASTIC 116 -> 148 = +3406 MiB = 106 MiB per slot) and never a GROWTH line
(torch.cuda.memory_snapshot() is a list). CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import gc
import inspect
import os
import threading
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_arena_regrow as AR  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pf_overlap as pfo  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for k in ("FLLIPER_FORMHP_ARENA_REGROW", "FLLIPER_FORMHP_PF_STAGE_DROP"):
        monkeypatch.delenv(k, raising=False)
    AR.reset_for_tests()
    AR._STAGES.clear()
    yield
    AR.reset_for_tests()
    AR._STAGES.clear()


class _Payload:
    """Stands for the last forward's tensors (weak-referenceable)."""


# -- (1) the wavefront child's loop-local job ------------------------------------------------------------------------------
def test_repro_formb188_the_child_worker_drops_the_job_before_the_caller_wakes():
    w = pfo._ChildWorker(9901)
    try:
        p = _Payload()
        ref = weakref.ref(p)

        def body(x=p):
            return None

        done = w.call(body)
        del p, body
        assert done.wait(5.0)
        assert ref() is None  # old loop: ``fn`` stayed bound in the worker frame until the next job
    finally:
        w.stop()


def test_the_child_worker_drops_a_failed_job_too():
    w = pfo._ChildWorker(9902)
    try:
        p = _Payload()
        ref = weakref.ref(p)

        def body(x=p):
            raise ValueError("range failed")

        done = w.call(body)
        del p, body
        assert done.wait(5.0)
        assert isinstance(done.exc, ValueError)
        done.exc = None  # the caller re-raises it; once it lets go, nothing of the job stays
        gc.collect()
        assert ref() is None
    finally:
        w.stop()


def test_repro_formb188_a_finished_wavefront_keeps_no_range_tensors():
    p = [_Payload(), _Payload()]
    refs = [weakref.ref(x) for x in p]
    wf = pfo.Wavefront(10, 5)
    aux = ([], [])

    def child(i):
        def run():
            aux[i].append(p[i])  # the DFLASH capture of range i
            return p[i]  # the range's final hc stream (Wavefront._res)
        return run

    outs = wf.run(child(0), child(1))
    assert outs[0] is p[0] and outs[1] is p[1]
    del outs, p, aux, child, wf
    assert all(r() is None for r in refs)  # old loop: the child thread's job held wf._res + the closure


# -- (2) the instrument --------------------------------------------------------------------------------------------------
class _ListTorch:
    """torch.cuda.memory_snapshot() as torch returns it: the LIST of segments."""

    def __init__(self, alloc_mib, blocks):
        self.alloc = alloc_mib * MIB
        self.blocks = blocks
        outer = self

        class _Cuda:
            @staticmethod
            def memory_allocated():
                return outer.alloc

            @staticmethod
            def memory_reserved():
                return outer.alloc + 1300 * MIB

            @staticmethod
            def memory_snapshot():
                return [{"stream": st, "segment_pool_id": (0, 0),
                         "blocks": [{"address": a, "size": s, "state": "active_allocated", "frames": fr}]}
                        for a, s, fr, st in outer.blocks]
        self.cuda = _Cuda()


class _GranuleArena:
    """formb188: the top slot shares granules (28 MiB), the average slot maps 106 MiB."""

    slots_boot = 156

    def mapped(self, k):
        k = int(k)
        return k * 106 * MIB if k < 156 else 155 * 106 * MIB + 28 * MIB


def test_repro_formb188_the_baseline_takes_the_snapshot_list_and_growth_speaks(caplog):
    t = _ListTorch(35375, [(1, 8 * MIB, [], 7)])
    AR.note_lend(t)
    assert AR._STATE["base"] == {(1, 8 * MIB)}  # old: list.get raised -> base None -> no GROWTH line all boot
    fr = [{"filename": "/opt/src/python/flliper/srt/models/qwen4_exp.py", "line": 2921,
           "name": "dflash_completed_layer_capture"}]
    t.blocks += [(2, 20 * MIB, fr, 7), (3, 20 * MIB, fr, 7)]
    t.alloc = 36422 * MIB
    AR.note_owed(types.SimpleNamespace(k=147, arena=_GranuleArena()), 742 * MIB, 1070 * MIB, 1040 * MIB,
                 closed=True, now=1000.0, torch_mod=t)
    assert "GROWTH live blocks born during the lend and still alive: 40 MiB in 2 block(s)" in caplog.text
    assert "dflash_completed_layer_capture mib=40.0 blocks=2" in caplog.text


def test_a_failed_baseline_is_a_warning(caplog):
    class _Bad(_ListTorch):
        pass

    t = _Bad(35375, [])
    t.cuda.memory_snapshot = lambda: (_ for _ in ()).throw(RuntimeError("snapshot refused"))
    AR.note_lend(t)
    assert AR._STATE["base"] is None
    assert any(r.levelname == "WARNING" and "baseline not taken" in r.getMessage() for r in caplog.records)


def test_repro_formb188_payable_slots_use_the_average_slot():
    a = _GranuleArena()
    assert AR.slot_bytes(a, 147, 156) == (8 * 106 + 28) * MIB // 9  # 97.3 MiB: the 9 missing slots' average
    assert AR.slot_bytes(a, 156, 156) == 28 * MIB  # at the boot rows: the top slot
    t = _ListTorch(35375, [])
    line = AR.note_owed(types.SimpleNamespace(k=147, arena=a), 742 * MIB, 1126 * MIB, 1040 * MIB, now=10.0, torch_mod=t)
    assert "payable_slots=0" in line and "no free VRAM to regrow into" in line  # old: slot_mib=28 -> payable_slots=3
    assert "slot_mib=28" not in line


def test_payable_slots_never_exceed_the_missing_slots():
    a = _GranuleArena()
    t = _ListTorch(35375, [])
    line = AR.note_owed(types.SimpleNamespace(k=154, arena=a), 200 * MIB, 4591 * MIB, 1040 * MIB, now=10.0, torch_mod=t)
    assert "payable_slots=2" in line


# -- (3) the grow-only PLE stage -----------------------------------------------------------------------------------------
class _Ple:
    def __init__(self, rows, inflight=False):
        self._eager_prefetch_buffer = torch.empty((rows, 8192), dtype=torch.bfloat16)  # 16 KiB per row
        self._prefetch_state = object() if inflight else None


def test_repro_formb188_the_ple_eager_buffers_go_with_the_lend():
    a, b, c = _Ple(5120), _Ple(1024), _Ple(512, inflight=True)
    for m in (a, b, c):
        AR.register_stage_owner(m)
    assert AR.stage_bytes() == (5120 + 1024) * 16384
    mib, n = AR.drop_prefill_stages()
    assert n == 2 and mib == pytest.approx(96.0)
    assert a._eager_prefetch_buffer is None and b._eager_prefetch_buffer is None
    assert c._eager_prefetch_buffer is not None  # a prefetch in flight keeps its buffer
    assert AR.STAGE_DROP["buffers"] >= 2
    assert AR.drop_prefill_stages() == (0.0, 0)


def test_stage_drop_switch_off_keeps_the_buffers(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_STAGE_DROP", "0")
    a = _Ple(64)
    AR.register_stage_owner(a)
    assert AR.stage_bytes() == 0 and AR.drop_prefill_stages() == (0.0, 0)
    assert a._eager_prefetch_buffer is not None


def test_stages_are_kept_while_a_side_read_forwards(monkeypatch):
    """formhp-restore-1030: a read forwarding on the pdconc side thread uses the PLE stages -- none dropped or counted under it."""
    from flliper.srt import formhp_pdconc_tsafe as TS

    a = _Ple(64)
    AR.register_stage_owner(a)
    monkeypatch.setattr(TS, "side_inflight", lambda: 1)
    assert AR.stage_bytes() == 0 and AR.drop_prefill_stages() == (0.0, 0)
    assert a._eager_prefetch_buffer is not None and AR.STAGE_DROP["side_skips"] >= 1
    monkeypatch.setattr(TS, "side_inflight", lambda: 0)
    mib, n = AR.drop_prefill_stages()
    assert n >= 1 and a._eager_prefetch_buffer is None


def test_the_registry_never_keeps_a_layer_alive():
    a = _Ple(8)
    AR.register_stage_owner(a)
    ref = weakref.ref(a)
    del a
    gc.collect()
    assert ref() is None and len(AR._STAGES) == 0


def test_the_give_back_drops_the_stages_after_the_sync_and_counts_them_in_its_estimate():
    src = inspect.getsource(cf.ChunkFit.room)
    # formhp-restore-1030: on this line the give-back's sync is the current stream's (pdconc1b-ts-1029: _ts.stream_sync())
    i = src.index("_ts.stream_sync()")
    j = src.index("torch.cuda.empty_cache()", i)
    assert "_stg = _drop_prefill_stages()" in src[i:j]  # after the sync, before the empty_cache returns the segments
    assert "_prefill_stage_bytes() if cause in _PFREL_CAUSES" in src  # an owed rest at the floor still reaches the drop
    assert "decode-protect" in cf._PFREL_CAUSES and "prefill-done" in cf._PFREL_CAUSES  # formhp-hotfix-1111: the drop also before a decode round
    assert "prefill stages dropped" in src


def test_the_ple_layer_registers_its_stage():
    from flliper.srt.models import qwen4_exp as Q

    assert "register_stage_owner(self)" in inspect.getsource(Q.Qwen4ExpPLELayer.__init__)


def test_the_stage_drop_switch_is_on_by_default():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PF_STAGE_DROP.get() is True
    assert threading  # noqa: B018 -- imported for the worker tests' daemon threads
