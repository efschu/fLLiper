# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxtailon-1102: the CXXLOOP tail's self-test failed on EVERY key of every boot since 29.10. (319 FAIL lines over 138 boots, not one
PASS, ``engine=0`` in every summary) -- the C++ decode tail never ran. NF 26a8d41081, boot_..._1102_145213.D.log shows the
three causes this file pins (CPU, fakes):

A. ``/narrow/`` keys: ``commit: python=[2, 2, 2] engine=[3, 3, 4]`` -- the narrowed adaptive-K row mask lives in ``AdaptiveKRuntime.arm`` (an
   OBJECT attribute), the self-test's sweep never reached it, the Python run reset it to all ones and the engine's re-run accepted over the
   full block. The arm is swept now.
B. non-narrow keys: ``state checksum differs`` from the first DRAFT-KV row on (GDN rows all equal): the recording runs on its private capture
   stream, the BF16-GEMV workspace was keyed by the current stream, so the recorded draft-KV append ran cuBLAS while the eager stretch ran the
   raced split-K kernel. Inside a recording the workspace of the forward stream (the one the engine replays on) is taken; a raced shape
   without it refuses the recording by name.
C. one bs1 key's invalid capture switched the stage off for the process (``a recording invalidated its capture``); since the recordings own
   their pool that retirement does not touch the graphs' budget (``pool retired (0/8)``): with the chain token guard it costs the key. A
   shared-pool retirement and MAX_RECORD_FAILURES still stop the stage. Plus: 230z7's ``draft plan: the wrapper's last plan has no host
   signature`` (a side read beside the chained draft) is a property of the ROUND -- the key waits / defers instead of dying.
"""

from __future__ import annotations

import logging
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.speculative import formhp_cxx_tail as ct
from flliper.srt.speculative import formhp_round_record as rr
from flliper.srt.speculative.formhp_verify_rowmask import RowMaskArm

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


# ------------------------------------------------------------------------------------------------------------------ A: the row mask
def _narrow_harness(monkeypatch):
    import test_formhp_cxxloop_1029 as base

    t, c, _py_tail, out, _buf = base._selftest_harness(monkeypatch, overwrite_slots=False)
    mask = torch.ones(16, dtype=torch.int8)                 # one graph window's row mask, all ones at rest
    arm = RowMaskArm(8, masks=[mask])
    t.w._formhp_adaptive_k_rt = types.SimpleNamespace(arm=arm, narrowed=False)
    monkeypatch.setattr(t, "_mamba_slots", lambda c_: ([4], ""))
    monkeypatch.setattr(t, "_gdn_views", lambda c_, m: [torch.zeros(4)])
    monkeypatch.setattr(t, "_statics_for", lambda e, c_: [])
    monkeypatch.setattr(t, "_probe_rows", lambda c_, g: ([7], [4], []))
    monkeypatch.setattr(t, "_probe", lambda *a: {"out_tokens": torch.zeros(8)})
    monkeypatch.setattr(t, "_kv_views", lambda rows: [torch.zeros(4)])
    monkeypatch.setattr(ct, "graph_inputs", lambda lo, attr: [])
    monkeypatch.setattr(ct, "graph_input_names", lambda lo, attr: [])
    c.bs = 2
    commits = []

    def stretch(*a):
        # the accept of a narrowed window (formhp_adaptive_k_rt.widths_tensor) reads the mask, after_accept resets it -- the recorded
        # program does both on the device, unconditionally
        commits.append(mask[:16].view(2, 8).ne(0).sum(dim=1).clone())
        mask.fill_(1)
        return out

    return t, c, arm, mask, stretch, commits


def test_a_narrowed_row_mask_is_put_back_before_the_engine_re_run(monkeypatch):
    """A. Red before the fix: the sweep did not hold the mask, the put-back left it all ones, the re-run accepted [8, 8] instead of [2, 3]."""
    t, c, arm, mask, stretch, commits = _narrow_harness(monkeypatch)
    seen = {}

    def fake_record_and_test(e, c_, py_tail, py_out, pre, post, epoch0, hid_attr, fingerprint, hidden, rng, word0, word1, kv_rows,
                             mamba, ref, sh):
        # what the engine run sees: the swept state goes back to the pre-run snapshot, then the recorded stretch runs again
        ct.put_small(sh["small"], sh["small_pre"])
        py_tail(None, None, None)
        seen["after"] = ct.diff_small(sh["small"], sh["small_post"])
        return py_out

    monkeypatch.setattr(t, "_record_and_test", fake_record_and_test)
    assert arm.arm([2, 3], bs=2)                            # the verify of this round ran on a narrowed window
    e = ct.Entry(key=(2, True, 256, ("narrow",), None))
    t._selftest(e, c, stretch)
    assert len(commits) == 2
    assert commits[0].tolist() == [2, 3]
    assert commits[1].tolist() == [2, 3], f"the engine's re-run accepted over {commits[1].tolist()}: the row mask was not put back"
    assert seen["after"] == [] and mask.tolist() == [1] * 16


def test_the_sweep_objects_carry_the_adaptive_k_arm(monkeypatch):
    t, c, arm, mask, _s, _c = _narrow_harness(monkeypatch)
    c.on_publish = None
    names = [n for n, _x in ct.collect_small(t._sweep_objects(c), "cpu")]
    assert "adaptive_k.arm.masks[0]" in names
    # the arm's pinned host ring is CPU memory: on a GPU rank ``collect_small(..., "cuda")`` leaves it out by device type
    assert not any(n.startswith("adaptive_k.arm._ring") for n, _x in ct.collect_small(t._sweep_objects(c), "cuda"))
    t.w._formhp_adaptive_k_rt = None                        # no runtime: nothing extra
    assert not any(n.startswith("adaptive_k") for n, _x in ct.collect_small(t._sweep_objects(c), "cpu"))


# ------------------------------------------------------------------------------------------------------------------ B: the GEMV workspace
class _Stream:
    def __init__(self, h):
        self.cuda_stream = h


def _fake_recording(monkeypatch, gm):
    fwd, side = _Stream(0x1111), _Stream(0x2222)
    rec = types.SimpleNamespace(_cur=fwd, _side=side)
    monkeypatch.setattr(gm.torch.cuda, "current_stream", lambda device=None: side)
    monkeypatch.setattr(rr._TLS, "rec", rec, raising=False)
    return fwd, side, rec


def test_inside_a_recording_the_gemv_workspace_is_the_forward_streams(monkeypatch):
    """B. Red before the fix: the key took the capture stream (0x2222), whose workspace the eager stretch never made -> cuBLAS in the
    recording, the raced kernel in the Python run, different draft-KV bits."""
    from flliper.srt.layers.quantization import formhp_bf16_gemv as gm

    fwd, side, rec = _fake_recording(monkeypatch, gm)
    try:
        assert gm._stream_id("cpu") == 0x1111
        cfg = (64, 64, 128, 4, 8, 4)                         # the draft fc's race winner on NF (N=2560 K=12800, split 4)
        mine = (torch.zeros(4), torch.zeros(1, dtype=torch.int32))
        monkeypatch.setitem(gm._BUFFERS, ("cpu", 0x1111, 2560, 4, 64, 64), mine)   # born by the eager stretch on the forward stream
        assert gm._buffers("cpu", 2560, cfg, allocate=False) is mine
    finally:
        monkeypatch.setattr(rr._TLS, "rec", None, raising=False)
    # outside a recording the current stream decides, as before
    assert gm._stream_id("cpu") == 0x2222
    rec2 = types.SimpleNamespace(_cur=fwd, _side=_Stream(0x3333))   # recording, but on another stream than its own capture stream
    monkeypatch.setattr(rr._TLS, "rec", rec2, raising=False)
    try:
        assert gm._stream_id("cpu") == 0x2222
    finally:
        monkeypatch.setattr(rr._TLS, "rec", None, raising=False)


def test_a_raced_shape_without_the_forward_streams_workspace_refuses_the_recording(monkeypatch):
    from flliper.srt.layers.quantization import formhp_bf16_gemv as gm

    monkeypatch.setattr(gm, "_HAS_TRITON", True)
    monkeypatch.setattr(gm, "enabled", lambda: True)
    monkeypatch.setattr(gm, "_is_cuda", lambda t: True)
    monkeypatch.setattr(gm, "_capturing", lambda: True)
    x = torch.zeros(16, 256, dtype=torch.bfloat16)
    w = torch.zeros(128, 256, dtype=torch.bfloat16)
    monkeypatch.setitem(gm._DECISIONS, (None, 128, 256, gm.bucket_of(16)[0]), ((64, 64, 128, 4, 8, 4), 1.0, 2.0))
    assert gm.maybe(x, w, None) is None                      # a graph capture outside a recording: cuBLAS as before
    _fake_recording(monkeypatch, gm)
    try:
        with pytest.raises(rr.RecordUnsupported, match="no workspace of the forward stream"):
            gm.maybe(x, w, None)
    finally:
        monkeypatch.setattr(rr._TLS, "rec", None, raising=False)


# ------------------------------------------------------------------------------------------------------------------ C: per key
def _tail(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION", raising=False)
    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    t.engine = types.SimpleNamespace(set_program=lambda *a: None)
    keys = [ct.Entry(key=(b, True, 256, False, None), pid=b, rec=object(), program=object(), outs=(1,)) for b in (1, 2, 3)]
    t.entries = {e.key: e for e in keys}
    return t, keys


def test_an_invalid_capture_in_the_recordings_own_pool_costs_its_key_only(monkeypatch, caplog):
    """C. Red before the fix: the bs1 key's invalid capture (own pool retired, shared pool 0/8) turned the stage off for every key."""
    t, (e1, e2, e3) = _tail(monkeypatch)
    rec = types.SimpleNamespace(failed="RuntimeError: #1006 CUDA-GRAPH SLOT SHAPE MISMATCH at cuda_graph_buffer_registry.py:573 fill_from",
                                capture_error="AcceleratorError: CUDA error: operation failed due to a previous error during capture")
    with caplog.at_level(logging.ERROR):
        t._record_failed(e1, rec, RuntimeError("x"), retired=True, shared_retired=False)
        # formhp-capgate-ab-1103 (B): the first invalid capture of a key earns ONE traced retry; the second kills the key as before
        assert e1.state == "warm" and e1.trace_next and e1.trace_retry_used and "SELFTEST INVALID" in caplog.text
        t._record_failed(e1, rec, RuntimeError("x"), retired=True, shared_retired=False)
    assert e1.state == "dead" and "this key only" in e1.dead
    assert t.disabled is None and e2.program is not None and e3.program is not None
    assert "stage=tail OFF" not in caplog.text


def test_a_shared_pool_retirement_still_stops_the_stage(monkeypatch):
    t, (e1, e2, _e3) = _tail(monkeypatch)
    rec = types.SimpleNamespace(failed="RuntimeError: x", capture_error="AcceleratorError: y")
    t._record_failed(e1, rec, RuntimeError("x"), retired=True, shared_retired=True)
    assert t.disabled is not None and "shared graph pool retired" in t.disabled and e2.program is None
    t2, (f1, _f2, _f3) = _tail(monkeypatch)                   # not known apart (an old caller): the conservative rule
    t2._record_failed(f1, rec, RuntimeError("x"), retired=True)
    assert t2.disabled is not None and "shared graph pool retired" in t2.disabled


def test_max_record_failures_still_stops_the_stage(monkeypatch):
    t, _keys = _tail(monkeypatch)
    rec = types.SimpleNamespace(failed="capture invalid: x", capture_error="err")
    for i in range(ct.MAX_RECORD_FAILURES):
        assert t.disabled is None
        e = ct.Entry(key=(10 + i, True, 256, False, None))
        t.entries[e.key] = e
        t._record_failed(e, rec, RuntimeError("x"), retired=True, shared_retired=False)   # formhp-capgate-ab-1103: the traced retry (uncharged)
        assert t.record_failures == i
        t._record_failed(e, rec, RuntimeError("x"), retired=True, shared_retired=False)   # the retry fails too: ONE failure for the key
    assert t.disabled is not None and f"{ct.MAX_RECORD_FAILURES} recordings failed" in t.disabled


def test_without_the_chain_guard_an_invalid_capture_stops_the_stage_as_before(monkeypatch):
    t, (e1, _e2, _e3) = _tail(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", "0")
    t._record_failed(e1, types.SimpleNamespace(failed="x", capture_error="err"), RuntimeError("x"), retired=True, shared_retired=False)
    assert t.disabled is not None and "invalidated its capture" in t.disabled


# ------------------------------------------------------------------------------------------------------------------ the unsigned draft plan
def test_the_unsigned_draft_plan_is_a_round_refusal():
    from flliper.srt.layers.attention import flashinfer_backend as fb

    wr = types.SimpleNamespace(is_cuda_graph_enabled=True, _formhp_plan_sig=None)
    with pytest.raises(rr.RecordDeferred, match="no host signature"):
        fb._cxx_record_plan_copies(wr, False, None, False, None, None, None, None)
    assert issubclass(rr.RecordDeferred, rr.RecordUnsupported)  # every old handler still catches it


def test_a_deferred_recording_keeps_the_key_warm_and_charges_nothing(monkeypatch, caplog):
    import test_formhp_cxxloop_1029 as base

    monkeypatch.delenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", raising=False)
    t, c, _py_tail, out, _buf = base._selftest_harness(monkeypatch, overwrite_slots=False)

    class _Rec:
        plan_sigs, capture_error, failed = [], None, None

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            if et is not None:
                self.failed = f"{et.__name__}: {ev}"
            return False

        def undo_host_sets(self):
            pass

    monkeypatch.setattr(ct.rr, "Recorder", _Rec)
    monkeypatch.setattr(t, "_make_readlog", lambda *a: None)
    monkeypatch.setattr(t, "_emit_readlog", lambda *a: None)
    items = [(None, n, torch.zeros(2, dtype=torch.int64)) for n in ("prefix", "pre", "rpi")]
    monkeypatch.setattr(t, "_statics_for", lambda e, c_: items)
    called = {"failed": 0}
    monkeypatch.setattr(t, "_record_failed", lambda *a, **k: called.__setitem__("failed", called["failed"] + 1))

    def stretch(*a):
        raise rr.RecordDeferred("draft plan: the wrapper's last plan has no host signature")

    e = ct.Entry(key=(2, True, 256, False, None), seen=t.warmup + 1)
    t.entries[e.key] = e
    sh = {"items_pre": [x.clone() for (_o, _a, x) in items]}
    with caplog.at_level(logging.INFO):
        got = t._record_and_test(e, c, stretch, out, {}, {}, 5, "hidden_states", (), "H", None, None, None, [7], [4], {}, sh)
    assert got is out
    assert e.state == "warm" and e.seen >= t.warmup and e.dead is None
    assert called["failed"] == 0 and t.record_failures == 0 and t.disabled is None
    assert t.counts.get("selftest_wait_deferred") == 1 and "SELFTEST DEFERRED" in caplog.text


def test_a_side_read_closes_the_self_test_gate(monkeypatch):
    fake = types.ModuleType("flliper.srt.layers.attention.flashinfer_backend")
    state = {"on": True}
    fake._side_read_guard = lambda: state["on"]
    monkeypatch.setitem(sys.modules, "flliper.srt.layers.attention.flashinfer_backend", fake)
    assert ct.CxxTail._record_gate() == "side_read"
    state["on"] = False
    assert ct.CxxTail._record_gate() == ""


# ================================================================================================================ review 46
# ---------------------------------------------------------------------------------------------- D: no starvation behind side reads
class _FakeCuda(torch.Tensor):
    """A CPU tensor that answers is_cuda=True (the snapshot's device test) and copies to CPU as a plain tensor."""

    @property
    def is_cuda(self):
        return True

    def to(self, *a, **k):
        return torch.Tensor.to(self.as_subclass(torch.Tensor), *a, **k)


def test_a_draft_plan_beside_a_side_read_gets_a_signature_from_the_device_values(monkeypatch):
    """Review 46 D: beside a side read the draft planned from the DEVICE indptrs (plan() read them back itself) and had no signature;
    the caller now makes that read and hands plan() the host copies -- the signature exists in every round."""
    from flliper.srt.layers.attention import flashinfer_backend as fb

    monkeypatch.delenv("FLLIPER_FORMHP_DRAFT_PLAN_SNAPSHOT", raising=False)
    monkeypatch.setattr(fb, "_stream_capturing", lambda: False)
    qo = torch.tensor([0, 8, 16], dtype=torch.int32).as_subclass(_FakeCuda)
    kv = torch.tensor([0, 2056, 4112], dtype=torch.int32).as_subclass(_FakeCuda)
    snap = fb._draft_plan_host_snapshot(qo, kv)
    assert snap is not None and type(snap[1]) is torch.Tensor and snap[1].tolist() == [0, 2056, 4112]
    wr = types.SimpleNamespace()
    fb._cxx_note_plan_sig(wr, 2, kv)            # the device tensor as before: no signature
    assert wr._formhp_plan_sig is None
    fb._cxx_note_plan_sig(wr, 2, snap[1])       # the host copy: the same signature a host plan has
    assert wr._formhp_plan_sig == (2, (0, 2056, 4112))
    monkeypatch.setattr(fb, "_stream_capturing", lambda: True)
    assert fb._draft_plan_host_snapshot(qo, kv) is None               # never a host read inside a capture
    monkeypatch.setattr(fb, "_stream_capturing", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_PLAN_SNAPSHOT", "0")
    assert fb._draft_plan_host_snapshot(qo, kv) is None               # the switch: plan() reads them itself, as before
    assert fb._draft_plan_host_snapshot(torch.zeros(3), torch.zeros(3)) is None  # host tensors stay as they are


def _round_tail(monkeypatch, side_states, snapshot_on):
    fake = types.ModuleType("flliper.srt.layers.attention.flashinfer_backend")
    it = iter(side_states)
    fake._side_read_guard = lambda: next(it)
    fake._draft_plan_snapshot_on = lambda: snapshot_on
    monkeypatch.setitem(sys.modules, "flliper.srt.layers.attention.flashinfer_backend", fake)
    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    t.warmup = 0
    key = (2, True, 256, False, None)
    monkeypatch.setattr(t, "_key", lambda c: (key, ""))
    monkeypatch.setattr(t, "_launch_gates", lambda c: "")
    monkeypatch.setattr(t, "_ensure_engine", lambda: True)
    ran = []

    def selftest(e, c, py_tail):
        ran.append(len(ran))
        e.state = "warm"   # stays testable: the next round would take the self-test again
        return "ST"

    monkeypatch.setattr(t, "_selftest", selftest)
    return t, ran


def test_continuous_side_reads_never_keep_the_self_test_out(monkeypatch):
    monkeypatch.setattr(ct, "MAX_TESTS_PER_KEY", 100)  # S5: the stub's self-test never arms -- the key budget is not under test here
    t, ran = _round_tail(monkeypatch, [True] * 5, snapshot_on=True)
    assert [t.round(None, None) for _ in range(5)] == ["ST"] * 5 and len(ran) == 5


def test_without_the_snapshot_the_self_test_takes_the_decode_window_between_side_reads(monkeypatch):
    t, ran = _round_tail(monkeypatch, [True, True, False, True], snapshot_on=False)
    got = [t.round(None, None) for _ in range(4)]
    assert got == [None, None, "ST", None] and len(ran) == 1
    assert t._wait_n == 1                         # the streak restarted at the self-test of the window


def test_a_self_test_that_never_gets_a_window_raises_the_starvation_alarm(monkeypatch, caplog):
    t, ran = _round_tail(monkeypatch, [True] * 120, snapshot_on=False)
    with caplog.at_level(logging.WARNING):
        for _ in range(120):
            t.round(None, None)
    assert ran == [] and t.wait_alarms == 1       # once per streak, again only after SELFTEST_WAIT_ALARM_S
    # formhp-cxxnopy-1105: every Python round has its DEFECT line (with its reason); no OTHER per-round wait line
    other = "\n".join(m for m in caplog.messages if "DEFECT python_round" not in m)
    assert caplog.text.count("SELFTEST STARVED") == 1 and "selftest_wait" not in other and "side_read:50" in caplog.text


def test_the_starvation_alarm_also_fires_on_time(monkeypatch, caplog):
    t, _ran = _round_tail(monkeypatch, [True] * 3, snapshot_on=False)
    ticks = [0.0, 10.0, 400.0]

    class _Clock:
        @staticmethod
        def monotonic():
            return ticks.pop(0) if len(ticks) > 1 else ticks[0]

    monkeypatch.setattr(ct, "time", _Clock)   # the tail module's clock only
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            t.round(None, None)
    assert t.wait_alarms == 1 and "3 decode rounds over 400 s" in caplog.text


# ---------------------------------------------------------------------------------------------- C: the cause of an invalid capture
def test_the_read_log_names_the_first_op_after_which_the_capture_was_invalid(monkeypatch):
    from flliper.srt.speculative import formhp_record_reads as rrd

    states = iter([1, 1, 2, 2])
    log = rrd.ReadLog(rrd.NameMap().finish(), lambda: 3, probe=lambda: next(states), peek=lambda: "900 operation not permitted when stream is capturing")
    a = torch.ones(4)
    with log:
        b = a + 1
        c = b * 2
        d = c.sum()
        _ = d - 1
    site = log.invalid_site()
    assert "INVALIDATED after aten op #3 sum" in site and "seg=3" in site and "previous aten op mul" in site and "900 operation" in site
    quiet = rrd.ReadLog(rrd.NameMap().finish(), lambda: 1, probe=lambda: 1)
    with quiet:
        _ = a + 1
    assert "still capturing after the last aten op #1 add" in quiet.invalid_site()


def test_the_fail_line_of_an_own_pool_invalid_capture_carries_its_site(monkeypatch):
    t, (e1, e2, _e3) = _tail(monkeypatch)
    rec = types.SimpleNamespace(failed="RuntimeError: #1006 ... at cuda_graph_buffer_registry.py:573 fill_from", capture_error="AcceleratorError: x",
                                invalid_site="capture first seen INVALIDATED after aten op #97 index_select (seg=3); previous aten op mm (seg=3)")
    e1.trace_retry_used = True   # formhp-capgate-ab-1103 (B): the traced retry is spent -- this failure kills the key
    t._record_failed(e1, rec, RuntimeError("x"), retired=True, shared_retired=False)
    assert e1.state == "dead" and "[invalid at: capture first seen INVALIDATED after aten op #97 index_select (seg=3)" in e1.dead
    assert "this key only" in e1.dead and t.disabled is None and e2.program is not None


def test_the_tail_hands_the_read_log_the_capture_probe(monkeypatch):
    from flliper.srt.speculative import formhp_record_reads as rrd

    t, c, *_ = __import__("test_formhp_cxxloop_1029")._selftest_harness(monkeypatch)
    monkeypatch.setattr(rrd, "guard_on", lambda: True)
    log = t._make_readlog(types.SimpleNamespace(_seg=0), [], [], c, {"small": [], "gin": [], "gin_names": []})
    assert log is not None and log.probe is rrd.capture_status and log.peek is rrd.peek_error


# ---------------------------------------------------------------------------------------------- A: the mask check line
def test_a_mask_left_narrowed_after_the_self_test_is_a_named_fail(monkeypatch, caplog):
    t, c, arm, mask, _s, _c = _narrow_harness(monkeypatch)
    e = ct.Entry(key=(2, True, 256, ("narrow",), None))
    assert arm.arm([2, 3], bs=2)
    with caplog.at_level(logging.INFO):
        why = t._mask_at_rest(e, "after the engine run", (11, 11, True))
    assert why is not None and "LEFT NARROWED" in why and "11 masked row(s)" in why and "put-back held" in why
    assert mask.tolist() == [1] * 16 and arm.armed is False and "MASKCHECK FAIL" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert t._mask_at_rest(e, "after the engine run", (11, 0, True)) is None   # at rest: one line, no fail
    assert "MASKCHECK stage=tail" in caplog.text and "masks at rest" in caplog.text
    plain = ct.Entry(key=(2, True, 256, False, None))
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert t._mask_at_rest(plain, "x", None) is None
    assert "MASKCHECK" not in caplog.text                                   # a full-width key at rest says nothing


def test_the_put_back_check_sees_a_mask_that_did_not_come_back(monkeypatch):
    t, c, arm, mask, _s, _c = _narrow_harness(monkeypatch)
    assert arm.arm([2, 3], bs=2)
    named = ct.collect_small(t._sweep_objects(c), "cpu")
    sh = {"small": named, "small_pre": ct.snap_small(named)}
    assert t._mask_putback(sh) == (11, 11, True)
    mask.fill_(1)                                                            # the reset the old sweep never undid
    pre, now, held = t._mask_putback(sh)
    assert (pre, now, held) == (11, 0, False)
