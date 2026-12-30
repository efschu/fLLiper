# SPDX-License-Identifier: Apache-2.0
"""formhp-h2-1105 (H-1ms H2, FORMHP-LBW): the MTP / NEXTN (EAGLE v2) decode round launches before it waits -- and a launch
ahead of round N's result never computes on stale lengths or pages. CPU only.

Pinned (Gefahrrichtung of the brief: "a verify launched early must never compute on stale lengths / pages -- accept, KV write
positions, rollback"):
  * the round's reservation (``eagle_prepare_for_decode``) is >= every position verify N+1 writes, for EVERY accept round N
    may still commit behind the host (worst case: the in-flight verify accepts all, this verify writes all) -- and that
    reservation, not a stale length, is what the draft input carries as the bound;
  * the bound rides draft input -> verify input in ``_forward_decode_round`` (same round, same requests);
  * a changed request set (``filter_batch`` / ``merge_batch``) drops it -- a merged request outside the reservation never
    gets a too-small bound;
  * the RoPE fill takes the bound with NO device read, and its maximum (one row's bound is not the batch's);
  * the switch off = no bound anywhere (the old slack + device read path);
  * the scheduler's length resolve on the GPU-only path waits for round N's publish ON THE STREAM before it gathers, never on
    the host, and leaves no host mirror (the verify reads the exact device lengths);
  * the verdict names NATIVE / BLOCKED (with the asking backend).

Mutants named in the tests: bound = the pre-reserve allocation (cur), reserve without the commit-lag term, merge keeps the
bound, filter keeps the bound, RoPE takes min instead of max, carry not called, switch off still binds, resolve gathers
before the publish wait.
"""
from __future__ import annotations

import ast
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.speculative import formhp_lbw as lbw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(lbw.ENV, raising=False)
    lbw.reset_for_tests()
    yield
    lbw.reset_for_tests()


# ------------------------------------------------------------------------------------------------ the reservation as bound
def _sa(steps=3, topk=1, draft_tokens=4, page_size=1, overlap=True):
    from flliper.srt.server_args import ServerArgs

    sa = ServerArgs(model_path="dummy")
    sa.speculative_algorithm = "EAGLE"  # NEXTN is resolved to EAGLE by the server args
    sa.speculative_num_steps = steps
    sa.speculative_eagle_topk = topk
    sa.speculative_num_draft_tokens = draft_tokens
    sa.speculative_adaptive = False
    sa.speculative_cross_algorithm = False
    sa.page_size = page_size
    sa.disable_overlap_schedule = not overlap
    return sa


class _Req:
    def __init__(self, committed, allocated, idx):
        self.kv_committed_len = committed
        self.kv_allocated_len = allocated
        self.decode_batch_idx = 0
        self.req_pool_idx = idx


def _batch(reqs, spec_info):
    pen = types.SimpleNamespace(is_required=False)
    return types.SimpleNamespace(
        reqs=reqs, spec_info=spec_info, maybe_evict_swa=lambda: None, batch_size=lambda: len(reqs),
        sampling_info=types.SimpleNamespace(penalizer_orchestrator=pen),
        token_to_kv_pool_allocator=types.SimpleNamespace(page_size=1), tree_cache=None,
        req_to_token_pool=types.SimpleNamespace(req_to_token=torch.zeros((8, 4096), dtype=torch.int32)),
        req_pool_indices=torch.arange(len(reqs)), device="cpu")


def _prepare(monkeypatch, reqs, sa, spec_info=None):
    from flliper.srt.mem_cache import common
    from flliper.srt.speculative import eagle_utils, spec_utils

    monkeypatch.setattr(eagle_utils, "get_alloc_reserve_per_decode", lambda: common.get_alloc_reserve_per_decode(sa))
    monkeypatch.setattr(eagle_utils, "alloc_token_slots", lambda cache, n: torch.zeros((n,), dtype=torch.int64))
    monkeypatch.setattr(eagle_utils, "check_req_to_token_row", lambda *a, **k: None)
    monkeypatch.setattr(spec_utils, "assign_req_to_token_pool_func", lambda *a, **k: None)
    spec = spec_info if spec_info is not None else types.SimpleNamespace(kv_reserve_bound_cpu=None)
    b = _batch(reqs, spec)
    eagle_utils.eagle_prepare_for_decode(b)
    return b


def test_bound_is_the_reservation_and_covers_every_write_of_the_launched_verify(monkeypatch):
    sa = _sa()
    D = int(sa.speculative_num_draft_tokens)
    # host view lags one verify (overlap): the device length is committed + whatever round N accepts (1..D)
    reqs = [_Req(100, 100, 0), _Req(37, 41, 1), _Req(5000, 5003, 2)]
    b = _prepare(monkeypatch, reqs, sa)
    bound = b.spec_info.kv_reserve_bound_cpu
    assert bound is not None
    assert bound.tolist() == [r.kv_allocated_len for r in reqs]   # the reservation, not a length
    for r, nxt in zip(reqs, bound.tolist()):
        for accept in range(0, D + 1):            # round N may still commit 0..D behind the host
            dev_seq = r.kv_committed_len + accept
            # verify N+1 writes [dev_seq, dev_seq + D); the draft writes topk*steps from dev_seq
            assert nxt >= dev_seq + D, (r.kv_committed_len, accept, nxt)
            assert nxt >= dev_seq + sa.speculative_eagle_topk * sa.speculative_num_steps


def test_shaved_reserve_is_caught(monkeypatch):
    """Mutant 'reserve without the commit-lag term': the same checks must go red (this direction CAN fail)."""
    from flliper.srt.mem_cache import common

    sa = _sa()
    D = int(sa.speculative_num_draft_tokens)
    monkeypatch.setattr(common, "get_commit_lag_per_decode", lambda server_args=None: 0)
    reqs = [_Req(100, 100, 0)]
    b = _prepare(monkeypatch, reqs, sa)
    nxt = int(b.spec_info.kv_reserve_bound_cpu.max())
    assert nxt < 100 + D + D   # the worst case (accept D, then write D) does not fit any more -> the guard above would fire


def test_switch_off_binds_nothing(monkeypatch):
    monkeypatch.setenv(lbw.ENV, "0")
    lbw.reset_for_tests()
    b = _prepare(monkeypatch, [_Req(10, 10, 0)], _sa())
    assert b.spec_info.kv_reserve_bound_cpu is None
    dst = types.SimpleNamespace(kv_reserve_bound_cpu="stale")
    lbw.carry_bound(types.SimpleNamespace(kv_reserve_bound_cpu=torch.tensor([9])), dst)
    assert dst.kv_reserve_bound_cpu is None


# ------------------------------------------------------------------------------------------------ request set changes
def _draft_input(bound, fi):
    from flliper.srt.speculative.eagle_info import EagleDraftInput

    return EagleDraftInput(future_indices=fi, kv_reserve_bound_cpu=bound)


def test_merge_drops_the_bound():
    a = _draft_input(torch.tensor([50, 60], dtype=torch.int32), torch.tensor([0, 1]))
    other = _draft_input(torch.tensor([9000], dtype=torch.int32), torch.tensor([2]))
    a.merge_batch(other)
    assert a.kv_reserve_bound_cpu is None       # 60 would be far below the merged request's reach (9000)


def test_filter_drops_the_bound():
    a = _draft_input(torch.tensor([50, 60], dtype=torch.int32), torch.tensor([0, 1]))
    a.filter_batch(torch.tensor([1]))
    assert a.kv_reserve_bound_cpu is None
    assert a.future_indices.tolist() == [1]


def test_verify_input_has_the_field():
    from flliper.srt.speculative.eagle_info import EagleVerifyInput

    assert "kv_reserve_bound_cpu" in EagleVerifyInput.__dataclass_fields__


def test_round_carries_the_bound_to_the_verify_input():
    """Mutant 'carry not called': the round must hand the draft input's bound to the verify input before the verify."""
    from flliper.srt.speculative import eagle_worker_v2 as ew

    src = inspect.getsource(ew.EAGLEWorkerV2._forward_decode_round)
    tree = ast.parse(src.lstrip() if not src.startswith("def") else src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "carry_bound"]
    assert calls, "_forward_decode_round no longer carries the bound"
    verify_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr in ("verify", "_verify_forward")]   # D4-E2: the round runs _verify_forward, then _mtp_round_tail
    assert verify_calls and min(c.lineno for c in calls) < min(v.lineno for v in verify_calls)
    # and the draft input it carries from is the batch's spec_info BEFORE the verify input replaces it
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "draft_input"
                                                                              for t in n.targets)]
    assert assigns and min(a.lineno for a in assigns) < min(c.lineno for c in calls)


def test_carry_copies_the_object():
    t = torch.tensor([7, 9], dtype=torch.int32)
    dst = types.SimpleNamespace(kv_reserve_bound_cpu=None)
    lbw.carry_bound(types.SimpleNamespace(kv_reserve_bound_cpu=t), dst)
    assert dst.kv_reserve_bound_cpu is t


# ------------------------------------------------------------------------------------------------ the RoPE fill
class _NoRead:
    """A device length tensor that must not be read (any read = the sync this package removes)."""

    def numel(self):
        return 3

    def max(self):
        raise AssertionError("device read of seq_lens")


def _runner(tick=100):
    from flliper.srt.model_executor.model_runner import ModelRunner

    r = types.SimpleNamespace(server_args=types.SimpleNamespace(speculative_num_draft_tokens=4), _rope_bound_tick=tick,
                              ROPE_NO_MIRROR_READ_EVERY=ModelRunner.ROPE_NO_MIRROR_READ_EVERY)
    return r, ModelRunner._rope_needed_without_mirror


def test_rope_takes_the_bound_without_a_device_read():
    r, fn = _runner()
    spec = types.SimpleNamespace(kv_reserve_bound_cpu=torch.tensor([300, 9100, 41], dtype=torch.int32))
    fb = types.SimpleNamespace(spec_info=spec, seq_lens=_NoRead())
    assert fn(r, fb) == 9100                  # the batch's maximum (mutant min -> 41: a row read past the cache)
    assert lbw.stats()["rope_bound"] == 1
    assert lbw.stats()["rope_device_reads"] == 0


def test_rope_without_bound_keeps_the_old_path_and_counts_its_read():
    r, fn = _runner()
    fb = types.SimpleNamespace(spec_info=types.SimpleNamespace(kv_reserve_bound_cpu=None),
                               seq_lens=torch.tensor([5, 77, 12]))
    assert fn(r, fb) == 77
    assert lbw.stats()["rope_device_reads"] == 1


def test_dflash_bound_still_wins():
    r, fn = _runner()
    spec = types.SimpleNamespace(nxt_kv_lens_cpu=torch.tensor([11, 12]), kv_reserve_bound_cpu=torch.tensor([99]))
    assert fn(r, types.SimpleNamespace(spec_info=spec, seq_lens=_NoRead())) == 12


# ------------------------------------------------------------------------------------------------ the length resolve
class _Ev:
    def __init__(self, log):
        self.log = log

    def wait(self, *a):
        self.log.append("stream_wait")

    def synchronize(self):
        self.log.append("HOST_SYNC")


def test_gpu_only_resolve_waits_on_the_stream_before_it_gathers(monkeypatch):
    from flliper.srt.managers import overlap_utils as ou
    from flliper.srt.speculative import spec_batch_probe

    log = []
    fm = ou.FutureMap.__new__(ou.FutureMap)
    fm.publish_ready = _Ev(log)
    fm.needs_cpu_seq_lens = False
    fm.new_seq_lens_buf = torch.tensor([0, 101, 205, 33], dtype=torch.int64)   # round N's published (exact) lengths
    fm.req_pool_size, fm.max_context_len = 4, 1 << 20
    fm._publish_fresh = True
    monkeypatch.setattr(spec_batch_probe, "probe", lambda tag, b, **k: log.append(("gather", b.seq_lens.tolist())))
    batch = types.SimpleNamespace(spec_info=types.SimpleNamespace(future_indices=torch.tensor([2, 1])),
                                  seq_lens=torch.tensor([1, 1]), seq_lens_cpu=torch.tensor([1, 1]), seq_lens_sum=2)
    fm.resolve_seq_lens_cpu(batch)
    assert log[0] == "stream_wait" and log[1] == ("gather", [205, 101])
    assert "HOST_SYNC" not in log
    assert batch.seq_lens_cpu is None and batch.seq_lens_sum is None   # no stale host mirror reaches the verify


# ------------------------------------------------------------------------------------------------ the verdict
class _B:
    def __init__(self, needs):
        self.needs_cpu_seq_lens = needs


class _W:
    def __init__(self, *flags):
        self.spec_v2_attn_backends = tuple(_B(f) for f in flags)


def test_verdict_native_and_blocked():
    sa = types.SimpleNamespace(enable_two_batch_overlap=False, speculative_algorithm="NEXTN")
    line = lbw.verdict(_W(False, False, False), sa)
    assert "NATIVE" in line and "RoPE bound = the reservation" in line
    line = lbw.verdict(_W(False, True, False), sa)
    assert "BLOCKED" in line and "_B" in line


def test_maybe_verdict_once_then_counts(caplog):
    w = _W(False)
    with caplog.at_level("INFO"):
        lbw.maybe_verdict(w, None)
        lbw.maybe_verdict(w, None)
    assert sum(1 for r in caplog.records if lbw.MARK in r.getMessage()) == 1
    assert lbw.stats()["rounds"] == 2
