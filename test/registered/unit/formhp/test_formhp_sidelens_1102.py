# SPDX-License-Identifier: Apache-2.0
"""formhp-sidelens-1102: 230v, the first real side read died after 161 ms: ``QSA-PREFIX-GRAIN rid=a0a37fde prefix=427291 ratio=4 row=0``
and lane P closed. The chunk's own prefix was 149312 (a grain multiple: the scheduler's chunk end was right); the check computes prefix =
seq_lens_cpu[0] - extend_len[0] and read 427355, the length of a running DECODE seat (rid 8ff37cda: prompt 427326 + 29 tokens) -- the side
batch's host length row held another batch's number. The guard compares the batch's host lengths with its own prefix + extend lists before the
forward and at the start of thread B, names a difference and repairs it from the lists."""

from __future__ import annotations

import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.srt import formhp_pdconc as P


def _batch(prefix=149312, ext=64, carried=None, rid="a0a37fde97fa4916a3f0180a1f6f7d5c"):
    n = prefix + ext
    c = n if carried is None else carried
    return types.SimpleNamespace(prefix_lens=[prefix], extend_lens=[ext], seq_lens_cpu=torch.tensor([c], dtype=torch.int64),
                                 seq_lens=torch.tensor([c], dtype=torch.int64), seq_lens_sum=c, reqs=[types.SimpleNamespace(rid=rid)])


def test_the_230v_case_is_named_and_repaired(caplog):
    P._LENS_SAID[0] = 0
    b = _batch(carried=427355)  # a decode seat's length in the side chunk's row
    with caplog.at_level("WARNING"):
        got = P.side_lens_guard(b, "pre")
    assert got == [149376]
    assert b.seq_lens_cpu.tolist() == [149376] and b.seq_lens.tolist() == [149376] and b.seq_lens_sum == 149376
    # and the QSA host check now passes: prefix = seq - extend = 149312 = 4 x 37328
    from flliper.srt.layers.attention.qwen_sparse_attn_backend import qsa_prefix_grain_violations

    fb = types.SimpleNamespace(seq_lens_cpu=b.seq_lens_cpu, extend_seq_lens_cpu=torch.tensor([64]), forward_mode=None)
    assert qsa_prefix_grain_violations(fb, 4, 1) == []
    line = next(r.getMessage() for r in caplog.records if "side lens guard" in r.getMessage())
    assert "427355" in line and "149376" in line and "a0a37fde97fa" in line and "(pre)" in line


def test_an_untouched_batch_is_silent_and_unchanged(caplog):
    P._LENS_SAID[0] = 0
    b = _batch()
    with caplog.at_level("WARNING"):
        assert P.side_lens_guard(b, "pre") == [149376]
    assert not caplog.records and b.seq_lens_cpu.tolist() == [149376]


def test_a_change_between_pre_and_thread_b_is_named_and_restored(caplog):
    P._LENS_SAID[0] = 0
    b = _batch()
    snap = P.side_lens_guard(b, "pre")
    b.seq_lens_cpu[0] = 427355  # the scheduler thread's decode wrote into the shared buffer
    ref = b.seq_lens_cpu  # a ForwardBatch holds the same tensor: the repair is in place
    with caplog.at_level("WARNING"):
        P.side_lens_guard(b, "target start (thread B)", expect=snap)
    assert ref.tolist() == [149376] and any("snapshot" in r.getMessage() and "target start" in r.getMessage() for r in caplog.records)


def test_a_batch_without_host_lists_or_lengths_is_left_alone():
    assert P.side_lens_guard(types.SimpleNamespace(), "pre") is None
    b = types.SimpleNamespace(prefix_lens=None, extend_lens=None, seq_lens_cpu=torch.tensor([5]))
    assert P.side_lens_guard(b, "pre") == [5] and b.seq_lens_cpu.tolist() == [5]


def test_several_rows_and_the_log_is_bounded(caplog):
    P._LENS_SAID[0] = 0
    b = types.SimpleNamespace(prefix_lens=[0, 640, 1280], extend_lens=[64, 64, 64], seq_lens_cpu=torch.tensor([64, 999, 1344]),
                              seq_lens=torch.tensor([64, 999, 1344]), seq_lens_sum=2407, reqs=[])
    with caplog.at_level("WARNING"):
        for _ in range(12):
            b.seq_lens_cpu[1] = 999
            P.side_lens_guard(b, "pre")
    assert b.seq_lens_cpu.tolist() == [64, 704, 1344]
    assert sum(1 for r in caplog.records if "side lens guard" in r.getMessage()) == 8  # named 8 times, then quiet


def test_the_guard_is_wired_into_pre_and_target_of_the_scheduler_side_ops():
    src = inspect.getsource(P.scheduler_side_ops)
    i_pre = src.index("side_lens_guard(batch, \"pre\")")
    assert src.index("sched.future_map.resolve_seq_lens_cpu(batch)") < i_pre < src.index("forward_extend_prepare(batch)")
    assert src.index("def target(batch, t):") < src.index("side_lens_guard(batch, \"target start (thread B)\", expect=t.get(\"lens\"))")
