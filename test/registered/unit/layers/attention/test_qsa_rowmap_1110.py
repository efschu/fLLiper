# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgap-1110: ``QwenSparseAttnBackend._speculative_row_to_request`` (the eager verify / draft-extend row -> request map) read the
extend lengths from the DEVICE twice per forward: ``repeats.sum().item()`` and a ``torch.repeat_interleave`` without ``output_size`` (the
output length is a device read). With the batch's host lengths (``extend_seq_lens_cpu``) the rows are a host sum and ``output_size`` makes the
interleave sync-free. CPU only, plain pytest, never -n."""

from __future__ import annotations

import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.attention import qwen_sparse_attn_backend as B  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

F = B.QwenSparseAttnBackend._speculative_row_to_request


def _fb(lens, host=True, pad_to=None):
    ext = torch.tensor(lens)
    ns = types.SimpleNamespace(req_pool_indices=torch.arange(len(lens)), extend_seq_lens=ext)
    ns.extend_seq_lens_cpu = list(lens) if host else None
    return ns


class _Spy:
    def __init__(self, monkeypatch):
        self.items = 0
        self.output_sizes = []
        orig_item, orig_ri = torch.Tensor.item, torch.repeat_interleave
        spy = self

        def item(t):
            spy.items += 1
            return orig_item(t)

        def ri(*a, **k):
            spy.output_sizes.append(k.get("output_size"))
            return orig_ri(*a, **k)

        monkeypatch.setattr(torch.Tensor, "item", item)
        monkeypatch.setattr(torch, "repeat_interleave", ri)


def test_same_map_with_and_without_the_host_lengths():
    for lens, rows in (([3, 1, 4], 8), ([3, 1, 4], 11), ([5], 5), ([0, 2, 0, 3], 7)):
        a = F(_fb(lens, host=True), rows)
        b = F(_fb(lens, host=False), rows)
        assert torch.equal(a, b) and a.numel() == rows, (lens, rows)
    assert F(_fb([2, 3]), 7).tolist() == [0, 0, 1, 1, 1, 0, 0]  # padding rows alias request 0


def test_repro_the_device_reads_are_gone_with_the_host_lengths(monkeypatch):
    """RED before: ``.item()`` ran once and the interleave had no output_size."""
    spy = _Spy(monkeypatch)
    F(_fb([3, 1, 4]), 10)
    assert spy.items == 0 and spy.output_sizes == [8], (spy.items, spy.output_sizes)


def test_without_the_host_lengths_the_old_reads_stay(monkeypatch):
    spy = _Spy(monkeypatch)
    F(_fb([3, 1, 4], host=False), 10)
    assert spy.items == 1 and spy.output_sizes == [None]


def test_more_mapped_rows_than_query_rows_still_raises_by_name():
    with pytest.raises(ValueError, match="fewer than the extend mapping"):
        F(_fb([3, 1, 4]), 7)


def test_a_device_host_mirror_is_not_read():
    fb = _fb([3, 1, 4])
    fb.extend_seq_lens_cpu = torch.tensor([3, 1, 4], device="meta")  # not a cpu tensor: _host_ints -> None, the old path
    assert B._host_ints(fb.extend_seq_lens_cpu, 3) is None


def test_the_source_takes_host_rows_and_output_size():
    src = inspect.getsource(F)
    assert '_host_ints(getattr(forward_batch, "extend_seq_lens_cpu", None), batch_size)' in src
    assert '**({} if host_rows is None else {"output_size": host_rows})' in src
    assert src.index("host_rows = None if host_lens is None") < src.index("else int(repeats.sum().item())")
