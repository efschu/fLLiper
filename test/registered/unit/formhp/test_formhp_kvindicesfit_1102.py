# SPDX-License-Identifier: Apache-2.0
"""formhp-kvindicesfit-1102: the kv_indices buffer is never smaller than the device lengths beside a side read. CPU only, plain pytest.

230z3 (``gpucore.826``, cuda-gdb): ``create_flashinfer_kv_indices_triton<<<(2,1,1),(128,1,1)>>>`` kv_indices.py:44 ``STG.E`` at 0x7080f2dfffa0 + 0x800, "Device
Unknown Exception (30)": the store crossed the segment end of the kv_indices buffer. The buffer is sized by the HOST sum (seq_lens_sum / prefix mirror), the kernel writes the
DEVICE sum kv_indptr[bs]; beside a side read the host mirror is not the device (family of FI-PLAN-INDPTR; 3b192b85c fixed the plan, not this allocation). Pinned: with the side
guard live the buffer takes the larger sum (named), without it the host size as before (no read-back), the Notaus keeps the host size, and a named device assert stands before
the kernel; both call sites use them.
"""

from __future__ import annotations

import inspect
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.attention import flashinfer_backend as fb


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FLASHINFER_KV_INDICES_FIT", raising=False)
    fb._KV_INDICES_SAID[0] = 0


def _indptr(lens):
    t = torch.zeros(len(lens) + 1, dtype=torch.int32)
    t[1:] = torch.cumsum(torch.tensor(lens), 0)
    return t


def test_repro_230z3_the_device_sum_wins_beside_a_side_read(monkeypatch, caplog):
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    ip = _indptr([220000, 9322])  # the device lengths of 2 seats
    with caplog.at_level(logging.WARNING):
        n = fb._kv_indices_len(220100, ip, 2)  # the host mirror 1222 short (RED before: 220100 was allocated and the kernel wrote 229322)
    assert n == 229322 and any("FORMHP-KVINDICES-FIT" in r.getMessage() and "229322" in r.getMessage() for r in caplog.records)
    assert fb._kv_indices_len(220100, ip, 2, 256) == 229322 + 256  # the extend site's pad stays on top


def test_without_a_side_read_or_with_the_switch_off_the_host_size_stands(monkeypatch):
    ip = _indptr([220000, 9322])
    monkeypatch.setattr(fb, "_side_read_guard", lambda: False)
    assert fb._kv_indices_len(220100, ip, 2) == 220100  # no read-back at all
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    monkeypatch.setenv("FLLIPER_FLASHINFER_KV_INDICES_FIT", "0")
    assert fb._kv_indices_len(220100, ip, 2) == 220100
    monkeypatch.delenv("FLLIPER_FLASHINFER_KV_INDICES_FIT")
    assert fb._kv_indices_len(300000, ip, 2) == 300000  # the host size is already larger: unchanged
    assert fb._kv_indices_len(10, object(), 2) == 10  # unreadable indptr: the host size


def test_the_fit_assert_names_itself_and_only_runs_on_cuda(monkeypatch):
    seen = []
    monkeypatch.setattr(torch, "_assert_async", lambda cond, msg="": seen.append(msg))
    fb._assert_kv_indices_fit(_indptr([5, 5]), torch.empty(10, dtype=torch.int32), 2)  # CPU tensors: no device assert
    assert seen == []

    class _Cuda(torch.Tensor):
        pass

    ip = _indptr([5, 5])
    monkeypatch.setattr(type(ip), "is_cuda", property(lambda self: True), raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fb._assert_kv_indices_fit(ip, torch.empty(10, dtype=torch.int32), 2)
    assert seen and seen[0].startswith("FI-KV-INDICES-FIT")


def test_both_call_sites_use_the_sized_buffer_and_the_assert():
    src = inspect.getsource(fb)
    assert src.count("_kv_indices_len(") >= 3 and src.count("_assert_kv_indices_fit(") >= 3  # def + the two call sites each
    i = src.index("_assert_kv_indices_fit(kv_indptr, kv_indices, bs)")
    assert "create_flashinfer_kv_indices_triton[(bs,)](" in src[i:i + 200]
