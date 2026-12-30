# SPDX-License-Identifier: Apache-2.0
"""formhp-kvindicesfit2-1102 (review 16 of kvindicesfit): beside a side read the decode PLAN must see the same indptr the kernels read.

kvindicesfit (25b3b7952) sized the kv_indices buffer by the device sum, but the decode plan (``fast_decode_plan``) still scheduled from
``global_override_indptr_cpu`` = the HOST mirror (``cumsum(seq_lens_cpu)``, or the replay's ``indptr_cpu_whole[i]``) while the kernels read
the DEVICE ``kv_indptr``. Fix: under ``_side_read_guard()`` the whole ``kv_indptr[:bs+1]`` is read back once and passed as the override.
Also: ``_kv_indices_len`` (both call sites) takes no host read while the stream is capturing. CPU only, plain pytest.
"""

from __future__ import annotations

import functools
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.attention import flashinfer_backend as fb


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FLASHINFER_KV_INDICES_FIT", raising=False)
    fb._KV_INDICES_SAID[0] = 0
    if hasattr(fb, "_PLAN_INDPTR_SAID"):
        fb._PLAN_INDPTR_SAID[0] = 0


class _NoKernel:
    """The kv_indices kernel is not under test (its launch needs a GPU): a launcher that does nothing."""

    def __getitem__(self, grid):
        return lambda *a, **k: None


def _updater(monkeypatch, seen):
    """The REAL FlashInferIndicesUpdaterDecode.call_begin_forward on stand-ins: a wrapper whose begin_forward is the fast_decode_plan partial
    (recorded), CPU buffers, the kernel launch stubbed."""
    monkeypatch.setattr(fb, "create_flashinfer_kv_indices_triton", _NoKernel())
    monkeypatch.setattr(fb, "fast_decode_plan", lambda wrapper, *a, **k: seen.append(k.get("global_override_indptr_cpu")), raising=False)
    u = object.__new__(fb.FlashInferIndicesUpdaterDecode)
    u.attn_backend = types.SimpleNamespace(uneven_dcp=False, _wl_chunk_block_size=0)
    u.req_to_token = torch.zeros(4, 64, dtype=torch.int32)
    u.kv_last_page_len = torch.ones(8, dtype=torch.int32)
    u.num_qo_heads, u.num_kv_heads, u.head_dim = 8, 2, 64
    u.data_type = u.q_data_type = torch.bfloat16
    wrapper = types.SimpleNamespace(is_cuda_graph_enabled=True, _paged_kv_indices_buf=torch.zeros(64, dtype=torch.int32))
    wrapper.begin_forward = functools.partial(fb.fast_decode_plan, wrapper)
    return u, wrapper


def _call(u, wrapper, device_lens, host_lens):
    kv_indptr = torch.zeros(8, dtype=torch.int32)
    u.call_begin_forward(
        wrapper,
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor(device_lens, dtype=torch.int32),  # the DEVICE lengths the kernel reads
        int(sum(host_lens)),
        kv_indptr,
        None,
        None,
        torch.tensor(host_lens, dtype=torch.int32),  # the HOST mirror: smaller beside a side read
    )


def test_beside_a_side_read_the_plan_takes_the_device_indptr(monkeypatch, caplog):
    seen = []
    u, w = _updater(monkeypatch, seen)
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    with caplog.at_level(logging.WARNING):
        _call(u, w, device_lens=[7, 9], host_lens=[7, 5])
    assert seen[0].tolist() == [0, 7, 16]  # RED on 25b3b7952: [0, 7, 12], the host cumsum, while the kernel read 16
    assert any("FORMHP-PLAN-INDPTR-DEVICE" in r.getMessage() for r in caplog.records)


def test_without_a_side_read_or_with_an_exact_mirror_nothing_changes(monkeypatch, caplog):
    seen = []
    u, w = _updater(monkeypatch, seen)
    monkeypatch.setattr(fb, "_side_read_guard", lambda: False)
    _call(u, w, device_lens=[7, 9], host_lens=[7, 5])
    assert seen[0].tolist() == [0, 7, 12]  # the host override as before: no read-back, no behaviour change off the side read
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    with caplog.at_level(logging.WARNING):
        _call(u, w, device_lens=[7, 9], host_lens=[7, 9])
    assert seen[1].tolist() == [0, 7, 16] and not any("PLAN-INDPTR-DEVICE" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv("FLLIPER_FLASHINFER_KV_INDICES_FIT", "0")
    _call(u, w, device_lens=[7, 9], host_lens=[7, 5])
    assert seen[2].tolist() == [0, 7, 12]  # the Notaus


def test_device_plan_indptr_unit(monkeypatch):
    ip = torch.tensor([0, 3, 9, 20], dtype=torch.int32)
    cur = torch.tensor([0, 3, 7, 12], dtype=torch.int32)
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    assert fb._device_plan_indptr(ip, 3, cur).tolist() == [0, 3, 9, 20]
    assert fb._device_plan_indptr(ip, 3, None).tolist() == [0, 3, 9, 20]  # no host override at all: the device's
    assert fb._device_plan_indptr(ip, 3, ip.clone()) is not None
    monkeypatch.setattr(fb, "_stream_capturing", lambda: True)
    assert fb._device_plan_indptr(ip, 3, cur) is cur  # a capture takes no host read
    monkeypatch.setattr(fb, "_stream_capturing", lambda: False)
    assert fb._device_plan_indptr(object(), 3, cur) is cur  # unreadable: unchanged


class _CountingIndptr:
    reads = 0

    def __getitem__(self, i):
        type(self).reads += 1
        return torch.tensor(5)


def test_kv_indices_len_takes_no_host_read_while_capturing(monkeypatch):
    """Review SHOULD: the prefill site (and decode) called .item() without a capture check."""
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    monkeypatch.setattr(fb, "_stream_capturing", lambda: True, raising=False)
    _CountingIndptr.reads = 0
    assert fb._kv_indices_len(10, _CountingIndptr(), 2, 256) == 266
    assert _CountingIndptr.reads == 0  # RED before: the scalar was read inside a capture
    monkeypatch.setattr(fb, "_stream_capturing", lambda: False)
    assert fb._kv_indices_len(3, _CountingIndptr(), 2) == 5 and _CountingIndptr.reads == 1


def test_the_plan_call_site_goes_through_the_helper():
    import inspect

    src = inspect.getsource(fb.FlashInferIndicesUpdaterDecode.call_begin_forward)
    assert "_device_plan_indptr(kv_indptr, bs, global_override_indptr_cpu)" in src


# ---------------------------------------------------------------------------------------------------------------------------------
# review 20 (a): the PREFILL plan too -- _p_nosync_host_indptrs returns None beside a side read
# ---------------------------------------------------------------------------------------------------------------------------------
def _nosync(seq, pre, paged):
    return fb._p_nosync_host_indptrs(len(seq), torch.tensor(seq), torch.tensor(pre), torch.tensor(paged), int(sum(paged)))


def test_prefill_plan_reads_the_device_indptr_beside_a_side_read(monkeypatch):
    monkeypatch.setattr(fb, "_side_read_guard", lambda: False)
    assert _nosync([10, 7], [0, 3], [10, 7]) is not None  # the host plan as before when no side read is live
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    assert _nosync([10, 7], [0, 3], [10, 7]) is None  # RED on 9009426a4: the HOST indptrs, while the kernels read the device's
    monkeypatch.setenv("FLLIPER_FLASHINFER_KV_INDICES_FIT", "0")
    assert _nosync([10, 7], [0, 3], [10, 7]) is not None  # the Notaus


def test_the_prefill_call_site_handles_none():
    import inspect

    src = inspect.getsource(fb.FlashInferIndicesUpdaterPrefill.call_begin_forward)
    assert "nosync_host = _p_nosync_host_indptrs(" in src and "if nosync_host is None:" in src  # None = the stock device plan
