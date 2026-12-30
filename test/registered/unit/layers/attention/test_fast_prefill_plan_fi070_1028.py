# SPDX-License-Identifier: Apache-2.0
"""formhp-devdraft-fpp070-1028: fast_prefill_plan passes the native plan exactly the fa2 argument tail the INSTALLED FlashInfer's
plan() passes. The image runs FlashInfer 0.7.0, whose fa2 block appends uniform_q_len (20 arguments); the fork's fast_prefill_plan
passed 19 (the 0.6.x tail) and failed in the image. CPU only, a recording native module. Run it against the image's 0.7.0 as well
(red there on 1a80cfdc6: 19 != 20); against 0.6.x the old tail was already right."""

from __future__ import annotations

import inspect
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.attention import flashinfer_backend as fb  # noqa: E402

flashinfer_prefill = pytest.importorskip("flashinfer.prefill")


def _installed_fa2_tail():
    src = inspect.getsource(flashinfer_prefill.BatchPrefillWithPagedKVCacheWrapper.plan)
    block = src[src.find('if self._backend == "fa2":'):].split("self._plan_info", 1)[0]
    return re.findall(r"args\.append\(([^\n]*)\)\s*#\s*(\w+)", block)


def _wrapper(bs=2):
    calls = []
    w = types.SimpleNamespace(
        is_cuda_graph_enabled=True, _backend="fa2", device=torch.device("cpu"),
        _cached_module=types.SimpleNamespace(plan=lambda *a: calls.append(a) or ["plan_info"]),
        _qo_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32), _paged_kv_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32),
        _paged_kv_last_page_len_buf=torch.zeros(bs, dtype=torch.int32), _paged_kv_indices_buf=torch.zeros(64, dtype=torch.int32),
        _float_workspace_buffer=torch.zeros(8, dtype=torch.uint8), _int_workspace_buffer=torch.zeros(8, dtype=torch.uint8),
        _pin_memory_int_workspace_buffer=torch.zeros(8, dtype=torch.uint8), _max_total_num_rows=None,
    )
    return w, calls


def _plan(w, bs=2):
    qo = torch.tensor([0, 8, 16], dtype=torch.int32)[: bs + 1]
    kv = torch.tensor([0, 20, 45], dtype=torch.int32)[: bs + 1]
    fb.fast_prefill_plan(
        w, qo, kv, torch.arange(45, dtype=torch.int32), torch.ones(bs, dtype=torch.int32), 8, 2, 128, 1,
        qo_indptr_host=qo, kv_indptr_host=kv, kv_lens_host=torch.tensor([20, 25], dtype=torch.int32), max_q_len=8, max_kv_len=25)


def test_the_native_plan_gets_the_installed_fa2_tail():
    w, calls = _wrapper()
    _plan(w)
    (args,) = calls
    tail = _installed_fa2_tail()
    assert len(tail) >= 3
    assert len(args) == 16 + len(tail), (len(args), [n for _, n in tail])
    names = [n for _, n in tail]
    got = dict(zip(names, args[16:]))
    assert got["fixed_split_size"] == -1 and got["disable_split_kv"] is False and got["num_colocated_ctas"] == 0
    if "uniform_q_len" in names:  # FlashInfer 0.7.0 (the image)
        assert got["uniform_q_len"] == 0 and len(args) == 20
    assert w._plan_info == ["plan_info"]


def test_an_unknown_tail_argument_refuses_by_name(monkeypatch):
    monkeypatch.setattr(fb, "_FA2_TAIL_NAMES", ("fixed_split_size", "something_new"))
    w, calls = _wrapper()
    with pytest.raises(RuntimeError, match="something_new"):
        _plan(w)
    assert calls == []
