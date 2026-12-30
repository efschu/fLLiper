# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-DENSECLOCK-FINE): what the attention's segment holds beside its kernel. In the verify's window the backend stores the new K/V rows, makes the blocks of the selected cells
resident (the streamed pool) and then starts the kernel that reads them; until now one number stood for all three. Three marks cut it: ``kv_store``, ``kv_meta`` (the little between the two) and
``kv_resolve``; ``attn`` is the kernel with its merge. The real backend's own functions run here, the kernels are stand-ins that take a known time."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest
import torch

from flliper.srt import formhp_denseclock as dc
from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

US = {"kv_store": 9, "kv_meta": 2, "kv_resolve": 14, "attn": 20}


@pytest.fixture
def rig(monkeypatch):
    t, calls = [100.0], []
    monkeypatch.setattr(dc.time, "perf_counter", lambda: t[0])

    def step(name, us, out=None):
        def run(*a, **k):
            t[0] += us * 1e-6
            calls.append(name)
            return out(*a, **k) if out is not None else None
        return run

    class Backend(be.QwenSparseAttnBackend):
        def __init__(self):                                                        # the pools and the model are not needed for the order of the steps
            self.token_to_kv_pool, self.req_to_token_pool = object(), types.SimpleNamespace(req_to_token=torch.zeros(1, 64, dtype=torch.int32))
            self.dcp_size = 1

        _roll_use = lambda self, layer, fb: None  # noqa: E731
        _kv_effect_pending = lambda self: False  # noqa: E731
        _set_kv_buffer = staticmethod(step("store", US["kv_store"]))
        _kvs_resolve_for_pack = staticmethod(step("resolve", US["kv_resolve"], lambda layer, topk, lens, rows, reader_masks=False: ("map", topk)))

        def _forward_paged_attention(self, q, layer, fb, topk):                    # the way to the direct verify, its metadata at hand
            t[0] += US["kv_meta"] * 1e-6
            meta = types.SimpleNamespace(row_req_pool_indices=torch.zeros(q.shape[0], dtype=torch.int64), sequence_lengths=torch.full((q.shape[0],), 32))
            return self._forward_verify_int8_direct(q, None, None, layer, fb, meta, topk, None)

    monkeypatch.setattr(be._verify_direct, "qsa_verify_int8_direct", step("kernel", US["attn"], lambda q, *a, **k: (calls.append(k["page_table"]), q)[1]))
    streams = [object()]
    monkeypatch.setattr(be._kvstream, "pool_streams", lambda pool: streams[0])
    b, layer = Backend(), types.SimpleNamespace(tp_q_head_num=2, head_dim=8, scaling=1.0, layer_id=3)
    q = torch.randn(4, 16)
    fb = types.SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)

    def window():
        return b._forward_extend_impl(q, q, q, layer, fb, topk_indices=torch.zeros(4, 5, dtype=torch.int64))

    yield types.SimpleNamespace(t=t, calls=calls, window=window, streams=streams, q=q)
    dc._ARMED = None


def _clock(kinds=("gdn", "gdn", "gdn", "attn")):
    return dc.DenseClock(cuda=False), kinds


def _sample(c, kinds, rig, monkeypatch):
    c.arm()
    for i, kind in enumerate(kinds):
        dc.dense_mark("in", i, kind)
        dc.dense_mark("hc_attn")
        if kind == "attn":
            dc.dense_mark("~qkv")
            rig.out = rig.window()
            dc.dense_mark("~attn")
        for seg in dc.SEGMENTS[dc.SEGMENTS.index("block"):]:
            rig.t[0] += 1e-6
            dc.dense_mark(seg)
    c.disarm()
    assert c.read_sample(True)
    return c._recs[-1]


def test_the_attention_is_cut_into_store_resolve_and_kernel(rig, monkeypatch):
    c, kinds = _clock()
    rec = _sample(c, kinds, rig, monkeypatch)
    got = {k[len("~attn_block."):]: round(v[0], 3) for k, v in rec.items() if k.startswith("~attn_block.")}
    assert got == {"qkv": 0.0, "end": 1.0, **{k: float(v) for k, v in US.items()}}
    assert rig.calls == ["store", "resolve", "kernel", "map"] and torch.equal(rig.out, rig.q.reshape(4, -1))
    line = dc.format_fine_line(0, [rec])
    at = [line.index(f"attn_block.{k}_us=") for k in ("qkv", "kv_store", "kv_meta", "kv_resolve", "attn", "end")]
    assert at == sorted(at)
    assert round(rec["attn_block"][0], 3) == sum(US.values()) + 1.0                 # the segment itself is what it was


def test_a_pool_on_the_card_has_no_resolve_and_no_mark_of_it(rig, monkeypatch):
    rig.streams[0] = None
    c, kinds = _clock()
    rec = _sample(c, kinds, rig, monkeypatch)
    got = {k[len("~attn_block."):]: round(v[0], 3) for k, v in rec.items() if k.startswith("~attn_block.")}
    assert got == {"qkv": 0.0, "end": 1.0, "kv_store": 9.0, "attn": 22.0} and rig.calls == ["store", "kernel", None]


def test_outside_the_capture_nothing_is_marked(rig):
    assert dc._ARMED is None
    assert torch.equal(rig.window(), rig.q.reshape(4, -1)) and rig.calls == ["store", "resolve", "kernel", "map"]
