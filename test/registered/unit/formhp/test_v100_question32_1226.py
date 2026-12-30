# SPDX-License-Identifier: Apache-2.0
"""v100-1226 (FORMHP-PASS-SKETCH, scores32): the pass's last row asks a sparse layer's blocks once more with a question that is rounded nowhere; the sketch keeps both questions and both rows of numbers. Real:
the indexer with its projection, norm and rotation, its choice in slices, the sketch and its entries. CPU only."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from test_formhp_graph_window_v1025 import attach, world  # noqa: E402,F401
from test_formhp_v100_f4_compress_1109 import HEAD_DIM, HIDDEN, ROPE_BASE, _host_context, _host_indexer  # noqa: E402,F401
from test_v100_pass_sketch_1225 import files  # noqa: E402,F401
from test_v100_pass_tally_1225 import ROWS, rig  # noqa: E402,F401

from flliper.srt import formhp_pass_sketch as S  # noqa: E402
from flliper.srt import formhp_pass_tally as T  # noqa: E402
from flliper.srt.layers.attention.qsa import mqa  # noqa: E402
from flliper.srt.layers.attention.qsa import qsa_indexer as Q  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HEADS, KEYS, N = 4, 700, 5
EPS = 1e-6


@pytest.fixture
def indexer():
    """The real one in BF16, its projection and the weight of its norm drawn at random."""
    idx, g = _host_indexer(torch.bfloat16), torch.Generator().manual_seed(4)
    idx.layer_id, idx.rotary_emb = 15, _host_indexer(torch.float32).rotary_emb                # (the server's table of the rotation is in FP32)
    with torch.no_grad():
        idx.index_qk_proj.weight.copy_(torch.randn(idx.index_qk_proj.weight.shape, generator=g) * 0.1)
        idx.q_layernorm._weight_loader(idx.q_layernorm.weight, (torch.randn(HEAD_DIM, generator=g) * 0.2).to(idx.q_layernorm.weight.dtype))
    return idx


def _rows(n=N, seed=6):
    """(near the start: the module's table of the rotation is made in FP32, further on its angles are what lies apart)"""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, HIDDEN, generator=g) * 2).to(torch.bfloat16), torch.arange(40, 40 + n)


@torch.no_grad()
def reference(idx, x, at):
    """The question of one row in FP64, written down on its own: projection, root-mean-square norm with weight 1 + w, rotation of the two halves."""
    w = idx.index_qk_proj.weight.double()[: HEADS * HEAD_DIM]
    y = (w @ x.double()).view(HEADS, HEAD_DIM)
    y = y / (y.square().mean(-1, keepdim=True) + EPS).sqrt() * (1.0 + idx.q_layernorm.weight.double())
    inv = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
    c, s, a, b = torch.cos(at * inv), torch.sin(at * inv), y[:, : HEAD_DIM // 2], y[:, HEAD_DIM // 2:]
    return torch.cat([a * c - b * s, b * c + a * s], -1)


def _off(a, b):
    return float((a.double() - b).norm() / b.norm())


def test_the_question_is_the_exact_one_and_the_layers_own_lies_a_rounding_away(indexer):
    x, at = _rows()
    want = reference(indexer, x[-1], int(at[-1]))
    got = S.question32(indexer, x[-1:], at[-1:])
    assert got.dtype is torch.float32 and got.shape == (1, HEADS, HEAD_DIM) and _off(got[0], want) < 1e-4        # (the rotation's table is an FP32 one)
    own = indexer.project_qk(x, at)[0][-1].to(torch.bfloat16)                               # (on the card the kernel behind the projection stores a BF16)
    assert 1e-3 < _off(own, want) < 1e-2


def test_the_module_is_left_as_it_was(indexer):
    x, at = _rows()
    indexer.apply_rope(at, torch.zeros(N, HEADS, HEAD_DIM))
    left = indexer.rotary_emb.position_cos, indexer.rotary_emb.position_sin
    S.question32(indexer, x[-1:], at[-1:])
    assert indexer.rotary_emb.position_cos is left[0] and indexer.rotary_emb.position_sin is left[1]


def test_the_numbers_are_the_scoring_kernels(indexer):
    g = torch.Generator().manual_seed(8)
    q, keys = torch.randn(HEADS, HEAD_DIM, generator=g), torch.randn(KEYS, 1, HEAD_DIM, generator=g)
    want = mqa.torch_qsa_mqa_prefill(q[None], keys, torch.zeros(1, dtype=torch.int32), torch.full((1,), KEYS, dtype=torch.int32))[0]
    for step in (16384, 96):
        assert torch.allclose(S.scores32(q, keys, step), want, rtol=1e-5)


def _forward(idx, x, at, keys):
    """The indexer's own forward of a prompt pass; the store of the new keys and the pool are not of interest here."""
    rows = int(x.shape[0])
    idx.update_key_state_and_compress = lambda *a, **kw: None
    meta = types.SimpleNamespace(get_token_to_batch_idx=lambda: torch.zeros(rows, dtype=torch.long), pending_ring_slots=torch.zeros(rows, dtype=torch.long), token_to_kv_pool=None, compress_member_rows=None,
                                 get_prefill_mqa_inputs=lambda layer, pos: (keys, torch.zeros(rows, dtype=torch.int32), torch.full((rows,), KEYS, dtype=torch.int32), torch.tensor([4 * KEYS])))
    return idx.forward_cuda(x, at, types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, positions=at), meta)


def _pass(idx, monkeypatch, x, at, slices=2):
    monkeypatch.setattr(Q, "_qsa_prefill_row_chunk_size", lambda *a: slices)
    T._HERE.p, T._HERE.batch = None, dict(head=dict(rids=["probe-x"]), states=[], pool=None, slots=None)
    p = T.window(True, 0, 0, 0, ROWS, 2)
    keys = (torch.randn(KEYS, 1, HEAD_DIM, generator=torch.Generator().manual_seed(9))).to(torch.bfloat16)
    out = _forward(idx, x, at, keys)
    T._HERE.p = T._HERE.batch = None
    return out, p, keys, {n: v for n, layer, _c, v in T._entries(p) if layer == 15}


@pytest.mark.parametrize("slices", [2, 5, 64])
def test_a_pass_keeps_both_questions_and_both_rows_of_numbers(indexer, files, monkeypatch, slices):  # noqa: F811
    x, at = _rows()
    _out, p, keys, got = _pass(indexer, monkeypatch, x, at, slices)
    assert not p.failed, p.failed
    want = reference(indexer, x[-1], int(at[-1]))
    assert _off(torch.from_numpy(got["question32"].copy()).view(HEADS, HEAD_DIM), want) < 1e-4 and _off(torch.from_numpy(got["question"].copy()).view(HEADS, HEAD_DIM), want) < 1e-2
    exact = (torch.relu(keys[:, 0].double() @ want.T).sum(-1) / HEAD_DIM ** 0.5).numpy()
    a, b = got["scores"][0], got["scores32"][0]
    assert a.shape == b.shape == (KEYS,) and np.abs(b - exact).max() < 0.1 * np.abs(a - exact).max(), "the question's roundings are gone from the numbers"


def test_without_a_sketch_the_choice_is_the_same_and_nothing_is_asked_twice(indexer, files, monkeypatch):  # noqa: F811
    x, at = _rows()
    with_, _p, keys, _got = _pass(indexer, monkeypatch, x, at)
    monkeypatch.setattr(S, "question32", lambda *a: pytest.fail("no pass is being looked at"))
    assert torch.equal(_forward(indexer, x, at, keys), with_)


def test_a_question_that_cannot_be_made_costs_the_pass_nothing(indexer, files, monkeypatch):  # noqa: F811
    x, at = _rows()
    want = _pass(indexer, monkeypatch, x, at)[0]
    monkeypatch.setattr(S, "question32", lambda *a: (_ for _ in ()).throw(TypeError("the questions' projection lies in torch.float8_e4m3fn")))
    out, p, _keys, got = _pass(indexer, monkeypatch, x, at)
    assert torch.equal(out, want) and "scores32" not in got and "scores" in got and "float8" in str(p.failed)
