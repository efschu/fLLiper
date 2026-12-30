# SPDX-License-Identifier: Apache-2.0
"""formhp-draftq-1030: the offline draft-quant KLD script (devtools/formhp_draft_quant_kld.py) on a tiny random
DFlash2 drafter, CPU only, no checkpoint.

Pins: bf16 vs bf16 is exactly 0 (KLD, top-1, path); every quant mode moves the output (finite, > 0) and its agreement
metrics stay in [0, 1]; the attention stub equals a naive per-query loop (GQA, sliding window, causal / non-causal);
the context materialisation is the worker's (kv_proj_only -> k_norm -> rope) and the stub is on every layer.
"""

import importlib.util
import math
import os
from types import SimpleNamespace

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_SPEC = importlib.util.spec_from_file_location("formhp_draft_quant_kld",
                                               os.path.join(_ROOT, "devtools", "formhp_draft_quant_kld.py"))
kld = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(kld)

HIDDEN, LAYERS, VOCAB, HEAD_DIM, QH, KVH, INTER = 128, 2, 640, 16, 8, 4, 256
FEATS, GROUP, TAPS, MASK, TOPK = 3, 16, 2, VOCAB - 1, 4
BF = torch.bfloat16


def _config():
    return SimpleNamespace(
        architectures=["DFlash2DraftModel"], attention_bias=False, hidden_size=HIDDEN, num_hidden_layers=LAYERS,
        vocab_size=VOCAB, num_attention_heads=QH, num_key_value_heads=KVH, head_dim=HEAD_DIM,
        intermediate_size=INTER, hidden_act="silu", rms_norm_eps=1e-6, max_position_embeddings=4096,
        rope_parameters={"rope_theta": 10000, "rope_type": "default"}, layer_types=["sliding_attention"] * LAYERS,
        sliding_window=2048, use_sliding_window=True, is_causal=False, model_type="qwen3", num_target_layers=8,
        dtype="bfloat16", tie_word_embeddings=False,
        dflash_config={"block_size": 8, "conv_group_size": GROUP, "conv_kernel_size": TAPS, "mask_token_id": MASK,
                       "selector_rank": 8, "selector_top_k": TOPK, "target_layer_ids": [1, 3, 5]})


def _checkpoint(seed=0):
    g = torch.Generator().manual_seed(seed)

    def r(*shape, scale=0.05):
        return (torch.randn(*shape, generator=g) * scale).to(BF)

    w = {"fc.weight": r(HIDDEN, FEATS * HIDDEN), "hidden_norm.weight": (1 + r(HIDDEN)), "norm.weight": (1 + r(HIDDEN)),
         "candidate_selector.predecessor_codebook": r(VOCAB, 8, scale=0.5),
         "candidate_selector.successor_codebook": r(VOCAB, 8, scale=0.5),
         "candidate_selector.hidden_projection.weight": r(8, HIDDEN)}
    for i in range(LAYERS):
        p = f"layers.{i}"
        w[f"{p}.input_layernorm.weight"] = 1 + r(HIDDEN)
        w[f"{p}.post_attention_layernorm.weight"] = 1 + r(HIDDEN)
        w[f"{p}.self_attn.q_proj.weight"] = r(QH * HEAD_DIM, HIDDEN, scale=0.1)
        w[f"{p}.self_attn.k_proj.weight"] = r(KVH * HEAD_DIM, HIDDEN, scale=0.1)
        w[f"{p}.self_attn.v_proj.weight"] = r(KVH * HEAD_DIM, HIDDEN, scale=0.1)
        w[f"{p}.self_attn.o_proj.weight"] = r(HIDDEN, QH * HEAD_DIM, scale=0.1)
        w[f"{p}.self_attn.q_norm.weight"] = 1 + r(HEAD_DIM)
        w[f"{p}.self_attn.k_norm.weight"] = 1 + r(HEAD_DIM)
        w[f"{p}.mlp.gate_proj.weight"] = r(INTER, HIDDEN, scale=0.1)
        w[f"{p}.mlp.up_proj.weight"] = r(INTER, HIDDEN, scale=0.1)
        w[f"{p}.mlp.down_proj.weight"] = r(HIDDEN, INTER, scale=0.1)
        for conv in ("attention_conv", "mlp_conv"):
            w[f"{p}.{conv}.base_kernel"] = r(2, TAPS, HIDDEN, scale=0.3)
            w[f"{p}.{conv}.kernel_projection.weight"] = r(2 * TAPS * (HIDDEN // GROUP), HIDDEN)
    return w


@pytest.fixture(scope="module")
def setup():
    ckpt = _checkpoint()
    g = torch.Generator().manual_seed(7)
    head = (torch.randn(VOCAB, HIDDEN, generator=g) * 0.2).to(BF)
    embed = torch.randn(VOCAB, HIDDEN, generator=g).to(BF)

    def embed_rows(ids):
        return embed[ids]

    with kld.cpu_parallel_context():
        model = kld.build_model(_config())
        model.set_block_size(kld.BLOCK)
        seqs = []
        for s in range(2):
            ids = torch.randint(0, VOCAB - 1, (24,), generator=g)
            seqs.append({"ids": ids, "features": kld.proxy_features(embed_rows(ids), model.num_context_features),
                         "anchors": kld.anchor_positions(24, 3)})
        yield SimpleNamespace(model=model, src=lambda: list(ckpt.items()), seqs=seqs, embed_rows=embed_rows, head=head)


def test_bf16_against_bf16_is_exactly_zero(setup):
    res = kld.evaluate(setup.model, ["bf16"], setup.src, setup.seqs, MASK, setup.embed_rows, setup.head, TOPK,
                       log=lambda *_: None)["bf16"]
    assert res["positions"] == 2 * 3 * (kld.BLOCK - 1)
    assert res["kld_mean"] == 0.0 and res["kld_max"] == 0.0
    assert res["top1_agree"] == 1.0 and res[f"top{TOPK}_overlap"] == 1.0
    assert res["hidden_rel_err_mean"] == 0.0
    assert res["path_slot_agree"] == 1.0 and res["path_prefix_mean"] == kld.BLOCK - 1


def test_every_quant_mode_moves_the_output_finitely(setup):
    out = kld.evaluate(setup.model, list(kld.QUANT_MODES), setup.src, setup.seqs, MASK, setup.embed_rows, setup.head,
                       TOPK, log=lambda *_: None)
    assert set(out) == set(kld.QUANT_MODES)
    for mode, r in out.items():
        assert math.isfinite(r["kld_mean"]) and r["kld_mean"] > 0.0, (mode, r)
        assert r["linears_emulated"] > 0, (mode, r)
        for key in ("top1_agree", f"top{TOPK}_overlap", "path_slot_agree"):
            assert 0.0 <= r[key] <= 1.0, (mode, key, r[key])
        assert 0.0 < r["hidden_rel_err_mean"] < 1.0, (mode, r)
    # the Marlin shape rule keeps the 32-row conv projection BF16 in the W8A16 modes, as at run time
    assert out["fp8_w8a16"]["linears_kept_shape"] == 2 * LAYERS
    assert out["fp8_w8a8"]["linears_kept_shape"] == 0
    assert "kld_mean" in kld.format_table(out, TOPK)


def _naive(q, keys, vals, qpos, kpos, scaling, window, causal):
    n, h, d = q.shape
    rep = h // keys.shape[1]
    out = torch.zeros(n, h, d)
    for i in range(n):
        for hh in range(h):
            kv = hh // rep
            s, vs = [], []
            for j in range(keys.shape[0]):
                diff = int(qpos[i]) - int(kpos[j])
                if (window >= 0 and diff > window) or (causal and diff < 0):
                    continue
                s.append(float((q[i, hh].float() * keys[j, kv].float()).sum()) * scaling)
                vs.append(vals[j, kv].float())
            p = torch.softmax(torch.tensor(s), 0)
            out[i, hh] = sum(pi * v for pi, v in zip(p, vs))
    return out


@pytest.mark.parametrize("window,causal", [(-1, False), (5, False), (-1, True), (3, True)])
def test_stub_attention_matches_a_naive_loop(window, causal):
    g = torch.Generator().manual_seed(3)
    q, keys, vals = torch.randn(4, 4, 8, generator=g), torch.randn(10, 2, 8, generator=g), torch.randn(10, 2, 8, generator=g)
    qpos = torch.arange(6, 10)
    kpos = torch.cat([torch.arange(0, 6), torch.arange(6, 10)])
    got = kld.attention_reference(q, keys, vals, qpos, kpos, 0.35, window, causal)
    torch.testing.assert_close(got, _naive(q, keys, vals, qpos, kpos, 0.35, window, causal), atol=1e-5, rtol=1e-5)


def test_context_materialisation_is_the_workers(setup):
    m = setup.model
    kld.apply_mode(m, "bf16", setup.src)
    seq = setup.seqs[0]
    pos = torch.arange(seq["ids"].shape[0])
    kld.materialize_context(m, seq["features"], pos)
    ctx_hidden = m.project_target_hidden(seq["features"])
    for layer in m.layers:
        a = layer.self_attn
        assert isinstance(a.attn, kld.SdpaStubAttention) and not a.attn.causal
        assert a.attn.window_left == 2047  # sliding_window 2048 in the window_left convention
        qkv, _ = a.qkv_proj(ctx_hidden)
        _, k, v = qkv.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        k = a.apply_k_rope(pos, a.apply_k_norm(k))
        torch.testing.assert_close(a.attn.ctx_k, k.reshape(-1, a.num_kv_heads, a.head_dim))
        torch.testing.assert_close(a.attn.ctx_v, v.reshape(-1, a.num_kv_heads, a.head_dim))


def test_anchor_positions_spread_and_bound():
    assert kld.anchor_positions(3, 8) == []
    a = kld.anchor_positions(100, 8)
    assert len(a) == 8 and a[0] == 4 and a[-1] == 99 and a == sorted(a)
    assert kld.anchor_positions(7, 8) == [4, 5, 6]
