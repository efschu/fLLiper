# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: a small Qwen4-Exp -- the served model's own classes with random weights: linear attention, sparse attention with its compressed keys, per-layer embeddings, hyper connections, experts with a
shared one -- on the server's classes (formhp_server_rig_1224) and the block drafter's worker."""
from __future__ import annotations

import dataclasses
import types
from unittest import mock

import formhp_server_rig_1224 as S
import torch

W, WIDE = 8, 64


def config():
    from flliper.srt.configs.qwen4_exp import Qwen4ExpTextConfig

    return Qwen4ExpTextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1, head_dim=16, max_position_embeddings=4096,
                              rms_norm_eps=1e-6, layer_types=["linear_attention", "qwen_sparse_attention"], linear_conv_kernel_dim=4, linear_key_head_dim=32, linear_value_head_dim=32,
                              linear_num_key_heads=2, linear_num_value_heads=2, decoder_sparse_step=1, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts_per_tok=2, num_experts=4,
                              norm_topk_prob=True, mlp_only_layers=[], hc_count=2, hc_lowrank=16, ple_layer_ids=[1], ple_embed_dim=32, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
                              ngram_vocab_size_base=512, make_ngram_vocab_size_divisible_by=16, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=2048, indexer_compress_ratio=4,
                              eos_token_id=0, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0})


def model(cfg):
    from flliper.srt.models.qwen4_exp import Qwen4ExpVLModel

    torch.set_default_dtype(torch.bfloat16)
    try:
        with mock.patch.object(torch.cuda, "current_device", lambda: "cpu"):
            m = Qwen4ExpVLModel(cfg)
    finally:
        torch.set_default_dtype(torch.float32)
    return m


CAPTURE = (0, 1)                                                                 # the completed layers whose streams go to the drafter


def served(cfg, text):
    """The served class around the text model, as its constructor leaves it for a model without its picture part."""
    from flliper.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
    from flliper.srt.layers.logits_processor import LogitsProcessor
    from flliper.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration as Served

    g = torch.Generator().manual_seed(3)
    for p in text.parameters():                                                  # (FP32 throughout: the interpreter's kernels have no BF16)
        p.data = torch.randn(p.shape, generator=g).mul_(0.3) if p.is_floating_point() else torch.zeros(p.shape, dtype=p.dtype)
        p.requires_grad_(False)
    for layer in text.layers:
        mix = getattr(layer, "linear_attn", None)
        if mix is not None:                                                      # (a view the constructor takes of a parameter: the loader writes into its storage, here it got a new one)
            mix.attn.conv_weights = mix.conv1d.weight.view(mix.attn.conv_weights.shape)
    for x in text.modules():
        if getattr(x, "params_dtype", None) is torch.bfloat16:
            x.params_dtype = torch.float32
        if isinstance(x, QSAIndexer):
            x._forward_method = x.forward_cuda                                   # (its body for a card; each kernel in it has a reference for tensors on none)
    m = S.bare(Served, config=cfg, is_mrope_enabled=False, ple_image_token_id=None, mrope_image_extent_only=False, visual=None, capture_aux_hidden_states=False, language_model_only=True, images_tokenized=False,
               deepstack_visual_indexes=[], use_deepstack={}, pp_group=types.SimpleNamespace(world_size=1, is_last_rank=True, is_first_rank=True))
    m.model = text
    m.lm_head = types.SimpleNamespace(weight=torch.randn((cfg.vocab_size, cfg.hidden_size), generator=g).mul_(0.2))
    m.logits_processor = LogitsProcessor(cfg)
    m.set_dflash_layers_to_capture(list(CAPTURE))
    return m


def pools(cfg, ctx, seats=8, page=64):
    from flliper.srt.layers.attention.qsa.config import parse_qsa_profile
    from flliper.srt.layers.attention.qsa.metadata import qsa_ring_depth_for
    from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool
    from flliper.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    q, cp = parse_qsa_profile(cfg), cfg.mamba2_cache_params
    cp = dataclasses.replace(cp, dtype=dataclasses.replace(cp.dtype, conv=torch.float32, temporal=torch.float32))
    r2t = HybridReqToTokenPool(size=seats, mamba_size=40, mamba_spec_state_size=seats, max_context_len=ctx, device="cpu", enable_memory_saver=False, cache_params=cp, mamba_layer_ids=list(cp.layers),
                               enable_mamba_extra_buffer=True, speculative_num_draft_tokens=W, speculative_eagle_topk=1, enable_linear_replayssm_spec=True, short_conv_layer_ids=cfg.short_conv_layer_ids,
                               short_conv_state_shape=cfg.short_conv_state_shape, ngram_context_len=cfg.ngram_context_len, ngram_eos_token_id=int(cfg.eos_token_id))
    size = 64 * page
    pool = QSATokenToKVPool(size=size, dtype=torch.float32, page_size=page, head_num=1, head_dim=cfg.head_dim, full_attention_layer_ids=cfg.full_attention_layer_ids, device="cpu", mamba_pool=r2t.mamba_pool,
                            qsa_index_kv_heads=q.kv_heads, qsa_index_head_dim=q.head_dim, qsa_compress_ratio=q.compress_ratio, qsa_token_topk=q.budget, num_request_slots=r2t.req_to_token.shape[0],
                            qsa_slot_space=size, qsa_ring_depth=qsa_ring_depth_for(q.compress_ratio, W))
    return r2t, pool


def backend(cfg):
    from flliper.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    from flliper.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from flliper.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

    return lambda runner: HybridLinearAttnBackend(QwenSparseAttnBackend(runner), GDNAttnBackend(runner), cfg.full_attention_layer_ids)


def prompt_rule(q, k, v, g, beta, scale=None, initial_state=None, initial_state_indices=None, cu_seqlens=None, head_first=False, use_qk_l2norm_in_kernel=False):
    """What the prompt pass's chunk kernel stands for (layers/attention/fla/chunk; it takes BF16 only), by its recurrence, row by row, in FP32. -> (outputs, None, the state in front of every 64 rows)"""
    assert use_qk_l2norm_in_kernel and not head_first and q.dtype == torch.float32
    unit = lambda x: x / (x.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()  # noqa: E731
    q, k, v, g, beta, scale = unit(q[0]), unit(k[0]), v[0], g[0].float(), beta[0].float(), scale or k.shape[-1] ** -0.5
    out, front, wide = torch.empty_like(v), [], v.shape[1] // k.shape[1]
    q, k = (x.repeat_interleave(wide, 1) for x in (q, k))                        # (a key head serves several value heads)
    for n, slot in enumerate(initial_state_indices.tolist()):
        state = initial_state[slot].clone()                                      # [value heads, V, K]
        begin, end = int(cu_seqlens[n]), int(cu_seqlens[n + 1])
        for t in range(begin, end):
            if (t - begin) % 64 == 0:
                front.append(state.clone())
            state = state * g[t].exp()[:, None, None]
            new = (v[t] - (state * k[t][:, None, :]).sum(-1)) * beta[t][:, None]
            state = state + new[..., None] * k[t][:, None, :]
            out[t] = (state * (scale * q[t])[:, None, :]).sum(-1)
        initial_state[slot] = state
    return out[None], None, torch.stack(front)[None]


def worker(r):
    """The block drafter's worker: what formhp_short_read is handed. (The drafter's own model is not here.) What it lacks it asks its target for, and nobody hands that one the K/V's allocator: None, as on the rig."""
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    t = S.target(r)
    t.token_to_kv_pool_allocator = None
    return S.bare(DFlashWorkerV2, _target_worker=t, block_size=W, device="cpu", _solo_vocab_local=True)
