# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-1111 part 1: the V100 weight map resolves the QSA attention of the Qwen3.5/Qwen4Exp decoder layer.

Boot int9 (d78f04f825, log 065038): every episode with a V100 QSA segment refused at the place swap with
"FORMHP-PF2B-SWAPBUILD: V100 ... N weight(s) not writable fp16 (first: 43/qsa.qkv: missing ('self_attn.qkv_proj.weight',))"
(episodes 16/20/33/39). The host's QSA layer (models/qwen3_5.py Qwen3_5AttentionDecoderLayer, used by qwen4_exp) carries
qkv_proj / q_norm / k_norm / o_proj DIRECTLY on the layer; only the indexer entries resolved. The map now lists both path
families, and the head geometry is read from the layer first.

Pinned (CPU):
  * a direct-attribute QSA layer yields a job WITHOUT missing entries; the qgate rows are [q all | gate all | k | v],
    the norms are 1 + w, the indexer entries resolve;
  * the head geometry comes from the layer (a non-default head count shards correctly);
  * the wrapped (self_attn) family still resolves (the qwen3_next path is unchanged);
  * a quantized runtime weight stays a NAMED missing (no dequantization guessed);
  * MUTANT: the map without the direct fallback paths refuses the direct layer by name (the boot's defect).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import torch
from torch import nn

from flliper.srt import formhp_pf2b_v100w as VW

HQ, HD, H = 3, 5, 16          # non-default head geometry: 3 heads of 5, hidden 16
HKV = 2                       # hardening: more than one kv head
KV = 2 * HKV * HD             # k + v rows
IDX_QK, IDX_DIM = 7, 4


def qsa_table(kind):
    f16 = "float16"
    if kind == "gdn":
        return [("gdn.qkvz", (6, H), f16)]
    return [("qsa.qkv", (2 * HQ * HD + KV, H), f16), ("qsa.q_norm", (HD,), f16), ("qsa.k_norm", (HD,), f16),
            ("qsa.idx", (IDX_QK, H), f16), ("qsa.idx_q_norm", (IDX_DIM,), f16), ("qsa.idx_k_norm", (IDX_DIM,), f16),
            ("qsa.o", (H, HQ * HD), f16)]


def _mod(**params):
    m = nn.Module()
    for k, v in params.items():
        cur = m
        parts = k.split(".")
        for p in parts[:-1]:
            if not hasattr(cur, p):
                setattr(cur, p, nn.Module())
            cur = getattr(cur, p)
        setattr(cur, parts[-1], nn.Parameter(v, requires_grad=False))
    return m


def direct_layer(seed=1, quant_qkv=False):
    """The Qwen3.5/Qwen4Exp shape: attention modules directly on the layer, indexer directly on the layer."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)   # noqa: E731
    qkv = r(2 * HQ * HD + KV, H).bfloat16()
    if quant_qkv:
        qkv = (qkv * 10).to(torch.int8)
    L = _mod(**{"qkv_proj.weight": qkv, "q_norm.weight": r(HD).bfloat16(), "k_norm.weight": r(HD).bfloat16(),
                "o_proj.weight": r(H, HQ * HD).bfloat16(),
                "indexer.index_qk_proj.weight": r(IDX_QK, H).bfloat16(),
                "indexer.q_layernorm.weight": r(IDX_DIM).bfloat16(),
                "indexer.k_layernorm.weight": r(IDX_DIM).bfloat16()})
    L.num_heads, L.head_dim, L.num_kv_heads = HQ, HD, HKV
    return L


def wrapped_layer(seed=2):
    """The qwen3_next shape: everything under self_attn (the map's first candidates)."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)   # noqa: E731
    L = _mod(**{"self_attn.qkv_proj.weight": r(2 * HQ * HD + KV, H).bfloat16(),
                "self_attn.q_norm.weight": r(HD).bfloat16(), "self_attn.k_norm.weight": r(HD).bfloat16(),
                "self_attn.o_proj.weight": r(H, HQ * HD).bfloat16(),
                "self_attn.indexer.index_qk_proj.weight": r(IDX_QK, H).bfloat16(),
                "self_attn.indexer.q_layernorm.weight": r(IDX_DIM).bfloat16(),
                "self_attn.indexer.k_layernorm.weight": r(IDX_DIM).bfloat16()})
    L.self_attn.num_heads, L.self_attn.head_dim, L.self_attn.num_kv_heads = HQ, HD, HKV
    return L


def _qgate_ref(w):
    q = HQ * HD
    qg = w[: 2 * q].reshape(HQ, 2, HD, H)
    return torch.cat([qg[:, 0].reshape(q, H), qg[:, 1].reshape(q, H), w[2 * q:]]).half()


def test_direct_qsa_layer_has_no_missing_and_correct_rows():
    L = direct_layer()
    job = VW.build_job("v100a", [None] * 43 + [L], 43, 44, table=qsa_table, table_source="test")
    assert job.missing == [], job.missing
    assert job.kinds == ["qsa"] and len(job.entries) == 7
    by = {e.key: e for e in job.entries}
    t = VW.full_tensor
    assert torch.equal(t(by["43/qsa.qkv"]), _qgate_ref(L.qkv_proj.weight.float()))
    assert torch.equal(t(by["43/qsa.q_norm"]), (1.0 + L.q_norm.weight.float()).half())
    assert torch.equal(t(by["43/qsa.k_norm"]), (1.0 + L.k_norm.weight.float()).half())
    assert torch.equal(t(by["43/qsa.idx"]), L.indexer.index_qk_proj.weight.half())
    assert torch.equal(t(by["43/qsa.idx_q_norm"]), (1.0 + L.indexer.q_layernorm.weight.float()).half())
    assert torch.equal(t(by["43/qsa.o"]), L.o_proj.weight.half())
    # row ranges agree with the whole (the packer streams ranges)
    ref = _qgate_ref(L.qkv_proj.weight.float())
    assert torch.equal(by["43/qsa.qkv"].rows(2, 9), ref[2:9])


def test_head_geometry_comes_from_the_layer():
    # HQ=3 / HD=5 are NOT the map's defaults (24/256): a default read would mis-shard the qgate rows.
    L = direct_layer()
    ents, _k, missing, _e, _u = VW.layer_entries([L], 0, qsa_table)
    assert not missing
    by = {e.key: e for e in ents}
    assert torch.equal(VW.full_tensor(by["0/qsa.qkv"]), _qgate_ref(L.qkv_proj.weight.float()))


def test_wrapped_family_still_resolves():
    L = wrapped_layer()
    job = VW.build_job("v100b", [None] * 11 + [L], 11, 12, table=qsa_table, table_source="test")
    assert job.missing == [], job.missing
    by = {e.key: e for e in job.entries}
    assert torch.equal(VW.full_tensor(by["11/qsa.qkv"]), _qgate_ref(L.self_attn.qkv_proj.weight.float()))


def test_quantized_runtime_weight_stays_named():
    L = direct_layer(quant_qkv=True)
    job = VW.build_job("v100a", [None] * 47 + [L], 47, 48, table=qsa_table, table_source="test")
    assert any(m.startswith("47/qsa.qkv") and "int8" in m for m in job.missing), job.missing
    assert "47/qsa.qkv" not in {e.key for e in job.entries}


def test_mutant_without_the_direct_paths_refuses_by_name(monkeypatch):
    """MUTANT (the boot's defect): the map lists only the wrapped paths -> the direct layer is missing, the builder refuses."""
    old = {k: (("self_attn." + v[0][0].split(".", 1)[1],), v[1]) if k in ("qsa.qkv", "qsa.q_norm", "qsa.k_norm", "qsa.o") else v
           for k, v in VW.WEIGHT_MAP.items()}
    monkeypatch.setattr(VW, "WEIGHT_MAP", old)
    L = direct_layer()
    job = VW.build_job("v100a", [None] * 43 + [L], 43, 44, table=qsa_table, table_source="test")
    assert len(job.missing) == 4, job.missing
    assert all("self_attn." in m for m in job.missing)
    assert not job.ok                      # the swap builder refuses a job with missing entries by name


def test_wrong_hq_is_refused_by_name():
    """Hardening (4): a head count that disagrees with the qsa.o columns is a NAMED missing, never a silent mis-shard."""
    L = direct_layer()
    L.num_heads = HQ + 1                       # the o_proj cols still say HQ*HD
    job = VW.build_job("v100a", [None] * 43 + [L], 43, 44, table=qsa_table, table_source="test")
    assert any(m.startswith("43/qsa.o") and "num_heads*head_dim" in m for m in job.missing), job.missing
    assert any(m.startswith("43/qsa.qkv") for m in job.missing)   # the exact row count fails too
    assert "43/qsa.idx" in {e.key for e in job.entries}           # geometry-free entries still resolve


def test_missing_geometry_is_refused_not_defaulted():
    """Hardening (1): no silent 24/256 fallback -- the geometry-dependent entries are named, the indexer entries stay."""
    L = direct_layer()
    del L.num_heads
    job = VW.build_job("v100a", [None] * 43 + [L], 43, 44, table=qsa_table, table_source="test")
    named = [m for m in job.missing if "no silent default" in m]
    assert len(named) == 2, job.missing        # qkv (needs all three) and o (needs hq); the norms only need hd, which is readable
    assert {e.key for e in job.entries} == {"43/qsa.q_norm", "43/qsa.k_norm", "43/qsa.idx", "43/qsa.idx_q_norm", "43/qsa.idx_k_norm"}


def test_shape_mismatch_with_equal_numel_is_refused():
    """Hardening (2): a transposed runtime weight (same numel, other shape) is a NAMED missing, not a silent reshape."""
    L = direct_layer()
    w = L.o_proj.weight
    L.o_proj.weight = nn.Parameter(w.t().contiguous().reshape(w.shape[1], w.shape[0]), requires_grad=False)
    # o_proj is (H, HQ*HD); build a same-numel wrong shape by swapping the axes when they differ
    if H != HQ * HD:
        job = VW.build_job("v100a", [None] * 43 + [L], 43, 44, table=qsa_table, table_source="test")
        assert any(m.startswith("43/qsa.o") and "runtime shape" in m for m in job.missing), job.missing
