"""pd-v100 (21.12.2026): the V100's indexer and sparse attention (formhp_pdv100_kern) -- the forms that run off the card, against the model's
own selection and reader (the indexer as one top-k over the whole row instead of a running cat; the attention as a WMMA kernel).

* index_scores + index_picks (fp16 GEMM over the keys dequantised from the fp8 rows WITH their scale, the epilogue: relu, head weights,
  causal mask; one torch.topk over the row) pick the SET the model's pool path picks (its torch form on the same fp8 rows, fp32) -- up to
  near-tied keys the fp16 GEMM may order differently;
* rows with fewer causal keys than k come back with -1 behind their keys, as the pool path's dead test leaves them;
* the attention's reference (the model's _rows_attend over the packed int8 rows) equals an independent fp32 computation over the same rows.
Mutants: the epilogue without its relu, the attention without its 1/sqrt(d) -- caught. The CUDA kernels themselves are held against these
forms on the card (karte/pdv100 bank, profile zwei).
"""

from __future__ import annotations

import sys

import pytest
import torch

from flliper.srt import formhp_kvint8 as KI
from flliper.srt import formhp_pdv100_kern as K
from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN, dequant_index_rows, quant_index_rows
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _mutant(fn, old: str, new: str):
    import inspect

    src = inspect.getsource(fn)
    assert old in src, f"the mutation point {old!r} is gone from {fn.__name__}"
    ns = dict(sys.modules[fn.__module__].__dict__)
    exec(compile(src.replace(old, new, 1), f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


def _index_case(seed=1, tq=24, h=4, d=32, L=300):
    g = torch.Generator().manual_seed(seed)
    keys = torch.randn(L, d, generator=g)
    rows = quant_index_rows(keys)
    iq = (torch.randn(tq, h, d, generator=g) * 0.5).to(torch.float16)
    w = torch.randn(tq, h, generator=g) * 0.3
    pos = torch.arange(L - tq, L)                         # the chunk's last tq positions
    pos[:3] = torch.tensor([2, 5, 7])                     # three rows with fewer causal keys than k
    return iq, rows, w, pos


def _pool_path_picks(iq, rows, w, pos, k):
    """The model's pool path, torch form (models/mistral_large_5._mqa_pool_attend, by_kernel False): fp32 keys from the fp8 rows, the two
    einsums, the causal mask, topk, the dead test."""
    d = int(iq.shape[-1])
    keys = dequant_index_rows(rows, d)
    sc = torch.einsum("thn,th->tn", torch.relu(torch.einsum("thd,nd->thn", iq.float(), keys)), w.float())
    col = torch.arange(keys.shape[0])
    sc = sc.masked_fill(col[None, :] > pos[:, None], float("-inf"))
    idx = sc.topk(min(k, keys.shape[0]), dim=-1).indices
    return torch.where(idx > pos[:, None], torch.full_like(idx, -1), idx)


def _check_index(epilogue_fn, monkeypatch=None):
    iq, rows, w, pos = _index_case()
    k = 16
    keys16 = K.index_keys_fp16(rows, int(iq.shape[-1]))
    if epilogue_fn is not K.index_epilogue_ref and monkeypatch is not None:
        monkeypatch.setattr(K, "index_epilogue_ref", epilogue_fn)
    got = K.index_picks(K.index_scores(iq, keys16, w, pos), pos, k)
    want = _pool_path_picks(iq, rows, w, pos, k)
    agree = 0
    total = 0
    for r in range(int(pos.shape[0])):
        a = set(got[r].tolist()) - {-1}
        b = set(want[r].tolist()) - {-1}
        agree += len(a & b)
        total += len(b)
        assert (got[r] == -1).sum() == (want[r] == -1).sum(), f"row {r}: dead picks differ"
    assert agree / total >= 0.97, f"only {agree}/{total} picks agree"


def test_index_picks_are_the_pool_paths(monkeypatch):
    _check_index(K.index_epilogue_ref)


def test_index_key_decode_is_the_pools():
    _, rows, _, _ = _index_case(seed=6, L=77)
    assert torch.equal(K.index_keys_fp16(rows, 32), dequant_index_rows(rows, 32).to(torch.float16))


def test_short_rows_have_dead_picks():
    iq, rows, w, pos = _index_case()
    picks = K.index_picks(K.index_scores(iq, K.index_keys_fp16(rows, int(iq.shape[-1])), w, pos), pos, 16)
    assert (picks[0] == -1).sum() == 16 - 3 and (picks[1] == -1).sum() == 16 - 6 and (picks[2] == -1).sum() == 16 - 8
    assert set(picks[0].tolist()) - {-1} == {0, 1, 2}


def _attn_case(seed=2, t=5, n=90, k=40):
    g = torch.Generator().manual_seed(seed)
    geo = KI.geometry(1, 256, KV_ROW_ALIGN)
    kf = torch.randn(n, 1, 256, generator=g)
    vf = torch.randn(n, 1, 256, generator=g)
    kb = KI.quantize_rows(kf, KV_ROW_ALIGN).view(n, 1, -1)
    vb = KI.quantize_rows(vf, KV_ROW_ALIGN).view(n, 1, -1)
    q = (torch.randn(t, 16, 256, generator=g) * 0.2).to(torch.float16)
    picks = torch.randint(0, n, (t, k), generator=g).to(torch.int32)
    picks[1, 30:] = -1
    return q, kb, vb, picks, geo


def _fp32_attention(q, kb, vb, picks, geo, scale):
    kk = KI.dequantize_rows(kb.reshape(-1, geo.row_bytes), 1, 256, align=KI.align_of(geo))[:, 0]
    vv = KI.dequantize_rows(vb.reshape(-1, geo.row_bytes), 1, 256, align=KI.align_of(geo))[:, 0]
    out = torch.empty(q.shape, dtype=torch.float32)
    for t in range(q.shape[0]):
        ok = picks[t] >= 0
        rows = picks[t][ok].long()
        att = (q[t].float() @ kk[rows].t()) * scale
        out[t] = att.softmax(-1) @ vv[rows]
    return out


def _check_attn(fn):
    q, kb, vb, picks, geo = _attn_case()
    scale = 256 ** -0.5
    got = fn(q, kb, vb, picks, scale, geo)
    want = _fp32_attention(q, kb, vb, picks, geo, scale)
    rel = ((got.float() - want).norm() / want.norm()).item()
    assert got.shape == q.shape and rel < 5e-3, f"{rel:.2e}"


def test_attention_reference_is_the_fp32_rule():
    _check_attn(K.sparse_attn)


def test_topk_device_part_is_the_trees(tmp_path, monkeypatch):
    """The radix top-k of the V100 build is the tree's Basalt kernel (jit_kernel/csrc/elementwise/sdsa_topk.cuh), taken at build time: its
    device namespace up to the host wrapper, closed; the composed source carries it once with the C ABI wrapper."""
    part = K.topk_device_part()
    assert "rows_kernel" in part and "order_key" in part and "SdsaTopKKernel" not in part and "tvm::ffi" not in part
    assert part.rstrip().endswith("}  // namespace sglang")
    monkeypatch.setenv("FLLIPER_V100_CACHE", str(tmp_path))
    path = K.compose_source()
    text = open(path).read()
    assert text.count("rows_kernel<true>") >= 1 and "pdv100_topk_rows" in text and "pdv100_gdp_scan" in text
    assert K.compose_source() == path                     # one file per content


def test_topk_markers_gone_is_named(tmp_path):
    f = tmp_path / "sdsa_topk.cuh"
    f.write_text("// no namespace here\n")
    with pytest.raises(K.KernUnavailable, match="markers"):
        K.topk_device_part(str(f))


# ---------------------------------------------------------------------------------------------------------------------------------------
# mutants
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_epilogue_without_relu_is_caught(monkeypatch):
    mutant = _mutant(K.index_epilogue_ref, "torch.relu(qk.float().view(tq, h, L))", "qk.float().view(tq, h, L)")
    with pytest.raises(AssertionError):
        _check_index(mutant, monkeypatch)


def test_mutant_attention_without_its_scale_is_caught():
    def mutant(q, kb, vb, picks, scale, kv8=None):
        return K.sparse_attn(q, kb, vb, picks, 1.0, kv8)

    with pytest.raises(AssertionError):
        _check_attn(mutant)
