"""formhp-xqafp8-1028: the QSA verify packs its selected KV rows in the pool's fp8 for the xqa decode (sm120), not in bf16.

Finding (formb154 fresh bs6, …_b9ac7eed6d_1028_175658.D.log, FORMHP-DENSECLOCK-FINE ``attn_block.attn_us`` median over 60 boot logs):
8 rows 44 us, 16 rows 68, 24 rows 118, 32 rows 172, 40 rows 229, 48 rows 279 -- linear in the verify rows from 16 rows on, no step at
the rows-config band (it is not the Triton rows kernel at all: on the 5090 ``_forward_paged_attention`` takes
``_forward_trtllm_sparse``, FlashInfer 0.7.0's ``trtllm_batch_decode_with_kv_cache`` -> backend ``xqa`` on sm120). That path gathered
each row's 2048 selected fp8 rows, DEQUANTIZED them to bf16 into a page-aligned scratch and let xqa read the bf16 copy: per row and
layer 1 MB fp8 read + 4 MB bf16 written + 4 MB bf16 read = ~9 MB; 48 rows = 432 MB, at 1.79 TB/s ~241 us (measured 266-279). xqa
takes an fp8 e4m3 cache with a bf16 query itself (``kv_scale = bmm2_scale * o_scale``; e4m3 -> bf16 is exact), so the fp8 pack moves
1 + 1 + 1 MB per row: ~144 MB at 48 rows.

Pinned here (CPU, the kernels under TRITON_INTERPRET=1 in a subprocess; the decode is a torch reference standing in for xqa):
(1) an fp8 pool packed into an fp8 scratch is a byte copy of the selected rows, tail pages zero;
(2) with an fp8 pool on an xqa arch the decode receives an fp8 cache, and the output is BIT-equal to the bf16 pack's;
(3) the switch off / a bf16 pool / a trtllm-gen arch (sm100) keep the bf16 pack;
(4) the one-time self-test: a decode whose fp8 cache path differs from its bf16 path (here: it quantizes q to fp8) FAILS the test and
    every later call keeps the bf16 pack; inside a CUDA graph capture the test never runs (bf16 until an eager call decided).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

import os
import subprocess
import sys
import textwrap

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "python"))

_MK = textwrap.dedent(
    """
    import os, types, logging
    import torch
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb
    from flliper.srt.layers.attention.qsa.sparse_attn import qwen_sparse_kv_extraction_compact_triton

    logging.basicConfig(level=logging.INFO)

    def ref_decode(query, kv_cache, workspace_buffer, block_tables, seq_lens, max_seq_len, bmm1_scale=1.0, bmm2_scale=1.0,
                   quantize_q_for_fp8=False, seen=None, **kw):
        # stands in for xqa: kc/vc [pages, Hkv, page, D] (HND views), one request per query row
        kc, vc = kv_cache
        if seen is not None:
            seen.append(kc.dtype)
        T, Hq, D = query.shape
        Hkv = kc.shape[1]
        page = kc.shape[2]
        q = query.float()
        if quantize_q_for_fp8 and kc.dtype == torch.float8_e4m3fn:
            q = q.to(torch.float8_e4m3fn).float()
        out = torch.zeros(T, Hq, D)
        for t in range(T):
            n = int(seq_lens[t])
            pages = block_tables[t]
            k = torch.cat([kc[int(p)].float() for p in pages], dim=1)[:, :n]  # [Hkv, n, D]
            v = torch.cat([vc[int(p)].float() for p in pages], dim=1)[:, :n]
            for h in range(Hq):
                g = h // (Hq // Hkv)
                s = (q[t, h] @ k[g].T) * float(bmm1_scale)
                p = torch.softmax(s, dim=-1)
                out[t, h] = (p @ v[g]) * float(bmm2_scale)
        return out.to(query.dtype)

    def case(B=3, topk=200, Hq=6, Hkv=2, D=64, pool_rows=1024, pool_dtype=torch.float8_e4m3fn, seed=0):
        g = torch.Generator().manual_seed(seed)
        k_pool = torch.randn(pool_rows, Hkv, D, generator=g).to(pool_dtype)
        v_pool = torch.randn(pool_rows, Hkv, D, generator=g).to(pool_dtype)
        ctx = 300
        req_to_token = torch.randperm(pool_rows, generator=g)[: B * ctx].reshape(B, ctx).to(torch.int32)
        seq_lens = torch.tensor([150, 290, 37][:B], dtype=torch.int32)
        idx = torch.full((B, topk), -1, dtype=torch.int32)
        for b in range(B):
            n = min(int(seq_lens[b]), topk)
            idx[b, :n] = torch.randperm(int(seq_lens[b]), generator=g)[:n].sort().values.to(torch.int32)
        q = torch.randn(B, Hq, D, generator=g).to(torch.bfloat16)
        return k_pool, v_pool, req_to_token, seq_lens, idx, q

    def backend(req_to_token):
        be = object.__new__(qb.QwenSparseAttnBackend)
        be._cuda_graph_max_tokens = 0
        be.req_to_token_pool = types.SimpleNamespace(req_to_token=req_to_token)
        be.req_to_token = req_to_token
        be._fa2_scratch = {}
        be._trtllm_sparse_tables = {}
        be._trtllm_workspace = torch.zeros(16, dtype=torch.uint8)
        be.token_to_kv_pool = None  # formhp-xqastream-1102 reads the pool in _forward_trtllm_sparse: the double has none (red at 272b27863 without this)
        return be

    def run(be, k_pool, v_pool, req_to_token, seq_lens, idx, q, decode, scaling=0.125):
        B = idx.shape[0]
        md = types.SimpleNamespace(sequence_lengths=seq_lens, is_cuda_graph=False, row_req_pool_indices=torch.arange(B, dtype=torch.int32),
                                   fa2_valid_counts=None)
        fb = types.SimpleNamespace(req_pool_indices=torch.arange(B, dtype=torch.int32))
        layer = types.SimpleNamespace(scaling=scaling, layer_id=0)
        out = be._forward_trtllm_sparse(q, k_pool, v_pool, layer, fb, md, idx, decode)
        return out

    def fresh():
        qb._XQA_FP8_STATE.clear()
    """
)


def _run(code: str, **env_extra) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def _res(code: str, **env_extra):
    import ast

    return ast.literal_eval(_run(code, **env_extra))


def test_fp8_pool_packs_raw_bytes_into_an_fp8_scratch():
    r = _res("""
        k_pool, v_pool, r2t, seq, idx, q = case()
        B, topk = idx.shape
        page = 64
        stride = ((topk + page - 1) // page) * page
        cu = torch.arange(B + 1, dtype=torch.int32) * stride
        ok = torch.full((B * stride, 2, 64), 0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn)   # e4m3 NaN poison
        ov = ok.clone()
        qwen_sparse_kv_extraction_compact_triton(k_pool, v_pool, r2t, torch.arange(B, dtype=torch.int32), idx, seq, cu, ok, ov, B, topk,
                                                 zero_fill_cols=stride)
        good = []
        for b in range(B):
            n = min(int(seq[b]), topk)
            slots = r2t[b, idx[b, :n].long()].long()
            base = b * stride
            good.append(bool(torch.equal(ok[base:base + n].view(torch.uint8), k_pool[slots].view(torch.uint8))))
            good.append(bool(torch.equal(ov[base:base + n].view(torch.uint8), v_pool[slots].view(torch.uint8))))
            good.append(int(ok[base + n:base + stride].view(torch.uint8).count_nonzero()) == 0)
            good.append(int(ov[base + n:base + stride].view(torch.uint8).count_nonzero()) == 0)
        print("RES", good)
    """)
    assert all(r), r


def test_xqa_arch_with_an_fp8_pool_decodes_from_an_fp8_cache_bit_equal_to_the_bf16_pack():
    r = _res("""
        k_pool, v_pool, r2t, seq, idx, q = case()
        fresh()
        qb._xqa_arch_major = lambda device: 12
        seen = []
        dec = lambda **kw: ref_decode(seen=seen, **kw)
        out_fp8 = run(backend(r2t), k_pool, v_pool, r2t, seq, idx, q, dec)
        os.environ["FLLIPER_QSA_XQA_FP8_PACK"] = "0"
        fresh()
        seen_off = []
        out_bf16 = run(backend(r2t), k_pool, v_pool, r2t, seq, idx, q, lambda **kw: ref_decode(seen=seen_off, **kw))
        print("RES", [str(seen[-1]), str(seen_off[-1]), bool(torch.equal(out_fp8, out_bf16))])
    """)
    assert r == ["torch.float8_e4m3fn", "torch.bfloat16", True], r


def test_switch_off_bf16_pool_and_trtllm_gen_arch_keep_the_bf16_pack():
    r = _res("""
        res = []
        for major, pool_dtype, switch in ((12, torch.float8_e4m3fn, "0"), (12, torch.bfloat16, "1"), (10, torch.float8_e4m3fn, "1")):
            os.environ["FLLIPER_QSA_XQA_FP8_PACK"] = switch
            fresh()
            qb._xqa_arch_major = lambda device, m=major: m
            k_pool, v_pool, r2t, seq, idx, q = case(pool_dtype=pool_dtype)
            seen = []
            run(backend(r2t), k_pool, v_pool, r2t, seq, idx, q, lambda **kw: ref_decode(seen=seen, **kw))
            res.append(str(seen[-1]))
        print("RES", res)
    """)
    assert r == ["torch.bfloat16"] * 3, r


def test_a_decode_that_differs_on_the_fp8_cache_fails_the_self_test_and_keeps_bf16():
    r = _res("""
        k_pool, v_pool, r2t, seq, idx, q = case()
        fresh()
        qb._xqa_arch_major = lambda device: 12
        seen = []
        dec = lambda **kw: ref_decode(seen=seen, quantize_q_for_fp8=True, **kw)
        run(backend(r2t), k_pool, v_pool, r2t, seq, idx, q, dec)
        n_after_first = len(seen)
        run(backend(r2t), k_pool, v_pool, r2t, seq, idx, q, dec)
        state = sorted(set(v["ok"] for v in qb._XQA_FP8_STATE.values()))
        print("RES", [str(seen[-1]), str(seen[n_after_first - 1]), state])
    """)
    assert r == ["torch.bfloat16", "torch.bfloat16", [False]], r


def test_no_self_test_inside_a_capture_bf16_until_an_eager_call_decided():
    r = _res("""
        k_pool, v_pool, r2t, seq, idx, q = case()
        fresh()
        qb._xqa_arch_major = lambda device: 12
        qb._capturing = lambda: True
        seen = []
        run(backend(r2t), k_pool, v_pool, r2t, seq, idx, q, lambda **kw: ref_decode(seen=seen, **kw))
        undecided = len(qb._XQA_FP8_STATE) == 0
        qb._capturing = lambda: False
        run(backend(r2t), k_pool, v_pool, r2t, seq, idx, q, lambda **kw: ref_decode(seen=seen, **kw))
        print("RES", [str(seen[0]), undecided, str(seen[-1])])
    """)
    assert r == ["torch.bfloat16", True, "torch.float8_e4m3fn"], r
