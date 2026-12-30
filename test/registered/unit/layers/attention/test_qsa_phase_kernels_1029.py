"""formhp-attnsel-1029: prefill and decode on the same attention kernel -- switchable.

Pinned here (CPU; Triton kernels under TRITON_INTERPRET=1 in a subprocess, xqa replaced by a torch stand-in as in
test_qsa_xqa_fp8_pack_1028):

(1) resolution: the defaults are the line's routing before the switch (prefix-free prefill = Triton prefill kernel, prefix
    prefill = rows, verify = xqa where FlashInfer's trtllm decode exists, plain decode = rows); every per-type value; the
    Sammelschalter in both directions; contradictions, impossible xqa and bad values are hard errors; a Form-A worker
    without xqa turns an explicit xqa into rows; XQA_NB_SUB_SEQ export and its conflict;
(2) routing: through the backend's real forward methods, which kernel each plan reaches per phase;
(3) arithmetic: at the same launch config the prefix-free prefill kernel and the rows kernel are BIT-equal on the same K/V --
    the only difference between today's first prefill chunk and decode is the K/V rounding (chunk bf16 vs pool fp8), and
    that deviation is measured; the rows kernel with a pinned config gives a query row the same bits alone and in a batch;
(4) xqa extend: the prefill rows through the verify's pack + decode, in row slices of the verify scratch, are bit-equal to
    the same rows run as verify rows and match a dense fp32 reference; no scratch growth;
(5) indexer: the decode MQA scoring the prefill rows selects exactly the prefill MQA's tokens; the top-k sort gives one
    canonical order.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

import pytest

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "python"))
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from flliper.srt.layers.attention.qsa import phase_kernels as pk  # noqa: E402

_ENV_KEYS = (
    "FLLIPER_QSA_PREFILL_KERNEL",
    "FLLIPER_QSA_DECODE_KERNEL",
    "FLLIPER_QSA_INDEXER_PREFILL_KERNEL",
    "FLLIPER_QSA_TOPK_SORTED",
    "FLLIPER_QSA_XQA_NB_SUB_SEQ",
    "FLLIPER_ATTN_SAME_KERNEL",
    "XQA_NB_SUB_SEQ",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in _ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    pk._INSTALLED["plan"] = None
    yield
    pk._INSTALLED["plan"] = None
    os.environ.pop("XQA_NB_SUB_SEQ", None)  # install_plan exports it directly


def _plan(monkeypatch, xqa=True, rows_armed=True, dcp=1, fa=False, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    return pk.resolve_plan(pk.request_from_env(), xqa_available=xqa, rows_armed=rows_armed, dcp_size=dcp, fa_available=fa)


def _route(p):
    return (p.prefill_free, p.prefill_prefix, p.verify, p.decode)


# ---------------------------------------------------------------------------------------------------------------- (1)


def test_defaults_are_todays_routing(monkeypatch):
    host = _plan(monkeypatch)  # 5090 host: trtllm/xqa importable, rows path armed (FLLIPER_QSA_ROWS_PATH default 1)
    assert _route(host) == ("prefill", "rows", "xqa", "rows")
    # formhp-determ-1101 (a): unset FLLIPER_QSA_XQA_NB_SUB_SEQ now means the FIXED split (the sammelschalter's value),
    # so a row's summation order no longer follows the call's row count. Explicit 0 keeps the heuristic (checked below).
    assert (host.indexer_prefill, host.topk_sorted, host.pin_rows, host.xqa_nb_sub_seq, host.same) == (
        "prefill", False, False, pk.SAME_XQA_NB_SUB_SEQ, "off")
    assert _route(_plan(monkeypatch, xqa=False)) == ("prefill", "rows", "rows", "rows")  # sm86
    assert _route(_plan(monkeypatch, xqa=False, rows_armed=False, fa=True)) == ("prefill", "ck", "fa", "fa")
    assert _route(_plan(monkeypatch, dcp=3)) == ("prefill", "rows", "rows", "rows")  # DCP: no trtllm, rows merge


@pytest.mark.parametrize(
    "env, route",
    [
        (dict(FLLIPER_QSA_PREFILL_KERNEL="rows"), ("rows", "rows", "xqa", "rows")),
        (dict(FLLIPER_QSA_PREFILL_KERNEL="xqa"), ("xqa", "xqa", "xqa", "rows")),
        (dict(FLLIPER_QSA_DECODE_KERNEL="rows"), ("prefill", "rows", "rows", "rows")),
        (dict(FLLIPER_QSA_DECODE_KERNEL="xqa"), ("prefill", "rows", "xqa", "xqa")),
        (dict(FLLIPER_ATTN_SAME_KERNEL="decode"), ("xqa", "xqa", "xqa", "xqa")),
        (dict(FLLIPER_ATTN_SAME_KERNEL="decode", FLLIPER_QSA_DECODE_KERNEL="rows"), ("rows", "rows", "rows", "rows")),
        (dict(FLLIPER_ATTN_SAME_KERNEL="prefill"), ("rows", "rows", "rows", "rows")),
    ],
)
def test_every_switch_value(monkeypatch, env, route):
    assert _route(_plan(monkeypatch, **env)) == route


def test_sammelschalter_sets_the_process_wide_parts(monkeypatch):
    d = _plan(monkeypatch, FLLIPER_ATTN_SAME_KERNEL="decode")
    assert (d.indexer_prefill, d.topk_sorted, d.pin_rows, d.xqa_nb_sub_seq) == ("decode", True, True, pk.SAME_XQA_NB_SUB_SEQ)
    p = _plan(monkeypatch, FLLIPER_ATTN_SAME_KERNEL="prefill")
    assert (p.indexer_prefill, p.topk_sorted, p.pin_rows, p.xqa_nb_sub_seq) == ("prefill", True, True, pk.SAME_XQA_NB_SUB_SEQ)
    # on a rank without xqa the decode kernel is rows: same=decode puts rows into prefill; the exported split is the
    # fixed default anyway (harmless on a rank that never runs xqa)
    w = _plan(monkeypatch, xqa=False, FLLIPER_ATTN_SAME_KERNEL="decode")
    assert _route(w) == ("rows", "rows", "rows", "rows") and w.xqa_nb_sub_seq == pk.SAME_XQA_NB_SUB_SEQ
    # an explicit split wins over the default; explicit 0 keeps FlashInfer's heuristic when nothing else pins it
    assert _plan(monkeypatch, FLLIPER_ATTN_SAME_KERNEL="decode", FLLIPER_QSA_XQA_NB_SUB_SEQ="2").xqa_nb_sub_seq == 2
    monkeypatch.delenv("FLLIPER_ATTN_SAME_KERNEL")
    assert _plan(monkeypatch, FLLIPER_QSA_XQA_NB_SUB_SEQ="0").xqa_nb_sub_seq == 0
    assert _plan(monkeypatch, FLLIPER_QSA_TOPK_SORTED="1").topk_sorted is True


@pytest.mark.parametrize(
    "kw, env, needle",
    [
        ({}, dict(FLLIPER_ATTN_SAME_KERNEL="decode", FLLIPER_QSA_PREFILL_KERNEL="rows"), "wants the decode kernel (xqa)"),
        ({}, dict(FLLIPER_ATTN_SAME_KERNEL="prefill", FLLIPER_QSA_DECODE_KERNEL="xqa"), "FLLIPER_QSA_DECODE_KERNEL=xqa"),
        ({}, dict(FLLIPER_ATTN_SAME_KERNEL="prefill", FLLIPER_QSA_INDEXER_PREFILL_KERNEL="decode"), "keeps the indexer"),
        (dict(xqa=False), dict(FLLIPER_QSA_PREFILL_KERNEL="xqa"), "not available"),
        (dict(dcp=3), dict(FLLIPER_QSA_DECODE_KERNEL="xqa"), "dcp_size=3"),
        (dict(xqa=False, rows_armed=False, fa=True), dict(FLLIPER_ATTN_SAME_KERNEL="decode"), "packed FA varlen"),
        ({}, dict(FLLIPER_QSA_PREFILL_KERNEL="flash"), "must be one of"),
        ({}, dict(FLLIPER_ATTN_SAME_KERNEL="yes"), "must be one of"),
        ({}, dict(FLLIPER_QSA_XQA_NB_SUB_SEQ="-1"), ">= 0"),
    ],
)
def test_contradictions_and_impossible_kernels_are_hard_errors(monkeypatch, kw, env, needle):
    with pytest.raises(ValueError, match=None) as ei:
        _plan(monkeypatch, **kw, **env)
    assert needle in str(ei.value), str(ei.value)


def test_form_a_worker_without_xqa_routes_rows(monkeypatch):
    monkeypatch.setenv("FLLIPER_QSA_DECODE_KERNEL", "xqa")
    req = pk.worker_request(pk.request_from_env())
    plan = pk.resolve_plan(req, xqa_available=False, rows_armed=True, dcp_size=1, fa_available=False)
    assert _route(plan) == ("prefill", "rows", "rows", "rows")


def test_install_exports_xqa_split_and_refuses_a_conflicting_export(monkeypatch):
    plan = _plan(monkeypatch, FLLIPER_ATTN_SAME_KERNEL="decode")
    pk.install_plan(plan)
    assert os.environ["XQA_NB_SUB_SEQ"] == str(pk.SAME_XQA_NB_SUB_SEQ)
    assert pk.topk_sorted() and pk.indexer_prefill_kernel() == "decode"
    monkeypatch.setenv("XQA_NB_SUB_SEQ", "7")
    with pytest.raises(ValueError, match="already exported"):
        pk.install_plan(plan)
    pk._INSTALLED["plan"] = None
    monkeypatch.delenv("XQA_NB_SUB_SEQ")
    monkeypatch.delenv("FLLIPER_ATTN_SAME_KERNEL")
    pk.install_plan(_plan(monkeypatch))  # default (formhp-determ-1101 a): the FIXED split is exported even with same=off
    assert os.environ["XQA_NB_SUB_SEQ"] == str(pk.SAME_XQA_NB_SUB_SEQ) and not pk.topk_sorted() and pk.indexer_prefill_kernel() == "prefill"


def test_sort_block_indices_ascending_with_minus_one_last_across_row_slices():
    import torch

    g = torch.Generator().manual_seed(3)
    bi = torch.randint(0, 1000, (37, 16), generator=g, dtype=torch.int32)
    bi[bi % 5 == 0] = -1
    out = pk.sort_block_indices(bi, row_chunk=8)
    for r in range(bi.shape[0]):
        valid = sorted(int(x) for x in bi[r] if x >= 0)
        assert out[r].tolist() == valid + [-1] * (16 - len(valid))
    assert out.dtype == bi.dtype


# ---------------------------------------------------------------------------------------------------- subprocess helper

_MK = textwrap.dedent(
    """
    import os, types, logging
    import torch
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb
    from flliper.srt.layers.attention.qsa import sparse_attn as sa
    from flliper.srt.layers.attention.qsa import phase_kernels as pk
    logging.basicConfig(level=logging.WARNING)

    def ref_decode(query, kv_cache, workspace_buffer, block_tables, seq_lens, max_seq_len, bmm1_scale=1.0, bmm2_scale=1.0,
                   calls=None, **kw):
        # stands in for xqa: one request per query row over its packed pages (fp32 softmax)
        kc, vc = kv_cache
        if calls is not None:
            calls.append(int(query.shape[0]))
        T, Hq, D = query.shape
        Hkv = kc.shape[1]
        q = query.float()
        out = torch.zeros(T, Hq, D)
        for t in range(T):
            n = int(seq_lens[t])
            k = torch.cat([kc[int(p)].float() for p in block_tables[t]], dim=1)[:, :n]
            v = torch.cat([vc[int(p)].float() for p in block_tables[t]], dim=1)[:, :n]
            for h in range(Hq):
                gi = h // (Hq // Hkv)
                p = torch.softmax((q[t, h] @ k[gi].T) * float(bmm1_scale), dim=-1)
                out[t, h] = p @ v[gi]
        return out.to(query.dtype)

    def causal_topk(n, topk, offset=0):
        # query i of a prefix-free sequence sees positions 0..i; the newest ``topk`` of them, valid entries first
        idx = torch.full((n, topk), -1, dtype=torch.int32)
        for i in range(n):
            lo = max(0, i - topk + 1)
            vis = torch.arange(lo, i + 1, dtype=torch.int32) + offset
            idx[i, : vis.numel()] = vis
        return idx

    def dense_ref(q, k, v, idx, scale):
        T, Hq, D = q.shape
        Hkv = k.shape[1]
        out = torch.zeros(T, Hq, D)
        for t in range(T):
            sel = idx[t][idx[t] >= 0].long()
            for h in range(Hq):
                gi = h // (Hq // Hkv)
                p = torch.softmax((q[t, h].float() @ k[sel, gi].float().T) * scale, dim=-1)
                out[t, h] = p @ v[sel, gi].float()
        return out
    """
)


def _res(code: str, **env_extra):
    env = {k: v for k, v in os.environ.items() if k not in _ENV_KEYS}
    env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True,
                       timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


# ---------------------------------------------------------------------------------------------------------------- (3)


def test_prefill_kernel_and_rows_kernel_differ_only_in_the_kv_rounding():
    r = _res("""
        DT = torch.float16  # the interpreter has no bf16 scalar arithmetic; the GPU test (..._gpu_1029) runs bf16
        g = torch.Generator().manual_seed(11)
        n, Hq, Hkv, D, topk, scale = 40, 8, 2, 64, 24, 0.125
        q = torch.randn(n, Hq, D, generator=g).to(DT)
        k = (torch.randn(n, Hkv, D, generator=g) * 1.5).to(DT)
        v = torch.randn(n, Hkv, D, generator=g).to(DT)
        idx = causal_topk(n, topk)
        cu = torch.tensor([0, n], dtype=torch.int32)
        cfg = (16, 4, 2)
        sa._get_prefill_config = lambda total_q: cfg
        sa.pin_rows_config(cfg)
        pre = sa.sparse_gqa_fwd_interface_triton(q, k, v, n, idx, cu, scale)            # today's prefix-free prefill
        rows_bf16, _ = sa.sparse_attn_rows_triton(q, k, v, idx, scale)                 # rows kernel, pool = same bf16 K/V
        k8, v8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        rows_fp8, _ = sa.sparse_attn_rows_triton(q, k8, v8, idx, scale)               # rows kernel, the decode's fp8 pool
        pre_on_fp8 = sa.sparse_gqa_fwd_interface_triton(q, k8.to(DT), v8.to(DT), n, idx, cu, scale)
        dev = (pre.float() - rows_fp8.float()).abs()
        ref = dense_ref(q, k, v, idx, scale)
        print("RES", [bool(torch.equal(pre, rows_bf16)), bool(torch.equal(pre_on_fp8, rows_fp8)), float(dev.max()) > 0,
                      round(float(dev.max()), 4), round(float(dev.mean()), 5), round(float((pre.float() - ref).abs().max()), 4)])
    """)
    same_kv_bits, same_after_fp8_bits, fp8_moves, dmax, dmean, ref_max = r
    assert same_kv_bits, r          # identical arithmetic at the same config: the kernels are interchangeable
    assert same_after_fp8_bits, r   # the rows kernel's in-kernel e4m3 decode is exact
    assert fp8_moves and dmax < 0.25, r  # the first chunk's bf16 K/V vs the pool's fp8: a real, bounded deviation
    print("prefix-free prefill (bf16 KV) vs rows (fp8 KV): max_abs", dmax, "mean_abs", dmean, "; prefill vs fp32 ref", ref_max)


def test_pinned_rows_config_is_batch_invariant():
    r = _res("""
        DT = torch.float16
        g = torch.Generator().manual_seed(5)
        n, Hq, Hkv, D, topk, scale = 33, 8, 2, 64, 40, 0.125
        q = torch.randn(n, Hq, D, generator=g).to(DT)
        k = torch.randn(n, Hkv, D, generator=g).to(torch.float8_e4m3fn)
        v = torch.randn(n, Hkv, D, generator=g).to(torch.float8_e4m3fn)
        idx = causal_topk(n, topk)
        sa.pin_rows_config((16, 4, 2))
        batch, _ = sa.sparse_attn_rows_triton(q, k, v, idx, scale)
        alone = torch.cat([sa.sparse_attn_rows_triton(q[i:i + 1], k, v, idx[i:i + 1], scale)[0] for i in (0, 17, 32)])
        pinned_equal = bool(torch.equal(alone, batch[[0, 17, 32]]))
        # unpinned: the table hands 1 row and 33 rows different BLOCK_N (32 vs 64 on sm120)
        sa.pin_rows_config(None)
        sa._get_rows_config = lambda total_q: (16, 4, 2) if total_q <= 1 else (32, 4, 2)
        batch_u, _ = sa.sparse_attn_rows_triton(q, k, v, idx, scale)
        alone_u = sa.sparse_attn_rows_triton(q[32:33], k, v, idx[32:33], scale)[0]
        print("RES", [pinned_equal, float((alone_u.float() - batch_u[32:33].float()).abs().max())])
    """)
    assert r[0] is True, r
    print("unpinned 1-row vs 33-row max_abs (BLOCK_N 16 vs 32):", r[1])


# ---------------------------------------------------------------------------------------------------------------- (4)


def test_xqa_extend_equals_the_verify_rows_and_reuses_the_verify_scratch():
    r = _res("""
        g = torch.Generator().manual_seed(2)
        Hq, Hkv, D, topk, scale, pool_rows = 6, 2, 64, 70, 0.125, 512
        k_pool = torch.randn(pool_rows, Hkv, D, generator=g).to(torch.float8_e4m3fn)
        v_pool = torch.randn(pool_rows, Hkv, D, generator=g).to(torch.float8_e4m3fn)
        r2t = torch.randperm(pool_rows, generator=g)[:2 * 200].reshape(2, 200).to(torch.int32)
        # two requests in one extend: request 0 has 90 tokens (prefix 60 + chunk 30), request 1 a 20-token prefix-free chunk
        lens = torch.tensor([90, 20], dtype=torch.int32)
        seq_ids = torch.tensor([0] * 30 + [1] * 20, dtype=torch.int32)
        idx = torch.cat([causal_topk(90, topk)[60:], causal_topk(20, topk)])
        q = torch.randn(50, Hq, D, generator=g).to(torch.bfloat16)
        be = object.__new__(qb.QwenSparseAttnBackend)
        be._cuda_graph_max_tokens = 8           # the verify scratch holds 8 rows: the extend runs in 8-row slices
        be.req_to_token_pool = types.SimpleNamespace(req_to_token=r2t)
        be.req_to_token = r2t
        be._fa2_scratch, be._trtllm_sparse_tables = {}, {}
        be._trtllm_workspace = torch.zeros(16, dtype=torch.uint8)
        be.dcp_size = 1
        be.token_to_kv_pool = types.SimpleNamespace(get_key_buffer=lambda l: k_pool, get_value_buffer=lambda l: v_pool)
        md = types.SimpleNamespace(sequence_lengths=lens, token_to_batch_idx=seq_ids, row_req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                                   is_cuda_graph=False, fa2_valid_counts=None)
        be._resolve_metadata = lambda fb: md
        fb = types.SimpleNamespace(req_pool_indices=torch.tensor([0, 1], dtype=torch.int32))
        layer = types.SimpleNamespace(scaling=scale, layer_id=0)
        calls = []
        dec = lambda **kw: ref_decode(calls=calls, **kw)
        qb._resolve_trtllm_sparse_decode = lambda: dec
        qb._xqa_arch_major = lambda device: 12
        qb._XQA_FP8_STATE.clear()
        ext = be._forward_xqa_extend(q, layer, fb, idx)
        slices = list(calls[-7:])
        scratch = [int(v[0].shape[0]) for v in be._fa2_scratch.values()]
        # the same rows as VERIFY rows: per-row request and length, one call
        mdv = types.SimpleNamespace(sequence_lengths=lens[seq_ids.long()], row_req_pool_indices=seq_ids, is_cuda_graph=False,
                                    fa2_valid_counts=None)
        ver = be._forward_trtllm_sparse(q, k_pool, v_pool, layer, fb, mdv, idx, dec)
        ref = torch.zeros(50, Hq, D)
        for t in range(50):
            b = int(seq_ids[t])
            sel = idx[t][idx[t] >= 0].long()
            kk, vv = k_pool[r2t[b, sel].long()].float(), v_pool[r2t[b, sel].long()].float()
            for h in range(Hq):
                gi = h // (Hq // Hkv)
                ref[t, h] = torch.softmax((q[t, h].float() @ kk[:, gi].T) * scale, -1) @ vv[:, gi]
        print("RES", [bool(torch.equal(ext, ver)), round(float((ext.float().reshape(50, Hq, D) - ref).abs().max()), 4),
                      slices, scratch, str(next(iter(be._fa2_scratch))[2])])
    """)
    equal, ref_dev, slices, scratch, pack_dtype = r
    assert equal, r
    assert ref_dev < 0.05, r
    assert slices == [8, 8, 8, 8, 8, 8, 2], r      # 50 rows in slices of the verify capacity
    stride = 128                                   # top-k 70 -> two 64-row pages
    assert scratch == [8 * stride], r              # never grown past the verify scratch
    assert pack_dtype == "torch.float8_e4m3fn", r  # the verify's fp8 pack (self-test passed against the bf16 pack)


# ---------------------------------------------------------------------------------------------------------------- (2)


def test_routing_per_plan_through_the_backend_forward_methods():
    r = _res("""
        import torch.nn.functional as F

        class FakeCuda(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        def fc(t):
            return torch.Tensor._make_subclass(FakeCuda, t)

        seen = []
        qb.sparse_gqa_fwd_interface_triton = lambda q, *a, **k: (seen.append("prefill"), torch.zeros(q.shape))[1]
        qb.sparse_gqa_fwd_interface_triton_ck = lambda q, *a, **k: (seen.append("ck"), torch.zeros(q.shape))[1]
        qb._resolve_trtllm_sparse_decode = lambda: (lambda **kw: None)
        qb._qsa_rows_path_armed = lambda: True

        def mk(plan):
            be = object.__new__(qb.QwenSparseAttnBackend)
            be._phase_plan = plan
            be.dcp_size = 1
            be._cuda_graph_max_tokens = 4
            pool_k = torch.zeros(16, 2, 8)
            be.token_to_kv_pool = types.SimpleNamespace(get_key_buffer=lambda l: pool_k, get_value_buffer=lambda l: pool_k)
            be._set_kv_buffer = lambda *a: None
            be._rank_local_kv_inputs = lambda layer, k, v: (k, v)
            md = types.SimpleNamespace(sequence_lengths=torch.tensor([6]), token_to_batch_idx=torch.zeros(6, dtype=torch.int32),
                                       row_req_pool_indices=torch.tensor([0], dtype=torch.int32), is_cuda_graph=False,
                                       fa2_valid_counts=None)
            be._resolve_metadata = lambda fb: md
            be._rows_and_counts = lambda idx, md: (idx, None)
            be._attend_rows = lambda q, layer, rows, counts: (seen.append("rows"), torch.zeros(q.shape))[1]
            be._forward_trtllm_sparse = lambda q, *a, **k: (seen.append("xqa"), torch.zeros(q.shape[0], q.shape[1] * q.shape[2]))[1]
            return be

        class Mode:
            def __init__(self, verify):
                self.v = verify
            def is_target_verify(self):
                return self.v
            def is_draft_extend_v2(self):
                return False

        layer = types.SimpleNamespace(tp_q_head_num=4, head_dim=8, scaling=0.3, layer_id=0)
        def fb(prefix, verify=False):
            return types.SimpleNamespace(forward_mode=Mode(verify), extend_seq_lens_cpu=[6], seq_lens_cpu=[6 + prefix],
                                         extend_seq_lens=torch.tensor([6]), req_pool_indices=torch.tensor([0], dtype=torch.int32))
        q = fc(torch.zeros(6, 32))
        k = fc(torch.zeros(6, 2, 8))
        idx = fc(torch.zeros(6, 5, dtype=torch.int32))

        def phases(plan):
            out = []
            for name, call in (
                ("free", lambda be: be._forward_extend_impl(q, k, k, layer, fb(0), True, idx)),
                ("prefix", lambda be: be._forward_extend_impl(q, k, k, layer, fb(10), True, idx)),
                ("verify", lambda be: be._forward_extend_impl(q, k, k, layer, fb(10, True), True, idx)),
                ("decode", lambda be: be.forward_decode(q, k, k, layer, fb(10), True, idx)),
            ):
                seen.clear()
                call(mk(plan))
                out.append(seen[0])
            return out

        R = lambda **env: pk.resolve_plan(pk.QsaPhaseRequest(**env), xqa_available=True, rows_armed=True, dcp_size=1, fa_available=False)
        res = {
            "default": phases(R()),
            "prefill=rows": phases(R(prefill="rows")),
            "prefill=xqa": phases(R(prefill="xqa")),
            "decode=rows": phases(R(decode="rows")),
            "decode=xqa": phases(R(decode="xqa")),
            "same=decode": phases(R(same="decode")),
            "same=prefill": phases(R(same="prefill")),
            "no-plan double": phases(None),
        }
        print("RES", res)
    """)
    assert r["default"] == ["prefill", "rows", "xqa", "rows"], r
    assert r["no-plan double"] == ["prefill", "rows", "xqa", "rows"], r
    assert r["prefill=rows"] == ["rows", "rows", "xqa", "rows"], r
    assert r["prefill=xqa"] == ["xqa", "xqa", "xqa", "rows"], r
    assert r["decode=rows"] == ["prefill", "rows", "rows", "rows"], r
    assert r["decode=xqa"] == ["prefill", "rows", "xqa", "xqa"], r
    assert r["same=decode"] == ["xqa", "xqa", "xqa", "xqa"], r
    assert r["same=prefill"] == ["rows", "rows", "rows", "rows"], r


# ---------------------------------------------------------------------------------------------------------------- (5)


def test_indexer_decode_mqa_in_prefill_selects_the_prefill_mqas_tokens():
    r = _res("""
        from flliper.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
        from flliper.srt.layers.attention.qsa.metadata import QSAIndexerMetadata

        g = torch.Generator().manual_seed(9)
        ratio, cps, Dh, heads = 4, 2, 32, 4           # full page 8 tokens, compressed page 2 keys
        token_topk = 8                                # block_topk 2
        lens = [44, 23]
        page = cps * ratio
        n_pages = 20
        pool_buf = torch.randn(n_pages * cps, 1, Dh, generator=g).to(torch.bfloat16)
        pool = types.SimpleNamespace(qsa_compressed_page_size=cps, qsa_compressed_capacity=n_pages * cps, qsa_index_kv_heads=1, qsa_index_head_dim=Dh,
                                     get_qsa_compressed_k_buffer=lambda layer: pool_buf)
        width = 48
        perm = torch.randperm(n_pages, generator=g)
        slot_table = torch.full((2, width), -1, dtype=torch.int32)
        for b, L in enumerate(lens):
            pages = perm[b * 6:(b + 1) * 6]
            for t in range(L):
                slot_table[b, t] = int(pages[t // page]) * page + t % page
        # a 12-token chunk of request 0 (positions 32..43) and the whole 23 tokens of request 1
        positions = torch.cat([torch.arange(32, 44), torch.arange(0, 23)])
        seq_ids = torch.tensor([0] * 12 + [1] * 23, dtype=torch.int32)
        md = types.SimpleNamespace(token_to_kv_pool=pool, compress_ratio=ratio, sequence_lengths=torch.tensor(lens, dtype=torch.int32),
                                   token_slot_table=slot_table, token_to_batch_idx=seq_ids, get_token_to_batch_idx=lambda: seq_ids)
        ix = object.__new__(QSAIndexer)
        ix.layer_id, ix.compress_ratio, ix.token_topk, ix.block_topk = 0, ratio, token_topk, token_topk // ratio
        q = torch.randn(35, heads, Dh, generator=g).to(torch.bfloat16)
        keys, starts, ends, seq = QSAIndexerMetadata.get_prefill_mqa_inputs(md, 0, positions)
        row_lens = seq.index_select(0, seq_ids.long())
        a = ix.select_prefill_tokens(q, keys, starts, ends, positions, row_lens)
        b = ix.select_prefill_tokens_decode_kernel(q, md, positions, row_lens)
        same_sets = all(sorted(x for x in a[i].tolist() if x >= 0) == sorted(x for x in b[i].tolist() if x >= 0) for i in range(35))
        os.environ["FLLIPER_QSA_TOPK_SORTED"] = "1"
        a2 = ix.select_prefill_tokens(q, keys, starts, ends, positions, row_lens)
        b2 = ix.select_prefill_tokens_decode_kernel(q, md, positions, row_lens)
        print("RES", [same_sets, bool(torch.equal(a2, b2)), int((a >= 0).sum())])
    """)
    same_sets, sorted_equal, n_valid = r
    assert same_sets and sorted_equal and n_valid > 35, r
