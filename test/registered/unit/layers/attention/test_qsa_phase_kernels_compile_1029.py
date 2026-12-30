"""formhp-attnsel-1029: every Triton launch the phase switches can reach COMPILES for sm_120 (5090 host) and sm_86 (3080
peers) -- without a GPU (``flliper.test.triton_compile_check``: the wrappers run with the launch recorded, each distinct launch
goes through triton.compile, frontend to ptxas).

New launch forms of the switch: the rows kernel at a PINNED config for every row count (1 verify row up to a 16k chunk; with
and without the counts bound; each fp8 decode), and the verify's pack (fp8 RAW and the bf16 dequantizing form) at extend row
counts. The prefix-free prefill kernel (unchanged, the 'auto' path) is compiled alongside. NF geometry: 24 q heads, 2 kv
heads, head dim 256, top-k 2051, fp8 e4m3 pool.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

import pytest

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "python"))

_CODE = textwrap.dedent(
    """
    import sys, torch
    from flliper.srt.layers.attention.qsa import sparse_attn as sa
    from flliper.test import triton_compile_check as tcc
    cc = int(sys.argv[1])
    Hq, Hkv, D, K = 24, 2, 256, 2051
    pool = 4096
    k8 = torch.zeros(pool, Hkv, D, dtype=torch.float8_e4m3fn)
    v8 = torch.zeros_like(k8)
    pins = [(64, 8, 2)] if cc == 120 else [(64, 8, 2), (32, 8, 2), (16, 1, 2)]
    sa._get_prefill_config = lambda total_q: (16, 1, 2) if total_q > 512 else (32, 8, 2)
    with tcc.capture(sa, "_sparse_attn_rows_fwd") as rows_rec:
        for pin in pins:
            sa.pin_rows_config(pin)
            for T in (1, 8, 48, 64):
                q = torch.zeros(T, Hq, D, dtype=torch.bfloat16)
                rows = torch.zeros(T, K, dtype=torch.int32)
                for dec in ("", "exp2", "bits", "ptx"):
                    sa._FP8_DECODE_CACHE.clear()
                    sa._rows_fp8_decode = (lambda m=dec: {"": 0, "exp2": 0, "bits": 1, "ptx": 2}[m])
                    for counts in (None, torch.zeros(T, dtype=torch.int32)):
                        sa.sparse_attn_rows_triton(q, k8, v8, rows, 0.0625, row_counts=counts)
            # a bf16 pool (the dense-check / test form)
            sa.sparse_attn_rows_triton(torch.zeros(8, Hq, D, dtype=torch.bfloat16), k8.to(torch.bfloat16), v8.to(torch.bfloat16),
                                       torch.zeros(8, K, dtype=torch.int32), 0.0625)
    sa.pin_rows_config(None)
    with tcc.capture(sa, "_compact_kv") as pack_rec, tcc.capture(sa, "_fa2_valid_counts") as cnt_rec:
        for T in (8, 48, 64):
            stride = 33 * 64
            r2t = torch.zeros(T, 8192, dtype=torch.int32)
            idx = torch.zeros(T, K, dtype=torch.int32)
            seq = torch.zeros(T, dtype=torch.int32)
            cu = torch.zeros(T + 1, dtype=torch.int32)
            for out_dt in (torch.float8_e4m3fn, torch.bfloat16):
                ok = torch.zeros(T * stride, Hkv, D, dtype=out_dt)
                sa.qwen_sparse_valid_counts_triton(seq, idx, seq, T, K)
                sa.qwen_sparse_kv_extraction_compact_triton(k8, v8, r2t, seq, idx, seq, cu, ok, ok.clone(), T, K,
                                                           zero_fill_cols=stride)
    with tcc.capture(sa, "_sparse_gqa_prefill") as pre_rec:
        for T in (64, 16384):
            q = torch.zeros(T, Hq, D, dtype=torch.bfloat16)
            kv = torch.zeros(T, Hkv, D, dtype=torch.bfloat16)
            sa.sparse_gqa_fwd_interface_triton(q, kv, kv, T, torch.zeros(T, K, dtype=torch.int32),
                                               torch.tensor([0, T], dtype=torch.int32), 0.0625)
    res = tcc.compile_all(rows_rec + pack_rec + cnt_rec + pre_rec, cc=cc)
    bad = [k + " -> " + e for k, e in res if e is not None]
    print("RES", [len(rows_rec), len(pack_rec), len(cnt_rec), len(pre_rec), len(res), bad[:4]])
    """
)


@pytest.mark.parametrize("cc", [120, 86])
def test_phase_switch_launches_compile(cc):
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _CODE, str(cc)], env=env, capture_output=True, text=True, timeout=3000)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_rows, n_pack, n_cnt, n_pre, n_compiled, bad = ast.literal_eval(out[0][4:])
    # recorded launches, not a vacuous pass (28.10.: a compile test with 0 recorded launches 'passed' a broken kernel)
    assert n_rows >= 4 * 4 * 2 and n_pack >= 6 and n_cnt >= 3 and n_pre >= 2, out
    assert n_compiled >= 8, out
    assert bad == [], bad
