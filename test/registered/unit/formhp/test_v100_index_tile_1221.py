"""v100 (2):
the release's config scores the indexer in FP8 (params.json ``dsa.fp8_indexer: true``,
``quantization.quantize_indexer_q_projection: true``), so the prefill's index scores take Basalt's form (src/models/mistral5/kernels/
sdsa.cu, MIT): the queries as e4m3 codes with a power-of-two scale a row and head folded into the head weight (idx_prepare_stage :131-145,
pow2_scale :38-43), the score tile of 32 rows x 128 keys with the rows' 4 heads as the MMA's rows and one key tile for the 32 rows
(idx_scores_wide_stage :189-269) -- kernels.ops.attention.dsa_index_score.dsa_index_scores_tile.

  * q_fp8_rows = Basalt's rule (the smallest power of two >= max / 448, saturated e4m3 codes, w x s) on rows with zeros and large values;
  * the kernel (Triton's interpreter) = its exact rule in float64 (scores_tile_reference) to ~1e-7 of a row's largest, -inf exactly behind
    each row's position, the page form and the table form, row counts that are no multiple of 32, a depth that is no multiple of 128;
  * the scores of the dequantised operands: relu(q' . k') x w x s_q x s_k = the tile's (the scales are powers of two);
  * MUTANTS caught: the q scale not folded into the weight; the heads summed before the relu;
  * the COMPILE PROBE: sm_120 builds (the plain m16n8k32 e4m3 MMA); sm_86 does not (no FP8 MMA on the 3080: score_tile_on keeps it off).
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from flliper.kernels.ops.attention import dsa_index_score as D


def test_q_fp8_rows_is_basalts_rule():
    g = torch.Generator().manual_seed(1)
    q = torch.randn(5, 4, 128, generator=g) * torch.tensor([1e-3, 1.0, 300.0, 1e4]).view(1, 4, 1)
    q[0, 0] = 0.0                                                              # an all-zero row-head: scale 0, codes 0, weight 0
    w = torch.randn(5, 4, generator=g)
    qc, qw = D.q_fp8_rows(q.to(torch.bfloat16), w)
    amax = q.to(torch.bfloat16).float().abs().amax(-1)
    s = D.pow2_scale(amax)
    for t in range(5):
        for h in range(4):
            a = float(amax[t, h])
            if a == 0.0:
                assert float(s[t, h]) == 0.0 and int(qc[t, h].abs().sum()) == 0 and float(qw[t, h]) == 0.0
                continue
            sv = float(s[t, h])
            assert sv >= a / 448.0 and sv / 2.0 < a / 448.0 and (sv == 2.0 ** round(torch.log2(torch.tensor(sv)).item()))
    dq = qc.view(torch.float8_e4m3fn).float()
    assert float(dq.abs().max()) <= 448.0
    want = (q.to(torch.bfloat16).float() / torch.where(s == 0, torch.ones_like(s), s)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(qc, want.view(torch.uint8))
    assert torch.allclose(qw, w * s)


def _keys(n, d, g):
    kf = torch.randn(n, d, generator=g)
    ks = D.pow2_scale(kf.abs().amax(-1))
    codes = (kf / ks[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat([codes, ks.view(torch.uint8).reshape(n, 4)], 1).contiguous()


def test_the_rule_is_the_score_of_the_dequantised_operands():
    g = torch.Generator().manual_seed(2)
    T, H, d, n = 6, 4, 128, 50
    q = torch.randn(T, H, d, generator=g).to(torch.bfloat16)
    w = torch.randn(T, H, generator=g)
    keys = _keys(n, d, g)
    page = torch.randperm(n, generator=g).to(torch.int32)
    pos = torch.tensor([49, 30, 0, 10, 20, 49], dtype=torch.int32)
    qc, qw = D.q_fp8_rows(q, w)
    ref = D.scores_tile_reference(qc, qw, keys, page, n, pos)
    s_q = D.pow2_scale(q.float().abs().amax(-1))
    qd = qc.view(torch.float8_e4m3fn).double() * s_q.double()[..., None]                # the dequantised queries
    kr = keys[page.long()]
    kd = kr[:, :d].contiguous().view(torch.float8_e4m3fn).double() * kr[:, d:].contiguous().view(torch.float32).double()
    plain = (torch.relu(torch.einsum("thd,nd->thn", qd, kd)) * w.double()[..., None]).sum(1)
    plain = plain.masked_fill(torch.arange(n)[None, :] > pos.long()[:, None], float("-inf"))
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(plain))
    assert float((ref[fin] - plain[fin]).abs().max()) <= 1e-9 * float(plain[fin].abs().max())


CODE = r'''
import sys, torch
mutant = sys.argv[1]
from flliper.kernels.ops.attention import dsa_index_score as D
if mutant != "0":   # a module file of its own: Triton reads a kernel's source
    import importlib.util, tempfile
    src = open(D.__file__).read()
    if mutant == "qscale":
        a, b = "    return codes.contiguous(), (w.float() * s).contiguous()", "    return codes.contiguous(), w.float().contiguous()"
    else:
        a = "    s = tl.maximum(s, 0.0) * wv[:, None]\n    sc = tl.sum(tl.reshape(s, [BR, H, BN]), axis=1) * ks[None, :]"
        b = "    s = s * wv[:, None]\n    sc = tl.maximum(tl.sum(tl.reshape(s, [BR, H, BN]), axis=1), 0.0) * ks[None, :]"
    assert src.count(a) == 1, a
    path = tempfile.mkdtemp() + "/dsa_tile_mutant.py"
    open(path, "w").write(src.replace(a, b))
    spec = importlib.util.spec_from_file_location("dsa_tile_mutant", path)
    D = importlib.util.module_from_spec(spec)
    sys.modules["dsa_tile_mutant"] = D
    spec.loader.exec_module(D)
from flliper.kernels.ops.attention import dsa_index_score as REF
g = torch.Generator().manual_seed(3)
def keys_of(n, d):
    kf = torch.randn(n, d, generator=g)
    ks = REF.pow2_scale(kf.abs().amax(-1))
    codes = (kf / ks[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat([codes, ks.view(torch.uint8).reshape(n, 4)], 1).contiguous()
worst = 0.0
for T, n in ((5, 100), (40, 300), (33, 257)):        # rows no multiple of 32, depths no multiple of 128
    q = (torch.randn(T, 4, 128, generator=g) * 3.0).to(torch.bfloat16)
    w = torch.randn(T, 4, generator=g)
    keys = keys_of(n, 128)
    page = torch.randperm(n, generator=g).to(torch.int32)
    pos = torch.randint(0, n, (T,), generator=g).to(torch.int32)
    pos[0] = n - 1
    qc, qw = D.q_fp8_rows(q, w)
    rc, rw = REF.q_fp8_rows(q, w)
    ref = REF.scores_tile_reference(rc, rw, keys, page, n, pos)
    for form in ("page", "table"):
        if form == "page":
            got = D.dsa_index_scores_tile(qc, qw, keys, page, n, pos)
        else:
            table = torch.zeros(3, n + 9, dtype=torch.int32)
            table[2, :n] = page
            got = D.dsa_index_scores_tile(qc, qw, keys, table, n, pos, prow=torch.tensor([1, 0, 2]), pb=2)
        fin = torch.isfinite(ref)
        assert torch.equal(fin, torch.isfinite(got)), f"T {T} n {n} {form}: the -inf behind the positions"
        assert bool((got[~fin] == float("-inf")).all())
        scale = ref.masked_fill(~fin, 0.0).abs().amax(-1).clamp_min(1e-30)
        rel = float(((got.double() - ref).masked_fill(~fin, 0.0).abs() / scale[:, None]).max())
        assert rel <= REF.TILE_TOL, f"T {T} n {n} {form}: {rel:.2e} of a row's largest from the exact rule"
        worst = max(worst, rel)
print(f"TILE-INTERP OK worst {worst:.1e}")
'''


def _run(mutant="0"):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", CODE, mutant], env=env, capture_output=True, text=True, timeout=1200)
    return r.returncode == 0 and "TILE-INTERP OK" in r.stdout, (r.stdout or "")[-2000:] + (r.stderr or "")[-3000:]


def test_the_tile_is_its_exact_rule_in_the_interpreter():
    ok, out = _run()
    assert ok, out


@pytest.mark.parametrize("mutant", ["qscale", "relu_after_sum"])
def test_mutants_are_caught(mutant):
    ok, out = _run(mutant)
    assert not ok and "AssertionError" in out, out


PROBE = r'''
import torch
from flliper.test import triton_compile_check as tcc
from flliper.kernels.ops.attention import dsa_index_score as D
launches = []
for prow in (False, True):
    with tcc.capture(D, "_dsa_score_tile_kernel") as r:
        qc, qw = torch.zeros(4096, 4, 128, dtype=torch.uint8), torch.zeros(4096, 4)
        keys, pos = torch.zeros(1024, 132, dtype=torch.uint8), torch.zeros(4096, dtype=torch.int32)
        if prow:
            D.dsa_index_scores_tile(qc, qw, keys, torch.zeros(3, 70000, dtype=torch.int32), 65536, pos, prow=torch.zeros(3, dtype=torch.int64), pb=1)
        else:
            D.dsa_index_scores_tile(qc, qw, keys, torch.zeros(70000, dtype=torch.int32), 65536, pos)
    launches += r
assert len(launches) == 2
for cc in (120, 86):
    res = tcc.compile_all(launches, cc=cc)
    bad = sum(1 for _k, e in res if e)
    print(f"CC {cc} compiled {len(res)} bad {bad}")
'''


def test_the_compile_probe_builds_for_sm120_and_not_for_sm86():
    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, timeout=1200)
    out = (r.stdout or "") + (r.stderr or "")
    if "No module named 'triton.backends.nvidia'" in out:
        pytest.skip("no NVIDIA Triton backend in this environment")
    assert r.returncode == 0, out[-3000:]
    assert "CC 120 compiled 2 bad 0" in r.stdout, out[-3000:]
    assert "CC 86 compiled 2 bad 2" in r.stdout, out[-3000:]      # no FP8 MMA on the 3080: score_tile_on keeps the tile off there


def test_score_tile_on_follows_the_switch_and_the_card(monkeypatch):
    monkeypatch.delenv("FLLIPER_ML5_INDEX_TILE", raising=False)
    assert not D.score_tile_on("cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    assert D.score_tile_on("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 6))
    assert not D.score_tile_on("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    monkeypatch.setenv("FLLIPER_ML5_INDEX_TILE", "0")
    assert not D.score_tile_on("cuda:0")


def test_the_prefill_takes_the_tile_and_the_boot_checks_it():
    """The wiring (no card here): the pool attention computes the queries' FP8 operands once a layer and scores an eager prefill on FP8 index
    rows in the tile; the boot runs ML5-INDEX-TILE SELFTEST (or names why it is off)."""
    import inspect

    from flliper.srt.models import mistral_large_5 as M

    src = inspect.getsource(M._mqa_pool_attend)
    assert "tile = _dsi_t.q_fp8_rows(iq, iwf)" in src and "_dsi_t.dsa_index_scores_tile(tile[0][a:e], tile[1][a:e]" in src
    assert "and not same_ctx" in src                                   # a captured pass (the page table's width) keeps its launch
    boot = inspect.getsource(M.MistralLarge5ForCausalLM)
    assert '_boot_check("ML5-INDEX-TILE"' in boot and "ML5-INDEX-TILE off" in boot        # nemochonk-1222: a failure turns the tile off, named
