# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): the decode's index scores with ONE key tile for a request's rows (Basalt v0.10.0, MIT: src/models/mistral5/kernels/sdsa.cu
idx_scores_decode_stage) -- kernels.ops.attention.dsa_index_score._dsa_score_rows_kernel.

  * the kernel in Triton's CPU interpreter = the exact rule in float64, for 1 to 9 rows, lengths about the tile's edges, several programs a block, the table form and the
    copied page, FP8 and plain keys, -inf behind each row and nothing behind the block;
  * the boot's self-test (the tolerance contract) holds on it and turns it OFF, named, for a kernel that takes another row's weights, another row of the page table, or
    leaves the last tile out; the boot goes on with today's launch;
  * the bit-for-bit test of today's launch keeps testing today's launch whatever the switch says (it would have stopped the boot);
  * the compile probe for the 5090 and the 3080: one bf16 product a tile, no more reads of card memory a program than today's, for four times the rows."""
import os
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "..", "..", "..", "python")

CODE = r"""
import importlib.util, os, sys, tempfile, torch
from flliper.kernels.ops.attention import dsa_index_score as D
name, H = sys.argv[1], int(sys.argv[2])
MUT = {"weights": ("    wv = tl.load(w + offs_c, mask=m_c, other=0.0)\n", "    wv = tl.load(w + (offs_c + H) % (t_n * H), mask=m_c, other=0.0)\n"),
       "page": ("return page + tl.load(prow + pb).to(tl.int64) * pstride", "return page + tl.load(prow + pb).to(tl.int64) * 0"),
       "tail": ("    tiles = (n_blk + BN - 1) // BN\n", "    tiles = n_blk // BN\n")}
if name in MUT:                                    # a module file of its own: Triton reads a kernel's source
    a, b = MUT[name]
    src = open(D.__file__).read()
    assert a in src
    i = src.index("def _dsa_score_rows_kernel") if name != "page" else 0
    j = src.index(a, i)
    path = tempfile.mkdtemp() + "/dsa_rows_mutant.py"
    open(path, "w").write(src[:j] + b + src[j + len(a):])
    spec = importlib.util.spec_from_file_location("dsa_rows_mutant", path)
    D = importlib.util.module_from_spec(spec); sys.modules["dsa_rows_mutant"] = D; spec.loader.exec_module(D)
if name == "page":                                 # only the NEW launch reads the wrong row: today's keeps the original helper
    from flliper.kernels.ops.attention import dsa_index_score as O
    old = O.dsa_index_scores
    new = D.dsa_index_scores
    D.dsa_index_scores = lambda *a, rows_tile=None, **k: (new if rows_tile else old)(*a, rows_tile=rows_tile, **k)
if name == "exact":
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows
    g = torch.Generator().manual_seed(5)
    d = 128
    worst = 0.0
    for progs in (1, 3):
        D.persistent_programs = lambda rows, n, sms, p=progs: p
        for fp8 in (True, False):
            for T, n, width in ((1, 63, 70), (2, 64, 64), (3, 65, 200), (4, 257, 300), (5, 130, 131), (9, 200, 256)):
                q = torch.randn(T, H, d, generator=g).to(torch.float16)
                w = torch.randn(T, H, generator=g)
                kf = torch.randn(400, d, generator=g)
                keys = quant_index_rows(kf.to(torch.bfloat16)).contiguous() if fp8 else kf.to(torch.float16).contiguous()
                kd = (keys[:, :d].contiguous().view(torch.float8_e4m3fn).double() * keys[:, d:].contiguous().view(torch.float32).double()) if fp8 else keys.double()
                table = torch.stack([torch.randperm(400, generator=g)[: width + 5] for _ in range(3)]).to(torch.int32).contiguous()
                prow = torch.tensor([1, 2, 0]); pos = (n - 1 - torch.arange(T).flip(0)).clamp(min=0).to(torch.int32)
                for form in ("table", "page"):
                    row = table[2]
                    out = torch.full((T * width,), 7.0)
                    kw = dict(prow=prow, pb=1) if form == "table" else {}
                    got = D.dsa_index_scores(q, w, keys, table if form == "table" else row, width, pos=pos, causal_only=True, out=out, rows_tile=True, **kw)
                    want = (torch.relu(torch.einsum("thd,nd->thn", q.double(), kd[row[:width].long()])) * w.double()[..., None]).sum(1)
                    BR = 4
                    for t in range(T):
                        p, deep = int(pos[t]), int(pos[t // BR * BR: t // BR * BR + BR].max())
                        worst = max(worst, float((got[t, : p + 1].double() - want[t, : p + 1]).abs().max() / want[t].abs().max()))
                        end = min(width, (deep // 64 + 1) * 64)
                        assert bool(torch.isinf(got[t, p + 1: end]).all()) and bool((got[t, end:] == 7.0).all()), (progs, T, n, form, t)
    assert worst < 2e-6, worst
    print("EXACT", worst)
else:
    txt = D.rows_selftest("cpu", H, 128, topk=10 ** 9, lengths=(4, 63, 64, 65, 129, 2048))        # the top-k's module needs a card: not asked here
    os.environ["FLLIPER_ML5_INDEX_ROWS"] = "1"
    print("ON" if D.rows_kernel_on() else "OFF", txt)
"""


def _run(name, heads=4):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=PY, OMP_NUM_THREADS="2")
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", CODE, name, str(heads)], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-3000:]
    return r.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("heads", [4, 8])       # the 95B and the 422B
def test_the_kernel_is_the_exact_rule_for_every_row_form_and_edge(heads):
    assert _run("exact", heads).startswith("EXACT")


@pytest.mark.parametrize("heads", [4, 8])
def test_the_self_test_holds_on_it_by_the_tolerance_contract(heads):
    line = _run("selftest", heads)
    assert "1 to 4 rows" in line, line
    assert line.startswith("ON ") and "within" in line and "rows or requests exchanged are seen" in line, line


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("mutant", ["weights", "page", "tail"])
def test_the_self_test_turns_a_wrong_kernel_off_and_names_it(mutant, heads):
    line = _run(mutant, heads)
    assert line.startswith("OFF length "), line


def test_four_rows_share_a_tile_with_four_heads_and_with_eight():
    from flliper.kernels.ops.attention.dsa_index_score import rows_a_tile

    assert [rows_a_tile(h) for h in (1, 2, 4, 8, 16, 3, 12)] == [16, 8, 4, 4, 1, 1, 1]


def test_the_switch_the_verdict_and_the_test_of_todays_launch(monkeypatch):
    import inspect

    from flliper.kernels.ops.attention import dsa_index_score as D

    monkeypatch.setattr(D, "_ROWS_OFF", [None])
    monkeypatch.setattr(D, "_PERSIST_OFF", [None])
    monkeypatch.delenv(D.ROWS_ENV, raising=False)
    assert D.rows_kernel_on() is (D.ROWS_DEFAULT == "1")
    monkeypatch.setenv(D.ROWS_ENV, "1")
    assert D.rows_kernel_on()
    D._ROWS_OFF[0] = "a score differs"
    assert not D.rows_kernel_on()
    src = inspect.getsource(D._persistent_check)
    assert src.count("dsa_index_scores(") == src.count("rows_tile=False") + 1       # every causal launch; the one without is the plain tile launch
    from flliper.srt.models import mistral_large_5 as M

    m = inspect.getsource(M)
    assert m.index("_dsi.persistent_selftest(") < m.index("_dsi.rows_selftest(") and "rb / float(1 << 20)):\n                        _rows_txt" in m
    assert 2 ** 20 * 100 < D.rows_selftest_bytes(128) < 2 ** 20 * 200


PROBE = r"""
import re, sys, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import compile as tcompile
from flliper.kernels.ops.attention import dsa_index_score as S
P = {"q": "*bf16", "w": "*fp32", "keys": "*u8", "kscale": "*fp32", "page": "*i32", "prow": "*i64", "pb": "i32", "pstride": "i64", "out": "*fp32", "pos": "*i32", "n_ctx": "i32", "t_n": "i32", "progs": "i32"}
def build(k, const, arch):
    names = k.arg_names if hasattr(k, "arg_names") else list(k.signature.parameters)
    r = tcompile(triton.compiler.ASTSource(k, {n: P[n] for n in names if n not in const}, const, {}), target=GPUTarget("cuda", arch, 32), options={"num_warps": 4})
    p = r.asm["ptx"]
    return len(re.findall(r"\bmma[.]sync[.]aligned[.]m16n8k16[.]row[.]col[.]f32[.]bf16[.]bf16[.]f32", p)), len(re.findall(r"ld[.]global", p))
for arch in (120, 86):
    old = build(S._dsa_score_persistent_kernel, dict(H=4, HP=16, D=128, BN=64, FP8=True, ROW=132, PROW=True), arch)
    new = build(S._dsa_score_rows_kernel, dict(H=4, BR=4, D=128, BN=64, FP8=True, ROW=132, PROW=True), arch)
    print("PROBE", arch, *old, *new)
"""


def test_the_compile_probe_for_both_cards():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=PY)
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", PROBE], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    lines = [ln.split() for ln in r.stdout.splitlines() if ln.startswith("PROBE")]
    assert [ln[1] for ln in lines] == ["120", "86"]
    for _p, _arch, mma_old, ld_old, mma_new, ld_new in lines:
        assert int(mma_new) == int(mma_old) and int(ld_new) <= int(ld_old) + 8, lines
