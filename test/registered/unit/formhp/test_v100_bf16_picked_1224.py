# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-DRAFT-VOCAB): the listed rows of a BF16 weight, and the others for the rows that ask (jit_kernel/csrc/gemm/bf16_rows_picked.cuh, from bf16_rows.cuh, after Basalt v0.10.0).

The kernel's own source on the CPU (cuda_block_sim), every built variant against the product in fp32: the list's columns, -inf behind it, the whole weight for a row that asks, nothing outside, no byte of the
weight read that nobody asked for. Planted faults have to show. Both lists of variants are one."""
from __future__ import annotations

import os
import re
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import flliper.jit_kernel as jk
from flliper.jit_kernel import bf16_rows_picked as bp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.abspath(jk.__file__)), "csrc", "gemm")
K, ALL, LISTED, N = 2560, 256, 64, 300                                                              # 64 of 256 rows of a weight that has more


def compiled(d, swap=()):
    src = open(os.path.join(SRC, "bf16_rows_picked.cuh"), encoding="utf-8").read()
    for a, b in swap:
        assert src.count(a) == 1, (src.count(a), a)
        src = src.replace(a, b)
    with open(os.path.join(d, "bf16_rows_picked.cuh"), "w", encoding="utf-8") as f:
        f.write(src)
    exe = os.path.join(d, "sim")
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-w", f"-I{d}", f"-I{os.path.join(HERE, 'cuda_block_sim')}", "-o", exe, os.path.join(HERE, "cuda_block_sim", "bf16_picked_sim.cpp")],
                   check=True, timeout=300)
    return exe


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return compiled(str(tmp_path_factory.mktemp("picked")))


def case(rows, asks=(), seed=1):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(N, K, generator=g).to(torch.bfloat16)
    x = (torch.randn(rows, K, generator=g) * torch.exp(torch.randn(rows, 1, generator=g))).to(torch.bfloat16)
    order = torch.randperm(N, generator=g)[:ALL].int()
    order[:LISTED] = order[:LISTED].sort().values
    whole = torch.zeros(64, dtype=torch.uint8)
    whole[list(asks)] = 1
    return x, w, order, whole


def run(exe, d, x, w, order, whole, cfg, listed=LISTED):
    d = str(d)
    rows, ldy = int(x.shape[0]), int(order.numel())
    np.array([rows, K, listed, ldy, K, ldy], np.int64).tofile(os.path.join(d, "meta"))
    for n, t in (("w", w), ("x", x), ("order", order), ("whole", whole)):
        t.contiguous().view(torch.uint8).numpy().tofile(os.path.join(d, n))
    r = subprocess.run([exe, d] + [str(v) for v in cfg], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-400:]
    return torch.from_numpy(np.fromfile(os.path.join(d, "y"), dtype=np.int16).copy()).view(torch.bfloat16).view(rows, ldy), int(r.stdout)


def wanted(x, w, order, whole, listed=LISTED):
    y = x.float() @ w[order.long()].float().T
    size = x.float().abs() @ w[order.long()].float().abs().T
    y[:, listed:][whole[: int(x.shape[0])] == 0] = float("-inf")
    return y, size


def right(got, want, size):
    if bool(torch.isnan(got).any()) or not torch.equal(torch.isinf(got), torch.isinf(want)):
        return False
    there = ~torch.isinf(want)
    return bool(((got.float() - want).abs()[there] <= want.abs()[there] * 2.0 ** -8 + size[there] * 2.0 ** -18).all())


@pytest.mark.parametrize("cfg", bp.VARIANTS, ids=str)
def test_the_list_and_who_asks_for_more(exe, tmp_path, cfg):
    most = 8 * cfg[0]
    for rows, asks in ((most, ()), (most - 1, (most - 2,)), (min(64, 2 * most - 1), (0, most - 1, min(64, 2 * most - 1) - 1))):
        x, w, order, whole = case(rows, asks)
        got, read = run(exe, tmp_path, x, w, order, whole, cfg)
        assert right(got, *wanted(x, w, order, whole)), (cfg, rows, asks)
        blocks = -(-rows // most)
        asked = {a // most for a in asks}
        assert read == (blocks * LISTED + len(asked) * (ALL - LISTED)) * K * 2, "no byte of the weight nobody asked for"


def test_a_byte_behind_the_last_row_asks_for_nothing_and_a_full_list_is_the_whole_weight(exe, tmp_path):
    x, w, order, whole = case(7)
    whole[7:] = 1                                                                                     # what lies there belongs to nobody's row
    got, read = run(exe, tmp_path, x, w, order, whole, (1, 1, 20, 16))
    whole[7:] = 0
    assert right(got, *wanted(x, w, order, whole)) and read == LISTED * K * 2
    got, _ = run(exe, tmp_path, x, w, order, whole, (1, 1, 20, 16), listed=ALL)
    assert right(got, *wanted(x, w, order, whole, listed=ALL)) and not bool(torch.isinf(got).any())


FAULTS = {
    "the list is not looked at": ("(int64_t) who[8] * ldw_bytes", "(int64_t) (who[0] + 8) * ldw_bytes"),
    "a row that asks is not heard": ("first || ((asks[ct] >> c) & 1u) != 0u ? bf16_rn(v)", "first ? bf16_rn(v)"),
    "a neighbour of a row that asks gets the whole weight": ("first || ((asks[ct] >> c) & 1u) != 0u ? bf16_rn(v)", "true ? bf16_rn(v)"),
    "the columns behind the list are left as they lay": ("if (c < m_rows) *reinterpret_cast<uint4*>", "if (c < 0) *reinterpret_cast<uint4*>"),
    "a row that is not there is written": ("if (c < m_rows) *reinterpret_cast<uint4*>", "if (c < m_rows + 1) *reinterpret_cast<uint4*>"),
    "the next turn does not wait for the sums": ("    if (!first) __syncthreads();                   // the turn before has read its sums\n", ""),
    "a byte behind the last row asks": ("if (col0 + 8 * tid + c < m_rows) v |=", "if (true) v |="),
}


@pytest.mark.parametrize("name", list(FAULTS))
def test_planted_faults_show(tmp_path, name):
    bad = compiled(str(tmp_path), [FAULTS[name]])
    x, w, order, whole = case(7, (2,))
    if name == "a byte behind the last row asks":
        whole[:] = 0
        whole[7] = 1
    try:
        if name in ("the columns behind the list are left as they lay", "a row that is not there is written"):
            whole[:] = 0
        got, read = run(bad, tmp_path, x, w, order, whole, (1, 1, 20, 16) if name != "the next turn does not wait for the sums" else (1, 4, 5, 16))
    except AssertionError:
        return                                                                                        # the bench itself refused it: outside, or a barrier missed
    whole[7:] = 0
    assert not right(got, *wanted(x, w, order, whole)) or read != LISTED * K * 2 and name == "a byte behind the last row asks", name


def test_python_and_source_name_the_same_variants_and_a_block_holds_them():
    src = open(os.path.join(SRC, "bf16_rows_picked.cuh"), encoding="utf-8").read()
    s = src[src.index("#define BF16_PICKED_VARIANTS"): src.index("namespace {", src.index("#define BF16_PICKED_VARIANTS"))]
    assert {tuple(int(v) for v in m) for m in re.findall(r"BF16P\((\d+), (\d+), (\d+), (\d+)\)", s)} == set(bp.VARIANTS)
    sim = open(os.path.join(HERE, "cuda_block_sim", "bf16_picked_sim.cpp"), encoding="utf-8").read()
    assert {tuple(int(v) for v in m) for m in re.findall(r"\bV\((\d+), (\d+), (\d+), (\d+)\)", sim)} == set(bp.VARIANTS)
    for ct, rt, kw, xs in bp.VARIANTS:
        assert rt * kw * ct * 128 * 4 + 4 * ct <= 48 * 1024 and 32 * rt * kw <= 1024 and xs in (8, 16) and bp.TILE % (16 * rt) == 0
    for m in range(1, 65):
        got = bp.candidates(m, K)
        assert got and got[0] == bp.BY_ROWS[next(b for b in (8, 16, 32, 64) if m <= b)][0] and len(set(got)) == len(got)


def test_what_does_not_fit_is_said_before_the_card():
    x, w = torch.zeros(7, K, dtype=torch.bfloat16), torch.zeros(N, K, dtype=torch.bfloat16)
    order = torch.arange(ALL, dtype=torch.int32)
    lines = (int(x.data_ptr()) | int(w.data_ptr())) % 32 == 0
    assert bp.fits(x, w, order, LISTED) == lines
    assert not bp.fits(x, w, order, 60) and not bp.fits(x, w, order.long(), LISTED) and not bp.fits(x.float(), w, order, LISTED) and not bp.fits(x, w, order[:100], LISTED)
    assert not bp.fits(torch.zeros(65, K, dtype=torch.bfloat16), w, order, LISTED)
