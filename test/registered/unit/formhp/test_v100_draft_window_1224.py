# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-DRAFT-CELLS): the DFlash draft's attention over int8 cells with their scales, in one launch (jit_kernel/csrc/attention/draft_window.cuh, after Basalt v0.10.0).

The kernel's own source on the CPU (cuda_block_sim) against the attention written down in FP64, over the rows formhp_kvint8 packs: full windows and short ones down to none, every number of parts, sessions of
different lengths side by side, the reach of each row, positions without a cell, the last block being any of them. Every cell is loaded once. Planted faults have to show."""
from __future__ import annotations

import os
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import flliper.jit_kernel as jk
from flliper.jit_kernel import draft_window as dw
from flliper.srt import formhp_kvint8 as ki
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.abspath(jk.__file__)), "csrc", "attention")
HEADS, KV, HD, W = 32, 8, 128, 2048
ROW = ki.geometry(KV, HD).row_bytes
SCALE = HD ** -0.5
TOL = 2.0 ** -7                                    # of what an output adds up: its own BF16 rounding is 2^-9, the probabilities are FP16


def compiled(d, swap=()):
    src = open(os.path.join(SRC, "draft_window.cuh"), encoding="utf-8").read()
    for a, b in swap:
        assert src.count(a) == 1, (src.count(a), a)
        src = src.replace(a, b)
    with open(os.path.join(d, "draft_window.cuh"), "w", encoding="utf-8") as f:
        f.write(src)
    exe = os.path.join(d, "sim")
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-w", f"-I{d}", f"-I{os.path.join(HERE, 'cuda_block_sim')}", "-o", exe, os.path.join(HERE, "cuda_block_sim", "draft_window_sim.cpp")],
                   check=True, timeout=300)
    return exe


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return compiled(str(tmp_path_factory.mktemp("window")))


def packed(x):
    return ki.quantize_rows(x).view(-1, 1, ROW)


def case(lens, seed=1, width=W, hole=(), sharp=False, q_size=2.0, k_size=1.0):
    g = torch.Generator().manual_seed(seed)
    s, slots = len(lens), sum(max(n, 0) for n in lens) + 40
    make = lambda *shape, size=1.0: (torch.randn(shape, generator=g) * size).to(torch.bfloat16)  # noqa: E731
    k, v = make(slots, KV, HD, size=k_size), make(slots, KV, HD, size=0.7)
    v[:, 1, 64:] *= 30                                                                                # a head whose halves are of different size: each half has its scale
    q = make(s * 8, HEADS, HD, size=q_size)
    own_k, own_v = make(s * 8, KV, HD, size=k_size), make(s * 8, KV, HD, size=0.7)
    order, table, lines, at = torch.randperm(slots - 1, generator=g).int() + 1, torch.zeros((s + 3, width + 8), dtype=torch.int32), torch.randperm(s + 3, generator=g)[:s], 0
    for i, n in enumerate(lens):
        n = max(n, 0)
        table[int(lines[i]), :n] = order[at: at + n]
        at += n
        for h in hole:
            if h < n:
                table[int(lines[i]), h] = 0
        if sharp and n:                                                                               # one far cell almost all of a row's weight goes to
            c = int(table[int(lines[i]), n // 3])
            for h in range(KV):
                k[c, h] = (q[i * 8 + 3, h * (HEADS // KV) + 1].float() * 1.5).to(torch.bfloat16)
    return dict(q=q, k_own=own_k, v_own=own_v, k_pool=packed(k), v_pool=packed(v), table=table, lines=lines, lens=torch.tensor(lens, dtype=torch.int64))     # (slot 0 has bytes, too: nobody may read them)


def run(exe, d, c, parts, resident=0, seed=1, width=W, window_left=W - 1, causal=0):
    d = str(d)
    s = int(c["lens"].numel())
    np.array([s, width, window_left, causal, c["table"].shape[1], c["k_pool"].shape[0], 1, 1, c["k_own"].stride(0) if s else 0, c["v_own"].stride(0) if s else 0], np.int64).tofile(os.path.join(d, "meta"))
    np.array([SCALE], np.float64).tofile(os.path.join(d, "scale"))
    for n, t in (("q", c["q"]), ("k_own", c["k_own"]), ("v_own", c["v_own"]), ("k", c["k_pool"]), ("v", c["v_pool"]), ("r2t", c["table"]), ("line", c["lines"]), ("len", c["lens"])):
        (t if t.is_contiguous() else t.new_empty(0).set_(t.untyped_storage())[t.storage_offset():]).view(torch.uint8).numpy().tofile(os.path.join(d, n))       # (a slice: what it was cut from, from its first value on)
    r = subprocess.run([exe, d, str(parts), str(resident), str(seed)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-400:]
    read = lambda n: torch.from_numpy(np.fromfile(os.path.join(d, n), dtype=np.int16).copy()).view(torch.bfloat16).view(s * 8, HEADS, HD)  # noqa: E731
    assert not np.fromfile(os.path.join(d, "count"), dtype=np.int32).any(), "the counters are ready for the next launch"
    return (read("out0"), read("out1")), int(r.stdout.split()[0]), int(r.stdout.split()[1])


def off(out, c, width=W, window_left=W - 1, causal=0):
    want, size = dw.reference(c["q"], c["k_own"], c["v_own"], c["k_pool"], c["v_pool"], c["table"], c["lines"], c["lens"], width=width, window_left=window_left, scale=SCALE, causal=bool(causal))
    d = (out.double() - want).abs() / size.clamp_min(1e-30)
    return float("inf") if bool(torch.isnan(d).any()) else float(d.max())


@pytest.mark.parametrize("parts", [1, 4, 5, 8, 16])
def test_a_full_window_and_every_cell_once(exe, tmp_path, parts):
    c = case([W], seed=parts)
    outs, loaded, room = run(exe, tmp_path, c, parts)
    assert all(off(o, c) <= TOL for o in outs), (off(outs[0], c), off(outs[1], c))
    assert loaded == 2 * W * KV * HD // 16 * (16 + 2), "every code of the window, K and V, once, and the scale of each sixteen"
    assert room == dw.room_bytes(W, parts) <= dw.ROOM


def test_windows_of_any_length_side_by_side(exe, tmp_path):
    lens = [0, 1, 7, 16, 17, 100, 1000, 2048]
    c = case(lens, seed=3)
    for parts in (3, 8):
        outs, _n, _r = run(exe, tmp_path, c, parts)
        assert all(off(o, c) <= TOL for o in outs), parts
    c["lens"] = torch.tensor([-4, 1, 7, 16, 17, 100, 1000, 9999], dtype=torch.int64)                  # what a padded row may carry: no context, never more than the window
    assert off(run(exe, tmp_path, c, 4)[0][0], c) <= TOL


def test_a_row_reaches_no_further_than_its_window(exe, tmp_path):
    c = case([W, 300], seed=5)
    for left in (W - 1, 200, 7):
        outs, _n, _r = run(exe, tmp_path, c, 4, window_left=left)
        assert off(outs[0], c, window_left=left) <= TOL, left
        if left != W - 1:
            assert off(outs[0], c) > TOL
    outs, _n, _r = run(exe, tmp_path, c, 4, causal=1)
    assert off(outs[0], c, causal=1) <= TOL < off(outs[0], c)


def test_a_position_without_a_cell_is_not_attended_to(exe, tmp_path):
    c = case([W, 40], seed=6, hole=(2, 3, 900, 1500))
    assert off(run(exe, tmp_path, c, 8)[0][0], c) <= TOL
    c["table"][int(c["lines"][0]), 77] = 10 ** 6                                                      # nor a slot outside the pool
    assert off(run(exe, tmp_path, c, 8)[0][0], c) <= TOL
    c["table"][:, :W] = 0                                                                             # a session that came back without any cell: its rows see each other
    assert off(run(exe, tmp_path, c, 8)[0][0], c) <= TOL


def test_almost_all_weight_on_one_cell_and_queries_of_any_size(exe, tmp_path):
    c = case([W, 500], seed=7, sharp=True)
    assert off(run(exe, tmp_path, c, 8)[0][0], c) <= TOL
    c = case([500], seed=7, q_size=60000.0, k_size=1 / 30000)                                         # queries beyond FP16, but for the power of two; keys whose scale is below its smallest normal number
    assert float(c["q"].float().abs().max()) > 1e5 and off(run(exe, tmp_path, c, 4)[0][0], c) <= TOL
    c["q"][:] = 0
    assert off(run(exe, tmp_path, c, 8)[0][0], c) <= TOL


def test_v_as_the_layer_has_it(exe, tmp_path):
    """V is a slice of the projections' output, one row's Q, K and V beside each other: read where it lies."""
    c = case([90, 0], seed=10)
    wide = torch.randn((16, HEADS * HD + 2 * KV * HD)).to(torch.bfloat16)
    wide[:, -KV * HD:] = c["v_own"].reshape(16, -1)
    c["v_own"] = wide[:, -KV * HD:].view(16, KV, HD)
    assert not c["v_own"].is_contiguous() and off(run(exe, tmp_path, c, 2)[0][0], c) <= TOL


def test_cells_of_any_size(exe, tmp_path):
    """A value of zero in all of a scale's 64 codes, tiny ones (their scale is below FP16's smallest normal number) and large ones."""
    c = case([600], seed=11)
    g = torch.Generator().manual_seed(12)
    k, v = torch.randn((640, KV, HD), generator=g), torch.randn((640, KV, HD), generator=g)
    k[::5, :, :64], v[::7, :, 64:] = 0, 0
    v[1::7] *= 1e-3
    v[2::7] *= 900
    c["k_pool"], c["v_pool"] = packed(k.to(torch.bfloat16)), packed(v.to(torch.bfloat16))
    assert off(run(exe, tmp_path, c, 4)[0][0], c) <= TOL


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_any_block_may_be_the_last(exe, tmp_path, seed):
    c = case([200, 90], seed=8)
    outs, _n, _r = run(exe, tmp_path, c, 5, resident=6, seed=seed)
    assert all(off(o, c) <= TOL for o in outs)


FAULTS = {
    "the block's own rows are left out": ("c < RT && (!a.causal || c <= row)", "false"),
    "a row reaches as far as the first": ("first = n + row - a.window_left", "first = n - a.window_left"),
    "slot 0 is a cell": ("at > 0 && at < a.slots", "at >= 0 && at < a.slots"),
    "the second half of a cell's codes is the first again": ("fp16_of_codes(raw[u].z, raw[u].w, half_of(scale[u]))", "fp16_of_codes(raw[u].x, raw[u].y, half_of(scale[u]))"),
    "both halves of a head take the first scale": ("head * (HD / 64) + c / 4", "head * (HD / 64)"),
    "the scale of the head before": ("+ head * (HD / 64) + c / 4", "+ (head ^ 1) * (HD / 64) + c / 4"),
    "the codes' sign is lost": ("(two ^ 0x00800080u) | 0x64006400u), half_of(0x64806480u)", "two | 0x64006400u), half_of(0x64006400u)"),
    "the parts count alike": ("const float share = ls == -INFINITY ? 0.0f : ex2(ls - top[r]);", "const float share = ls == -INFINITY ? 0.0f : 1.0f;"),
    "the counter is left standing": ("if (last) a.count[group] = 0;", ""),
    "the last one but one closes": ("arrive(a.count + group) == parts - 1", "arrive(a.count + group) == parts - 2"),
    "the old mean is not scaled down": ("al[h] = m[h] == -INFINITY ? 0.0f : ex2(m[h] - nm);", "al[h] = 1.0f;"),
    "two dims change places": ("bf_bits(y[r][0] * inv) | (bf_bits(y[r][2] * inv) << 16)", "bf_bits(y[r][2] * inv) | (bf_bits(y[r][0] * inv) << 16)"),
    "the block's rows lie close together": ("(size_t) (sess * RT + at) * (half ? a.v_row : a.k_row)", "(size_t) (sess * RT + at) * (KVH * HD + 8)"),
    "empty places are not cleared": ("raw[u] = at >= RT ? make_uint4(0u, 0u, 0u, 0u)", "raw[u] = at >= RT ? make_uint4(0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u)"),
    "a stage is overwritten while it is read": ("        if (s > 0) __syncthreads();                                                             // every warp is through with the stage before\n", ""),
}


@pytest.mark.parametrize("name", list(FAULTS))
def test_planted_faults_show(tmp_path, name):
    bad = compiled(str(tmp_path), [FAULTS[name]])
    c = case([W, 60], seed=9, hole=tuple(range(3, 50)) + (1200,))
    try:
        outs, _n, _r = run(bad, tmp_path, c, 4)
    except AssertionError:
        return                                                                                        # the bench itself refused it
    assert max(off(o, c) for o in outs) > TOL, name


def test_python_and_source_agree():
    src = open(os.path.join(SRC, "draft_window.cuh"), encoding="utf-8").read()
    assert "constexpr int RT = 8;" in src and dw.ROWS == 8 and "constexpr int HB = 2;" in src and dw.HEADS_A_BLOCK == 2 and f"constexpr int MOST_PARTS = {dw.MOST_PARTS};" in src
    g = ki.geometry(KV, HD)
    assert g.row_bytes == KV * HD + KV * HD // 64 * 2 == 1056 and g.groups == HD // 64, "the cell of the source is the row formhp_kvint8 packs"
    r = dw.scratch(3, HEADS, KV, 24, "cpu")
    assert r.part.shape == (96, 64, 64) and r.lse.shape == (96, 64) and r.count.shape == (12,) and not int(r.count.sum())
    assert r.part.numel() * 4 + r.lse.numel() * 4 == dw.scratch_bytes(24, HEADS)


def test_what_the_kernel_is_made_for():
    assert dw.unfit_shape(HEADS, KV, HD, W) is None and dw.unfit_shape(16, 8, HD, W) is None and dw.unfit_card(torch.device("cpu")) is not None
    for shape in ((HEADS, KV, 64, W), (24, 8, HD, W), (HEADS, 1, HD, W), (HEADS, KV, HD, None), (HEADS, KV, HD, 1 << 20)):
        assert dw.unfit_shape(*shape) is not None, shape
    assert dw.unfit_shape(HEADS, KV, HD, W, rows=16) is not None
