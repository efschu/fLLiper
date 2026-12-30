# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031 (3/n): the three remaining format refusals are gone (a stage refusing a format is a defect).

  * refuse-cold-grouped: a group descriptor WITHOUT a Marlin instance streams its grouped-blk rows as they are (identity converter,
    one call per layer) through kernel_impl/grouped_gpu.py (the CPU door's arithmetic, ported op for op);
  * refuse-zc-grouped: the zero-copy assist reads the grouped-blk host rows through the same kernel;
  * refuse-zc-gguf: the zero-copy assist reads the GGUF host rows (= arena rows) through the arena's MMQ kernels, which walk experts by
    W.stride(0) -- a mapped strided view; only a ggml type with no strided MoE kernel at all (mmvq-only, IQ1_M) stays refused by name.
ZcHost's format path: rows on one address lattice per layer get a mapped strided view (slot = r - r0), every other row is never owned;
its self-test compares the mapped read against the same kernel over device copies, bit for bit. NVFP4 / INT4 keep their slot kernel.

CPU only (Triton interpreter), one file, plain pytest, never -n. The card-side bit identity (Triton vs the AVX2 door, mapped vs
device) is test/manual/formhp_fmtzc_gpu_check_1031.py.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.expfmt.descriptor import FormatDescriptor as FD
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg
from flliper.srt.expfmt import registry as reg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

import flliper.srt.expfmt.formats.grouped as G  # noqa: E402

NO_MARLIN = FD("int-sym", 3, 32, "float16", "ct-pack-quantized")
MARLIN = FD("int-sym", 8, 128, "bfloat16", "ct-pack-quantized")
H, I = 128, 64


def _experts(d, n, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [gc.cpu_rows(d, gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, H, I, g))
            for _ in range(n)]


def _door(ex, x, slots, w, d):
    """The CPU door: per token o = fma(w, y, o) over the live slots in ascending k (fp64 product + add, rounded = fma)."""
    T, K = slots.shape
    out = torch.zeros(T, H)
    for t in range(T):
        o = torch.zeros(H, dtype=torch.float32)
        for k in range(K):
            s = int(slots[t, k])
            if s >= 0:
                y = gc.expert_forward(ex[s], x[t:t + 1], d)[0]
                o = (float(w[t, k]) * y.double() + o.double()).float()
        out[t] = o
    return out


def _near(a, b, rel=2e-6):
    r = float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))
    assert r < rel, r


# ---------------------------------------------------------------------------------------------------------------------
# the stage matrix
# ---------------------------------------------------------------------------------------------------------------------
def test_grouped_stages_answer_with_kernels_not_refusals(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_GROUPED_GPU", raising=False)
    assert reg.kernels_for("cold", NO_MARLIN)[0].name == "triton-grouped-blk-rows"
    assert reg.kernels_for("zc", NO_MARLIN)[0].name == "triton-grouped-blk-zc"
    assert reg.kernels_for("cold", MARLIN)[0].name == "cuda-grouped-to-marlin"  # Marlin descriptors: unchanged
    assert reg.kernels_for("zc", MARLIN)[0].name == "triton-grouped-blk-zc"
    monkeypatch.setenv("FLLIPER_FORMHP_GROUPED_GPU", "0")  # Notaus: the old refusals, by name
    assert reg.kernels_for("cold", NO_MARLIN)[0].refuses and reg.kernels_for("zc", MARLIN)[0].refuses
    assert reg.kernels_for("cold", MARLIN)[0].name == "cuda-grouped-to-marlin"


def test_a_descriptor_without_cpu_rows_keeps_a_named_zc_refusal(monkeypatch):
    """The zero-copy assist reads the grouped-blk CPU rows: a descriptor the CPU stage refuses keeps a zc refusal that names the CPU
    stage. act_order is NOT such a descriptor any more (formhp-actorder-cpu-1031: the CPU kernel reads the g_idx slot of the block,
    test_formhp_actorder_cpu_1031) -- it gets the Triton zc kernel like every group descriptor; formhp-genrest-1031 moved this test's
    refusal case to a second scale (no per-projection factor in the tier's external row kernel contract)."""
    monkeypatch.delenv("FLLIPER_FORMHP_GROUPED_GPU", raising=False)
    ao = FD("int-sym", 8, 128, "bfloat16", "ct-pack-quantized", act_order=True)
    assert gc.cpu_refusal(ao) is None
    assert reg.kernels_for("zc", ao)[0].name == "triton-grouped-blk-zc"
    d = FD("int-sym", 4, 32, "float16", "ct-pack-quantized", second_scale="global", second_scale_dtype="float32")
    assert gc.cpu_refusal(d) is not None
    got = reg.kernels_for("zc", d)[0]
    assert got.refuses and "CPU stage" in got.note


def test_gguf_zc_has_a_kernel_for_strided_types_and_names_the_mmvq_only_ones(monkeypatch):
    from flliper.srt.expfmt.formats import gguf, gguf_types as gt

    q4k = gt.descriptor_for(12)  # Q4_K: an MMQ type
    assert reg.kernels_for("zc", q4k)[0].name == "gguf-zc-mapped-mmq"
    iq1m = gt.descriptor_for(29)  # IQ1_M: mmvq only
    assert reg.kernels_for("zc", iq1m)[0].refuses
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ZC", "0")
    assert reg.kernels_for("zc", q4k)[0].refuses
    assert gguf._ZC_BLOCKS is not None


# ---------------------------------------------------------------------------------------------------------------------
# GGUF: the strided mode
# ---------------------------------------------------------------------------------------------------------------------
def test_gguf_strided_kernel_choice_and_block_check():
    from flliper.srt.expfmt.kernel_impl import gguf_arena as GA

    assert GA.kernel_for(12, 4, 8, 2, strided=True) == "mmq"  # small m: the speed rule would take mmvq, the stride needs MMQ
    with pytest.raises(GA.GgufArenaError, match="expert stride"):
        GA.kernel_for(29, 4, 8, 2, strided=True)
    # H = 256, I = 64: gate/up Q4_K (144 B per 256 values), down Q8_0 (68 B per 64 values); slot step 40000 B > one expert
    st = 40000
    base = torch.zeros(3 * st + 4096, dtype=torch.uint8)
    w13 = base.as_strided((3, 128, 144), (st, 144, 1))
    w2 = base.as_strided((3, 256, 68), (st, 68, 1), 128 * 144)
    blk = GA.GgufArenaBlock(w2=w2, t1=12, t3=12, t2=8, w13=w13)
    assert GA.check_block(blk, 256) is not None  # contiguous slot step required by mmvq
    assert GA.check_block(blk, 256, strided=True) is None
    tight = GA.GgufArenaBlock(w2=w2, t1=12, t3=12, t2=8, w13=base.as_strided((3, 128, 144), (100, 144, 1)))
    assert "below one expert" in GA.check_block(tight, 256, strided=True)


# ---------------------------------------------------------------------------------------------------------------------
# the cold ring of a descriptor without a Marlin instance
# ---------------------------------------------------------------------------------------------------------------------
def test_cold_ring_streams_grouped_blk_rows_through_the_tier_dispatch(monkeypatch):
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    entry = G.make_entry(NO_MARLIN)
    monkeypatch.setattr(G, "current", lambda: entry)
    conv = G._GroupedOps.cold_convert()
    assert getattr(conv, "grouped", False)
    ex = _experts(NO_MARLIN, 6)
    cs = CS.GpuStreamColdWave({0: ex, 1: ex}, device="cpu", wave=2, stream_all_min=1, sub_chunk_rows=8, convert=conv, pin=False,
                              prefetch=True, ring_slots=8)  # the default tier_fn: marlin_masked_moe -> the format's masked_moe
    cs.ring_rows_per_group = 1
    cs.live_rows = lambda layer: list(range(6))
    g = torch.Generator().manual_seed(5)
    for layer in range(2):
        x = (torch.randn(5, H, generator=g) * 0.5).to(torch.bfloat16)
        slots = torch.tensor([[0, 3], [5, -1], [-1, 2], [1, 4], [2, 2]], dtype=torch.int32)
        w = torch.rand(5, 2, generator=g)
        got = cs(layer, x, slots, w)
        _near(got, _door(ex, x, slots, w, NO_MARLIN), rel=8e-3)  # the tier call returns the activations' dtype (bf16), as Marlin
    assert cs.stats["grouped_calls"] == 2 and cs._ring_big is not None


def test_marlin_descriptor_cold_converter_is_unchanged(monkeypatch):
    entry = G.make_entry(MARLIN)
    monkeypatch.setattr(G, "current", lambda: entry)
    assert not getattr(G._GroupedOps.cold_convert(), "grouped", False)


# ---------------------------------------------------------------------------------------------------------------------
# ZcHost: the format path
# ---------------------------------------------------------------------------------------------------------------------
def _zc_world(monkeypatch, d=NO_MARLIN, n=6):
    from flliper.srt import formhp_expert_format as EF
    from flliper.srt.layers.moe import formhp_zc as Z

    entry = G.make_entry(d)
    monkeypatch.setattr(G, "current", lambda: entry)
    monkeypatch.setattr(EF, "current", lambda: entry)
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    monkeypatch.setattr(Z, "zc_mode", lambda dev: 1)
    ex = _experts(d, n)
    gb, db = ex[0].gu.numel(), ex[0].down.numel()
    stride = gb + db + 64
    buf = torch.zeros(stride * (n + 2), dtype=torch.uint8)  # one mapping: rows on a lattice, row n-1 placed off it
    rows = []
    for r, e in enumerate(ex):
        off = r * stride + (32 if r == n - 1 else 0)
        gu = buf[off:off + gb].view(e.gu.shape)
        dn = buf[off + gb:off + gb + db].view(e.down.shape)
        gu.copy_(e.gu)
        dn.copy_(e.down)
        rows.append(gc.GroupedCpuRows(gu, dn, e.n_embd, e.n_ff))
    p0 = buf.data_ptr()

    def view_fn(ptr, shape, strides, device):
        return buf.as_strided(shape, strides, int(ptr) - p0)

    orig = Z.mapped_view
    monkeypatch.setattr(Z, "mapped_view", view_fn)
    zc = Z.ZcHost({0: rows}, device="cpu", layers=1, hidden=H, top_k=2, max_rows=8, lib_obj=None, ptr_fn=lambda p: int(p))
    assert orig is not None
    return Z, zc, rows, ex


def test_zc_format_path_views_owns_only_lattice_rows(monkeypatch):
    Z, zc, rows, ex = _zc_world(monkeypatch)
    assert zc.fmt_path and 0 in zc._views
    assert zc.ok_h[0, :5].all() and not zc.ok_h[0, 5] and zc.stats["off_lattice"] == 1
    gv, dv, r0, *_ = zc._views[0]
    assert r0 == 0 and int(gv.shape[0]) == 5 and torch.equal(gv[3], rows[3].gu) and torch.equal(dv[4], rows[4].down)


def test_zc_format_path_selftest_and_compute_add_equal_the_door(monkeypatch):
    Z, zc, rows, ex = _zc_world(monkeypatch)
    ok, why = Z.selftest_fmt(zc)
    assert ok, why
    zc.owner_h[0, :] = Z.OWNER_CPU
    zc.owner_h[0, [1, 3]] = Z.OWNER_HOST
    zc.owner[0].copy_(torch.from_numpy(zc.owner_h[0].copy()))
    g = torch.Generator().manual_seed(9)
    x = (torch.randn(4, H, generator=g) * 0.5).to(torch.bfloat16)
    slots = torch.tensor([[1, 2], [3, 1], [0, 5], [3, -1]], dtype=torch.int32)
    w = torch.rand(4, 2, generator=g)
    door, mine = zc.split(0, slots)
    assert mine.tolist() == [[1, -1], [3, 1], [-1, -1], [3, -1]] and door.tolist() == [[-1, 2], [-1, -1], [0, 5], [-1, -1]]
    total = torch.zeros(4, H)
    zc.compute(0, x, mine, w)
    zc.add(0, x, mine, w, total)
    _near(total, _door(ex, x, mine, w, NO_MARLIN))


def test_zc_reread_row_off_the_lattice_is_not_owned(monkeypatch):
    Z, zc, rows, ex = _zc_world(monkeypatch)
    e = rows[2]
    moved = gc.GroupedCpuRows(e.gu.clone(), e.down.clone(), e.n_embd, e.n_ff)  # another address
    zc._read_row(0, 2, moved)
    assert not zc.ok_h[0, 2]
    zc._read_row(0, 2, e)
    assert zc.ok_h[0, 2]


def test_peer_word_of_the_format_path_matches_no_slot_kernel():
    from flliper.srt.layers.moe import formhp_zc as Z

    w = Z.arith_code(True, -1)
    assert (w >> 8) == 0xFF and w != Z.arith_code(True, 0) and w != Z.arith_code(True, 1)


def test_affine_rows_lattice():
    from flliper.srt.layers.moe.formhp_zc import affine_rows

    p = {0: 1000, 1: 1100, 2: 1200, 4: 1400, 5: 1555}
    r0, b, st, good = affine_rows(p, 50)
    assert (r0, b, st, good) == (0, 1000, 100, [0, 1, 2, 4])
    assert affine_rows({3: 77}, 10) == (3, 77, 10, [3])
    assert affine_rows({}, 10) == (None, None, 0, [])

