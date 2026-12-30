# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpad-1031: GGUF slot stacks carry zeroed guard rows behind every slot, so the down projection (K = I = 640) takes llama.cpp's
MoE MMQ too. CPU only (no card).

The kernel fact (pinned against the vendored source below): mul_mat_q_process_tile reads K in steps of MMQ_ITER_K = 256 values, so the
last step of a row of K = 640 loads 4 blocks past the row (overread_bytes); those blocks are the first blocks of the next row of the
same slot, or -- behind the slot's last row -- whatever follows the slot. They are multiplied by the activation's zero padding
(q = 0, d = 0): an exact 0 for finite scales, NaN for a 0xFF (fp16 NaN) scale. A CPU reference of exactly that load window shows it:
an unguarded stack with 0xFF behind it -> NaN in the last row; a guarded stack -> the K-masked product, bit for bit.

What is pinned:
* overread bytes per type / K; the shape rule takes K % 256 != 0 only with a guard of at least that many bytes;
* the guard is read off the stack's storage (any view of it: a parameter's .data, w[:n], w[s:]) and is lost by any copy (fail-safe);
* the block builders guard exactly the fields whose K needs it (down at K = 640, never gate/up at K = H); FLLIPER_FORMHP_GGUF_ROW_PAD=0
  restores the old contiguous layout byte for byte; NVFP4 / every Marlin entry: slot_buffer = torch.empty as before;
* mmvq (contiguous experts) reads a guarded stack as rows + g rows and drops the zero rows; the MMQ take sees the guard;
* the plan books the guard bytes; the swap codec moves checkpoint bytes only (the guard is never read / written), at the slot step;
* KV-elastic re-zeroes the guard of rows a map-up gave fresh pages, and stages a guarded field as its whole rows.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pathlib  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.jit_kernel import gguf_llama_mmq as gl  # noqa: E402
from flliper.srt.expfmt.formats import gguf as fg  # noqa: E402
from flliper.srt.expfmt.formats import gguf_types as gt  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

Q8_0, IQ4_NL, IQ3_S, IQ4_XS = 8, 20, 21, 23
H, I = 512, 640  # gate / up K = H (two MMQ steps), down K = I (2.5 steps: the NF down projection's remainder)
SRC = pathlib.Path(gl.__file__).resolve().parent / "csrc" / "gguf_llama_mmq" / "ggml" / "src" / "ggml-cuda"


@pytest.fixture(autouse=True)
def _pad_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_ROW_PAD", raising=False)
    old = dict(fg._BOOT)
    yield
    fg._BOOT.clear()
    fg._BOOT.update(old)


# ---------------------------------------------------------------------------------------------------------------------------
# the kernel facts the guard rests on (a re-vendored tree that changes them fails here, not on the card)
# ---------------------------------------------------------------------------------------------------------------------------
def test_vendored_kernel_still_has_the_load_window_and_the_zero_padding():
    mmq = (SRC / "mmq.cuh").read_text()
    assert "#define MMQ_ITER_K             256" in mmq
    assert "for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {" in mmq  # whole steps, no K mask
    assert "return (const block_t *) x + kbx0 + i*stride;" in mmq  # row i at i * stride_row_x blocks
    assert "sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA*dB;" in (SRC / "mmq-vec-dot.cuh").read_text()
    q = (SRC / "quantize.cu").read_text()
    assert "const float4 xi = i0 < ne00 ? x4[(base_idx + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in q
    assert "#define MATRIX_ROW_PADDING 512" in (SRC / "common.cuh").read_text()


def test_overread_bytes():
    assert gl.overread_bytes(Q8_0, 640) == 4 * 34  # 20 blocks, steps of 8 -> blocks 20..23
    assert gl.overread_bytes(IQ4_NL, 640) == 4 * 18
    assert gl.overread_bytes(Q8_0, 2560) == 0 and gl.overread_bytes(IQ4_NL, 512) == 0
    assert gl.overread_bytes(Q8_0, 288) == 7 * 34  # 9 blocks -> 16 read
    assert gl.overread_bytes(IQ4_XS, 640) == -1  # 256-value blocks cannot carry K = 640


def test_shape_rule_takes_a_short_k_only_with_a_guard():
    assert not gl.shape_ok(Q8_0, 4096, 640, 2560 * 680)
    assert not gl.shape_ok(Q8_0, 4096, 640, 2560 * 680, tail_bytes=135)
    assert gl.shape_ok(Q8_0, 4096, 640, 2561 * 680, tail_bytes=136)
    assert gl.shape_ok(IQ4_NL, 4096, 640, 2561 * 360, tail_bytes=360)
    assert gl.shape_ok(Q8_0, 4096, 2560, 0) and not gl.shape_ok(Q8_0, 127, 640, 0, tail_bytes=680)


# ---------------------------------------------------------------------------------------------------------------------------
# CPU reference of the MMQ load path (Q8_0): exactly the blocks the tile reads, times the q8_1 activations with zero padding
# ---------------------------------------------------------------------------------------------------------------------------
def _q8_rows(g, n_rows, k):
    nb = k // 32
    a = np.zeros((n_rows, nb, 34), dtype=np.uint8)
    d = (np.abs(g.standard_normal((n_rows, nb))) * 0.01 + 1e-3).astype(np.float16)
    a[:, :, 0:2] = d.view(np.uint8).reshape(n_rows, nb, 2)
    a[:, :, 2:] = g.integers(-127, 128, (n_rows, nb, 32)).astype(np.int8).view(np.uint8)
    return a.reshape(n_rows, nb * 34)


def _q8_1(x):
    xb = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(xb).max(1)
    d = amax / 127.0
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(d[:, None] > 0, np.round(xb / d[:, None]), 0).astype(np.int32)
    return d.astype(np.float32), q


def _mmq_ref(flat, slot_off, stride, rb, rows, k, x):
    """Output rows of one slot as mul_mat_q_process_tile computes them: per row the blocks [0, ceil(nb / 8) * 8) at
    ``slot_off + i * rb + kb * 34`` (an address past ``flat`` = a fault), activations padded with q = 0, d = 0."""
    nb, bpi = k // 32, gl.MMQ_ITER_K // 32
    nread = -(-nb // bpi) * bpi
    dy, qy = _q8_1(x)
    out = np.zeros(rows, dtype=np.float32)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", over="ignore"):
        warnings.simplefilter("ignore")
        for i in range(rows):
            acc = np.float32(0.0)
            for kb in range(nread):
                at = slot_off + i * rb + kb * 34
                if at + 34 > flat.size:
                    raise IndexError(f"row {i} block {kb}: address {at} past the allocation ({flat.size} B)")
                blk = flat[at:at + 34]
                da = np.float32(blk[0:2].copy().view(np.float16)[0])
                qa = blk[2:34].copy().view(np.int8).astype(np.int32)
                db, qb = (dy[kb], qy[kb]) if kb < nb else (np.float32(0.0), np.zeros(32, np.int32))
                acc = np.float32(acc + np.float32(int(qa @ qb)) * da * db)
            out[i] = acc
    return out


def _masked_ref(rows_bytes, k, x):
    nb = k // 32
    dy, qy = _q8_1(x)
    a = rows_bytes.reshape(rows_bytes.shape[0], nb, 34)
    da = a[:, :, 0:2].copy().view(np.float16).reshape(-1, nb).astype(np.float32)
    qa = a[:, :, 2:].copy().view(np.int8).astype(np.int32)
    out = np.zeros(rows_bytes.shape[0], dtype=np.float32)
    for i in range(rows_bytes.shape[0]):
        acc = np.float32(0.0)
        for kb in range(nb):
            acc = np.float32(acc + np.float32(int(qa[i, kb] @ qy[kb])) * da[i, kb] * dy[kb])
        out[i] = acc
    return out


@pytest.fixture
def stack():
    g = np.random.default_rng(7)
    S, rows, k = 3, 8, 640
    slots = [_q8_rows(g, rows, k) for _ in range(S)]
    x = g.standard_normal(k).astype(np.float32)
    return S, rows, k, slots, x


def test_unguarded_stack_reads_into_its_neighbour_nan_or_fault(stack):
    S, rows, k, slots, x = stack
    rb = gt.row_bytes(Q8_0, k)
    dense = np.concatenate([s.reshape(-1) for s in slots])
    # 1. the bytes behind the stack are 0xFF (fp16 0xFFFF = NaN scales): the last slot's last row is NaN, every other row exact
    flat = np.concatenate([dense, np.full(512, 0xFF, np.uint8)])
    got = _mmq_ref(flat, (S - 1) * rows * rb, rows * rb, rb, rows, k, x)
    assert np.isnan(got[-1]) and np.all(np.isfinite(got[:-1]))
    np.testing.assert_array_equal(got[:-1], _masked_ref(slots[-1], k, x)[:-1])
    # 2. an exactly sized range (VMM / BAR1): the same read is past the allocation
    with pytest.raises(IndexError):
        _mmq_ref(dense, (S - 1) * rows * rb, rows * rb, rb, rows, k, x)
    # 3. strided host rows (pitch > slot, the gap 0xFF): EVERY slot's last row
    pitch = rows * rb + 64
    flat = np.full(S * pitch + 512, 0xFF, np.uint8)
    for s in range(S):
        flat[s * pitch:s * pitch + rows * rb] = slots[s].reshape(-1)
    for s in range(S):
        assert np.isnan(_mmq_ref(flat, s * pitch, pitch, rb, rows, k, x)[-1])


def test_guarded_stack_is_the_masked_product_whatever_lies_behind(stack):
    S, rows, k, slots, x = stack
    rb = gt.row_bytes(Q8_0, k)
    g = ga.guard_rows(Q8_0, k)
    assert g == 1
    w = ga.alloc_slots(S, rows, rb, g)
    for s in range(S):
        w[s].copy_(torch.from_numpy(slots[s]))
    assert ga.slot_guard_bytes(w) == g * rb >= gl.overread_bytes(Q8_0, k)
    assert gl.shape_ok(Q8_0, 4096, k, int(w.stride(0)), tail_bytes=ga.slot_guard_bytes(w))
    full = ga.slot_rows_full(w).contiguous().numpy().reshape(-1)
    flat = np.concatenate([full, np.full(512, 0xFF, np.uint8)])  # the guard of the LAST slot is inside the allocation
    for s in range(S):
        got = _mmq_ref(flat, s * int(w.stride(0)), int(w.stride(0)), rb, rows, k, x)
        np.testing.assert_array_equal(got, _masked_ref(slots[s], k, x))
    # an exactly sized allocation of the guarded stack holds every byte the tile reads (no fault, the masked product)
    got = _mmq_ref(full, (S - 1) * int(w.stride(0)), int(w.stride(0)), rb, rows, k, x)
    np.testing.assert_array_equal(got, _masked_ref(slots[-1], k, x))


# ---------------------------------------------------------------------------------------------------------------------------
# the tag: read off the storage, kept by views, lost by copies
# ---------------------------------------------------------------------------------------------------------------------------
def test_guard_tag_follows_views_and_is_lost_by_copies():
    w = ga.alloc_slots(5, 8, 680, 1)
    assert ga.slot_guard_bytes(w) == 680 and ga.guard_rows_of(w) == 1
    assert ga.slot_guard_bytes(w[:3]) == 680 and ga.slot_guard_bytes(w[2:]) == 680
    assert ga.slot_guard_bytes(w[:, :7]) == 0  # fewer rows: the guard is not right behind the last row
    assert ga.slot_guard_bytes(w.clone()) == 0 and ga.slot_guard_bytes(w.contiguous()) == 0
    assert ga.slot_guard_bytes(w.index_select(0, torch.tensor([0, 2]))) == 0
    p = torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False)
    p.data = w
    assert ga.slot_guard_bytes(p.data) == 680  # a parameter's .data keeps the storage (and its tag)
    plain = torch.zeros(5, 9, 680, dtype=torch.uint8)[:, :8]  # the same stride, no tag: no guarantee
    assert ga.slot_guard_bytes(plain) == 0
    assert bool((ga.slot_rows_full(w)[:, 8:] == 0).all())


def test_zero_slot_guards_after_fresh_pages():
    w = ga.alloc_slots(4, 8, 360, 1)
    ga.slot_rows_full(w)[:, 8:].fill_(0xFF)  # fresh pages after a re-map
    assert ga.zero_slot_guards(w, 1, 3) == 2
    full = ga.slot_rows_full(w)
    assert bool((full[1:3, 8:] == 0).all()) and bool((full[0, 8:] == 0xFF).all()) and bool((full[3, 8:] == 0xFF).all())
    assert ga.zero_slot_guards(torch.zeros(4, 8, 360, dtype=torch.uint8), 0, 4) == 0


# ---------------------------------------------------------------------------------------------------------------------------
# builders, check, switch
# ---------------------------------------------------------------------------------------------------------------------------
def _proj(t, r, c, g):
    return fg._projection(torch.randint(0, 256, (r, gt.row_bytes(t, c)), dtype=torch.uint8, generator=g), t)


def _experts(n, tg, td, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(_proj(tg, I, H, g), _proj(tg, I, H, g), _proj(td, H, I, g)) for _ in range(n)]


@pytest.mark.parametrize("td", [Q8_0, IQ4_NL])
def test_block_builders_guard_the_down_field_only(td):
    ex = _experts(4, IQ3_S, td)
    blk = ga.block_from_projections(ex, device="cpu")
    rb = gt.row_bytes(td, I)
    assert ga.slot_guard_bytes(blk.w2) == rb and ga.slot_guard_bytes(blk.w13) == 0 and blk.w13.is_contiguous()
    assert ga.check_block(blk, H) is None
    for s, (_g, _u, d) in enumerate(ex):
        assert torch.equal(blk.w2[s], d[0])  # the checkpoint bytes, unchanged
        g_, u_, d_ = ga.slot_projections(blk, s)
        assert torch.equal(d_[0], d[0])
    assert blk.nbytes == sum(t.numel() for t in (blk.w13, blk.w2)) + 4 * rb + blk.tt.numel() * 4
    nb = fg._GgufOps.native_to_marlin(ga.block_from_projections(ex), torch.bfloat16)
    assert ga.slot_guard_bytes(nb.w2) == rb and torch.equal(nb.w2, blk.w2)
    gu = torch.stack([torch.cat([g[0], u[0]]) for g, u, _d in ex])
    dn = torch.stack([d[0] for _g, _u, d in ex])
    mv = fg._GgufOps.device_rows_to_marlin(gu, dn, key=(IQ3_S, IQ3_S, td))
    # formhp-review7-1031: the swap mover's payload stack stays contiguous (no guard: no kernel reads it, the packers take it in one copy)
    assert ga.slot_guard_bytes(mv.w2) == 0 and mv.w2.is_contiguous() and torch.equal(mv.w2, dn)
    # an untagged stride is refused by the stride check (never assumed guarded)
    bad = ga.GgufArenaBlock(w2=torch.zeros(4, H + 1, rb, dtype=torch.uint8)[:, :H], t1=IQ3_S, t3=IQ3_S, t2=td,
                            w13=blk.w13.clone())
    assert "slot stride" in (ga.check_block(bad, H) or "")


def test_switch_off_restores_the_contiguous_layout(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ROW_PAD", "0")
    blk = ga.block_from_projections(_experts(3, IQ3_S, Q8_0), device="cpu")
    assert blk.w2.is_contiguous() and ga.slot_guard_bytes(blk.w2) == 0 and ga.guard_rows(Q8_0, I) == 0


def test_gate_up_at_a_whole_k_never_get_a_guard():
    assert ga.guard_rows(IQ3_S, 2560) == 0 and ga.guard_rows(IQ4_XS, 2560) == 0 and ga.guard_rows(Q8_0, 2560) == 0


# ---------------------------------------------------------------------------------------------------------------------------
# kernel dispatch on a guarded stack
# ---------------------------------------------------------------------------------------------------------------------------
def test_mmq_take_sees_the_guard(monkeypatch):
    monkeypatch.setattr(gl, "ready", lambda t: True)
    blk = ga.block_from_projections(_experts(4, IQ3_S, Q8_0), device="cpu")
    rt = ga._Routing(torch.zeros((256, 2), dtype=torch.int32), 4)
    x = torch.zeros((512, I))
    assert ga._llama_mmq_take(x, blk.w2, Q8_0, rt)
    assert not ga._llama_mmq_take(x, blk.w2.contiguous(), Q8_0, rt)  # the same bytes without a guard: old kernel


def test_mmvq_reads_a_guarded_stack_as_rows_plus_guard(monkeypatch):
    from flliper.srt.layers.quantization import gguf as fa

    seen = {}

    def fake_vec(x, w, ids, top_k, t, rows, tokens):
        seen.update(shape=tuple(w.shape), rows=rows, contig=w.is_contiguous())
        y = torch.zeros((tokens * top_k, rows))
        y[:, -1] = 7.0  # the guard rows' output (zeros in reality) must be dropped
        return y

    monkeypatch.setattr(fa, "ggml_moe_a8_vec", fake_vec, raising=False)
    monkeypatch.setattr(ga, "kernel_for", lambda *a, **k: "mmvq")
    blk = ga.block_from_projections(_experts(4, IQ3_S, Q8_0), device="cpu")
    rt = ga._Routing(torch.zeros((2, 2), dtype=torch.int32), 4)
    y = ga._mul_mat_id_old(torch.zeros((4, I)), blk.w2, Q8_0, H, 1, 4, rt)
    assert seen == {"shape": (4, H + 1, gt.row_bytes(Q8_0, I)), "rows": H + 1, "contig": True}
    assert tuple(y.shape) == (4, H) and y.is_contiguous() and float(y.abs().max()) == 0.0


# ---------------------------------------------------------------------------------------------------------------------------
# plan / ledger, the generic slot buffer, NVFP4 untouched
# ---------------------------------------------------------------------------------------------------------------------------
def test_plan_books_the_guard_bytes_and_the_switch_takes_them_back(monkeypatch):
    fg._BOOT.update(types={0: (IQ3_S, IQ3_S, IQ4_NL), 1: (IQ3_S, IQ3_S, Q8_0)}, geometry=(H, I))
    base = lambda l, td: I * 2 * gt.row_bytes(IQ3_S, H) + H * gt.row_bytes(td, I) + fg.TT_BYTES  # noqa: E731
    assert fg.gguf_arena_slot_bytes(0, H, I) == base(0, IQ4_NL) + gt.row_bytes(IQ4_NL, I)
    assert fg.gguf_arena_slot_bytes(1, H, I) == base(1, Q8_0) + gt.row_bytes(Q8_0, I)
    blk = ga.block_from_projections(_experts(4, IQ3_S, Q8_0), device="cpu")
    assert blk.nbytes == 4 * fg.gguf_arena_slot_bytes(1, H, I)  # the plan's slot price == the built block, guard included
    lay, stride = fg.slot_layout_of(1, H, I)
    assert stride - lay["w2"] >= (H + 1) * gt.row_bytes(Q8_0, I)
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ROW_PAD", "0")
    assert fg.gguf_arena_slot_bytes(1, H, I) == base(1, Q8_0)


def test_slot_buffer_guards_gguf_down_and_leaves_other_formats_alone():
    from flliper.srt.expfmt import entry as E

    fg._BOOT.update(types={0: (IQ3_S, IQ3_S, IQ4_NL), 1: (IQ3_S, IQ3_S, Q8_0)}, geometry=(H, I))
    gg = E.FORMATS["gguf"]
    b = gg.slot_buffer("w2", 6, (H, gt.row_bytes(Q8_0, I)))
    assert tuple(b.shape) == (6, H, gt.row_bytes(Q8_0, I)) and ga.slot_guard_bytes(b) == gt.row_bytes(Q8_0, I)
    gu = gg.slot_buffer("w13", 6, (2 * I, gt.row_bytes(IQ3_S, H)))
    assert gu.is_contiguous() and ga.slot_guard_bytes(gu) == 0
    nv = E.FORMATS["nvfp4"].slot_buffer("w2", 6, (H, I // 64, 36))
    assert nv.is_contiguous() and tuple(nv.shape) == (6, H, I // 64, 36)


# ---------------------------------------------------------------------------------------------------------------------------
# the swap codec moves checkpoint bytes at the slot step; KV-elastic keeps the guard zero
# ---------------------------------------------------------------------------------------------------------------------------
def test_swap_codec_packs_and_lands_a_guarded_stack_without_touching_the_guard():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    src = ga.block_from_projections(_experts(4, IQ3_S, Q8_0, seed=1), device="cpu")
    dst = ga.block_from_projections(_experts(4, IQ3_S, Q8_0, seed=2), device="cpu")
    codec = sc.MarlinPayloadCodec.from_blocks({0: src})
    assert codec.offsets["w2"][1] == H * gt.row_bytes(Q8_0, I)  # the payload is the checkpoint rows, no guard
    assert sc._slot_pitch(src.w2) == int(src.w2.stride(0)) and sc._fields_fit(codec, src, check_dtype=True)
    stride = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
    rows = torch.zeros((2, stride), dtype=torch.uint8)
    sc.pack_rows_multi(codec, [(src, 3, 0), (src, 1, 1)], rows)
    sc.scatter_rows_multi(codec, [(dst, 0, 0), (dst, 2, 1)], rows)
    assert torch.equal(dst.w2[0], src.w2[3]) and torch.equal(dst.w2[2], src.w2[1]) and torch.equal(dst.w13[0], src.w13[3])
    assert bool((ga.slot_rows_full(dst.w2)[:, H:] == 0).all())
    b2 = sc._bytes2d(dst.w2)
    assert tuple(b2.shape) == (4, H * gt.row_bytes(Q8_0, I)) and torch.equal(b2[1], dst.w2[1].reshape(-1))


def test_kv_elastic_rezeroes_the_guard_of_mapped_up_rows_and_stages_whole_rows():
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt.pdflip import d_seat_vram as V

    w = ga.alloc_slots(6, 8, 360, 1)
    full = ke._with_guard_rows(w)
    assert tuple(full.shape) == (6, 9, 360) and int(full[0].numel()) == int(w.stride(0))  # the row step = the slot step
    assert ke._with_guard_rows(torch.zeros(6, 8, 360, dtype=torch.uint8)).shape == (6, 8, 360)
    geom = V.RowTensorGeom("L0.w2", 6, 6, int(w.stride(0)), 6 * int(w.stride(0)))
    rt = ke._RowTensor(0, "w2", int(w.data_ptr()), geom, True, guard=w)

    class _Spans:
        available = True

        def set_spans(self, base, spans, now=True):
            return 0

    ar = ke.ArenaRows([rt], 6, 2 << 20, _Spans())
    assert ar.set_rows(2) == 0
    ga.slot_rows_full(w)[2:, 8:].fill_(0xFF)  # the rows above 2 got fresh pages while unmapped
    assert ar.set_rows(6) == 0
    assert bool((ga.slot_rows_full(w)[:, 8:] == 0).all())


# ---------------------------------------------------------------------------------------------------------------------------
# the host / peer tier arena: the GGUF expert parameter is born guarded in a Form B GGUF boot, never in Form A
# ---------------------------------------------------------------------------------------------------------------------------
def test_gguf_expert_parameter_is_born_guarded():
    from flliper.srt.layers.quantization.gguf import GGUFUninitializedParameter

    p = GGUFUninitializedParameter(requires_grad=False)
    p.formhp_guard_rows = 1
    p.materialize((4, H, 680), dtype=torch.uint8)
    assert tuple(p.data.shape) == (4, H, 680) and ga.slot_guard_bytes(p.data) == 680
    assert bool((ga.slot_rows_full(p.data)[:, H:] == 0).all())
    q = GGUFUninitializedParameter(requires_grad=False)
    q.materialize((4, H, 680), dtype=torch.uint8)  # no mark: born as before
    assert q.data.is_contiguous() and ga.slot_guard_bytes(q.data) == 0


def test_only_a_form_b_gguf_boot_marks_the_down_stack(monkeypatch):
    import types as _t

    from flliper.srt.expfmt import entry as E
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from flliper.srt.layers.quantization.gguf import GGUFUninitializedParameter

    me = _t.SimpleNamespace(w2_qweight_type=_t.SimpleNamespace(weight_type=Q8_0),
                            w13_qweight_type=_t.SimpleNamespace(weight_type=IQ3_S))
    monkeypatch.setattr(E, "_CURRENT", None)
    p = GGUFUninitializedParameter(requires_grad=False)
    FusedMoE._formhp_mark_guard(me, "w2_qweight", p, (H, gt.row_bytes(Q8_0, I)))
    assert not hasattr(p, "formhp_guard_rows")  # Form A / no Form B format: untouched
    monkeypatch.setattr(E, "_CURRENT", E.FORMATS["gguf"])
    FusedMoE._formhp_mark_guard(me, "w2_qweight", p, (H, gt.row_bytes(Q8_0, I)))
    assert p.formhp_guard_rows == 1
    u = GGUFUninitializedParameter(requires_grad=False)
    FusedMoE._formhp_mark_guard(me, "w13_qweight", u, (2 * I, gt.row_bytes(IQ3_S, H)))
    assert u.formhp_guard_rows == 0  # gate / up at K = H: whole MMQ steps
    monkeypatch.setattr(E, "_CURRENT", E.FORMATS["nvfp4"])
    v = GGUFUninitializedParameter(requires_grad=False)
    FusedMoE._formhp_mark_guard(me, "w2_qweight", v, (H, gt.row_bytes(Q8_0, I)))
    assert not hasattr(v, "formhp_guard_rows")


# ---------------------------------------------------------------------------------------------------------------------------
# the first-call check of the DOWN form (lane rows) now runs at K = 640 over a guarded stack
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def lane_model(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_LLAMA_MMQ", raising=False)
    gl.reset_state()
    st = {"gemm": 0, "defect": False}
    torch.manual_seed(1)
    Wf = torch.randn(6, 8, I)
    monkeypatch.setattr(gl, "ready", lambda t: gl._VERDICT.get((gl._dev(), int(t))) in (None, "ok"))
    monkeypatch.setattr(gl, "route", lambda ids, E_, t: torch.zeros(1, dtype=torch.int32))

    def product(x, rt):
        ids = rt.ids_live.reshape(-1).long()
        y = torch.full((ids.numel(), Wf.shape[1]), float("nan"))
        m = ids >= 0
        y[m] = torch.einsum("rc,roc->ro", x[m], Wf[ids[m]])
        return y

    def gemm(x, w, r, t, T, K, lane_rows):
        st["gemm"] += 1
        y = product(x, st["rt"])
        if st["defect"]:
            y.view(T, K, -1)[-1] += 1.0
        return y

    monkeypatch.setattr(gl, "gemm", gemm)
    monkeypatch.setattr(ga, "_mul_mat_id_old", lambda x, w, t, rows, top_k, tokens, rt, strided=False: product(x, rt))
    yield st
    gl.reset_state()


def _down_call(st, w, T=300, K=4):
    ids = torch.randint(0, 6, (T, K), dtype=torch.int32)
    live = ids.clone()
    live[:, 1] = -1
    rt = ga._Routing(ids, 6, live)
    st["rt"] = rt
    return ga._mul_mat_id(torch.randn(T * K, I), w, Q8_0, 8, 1, T * K, rt)


def test_down_lane_form_is_checked_over_a_guarded_stack(lane_model):
    st = lane_model
    w = ga.alloc_slots(6, 8, gt.row_bytes(Q8_0, I), ga.guard_rows(Q8_0, I))
    _down_call(st, w)
    assert st["gemm"] == 1 and gl.verdict(Q8_0) == "ok" and "lane" in gl.state()["forms"][(gl._dev(), Q8_0)]
    _down_call(st, w.contiguous())  # the same bytes without the guard: the old kernel, the module never called
    assert st["gemm"] == 1


def test_down_lane_form_defect_switches_off(lane_model):
    st = lane_model
    st["defect"] = True
    w = ga.alloc_slots(6, 8, gt.row_bytes(Q8_0, I), ga.guard_rows(Q8_0, I))
    _down_call(st, w)
    assert gl.verdict(Q8_0) not in (None, "ok") and "lane" in gl.verdict(Q8_0) and not gl.ready(Q8_0)


def test_cpp_swap_plan_addresses_a_guarded_slot_at_its_own_step():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe import formhp_swap_engine as se

    blk = ga.block_from_projections(_experts(4, IQ3_S, Q8_0, seed=4), device="cpu")
    codec = sc.MarlinPayloadCodec.from_blocks({0: blk})
    stride = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
    rows = torch.zeros((2, stride), dtype=torch.uint8)
    a, j, bi = np.array([3, 1]), np.array([0, 1]), np.array([0, 0])
    ops = se._field_ops(codec, [blk], bi, a, j, rows, sc._HDR_BYTES, to_rows=True)
    fi = list(codec.fields).index("w2")
    src = ops["src"][fi * 2:(fi + 1) * 2]
    assert [int(v) for v in src] == [int(blk.w2[3].data_ptr()), int(blk.w2[1].data_ptr())]
    assert int(ops["width"][fi * 2]) == H * gt.row_bytes(Q8_0, I)  # the checkpoint rows only


def test_relattice_stages_a_guarded_field_as_whole_rows():
    """The re-map gives the allocation fresh pages (here 0xFF): the slot bytes AND the zero guard must come back; the lattice's row step
    is the slot stride (rows + guard rows)."""
    import types as _t

    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt.pdflip import d_seat_vram as V

    Gr = 4096
    S, rows, rb = 6, 16, gt.row_bytes(IQ4_NL, I)
    w2 = ga.alloc_slots(S, rows, rb, 1)
    w2.copy_(torch.randint(0, 256, (S, rows, rb), dtype=torch.uint8))
    base2 = ga.slot_rows_full(w2)
    w13 = torch.randint(0, 256, (S, 32, 256), dtype=torch.uint8)
    mod = _t.SimpleNamespace(w13_qweight=torch.nn.Parameter(w13, requires_grad=False),
                             w2_qweight=torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False))
    mod.w2_qweight.data = w2
    want = w2.clone()
    p2, p13 = int(base2.data_ptr()), int(w13.data_ptr())
    n2, n13 = int(base2.numel()), int(w13.numel())
    flats = {p2: base2.reshape(-1), p13: w13.reshape(-1)}
    sizes = {p2: n2, p13: n13}

    class FreshSpans:
        available = True

        def info(self, ptr):
            n = sizes.get(int(ptr))
            return None if n is None else V.AllocInfo(size=n, mapped=n, planned=n, active=True)

        def set_spans(self, ptr, spans, now):
            flats[int(ptr)].fill_(0xFF)
            return 0

    segs = {p: {"address": p, "total_size": n, "blocks": [{"size": n, "state": "active_allocated"}]} for p, n in sizes.items()}
    arena = ke.ArenaRows.relattice([(0, mod)], spans=FreshSpans(), granule=Gr, segments=segs)
    t2 = next(t for t in arena.tensors if t.name == "w2")
    assert t2.elastic and int(t2.geom.row_bytes) == int(w2.stride(0)) and t2.guard is not None
    assert torch.equal(w2, want) and bool((ga.slot_rows_full(w2)[:, rows:] == 0).all())
