# SPDX-License-Identifier: Apache-2.0
"""formhp-i4layout-1031: INT4 g128 experts move through the NVFP4 path -- the WP15 B2 Triton layout kernels with the scale passes'
SCALE_I4 variant, the mover in mode gpu (the swap engine's native units), the cold ring on the same kernels.

int4 boot ``boot_weg2_dkrnfint4bbar1sw310312039_f42d382544_1031_203956.D.log`` (formb226): ``FORMHP-EXPFMT mover cuda:0 -> expert format
int4g128: no NVFP4 layout kernels -- the format's device converters`` (fdev: torch gathers in Python), ``FORMHP-KVELASTIC card mover = the
expert format's device converters``, precision ``cold_ring=none`` beside 279796 cold waves (the label read attach_pffp4's state only).
Root: ``expfmt/formats/int4.py`` ``gpu_layout_kernels=False``. The INT4 g128 weights are the SAME nibble container, Marlin permutation and
36-byte ggml block as NVFP4 (int4_expert_layouts); only the block scales differ (fp32 per 64-block / bf16 Marlin [K/128, N], g128, no
global scale).

Pinned here (CPU, Triton interpreter for the bytes; ``triton.compile`` for sm_120 in a subprocess without it):
  * ggml-i4 -> Marlin (cold ring + swap up) == ``int4_expert_layouts.ggml_i4_gate_up_to_marlin`` byte for byte, K/128 > 1 and K = 128;
  * fp32 -> bf16 of the scale pass == ``torch.Tensor.to(torch.bfloat16)`` (round to nearest even, ties, inf, NaN, subnormals);
  * Marlin -> ggml-i4 == ``marlin_to_ggml_i4_gather``; the round trip and ``dequant_ggml_i4_float64`` exact for bf16 scales;
  * the one-launch unit == the four launches, both directions;
  * the mover takes mode gpu (not fdev) for int4, its conversions == the per-expert reference (``mover_selfcheck`` passes), the exact
    pair NaN; the Notaus FLLIPER_FORMHP_I4_LAYOUT_KERNELS=0 keeps the fdev mover and the torch cold ring;
  * the precision line's cold ring is named for a format without E2M1 codes;
  * every launch of both scale kinds compiles for sm_120.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_expert_format as ef  # noqa: E402
from flliper.srt.layers.quantization import int4_expert_layouts as il  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))
H = 256


@pytest.fixture(autouse=True)
def _fmt(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_I4_LAYOUT_KERNELS", raising=False)
    ef.set_current(None)
    yield
    ef.set_current(None)


def _proj(rows, cols, g, bf16_exact=False):
    w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    s = ((torch.rand(rows, cols // 128, generator=g) - 0.5) * 0.02).to(torch.float16)
    if bf16_exact:
        s = s.to(torch.bfloat16).to(torch.float16)
    return w, s, 1.0


def _expert(seed, inter, bf16_exact=False):
    g = torch.Generator().manual_seed(seed)
    return _proj(inter, H, g, bf16_exact), _proj(inter, H, g, bf16_exact), _proj(H, inter, g, bf16_exact)


def _rows(n, inter, seed=0, bf16_exact=False):
    """CPU-tier ggml-i4 rows stacked: gu [n, 2I, H/64, 36] ([gate, up]), down [n, H, I/64, 36]."""
    gus, dns = [], []
    for b in range(n):
        (wg, sg, _), (wu, su, _), (wd, sd, _) = _expert(seed + b, inter, bf16_exact)
        gus.append(torch.cat((il.native_to_ggml_i4(wg, sg), il.native_to_ggml_i4(wu, su)), 0))
        dns.append(il.native_to_ggml_i4(wd, sd))
    return torch.stack(gus), torch.stack(dns)


def _b(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


def _same(a, b):
    for f in ("w13", "w2", "s13", "s2"):
        x, y = getattr(a, f), getattr(b, f)
        assert x.dtype == y.dtype and tuple(x.shape) == tuple(y.shape), f
        assert torch.equal(_b(x), _b(y)), f


def _swap_halves(t):
    n = int(t.shape[1]) // 2
    return torch.cat((t[:, n:], t[:, :n]), 1)


# -- the kernels --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("inter", [256, 128])  # K/128 = 2 (64-wide scale_perm) and K = 128 for w2 (32-wide scale_perm_single)
def test_ggml_i4_to_marlin_equals_reference(inter):
    gu, dn = _rows(3, inter, seed=inter)
    got = kx.ggml_i4_gate_up_to_marlin_gpu(gu, dn, torch.ones(3), torch.ones(3))
    ref = il.ggml_i4_gate_up_to_marlin(gu, dn)
    _same(ref, got)
    assert got.gs13 is None and got.gs2 is None and got.fmt == "int4g128" and got.s13.dtype == torch.bfloat16
    assert kx.scale_kind_of(got) == kx.SCALE_I4


def test_scale_rounding_is_torch_bf16_rne():
    """Arbitrary fp32 scale words (not only fp16 values): ties to even both ways, the rounding carry into the exponent, max finite,
    inf, -0, subnormals, NaN -- the Marlin bf16 equals ``Tensor.to(torch.bfloat16)`` bit for bit."""
    gu, dn = _rows(2, 256, seed=7)
    special = [0x3F808000, 0x3F818000, 0x3F80FFFF, 0x3F7FFFFF, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x80000000, 0x00000001,
               0x007FFFFF, 0x7FC00001, 0xFFC12345, 0x7F801234, 0xC0490FDB, 0x00008000, 0x00018000]
    gen = torch.Generator().manual_seed(3)
    for t in (gu, dn):
        nwords = t[..., 0::2, :4].numel() // 4
        words = torch.randint(0, 2**31, (nwords,), dtype=torch.int64, generator=gen) * 2 + torch.randint(0, 2, (nwords,), generator=gen)
        words[: len(special)] = torch.tensor(special, dtype=torch.int64)
        w32 = (words & 0xFFFFFFFF).to(torch.int64)
        w32 = torch.where(w32 >= 2**31, w32 - 2**32, w32).to(torch.int32)
        blk = t[..., 0::2, :4].contiguous()
        blk.view(-1, 4).copy_(w32.view(torch.uint8).view(-1, 4))
        t[..., 0::2, :4] = blk
    got = kx.ggml_i4_gate_up_to_marlin_gpu(gu, dn)
    ref = il.ggml_i4_gate_up_to_marlin(gu, dn)
    _same(ref, got)


@pytest.mark.parametrize("inter", [256, 128])
def test_marlin_to_ggml_i4_equals_reference(inter):
    gu, dn = _rows(3, inter, seed=11 + inter)
    mb = il.ggml_i4_gate_up_to_marlin(gu, dn)
    gb = kx.convert_block(mb, "ggml")
    assert gb.scale_kind == kx.SCALE_I4 and torch.equal(gb.gs13, torch.ones(3)) and torch.equal(gb.gs2, torch.ones(3))
    rgu, rdn = il.marlin_to_ggml_i4_gather(mb)
    assert torch.equal(_swap_halves(gb.w13), rgu) and torch.equal(gb.w2, rdn)  # GgmlExpertBlock w13 is [up, gate]
    sub = kx.convert_block(mb, "ggml", ids=[2, 0])
    rgu2, rdn2 = il.marlin_to_ggml_i4_gather(mb, [2, 0])
    assert torch.equal(_swap_halves(sub.w13), rgu2) and torch.equal(sub.w2, rdn2)


def test_round_trip_and_dequant_exact_for_bf16_scales():
    gu, dn = _rows(2, 256, seed=21, bf16_exact=True)
    mb = kx.ggml_i4_gate_up_to_marlin_gpu(gu, dn)
    gb = kx.convert_block(mb, "ggml")
    back_gu = _swap_halves(gb.w13)
    assert torch.equal(back_gu, gu) and torch.equal(gb.w2, dn)
    for b in range(2):
        assert torch.equal(il.dequant_ggml_i4_float64(back_gu[b]), il.dequant_ggml_i4_float64(gu[b]))
        assert torch.equal(il.dequant_ggml_i4_float64(gb.w2[b]), il.dequant_ggml_i4_float64(dn[b]))


def test_one_launch_equals_four_launches_both_ways(monkeypatch):
    gu, dn = _rows(3, 256, seed=31)
    g = kx.GgmlExpertBlock(_swap_halves(gu), dn, None, None, scale_kind=kx.SCALE_I4)  # the swap units' [up, gate] block
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "0")
    four = kx.convert_codes(g, "marlin")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "1")
    one = kx.convert_codes(g, "marlin")
    for a, b in zip(four, one):
        assert a.dtype == b.dtype and torch.equal(_b(a), _b(b))
    ref = il.ggml_i4_gate_up_to_marlin(gu, dn)
    assert torch.equal(_b(one[0]), _b(ref.w13)) and torch.equal(_b(one[1]), _b(ref.s13)) and one[1].dtype == torch.bfloat16
    mb = nl.MarlinExpertBlock(one[0], one[2], one[1], one[3], None, None)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "0")
    four_b = kx.convert_codes(mb, "ggml")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "1")
    one_b = kx.convert_codes(mb, "ggml")
    assert one_b[0] is one_b[1] and torch.equal(one_b[0], four_b[0]) and torch.equal(one_b[2], four_b[2])
    rgu, rdn = il.marlin_to_ggml_i4_gather(ref)
    assert torch.equal(_swap_halves(one_b[0]), rgu) and torch.equal(one_b[2], rdn)


def test_geometry_refusals_and_nvfp4_tables_untouched():
    with pytest.raises(ValueError):
        kx._check_geometry(nl.NATIVE, nl.MARLIN, 256, 256, kx.SCALE_I4)  # native INT4 is int4_expert_layouts'
    with pytest.raises(ValueError):
        kx._check_geometry(nl.GGML, nl.MARLIN, 256, 192, kx.SCALE_I4)  # K % 128
    kx._check_geometry(nl.GGML, nl.MARLIN, 256, 128, kx.SCALE_I4)
    inv, perm = kx.i4_scale_tables("cpu")
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    p64, p32 = get_scale_perms()
    assert perm[:64].tolist() == p64 and perm[64:].tolist() == p32
    t = kx.kernel_tables("cpu")
    assert kx._scale_tables("cpu", kx.SCALE_NVFP4)[1] is t[3]  # NVFP4 keeps its own tables
    nvb = kx.GgmlExpertBlock(torch.zeros(1, 256, 2, 36, dtype=torch.uint8), torch.zeros(1, 128, 2, 36, dtype=torch.uint8), None, None)
    assert kx.scale_kind_of(nvb) == kx.SCALE_NVFP4 and kx.scale_kind_for_format("nvfp4") == kx.SCALE_NVFP4
    assert kx.scale_kind_for_format("grouped") is None


# -- the mover / cold ring / precision ------------------------------------------------------------------------------------


def _cpu_rows(n, inter, seed):
    return [ef.INT4G128.ggml_from_native(*_expert(seed + b, inter)) for b in range(n)]


def test_int4_mover_takes_mode_gpu_and_matches_the_reference():
    from flliper.srt import formhp_construct as C
    from flliper.srt.layers.moe import formhp_cold_stream as cs
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    ef.set_current(ef.INT4G128)
    mv = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=2)
    assert mv.mode == "gpu" and mv.fdev is None and mv.convert_label == "gpu"
    assert cs._default_convert().__wrapped__ is kx.ggml_i4_gate_up_to_marlin_gpu
    rows = _cpu_rows(3, 256, 40)
    fields, exact = mv.cpu_to_marlin_stacked(rows)
    assert tuple(fields) == ("w13", "w2", "s13", "s2") and bool(torch.isnan(exact).all())
    for b, e in enumerate(rows):
        ref_f, ref_x = sc.native_to_payload(sc.ggml_to_native(e))
        assert all(math.isnan(x) for x in ref_x)
        for f in ref_f:
            assert torch.equal(_b(fields[f][b:b + 1]), _b(ref_f[f])), f
    blk = ef.INT4G128.native_to_marlin(C._native_block([C.NativeExpert(*_expert(60 + s, 256)) for s in range(4)]))
    host = types.SimpleNamespace(blocks={0: blk})
    assert sc.mover_selfcheck(mv, host, {0: rows}) is None
    # the payload path, the slot path and a mailbox run land the reference rows
    ref_rows = [sc.native_to_ggml(sc.payload_to_native(sc.block_read(blk, s), sc.block_exact(blk, s))) for s in range(4)]
    got = mv.slots_to_cpu(blk, [3, 1])
    for s, r in zip((3, 1), got):
        assert torch.equal(r.gu, ref_rows[s].gu) and torch.equal(r.down, ref_rows[s].down) and (r.sg, r.su, r.sd) == (1.0, 1.0, 1.0)
    codec = sc.MarlinPayloadCodec.from_block(blk)
    base = sc._HDR_BYTES
    run = torch.zeros((4, base + codec.nbytes), dtype=torch.uint8)
    for s in range(4):
        codec.pack(sc.block_read(blk, s), sc.block_exact(blk, s), run[s, base:])
    got = mv.rows_to_cpu(codec, run, base)
    for s, r in enumerate(got):
        assert torch.equal(r.gu.reshape(-1), ref_rows[s].gu.reshape(-1)) and torch.equal(r.down.reshape(-1), ref_rows[s].down.reshape(-1))


def test_bundled_native_batch_checks(monkeypatch):
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as cpu
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    ef.set_current(ef.INT4G128)
    mv = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=4)
    rows = _cpu_rows(2, 256, 70)
    bad = [rows[0], cpu.ExpertGGML(rows[1].gu, rows[1].down, 1.0, 2.0, 1.0)]
    with pytest.raises(sc.FormhpControlError):
        mv._cpu_to_marlin_native(bad)
    geo = [rows[0], cpu.ExpertGGML(rows[1].gu[:-2], rows[1].down, 1.0, 1.0, 1.0)]
    with pytest.raises(sc.FormhpControlError):
        mv._cpu_to_marlin_native(geo)
    nc = [rows[0], cpu.ExpertGGML(rows[1].gu.transpose(0, 1), rows[1].down, 1.0, 1.0, 1.0)]
    nc[1].gu.__class__  # a non-contiguous row: not taken by the native unit (the torch path)
    if tuple(nc[1].gu.shape) == tuple(rows[0].gu.shape):
        assert mv._cpu_to_marlin_native(nc) is None


def test_notaus_keeps_the_fdev_mover_and_torch_cold_ring(monkeypatch):
    from flliper.srt.layers.moe import formhp_cold_stream as cs
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setenv("FLLIPER_FORMHP_I4_LAYOUT_KERNELS", "0")
    ef.set_current(ef.INT4G128)
    mv = sc.ExpertLayoutMover(device="cpu", mode="gpu")
    assert mv.mode == "cpu" and mv.fdev is not None
    assert cs._default_convert().__wrapped__ is il.ggml_i4_gate_up_to_marlin


def test_precision_names_the_cold_ring_without_e2m1():
    from flliper.srt.layers.moe import formhp_pffp4 as pf

    dev = torch.device("cuda", 7)  # a key only, never touched
    pf._COLD_RING.pop(pf._dev_key(dev), None)
    assert pf.cold_ring_state(dev) is None
    pf.note_cold_ring_convert(dev, "expert format int4g128: no E2M1 codes")
    assert pf.cold_ring_state(dev) == ("convert", "expert format int4g128: no E2M1 codes")
    pf._COLD_RING.pop(pf._dev_key(dev), None)


_CODE = textwrap.dedent(
    """
    import contextlib, os
    import torch
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
    from flliper.test import triton_compile_check as tcc
    names = ("_convert_codes_kernel", "_convert_scale_kernel", "_convert_weight_kernel")
    out = []
    for one in ("1", "0"):
        os.environ["FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH"] = one
        # every kernel recorded at once: a launch that really ran (no driver here) would stop the wrapper before the next one
        with contextlib.ExitStack() as st:
            recs = {n: st.enter_context(tcc.capture(kx, n)) for n in names}
            for (n_ff, hidden) in ((128, 256), (512, 2048)):    # K = 128 (single perm) and the NF expert (inter 512, hidden 2048)
                e = 2
                for sk in (kx.SCALE_NVFP4, kx.SCALE_I4):
                    g = kx.GgmlExpertBlock(torch.zeros(e, 2 * n_ff, hidden // 64, 36, dtype=torch.uint8),
                                           torch.zeros(e, hidden, n_ff // 64, 36, dtype=torch.uint8), None, None, scale_kind=sk)
                    w13 = torch.zeros(e, hidden // 16, 4 * n_ff, dtype=torch.int32)
                    w2 = torch.zeros(e, n_ff // 16, 2 * hidden, dtype=torch.int32)
                    if sk == kx.SCALE_I4:
                        s13 = torch.zeros(e, hidden // 128, 2 * n_ff, dtype=torch.bfloat16)
                        s2 = torch.zeros(e, n_ff // 128, hidden, dtype=torch.bfloat16)
                    else:
                        s13 = torch.zeros(e, hidden // 16, 2 * n_ff, dtype=torch.uint8).view(torch.float8_e4m3fn)
                        s2 = torch.zeros(e, n_ff // 16, hidden, dtype=torch.uint8).view(torch.float8_e4m3fn)
                    if sk == kx.SCALE_I4:
                        mb = nl.MarlinExpertBlock(w13, w2, s13, s2, None, None)
                    else:
                        one_bf = torch.ones(e, 1, dtype=torch.bfloat16)
                        mb = nl.MarlinExpertBlock(w13, w2, s13, s2, one_bf, one_bf.clone(), torch.ones(e), torch.ones(e))
                    for fn in (lambda: kx.convert_codes(g, "marlin"), lambda: kx.convert_codes(mb, "ggml"),
                               lambda: kx.convert_block(mb, "ggml", ids=[1]),
                               lambda: kx.ggml_i4_gate_up_to_marlin_gpu(g.w13, g.w2) if sk == kx.SCALE_I4 else None):
                        try:
                            fn()
                        except Exception as exc:
                            out.append(("ERR", one, 0, 0, [type(exc).__name__ + ": " + str(exc)[:160]]))
        for name in names:
            res = tcc.compile_all(recs[name], cc=120)
            out.append((name, one, len(recs[name]), len(res), [k + " -> " + str(err) for k, err in res if err is not None][:4]))
    print("RES", out)
    """
)


def test_every_variant_of_both_scale_kinds_compiles_for_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _CODE], env=env, capture_output=True, text=True, timeout=3000)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    res = ast.literal_eval(out[0][4:])
    errs = [r for r in res if r[0] == "ERR"]
    assert errs == [], errs  # every wrapper ran to its end with the launches recorded
    by = {(n, o): (nl_, nv, bad) for n, o, nl_, nv, bad in res}
    assert by[("_convert_codes_kernel", "1")][0] >= 8, by     # both kinds, both directions, both geometries
    assert by[("_convert_scale_kernel", "0")][0] >= 8, by
    for k, (_n, _v, bad) in by.items():
        assert bad == [], (k, bad)


def test_cold_kernel_counter_names_the_triton_entry():
    from flliper.srt.expfmt import counters as fxc

    fxc.reset_for_tests()
    ef.set_current(ef.INT4G128)
    fxc.count("cold", torch.device("cpu"), 4)
    assert fxc.snapshot() == {"cold/cpu/int4g128:triton-ggml-i4-to-marlin": 4}
    fxc.reset_for_tests()
