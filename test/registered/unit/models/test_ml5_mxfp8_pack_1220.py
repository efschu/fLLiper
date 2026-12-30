"""nemochonk-1220 (v100, MXFP8): the torch pack is Basalt's pack rule bit for bit.

main. The reference is Basalt's own code, copied
unchanged (ml5_mxfp8_basalt_ref: checkpoint_mistral5.mxfp8_scaled + fp8_fp4_codecs._e4m3_f32_into, MIT); the torch pack
(ml5_mxfp8.pack_mxfp8 -> to_basalt_blocks) must give the same bytes for the own rule (GDP, head) and the release rule (the
QAT projections' qscale_weight), on data that hits every branch: ties at the E4M3 rounding points, the 448 saturation, the
subnormal codes, zero / negative-zero blocks, the own rule's 448 * 2^e boundary, bf16 inputs from 1e-38 to 1e30.
Real release tensors: ML5_MXFP8_FIXTURE (an .npz of slices, see the bench) -- skipped when absent.
"""
import os

import numpy as np
import pytest
import torch

from flliper.srt.models import ml5_mxfp8 as mx
from flliper.srt.models import ml5_mxfp8_basalt_ref as ref


def _bf16_rows(rows, k, seed, spread=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, k, generator=g)
    if spread:  # each row its own magnitude: 1e-38 .. 1e30
        mag = torch.logspace(-38, 30, rows, dtype=torch.float64).to(torch.float32)
        x = x * mag[:, None]
    return x.to(torch.bfloat16)


def _edge_rows(k=256):
    """Blocks that sit on the rule's edges (bf16-representable)."""
    out = []
    z = torch.zeros(k)
    out.append(z)                                   # an all-zero row
    out.append(-z)                                  # negative zeros
    r = torch.zeros(k)
    r[0] = 448.0                                    # amax exactly 448 * 2^0: e stays 0 (mant == 0x600000)
    r[32] = 464.0                                   # above: the next exponent
    r[64] = 448.0 * 2.0 ** -20
    r[96] = -1e-40                                  # bf16 subnormal
    r[128:160] = torch.tensor([1.0 + i / 16.0 for i in range(32)])          # every 1/16 step: ties of E4M3 at 1..3
    r[160] = -448.0                                                          # amax 448: e = 0, the rest stays as is --
    r[161:192] = torch.tensor([2.0 ** -9 * i * (-1) ** i for i in range(1, 32)])   # the E4M3 subnormal codes
    r[192:224] = torch.tensor([(1.0 + (2 * i + 1) / 16.0) * 2.0 ** -7 for i in range(32)])
    r[224] = 448.0
    r[225:256] = -torch.tensor([2.0 ** -10 * i for i in range(1, 32)])      # half-steps of the subnormal spacing: ties
    out.append(r)
    return torch.stack(out).to(torch.bfloat16)


def _basalt(w_bf16, scales=None):
    w = w_bf16.to(torch.float32).numpy()
    s = None if scales is None else scales.to(torch.float32).numpy()
    return np.frombuffer(ref.mxfp8_scaled(w, s), dtype=np.uint8)


def _ours(w_bf16, scales=None):
    codes, sb = mx.pack_mxfp8(w_bf16, scales, chunk_rows=7)   # odd chunk: the chunking must not show
    return mx.to_basalt_blocks(codes, sb).numpy().reshape(-1)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_own_rule_is_basalts_bytes(seed):
    w = torch.cat([_bf16_rows(40, 384, seed), _edge_rows(384)])
    a, b = _basalt(w), _ours(w)
    assert a.size == b.size
    bad = np.flatnonzero(a != b)
    assert bad.size == 0, f"{bad.size} bytes differ, first at {bad[:8]}: basalt {a[bad[:8]]} ours {b[bad[:8]]}"


@pytest.mark.parametrize("seed", [0, 1])
def test_release_rule_is_basalts_bytes(seed):
    w = torch.cat([_bf16_rows(24, 256, seed, spread=False) * 3.0, _edge_rows(256)])
    g = torch.Generator().manual_seed(100 + seed)
    # powers of two around the own rule, some far too small (the codes saturate at 448) and some zero (Basalt: e = -127)
    e_own = mx.exponents_own(w.to(torch.float32).reshape(w.shape[0], -1, 32))
    jitter = torch.randint(-3, 4, e_own.shape, generator=g, dtype=torch.int32)
    e = (e_own + jitter).clamp(-126, 120)
    s = torch.pow(torch.tensor(2.0, dtype=torch.float64), e.to(torch.float64)).to(torch.float32)
    s[0, :2] = 0.0
    a, b = _basalt(w, s), _ours(w, s)
    bad = np.flatnonzero(a != b)
    assert bad.size == 0, f"{bad.size} bytes differ, first at {bad[:8]}: basalt {a[bad[:8]]} ours {b[bad[:8]]}"
    assert ((a.reshape(-1, 132)[:, 4:] & 0x7F) == 0x7E).any(), "no block saturated: the test misses 448"


def test_refusals_match():
    w = _bf16_rows(2, 128, 3, spread=False)
    for bad in (3.0, -0.5):
        s = torch.full((2, 4), 1.0)
        s[1, 2] = bad
        with pytest.raises(ValueError):
            _basalt(w, s)
        with pytest.raises(ValueError):
            _ours(w, s)
    wn = w.clone()
    wn[0, 5] = float("inf")
    with pytest.raises(ValueError):
        _basalt(wn)
    with pytest.raises(ValueError):
        _ours(wn)
    # named deviation: an infinite release scale is refused here, Basalt would write the E8M0 NaN byte
    s = torch.full((2, 4), 1.0)
    s[0, 0] = float("inf")
    with pytest.raises(ValueError, match="inf or NaN"):
        _ours(w, s)


def test_dequant_is_what_the_codes_stand_for():
    w = torch.cat([_bf16_rows(16, 256, 4), _edge_rows(256)])
    codes, sb = mx.pack_mxfp8(w)
    d = mx.dequant_mxfp8(codes, sb, torch.float64)
    e4 = codes.view(torch.float8_e4m3fn).to(torch.float64)
    p = torch.pow(torch.tensor(2.0, dtype=torch.float64), sb.to(torch.float64) - 127.0)
    assert torch.equal(d, (e4.reshape(w.shape[0], -1, 32) * p.unsqueeze(-1)).reshape(w.shape))
    # one rounding: within half an E4M3 step of the value (relative 2^-4 in the normal range, plus the subnormal half-step)
    x = w.to(torch.float64)
    step = p.repeat_interleave(32, dim=1) * 2.0 ** -9
    assert bool(((d - x).abs() <= x.abs() * 2.0 ** -4 + step).all())


def _act_basalt_numpy(x32):
    """Basalt's store_mxfp8_4 written from the CUDA source, in numpy (the scale branch independent of ml5_mxfp8)."""
    m, k = x32.shape
    b = x32.reshape(m, k // 32, 32)
    amax = np.abs(b).max(axis=2).astype(np.float32)
    ratio = (amax * (np.float32(1.0) / np.float32(448.0))).astype(np.float32)
    bits = ratio.view(np.uint32)
    e = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) - 127 + ((bits & np.uint32(0x7FFFFF)) != 0)
    e = np.clip(e, -127, 127)
    sb = np.where(amax > 0, e + 127, 0).astype(np.uint32)
    inv = np.where(sb == 0, np.uint32(0x7F000000), (np.uint32(254) - sb) << np.uint32(23)).view(np.float32)
    inv = np.where(amax > 0, inv, np.float32(0.0)).astype(np.float32)
    v = np.clip((b * inv[:, :, None]).astype(np.float32), -448.0, 448.0).reshape(-1)
    codes = np.empty(v.size, np.uint8)
    st = v.size
    ref._e4m3_f32_into(np.ascontiguousarray(v), codes, np.empty(st, np.uint32), np.empty(st, np.uint32),
                       np.empty(st, np.uint32), np.empty(st, np.bool_), keep_neg_zero=True)
    return codes.reshape(m, k), sb.astype(np.uint8)


def test_activation_rule_is_basalts_prompt_rule():
    x = torch.cat([_bf16_rows(30, 512, 5), _edge_rows(512)]).to(torch.float32)
    x[3, 64:96] = 448.0 * 2.0 ** 5          # ratio exactly a power of two times fl(1/448)'s error: the ceil edge
    c, s = mx.act_quant_ref(x)
    c2, s2 = _act_basalt_numpy(x.numpy())
    assert np.array_equal(s.numpy(), s2)
    assert np.array_equal(c.numpy(), c2)


def test_mutant_ocp_floor_scale_is_caught():
    """Mutant: the OCP MX rule e = floor(log2 amax) - 8 (values above 448 saturate) instead of Basalt's smallest power of
    two with amax <= 448 * 2^e -- the bytes must differ."""
    w = _bf16_rows(16, 256, 6, spread=False)
    real = mx.exponents_own

    def floor_rule(b32):
        amax = b32.abs().amax(dim=2).contiguous()
        exp = (amax.view(torch.int32) >> 23) & 0xFF
        return torch.where(exp > 0, exp - 127 - 8, torch.full_like(exp, -127)).clamp(-127, 127)

    try:
        mx.exponents_own = floor_rule
        b = _ours(w)
    finally:
        mx.exponents_own = real
    assert not np.array_equal(_basalt(w), b)


def test_mutant_signed_zero_codes_are_caught():
    """Mutant: the pack keeps the sign of a zero magnitude (keep_neg_zero=True) -- Basalt writes 0x00."""
    w = _edge_rows(256)
    real = mx.e4m3_codes
    try:
        mx.e4m3_codes = lambda work, keep_neg_zero=False: real(work, keep_neg_zero=True)
        b = _ours(w)
    finally:
        mx.e4m3_codes = real
    assert not np.array_equal(_basalt(w), b)


def test_swizzle_is_torchaos_blocked_layout():
    to_blocked = pytest.importorskip("torchao.prototype.mx_formats.utils").to_blocked
    for r, c in ((4, 96), (128, 96), (300, 48), (16, 384)):
        s = torch.randint(0, 255, (r, c), dtype=torch.uint8)
        assert torch.equal(mx.swizzle_128x4(s), to_blocked(s))


@pytest.mark.skipif(not os.environ.get("ML5_MXFP8_FIXTURE"), reason="ML5_MXFP8_FIXTURE (real release slices) not set")
def test_real_release_slices_are_basalts_bytes():
    z = np.load(os.environ["ML5_MXFP8_FIXTURE"])
    names = sorted(n[:-len(".w")] for n in z.files if n.endswith(".w"))
    assert names
    for n in names:
        w = torch.from_numpy(z[n + ".w"].astype(np.uint16).view(np.int16)).view(torch.bfloat16)
        s = torch.from_numpy(z[n + ".s"]) if (n + ".s") in z.files else None
        a, b = _basalt(w, s), _ours(w, s)
        bad = np.flatnonzero(a != b)
        assert bad.size == 0, f"{n}: {bad.size} bytes differ"
