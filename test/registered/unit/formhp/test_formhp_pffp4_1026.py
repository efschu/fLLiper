# SPDX-License-Identifier: Apache-2.0
"""formhp-pffp4-1026: prefill cold experts straight from their NVFP4 ring bytes on the FP4 tensor cores (Basalt moe_fp4.cu).

CPU only (no card here; the kernels run in the boot self-test). Pinned:
  * the torch emulation of Basalt's activation quantiser equals a scalar float32 replay of the kernel's steps (codes, UE4M3
    scales, token scale) -- the exact contract of the self-test depends on it;
  * E2M1 rounding: ties to the even code, saturation at 6, sign;
  * ``dequant_ggml_rows`` (the B operand as the kernel reads the ring bytes) equals the float64 ModelOpt oracle of the same
    expert, i.e. the ggml block IS the kernel's layout (no adapter);
  * the numerics contracts at REAL geometry (2560 / 640): W4A4 vs the W4A16 oracle within the documented FP4 tolerance; two
    swapped experts, a nibble-order error and a 1 % scale error FAIL; a single rounding-tie flip passes the exact contract;
  * the grouping mirror and the bounds the host sizes grids / workspace with (adversarial routings), and the library's host
    ABI / workspace size (nvcc build, sm_86 + sm_120a, -Werror; the sm_120a code holds the FP4 block-scaled MMA);
  * ``GpuStreamColdWave``: a fused wave replaces convert + Marlin (convert not called, result unchanged); a refusal falls back
    to convert + Marlin for that wave; a raising begin is a named fall-back;
  * ``FusedColdWave``: the round line, the sampled A/B (pass and a FAIL that switches the card back, by name);
  * ``selftest`` end to end over a torch-emulated engine (grouping read back, both contracts, the Marlin comparison through the
    reference conversion), and a corrupted engine FAILS it;
  * ``attach_pffp4``: every refusal is named and leaves the stream on convert + Marlin.
One file, plain pytest (never -n).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_pffp4 as P
from flliper.srt.layers.moe.formhp_cpu_nvfp4 import dequant_modelopt_float64
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

H, I = P.HIDDEN, P.INTER


def proj(n, kk, seed, gs):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, gs)


def expert(seed, su_scale=1.0):
    return k.expert_from_native_projections(proj(I, H, seed, 0.02), proj(I, H, seed + 1, 0.02 * su_scale),
                                            proj(H, I, seed + 2, 0.03))


_EX = {}


def experts(n):
    if n not in _EX:
        _EX[n] = [expert(10 * i + 1) for i in range(n)]
    return _EX[n]


def refs_of(ex):
    return [P.expert_ref_from_blocks(e.gu, e.down, e.sg, e.su, e.sd) for e in ex]


def w4a16_oracle(h, slots, w, refs):
    """Marlin's arithmetic in float64: bf16 input unrounded, dequantised weights, s_gate / s_up / s_down."""
    x = h.double()
    out = torch.zeros(h.shape[0], h.shape[1], dtype=torch.float64)
    for t in range(h.shape[0]):
        for j in range(slots.shape[1]):
            e = int(slots[t, j])
            if e < 0:
                continue
            r = refs[e]
            G, U = (x[t] @ r.wg.T) * r.sg, (x[t] @ r.wu.T) * r.su
            out[t] += float(w[t, j]) * ((((G * torch.sigmoid(G)) * U) * r.sd) @ r.wd.T)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the quantiser emulation
# ---------------------------------------------------------------------------------------------------------------------
def test_e2m1_round_ties_saturation_sign():
    v = torch.tensor([0.0, 0.24, 0.25, 0.26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.01, 6.0, 7.0, 1e9, -0.25, -0.75, -5.0, -9.0])
    want = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 6.0, 6.0, -0.0, -1.0, -4.0, -6.0]
    assert P.e2m1_round(v).tolist() == want


def _scalar_quantize_row(x):
    """The kernel's steps for one row, scalar float32 (numpy IEEE single, round to nearest even each op)."""
    f = np.float32
    x = [f(v) for v in x]
    nb = len(x) // 16
    bm = [max(abs(v) for v in x[16 * b: 16 * b + 16]) for b in range(nb)]
    amax = max(bm)
    g = f(amax * (f(1.0) / (f(6.0) * f(448.0))))
    inv_g = f(f(1.0) / g) if amax > 0 else f(0.0)
    codes, scales = [], []
    for b in range(nb):
        t = f(f(bm[b] * inv_g) * (f(1.0) / f(6.0)))
        sb = float(torch.tensor(min(float(t), 448.0), dtype=torch.float32).to(torch.float8_e4m3fn).to(torch.float32))
        sb = f(sb)
        inv = f(f(1.0) / f(sb * g)) if sb > 0 else f(0.0)
        vals = torch.tensor([float(f(v * inv)) for v in x[16 * b: 16 * b + 16]], dtype=torch.float32)
        codes += P.e2m1_round(vals).tolist()
        scales.append(float(sb))
    return codes, scales, float(g)


def test_quantizer_emulation_equals_scalar_replay_of_the_kernel_steps():
    g = torch.Generator().manual_seed(3)
    x = torch.randn((6, 640), generator=g) * torch.tensor([1e-3, 0.1, 1.0, 7.0, 300.0, 1.0])[:, None]
    x[5, :16] = 0.0  # an all-zero 16-block inside a live row
    x[5, 37] = 1e-6  # a block much smaller than the row amax (scale underflows toward the e4m3 subnormals)
    codes, sb, gg = P.quantize_fp4_rows_reference(x)
    for r in range(x.shape[0]):
        c, s, g1 = _scalar_quantize_row(x[r].tolist())
        assert codes[r].tolist() == c
        assert sb[r].tolist() == s
        assert float(gg[r]) == g1
    z = P.quantize_fp4_rows_reference(torch.zeros((2, 64)))
    assert float(z[0].abs().sum()) == 0 and float(z[2].abs().sum()) == 0


def test_quantizer_error_bound_and_grid():
    g = torch.Generator().manual_seed(4)
    x = torch.randn((32, 2560), generator=g) * 3
    c, sb, gg = P.quantize_fp4_rows_reference(x)
    assert set(c.abs().unique().tolist()) <= set(P._E2M1)
    xq = P.dequant_fp4_rows(c, sb, gg)
    step = (sb.double() * gg.double()[:, None]).repeat_interleave(16, dim=1)  # one code unit of each value
    assert float(((xq - x.double()).abs() / step.clamp_min(1e-30)).max()) <= 1.0 + 1e-6  # <= half the widest gap (4 -> 6)
    rel = float((xq - x.double()).norm() / x.double().norm())
    assert 0.03 < rel < 0.15  # FP4 with a per-16 scale: ~9 % of the input energy (Basalt gate/up 9.4e-2)


# ---------------------------------------------------------------------------------------------------------------------
# the B operand: the ggml block IS the kernel's layout
# ---------------------------------------------------------------------------------------------------------------------
def test_dequant_ggml_rows_equals_the_modelopt_oracle_of_the_same_expert():
    gate, up, down = proj(I, H, 11, 0.02), proj(I, H, 12, 0.02), proj(H, I, 13, 0.03)
    e = k.expert_from_native_projections(gate, up, down)
    assert tuple(e.gu.shape) == (2 * I, H // 64, 36) and tuple(e.down.shape) == (H, I // 64, 36)
    w13 = P.dequant_ggml_rows(e.gu)
    one = torch.tensor(1.0)
    assert torch.equal(w13[:I], dequant_modelopt_float64(gate[0], gate[1], one))
    assert torch.equal(w13[I:], dequant_modelopt_float64(up[0], up[1], one))
    assert torch.equal(P.dequant_ggml_rows(e.down), dequant_modelopt_float64(down[0], down[1], one))


def test_dequant_ggml_rows_reads_scale_bit7_ignored_and_7f_as_zero():
    e = expert(21)
    gu = e.gu.clone()
    gu[0, 0, 0] = 0x7F
    gu[0, 0, 1] |= 0x80
    d = P.dequant_ggml_rows(gu)
    base = P.dequant_ggml_rows(e.gu)
    assert float(d[0, :16].abs().sum()) == 0.0
    assert torch.equal(d[0, 16:32], base[0, 16:32])


# ---------------------------------------------------------------------------------------------------------------------
# numerics contracts at real geometry
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def window6():
    ex = experts(6)
    refs = refs_of(ex)
    g = torch.Generator().manual_seed(5)
    h = (torch.randn((40, H), generator=g) * 0.7).to(torch.bfloat16)
    slots, w = P._routing(40, 6, 4, g)
    return ex, refs, h, slots, w, P.window_reference(h, slots, w, refs), w4a16_oracle(h, slots, w, refs)


def test_w4a4_within_the_documented_tolerance_of_w4a16_and_errors_fail(window6):
    ex, refs, h, slots, w, ref, o16 = window6
    ok, rr, use = P.marlin_contract(ref["out"], o16, ref["sumabs"], P.DEFAULT_REL_RMS_MAX)
    assert ok and 0.05 < rr < 0.25, (rr, use)
    swapped = P.window_reference(h, slots, w, [refs[1], refs[0]] + refs[2:])
    assert not P.marlin_contract(swapped["out"], o16, ref["sumabs"], P.DEFAULT_REL_RMS_MAX)[0]


def test_exact_contract_passes_fp32_noise_and_one_tie_flip_fails_layout_and_scale_errors(window6):
    ex, refs, h, slots, w, ref, _ = window6
    out, sab = ref["out"], ref["sumabs"]
    g = torch.Generator().manual_seed(6)
    noisy = out + torch.randn(out.shape, generator=g, dtype=torch.float64) * 2.0 ** -26 * sab
    ok, use, frac = P.exact_contract(noisy.float(), out, sab)
    assert ok and use < 1.0, (use, frac)
    # one H code moved by one step at a rounding tie: ONE token's row of outputs, a step / 640 of its sum|summands|
    t = int((slots >= 0).any(1).nonzero()[0])
    flip = out.clone()
    flip[t, :3] += 2e-3 * sab[t, :3]
    ok, use, frac = P.exact_contract(flip, out, sab)
    assert ok and use > 1.0 and frac <= P.FLIP_FRAC
    # a 1 % scale error on one expert
    bad = [refs[0].__class__(refs[0].wg, refs[0].wu, refs[0].wd, refs[0].sg, refs[0].su, refs[0].sd * 1.01)] + refs[1:]
    ok, use, frac = P.exact_contract(P.window_reference(h, slots, w, bad)["out"], out, sab)
    assert not ok
    # a nibble-order (layout) error in expert 0's gate/up blocks
    gu = ex[0].gu.clone()
    gu[..., 4:] = (gu[..., 4:] >> 4) | (gu[..., 4:] << 4)
    bad = [P.expert_ref_from_blocks(gu, ex[0].down, ex[0].sg, ex[0].su, ex[0].sd)] + refs[1:]
    ok, use, frac = P.exact_contract(P.window_reference(h, slots, w, bad)["out"], out, sab)
    assert not ok and frac > 0.1


# ---------------------------------------------------------------------------------------------------------------------
# grouping bounds and the library's host side
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["random", "one_expert", "all_dead", "full"])
def test_grouping_mirror_stays_inside_the_bounds(case):
    g = torch.Generator().manual_seed(8)
    T, n, kk = 777, 32, 10
    if case == "random":
        slots, w = P._routing(T, n, kk, g)
    else:
        w = torch.rand((T, kk), generator=g)
        slots = torch.full((T, kk), -1, dtype=torch.int32)
        if case == "one_expert":
            slots[:, 3] = 5
        elif case == "full":
            slots = torch.stack([torch.randperm(n, generator=g)[:kk] for _ in range(T)]).to(torch.int32)
    gr = P.grouping_reference(slots, w, n, tok0=100)
    rub = P.rows_bound(T, kk, n)
    live = int((slots >= 0).sum())
    assert gr["off"][-1] == live <= rub
    assert len(gr["pairs"]) == gr["poff"][-1] <= P.pairs_bound(rub, n)
    assert gr["toff"][-1] <= P.tiles_bound(rub, n)
    for e in range(n):  # every row of an expert lies in one of its pairs
        assert gr["poff"][e + 1] - gr["poff"][e] == -(-gr["cnt"][e] // P.PAIR)
    toks = sorted(gr["ids"])
    assert toks == sorted(100 + i // kk for i, e in enumerate(slots.reshape(-1).tolist()) if e >= 0)


def _have_nvcc():
    return shutil.which("make") is not None and (os.path.exists("/usr/local/cuda/bin/nvcc") or shutil.which("nvcc"))


@pytest.mark.skipif(not _have_nvcc(), reason="needs make + nvcc")
def test_library_builds_for_sm86_and_sm120a_and_holds_the_fp4_mma(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFFP4_LIB_DIR", str(tmp_path))
    so = P.build_library()
    dump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if os.path.exists(dump):
        elf = subprocess.run([dump, "-lelf", so], capture_output=True, text=True).stdout
        assert "sm_86" in elf and "sm_120a" in elf
        sass = subprocess.run([dump, "-sass", "-arch", "sm_120a", so], capture_output=True, text=True).stdout
        assert sass.count("OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X") >= 64  # 2 GEMMs x 4 m-tiles x 4 n-tiles x 2 k-halves
    P._LIB = None
    L = P.lib()
    assert int(L.formhp_pffp4_token_bytes(10)) == 10 * (H // 2 + H // 16)
    for rows_ub, n in ((20480, 32), (64, 1), (1, 1024)):
        nbytes = int(L.formhp_pffp4_ws_bytes(rows_ub, n))
        assert nbytes >= rows_ub * I * 4 + rows_ub * 8 + P.tiles_bound(rows_ub, n) * (I // 128) * 4608
        assert nbytes % 256 == 0
    # no card here: the engine refuses by name
    with pytest.raises(P.Pffp4Unavailable):
        P.Pffp4Engine("cpu")
    if not torch.cuda.is_available():
        assert int(L.formhp_pffp4_device_supported(0)) <= 0
    P._LIB = None


# ---------------------------------------------------------------------------------------------------------------------
# the cold stream hook
# ---------------------------------------------------------------------------------------------------------------------
class DenseFused:
    """A fused hook that computes the wave densely from the ring bytes (W4A16 reference) -- stands in for the kernel."""

    def __init__(self, refuse=False, raise_begin=False):
        self.ready = True
        self.refuse = refuse
        self.raise_begin = raise_begin
        self.calls = self.waves = 0
        self.fell_back = ""
        self.tails = None

    def begin_call(self, layer, h, experts, rows, sg_all, sd_all):
        if self.raise_begin:
            raise RuntimeError("boom")
        self.calls += 1
        self.tails = [(experts[r].sg, experts[r].su, experts[r].sd) for r in rows]

    def end_call(self):
        self.tails = None

    def fallback(self, why):
        self.ready = False
        self.fell_back = why

    def take_round(self):
        return ""

    def wave_from_ring(self, out, h, local, weights, w13b, w2b, wi, n, **kw):
        if self.refuse:
            return False
        for j in range(n):
            sg, su, sd = self.tails[wi + j]
            r = P.expert_ref_from_blocks(w13b[j], w2b[j], sg, su, sd)
            tok, ch = (local == j).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            x = h[tok].double()
            G, U = (x @ r.wg.T) * r.sg, (x @ r.wu.T) * r.su
            y = (((G * torch.sigmoid(G)) * U) * r.sd) @ r.wd.T
            out.index_add_(0, tok, (weights[tok, ch].double()[:, None] * y).float())
        self.waves += 1
        return True


def _stream(fused, n_rows=6, wave=4):
    calls = {"convert": 0}
    ex = experts(n_rows)

    def convert(w13, w2, sg, sd):
        calls["convert"] += 1
        return (w13.clone(), w2.clone(), sg.clone(), sd.clone())

    def tier_fn(mb, h, slots, w):  # the Marlin call's arithmetic on the converted wave (W4A16, s_up := s_gate)
        w13, w2, sg, sd = mb
        out = torch.zeros(h.shape[0], H, dtype=torch.float32)
        for j in range(w13.shape[0]):
            r = P.expert_ref_from_blocks(w13[j], w2[j], float(sg[j]), float(sg[j]), float(sd[j]))
            tok, ch = (slots == j).nonzero(as_tuple=True)
            if tok.numel():
                x = h[tok].double()
                G, U = (x @ r.wg.T) * r.sg, (x @ r.wu.T) * r.su
                y = (((G * torch.sigmoid(G)) * U) * r.sd) @ r.wd.T
                out.index_add_(0, tok, (w[tok, ch].double()[:, None] * y).float())
        return out

    cs = CS.GpuStreamColdWave({0: ex}, device="cpu", wave=wave, stream_all_min=1 << 30, convert=convert, tier_fn=tier_fn,
                              pin=False, copy_stream=False)
    cs.fused = fused
    return cs, calls, ex


def _cold_window(n_rows=6, T=9, seed=2):
    g = torch.Generator().manual_seed(seed)
    slots = torch.stack([torch.randperm(n_rows, generator=g)[:3] for _ in range(T)]).to(torch.int32)
    slots[::4, 1] = -1
    w = torch.rand((T, 3), generator=g)
    h = (torch.randn((T, H), generator=g) * 0.5).to(torch.bfloat16)
    return h, slots, w


def test_cold_stream_fused_wave_replaces_convert_and_marlin():
    h, slots, w = _cold_window()
    cs0, c0, ex = _stream(None)
    ref = cs0(0, h, slots, w)
    assert c0["convert"] == 2  # 6 routed rows, waves of 4
    fz = DenseFused()
    cs, c, _ = _stream(fz)
    got = cs(0, h, slots, w)
    assert c["convert"] == 0 and fz.waves == 2 and fz.calls == 1 and fz.tails is None
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4 * float(ref.abs().max()))


def test_cold_stream_refused_wave_and_raising_begin_fall_back_to_convert():
    h, slots, w = _cold_window()
    ref = _stream(None)[0](0, h, slots, w)
    fz = DenseFused(refuse=True)
    cs, c, _ = _stream(fz)
    torch.testing.assert_close(cs(0, h, slots, w), ref, rtol=1e-4, atol=1e-4 * float(ref.abs().max()))
    assert c["convert"] == 2
    fz = DenseFused(raise_begin=True)
    cs, c, _ = _stream(fz)
    torch.testing.assert_close(cs(0, h, slots, w), ref, rtol=1e-4, atol=1e-4 * float(ref.abs().max()))
    assert c["convert"] == 2 and not fz.ready and "begin_call at layer 0: RuntimeError: boom" in fz.fell_back


# ---------------------------------------------------------------------------------------------------------------------
# FusedColdWave over a torch engine: the round line, the sampled A/B, the fall-back
# ---------------------------------------------------------------------------------------------------------------------
class HostEvent:
    def __init__(self):
        self.t = None

    def record(self, *a):
        self.t = time.perf_counter()

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return (other.t - self.t) * 1000.0


class TorchEngine:
    """The engine's interface computed by the module's own W4A4 reference (the kernel's arithmetic) on CPU; writes the
    workspace views (row order = expert order, as the device grouping) so ``selftest`` can read them back."""

    def __init__(self, corrupt=0.0, scale=1.0):
        self.device = torch.device("cpu")
        self.corrupt = corrupt
        self.scale = scale
        self.h = None
        self.keep_ws = False
        self.last_ws = None

    def begin(self, h):
        self.h = h

    def end(self):
        self.h = None

    def ptrs_of(self, buf, n):
        return buf[:n]

    def wave(self, out, slots, weights, gp, dp, tails, n):
        gr = P.grouping_reference(slots, weights, n)
        Hrows = torch.zeros((max(1, gr["off"][-1]), I), dtype=torch.float32)
        x = self.h.to(torch.float32)
        for j in range(n):
            a, b = gr["off"][j], gr["off"][j + 1]
            if a == b:
                continue
            r = P.expert_ref_from_blocks(gp[j], dp[j], *[float(v) for v in tails[j, :3]])
            toks = torch.tensor(gr["ids"][a:b])
            res = P.expert_w4a4_reference(x[toks], r)
            hk = res["h"].float()
            if self.corrupt:
                hk = hk + self.corrupt * hk.abs().max()
            Hrows[a:b] = hk
            y = P.expert_w4a4_reference(x[toks], r, h_kernel=hk)["y"]
            out.index_add_(0, toks, (torch.tensor(gr["wts"][a:b]).double()[:, None] * y * self.scale).float())
        if self.keep_ws:
            self.last_ws = (gr, Hrows)

    def forward(self, h, gp, dp, tails, slots, weights, n=None):
        out = torch.zeros((h.shape[0], H), dtype=torch.float32)
        self.begin(h)
        self.wave(out, slots, weights, gp, dp, tails, int(gp.shape[0]) if n is None else n)
        self.end()
        return out

    def ws_views(self):
        gr, Hrows = self.last_ws
        return {"cnt": torch.tensor(gr["cnt"], dtype=torch.int32), "off": torch.tensor(gr["off"], dtype=torch.int32),
                "ids": torch.tensor(gr["ids"], dtype=torch.int32), "H": Hrows}


def _marlin_ref_pair():
    from flliper.srt import formhp_construct as fc

    def tier_fn(block, h, slots, w):
        return fc.ReferenceMarlinExperts(fc.MarlinArenas({0: block}))(0, h, slots, w)

    return CS.reference_ggml_gate_up_to_marlin, tier_fn


def test_fused_cold_wave_round_line_and_ab_pass_then_fail_switches_back():
    ex = [expert(10 * i + 1, su_scale=1.5) for i in range(4)]  # su != sg: the A/B must compare like for like
    w13 = torch.stack([e.gu for e in ex])
    w2 = torch.stack([e.down for e in ex])
    g = torch.Generator().manual_seed(9)
    h = (torch.randn((12, H), generator=g) * 0.6).to(torch.bfloat16)
    slots, w = P._routing(12, 4, 3, g)
    sg = torch.tensor([e.sg for e in ex])
    sd = torch.tensor([e.sd for e in ex])
    convert, tier_fn = _marlin_ref_pair()
    lines = []
    fz = P.FusedColdWave(TorchEngine(), emit=lines.append)
    fz.event = HostEvent
    out = torch.zeros((12, H))
    fz.begin_call(3, h, ex, list(range(4)), sg, sd)
    assert torch.equal(fz._tails[:, 1], torch.tensor([e.su for e in ex]))
    assert fz.wave_from_ring(out, h, slots, w, w13, w2, 0, 4, convert=convert, tier_fn=tier_fn, sg=sg, sd=sd)
    fz.end_call()
    line = fz.take_round()
    assert line.startswith("FORMHP-PFFP4 rank=0 round=1 tokens=12 fused_ms=") and "waves=1 experts=4" in line
    assert "ab=ok" in line and "ab_wave_experts=4" in line and "path=fused" in line
    rr = float(line.split("ab_rel_rms=")[1].split()[0])
    assert 0.02 < rr < P.DEFAULT_REL_RMS_MAX  # W4A4 vs the Marlin W4A16 reference on real geometry
    # an engine 3x off: the round's A/B fails and the card goes back to convert + Marlin, by name
    fz2 = P.FusedColdWave(TorchEngine(scale=3.0), emit=lines.append)
    fz2.event = HostEvent
    fz2.begin_call(3, h, ex, list(range(4)), sg, sd)
    assert fz2.wave_from_ring(torch.zeros((12, H)), h, slots, w, w13, w2, 0, 4, convert=convert, tier_fn=tier_fn, sg=sg,
                              sd=sd)
    fz2.end_call()
    line = fz2.take_round()
    assert "ab=FAIL" in line and not fz2.ready and "rel_rms=" in fz2.reason
    fz2.begin_call(4, h, ex, list(range(4)), sg, sd)
    assert not fz2.wave_from_ring(torch.zeros((12, H)), h, slots, w, w13, w2, 0, 4)
    assert fz.take_round() == ""  # nothing ran: no line


def test_selftest_end_to_end_over_the_emulated_engine_and_corruptions_fail():
    ex = experts(6)
    convert, tier_fn = _marlin_ref_pair()
    ok, why, nums = P.selftest(TorchEngine(), ex, convert=convert, tier_fn=tier_fn, tokens=24, timing_tokens=0)
    assert ok, (why, nums)
    assert nums["h_tol_use"] <= 1.0 and nums["out_tol_use"] <= 1.0 and nums["marlin_rel_rms"] < P.DEFAULT_REL_RMS_MAX
    ok, why, _ = P.selftest(TorchEngine(corrupt=1e-3), ex, convert=convert, tier_fn=tier_fn, tokens=24, timing_tokens=0)
    assert not ok and why.startswith("gate/up+SwiGLU differs")
    ok, why, _ = P.selftest(TorchEngine(scale=1.01), ex, convert=convert, tier_fn=tier_fn, tokens=24, timing_tokens=0)
    assert not ok and why.startswith("window output differs")


def test_attach_names_every_refusal_and_keeps_convert_marlin(monkeypatch):
    lines = []
    cs, _, _ = _stream(None)
    # desk/formhp-prefill-w4a16-1030: the serving default (5090 prefill w4a16) never attaches; the bench switch below does
    assert P.attach_pffp4(cs, emit=lines.append) is None and "5090 prefill = w4a16" in lines[-1]
    assert "tier call (w4a16/marlin" in lines[-1]
    assert P.cold_ring_state(cs.device) == ("convert", "5090 prefill = w4a16")
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")
    monkeypatch.setenv("FLLIPER_FORMHP_PFFP4", "0")
    assert P.attach_pffp4(cs, emit=lines.append) is None and "off (FLLIPER_FORMHP_PFFP4=0)" in lines[-1]
    assert "tier call (w4a16/marlin" in lines[-1]   # the converted waves take the arena's tier call, not w4a4
    assert P.cold_ring_state(cs.device) == ("convert", "FLLIPER_FORMHP_PFFP4=0")
    monkeypatch.setenv("FLLIPER_FORMHP_PFFP4", "1")
    assert P.attach_pffp4(cs, emit=lines.append) is None and "selftest=FAILED(not a CUDA card)" in lines[-1]
    cs.device = torch.device("cuda", 0)

    def refuse(*a, **kw):
        raise P.Pffp4Unavailable("card 0 (sm_86) has no FP4 block-scaled MMA code")

    assert P.attach_pffp4(cs, emit=lines.append, engine_factory=refuse) is None
    assert cs.fused is None
    assert P.cold_ring_state(torch.device("cuda", 0)) == ("convert", "selftest not passed")


def test_attach_passes_the_selftest_and_sets_the_hook(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")   # desk/formhp-prefill-w4a16-1030: the bench switch
    monkeypatch.setenv("FLLIPER_FORMHP_PFFP4", "1")
    lines = []
    cs, _, _ = _stream(None)
    cs.device = torch.device("cuda", 0)  # attach only for a card; the engine itself is the torch emulation here
    fz = P.attach_pffp4(cs, emit=lines.append, engine_factory=lambda dev, **kw: TorchEngine())
    assert fz is not None and cs.fused is fz and fz.ready
    assert lines[-1].startswith("FORMHP-PFFP4 selftest=PASSED h_tol_use=") and "marlin_rel_rms=" in lines[-1]
    assert P.cold_ring_state(torch.device("cuda", 0)) == ("pffp4", "")   # desk/formhp-prefill-w4a16-1030: the instrument's source
