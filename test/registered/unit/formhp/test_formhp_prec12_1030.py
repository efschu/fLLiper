# SPDX-License-Identifier: Apache-2.0
"""formhp-prec12-1030: W4A16 stays the default of every arena call; W4A4 / W4A8 are only MEASURED, behind an explicit switch.


Pinned here (CPU only):
  * the switch logic: default w4a16 on the 5090 arena, follow (= w4a16) on the 3080; no card x phase x row count runs W4A4 / W4A8
    without a switch; unknown value = hard error naming the switch; w4a4_cutlass refused on the 3080; Notaus wins; captured calls
    stay Marlin; a failed self-test falls back as before; boot self-test and ledger follow what will run;
  * the two measurement kernels' plumbing (compaction, waves, the unmapped-tail bound, scale / add / dtype contract) against a dense
    BF16-activation reference with CPU stand-ins for the GPU calls;
  * the numerics that are pure torch: the NVFP4 dequantisation (exact), the int4-g32 requantisation and its GPTQ packing, the
    GEMM2-scale calibration.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_exp_measure as M
from flliper.srt.layers.moe import formhp_exprec as xp
from flliper.srt.layers.quantization import nvfp4_expert_layouts as L
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ENV_ALL = list(xp.ENV.values()) + [xp.MASTER_ENV, xp.W16_KERNEL_ENV, xp.PF_FP4_ENV, xp.PF_WAVE_ENV, xp.ON_FAIL_ENV,
                                   xp.ARENA_5090_PREFILL_ENV, xp.ARENA_3080_PREFILL_ENV, "FLLIPER_FORMHP_EXP_MEASURE_WAVE",
                                   "FLLIPER_FORMHP_EXP_CUTLASS_IN2_HEADROOM"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in ENV_ALL:
        monkeypatch.delenv(n, raising=False)
    M._IN2.clear()
    yield
    M._IN2.clear()


class _H:
    """Stands for a CUDA hidden-state tensor: decide() reads only its device and row count."""

    def __init__(self, rows):
        self.device = torch.device("cuda", 0)
        self.shape = (rows, 2560)


@pytest.fixture
def card(monkeypatch):
    c = {"c": xp.CARD_5090, "cap": False}
    monkeypatch.setattr(xp, "card_of", lambda dev: c["c"])
    monkeypatch.setattr(xp, "_capturing", lambda: c["cap"])
    monkeypatch.setattr(xp, "_pffp4_engine", lambda dev: object())
    monkeypatch.setattr(xp, "_FAILED", {})
    return c


def _decide(rows, phase):
    with xp.phase_scope(phase):
        return xp.decide(_H(rows))


# ---------------------------------------------------------------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------------------------------------------------------------
def test_environ_defaults():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_EXP_PREFILL_5090_ARENA.get() == "w4a16"
    assert envs.FLLIPER_FORMHP_EXP_PREFILL_3080_ARENA.get() == ""
    assert envs.FLLIPER_FORMHP_EXP_MEASURE_WAVE.get() == 32
    assert envs.FLLIPER_FORMHP_EXP_CUTLASS_IN2_HEADROOM.get() == 4.0
    assert xp.effective_prefill(xp.CARD_5090) == (xp.W4A16, None)
    assert xp.effective_prefill(xp.CARD_3080) == (xp.W4A16, None)


def test_no_card_phase_or_size_runs_w4a4_or_w4a8_without_a_switch(card):
    for c in xp.CARDS:
        card["c"] = c
        for phase in xp.PHASES:
            for rows in (1, 8, 48, 64, 65, 512, 2048, 8192, 16384):
                assert _decide(rows, phase) is None, (c, phase, rows)   # None = Marlin W4A16, the unchanged call
    line = xp.summary_line()
    assert "5090.prefill.arena=w4a16" in line and "3080.prefill.arena=follow" in line


@pytest.mark.parametrize("value,want", [
    ("w4a4_cutlass", (xp.W4A4, "cutlass")), ("W4A4-CUTLASS", (xp.W4A4, "cutlass")),
    ("w4a8_marlin", (xp.W4A8, "marlin_w4a8")), ("w4a4", (xp.W4A4, "exprec")), ("w4a8", (xp.W4A8, "exprec")),
    ("w4a16", None), ("", None),
])
def test_5090_arena_values(card, monkeypatch, value, want):
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, value)
    d = _decide(8192, xp.PREFILL)
    assert (None if d is None else (d.arith, d.kernel)) == want
    assert _decide(8, xp.DECODE) is None   # decode never follows the arena switch


def test_follow_takes_the_prefill_switch(card, monkeypatch):
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "follow")
    assert _decide(8192, xp.PREFILL) is None   # desk/formhp-prefill-w4a16-1030: PREFILL_5090 default w4a16
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a4")
    assert (_decide(8192, xp.PREFILL).arith, _decide(8192, xp.PREFILL).kernel) == (xp.W4A4, "exprec")
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_5090", "w4a16")
    assert _decide(8192, xp.PREFILL) is None


def test_3080_arena(card, monkeypatch):
    card["c"] = xp.CARD_3080
    assert _decide(8192, xp.PREFILL) is None
    monkeypatch.setenv(xp.ARENA_3080_PREFILL_ENV, "w4a8_marlin")
    d = _decide(8192, xp.PREFILL)
    assert (d.card, d.arith, d.kernel) == (xp.CARD_3080, xp.W4A8, "marlin_w4a8")
    card["c"] = xp.CARD_5090
    assert _decide(8192, xp.PREFILL) is None   # separate per card: the 5090 keeps its own (w4a16)
    card["c"] = xp.CARD_3080
    monkeypatch.setenv(xp.ARENA_3080_PREFILL_ENV, "w4a4_cutlass")
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_EXP_PREFILL_3080_ARENA.*no FP4 tensor cores"):
        _decide(8192, xp.PREFILL)
    monkeypatch.setenv(xp.ARENA_3080_PREFILL_ENV, "")
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_PREFILL_3080", "w4a8")
    assert _decide(8192, xp.PREFILL).kernel == "exprec"   # "" follows the 3080 prefill switch


@pytest.mark.parametrize("bad", ["w4a2", "cutlass", "w4a8_int8", "marlin", "w4a16x"])
def test_unknown_value_is_a_hard_error(card, monkeypatch, bad):
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, bad)
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_EXP_PREFILL_5090_ARENA.*w4a4_cutlass.*w4a8_marlin"):
        _decide(8192, xp.PREFILL)


def test_notaus_wins_over_every_arena_value(card, monkeypatch):
    monkeypatch.setenv(xp.MASTER_ENV, "0")
    for v in ("w4a4_cutlass", "w4a8_marlin", "w4a4", "w4a8", "follow"):
        monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, v)
        monkeypatch.setenv(xp.ARENA_3080_PREFILL_ENV, v if v != "w4a4_cutlass" else "w4a8_marlin")
        for c in xp.CARDS:
            card["c"] = c
            assert _decide(8192, xp.PREFILL) is None
    assert xp.ledger_mib(xp.CARD_5090) == {} and xp.ledger_mib(xp.CARD_3080) == {}
    assert "5090.prefill.arena=off" in xp.summary_line()


def test_captured_and_failed_calls_stay_marlin(card, monkeypatch):
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "w4a4_cutlass")
    card["cap"] = True
    assert _decide(8192, xp.PREFILL) is None
    card["cap"] = False
    assert _decide(8192, xp.PREFILL).kernel == "cutlass"
    monkeypatch.setattr(xp, "_FAILED", {(0, xp.PREFILL): "selftest"})
    assert _decide(8192, xp.PREFILL) is None


def test_pffp4_only_with_the_chain(card, monkeypatch):
    monkeypatch.setenv(xp.PF_FP4_ENV, "1")
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "w4a4_cutlass")
    assert _decide(8192, xp.PREFILL).kernel == "cutlass"   # never PFFP4 behind the measurement kernel
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "w4a4")
    assert _decide(8192, xp.PREFILL).kernel == "pffp4"


def test_ledger_books_the_measurement_wave_only_when_switched(monkeypatch):
    assert xp.ledger_mib(xp.CARD_5090) == {} and xp.ledger_mib(xp.CARD_3080) == {}
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "w4a4_cutlass")
    monkeypatch.setenv(xp.ARENA_3080_PREFILL_ENV, "w4a8_marlin")
    host, peer = xp.ledger_mib(xp.CARD_5090), xp.ledger_mib(xp.CARD_3080)
    assert set(host) == {"cutlass measurement wave"} and set(peer) == {"marlin_w4a8 measurement wave"}
    native = (2 * 640 * 2560 + 2560 * 640) // 2 + (2 * 640 * 2560 + 2560 * 640) // 16
    assert host["cutlass measurement wave"] == pytest.approx(32 * native / 2**20)
    assert peer["marlin_w4a8 measurement wave"] > host["cutlass measurement wave"]
    monkeypatch.setenv(xp.PF_FP4_ENV, "1")
    assert "pffp4 ggml scratch wave" not in xp.ledger_mib(xp.CARD_5090)


# ---------------------------------------------------------------------------------------------------------------------------------
# masked_moe and attach_card
# ---------------------------------------------------------------------------------------------------------------------------------
def test_masked_moe_dispatches_to_the_measurement_call(monkeypatch):
    seen = {}

    def fake_tier(h, block, slots, w, kernel, bound=None, wave=None):
        seen.update(kernel=kernel, bound=bound)
        return torch.ones(int(h.shape[0]), 4, dtype=torch.float32)

    monkeypatch.setattr(M, "tier_call", fake_tier)
    monkeypatch.setattr(xp, "mapped_slots", lambda block: 3)
    h = torch.zeros(5, 4, dtype=torch.bfloat16)
    out = xp.masked_moe(h, object(), torch.zeros(5, 2, dtype=torch.int32), torch.ones(5, 2),
                        xp.Decision("5090", "prefill", "w4a4", "cutlass"), routed_scaling_factor=2.0,
                        add=lambda: torch.full((5, 4), 0.5), out_fp32=True)
    assert seen == {"kernel": "cutlass", "bound": 3}
    assert out.dtype == torch.float32 and torch.equal(out, torch.full((5, 4), 2.5))
    out = xp.masked_moe(h, object(), torch.zeros(5, 2, dtype=torch.int32), torch.ones(5, 2),
                        xp.Decision("3080", "prefill", "w4a8", "marlin_w4a8"), inplace=True)
    assert out is h and torch.equal(h, torch.ones(5, 4, dtype=torch.bfloat16)) and seen["kernel"] == "marlin_w4a8"


class _Arenas:
    blocks = {0: object()}


def test_attach_card_tests_only_what_will_run(monkeypatch):
    said = []
    monkeypatch.setattr(xp, "card_of", lambda dev: xp.CARD_5090)
    monkeypatch.setattr(xp, "lib", lambda: (_ for _ in ()).throw(AssertionError("exprec library built for a w4a16 card")))
    res = xp.attach_card(_Arenas(), "cuda:0", "host", emit=said.append)
    assert res == {"decode": "w4a16", "prefill": "w4a16"}
    assert any("phase=prefill arith=w4a16 kernel=marlin" in s for s in said)
    calls = []
    monkeypatch.setattr(xp, "selftest_measure", lambda b, d, k: calls.append(k) or (True, "ok", {"marlin_rel_rms": 0.1}))
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "w4a4_cutlass")
    res = xp.attach_card(_Arenas(), "cuda:0", "host", emit=said.append)
    assert res["prefill"] == "w4a4" and calls == ["cutlass"]
    assert any("kernel=cutlass selftest=PASSED marlin_rel_rms=0.1" in s for s in said)


def test_attach_card_measurement_failure_stops_or_falls_back(monkeypatch):
    monkeypatch.setattr(xp, "card_of", lambda dev: xp.CARD_3080)
    monkeypatch.setattr(xp, "_FAILED", {})
    monkeypatch.setattr(xp, "selftest_measure", lambda b, d, k: (False, "vs Marlin W4A16 rel_rms 0.9 > 0.35", {}))
    monkeypatch.setenv(xp.ARENA_3080_PREFILL_ENV, "w4a8_marlin")
    with pytest.raises(xp.ExprecSelftestFailed, match="card=3080 phase=prefill arith=w4a8"):
        xp.attach_card(_Arenas(), "cuda:0", "peer", emit=lambda s: None)
    monkeypatch.setenv(xp.ON_FAIL_ENV, "w4a16")
    res = xp.attach_card(_Arenas(), "cuda:0", "peer", emit=lambda s: None)
    assert res["prefill"] == "w4a16" and (0, xp.PREFILL) in xp._FAILED


# ---------------------------------------------------------------------------------------------------------------------------------
# numerics (pure torch)
# ---------------------------------------------------------------------------------------------------------------------------------
H, I, E = 128, 64, 6
LUT = torch.tensor(M._E2M1)


def _ckpt(seed=7):
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8)
    s13 = (torch.rand(E, 2 * I, H // 16, generator=g) * 2 + 0.05).to(torch.float8_e4m3fn)
    s2 = (torch.rand(E, H, I // 16, generator=g) * 2 + 0.05).to(torch.float8_e4m3fn)
    gs13 = torch.rand(E, generator=g) * 0.01 + 0.002
    gs2 = torch.rand(E, generator=g) * 0.01 + 0.002
    return w13, w2, s13, s2, gs13, gs2


def _direct(w, s, gs):
    lo, hi = LUT[(w & 15).long()], LUT[(w >> 4).long()]
    v = torch.stack((lo, hi), -1).reshape(w.shape[0], w.shape[1], -1)
    return v * s.float().repeat_interleave(16, dim=2) * gs.reshape(-1, 1, 1)


def test_dequant_native_is_exact_and_gate_up_ordered():
    w13, w2, s13, s2, gs13, gs2 = _ckpt()
    nb = L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)
    d13, d2 = M.dequant_native(nb)
    assert torch.equal(d13, _direct(w13, s13, gs13))   # checkpoint rows are [gate, up]; native stores [up, gate]
    assert torch.equal(d2, _direct(w2, s2, gs2))
    s13_, s2_ = M.dequant_native(nb, [4, 1])
    assert torch.equal(s13_, d13[[4, 1]]) and torch.equal(s2_, d2[[4, 1]])


def test_int4_g32_requant_and_gptq_pack():
    g = torch.Generator().manual_seed(3)
    w = torch.randn(2, 96, 128, generator=g) * 0.02                       # [n, N, K]
    q, s, deq = M.quantize_int4_g32(w)
    assert q.shape == (2, 128, 96) and s.shape == (2, 4, 96) and int(q.max()) <= 15
    step = s.repeat_interleave(32, dim=1).transpose(1, 2)                  # [n, N, K]
    assert bool(((deq - w).abs() <= step * 0.5 + 1e-7).all())               # round-to-nearest within the grid
    packed = M.gptq_pack(q)
    assert packed.dtype == torch.int32 and packed.shape == (2, 16, 96)
    for e in range(2):                                                     # the test-suite's numpy GPTQ packing (pack along K)
        qq = q[e].numpy().astype(np.uint32)
        ref = np.zeros((16, 96), dtype=np.uint32)
        for i in range(8):
            ref |= qq[i::8, :] << (4 * i)
        assert np.array_equal(packed[e].numpy(), ref.astype(np.int32))
    with pytest.raises(M.MeasureUnavailable):
        M.quantize_int4_g32(torch.zeros(1, 4, 48))


def test_requant_w4a8_shapes_and_weight_error():
    w13, w2, s13, s2, gs13, gs2 = _ckpt(11)
    nb = L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)

    def repack(packed, k, n, bits):    # shape-only stand-in for gptq_marlin_moe_repack_w4a8 (int32 [E, K/16, N*2])
        assert packed.shape[1:] == (k // 8, n) and bits == 4
        return torch.zeros(packed.shape[0], k // 16, n * 2, dtype=torch.int32)

    blk, info = M.requant_w4a8(nb, repack=repack, chunk=4, with_error=True)
    assert blk.num_experts == E and blk.w1.shape == (E, H // 16, 2 * I * 2) and blk.w2.shape == (E, I // 16, H * 2)
    assert blk.s1.shape == (E, H // 32, 2 * I) and blk.s2.shape == (E, I // 32, H) and blk.s1.dtype == torch.bfloat16
    assert float(blk.f1) > 0 and float(blk.f2) > 0
    assert 0.0 < info["weight_rel_rms"] < 0.25   # uniform random e2m1 codes: the worst case for an int4 grid


def test_compact_waves_and_the_unmapped_bound():
    slots = torch.tensor([[0, 5, -1], [2, 0, 7], [-1, -1, -1]], dtype=torch.int32)
    w = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    lk = M.compact(slots, w, bound=6)
    assert lk.tok.tolist() == [0, 0, 1, 1] and lk.slot.tolist() == [0, 5, 2, 0] and lk.used == [0, 2, 5]
    assert lk.weight.tolist() == [0.0, 1.0, 3.0, 4.0]   # slot 7 is behind the bound: dropped
    assert M.waves([0, 2, 5, 9, 11], 2) == [[0, 2], [5, 9], [11]]


def _arena_and_ref(seed=5):
    w13, w2, s13, s2, gs13, gs2 = _ckpt(seed)
    w13 = w13 & 0xBB   # sign + magnitude codes <= 3 (values up to 1.5): well scaled for the bf16 reference
    w2 = w2 & 0xBB
    nb = L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)
    mb = L.native_to_marlin(nb)
    return nb, mb


def _sub(nb, wave):
    ix = torch.as_tensor(list(wave), dtype=torch.long)
    return L.NativeExpertBlock(*(t.index_select(0, ix) for t in (nb.w13, nb.w2, nb.s13, nb.s2, nb.gs13, nb.gs2)))


def _rows_ref(rows, nb, ids, w):
    d13, d2 = M.dequant_native(nb)
    out = torch.zeros(int(rows.shape[0]), int(nb.hidden))
    for j in range(int(rows.shape[0])):
        e = int(ids.reshape(-1)[j])
        out[j] = float(w.reshape(-1)[j]) * M.expert_bf16_ref(rows[j:j + 1], d13[e], d2[e])[0]
    return out


@pytest.mark.parametrize("kernel", ["cutlass", "marlin_w4a8"])
def test_tier_call_waves_equal_the_dense_reference(monkeypatch, kernel):
    nb, mb = _arena_and_ref()
    monkeypatch.setattr(M, "native_wave", lambda block, wave: _sub(nb, wave))
    seen_waves = []
    if kernel == "cutlass":
        def fake_cutlass(rows, sub, ids, w, in13, in2):
            seen_waves.append(int(sub.num_experts))
            assert float(in13) > 0 and float(in2) > 0
            return _rows_ref(rows, sub, ids, w).to(torch.bfloat16)
        monkeypatch.setattr(M, "cutlass_call", fake_cutlass)
    else:
        monkeypatch.setattr(M, "requant_w4a8", lambda sub, **kw: (sub, {}))
        def fake_marlin(rows, sub, ids, w):
            seen_waves.append(int(sub.num_experts))
            return _rows_ref(rows, sub, ids, w).to(torch.bfloat16)
        monkeypatch.setattr(M, "marlin_w4a8_call", fake_marlin)
    g = torch.Generator().manual_seed(1)
    T, k = 12, 3
    x = (torch.randn(T, H, generator=g)).to(torch.bfloat16)
    slots = torch.randint(-1, E, (T, k), generator=g, dtype=torch.int32)
    slots[0] = torch.tensor([5, 4, 3], dtype=torch.int32)                  # slot 5 lives behind the bound below
    w = torch.rand(T, k, generator=g)
    y = M.tier_call(x, mb, slots, w, kernel, bound=5, wave=2)
    d13, d2 = M.dequant_native(nb)
    ref = torch.zeros(T, H)
    for t in range(T):
        for j in range(k):
            e = int(slots[t, j])
            if 0 <= e < 5:
                ref[t] += float(w[t, j]) * M.expert_bf16_ref(x[t:t + 1], d13[e], d2[e])[0]
    assert y.dtype == torch.float32 and torch.allclose(y, ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))
    assert seen_waves and max(seen_waves) <= 2 and sum(seen_waves) == len({int(s) for s in slots.reshape(-1) if 0 <= s < 5})


def test_tier_call_with_no_live_lookup_returns_zeros(monkeypatch):
    nb, mb = _arena_and_ref()
    monkeypatch.setattr(M, "native_wave", lambda *a: (_ for _ in ()).throw(AssertionError("converted without a lookup")))
    y = M.tier_call(torch.ones(3, H, dtype=torch.bfloat16), mb, torch.full((3, 2), -1, dtype=torch.int32), torch.ones(3, 2),
                    "cutlass")
    assert torch.equal(y, torch.zeros(3, H))
    with pytest.raises(ValueError):
        M.tier_call(torch.ones(3, H, dtype=torch.bfloat16), mb, torch.zeros(3, 2, dtype=torch.int32), torch.ones(3, 2), "exprec")


def test_calibrate_in2_is_the_sample_amax_with_headroom(monkeypatch):
    nb, _ = _arena_and_ref()
    g = torch.Generator().manual_seed(2)
    x = torch.randn(10, H, generator=g).to(torch.bfloat16)
    ids = torch.tensor([0, 1, 1, 2, 3, 0, 4, 5, 2, 1])
    d13, _ = M.dequant_native(nb)
    amax = 0.0
    for j in range(10):
        gu = x[j:j + 1].float() @ d13[int(ids[j])].t()
        amax = max(amax, float((torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]).abs().max()))
    assert float(M.calibrate_in2(nb, x, ids, headroom=1.0)) == pytest.approx(amax / 2688.0, rel=1e-5)
    monkeypatch.setenv("FLLIPER_FORMHP_EXP_CUTLASS_IN2_HEADROOM", "4")
    assert float(M.calibrate_in2(nb, x, ids)) == pytest.approx(4 * amax / 2688.0, rel=1e-5)
    assert float(M.in13_dynamic(x)) == pytest.approx(float(x.float().abs().max()) / 2688.0)


def test_parse_arena_is_pure():
    assert M.parse_arena("follow", "5090", "X") is None
    assert M.parse_arena(" W4A8_Marlin ", "3080", "X") == ("w4a8", "marlin_w4a8")
    with pytest.raises(ValueError, match="X='w4a4_cutlass'.*3080"):
        M.parse_arena("w4a4_cutlass", "3080", "X")
