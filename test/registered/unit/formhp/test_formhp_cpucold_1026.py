# SPDX-License-Identifier: Apache-2.0
"""formhp-cpucold-1026: the CPU cold tier off the critical path.

Pinned here:
  * the eager engine's DIRECT path (one C call per layer request, ``formhp_tier_run_refs``) equals the Python loop to fp32
    summation order and the GPU-visible door's adapter (``formhp_door_tier_fn``) BIT FOR BIT (same C body);
  * it reads the arena at call time (an in-place swap write of bytes + scales is seen), refuses a bad row by name, and
    leaves non-bf16 inputs to the Python loop;
  * ``ColdWavePrefill`` over the CPU engine runs ONE engine request per layer (``runs_on_cpu``), a foreign executor keeps
    the per-wave calls;
  * ``FormhpHostRuntime``: an overflow decode window stays on the door when the wave executor is the CPU itself (results
    unchanged, the wave hook is not called), a non-CPU wave executor still takes it, and the A/B env restores the old route.
CPU only, one file, plain pytest (never -n). Synthetic experts, no checkpoint.
"""

from __future__ import annotations

import ctypes
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I, E, K = 512, 128, 12, 6


def proj(n, kk, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021 * (1 + seed % 3))


def expert(seed):
    return k.expert_from_native_projections(proj(I, H, seed), proj(I, H, seed + 1), proj(H, I, seed + 2))


@pytest.fixture(scope="module")
def pool():
    ccd = T.detect_ccds()[0]
    with T.CpuTier(ccds=[ccd], threads_per_ccd=2) as t:
        yield t


def request(seed, n=4, cold=5):
    """A door-shaped request: x bf16 [n,H], rows int32 [n,K] (-1 = not cold, distinct per row), w fp32 [n,K]."""
    g = torch.Generator().manual_seed(seed)
    rows = torch.full((n, K), -1, dtype=torch.int32)
    pick = torch.randperm(E, generator=g)[:cold]
    for t in range(n):
        for j, e in enumerate(torch.randperm(cold, generator=g)[: 1 + (t + seed) % 3].tolist()):
            rows[t, j * 2] = int(pick[e])
    w = torch.rand(n, K, generator=g)
    x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
    return x, rows, w


def engine(pool, direct=True, arena=None):
    return fc.Avx2CpuEngine({0: arena if arena is not None else [expert(10 * i) for i in range(E)]}, pool=pool,
                            direct=direct)


def bits(t):
    return t.contiguous().view(torch.int32)


def test_direct_equals_python_loop_and_the_door_adapter_bit_for_bit(pool):
    from flliper.srt.layers.moe import formhp_door_runtime as R

    eng = engine(pool)
    L = k.lib()
    h = L.formhp_tier_adapter_create(pool.group_handle, 1, E)
    try:
        for r, e in enumerate(eng.arenas[0]):
            ref = k.ExpertRef(e.gu.data_ptr(), e.down.data_ptr(), e.sg, e.su, e.sd, e.n_embd, e.n_ff)
            assert L.formhp_tier_adapter_register(h, 0, r, ctypes.byref(ref)) == 0
        fn = R.TIER_FN(int(ctypes.cast(L.formhp_door_tier_fn, ctypes.c_void_p).value))
        for seed in range(6):
            x, rows, w = request(seed, n=1 + seed % 4)
            got = eng(0, x, rows, w)
            assert eng.direct_calls == seed + 1
            py = eng._python(0, x, rows, w)
            torch.testing.assert_close(got, py, rtol=1e-5, atol=1e-6)
            out = torch.empty_like(got)
            call = R.TierCall(seed + 1, 0, x.shape[0], x.data_ptr(), rows.data_ptr(), w.contiguous().data_ptr(),
                              out.data_ptr(), R.Geom(x.shape[0], H, K, 0))
            assert fn(h, ctypes.byref(call)) == 0
            assert torch.equal(bits(got), bits(out)), "the eager engine and the door adapter must run the same C body"
        st = eng.stats()
        assert st["calls"] == 6 and st["errors"] == 0 and st["unique_experts"] > 0
    finally:
        L.formhp_tier_adapter_destroy(h)


def test_direct_reads_the_arena_at_call_time_an_in_place_swap_is_seen(pool):
    arena = [expert(10 * i) for i in range(E)]
    eng = engine(pool, arena=arena)
    x, rows, w = request(3)
    before = eng(0, x, rows, w)
    r = int(rows[rows >= 0][0])
    new = expert(999)
    eng.arenas[0][r].gu.copy_(new.gu)
    eng.arenas[0][r].down.copy_(new.down)
    eng.arenas[0][r].sg, eng.arenas[0][r].su, eng.arenas[0][r].sd = new.sg, new.su, new.sd
    after = eng(0, x, rows, w)
    assert not torch.equal(before, after)
    torch.testing.assert_close(after, eng._python(0, x, rows, w), rtol=1e-5, atol=1e-6)


def test_direct_refuses_a_row_outside_the_arena_by_name(pool):
    eng = engine(pool)
    x, rows, w = request(1)
    rows[0, 0] = E + 3
    with pytest.raises(fc.FormhpConstructError, match="outside layer 0"):
        eng(0, x, rows, w)


def test_empty_request_and_non_bf16_inputs(pool):
    eng = engine(pool)
    x, rows, w = request(2)
    z = eng(0, x, torch.full_like(rows, -1), w)
    assert z.shape == (x.shape[0], H) and not bool(z.any())
    n = eng.direct_calls
    xf = x.float()
    got = eng(0, xf, rows, w)  # fp32 activations: the Python loop (its q8 input is the fp32 value)
    assert eng.direct_calls == n
    torch.testing.assert_close(got, eng._python(0, xf, rows, w))


def test_cold_wave_over_the_cpu_engine_is_one_request(pool):
    eng = engine(pool)
    calls = []
    orig = eng.__call__

    class Counting:
        def __call__(self, *a):
            calls.append(a[0])
            return orig(*a)

    ex = fc.CpuWaveExecutor(Counting())
    cw = fc.ColdWavePrefill(ex)
    assert cw.runs_on_cpu
    x, rows, w = request(4, n=6, cold=8)
    got = cw(0, x, rows, w)
    assert len(calls) == 1 and cw.stats["waves"] >= 1
    torch.testing.assert_close(got, eng._python(0, x, rows, w), rtol=1e-5, atol=1e-6)

    foreign = []

    def metal(layer, wave_rows, x, rows, w):
        foreign.append(tuple(wave_rows))
        return torch.zeros(x.shape[0], x.shape[1])

    cw2 = fc.ColdWavePrefill(metal)
    assert not cw2.runs_on_cpu
    cw2(0, x, rows, w)
    assert sum(len(t) for t in foreign) == len(set(rows[rows >= 0].tolist()))  # every cold expert in exactly one wave


# ---------------------------------------------------------------------------------------------------------------
# FormhpHostRuntime: the overflow route (WP11 rig: host + two peer threads + the CPU door poller on the fake fabric)
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rig_factory():
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def _cpu_wave(rig):
    rig.host.cold_wave.runs_on_cpu = True  # the rig's wave hook stands for the CPU engine


def test_overflow_stays_on_the_door_when_the_wave_executor_is_the_cpu(rig_factory):
    import test_formhp_worker_forward_wp11 as wp11
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.formhp_instruments import parse_round_line

    rig = rig_factory(overflow_threshold=0)
    _cpu_wave(rig)
    assert rig.host.overflow_stays_on_door
    with fw.CollectiveTrace(forbid=True).active():
        rig.forward(3)  # checks every layer against the dense reference
    rig.close()
    line = parse_round_line(rig.collector.lines[0])
    assert line["overflow"] >= 1  # still counted
    assert rig.cold_calls == 0  # the synchronous wave was not used
    assert rig.poller.served == wp11.L and rig.host.overflow_events == line["overflow"]


def test_a_non_cpu_wave_executor_still_takes_overflow_and_the_env_restores_the_old_route(rig_factory, monkeypatch):
    rig = rig_factory(overflow_threshold=0)  # plain hook: not marked as the CPU engine
    rig.forward(3)
    rig.close()
    assert rig.cold_calls >= 1

    monkeypatch.setenv("FLLIPER_FORMHP_OVERFLOW_STAYS_ON_DOOR", "0")
    rig2 = rig_factory(overflow_threshold=0)
    _cpu_wave(rig2)
    assert not rig2.host.overflow_stays_on_door
    rig2.forward(3)
    rig2.close()
    assert rig2.cold_calls >= 1
