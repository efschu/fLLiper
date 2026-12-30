"""nemochonk-1220 (k38): ``models.mistral_large_5.monotone_chunk_cumsum`` as ONE Triton kernel, bit for bit the torch form
(``monotone_chunk_cumsum_torch``: a float64 ``cumsum`` along the steps -- on the card ``tensor_kernel_scan_outer_dim``, one thread a head,
1.76 ms a call at 12 288 steps, 32 calls a 4k chunk = 56 ms, profile 20.12. -- plus a ``cummax`` and the gathers).

The kernel keeps the float64 order of that cumsum (a sequential sum a head from +0.0), so the output is the same float32 bits, not only
close: GDP-shaped sequences (one decaying step and two zero steps a token), decays on every step with some heads at 0, six decades of
magnitude (float64 rounds there: only the same order gives the same bits), -0.0, lengths around the chunk, strided input. Mutant: the
chunk-local float32 sum (fla's ``chunk_local_cumsum`` form) -- other bits. The card time (the "us" mutant) is a device test below:
skipped without a card, run in a device window. CPU: the Triton interpreter."""
import os
import sys

import pytest
import torch

from flliper.srt.models import mistral_large_5 as M
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(scope="module", autouse=True)
def _triton_interpreter():
    if torch.cuda.is_available():
        yield
        return
    from flliper.test.triton_interpret import interpreted_kernels

    with interpreted_kernels():
        yield


def _gdp_shaped(tokens, heads, r=3, seed=0):
    """What ``gdp_expand`` hands the cumsum: per token r steps, the decay on the FIRST, 0 on the other r - 1 (every head)."""
    g = torch.Generator().manual_seed(seed)
    dec = -torch.nn.functional.softplus(torch.randn(tokens, heads, generator=g)) * torch.rand(tokens, heads, generator=g).exp()
    out = torch.zeros(tokens, r, heads)
    out[:, 0] = dec
    return out.reshape(tokens * r, heads)


def _wide(n, heads, seed=1):
    """Decays over six decades on every step, some heads exactly 0 at a step, some -0.0: float64 rounds, the order decides the bits."""
    g = torch.Generator().manual_seed(seed)
    x = -torch.rand(n, heads, generator=g) * 10.0 ** torch.randint(-30, 3, (n, heads), generator=g).float()
    x[torch.rand(n, heads, generator=g) < 0.2] = 0.0
    x[torch.rand(n, heads, generator=g) < 0.05] = -0.0
    x[torch.rand(n, generator=g) < 0.3] = 0.0                                  # whole steps without a decay
    return x


def _bits(t):
    return t.contiguous().view(torch.int32)


def _kernel(g):
    assert M._mono_on_kernel(g), "the kernel path must run here (CUDA or the interpreter)"
    return M.monotone_chunk_cumsum(g)


@pytest.mark.parametrize("tokens,heads", [(1, 24), (21, 24), (22, 24), (700, 24), (43, 5), (100, 1), (90, 32)])
def test_gdp_shaped_sequences_are_bit_identical(tokens, heads):
    g = _gdp_shaped(tokens, heads, seed=tokens + heads)
    got, ref = _kernel(g), M.monotone_chunk_cumsum_torch(g)
    assert got.dtype == torch.float32 and got.shape == ref.shape
    assert torch.equal(_bits(got), _bits(ref))
    # the property the function exists for: a step without decay holds its predecessor's number inside a chunk
    zero = (g == 0).all(dim=-1)
    s = torch.arange(g.shape[0])
    inner = zero & (s % 64 != 0)
    assert torch.equal(_bits(got[inner]), _bits(got[s[inner] - 1]))


@pytest.mark.parametrize("n,heads", [(1, 3), (63, 24), (64, 24), (65, 24), (130, 7), (1000, 24)])
def test_wide_magnitudes_and_zero_steps_are_bit_identical(n, heads):
    g = _wide(n, heads, seed=n * 31 + heads)
    assert torch.equal(_bits(_kernel(g)), _bits(M.monotone_chunk_cumsum_torch(g)))


def test_a_strided_input_is_read_by_its_strides():
    g = _wide(200, 24, seed=5)
    view = g.t().contiguous().t()                                              # the same values, column-major
    assert view.stride() != g.stride()
    assert torch.equal(_bits(_kernel(view)), _bits(M.monotone_chunk_cumsum_torch(g)))


def test_mutant_the_chunk_local_float32_sum_is_other_bits():
    """fla's ``chunk_local_cumsum`` form -- a float32 prefix inside each chunk: the values agree to float32 rounding, the bits do not."""
    g = _wide(1000, 24, seed=9)
    got = _kernel(g)
    pad = (-g.shape[0]) % 64
    gp = torch.cat([g, torch.zeros(pad, g.shape[1])]).reshape(-1, 64, g.shape[1])
    mutant = torch.cumsum(gp, dim=1).reshape(-1, g.shape[1])[: g.shape[0]]
    # close in value (the float64 prefix minus its chunk base loses what is below its ulp; the chunk-local sum keeps it) ...
    assert torch.allclose(mutant, got, rtol=1e-3, atol=1e-9 * float(got.abs().max()))
    assert not torch.equal(_bits(mutant), _bits(got))                         # ... but not the same bits


def test_the_switch_falls_back_to_the_torch_form(monkeypatch):
    g = _gdp_shaped(30, 24)
    monkeypatch.setattr(M, "MONO_CUMSUM_KERNEL", False)
    assert not M._mono_on_kernel(g)
    assert torch.equal(_bits(M.monotone_chunk_cumsum(g)), _bits(M.monotone_chunk_cumsum_torch(g)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device test: the card time of the kernel against the torch form (a device window)")
def test_device_us_the_kernel_against_the_torch_form():
    g = _gdp_shaped(4096, 24).cuda()
    for f in (M.monotone_chunk_cumsum, M.monotone_chunk_cumsum_torch):
        f(g)
    torch.cuda.synchronize()

    def us(f, reps=20):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            f(g)
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000.0 / reps

    new, old = us(M.monotone_chunk_cumsum), us(M.monotone_chunk_cumsum_torch)
    print(f"monotone_chunk_cumsum 12288 x 24: kernel {new:.0f} us, torch {old:.0f} us", file=sys.stderr)
    assert torch.equal(_bits(M.monotone_chunk_cumsum(g)), _bits(M.monotone_chunk_cumsum_torch(g)))
    assert new * 3 < old, (new, old)                                           # mutant: the torch form (1.76 ms on the 5090)
