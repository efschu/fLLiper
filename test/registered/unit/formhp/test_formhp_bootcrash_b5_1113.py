# SPDX-License-Identifier: Apache-2.0
"""formhp-bootcrash-b5-1113 (BC1B5): the four 'Scheduler hit an exception' boots of 13.11. against formb-BASIS-5 0952ba6f47.

Boot b77afce948_1113_115339 (TP0): ``formhp_construct.py:2102 ref = refs[r]`` -> ``IndexError: invalid index`` in the CPU engine's
direct path, one second after 47 ``FORMHP-KVELASTIC CPU-ROWS-GROW`` lines. The ExpertRef table of a layer was sized once at __init__; the
arena it mirrors grows in place (append_reserve_rows_layer) and may get a new layer. The engine's table follows the arena now.

The other three boots (09:31 / 10:04 / 10:32) died in the V100 rank-world-member line (desk/formhp-v1c-sched-1113), whose code is not in BASIS-5
(9ac53f5644 is not an ancestor of 0952ba6f47): not reachable here, their fixes (bd03c494c4, 97f9e5a032, e91d51f7d9) and tests stay on that line.

CPU only, plain pytest (never -n). Synthetic experts, no checkpoint.
"""

from __future__ import annotations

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

H, I, E, K = 512, 128, 6, 4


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


def request_on(rows_wanted, n=4, seed=1):
    """A door-shaped request whose cold rows are exactly ``rows_wanted`` (distinct per token slot)."""
    g = torch.Generator().manual_seed(seed)
    rows = torch.full((n, K), -1, dtype=torch.int32)
    for j, r in enumerate(rows_wanted):
        rows[j % n, j // n] = int(r)
    w = torch.rand(n, K, generator=g)
    x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
    return x, rows, w


def test_direct_follows_an_arena_that_grew_in_place_after_the_engine_was_built(pool):
    """The crash: rows appended to a layer's list (CPU-ROWS-GROW) are valid rows (< len(arena)) but beyond the table of __init__."""
    eng = fc.Avx2CpuEngine({0: [expert(10 * i) for i in range(E)]}, pool=pool, direct=True)
    for i in range(3):  # what append_reserve_rows_layer does: in place, behind the existing rows
        eng.arenas[0].append(expert(500 + 10 * i))
    x, rows, w = request_on([1, E, E + 1, E + 2])
    got = eng(0, x, rows, w)
    torch.testing.assert_close(got, eng._python(0, x, rows, w), rtol=1e-5, atol=1e-6)
    assert eng.direct_calls == 1, "the direct path served it (no silent fall back to the Python loop)"
    assert eng.stats()["errors"] == 0


def test_direct_follows_a_layer_whose_arena_started_empty(pool):
    """An empty layer keeps the caller's own list object (``place and v`` is false) and its table has ONE entry; the first growth by two rows broke row 1."""
    src = []
    eng = fc.Avx2CpuEngine({0: [expert(10 * i) for i in range(E)], 1: src}, pool=pool, direct=True)
    assert eng.arenas[1] is src
    src.extend([expert(700), expert(710), expert(720)])
    x, rows, w = request_on([0, 1, 2])
    got = eng(1, x, rows, w)
    torch.testing.assert_close(got, eng._python(1, x, rows, w), rtol=1e-5, atol=1e-6)


def test_direct_follows_a_layer_added_to_the_dict_after_the_engine_was_built(pool):
    """``cpu_arenas.setdefault(l, [])`` in append_reserve_rows_layer creates a layer the engine never had a table for (KeyError at ``self._refs[layer]``)."""
    eng = fc.Avx2CpuEngine({0: [expert(10 * i) for i in range(E)]}, pool=pool, direct=True)
    eng.arenas[1] = [expert(800 + 10 * i) for i in range(3)]
    x, rows, w = request_on([0, 2])
    got = eng(1, x, rows, w)
    torch.testing.assert_close(got, eng._python(1, x, rows, w), rtol=1e-5, atol=1e-6)


def test_the_table_is_never_shorter_than_the_length_handed_to_the_c_call(pool, monkeypatch):
    """The C entry takes ``len(arena)`` as the table length: a table below it is an out-of-bounds read, not only an IndexError."""
    eng = fc.Avx2CpuEngine({0: [expert(10 * i) for i in range(E)]}, pool=pool, direct=True)
    eng.arenas[0].extend([expert(900), expert(910)])
    seen = {}
    real = k.lib().formhp_tier_run_refs

    class Spy:
        def __init__(self, lib):
            self._lib = lib

        def __getattr__(self, name):
            return getattr(self._lib, name)

        def formhp_tier_run_refs(self, handle, refs, n, *a):
            seen["table"], seen["n"] = len(refs), n
            return real(handle, refs, n, *a)

    monkeypatch.setattr(k, "lib", lambda _l=k.lib(): Spy(_l))
    x, rows, w = request_on([E + 1])
    eng(0, x, rows, w)
    assert seen["n"] == E + 2 and seen["table"] >= seen["n"]


def test_the_grown_table_keeps_the_entries_of_the_old_one(pool):
    eng = fc.Avx2CpuEngine({0: [expert(10 * i) for i in range(E)]}, pool=pool, direct=True)
    x, rows, w = request_on([2])
    eng(0, x, rows, w)
    gu = eng._refs[0][2].gu
    assert gu
    eng.arenas[0].append(expert(950))
    x, rows, w = request_on([E])
    eng(0, x, rows, w)
    assert len(eng._refs[0]) == E + 1 and eng._refs[0][2].gu == gu and eng._ref_regrows == 1
