# SPDX-License-Identifier: Apache-2.0
"""formhp-pfsplit-1028: the routed prefill window's CPU split decides in numpy (cpusplit).

formb164 bench: FORMHP-PFPY cpusplit 17-51 ms a round on the small routed chunks (1472-1920 tokens), measured on the CPU at
0.70-0.75 ms a layer of which PrefillCpuSplit.decide (a Python max/compare per cold expert, sorted, a loop) 0.24-0.30 ms --
the floor of the section is Python, not the D2H wait. ``decide_arrays`` takes the window's bincount arrays and decides with
sequential numpy accumulates (the same float operations in the same order as the loop): identical CPU rows, stream rows and
predicted ms. ``FLLIPER_FORMHP_PF_SPLIT_VEC`` (default on; 0 = the loop).
"""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit  # noqa: E402


def _split(scale=1.0, rates=(0.103, 0.029, 0.001), pe=52.9, pr=23.5):
    sp = PrefillCpuSplit(None, cpu_per_expert_us=pe, cpu_per_row_us=pr, rates=lambda: rates)
    sp.scale = scale
    return sp


def _cases():
    rng = np.random.default_rng(7)
    out = []
    for n_exp in (0, 1, 2, 5, 40, 150, 300):
        for scale in (0.3, 1.0, 2.7):
            rows = np.sort(rng.choice(400, size=n_exp, replace=False)).astype(np.int64)
            cnt = rng.integers(1, 60, size=n_exp).astype(np.int64)
            cnt[: n_exp // 3] = rng.integers(1, 4, size=n_exp // 3)  # many light experts (the CPU side)
            out.append((rows, cnt, scale))
    return out


@pytest.mark.parametrize("rows,cnt,scale", _cases())
def test_decide_arrays_equals_the_loop_bit_for_bit(rows, cnt, scale):
    sp = _split(scale)
    counts = dict(zip(rows.tolist(), cnt.tolist()))
    ref = sp._decide_loop(counts)
    got = sp.decide_arrays(rows, cnt)
    assert got[0] == ref[0] and got[1] == ref[1] and got[2] == ref[2]
    assert all(type(r) is int for r in got[0] + got[1])


def test_decide_dict_goes_through_the_arrays_and_the_switch_keeps_the_loop(monkeypatch):
    sp = _split()
    calls = []
    real = sp.decide_arrays
    monkeypatch.setattr(sp, "decide_arrays", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    counts = {3: 1, 9: 2, 11: 40, 17: 1}
    ref = sp._decide_loop(counts)
    assert sp.decide(counts) == ref and calls == [1]
    monkeypatch.setenv("FLLIPER_FORMHP_PF_SPLIT_VEC", "0")
    assert sp.decide(counts) == ref and calls == [1]


def test_ties_first_candidate_and_break_on_the_boundary():
    """Equal counts sort by row; the first candidate is always taken; the loop stops at the first over-long candidate."""
    sp = _split(rates=(0.05, 0.01, 0.0005), pe=10.0, pr=30.0)
    rows = np.array([2, 5, 7, 8, 30, 31], dtype=np.int64)
    cnt = np.array([1, 1, 1, 2, 1, 50], dtype=np.int64)
    ref = sp._decide_loop(dict(zip(rows.tolist(), cnt.tolist())))
    assert sp.decide_arrays(rows, cnt) == ref
    assert ref[0][0] == 2


def test_window_split_uses_the_arrays_and_equals_the_dict_path(monkeypatch):
    """_cpu_split_window: same streamed slots, CPU part and routed counts through decide_arrays as through the dict path."""
    import types

    import torch

    from flliper.srt import formhp_worker_forward as WF

    cls = next(v for v in vars(WF).values() if isinstance(v, type) and hasattr(v, "_cpu_split_window"))
    rng = np.random.default_rng(3)
    n_rows, T = 120, 600
    slots = torch.full((T, 8), -1, dtype=torch.int32)
    m = torch.rand(T, 8, generator=torch.Generator().manual_seed(1)) < 0.15
    slots[m] = torch.from_numpy(rng.integers(0, n_rows, int(m.sum())).astype(np.int32))
    w = torch.rand(T, 8, generator=torch.Generator().manual_seed(2))
    h = torch.randn(T, 64)

    def run():
        sp = _split()
        seen = []
        real = sp.decide_arrays
        sp.decide_arrays = lambda *a: (seen.append(1), real(*a))[1]
        cs = types.SimpleNamespace(arenas={0: [None] * n_rows}, policy=None)
        me = types.SimpleNamespace(cold_stream=cs, cpu_split=sp, PF_SPLIT_H_BYTES=cls.PF_SPLIT_H_BYTES, _pf_routed_counts=None)
        out = cls._cpu_split_window(me, 0, T, h, slots, w)
        return out, me._pf_routed_counts, seen

    (sl_g, w_g, part), rc, seen = run()
    assert seen == [1] and part is not None
    monkeypatch.setenv("FLLIPER_FORMHP_PF_SPLIT_VEC", "0")
    (sl_g2, w_g2, part2), rc2, seen2 = run()
    assert seen2 == []
    assert torch.equal(sl_g, sl_g2) and torch.equal(w_g, w_g2) and rc == rc2
    assert part[1:] [2:] == part2[1:][2:] and torch.equal(part[1], part2[1]) and torch.equal(part[2], part2[2])
