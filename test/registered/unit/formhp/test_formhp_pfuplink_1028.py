# SPDX-License-Identifier: Apache-2.0
"""formhp-pfuplink-1028: the routed prefill window's CPU split prices the stream by the SHARED uplink (Fiddler's rule).

formb164 bench, routed small chunks (1472-1920 tokens): prefetch_hits=0 on both 3080s (the rows are known
only after the router, so every cold copy sits in the window's chain), host + peers together ~25 GB/s = the shared uplink
(26.5 GB/s), cold_h2d 195-475 ms a chunk -- and the CPU part only 0-12 ms: PrefillCpuSplit priced a streamed expert at the host
card's h2d + convert and capped the CPU part at a third of the GPU side, as if each card had its own link. With an uplink price
(``uplink() -> (t_s ms per expert = expert bytes / measured uplink, kappa)``, the same terms as FORMHP-PFHYB) a cold expert is a
CPU candidate when its measured CPU cost is at most kappa x t_s, and candidates go to the CPU in ascending rows while the CPU
part stays within the uplink time of the experts still streamed (both run at once: the finish times balance -- Fiddler /
HybriMoE). ``FLLIPER_FORMHP_PF_SPLIT_UPLINK`` (default on; 0 = the per-card rule).
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit  # noqa: E402

T_S_MS = 0.1063  # formb164 FORMHP-PFHYB t_s_ms (2.64 MiB over 26 GB/s)
KAPPA = 3.0


def _split(uplink=True, scale=1.0):
    # formb164 FORMHP-PFHYB "on" line: CPU 65.4 us/expert, 23.5 us/row; stream h2d+convert 133 us/expert + 0.24 us/row
    sp = PrefillCpuSplit(None, cpu_per_expert_us=65.4, cpu_per_row_us=23.5, rates=lambda: (0.103, 0.030, 0.00024))
    sp.scale = scale
    if uplink:
        sp.uplink = lambda: (T_S_MS, KAPPA)
    return sp


def _window(seed=0, n=58):
    """A 1.5k-token layer: ~58 routed cold experts, most with 1-4 rows (FORMHP-PREFILLCLOCK cold_lookups / cold_experts ~3)."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(256, size=n, replace=False)).astype(np.int64)
    cnt = np.minimum(rng.geometric(0.35, size=n), 40).astype(np.int64)
    return rows, cnt


def _cpu_us(sp, n):
    return sp.scale * max(sp.pe, sp.pr * max(1, int(n)))


def test_uplink_price_balances_cpu_against_the_streamed_rest():
    sp = _split()
    rows, cnt = _window()
    cpu, stream, pred = sp.decide_arrays(rows, cnt)
    c = dict(zip(rows.tolist(), cnt.tolist()))
    t_s = T_S_MS * 1000.0
    cpu_t = sum(_cpu_us(sp, c[r]) for r in cpu)
    assert abs(pred - cpu_t / 1000.0) < 1e-9
    assert cpu_t <= t_s * len(stream) + 1e-6  # the CPU part never outlasts the uplink of the rest
    assert all(_cpu_us(sp, c[r]) <= KAPPA * t_s for r in cpu)
    # maximal: the next candidate (ascending rows) would outlast the rest
    rest = sorted((r for r in stream if _cpu_us(sp, c[r]) <= KAPPA * t_s), key=lambda r: (c[r], r))
    if rest:
        nxt = rest[0]
        assert cpu_t + _cpu_us(sp, nxt) > t_s * (len(stream) - 1)
    # the light tail goes to the CPU: a large share of a 1.5k layer (the per-card rule took a handful)
    assert len(cpu) >= 0.3 * len(rows)
    assert sorted(cpu + stream) == sorted(rows.tolist())


def test_switch_off_and_no_uplink_keep_the_per_card_rule(monkeypatch):
    rows, cnt = _window(1)
    ref = _split(uplink=False).decide_arrays(rows, cnt)
    monkeypatch.setenv("FLLIPER_FORMHP_PF_SPLIT_UPLINK", "0")
    assert _split().decide_arrays(rows, cnt) == ref
    monkeypatch.delenv("FLLIPER_FORMHP_PF_SPLIT_UPLINK")
    assert _split(uplink=False).decide_arrays(rows, cnt) == ref


def test_heavy_experts_stay_on_the_cards_and_a_dead_uplink_term_falls_back():
    sp = _split()
    rows = np.arange(10, dtype=np.int64)
    cnt = np.full(10, 200, dtype=np.int64)  # 200 rows: 4.7 ms CPU >> kappa x t_s
    cpu, stream, pred = sp.decide_arrays(rows, cnt)
    assert cpu == [] and stream == rows.tolist() and pred == 0.0
    sp.uplink = lambda: (0.0, KAPPA)  # unpriced: the per-card rule
    assert sp.decide_arrays(rows, cnt) == _split(uplink=False).decide_arrays(rows, cnt)
    sp.uplink = lambda: (_ for _ in ()).throw(RuntimeError("x"))  # a raising term: the per-card rule, never a dead window
    assert sp.decide_arrays(rows, cnt) == _split(uplink=False).decide_arrays(rows, cnt)


def test_dict_decide_and_loop_switch_use_the_uplink_rule_too(monkeypatch):
    rows, cnt = _window(2)
    sp = _split()
    want = sp.decide_arrays(rows, cnt)
    d = dict(zip(rows.tolist(), cnt.tolist()))
    assert sp.decide(d) == want
    monkeypatch.setenv("FLLIPER_FORMHP_PF_SPLIT_VEC", "0")
    assert sp.decide(d) == want


def test_construct_wires_the_uplink_term():
    import inspect

    from flliper.srt import formhp_construct as C

    src = inspect.getsource(C)
    assert "cpu_split.uplink = " in src


def test_kappa_bounds_the_candidates_even_when_the_rest_is_long():
    """1000 experts of 15 rows (CPU 418 us > kappa x t_s 319 us): the uplink of the rest would hide them, kappa refuses them."""
    sp = _split()
    rows = np.arange(1000, dtype=np.int64)
    cnt = np.full(1000, 15, dtype=np.int64)
    cpu, stream, pred = sp.decide_arrays(rows, cnt)
    assert cpu == [] and pred == 0.0
    cnt[:100] = 4  # 4 rows: 159 us -> candidates, all hidden under the rest's uplink
    cpu, stream, pred = sp.decide_arrays(rows, cnt)
    assert cpu == list(range(100))


def test_boot_selftest_passes_and_names_a_broken_rule(monkeypatch):
    sp = _split()
    ok, why = sp.uplink_selftest()
    assert ok and why.startswith("cpu=")
    assert _split(uplink=False).uplink_selftest()[0] is False
    monkeypatch.setattr(PrefillCpuSplit, "_decide_uplink", lambda self, r, c, t, k: (r.tolist(), [], 0.0))  # everything to the CPU
    ok, why = sp.uplink_selftest()
    assert not ok and "kappa" in why or "outlasts" in why


def test_construct_drops_the_term_when_the_selftest_fails():
    import inspect

    from flliper.srt import formhp_construct as C

    src = inspect.getsource(C)
    i = src.index("uplink_selftest()")
    assert "rt.cpu_split.uplink = None" in src[i:i + 900] and "self-test FAILED" in src[i:i + 900]
