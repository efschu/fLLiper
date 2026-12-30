# SPDX-License-Identifier: Apache-2.0
"""formhp-layerpf-1031: layer-by-layer prefill -- the order proof on a mini model and the planner (formhp_layerpf).

Pinned here (CPU):
  * ORDER: layers x blocks in the order layer-before-block gives bit-equal outputs, bit-equal per-layer KV and the same recurrent (GDN-like)
    state at every block boundary as block-before-layer (the chunked prefill) -- a mini model with causal attention over a per-layer KV
    cache, a gated linear recurrence carrying state across blocks and an MLP, blocks of 64-multiples and a ragged last one;
  * the cost model fitted to the measured formb227 rounds (T 8960 / 11136 -> 1870 / 2305 ms): ~0.2 ms per row, threshold 4.4-6.2k rows;
  * the plan: used below the threshold with enough prompt, never when the chunk already hides the stream, never over the cap / the card,
    the wavefront price (persistent x all rows + transient x the largest range), the Notaus, the FORMHP-LAYERPF line.
"""

from __future__ import annotations

import pytest
import torch

from flliper.srt import formhp_layerpf as lp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

D, L = 16, 4


class Mini:
    """Causal attention (per-layer KV), gated linear recurrence (per-layer state), MLP; deterministic fp32."""

    def __init__(self, n_tokens: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g) * 0.3  # noqa: E731
        self.wq = [r(D, D) for _ in range(L)]
        self.wk = [r(D, D) for _ in range(L)]
        self.wv = [r(D, D) for _ in range(L)]
        self.wg = [r(D, D) for _ in range(L)]
        self.w1 = [r(D, 2 * D) for _ in range(L)]
        self.w2 = [r(2 * D, D) for _ in range(L)]
        self.kv_k = [torch.zeros(n_tokens, D) for n_tokens in [n_tokens] * L]
        self.kv_v = [torch.zeros(n_tokens, D) for _ in range(L)]
        self.state = [torch.zeros(D) for _ in range(L)]
        self.trace = []  # recurrent state after (layer, block end)

    def layer(self, l: int, x: torch.Tensor, start: int) -> torch.Tensor:
        n = x.shape[0]
        q, k, v = x @ self.wq[l], x @ self.wk[l], x @ self.wv[l]
        self.kv_k[l][start:start + n], self.kv_v[l][start:start + n] = k, v
        keys, vals = self.kv_k[l][:start + n], self.kv_v[l][:start + n]
        sc = (q @ keys.T) / D ** 0.5
        mask = torch.arange(start + n)[None, :] > (start + torch.arange(n))[:, None]
        att = torch.softmax(sc.masked_fill(mask, float("-inf")), dim=-1) @ vals
        gate = torch.sigmoid(x @ self.wg[l])
        h, outs = self.state[l], []
        for t in range(n):  # the recurrence: state carried across blocks
            h = gate[t] * h + (1 - gate[t]) * v[t]
            outs.append(h)
        self.state[l] = h
        y = x + att + torch.stack(outs)
        return y + torch.relu(y @ self.w1[l]) @ self.w2[l]


def _blocks(n: int, b: int):
    return [(s, min(n, s + b)) for s in range(0, n, b)]


def run_block_first(m: Mini, x: torch.Tensor, b: int) -> torch.Tensor:
    out = []
    for s, e in _blocks(x.shape[0], b):
        h = x[s:e]
        for l in range(L):
            h = m.layer(l, h, s)
        out.append(h)
    return torch.cat(out)


def run_layer_first(m: Mini, x: torch.Tensor, b: int) -> torch.Tensor:
    bl = _blocks(x.shape[0], b)
    hs = [x[s:e] for s, e in bl]
    for l in range(L):
        for i, (s, e) in enumerate(bl):
            hs[i] = m.layer(l, hs[i], s)
            m.trace.append((l, e, m.state[l].clone()))
    return torch.cat(hs)


@pytest.mark.parametrize("n,b", [(256, 64), (256, 128), (200, 64), (192, 192)])
def test_layer_before_block_equals_block_before_layer_bit_for_bit(n, b):
    x = torch.randn(n, D, generator=torch.Generator().manual_seed(n))
    a, c = Mini(n), Mini(n)
    ya, yc = run_block_first(a, x, b), run_layer_first(c, x, b)
    assert torch.equal(ya, yc)
    for l in range(L):
        assert torch.equal(a.kv_k[l], c.kv_k[l]) and torch.equal(a.kv_v[l], c.kv_v[l]), f"KV of layer {l}"
        assert torch.equal(a.state[l], c.state[l]), f"state of layer {l}"
    # the state handed over at every block boundary is the one the block order has there
    ref = Mini(n)
    seen = []
    for s, e in _blocks(n, b):
        h = x[s:e]
        for l in range(L):
            h = ref.layer(l, h, s)
            seen.append((l, e, ref.state[l].clone()))
    got = {(l, e): st for l, e, st in c.trace}
    for l, e, st in seen:
        assert torch.equal(got[(l, e)], st), f"state at layer {l} block end {e}"


def test_a_different_block_size_changes_only_the_rounding():
    x = torch.randn(256, D, generator=torch.Generator().manual_seed(1))
    y64 = run_layer_first(Mini(256), x, 64)
    y128 = run_layer_first(Mini(256), x, 128)
    assert torch.allclose(y64, y128, atol=1e-5)  # the softmax over a longer key list sums in another order: rounding only


def test_selftest_helper_names_a_break():
    x = torch.randn(128, D, generator=torch.Generator().manual_seed(2))
    ok, why = lp.selftest_order(lambda: run_block_first(Mini(128), x, 64), lambda: run_layer_first(Mini(128), x, 64))
    assert ok and why == "bit-equal"
    bad, why2 = lp.selftest_order(lambda: run_block_first(Mini(128), x, 64), lambda: run_layer_first(Mini(128), x, 64) + 1e-3)
    assert not bad and "max abs diff" in why2
    assert lp.log_selftest(True, why).startswith("FORMHP-LAYERPF selftest ok")
    assert "FAILED" in lp.log_selftest(False, why2)


# ---------------------------------------------------------------------------------------------------------------- cost model + plan
MEASURED = [(8960, 1870.5), (11200, 2193.6), (11136, 2327.3), (11136, 2305.4), (11136, 2457.0), (10752, 2084.9), (10752, 2163.1)]


def test_the_fit_of_the_measured_rounds_is_0_2_ms_per_row():
    m = lp.CostModel.fit(MEASURED)
    assert 0.17 < m.per_row_ms < 0.26, m
    assert 4000 < m.threshold_rows() < 7500
    d = lp.CostModel()
    assert d.threshold_rows() == pytest.approx(d.cold_ms / d.per_row_ms, abs=1)
    assert 4300 <= lp.CostModel(cold_gib=20.0).threshold_rows() <= 4700   # the host card's stream alone
    assert 5900 <= lp.CostModel().threshold_rows() <= 6400                # all three cards on the one uplink


def test_wall_is_the_larger_of_compute_and_stream():
    m = lp.CostModel()
    small, big = 1664, 11136
    assert m.wall_ms(small) == pytest.approx(m.fixed_ms + m.cold_ms)
    assert m.wall_ms(big) == pytest.approx(m.fixed_ms + m.per_row_ms * big)
    assert m.rows_per_s(big) > 3 * m.rows_per_s(small)


def test_plan_uses_a_virtual_window_when_the_chunk_is_small_and_the_prompt_long():
    p = lp.plan(prompt_rows=58000, chunk_rows=1664, avail_mib=4800)
    assert p.use and p.reason == "virtual_window"
    assert p.ranges >= 2 and p.range_rows % 64 == 0 and p.window_rows == p.ranges * p.range_rows
    assert p.window_rows > 1664 and p.window_rows <= 16384
    assert p.peak_mib <= 4800 and p.gain > 0.3
    assert f"window_rows={p.window_rows}" in p.line(58000) and p.line().startswith("FORMHP-LAYERPF plan use=1")
    # the linear price (0.93 MiB per row) would have held 4800 MiB / 0.93 = 5161 rows
    assert p.window_rows > 4800 / 0.93


def test_plan_stays_on_the_chunk_path_where_it_gains_nothing():
    assert lp.plan(58000, 11136, 20000).reason == "chunk_hides_stream"
    assert lp.plan(3000, 1664, 4800).reason == "prompt_below_threshold"
    assert not lp.plan(58000, 1664, 200).use                      # a card that holds no window of two ranges
    p = lp.plan(58000, 1664, 6000, cap_rows=2048, min_range_rows=1024)
    assert not p.use or p.window_rows <= 2048
    assert lp.plan(0, 1664, 4800).reason == "no_rows"


def test_the_window_never_exceeds_the_card_the_cap_or_the_prompt():
    for avail in (3000, 4800, 9000, 30000):
        p = lp.plan(58000, 1664, avail, cap_rows=16384)
        if p.use:
            assert p.peak_mib <= avail + 1e-6 and p.window_rows <= 16384
    p = lp.plan(7000, 1664, 30000, cap_rows=16384)
    assert (not p.use) or p.window_rows <= 7000


def test_the_wavefront_price_is_persistent_of_all_plus_transient_of_the_largest_range():
    assert lp.peak_mib(16384, 4) == pytest.approx(0.03 * 16384 + 0.90 * 4096)
    assert lp.peak_mib(16384, 4) < 0.93 * 16384 / 3
    assert lp.peak_mib(16384, 1) == pytest.approx(0.93 * 16384)


def test_notaus_and_default(monkeypatch):
    assert lp.enabled()
    monkeypatch.setenv("FLLIPER_FORMHP_LAYER_PREFILL", "0")
    assert not lp.enabled()
    p = lp.plan(58000, 1664, 4800)
    assert not p.use and p.reason == "off"
