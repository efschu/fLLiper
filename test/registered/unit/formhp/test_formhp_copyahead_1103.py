# SPDX-License-Identifier: Apache-2.0
"""formhp-copyahead-1103 (P3 step 1): the estimate of layer L+1's experts (router of L+1 on the MoE input of L) and its measured hit
rate (FORMHP-COPYAHEAD-EST) -- an instrument: nothing is copied, no result changes.

Pinned here (CPU only, plain pytest, never -n):
  * Basalt's selection size ``ahead_slots(T) = min(64, T / 32)``, capped at half a wave;
  * ``estimate_ids`` = EM-PREFETCH's estimator (top-k of the next router's logits, never the block's ``topk``), refused for grouped
    top-k / a correction bias as there;
  * the per-window line compares the estimate with the REAL top-k (per token, union, the selection a copy would make: hits, wasted MiB,
    saved / wasted H2D ms at the uplink rate) -- values checked against hand counts; CPU candidates and card-resident experts are not
    selected; the EWMA of the selection hit rate;
  * WITHOUT any gate mock, solo Form B host (tp 1, host detached, NF layer pattern 3 x GDN + 1 x attention, KV stream plan
    configured): the ON line at the layer install, the real gate opens for every target of a 182-row routed window;
  * the WP11 rig (host + two peer threads + door poller, the real ``FormhpHostRuntime._window``): every routed window estimates and the
    next one measures with the real ids, the results equal the dense reference (no behaviour change), the PREFILLCLOCK line carries
    ``copy_ahead=``; the cold stream is never handed anything.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_copy_ahead as CA
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_prefill_stream_1026 as PS  # noqa: E402  (real ggml experts + dense Marlin tier fn)

E_ROWS = 10  # cold rows per layer (= experts here: expert e sits at CPU row e)
H = PS.H


class FakeTierMap:
    """The host mirror of the CPU rows (``ExpertTierMap.host_cpu_rows``): expert e of every layer at CPU row ``rows[e]``."""

    def __init__(self, n_layers, n_experts, rows=None):
        r = np.arange(n_experts, dtype=np.int32) if rows is None else np.asarray(rows, dtype=np.int32)
        self._rows = np.stack([r] * n_layers)
        self.num_experts = n_experts
        self.version = 0

    def host_cpu_rows(self):
        return self._rows


def _cfg(k=3, grouped=False, bias=None):
    return types.SimpleNamespace(top_k=k, use_grouped_topk=grouped, correction_bias=bias, num_fused_shared_experts=0)


class Router:
    """A block's router: ``gate(h)`` -> (logits, None) that put the estimate on ``favour`` (in that order); its ``topk`` is never called
    (a plain namespace: calling it would raise)."""

    def __init__(self, n_experts, favour, k=3):
        self.n, self.favour = n_experts, list(favour)
        self.topk = types.SimpleNamespace(topk_config=_cfg(k))

    def gate(self, h):
        T = int(h.shape[0])
        logits = torch.zeros(T, self.n)
        for i, e in enumerate(self.favour):
            logits[:, e] = 10.0 - i
        return logits.to(torch.bfloat16), None


class GDNLayer:
    DENSE_KIND = "gdn"

    def __init__(self, mlp):
        self.mlp = mlp
        mlp.experts = object()


class AttnLayer(GDNLayer):
    DENSE_KIND = "attn"


def _cs(arenas, wave=8):
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=wave, stream_all_min=1 << 30, tier_fn=PS.marlin_dense_tier_fn, pin=False,
                              prefetch=False)
    cs.ca_tier_version = lambda: 0                           # (a server's stream has the expert table's: formhp_construct)
    return cs


def _ca(cs, favour, n_layers=2, cpu_split=None, tm=None, k=3):
    ca = CA.CopyAheadEstimate(cs, tm or FakeTierMap(n_layers, E_ROWS), cpu_split=cpu_split)
    ca.layers = {o: GDNLayer(Router(E_ROWS, favour if o >= 1 else [], k=k)) for o in range(n_layers)}
    ca.lines = []
    ca.emit = ca.lines.append
    return ca


def _z(T):
    return torch.zeros(T, H, dtype=torch.bfloat16)


def _routed_window(seed, T, rows, k=PS.K):
    """Slots that route only ``rows`` (every other lookup, the rest -1)."""
    g = torch.Generator().manual_seed(seed)
    slots = torch.full((T, k), -1, dtype=torch.int32)
    for t in range(T):
        for j in range(k):
            if (t + j) % 2 == 0:
                slots[t, j] = int(rows[(t * k + j) % len(rows)])
    w = torch.where(slots >= 0, torch.rand(T, k, generator=g), torch.zeros(T, k))
    h = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    return h, slots, w


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from flliper.srt import formhp_kvstream as kvs

    monkeypatch.setattr(kvs, "_PLAN", None)
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_EST", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_MIN_HIT", "0.6")
    yield


# ---------------------------------------------------------------------------------------------------------------------
def test_basalt_slot_formula_and_half_wave_cap():
    assert CA.ahead_slots(31) == 0 and CA.ahead_slots(182) == 5 and CA.ahead_slots(208) == 6 and CA.ahead_slots(4096) == 64
    assert CA.ahead_n(182, 32) == 5 and CA.ahead_n(1024, 32) == 16 and CA.ahead_n(100000, 32) == 16 and CA.ahead_n(20, 32) == 0


def test_estimate_is_em_prefetchs_topk_of_the_logits_and_refuses_what_it_refuses():
    r = Router(8, [5, 2, 7])
    ids = CA.estimate_ids(r, torch.zeros(4, H))
    assert ids.shape == (4, 3) and ids.dtype == torch.int64 and sorted(ids[0].tolist()) == [2, 5, 7]
    r.topk.topk_config = _cfg(3, grouped=True)
    with pytest.raises(CA.EstimateRefused):
        CA.estimate_ids(r, torch.zeros(2, H))
    r.topk.topk_config = _cfg(3, bias=torch.zeros(8))
    with pytest.raises(CA.EstimateRefused):
        CA.estimate_ids(r, torch.zeros(2, H))


def test_step1_measures_the_estimate_against_the_real_topk():
    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    ca = _ca(cs, favour=[4, 8, 6])  # every token's estimate of layer 1 = {4, 8, 6}
    T = 64
    assert not ca.begin_window(0, _z(T), None, T, 2, 8, round_no=7)  # layer 0: nothing to compare yet, the estimate of 1 is stored
    assert ca._est is not None and ca._est[0] == 1
    real = torch.tensor([[4, 8, 1]] * T)  # layer 1's REAL top-k: per token 2 of 3 estimated ids are real
    assert ca.begin_window(1, _z(T), real, T, 2, 8, round_no=7)
    ca.end_window(1, uplink=25.0)
    (line,) = [l for l in ca.lines if l.startswith(CA.EST_MARK)]
    f = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
    assert f["round"] == "7" and f["layer"] == "1" and f["T"] == "64" and f["k"] == "3"
    assert f["tok_hit"] == f"{2 / 3:.3f}" and f["union_recall"] == f"{2 / 3:.3f}" and f["union_prec"] == f"{2 / 3:.3f}"
    n = CA.ahead_n(T, cs.wave)  # 2: the selection takes the two most estimated (equal counts: by expert id -> 4, 6)
    assert f["sel"] == f"2/{n}" and f["sel_hit"] == "1" and f["sel_prec"] == "0.500"
    per = ex[0].gu.numel() * ex[0].gu.element_size() + ex[0].down.numel() * ex[0].down.element_size()
    assert f["wasted_mib"] == f"{per / 2**20:.1f}" and f["saved_h2d_ms_est"] == f"{per / 25e9 * 1000:.2f}"
    assert f["cand"] == "3" and f["cand_hit"] == "2" and f["cold_streamed"] == "3"
    assert ca.hit_ewma == 0.5 and ca.sel_windows == 1
    txt = ca.take_round()
    assert "copy_ahead=win:1,evals:1," in txt and "sel_hit:1" in txt and "cand:3,cand_hit:2" in txt


def test_cpu_candidates_and_resident_experts_are_not_selected():
    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    split = types.SimpleNamespace(r_star=lambda: 1e9)  # every expert is a CPU candidate
    ca = _ca(cs, favour=[1, 2, 3], cpu_split=split)
    T = 128
    real = torch.tensor([[1, 2, 3]] * T)

    def one():
        ca.lines.clear()
        ca.begin_window(0, _z(T), None, T, 2, 8)
        ca.begin_window(1, _z(T), real, T, 2, 8)
        ca.end_window(1)
        return dict(kv.split("=", 1) for kv in ca.lines[0].split()[1:] if "=" in kv)

    f = one()
    assert f["cand"] == "0" and f["cold_streamed"] == "0" and f["tok_hit"] == "1.000"
    split.r_star = lambda: float("inf")  # no finite R*: Basalt's MAXT (rows <= 8 are CPU candidates); 128 rows each
    f = one()
    assert f["cand"] == "3" and f["sel"] == "3/4" and f["sel_hit"] == "3" and f["thr"] == "9.0"
    ca.tm._rows[1, 1] = -1  # expert 1 resident on a card: never selected, never streamed
    f = one()
    assert f["cand"] == "2" and f["cold_streamed"] == "2"


def test_the_instrument_hands_the_cold_stream_nothing():
    """No behaviour change: the routed call is the unpatched one (no consumer attribute), the result equals the call without the
    instrument, bit for bit."""
    ex0, ex1 = PS.arena(E_ROWS), [PS.expert(100 + i) for i in range(E_ROWS)]
    T = 128
    h1, slots1, w1 = _routed_window(3, T, [1, 4, 6, 8, 9])
    ref = _cs({0: ex0, 1: ex1})(1, h1, slots1, w1)
    cs = _cs({0: ex0, 1: ex1})
    ca = _ca(cs, favour=[4, 8, 6])
    ca.begin_window(0, _z(T), None, T, 2, 8)
    assert not hasattr(cs, "copy_ahead")
    assert torch.equal(cs(1, h1, slots1, w1), ref)


def test_gate_scope_and_switches(monkeypatch):
    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    ca = _ca(cs, favour=[1])
    assert ca.gate(0, 4, 2, 8)[1] == "door_window"
    cs.stream_all_min = 64
    assert ca.gate(0, 64, 2, 8)[1] == "stream_all"
    cs.stream_all_min = 1 << 30
    assert ca.gate(1, 64, 2, 8)[1] == "last_layer"
    assert ca.gate(0, 64, 2, 8, split=True)[1] == "split_window"
    assert ca.gate(0, 64, 2, 8)[0] is True
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_EST", "0")
    assert ca.gate(0, 64, 2, 8)[1] == "switch_off"


def test_solo_formb_host_gate_without_mock(monkeypatch, caplog):
    """tp 1 + host detached (formhp_detach collapses the host to a world of one): the real attach / install / gate / window chain, no mock."""
    from flliper.srt import formhp_detach, formhp_kvstream as kvs

    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", True)
    n_layers = 48
    ex = PS.arena(E_ROWS)
    cs = CS.GpuStreamColdWave({o: ex for o in range(n_layers)}, device="cpu", wave=32, stream_all_min=1728,
                              tier_fn=PS.marlin_dense_tier_fn, pin=False)
    layers = [(AttnLayer if (i % 4 == 3) else GDNLayer)(Router(E_ROWS, [1, 2, 3])) for i in range(n_layers)]
    for i, l in enumerate(layers):
        l.layer_id = i
    model = types.SimpleNamespace(layers=layers, start_layer=0)
    rt = types.SimpleNamespace(layer_ids=list(range(n_layers)), copy_ahead=None)
    ca = CA.attach(rt, cs, FakeTierMap(n_layers, E_ROWS), cpu_split=None)
    assert ca is not None and rt.copy_ahead is ca
    kvs.configure(48, 2048, n_slots=4096)  # the streamed KV pool of the production boot
    with caplog.at_level(logging.INFO, logger=CA.__name__):
        line = CA.install_layers(rt, model)
    assert "FORMHP-COPYAHEAD estimate on:" in line and "layers=48" in line and "routers=48" in line
    assert "copy=on(formhp-copyahead2-1104" in line and "effect=pf-copyahead" in line
    assert any("FORMHP-COPYAHEAD estimate on:" in r.getMessage() for r in caplog.records)
    # every target of a 182-row routed window is measured (attention targets too: the measurement copies nothing)
    assert all(ca.gate(l, 182, n_layers, 8)[0] for l in range(n_layers - 1))
    assert ca.gate(0, 182, n_layers, 8)[2]["ahead_n"] == 5
    # the real window chain over a round: Paket 2c measures every STRIDE-th layer pair. P-f2 v2 (review 05.11.): the layer pattern is
    # 3 x GDN + 1 x attention (period 4), so the stride must stay ODD: default 7 samples 7 pairs (targets 1/8/15/22/29/36/43 = every layer
    # type), widening 7 -> 13 keeps 4 type-complete pairs (targets 1/14/27/40), cap 13 -- an even stride (6/12) would sample a subset of
    # types only. One line per window (the first 8 of a boot), the round's sums on the PREFILLCLOCK line
    ca.emit = (lines := []).append
    real = torch.tensor([[1, 2, 3]] * 182)
    for l in range(n_layers):
        if ca.begin_window(l, _z(182), real, 182, n_layers, 8, round_no=1):
            ca.end_window(l, 25.0)
    ca.release()
    pairs = [l for l in range(n_layers - 1) if l % ca.stride == 0]
    assert ca.stride == CA.DEFAULT_STRIDE == 7 and pairs == [0, 7, 14, 21, 28, 35, 42] and {(l + 1) % 4 for l in pairs} == {0, 1, 2, 3}
    assert CA.MAX_STRIDE == 13 and CA.MAX_STRIDE % 2 == 1 and {(l + 1) % 4 for l in range(0, n_layers - 1, CA.MAX_STRIDE)} == {0, 1, 2, 3}
    assert ca.stats["windows"] == 7 and ca.stats["evals"] == 7 and len(lines) == 7
    assert all("tok_hit=1.000" in x for x in lines)
    txt = ca.take_round()
    assert "copy_ahead=win:7,evals:7" in txt and ",py_us:" in txt and ",sync_us:" in txt and ",stride:7" in txt
    assert ca.last_py_us > 0.0


def test_switch_off(monkeypatch, caplog):
    cs = _cs({0: PS.arena(2)})
    rt = types.SimpleNamespace(layer_ids=[0], copy_ahead=None)
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_EST", "0")
    with caplog.at_level(logging.INFO, logger=CA.__name__):
        assert CA.attach(rt, cs, FakeTierMap(1, 2)) is None
    assert rt.copy_ahead is None
    assert any("FORMHP-COPYAHEAD estimate off (FLLIPER_FORMHP_COPY_AHEAD_EST=0)" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------------------------------------------------
# the WP11 rig: the real FormhpHostRuntime._window
# ---------------------------------------------------------------------------------------------------------------------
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


class _RigExpert:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.gu = torch.randint(0, 255, (4, 8), dtype=torch.uint8, generator=g)
        self.down = torch.randint(0, 255, (2, 8), dtype=torch.uint8, generator=g)
        self.sg = self.su = 1.0 + seed
        self.sd = 0.5


class RigStream(PS.FakeStream):
    """The rig's stand-in for GpuStreamColdWave with arenas (the instrument reads their row count and expert bytes)."""

    wave = 8
    stream_all_min = 1 << 30

    def __init__(self, rig):
        super().__init__(rig)
        from formhp_wp11_kit import COUNTS, L
        from flliper.srt.formhp_placement import TIER_CPU

        self.arenas = {l: [_RigExpert(10 * l + r) for r in range(COUNTS[TIER_CPU])] for l in range(L)}


@pytest.mark.parametrize("stride", [1, None])
def test_rig_windows_estimate_and_measure_without_changing_the_window(rig_factory, stride):
    import formhp_wp11_kit as kit

    rig = rig_factory()
    fake = RigStream(rig)
    rig.host.cold_stream = fake
    ca = CA.CopyAheadEstimate(fake, rig.tmap)
    ca.learner = None  # §76: this test pins the FIXED rule (the learner moves the stride at a round's end -- test_formhp_copyahead_learn_1106.py)
    if stride is not None:
        ca.stride = stride  # Paket 2c: every layer pair (the default samples every 13th: here only layer 0 -> 1 of the 4-layer rig)
    rig.host.copy_ahead = ca
    lines_est = []
    ca.emit = lines_est.append

    class _KitRouter(Router):
        """Estimates exactly the routing the rig's next layer uses (kit.make_route of the same round): tok_hit must be 1."""

        def __init__(self, layer):
            super().__init__(kit.E, [], k=kit.K)
            self.layer = layer

        def gate(self, h):
            ids, _w = kit.make_route(rig.host.round_no, self.layer, int(h.shape[0]))
            logits = torch.full((int(h.shape[0]), kit.E), -5.0)
            logits.scatter_(1, ids, 5.0)
            return logits, None

    ca.layers = {o: GDNLayer(_KitRouter(o)) for o in range(kit.L)}
    lines = []
    rig.host.prefillclock.emit = lines.append
    rig.forward(64)  # T = 64 > the door's 4 rows: routed prefill windows, every output checked against the dense reference
    rig.forward(3)  # a decode window: never gated, never estimates
    rig.close()
    pairs = sum(1 for l in range(kit.L - 1) if l % ca.stride == 0)
    assert pairs == (kit.L - 1 if stride == 1 else 1)
    assert ca.stats["windows"] == pairs and ca.stats["evals"] == pairs
    assert len(lines_est) == pairs and all("tok_hit=1.000" in l and "union_recall=1.000" in l for l in lines_est)
    assert all(c[0] in range(kit.L) for c in fake.calls)  # the stream calls ran as before
    pre = [l for l in lines if "FORMHP-PREFILLCLOCK" in l]
    assert pre and "copy_ahead=win:%d,evals:%d" % (pairs, pairs) in pre[0] and ",py_us:" in pre[0]


def test_em_prefetch_start_line_counts_pool_targets():
    """The 27B offload pool's EM-PREFETCH chain is linked on every model but issues only into a next block ON that pool: the start line
    reports the targets (NF Form B: 0 -> "linked, inactive: next block not on the offload pool (Form B)")."""
    from flliper.srt.models.qwen2_moe import pool_em_prefetch_targets

    def layer(pool):
        nxt = types.SimpleNamespace(experts=types.SimpleNamespace(_moe_offload_pool=pool))
        return types.SimpleNamespace(mlp=types.SimpleNamespace(pool_em_prefetch_next=nxt))

    assert pool_em_prefetch_targets([layer(False), layer(False), types.SimpleNamespace(mlp=None)]) == 0
    assert pool_em_prefetch_targets([layer(True), layer(False), layer(True)]) == 2


# ---------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------------------
# formhp-copyahead2-1104 (P3 step 2, review 1104): the estimate feeds the copy stream
# ---------------------------------------------------------------------------------------------------------------------
def _fill(cs, ca, T=128):
    """begin(0) makes the estimate of layer 1 AND fills the pool (the return keeps its step-1 meaning: False without comparison)."""
    assert not ca.begin_window(0, _z(T), None, T, 2, 8, round_no=7)
    return ca._est is not None


def test_step2_begin_fills_the_pool_and_the_routed_target_path_takes_it():
    """Review F1a probe equivalence: the TARGET path is the routed non-ring call -- its __call__ runs end_round() BEFORE the
    wave loop; the pool entry must survive that end_round and be taken, taking real rows from the pool (hits counted) and the
    output equal to the same call without pool bit for bit."""
    ex0, ex1 = PS.arena(E_ROWS), [PS.expert(100 + i) for i in range(E_ROWS)]
    T = 128
    h1, slots1, w1 = _routed_window(3, T, [1, 4, 6, 8, 9])
    ref = _cs({0: ex0, 1: ex1})(1, h1, slots1, w1)          # without the instrument: inline copies only
    cs = _cs({0: ex0, 1: ex1})
    ca = _ca(cs, favour=[4, 8, 6])
    ca.hit_ewma = 1.0                                        # measured good selection opens the gate
    assert _fill(cs, ca)
    assert 1 in cs._ca_pool                                  # begin filled it
    rows, pgu, pdn, _ver, _snap = cs._ca_pool[1]
    assert sorted(rows) == [4, 6, 8] and len(rows) <= CA.ahead_n(T, cs.wave)
    out = cs(1, h1, slots1, w1)                              # the routed call: its end_round ran BEFORE the take
    assert torch.equal(out, ref)                             # wrong slot assignment (mutant B) breaks this equality
    assert cs._ca_pool == {} and cs.stats["ca_pool_hits"] == len(rows) and cs.stats["ca_pool_rows"] == len(rows)


def test_step2_take_refuses_a_stale_entry_by_version_and_snapshot():
    """Review F1b: rows rehanging within a round (swap commit / KV-elastic copy-down / KV-AHEAD) must not let old bytes meet
    fresh scales. Version bump OR snapshot change = the entry is dropped, hits stay 0, everything crosses inline; the result
    stays bit-equal. Mutant A (take without the guard) turns this test red on the counters."""
    ex0, ex1 = PS.arena(E_ROWS), [PS.expert(100 + i) for i in range(E_ROWS)]
    T = 128
    h1, slots1, w1 = _routed_window(3, T, [1, 4, 6, 8, 9])
    ref = _cs({0: ex0, 1: ex1})(1, h1, slots1, w1)
    cs = _cs({0: ex0, 1: ex1})
    tm = FakeTierMap(2, E_ROWS)
    cs.ca_tier_version = lambda: tm.version
    ca = CA.CopyAheadEstimate(cs, tm)
    ca.layers = {o: GDNLayer(Router(E_ROWS, [4, 8, 6] if o >= 1 else [])) for o in range(2)}
    ca.hit_ewma = 1.0
    assert _fill(cs, ca)
    tm.version += 1                                          # the tier map rehanged rows since the fill
    out = cs(1, h1, slots1, w1)
    assert torch.equal(out, ref)
    assert cs.stats["ca_pool_stale"] == 1 and cs.stats["ca_pool_hits"] == 0 and cs._ca_pool == {}
    # and the same through the snapshot (the version has not moved): a scale change is caught
    cs2 = _cs({0: ex0, 1: ex1})
    ca2 = _ca(cs2, favour=[4, 8, 6])
    ca2.hit_ewma = 1.0
    assert _fill(cs2, ca2)
    ex1[4].sg = float(ex1[4].sg) * 2.0                       # a copy-down re-scales the row; snapshot differs at take
    out2 = cs2(1, h1, slots1, w1)
    assert cs2.stats["ca_pool_stale"] == 1 and cs2.stats["ca_pool_hits"] == 0
    # a version nobody can read is no version that has not moved: nothing is copied ahead, and what was is not taken
    for at_the_fill, at_the_take in ((lambda: 1 // 0, lambda: 1 // 0), (None, None), (lambda: 0, lambda: 1 // 0), (lambda: 0, None)):
        cs3 = _cs({0: ex0, 1: [PS.expert(100 + i) for i in range(E_ROWS)]})
        ca3 = _ca(cs3, favour=[4, 8, 6])
        ca3.hit_ewma, cs3.ca_tier_version = 1.0, at_the_fill
        _fill(cs3, ca3)
        assert bool(cs3._ca_pool) is (at_the_fill is not None and at_the_take is not at_the_fill and 1 in cs3._ca_pool)
        cs3.ca_tier_version = at_the_take
        assert cs3.ca_rows_here(1) == [] and cs3._ca_take(1) is None and cs3.stats["ca_pool_hits"] == 0


def test_step2_gate_needs_a_measured_hit_and_the_switch_is_step1_only(monkeypatch):
    """hit_ewma None: gate closed (optional review line adopted); below the break-even: closed; COPY_AHEAD=0: step 1 measures,
    fills nothing. begin's return keeps its step-1 meaning in all three cases."""
    ex = PS.arena(E_ROWS)
    T = 128
    cs = _cs({0: ex, 1: ex})
    ca = _ca(cs, favour=[4, 8, 6])
    assert not ca.begin_window(0, _z(T), None, T, 2, 8, round_no=7)          # hit_ewma None -> no copies, estimate stands
    assert ca._est is not None and cs._ca_pool == {} and cs.stats["ca_pool_rows"] == 0
    ca.hit_ewma = 0.0                                                        # fixture MIN_HIT=0.6, link unmeasured
    ca._est = None
    assert not ca.begin_window(0, _z(T), None, T, 2, 8, round_no=7)
    assert cs._ca_pool == {}
    cs2 = _cs({0: ex, 1: ex})
    ca2 = _ca(cs2, favour=[4, 8, 6])
    ca2.hit_ewma = 1.0
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD", "0")
    assert not ca2.begin_window(0, _z(T), None, T, 2, 8, round_no=7)         # step 1 still measures
    assert ca2.stats["windows"] == 1 and cs2._ca_pool == {}


def test_step2_take_round_reports_the_pool_and_registers_pf_copyahead():
    """The round text carries ``pool:windows/rows``, the round's uplink use is kept for the next round's gate, and the narrow
    round's wall + copy rate land in FEATURE-EFFECT pf-copyahead (soll 550 ms, physics bytes / 25 GB/s)."""
    from flliper.srt import feature_effect as fe

    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    ca = _ca(cs, favour=[4, 8, 6])
    ca.hit_ewma = 1.0
    assert _fill(cs, ca)
    txt = ca.take_round(0.5, wall_ms=500.0, tokens=400, h2d_ms=150.0, cold_mib=2100.0)
    assert ",pool:1/3" in txt and "gain_thr:" in txt
    assert ca._last_busy == 0.5
    rec = fe._FEATURES.get(CA.FIXED_EFFECT)
    assert rec is not None and 500.0 in rec.samples["metric"]
    assert any(abs(g - (2100.0 * 2**20 / 1e9) / 0.150) < 1e-6 for g in rec.samples["gbps"])
    assert any(abs(fl - (2100.0 * 2**20) / (CA.UPLINK_PHYS_GBPS * 1e9) * 1000.0) < 1e-6 for fl in rec.samples["floor_ms"])
    cs2 = _cs({0: ex, 1: ex})
    ca2 = _ca(cs2, favour=[4, 8, 6])
    ca2.hit_ewma = 1.0
    _fill(cs2, ca2)
    txt2 = ca2.take_round(0.5, wall_ms=900.0, tokens=1100)                   # a wide round is no narrow-pass evidence
    assert all(v != 900.0 for v in rec.samples["metric"])


# =====================================================================================================================================
# P-f2 v2 (review 05.11.): the honest gate + guards for the surviving mutants + the pool counters
# =====================================================================================================================================
class _PerTokenGate:
    """Per-token top-1 logits: token t favours ``fav[t % len(fav)]`` (the reviewer's harness shape)."""

    def __init__(self, n, fav):
        self.n, self.fav = n, list(fav)

    def __call__(self, h):
        T = int(h.shape[0])
        lg = torch.zeros(T, self.n)
        for t in range(T):
            lg[t, self.fav[t % len(self.fav)]] = 1.0
        return lg


def _mlp1(n, fav):
    return types.SimpleNamespace(topk=types.SimpleNamespace(topk_config=_cfg(k=1)), gate=_PerTokenGate(n, fav))


def test_pkgf2_gate_measures_what_it_copies():
    """Review F1 (Gefahr 3 -> 1): the gate may open only on the precision of the COLD selection a copy makes. Experts 0,1,2 are
    resident on a card (``host_cpu_rows`` = -1: never copied), 3..7 are cold. The estimate names 0,1,2 (right, but irrelevant) and
    3 (the only cold pick, a MISS -- the round really uses cold 4). An honest gate stays shut; without the cold mask sel_prec
    reads 0.75 (the hot hits), the gate opens and every copy is a miss."""
    rows = [-1, -1, -1, 0, 1, 2, 3, 4]
    arenas = {l: PS.arena(8) for l in range(48)}
    cs = _cs(arenas)
    fills = []
    cs.copy_ahead_fill = lambda layer, r: (fills.append((int(layer), tuple(r))), len(r))[1]
    ca = CA.CopyAheadEstimate(cs, FakeTierMap(48, 8, rows=rows))
    ca.emit = lambda *_a, **_k: None
    ca.layers = {o: GDNLayer(_mlp1(8, [0, 1, 2, 3])) for o in range(48)}
    T = 128
    ids = torch.tensor([0, 1, 2, 4], dtype=torch.int64)[torch.arange(T) % 4].reshape(T, 1)
    for rnd in range(3):
        for l in range(48):
            ca.begin_window(l, _z(T), ids, T, 48, 8, round_no=rnd)
            ca.end_window(l, 25.0)
        ca.take_round(None)
    assert fills == [], f"gate opened on hot-expert hits, copied pure misses: hit_ewma={ca.hit_ewma} fills={fills[:3]}"
    assert ca.hit_ewma == 0.0                                # the cold selection missed 1:1 -- measured honestly


def test_pkgf2_fill_is_capped_at_ahead_n():
    """Mutant guard (Gefahr 1): dropping ``sel[:n]`` in _fill_selection would widen every fill to the whole candidate list.
    T=64, wave 8 -> ahead_n = 2; the estimate names 4 heavy cold experts: a fill may never carry more than 2 rows."""
    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex, 2: ex})
    fills = []
    real_fill = cs.copy_ahead_fill
    cs.copy_ahead_fill = lambda layer, r: (fills.append(len(list(r))), real_fill(layer, r))[1]
    ca = CA.CopyAheadEstimate(cs, FakeTierMap(3, E_ROWS))
    ca.emit = lambda *_a, **_k: None
    ca.layers = {o: GDNLayer(Router(E_ROWS, [4, 5, 6, 7], k=4)) for o in range(3)}
    ca.hit_ewma = 1.0                                        # a measured good selection opens the gate (fixture MIN_HIT 0.6)
    T, n_layers = 64, 3
    ids = torch.tensor([[4, 5, 6, 7]], dtype=torch.int64).expand(T, 4).contiguous()
    for rnd in range(2):
        for l in range(n_layers):
            ca.begin_window(l, _z(T), ids, T, n_layers, 8, round_no=rnd)
            ca.end_window(l, 25.0)
        ca.take_round(0.3, wall_ms=600.0, tokens=T, h2d_ms=100.0, cold_mib=900.0)
    assert fills and all(f <= CA.ahead_n(T, cs.wave) == 2 for f in fills), fills


def test_pkgf2_widening_stops_at_the_cap():
    """Mutant guard (Gefahr 1 via coverage): widening without ``min(MAX_STRIDE, ...)`` doubles past the cap and lands at one
    pair per round again (the 230bu collapse). An over-budget run must settle AT the cap, never above it."""
    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    ca = _ca(cs, favour=[4, 8, 6])
    ca.budget_us = 0.001                                     # nothing fits this budget
    T = 64
    seen = []
    for rnd in range(25):                                    # >= 3 widen decisions (8 rounds each)
        ca.begin_window(0, _z(T), None, T, 2, 8, round_no=rnd)
        ca.begin_window(1, _z(T), torch.tensor([[4, 8, 6]] * T), T, 2, 8, round_no=rnd)
        ca.end_window(1, uplink=25.0)
        ca.take_round(0.4)
        seen.append(ca.stride)
    assert max(seen) <= CA.MAX_STRIDE and ca.stride == CA.MAX_STRIDE, seen


def test_pkgf2_gate_is_shut_before_the_first_measurement():
    """Mutant guard (Gefahr 3): ``hit is None -> open`` copies before any measurement exists. A fresh estimate (hit_ewma None)
    must fill NOTHING; the first EWMA decides."""
    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    ca = _ca(cs, favour=[4, 8, 6])
    fills = []
    cs.copy_ahead_fill = lambda layer, r: (fills.append(int(layer)), len(r))[1]
    assert ca.hit_ewma is None
    _fill(cs, ca)                                            # begin(0): estimate made, gate NOT yet measured
    assert fills == [], fills                                # mutant: fills already here (hit None -> open)
    # a mutant that only removes the None guard falls into float(None) below it: the instrument swallows the error -- the
    # est_failed counter catches that variant too (a silent gate is not an honest gate)
    assert ca.stats["est_failed"] == 0, ca.stats


def test_pkgf2_pool_deltas_and_hit_rate_reach_the_effect_line():
    """Review F4: the EFFECT line carries the honest pool counters as per-round DELTAS plus the pool hit rate
    ``ca_pool_hits / pool_rows`` in the extras (a hits>0 at 1 % must not read green)."""
    from flliper.srt import feature_effect as fe

    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    ca = _ca(cs, favour=[4, 8, 6])
    ca.hit_ewma = 1.0
    cs.stats["ca_pool_hits"], cs.stats["ca_pool_stale"] = 3, 1
    _fill(cs, ca)
    ca.take_round(0.3, wall_ms=600.0, tokens=512, h2d_ms=120.0, cold_mib=1000.0)
    rec = fe._FEATURES.get(CA.FIXED_EFFECT)
    assert rec is not None and int(rec.counters.get("ca_pool_hits", 0)) == 3 and int(rec.counters.get("ca_pool_stale", 0)) == 1
    assert int(rec.counters.get("pool_rows", 0)) >= 1
    v, _why, extra = CA._fixed_verdict(rec, 60.0)
    assert "ca_pool_hit_rate=" in extra
    cs.stats["ca_pool_hits"] = 5                             # +2 hits since the last round: the line shows the DELTA
    _fill(cs, ca)
    seen = []
    import flliper.srt.layers.moe.formhp_copy_ahead as _self
    orig = _self.observe_fixed
    _self.observe_fixed = lambda *a, pool_hits=0, pool_stale=0, **kw: (seen.append((pool_hits, pool_stale)), orig(*a, pool_hits=pool_hits, pool_stale=pool_stale, **kw))[1]
    try:
        ca.take_round(0.3, wall_ms=610.0, tokens=500, h2d_ms=121.0, cold_mib=1000.0)
    finally:
        _self.observe_fixed = orig
    assert seen and seen[-1] == (2, 0)


# =====================================================================================================================================
# P-f2 v3 (Re-Review 05.11., F4'): the honest pool rate + even-stride WARN + the sync-budget guard
# =====================================================================================================================================
def test_pkgf3_pool_used_rate_is_the_honest_half():
    """F4': ``ca_pool_hits`` counts rows of a TAKEN entry (an entry is consumed whole) -- the rate against it is ~1.0 at ANY
    estimate quality. The honest numerator is ``ca_pool_used`` (rows of the entry THIS call streams). Pooled 2 rows, the wave
    needs 1 => used/pool_rows = 0.50, not 1.00."""
    import time as _time  # noqa: F401  (parity with the guard below; no sleep here)
    from flliper.srt import feature_effect as fe

    ex0, ex1 = PS.arena(E_ROWS), [PS.expert(100 + i) for i in range(E_ROWS)]
    cs = _cs({0: ex0, 1: ex1})
    ca = _ca(cs, favour=[4, 8], k=2)
    ca.hit_ewma = 1.0
    assert _fill(cs, ca) and cs.stats["ca_pool_hits"] == 0
    assert ca.pool_rows == 2 and 1 in cs._ca_pool and sorted(cs._ca_pool[1][0]) == [4, 8]
    T = 128
    h1, slots1, w1 = _routed_window(3, T, [4])                  # the wave streams row 4 only; row 8 crossed for nothing
    cs(1, h1, slots1, w1)
    assert cs.stats["ca_pool_used"] == 1 and cs.stats["ca_pool_hits"] == 2
    rec0 = fe._FEATURES.get(CA.FIXED_EFFECT)
    before = dict(rec0.counters) if rec0 is not None else {}
    ca.take_round(0.3, wall_ms=600.0, tokens=512, h2d_ms=150.0, cold_mib=1000.0)
    rec = fe._FEATURES.get(CA.FIXED_EFFECT)
    used = int(rec.counters.get("ca_pool_used", 0)) - int(before.get("ca_pool_used", 0))
    rows = int(rec.counters.get("pool_rows", 0)) - int(before.get("pool_rows", 0))
    hits = int(rec.counters.get("ca_pool_hits", 0)) - int(before.get("ca_pool_hits", 0))
    assert used == 1 and rows == 2 and hits == 2                # the line carries used AND hits: 0.50 rate, 2 fresh rows taken
    _v, _w, extra = CA._fixed_verdict(rec, 60.0)
    assert "ca_pool_used=" in extra and "ca_pool_hit_rate=" in extra


def test_pkgf3_even_stride_from_env_warns(monkeypatch, caplog):
    """Small carry-along: an EVEN stride hits only a SUBSET of the 3 x GDN + 1 x attention layer types (period 4). The default
    and the cap are odd; a hand-set even value must say so (never silently)."""
    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_STRIDE", "6")
    with caplog.at_level(logging.INFO, logger=CA.__name__):
        _ca(cs, favour=[4, 8, 6])
    assert any("EVEN stride 6" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_STRIDE", "7")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=CA.__name__):
        _ca(cs, favour=[4, 8, 6])
    assert not any("EVEN stride" in r.getMessage() for r in caplog.records)


def test_pkgf3_sync_waits_stay_out_of_py_us(monkeypatch):
    """Wächter (re-review Mutant F3 "Sync zurück in py_us", der auf der CPU äquivalent überlebte): a fake event whose
    synchronize() sleeps 30 ms must land in sync_us and NOT in py_us (the budget input)."""
    import time as _time

    ex = PS.arena(E_ROWS)
    cs = _cs({0: ex, 1: ex})
    ca = _ca(cs, favour=[4, 8, 6])
    real = CA._to_host

    class _Sluggish:
        def synchronize(self):
            _time.sleep(0.03)

    def slow(t):
        host, _ev = real(t)
        return host, _Sluggish()                                # every measured wait becomes a real 30 ms sleep

    monkeypatch.setattr(CA, "_to_host", slow)
    T = 128
    t0 = _time.perf_counter()
    ca.begin_window(0, _z(T), None, T, 2, 8, round_no=1)
    ca.begin_window(1, _z(T), torch.tensor([[4, 8, 6]] * T), T, 2, 8, round_no=1)
    ca.end_window(1, uplink=25.0)                               # syncs THIS window's count + the estimate's counts: 2 waits
    dt = (_time.perf_counter() - t0) * 1e6
    txt = ca.take_round()
    sy = int(txt.split(",sync_us:")[1].split(",")[0])
    py = int(txt.split(",py_us:")[1].split(",")[0])
    assert sy >= 50000.0, txt                                   # >= 2 x 30 ms of waits, measured apart
    assert py <= max(5000.0, 0.25 * dt), txt                    # the budget sees dispatch, never the wait
