# SPDX-License-Identifier: Apache-2.0
"""formhp-heatfix-1030 -- the SwapTuner under the heat split (HOSTEXP-31-8-1030), CPU only.

formb206 (12725d328, FLLIPER_FORMHP_SWAP_HEAT_SPLIT=1, PREFILL_HEAT_W=0): the tuner's re-rank blocks were thin bs1 DECODE blocks.
Their block-to-block correlation measures the token-scale burst of one sequence: decay_per_round 0.642, memory_rounds 2.8;
cost_lookup_host 21.4 us > peer 17.3 us (a mean over few host lookups that carries the host's fixed share and its zero-copy work
for CPU experts) -> gap_host_peer inf -> every expert once promoted host<->peer counts as an unpaid promotion forever (the
reversing guard), the 5090 serves 8 instead of 31 experts per round, decode bs1 25.2 instead of 16 ms.

Pinned here (danger directions):
* thin bs1 decode blocks + prefill windows (the formb206 case, :func:`_befund`): decay >= 0.9 and gap_host_peer finite. On the
  12725d328 code (the mutant: the old behaviour) the same scenario gives decay < 0.9 and gap inf -- run this file with
  PYTHONPATH on a 12725d328 tree or with FLLIPER_FORMHP_SWAP_HEATFIX=0 and the ``*_fixed`` tests go red;
* the prices never invert the tier order (c_host <= c_peer <= c_cpu), a gap is never inf;
* a 1-6 pair job does not inflate swap_cost by the job's whole busy-round slowdown;
* a multi-seat decode window is never a prompt (door floor), in the numpy and the native path alike;
* victim_heat orders what the decode heat has not seen by the prefill routing, and never lets it override the decode heat;
* the master Notaus restores the 12725d328 form part for part.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_tune as tune  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PARTS = ("FLLIPER_FORMHP_SWAP_TUNE_BLOCK_MIN", "FLLIPER_FORMHP_SWAP_TUNE_DECAY_FLOOR", "FLLIPER_FORMHP_SWAP_TUNE_MARGINAL",
         "FLLIPER_FORMHP_SWAP_TUNE_JOB_FLOOR", "FLLIPER_FORMHP_SWAP_PROMPT_FLOOR", "FLLIPER_FORMHP_SWAP_VICTIM_PREFILL_W",
         "FLLIPER_FORMHP_SWAP_HEAT_SPLIT", "FLLIPER_FORMHP_SWAP_PREFILL_HEAT_W", "FLLIPER_FORMHP_PLACE_COST_ON")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    # the master FLLIPER_FORMHP_SWAP_HEATFIX is NOT reset: FLLIPER_FORMHP_SWAP_HEATFIX=0 on the command line is the mutant run
    for k in PARTS:
        monkeypatch.delenv(k, raising=False)
    yield


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self):
        return self.t


# ---------------------------------------------------------------------------------------------------------------------------
# the formb206 case: 4 layers x 512 experts, the 5090 holds the COLDEST 160 of each layer (the state formb206 settled in), bs1
# decode (9 rows x top 8 = 72 lookups per layer window) routed by a persistent popularity with a token-scale burst on top
# (log-popularity = slow AR(1) 0.995 + fast AR(1) 0.5, sigma 1.5 -- a two-timescale model that reproduces formb206's 0.642 /
# 2.8 rounds with the old blocks), a re-rank (plan_prologue) every 2 rounds, a 20k-lookup prefill window per layer every 25
# rounds (observe_prefill_row, the heat split on), the graph clock with formb206's prices every 10 rounds, small jobs.
# ---------------------------------------------------------------------------------------------------------------------------
L_B, E_B, K_B, ROWS_B = 4, 512, 8, 9
CAP_B = {TIER_HOST: 160, TIER_PEER1: 96, TIER_PEER2: 96, TIER_CPU: 160}


def _befund(rounds: int = 900, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.6, (L_B, E_B))
    order = np.argsort(base, axis=1)  # coldest first -> the 5090 holds the coldest 160 (formb206: host_experts_med 8)
    tabs = TierTables.initial(L_B, E_B, CAP_B, order=order)
    s = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    clk = Clock()
    ex = sc.CascadeExecutor(tabs, s.executor_config(), s, clock=clk, top_k=K_B)
    tn = ex.tuner
    if hasattr(tn, "marginal_fn"):
        tn.marginal_fn = lambda: None  # no FORMHP-TIER-COST recorder in the unit: the means (the formb206 instrument)
    z, f = base.copy(), np.zeros((L_B, E_B))
    pf_base = rng.normal(0.0, 1.6, (L_B, E_B))
    for r in range(rounds):
        f = 0.5 * f + math.sqrt(1 - 0.25) * 1.5 * rng.normal(size=f.shape)
        z = 0.995 * z + 0.005 * base + math.sqrt(1 - 0.995 ** 2) * 0.3 * rng.normal(size=z.shape)
        p = np.exp(z + f)
        p /= p.sum(axis=1, keepdims=True)
        rows = np.stack([rng.multinomial(ROWS_B * K_B, p[l]) for l in range(L_B)]).astype(np.float64)
        clk.t += 0.025
        ex.observe_rows(rows)
        tn.on_tick(clk.t, busy=(r % 10) < 3)
        if r % 25 == 7:
            pp = np.exp(pf_base)
            pp /= pp.sum(axis=1, keepdims=True)
            for l in range(L_B):
                ex.observe_prefill_row(l, rng.multinomial(20000, pp[l]).astype(np.float64))
        if r % 10 == 9:
            # formb206: host_tier 6.63 ms per round (fixed share + zero-copy CPU work), peer / cpu round trips per layer
            tn.on_clock({"span_ms": 25.0, "host_tier_ms": 0.138 * L_B, "peer_rtt_layer_us": 200.0, "cpu_rtt_layer_us": 1700.0,
                         "layers": L_B})
            tn.on_commit(3, 0.0004)  # a 3-pair job (formb206: 0-6 pairs per job)
        if r % 2 == 1:
            ex.plan_prologue(urgent=False, peers_only=False, unbounded=False)
    return ex


@pytest.fixture(scope="module")
def befund_fixed():
    return _befund()


def test_befund_decay_keeps_a_usable_memory_fixed(befund_fixed):
    tn = befund_fixed.tuner
    d = tn.decay_per_round()
    assert d.value >= 0.9, tn.line()
    assert tn.memory_rounds() >= 10.0, tn.line()


def test_befund_gap_host_peer_is_finite_fixed(befund_fixed):
    tn = befund_fixed.tuner
    for r in tune.ROUTES:
        g = tn.gap(r).value
        assert math.isfinite(g) and g > 0.0, (r, tn.line())


def test_befund_measured_decay_itself_is_the_persistent_component_fixed(befund_fixed):
    """Not the floor carrying it: the pooled decode blocks measure the slow component (>= 0.95)."""
    tn = befund_fixed.tuner
    assert tn.decay_measured() is not None and tn.decay_measured() >= 0.95, tn.line()
    assert tn.decay_per_round().source == "measured"


def test_befund_old_form_reproduces_formb206(monkeypatch):
    """The scenario is the formb206 defect: with the master Notaus (the 12725d328 code path) decay < 0.9 (memory ~3 rounds),
    the host's mean price above the peer's and gap_host_peer inf."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HEATFIX", "0")
    tn = _befund().tuner
    assert tn.decay_per_round().value < 0.9 and tn.memory_rounds() < 6.0, tn.line()
    assert tn.cost_lookup(0) > tn.cost_lookup(1), tn.line()
    assert math.isinf(tn.gap("host_peer").value), tn.line()


def test_befund_tune_line_names_the_new_quantities(befund_fixed):
    line = befund_fixed.tuner.line()
    for k in ("decay_raw=", "decay_floor=", "block_min_per_expert=2", "cost_marg_host_us=", "cost_src=mean", "order=on",
              "commit_jobs=", "job_floor=on", "prompt_floor="):
        assert k in line, (k, line)
    # the old fields keep their names and meaning (propose_formhp parses cost_lookup_*_us=...(measured))
    assert "cost_lookup_host_us=" in line and "decay_per_round=" in line


# ---------------------------------------------------------------------------------------------------------------------------
# prices: marginal, tier order invariant, never inf
# ---------------------------------------------------------------------------------------------------------------------------
def _tuner(**fix):
    s = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    t = tune.SwapTuner(s, layers=4)
    tune.unregister(t)
    t.fix.update(fix)
    return t


def _priced(t, host_us, peer_us, cpu_us):
    """c_sum / n_sum as on_clock leaves them: mean per-lookup costs."""
    t.c_sum = {0: host_us * 1e-6, 1: peer_us * 1e-6, 2: cpu_us * 1e-6}
    t.n_sum = {0: 1.0, 1: 1.0, 2: 1.0}
    t.on_commit(96, 96 * 4.5e-5)


def test_formb206_means_take_the_seed_gap_not_inf():
    t = _tuner()
    t.marginal_fn = lambda: None
    _priced(t, 21.4, 17.3, 58.3)
    c, src = t.tier_costs()
    assert src == "mean" and c[0] <= c[1] <= c[2]
    g = t.gap("host_peer")
    assert g.source == "seed" and g.value == pytest.approx(11.5)


def test_the_tier_cost_fit_is_the_marginal_price():
    t = _tuner()
    t.marginal_fn = lambda: {0: (2.244e-6, "fit"), 1: (7.49e-6, "fit"), 2: (60.0e-6, "fit")}
    _priced(t, 21.4, 17.3, 58.3)
    c, src = t.tier_costs()
    assert src == "fit" and c[0] == pytest.approx(2.244e-6) and c[1] == pytest.approx(7.49e-6)
    assert t.gap("host_peer").source == "measured"
    assert t.gap("host_peer").value == pytest.approx(4.5e-5 / (7.49e-6 - 2.244e-6))


@pytest.mark.parametrize("seed", range(20))
def test_prices_never_invert_the_tier_order_and_gaps_stay_finite(seed):
    rng = np.random.default_rng(seed)
    t = _tuner()
    fit = rng.uniform(0.1, 80.0, 3) * 1e-6
    t.marginal_fn = (lambda: {k: (float(fit[k]), "fit") for k in range(3)}) if seed % 2 else (lambda: None)
    _priced(t, *rng.uniform(0.1, 80.0, 3))
    c, _src = t.tier_costs()
    assert c[0] <= c[1] + 1e-15 and c[1] <= c[2] + 1e-15
    for r in tune.ROUTES:
        assert math.isfinite(t.gap(r).value)


def test_marginal_off_is_the_old_mean_and_inf():
    t = _tuner(marginal=False)
    t.marginal_fn = lambda: {0: (2e-6, "fit"), 1: (7e-6, "fit"), 2: (60e-6, "fit")}
    _priced(t, 21.4, 17.3, 58.3)
    c, src = t.tier_costs()
    assert src == "mean" and c == {k: pytest.approx(v) for k, v in {0: 21.4e-6, 1: 17.3e-6, 2: 58.3e-6}.items()}
    assert math.isinf(t.gap("host_peer").value)


def test_tier_cost_marginal_reads_the_recorder_fit_then_the_store_entry():
    from flliper.srt import formhp_tier_cost as tc

    rec = tc.TierCostRecorder("k", layers=2, top_k=8, max_decode_rows=8, every=1, path="/nonexistent/x.json",
                              previous={"host": {"fixed_us": 40.0, "per_expert_us": 2.0}, "peer": {"per_expert_us": 7.0},
                                        "cpu": {"per_expert_us": 55.0}})
    for p, d, y in ((1.0, 3.0, 46.0), (1.0, 5.0, 50.0), (1.0, 9.0, 58.0), (0.5, 2.0, 24.0)):
        rec.fits["host"].add(p, d, y)
    tc.arm(rec)
    try:
        got = tune.tier_cost_marginal()
        assert got[0][1] == "fit" and got[0][0] == pytest.approx(2.0e-6, rel=1e-6)
        assert got[1] == (pytest.approx(7e-6), "kept") and got[2] == (pytest.approx(55e-6), "kept")
    finally:
        tc.disarm()
    assert tune.tier_cost_marginal() is None


# ---------------------------------------------------------------------------------------------------------------------------
# swap_cost: a small job does not carry the whole busy-round slowdown
# ---------------------------------------------------------------------------------------------------------------------------
def _jobbed(t):
    now, prev_busy = 0.0, False
    for r in range(200):
        now += 0.030 if prev_busy else 0.020  # a round with a job in flight is 10 ms slower (on_tick: busy = the round
        prev_busy = r % 4 == 0  # that ENDS at the next boundary)
        t.on_tick(now, busy=prev_busy)
    for _ in range(50):
        t.on_commit(3, 3 * 2e-5)


def test_job_floor_charges_the_overhead_over_the_jobs_capacity():
    old, new = _tuner(job_floor=False), _tuner()
    _jobbed(old)
    _jobbed(new)
    ov_old, ov_new = old.staging_overhead(), new.staging_overhead()
    assert ov_old > 1e-3 and ov_old == pytest.approx(ov_new * 96 / 3)
    assert new.swap_cost().value < 0.1 * old.swap_cost().value


def test_job_floor_leaves_full_jobs_alone():
    a, b = _tuner(job_floor=False), _tuner()
    for t in (a, b):
        now, prev_busy = 0.0, False
        for r in range(100):
            now += 0.03 if prev_busy else 0.02
            prev_busy = bool(r % 2)
            t.on_tick(now, busy=prev_busy)
        t.on_commit(200, 0.004)
    assert a.staging_overhead() > 0 and a.staging_overhead() == pytest.approx(b.staging_overhead())


# ---------------------------------------------------------------------------------------------------------------------------
# prompt floor: a multi-seat decode window is never a prompt
# ---------------------------------------------------------------------------------------------------------------------------
def _thin_tuner(t):
    t.decode_lookups, t.decode_windows = 72.0 * 100, 100  # bs1
    t.rho1_sum, t.rho2_sum, t.rho_n, t.block_rounds_sum, t.blocks_n = 1.0, 0.41, 1, 2, 1  # decay 0.64 (formb206)


def test_prompt_threshold_never_below_the_door():
    t = _tuner(decay_floor=False)
    _thin_tuner(t)
    assert t.seed_threshold().value < 6 * 9 * 8  # formb206: 133.6 -- a bs6 window (432 lookups) would be a prompt
    t.max_window_lookups = 64 * 8
    assert t.seed_threshold().value == 512.0 and t.seed_threshold().source == "floor"
    t.fix["prompt_floor"] = False
    assert t.seed_threshold().value < 432


def _seat_exec(native: bool, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_OBSERVE_CPP", "1" if native else "0")
    L, E = 2, 16
    tabs = TierTables.initial(L, E, {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4})
    s = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    ex = sc.CascadeExecutor(tabs, s.executor_config(), s, clock=Clock(), top_k=8)
    ex.tuner.fix["decay_floor"] = False
    _thin_tuner(ex.tuner)
    ex.tuner.max_window_lookups = 64 * 8
    return ex


@pytest.mark.parametrize("native", [False, True])
def test_a_bs6_decode_window_is_not_a_prompt(native, monkeypatch):
    from flliper.srt.layers.moe import formhp_plan_cpp as pc

    if native and not pc.enabled():
        pytest.skip("plan library not available: the numpy path is the only path")
    ex = _seat_exec(native, monkeypatch)
    rows = np.zeros((2, 16))
    rows[:, :12] = 36.0  # 432 lookups per layer = 6 seats x 9 rows x top 8
    before = dict(ex.tier_lookups)
    ex.observe_rows(rows)
    assert ex.seeds == 0
    assert sum(ex.tier_lookups.values()) - sum(before.values()) == 2 * 432  # counted as decode
    assert np.array_equal(ex.heat_fresh_dec, rows)


def test_a_bs6_decode_window_was_a_prompt_without_the_floor(monkeypatch):
    ex = _seat_exec(False, monkeypatch)
    ex.tuner.fix["prompt_floor"] = False
    rows = np.zeros((2, 16))
    rows[:, :12] = 36.0
    ex.observe_rows(rows)
    assert ex.seeds == 2  # the 12725d328 form: the cosine reset of the usage on a decode window


# ---------------------------------------------------------------------------------------------------------------------------
# decay: the pooled decode blocks and the floor
# ---------------------------------------------------------------------------------------------------------------------------
def test_blocks_are_pooled_until_block_min_lookups_per_expert():
    t = _tuner()
    c = np.zeros((4, 512))
    c[:, :72] = 1.0  # 72 lookups per layer = one bs1 round
    for i in range(14):
        t.on_block(c, 1)
    assert t.blocks_n == 0 and t._pend_rounds == 14  # 14 x 72 = 1008 < 2 x 512
    t.on_block(c, 1)
    assert t.blocks_n == 1 and t.block_rounds_sum == 15 and t._pend is None and t.pooled_blocks == 15


def test_block_min_zero_is_every_rerank_block():
    t = _tuner(block_min=0.0)
    c = np.ones((4, 512))
    t.on_block(c, 2)
    assert t.blocks_n == 1 and t.block_rounds_sum == 2


def test_decay_floor_is_the_named_seed():
    t = _tuner()
    _thin_tuner(t)
    fl = 0.7 ** (1 / 4.0)
    assert t.decay_measured() == pytest.approx(0.41 ** 0.5)
    assert t.decay_per_round().value == pytest.approx(fl) and t.decay_per_round().source == "floor"
    t.fix["decay_floor"] = False
    assert t.decay_per_round().value == pytest.approx(0.41 ** 0.5) and t.decay_per_round().source == "measured"


def test_a_measured_decay_above_the_floor_stands():
    t = _tuner()
    t.rho1_sum, t.rho2_sum, t.rho_n, t.block_rounds_sum, t.blocks_n = 1.0, 0.9, 1, 15, 1
    assert t.decay_per_round().source == "measured" and t.decay_per_round().value == pytest.approx(0.9 ** (1 / 15))


# ---------------------------------------------------------------------------------------------------------------------------
# victim_heat: a tragfähige heat after the first prefill
# ---------------------------------------------------------------------------------------------------------------------------
def _victim_exec():
    L, E = 1, 16
    tabs = TierTables.initial(L, E, {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4})
    s = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    return sc.CascadeExecutor(tabs, s.executor_config(), s, clock=Clock(), top_k=8)


def test_victim_heat_orders_unseen_experts_by_the_prefill_prior():
    ex = _victim_exec()
    dec = np.zeros(16)
    dec[[0, 1]] = 3.0  # a few decode rounds: two experts seen
    ex.observe_row(0, dec)
    pf = np.zeros(16)
    pf[[2, 3]] = 5000.0  # the first prefill routed 2 and 3
    pf[[4]] = 100.0
    ex.observe_prefill_row(0, pf)
    v = ex.victim_heat()[0]
    assert v[0] > v[2] and v[1] > v[3]  # the decode heat is not overridden
    assert v[2] > v[4] > v[5] == 0.0  # what decode has not seen is ordered by the prefill routing, not tied at zero


def test_victim_heat_prior_off_is_the_old_max_of_shares(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_VICTIM_PREFILL_W", "0")
    ex = _victim_exec()
    dec = np.zeros(16)
    dec[[0, 1]] = 3.0
    ex.observe_row(0, dec)
    pf = np.zeros(16)
    pf[[2, 3]] = 5000.0
    ex.observe_prefill_row(0, pf)
    v = ex.victim_heat()[0]
    assert v[2] == v[5] == 0.0


def test_the_weight_of_the_prompt_in_the_refill_is_a_run_time_switch(monkeypatch):
    """nemochonk-1223 (the Qwen chain): the 5090's lent places are filled again behind a prefill in the order of victim_heat; how much the prompt just read
    weighs in it is measured there in ONE boot -- the switch is taken by the running server and read at every call."""
    from flliper.srt import formhp_pf2b_switches as sw

    assert "FLLIPER_FORMHP_SWAP_VICTIM_PREFILL_W" in sw.NAMES
    ex = _victim_exec()
    dec, pf = np.zeros(16), np.zeros(16)
    dec[0], dec[1:5] = 60.0, 10.0        # the last topic: one expert in most rows, four in some
    pf[8:12] = 1000.0                    # the prompt just read: four others
    ex.observe_row(0, dec)
    ex.observe_prefill_row(0, pf)
    first = lambda w, k: (monkeypatch.setenv("FLLIPER_FORMHP_SWAP_VICTIM_PREFILL_W", str(w)), set(np.argsort(-ex.victim_heat()[0], kind="stable")[:k]))[1]  # noqa: E731
    assert first(0.1, 5) == {0, 1, 2, 3, 4}      # today: what is refilled first is the last topic's
    assert first(1.0, 5) == {0, 8, 9, 10, 11}    # the prompt's come before the last topic's weak ones, its strongest stays
    assert first(0.1, 5) == {0, 1, 2, 3, 4}      # and back, no restart


def test_victim_heat_without_prefill_is_unchanged():
    a = _victim_exec()
    dec = np.arange(16, dtype=np.float64)
    a.observe_row(0, dec)
    exp = np.maximum(a._row_share(a.heat_fresh), a._row_share(a.heat))
    assert np.array_equal(a.victim_heat(), exp)


# ---------------------------------------------------------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------------------------------------------------------
def test_defaults_on():
    f = tune.heatfix_switches()
    assert f == {"block_min": 2.0, "decay_floor": True, "marginal": True, "job_floor": True, "prompt_floor": True}
    assert sc.victim_prefill_w() == 0.1


def test_master_notaus_turns_every_part_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HEATFIX", "0")
    assert tune.heatfix_switches() == {"block_min": 0.0, "decay_floor": False, "marginal": False, "job_floor": False,
                                       "prompt_floor": False}
    assert sc.victim_prefill_w() == 0.0


def test_each_part_has_its_own_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_TUNE_BLOCK_MIN", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_TUNE_MARGINAL", "0")
    f = tune.heatfix_switches()
    assert f["block_min"] == 0.0 and not f["marginal"] and f["decay_floor"] and f["job_floor"] and f["prompt_floor"]


def test_wiring_sets_the_door_floor_from_the_runtime_door():
    """formhp_construct._wire_cascade: max_window_lookups = cpu_tier.max_rows x top_k (the prefill/decode split of
    FormhpHostRuntime), the geometry's max_decode_rows when the runtime has no door."""
    import inspect

    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc._wire_cascade)
    assert "max_window_lookups" in src and "cpu_tier" in src and "max_decode_rows" in src
