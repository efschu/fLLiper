# SPDX-License-Identifier: Apache-2.0
"""formhp-zcstage-1103 (package Z, Basalt staged share verify.cpp:742-786): per decode window k of the door's m distinct CPU misses go to the
5090 zero-copy, k = argmin max(door DRAM time, 5090 link time) from a per-layer cost row the captured split kernel reads.

Repro numbers (230bd GRAPHCLOCK under load + cpulimit-wirkung-1103 TIER-COST): door 64.3 + 79.9 us/expert, ~5 distinct door rows a
layer window, the 5090 done after ~120 us a layer (host_tier 4.8-5.7 ms / 48), zero-copy 2.76 MB at 24.7 GB/s alone (112 us + compute),
26.5 GB/s shared uplink (104 us/expert). CPU only, one file, never -n.
"""

from __future__ import annotations

import os
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as A  # noqa: E402
from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

N_EMBD, N_FF = 2560, 640


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_ZC_STAGE", "FLLIPER_FORMHP_ZC_STAGE_MIN_GAIN_US"):
        monkeypatch.delenv(k, raising=False)


def _row(cpu_fix=64.3, cpu_e=79.9, gpu_base=120.0, gpu_e=133.0, other_up=0.0, up_e=104.0, gain=0.0, on=True):
    return Z.stage_cost_row(cpu_fix_us=cpu_fix, cpu_e_us=cpu_e, gpu_base_us=gpu_base, gpu_e_us=gpu_e, other_up_us=other_up, up_e_us=up_e,
                            min_gain_us=gain, on=on)


def _brute(m, s, c, zm, par):
    p = [int(x) for x in par]
    best, kb = None, 0
    for k in range(0, min(c, max(0, min(zm, Z.ZC_ZMAX_CAP) - s)) + 1):
        door = p[0] + (m - k) * p[1] if m - k > 0 else 0
        j = s + k
        gpu = p[2] + (max(j * p[3], p[4] + j * p[5]) if j > 0 else 0)
        t = max(door, gpu)
        if best is None or t < best:
            best, kb = t, k
    return kb


# -- the k rule ------------------------------------------------------------------------------------------------------------------
def test_repro_230bd_bs6_window_stages_one_of_five_door_rows():
    # door(0) = 64.3 + 5 x 79.9 = 463.8 us; k=1: door 384.0, 5090 120 + 133 = 253 -> 384 us (-17 % of the layer's door path);
    # k=2: door 304.0 but the 5090 120 + 2 x 133 = 386 -> worse
    assert Z.stage_pick(5, 0, 5, 16, _row()) == 1


def test_peers_on_the_shared_uplink_can_cancel_the_share():
    # 7 door rows: k=2 (463.8 us vs 623.6); the 3080s' four planned zero-copy rows of the layer hold the uplink 4 x 104 us -> the 5090
    # would finish after the door even at k=1 (120 + 520 = 640 us) -> k=0
    assert Z.stage_pick(7, 0, 7, 16, _row()) == 2
    assert Z.stage_pick(7, 0, 7, 16, _row(other_up=208.0)) == 2
    assert Z.stage_pick(7, 0, 7, 16, _row(other_up=416.0)) == 0


def test_bs1_window_stages_nothing():
    # one door row: the door finishes at 144 us, the 5090 alone already needs 120 + 133 -> no gain
    assert Z.stage_pick(1, 0, 1, 16, _row()) == 0


def test_min_gain_hysteresis_and_off_word():
    # m=2: door 224 us vs k=1 max(144, 253) = 253 -> no gain at all; m=4: door 384 vs k=1 max(304, 253) = 304 (-80 us)
    assert Z.stage_pick(2, 0, 2, 16, _row()) == 0
    assert Z.stage_pick(4, 0, 4, 16, _row()) == 1
    assert Z.stage_pick(4, 0, 4, 16, _row(gain=100.0)) == 0
    assert Z.stage_pick(4, 0, 4, 16, _row(on=False)) == 0


def test_workspace_room_and_candidate_cap():
    cheap = _row(gpu_base=0.0, gpu_e=1.0, up_e=1.0, cpu_e=900.0)
    assert Z.stage_pick(10, 15, 10, 16, cheap) == 1          # z_max 16 with 15 owner rows present: one slot left
    assert Z.stage_pick(10, 16, 10, 16, cheap) == 0
    assert Z.stage_pick(300, 0, Z.STAGE_CAND + 1, 64, cheap) == 0   # a prefill-size window stages none


def test_k_is_the_brute_force_balance():
    rng = np.random.default_rng(3)
    for _ in range(400):
        par = _row(cpu_fix=rng.uniform(0, 150), cpu_e=rng.uniform(40, 200), gpu_base=rng.uniform(0, 400), gpu_e=rng.uniform(60, 400),
                   other_up=rng.uniform(0, 400), up_e=rng.uniform(60, 300))
        m = int(rng.integers(0, 20))
        s = int(rng.integers(0, 6))
        c = int(rng.integers(0, m + 1))
        assert Z.stage_pick(m, s, c, 16, par) == _brute(m, s, c, 16, par)


# -- the split twin --------------------------------------------------------------------------------------------------------------
def test_split_stages_the_heaviest_valid_door_rows_and_keeps_every_other_owner():
    cs = np.array([[3, 5, 7, 1], [3, 5, 2, 6], [3, 4, 4, 6], [-1, 9, 6, 8]], dtype=np.int32)
    own = np.zeros(12, dtype=np.int8)
    own[1], own[2] = 1, 2                     # row 1: the 5090's owner row, row 2: a 3080's
    ok = np.ones(12, dtype=np.int8)
    ok[6] = 0                                 # row 6 (3 lookups) is not valid on the card: never staged, the door keeps it
    par = _row(gpu_base=0.0, gpu_e=100.0, up_e=50.0, cpu_e=120.0, cpu_fix=50.0)
    door, zc, n, k, m, s = Z.split_stage_reference(cs, own, ok, par, 12, 16)
    assert (m, s) == (7, 1)                   # door rows 3 4 5 6 7 8 9, owner row 1
    assert k == Z.stage_pick(7, 1, 6, 16, par) and k >= 2
    # staged: row 3 (3 lookups), then rows 4 / 5 (2 each, lower first)
    order = [3, 4, 5, 7, 8, 9][:k]
    for r in order:
        assert (door == r).sum() == 0 and (zc == r).sum() == (cs == r).sum()
    assert (door == 6).sum() == 3 and (zc == 6).sum() == 0
    assert (zc == 1).sum() == 1 and (door == 1).sum() == 0
    assert (zc == 2).sum() == 0 and (door == 2).sum() == 0     # the 3080's row leaves the door and is never the 5090's
    assert n == int((zc >= 0).sum())


def test_split_without_gain_is_the_owner_table_split():
    cs = np.array([[3, 1], [4, -1]], dtype=np.int32)
    own = np.array([0, 1, 0, 0, 0, 0], dtype=np.int8)
    door, zc, n, k, m, s = Z.split_stage_reference(cs, own, np.ones(6, np.int8), _row(), 6, 16)
    want_door, want_zc = Z.host_split_reference(own, cs)
    assert k == 0 and np.array_equal(door, want_door) and np.array_equal(zc, want_zc) and n == 1


# -- the host runtime (CPU world: the twin) --------------------------------------------------------------------------------------
def _expert(g):
    gu = torch.randint(0, 256, (2 * N_FF, N_EMBD // 64, 36), dtype=torch.uint8, generator=g)
    dn = torch.randint(0, 256, (N_EMBD, N_FF // 64, 36), dtype=torch.uint8, generator=g)
    return A.ExpertGGML(gu.contiguous(), dn.contiguous(), 0.02, 0.03, 0.05)


def _host(R=6, unmapped=()):
    g = torch.Generator().manual_seed(1)
    ar = {l: [_expert(g) for _ in range(R)] for l in range(2)}
    bad = {ar[l][r].gu.data_ptr() for l, r in unmapped}
    return Z.ZcHost(ar, device="cpu", layers=2, hidden=N_EMBD, top_k=4, max_rows=6, ptr_fn=lambda p: 0 if p in bad else p)


def _cheap(zc):
    zc._stage_measured = True   # as after the first plan with a measured door fit
    zc.stage_par_h[:] = _row(gpu_base=0.0, gpu_e=10.0, up_e=10.0, cpu_e=500.0)
    zc._push_tables()


def test_host_split_stages_counts_and_a_rewrite_withdraws_the_row():
    zc = _host(unmapped=[(0, 5)])
    assert zc.stage and int(zc.zc_ok[0, 5]) == 0 and int(zc.zc_ok[0, 2]) == 1
    _cheap(zc)
    cs = torch.tensor([[2, 2, 5, -1], [2, 3, 5, -1], [5, 5, 5, 5]], dtype=torch.int32)
    door, mine = zc.split(0, cs)
    assert int((door == 2).sum()) == 0 and int((mine == 2).sum()) == 3
    assert int((door == 5).sum()) == 6 and int((mine == 5).sum()) == 0   # not mappable: the door keeps it
    assert [int(x) for x in zc.stage_stats[0]] == [1, 3, 2, 0]              # windows, door rows m, staged k, owner rows s
    zc.row_rewritten(0, 2, zc.arenas[0][2])
    door, mine = zc.split(0, cs)
    assert int((door == 2).sum()) == 3 and int((mine == 2).sum()) == 0
    snap = zc.stage_snapshot()
    assert snap is None                                  # the first call queues the copy
    snap = zc.stage_snapshot()
    assert snap is not None and snap["windows"] == 2.0 and snap["k_mean"] == 1.5
    assert "stage=on" in zc.stage_part() and "staged_k=1.50" in zc.stage_part()


def test_switch_off_keeps_the_old_split(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_STAGE", "0")
    zc = _host()
    assert not zc.stage and "stage=off" in zc.stage_part()
    _cheap(zc)
    cs = torch.tensor([[2, 2, 2, 2], [3, 3, 3, 3]], dtype=torch.int32)
    door, mine = zc.split(0, cs)
    assert int((door == 2).sum()) == 4 and int((mine >= 0).sum()) == 0


def test_cost_rows_price_the_peers_on_the_uplink_and_follow_the_measurement():
    zc = _host()
    zc.model.compute_us[Z.OWNER_CPU] = 79.9
    zc.model.base_ms[Z.OWNER_CPU] = 0.0643
    zc._fill_stage_rows([2, 0])
    assert zc.stage_par_h[0][Z.P_ON] == 0                # seeds only: not armed before a plan brought a measured door fit
    zc._stage_measured = True
    zc._fill_stage_rows([2, 0])
    p0, p1 = zc.stage_par_h[0], zc.stage_par_h[1]
    up = int(round(2_764_800 / (Z.MEASURED_UPLINK_GBPS * 1e3) * 1e3))
    assert p0[Z.P_OTHER_UP] == 2 * up and p1[Z.P_OTHER_UP] == 0 and p0[Z.P_UP_E] == up
    assert p0[Z.P_CPU_FIX] == 64300 and p0[Z.P_CPU_E] == 79900 and p0[Z.P_ON] == 1
    link = 2_764_800 / (Z.MEASURED_HOST_GBPS * 1e3) + 4.0
    assert abs(p0[Z.P_GPU_E] / 1e3 - link) < 0.01          # no measurement yet: the link physics
    # a GRAPHCLOCK sample: host_tier 4.8 ms with 0.4 ms of ZC over 2 layers, 2 rows a window computed -> 100 us/row is BELOW the link
    # physics, the row keeps the physics; the 5090's base follows (host_tier - zc) / layers
    zc.stage_last = {"k_mean": 1.0, "s_mean": 1.0, "m_mean": 4.0, "staged_per_round": 2.0}
    zc.stage_observe({"host_tier": 4.8e6, "hsplit": {"zc": 0.4e6}, "cpu_rtt": 20e6, "door_wait": 8e6, "last": {"host": 0}}, 2)
    assert abs(zc.stage_meas["gpu_base_us"] - 2200.0) < 1e-6 and abs(zc.stage_meas["gpu_e_us"] - 100.0) < 1e-6
    zc._fill_stage_rows(None)
    assert abs(zc.stage_par_h[0][Z.P_GPU_E] / 1e3 - link) < 0.01 and zc.stage_par_h[0][Z.P_GPU_BASE] == 2200000


def test_a_plan_with_a_measured_door_fit_arms_the_cost_rows():
    zc = _host()
    E = 10
    tier = np.zeros((2, E), dtype=np.int64)
    cpu_row = np.full((2, E), -1, dtype=np.int64)
    for l in range(2):
        for j, e in enumerate(range(4, 10)):
            tier[l, e] = 3
            cpu_row[l, e] = j
    zc.plan(np.ones((2, E)), tier, cpu_row, tier_cpu=3, rows=48)
    assert not zc._stage_measured and int(zc.stage_par[0, Z.P_ON]) == 0
    zc.plan(np.ones((2, E)), tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 480.0, "per_expert_us": 79.9, "fixed_us": 64.3})
    assert zc._stage_measured and int(zc.stage_par[0, Z.P_ON]) == 1
    assert int(zc.stage_par[0, Z.P_CPU_FIX]) == 64300 and int(zc.stage_par[0, Z.P_CPU_E]) > 76000   # EWMA from the 76 us seed toward 79.9


def test_staging_is_live_from_the_first_round_without_a_placement_hold():
    """The placement generation hold is removed: the first round after an idle gap no longer switches the staged share off."""
    zc = _host()
    _cheap(zc)
    assert zc.stage_sync() is True                       # the first round: armed and on (it used to open an episode and hold)
    assert int(zc.stage_par[0, Z.P_ON]) == 1 and zc.stage_par_h[0][Z.P_ON] == 1
    cs = torch.tensor([[2, 2, 2, 2], [3, 3, 3, 3]], dtype=torch.int32)
    door, mine = zc.split(0, cs)
    assert int((mine >= 0).sum()) > 0


def test_physics_bound():
    # 5 door rows a layer, 48 layers: min_k max((5-k) x 61.4, k x 104.3) us at k ~1.85 -> ~193 us a layer -> ~9.3 ms a round
    v = Z.stage_physics_ms(5.0, 48, 2_764_800, 26.5)
    assert 8.5 < v < 10.0


def test_feature_effect_line_names_the_effect():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    zc = _host()
    zc.stage_last = {"k_mean": 1.5, "s_mean": 0.5, "m_mean": 5.0, "staged_per_round": 72.0}
    zc.last_rows = 48
    for v in (17.0, 18.0, 19.0):
        zc.stage_observe({"host_tier": 5e6, "hsplit": {"zc": 1e6}, "cpu_rtt": v * 1e6, "door_wait": 6e6, "last": {"host": 0}}, 48)
    f = fe._FEATURES[Z.FE_NAME]
    line = fe.line_for(f, 60.0)
    assert line.startswith("FEATURE-EFFECT name=zc-stage") and "metric=cpu_rtt_ms" in line and "by_rows=rows:cpu_rtt_ms/staged_k=48:18.0/1.50" in line
    # ref = 18 + 72 staged rows x 76 us (the door's seed price) = 23.47 ms; saved 23.3 % < 25 -> not OK; far above physics -> IMPL_GAP
    assert "verdict=IMPL_GAP" in line and "saved_pct=23.3" in line
    fe.reset_for_tests()


# -- review fixes 04.11. (pz-review-1104) -------------------------------------------------------------------------------------------
def _sim_add(zc, S, wrong=False):
    """CPU world: the card's compute / add replaced by the host build of the door arithmetic over the same ZC slots (+ an error when
    ``wrong``) -- the self-test's split, bookkeeping, comparison and switch-off are the real code."""
    def compute(l, xs, ss, ws):
        return None

    def add(l, xs, ss, ws, total):
        ref, rc = Z._sim_total(S, xs.cpu(), ss.cpu().numpy(), ws.cpu(), zc.arenas[l], zc.R, zc.H, zc.n_ff, Z.zc_word(zc.a16, 0))
        assert rc == 0
        total.add_(ref * (1.01 if wrong else 1.0))
    zc.compute, zc.add = compute, add


def test_z1_staged_rows_are_computed_against_the_door_reference():
    S = Z.sim_lib()
    zc = _host()
    _sim_add(zc, S)
    own0, par0, st0 = zc.owner_h.copy(), zc.stage_par_h.copy(), zc.stage_stats.clone()
    ok, why = Z.selftest_staged(zc, sim=S)
    assert ok and zc.stage and "staged (k=all)" in why and "bit-equal 100.000%" in why
    assert np.array_equal(zc.owner_h, own0) and np.array_equal(zc.stage_par_h, par0) and torch.equal(zc.stage_stats, st0)


def test_z1_a_failing_compute_turns_only_the_staging_off(caplog):
    S = Z.sim_lib()
    zc = _host()
    _sim_add(zc, S, wrong=True)
    zc._stage_measured = True
    with caplog.at_level("ERROR"):
        ok, why = Z.selftest_staged(zc, sim=S)
    assert not ok and not zc.stage and zc.enabled                       # the ZC owner path stays on
    assert "COMPUTE SELF-TEST FAILED -> STAGING OFF" in caplog.text and "compute self-test failed" in zc.stage_reason
    assert int(zc.stage_par_h[0][Z.P_ON]) == 0 and int(zc.stage_par[1, Z.P_ON]) == 0
    assert "stage=off" in zc.stage_part()


def test_z2_the_off_word_is_the_one_pass_owner_split_without_counters():
    zc = _host()
    zc.owner_h[0, 1] = Z.OWNER_HOST
    zc._push_tables()                                   # not armed: the word is 0
    cs = torch.tensor([[2, 2, 1, -1], [3, 3, 3, 3]], dtype=torch.int32)
    door, mine = zc.split(0, cs)
    want_door, want_zc = Z.host_split_reference(zc.owner_h[0], cs.numpy())
    assert np.array_equal(door.numpy(), want_door) and np.array_equal(mine.numpy(), want_zc)
    assert int(zc.stage_stats.sum()) == 0
    src = open(os.path.join(Z.CSRC_DIR, "formhp_zc_kernels.cu")).read()
    i = src.index("zc_split_stage_kernel(const int32_t* cpu_slots")
    body = src[i:src.index("\n}\n", i)]
    fast = body[body.index("if (par[7] <= 0) {"):body.index("const int R = min(n_tab, ZC_RMAX);")]
    assert "cnt[i] = 0" not in fast and fast.count("__syncthreads()") == 2 and "return;" in fast and "stats" not in fast


def test_z3_staging_pauses_while_the_swap_stages_down(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    class Drv:
        STAGING_DOWN = "staging_down"
        state = "staging_down"
        totals = {"link_bytes": 0}

    drv = Drv()
    monkeypatch.setattr(SC, "_INSTALLED", drv, raising=False)
    zc = _host()
    _cheap(zc)
    zc.stage_sync()
    assert int(zc.stage_par[0, Z.P_ON]) == 0 and zc.stage_rounds_down == 1
    drv.state = "staging_up"
    zc.stage_sync()
    assert int(zc.stage_par[0, Z.P_ON]) == 1 and "swap_down_rounds=1/2" in zc.stage_part()


def test_z3_peer_wait_harm_against_windows_without_staging():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    zc = _host()
    zc._stage_measured = True
    zc.last_rows = 48
    seg = lambda rtt, pw: {"host_tier": 5e6, "hsplit": {"zc": 1e6}, "cpu_rtt": rtt * 1e6, "door_wait": 6e6, "peer_wait": pw * 1e6,  # noqa: E731
                           "last": {"host": 0}}
    zc.stage_last = {"k_mean": 0.0, "s_mean": 0.5, "m_mean": 5.0, "staged_per_round": 0.0}
    for pw in (5.0, 5.1, 5.2):                          # no row staged: the reference
        zc.stage_observe(seg(20.0, pw), 2)
    zc.stage_last = {"k_mean": 2.0, "s_mean": 0.5, "m_mean": 5.0, "staged_per_round": 96.0}
    for pw in (5.6, 5.7, 5.8):                          # staging: the 3080s wait +0.6 ms
        zc.stage_observe(seg(10.0, pw), 2)
    line = fe.line_for(fe._FEATURES[Z.FE_NAME], 60.0)
    assert "verdict=HARM" in line and "peer_wait_ms_on=5.70" in line and "peer_wait_ms_off=5.10" in line and "swap_down_share=" in line
    fe.reset_for_tests()


# -- the kernel: same rule, sm_86 + sm_120 compile (the library's own flags) ------------------------------------------------------
def test_the_kernel_carries_the_twin_rule():
    src = open(os.path.join(Z.CSRC_DIR, "formhp_zc_kernels.cu")).read()
    i = src.index("zc_split_stage_kernel(const int32_t* cpu_slots")
    body = src[i:src.index("\n}\n", i)]
    for frag in ("const long long door = dk > 0 ? cpu_fix + dk * cpu_e : 0;",
                 "gpu_base + (j > 0 ? max(j * gpu_e, other_up + j * up_e) : 0)", "else if (t < best)",
                 "if (t0 - best < (long long) par[6]) kb = 0;", "(cj > cr || (cj == cr && rj < my_row))",
                 "const int room = max(0, min(z_max, ZC_ZMAX_CAP) - st);", "meta[3] = kb;"):
        assert frag in body, frag
    assert "#define ZC_STAGE_NPAR 8" in src and "#define ZC_STAGE_NSTAT 4" in src and "#define ZC_STAGE_CAND 256" in src
    assert (Z.STAGE_NPAR, Z.STAGE_NSTAT, Z.STAGE_CAND) == (8, 4, 256)


@pytest.mark.skipif(shutil.which("nvcc") is None and not os.path.exists("/usr/local/cuda/bin/nvcc"), reason="no nvcc")
def test_the_kernel_library_compiles_for_sm86_and_sm120(tmp_path):
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    out = tmp_path / "libzc.so"
    cmd = [nvcc, "-std=c++17", "-gencode", "arch=compute_86,code=sm_86", "-gencode", "arch=compute_120,code=sm_120", "-O3",
           "--fmad=false", "-prec-div=true", "-Xptxas", "-Werror", "-Werror", "all-warnings", "-shared", "-Xcompiler",
           "-fPIC,-Wall,-Wextra,-Werror", os.path.join(Z.CSRC_DIR, "formhp_zc_kernels.cu"), "-o", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    syms = subprocess.run(["nm", "-D", str(out)], capture_output=True, text=True).stdout
    assert "formhp_zc_slot_split_stage" in syms and "formhp_zc_stage_abi" in syms
