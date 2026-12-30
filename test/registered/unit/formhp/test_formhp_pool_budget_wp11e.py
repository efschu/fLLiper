"""WP11e -- the KV / mamba pools of a Form B rank are priced against the Form B budget, and the plan prices what the
loader really loads.

Boot formb6 (image int @87b08566c, boot ...0142): every weight loaded (WP11d), then all three ranks died at pool sizing
``RuntimeError: Not enough GPU memory for hybrid (mamba/linear-attention) state cache. max_mamba_cache_size=0
(total_rest_memory=-3.36 GB host / -2.02 GB peer1 / -0.71 GB peer2)``. Two independent causes, both pinned here with the
numbers of that log:

1. BUDGET. ``--rank-gpu-memory-mib 26416,17288,17480`` is the FORM A D budget (launcher "budget D(d-only, expectation)":
   total - corridor - dormant_other - served growth - carve - awake_rest = 26176 / 16792 / 17376 MiB). The sizing is
   rest = budget - (pre_load_free - free_now); host: 25.56 - (30.52 - 2.87) = -2.09 GiB, minus the 1.0 GiB mamba
   pre-capture reserve and the rest = -3.36. A Form B rank keeps its whole expert tier resident and has no dormant side.
2. PLAN vs LOADER. The plan booked the C2 FP8 dense set + FP8 head (5.2 GiB); the loader has no call site for the online
   quantiser (formhp_dense_quant is a spec), so the host's dense set is BF16: census 9.28 GiB == the BF16 plan
   (6.85 + 2.37). 4 GiB the host did not have for KV + mamba.
"""

import os
import pathlib

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from formhp_plan_vectors import follows

from flliper.srt import formhp_construct as fc
from flliper.srt.formhp_plan import FormHPPosts
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

GIB = 1024.0**3
CARDS = (32607, 20480, 20480)
SRT = pathlib.Path(fc.__file__).parent

# from the log (boot_weg2_dkrnfnvfp4bbar1sw310260142_87b08566c1_1026_014301.D.log)
HOST_PRE_LOAD, HOST_FREE_NOW, HOST_BUDGET_FORM_A_MIB = 30.52, 2.87, 26176
PEER1_PRE_LOAD, PEER1_FREE_NOW, PEER1_BUDGET_FORM_A_MIB = 19.16, 1.90, 16792
PEER2_PRE_LOAD, PEER2_FREE_NOW, PEER2_BUDGET_FORM_A_MIB = 19.16, 2.65, 17376
CENSUS_DENSE_GIB = 25.84 - 16.56  # model tensors on device - experts, rank 0 after load
MAMBA_PRE_CAPTURE_GIB = 1.0
MAMBA_PER_REQ_MIB, MAMBA_SLOTS = 56.11, 7  # target_concurrency=1 x ratio 5 x safety 1.25
KV_BYTES_PER_TOKEN = 12 * 1024  # 12 full-attention layers x 1024 B (fp8, from the PP-CUT inputs line)


def _rest(budget_mib, pre_load, free_now):
    return budget_mib / 1024.0 - (pre_load - free_now)


def test_the_form_a_budget_reproduces_the_death():
    host = _rest(HOST_BUDGET_FORM_A_MIB, HOST_PRE_LOAD, HOST_FREE_NOW)
    assert host < 0 and abs(host - (-2.09)) < 0.02
    assert host - MAMBA_PRE_CAPTURE_GIB < -3.0  # the log's -3.36 GB with the rest of the posts
    # peers, after the same 1.0 GiB pre-capture reserve: -1.86 / -0.54 here, -2.02 / -0.71 in the log (other small posts)
    assert _rest(PEER1_BUDGET_FORM_A_MIB, PEER1_PRE_LOAD, PEER1_FREE_NOW) - MAMBA_PRE_CAPTURE_GIB < -1.5
    assert _rest(PEER2_BUDGET_FORM_A_MIB, PEER2_PRE_LOAD, PEER2_FREE_NOW) - MAMBA_PRE_CAPTURE_GIB < -0.4


def test_the_form_b_budget_is_pre_load_free_less_corridor_on_the_host_only():
    assert fc.pool_budget_mib("host", HOST_PRE_LOAD) == int((HOST_PRE_LOAD - 1.0) * 1024)
    assert fc.pool_budget_mib("peer1", PEER1_PRE_LOAD) == int(PEER1_PRE_LOAD * 1024)
    assert fc.pool_budget_mib("host", HOST_PRE_LOAD, user_reserve_mib=2048) == int((HOST_PRE_LOAD - 1.0) * 1024) - 2048
    assert fc.pool_budget_mib("peer2", 0.5, user_reserve_mib=4096) == 0  # never negative


def test_peers_have_room_and_the_host_pool_fits_with_the_plan_that_prices_bf16():
    # peers: positive rest (no pool grows there; the host's mamba bound reaches them by the world min-sync)
    for role, pre, free in (("peer1", PEER1_PRE_LOAD, PEER1_FREE_NOW), ("peer2", PEER2_PRE_LOAD, PEER2_FREE_NOW)):
        assert _rest(fc.pool_budget_mib(role, pre), pre, free) == pytest.approx(free, abs=0.01)
    # host, the loaded model of formb6 (FP8 plan, 134 slots, BF16 dense): rest after the posts
    rest_fp8_plan = _rest(fc.pool_budget_mib("host", HOST_PRE_LOAD), HOST_PRE_LOAD, HOST_FREE_NOW) - MAMBA_PRE_CAPTURE_GIB
    # host with the plan of this commit (102 slots): 32 slots x 0.1236 GiB less on the card
    freed = (134 - 102) * 2.6367 * 48 / 1024.0
    rest = rest_fp8_plan + freed
    kv_gib = rest - MAMBA_SLOTS * MAMBA_PER_REQ_MIB / 1024.0
    tokens = int(kv_gib * GIB / KV_BYTES_PER_TOKEN)
    assert rest_fp8_plan > 0  # the old plan now boots (small pool) ...
    assert tokens >= 262144, (kv_gib, tokens)  # ... and the new plan holds the whole 262144-token context
    assert fc.pool_budget_mib("host", HOST_PRE_LOAD) / 1024.0 > 0.9 * HOST_PRE_LOAD  # sanity of the currency


def test_the_plan_prices_what_the_loader_loads(monkeypatch):
    posts = FormHPPosts.section_2_3(mtp_gib=4.856)
    assert abs((posts.dense_gib + posts.embed_head_gib) - CENSUS_DENSE_GIB) < 0.1  # BF16 plan == the formb6 census
    # formhp-fp8-1026 wired the quantiser: the plan prices what was asked again (spec posts: 134 / 110, no note) ...
    assert fc.DENSE_QUANT_WIRED is True
    fp8 = dict(dense_precision="fp8", head_precision="fp8")  # formhp-densebf16-1030: BF16 is the default, the FP8 arm is named
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, **fp8))  # asks for fp8 / fp8
    # regr-1031: 105/140/140/127 (26.10.) -> the FP8 plan after the intended books: c2e7fd792, 6d7e1673d peerpost-1028, 0d34c92a1 hcpeak-1028,
    # ab18a4c58 sharedhc-1030, pdconc / prec12 posts (1029/1030); sum 512
    # .. (93/138/136/145) and three posts since: formhp_plan_vectors
    assert boot.capacity == {0: 91, 1: 135, 2: 133, 3: 153} and follows(boot)
    assert not [n for n in boot.notes if "FP8 quantiser" in n]          # (the guard's words; the plan's other notes name what it booked)
    bf = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, dense_precision="bf16", head_precision="bf16"))
    # regr-1031: 73/140/140/159 (26.10.) -> the BF16 plan of the c2 test (5e93e5dac densebf16-1030 + later books)
    # .. (67/138/136/171) and the same three posts since
    assert bf.capacity == {0: 65, 1: 135, 2: 133, 3: 179} and follows(bf) and not [n for n in bf.notes if "FP8" in n]
    # ... and the guard still does what WP11e made it for, should the loader ever lose the quantiser again
    monkeypatch.setattr(fc, "DENSE_QUANT_WIRED", False)
    unwired = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, **fp8))
    assert unwired.capacity == bf.capacity and any("FP8 quantiser" in n for n in unwired.notes)
    assert any("FP8 quantiser" in line for line in fc.plan_lines(unwired))


def test_wiring_the_quantiser_returns_the_slots_to_the_host(monkeypatch):
    monkeypatch.setattr(fc, "DENSE_QUANT_WIRED", True)
    # formhp-densebf16-1030: the FP8 arm (a measurement switch since 30.10.) named
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, dense_precision="fp8", head_precision="fp8"))
    # regr-1031: 105/140/140/127 (26.10.) -> the FP8 plan after the intended books: c2e7fd792, 6d7e1673d peerpost-1028, 0d34c92a1 hcpeak-1028,
    # ab18a4c58 sharedhc-1030, pdconc / prec12 posts (1029/1030); sum 512
    # .. (93/138/136/145) and three posts since: formhp_plan_vectors
    assert boot.capacity == {0: 91, 1: 135, 2: 133, 3: 153} and follows(boot)
    assert not [n for n in boot.notes if "FP8 quantiser" in n]          # (the guard's words; the plan's other notes name what it booked)


def test_effective_precisions(monkeypatch):
    assert fc.effective_precisions("bf16", "bf16")[:2] == ("bf16", "bf16")
    assert fc.effective_precisions("fp8", "fp8") == ("fp8", "fp8", "")  # wired (formhp-fp8-1026)
    monkeypatch.setattr(fc, "DENSE_QUANT_WIRED", False)
    assert fc.effective_precisions("fp8", "fp8")[:2] == ("bf16", "bf16")
    assert fc.effective_precisions("fp8", "bf16")[:2] == ("bf16", "bf16")


def test_role_of_current_process(monkeypatch):
    fc.set_process_boot(None)
    assert fc.role_of_current_process() is None
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    fc.set_process_boot(boot, "peer1")
    assert fc.role_of_current_process() == "peer1"
    monkeypatch.delenv("FLLIPER_FORMHP")
    assert fc.role_of_current_process() is None
    fc.set_process_boot(None)


def test_the_sizing_seam_is_one_guarded_call():
    mixin = (SRT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert mixin.count("_fhc.pool_budget_mib(") == 1
    i = mixin.index("_fhc.pool_budget_mib(")
    guard = mixin[mixin.rindex("if not self.is_draft_worker and envs.FLLIPER_FORMHP.get():", 0, i):i]
    # regr-1031: 18 lines since formhp-vramledger-1029 put the pool holdback of the VRAM ledger into the same guarded block (was < 12)
    assert guard.count("\n") < 24  # the guard sits right above the call: the draft runner and Form A are untouched
    assert mixin.index("FORMHP-POOL-BUDGET") > i
