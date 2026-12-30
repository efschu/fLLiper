# SPDX-License-Identifier: Apache-2.0
"""formhp-v100vramconst-1110 + formhp-v100vramconst2-1110: the V100 peer's FIXED items are PLANNED (``formhp_v100_experts.vram_plan``), on the MEASURED values
of boot 7xc3 (10.11.2026, 02:00 local; peer logs on the host /var/log/v100-peer-r3.log lines 265645-265709, v100-peer-r4.log lines 268205-268269):

  FORMHP-V100-PFGRAPH   "pool 170 MiB measured vs 12 MiB planned" (240 pieces = 48 layers x 5 rungs), both seats   -> PF_POOL_MIB_PER_PIECE (formula, not a constant)
  V100-GRAPH-POOL       "64 buckets cost 70.0 MiB" (r3) / "76.0 MiB" (r4)                                          -> DECODE_GRAPH_POOL_MIB_AT_64 = host GRAPH_POOL_EST_MAX_MIB
  "of 15545 MiB free (16144 MiB card)"  = 599 MiB on the card before the plan (context + BAR1 window + lane)     -> resident
  "loaded 48 layers: allocated 13957 MiB, ... free 969 MiB", "free after the plan 1089 MiB" (balance, see experts)  -> post_init seed 272 (32 + 16 + 224)

(1) the formulas: prefill pool = layers x ladder x per piece (the ladder length pinned to formhp_rows.prefill_ladder), decode pool = buckets x 80 / 64
(2) the plan carries EVERY term exactly once: the total is the sum of its parts; each term's presence / single count has a probe (term missing = too little planned,
    term doubled = VRAM wasted), the peer's plan_mib takes the whole outside term out, the init check subtracts the (already used) resident sum
(3) ONE copy: only the experts module defines the constants (the peer under ``python -I`` reads X; the host restates two numbers, pinned equal)
(4) the 7xc3 seats rebuilt from their plan lines: the old planning reproduces the logged totals, the new one has exact spare values at vram=15000 and at the
    card's NVML total 16144 (arithmetic in the test), and the forecast of the free memory after the graphs meets the measurement
(5) the per-bucket growth line of the prefill capture (V100-PF-BUCKET)
"""
from __future__ import annotations

import inspect
import os
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_rows as FR  # noqa: E402
from flliper.srt import formhp_v100_room as VR  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as P  # noqa: E402

MOE = os.path.dirname(os.path.abspath(X.__file__))
MIB = 1 << 20

#: the 7xc3 measurements, MiB
MEASURED_PF_POOL = 170.0           # 240 pieces, 4 of 4 measurements
MEASURED_PF_PIECES = 240           # 48 layers x buckets [128, 256, 512, 1024, 2048]
MEASURED_DECODE_POOL = {3: 70.0, 4: 76.0}
FREE_MIB = 15545                   # "of 15545 MiB free (16144 MiB card)" on both seats at init
CARD_MIB = 16144                   # the NVML total of the V100 (the same line)
RESIDENT_MEASURED_MIB = CARD_MIB - FREE_MIB   # 599: context + BAR1 window + lane staging, before the plan
VRAM_MIB = 15000                   # the operator's vram= of the 7xc3 peer cards (a hand-made deduction from the card)
FREE_AFTER_GRAPHS = {3: 1089, 4: 1127}   # "FORMHP-V100-LANE VRAM ... free after the plan" (7xc3, first boot: r3 line 265709, r4 line 268269)
LAD64 = list(range(1, 65))         # the 7xc3 form: decode rungs 1..64 (peer log: 'captured 64 round graphs (rows [1, 2, ..., 64])'); no host ladder helper: it moved in v100set
PF_LAD64 = FR.prefill_ladder(64, 2048)   # (128, 256, 512, 1024, 2048)


def _src(name):
    with open(os.path.join(MOE, name), encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------------------------------------------------------------------------------------ (1) the formulas
def test_1_prefill_pool_formula_is_calibrated_on_the_7xc3_measurement():
    per = X.PF_POOL_MIB_PER_PIECE
    assert per >= MEASURED_PF_POOL / MEASURED_PF_PIECES, f"{per} MiB per piece < the measured {MEASURED_PF_POOL / MEASURED_PF_PIECES:.4f}"
    est = X.prefill_pool_est_bytes(48, len(PF_LAD64)) / MIB
    assert len(PF_LAD64) * 48 == MEASURED_PF_PIECES
    assert MEASURED_PF_POOL <= est <= MEASURED_PF_POOL * 1.03, f"{est} MiB for the measured 240 pieces (>3% over books VRAM nobody uses)"
    # the plan's own figure for the 7xc3 form is that formula
    plan = X.vram_plan({L: [0, 1] for L in range(48)}, decode_ladder=LAD64, prefill_ladder=PF_LAD64)
    assert plan["graph_prefill"] == X.prefill_pool_est_bytes(48, 5) and plan["pf_ladder_len"] == 5
    assert X.prefill_graph_plan(2048, 5, 48)["pool_est"] == plan["graph_prefill"]


def test_1b_ladder_length_is_the_count_of_formhp_rows_prefill_ladder():
    """einecode S2: the experts module derives the count from formhp_rows' own ladder function (no counted copy); this pins the arithmetic around it (the floor rule
    ``min(max_decode_rows, 64)`` of formhp-v100bs32-1109, ``formhp_rows.prefill_floor``) and the zero case."""
    has_floor = hasattr(FR, "prefill_floor")
    for mdr in (1, 2, 8, 16, 32, 48, 63, 64, 65, 96, 127, 128, 129, 192, 256, 1024, 2047):
        for S in (2048, 4096, 1024):
            if mdr > 64 and not has_floor:
                continue
            floor = FR.prefill_floor(mdr) if has_floor else mdr
            want = len(FR.prefill_ladder(mdr, S)) if S > floor else 0
            assert X.prefill_ladder_len(mdr, S) == want, (mdr, S)
    assert X.prefill_ladder_len(64, 64) == 0 and X.prefill_ladder_len(10, 8) == 0 and X.prefill_ladder_len(0, 2048) == 0     # no ladder: the peer serves eager
    assert (X.prefill_ladder_len(48, 2048), X.prefill_ladder_len(64, 2048)) == (6, 5)


def test_1c_the_ladder_shape_moves_the_pool_48_rows_is_bigger_fewer_rungs_smaller():
    """Review B2: mdr 48 (6 seats x 8) = 6 buckets / 288 pieces ~204 MiB; mdr 64 = 5 / 240 pieces; a ladder of 4 rungs (256..2048) / 192 pieces ~136 MiB."""
    assert (len(FR.prefill_ladder(48, 2048)), len(FR.prefill_ladder(64, 2048))) == (6, 5)
    a, b, c = (X.prefill_pool_est_bytes(48, n) / MIB for n in (6, 5, 4))
    assert 204.0 <= a <= 206.0, a
    assert 136.0 <= c <= 138.0, c
    assert c < b < a
    assert b / 5 == pytest.approx(a / 6) == pytest.approx(c / 4), "linear in the piece count (the model; one measured shape = a seed)"
    # through the plan: the handshake's rungs (what the peer hands over), or max_decode_rows, or the decode ladder's top
    asg = {L: [0] for L in range(48)}
    assert X.vram_plan(asg, prefill_ladder=FR.prefill_ladder(48, 2048))["graph_prefill"] == X.prefill_pool_est_bytes(48, 6)
    assert X.vram_plan(asg, prefill_ladder=(256, 512, 1024, 2048))["graph_prefill"] == X.prefill_pool_est_bytes(48, 4)
    assert X.vram_plan(asg, max_decode_rows=48)["graph_prefill"] == X.prefill_pool_est_bytes(48, 6)
    assert X.vram_plan(asg, decode_ladder=list(range(1, 49)))["graph_prefill"] == X.prefill_pool_est_bytes(48, 6)
    assert X.vram_plan(asg)["graph_prefill"] == X.prefill_pool_est_bytes(48, 5), "no ladder named: the 64-row default of the 7xc3 form"
    assert X.vram_plan(asg)["graph_decode"] == X.decode_pool_est_bytes(64), "no ladder named: 64 buckets, whatever the kernels' row cap is"
    assert X.vram_plan(asg, prefill_graph=False)["graph_prefill"] == 0, "a seat without prefill rows plans no pieces"


def test_1d_decode_pool_formula_and_the_hosts_pinned_copy():
    worst = max(MEASURED_DECODE_POOL.values())
    assert X.decode_pool_est_bytes(64) / MIB >= worst and X.decode_pool_est_bytes(64) / MIB <= worst * 1.10
    assert X.decode_pool_est_bytes(48) / MIB == pytest.approx(60.0) and X.decode_pool_est_bytes(1) / MIB == pytest.approx(1.25)
    # the host restates 80 / 84; they are the experts' numbers (one source), and the JOIN line's figure is computed from the host's copy
    assert vh.GRAPH_POOL_EST_MAX_MIB == X.DECODE_GRAPH_POOL_MIB_AT_64 == X.decode_pool_est_bytes(64) / MIB
    work = vh.decode_work_mib(LAD64)
    assert vh.DECODE_SEAT_BUDGET_MIB_AT_64 >= work + vh.GRAPH_POOL_EST_MAX_MIB and vh.DECODE_SEAT_BUDGET_MIB_AT_64 <= work + vh.GRAPH_POOL_EST_MAX_MIB + 1.0
    assert vh.decode_graph_pool_est_mib(64) == vh.GRAPH_POOL_EST_MAX_MIB and vh.decode_graph_pool_est_mib(48) == pytest.approx(60.0)
    assert vh.decode_graph_pool_est_mib(len(LAD64)) * MIB == X.decode_pool_est_bytes(len(LAD64))
    src = inspect.getsource(vh.write_handshake)
    assert "decode_graph_pool_est_mib(len(_b))" in src, "the constant is used (JOIN line), not a dead switch"


def test_1e_the_old_guesses_are_below_the_measurements():
    """Mutant guard: the pre-7xc3 values (12 MiB, 20 MiB / 24 MiB) fail the pins above."""
    assert 12 < MEASURED_PF_POOL and 20 < max(MEASURED_DECODE_POOL.values()) and 24 < max(MEASURED_DECODE_POOL.values())


# ------------------------------------------------------------------------------------------------------------------------------ (2) every term once
def _asg48(n=1):
    return {L: list(range(n)) for L in range(48)}


def test_2_the_total_is_the_sum_of_every_part():
    p = X.vram_plan(_asg48(3), decode_ladder=LAD64, prefill_ladder=PF_LAD64)
    # formhp-v100grouped-1110: the grouped decode pass's buffers are their own item (0 below GROUPED_MIN_T)
    parts = p["arena"] + p["workspace"] + p["prefill"] + p["decode"] + p["decode_grouped"] + p["tables"] + p["graph_decode"] + p["graph_prefill"] + p["resident"] + p["post_init"] + p["xid_named"] + p["ptr_dummy"] + p["land_block"]   # formhp-z2r5-1116: the LAND block's named post (G rows + batch temporaries)
    assert p["total"] == parts and p["decode_grouped"] == X.decode_grouped_extra_bytes(64) > 0
    assert p["graphs"] == p["graph_decode"] + p["graph_prefill"] and p["outside"] == p["graphs"] + p["resident"] + p["post_init"]
    assert p["graph_decode"] == X.decode_pool_est_bytes(64) and p["resident"] == p["context"] + p["window"] + p["lane"]


def test_2b_each_term_is_counted_exactly_once_probes():
    """Danger directions: a term missing = too little planned, a term twice = VRAM wasted. Every term has a probe that moves ``total`` by exactly its own size."""
    asg = _asg48(3)
    base = X.vram_plan(asg, decode_ladder=LAD64, prefill_ladder=PF_LAD64, resident_bytes=0, post_init_bytes=0)
    # graph terms: 64 buckets x 1.25 and 240 pieces x 0.71 (the decode / prefill pools), never twice, never absent
    no_pf = X.vram_plan(asg, decode_ladder=LAD64, prefill_ladder=PF_LAD64, resident_bytes=0, post_init_bytes=0, prefill_graph=False)
    assert base["total"] - no_pf["total"] == X.prefill_graph_plan(2048, 5, 48)["static"] + X.prefill_pool_est_bytes(48, 5)
    fewer = X.vram_plan(asg, decode_ladder=list(range(1, 33)), prefill_ladder=PF_LAD64, resident_bytes=0, post_init_bytes=0)
    assert base["total"] - fewer["total"] == (X.decode_pool_est_bytes(64) - X.decode_pool_est_bytes(32) + (X.decode_work_bytes(64) - X.decode_work_bytes(32))
                                              + (X.decode_grouped_extra_bytes(64) - X.decode_grouped_extra_bytes(32)))   # formhp-v100grouped-1110: its own item moves with the rung too
    # resident: the override REPLACES the sum of the parts (never adds to it) and moves the total by its own size
    for r in (0, 599 * MIB, 700 * MIB):
        got = X.vram_plan(asg, decode_ladder=LAD64, prefill_ladder=PF_LAD64, resident_bytes=r, post_init_bytes=0)
        assert got["resident"] == r and got["total"] - base["total"] == r
    parts = X.vram_plan(asg, decode_ladder=LAD64, prefill_ladder=PF_LAD64, context_bytes=1 * MIB, window_bytes=2 * MIB, lane_bytes=4 * MIB, post_init_bytes=0)
    assert parts["resident"] == 7 * MIB and parts["total"] - base["total"] == 7 * MIB
    # post-init seed
    got = X.vram_plan(asg, decode_ladder=LAD64, prefill_ladder=PF_LAD64, resident_bytes=0, post_init_bytes=100 * MIB)
    assert got["total"] - base["total"] == 100 * MIB and got["post_init"] == 100 * MIB
    # defaults: the seeds enter once
    d = X.vram_plan(asg, decode_ladder=LAD64, prefill_ladder=PF_LAD64)
    assert d["total"] - base["total"] == d["resident"] + d["post_init"] == X.CUDA_CONTEXT_EST_BYTES + X.PEER_WINDOW_EST_BYTES + X.LANE_STAGING_EST_BYTES + X.POST_INIT_EST_BYTES


def test_2c_the_resident_estimate_is_the_7xc3_measurement():
    """Context + BAR1 peer window (handshake 'size': 167968768 B) + lane staging (16 slots x 2768896 B): the room's estimate equals 16144 - 15545 = 599 MiB."""
    est = (X.CUDA_CONTEXT_EST_BYTES + X.PEER_WINDOW_EST_BYTES + X.LANE_STAGING_EST_BYTES) / MIB
    assert abs(est - RESIDENT_MEASURED_MIB) <= 2.0, est
    assert X.PEER_WINDOW_EST_BYTES == 167968768 and X.LANE_STAGING_EST_BYTES == 16 * 2768896
    assert 380 <= X.CUDA_CONTEXT_EST_BYTES / MIB <= 420, "the context alone: 599 - 160.2 - 42.2 = 396.6 MiB (V100, CUDA 12)"


def test_2d_the_init_measures_the_resident_sum_and_subtracts_it_from_free_once():
    """Source-level (no card on the CPU): V100Experts reads mem_get_info BEFORE the plan, names the sum with its source, hands it to vram_plan and checks
    ``plan.total - resident`` against free (the resident bytes are already out of free: counting them again would refuse a seat that fits)."""
    src = inspect.getsource(X.V100Experts.__init__)
    i_meas, i_plan = src.index("free, total = torch.cuda.mem_get_info(dev)"), src.index("plan = vram_plan(")
    assert i_meas < i_plan, "the measurement comes before the plan"
    assert "resident = max(0, int(total) - int(free) - int(torch.cuda.memory_reserved(dev)))" in src, "the resident sum is the driver's total - free - torch's own bytes"
    assert "resident_bytes=resident" in src
    assert 'need = plan["total"] - plan["resident"]' in src and "if need > free:" in src and "margin = (free - need) >> 20" in src
    assert "VRAM CONTEXT" in src and "source torch.cuda.mem_get_info" in src, "the log line names the measurement and its source"
    assert "if plan[\"total\"] > free" not in src, "the old check (total against free) would count the resident bytes twice"


def test_2e_the_peer_measures_the_context_and_books_the_outside_term_out_of_plan_mib():
    peer = _src("formhp_v100_peer.py")
    init = peer[peer.index("torch.zeros(1, device=self.dev)"):]
    first = init[:init.index("self.stream = torch.cuda.Stream(self.dev)")]
    assert "torch.cuda.mem_get_info(self.dev)" in first and "V100-CTX" in first and "source torch.cuda.mem_get_info" in first
    i = peer.index('self.reply.update(state="serving"')
    blk = peer[i:peer.index('"lane_mib"', i)]
    assert 'self.lib.plan.get("outside", 0)' in blk, "plan_mib has the pools, the resident sum and the post-init seed taken out (each counted once)"
    assert "PF_GRAPH_POOL_EST_BYTES" not in peer, "the old single-constant pool estimate is gone from the peer"
    assert 'lib_kw["prefill_ladder"]' in peer, "the plan's prefill pool counts THIS seat's rungs"


# ------------------------------------------------------------------------------------------------------------------------------ (3) one copy
def test_3_only_the_experts_module_defines_the_planning_constants():
    names = ("PF_POOL_MIB_PER_PIECE", "CUDA_CONTEXT_EST_BYTES", "PEER_WINDOW_EST_BYTES", "LANE_STAGING_EST_BYTES", "POST_INIT_EST_BYTES")
    for nm in names:
        defs = [n for n in sorted(os.listdir(MOE)) if n.endswith(".py") and re.search(rf"^{nm}\s*=", _src(n), re.M)]
        assert defs == ["formhp_v100_experts.py"], (nm, defs)
    # einecode S2: the decode graph pool constant lives in the stdlib-only forms module (the host and the experts both import it)
    defs = [n for n in sorted(os.listdir(MOE)) if n.endswith(".py") and re.search(r"^DECODE_GRAPH_POOL_MIB_AT_64\s*=", _src(n), re.M)]
    assert defs == ["formhp_v100_forms.py"], defs
    assert X.DECODE_GRAPH_POOL_MIB_AT_64 is vh.forms().DECODE_GRAPH_POOL_MIB_AT_64 and vh.GRAPH_POOL_EST_MAX_MIB == X.DECODE_GRAPH_POOL_MIB_AT_64
    peer = _src("formhp_v100_peer.py")
    for nm in names + ("GRAPH_POOL_EST_MAX_MIB", "DECODE_SEAT_BUDGET_MIB_AT_64"):
        assert not re.search(rf"^\s*{nm}\s*=", peer, re.M), f"the peer defines its own {nm}: two copies can drift"
    assert "PF_GRAPH_POOL_EST_BYTES" not in "".join(_src(n) for n in os.listdir(MOE) if n.endswith(".py")), "the old constant must be gone everywhere"


# ------------------------------------------------------------------------------------------------------------------------------ (4) the 7xc3 seats
def _assignment(first47_experts: int, last: int):
    """48 layers whose first 47 hold ``first47_experts`` experts in all (the last layer's capacity does not enter ``slots``: ``end`` = the last layer's
    offset + 512)."""
    base, extra = divmod(first47_experts, 47)
    counts = [base + (1 if i < extra else 0) for i in range(47)] + [last]
    return {L: list(range(n)) for L, n in enumerate(counts)}


#: (rank, experts on layers 0..46, spare per layer, slots, plan total MiB logged at init, experts of the last layer) -- 7xc3 plan lines (peer logs):
#: r3 "arena 20148 slots (spare 16) ... total 13954 MiB", r4 "arena 20080 slots (spare 63) ... total 13909 MiB"; both "of 15545 MiB free"
#: r3: (20148 - 512) / 4 = 4909 caps over 47 layers = experts + 16 * 47 -> 4157 experts; r4: (20080 - 512) / 4 = 4892 = experts + 63 * 47 -> 1931 experts
SEATS_7XC3 = [(3, 4157, 16, 20148, 13954, 88), (4, 1931, 63, 20080, 13909, 41)]
OLD_POOL_EST = 12 << 20     # the pre-vramconst estimate that the logged totals contain
LEGACY_VRAMCONST_POOL = 176 << 20   # formhp-v100vramconst-1110 (commit 18dfee3ee): the single constant


def _plan(asg, spare, **kw):
    return X.vram_plan(asg, spare=spare, decode_ladder=LAD64, prefill_ladder=PF_LAD64, **kw)


def _old_total(plan, pool=OLD_POOL_EST):
    """The planning of before this change: arena + buffers + ONE pool constant (nothing else). formhp-v100grouped-1110: the grouped decode pass's buffers
    (``decode_grouped``, a new plan item of 3.2 MiB at 64 rows) did not exist then and are taken out."""
    return plan["total"] - plan["outside"] - plan["decode_grouped"] - plan["xid_named"] - plan["ptr_dummy"] - plan["land_block"] + pool   # formhp-z2r5-1116: + the LAND block's post did not exist then


def _max_spare(asg, budget_mib, total_of=lambda p: p["total"]):
    """The OLD plannings (old pool constant / 18dfee3ee): the largest spare whose plan stays below the budget, computed here (those planners no longer exist)."""
    hi = 128 - max(len(v) for v in asg.values())
    while hi > 0 and total_of(_plan(asg, hi)) > budget_mib << 20:
        hi -= 1
    return hi


def _room_spare(asg, vram_mib):
    """What the room really gives: ``formhp_v100_room.vram_fit`` CALLED (review B6: no re-implementation here, so a mutant in the room is caught) -- the largest spare
    per layer whose plan fits the card's vram less the 1-GB corridor, the search ``reserve_plan`` does."""
    fits = VR.vram_fit(asg, vram_mib)
    hi = 128 - max(len(v) for v in asg.values())
    while hi > 0 and not fits(hi):
        hi -= 1
    return hi


@pytest.mark.parametrize("rank,n47,spare,slots,total_mib,last", SEATS_7XC3)
def test_4_the_rebuilt_assignment_and_the_old_planning_reproduce_the_7xc3_plan_line(rank, n47, spare, slots, total_mib, last):
    plan = _plan(_assignment(n47, last), spare)
    assert plan["slots"] == slots, plan
    assert abs((_old_total(plan) >> 20) - total_mib) <= 1, (_old_total(plan) >> 20, total_mib)


#: the exact spare values (per layer) of the room's surplus fit, by the arithmetic in the test:
#:   one place per layer = NSH 4 x 47 layers x SLOT_BYTES (13281 MiB / 20148 slots = 0.65917 MiB) = 123.92 MiB
#:   old planning (pool 12 MiB):  vram=15000, budget 13976 MiB: r3 13954 -> 16 (22 MiB air), r4 13909 -> 63 (67 MiB air)       [the boot's own spares]
#:   18dfee3ee (single 176 MiB constant), budget 13976: r3 13954 + 164 = 14118 -> -2 places -> 14 ; r4 13909 + 164 = 14073 -> -1 place -> 62
#:   this change, vram=15000 (the hand-made deduction counted twice): totals + (80 decode + 170.4 prefill pool - 12 + 599.5 resident + 272 post-init
#:       = 1109.9 MiB): r3 15064 -> 15064 - 13976 = 1088 MiB / 123.92 = 8.78 -> 9 places -> 7 ; r4 15019 - 13976 = 1043 / 123.92 = 8.42 -> 9 -> 54
#:   this change, vram=16144 (the NVML total, the intended input): budget 15120: r3 15064 -> 16 (56 air), 17 would need 15188 ; r4 15019 -> 63 (101 air), 64 would need 15143
#: formhp-xid31-1112: new@15000 rank 3 7 -> 6 (the named 37.8 MiB of the Xid fix tip one more place of the hand-made 15000 case; new@16144 and rank 4 hold)
#: formhp-z2r5-1116: the V100 LAND BLOCK's buffer + batch temporaries are a NAMED plan post now (``land_block``, G=2 x (2.75 + 13.0) = 31.5 MiB; the
#: temporaries MEASURED at 11.2 MiB an expert, test_formhp_v100_land_block_1116). It costs ONE place (47 slots, 124 MiB) where the air to the 1-GB target was thinner than the post: new@15000 rank 4 54 -> 53 (air 8 MiB
#: -> the post tips it) and new@16144 rank 3 16 -> 15 (air 14 MiB at spare 16: 1038 free after the plan vs 1024 target; with 31.5 MiB 1006.7 < 1024); rank 4 at 16144 and both at 15000 rank 3 hold. The price of booking it.
EXPECTED_SPARE = {"old@15000": {3: 16, 4: 63}, "legacy176@15000": {3: 14, 4: 62}, "new@15000": {3: 6, 4: 53}, "new@16144": {3: 15, 4: 63}}
#: places the LAND block's post takes from the boot's spare at the NVML total (new@16144 - the boot's spare)
LAND_BLOCK_PLACES = {3: 1, 4: 0}


@pytest.mark.parametrize("rank,n47,spare,slots,total_mib,last", SEATS_7XC3)
def test_4b_exact_spare_values_old_legacy_and_new_planning(rank, n47, spare, slots, total_mib, last):
    asg = _assignment(n47, last)
    b15, b16 = VRAM_MIB - int(X.PLAN_FREE_MIB), CARD_MIB - int(X.PLAN_FREE_MIB)
    old = _max_spare(asg, b15, lambda p: _old_total(p))
    legacy = _max_spare(asg, b15, lambda p: _old_total(p, LEGACY_VRAMCONST_POOL))
    new15 = _room_spare(asg, VRAM_MIB)
    new16 = _room_spare(asg, CARD_MIB)
    assert old == spare == EXPECTED_SPARE["old@15000"][rank], "the room's spare of the boot is the largest that fits the corridor under the old planning"
    assert legacy == EXPECTED_SPARE["legacy176@15000"][rank], legacy
    assert new15 == EXPECTED_SPARE["new@15000"][rank], new15
    assert new16 == EXPECTED_SPARE["new@16144"][rank], new16
    # the arithmetic behind the numbers (one place per layer = 4 x 47 slots)
    place = 4 * 47 * X.SLOT_BYTES / MIB
    assert place == pytest.approx(123.9, abs=0.2)
    total_old_at_spare = _old_total(_plan(asg, spare)) / MIB
    delta = (_plan(asg, spare)["outside"] - OLD_POOL_EST + _plan(asg, spare)["xid_named"] + _plan(asg, spare)["ptr_dummy"] + _plan(asg, spare)["land_block"]) / MIB   # what this change adds at the same spare (formhp-xid31-1112: + the named Xid-fix bytes; formhp-v100arena-1112: + the dummy slot)
    assert delta == pytest.approx(80.0 + 170.4 - 12 + 599.5 + 272 + X.POST_INIT_XID_NAMED_BYTES / MIB + X.POST_INIT_PTR_DUMMY_BYTES / MIB + X.land_block_bytes() / MIB, abs=1.5)
    need_places = (total_old_at_spare + delta - b15) / place
    exact = spare - int(-(-need_places // 1))                                       # ceil((total_new - budget) / place) places go
    # formhp-z2r5-1116: rank 4 at the hand-made 15000 sits 0.02 of a place (2.5 MiB) under a whole place after the LAND block's post (8.98): the room's resident ESTIMATE (vs the measured
    # resident of the formula) tips that one place -- one more place goes, never fewer; everywhere else the formula is exact
    assert new15 == exact or (new15 == exact - 1 and need_places % 1.0 > 0.95), (new15, exact, need_places)
    assert new16 == spare - LAND_BLOCK_PLACES[rank], "at the card's NVML total the new planning keeps the boot's spares (the corridor holds with the pools, context and seed planned), less the places the LAND block's named post takes (formhp-z2r5-1116)"


@pytest.mark.parametrize("rank,n47,spare,slots,total_mib,last", SEATS_7XC3)
def test_4c_the_init_check_passes_and_the_forecast_is_never_more_optimistic_than_the_measurement(rank, n47, spare, slots, total_mib, last):
    """The peer's init check at the measured resident sum: ``need = total - resident`` against free 15545 passes. The forecast of the free memory after the graphs
    (``free - need``) must not promise MORE than the 7xc3 peers logged ('free after the plan' 1089 / 1127): ``0 <= measured - forecast <= 20`` (one-sided: a forecast
    above the measurement shrinks the 1-GB corridor, one far below wastes places). The arithmetic: r3 need 13954 - 12 (old pool) + 80 + 170.4 + 272 = 14464.4 ->
    forecast 15545 - 14464.4 = 1080.6 vs measured 1089 (+8.4); r4 13909 - 12 + 522.4 = 14419.4 -> 1125.6 vs 1127 (+1.4)."""
    plan = _plan(_assignment(n47, last), spare, resident_bytes=RESIDENT_MEASURED_MIB * MIB)
    grouped = plan["decode_grouped"] + plan["xid_named"] + plan["ptr_dummy"] + plan["land_block"]      # formhp-z2r5-1116: + the LAND block's post (new since the boots below); formhp-v100grouped-1110 / formhp-xid31-1112: new real memory since the 7xc3 boot (own plan items); the measurements below predate it
    need = plan["total"] - plan["resident"]
    assert need <= FREE_MIB * MIB, "the init fit check would refuse the seat"
    forecast = FREE_MIB - (need - grouped) / MIB          # the plan as it was measured at 7xc3
    expect_need = total_mib - 12 + 80 + 170.4 + 272
    assert (need - grouped) / MIB == pytest.approx(expect_need, abs=1.5)
    gap = FREE_AFTER_GRAPHS[rank] - forecast
    assert 0 <= gap <= 20, (forecast, FREE_AFTER_GRAPHS[rank], gap)
    # and the room (card total, resident ESTIMATE) sees the same bill: its forecast at vram = 16144 is within 2 MiB of the init's, still never more optimistic
    room_forecast = CARD_MIB - (_plan(_assignment(n47, last), spare)["total"] - grouped) / MIB
    assert abs(room_forecast - forecast) <= 2.0, (room_forecast, forecast)
    assert FREE_AFTER_GRAPHS[rank] - room_forecast >= -1.0, "the room's forecast must not be more optimistic than the measurement (1 MiB for the 0.44 MiB resident rounding)"
    # the room's own fit at the NVML total with the boot's spare: called, not re-computed
    assert VR.vram_fit(_assignment(n47, last), CARD_MIB)(spare - LAND_BLOCK_PLACES[rank]) is True   # formhp-z2r5-1116: the boot's spare less the places of the LAND block's post
    assert VR.vram_fit(_assignment(n47, last), CARD_MIB)(spare) is (LAND_BLOCK_PLACES[rank] == 0)


#: the six measurements with prefill graphs (3 boots x 2 V100: 02:00, 02:11, 03:41 local; review v100vramconst2 B1): (decode pool measured, rest outside the plan R)
#: R = (16144 - free at SERVING) - 599 - graphs measured - (old plan - 12), host v100-peer-r3.log / -r4.log
MEASURED_REST = [(70.0, 274), (76.0, 275), (70.0, 280), (70.0, 276), (70.0, 276), (76.0, 276)]


def test_4e_the_post_init_seed_is_never_below_the_measured_rest_and_is_named_in_parts():
    """Parts: lazy modules 32 + allocated above the plan 16 + after the load 224 = 272; with the decode and prefill seeds over their measurements (80 vs 70 / 76,
    170.4 vs 170) every one of the six forecasts is <= its measurement (the seed covers R in 6 of 6; 256 did not: 7..15 MiB too optimistic)."""
    assert (X.POST_INIT_LAZY_MODULES_BYTES, X.POST_INIT_ALLOC_OVER_PLAN_BYTES, X.POST_INIT_AFTER_LOAD_BYTES) == (32 * MIB, 16 * MIB, 224 * MIB)
    # formhp-xid31-1112: the seed stays the 272 MiB measured over 6 boots; the Xid fix's two NAMED allocations (private check source 37.5 MiB, expansion tables 0.29 MiB) are the plan's own item
    assert X.POST_INIT_LAZY_MODULES_BYTES + X.POST_INIT_ALLOC_OVER_PLAN_BYTES + X.POST_INIT_AFTER_LOAD_BYTES == 272 * MIB == X.POST_INIT_EST_BYTES
    assert X.POST_INIT_CHECK_SRC_BYTES == 39_327_744 and X.POST_INIT_EXPAND_TABLES_BYTES == 308_740
    assert X.POST_INIT_XID_NAMED_BYTES == X.POST_INIT_CHECK_SRC_BYTES + X.POST_INIT_EXPAND_TABLES_BYTES
    # the ingest's private check workspace (formhp_arena_1cat.py:353): 75.0 MiB = 78.6 MB -- the "78.6" of the log is a time in ms, not a size
    ws = 512 * (160 * 320 + 10 * 2560) * 2
    assert ws == 78_643_200 and ws / MIB == 75.0
    assert "formhp_arena_1cat" in _src("formhp_v100_experts.py") and "75.0 MiB" in _src("formhp_v100_experts.py") and "78.6 MiB" not in _src("formhp_v100_experts.py")
    est = X.decode_pool_est_bytes(64) / MIB, X.prefill_pool_est_bytes(48, 5) / MIB
    for decode_meas, rest in MEASURED_REST:
        over = X.POST_INIT_EST_BYTES / MIB + (est[0] - decode_meas) + (est[1] - 170.0)
        assert over >= rest, f"forecast more optimistic than the measurement by {rest - over:.1f} MiB"
        assert over - rest <= 20, "and not wasting more than 20 MiB"


def test_4d_vram_16144_meets_the_one_gigabyte_planning_target_for_the_7xc3_form():
    """The recommendation: vram = the NVML total (16144) for both V100 seats -> spare 16 / 63 per layer (as booted), forecast 1080 / 1125 MiB free after the graphs
    (target 1024, the places are 124 MiB wide, so the forecast lies within one place above it, never below)."""
    for rank, n47, spare, slots, total_mib, last in SEATS_7XC3:
        asg = _assignment(n47, last)
        spare_n = spare - LAND_BLOCK_PLACES[rank]                       # formhp-z2r5-1116: the boot's spare less the places of the LAND block's named post
        pl = _plan(asg, spare_n)
        tot = pl["total"] / MIB
        free_after = CARD_MIB - tot
        place = 4 * 47 * X.SLOT_BYTES / MIB
        assert free_after >= X.PLAN_FREE_MIB, (rank, free_after)       # with the grouped pass's buffers booked (formhp-v100grouped-1110) and the Xid fix's named bytes (formhp-xid31-1112)
        assert free_after - X.PLAN_FREE_MIB < place, f"rank {rank}: more than one place (124 MiB) of the target is wasted"
        free_after += (pl["decode_grouped"] + pl["xid_named"] + pl["ptr_dummy"] + pl["land_block"]) / MIB   # formhp-z2r5-1116: + the LAND block's post; the 7xc3 figures below predate those items
        assert free_after == pytest.approx({3: 1080, 4: 1125}[rank] + LAND_BLOCK_PLACES[rank] * place, abs=3), (rank, free_after)


# ------------------------------------------------------------------------------------------------------------------------------ (4f) vram= ROT line
def _joined(bdf, total, rank=3):
    return types.SimpleNamespace(rank=rank, bdf=bdf, reply={"vram": {"total_mib": total}})


def _cards(bdf, vram):
    return [types.SimpleNamespace(bdf=bdf, vram_mib=vram)]


@pytest.fixture
def rot_lines(monkeypatch):
    got = []
    monkeypatch.setattr(vh.logger, "error", lambda msg, *a: got.append(msg % a))
    vh._VRAM_MISMATCH_SAID.clear()
    yield got
    vh._VRAM_MISMATCH_SAID.clear()


def test_4f_vram_below_the_nvml_total_is_a_ROT_line_once_per_boot(rot_lines):
    j, c = [_joined("0000:14:00.0", 16144)], _cards("0000:14:00.0", 15000)
    assert vh.warn_vram_mismatch(j, c) == 1 and len(rot_lines) == 1
    line = rot_lines[0]
    assert "FORMHP-V100-VRAM-ROT" in line and "vram=15000" in line and "16144" in line and "0000:14:00.0" in line
    assert "FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD" in line, "the user's reserve belongs there, not in vram="
    assert "wasted" in line and "no abort" in line.lower() and "-1144" in line
    assert vh.warn_vram_mismatch(j, c) == 0 and len(rot_lines) == 1, "once per boot and card"


def test_4f_vram_above_the_nvml_total_names_the_oom_risk(rot_lines):
    assert vh.warn_vram_mismatch([_joined("0000:11:00.0", 16144, 4)], _cards("0000:11:00.0", 16300)) == 1
    assert "OOM" in rot_lines[0] and "past the card by 156 MiB" in rot_lines[0] and "FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD" in rot_lines[0]


def test_4f_matching_values_and_unknowns_are_silent(rot_lines):
    for vram, total in ((16144, 16144), (16160, 16144), (16144 - vh.VRAM_MISMATCH_TOL_MIB, 16144), (0, 16144), (15000, 0)):
        assert vh.warn_vram_mismatch([_joined("0000:14:00.0", total)], _cards("0000:14:00.0", vram)) == 0, (vram, total)
    assert vh.warn_vram_mismatch([_joined("0000:99:00.0", 16144)], _cards("0000:14:00.0", 15000)) == 0, "no card of that bdf: nothing to compare"
    assert rot_lines == []


def test_4f_the_join_completion_calls_it_after_the_households():
    src = inspect.getsource(vh.ExternalJoin.complete)
    assert src.index("register_v100_households(self.board, self.joined)") < src.index("warn_vram_mismatch(self.joined, self.cards)")


# ------------------------------------------------------------------------------------------------------------------------------ (4g) the bill line
def test_4g_the_serving_bill_line_measures_the_rest_outside_the_plan(monkeypatch):
    cap = _Cap()
    monkeypatch.setattr(P, "log", cap)
    asg = _assignment(4157, 88)
    plan = X.vram_plan(asg, spare=16, decode_ladder=LAD64, prefill_ladder=PF_LAD64, resident_bytes=599 * MIB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (1089 * MIB, 16144 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 14000 * MIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 13900 * MIB)
    p = P.V100Peer.__new__(P.V100Peer)
    p.rank, p.dev, p.X = 3, torch.device("cpu"), X
    p.lib = types.SimpleNamespace(plan=plan)
    p.graph_bytes = 70 * MIB
    p.pfg = types.SimpleNamespace(pool_mib=170)
    p._log_vram_bill()
    assert len(cap.lines) == 1
    line = cap.lines[0]
    core = plan["total"] - plan["outside"]
    used = (16144 - 1089) * MIB
    post = (used - 599 * MIB - core - 70 * MIB - 170 * MIB) // MIB
    forecast = (16144 * MIB - plan["total"]) // MIB
    assert line.startswith("V100-VRAM-BILL rank 3: free 1089 MiB measured vs forecast ")
    assert f"post-init {post} (measured, outside all of them) vs seed 272" in line, line
    assert f"forecast {forecast} MiB" in line and "must not be positive" in line
    assert 260 <= post + (plan["xid_named"] + plan["ptr_dummy"] + plan["land_block"]) // MIB <= 285, "the 7xc3 numbers give the measured rest (274..280 in the six boots; the Xid fix's named bytes sit in the plan's core now, not in the rest)"
    assert "lazy modules 32 + allocated above the plan 16 + after the load 224" in line and "non-torch 1055 MiB" in line
    # a plan of another form (no outside term) writes nothing and never raises
    p.lib = types.SimpleNamespace(plan={"total": 1})
    p._log_vram_bill()
    assert len(cap.lines) == 1


def test_4g_the_bill_is_written_at_serving_before_the_lane_line():
    body = inspect.getsource(P.V100Peer.__init__)
    assert body.index('self.reply.update(state="serving"') < body.index("self._log_vram_bill()") < body.index("FORMHP-V100-LANE VRAM")


# ------------------------------------------------------------------------------------------------------------------------------ (5) per-bucket growth
class _Cap:
    def __init__(self):
        self.lines = []

    def __call__(self, msg):
        self.lines.append(msg)


def test_5_every_prefill_bucket_logs_its_own_growth(monkeypatch):
    cap = _Cap()
    monkeypatch.setattr(P, "log", cap)
    free = {"mib": 1500}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (free["mib"] * MIB, 16144 * MIB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    p = P.V100Peer.__new__(P.V100Peer)
    p.rank, p.dev = 3, torch.device("cpu")
    p.g = types.SimpleNamespace(layers_per_round=48)
    p.X = X
    p.pfg = types.SimpleNamespace(ladder=(128, 256, 512, 1024, 2048))
    p._pf_free_prev = 1500 * MIB
    p._pf_bucket_growth = {}
    # biggest first (the capture order); pieces cost 48 x 0.71 / 0.71 / 0.71 ... MiB per bucket in this fake card
    for B, grew in ((2048, 36), (1024, 34), (512, 34), (256, 33), (128, 33)):
        free["mib"] -= grew
        p._pf_after_bucket(B)
    assert len(cap.lines) == 5 and all(l.startswith("V100-PF-BUCKET rank 3: bucket ") for l in cap.lines)
    assert "bucket 2048: free 1500 -> 1464 MiB, growth 36.0 MiB over 48 pieces (0.750 MiB per piece" in cap.lines[0]
    assert "bucket 128: free 1363 -> 1330 MiB, growth 33.0 MiB over 48 pieces" in cap.lines[-1] and "buckets so far 5 of 5, sum 170.0 MiB" in cap.lines[-1]
    assert p._pf_bucket_growth == {2048: 36.0, 1024: 34.0, 512: 34.0, 256: 33.0, 128: 33.0}


def test_5b_the_growth_line_is_taken_outside_any_capture_and_follows_empty_cache(monkeypatch):
    """After the warm-up temporaries went back (empty_cache first, then the free read), and only through the capture's own after_bucket hook (never in a capture)."""
    body = inspect.getsource(P.V100Peer._pf_after_bucket)
    assert body.index("torch.cuda.empty_cache()") < body.index("torch.cuda.mem_get_info(self.dev)")
    cap = inspect.getsource(P.V100Peer._capture_prefill)
    assert "after_bucket=self._pf_after_bucket" in cap and "self._pf_free_prev" in cap
    assert cap.index("self._pf_free_prev") < cap.index("self.pfg.capture(")
    # the decode pool line names the plan's figure too
    assert "planned pool" in inspect.getsource(P.V100Peer._capture)
