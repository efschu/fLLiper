"""formhp-pf2b-runner-1108 S1c: the episode program of the prefill stage pipeline (formhp_pf2b_program).

The program's own contract (no bit-equality):

* the ARGUMENT BLOCK round-trips through its fixed byte layout and refuses blocks whose request segments do not tile the micro-batch;
  ``micro_batch_blocks`` cuts every pass into width-row micro-batches (never across passes), carries each request's growing prefix and marks
  the last micro-batch of a pass / of the episode;
* the stage INBOX layout is disjoint and 16 B aligned; the fake StageLink enforces the credit rule (a slot is not overwritten before its
  previous use was consumed) -- the danger direction of a hand-off ring;
* the PROGRAM of a real plan (5090 / 3080 A / 3080 B) satisfies every data dependency in issue order (check_program): a layer's dense after the
  collect of the layer before, after the hand-off at a stage's first layer, FIFO per layer over the micro-batches (KV / GDN state), every layer
  of every micro-batch once, every request collected once -- for 1 and 2 micro-batches in flight and an odd count; a mutant that drops a
  collect is red;
* the SIMULATION of that program finishes (no deadlock with finite slots and credits), every request is answered, the makespan lies within 0.6 .. 1.1 of
  the planner's (conservative) flow shop and below the all-on-the-5090 program; a forged unsatisfiable WAIT is reported as a deadlock naming the stream.
"""

from __future__ import annotations

import dataclasses
import time

import pytest

from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_stages as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

# vramask-1110: these planner cases reason about plans WITH V100 cards -> they say so, explicitly (conftest ``v100_measured``: a measured free figure stands in for the seat's answer)
pytestmark = pytest.mark.usefixtures("v100_measured")


@pytest.fixture(autouse=True)
def _planner_state_clean():
    """formhp-pf2brun-b5-3-1113: these cases plan with V100 stages over the module-level planner state (exclusion set, QSA capability, no-stage map, live rates). In a wide run an earlier test
    (the executor's 3-ERROR tests of the V100) left a V100 in ``_PF2B_EXCLUDED`` and every plan here came out without it (13 red). Reset before and after, like the other planner suites."""
    S.reset_for_tests()
    yield
    S.reset_for_tests()


def test_arg_block_roundtrip_and_validation():
    a = P.ArgBlock(seq=5, pass_no=1, row0=4096, rows=4096, layer0=24, layer1=36, flags=P.F_LAST_OF_PASS, episode=3,
                   segs=(P.ReqSeg(0, 0, 1000, 70000, 70000), P.ReqSeg(2, 1000, 3096, 0, 0)))
    b = P.ArgBlock.unpack(a.pack())
    assert b == a and len(a.pack()) == P.ARG_BYTES and P.ARG_BYTES % 16 == 0
    with pytest.raises(ValueError):
        P.ArgBlock(seq=0, pass_no=0, row0=0, rows=10, layer0=0, layer1=4, segs=(P.ReqSeg(0, 0, 4, 0, 0),))       # does not cover 10 rows
    with pytest.raises(ValueError):
        P.ArgBlock(seq=0, pass_no=0, row0=0, rows=10, layer0=0, layer1=4, segs=(P.ReqSeg(0, 2, 10, 0, 0),))      # gap at the start
    with pytest.raises(ValueError):
        P.ArgBlock.unpack(b"\0" * P.ARG_BYTES)


def test_micro_batch_blocks_cut_per_pass_with_growing_prefix():
    # pass 0: request 0 with 6000 rows after a 30000 prefix; pass 1: request 0's last 2000 rows + request 1 (3000 rows, fresh)
    blocks = P.micro_batch_blocks([[(0, 6000, 30000)], [(0, 2000, 36000), (1, 3000, 0)]], 4096, 12, 24, episode=9)
    assert [b.rows for b in blocks] == [4096, 1904, 4096, 904]
    assert [b.pass_no for b in blocks] == [0, 0, 1, 1] and [b.seq for b in blocks] == [0, 1, 2, 3]
    assert blocks[1].segs == (P.ReqSeg(0, 0, 1904, 34096, 34096),)
    assert blocks[2].segs == (P.ReqSeg(0, 0, 2000, 36000, 36000), P.ReqSeg(1, 2000, 2096, 0, 0))
    assert blocks[3].segs == (P.ReqSeg(1, 0, 904, 2096, 2096),)
    assert [b.flags for b in blocks] == [0, P.F_LAST_OF_PASS, 0, P.F_LAST_OF_PASS | P.F_LAST_OF_EPISODE]
    assert all(b.layer0 == 12 and b.layer1 == 24 and b.episode == 9 for b in blocks)


def test_handoff_layout_and_credit_rule():
    L = P.HandoffLayout(width=4096, depth=2)
    spans = sorted([(L.arrive_flag(k), 4) for k in range(2)] + [(L.consumed_flag(k), 4) for k in range(2)]
                   + [(L.arg_off(k), P.ARG_BYTES) for k in range(2)] + [(L.hc_off(k), 4096 * L.hc_row_bytes) for k in range(2)])
    for (a, la), (b, _) in zip(spans, spans[1:]):
        assert a + la <= b
    assert all(L.slot(k) % 16 == 0 and L.hc_off(k) % 16 == 0 for k in range(2)) and L.required_bytes == L.slot(2)
    link = P.FakeStageLink(L)
    link.put_handoff(0, b"a", "hc0")
    link.put_handoff(1, b"b", "hc1")
    with pytest.raises(RuntimeError):
        link.put_handoff(2, b"c", "hc2")      # slot 0's use 1 was not consumed yet
    assert link.await_handoff(0) == (b"a", "hc0", None)
    link.credit(0)
    link.put_handoff(2, b"c", "hc2")
    with pytest.raises(RuntimeError):
        link.await_handoff(4)                 # never arrived


#: the forms this suite plans with: the LENGTH of the tuple is the expected stage count (decision 11.11.: stages == cards of the form, never a fixed five)
FORMS = [
    ("5090", "3080a", "3080b", "v100a", "v100b"),
    ("5090", "3080a", "v100a", "v100b"),
]


def _measured_rs(cards):
    """rates() with MEASURED V100 free figures (the planning event's NVML snapshot shape ``(free_mib, src, t_ns)``; without a figure a V100 lands in
    ``Rates.unmeasured`` and is no stage candidate -- formhp-v100vramask-1110), narrowed to the FORM's cards."""
    base = S.rates(v100_free={"v100a": (3000.0, "nvml", time.monotonic_ns()),
                              "v100b": (3000.0, "nvml", time.monotonic_ns())})
    return {c: base[c] for c in cards}


def _plan(tokens=13440 * 3, prefix0=0, cards=None, **kw):
    # Decision 11.11.: the STANDARD planner plans WITHOUT a fixed order over ALL cards of the form (one chain over the whole pool, every card of
    # the pool holds a layer; measured V100 figures make the V100s stage candidates). The count of stages follows len(cards) -- never a fixed five.
    cards = tuple(cards or FORMS[0])
    kw.setdefault("rs", _measured_rs(cards))
    kw.setdefault("v100_qsa", True)
    p = S.plan([13440] * (tokens // 13440), prefix0, widths=(4096,), **kw)
    assert p.verdict == "stages", p.reason
    assert {st.card for st in p.stages if st.layers > 0} == set(cards) and all(st.layers > 0 for st in p.stages)   # every card of the form holds layers
    return p


@pytest.mark.parametrize("cards", FORMS, ids=["+".join(c) for c in FORMS])
def test_an_unmeasured_v100_is_no_stage_candidate_and_measured_ones_are(cards):
    """rs WITHOUT free figures: both V100s sit in Rates.unmeasured and no stage lands on one; rs WITH measured figures (standard planner, no fixed
    order): one stage per card OF THE FORM -- the count follows len(cards), every card one, none empty."""
    rs0 = S.rates(v100_free={})                                     # explicit empty snapshot -> no household ask either
    assert rs0.unmeasured == frozenset({"v100a", "v100b"})
    p0 = S.plan([13440] * 3, 0, widths=(4096,), rs=rs0)
    assert all(st.card not in S.V100_CARDS for st in p0.stages)
    p = _plan(cards=cards)
    assert len({st.card for st in p.stages if st.layers > 0}) == len(cards) and all(st.layers > 0 for st in p.stages)


@pytest.mark.parametrize("cards", FORMS, ids=["+".join(c) for c in FORMS])
@pytest.mark.parametrize("in_flight", [1, 2])
def test_program_of_a_real_plan_keeps_every_dependency(in_flight, cards):
    p = _plan(cards=cards)
    prog, _ = P.from_plan(p, [13440] * 3, in_flight=in_flight)
    n_mb = len(prog.micro_batches)
    assert n_mb == 12 and len({c for c, *_rest in prog.stages}) == len(cards)     # every card of the form holds a stage
    c = P.check_program(prog)
    assert c["DENSE"] == n_mb * 48
    assert c["OWNER_REQ"] == n_mb * 48 * (len(cards) - 1)          # every layer of every micro-batch goes to the OTHER cards of the form
    assert c["KV_OUT"] == n_mb * sum(st.attn for st in p.stages if st.card != "5090")


def test_odd_micro_batch_count_and_mutant_dropping_a_collect():
    p = _plan()
    prog, _ = P.from_plan(p, [4248], in_flight=2)                         # one short pass: 4096 + 152 rows
    P.check_program(prog)
    prog3, _ = P.from_plan(p, [4096 * 3 - 100], in_flight=2)              # 3 micro-batches: a group of 2 and a group of 1
    P.check_program(prog3)
    key = (prog3.stages[1][0], P.COMPUTE)
    lst = prog3.ops[key]
    i = next(i for i, o in enumerate(lst) if o.kind == P.ADD and o.mb == 2)
    mutant = dataclasses.replace(prog3, ops=dict(prog3.ops, **{}))
    mutant.ops[key] = lst[:i] + lst[i + 1:]
    with pytest.raises(P.ProgramViolation):
        P.check_program(mutant)


@pytest.mark.parametrize("cards", FORMS, ids=["+".join(c) for c in FORMS])
def test_simulation_finishes_answers_everything_and_tracks_the_planner(cards):
    rows = [13440] * 3
    p = _plan(cards=cards)
    prog, em = P.from_plan(p, rows)
    r = P.simulate(prog, em)
    assert sum(r.owner_served.values()) == len(prog.micro_batches) * 48 * (len(cards) - 1)     # every layer served by the OTHER cards of the form
    # the planner's flow shop is the conservative bound (each stage carries its card's whole owner share in series, fill + half the swap);
    # the device-ordered program overlaps more: within 0.6 .. 1.1 of the plan
    assert 0.6 * p.wall_ms <= r.makespan_ms <= 1.1 * p.wall_ms
    # the same episode with every layer on the 5090 (PF2a in the same simulator) is slower
    one = S.plan(rows, 0, widths=(4096,), order=("5090",))
    prog1, em1 = P.from_plan(one, rows)
    r1 = P.simulate(prog1, em1)
    assert r.makespan_ms < r1.makespan_ms
    # every stage card computes: none idle -- over the CARDS OF THE FORM (from the input, not from a fixed list)
    assert all(r.busy_ms.get(c, 0.0) > 0.25 * r.makespan_ms for c in cards)


def test_shallow_rings_still_finish():
    p = _plan()
    rs = S.rates()
    fam = S.families()
    mbs = S.micro_batches([13440] * 3, 4096)
    prog = P.compose([(s.card, s.l0, s.l1) for s in p.stages if s.layers], mbs, owners=list(S.OWNERS), qsa=fam,
                     dense_ms=lambda c, l, m, j: rs[c].layer_ms(fam[l], m, 0), expert_ms=lambda c, m: rs[c].moe_ms_per_row * m,
                     link_gbps={c: rs[c].link_gbps for c in S.OWNERS}, depth=1, handoff_depth=1, in_flight=2)
    P.check_program(prog)
    P.simulate(prog, lambda c, m: rs[c].moe_ms_per_row * m)


def test_forged_unsatisfiable_wait_is_a_named_deadlock():
    p = _plan()
    prog, em = P.from_plan(p, [13440] * 3)
    key = (prog.stages[2][0], P.COMPUTE)
    prog.ops[key] = [P.Op(P.WAIT, key[0], P.COMPUTE, mb=0, layer=0, flag="never", value=1)] + prog.ops[key]
    with pytest.raises(P.ProgramDeadlock, match="never"):
        P.simulate(prog, em)


@pytest.mark.parametrize("cards", FORMS, ids=["+".join(c) for c in FORMS])
def test_program_in_the_shared_driver_vocabulary_passes_its_static_check(cards):
    """S-E5's formhp_drvprog.check_program (seq +1 per slot, every WAIT has its PUT, every credited LAND / ADD is credited, no stream
    self-deadlock) on the PF2b program -- one vocabulary for both, no second driver. Streams = the ranks OF THE FORM (from the input)."""
    from flliper.srt import formhp_drvprog as D

    p = _plan(cards=cards)
    prog, _ = P.from_plan(p, [13440] * 3)
    dp = P.to_drvprog(prog)
    assert set(dp) == {P.RANKS[c] for c in cards}
    assert D.check_program(dp) == []
    kinds = {}
    for ops in dp.values():
        for o in ops:
            kinds[o.kind] = kinds.get(o.kind, 0) + 1
    n_mb = len(prog.micro_batches)
    assert kinds[D.OpKind.DENSE] == n_mb * 48
    assert kinds[D.OpKind.EXPERTS] == n_mb * 48 + n_mb * 48 * (len(cards) - 1)   # inline own share + one answer per request, over the OTHER cards of the form
    assert kinds[D.OpKind.HANDOFF] == n_mb * (len(prog.stages) - 1)
    assert kinds[D.OpKind.STATE_IN] == kinds[D.OpKind.STATE_OUT] == len(prog.stages) - 1
    # mutant: a credit dropped -> the shared check names the stalled slot
    k0 = next(k for k, ops in dp.items() if any(o.kind is D.OpKind.CREDIT and o.stream == "compute" for o in ops))
    i = next(i for i, o in enumerate(dp[k0]) if o.kind is D.OpKind.CREDIT and o.stream == "compute")
    bad = dict(dp)
    bad[k0] = dp[k0][:i] + dp[k0][i + 1:]
    assert any("never credited" in f for f in D.check_program(bad))


def test_reentrant_card_segments_in_diagonal_order():
    """A card owning several segments (V100 between QSA layers, the 5090 twice): the program keeps every dependency, the simulation finishes
    with the default hand-off rings (2 groups), and the shared driver's static check is green."""
    from flliper.srt import formhp_drvprog as D

    rs = S.rates()
    fam = S.families()
    segs = \
        [("v100a", 0, 3), ("5090", 3, 16), ("v100b", 16, 19), ("3080a", 19, 28), ("v100a", 28, 31), ("5090", 31, 40), ("3080b", 40, 48)]
    mbs = S.micro_batches([13440] * 3, 4096)
    prog = P.compose(segs, mbs, owners=list(S.OWNERS), qsa=fam, dense_ms=lambda c, l, m, j: rs[c].layer_ms(fam[l], m, 0),
                     expert_ms=lambda c, m: rs[c].moe_ms_per_row * m, link_gbps={c: rs[c].link_gbps for c in S.OWNERS})
    c = P.check_program(prog)
    assert c["DENSE"] == len(mbs) * 48
    r = P.simulate(prog, lambda cc, m: rs[cc].moe_ms_per_row * m)
    assert sum(r.owner_served.values()) == len(mbs) * 48 * 4
    assert D.check_program(P.to_drvprog(prog)) == []
