"""formhp-admit-backfill-1109: the third lane of the starvation guard -- small requests finish BEFORE the held head could start.

Boot A (boot_weg2_dkrnfnvfp4bbar1sw311090750_da9a7761c7): 510 starve_hold refusals in one hour; in the example episode (head cd052655,
head_need 366282, running 736159 -> later 663312, pool 1048576) the co-fit was structurally dead (head_need + running = 1102441 > pool):
nothing fits beside the head until the running set drains, yet behind it waited e.g. ec407c01 (footprint 132101 rows, uncached ~6k tokens,
its extend ~1.2-1.5 s at the boot's ~5k tok/s prefill line) while the head still needed ~20 s of drain. All of it was held by the head's
reservation alone (268/510 events). The lane admits such a request when ``foot <= pool - running`` AND its predicted extend time beats the
head's runway (``head_need + running - pool`` rows over the dqh-funds rising rate, load-back progress on top), with the overtake's MAX_SCAN
backfills per phase and a LOG_S ceiling on the chunk itself; without either estimate: held like before. Concept: Slurm's sched/backfill
rule and HTCondor backfill slots.

Mutants (each red here): dropping the time comparison (the too-long candidate would pass -- test 2); the lane ignoring the N cap (test 6);
the lane letting through without estimates (test 4); the lane running with ``FLLIPER_ADMIT_STARVE_BACKFILL=0`` (test 7); an admit counted
as tiny/cofit instead of its own counter (tests 1, 4, 5).

Review admit-backfill-1109 (the head's side): comparing the EXTEND alone (a 4096-token decode reserve keeps 132k rows past the head's
crossing -- test_head_*_residency); the runway counting this phase's own backfills (each one lengthens the runway that admits the next --
test_head_*_shadow); a per-chunk instead of a per-phase extend ceiling (test_head_*_phase_budget); the cap counted per pass instead of per
rid (test_*_counted_once); the lane before the co-fit (test_cofit_*_first); one funds read per candidate (test_one_runway_sample_*).
Each test runs passes as the scheduler does: ``pass_begin`` opens every admission pass.
"""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_dstep as DS  # noqa: E402
from flliper.srt import formhp_layerpf as LP  # noqa: E402
from flliper.srt import formhp_pdconc as PDC  # noqa: E402
from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt.managers import admission_starvation as AS  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402
from flliper.srt.pdflip import hol_overtake as HOL  # noqa: E402

POOL = 1048576
HEAD_NEED = 366282          # head ctx 362186 + decode reserve 4096 (the boot episode's numbers)
RUNNING = 736159            # running ctx 732063 + reserve 4096


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def adv(self, s):
        self.t += s


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()
    for k in (AS.ENV, AS.BF_ENV, AS.AGE_ENV, AS.TINY_ENV, AS.MAX_ENV, AS.COOLDOWN_ENV, AS.X_ENV, AS.LOG_ENV):
        monkeypatch.delenv(k, raising=False)
    yield
    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()


# ------------------------------------------------------------------------------- doubles (solo group D shape; funds readable)
SHORT_NEW = 64              # a short turn's decode reserve: resident ~2.6 s at the 40 ms round below
ROUND_MS = 40.0


def _r(rid, ctx, uncached=None, max_new=4096):
    req = SimpleNamespace(rid=rid, full_untruncated_fill_ids=list(range(ctx)), output_ids=[],
                          sampling_params=SimpleNamespace(max_new_tokens=max_new))
    if uncached is not None:
        setattr(req, DAR.XGATE_ATTR, (uncached, POOL))     # the X-gate's REFUSED-parts on the Req
    return req


def _sched(avail):
    """solo-D scheduler double with readable pool AND readable KV funds (allocator free rows from a mutable holder, tree evictable 0)."""
    s = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(size=POOL, available_size=lambda: avail[0]),
                        tree_cache=SimpleNamespace(evictable_size=lambda: 0), chunked_req=None)
    s.__dict__[DAR.STATE_ATTR] = {"head1": {"t0": 975.0, "k": 3, "gates": {"loadback_no_room": 3},
                                            "last": ("loadback_no_room", "NO_TOKEN"), "nums": {}}}
    s.waiting_queue = [_r("head1", HEAD_NEED - 4096)]
    s.running_batch = SimpleNamespace(reqs=[_r("run", RUNNING - 4096)], is_empty=lambda: False)
    return s


def _engaged(monkeypatch, avail=None, running_reqs=None):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    avail = avail if avail is not None else [60000]
    s = _sched(avail)
    if running_reqs is not None:
        s.running_batch = SimpleNamespace(reqs=list(running_reqs), is_empty=lambda: False)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"
    return s, clk, avail


def _next(s):
    """the next admission pass (the scheduler opens every pass with pass_begin; the head stays)."""
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"


def _lines(monkeypatch, tok_s=5000.0, round_ms=ROUND_MS):
    """prefill rates as the boot's: one size-aware chunk line (tok/s), nothing else measured; DSTEP's effective decode round."""
    monkeypatch.setitem(DS.EFF_ROUND, "ms", round_ms)
    monkeypatch.setattr(CF, "longrest_pass_tok_s", lambda rows: tok_s)
    monkeypatch.setattr(CF, "wide_pass_line", lambda points=None: (0.0, 1000.0 / tok_s))   # the lane reads the lines once per pass (pass_begin): a, b ms/row
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: (0.0, 1000.0 / tok_s))
    monkeypatch.setattr(LP, "learned_model", lambda: None)
    monkeypatch.setattr(PDC, "plain_rounds", lambda: [(6000, 6000.0 / tok_s * 1000.0)])


# ============================================================================================== the lane
def test_ec407c01_the_small_finishes_before_the_head_runway_and_passes(monkeypatch):
    """Episode case 1: foot 132101 <= pool-running 312417, uncached 5952 -> T_klein ~1.2 s; funds rise 15000 rows in 20 s -> the head's
    runway over head_left 53865 rows ~72 s. The first evaluation only takes the sample, the second admits as BACKFILL (not co-fit)."""
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s, adder, _r("c0", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is not None    # one sample: no runway yet -> held
    clk.adv(20.0)
    avail[0] = 75000
    _next(s)
    assert AS.verdict(s, adder, _r("c1", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is None        # rate there, T_klein < runway -> admit
    assert AS.STATS["backfill_pass"] == 1 and AS.state_of(s).bf_n == 1
    assert AS.STATS["cofit_pass"] == 0 and AS.STATS["tiny_pass"] == 0     # counted on its own lane, as in the RELEASE line


def test_a_candidate_too_long_for_the_head_runway_is_still_held(monkeypatch):
    """Mutant check for the time comparison: same rows, but the chunk outlives the runway (uncached 140000 -> 28 s -- inside the LOG_S
    ceiling -- against a runway of 53865 rows over 40000 rows/20 s = 26.9 s). Without the comparison it would take rows across the head's
    crossing; the ceiling alone does NOT catch this case."""
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s, adder, _r("c0", 128005, uncached=140000, max_new=SHORT_NEW), s.running_batch) is not None
    clk.adv(20.0)
    avail[0] = 100000
    _next(s)
    v = AS.verdict(s, adder, _r("c1", 128005, uncached=140000, max_new=SHORT_NEW), s.running_batch)
    assert v is not None and v[0] == AS.GATE == "starve_hold"
    assert AS.STATS["backfill_pass"] == 0 and AS.STATS["backfill_refused_too_long"] >= 1


def test_no_room_beside_the_running_set_is_capacity_not_the_lane(monkeypatch):
    """Episode case 2 (7694e1a8): foot 366416 > pool-running 312417 -> held as before, named no_room."""
    s, _clk, _avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    v = AS.verdict(s, SimpleNamespace(can_run_list=[]), _r("big", 362320, uncached=350239), s.running_batch)
    assert v is not None and v[0] == AS.GATE and v[1]["price"] == 366416
    assert AS.STATS["backfill_refused_no_room"] == 1 and AS.STATS["backfill_pass"] == 0


def test_without_estimates_the_lane_is_nothing_and_cofit_decides_as_before(monkeypatch):
    """Review case 3 + the no-estimate rule: head + running already fit beside the candidate -> the OLD co-fit admits it; with nothing
    measured the time lane contributes nothing (no_eta), and its counter stays apart from cofit's."""
    s, clk, avail = _engaged(monkeypatch, running_reqs=[_r("run", 95904)])   # head 366282 + running 100000 + cand fits beside
    monkeypatch.setattr(CF, "longrest_pass_tok_s", lambda rows: None)
    monkeypatch.setattr(CF, "wide_pass_line", lambda points=None: None)
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: None)
    monkeypatch.setattr(LP, "learned_model", lambda: None)
    monkeypatch.setattr(PDC, "plain_rounds", lambda: [])
    avail[0] = None                                                          # funds unreadable too: no runway reading
    assert AS.verdict(s, SimpleNamespace(can_run_list=[]), _r("mid", 200000), s.running_batch) is None
    assert AS.STATS["cofit_pass"] == 1 and AS.STATS["backfill_pass"] == 0


def test_tiny_keeps_its_own_window_and_counters(monkeypatch):
    """Review case 4: <= tiny_rows passes in the tiny window; the backfill counters stay empty."""
    s, _clk, _avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    assert AS.verdict(s, SimpleNamespace(can_run_list=[]), _r("small", 9000), s.running_batch) is None
    assert AS.STATS["tiny_pass"] == 1 and AS.STATS["backfill_pass"] == 0


def test_the_phase_cap_is_the_overtake_scan_and_holds_everything_after_it(monkeypatch):
    """Review case 6: N = MAX_SCAN from pdflip/hol_overtake.py; once MAX_SCAN backfills ran in the phase, a later request that fits and
    would finish in time is held again."""
    assert AS._bf_cap() == HOL.MAX_SCAN
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    st = AS.state_of(s)
    adder = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s, adder, _r("c0", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is not None     # takes the first sample
    st.bf_n = HOL.MAX_SCAN
    clk.adv(20.0)
    avail[0] = 75000
    _next(s)
    v = AS.verdict(s, adder, _r("late", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch)                  # would pass on time -- the cap says no
    assert v is not None and v[0] == AS.GATE, v
    assert AS.STATS["backfill_refused_cap"] == 1, dict(AS.STATS)


def test_the_switch_off_is_the_two_lane_path(monkeypatch):
    """Review case 7 shape on the lane's own switch: BF off, the candidate that passes with the lane on is held again (tiny/cofit
    unchanged -- cofit still dead here: head + running already fill more than the pool without room beside it)."""
    monkeypatch.setenv(AS.BF_ENV, "0")
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s, adder, _r("c0", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is not None
    clk.adv(20.0)
    avail[0] = 75000
    _next(s)
    assert AS.verdict(s, adder, _r("c1", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is not None     # lane off -> held as before
    assert AS.STATS["backfill_pass"] == 0


def test_release_names_the_phase_counters_once(monkeypatch, caplog):
    """One printout per phase: the RELEASE line carries backfill_pass and the refusal reasons; not one line per request."""
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s, adder, _r("c0", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is not None     # held once: no_eta
    clk.adv(20.0)
    avail[0] = 75000
    _next(s)
    assert AS.verdict(s, adder, _r("c1", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is None         # admitted via the lane
    with caplog.at_level(logging.INFO, logger=AS.logger.name):
        AS.note_admitted_wait(s, "head1", 52.9)                                                   # the head runs -> RELEASE
    rel = [r for r in caplog.messages if "RELEASE" in r]
    assert len(rel) == 1 and "backfill_pass=1" in rel[0] and "no_eta" in rel[0]


# ============================================================================================== the head's side (review admit-backfill-1109)
def _phase_with_rate(monkeypatch, s=None):
    """engaged phase with one sample taken; after 20 s the funds rose 15000 rows (750 rows/s) -> shadow runway 53865 / 750 = 71.8 s."""
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s, adder, _r("c0", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is not None
    clk.adv(20.0)
    avail[0] = 75000
    _next(s)
    return s, clk, avail, adder


def test_head_is_not_delayed_by_a_backfill_whose_decode_outlives_the_runway_residency(monkeypatch):
    """B1: same request as the ec407c01 case (extend 1.2 s), but its 4096-token decode reserve keeps its 132101 rows taken for
    1.2 + 4096 x 40 ms = 165 s -- far past the head's 72 s runway. The extend alone would admit it; its residency must not."""
    s, _clk, _avail, adder = _phase_with_rate(monkeypatch)
    v = AS.verdict(s, adder, _r("long_turn", 128005, uncached=5952, max_new=4096), s.running_batch)
    assert v is not None and v[0] == AS.GATE, v
    assert AS.STATS["backfill_pass"] == 0 and AS.STATS["backfill_refused_too_long"] == 1


def test_without_a_decode_round_reading_the_lane_does_not_promise_anything_residency(monkeypatch):
    """B1: no DSTEP round measured yet -> the residency is unknown -> no_eta (held), never the extend alone."""
    s, _clk, _avail, adder = _phase_with_rate(monkeypatch)
    monkeypatch.setitem(DS.EFF_ROUND, "ms", None)
    v = AS.verdict(s, adder, _r("c1", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch)
    assert v is not None and AS.STATS["backfill_refused_no_eta"] >= 2 and AS.STATS["backfill_pass"] == 0


def test_head_runway_is_a_shadow_time_without_the_phase_backfills(monkeypatch):
    """B2: c1 is backfilled (in the adder's can_run_list now). The next candidate, resident 1.2 + 2470 x 40 ms = 100 s, must be compared
    against the runway WITHOUT c1 (72 s -> held), not against the one c1 itself lengthened ((53865 + 128069) / 750 = 243 s -> would pass)."""
    s, _clk, _avail, adder = _phase_with_rate(monkeypatch)
    c1 = _r("c1", 128005, uncached=5952, max_new=SHORT_NEW)
    assert AS.verdict(s, adder, c1, s.running_batch) is None
    adder.can_run_list.append(c1)
    v = AS.verdict(s, adder, _r("c2", 128005, uncached=5952, max_new=2470), s.running_batch)
    assert v is not None and v[0] == AS.GATE, v
    assert AS.STATS["backfill_pass"] == 1 and AS.STATS["backfill_refused_too_long"] == 1


def test_head_delay_by_backfill_extends_is_bounded_per_phase_phase_budget(monkeypatch):
    """B3: every backfill extend pauses the decode the head waits for. LOG_S bounds the phase's SUM, not each chunk: with 29.5 s spent,
    a 1.2 s extend that would pass on its own is held."""
    s, _clk, _avail, adder = _phase_with_rate(monkeypatch)
    AS.state_of(s).bf_t = 29.5
    v = AS.verdict(s, adder, _r("c1", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch)
    assert v is not None and AS.STATS["backfill_refused_too_long"] == 1 and AS.STATS["backfill_pass"] == 0


def test_a_rid_the_adder_refuses_after_the_lane_is_counted_once(monkeypatch):
    """B4: the lane lets c1 through, the adder refuses it (it stays waiting); the next passes judge it again but neither the MAX_SCAN cap
    nor backfill_pass nor the phase's extend seconds count it twice."""
    s, clk, avail, adder = _phase_with_rate(monkeypatch)
    c1 = _r("c1", 128005, uncached=5952, max_new=SHORT_NEW)
    for _ in range(HOL.MAX_SCAN + 2):
        assert AS.verdict(s, adder, c1, s.running_batch) is None
        clk.adv(0.05)
        avail[0] += 40
        _next(s)
    st = AS.state_of(s)
    assert st.bf_n == 1 and AS.STATS["backfill_pass"] == 1
    assert abs(st.bf_t - 5952 / 5000.0) < 1e-6


def test_cofit_admits_first_and_the_lane_never_counts_it(monkeypatch):
    """B4b: a request that fits BESIDE the head is the co-fit's -- the lane neither counts it, nor spends its cap or extend budget on it."""
    s, clk, avail = _engaged(monkeypatch, running_reqs=[_r("run", 95904)])
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    assert AS.verdict(s, adder, _r("mid", 200000, uncached=5952, max_new=SHORT_NEW), s.running_batch) is None
    clk.adv(20.0)
    avail[0] = 75000
    _next(s)
    assert AS.verdict(s, adder, _r("mid2", 200000, uncached=5952, max_new=SHORT_NEW), s.running_batch) is None
    st = AS.state_of(s)
    assert AS.STATS["cofit_pass"] == 2 and AS.STATS["backfill_pass"] == 0 and st.bf_n == 0 and st.bf_t == 0.0
    assert not any(k.startswith("backfill_refused") and v for k, v in AS.STATS.items())


def test_one_runway_sample_per_admission_pass(monkeypatch):
    """B5: held candidates of ONE pass share one funds read (kv_budget walks the running set) -- not one per candidate; and two candidates
    of one pass never make a "rate" out of the same pass."""
    calls = []
    real = RG.funds_now
    monkeypatch.setattr(RG, "funds_now", lambda sched: (calls.append(1), real(sched))[1])
    s, clk, avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    for i in range(5):
        assert AS.verdict(s, adder, _r(f"q{i}", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is not None
        clk.adv(5.0)
        avail[0] += 3000
    assert len(calls) == 1 and AS.STATS["backfill_pass"] == 0
    _next(s)
    assert AS.verdict(s, adder, _r("q9", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch) is None
    assert len(calls) == 2
