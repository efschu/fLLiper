"""formhp-admit-backfill-merge-1109, review follow-ups: A1, A3, A4, A5, A6a, A6b and the lane's own
extend switch.

A1  the rates of a phase never answer ``would_hold`` of the next one (``_pick`` and ``_release`` reset ``bf_rates``).
A3  the residency counts the UNCLIPPED rest ``max_new - out`` (the footprint's reserve is clipped at 4096).
A4  the extends of ONE pass run in series: each candidate's residency carries the extend seconds of the backfills this pass already let through.
A5  the rule: the fits / the median once per pass in ``pass_begin``, never in ``verdict`` /
    ``would_hold``; the running set is walked once per call.
A6a ``backfill_lend_then_hold``: ``verdict`` holds a rid the chunk room was lent for this pass.
A6b the RELEASE line names the backfills still running and ``bf_overrun_s``.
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
from flliper.srt.managers import admission_budget as AB  # noqa: E402
from flliper.srt.managers import admission_starvation as AS  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as DSV  # noqa: E402
from flliper.srt.pdflip import hol_overtake as HOL  # noqa: E402

BF_ENV = "FLLIPER_ADMIT_STARVE_BACKFILL"     # the literal, so the flag-0 tests also import on 7xa (which has no AS.BF_ENV)
POOL = 1048576
HEAD_NEED = 366282          # head ctx 362186 + decode reserve 4096 (the boot episode's numbers)
RUNNING = 736159            # running ctx 732063 + reserve 4096
SHORT_NEW = 64
ROUND_MS = 40.0
C1_FOOT = 128005 + SHORT_NEW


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
    for k in (AS.ENV, BF_ENV, AS.BF_EXTEND_ENV, AS.AGE_ENV, AS.TINY_ENV, AS.MAX_ENV, AS.COOLDOWN_ENV, AS.X_ENV, AS.LOG_ENV):
        monkeypatch.delenv(k, raising=False)
    yield
    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()


# ------------------------------------------------------------------------------- doubles (same shape as test_admission_backfill_1109.py)
def _r(rid, ctx, uncached=None, max_new=4096):
    req = SimpleNamespace(rid=rid, full_untruncated_fill_ids=list(range(ctx)), output_ids=[],
                          sampling_params=SimpleNamespace(max_new_tokens=max_new))
    if uncached is not None:
        setattr(req, DAR.XGATE_ATTR, (uncached, POOL))
    return req


def _sched(avail):
    s = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(size=POOL, available_size=lambda: avail[0]),
                        tree_cache=SimpleNamespace(evictable_size=lambda: 0), chunked_req=None)
    s.__dict__[DAR.STATE_ATTR] = {"head1": {"t0": 975.0, "k": 3, "gates": {"loadback_no_room": 3},
                                            "last": ("loadback_no_room", "NO_TOKEN"), "nums": {}}}
    s.waiting_queue = [_r("head1", HEAD_NEED - 4096)]
    s.running_batch = SimpleNamespace(reqs=[_r("run", RUNNING - 4096)], is_empty=lambda: False)
    return s


def _engaged(monkeypatch, running_reqs=None):
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    avail = [60000]
    s = _sched(avail)
    if running_reqs is not None:
        s.running_batch = SimpleNamespace(reqs=list(running_reqs), is_empty=lambda: False)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"
    return s, clk, avail


def _next(s):
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"


def _lines(monkeypatch, tok_s=5000.0):
    monkeypatch.setitem(DS.EFF_ROUND, "ms", ROUND_MS)
    monkeypatch.setattr(CF, "longrest_pass_tok_s", lambda rows: tok_s)
    monkeypatch.setattr(CF, "wide_pass_line", lambda points=None: (0.0, 1000.0 / tok_s))   # the lane reads the lines once per pass (pass_begin): a, b ms/row
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: (0.0, 1000.0 / tok_s))
    monkeypatch.setattr(LP, "learned_model", lambda: None)
    monkeypatch.setattr(PDC, "plain_rounds", lambda: [(6000, 6000.0 / tok_s * 1000.0)])


def _phase_with_rate(monkeypatch, running_reqs=None):
    """engaged phase, one runway sample taken by a held c0, then 20 s with the funds up 15000 rows (750 rows/s) -> shadow runway 71.8 s
    (flag on). Returns the state of the NEXT pass: the lane can admit a short candidate now."""
    s, clk, avail = _engaged(monkeypatch, running_reqs)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    AS.verdict(s, adder, _r("c0", 128005, uncached=5952, max_new=SHORT_NEW), s.running_batch)
    clk.adv(20.0)
    avail[0] = 75000
    _next(s)
    return s, clk, avail, adder


def _phase_rates_known(monkeypatch, running_reqs=None):
    """``_phase_with_rate`` plus a second sample (a held long-residency request takes it) and one more pass: the NEXT pass starts with a
    runway reading from the previous pass -- the only reading a read-only ``would_hold`` (sample=False) may use."""
    s, clk, avail, adder = _phase_with_rate(monkeypatch, running_reqs)
    assert AS.verdict(s, adder, _r("sampler", 128005, uncached=5952, max_new=4096), s.running_batch) is not None    # sample 2 -> rate known
    clk.adv(0.05)
    avail[0] += 40
    _next(s)
    return s, clk, avail, adder


def _c1():
    return _r("c1", 128005, uncached=5952, max_new=SHORT_NEW)        # the lane lets it through (resident 1.2 s + 64 x 40 ms ~ 3.8 s < 72 s)


def _long():
    return _r("long_turn", 128005, uncached=5952, max_new=4096)      # resident 165 s > 72 s: the lane refuses (too_long)


def _snap(s):
    """everything the lane may write: STATS and every _State field except the head's own bookkeeping that pass_begin owns."""
    st = AS.state_of(s)
    return dict(stats=dict(AS.STATS), bf_n=st.bf_n, bf_t=st.bf_t, bf_eta=list(st.bf_eta), bf_ref=dict(st.bf_ref), bf_rids=dict(st.bf_rids),
                bf_pass=st.bf_pass, bf_eta_pass=st.bf_eta_pass, bf_rates=st.bf_rates, held=st.held, held_total=st.held_total,
                holds_by_rid=dict(st.holds_by_rid), cooldown=dict(st.cooldown), logged=dict(st.logged), head=st.head,
                head_foot=st.head_foot, pool=st.pool, infeasible=set(st.infeasible), open=dict(AS._OPEN))


# ============================================================================================== A1 phase change
def _book(s, rid, age, now):
    s.__dict__[DAR.STATE_ATTR][rid] = {"t0": now - age, "k": 3, "gates": {"loadback_no_room": 3}, "last": ("loadback_no_room", "NO_TOKEN"), "nums": {}}


def test_a1_release_and_engage_drop_the_rates_of_the_previous_phase(monkeypatch):
    """Phase 1 knows a rate (``would_hold`` lets c1 through). The head is admitted (RELEASE), a NEW head engages: ``would_hold`` asked BEFORE any
    ``verdict`` of the new phase must hold -- the old head's rate and load-back rows must not answer for the new one (else the room is lent and
    ``verdict`` then holds with no_eta)."""
    s, clk, avail, adder = _phase_rates_known(monkeypatch)
    st = AS.state_of(s)
    assert AS.would_hold(s, _c1()) is None and st.bf_rates[0] is not None
    AS.note_admitted_wait(s, "head1", 30.0)                                  # RELEASE
    assert st.head is None and st.bf_rates == (None, None, None) and st.bf_cost is None
    s.waiting_queue = [_r("head2", HEAD_NEED - 4096)]
    _book(s, "head2", 25.0, clk.t)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head2"
    assert st.bf_rates == (None, None, None) and st.bf_cost is not None     # fresh phase, fresh cost lines
    assert AS.would_hold(s, _c1()) is not None                               # no rate of THIS phase yet: held, the room is not lent


def test_a1_engage_without_a_release_also_clears(monkeypatch):
    """``_pick`` alone (the head vanished without ``_release`` having run) clears the rates, the cost lines and the crossing mark too."""
    s, clk, avail, adder = _phase_rates_known(monkeypatch)
    st = AS.state_of(s)
    st.bf_cross_t = 123.0
    st.head = None                                                           # a state the guard reached without ``_release``
    s.waiting_queue = [_r("head2", HEAD_NEED - 4096)]
    _book(s, "head2", 25.0, clk.t)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head2"
    assert st.bf_rates == (None, None, None) and st.bf_cross_t is None and st.bf_n == 0 and not st.bf_rids
    assert AS.would_hold(s, _c1()) is not None


# ============================================================================================== A3 unclipped residency
def test_a3_residency_counts_the_unclipped_rest(monkeypatch):
    """The footprint's reserve is clipped (here 1000 rows): a 32768-token request resides 1.2 s + 1000 x 40 ms = 41 s on the clipped rest
    (< the 72 s runway: admitted) but 1.2 s + 32768 x 40 ms = 1312 s on its real rest. The lane must refuse it; a request whose real rest IS
    1000 is still admitted."""
    monkeypatch.setattr(DSV, "_clip_max_new", lambda: 1000)
    s, _clk, _avail, adder = _phase_rates_known(monkeypatch)
    assert AS.would_hold(s, _r("big_rest", 128005, uncached=5952, max_new=32768)) is not None
    v = AS.verdict(s, adder, _r("big_rest", 128005, uncached=5952, max_new=32768), s.running_batch)
    assert v is not None and v[0] == AS.GATE and AS.STATS["backfill_pass"] == 0
    assert AS.STATS["backfill_refused_too_long"] >= 1
    assert AS.would_hold(s, _r("ok_rest", 128005, uncached=5952, max_new=1000)) is None
    assert AS.verdict(s, adder, _r("ok_rest", 128005, uncached=5952, max_new=1000), s.running_batch) is None
    assert AS.STATS["backfill_pass"] == 1


def test_a3_decode_rows_helper():
    req = _r("x", 100, max_new=32768)
    req.output_ids = list(range(100))
    assert AS._bf_decode_rows(req, 1100, 100) == 32668                       # max_new - out, not the clipped 1000
    assert AS._bf_decode_rows(_r("y", 100, max_new=500), 600, 100) == 500    # never below the footprint's own reserve
    r0 = _r("z", 100)
    r0.sampling_params = SimpleNamespace(max_new_tokens=None)
    assert AS._bf_decode_rows(r0, 4196, 100) == 4096                         # no limit given: the clipped reserve (as before)


# ============================================================================================== A4 extends in series
def test_a4_backfills_of_one_pass_carry_the_extends_of_the_earlier_ones(monkeypatch):
    """Runway ~72 s. Each candidate extends 20 s (100000 uncached tokens at 5000 tok/s) and decodes 64 tokens (2.6 s): resident 22.6 s alone, but
    its extend starts only after the earlier backfills' extends: the 1st/2nd/3rd end at 22.6 / 42.6 / 62.6 s (< 72 s: admitted), the 4th at
    82.6 s (> 72 s: held). Next pass the series starts empty again: the 4th is admitted."""
    monkeypatch.setenv(AS.BF_EXTEND_ENV, "100")
    s, clk, avail, adder = _phase_rates_known(monkeypatch)
    cs = [_r(f"s{i}", 128005, uncached=100000, max_new=SHORT_NEW) for i in range(4)]
    got = [AS.verdict(s, adder, c, s.running_batch) for c in cs]
    assert [g is None for g in got] == [True, True, True, False], got
    assert AS.STATS["backfill_pass"] == 3 and abs(AS.state_of(s).bf_pass_t - 60.0) < 1e-6
    assert AS.STATS["backfill_refused_too_long"] >= 1
    clk.adv(0.05)
    avail[0] += 40
    _next(s)
    assert AS.state_of(s).bf_pass_t == 0.0
    assert AS.verdict(s, adder, cs[3], s.running_batch) is None              # alone in its pass: 22.6 s < runway
    assert AS.STATS["backfill_pass"] == 4


def test_a4_a_rid_judged_again_in_its_pass_does_not_wait_for_itself(monkeypatch):
    """The pending seconds exclude the candidate's own extend (judged twice in one pass it is still alone in the series)."""
    monkeypatch.setenv(AS.BF_EXTEND_ENV, "100")
    s, _clk, _avail, adder = _phase_rates_known(monkeypatch)
    c = _r("s0", 128005, uncached=100000, max_new=SHORT_NEW)
    assert AS.verdict(s, adder, c, s.running_batch) is None
    assert AS.verdict(s, adder, c, s.running_batch) is None
    assert AS.STATS["backfill_pass"] == 1 and abs(AS.state_of(s).bf_pass_t - 20.0) < 1e-6


def test_the_extend_budget_has_its_own_switch(monkeypatch):
    """The phase's extend ceiling is FLLIPER_ADMIT_STARVE_BACKFILL_EXTEND_S; the ADMIT-STARVED log throttle (LOG_S) no longer moves it."""
    monkeypatch.setenv(AS.LOG_ENV, "0.5")                                    # a tiny log throttle: used to cap the lane at 0.5 s of extends
    s, _clk, _avail, adder = _phase_rates_known(monkeypatch)
    assert AS.verdict(s, adder, _c1(), s.running_batch) is None              # extend 1.19 s: admitted
    AS.reset_for_tests()
    monkeypatch.setenv(AS.BF_EXTEND_ENV, "0.5")
    s2, _c2, _a2, adder2 = _phase_rates_known(monkeypatch)
    v = AS.verdict(s2, adder2, _c1(), s2.running_batch)
    assert v is not None and AS.STATS["backfill_refused_too_long"] >= 1


# ============================================================================================== A5 O(1) between RUNs
def _spy_cost_sources(monkeypatch):
    calls = {"wide": 0, "line": 0, "model": 0, "plain": 0, "longrest": 0}
    tok_s = 5000.0

    def mk(key, val):
        def f(*a, **k):
            calls[key] += 1
            return val() if callable(val) else val
        return f

    monkeypatch.setattr(CF, "wide_pass_line", mk("wide", (0.0, 1000.0 / tok_s)))
    monkeypatch.setattr(CF, "chunk_line", mk("line", (0.0, 1000.0 / tok_s)))
    monkeypatch.setattr(LP, "learned_model", mk("model", None))
    monkeypatch.setattr(PDC, "plain_rounds", mk("plain", [(6000, 1200.0), (4000, 800.0), (5000, 1000.0)]))
    monkeypatch.setattr(CF, "longrest_pass_tok_s", mk("longrest", tok_s))
    return calls


def test_a5_the_cost_lines_are_computed_once_per_pass_not_per_candidate(monkeypatch):
    """pass_begin fits / sorts ONCE; ``verdict`` and ``would_hold`` over many candidates read the snapshot (0 further fits, 0 further sorts)."""
    s, clk, avail, adder = _phase_rates_known(monkeypatch)
    calls = _spy_cost_sources(monkeypatch)
    clk.adv(0.05)
    avail[0] += 40
    _next(s)                                                                 # the pass: the one computation
    assert calls == {"wide": 1, "line": 1, "model": 1, "plain": 1, "longrest": 0}, calls
    reqs = [_c1(), _long(), _r("big", 362320, uncached=350239), _r("n1", 128005, uncached=5952, max_new=SHORT_NEW),
            _r("n2", 128005, uncached=90000, max_new=SHORT_NEW)]
    for _ in range(3):
        for r in reqs:
            AS.would_hold(s, r)
            AS.verdict(s, adder, r, s.running_batch)
    assert calls == {"wide": 1, "line": 1, "model": 1, "plain": 1, "longrest": 0}, calls
    _next(s)
    assert calls["wide"] == 2 and calls["plain"] == 2                        # the next pass computes again, once


def test_a5_the_snapshot_answers_like_the_old_per_call_chain(monkeypatch):
    """Source order of ``_BfCost.finish_s``: wide line (>= WIDE_PASS_MIN_ROWS) else the all-pass line, else the knee model, else the median."""
    cost = AS._BfCost((100.0, 0.1), (200.0, 0.2), 2048, None, 4000.0)
    assert cost.finish_s(0) == 0.0
    assert cost.finish_s(10000) == pytest.approx((100.0 + 1000.0) / 1000.0)  # wide
    assert cost.finish_s(1000) == pytest.approx((200.0 + 200.0) / 1000.0)    # below the wide threshold: the all-pass line
    no_wide = AS._BfCost(None, (200.0, 0.2), 2048, None, 4000.0)
    assert no_wide.finish_s(10000) == pytest.approx((200.0 + 2000.0) / 1000.0)
    model = SimpleNamespace(wall_ms=lambda n: 500.0 + 0.5 * n)
    assert AS._BfCost(None, None, 2048, model, 4000.0).finish_s(1000) == pytest.approx(1.0)
    assert AS._BfCost(None, None, 2048, None, 4000.0).finish_s(8000) == pytest.approx(2.0)
    assert AS._BfCost(None, None, 2048, None, None).finish_s(8000) is None
    assert AS._bf_finish_s(8000, None) is None


def test_a5_the_running_set_is_walked_once_per_call(monkeypatch):
    """``_judge`` gives total, the backfills' part and the context in ONE walk: one ``_running_split`` per ``verdict`` / ``would_hold``, and each
    running request's footprint is read once (not twice, as ``_running_rows`` + ``_running_split`` did)."""
    s, _clk, _avail, adder = _phase_rates_known(monkeypatch)
    extra = _r("e1", 20000)
    adder.can_run_list.append(extra)
    splits = []
    real_split = AS._running_split
    monkeypatch.setattr(AS, "_running_split", lambda *a, **k: (splits.append(1), real_split(*a, **k))[1])
    seen = []
    real_fp = AB.footprint_rows
    monkeypatch.setattr(AB, "footprint_rows", lambda r, *a, **k: (seen.append(r), real_fp(r, *a, **k))[1])
    run = s.running_batch.reqs[0]
    cand = _long()                                                           # held (too long): reaches the lane
    assert AS.verdict(s, adder, cand, s.running_batch) is not None
    assert len(splits) == 1
    assert seen.count(run) == 1 and seen.count(extra) == 1 and seen.count(cand) == 1
    del splits[:], seen[:]
    assert AS.would_hold(s, cand) is not None
    assert len(splits) == 1 and seen.count(run) == 1 and seen.count(cand) == 1


def test_a5_the_fe_cost_string_names_the_lane():
    f = AS._fe()
    assert f is not None
    hyp = fe._FEATURES[AS.FE_NAME].hyp
    assert "backfill_lane" in hyp.cost and "once_per_pass" in hyp.cost


# ============================================================================================== A6a lend then hold
def test_a6a_verdict_counts_a_hold_of_a_rid_the_room_was_lent_for(monkeypatch):
    s, _clk, _avail, adder = _phase_rates_known(monkeypatch)
    g = RG.get(s)
    g.grow_for = ["long_turn", "c1"]
    before = list(g.grow_for)
    snap = dict(AS.STATS)
    AS.would_hold(s, _long())
    assert dict(AS.STATS) == snap and g.grow_for == before                   # the read-only side counts and memoizes nothing
    assert AS.verdict(s, adder, _long(), s.running_batch) is not None
    assert AS.STATS["backfill_lend_then_hold"] == 1
    assert AS.verdict(s, adder, _r("big", 362320, uncached=350239), s.running_batch) is not None
    assert AS.STATS["backfill_lend_then_hold"] == 1                          # a hold of a rid the room was NOT lent for: not counted
    assert AS.verdict(s, adder, _c1(), s.running_batch) is None              # c1 is in grow_for too, but the lane admits it
    assert AS.STATS["backfill_lend_then_hold"] == 1                          # admitted by the lane: no lend-then-hold


def test_a6a_flag_off_counts_nothing(monkeypatch):
    monkeypatch.setenv(BF_ENV, "0")
    s, _clk, _avail, adder = _phase_rates_known(monkeypatch)
    RG.get(s).grow_for = ["long_turn"]
    assert AS.verdict(s, adder, _long(), s.running_batch) is not None
    assert AS.STATS["backfill_lend_then_hold"] == 0


# ============================================================================================== A6b RELEASE line
def test_a6b_release_names_the_running_backfills_and_the_overrun(monkeypatch, caplog):
    """c1 is let through and runs (running batch); the running set then drains so the head could start (lane sample: shadow runway 0); the head
    is admitted 7 s later. RELEASE: ``backfill_running=1``, ``bf_overrun_s=7.0``."""
    s, clk, avail, adder = _phase_rates_known(monkeypatch)
    c1 = _c1()
    assert AS.verdict(s, adder, c1, s.running_batch) is None
    s.running_batch.reqs = [c1]                                              # the old running set ended; the backfill still decodes
    clk.adv(0.05)
    _next(s)
    big = _r("c2", 600000, uncached=5952, max_new=SHORT_NEW)                 # does not fit beside head + c1: reaches the lane, takes the sample
    assert AS.verdict(s, adder, big, s.running_batch) is not None
    st = AS.state_of(s)
    assert st.bf_cross_t == clk.t
    clk.adv(7.0)
    with caplog.at_level(logging.INFO, logger=AS.logger.name):
        AS.note_admitted_wait(s, "head1", 60.0)
    rel = [r for r in caplog.messages if "RELEASE" in r]
    assert len(rel) == 1, rel
    assert "backfill_running=1" in rel[0] and "bf_overrun_s=7.0" in rel[0] and "backfill_pass=1" in rel[0], rel[0]


def test_a6b_without_a_crossing_the_overrun_is_zero(monkeypatch, caplog):
    s, clk, avail, adder = _phase_rates_known(monkeypatch)
    assert AS.verdict(s, adder, _c1(), s.running_batch) is None
    with caplog.at_level(logging.INFO, logger=AS.logger.name):
        AS.note_admitted_wait(s, "head1", 60.0)
    rel = [r for r in caplog.messages if "RELEASE" in r]
    assert len(rel) == 1 and "bf_overrun_s=0.0" in rel[0] and "backfill_running=0" in rel[0], rel
