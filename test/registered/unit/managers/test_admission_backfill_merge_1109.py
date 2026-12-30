"""formhp-admit-backfill-merge-1109: the merge of the backfill lane (61758da98) into the 7xa line (696afd444, ``_judge`` backbone).

The two sides formed the same two-lane rule (7xa: shared ``_judge`` for ``verdict`` and the chunk room's ``would_hold``; backfill: inline
in ``verdict`` + the third lane). The merge keeps ``_judge`` and puts the lane AFTER a failed co-fit and BEFORE the hold
(tiny -> cofit -> backfill -> hold). Four tests for the merge semantics ("fehlende Tests"):

(a) ``would_hold`` lets through what the lane lets through (same answer as ``verdict``, the hold numbers identical where both hold).
    Mutant: would_hold without the lane read -> the chunk room is told "held" for a request the admission admits (red).
(b) ``would_hold`` is READ-ONLY on the lane: no runway sample (``RG.funds_now`` not read), no counters, no state (STATS, bf_n/bf_t/bf_rids/
    bf_eta/bf_eta_pass/bf_rates/bf_ref/held...). Mutant: ``_bf_check(sample=True)`` or ``_backfill_lane`` in would_hold (red).
(c) ``FLLIPER_ADMIT_STARVE_BACKFILL=0``: ``verdict`` (and ``would_hold``) decide exactly as 7xa on a case matrix. The flag-0 tests use no
    name that 7xa lacks (env var as string, ``STATS.get``, ``getattr``) so the SAME tests also run unchanged on 696afd444 -- that run is the
    "bit-equal to 7xa" proof. Mutant: the lane running with the flag off (red).
(d) Order and no double count: a co-fit candidate counts ``cofit_pass`` only (lane never called, backfill_pass 0); tiny likewise; a rid the
    lane lets through counts ``backfill_pass`` once per rid however often it is judged again (``verdict`` over passes, interleaved
    ``would_hold``); the ``running`` the hold reports is the total ONCE (a request in both running_batch and can_run_list, and the lane's own
    backfills, are not counted twice).
"""
from __future__ import annotations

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
    for k in (AS.ENV, BF_ENV, AS.AGE_ENV, AS.TINY_ENV, AS.MAX_ENV, AS.COOLDOWN_ENV, AS.X_ENV, AS.LOG_ENV):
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


# ============================================================================================== (a) would_hold follows the lane
def test_a_would_hold_lets_through_what_the_lane_lets_through(monkeypatch):
    """The chunk room asks ``would_hold`` BEFORE the adder; the lane's c1 is admitted by ``verdict`` (backfill_pass), so ``would_hold`` must
    not say "held" for it. The refused ones (long residency, no room) stay held in both, with the same numbers."""
    s, _clk, _avail, adder = _phase_rates_known(monkeypatch)
    big = _r("big", 362320, uncached=350239)
    # the room asks first, the admission second -- per candidate, in the scheduler's order
    wh_c1 = AS.would_hold(s, _c1())
    assert wh_c1 is None
    assert AS.verdict(s, adder, _c1(), s.running_batch) is None and AS.STATS["backfill_pass"] == 1

    for mk, why in ((_long, "too_long"), (lambda: big, "no_room")):
        req = mk()
        wh = AS.would_hold(s, req)
        v = AS.verdict(s, adder, req, s.running_batch)
        assert wh is not None and v is not None and v[0] == AS.GATE, (why, wh, v)
        for k in ("price", "head_need", "pool", "head"):
            assert wh[k] == v[1][k], (why, k, wh, v)
        assert AS.STATS["backfill_refused_" + why] >= 1
    assert AS.STATS["backfill_pass"] == 1          # the refused ones were not let through by either
    # without the previous pass's rates the read-only check has nothing to promise with: held (the room errs toward the old behaviour)
    AS.reset_for_tests()
    s0, _c0, _a0 = _engaged(monkeypatch)
    assert AS.would_hold(s0, _c1()) is not None


def test_a_would_hold_agrees_with_verdict_without_an_estimate_and_with_the_lane_off(monkeypatch):
    """No runway reading yet (first pass of the phase): the lane contributes nothing -> both hold. Lane off: both hold c1, also in the
    phase where it would pass with the lane on (the 7xa answer)."""
    s, _clk, _avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    adder = SimpleNamespace(can_run_list=[])
    assert AS.would_hold(s, _c1()) is not None
    assert AS.verdict(s, adder, _c1(), s.running_batch) is not None
    AS.reset_for_tests()
    monkeypatch.setenv(BF_ENV, "0")
    s2, _c, _a, adder2 = _phase_rates_known(monkeypatch)
    assert AS.would_hold(s2, _c1()) is not None
    assert AS.verdict(s2, adder2, _c1(), s2.running_batch) is not None


# ============================================================================================== (b) would_hold is read-only on the lane
def test_b_would_hold_changes_no_counter_and_no_state_and_takes_no_sample(monkeypatch):
    """would_hold on a lane-passing, a lane-refused and a no-room candidate, over a phase with a rate: STATS and every lane field (bf_n,
    bf_t, bf_eta, bf_eta_pass, bf_rates, bf_ref, bf_rids, held...) identical before/after, and ``funds_now`` is never read (sample=False).
    Only ``verdict`` then moves the counters (one backfill_pass for c1)."""
    s, clk, avail, adder = _phase_rates_known(monkeypatch)
    calls = []
    real = RG.funds_now
    monkeypatch.setattr(RG, "funds_now", lambda sched: (calls.append(1), real(sched))[1])
    before = _snap(s)
    assert before["bf_rates"][0] is not None                  # a rate is known, so the check below is a real answer
    assert before["bf_eta_pass"] != before["bf_pass"]        # a verdict WOULD take this pass's sample -- would_hold must not
    answers = [AS.would_hold(s, req) for req in (_c1(), _long(), _r("big", 362320, uncached=350239), _r("small", 9000))]
    answers += [AS.would_hold(s, req) for req in (_c1(), _long())]                  # asked twice: still no effect
    assert answers[0] is None and answers[1] is not None and answers[2] is not None and answers[3] is None
    assert _snap(s) == before
    assert calls == []
    assert before["stats"]["backfill_pass"] == 0 and before["bf_n"] == 0
    # ... and verdict is what moves them: exactly one sample, one pass count
    assert AS.verdict(s, adder, _c1(), s.running_batch) is None
    after = _snap(s)
    assert len(calls) == 1 and after["stats"]["backfill_pass"] == 1 and after["bf_n"] == 1 and "c1" in after["bf_rids"]
    assert after["bf_eta_pass"] == after["bf_pass"]


def test_b_would_hold_before_any_sample_takes_none_either(monkeypatch):
    """Fresh phase (no sample, no rates): would_hold holds (no_eta) and still writes nothing -- no sample taken just to answer."""
    s, _clk, _avail = _engaged(monkeypatch)
    _lines(monkeypatch)
    calls = []
    real = RG.funds_now
    monkeypatch.setattr(RG, "funds_now", lambda sched: (calls.append(1), real(sched))[1])
    before = _snap(s)
    assert AS.would_hold(s, _c1()) is not None
    assert _snap(s) == before and calls == [] and before["bf_eta"] == []


# ============================================================================================== (c) flag 0 == 7xa
# NOTE: this block uses only names 7xa has (the env var as a string, STATS.get, getattr) -- the identical tests run on 696afd444.
def _hold_numbers(rows_price, running=RUNNING):
    return dict(head="head1"[:8], price=rows_price, running=running, head_need=HEAD_NEED, pool=POOL)


_MATRIX = [
    # name, running_reqs, candidate, verdict is None?, STATS delta per call, price of the hold
    ("head", None, lambda: _r("head1", HEAD_NEED - 4096), True, {}, None),
    ("tiny", None, lambda: _r("small", 9000), True, {"tiny_pass": 1}, None),
    ("cofit", [_r("run", 95904)], lambda: _r("mid", 200000), True, {"cofit_pass": 1}, None),
    ("hold_lane_eligible", None, _c1, False, {"holds": 1}, C1_FOOT),
    ("hold_long_residency", None, _long, False, {"holds": 1}, 132101),
    ("hold_no_room", None, lambda: _r("big", 362320, uncached=350239), False, {"holds": 1}, 366416),
]


@pytest.mark.parametrize("name,running_reqs,mk,passes,delta,price", _MATRIX, ids=[m[0] for m in _MATRIX])
def test_c_flag_off_verdict_and_would_hold_decide_as_7xa(monkeypatch, name, running_reqs, mk, passes, delta, price):
    """Flag 0 on a case matrix (head / tiny / cofit / lane-eligible / long residency / no room), each judged in TWO passes of the phase (the
    second must hold again, not turn into an admit): the 7xa answers -- tiny/cofit pass with their own counter, everything else is the
    starve_hold with 7xa's numbers -- and not one backfill counter, field or refusal moves."""
    monkeypatch.setenv(BF_ENV, "0")
    s, clk, avail, adder = _phase_with_rate(monkeypatch, running_reqs)
    st = AS.state_of(s)
    run_total = (RUNNING if running_reqs is None else 95904 + 4096)
    base = dict(AS.STATS)
    held0, held_total0 = st.held, st.held_total
    for i in range(2):
        req = mk()
        wh = AS.would_hold(s, req)
        v = AS.verdict(s, adder, req, s.running_batch)
        if passes:
            assert v is None and wh is None, (name, i, v, wh)
        else:
            assert v is not None and v[0] == "starve_hold" == AS.GATE, (name, i, v)
            assert v[1]["price"] == price and v[1]["running"] == run_total and v[1]["head_need"] == HEAD_NEED and v[1]["pool"] == POOL
            assert wh is not None and wh["price"] == price and wh["running"] == run_total and wh["pool"] == POOL, (name, i, wh)
        clk.adv(0.05)
        avail[0] += 40
        _next(s)
    for k, v in AS.STATS.items():
        assert v - base.get(k, 0) == 2 * delta.get(k, 0), (name, k, v, base.get(k, 0), delta)
    assert not any(k.startswith("backfill") and v for k, v in AS.STATS.items()), dict(AS.STATS)
    assert getattr(st, "bf_n", 0) == 0 and getattr(st, "bf_t", 0.0) == 0.0 and not getattr(st, "bf_rids", {})
    assert not getattr(st, "bf_ref", {})
    assert st.held - held0 == (0 if passes else 2) and st.held_total - held_total0 == (0 if passes else 2)


def test_c_flag_on_differs_exactly_on_the_lane_case(monkeypatch):
    """Guard against a vacuous matrix: the lane-eligible case is the one that differs with the flag on (admitted as backfill, would_hold
    None); the other hold cases (long residency / no room) and tiny / cofit are the same as with the flag off."""
    s, _clk, _avail, adder = _phase_with_rate(monkeypatch)
    assert AS.verdict(s, adder, _c1(), s.running_batch) is None
    assert AS.verdict(s, adder, _long(), s.running_batch)[0] == AS.GATE
    assert AS.verdict(s, adder, _r("big", 362320, uncached=350239), s.running_batch)[0] == AS.GATE
    assert AS.verdict(s, adder, _r("small", 9000), s.running_batch) is None
    assert AS.STATS["backfill_pass"] == 1 and AS.STATS["tiny_pass"] == 1


def test_c_hold_numbers_are_the_same_with_the_flag_on_and_off(monkeypatch):
    """The hold the lane refuses reports the same numbers as 7xa (``running`` is the total, not total minus the lane's backfills)."""
    out = []
    for flag in ("0", "1"):
        AS.reset_for_tests()
        monkeypatch.setenv(BF_ENV, flag)
        s, _clk, _avail, adder = _phase_with_rate(monkeypatch)
        out.append(AS.verdict(s, adder, _long(), s.running_batch))
    assert out[0] is not None and out[0][0] == AS.GATE
    assert out[0][1]["running"] == out[1][1]["running"] and out[0][1]["price"] == out[1][1]["price"]
    assert {k: v for k, v in out[0][1].items() if k != "head_waited_s"} == {k: v for k, v in out[1][1].items() if k != "head_waited_s"}


# ============================================================================================== (d) order and no double count
def test_d_cofit_comes_before_the_lane_and_counts_cofit_only(monkeypatch):
    """A candidate that fits beside the head (head + running + foot <= pool) is the co-fit's: cofit_pass == 1, backfill_pass == 0, the lane is
    never called (neither the counting lane nor the checker), no lane state moves. Tiny likewise. Only a candidate that does NOT fit beside
    the head reaches the lane -- asked AFTER the co-fit failed (here refused: this running set leaves the head no runway to wait for)."""
    s, _clk, _avail, adder = _phase_with_rate(monkeypatch, [_r("run", 95904)])
    base = dict(AS.STATS)
    seen = []
    real_lane, real_chk = AS._backfill_lane, AS._bf_check
    monkeypatch.setattr(AS, "_backfill_lane", lambda *a, **k: (seen.append("lane"), real_lane(*a, **k))[1])
    monkeypatch.setattr(AS, "_bf_check", lambda *a, **k: (seen.append("chk"), real_chk(*a, **k))[1])
    st = AS.state_of(s)
    mid = _r("mid", 200000, uncached=5952, max_new=SHORT_NEW)          # head 366282 + running 100000 + 200064 <= pool
    assert AS.verdict(s, adder, mid, s.running_batch) is None
    assert AS.verdict(s, adder, _r("small", 9000), s.running_batch) is None
    assert seen == []
    assert AS.STATS["cofit_pass"] - base["cofit_pass"] == 1 and AS.STATS["tiny_pass"] - base["tiny_pass"] == 1
    assert AS.STATS["backfill_pass"] == 0 and st.bf_n == 0 and st.bf_t == 0.0 and not st.bf_rids
    assert {k: v for k, v in AS.STATS.items() if k.startswith("backfill")} == {k: v for k, v in base.items() if k.startswith("backfill")}
    # head + running + foot > pool: the co-fit fails, only now the lane is asked (through verdict, not through the counting-free checker alone)
    wide = _r("wide", 600000, uncached=5952, max_new=SHORT_NEW)
    v = AS.verdict(s, adder, wide, s.running_batch)
    assert v is not None and v[0] == AS.GATE
    assert seen[:2] == ["lane", "chk"] and AS.STATS["cofit_pass"] - base["cofit_pass"] == 1 and AS.STATS["backfill_pass"] == 0


def test_d_backfill_pass_counts_each_rid_once_over_passes_and_would_hold_calls(monkeypatch):
    """c1 and c2 are let through by the lane, the adder refuses them (they stay waiting): over MAX_SCAN + 2 passes, with the room's
    ``would_hold`` before every ``verdict``, ``backfill_pass`` is 2 (one per rid), ``bf_n`` 2, ``bf_t`` the two extends once, no extra
    refusal."""
    s, clk, avail, adder = _phase_rates_known(monkeypatch)
    base_ref = {k: v for k, v in AS.STATS.items() if k.startswith("backfill_refused")}
    c1, c2 = _c1(), _r("c2", 128005, uncached=5952, max_new=SHORT_NEW)
    for _ in range(HOL.MAX_SCAN + 2):
        for req in (c1, c2):
            assert AS.would_hold(s, req) is None
            assert AS.verdict(s, adder, req, s.running_batch) is None
        clk.adv(0.05)
        avail[0] += 40
        _next(s)
    st = AS.state_of(s)
    assert AS.STATS["backfill_pass"] == 2 and st.bf_n == 2 and set(st.bf_rids) == {"c1", "c2"}
    assert abs(st.bf_t - 2 * 5952 / 5000.0) < 1e-6
    assert AS.STATS["cofit_pass"] == 0 and AS.STATS["tiny_pass"] == 0
    assert {k: v for k, v in AS.STATS.items() if k.startswith("backfill_refused")} == base_ref


def test_d_the_hold_reports_the_running_total_once(monkeypatch):
    """c1 is admitted by the lane and sits in BOTH the running batch and the adder's can_run_list (one object): ``running`` of the next
    hold is RUNNING + C1_FOOT once -- not twice, and not reduced by the lane's own backfill rows."""
    s, _clk, _avail, adder = _phase_rates_known(monkeypatch)
    c1 = _c1()
    assert AS.verdict(s, adder, c1, s.running_batch) is None
    s.running_batch.reqs.append(c1)
    adder.can_run_list.append(c1)
    v = AS.verdict(s, adder, _r("big", 362320, uncached=350239), s.running_batch)
    assert v is not None and v[0] == AS.GATE
    assert v[1]["running"] == RUNNING + C1_FOOT, v
    assert AS.STATS["backfill_pass"] == 1
