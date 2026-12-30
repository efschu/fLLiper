"""formhp-h1-1111: a head that cannot start by itself while NOTHING serves does not hold the others (STARVE-GUARD, boot 034501).

Boot 034501 and the wedge (4..7 queued, 0 running, 30 s..300 s without a first token): head 91291978 (footprint
622914, pool 1048576) was refused by its OWN gate (``loadback_no_room``: 426176 host rows, free 39168 + eviction budget 0; later ``D-NOFUND-HEAD``),
nothing ran, and the guard held df8a411a / ed300865 / 739a82e3 (footprints ~430k, each admissible alone) as ``starve_hold`` -- 194 holds,
``backfill_pass=0 backfill_refused={no_eta:183,no_room:7,too_long:4}``: without anything running the backfill lane has no runway estimate
(no_eta) and refuses every candidate. The fix: ``_head_stuck`` (nothing in the running batch, no chunked request, the head's last refusal is
its own load-back gate or the no-fund counter runs) lets the requests behind it pass as long as they fit the pool beside what
already runs (capacity still counts). Each test opens the pass with ``pass_begin`` as the scheduler does.

Mutants (each red here): ``_head_stuck`` always None (test 1, 2, 3, 6); the capacity check dropped (test 4); the running batch not looked at
(test 5); the no-fund branch dropped (test 3); the switch ignored (test 7).
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.managers import admission_starvation as AS  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402

POOL = 1048576
HEAD_CTX = 618818            # 91291978: extend 618818, + the decode reserve 4096 = footprint 622914
FOLLOW_CTX = 425322          # df8a411a: pp 425322 (+ 4096 = footprint 429418)


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()
    for k in (AS.ENV, AS.BF_ENV, AS.AGE_ENV, AS.TINY_ENV, AS.MAX_ENV, AS.COOLDOWN_ENV, AS.X_ENV, AS.LOG_ENV, AS.STUCK_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(AS, "_now", Clock())
    yield
    fe.reset_for_tests()
    lbb.reset_for_tests()
    AS.reset_for_tests()


def _r(rid, ctx, max_new=4096):
    return SimpleNamespace(rid=rid, full_untruncated_fill_ids=list(range(ctx)), output_ids=[],
                           sampling_params=SimpleNamespace(max_new_tokens=max_new))


def _sched(running=(), head_gate="loadback_no_room"):
    """solo-D double: the head's book entry as the boot showed it (its OWN gate last), a running batch of ``running``."""
    s = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(size=POOL, available_size=lambda: 60000),
                        tree_cache=SimpleNamespace(evictable_size=lambda: 0), chunked_req=None)
    s.__dict__[DAR.STATE_ATTR] = {"head1": {"t0": 975.0, "k": 64, "gates": {head_gate: 64},
                                            "last": (head_gate, "NO_TOKEN"), "nums": {}}}
    s.waiting_queue = [_r("head1", HEAD_CTX), _r("f1", FOLLOW_CTX), _r("f2", FOLLOW_CTX), _r("f3", FOLLOW_CTX)]
    s.running_batch = SimpleNamespace(reqs=list(running), is_empty=lambda: not running)
    return s


def _engaged(s):
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"
    return s


def _refuse_head(s, gate="loadback_no_room"):
    """the adder tried the head first IN this pass and the book recorded its own refusal (DAR.note: the count ``k`` grows)."""
    ent = s.__dict__[DAR.STATE_ATTR]["head1"]
    ent["k"] += 1
    ent["last"] = (gate, "NO_TOKEN")


def _adder(*taken):
    return SimpleNamespace(can_run_list=list(taken))


def test_the_boot_case_nothing_runs_the_head_is_stuck_and_the_followers_pass():
    """05:18: head 91291978 on loadback_no_room, 0 running; df8a411a / ed300865 / 739a82e3 -- each admissible alone -- pass (before: starve_hold)."""
    s = _engaged(_sched())
    _refuse_head(s)
    f1, f2 = s.waiting_queue[1], s.waiting_queue[2]
    assert AS.verdict(s, _adder(), f1, s.running_batch) is None
    assert AS.verdict(s, _adder(f1), f2, s.running_batch) is None          # the adder took f1 this pass: capacity beside it still fits
    assert AS.STATS["stuck_head_pass"] == 2 and AS.STATS["holds"] == 0
    assert AS.STATS["backfill_refused_no_eta"] == 0                        # the lane (and its no_eta) is not asked at all


def test_would_hold_is_the_same_rule_read_only():
    """The chunk room asks ``would_hold`` before the adder: a stuck head holds nobody there either."""
    s = _engaged(_sched())
    _refuse_head(s)
    assert AS.would_hold(s, s.waiting_queue[1], s.running_batch) is None
    assert AS.STATS["stuck_head_pass"] == 0                                # read-only: nothing counted


def test_the_no_fund_counter_also_makes_the_head_stuck():
    """``D-NOFUND-HEAD`` state (a no-fund pass counted) without a load-back gate on the book: the same release."""
    s = _sched(head_gate="starve_hold")                                    # the head's last book gate is not its own refusal
    s.__dict__["_pdflip_nofund_head_state"] = 3
    s.__dict__[DAR.STATE_ATTR]["head1"]["gates"] = {"loadback_no_room": 50, "starve_hold": 14}   # mostly KV gates: the guard engages
    _engaged(s)
    assert AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch) is None
    assert AS.STATS["stuck_head_pass"] == 1


def test_capacity_still_counts_the_third_follower_does_not_fit_beside_the_two():
    """Release is not a waiver of the pool: f1 + f2 take 858836 rows, f3 (429418) does not fit beside them -> held (no_room is the pool's, not the guard's)."""
    s = _engaged(_sched())
    _refuse_head(s)
    f1, f2, f3 = s.waiting_queue[1:4]
    v = AS.verdict(s, _adder(f1, f2), f3, s.running_batch)
    assert v is not None and v[0] == AS.GATE and AS.STATS["stuck_head_pass"] == 0


def test_something_running_means_the_head_is_not_stuck_the_old_rule_holds():
    """Counter case: a running request (the head WAITS for it to end) -> the guard works as before (held; the lane has no estimate: no_eta)."""
    s = _engaged(_sched(running=[_r("run", 200000)]))
    v = AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch)
    assert v is not None and v[0] == AS.GATE
    assert AS.STATS["stuck_head_pass"] == 0 and AS.STATS["holds"] == 1


def test_a_head_without_its_own_refusal_is_not_stuck_followers_stay_held():
    """The head's last book gate is the guard's own hold and the no-fund counter is idle: not stuck (the head is not refused for itself)."""
    s = _sched(head_gate="starve_hold")
    s.__dict__[DAR.STATE_ATTR]["head1"]["gates"] = {"loadback_no_room": 50, "starve_hold": 14}
    _engaged(s)
    v = AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch)
    assert v is not None and v[0] == AS.GATE and AS.STATS["stuck_head_pass"] == 0


def test_the_switch_off_is_the_guard_as_before(monkeypatch):
    monkeypatch.setenv(AS.STUCK_ENV, "0")
    s = _engaged(_sched())
    _refuse_head(s)
    v = AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch)
    assert v is not None and v[0] == AS.GATE and AS.STATS["stuck_head_pass"] == 0


def test_one_line_per_head_and_reason(caplog):
    import logging

    s = _engaged(_sched())
    _refuse_head(s)
    with caplog.at_level(logging.INFO):
        AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch)
        AS.verdict(s, _adder(), s.waiting_queue[2], s.running_batch)
    lines = [r for r in caplog.records if "STUCK-HEAD" in r.getMessage()]
    assert len(lines) == 1 and "why=loadback_no_room" in lines[0].getMessage()


def test_a_lifetime_head_with_nothing_running_keeps_the_guard():
    """Scope pin: only the head's OWN load-back gate (or the no-fund counter) releases; a ``lifetime`` head with nothing running still holds the
    followers that do not co-fit (they would refill the pool it waits for -- test_admission_giants_1107 ``mid2``)."""
    s = _engaged(_sched(head_gate="lifetime"))
    v = AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch)
    assert v is not None and v[0] == AS.GATE and AS.STATS["stuck_head_pass"] == 0


# ---------------------------------------------------------------------------------------------------------------- review of e83f342958
def test_review_2_the_first_pass_after_the_running_set_drained_holds_until_the_head_tried_itself():
    """Review (2): the book's last refusal of the head came from a pass with something running; in the first idle pass the followers must not fill
    the pool before the head tried (the adder refused it IN this pass) -> held; once the head is refused in this pass -> pass."""
    s = _engaged(_sched())                                                  # the book says loadback_no_room (k=64) but no idle pass recorded it
    f1 = s.waiting_queue[1]
    v = AS.verdict(s, _adder(), f1, s.running_batch)
    assert v is not None and v[0] == AS.GATE and AS.STATS["stuck_head_pass"] == 0
    _refuse_head(s)                                                         # now the head was tried and refused in this pass
    assert AS.verdict(s, _adder(), f1, s.running_batch) is None and AS.STATS["stuck_head_pass"] == 1


def test_review_2_a_refusal_from_an_idle_pass_is_current_for_the_next_idle_pass():
    """The head refused in an IDLE pass (pass_end remembers it): the next pass lets the followers pass without waiting for the head's attempt."""
    s = _engaged(_sched())
    _refuse_head(s)
    AS.pass_end(s, s.waiting_queue)                                         # the pass ended: k_idle = the refusal of an idle pass
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"    # next pass: the head not refused yet in it
    assert AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch) is None


def test_review_1_the_stuck_release_is_bounded_so_the_no_fund_reroute_can_run(monkeypatch):
    """Review (1): admissions through the release reset the no-fund counter (pick_nofund_head: admitted_n > 0), so a steady inflow kept the head from W50
    for ever. The release stops after N passes of the head (N = FLLIPER_PDFLIP_D_NOFUND_REROUTE_N): then the followers are held, nothing is admitted, the
    counter counts, W50 reroutes the head."""
    monkeypatch.setenv("FLLIPER_PDFLIP_D_NOFUND_REROUTE_N", "3")
    s = _engaged(_sched())
    outcomes = []
    for _ in range(5):
        _refuse_head(s)
        outcomes.append(AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch) is None)
        AS.pass_end(s, s.waiting_queue)
        assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"
    assert outcomes == [True, True, True, False, False], outcomes           # three released passes, then held: the counter can reach N
    assert AS.state_of(s).stuck_n == 3


def test_review_1_without_a_configured_reroute_there_is_no_bound(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_D_NOFUND_REROUTE_N", "0")
    s = _engaged(_sched())
    for _ in range(80):
        _refuse_head(s)
        assert AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch) is None
        AS.pass_end(s, s.waiting_queue)
        AS.pass_begin(s, s.running_batch, s.waiting_queue)


def test_review_3_a_released_head_says_its_line_again_when_it_returns(caplog):
    import logging

    s = _engaged(_sched())
    _refuse_head(s)
    AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch)
    assert any(k[0] == "head1" for k in AS._STUCK_SAID)
    s.waiting_queue = [q for q in s.waiting_queue if q.rid != "head1"]       # the head left the queue (W50 reroute, abort, admit)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None
    assert not any(k[0] == "head1" for k in AS._STUCK_SAID)


def test_review_1_the_bound_survives_release_expiry_and_re_engagement(monkeypatch):
    """Review 2 of the follow-up: ``_pick`` zeroed ``stuck_n`` at every engagement; after MAX_S the guard expires, a 60 s cooldown passes and the SAME
    head is picked again -- with a steady inflow of heavy followers the bound never reached N and W50 never fired. ``_STUCK_N`` keeps the count per rid
    until it leaves the queue."""
    monkeypatch.setenv("FLLIPER_PDFLIP_D_NOFUND_REROUTE_N", "4")
    monkeypatch.setenv(AS.MAX_ENV, "10")
    monkeypatch.setenv(AS.COOLDOWN_ENV, "5")
    clk = AS._now
    s = _engaged(_sched())
    released = []

    def one_pass():
        _refuse_head(s)
        released.append(AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch) is None)
        AS.pass_end(s, s.waiting_queue)

    for _ in range(2):                                   # engagement 1: two stuck passes
        one_pass()
        assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"
    clk.t += 11.0                                        # MAX_S: the guard expires ...
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) is None
    clk.t += 6.0                                         # ... the cooldown passes ...
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"      # ... the same head is engaged again
    assert AS.state_of(s).stuck_n == 2                    # NOT zero: the count survived the expiry
    for _ in range(3):
        one_pass()
        assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"
    assert released == [True, True, True, True, False], released    # N=4 released passes over both engagements, then held: W50 can count


def test_review_1_the_count_is_dropped_when_the_head_leaves_the_queue():
    s = _engaged(_sched())
    _refuse_head(s)
    AS.verdict(s, _adder(), s.waiting_queue[1], s.running_batch)
    assert AS._STUCK_N.get("head1") == 1
    s.waiting_queue = [q for q in s.waiting_queue if q.rid != "head1"]
    AS.pass_begin(s, s.running_batch, s.waiting_queue)
    assert "head1" not in AS._STUCK_N
