# SPDX-License-Identifier: Apache-2.0
"""formhp-admitlife-1028: a refused Form B queue head is priced again on a state change, not in every pass (DQH on Form B).

formb137 (boot_weg2_dkrnfnvfp4bbar1sw310280846_3ffeda2f21_1028_084620.D.log, agents with 156-227k context,
KV at the top stage 524288): ``PDFLIP D-ADMIT-REFUSED rid=0cd46ef3 ... gate=lifetime price=227433
budget=137693.184 ... refusals=1600 waited_s=89.9`` -- the head was refused 1882 times in 105.4 s (``D-ADMIT-AFTER-REFUSALS
refusals=1882 waited_s=105.4``), 1883 ``PDFLIP X-GATE rid=0cd46ef3`` lines (one full pricing per pass), 18460 ``#1042
EXTENT LIFECYCLE set`` in the boot, 0 ``PDFLIP D-HEAD-HOLD`` lines. Scheduler time per decode round (``FORMHP-HOSTCLOCK
sched_ms`` mean, pure decode windows): 1.6-2.3 ms with an empty queue (boot ..._2c6e62fc30_1028_060646, run=1-3 q=0),
15-23 ms in formb137 (q=2-6), 17-75 ms in 060646 (q=1-4). The verdict could not change between those passes: the KV was
at its top stage and only a running request's end frees rows (``FORMHP-KVELASTIC waiting ... why=at the top stage:
waiting for running requests to end``).

The existing mechanism for exactly this is DQH (pdflip/d_head_hold.py, NF int18 08.10. / S40-S42): after a pass that
built nothing while requests wait, the next passes are held until the head, the waiting or running set, a landed
prefetch or the binding generation changes, and at the latest every REEVAL_EVERY_PASSES passes. It was gated to the
Form A token cut (``form_a_token_cut_active``) and so never armed on the Form B host (a world of one).

Pinned (CPU only):
  (1) the Form B host (``_formhp_solo``) arms DQH through the scheduler's own init; switch FLLIPER_FORMHP_DQH=0 and a
      classic boot without the cut leave it off; Form A's predicate is unchanged;
  (2) the formb137 replay: 1882 refused passes with nothing changed -> one pricing per REEVAL_EVERY_PASSES+1 passes;
  (3) on Form B the fingerprint carries the KV stage and the admission seat limit (formhp_room_gate.state_key): a KV
      grow, a running request's end, a new arrival re-price the head at once;
  (4) the Form A / classic fingerprint keeps its shape (no Form B term);
  (5) the held pass sits in the elif chain the Form B host runs (source check of the one call site).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.managers import scheduler as S  # noqa: E402
from flliper.srt.pdflip import d_head_hold as DQH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HEAD = "0cd46ef33e7642bab4140d02b5073e6f"
TWIN = "a7235cf6b12849fa8fbd1c19cb5f0fe6"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.delenv("FLLIPER_FORMHP_DQH", raising=False)
    monkeypatch.setitem(KE._INSTALLED, "ex", types.SimpleNamespace(tokens=524288))
    yield


def _r(rid):
    return types.SimpleNamespace(rid=rid)


def _sched(*, solo=True, waiting=(HEAD, TWIN), running=("run-a", "run-b"), limit=6):
    s = types.SimpleNamespace(
        _formhp_solo=solo,
        waiting_queue=[_r(x) for x in waiting],
        running_batch=types.SimpleNamespace(reqs=[_r(x) for x in running]),
        chunked_req=None,
        anchor_tails=None,
        admission_limiter=types.SimpleNamespace(current=limit),
    )
    S.Scheduler.init_pdflip_d_head_hold(s)
    return s


def _fp(s):
    return S.Scheduler._pdflip_d_head_fingerprint(s, s.running_batch, None)


def _evaluate(s) -> bool:
    """One elif-chain iteration with the head refused again when evaluated; True = the pass was built."""
    dqh = s.pdflip_d_head_hold
    if dqh.should_hold(_fp(s)):
        return False
    dqh.note_pass(fp=_fp(s), built_nothing=True)
    return True


# (1) --------------------------------------------------------------------------------------------------------------
def test_form_b_host_arms_dqh_through_the_scheduler_init():
    assert _sched(solo=True).pdflip_d_head_hold.enabled, "formb137: 0 D-HEAD-HOLD lines -- DQH never armed on Form B"


def test_switch_off_and_classic_boot_leave_it_off(monkeypatch):
    assert not _sched(solo=False).pdflip_d_head_hold.enabled, "no Form A cut, no Form B: off as before"
    monkeypatch.setenv("FLLIPER_FORMHP_DQH", "0")
    assert not _sched(solo=True).pdflip_d_head_hold.enabled, "FLLIPER_FORMHP_DQH=0 is the diagnostic stop"


def test_form_a_predicate_unchanged(monkeypatch):
    from flliper.srt import rank_role

    monkeypatch.setattr(rank_role, "form_a_token_cut_active", lambda: True)
    assert DQH.build(group="D").enabled, "Form A token cut arms DQH as before"
    assert not DQH.build(group="P").enabled, "group P never"
    monkeypatch.setattr(rank_role, "form_a_token_cut_active", lambda: False)
    assert not DQH.build(group="D").enabled


# (2) --------------------------------------------------------------------------------------------------------------
def test_formb137_replay_1882_passes_priced_once_per_reeval_window():
    s = _sched()
    passes = 1882  # D-ADMIT-AFTER-REFUSALS rid=0cd46ef3 refusals=1882 waited_s=105.4
    built = sum(_evaluate(s) for _ in range(passes))
    bound = passes // (DQH.REEVAL_EVERY_PASSES + 1) + 2
    assert built <= bound, f"{built} pricings of an unchanged refused head in {passes} passes (formb137: 1882)"
    assert built >= passes // (DQH.REEVAL_EVERY_PASSES + 1), "the bound re-evaluates: nothing is given up"


# (3) --------------------------------------------------------------------------------------------------------------
def _armed(s):
    assert _evaluate(s), "first pass is evaluated"
    assert not _evaluate(s), "unchanged: held"


def test_kv_grow_reprices_the_held_head_at_once(monkeypatch):
    s = _sched()
    monkeypatch.setitem(KE._INSTALLED, "ex", types.SimpleNamespace(tokens=458752))
    _armed(s)
    monkeypatch.setitem(KE._INSTALLED, "ex", types.SimpleNamespace(tokens=524288))
    assert _evaluate(s), "a KV-elastic grow can make the head fit: priced in the same iteration"


def test_seat_limit_change_reprices(monkeypatch):
    s = _sched()
    _armed(s)
    s.admission_limiter.current = 5
    assert _evaluate(s)


def test_running_end_and_arrival_reprice():
    s = _sched()
    _armed(s)
    s.running_batch.reqs = s.running_batch.reqs[:1]  # a running agent turn ended: its rows are free
    assert _evaluate(s)
    assert not _evaluate(s)
    s.waiting_queue.append(_r("new-arrival"))
    assert _evaluate(s)


def test_chunked_continuation_never_holds():
    s = _sched()
    _armed(s)
    s.chunked_req = _r("chunk")
    assert _fp(s) is None
    assert _evaluate(s)


# (4) --------------------------------------------------------------------------------------------------------------
def test_classic_fingerprint_keeps_its_shape():
    s = _sched(solo=False)
    fp = _fp(s)
    assert fp is not None and len(fp) == 5
    assert not isinstance(fp[4], tuple), "no Form B term off Form B (Form A / classic fingerprint as before)"


def test_form_b_fingerprint_carries_the_kv_stage():
    fp = _fp(_sched())
    assert isinstance(fp[4], tuple) and 524288 in fp[4][1], fp[4]


# (5) --------------------------------------------------------------------------------------------------------------
def test_held_pass_is_the_elif_chain_before_the_admission_pass():
    src = inspect.getsource(S.Scheduler)
    i_hold = src.index("elif self._pdflip_dqh_holds(running_batch):")
    i_pass = src.index("prefill_plan = self.get_new_batch_prefill(running_batch)", i_hold)
    assert i_hold < i_pass
    init = inspect.getsource(S.Scheduler.init_pdflip_d_head_hold)
    assert "_formhp_solo" in init, "the Form B predicate is the scheduler's own flag"


# (6) --------------------------------------------------------------------------------------------------------------
# review qwen K4 (r_k4.md) on 907d45a8c: the room memo (formhp_room_gate.blocks) answered "memo" on an unchanged state key
# before any price -- the key carries no KV funds, so funds that rose far enough (decode reserve shrinking, write-through
# acks making tree pages evictable, the chunk room handing rows back) never lifted it: the request lent no room and counted
# no rows (formhp_scheduler_hooks.chunk_fit_width ``continue``) until a seat / stage / match moved. The refusal now keeps
# its margin (price - budget from the adder's stamp, the same reading FORMHP-DQH-FUNDS uses) and the funds of that moment;
# a rise by the margin clears the memo.
PAGE = 64


class _SP:
    def __init__(self, max_new):
        self.max_new_tokens = max_new


class _RReq:
    def __init__(self, rid, n, dev=0, max_new=4096):
        self.rid = rid
        self.origin_input_ids = list(range(n))
        self.output_ids = []
        self.prefix_indices = list(range(dev))
        self.host_hit_length = 0
        self.sampling_params = _SP(max_new)

    def finished(self):
        return False


class _Fit:
    cap, page = 16384, PAGE

    def __init__(self):
        self.asked = []
        self.last_room_grow = False
        self.last_room_pair = False

    def decide(self, forward_ct, first_rem=None, more_waiting=False):
        return 960

    def room(self, rows_fit, remaining, decoding=False, **_facts):
        from flliper.srt import formhp_chunk_fit as cf

        self.asked.append(remaining)
        self.last_room_grow = remaining >= cf.ROOM_MIN_ROWS


def _room_sched(queue, avail, running=5):
    run = [_RReq(f"run{i}", 30000, dev=30000) for i in range(running)]
    s = types.SimpleNamespace(
        _formhp_chunk_fit=_Fit(), forward_ct=7, chunked_req=None, waiting_queue=list(queue), page_size=PAGE,
        running_batch=types.SimpleNamespace(reqs=run, is_empty=lambda: not run),
        token_to_kv_pool_allocator=types.SimpleNamespace(available_size=lambda: s._avail),
        tree_cache=types.SimpleNamespace(evictable_size=lambda: 0),
        new_token_ratio_tracker=types.SimpleNamespace(current=0.098),
        admission_limiter=types.SimpleNamespace(current=6), last_batch=None, _avail=avail)
    s.get_num_allocatable_reqs = lambda bs: 1
    return s


def _adder_refusing(req, price, budget, gate="lifetime"):
    from flliper.srt.pdflip import d_admit_refusal as DAR

    a = types.SimpleNamespace()
    nums = {} if price is None else dict(price=price, budget=budget)
    setattr(a, DAR.STAMP_ATTR, (str(req.rid), gate, "NO_TOKEN", nums))
    return a


def _refused_and_memoized(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE2
    from flliper.srt import formhp_room_gate as RG
    from flliper.srt import formhp_scheduler_hooks as HK

    monkeypatch.setitem(KE2._INSTALLED, "ex", types.SimpleNamespace(tokens=524288))
    r = _RReq("k4", 40000)
    s = _room_sched([r], avail=30000)
    price, _born = RG.lifetime_price(s, r)  # 40000 + 64 + 4096
    budget, _gap = RG.kv_budget(s)  # 30000 - 5 x 4096 x 0.098
    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0, "the lifetime pre-check keeps it out of the room"
    HK.note_admit_refused(s, r, "NO_TOKEN", adder=_adder_refusing(r, price, budget))
    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0 and s._formhp_room_gate.n_memo >= 1, "memoized: same key, no rise"
    return s, r, price - budget


def test_k4_funds_rise_by_the_margin_clears_the_room_memo(monkeypatch):
    s, r, margin = _refused_and_memoized(monkeypatch)
    s._avail += int(margin) + PAGE  # same running set, stage, seat limit and match -- only the funds rose
    from flliper.srt import formhp_scheduler_hooks as HK

    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 40000, "K4: the memo held the room although the request fits now"
    assert "k4" not in s._formhp_room_gate.refused
    assert s._formhp_room_gate.n_memo_funds == 1


def test_k4_a_rise_below_the_margin_keeps_the_memo(monkeypatch):
    s, r, margin = _refused_and_memoized(monkeypatch)
    s._avail += int(margin) // 2
    from flliper.srt import formhp_scheduler_hooks as HK

    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0 and "k4" in s._formhp_room_gate.refused


def test_k4_a_refusal_without_price_is_lifted_only_by_the_key(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE2
    from flliper.srt import formhp_scheduler_hooks as HK

    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")  # the memo alone
    monkeypatch.setitem(KE2._INSTALLED, "ex", types.SimpleNamespace(tokens=524288))
    r = _RReq("twin", 40000)
    s = _room_sched([r], avail=10 ** 6)
    HK.note_admit_refused(s, r, "OTHER", adder=_adder_refusing(r, None, None, gate="twin_pass"))
    s._avail += 10 ** 6
    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0, "funds cannot change a twin-pass verdict"
    s.running_batch.reqs.pop()
    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 40000


def test_k4_one_margin_reading_for_dqh_funds_and_the_room_memo(monkeypatch):
    """One helper, not two copies: FORMHP-DQH-FUNDS and the room memo read the same margin and the same funds."""
    from flliper.srt import formhp_dqh_funds as DF
    from flliper.srt import formhp_room_gate as RG

    r = _RReq("m", 40000)
    a = _adder_refusing(r, 44160, 40000.5)
    assert RG.refusal_margin(a, r) == 44160 - 40000.5
    assert RG.refusal_margin(_adder_refusing(r, None, None, gate="twin_pass"), r) is None
    # review K4b: the adder refuses at price >= budget (schedule_policy.py lifetime gate) -- a rise EQUAL to the margin
    # leaves budget == price, still refused; only a rise above it can admit
    assert not RG.funds_rose((100.0, 50.0), 150.0) and RG.funds_rose((100.0, 50.0), 150.5)
    assert not RG.funds_rose((100.0, 0.0), 100.0) and RG.funds_rose((100.0, 0.0), 100.5)
    assert not RG.funds_rose(None, 1e9) and not RG.funds_rose((100.0, 50.0), None)
    src = inspect.getsource(DF)
    assert "RG.refusal_margin(" in src and "RG.funds_rose(" in src and "RG.funds_now(" in src
    assert "DAR.STAMP_ATTR" not in src and "d_admit_refusal as DAR" not in src, "the stamp is parsed in one place"
    sched_src = inspect.getsource(S.Scheduler._get_new_batch_prefill_raw)
    assert "_formhp_hooks.note_admit_refused(self, req, res, adder=adder)" in sched_src, "the room memo gets the margin"


def test_k4b_margin_zero_room_memo_is_not_lifted_without_a_rise(monkeypatch):
    """price == budget (margin 0): the next pass with nothing changed must keep the memo -- with ``>=`` it fell every pass
    and the room was lent and taken back each time (the formb135 grow/shrink pattern)."""
    from flliper.srt import formhp_kv_elastic as KE2
    from flliper.srt import formhp_room_gate as RG
    from flliper.srt import formhp_scheduler_hooks as HK

    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")  # the memo alone decides the room
    monkeypatch.setitem(KE2._INSTALLED, "ex", types.SimpleNamespace(tokens=524288))
    r = _RReq("k0", 40000)
    s = _room_sched([r], avail=30000)
    budget, _gap = RG.kv_budget(s)
    HK.note_admit_refused(s, r, "NO_TOKEN", adder=_adder_refusing(r, budget, budget))  # margin 0
    for _ in range(3):
        HK.chunk_fit_width(s, 16384)
        assert s._formhp_chunk_fit.asked[-1] == 0 and "k0" in s._formhp_room_gate.refused
    assert s._formhp_room_gate.n_memo_funds == 0
    s._avail += 1  # any real rise above the margin lifts it
    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 40000 and s._formhp_room_gate.n_memo_funds == 1


def test_k4b_margin_zero_dqh_funds_does_not_reprice_without_a_rise():
    from flliper.srt import formhp_dqh_funds as DF
    from flliper.srt import formhp_room_gate as RG

    r = _RReq("k0", 40000)
    s = _room_sched([r], avail=30000)
    budget, _gap = RG.kv_budget(s)
    DF.pass_begin(s)
    DF.note_refused(s, _adder_refusing(r, budget, budget), r)
    DF.note_pass(s, built_nothing=True)
    assert DF.get(s).armed is not None and DF.get(s).armed[1] == 0.0
    assert not DF.rose(s), "margin 0, funds unchanged: a held pass stays held"
    s._avail += 1
    assert DF.rose(s)


# (7) --------------------------------------------------------------------------------------------------------------
# review on K4b: note_refused dropped a computed margin when funds_now was unreadable at the refusal
# (``None if f0 is None else margin``) -- such a priced refusal was lifted only by a key change, never by the funds rise K4
# exists for. Now the margin is kept and the FIRST readable funds become the base (no lift on that reading: no flapping).
class _BadAlloc:
    def available_size(self):
        raise RuntimeError("allocator not readable")


def test_k4c_margin_kept_when_funds_unreadable_at_refusal_base_from_first_reading(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE2
    from flliper.srt import formhp_room_gate as RG
    from flliper.srt import formhp_scheduler_hooks as HK

    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")  # the memo alone decides the room
    monkeypatch.setitem(KE2._INSTALLED, "ex", types.SimpleNamespace(tokens=524288))
    r = _RReq("k4c", 40000)
    s = _room_sched([r], avail=30000)
    good = s.token_to_kv_pool_allocator
    s.token_to_kv_pool_allocator = _BadAlloc()
    assert RG.funds_now(s) is None
    HK.note_admit_refused(s, r, "NO_TOKEN", adder=_adder_refusing(r, 44160, 30000 - 2007.04))
    ent = s._formhp_room_gate.refused["k4c"]
    assert ent[1] is None and ent[2] is not None, "the margin survives an unreadable funds reading"
    s.token_to_kv_pool_allocator = good
    HK.chunk_fit_width(s, 16384)  # first readable funds: the base, not a rise
    assert s._formhp_chunk_fit.asked[-1] == 0 and s._formhp_room_gate.refused["k4c"][1] is not None
    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0, "no change after the base: still memoized"
    s._avail += int(ent[2]) + PAGE  # funds rise above the margin, same key
    HK.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 40000 and s._formhp_room_gate.n_memo_funds == 1


def test_k4c_missing_base_never_counts_as_a_rise():
    from flliper.srt import formhp_room_gate as RG

    assert not RG.funds_rose((None, 50.0), 1e12)
    assert RG.funds_base((None, 50.0), 123.0) == (123.0, 50.0)
    assert RG.funds_base((100.0, 50.0), 123.0) == (100.0, 50.0), "an existing base is never moved"
    assert RG.funds_base((None, 50.0), None) == (None, 50.0)


def test_k4c_dqh_funds_arms_without_a_reading_and_takes_the_first_as_base():
    from flliper.srt import formhp_dqh_funds as DF

    r = _RReq("k4c", 40000)
    s = _room_sched([r], avail=30000)
    good = s.token_to_kv_pool_allocator
    s.token_to_kv_pool_allocator = _BadAlloc()
    DF.pass_begin(s)
    DF.note_refused(s, _adder_refusing(r, 30100, 30000), r)  # margin 100
    DF.note_pass(s, built_nothing=True)
    assert DF.get(s).armed == (None, 100.0), "armed with the margin although the funds were unreadable"
    s.token_to_kv_pool_allocator = good
    assert not DF.rose(s) and DF.get(s).armed[0] is not None, "the first reading is the base"
    s._avail += 101
    assert DF.rose(s)
