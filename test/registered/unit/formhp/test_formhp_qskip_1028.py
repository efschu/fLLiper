# SPDX-License-Identifier: Apache-2.0
"""formhp-qskip-1028: a held Form B admission pass (DQH, formhp-admitlife-1028) is priced again as soon as the KV funds
rose by the smallest refusal margin -- a request that fits now is not left for the 16-pass bound.

formb137 (boot_weg2_dkrnfnvfp4bbar1sw310280846_3ffeda2f21_1028_084620.D.log, TP0): 5296 decode rounds,
17086 ``PDFLIP X-GATE`` + 17179 ``#1042 EXTENT LIFECYCLE set`` -- ~3 waiting 177-223k requests priced in every round,
refused at ``gate=lifetime`` (``price=223476 budget=63017 ... available=70528 evictable=0 offset=7510``), the budget moving
between passes with no running-set change (63017 -> 66742 -> 68615 in 2 s: the decode reserve ``offset`` 7510 -> 1737 ->
1720 as the running requests decoded). DQH (74f52dcef) holds such passes on a fingerprint of the head / waiting /
running set / KV stage / seat limit; a budget that rises with none of them moving was priced only at the 16-pass bound.

Pinned (CPU only):
  (1) a held pass whose funds rose by the smallest refusal margin is priced in that iteration (red on 74f52dcef: held);
  (2): the formb137 margin case -- the decode reserve shrinks below the margin, priced at once;
  (3) decode noise below the margin keeps the hold (the saving stays);
  (4) a refusal without a price/budget (seat count, twin pass) does not arm the term; FLLIPER_FORMHP_DQH_FUNDS=0 = DQH alone;
  (5) the other events still re-price (running end, arrival, KV stage) -- unchanged from 74f52dcef;
  (6) the instrument: one FORMHP-DQH-FUNDS line per minute with the held / evaluated / re-priced counts;
  (7) wiring: the refusal hook sits at the admission's not-added site of the Form B host, the pass hooks around
      get_new_batch_prefill, the funds check before DQH decides (source checks).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect  # noqa: E402
import logging  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.managers import scheduler as S  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HEAD = "edbb552b507b47d3ada68339b6ab6ebf"
TWIN = "a2c7288a08eb420683906f80631c6eca"
THIRD = "259402f7f32c4e3aac921465401e59b1"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.delenv("FLLIPER_FORMHP_DQH", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_DQH_FUNDS", raising=False)
    monkeypatch.setenv("FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "4096")
    monkeypatch.setitem(KE._INSTALLED, "ex", types.SimpleNamespace(tokens=524288))
    yield


class _Alloc:
    def __init__(self, free):
        self.free = free

    def available_size(self):
        return self.free


class _Tree:
    def __init__(self, ev=0):
        self.ev = ev

    def full_evictable_size(self):
        return self.ev

    def evictable_size(self):
        return self.ev


def _run(rid, max_new=4096, out=0):
    return types.SimpleNamespace(rid=rid, sampling_params=types.SimpleNamespace(max_new_tokens=max_new),
                                 output_ids=[0] * out)


def _q(rid):
    return types.SimpleNamespace(rid=rid)


def _sched(*, free=70528, ratio=0.5, running=None):
    running = running if running is not None else [_run("run-a", max_new=6000, out=4000),
                                                     _run("run-b", max_new=6000, out=4000)]
    s = types.SimpleNamespace(
        _formhp_solo=True,
        waiting_queue=[_q(HEAD), _q(TWIN), _q(THIRD)],
        running_batch=types.SimpleNamespace(reqs=running),
        chunked_req=None,
        anchor_tails=None,
        admission_limiter=types.SimpleNamespace(current=6),
        token_to_kv_pool_allocator=_Alloc(free),
        tree_cache=_Tree(0),
        new_token_ratio=ratio,
    )
    S.Scheduler.init_pdflip_d_head_hold(s)
    s._pdflip_d_head_fingerprint = types.MethodType(S.Scheduler._pdflip_d_head_fingerprint, s)
    return s


def _fp(s):
    return S.Scheduler._pdflip_d_head_fingerprint(s, s.running_batch, None)


def _iterate(s, refusals) -> bool:
    """One elif-chain iteration: held, or an evaluated pass in which every waiting request is refused with ``refusals``
    (rid -> (gate, nums)) through the adder's own stamp. True = the pass was evaluated (priced)."""
    from flliper.srt import formhp_dqh_funds as F

    if S.Scheduler._pdflip_dqh_holds(s, s.running_batch):
        F.note_held(s)
        return False
    F.pass_begin(s)
    adder = types.SimpleNamespace()
    for rid, (gate, nums) in refusals.items():
        DAR.stamp(adder, _q(rid), gate, None, nums)
        F.note_refused(s, adder, _q(rid))
    s.pdflip_d_head_hold.note_pass(fp=_fp(s), built_nothing=True)
    F.note_pass(s, built_nothing=True)
    return True


def _lifetime(price, budget):
    return ("lifetime", dict(price=price, budget=budget))


FORMB137 = {HEAD: _lifetime(223476, 63017.1), TWIN: _lifetime(223610, 63017.1), THIRD: _lifetime(181568, 63017.1)}


# (1) + (2) ---------------------------------------------------------------------------------------------------------
def test_funds_rise_by_the_margin_prices_the_held_pass_at_once():
    s = _sched()
    assert _iterate(s, FORMB137), "first pass evaluated"
    assert not _iterate(s, FORMB137), "nothing moved: held (DQH)"
    s.token_to_kv_pool_allocator.free += 181568 - 63017  # the funds now cover the smallest margin (THIRD)
    assert _iterate(s, FORMB137), "the funds rose by the smallest refusal margin: priced in this iteration, not 16 later"


def test_fits_now_after_the_decode_reserve_shrank_is_priced_at_once():
    # a waiting request 300 tokens short; the running requests decode towards their max_new (reserve
    # min(max_new - out, CLIP) * ratio shrinks) while no page is allocated -- no fingerprint term moves
    run = [_run("run-a", max_new=6000, out=5000), _run("run-b", max_new=6000, out=5000)]
    s = _sched(running=run, ratio=1.0)
    small = {HEAD: _lifetime(60300, 60000)}
    assert _iterate(s, small)
    assert not _iterate(s, small)
    for r in run:
        r.output_ids.extend([0] * 150)  # reserve -150 each = funds +300, same running set, same KV stage
    # review K4b: +300 = the margin -> budget == price, which the adder still refuses (total_tokens >= rem_total): held
    assert not _iterate(s, small), "a rise EQUAL to the margin does not fit yet (adder refuses at price >= budget)"
    for r in run:
        r.output_ids.append(0)  # funds +302: above the margin
    assert _iterate(s, small), "fits now -> priced in this iteration (74f52dcef: held until the 16-pass bound)"


# (3) ---------------------------------------------------------------------------------------------------------------
def test_decode_noise_below_the_margin_keeps_the_hold():
    run = [_run("run-a", max_new=6000, out=4000), _run("run-b", max_new=6000, out=4000)]
    s = _sched(running=run, ratio=0.5)
    assert _iterate(s, FORMB137)
    held = 0
    for i in range(15):
        for r in run:
            r.output_ids.extend([0] * 3)  # ~3 accepted tokens per round each
        if i % 8 == 7:
            s.token_to_kv_pool_allocator.free -= 128  # a page per request
        held += not _iterate(s, FORMB137)
    assert held == 15, f"decode noise re-priced a 118k-margin queue ({15 - held} of 15 passes)"


# (4) ---------------------------------------------------------------------------------------------------------------
def test_refusal_without_price_does_not_arm():
    from flliper.srt import formhp_dqh_funds as F

    s = _sched()
    twin = {HEAD: ("twin_pass", dict(prefix=211200, uncached=330))}
    assert _iterate(s, twin)
    assert F.get(s).armed is None
    s.token_to_kv_pool_allocator.free += 500000
    assert not _iterate(s, twin), "funds cannot change a twin-pass verdict: DQH as before"


def test_switch_off_is_dqh_alone(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DQH_FUNDS", "0")
    s = _sched()
    assert _iterate(s, FORMB137)
    s.token_to_kv_pool_allocator.free += 200000
    assert not _iterate(s, FORMB137), "FLLIPER_FORMHP_DQH_FUNDS=0: the 16-pass bound only"


def test_off_form_b_nothing_changes():
    from flliper.srt import formhp_dqh_funds as F

    s = _sched()
    s._formhp_solo = False
    assert not S.Scheduler._pdflip_dqh_holds(s, s.running_batch)
    assert "_formhp_dqh_funds" not in s.__dict__ or F.get(s).armed is None


# (5) ---------------------------------------------------------------------------------------------------------------
def test_other_events_still_reprice():
    s = _sched()
    assert _iterate(s, FORMB137)
    assert not _iterate(s, FORMB137)
    s.running_batch.reqs = s.running_batch.reqs[:1]
    assert _iterate(s, FORMB137), "a running request ended"
    assert not _iterate(s, FORMB137)
    s.waiting_queue.append(_q("short-arrival"))
    assert _iterate(s, FORMB137), "a new arrival behind the held head (prefill-first)"
    assert not _iterate(s, FORMB137)
    KE._INSTALLED["ex"] = types.SimpleNamespace(tokens=589824)
    assert _iterate(s, FORMB137), "KV stage moved"


# (6) ---------------------------------------------------------------------------------------------------------------
def test_instrument_line_once_per_minute(caplog):
    from flliper.srt import formhp_dqh_funds as F

    s = _sched()
    _iterate(s, FORMB137)
    for _ in range(10):
        _iterate(s, FORMB137)
    f = F.get(s)
    with caplog.at_level(logging.INFO, logger="flliper.srt.managers.scheduler"):
        F.line(s, now=f._line_t + 30.0)
        assert not [r for r in caplog.records if F.MARK in r.getMessage()], "not before a minute"
        F.line(s, now=f._line_t + 61.0)
    msgs = [r.getMessage() for r in caplog.records if F.MARK in r.getMessage()]
    assert len(msgs) == 1 and "held=" in msgs[0] and "evaluated=" in msgs[0] and "funds_reprice=" in msgs[0], msgs
    assert f.held_total >= 9 and f.n_held == 0, "counted, then reset per line"


# (7) ---------------------------------------------------------------------------------------------------------------
def test_wiring_sites():
    src = inspect.getsource(S.Scheduler)
    i_ref = src.index("_formhp_hooks.note_admit_refused(self, req, res")  # K4: + adder=adder (the refusal margin)
    assert "_formhp_dqh_funds.note_refused(self, adder, req)" in src[i_ref:i_ref + 300], "the margin at the not-added site"
    i_begin = src.index("_formhp_dqh_funds.pass_begin(self)")
    i_pass = src.index("prefill_plan = self.get_new_batch_prefill(running_batch)", i_begin)
    i_note = src.index("_formhp_dqh_funds.note_pass(self, built_nothing=new_batch is None)", i_pass)
    assert i_begin < i_pass < i_note
    holds = inspect.getsource(S.Scheduler._pdflip_dqh_holds)
    assert holds.index("_formhp_dqh_funds.before_hold") < holds.index("should_hold"), "funds checked before DQH decides"
