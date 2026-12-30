# SPDX-License-Identifier: Apache-2.0
"""formhp-refusal-net-1202 (466): the refusal shortfall is demand only for the part the census does not already charge for the SAME request.

Device (Z1E90 fb18d5e4c3, 02.12.): a 1 008 556-token session came back from the store into a KV stage of 75 584 tokens.
"KVPLATZ verdict=grow kv 75584->1048576 ... queued=1008556 credits=0" -- right. Mapping the 11 760 MiB took 8.65 s; in it the admission refused the
waiting request ("ROOM-GATE ... KV price 1008668 >= budget 79296") and the next tick read the queue head whole (1 008 556) PLUS that same head's
shortfall (929 372): "KVPLATZ verdict=grow kv 1048576->1966080", kv_host 23 808 MiB, the host at 172 MiB available.
formhp-refusal-short-1111 wanted "a refusal the census CANNOT see" as the event -- this one it saw whole.

The rule of the two sources (test_formhp_refusal_shortfall_1111.py) is unchanged; the wiring line of 1111 stands
(test_formhp_refusal_shortfall_wiring_1111.py), the netting is the line behind it. Mutants: no netting (the device's double stage), netting a
request the census does not count, netting a head the floor decision took out. CPU only. Fremdprojekte: none -- the census' own counts are used."""
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt.pdflip import d_park_runtime as DPR  # noqa: E402

RID = "pdflip-9-1"
LADDER = (75584, 524288, 1048576, 1310720, 1966080, 2097152)
AIR = 2112
PROMPT, PRICE, BUDGET = 1008556, 1008668, 79296


def stage_for(need):
    return next(t for t in LADDER if t >= need)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(KE.REFUSAL_NET_ENV, raising=False)
    KE.REFUSAL_NET_STATS.update(ticks=0, tokens=0)
    yield


def _sched(view=None, waiting=(RID,), avail=55616, size=2097152):
    s = types.SimpleNamespace(waiting_queue=[types.SimpleNamespace(rid=r) for r in waiting], chunked_req=None,
                              token_to_kv_pool_allocator=types.SimpleNamespace(size=size, available_size=lambda: avail))
    setattr(s, DPR.SA_PASS_ATTR, 2)
    setattr(s, DPR.NO_TOKEN_VIEW_ATTR, view)
    return s


def _formb(monkeypatch):
    monkeypatch.delenv(DPR.FORMB_ARRIVAL_ENV, raising=False)
    monkeypatch.setattr("flliper.srt.formhp_detach.host_is_detached", lambda: True)


def _view(rid=RID, price=PRICE, budget=BUDGET):
    return {"rid": rid, "price": price, "budget": budget, "reserve": {}, "pool": 83584, "pass": 2}


def _cen(queued=PROMPT, charged=None, queue=(RID,), used=0):
    return KE.Census(used=used, queued=queued, charged=dict({RID: PROMPT} if charged is None else charged), queue_rids=frozenset(queue))


# ---- the shortfall names its request ------------------------------------------------------------------------------------------------------------------
def test_the_shortfall_comes_with_its_rid_and_the_old_number_is_its_first_half(monkeypatch):
    _formb(monkeypatch)
    s = _sched(view=_view())
    assert DPR.refusal_shortfall_of(s) == (PRICE - BUDGET, RID) == (929372, RID)
    assert DPR.refusal_shortfall(s) == 929372
    assert DPR.refusal_shortfall_of(_sched(view=_view(), waiting=("other",))) == (0, "")
    lb = _sched(avail=55616, waiting=(RID, "b"))
    RG.get(lb).loadback["b"] = {"need": 72704, "last": 55616, "rise": 0, "tag": None}
    assert DPR.refusal_shortfall_of(lb) == (72704 - 55616, "b")
    both = _sched(view=_view(price=94122, budget=77868), avail=55616, waiting=(RID, "b"))     # the maximum of what stands, with ITS rid
    RG.get(both).loadback["b"] = {"need": 72704, "last": 55616, "rise": 0, "tag": None}
    assert DPR.refusal_shortfall_of(both) == (17088, "b")
    assert DPR.refusal_shortfall_of(object()) == (0, "")                                       # never raises


# ---- the device's case ----------------------------------------------------------------------------------------------------------------------------------
def check_the_returning_session_asks_for_its_own_stage(monkeypatch):
    _formb(monkeypatch)
    s = _sched(view=_view())
    cen = _cen()
    incoming = int(cen.incoming) + KE._refusal_short(s)
    incoming -= KE.refusal_charged(s, cen, cen)
    assert incoming == PROMPT, incoming
    assert stage_for(cen.used + incoming + AIR) == 1048576
    assert KE.REFUSAL_NET_STATS == {"ticks": 1, "tokens": 929372}


def test_466_a_refused_head_the_census_counts_whole_is_charged_once(monkeypatch):
    check_the_returning_session_asks_for_its_own_stage(monkeypatch)


def test_mutant_466_the_shortfall_whole_is_the_double_stage_of_the_device(monkeypatch):
    monkeypatch.setenv(KE.REFUSAL_NET_ENV, "0")
    _formb(monkeypatch)
    s = _sched(view=_view())
    cen = _cen()
    assert KE.refusal_charged(s, cen, cen) == 0
    assert stage_for(cen.used + int(cen.incoming) + KE._refusal_short(s) + AIR) == 1966080      # "grow kv 1048576->1966080"
    with pytest.raises(AssertionError):
        check_the_returning_session_asks_for_its_own_stage(monkeypatch)


# ---- what stays demand ------------------------------------------------------------------------------------------------------------------------------------
def test_466_the_part_the_census_cannot_see_stays(monkeypatch):
    """The census credited the head against a running request's prefix and counts 62 tokens for it; the refusal says it is short 16 254: 16 192 stay."""
    _formb(monkeypatch)
    s = _sched(view=_view(price=94122, budget=77868))
    cen = _cen(queued=62, charged={RID: 62})
    assert KE.refusal_charged(s, cen, cen) == 62
    assert int(cen.incoming) + KE._refusal_short(s) - KE.refusal_charged(s, cen, cen) == 62 + 16254 - 62 == 16254


def check_a_request_the_census_does_not_count_keeps_its_shortfall(monkeypatch):
    _formb(monkeypatch)
    s = _sched(view=_view(rid="deep"), waiting=(RID, "deep"))
    cen = _cen()                                                                               # the head RID is counted, "deep" is not
    assert KE.refusal_charged(s, cen, cen) == 0


def test_466_a_request_the_census_does_not_count_keeps_its_shortfall(monkeypatch):
    check_a_request_the_census_does_not_count_keeps_its_shortfall(monkeypatch)


def test_mutant_466_netting_against_any_member_is_red(monkeypatch):
    real = DPR.refusal_shortfall_of
    monkeypatch.setattr(DPR, "refusal_shortfall_of", lambda sched, now=None: (real(sched, now)[0], RID))   # "some member's count will do"
    with pytest.raises(AssertionError):
        check_a_request_the_census_does_not_count_keeps_its_shortfall(monkeypatch)


def check_a_head_the_floor_took_out_is_not_netted(monkeypatch):
    _formb(monkeypatch)
    s = _sched(view=_view())
    cen = _cen()
    eff = KE.Census(used=0, queued=0, charged=dict(cen.charged), queue_rids=cen.queue_rids)   # formhp-kvfloor-1101: the head is not charged this tick
    assert KE.refusal_charged(s, cen, eff) == 0
    run = _cen(queued=0, queue=(), used=PROMPT)                                                # the same rid as a RUNNING member (the chunked head): netted
    assert KE.refusal_charged(s, run, eff) == 929372


def test_466_a_head_the_floor_decision_took_out_of_the_demand_is_not_netted(monkeypatch):
    check_a_head_the_floor_took_out_is_not_netted(monkeypatch)


def test_mutant_466_netting_blind_for_the_floor_decision_is_red(monkeypatch):
    real = KE.refusal_charged
    monkeypatch.setattr(KE, "refusal_charged", lambda sched, cen, cen_eff=None: real(sched, cen, None))
    with pytest.raises(AssertionError):
        check_a_head_the_floor_took_out_is_not_netted(monkeypatch)


def test_466_nothing_to_net_is_zero_and_it_never_raises(monkeypatch):
    _formb(monkeypatch)
    assert KE.refusal_charged(_sched(), _cen(), None) == 0                                    # no refusal stands
    assert KE.refusal_charged(_sched(view=_view()), None, None) == 0                          # no census
    assert KE.refusal_charged(object(), object(), object()) == 0
    assert KE.REFUSAL_NET_STATS["ticks"] == 0


# ---- the census says what it counts ----------------------------------------------------------------------------------------------------------------------
def test_466_the_census_names_its_count_per_request(monkeypatch):
    monkeypatch.setattr(KE, "share_on", lambda: False)
    monkeypatch.setattr(KE, "_req_tokens", lambda r: r.n)
    a, b = types.SimpleNamespace(rid="run", n=5000), types.SimpleNamespace(rid="head", n=PROMPT)
    c = KE.census(types.SimpleNamespace(), [a], [b], 64)
    assert c.charged == {"run": 5000, "head": PROMPT} and c.queue_rids == frozenset({"head"})
    assert c.used == 5000 and c.queued == PROMPT


def test_466_the_tick_nets_right_behind_the_line_of_1111():
    tick = inspect.getsource(KE.scheduler_tick)
    a = tick.index("incoming = int(incoming) + _refusal_short(sched)")
    b = tick.index("incoming -= refusal_charged(sched, cen, cen_eff)")
    n = tick.index("ex._need_win.note(")
    assert a < b < n and tick.count("refusal_charged(") == 1
