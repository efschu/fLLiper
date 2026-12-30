"""formhp-pf2b-qsarunner-1109: the HOST / RUNNER side of the V100 QSA interface R1-R7 (review;
formhp_pf2b_qsa + the gate, chunk_fit, the executor's pre-check and the ARM's QSA cell).

R1  gate       the episode's facts (text-only X, prefix, requests) reach ``S.plan(v100_qsa=X)``; an image / unknown episode is planned and run, never
               rejected (X False / None = no V100 QSA, named);
R2  chunk_fit  the price line gets ``prefix0`` / ``requests`` / ``v100_qsa`` (review B8);
R3  handshake  the WHOLE set of capable V100 seats replaces the planner's set every time (review B7: never per peer);
R4  YaRN       the staged-YaRN stage-1 limit reaches the planner before the first plan;
R5  executor   the plan's V100 QSA layers are checked against the facts NOW before the booking (a hit = today's path at once, named);
R6  booking    the V100's MiB are ONE ask per episode at the Hauptverteiler and go back at its end -- nothing at boot;
R7  data       the ARM's QSA cell (-11) and the host's KV_IN / key-state ring / RoPE paths for a V100 QSA segment.
Plus the two cheap planner tests (a) / (b) of the review's section 4 (M7 / M12).

Every danger direction has a mutant (the invariant is a ``check_*`` function, the mutant test patches the module and the check must go RED). CPU only
(box_pytest.sh). No bit-equality.
"""

from __future__ import annotations

import dataclasses as dc
import importlib.util
import logging
import os
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_gate as G
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_qsa as Q
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.formhp_pf2b_stages import Stage
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

# vramask-1110: these planner cases reason about plans WITH V100 cards -> they say so, explicitly (conftest ``v100_measured``: a measured free figure stands in for the seat's answer)
pytestmark = pytest.mark.usefixtures("v100_measured")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pf2b_exec_tests_for_qsarunner", os.path.join(_HERE, "test_formhp_pf2b_exec_1109.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)           # the executor tests' fakes (FakeHaus / FakeControl / FakeSwap / batch / make ...): reused, not rebuilt

_REAL_RATES = S.rates
CAP = frozenset({"v100a", "v100b"})
ROWS = [13440] * 5
PRE = 32768
MIB = float(1 << 20)
W_PLAN = S.QSA_W_MIB + 3 * S.GDN_W_MIB      # the planner's dense-weight share of a V100 holding layers [4, 8): 3 GDN + the QSA layer 7
W_FAKE = 4.0                                 # the executor tests' fake weight table: 1 MiB per layer
GRAPH = 222.0                                # S5a (Posten pf2b_graph): a V100 stage's MEASURED graph pool (what the peer reports) in its ONE ask -- no seed


def rep(rank, qsa=1, ring=1, stage=1, why=None):
    info = {"state": "listening", "qsa": qsa, "qsa_ring": ring, "stage_bytes": {"graph_need_mib": GRAPH}}
    if why:
        info["qsa_why"] = why
    return {"rank": rank, "pf2b_stage": stage, "pf2b_stage_info": info, "bdf": f"0000:0{rank}:00.0"}


BOTH = [rep(3), rep(4)]


_MP = {}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    _MP["mp"] = monkeypatch
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_FORCE_EARLY", "0")      # formhp-pf2brun-b5-2-1113: this file pins the NATURAL planning flow of the gate worker; the early three-card forced plan is pinned in test_formhp_pf2brun_b5_1113
    for k in (S.ENV, S.RUNNER_ENV, S.ORDER_ENV, S.V100_QSA_ENV, S.V100_GRAPH_ENV, S.SEGMENTS_ENV, "FLLIPER_FORMHP_PF2B_PLE_LAYERS", "FLLIPER_FORMHP_PF2B_RUNNER"):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    S.set_ple_layers({1})
    Q.reset_for_tests()
    G.reset_for_tests()
    X.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    X.reset_for_tests()
    G.reset_for_tests()
    Q.reset_for_tests()
    S.set_ple_layers({1})
    S.reset_for_tests()


def crafted_rates(**_kw):   # vramask-1110: the gate calls rates(v100_free=snapshot); the stand-in ignores the snapshot (the conftest fixture supplies the measured figure)
    """Rates where a V100 QSA layer is clearly the cheapest one that is left (as the planner tests)."""
    rs = _REAL_RATES()
    for c in ("3080a", "3080b"):
        rs[c] = dc.replace(rs[c], qsa0=tuple((w, 4.0 * v) for w, v in rs[c].qsa0), qsa_per_1k=4.0 * rs[c].qsa_per_1k)
    for c in ("v100a", "v100b"):
        rs[c] = dc.replace(rs[c], moe_ms_per_row=20.0 / 4096.0)
    return rs


def v100_attn(p):
    return sum(st.attn for st in p.stages if st.card in S.V100_CARDS)


def active_gate(monkeypatch):
    monkeypatch.setattr(G, "_STATE", {"state": G.GateState(switch=True, done=True, checks={}, reasons=[]), "pending": False})


class Req:
    def __init__(self, mm=None, prefix=0, rows=8000):
        self.multimodal_inputs = mm
        self.prefix, self.rows = prefix, rows


class Sched:
    def __init__(self, reqs, chunked=None):
        self.waiting_queue, self.chunked_req = list(reqs), chunked


def fc_of(sched):
    return [(r.prefix, r.rows) for r in ([sched.chunked_req] if sched.chunked_req is not None else []) + sched.waiting_queue]


def note(sched, rest=60000, seats=8):
    Q.note_scheduler(sched, rest, forecast=fc_of, seats=lambda s: seats, min_rows=6144)


@pytest.fixture(autouse=True)
def _count_every_request(monkeypatch):
    """(295) These tests are about the gate's facts of a pass that seats SEVERAL requests (the count of before (291)): the switch of (291) is
    off here; test_295_* below has it on."""
    monkeypatch.setenv(X.OTHERS_HOLD_ENV, "0")


# =============================================================================================================================================
# R1: the gate -- X, prefix, requests -> the planner; an image / unknown episode is planned and run, never rejected
# =============================================================================================================================================


def check_text_only_of():
    assert Q.text_only_of([Req(), Req()]) == (True, "")
    x, why = Q.text_only_of([Req(), Req(mm=object())])
    assert x is False and why == "image"
    x, why = Q.text_only_of([types.SimpleNamespace()])                  # a request that does not say
    assert x is None and why.startswith("mm-unknown")
    assert Q.text_only_of([])[0] is None


def test_r1_text_only_of():
    check_text_only_of()


def check_note_scheduler_marks_images():
    note(Sched([Req(prefix=1000), Req(mm=object(), prefix=3000)]))
    f = Q.peek()
    assert f.text_only is False and f.why == "image", f
    note(Sched([Req(prefix=1000), Req(prefix=3000)]))
    f = Q.peek()
    assert f.text_only is True and f.prefix0 == 3000 and f.requests == 2 and f.src == "scheduler", f


def test_r1_note_scheduler_records_text_prefix_requests():
    check_note_scheduler_marks_images()
    note(Sched([Req(prefix=500)], chunked=Req(prefix=9000)))           # the chunked request counts (its prefix is the largest)
    f = Q.peek()
    assert f.prefix0 == 9000 and f.requests == 2 and f.text_only is True


def test_mutant_x_true_despite_an_image_is_red(monkeypatch):
    monkeypatch.setattr(Q, "text_only_of", lambda reqs: (True, ""))   # the danger: an image request taken for text
    with pytest.raises(AssertionError):
        check_note_scheduler_marks_images()
    with pytest.raises(AssertionError):
        check_text_only_of()


def test_r1_note_scheduler_is_o1_when_an_episode_runs_or_the_rest_is_short(monkeypatch):
    note(Sched([Req(prefix=1000)]))
    before = Q.peek()
    note(Sched([Req(mm=object(), prefix=7000)]), rest=100)           # a rest below the long-rest threshold: no episode possible, nothing recorded
    assert Q.peek() is before
    import sys

    cf = sys.modules.get("flliper.srt.formhp_chunk_fit") or __import__("flliper.srt.formhp_chunk_fit", fromlist=["x"])
    monkeypatch.setattr(cf, "PF2B_HAUS_EP", {"ep": types.SimpleNamespace(ended=False)})          # an episode runs: the facts of its begin stand
    note(Sched([Req(mm=object(), prefix=7000)]))
    assert Q.peek() is before
    monkeypatch.setattr(cf, "PF2B_HAUS_EP", {"ep": types.SimpleNamespace(ended=True)})
    note(Sched([Req(mm=object(), prefix=7000)]))
    assert Q.peek() is not before and Q.peek().text_only is False


def test_r1_note_scheduler_never_raises_and_says_unknown(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=Q.__name__)
    Q.note_scheduler(object(), 60000, forecast=lambda s: (_ for _ in ()).throw(RuntimeError("boom")), seats=lambda s: 1, min_rows=6144)
    f = Q.peek()
    assert f.text_only is None and f.src == "none"
    assert any("facts not readable" in r.getMessage() for r in caplog.records)


def test_r1_gate_hands_the_facts_to_the_planner(monkeypatch):
    active_gate(monkeypatch)
    seen = []
    real = S.plan
    monkeypatch.setattr(S, "plan", lambda rows, prefix0=0, **kw: seen.append((prefix0, kw)) or real(rows, prefix0, **kw))
    note(Sched([Req(prefix=20000), Req(prefix=3000)]))
    ep = G.episode_begin(13440 * 5, sync=True)
    assert ep is not None and ep.v100_qsa is True and ep.prefix0 == 20000 and ep.requests == 2
    pre, kw = seen[-1]
    assert pre == 20000 and kw["v100_qsa"] is True and kw["requests"] == 2 and "cap_mib" in kw                 # R1: plan(rows, prefix0, cap_mib=, v100_qsa=X)
    ep2 = G.episode_begin(13440 * 5, 7777, sync=True, v100_qsa=False, requests=3)                               # explicit arguments win
    assert ep2.prefix0 == 7777 and ep2.v100_qsa is False and ep2.requests == 3 and seen[-1][1]["v100_qsa"] is False


def test_r1_stale_or_missing_facts_mean_unknown_the_episode_still_runs(monkeypatch):
    active_gate(monkeypatch)
    ep = G.episode_begin(13440 * 5, 0, sync=True)                           # no scheduler facts at all
    assert ep.v100_qsa is None and ep.ready and "mm-unknown" in ep.qsa_why  # planned and ready: never rejected
    note(Sched([Req(prefix=1000)]))
    monkeypatch.setattr(Q.time, "monotonic", lambda t=Q.time.monotonic: t() + Q.FACT_MAX_AGE_S + 1.0)         # stale
    monkeypatch.setenv(Q.FACTS_REFRESH_ENV, "0")                                                              # the rule of 1109 ((472): the default reads again)
    ep = G.episode_begin(13440 * 5, sync=True)
    assert ep.v100_qsa is None and "stale" in ep.qsa_why and ep.ready


def test_r1_real_plan_text_gets_v100_qsa_image_and_unknown_run_without(monkeypatch):
    active_gate(monkeypatch)
    monkeypatch.setattr(S, "rates", crafted_rates)
    monkeypatch.setattr(Q, "_peer_replies", lambda: BOTH)
    Q.configure_rope_limit(geometry=None, rope_type=None)                    # no staged YaRN
    last = []
    real = S.plan
    monkeypatch.setattr(S, "plan", lambda rows, prefix0=0, **kw: last.append(real(rows, prefix0, **kw)) or last[-1])
    note(Sched([Req(prefix=PRE)]))
    ep = G.episode_begin(sum(ROWS), sync=True)
    assert ep.ready and v100_attn(ep.plan) > 0, ep.plan.stages               # text + capable: the V100 holds a QSA layer
    note(Sched([Req(prefix=PRE), Req(mm=object(), prefix=PRE)]))
    ep = G.episode_begin(sum(ROWS), sync=True)
    p = last[-1]                                                              # an image: planned like any episode, only without V100 QSA -- never rejected
    assert ep.verdict in ("stages", "pf2a") and v100_attn(p) == 0 and set(p.no_qsa) == set(S.V100_CARDS) and all("image" in w for w in p.no_qsa.values()), p.no_qsa
    Q._STATE["facts"] = Q._NO_FACTS
    ep = G.episode_begin(sum(ROWS), sync=True)
    p = last[-1]
    assert ep.verdict in ("stages", "pf2a") and v100_attn(p) == 0 and all("mm-unknown" in w for w in p.no_qsa.values())


# =============================================================================================================================================
# R2: chunk_fit -> the price line (review B8)
# =============================================================================================================================================


def test_r2_episode_facts_from_the_episode_or_the_recorded_facts():
    ep = types.SimpleNamespace(prefix0=1234, requests=3, v100_qsa=True)
    assert Q.episode_facts({"pf2b": ep}) == (1234, 3, True)
    f = Q.Facts(False, "image", 99, 2, "scheduler", 0.0)
    assert Q.episode_facts({"pf2b": None, "pf2b_facts": f}) == (99, 2, False)
    Q._STATE["facts"] = Q.Facts(True, "", 55, 4, "scheduler", 0.0)
    assert Q.episode_facts({}) == (55, 4, True) and Q.episode_facts(None) == (55, 4, True)


def test_r2_chunk_fit_passes_prefix_requests_and_x_to_the_price_line(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF

    got = []
    monkeypatch.setattr(S, "note_episode", lambda rows, wall, **kw: got.append((list(rows), kw)) or True)
    Q._STATE["facts"] = Q.Facts(True, "", 41000, 2, "scheduler", Q.time.monotonic())
    CF._longrest_begin(0.0, 60000, 2048, 0, 2048, 9920, 3000 * (1 << 20), 11966 * (1 << 20))
    assert CF.LONGREST_EP["pf2b_facts"].prefix0 == 41000
    CF.LONGREST_EP["rows"] = [13440, 13440]
    CF.LONGREST_EP["wall_ms"] = 5000.0
    CF._longrest_end(1.0, "prefill-done")
    assert got and got[-1][1]["prefix0"] == 41000 and got[-1][1]["requests"] == 2 and got[-1][1]["v100_qsa"] is True, got


# =============================================================================================================================================
# R3: the capability of the V100 seats -- the WHOLE set replaces (review B7)
# =============================================================================================================================================


def test_r3_capable_cards_cases():
    ok, why = Q.capable_cards(BOTH)
    assert ok == CAP and not why
    ok, why = Q.capable_cards([rep(3), rep(4, qsa=0, why="ring payload pending")])
    assert ok == {"v100a"} and "ring payload pending" in why["v100b"]
    ok, why = Q.capable_cards([rep(3, ring=0), rep(4)])
    assert ok == {"v100b"} and "qsa_ring=0" in why["v100a"]
    ok, why = Q.capable_cards([rep(3, stage=0), rep(4)])
    assert ok == {"v100b"} and "no stage service" in why["v100a"]
    ok, why = Q.capable_cards([rep(3)])                                           # v100b sent no reply: not capable
    assert ok == {"v100a"} and why["v100b"] == "no reply"
    ok, why = Q.capable_cards([{"rank": 1, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1}}, {"rank": 3, "pf2b_stage": 1}])   # a 3080 is no V100; a reply without the info
    assert ok == frozenset() and "qsa=0" in why["v100a"]
    ok, why = Q.capable_cards(None)
    assert ok == frozenset()


def check_refresh_replaces_the_whole_set():
    assert Q.refresh_capability(BOTH) == CAP and S.QSA_CAPABLE == S.CUDA_CARDS | CAP
    assert Q.refresh_capability([rep(3), rep(4, qsa=0)]) == {"v100a"}
    assert S.QSA_CAPABLE == S.CUDA_CARDS | {"v100a"}, S.QSA_CAPABLE              # v100b DROPPED: the call replaces, it never accumulates
    assert "v100b" in S.no_qsa_reasons(PRE, True) and "capability" in S.no_qsa_reasons(PRE, True)["v100b"]
    assert "v100a" not in S.no_qsa_reasons(PRE, True)
    assert Q.refresh_capability([rep(3)]) == {"v100a"}                            # a peer that went away
    assert Q.refresh_capability([rep(4)]) == {"v100b"} and S.QSA_CAPABLE == S.CUDA_CARDS | {"v100b"}   # never per-peer-incremental: v100a is gone again


def test_r3_refresh_replaces_the_whole_set():
    check_refresh_replaces_the_whole_set()


def test_mutant_set_qsa_capable_incremental_is_red(monkeypatch):
    real = S.set_qsa_capable
    monkeypatch.setattr(S, "set_qsa_capable", lambda cards: real(frozenset(cards) | (S.QSA_CAPABLE - S.CUDA_CARDS)))   # the danger: union with the old set
    with pytest.raises(AssertionError):
        check_refresh_replaces_the_whole_set()


def test_r3_a_change_is_logged_once_not_every_call(caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    Q.refresh_capability(BOTH)
    Q.refresh_capability(BOTH)
    Q.refresh_capability([rep(3)])
    lines = [r.getMessage() for r in caplog.records if " CAPABLE " in r.getMessage()]
    assert len(lines) == 2 and "v100=v100a,v100b" in lines[0] and "v100=v100a (was v100a,v100b)" in lines[1] and "v100b=no reply" in lines[1]


def test_r3_no_peer_replies_is_not_capable_and_the_planner_says_so(monkeypatch):
    monkeypatch.setattr(Q, "_peer_replies", lambda: None)
    assert Q.refresh_capability() == frozenset() and S.QSA_CAPABLE == S.CUDA_CARDS


# =============================================================================================================================================
# R4: staged YaRN -> the planner, once, before the first plan
# =============================================================================================================================================


def test_r4_rope_limit_cases():
    assert Q.rope_limit(geometry=(262144, 4)) == (262144, "staged YaRN (original=262144, stages=4)")
    assert Q.rope_limit(geometry=None, rope_type=None)[0] is None
    assert Q.rope_limit(geometry=None, rope_type="default")[0] is None and Q.rope_limit(geometry=None, rope_type="mrope")[0] is None
    n, why = Q.rope_limit(geometry=None, rope_type="yarn")                      # a scaled rope that is not staged: no V100 port -> no position is right
    assert n == 1 and "no V100 port" in why


def test_r4_configure_sets_the_planner_limit_once_and_a_long_episode_excludes_the_v100(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    assert Q.configure_rope_limit(geometry=(100000, 4)) == 100000 and S._ROPE_STAGE1 == 100000
    Q.configure_rope_limit(geometry=(7, 7))                                    # idempotent: the first call holds
    assert S._ROPE_STAGE1 == 100000
    assert sum(" YARN " in r.getMessage() for r in caplog.records) == 1
    monkeypatch.setattr(S, "rates", crafted_rates)
    Q.refresh_capability(BOTH)
    assert v100_attn(S.plan(ROWS, 0, v100_qsa=True)) > 0                         # ends at 67200 <= 100000
    p = S.plan(ROWS, PRE, v100_qsa=True)                                         # ends at 99968 < 100000 too
    assert v100_attn(p) > 0
    p = S.plan(ROWS, 60000, v100_qsa=True)                                       # ends at 127200 > 100000: no V100 QSA, named
    assert v100_attn(p) == 0 and all("yarn>100000" in w for w in p.no_qsa.values()), p.no_qsa


def test_r4_the_gate_configures_before_its_first_plan(monkeypatch):
    active_gate(monkeypatch)
    from flliper.srt.layers.rotary_embedding import yarn_staged as YS

    monkeypatch.setitem(YS._ACTIVE, "original", 262144)
    monkeypatch.setitem(YS._ACTIVE, "stages", 4)
    S._ROPE_STAGE1 = 5
    monkeypatch.setattr(Q, "_peer_replies", lambda: BOTH)
    ep = G.episode_begin(13440 * 5, 0, sync=True)
    assert ep is not None and S._ROPE_STAGE1 == 262144 and Q._STATE["rope"][0] == 262144


# =============================================================================================================================================
# R5: the executor's check before the booking
# =============================================================================================================================================


def qsa_plan(prefix0=PRE, tokens=sum(ROWS), cards=("v100a",), need=None):
    st = [Stage("5090", 0, 4, 1)] + [Stage(c, 4, 8, 1) for c in cards]
    nm = need or {"5090": 100.0, **{c: 3000.0 for c in cards}}
    return types.SimpleNamespace(verdict="stages", width=8, stages=st, need_mib=nm, wall_ms=100.0, prefix0=prefix0, tokens=tokens, no_qsa={})


def check_precheck_cases():
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(262144)
    p = qsa_plan()
    end = PRE + sum(ROWS)
    assert Q.precheck(p, prefix_end=end, x=True) is None                                  # allowed
    for kw, want in ((dict(prefix_end=end, x=False), "image"), (dict(prefix_end=end, x=None), "mm-unknown"), (dict(prefix_end=300000, x=True), "yarn>262144"),
                     (dict(prefix_end=end + Q.prefix_tol() + 1, x=True), "booked for the planned end")):
        got = Q.precheck(p, **kw)
        assert got and want in got, (kw, got)
    assert Q.precheck(p, prefix_end=end + Q.prefix_tol(), x=True) is None
    S.set_qsa_capable(frozenset())                                                        # the seat's capability lapsed since the plan
    got = Q.precheck(p, prefix_end=end, x=True)
    assert got and "capability" in got
    S.set_qsa_capable(CAP)
    assert Q.precheck(T.plan_of([("5090", 0, 4), ("v100a", 4, 8)]), prefix_end=10 ** 9, x=False) is None   # no V100 QSA layer planned: nothing to check


def test_r5_precheck_cases():
    check_precheck_cases()


def test_mutant_precheck_that_always_passes_is_red(monkeypatch):
    monkeypatch.setattr(Q, "precheck", lambda plan, *, prefix_end, x: None)
    with pytest.raises(AssertionError):
        check_precheck_cases()


def v100_episode(plan=None, replies=BOTH, x=True, v100_seats=2, **kw):
    ex, ep, ctl, holder, finals, haus = T.make([("5090", 0, 4), ("v100a", 4, 8)], swap=T._v100_swap(), v100_seats=v100_seats, replies=replies,
                                              v100_starter=kw.pop("starter", lambda *a, **k: 7), **kw)
    ep.plan = plan or qsa_plan()
    ep.v100_qsa, ep.qsa_why, ep.requests, ep.prefix0, ep.rest_rows = x, "" if x else "image", 1, PRE, sum(ROWS)
    _MP["mp"].setattr(VH, "enabled", lambda: True)             # whoever asks the household by the default route (formhp_pf2b_book._haus_get) reaches the fakes
    _MP["mp"].setattr(VH, "get", lambda c: haus.get(c))
    return ex, ep, ctl, haus


def qsa_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(Q.MARK + " episode=")]


def test_r5_exec_refuses_an_image_batch_before_booking_and_says_why(caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = v100_episode()
    fb = T.batch([8])
    fb.contains_mm_inputs = lambda: True                                              # THIS batch carries an image although the plan was made for text
    assert ex.on_forward(T.MR, fb) is None
    r = ex.run
    assert r.phase == "ended" and "no longer allowed" in r.reason and "image" in r.reason, r.reason
    assert not haus[3].asks and not ctl.sent and ep.booking is None                    # nothing booked, no record sent: today's path at once
    ls = qsa_lines(caplog)
    assert len(ls) == 1 and "v100_qsa=False" in ls[0] and "reason=image" in ls[0] and "outcome=precheck-refused" in ls[0] and "v100_layers=v100a:1/v100b:0" in ls[0]


def test_r5_exec_refuses_when_the_seat_lost_its_capability(caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = v100_episode(replies=[rep(3, qsa=0, why="ring payload pending"), rep(4)])
    assert ex.on_forward(T.MR, T.batch([8])) is None
    assert ex.run.phase == "ended" and "capability" in ex.run.reason and not haus[3].asks and not ctl.sent
    assert S.QSA_CAPABLE == S.CUDA_CARDS | {"v100b"}                                    # the freshest replies replaced the planner's set


def test_r5_exec_an_allowed_plan_books_and_says_so(caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = v100_episode()
    ex.on_forward(T.MR, T.batch([8]))
    assert ex.run.phase != "ended", ex.run.reason
    ls = qsa_lines(caplog)
    assert len(ls) == 1 and "v100_qsa=True" in ls[0] and "reason=-" in ls[0] and "outcome=booked" in ls[0] and "booked_mib[v100a=" in ls[0], ls
    ex.on_forward(T.MR, T.batch([8]))
    assert len(qsa_lines(caplog)) == 1                                                  # ONE line per episode


def test_r5_no_v100_qsa_in_the_plan_names_why_and_never_touches_the_run(caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    ex, ep, ctl, haus = v100_episode(plan=T.plan_of([("5090", 0, 4), ("v100a", 4, 8)]), x=None)
    ep.qsa_why = "mm-unknown (no scheduler facts)"
    ex.on_forward(T.MR, T.batch([8]))
    assert ex.run.phase != "ended"
    ls = qsa_lines(caplog)
    assert len(ls) == 1 and "v100_qsa=None" in ls[0] and "reason=mm-unknown" in ls[0] and "v100_layers=v100a:0/v100b:0" in ls[0]


class QsaNackControl(T.FakeControl):
    def __init__(self, detail):
        super().__init__(nack_ops={OR.OP_ARM})
        self.detail = detail

    def take_nacks(self, job):
        return [dict(self.detail, peer=3, seat=1, job=job)] if OR.split_job(job)[0] in self.nack_ops else []


def test_r5_a_v100_qsa_nack_is_named_and_the_episode_runs_todays_way(caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    S.set_rope_stage1_limit(262144)
    for code, name in ((1, "yarn"), (2, "mrope")):
        X.reset_for_tests()
        ex, ep, ctl, haus = v100_episode(control=QsaNackControl({"layer": 1, "expert": Q.NACK_QSA, "capacity": code, "held": 256}))
        ex.on_forward(T.MR, T.batch([8]))
        r = ex.run
        assert r.phase == "ended" and "V100 QSA refused by the V100" in r.reason and f"reason={name}" in r.reason and "no request is rejected" in r.reason, r.reason
        assert ctl.ops() == ["ARM", "END"] and int(ctl.sent[-1][1][0][1]) == OR.END_CANCEL and "GO" not in ctl.ops()      # today's path, the booking goes back
        assert any("REFUSED-BY-V100" in x.getMessage() and f"reason={name}" in x.getMessage() for x in caplog.records)
    X.reset_for_tests()
    ex, ep, ctl, haus = v100_episode(control=QsaNackControl({"layer": 1, "expert": 0, "capacity": 0, "held": 0}))     # any other NACK: the old text
    ex.on_forward(T.MR, T.batch([8]))
    assert ex.run.reason == "ARM refused by a peer (NACK)"


def test_r5_feature_effect_counts_planned_and_lost(monkeypatch):
    from flliper.srt import feature_effect as fe

    seen = []
    monkeypatch.setattr(fe, "count", lambda name, key, n=1.0: seen.append((name, key)))
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key, v)))
    Q.fe_episode(1, "booked", True)
    Q.fe_episode(1, "precheck-refused (x)", True)
    Q.fe_episode(0, "booked", False)
    assert seen.count((Q.EFFECT_NAME, "planned")) == 2 and seen.count((Q.EFFECT_NAME, "lost")) == 1 and seen.count((Q.EFFECT_NAME, "image")) == 1
    assert seen.count((Q.EFFECT_NAME, "episodes")) == 3
    f = types.SimpleNamespace(counters={"episodes": 4, "planned": 4, "lost": 3})
    assert Q._fe_verdict(f, 60.0)[0] == "harm"
    f.counters = {"episodes": 4, "planned": 4, "lost": 0}
    assert Q._fe_verdict(f, 60.0)[0] == "good"


# =============================================================================================================================================
# R6: the V100's MiB -- ONE ask per episode at the Hauptverteiler, back at its end, nothing at boot
# =============================================================================================================================================


def check_v100_booking_is_per_episode(monkeypatch=None):
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = v100_episode(plan=qsa_plan(need={"5090": 100.0, "v100a": 3000.0}))
    assert not haus[3].asks and not haus[4].asks                                       # boot / capability / gate begin: nothing booked on a V100 account
    Q.refresh_capability(BOTH)
    assert not haus[3].asks
    ex.on_forward(T.MR, T.batch([8]))
    assert len(haus[3].asks) == 1 and haus[3].asks[0].consumer == B.CONSUMER and not haus[4].asks       # ONE ask, on the V100's account only
    assert haus[3].asks[0].need_mib == pytest.approx(3000.0 - W_PLAN + W_FAKE + GRAPH)         # the planner's KV hold / KV_IN / RoPE / select ride in it; its weight share is REPLACED by the table's
    assert haus[3].ends == []                                                          # held during the episode
    assert ex.episode_ended(ep) is False                                               # the gate's episode end (formhp_pf2b_gate.episode_end -> exec.episode_ended)
    assert len(haus[3].ends) == 1 and B._HOST_EXTRA["mib"] == 0.0                      # back at the episode's end
    return ex, ep, ctl, haus


def test_r6_v100_booking_is_one_ask_per_episode_and_returns():
    check_v100_booking_is_per_episode()


def check_weight_share_replaced():
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = v100_episode(plan=qsa_plan(need={"5090": 100.0, "v100a": 3000.0}))
    ex.on_forward(T.MR, T.batch([8]))
    need = haus[3].asks[0].need_mib
    assert need < 3000.0 + W_FAKE + GRAPH - 500.0, need                                        # not 3000 + weights again (the double count of ~1.4 GB per V100)
    assert need == pytest.approx(3000.0 - W_PLAN + W_FAKE + GRAPH)


def test_r6_the_planners_weight_share_is_replaced_not_added():
    check_weight_share_replaced()


def test_mutant_weights_added_on_top_again_is_red(monkeypatch):
    monkeypatch.setattr(X, "_planner_v100_weight_mib", lambda plan: {})               # the danger: the old additive booking
    with pytest.raises(AssertionError):
        check_weight_share_replaced()


def test_r6_a_second_episode_asks_again(monkeypatch):
    ex, ep, ctl, haus = check_v100_booking_is_per_episode()
    ep2 = T.FakeEp(qsa_plan(need={"5090": 100.0, "v100a": 3500.0}))
    ep2.v100_qsa, ep2.qsa_why, ep2.requests, ep2.prefix0, ep2.rest_rows = True, "", 1, PRE, sum(ROWS)
    ex.ep_source = lambda: ep2
    ex.on_forward(T.MR, T.batch([8]))
    assert len(haus[3].asks) == 2 and haus[3].asks[1].need_mib == pytest.approx(3500.0 - W_PLAN + W_FAKE + GRAPH)   # nothing was held over: the new episode books its own need


def test_mutant_booking_at_boot_is_red(monkeypatch):
    real = Q.refresh_capability

    def mutant(replies=Q._UNSET):
        out = real(replies)
        B.begin({3: 3000.0}, 0.0, rows=8)                          # the danger: the V100's room reserved when the seat reports in (a hold from boot on)
        return out

    monkeypatch.setattr(Q, "refresh_capability", mutant)
    with pytest.raises(AssertionError):
        check_v100_booking_is_per_episode()


def test_mutant_v100_room_not_returned_at_the_end_is_red(monkeypatch):
    real = B.end

    def mutant(booking, **kw):
        keep = {c: g for c, g in booking.grants.items() if int(c) < 3}                    # the danger: the V100 accounts are never given back
        real(dc.replace(booking, grants=keep), **kw)

    monkeypatch.setattr(B, "end", mutant)
    with pytest.raises(AssertionError):
        check_v100_booking_is_per_episode()


# =============================================================================================================================================
# R7: the ARM's QSA cell and the host's data paths for a V100 QSA segment
# =============================================================================================================================================


def _order(**kw):
    return OR.order_from_plan([("5090", 0, 4), ("v100a", 4, 8)], 8, 2, episode=3, prefix0=PRE, rest_tokens=sum(ROWS), max_ctx=PRE + sum(ROWS), **kw)


def test_r7_arm_qsa_cell_roundtrip():
    for text, lim in ((True, 262144), (False, 0), (True, 3 << 31 | 5)):
        o = _order(qsa_text_only=text, rope_stage1_max=lim)
        c = OR.arm_cells(o)
        rows = c[c[:, 0] == -11]
        assert rows.shape[0] == 1
        assert int(rows[0, 1]) == (1 if text else 0) and ((int(rows[0, 3]) << 31) | int(rows[0, 2])) == lim and int(rows[0, 4]) == 0
        op, ep, d = OR.decode(c, OR.job_word(OR.OP_ARM, 3))
        assert d.qsa_text_only is text and d.rope_stage1_max == lim and d.segments == o.segments and d.rest_tokens == o.rest_tokens


def test_r7_an_arm_without_the_cell_is_todays_arm():
    o = _order()
    c = OR.arm_cells(o)
    assert not (c[:, 0] == -11).any() and c.shape[0] == OR.arm_cells(dc.replace(o, rope_stage1_max=5)).shape[0]
    op, ep, d = OR.decode(c, OR.job_word(OR.OP_ARM, 3))
    assert d.qsa_text_only is None and d.rope_stage1_max == 0


def test_r7_the_shared_decoder_reads_the_hosts_arm_cell():
    """S5a (Ein Code): the V100 seat decodes the ARM with formhp_pf2b_order.decode (no second decoder, no restated constants) -- text flag + stage-1 limit."""
    for text, lim in ((True, 262144), (False, 0), (True, 3 << 31 | 5)):
        op, ep, o = OR.decode(OR.arm_cells(_order(qsa_text_only=text, rope_stage1_max=lim)), OR.job_word(OR.OP_ARM, 3))
        assert o.qsa_text_only is text and o.rope_stage1_max == lim, (text, lim, o.qsa_text_only, o.rope_stage1_max)
    op, ep, o = OR.decode(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 3))          # an ARM without the cell: nothing stated -> accepted
    assert o.qsa_text_only is None and o.rope_stage1_max == 0


def _arm_cells_of(ctl):
    return [c for op, c in ctl.sent if op == OR.OP_ARM]


def test_r7_exec_sends_the_cell_only_when_a_v100_holds_a_qsa_layer():
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = v100_episode()
    T._until_ready(ex, T.batch([8]))
    arms = _arm_cells_of(ctl)
    assert arms, ex.run.reason
    cell = arms[0][arms[0][:, 0] == -11]
    assert cell.shape[0] == 1 and int(cell[0, 1]) == 1 and int(cell[0, 2]) == 262144                 # TEXT_ONLY + the stage-1 limit
    ex2, ep2, ctl2, haus2 = v100_episode(plan=T.plan_of([("5090", 0, 4), ("v100a", 4, 8)]), x=None)
    T._until_ready(ex2, T.batch([8]))
    arms = _arm_cells_of(ctl2)
    assert arms and not (arms[0][:, 0] == -11).any()                                                  # today's ARM


def test_r7_a_text_only_false_batch_never_reaches_an_arm_with_the_text_flag():
    S.set_rope_stage1_limit(262144)
    ex, ep, ctl, haus = v100_episode(x=False)
    T._until_ready(ex, T.batch([8]))
    assert not _arm_cells_of(ctl) and ex.run.phase == "ended"                                         # the precheck caught it: no ARM at all


class QsaPools(T.FakePools):
    """The host's QSA pools of the toy: compressed-key + key-state ring buffers, the ratio 4; records ``set_rope``."""

    def __init__(self):
        super().__init__()
        self.ratio = 4
        self.ck = {l: torch.zeros(64, 1, 3) for l in (3, 7)}
        self.ks = {l: torch.zeros(64, 1, 3) for l in (3, 7)}
        self.ropes = []
        self.ks_depth = 4

    def qsa_ck(self, l):
        return self.ck[l]

    def qsa_ks(self, l):
        return self.ks[l]

    def has_qsa(self):
        return True

    def has_ks(self):
        return True

    def set_rope(self, ks_loc, positions):
        self.ropes.append((ks_loc.clone(), positions.clone()))


class CapturingWire(T.FakeWire):
    """FakeWire + the bytes every state-link put carried (KV_IN of a request new to the episode)."""

    def sender(self, kind, li, dst):
        w = self

        class Snd(T.FakeSender):
            def put(self_, seq, arg, hc, ids=None):
                if kind == "state":
                    w.state_bytes.setdefault(li, []).append(hc.reshape(-1).clone())
                return super().put(seq, arg, hc, ids)

        return Snd(self, kind, li, dst)


def _qsa_run(prefix, lens):
    S.set_rope_stage1_limit(262144)
    pools = QsaPools()
    ex, ep, ctl, haus = v100_episode()
    ex.env_factory = (lambda e: (lambda: e))(dc.replace(ex.env_factory(), pools=pools))

    def wf(run, mr):
        w = CapturingWire(run)
        w.state_bytes = {}
        run._wire_obj = w
        return w

    ex.wire_factory = wf
    fb = T.batch(lens, prefix=[prefix] * len(lens))
    out = T._until_ready(ex, fb)
    return ex, pools, out


def test_r7_kv_in_carries_k_v_and_the_compressed_keys_of_the_prefix_to_the_v100():
    ex, pools, out = _qsa_run(prefix=16, lens=[10])
    assert out is not None, ex.run.reason
    by_li = ex.run.wire.state_bytes
    assert by_li, "no STATE_IN / KV_IN put"
    from flliper.srt.formhp_pf2b_pools import WB_QK
    from flliper.srt.pdflip import p_layer_split as PLS

    seg_li = max(by_li)                                                                           # the V100's segment (the host's has none)
    payload = torch.cat(by_li[seg_li])
    spec = X.payload_spec([7], [4, 5, 6], pools.kv_of, pools.state_of, 16, 1, gdn_wb=True, qsa_ck=pools.qsa_ck, n_ck=16 // 4)
    keys = [k for k, _s, _d in spec]
    assert f"{PLS.WB_K}7" in keys and f"{PLS.WB_V}7" in keys and f"{WB_QK}7" in keys               # K / V + the compressed keys of layer 7 (the V100's QSA layer)
    assert payload.numel() >= X.spec_bytes(spec)


def test_r7_the_key_state_ring_and_rope_positions_come_home_for_a_v100_segment():
    ex, pools, out = _qsa_run(prefix=16, lens=[10])               # the block ends at position 26: 26 % 4 = 2 -> an open end group of 2 members
    assert out is not None, ex.run.reason
    assert pools.ropes, "the host's RoPE positions of the ring members were never set"
    ks_loc, pos = pools.ropes[-1]
    assert ks_loc.numel() == 2 and pos.shape == (3, 2)                                            # n_ks = 2 ring members (R-C), [3, n_ks] RoPE coordinates
    assert pos[0].tolist() == [24, 25] and pos[0].tolist() == pos[1].tolist() == pos[2].tolist()  # text: three identical rows
    assert ks_loc.tolist() == [X.ring_slot(1, 24, pools.ks_depth), X.ring_slot(1, 25, pools.ks_depth)], ks_loc     # req slot 1 * depth + pos % depth


def test_r7_a_block_on_the_raster_needs_no_ring():
    ex, pools, out = _qsa_run(prefix=16, lens=[8])                # ends at 24: on the raster -> n_ks = 0
    assert out is not None, ex.run.reason
    assert not pools.ropes


# =============================================================================================================================================
# the two cheap planner tests of the review (section 4): (a) KV_IN enters the flow-shop wall (M7), (b) KV_OUT enters the segment estimate's link (M12)
# =============================================================================================================================================


def check_kv_in_is_in_the_wall(monkeypatch):
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(None)
    monkeypatch.setattr(S, "rates", crafted_rates)
    real = S.kv_in_ms
    kw = dict(widths=(4096,), v100_qsa=True)
    rows = [4096] * 12
    p0 = S.plan(rows, 65536, **kw)
    assert any(st.card == "v100b" and st.attn for st in p0.stages) or v100_attn(p0) > 0, p0.stages       # a V100 QSA layer on a long prefix: else the test proves nothing
    monkeypatch.setattr(S, "kv_in_ms", lambda r, n, pre: real(r, n, pre) + (60.0 if (r.name in S.V100_CARDS and n > 0) else 0.0))
    p1 = S.plan(rows, 65536, **kw)
    assert v100_attn(p1) > 0 and v100_attn(p0) > 0
    assert p1.wall_ms - p0.wall_ms >= 50.0, (p0.wall_ms, p1.wall_ms)           # the cards fill in parallel: the slowest card's KV_IN is IN the wall


def test_a_kv_in_enters_the_flow_shop_wall(monkeypatch):
    check_kv_in_is_in_the_wall(monkeypatch)


def check_kv_wire_in_segment_estimate(monkeypatch):
    rs = _REAL_RATES()
    fam = S.families(S.LAYERS, S.FULL_ATTENTION_INTERVAL)
    moe = {c: 0.1 for c in rs}
    own = ["5090"] * 40 + ["3080a"] * 4 + ["v100b"] * 4
    real = S.kv_wire_ms
    monkeypatch.setattr(S, "kv_wire_ms", lambda r, rows, n: 5000.0 if (r.name == "v100b" and n > 0) else real(r, rows, n))
    wall, pace, busy, nseg = S.segment_estimate(own, fam, rs, 4096, 0, 16, moe, 0)
    assert pace >= 5000.0, pace                                                  # a link-bound card: its KV_OUT is in its link time, hence in the pace


def test_b_segment_estimate_pace_includes_the_kv_wire(monkeypatch):
    check_kv_wire_in_segment_estimate(monkeypatch)


def test_295_with_the_others_waiting_the_plan_is_made_for_one_request(monkeypatch):
    """Z1D73: "REGION PARTS MiB (plan ...; requests 2 ...): 5090: ... state 97.8 ... = 294.4" for an episode whose stage pass carried ONE
    request (the short one was through with the first pass) -- the host's region changed its size, the V100s mapped it anew (0.8 s) from then
    on."""
    monkeypatch.delenv(X.OTHERS_HOLD_ENV, raising=False)                # (291) on, its default
    note(Sched([Req(prefix=1000), Req(prefix=3000)]))
    f = Q.peek()
    assert f.requests == 1 and f.prefix0 == 3000 and f.text_only is True, f
    note(Sched([Req(prefix=500)], chunked=Req(prefix=9000)))
    assert Q.peek().requests == 1 and Q.peek().prefix0 == 9000
    note(Sched([Req(prefix=1000), Req(mm=object(), prefix=3000)]))     # an image request seated beside it still turns V100 QSA off (cautious)
    assert Q.peek().text_only is False and Q.peek().requests == 1
    monkeypatch.setenv(X.OTHERS_HOLD_ENV, "0")                          # the switch of (291) off: every request of the pass counts, as before
    note(Sched([Req(prefix=1000), Req(prefix=3000)]))
    assert Q.peek().requests == 2
    monkeypatch.delenv(X.OTHERS_HOLD_ENV)
    monkeypatch.setattr(X, "others_hold_on", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    note(Sched([Req(prefix=1000), Req(prefix=3000)]))
    assert Q.peek().requests == 2, "unknown = the count of before"
