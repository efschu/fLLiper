# SPDX-License-Identifier: Apache-2.0
"""pf2bfix2-1110: follow-ups of the review of pf2bfix + bornmove, on the 7xc4 integration head 4d4f44c4a.

(1) ``_v100_check`` asks the V100 seats only what the PLAN uses. A 5090 + 3080 plan runs without any V100 stage service (before: "v100 peer without stage" refused
    every episode while a seat had no service). A seat the plan does not use must take the broadcast records without a service: the peer says so
    (``pf2b_unused_ok``: it acks LEND / GO / END and an ARM that names no segment of its rank); a seat of an older tree is refused by name.
(2) V3: the planner with ``FLLIPER_FORMHP_PF2B_STAGE_ORDER=3080b,3080a,5090`` plans stages without any V100 layer (an env token only).
(3) host side of the V100 per-episode window lease: NOT in this branch (7xc4 runs no V100 stages; the full V100 lease is its own task).
(4) N2: ``lendable_mib`` says None for "no reading" (not 0); ``_peer_ceiling`` runs only on the scheduler thread of the planning event (``mark_planning_event`` from
    ``episode_begin``), never from the ledger's tick or the gate's worker.
(5) N1: a cap is dropped only when the new reading could cover the refused need (or the refusal's reading was stale and this one is fresh); set / kept / dropped /
    cleared are counted (FEATURE-EFFECT pf2b-cover).
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt import formhp_pf2b_book as B  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_order as OR  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

import test_formhp_pf2bfix_1110 as T1  # noqa: E402  (the round trip helpers and the household fixtures of the first fix)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_PEER", raising=False)
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_vram_ledger", raising=False)
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_peer_rows", raising=False)
    monkeypatch.setattr(vh._LOG, "keep_lines", 400)
    vh._LOG.lines.clear()
    vh.reset_for_tests()
    for d in (B._COVER, B._COVER_FP, B._COVER_NEED):
        d.clear()
    B._COVER_STATS.update(set=0, kept=0, dropped=0, cleared=0)
    yield
    vh.reset_for_tests()
    for d in (B._COVER, B._COVER_FP, B._COVER_NEED):
        d.clear()


# ======================================================================================================================================
# (1) _v100_check: only the seats the plan uses
# ======================================================================================================================================
def _stage(card, layers=10):
    return types.SimpleNamespace(card=card, layers=layers, l0=0, l1=layers)


def _run(stages, replies, *, layout=None, seats=2):
    """An EpisodeRun-shaped stub for the unbound ``_v100_check`` (its own helper bound to the stub)."""
    plan = types.SimpleNamespace(stages=list(stages))
    env = types.SimpleNamespace(v100_seats=seats, v100_replies=(lambda: replies) if replies is not None else None)
    run = types.SimpleNamespace(env=env, plan=plan, layout=layout, episode=7, _v100_said=False, ends=[])
    run._plan_v100_ranks = lambda: EX.EpisodeRun._plan_v100_ranks(run)
    run._decide_end2 = lambda reps: run.ends.append(list(reps or ())) or None
    return run


def _rep(rank, **kw):
    return {"rank": rank, **kw}


PLAN3 = [_stage("5090", 20), _stage("3080a", 14), _stage("3080b", 14)]          # 5090 + 3080 plan: no V100 stage
PLAN5 = [_stage("3080b", 9), _stage("v100a", 10), _stage("3080a", 9), _stage("v100b", 10), _stage("5090", 10)]


def test_1_a_plan_without_v100_stages_runs_when_the_seats_take_the_records_without_a_service(caplog):
    caplog.set_level(logging.INFO, logger=EX.logger.name)
    reps = [_rep(3, pf2b_unused_ok=1), _rep(4, pf2b_unused_ok=1)]                   # no pf2b_stage at all: the 7xc3 state of the V100 seats
    run = _run(PLAN3, reps)
    assert EX.EpisodeRun._v100_check(run) is None
    assert any("V100 check: plan uses no V100" in r.getMessage() and "take the records without a service" in r.getMessage() for r in caplog.records)


def test_1_the_7xc3_state_with_a_peer_tree_of_before_is_refused_by_name():
    run = _run(PLAN3, [_rep(3), _rep(4)])                                            # neither pf2b_stage nor pf2b_unused_ok: its ARM would be refused
    why = EX.EpisodeRun._v100_check(run)
    assert why and "rank 3,4" in why and "not used by this plan" in why and "update the peer tree" in why


def test_1_a_seat_the_plan_uses_must_speak_stage_lend_and_end2():
    run = _run(PLAN5, [_rep(3, pf2b_unused_ok=1), _rep(4, pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2)])
    assert "v100 peer without stage" in EX.EpisodeRun._v100_check(run) and "3" in EX.EpisodeRun._v100_check(run)       # v100a is used and has no service
    run = _run(PLAN5, [_rep(3, pf2b_stage=1), _rep(4, pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2)], layout=object())
    assert "per-episode regions" in EX.EpisodeRun._v100_check(run)                                                    # used + no pf2b_lease
    old = _run(PLAN5, [_rep(3, pf2b_stage=1, pf2b_lease=1), _rep(4, pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2)], layout=object())
    why = EX.EpisodeRun._v100_check(old)                                                                              # S5a: lease version 1 opens no region of its own
    assert "pf2b_lease_ver" in why and "update the peer tree" in why and " 3" in why
    ok = _run(PLAN5, [_rep(3, pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2), _rep(4, pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2)], layout=object())
    assert EX.EpisodeRun._v100_check(ok) is None and sorted(r["rank"] for r in ok.ends[0]) == [3, 4]


def test_1_a_plan_using_one_v100_checks_only_that_one_and_the_other_must_take_records():
    plan = [_stage("5090", 20), _stage("v100b", 10), _stage("3080a", 9), _stage("3080b", 9)]
    ok = _run(plan, [_rep(3, pf2b_unused_ok=1), _rep(4, pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2)], layout=object())
    assert EX.EpisodeRun._v100_check(ok) is None
    assert [r["rank"] for r in ok.ends[0]] == [4]                                                                     # END2 asked of the USED seat only
    bad = _run(plan, [_rep(3), _rep(4, pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2)], layout=object())
    assert "rank 3" in EX.EpisodeRun._v100_check(bad)
    assert "no reply of rank 4" in EX.EpisodeRun._v100_check(_run(plan, [_rep(3, pf2b_unused_ok=1)]))                  # a used seat without a reply


def test_1_a_reply_without_a_rank_is_checked_like_a_used_seat():
    plan = [_stage("5090", 20), _stage("v100a", 10)]
    assert EX.EpisodeRun._v100_check(_run(plan, [{"pf2b_stage": 1}, {"pf2b_stage": 1}])) is None            # old fixtures / replies that name no rank: the old reading
    assert "v100 peer without stage" in EX.EpisodeRun._v100_check(_run(plan, [{"pf2b_stage": 1}, {"pf2b_stage": 0}]))


def test_1_a_stage_with_zero_layers_is_not_used():
    plan = PLAN3 + [_stage("v100a", 0)]
    assert EX.EpisodeRun._plan_v100_ranks(_run(plan, [])) == frozenset()


def test_1_mutant_the_old_rule_asks_every_seat_and_is_caught(monkeypatch):
    monkeypatch.setattr(EX, "_flag", lambda rep, key: False)                                 # nothing counts as capable: the old "every seat must have the service"
    run = _run(PLAN3, [_rep(3, pf2b_unused_ok=1), _rep(4, pf2b_unused_ok=1)])
    assert EX.EpisodeRun._v100_check(run)                                                    # refused: the good case above turns red


def _arm_cells(stages):
    segs, l0 = [], 0
    for card, n in stages:
        segs.append((card, l0, l0 + n))
        l0 += n
    order = OR.order_from_plan(segs, 2048, 2, episode=3, prefix0=0, aux=False, max_reqs=1, kv_depth=4, routes=(), rest_tokens=0, max_ctx=4096)
    return OR.arm_cells(order)


def test_1_the_peer_reads_the_arm_header_the_way_the_host_writes_it():
    cells = _arm_cells([("5090", 20), ("3080a", 14), ("3080b", 14)])
    assert not VP.arm_names_rank(cells, 3) and not VP.arm_names_rank(cells, 4)          # V100 ranks: no segment
    assert VP.arm_names_rank(cells, 0) and VP.arm_names_rank(cells, 1) and VP.arm_names_rank(cells, 2)
    cells5 = _arm_cells([("3080b", 9), ("v100a", 10), ("3080a", 9), ("v100b", 10), ("5090", 10)])
    assert VP.arm_names_rank(cells5, 3) and VP.arm_names_rank(cells5, 4)
    assert VP.arm_names_rank("not cells", 3) is True and VP.arm_names_rank(np.ones((3, 5), np.int32) * 9, 3) is True    # unreadable: the refusal as before


class _PeerStub:
    def __init__(self, rank, svc=None):
        self.rank, self.stage_svc, self.acks = rank, svc, []
        self.n_applied, self._inflight = 0, None

    def _ack(self, seq, fp, msg, nack=None):
        self.acks.append((msg, nack))


def test_1_a_seat_without_a_service_acks_an_arm_that_does_not_name_it_and_still_refuses_one_that_does():
    arm3 = _arm_cells([("5090", 20), ("3080a", 14), ("3080b", 14)])
    arm5 = _arm_cells([("3080b", 9), ("v100a", 10), ("3080a", 9), ("v100b", 10), ("5090", 10)])
    p = _PeerStub(3)
    VP.V100Peer._apply_stage(p, 1, b"", arm3, OR.job_word(OR.OP_ARM, 3))
    assert p.acks[-1][1] is None and "names no segment of rank 3" in p.acks[-1][0]
    VP.V100Peer._apply_stage(p, 2, b"", arm5, OR.job_word(OR.OP_ARM, 3))
    assert p.acks[-1][1] is not None and "no stage service in this peer" in p.acks[-1][0]
    for op in (OR.OP_LEND, OR.OP_GO, OR.OP_END):                                              # unchanged: acked
        VP.V100Peer._apply_stage(p, 3, b"", np.zeros((1, 5), np.int32), OR.job_word(op, 3))
        assert p.acks[-1][1] is None and "no stage here" in p.acks[-1][0]


def test_1_every_peer_says_pf2b_unused_ok_whatever_the_offer_does():
    import inspect

    src = inspect.getsource(VP.V100Peer.__init__)
    assert src.index('self.reply["pf2b_unused_ok"] = 1') < src.index("self._note_offer_key(v)") < src.index('self._start_stage(v["pf2b_stage"])')   # before the branch: with or without an offer


# ======================================================================================================================================
# (2) V3: the stage order token
# ======================================================================================================================================
def test_2_the_stage_order_token_plans_stages_without_any_v100_layer(monkeypatch):
    monkeypatch.setenv(S.ORDER_ENV, "3080b,3080a,5090")
    assert S.stage_order() == ("3080b", "3080a", "5090") and S.ORDER_ENV == "FLLIPER_FORMHP_PF2B_STAGE_ORDER"
    for rows in ([13440] * 2, [13440] * 5):
        p = S.plan(rows, 0)
        live = [st.card for st in p.stages if st.layers > 0]
        assert p.verdict == "stages" and live and set(live) <= {"3080a", "3080b", "5090"} and p.gain >= S.MIN_GAIN, (rows, p.verdict, p.reason, live)
    monkeypatch.delenv(S.ORDER_ENV)
    assert S.stage_order() is None                                                             # without the token: every order of the five cards, require_all


# ======================================================================================================================================
# (4) N2: no reading is not 0; the ceiling only at the planning event on the scheduler thread
# ======================================================================================================================================
def test_4_lendable_mib_no_reading_is_none_and_a_reading_of_zero_is_zero(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(PR, "peer_room_info", lambda: None)                                    # no driver / the switch off / the mirror raised
    assert PR.lendable_mib(1) is None
    monkeypatch.setattr(PR, "peer_room_info", lambda: {1: {"ceiling_mib": 0.0, "lend_ok": True}})
    assert PR.lendable_mib(1) == 0.0 and PR.lendable_mib(2) == 0.0                              # the mirror answered: zero is a number
    assert any("lendable_mib=NONE" in r.getMessage() for r in caplog.records)


def test_4_a_failed_reading_keeps_the_ceiling_the_last_good_reading_set(monkeypatch):
    mirror = {"v": 6000.0}
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", T1._board({1: {"free": 1500.0, "ret": 0.0}}, nvml={1: 1500.0}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", T1._rows(lend=lambda c: mirror["v"]))
    h = vh.get(1)
    assert h.snapshot.room_ceiling_mib == 6000.0
    mirror["v"] = None                                                                          # no reading
    assert vh.get(1).snapshot.room_ceiling_mib == 6000.0                                        # N2: not set to 0
    mirror["v"] = 0.0                                                                           # a reading that says none
    assert vh.get(1).snapshot.room_ceiling_mib == 0.0


def test_4_the_ceiling_is_set_only_on_the_scheduler_thread_of_the_planning_event(monkeypatch):
    mirror = {"v": 6000.0}
    reads = []
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", T1._board({1: {"free": 1500.0, "ret": 0.0}}, nvml={1: 1500.0}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", T1._rows(lend=lambda c: reads.append(threading.get_ident()) or mirror["v"]))
    h = vh.get(1)                                                                               # (no thread registered: any thread, as the first fix's tests)
    assert h.snapshot.room_ceiling_mib == 6000.0
    vh.mark_planning_event()                                                                    # this thread = the scheduler thread of the episode begin
    assert reads[-1] == threading.get_ident()
    mirror["v"] = 3000.0
    out = {}
    t = threading.Thread(target=lambda: out.update(h=vh.get(1)))                                # the gate's worker / the ledger tick
    n = len(reads)
    t.start()
    t.join()
    assert len(reads) == n and out["h"].snapshot.room_ceiling_mib == 6000.0                    # it did not read the mirror, the ceiling stands
    vh.get(1)                                                                                   # the scheduler thread's next ask (a booking) does
    assert vh.get(1).snapshot.room_ceiling_mib == 3000.0
    vh.mark_planning_event()
    assert vh.get(1).snapshot.room_ceiling_mib == 3000.0


def test_4_episode_begin_marks_the_planning_event(monkeypatch, tmp_path):
    log = tmp_path / "smoke.log"
    log.write_text("PF2B-STAGESMOKE coherence ... ok=1\nPF2B-STAGESMOKE DONE rc=0\n")
    monkeypatch.setenv(G.SMOKE_ENV, str(log))
    monkeypatch.setattr(G, "REAL_RUNNER", True)
    monkeypatch.setattr(G, "build_sites", lambda srt_dir=None: {k: (2, 2) for k in G.REQUIRED_KINDS})
    G.reset_for_tests()
    G.ensure_selftest(sync=True)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", T1._board({1: {"free": 1500.0, "ret": 0.0}}, nvml={1: 1500.0}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", T1._rows(lend=lambda c: 4321.0))
    h = vh.get(1)
    h.measure(room_ceiling_mib=0.0)
    assert G.episode_begin(13440 * 5, 0, sync=True) is not None
    assert vh._SCHED_TID[0] == threading.get_ident() and vh.get(1).snapshot.room_ceiling_mib == 4321.0
    G.reset_for_tests()
    assert vh._SCHED_TID[0] is None


# ======================================================================================================================================
# (5) N1: the cap falls only when the new reading could cover the refused need
# ======================================================================================================================================
def _refused(monkeypatch, nvml, mirror):
    views = {1: {"free": 1200.0, "ret": 0.0}, 2: {"free": 6000.0, "ret": 0.0}}
    return T1._stage_refusal(monkeypatch, views, nvml, mirror)


def test_5_a_moved_reading_that_cannot_cover_the_need_keeps_the_cap_and_counts_it(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=B.__name__)
    nvml = {1: 1200.0, 2: 6000.0}
    _refused(monkeypatch, nvml, {1: 0.0, 2: 0.0})
    assert B._COVER_STATS["set"] == 1 and B._COVER_NEED[1] == 3099.0
    nvml[1] = 2400.0                                                                           # +1200 MiB: moved far beyond the tolerance, capacity 1376 < 3099
    assert "3080a" in B.cover_caps()
    assert B._COVER_STATS["kept"] == 1 and B._COVER_STATS["dropped"] == 0
    assert any("KEPT at this planning event" in r.getMessage() and "cannot cover the refused need 3099" in r.getMessage() for r in caplog.records)
    nvml[1] = 4400.0                                                                           # capacity 3376 >= 3099: could cover
    assert "3080a" not in B.cover_caps() and B._COVER_STATS["dropped"] == 1


def test_5_a_ceiling_that_adds_up_to_the_need_drops_the_cap(monkeypatch):
    nvml = {1: 1200.0, 2: 6000.0}
    mirror = {1: 0.0, 2: 0.0}
    _refused(monkeypatch, nvml, mirror)
    mirror[1] = 2000.0                                                                         # capacity 176 + ceiling 2000 < 3099: still cannot
    assert "3080a" in B.cover_caps()
    mirror[1] = 3000.0                                                                         # 176 + 3000 >= 3099
    assert "3080a" not in B.cover_caps()


def test_5_a_stale_refusal_is_re_evaluated_when_the_reading_is_fresh(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=B.__name__)
    B._COVER[1], B._COVER_FP[1], B._COVER_NEED[1] = 0.0, (0.0, 0.0, False, False), 3099.0     # a refusal made on a stale reading (free counted 0)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", T1._board({1: {"free": 1200.0, "ret": 0.0}}, nvml={1: 1200.0}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", T1._rows(lend=lambda c: 0.0))
    assert B.cover_caps() == {}                                                                # fresh now, even though it still cannot cover: the cap was made on nothing
    assert any("STALE" in r.getMessage() for r in caplog.records)


def test_5_the_fingerprint_carries_freshness_and_the_counters_are_a_feature_effect(monkeypatch):
    nvml = {1: 1200.0, 2: 6000.0}
    _refused(monkeypatch, nvml, {1: 0.0, 2: 0.0})
    cap, ceil, lend_ok, fresh = B._COVER_FP[1]
    assert fresh is True and ceil == 0.0 and lend_ok is True and cap == pytest.approx(1200.0 - vh.PLAN_FREE_MIB)
    from flliper.srt import feature_effect as fe

    seen = []
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key, v)))
    B._cover_effect()
    assert (B.FE_NAME, "metric", 1.0) in seen and {k for _n, k, _v in seen} == {"metric", "kept", "dropped", "cleared"}
    nvml[1] = 5000.0
    B.cover_caps()
    assert B._COVER_STATS["dropped"] == 1


def test_5_mutant_dropping_on_any_move_would_drop_a_cap_that_cannot_cover(monkeypatch):
    monkeypatch.setattr(B, "_could_cover", lambda card, fp, need: True)                        # the old "any movement ends it"
    nvml = {1: 1200.0, 2: 6000.0}
    _refused(monkeypatch, nvml, {1: 0.0, 2: 0.0})
    nvml[1] = 1500.0
    assert "3080a" not in B.cover_caps()                                                       # dropped although 176+300 cannot cover 3099: the good case above turns red


# ======================================================================================================================================
# (6) ROWS LEND refusals: only the PERMANENT codes ban a card for the boot
# ======================================================================================================================================
class _NackControl:
    def __init__(self, *nacks):
        self._n = list(nacks)

    def verify(self, block=False):
        return True

    def take_nacks(self, job=None):
        n, self._n = self._n, []
        return n


def _nack(code, layer=3, a=0, b=0):
    return {"seq": 1, "job": 9, "kind": 3, "seat": 0, "peer": 1, "layer": layer, "expert": code, "capacity": a, "held": b}


@pytest.fixture
def _rows_clean():
    PR.reset_for_tests()
    yield
    PR.reset_for_tests()


@pytest.mark.parametrize("code", [PR.NACK_NO_GEOMETRY, PR.NACK_NO_BACKEND, PR.NACK_LAYER_UNKNOWN])
def test_6_a_permanent_code_bans_the_card_for_the_boot(code, _rows_clean, caplog):
    caplog.set_level(logging.WARNING)
    assert PR.host_result(_NackControl(_nack(code)), 9, 1, PR.OP_LEND, card=1) is False
    assert 1 in PR.HOST_NOT_LENDABLE and PR.nack_name(code).split(" ")[0] in PR.HOST_NOT_LENDABLE[1]
    assert PR.HOST_NACKS == {"boot": 1, "episode": 0} and PR.HOST_NACK_CODES == {code: 1}
    assert any("PERMANENT refusal" in r.getMessage() for r in caplog.records)
    assert vh._peer_lend_ok(1) is False or "flliper.srt.formhp_peer_rows" not in sys.modules   # the household reads it (module lookup; the real module is loaded here)


@pytest.mark.parametrize("code", [PR.NACK_BUSY, PR.NACK_DENSE_ROWS, PR.NACK_DECOMMIT_FAILED, PR.NACK_REBACK_OOM, PR.NACK_SLOT_STATE, PR.NACK_RANGE_TABLE_FULL,
                                  PR.NACK_POOL_LIVE, 12, 0, -1, 0xF0FF])
def test_6_every_other_refusal_ends_this_episode_only_named_and_counted(code, _rows_clean, caplog):
    caplog.set_level(logging.WARNING)
    drv = types.SimpleNamespace(calls=[], set_peer_row_bound=lambda t, rows: drv.calls.append((t, rows)))
    assert PR.host_result(_NackControl(_nack(code)), 9, 1, PR.OP_LEND, driver=drv, card=1) is False
    assert 1 not in PR.HOST_NOT_LENDABLE                                                       # the card stays lendable
    assert drv.calls == [(1, None)]                                                            # the episode's bound is lifted as before
    assert PR.HOST_NACKS == {"boot": 0, "episode": 1} and PR.HOST_NACK_CODES == {code: 1}
    assert any("THIS episode only" in r.getMessage() and PR.nack_name(code) in r.getMessage() for r in caplog.records)


def test_6_mutant_every_nack_bans_is_caught(monkeypatch, _rows_clean):
    monkeypatch.setattr(PR, "PERMANENT_NACK_CODES", tuple(range(-1, 0x10000)))                  # the old code: any NACK bans
    PR.host_result(_NackControl(_nack(PR.NACK_BUSY)), 9, 1, PR.OP_LEND, card=1)
    assert 1 in PR.HOST_NOT_LENDABLE                                                           # banned by a BUSY: the episode-only test above turns red


def test_6_one_episode_refusal_does_not_switch_the_3080_stage_off_the_ceiling_stays(monkeypatch, _rows_clean):
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", T1._board({1: {"free": 1500.0, "ret": 0.0}}, nvml={1: 1500.0}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", PR)
    monkeypatch.setattr(PR, "peer_room_info", lambda: {1: {"ceiling_mib": 5000.0, "lend_ok": True}})
    assert vh.get(1).snapshot.lend_ok and vh.get(1).snapshot.room_ceiling_mib == 5000.0
    PR.host_result(_NackControl(_nack(PR.NACK_SLOT_STATE, a=7, b=2)), 9, 1, PR.OP_LEND, card=1)
    h = vh.get(1)
    assert h.snapshot.lend_ok and h.snapshot.room_ceiling_mib == 5000.0                        # one refusal: the next episode is booked as before
    PR.host_result(_NackControl(_nack(PR.NACK_NO_BACKEND)), 10, 1, PR.OP_LEND, card=1)
    assert vh.get(1).snapshot.lend_ok is False                                                  # a permanent one: off for the boot


def test_6_a_return_nack_is_never_a_ban(_rows_clean):
    assert PR.host_result(_NackControl(_nack(PR.NACK_NO_GEOMETRY)), 9, 1, PR.OP_RETURN, card=1) is False
    assert 1 not in PR.HOST_NOT_LENDABLE and PR.HOST_NACKS == {"boot": 0, "episode": 0}       # (unchanged: only LEND refusals ever banned)


def test_6_the_3080_peer_sends_the_codes_of_the_leihe_v2_table(monkeypatch, _rows_clean):
    T = 1
    tmap = types.SimpleNamespace(host_tables=lambda: (np.zeros((2, 4), np.int64), np.zeros((2, 4), np.int64)))
    cells = PR.rows_cells(T, {0: 2})
    r = PR.apply(cells, PR.OP_LEND | 4, tmap, T)                                                 # nothing registered: no allocator
    assert r.nack and r.detail[1] == PR.NACK_NO_BACKEND
    PR._ST["lib"] = types.SimpleNamespace()
    r = PR.apply(cells, PR.OP_LEND | 4, tmap, T)                                                 # an allocator, no geometry
    assert r.detail[1] == PR.NACK_NO_GEOMETRY
    PR._ST["geo"] = {5: (0, None)}
    r = PR.apply(cells, PR.OP_LEND | 4, tmap, T)                                                 # layer 0 is not in the geometry
    assert r.detail[0] == 0 and r.detail[1] == PR.NACK_LAYER_UNKNOWN and r.detail[2] == 0


# ======================================================================================================================================
# (7) pf2bv100lazy-1110 safeguards on the host: a lazy V100 reply, and the NACK 0x564D (ARM refused for VRAM) = "this episode without a V100 stage"
# ======================================================================================================================================
def test_7_a_lazy_v100_reply_without_a_window_descriptor_is_read_without_error():
    from flliper.srt import formhp_pf2b_qsa as Q

    rep = {"rank": 3, "pf2b_stage": 1, "pf2b_lease": 1, "pf2b_lease_ver": 2, "pf2b_unused_ok": 1,
           "pf2b_stage_info": {"state": "listening", "window": None, "window_bytes": 0, "window_lazy": True, "qsa": 1, "qsa_ring": 1}}
    cards, why = Q.capable_cards([rep])
    assert cards == frozenset({"v100a"}) and "v100a" not in why                                 # the host never reads a window descriptor of the reply
    run = _run(PLAN5, [rep, {**rep, "rank": 4}], layout=object())
    assert EX.EpisodeRun._v100_check(run) is None                                               # and the capability check passes on a lazy seat


def test_7_nack_vram_is_a_named_episode_refusal_not_a_card_error(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_qsa as Q

    caplog.set_level(logging.WARNING)
    counted = []
    monkeypatch.setattr(EX, "note_error", lambda rank, episode, **kw: counted.append(rank) or 1)
    run = types.SimpleNamespace(episode=11)
    vram = {"peer": 3, "layer": 1, "expert": Q.NACK_VRAM, "capacity": 812, "held": 301}        # (op, 0x564D, need MiB, free MiB)
    EX.EpisodeRun._arm_card_errors(run, [vram])
    assert counted == []                                                                         # not a card error: no count toward the 3-error exclusion
    txt = Q.qsa_nack(11, None, [vram])
    assert "refused its stage for VRAM" in txt and "need 812 MiB, free 301 MiB" in txt and "no request is rejected" in txt
    assert any("REFUSED-FOR-VRAM need=812 free=301" in r.getMessage() for r in caplog.records)
    EX.EpisodeRun._arm_card_errors(run, [{"peer": 3, "layer": 1, "expert": 0x1234, "capacity": 0, "held": 0}])
    assert counted == [3]                                                                        # control: any other refusal of a V100 ARM still counts
    assert Q.qsa_nack(11, None, [{"peer": 3, "expert": 0x1234}]) == "ARM refused by a peer (NACK)"


def test_7_mutant_nack_vram_counted_as_a_card_error_is_caught(monkeypatch):
    from flliper.srt import formhp_pf2b_qsa as Q

    monkeypatch.setattr(Q, "NACK_VRAM", -77)                                                      # the reader no longer knows 0x564D: a plain refusal
    counted = []
    monkeypatch.setattr(EX, "note_error", lambda rank, episode, **kw: counted.append(rank) or 1)
    EX.EpisodeRun._arm_card_errors(types.SimpleNamespace(episode=1), [{"peer": 3, "layer": 1, "expert": 0x564D, "capacity": 812, "held": 301}])
    assert counted == [3]                                                                         # counted: the policy test above turns red


# ======================================================================================================================================
# (8) S5a (Ein Code): the V100 is a REGION OWNER like a 3080 -- no provider (register_external) exists any more; a V100 stage plan needs the owner switch
# ======================================================================================================================================
@pytest.fixture
def _exec_world(monkeypatch):
    """The toy host world of test_formhp_pf2b_exec_1109 (its autouse fixture is not applied to another module's tests): reset, a plan_regions that returns the toy routes."""
    import test_formhp_pf2b_exec_1109 as XT

    EX.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(XT.FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(XT.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=XT._all_routes(segs), regions={}))
    monkeypatch.setattr(XT.BT, "fits", lambda rp, specs: None)
    yield XT
    EX.reset_for_tests()


def test_8_a_v100_stage_plan_with_the_owner_switch_off_is_refused_before_the_arm_and_named(caplog, _exec_world, monkeypatch):
    XT = _exec_world

    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_OWNER", "0")
    caplog.set_level(logging.INFO, logger=EX.logger.name)
    stages = [("5090", 0, 4), ("v100a", 4, 8)]
    ex, ep, ctl, holder, finals, haus = XT.make(stages, swap=XT._v100_swap(), v100_seats=2,
                                                replies=XT.V100R, v100_starter=lambda *a, **k: 1)
    XT._until_ready(ex, XT.batch([8]))
    assert ex.run.phase == "ended" and ex.run.reason.startswith("v100 stage without a region") and "FLLIPER_FORMHP_PF2B_V100_OWNER=0" in ex.run.reason
    assert "ARM" not in ctl.ops() and not ctl.sent                                                         # refused BEFORE any record: nothing opened, nothing streamed


def test_8_the_same_plan_with_the_owner_switch_on_arms(_exec_world):
    XT = _exec_world

    stages = [("5090", 0, 4), ("v100a", 4, 8)]
    ex, ep, ctl, holder, finals, haus = XT.make(stages, swap=XT._v100_swap(), v100_seats=2,
                                                replies=XT.V100R, v100_starter=lambda *a, **k: 1)
    XT._until_ready(ex, XT.batch([8]))
    assert "ARM" in ctl.ops()


def test_8_a_plan_without_a_v100_stage_arms(_exec_world):
    XT = _exec_world

    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=XT.FakeSwap(), boot=XT.FakeBoot())
    assert ex.on_forward(XT.MR, XT.batch([8])) is not None and "ARM" in ctl.ops()


def test_8_mutant_the_provider_check_is_gone_for_good():
    """The V100 special path is removed, not switched: a function that asks for providers must not exist (the mutant 'the V100 special path external
    stays' = a test that finds it turns red here)."""
    assert not hasattr(EX.EpisodeRun, "_external_providers_missing")
    import inspect

    for name in ("formhp_pf2b_exec", "formhp_pf2b_boot", "formhp_pf2b_regions", "formhp_pf2b_epreg", "formhp_pf2b_order", "formhp_pf2b_swapbuild"):
        src = inspect.getsource(__import__(f"flliper.srt.{name}", fromlist=["x"]))
        for needle in ("external:", "register_external", "ExternalViewMissing", "bw.externals"):
            assert needle not in src, f"{name}: {needle}"
