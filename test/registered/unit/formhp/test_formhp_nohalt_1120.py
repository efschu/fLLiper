# SPDX-License-Identifier: Apache-2.0
"""formhp-nohalt-1120: the buffer-swap executor's switch inside a decode RUN WITHOUT a pause of the RUN.

Measured P2B90 (8a332faa40), 8 sessions: the
decode RUN ran a median of ONE round between two stops (base P2B79: 17), 134 extra pauses in 5 min -- every switch asked the engine for
its pause (``bufswap_wish_now`` -> ``_run_held``); throughput at bs8 84 token/s against ~170 at the reference round time.

What is pinned here, on the integration rig of test_formhp_bufswap_integration_1120 (the real cascade driver methods, the real executor, the
real KV world), the REAL post words + engine head function of the round loop library over the host-sim stream, and stand-in cards that
hold their own copy of the tier map and apply a stamped record before layer 0 of its round (the real ``stamp_due`` rule):

* a switch goes out for a round head: no pause wish, no pause, the engine never waits; host map and cards' maps are equal at EVERY round
  (the host's edit is issued at the head of the round the record is stamped for); the job stays open until the post landed and the cards
  acked; the heat order is reached as on the pause way;
* a boundary (RUN end / pause) BEFORE the stamped head: the record is made due at once, the post goes out from Python -- the classic
  boundary publication, still one map per round;
* a publish too close to the head, a refused record: nothing flips anywhere (post withdrawn, mirror back), the next round tries again;
  after NOHALT_TRIES the job goes the pause way;
* no sinks / the switch off: the pause way, named in the counters.
"""

from __future__ import annotations

import collections
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # BEFORE torch: the rig's tables are host tensors (the cards of this box belong to the server)
os.environ.setdefault("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD", "0")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_handback_nopause as NP  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RG = _sibling("test_formhp_bufswap_integration_1120")     # Rig: the KV world, the driver object, the executor, the stand-in loaders
HB = _sibling("test_formhp_handbacknopause_1108")         # PDrv (real post words over the host-sim stream), the CPU sinks
H, P1, P2, C = RG.H, RG.P1, RG.P2, RG.C
PB = 7                                                    # the RUN's plan base: cursor round = engine round + 7


class NDrv(HB.PDrv):
    """PDrv + the held post's driver methods + the engine's round counter."""

    post_submit_held = rr.RunDriver.post_submit_held
    post_release = rr.RunDriver.post_release
    post_void = rr.RunDriver.post_void
    post_held = rr.RunDriver.post_held
    post_late = rr.RunDriver.post_late
    post_stamp_horizon = rr.RunDriver.post_stamp_horizon
    _first_unfinished_round = rr.RunDriver._first_unfinished_round

    def __init__(self, L):
        super().__init__(L)
        self.next_r = 100
        self.engine.next_round = lambda: self.next_r
        self.late_at_submit = 0
        self.stamp_fallback = 0


class Cards:
    """The control channel + the cards behind it: ONE record outstanding; a card applies a record before layer 0 of the round it is due at
    (``stamp_due``: stamp 0 = at once) and acks it then. The cards' own copy of the tier map is what they classify with."""

    def __init__(self, tm):
        self.n_sent = 0
        self.pending = None
        self.records = []
        self.applied = []          # (record, cursor round it was applied before, stamp it carried, late)
        self.peers_stamp_ok = True
        self.stamp_forbidden = None
        self.refuse = None
        self.restamps = 0
        self.T, self.S, self.R = (x.numpy().copy() for x in (tm.tier_of, tm.slot_of, tm.cpu_row))

    def acked(self):
        return self.pending is None

    def send(self, cells, fp, kind=None, job=None, stamp=0):
        if self.refuse is not None:
            exc, self.refuse = self.refuse, None
            raise exc
        if self.pending is not None:
            raise FC.FormhpPublishBusy("not acked")
        self.n_sent += 1
        self.pending = {"n": self.n_sent, "cells": np.array(cells, np.int64).reshape(-1, 5), "stamp": int(stamp), "stamp0": int(stamp)}
        self.records.append((len(cells), kind, job, int(stamp)))
        return self.n_sent

    def restamp_now(self, next_round=None):
        if self.pending is None or not self.pending["stamp"]:
            return False
        self.pending["stamp"] = 0
        self.restamps += 1
        return True

    def boundary(self, cur):
        p = self.pending
        if p is None:
            return
        due, late = FC.stamp_due(p["stamp"], cur)
        if not due:
            return
        for l, e, t, s, r in p["cells"].tolist():
            self.T[l, e], self.S[l, e], self.R[l, e] = t, s, r
        self.applied.append((p["n"], int(cur), p["stamp0"], bool(late)))
        self.pending = None


class NH:
    def __init__(self, monkeypatch):
        try:
            L = HB._lib()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"round loop library unavailable: {exc}")
        rig = self.rig = RG.Rig(monkeypatch, plan_thread=False, xchg=True)
        rig.settle()                                     # the boot order, the classic way
        d = self.d = rig.d
        w = self.w = rig.w
        NP.reset_for_tests()
        drv = self.drv = NDrv(L)
        NP.SINK_FACTORY = HB._sim_sinks(drv.sim)
        w.live.host_tables()
        assert NP.prepare(SimpleNamespace(live_map=w.live, max_cells=64)) is None
        self.cards = d.control = Cards(w.live)
        self.done = []
        # a load must never land on a row that the LIVE map or the cards' own map still routes (the rig's own check reads the planners' mirror --
        # P2B92: the mirror was flipped at the send, two rounds before the flip, and the executor loaded into the "vacated" rows)
        land0, host0 = rig.peer_land, rig.write_host

        def _routed(tier, l, row, e, via):
            for name, T, S in (("live map", w.live.tier_of.numpy(), w.live.slot_of.numpy()), ("cards' map", self.cards.T, self.cards.S)):
                occ = np.nonzero((T[l] == tier) & (S[l] == row))[0]
                if len(occ) and int(occ[0]) != int(e):
                    rig.violations.append(f"{via}: load of expert ({l}, {e}) into tier {tier} row {row} while the {name} still routes expert {int(occ[0])} there")

        def peer_land(seat, l, e, row):
            _routed(P1 if seat == 0 else P2, l, row, e, "card load")
            return land0(seat, l, e, row)

        def write_host(l, row, e, via):
            _routed(H, l, row, e, "5090 load")
            return host0(l, row, e, via)

        rig.peer_land, rig.write_host = peer_land, write_host
        monkeypatch.setattr(SC.CascadeSwapDriver, "_nack_drop", lambda self_, job, kind: False)
        monkeypatch.setattr(SC.CascadeSwapDriver, "_stale_drop", lambda self_, job: False)
        monkeypatch.setattr(SC.CascadeSwapDriver, "_commit_flip_after", lambda self_, job, t0, t_reg: self._after(job))
        d.skips = collections.defaultdict(int)
        d.room_wanted = 0.0
        self.r = 100
        self.run_on()

    def run_on(self):
        d, drv = self.d, self.drv
        drv.running = (0, self.r)
        drv.pause.at = 0
        d._run_hold_commit, d._run_commit_wanted = True, False
        d._run_drv, d._run_plan_base = drv, PB

    def run_end(self):
        """The RUN ends (every issued round ran): the boundary issues a pending post, the cascade's hold is released (formhp_df_run._swap_release)."""
        d, drv = self.d, self.drv
        drv.running = None
        NP.at_boundary(drv, "run_end")
        drv.sim.drain()
        d._run_hold_commit = False
        d._run_drv = d._run_plan_base = None

    def _after(self, job):
        d = self.d
        for l, e, st_, sa, dt, da in job.moves:
            if int(st_) == C and int(sa) >= 0:
                self.rig.ex.holder.setdefault(int(l), {})[int(sa)] = int(e)
        d.job = None
        d.state = d.IDLE
        self.done.append(int(job.id))

    # -- one decode round --------------------------------------------------------------------------------------------------------------------
    def rnd(self, tick=True):
        rig, d, drv = self.rig, self.d, self.drv
        r = self.r
        rig.pump()
        rig.kv_tick()
        if drv.running is not None and drv.paused_round() is None:
            drv.next_r = r + 1
            drv.head(r)                                  # the engine: round r's head -- its post op (the real library), in stream order before the round
        self.cards.boundary(r + PB)                      # the cards: their boundary before layer 0 of the same round
        self.coherent(r)                                 # ... and the round runs: ONE map on every rank
        drv.consumed.value = r + 1                       # (RunDriver.poll: the next round to consume, written before the round's tick)
        if tick:
            self.tick()
        assert not rig.violations, "; ".join(rig.violations)
        self.r += 1

    def tick(self):
        d, drv = self.d, self.drv
        d.ticks += 1
        d._run_tick = drv.running is not None
        try:
            if d.job is not None:
                SC.CascadeSwapDriver._bufswap_inflight_tick(d)
                if d.job is not None:
                    SC.CascadeSwapDriver._commit_body(d)
            else:
                SC.CascadeSwapDriver._advance(d)
        finally:
            d._run_tick = False

    def coherent(self, r):
        w, cd = self.w, self.cards
        T, S, R = (x.numpy() for x in (w.live.tier_of, w.live.slot_of, w.live.cpu_row))
        assert np.array_equal(T, cd.T) and np.array_equal(S, cd.S) and np.array_equal(R, cd.R), (
            f"round {r}: the host's map and the cards' map differ at {np.argwhere((T != cd.T) | (S != cd.S)).tolist()[:4]} -- two maps in one round")
        # the planners' mirror is never AHEAD of the live map (the executor would take the old homes for spare rows): it may only lag, by the cells of
        # the one switch whose confirm is the next tick's
        mT, mS = np.asarray(w.mirror.tier_of), np.asarray(w.mirror.slot_of)
        diff = np.argwhere((mT != T) | (mS != S)).tolist()
        if diff:
            job = self.d.job
            nh = getattr(job, "nohalt", None) if job is not None else None
            assert nh is not None, f"round {r}: the planners' mirror and the live map differ at {diff[:4]} with no switch in flight"
            new = {(int(c[0]), int(c[1])): (int(c[2]), int(c[3])) for c in np.asarray(nh["cells"]).reshape(-1, 5).tolist()}
            for l, e in diff:
                assert (l, e) in new and (int(T[l, e]), int(S[l, e])) == new[(l, e)], (
                    f"round {r}: the planners' mirror is AHEAD of the live map at ({l}, {e}): mirror {(int(mT[l, e]), int(mS[l, e]))}, live {(int(T[l, e]), int(S[l, e]))}")
        for l in range(self.rig.L):                      # every expert's bytes are where THIS round's map routes it (old homes not overwritten, new ones loaded)
            for e in range(self.rig.E):
                t = int(T[l, e])
                if t == H:
                    assert float(w.store.host.blocks[l].w13[int(S[l, e]), 0]) == 1000 * l + e, f"round {r}: 5090 row {int(S[l, e])} of layer {l} does not hold expert {e}"
                elif t == C:
                    assert w.store.cpu[l][int(R[l, e])].v == float(e), f"round {r}: CPU row {int(R[l, e])} of layer {l} does not hold expert {e}"
                else:
                    assert self.rig.peer_rows.get((t, l, int(S[l, e]))) == e, f"round {r}: card {t} row {int(S[l, e])} of layer {l} does not hold expert {e}"

    def until_idle(self, limit=300):
        quiet = 0
        for _ in range(limit):
            self.rnd()
            quiet = quiet + 1 if (self.d.job is None and not self.rig.bx.flights and not self.rig.bx.switched) else 0
            if quiet >= 6:
                return
        raise AssertionError(f"not idle after {limit} rounds: job={self.d.job} flights={len(self.rig.bx.flights)} skips={dict(self.d.skips)}")

    def until_sent(self, limit=80):
        """Rounds until a stamped flip is in flight (its record out, its post pending)."""
        for _ in range(limit):
            self.rnd()
            if self.d.job is not None and getattr(self.d.job, "nohalt", None) is not None:
                return self.d.job
        raise AssertionError(f"no stamped flip went out in {limit} rounds: skips={dict(self.d.skips)}")


@pytest.fixture(autouse=True)
def _clean():
    yield
    NP.SINK_FACTORY = None
    NP.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_switch_in_a_run_goes_out_for_a_round_head_no_pause_and_one_map_in_every_round(monkeypatch):
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    d._undone_run = SC.CascadeSwapDriver.UNDONE_RUN - 1  # (so many have failed running)
    t.rig.heat[0, 7] = 20.0                              # two layers turn hot inside the RUN
    t.rig.heat[1, 8] = 15.0
    for _ in range(40):
        t.rnd()                                          # coherent() holds at every one of them
        assert not d._run_commit_wanted, "a switch asked the RUN for its pause"
    t.until_idle()
    sk = d.skips
    assert sk["nohalt_flips"] >= 2 and sk["nohalt_confirmed"] == sk["nohalt_flips"] == len(t.done)
    assert sk["run_hold"] == 0 and sk["bufswap_wish_now"] == 0 and drv.pauses == 0          # no pause wish, no pause
    assert int(drv.post.holds) == 0 and int(drv.post.late) == 0 and int(drv.post.voided) == 0   # the engine never waited at a head, none was missed
    assert int(drv.post.posts) == sk["nohalt_flips"] and int(drv.post.by_python) == 0        # every flip was issued by the engine at its head
    assert len(cards.applied) == sk["nohalt_flips"] and cards.restamps == 0
    assert d._undone_run == 0, "a record that goes out for a head ends a run of failed ones"
    for n, cur, stamp, late in cards.applied:
        assert stamp > 0 and cur == stamp and not late, f"record {n}: applied before round {cur}, stamped {stamp}"
    assert all(rec[3] > 0 for rec in cards.records)                                           # every record of the RUN carried a round
    want = RG._by_heat_target(t.rig)
    assert RG._on_host(t.rig) == {k for k, tier in want.items() if tier == H}                 # the heat order, as on the pause way
    assert FC.posted_record(t.w.live) is None


def test_the_job_stays_open_until_the_post_landed_and_the_cards_acked(monkeypatch):
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    t.rig.heat[0, 7] = 20.0
    job = t.until_sent()
    nh = job.nohalt
    old = {(int(m[0]), int(m[1])): (int(m[2]), int(m[3])) for m in job.moves}
    assert int(drv.post.done) < nh["seq"] and cards.pending is not None                       # published for a later head: nothing flipped yet
    assert np.array_equal(np.asarray(t.w.mirror.tier_of), t.w.live.tier_of.numpy())           # ... the planners' mirror included: the old homes are NOT spare
    assert nh["stamp"] == nh["w"] - 1 + PB                                                    # the head's round in the cards' units
    T = t.w.live.tier_of.numpy()
    assert all(int(T[l, e]) == st for (l, e), (st, _sa) in old.items())                       # the live map still routes the OLD homes ...
    t.rnd()                                                                                   # ... one more round on the old map (the margin)
    assert d.job is job and d.skips["nohalt_wait_head"] >= 1
    t.rnd()                                                                                   # the stamped round: host and cards flipped before it
    assert d.job is None and t.done == [int(job.id)]
    assert all(int(T[l, e]) != st or int(t.w.live.slot_of.numpy()[l, e]) != sa for (l, e), (st, sa) in old.items())


def test_a_run_end_before_the_stamped_head_makes_the_record_due_at_once(monkeypatch):
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    t.rig.heat[0, 7] = 20.0
    job = t.until_sent()
    seq = job.nohalt["seq"]
    t.run_end()                                                                               # the RUN ends one round before the stamped head
    assert cards.restamps == 1 and cards.pending["stamp"] == 0                                # the record: due at the cards' next boundary
    assert int(drv.post.done) == seq and int(drv.post.by_python) == 1                         # the host's edit: issued from Python at the boundary
    t.rnd()                                                                                   # the next round (Python's): one map (coherent), the job confirmed
    assert cards.applied[-1][1] < cards.applied[-1][2]                                        # applied BEFORE the round it was stamped for -- with the host
    assert d.job is None and t.done == [int(job.id)] and d.skips["nohalt_confirmed"] == 1
    t.run_on()                                                                                # a new RUN: the exchange goes on without a pause
    t.rig.heat[1, 8] = 15.0
    t.until_idle()
    assert d.skips["run_hold"] == 0 and drv.pauses == 0


def test_a_pause_before_the_stamped_head_flips_both_sides_at_the_pause(monkeypatch):
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    t.rig.heat[0, 7] = 20.0
    job = t.until_sent()
    drv.pause.at = t.r + 1                                                                    # another wish paused the engine at the next round
    NP.at_boundary(drv, "pause")                                                              # (formhp_round_run_sched: the pause boundary)
    drv.sim.drain()
    assert cards.restamps == 1 and int(drv.post.done) == job.nohalt["seq"]
    d._run_hold_commit = False                                                                # the pause's boundary tick (formhp_df_run)
    t.tick()
    d._run_hold_commit = True
    assert d.job is job and d.skips["nohalt_wait_ack"] == 1                                   # the cards ack at their next round start: the job waits, no error
    drv.pause.at = 0
    t.rnd()
    t.rnd()
    assert d.job is None and t.done == [int(job.id)]


def test_a_kv_change_never_drops_a_published_switch_it_waits_for_its_confirm(monkeypatch):
    """``yield_to_kv`` drops a job in staging_up ("nothing published that changes a map") -- a stamped flip IS published."""
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    t.rig.heat[0, 7] = 20.0
    job = t.until_sent()
    why = SC.CascadeSwapDriver.yield_to_kv(d, protect=False)                                  # inside the RUN, the head not reached yet
    assert why and "published" in why and d.job is job and d.skips["nohalt_kv_wait"] == 1 and not d.skips.get("kv_cancel")
    t.run_end()                                                                               # the prefill's boundary: post out from Python, record due at once
    why = SC.CascadeSwapDriver.yield_to_kv(d, protect=False)
    assert why and d.job is job and d.skips["nohalt_wait_ack"] >= 1                           # the cards have not acked yet (their idle wait was rung)
    cards.boundary(t.r + PB)                                                                  # ... they apply and ack
    assert SC.CascadeSwapDriver.yield_to_kv(d, protect=False) is None                         # confirmed: the change goes on, nothing was dropped
    assert d.job is None and t.done == [int(job.id)] and not d.skips.get("kv_cancel")
    t.coherent(t.r)


def test_a_publish_too_close_to_the_head_flips_nothing_and_three_misses_go_the_pause_way(monkeypatch):
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    monkeypatch.setattr(NDrv, "post_stamp_horizon", lambda self, margin=1: int(self.post.head))   # the scheduler thread read a head the engine has reached
    t.rig.heat[0, 7] = 20.0
    before = t.w.mirror.tier_of.copy() if hasattr(t.w.mirror.tier_of, "copy") else np.array(t.w.mirror.tier_of)
    for _ in range(40):
        t.rnd()
        if d.skips["nohalt_void_late"]:
            break
    assert d.skips["nohalt_void_late"] == 1 and not cards.records                             # withdrawn: nothing went to the cards
    assert np.array_equal(np.asarray(t.w.mirror.tier_of), np.asarray(before)) and FC.posted_record(t.w.live) is None
    job = d.job
    assert job is not None and getattr(job, "nohalt", None) is None
    t.rnd()
    t.rnd()
    assert int(drv.post.voided) >= 2 and int(drv.post.posts) == 0                             # the engine dropped the withdrawn posts, issued none
    assert d.skips["nohalt_void_late"] == SC.NOHALT_TRIES and d.skips["nohalt_gave_up"] == 1 and job.nohalt_off
    assert d._run_commit_wanted and d.skips["run_hold"] >= 1                                  # ... and the job asks for the pause, as before


def test_a_record_refused_before_any_put_withdraws_the_post_and_the_next_round_sends(monkeypatch):
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    cards.refuse = FC.FormhpPublishBusy("the lane gate")
    t.rig.heat[0, 7] = 20.0
    for _ in range(40):
        t.rnd()
        if d.skips["nohalt_send_refused"]:
            break
    assert d.skips["nohalt_send_refused"] == 1 and not cards.records and d.job is not None and getattr(d.job, "nohalt", None) is None
    assert np.array_equal(np.asarray(t.w.mirror.tier_of), t.w.live.tier_of.numpy())           # the planners' mirror is back on the live map
    assert FC.posted_record(t.w.live) is None and drv.__dict__.get("post_coupled") is None
    t.until_idle()
    assert d.skips["nohalt_flips"] >= 1 and d.skips["nohalt_confirmed"] == d.skips["nohalt_flips"]
    assert d.skips["run_hold"] == 0 and int(drv.post.voided) == 1


def test_a_record_that_breaks_off_behind_its_first_put_ends_the_server(monkeypatch):
    """The cards may hold it, or some of them. MUTANT (the exchange switched off, the rounds go on): one round with two tables after the other."""
    t = NH(monkeypatch)
    d, cards = t.d, t.cards
    real = cards.send

    def torn(*a, **k):
        real(*a, **k)
        raise RuntimeError("the second card's put")

    cards.send = torn
    t.rig.heat[0, 7] = 20.0
    with pytest.raises(RuntimeError, match="the second card's put") as got:
        for _ in range(40):
            t.rnd()
    assert cards.n_sent == 1
    with pytest.raises(FC.FormhpCommitTorn, match="the second card's put"):       # (what the driver's own tick does with it; the rig calls the step alone)
        d._disable(got.value)
    assert FC.TORN and d.disabled


def test_an_error_between_the_send_and_the_job_that_remembers_it_ends_the_server(monkeypatch):
    """The cards switch at that round's head; the host's own switch is noted behind the send. MUTANT (the mark behind the send): the exchange is off, the cards switch, and the host may not."""
    t = NH(monkeypatch)
    d = t.d
    monkeypatch.setattr(SC.CascadeSwapDriver, "_note_commit_reads", lambda self, job: (_ for _ in ()).throw(RuntimeError("a book")))
    t.rig.heat[0, 7] = 20.0
    with pytest.raises(RuntimeError, match="a book") as got:
        for _ in range(40):
            t.rnd()
    assert t.cards.n_sent == 1 and getattr(d.job, "nohalt", None) is None and d._commit_dirty
    with pytest.raises(FC.FormhpCommitTorn):
        d._disable(got.value)


def test_without_sinks_or_with_the_switch_off_the_switch_asks_for_the_pause_by_name(monkeypatch):
    t = NH(monkeypatch)
    d = t.d
    NP._retire_all()                                                                          # no hand-back prepared the sinks
    t.rig.heat[0, 7] = 20.0
    for _ in range(40):
        t.rnd()
        if d._run_commit_wanted:
            break
    assert d._run_commit_wanted and d.skips["bufswap_wish_now"] == 1 and d.skips["nohalt_flips"] == 0
    assert SC.CascadeSwapDriver._nohalt_why_not(d) == "no_sinks"
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_NOHALT", "0")
    assert SC.CascadeSwapDriver._nohalt_why_not(d) == "off"


def test_why_not_names_the_states_that_need_the_pause_way(monkeypatch):
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    why = SC.CascadeSwapDriver._nohalt_why_not
    assert why(d) is None
    d._run_plan_base = None
    assert why(d) == "no_plan_base"
    d._run_plan_base = PB
    cards.peers_stamp_ok = False
    assert why(d) == "no_stamp"
    cards.peers_stamp_ok = True
    cards.stamp_forbidden = "hand-back publish"
    assert why(d) == "no_stamp"
    cards.stamp_forbidden = None
    drv.pause.at = 5
    assert why(d) == "boundary"
    drv.pause.at = 0
    t.rig.ex._land_post = {"seq": 1}
    assert why(d) == "handback_post"
    t.rig.ex._land_post = None
    FC.post_open(t.w.live, 99, np.zeros((0, 5), np.int32))
    assert why(d) == "posted_open"
    FC.post_close(t.w.live)
    d._run_drv = None
    assert why(d) == "no_post"
    d._run_drv = drv
    d._run_hold_commit = False
    assert why(d) == "no_run"


# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_restamp_now_rewrites_the_stamp_words_of_the_outstanding_record_at_every_peer(monkeypatch):
    puts = []
    ctl = object.__new__(FC.HostControl)
    ctl.ex = SimpleNamespace(geometry=SimpleNamespace(peers=[2, 1]), _put_payload=lambda peer, payload, off: puts.append((peer, bytes(payload.numpy().tobytes()), off)))
    ctl.layout = SimpleNamespace(inbox_header=64)
    ctl.n_sent, ctl.counter_base = 5, 0
    monkeypatch.setattr(FC, "_ring_ctrl", lambda rec=None: puts.append(("ring", rec)))
    assert ctl.restamp_now() is False and not puts                                            # nothing stamped is outstanding
    ctl.__dict__["_stamp_slot"] = {"seq": 4, "stamp": 110}
    assert ctl.restamp_now() is False and not puts                                            # an older record's slot
    ctl.__dict__["_stamp_slot"] = {"seq": 5, "stamp": 110}
    assert ctl.restamp_now() is True
    assert puts == [(1, b"\x00" * 8, 64 + 24), (2, b"\x00" * 8, 64 + 24), ("ring", 5)]        # the stamp bytes (header 24-31) = 0: due at once
    assert ctl.__dict__["_stamp_slot"]["stamp"] == 0 and ctl.__dict__["_stamp_slot"]["restamped_from"] == 110 and ctl.restamps == 1
    assert ctl.restamp_now() is False                                                         # once


def test_a_coupled_post_is_never_flushed_when_its_record_cannot_be_made_due(monkeypatch, caplog):
    try:
        L = HB._lib()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"round loop library unavailable: {exc}")
    drv = NDrv(L)
    buf = ((rl.ctypes.c_char * 64)(), (rl.ctypes.c_char * 64)())
    got = drv.post_submit_held([(rl.ctypes.addressof(buf[0]), rl.ctypes.addressof(buf[1]), 64, 0)], 105)
    assert got is not None
    drv.post_release()
    drv.running = None                                                                        # a boundary
    calls = []

    def hook(why):
        calls.append(why)
        raise RuntimeError("the channel is gone")

    drv.__dict__["post_coupled"] = hook
    assert drv.post_flush("run_end") is False and int(drv.post.done) == 0                     # not issued: the host does not flip alone
    drv.__dict__["post_coupled"] = lambda why: calls.append(why)
    assert drv.post_flush("run_end") is True
    drv.sim.drain()
    assert int(drv.post.done) == got[0] and calls == ["run_end", "run_end"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# P2B93 (1a8532fc66): 16 of ~40 prefill rooms were refused once "the buffer-swap switch is published for a round head" and granted
# ~500 ms later. A card armed BLIND for the held stamped record did not look at its inbox; the change did not wait for the ack.
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_kv_change_at_a_boundary_waits_for_the_cards_ack_instead_of_being_refused(monkeypatch):
    t = NH(monkeypatch)
    d, drv, cards = t.d, t.drv, t.cards
    t.rig.heat[0, 7] = 20.0
    job = t.until_sent()
    t.run_end()                                                                               # the prefill's boundary: post out, record due at once
    assert SC.NOHALT_KV_ACK_WAIT_S <= 0.05                                                    # some liveness ticks of 2 ms; here as long as a busy machine takes for one look
    monkeypatch.setattr(SC, "NOHALT_KV_ACK_WAIT_S", 30.0)
    confirm, looks = SC.CascadeSwapDriver._nohalt_confirm, []

    def look(self_, job_):
        looks.append(self_.state)
        if len(looks) == 2:                                                                   # the first look has found no ack: the change waits, and now the cards look and ack
            cards.boundary(t.r + PB)
        return confirm(self_, job_)

    monkeypatch.setattr(SC.CascadeSwapDriver, "_nohalt_confirm", look)
    why = SC.CascadeSwapDriver.yield_to_kv(d, protect=False)
    assert why is None and d.job is None and t.done == [int(job.id)] and len(looks) == 2      # granted in THIS call, with the first look behind the ack: nothing refused, nothing dropped
    assert d.skips["nohalt_kv_ack_waits"] == 1 and not d.skips.get("nohalt_kv_wait")
    t.coherent(t.r)


def test_a_kv_change_inside_the_run_does_not_wait_for_a_head_the_engine_has_not_reached(monkeypatch):
    t = NH(monkeypatch)
    d = t.d
    t.rig.heat[0, 7] = 20.0
    t.until_sent()
    t0 = SC.time.monotonic()
    why = SC.CascadeSwapDriver.yield_to_kv(d, protect=False)                                  # the RUN runs: the post is not issued, no bounded wait
    assert why and SC.time.monotonic() - t0 < SC.NOHALT_KV_ACK_WAIT_S / 2 and not d.skips.get("nohalt_kv_ack_waits")


AF = _sibling("test_formhp_ackfrist_1107")     # the V100 seat's armed wait over a fake window / event


def _blind_v100(stamp):
    import struct

    P = AF.P
    p = AF._v100(P.KIND_COMMIT)
    p.K.idle_ctrl_event = (5,)                          # the kernel's idle control event exists: the tick's old fallback is off
    p.arm_h = np.array([-1, 1 << 5, 0], np.int64)       # ... but this round was armed BLIND (arm[0] = -1; arm[1] carries the event bit as ``_arm_want`` sets it)
    p._ctl_round = 100
    p.win.put(AF.CTL["inbox_header"] + 24, struct.pack("<Q", int(stamp)))
    return p


def test_a_v100_seat_armed_blind_applies_a_record_the_host_made_due_at_once(monkeypatch):
    monkeypatch.setattr(AF.torch.cuda, "stream", lambda s=None: AF.contextlib.nullcontext())
    p = _blind_v100(stamp=500)                          # stamped for a later round: the blind armed wait is NOT released
    p._wait_round(0, AF._Ev(p, limit_s=0.12))
    assert int(p.words_np[0]) == 0 and not p.stats.get("stamp_release")
    p = _blind_v100(stamp=0)                            # the host rewrote the stamp (its RUN ended before the head): released on the next tick
    t0 = SC.time.monotonic()
    p._wait_round(0, AF._Ev(p, limit_s=1.0))
    assert int(p.words_np[0]) != 0 and SC.time.monotonic() - t0 < 0.3 and p.stats["stamp_release"] == 1
    w = int(p.words_np[0])
    assert (w >> 56) == p.K.soft_reason and ((w >> 48) & 0xFF) == p.K.soft_ctrl
    p = _blind_v100(stamp=0)                            # armed with the plain flag: the kernel watches the inbox itself, the tick stays out
    p.arm_h[0] = AF.CTL["inbox_flag"]
    p._wait_round(0, AF._Ev(p, limit_s=0.12))
    assert int(p.words_np[0]) == 0 and not p.stats.get("stamp_release")


def test_a_3080_peer_armed_blind_asks_its_inbox_itself():
    from flliper.srt import formhp_peer_graph as PG

    asked = []
    ctl = SimpleNamespace(ack_due=lambda: True, ack_due_nowait=lambda: asked.append(1) or True, next_want=7, ctl_off=lambda: -1,
                          layout=SimpleNamespace(inbox_header=64, inbox_flag=0), _inflight=None)
    rt = SimpleNamespace(peer=SimpleNamespace(control=ctl), idle_ctrl_event=(1,), _idle_wd=object(), _ev_suppress_want=None)
    assert PG.FormhpPeerGraphRuntime._arm_words(rt)[0] == -1 and rt._armed_blind is True
    assert PG.FormhpPeerGraphRuntime._ack_release_due(rt) is True and asked == [1]            # blind: the tick's own look (the stamp is read there)
    ctl.ctl_off = lambda: 0
    assert PG.FormhpPeerGraphRuntime._arm_words(rt)[0] == 0 and rt._armed_blind is False
    assert PG.FormhpPeerGraphRuntime._ack_release_due(rt) is False and asked == [1]           # armed with the flag: the kernel's own exit, as before
