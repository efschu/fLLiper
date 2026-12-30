# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 step 7.1 (hand-over puffertausch-1120): the INTEGRATION test -- the real ``BufSwapHost`` + the real ``CascadeSwapDriver`` pieces it
touches (``_advance``'s IDLE branch, ``_central_inputs`` / ``_central_compute``, ``bufswap_may_switch`` / ``bufswap_flip`` / ``_check_flip``, ``kv_protect``,
``yield_to_kv``, the COMMIT's table flip) + the real ``HostKvElastic`` (room lend, hand-back, KV growth) on CPU stand-ins, the SEQUENCE taken from a real D-Log.

Why: every boot of 19./20.11. found an error the unit tests could not see because each piece was tested alone against a fake of the others (double plan P2B70, orphans,
lost answers, planning on the scheduler thread P2B76, a 5090 load issued inside a prefill P2B78). Here the pieces run against each other.

Sequence (D-Log boot_weg2_*_ad81f46399_1120_063154.D.log = P2B79 under the manager's agent load, scaled to 2 layers x 6 host slots):
  * steady decode: ~125 slots per layer on the 5090, the executor places by heat (FORMHP-BUFSWAP ticks 16123, groups 80166, loads_host 22677);
  * a heat shift while groups are in flight (hot experts on the partners / the CPU);
  * a small KV growth step while groups with 5090 rows are in flight (grow slots 124 -> 121, demoted 144);
  * the prefill: the room lend takes ~55 % of the slots (grow 125 -> 57, lent_rows 4322, demoted 3227), the chain is open: nothing may switch, no 5090 load;
  * the hand-back at prefill-done in two stages (shrink 43 -> 121 + fill promoted 3090, displaced 1232; shrink 112 -> 125 + fill 688, displaced 685), then the
    decode: the executor goes on until the tables reach the Soll.

Invariants checked at EVERY boundary (not only at the end):
  I1 no (card, layer, row) is targeted by two loads (no double plan);   I2 no load destination is a live home of another expert;
  I3 every expert's bytes sit in its home (host rows + CPU rows by identity; peer rows by the load that landed them);
  I4 no 5090 copy lands in a row the KV owns (unmapped / beyond the mapped prefix) -- a lost row is a corruption, not a refusal;
  I5 the plan runs on the plan thread only (never the scheduler thread, rule 18.11.);   I6 no switch and no 5090 load while a prefill chain is open;
  I7 every posted lane load is answered at the end (no orphan, no lost answer) and no ring slot stays held;   I8 every switch is ONE flip.
"""
from __future__ import annotations

import importlib.util
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, P1, P2, C = ke.TIER_HOST, ke.TIER_PEER1, ke.TIER_PEER2, ke.TIER_CPU


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_bsint_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")        # _world: the real HostKvElastic on a fake arena, an identity-carrying store, real tables

PLAN_THREAD = "formhp-bufswap-plan"


class _Ring:
    """The shared form ring: ``lease`` hands an offset, ``hold`` keeps the slot until the holder says its copy is over (the real FormStore's contract)."""

    def __init__(self):
        self.held = []
        self.leases = 0

    def lease(self, keys):
        self.leases += len(keys)
        return [(4096 * (int(l) * 64 + int(e)), 4096) for l, e in keys]

    def hold(self, l, e, holder):
        self.held.append(holder)

    def unanswered(self):
        return [h for h in self.held if not h.query()]


class _HostCopy:
    """The 5090's own copy of one row (``host_land``'s event): the bytes land when its latency is over (``Rig.pump``), a synchronize forces them."""

    def __init__(self, rig, l, e, row):
        self.rig, self.l, self.e, self.row = rig, int(l), int(e), int(row)
        self.due = rig.now + rig.host_latency
        self.done = False
        rig.copies.append(self)

    def query(self):
        return self.done

    def synchronize(self):
        self.land()

    def land(self):
        if self.done:
            return
        self.done = True
        self.rig.write_host(self.l, self.row, self.e, via="copy")


class Rig:
    """The stand-in host: the KV world's tables / store / HostKvElastic, a driver object whose REAL methods the executor and the KV machine call, the lane board
    with two seat loaders (a 3080 = tier 1, a V100 = tier 2) and the invariant bookkeeping."""

    def __init__(self, monkeypatch, *, plan_thread, host_latency=2, peer_latency=2, lane_cap=64, xchg=False, gain_gate=False):
        # nemochonk-1219 (e24): the rig tests the exchange's MECHANICS (rows, flights, the flip, the KV world) under small hand-set heats on a
        # stand-in executor without a tuner or a cost recorder -- the gain gate would hold every card <-> card move here (no measured slope).
        # ``gain_gate=True``: the gate as in a boot (its own tests: test_formhp_expert_kind_1219, e24)
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_GAIN_GATE", "1" if gain_gate else "0")
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", "0")   # nemochonk-1223: these stand-in cards have no direct lanes, their exchange lands from the ring
        self.mp = monkeypatch
        self.host_latency = host_latency
        self.peer_latency = peer_latency
        self.now = 0
        self.flips = 0
        self.commit_lag = 0          # > 0: a decode RUN -- a switch job commits only this many boundaries after its launch (the engine's pause lag)
        self._job_age = 0
        self.copies = []
        self.violations = []
        self.chain_open = False
        self.compute_threads = []
        w = self.w = KV._world()
        self.L, self.E = w.L, 12
        self.ex = w.ex
        # a buffer row per card and layer (the executor's premise): host expert 5 goes to the CPU tier (its standby row 8 IS its CPU home now), host slot 5 is free
        for l in range(self.L):
            for tab in (w.live, w.mirror):
                tab.tier_of[l][5] = C
                tab.slot_of[l][5] = -1
                tab.cpu_row[l][5] = 8
            self.ex.holder[l].pop(8, None)
        self.heat = np.array(w.heat, np.float64)
        self.caps = {(l, t): 5 for l in range(self.L) for t in (P1, P2)}      # 4 experts + the buffer row on each partner card
        # the peers' row contents (identity), seeded from the boot placement
        self.peer_rows = {}
        T, SL = np.asarray(w.mirror.tier_of), np.asarray(w.mirror.slot_of)
        for l in range(self.L):
            for e in range(self.E):
                if int(T[l, e]) in (P1, P2):
                    self.peer_rows[(int(T[l, e]), l, int(SL[l, e]))] = e
        # -- the driver: the real class, a bare object (the pattern of test_formhp_central_1118), its collaborators stand-ins ---------------------------------
        monkeypatch.setattr(SC.CascadeSwapDriver, "lend_chain", lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(P2,)))
        monkeypatch.setattr(SC.CascadeSwapDriver, "_note_commit_reads", lambda self, job: None)
        monkeypatch.setattr(cf, "prefill_chain_open", lambda: self.chain_open)      # the predicate the cascade's _prefill_chain_open reads
        d = self.d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
        d.executor = SimpleNamespace(tables=w.mirror, heat=self.heat, L=self.L)
        d.settings = SimpleNamespace(hysteresis=0.0, min_gain=0.0, z=0.0, ring_slots=0)
        d.mailbox = SimpleNamespace(slots=64)
        d.store = w.store
        d.live_map = w.live
        d.holder = self.ex.holder
        d._caps = self.caps
        d.slot_bound = lambda l: int(self.ex.k)               # the 5090's rows that have pages now (the mapped prefix)
        d.seat_of_tier = {P1: 0, P2: 1}
        d.skips = {}
        d.hold = False
        d.hold_why = ""
        d.job = None
        d.state = d.IDLE
        d.disabled = None
        d.next_job = 1
        d.ticks = 0
        d.control = SimpleNamespace(send=lambda cells, fp, kind=None, job=None: self.records.append((len(cells), kind, job)))
        d._events_ok = lambda: False
        d._note_record = lambda: None
        d._commit_fence = lambda: None
        d._launch = lambda job: (setattr(d, "job", job), setattr(d, "state", d.COMMITTING))       # the switch opens at the commit entry; the COMMIT is the next boundary's
        d.room_held = lambda: self.ex.transient > 0
        self.records = []
        # the plan runs on the thread the executor chooses: record who computes (I5)
        real_compute = SC.CascadeSwapDriver._central_compute

        def compute(inp, _d=d):
            self.compute_threads.append(threading.current_thread().name)
            return real_compute(_d, inp)

        d._central_compute = compute
        # -- the KV machine's wiring (what build_for_host does) ------------------------------------------------------------------------------------------
        def hold(on):
            d.hold = bool(on)
            d.hold_why = (str(getattr(hold, "why", "") or "") or "hold") if on else ""
            hold.why = ""

        self.ex.hold = hold
        self.ex.ready = lambda: None if d.state == d.IDLE and d.job is None else f"the swap cascade is {d.state}"
        self.ex.protect = lambda: SC.CascadeSwapDriver.kv_protect(d)
        self.ex.protect_drop = lambda: SC.CascadeSwapDriver.yield_to_kv(d, protect=False)
        self.ex.lendack_drv = d                                # ROOM-WANT / the hand-back's claim: the real lendack book on the driver (build_for_host wires it the same way)
        d.room_wanted = 0.0
        ke.install(self.ex)
        # -- the executor ------------------------------------------------------------------------------------------------------------------------------------
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PLAN_THREAD", "1" if plan_thread else "0")
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_XCHG", "1" if xchg else "0")   # False = the plan chain (its cases below); True = the continuous per-layer exchange
        monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_DUTY", "1.0")
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PLAN_DUTY", "1.0")   # no duty pause between the rig's boundaries (they are milliseconds apart)
        monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_DECAY", "0")
        self.board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, lane_cap) // 8, np.int64), 2, lane_cap, create=True)
        self.rings = {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}
        self.peers = {s: LN.SeatLoader(self.board, s, {LN.RING_MARLIN: np.zeros(1 << 22, np.uint8), LN.RING_ONECAT: np.zeros(1 << 22, np.uint8)},
                                       lambda l, e, r, src, rid, _s=s: self.peer_land(_s, l, e, r)) for s in (0, 1)}
        self.peers_on = True
        self.bx = d._bufswap = BX.BufSwapHost(d, self.board, self.rings, v100_tiers=[P2], host_land=lambda l, e, r: _HostCopy(self, l, e, r))
        self.plan_thread = plan_thread

    # -- the stand-in cards ---------------------------------------------------------------------------------------------------------------------------------
    def write_host(self, l, row, e, via):
        T, SL = np.asarray(self.w.mirror.tier_of), np.asarray(self.w.mirror.slot_of)
        if row >= self.ex.k:
            self.violations.append(f"I4 {via}: the 5090 copy of expert ({l}, {e}) landed in row {row}, beyond the mapped prefix k={self.ex.k} (the KV's)")
            return
        occ = np.nonzero((T[l] == H) & (SL[l] == row))[0]
        if len(occ) and int(occ[0]) != e:
            self.violations.append(f"I2 {via}: the 5090 copy of expert ({l}, {e}) landed on the live home row {row} of expert {int(occ[0])}")
            return
        self.w.store.put_host(l, row, e)

    def peer_land(self, seat, l, e, row):
        tier = P1 if seat == 0 else P2
        T, SL = np.asarray(self.w.mirror.tier_of), np.asarray(self.w.mirror.slot_of)
        if row >= self.caps[(l, tier)]:
            self.violations.append(f"I2 peer {tier}: load of ({l}, {e}) into row {row} beyond the card's {self.caps[(l, tier)]} rows")
            return None
        occ = np.nonzero((T[l] == tier) & (SL[l] == row))[0]
        if len(occ) and int(occ[0]) != e:
            self.violations.append(f"I2 peer {tier}: load of ({l}, {e}) landed on the live home row {row} of expert {int(occ[0])}")
            return None
        self.peer_rows[(tier, l, row)] = e
        return None

    # -- one scheduler boundary -------------------------------------------------------------------------------------------------------------------------
    def pump(self):
        """The devices' side of the boundary: due 5090 copies land, the partner loaders answer their lanes (latency in boundaries)."""
        self.now += 1
        for c in list(self.copies):
            if not c.done and c.due <= self.now:
                c.land()
        if self.peers_on and self.now % max(1, self.peer_latency) == 0:
            for p in self.peers.values():
                p.poll()

    def commit(self):
        """The previous boundary's switch job commits NOW (the real flip: tables, live map, one record), the way ``_advance`` runs a COMMITTING job."""
        d = self.d
        job = d.job
        if job is None:
            return
        n0 = len(self.records)
        SC.CascadeSwapDriver._flip_local_and_send(d, job)
        for l, e, st_, sa, dt, da in job.moves:       # _commit_flip_after's holder claims: the vacated CPU row keeps the bytes
            if int(st_) == C and int(sa) >= 0:
                self.ex.holder.setdefault(int(l), {})[int(sa)] = int(e)
        for l, e, st_, sa, dt, da in job.moves:
            if int(dt) == C and int(da) >= 0:
                self.ex.holder.setdefault(int(l), {})[int(da)] = int(e)
        d.job = None
        d.state = d.IDLE
        if len(self.records) - n0 != 1:                               # I8
            self.violations.append(f"I8 a switch sent {len(self.records) - n0} records")
        self.flips += 1

    def kv_tick(self):
        """The tail of ``formhp_kv_elastic.scheduler_tick`` that every iteration runs before the cascade's boundary: the hold is released (a grow refused at this tick holds it
        again), a finished map-up commits, the fill's land, the owed free slots are filled."""
        ex = self.ex
        ex.hold(False)
        if callable(getattr(ex, "mapup_finish", None)):
            ex.mapup_finish()
        ex.land()
        ex.fill_free()
        if getattr(ex, "_handback", None) is not None:      # the scheduler's handback_tick (round_tick, the gate) closes a finished record at every iteration
            ex.handback_check()

    def boundary(self):
        d = self.d
        self.pump()
        self.kv_tick()
        n_sw, n_lh = BX.STATS["switched_groups"], BX.STATS["loads_host"]
        if d.job is not None and self.commit_lag > 0 and self._job_age < self.commit_lag:
            # the RUN has not reached its pause yet: the round's tick runs the executor's in-flight boundary only (what _advance does for a bufswap job in a RUN)
            self._job_age += 1
            d.ticks += 1
            job_before = d.job
            SC.CascadeSwapDriver._bufswap_inflight_tick(d)
        else:
            self._job_age = 0
            self.commit()
            d.ticks += 1
            job_before = d.job
            SC.CascadeSwapDriver._advance(d)
        in_pf = self.chain_open and not getattr(d, "_run_tick", False)
        if in_pf and d.job is not None and d.job is not job_before:     # I6: what may be SWITCHED (launched) inside an open prefill chain -- only CPU -> partner fills, and only with the switch
            for m in d.job.moves:
                if not (self.bx.prefill_fill_switch and int(m[2]) == C and int(m[4]) in (P1, P2)):
                    self.violations.append(f"I6 a switch carrying {tuple(m)} was launched while a prefill chain was open")
        if self.plan_thread:
            for _ in range(2000):                                        # a deterministic wait for the plan thread (its result is taken at the next tick)
                if not self.bx._plan_busy:
                    break
                time.sleep(0.001)
        if in_pf:                                                        # I6 (a round of the decode RUN is decode, whatever the chain flag says)
            if BX.STATS["switched_groups"] != n_sw and not self.bx.prefill_fill_switch:
                self.violations.append("I6 a group switched while a prefill chain was open")
            if BX.STATS["loads_host"] != n_lh and not self.bx.host_loads_in_prefill:
                self.violations.append("I6 a 5090 load was issued while a prefill chain was open")
        self.check()

    def run(self, n):
        for _ in range(n):
            self.boundary()

    def settle(self, limit=400):
        """Boundaries until nothing is in flight and the executor planned nothing new (the tables stand still) -- the Soll is reached."""
        quiet = 0
        for i in range(limit):
            before = (np.asarray(self.w.mirror.tier_of).copy(), np.asarray(self.w.mirror.slot_of).copy())
            self.boundary()
            same = (np.array_equal(before[0], self.w.mirror.tier_of) and np.array_equal(before[1], self.w.mirror.slot_of) and not self.bx.flights
                    and not self.bx.switched and self.d.job is None)
            quiet = quiet + 1 if same else 0
            if quiet >= 6:
                return i
        raise AssertionError(f"not settled after {limit} boundaries: flights={len(self.bx.flights)} switched={len(self.bx.switched)} job={self.d.job} stats={BX.STATS}")

    # -- the invariants -----------------------------------------------------------------------------------------------------------------------------------
    def check(self):
        assert not self.violations, "; ".join(self.violations)
        bx = self.bx
        seen = {}
        for f in list(bx.flights) + list(bx.switched):                        # I1
            for tr, l, r in f.rows:
                assert (tr, l, r) not in seen, f"I1 row {(tr, l, r)} targeted by group {seen[(tr, l, r)]} and {f.gid}"
                seen[(tr, l, r)] = f.gid
        T, SL, CR = (np.asarray(x) for x in (self.w.mirror.tier_of, self.w.mirror.slot_of, self.w.mirror.cpu_row))
        assert np.array_equal(T, self.w.live.tier_of.numpy()) and np.array_equal(SL, self.w.live.slot_of.numpy()), "the mirror and the live map differ"
        live = set()
        for f in bx.flights:                                                   # I2: a load's destination is no live home (a switched group's old home may be reused only after its commit)
            for tr, l, r in f.rows:
                if tr == H:
                    assert not ((T[l] == H) & (SL[l] == r)).any(), f"I2 group {f.gid} loads 5090 row {r} of layer {l}, a live home"
                else:
                    assert not ((T[l] == tr) & (SL[l] == r)).any(), f"I2 group {f.gid} loads card {tr} row {r} of layer {l}, a live home"
        for l in range(self.L):                                                # I3
            for e in range(self.E):
                t = int(T[l, e])
                if t == H:
                    s = int(SL[l, e])
                    assert 0 <= s < self.ex.k, f"I3 expert ({l}, {e}) is on 5090 row {s} beyond k={self.ex.k}"
                    assert float(self.w.store.host.blocks[l].w13[s, 0]) == 1000 * l + e, f"I3 5090 row {s} of layer {l} does not hold expert {e}"
                elif t == C:
                    r = int(CR[l, e])
                    assert self.w.store.cpu[l][r].v == float(e), f"I3 CPU row {r} of layer {l} does not hold expert {e}"
                elif t in (P1, P2):
                    assert self.peer_rows.get((t, l, int(SL[l, e]))) == e, f"I3 card {t} row {int(SL[l, e])} of layer {l} does not hold expert {e}"
                    live.add((t, l, int(SL[l, e])))
                else:
                    raise AssertionError(f"I3 expert ({l}, {e}) on tier {t}")

    def finish(self):
        """I5 / I7 at the end: where the plan ran; every lane load answered, every ring slot released, nothing in flight."""
        if self.bx.xchg:
            assert not self.compute_threads, "the continuous exchange computed a Soll plan"
        elif self.plan_thread:
            assert self.compute_threads and all(n == PLAN_THREAD for n in self.compute_threads), f"I5 the plan ran on {set(self.compute_threads)}"
        else:
            assert all(n == threading.current_thread().name for n in self.compute_threads)
        for s in (0, 1):
            for _ in range(8):
                self.peers[s].poll()
        assert self.board.free_slots(0) == self.board.free_slots(1) and not self.bx.flights, "I7 a lane slot is still posted / a group is in flight"
        pend = [h for r in self.rings.values() for h in r.unanswered()]
        assert not pend, f"I7 {len(pend)} ring slot(s) stay held: their load was never answered"


def _by_heat_target(rig):
    """The Soll the executor must reach, computed independently: per layer the hottest experts fill the 5090's usable rows, the next the 3080 stage, the rest the V100 (the
    buffer row of each card stays free). Returned as {(l, e): tier}."""
    out = {}
    k = int(rig.ex.k)
    caps = {H: max(0, k - 1), P1: 4, P2: 4}
    for l in range(rig.L):
        order = [int(e) for e in np.argsort(-rig.heat[l], kind="stable")]
        for e in order:
            for t in (H, P1, P2):
                if sum(1 for v in [x for (ll, x), tt in out.items() if ll == l and tt == t]) < caps[t]:
                    out[(l, e)] = t
                    break
            else:
                out[(l, e)] = C
    return out


@pytest.fixture(autouse=True)
def _reset():
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in list(BX.STATS):
        BX.STATS[k] = 0.0 if isinstance(BX.STATS[k], float) else (0 if isinstance(BX.STATS[k], int) else BX.STATS[k])
    yield
    ke.install(None)


@pytest.mark.parametrize("plan_thread", [False, True])
def test_steady_decode_reaches_the_soll_through_the_real_driver(monkeypatch, plan_thread):
    """The base case: the executor + the driver's real flip + the KV machine's wiring, no KV event yet. The tables reach the heat's Soll; the invariants hold at every boundary."""
    rig = Rig(monkeypatch, plan_thread=plan_thread)
    rig.settle()
    assert rig.flips > 0 and BX.STATS["switched_groups"] > 0 and not rig.bx.flights
    want = _by_heat_target(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    got = {(l, e): int(T[l, e]) for l in range(rig.L) for e in range(rig.E)}
    on_host = {k for k, t in want.items() if t == H}
    assert {k for k, t in got.items() if t == H} == on_host, "the 5090 holds the hottest experts of each layer"
    rig.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------------------------
# the D-Log sequence
# ---------------------------------------------------------------------------------------------------------------------------------------------------------
def _grow_to(rig, k_to, tries=40):
    """A KV growth step to ``k_to`` host slots per layer (the world: 1 byte per 10 tokens, 200 B per slot of 2 layers). A refusal (the cascade not idle / a copy open) is retried at
    the next boundary, as the scheduler's KV tick does; -> the boundaries it took."""
    tokens = 1000 + 2000 * (6 - k_to)
    for i in range(tries):
        try:
            rig.ex.grow(tokens)
            return i
        except ke.ElasticRefused:
            rig.boundary()
    raise AssertionError(f"the KV growth to k={k_to} was refused {tries} times: {rig.bx.line()} hold={rig.d.hold}/{rig.d.hold_why} state={rig.d.state}")


def _set_transient(rig, nbytes, tries=40):
    """The chunk room's lend / return (``set_transient``): a refusal because the cascade is committing or holds a copy is retried at the next boundary, as the scheduler's KV tick does
    (the room is wanted again every tick); the room that never goes through is a stall (the ADMISSION-WEDGE class), named here. -> the boundaries it waited."""
    for i in range(tries):
        try:
            rig.ex.set_transient(nbytes)
            return i
        except ke.ElasticRefused:
            rig.boundary()
    raise AssertionError(f"the room change to {nbytes} B was refused {tries} times: {rig.bx.line()} hold={rig.d.hold}/{rig.d.hold_why} state={rig.d.state}")


def _until_host_group_in_flight(rig, limit=60):
    for i in range(limit):
        if any(tr == H for f in rig.bx.flights for tr, _l, _r in f.rows):
            return i
        rig.boundary()
    raise AssertionError(f"no group with a 5090 row was ever in flight: {rig.bx.line()}")


@pytest.mark.parametrize("plan_thread", [False, True])
def test_a_kv_growth_step_while_5090_groups_are_in_flight_loses_no_row(monkeypatch, plan_thread):
    """D-Log (grow slots 124 -> 121 while the executor runs): a heat shift puts groups with 5090 rows in flight (slow copies), the KV machine takes the tail row. The
    group that owns a row the KV needs goes AFTER its copy finished (yield_host), no copy lands in the KV's row, the others switch, the tables reach the Soll at the new k."""
    rig = Rig(monkeypatch, plan_thread=plan_thread, host_latency=6)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0                                   # two V100 experts turn hot: the Soll sends them to the 5090 and the two coldest 5090 experts out
    _until_host_group_in_flight(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    owned = {(l, r) for f in rig.bx.flights for tr, l, r in f.rows if tr == H}
    # the premise (the conflict that matters): the layer's ONLY free 5090 row is a group's destination, and the growth step has an expert in the tail it must move into a hole
    assert owned and all(int((T[l] == H).sum()) == rig.ex.k - 1 for l, _r in owned), f"no group owns a layer's only free 5090 row: {owned}"
    y0 = BX.STATS.get("host_yielded", 0)
    _grow_to(rig, 5)
    assert rig.ex.k == 5
    rig.check()
    assert BX.STATS.get("host_yielded", 0) > y0, "the group that owned the KV's row was not yielded"
    rig.settle()
    want = _by_heat_target(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    assert {k for k, t in want.items() if t == H} == {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == H}
    rig.finish()


def test_a_kv_growth_step_does_not_take_a_row_the_exchange_could_not_give_back(monkeypatch):
    """The same step, and the exchange fails to give the row back. Its copy is still on the way: whoever had the row by then would be overwritten. The growth is refused before anything is touched, and
    goes through once the exchange can."""
    rig = Rig(monkeypatch, plan_thread=False, host_latency=6)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    _until_host_group_in_flight(rig)
    tables = [np.array(x) for x in (rig.w.mirror.tier_of, rig.w.mirror.slot_of, rig.w.mirror.cpu_row)]
    refused = ""
    with monkeypatch.context() as m:
        m.setattr(rig.bx, "yield_host", lambda why="": (_ for _ in ()).throw(RuntimeError("CUDA error: launch failure")))
        try:
            rig.ex.grow(3000)
        except ke.ElasticRefused as exc:
            refused = str(exc)
        for c in list(rig.copies):
            c.land()                                            # what was on its way
    rig.check()
    assert "could not give its rows" in refused and rig.ex.k == 6
    assert all(np.array_equal(a, b) for a, b in zip(tables, (rig.w.mirror.tier_of, rig.w.mirror.slot_of, rig.w.mirror.cpu_row)))
    _grow_to(rig, 5)
    rig.check()
    rig.settle()
    rig.finish()


def test_a_copy_whose_state_the_card_does_not_tell_keeps_its_row_from_the_kv():
    """A copy ahead reads an expert out of his row of the 5090 (formhp_ahead_copies): the row is the K/V's when he has been read. If nobody can say so, he is being read."""
    class Trip:
        def at_5090(self):
            raise RuntimeError("CUDA error")

    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.job, d.state = None, d.IDLE
    ahead = SimpleNamespace(p2p_down=True, loads=[SimpleNamespace(kind="host", event=Trip())], moves=[(1, 7, H, 3, P2, 9)], rows=[(P2, 1, 9)])
    group = SimpleNamespace(p2p_down=False, loads=[], moves=[(0, 4, P1, 2, H, 5)], rows=[(H, 0, 5)])
    d._bufswap = SimpleNamespace(flights=[group], _ahead=SimpleNamespace(loading=[ahead]))
    got = SC.CascadeSwapDriver.kv_protect(d)
    assert 7 in got[1][0] and got[0][:2] == (frozenset({4}), frozenset({5}))


@pytest.mark.parametrize("plan_thread", [False, True])
def test_prefill_room_two_stage_hand_back_then_decode(monkeypatch, plan_thread):
    """D-Log: the prefill lends ~55 % of the 5090's slots (here k 6 -> 3), the chain is open (peer groups load, NOTHING switches, no 5090 load), the hand-back
    returns in two stages (k 3 -> 5 -> 6) with the cascade held while a fill runs, then the decode goes on and the tables reach the Soll."""
    rig = Rig(monkeypatch, plan_thread=plan_thread)
    rig.settle()
    rig.heat[:, 6] = 3.5                                    # a V100 expert turns warm (-> 3080 stage) and a 3080 expert cold (-> V100): peer-only groups, planned in the prefill
    rig.heat[:, 3] = 0.1
    rig.chain_open = True                                   # the prefill begins ...
    _set_transient(rig, 600)                                # ... its room: 3 rows per layer
    assert rig.ex.k == 3
    rig.check()
    lp0 = BX.STATS["loads_peer"]
    rig.run(24)
    assert BX.STATS["loads_peer"] > lp0, "the peer groups were not preloaded in the prefill (the plan: 'vorladen auf 3080 / V100 im Prefill')"
    # (inside the chain only pure CPU -> partner fills may switch -- the rig's I6 check names anything else; the 5090 and exchanges wait for the chain's end)
    # prefill-done: the chain closes, the hand-back returns the room in two stages
    rig.chain_open = False
    rig.ex.handback_start("prefill-done")
    rig.ex.handback_mark_end()
    _set_transient(rig, 200)                                # stage 1: 2 of the 3 lent rows per layer come back
    assert rig.ex.k == 5
    rig.run(6)
    _set_transient(rig, 0)                                  # stage 2: the rest
    assert rig.ex.k == 6
    rig.settle()
    rig.ex.handback_check()
    want = _by_heat_target(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    assert {k for k, t in want.items() if t == H} == {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == H}
    assert rig.bx.switched == [] and rig.d.job is None
    rig.finish()


@pytest.mark.parametrize("plan_thread", [False, True])
def test_the_whole_sequence_steady_shift_growth_prefill_handback_steady(monkeypatch, plan_thread):
    """The D-Log's order in one run: steady -> heat shift -> KV growth step with groups in flight -> prefill room with the chain open -> hand-back -> steady again, the
    invariants at every boundary, and at the end every lane load answered, no ring slot held, the plan on the plan thread."""
    rig = Rig(monkeypatch, plan_thread=plan_thread, host_latency=4)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    _until_host_group_in_flight(rig)
    _grow_to(rig, 5)
    rig.run(12)
    rig.heat[:, 6] = 3.5
    rig.heat[:, 3] = 0.1
    rig.chain_open = True
    _set_transient(rig, 400)                                # k 5 -> 3 (2 more rows per layer)
    assert rig.ex.k == 3
    rig.run(20)
    rig.chain_open = False
    rig.ex.handback_start("prefill-done")
    rig.ex.handback_mark_end()
    _set_transient(rig, 0)
    rig.settle()
    rig.ex.handback_check()
    assert rig.ex.k == 5 and rig.d.job is None and not rig.bx.flights and not rig.bx.switched
    rig.heat[:, 0] = 0.2                                    # steady again: the hot expert 0 cools, the Soll moves it out
    rig.settle()
    want = _by_heat_target(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    assert {k for k, t in want.items() if t == H} == {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == H}
    rig.finish()


@pytest.mark.parametrize("plan_thread", [False, True])
def test_an_open_prefill_chain_without_a_room_plans_peer_groups_only_and_switches_nothing(monkeypatch, plan_thread):
    """P2B78 (SIGSEGV in land_records of a 5090 load issued inside a prefill forward): a chain is open but NO room is lent (the 5090 is in the plan), 5090-bound moves AND
    peer-only moves are pending. The 5090 streams in the prefill, nothing is loaded onto it; preloading the partners IS the plan; nothing switches. At the
    chain's end the held-back 5090 groups are planned and the tables reach the Soll."""
    rig = Rig(monkeypatch, plan_thread=plan_thread)
    rig.settle()
    rig.heat[:, 7] = 20.0                                   # a V100 expert turns hot: a 5090-bound move
    rig.heat[:, 6] = 3.5                                    # peer-only moves (V100 -> 3080 stage and back)
    rig.heat[:, 3] = 0.1
    rig.chain_open = True
    lp0, lh0, sk0, f0 = BX.STATS["loads_peer"], BX.STATS["loads_host"], BX.STATS.get("prefill_host_skipped", 0), rig.flips
    rig.run(30)
    assert BX.STATS["loads_host"] == lh0, "a 5090 load was issued inside the prefill"
    assert BX.STATS.get("prefill_host_skipped", 0) > sk0, "the premise: 5090-bound groups were planned and held back"
    assert BX.STATS["loads_peer"] > lp0, "the partners were not preloaded in the prefill"
    assert rig.flips == f0, "a switch committed while the chain was open"
    rig.chain_open = False
    rig.settle()
    want = _by_heat_target(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    assert {k for k, t in want.items() if t == H} == {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == H}
    rig.finish()


@pytest.mark.parametrize("plan_thread", [False, True])
def test_a_tiny_lane_board_reuses_its_slots_and_loses_no_answer(monkeypatch, plan_thread):
    """The lane board holds 6 loads per seat (the real one 128): under repeated heat shifts every slot is reused several times (P2B72-class: an answer lost when its slot was
    reused -- the host archive keeps it). Every group still leaves (switched or dropped by name), no group waits for ever, no ring slot stays held, the Soll is reached."""
    rig = Rig(monkeypatch, plan_thread=plan_thread, lane_cap=6, peer_latency=3)
    rig.settle()
    for i in range(6):
        hot, cold = (7, 6) if i % 2 == 0 else (6, 7)
        rig.heat[:, hot] = 12.0
        rig.heat[:, cold] = 0.0
        rig.heat[:, 3] = 6.0 if i % 2 == 0 else 0.1
        rig.settle()
    assert rig.board.head(0) + rig.board.head(1) > 2 * 6, "the premise: the lane slots were reused"
    want = _by_heat_target(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    assert {k for k, t in want.items() if t == H} == {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == H}
    rig.finish()


def test_the_executor_names_why_its_switch_is_held_and_stops_when_the_hand_back_closes(monkeypatch):
    """7.2: the FORMHP-BUFSWAP line carries ``switch_held_<why>`` (P2B79: switch_held 68 % of the ticks and the cause had to be inferred from the code). While a hand-back's
    channel claim stands the groups that are ready are held and counted as ``lendack_handback``; when its record closes the claim ends and they switch."""
    rig = Rig(monkeypatch, plan_thread=False)
    rig.settle()
    rig.heat[:, 6] = 3.5
    rig.heat[:, 3] = 0.1                                    # peer-only groups
    rig.chain_open = True
    _set_transient(rig, 600)
    rig.run(10)                                             # loads go, nothing switches while the chain is open
    rig.chain_open = False
    rig.ex.handback_start("prefill-done")                   # the hand-back's claim stands; its record stays open while 3 rows per layer are still lent
    key = "switch_held_lendack_handback"
    n0, f0 = BX.STATS.get(key, 0), rig.flips
    # (step 9: an IDLE hand-back claim no longer holds the executor; here the hand-back has its land in flight -- the claim holds and is named)
    monkeypatch.setattr(SC.CascadeSwapDriver, "_handback_claim_idle", lambda self, wants=None: False)
    rig.run(8)
    assert BX.STATS.get(key, 0) > n0, "the held switch was not named"
    assert rig.flips == f0, "a switch went out under the hand-back's claim"
    monkeypatch.undo()                                       # the land is done: the rig's own patches are re-applied below
    monkeypatch.setattr(SC.CascadeSwapDriver, "lend_chain", lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(P2,)))
    monkeypatch.setattr(SC.CascadeSwapDriver, "_note_commit_reads", lambda self, job: None)
    monkeypatch.setattr(cf, "prefill_chain_open", lambda: rig.chain_open)
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PLAN_THREAD", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PLAN_DUTY", "1.0")
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_DECAY", "0")
    rig.ex.handback_mark_end()
    _set_transient(rig, 0)
    rig.settle()
    n1 = BX.STATS.get(key, 0)
    rig.run(5)
    assert BX.STATS.get(key, 0) == n1 and rig.d.room_wanted == 0.0, "the claim outlived the closed record"
    assert rig.flips > f0
    rig.finish()


@pytest.mark.parametrize("plan_thread", [False, True])
def test_a_take_stops_at_its_time_budget_and_the_rest_of_the_plan_goes_on_at_the_next_boundary(monkeypatch, plan_thread):
    """P2B79: 91 of 319 LOOP-ITER-SLOW stacks sat in the executor's ``_take`` (p50 322 ms, p90 2 s -- the freshness check rebuilt the books of every flight for every group,
    on the scheduler thread). A take now launches at least one group and stops at ``take_budget_s``; the rest of the plan continues at the next boundary against that day's tables.
    Here the budget is exhausted by the first group of each take: every plan is taken in several steps, the invariants hold at every boundary, the Soll is reached, and no
    group is launched twice (the rows of a group in flight are never targeted again)."""
    rig = Rig(monkeypatch, plan_thread=plan_thread)
    rig.bx.take_budget_s = 1e-12
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    rig.heat[:, 6] = 3.5
    rig.heat[:, 3] = 0.1
    s0 = BX.STATS.get("take_budget_stops", 0)
    rig.settle()
    assert BX.STATS.get("take_budget_stops", 0) > s0, "no take was ever stopped by its budget (the premise: a plan with several groups)"
    want = _by_heat_target(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    assert {k for k, t in want.items() if t == H} == {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == H}
    rig.finish()


def test_the_unbounded_take_launches_the_whole_plan_at_once(monkeypatch):
    """``FLLIPER_FORMHP_BUFSWAP_TAKE_MS=0`` = the old form: the whole plan in one take (no stop, no leftover)."""
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_TAKE_MS", "0")
    rig = Rig(monkeypatch, plan_thread=False)
    assert rig.bx.take_budget_s == 0.0
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    s0 = BX.STATS.get("take_budget_stops", 0)
    rig.settle()
    assert BX.STATS.get("take_budget_stops", 0) == s0
    rig.finish()


@pytest.mark.parametrize("plan_thread", [False, True])
def test_cpu_experts_beside_a_reserved_5090_row_go_to_a_partner_with_a_free_place_and_the_soll_is_still_reached(monkeypatch, plan_thread):
    """7.2 'CPU zuerst': at the start the CPU holds 4 experts per layer but the 5090 has ONE unoccupied row (its buffer): the second hot CPU expert of a layer finds its Soll card
    without a row. Slow 5090 copies keep that row reserved; the fallback sends the blocked CPU expert to the V100 (a free place) NOW; the Soll (5090) still stands at the end."""
    rig = Rig(monkeypatch, plan_thread=plan_thread, host_latency=8)
    f0 = BX.STATS.get("cpu_fallback_groups", 0) + BX.STATS.get("cpu_first_loads", 0)
    rig.settle()
    assert BX.STATS.get("cpu_fallback_groups", 0) + BX.STATS.get("cpu_first_loads", 0) > f0, "the premise: a CPU expert beside a reserved 5090 row was sent to a partner card"
    want = _by_heat_target(rig)
    T = np.asarray(rig.w.mirror.tier_of)
    assert {k for k, t in want.items() if t == H} == {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == H}
    assert not (T == C).any(), "CPU experts remained although every card had room"
    rig.finish()


def test_the_cpu_fallback_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_CPU_FALLBACK", "0")
    rig = Rig(monkeypatch, plan_thread=False, host_latency=8)
    assert rig.bx.cpu_fallback is False
    f0 = BX.STATS.get("cpu_fallback_groups", 0)
    rig.settle()
    assert BX.STATS.get("cpu_fallback_groups", 0) == f0
    rig.finish()


def test_a_waiting_plan_never_loads_into_a_5090_row_the_kv_took_meanwhile(monkeypatch):
    """P2B82 (262274757e): SIGSEGV in ``land_records`` (``copy_`` into row ``a`` of the 5090 block) <- ``host_land`` <- ``_launch`` <- ``_take`` <- ``_advance`` in the idle tick, the
    first 5090 load of that boot. A plan waits between its computation (the plan thread / the rest of a take stopped by its budget) and its launch; the KV machine takes the tail rows in
    between (a lend / a growth step) -- a load into such a row writes into memory that is no longer mapped. ``_fresh`` must refuse a destination row at / above the card's CURRENT mapped
    rows (the bound the switch checks, ``_still_valid``). Here the finished plan has a 5090 group into the layer's free row (5), the KV takes the tail (k 6 -> 5), the plan is launched."""
    rig = Rig(monkeypatch, plan_thread=True, host_latency=3)  # the start state: the layers' only free 5090 row is the tail row 5 (hot CPU experts 9 / 10 want the 5090)
    inp = dict(rig.d._central_inputs())
    inp["soll_only"] = True
    done = rig.bx._compute(inp, rig.bx.busy(), rig.bx.reserved())
    rig.compute_threads.pop()                                  # (the harness computed this one by hand: it is no scheduler-thread plan, I5 is about the executor's own)
    rows = {(m.layer, m.dst_row) for g in done["batch"].groups for m in g.moves if done["tiers"][m.dst_card] == H}
    assert rows and max(r for _l, r in rows) >= 5, f"the premise: a planned 5090 destination in the tail (row 5): {rows}"
    _grow_to(rig, 5)                                           # the KV takes row 5 away (no flight holds it: the plan only waits)
    assert rig.ex.k == 5
    rig.bx._plan_res = done                                    # the waiting plan is taken at the next boundary
    n0 = BX.STATS["loads_host"]
    rig.run(12)
    assert not rig.violations, rig.violations
    assert all(r < 5 for f in rig.bx.flights for tr, _l, r in f.rows if tr == H)
    rig.settle()
    rig.finish()


def test_the_executor_names_its_own_view_of_the_cpu_experts(monkeypatch):
    """7.2 diagnosis: the FORMHP-BUFSWAP line carries the executor's OWN numbers (the display's K - ist hides per-layer capacity, the KV-AHEAD reserve and NACK rows): CPU experts now,
    the Soll's CPU experts, CPU experts that sit in a layer where a partner card has a free place, ahead and unusable rows."""
    rig = Rig(monkeypatch, plan_thread=False)
    rig.boundary()
    assert BX.STATS["cpu_now"] == 4 * rig.L, "the start state holds 4 experts per layer on the CPU"
    for k in ("soll_cpu", "cpu_stuck_layers", "cpu_stuck_experts", "cpu_stuck_free_rows", "ahead_rows", "unusable_rows"):
        assert k in BX.STATS, k
    rig.settle()
    rig.finish()


def test_the_prefill_fill_switch_default_on_only_cpu_to_partner_fills_switch_inside_an_open_prefill_chain(monkeypatch):
    """7.2 (switch FLLIPER_FORMHP_BUFSWAP_PREFILL_FILL_SWITCH, default ON: a pure fill may switch in the prefill, rule 12.11. is about the
    heat exchange): P2B84 under 8 agent sessions: the prefill chain was open in 79-94 % of the ticks, 0 switches in two minutes with 3220 groups ready and 249 experts on the CPU beside 2799
    free partner rows. A group whose moves are ALL CPU -> a partner's free row is committed inside the chain (the rig's I6 check names anything else); an exchange or a 5090 leg still waits for
    the chain's end."""
    monkeypatch.delenv("FLLIPER_FORMHP_BUFSWAP_PREFILL_FILL_SWITCH", raising=False)
    rig = Rig(monkeypatch, plan_thread=False)
    assert rig.bx.prefill_fill_switch is True
    rig.heat[:, 7] = 20.0                                       # a 5090-bound exchange is wanted too: it must wait for the chain's end
    rig.chain_open = True
    f0, h0 = rig.flips, BX.STATS.get("prefill_fill_switches", 0)
    T0 = np.asarray(rig.w.mirror.tier_of).copy()
    rig.run(40)
    assert rig.flips > f0 and BX.STATS.get("prefill_fill_switches", 0) > h0, "no CPU -> partner fill was switched inside the open chain"
    T1 = np.asarray(rig.w.mirror.tier_of)
    assert ((T0 == H) == (T1 == H)).all(), "the 5090's experts changed inside the chain"
    assert (T1 == C).sum() < (T0 == C).sum(), "CPU experts remain although fills were switched"
    rig.chain_open = False
    rig.settle()
    rig.finish()


def test_with_the_switch_off_nothing_switches_inside_an_open_prefill_chain(monkeypatch):
    """FLLIPER_FORMHP_BUFSWAP_PREFILL_FILL_SWITCH=0 = the old form (rule 12.11. for everything): the chain open = no switch of any kind."""
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PREFILL_FILL_SWITCH", "0")
    rig = Rig(monkeypatch, plan_thread=False)
    assert rig.bx.prefill_fill_switch is False
    rig.chain_open = True
    f0 = rig.flips
    rig.run(40)
    assert rig.flips == f0
    rig.chain_open = False
    rig.settle()
    rig.finish()


def test_72_cpu_first_every_cpu_expert_takes_a_free_partner_home_at_once_without_any_plan(monkeypatch):
    """7.2: with the Soll plan switched off entirely, every boundary still sends
    every CPU expert that has a spare home on a partner card there (fastest card first) and switches it as a pure fill: the CPU tier is empty after a few boundaries; the 5090 is never
    a destination of this path."""
    rig = Rig(monkeypatch, plan_thread=False)
    monkeypatch.setattr(rig.bx, "plan", lambda *a, **k: 0)        # no Soll, no chain, no plan thread
    T0 = np.asarray(rig.w.mirror.tier_of).copy()
    assert (T0 == C).sum() == 4 * rig.L
    rig.run(12)
    T1 = np.asarray(rig.w.mirror.tier_of)
    assert (T1 == C).sum() == 0, "CPU experts remained beside free partner homes"
    assert ((T0 == H) == (T1 == H)).all(), "the 5090 changed"
    assert BX.STATS.get("cpu_first_loads", 0) >= 4 * rig.L and BX.STATS["loads_host"] == 0
    rig.finish()


def test_72_cpu_first_also_inside_an_open_prefill_chain_with_the_room_lent(monkeypatch):
    """The room is lent (3 rows per layer leave the 5090: its victims go to the CPU tier) and the prefill chain is open -- the victims take the partners' spare homes meanwhile and are
    switched as pure fills inside the chain -- EXCEPT the victims that fit back on the 5090 after the hand-back:
    here both victims of a layer fit back, so they stay and the hand-back
    returns them; the 4 other CPU experts of the layer take partner homes inside the chain."""
    rig = Rig(monkeypatch, plan_thread=False)
    monkeypatch.setattr(rig.bx, "plan", lambda *a, **k: 0)
    rig.chain_open = True
    _set_transient(rig, 600)
    assert rig.ex.k == 3
    assert (np.asarray(rig.w.mirror.tier_of) == C).sum() == 6 * rig.L
    victims = {(int(l), int(e)) for l, d in rig.ex.lent.items() for e in d}
    assert len(victims) == 2 * rig.L
    rig.run(20)
    T1 = np.asarray(rig.w.mirror.tier_of)
    on_cpu = {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T1[l, e]) == C}
    assert on_cpu == victims, f"on the CPU inside the lent room: {sorted(on_cpu)}; expected exactly the victims that return {sorted(victims)}"
    assert rig.flips > 0 and BX.STATS.get("prefill_fill_switches", 0) > 0
    rig.chain_open = False
    rig.ex.handback_start("prefill-done")
    rig.ex.handback_mark_end()
    _set_transient(rig, 0)
    rig.run(20)
    assert (np.asarray(rig.w.mirror.tier_of) == C).sum() == 0, "after the return every expert has a home on a card"
    rig.finish()


@pytest.mark.parametrize("plan_thread", [False, True])
def test_72_5090_groups_planned_in_the_prefill_are_kept_and_go_out_at_the_first_decode_boundary(monkeypatch, plan_thread):
    """7.2 step 9 (P2B86: 17525 groups with a 5090 leg planned inside the prefill and thrown away in 2.5 min -- the way UP only ever started with a new Soll in the short decode
    pieces): the prefill-time plan's 5090 groups are kept; at the first boundary without a chain they are launched at once, checked against that boundary's tables."""
    rig = Rig(monkeypatch, plan_thread=plan_thread)
    rig.settle()
    rig.heat[:, 7] = 20.0                                       # a V100 expert turns hot: an exchange with a 5090 leg
    rig.chain_open = True
    lh0 = BX.STATS["loads_host"]
    rig.run(12)
    assert BX.STATS["loads_host"] == lh0 and rig.bx._held_host, "the premise: a 5090 group was planned inside the chain and held back"
    h0 = BX.STATS.get("held_launched", 0)
    monkeypatch.setattr(rig.bx, "plan", lambda *a, **k: 0)       # no new Soll: only the held groups may bring the hot expert up
    rig.chain_open = False
    rig.run(12)
    assert BX.STATS.get("held_launched", 0) > h0 and BX.STATS["loads_host"] > lh0
    T = np.asarray(rig.w.mirror.tier_of)
    assert all(int(T[l, 7]) == H for l in range(rig.L)), "the hot expert did not reach the 5090 from the held plan"
    rig.finish()


def test_72_an_idle_hand_back_claim_does_not_hold_the_executors_switch(monkeypatch):
    """7.2 step 9 (P2B86: switch_held_lendack_handback 1609 of 3801 boundaries): the hand-back's channel claim protects its own land record; with no fill job, no map-up and no
    land post in flight it protects nothing -- the executor's flip goes. With a fill job in flight the claim holds as before."""
    from flliper.srt import formhp_lendack as LA

    rig = Rig(monkeypatch, plan_thread=False)
    rig.settle()
    LA.want(rig.d, who="handback")
    assert rig.ex._fill_job is None
    assert SC.CascadeSwapDriver.bufswap_hold_why(rig.d) is None, "an idle hand-back claim held the switch"
    rig.ex._fill_job = {"stand-in": True}
    assert SC.CascadeSwapDriver.bufswap_hold_why(rig.d) == "lendack_handback"
    rig.ex._fill_job = None
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_CLAIM_IDLE_FREE", "0")
    assert SC.CascadeSwapDriver.bufswap_hold_why(rig.d) == "lendack_handback"
    LA.next_decision(rig.d, who="handback")


# ---------------------------------------------------------------------------------------------------------------------------------------------------------
# 7.2 step 10: the continuous per-layer exchange (replaces the plan chain)
# ---------------------------------------------------------------------------------------------------------------------------------------------------------
def _on_host(rig):
    T = np.asarray(rig.w.mirror.tier_of)
    return {(l, e) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == H}


def test_xchg_steady_and_a_heat_shift_reach_the_heat_order_without_any_soll_plan(monkeypatch):
    """The continuous per-layer exchange: from the start state the 5090 ends up with the hottest experts of each layer; when V100 experts turn hot they come up by exchanges with the
    5090's coldest (two loads, one flip, the old rows are the new buffers); no Soll plan is ever computed; the invariants hold at every boundary."""
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    want = _by_heat_target(rig)
    assert _on_host(rig) == {k for k, t in want.items() if t == H}
    assert not (np.asarray(rig.w.mirror.tier_of) == C).any()
    x0 = BX.STATS.get("xchg_launched", 0)
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    rig.settle()
    want = _by_heat_target(rig)
    assert _on_host(rig) == {k for k, t in want.items() if t == H}, "the hot V100 experts did not reach the 5090 by exchanges"
    assert BX.STATS.get("xchg_launched", 0) > x0 and BX.STATS.get("plans", 0) == 0
    rig.finish()


def test_xchg_nothing_touches_the_5090_inside_a_prefill_chain_and_it_resumes_at_once_after(monkeypatch):
    """The heat exchange only in the decode, never a 5090 load in the prefill. A hot expert waits below the 5090 while the chain is open (no 5090 load, no exchange
    flip); at the first boundary without a chain the exchange goes out -- no plan has to arrive first."""
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.chain_open = True
    lh0, h0 = BX.STATS["loads_host"], _on_host(rig)
    rig.run(15)
    assert BX.STATS["loads_host"] == lh0 and _on_host(rig) == h0
    rig.chain_open = False
    rig.run(1)
    assert BX.STATS["loads_host"] > lh0, "the exchange did not start at the first boundary after the chain"
    rig.settle()
    assert all((l, 7) in _on_host(rig) for l in range(rig.L))
    rig.finish()


def test_xchg_a_kv_growth_step_with_exchanges_in_flight_loses_no_row(monkeypatch):
    """A KV growth step takes the 5090's tail while exchanges are in flight (slow 5090 copies): no copy lands in a KV row, no live home is overwritten (I2 / I4 at every boundary),
    the 5090 groups in flight go after their copies finished (``host_yielded``); the heat order is reached at the new k."""
    rig = Rig(monkeypatch, plan_thread=False, xchg=True, host_latency=6)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    _until_host_group_in_flight(rig)
    y0 = BX.STATS.get("host_yielded", 0)
    _grow_to(rig, 5)
    assert rig.ex.k == 5
    rig.check()
    assert BX.STATS.get("host_yielded", 0) > y0, "the growth step met no 5090 group in flight (the premise)"
    rig.settle()
    want = _by_heat_target(rig)
    assert _on_host(rig) == {k for k, t in want.items() if t == H}
    rig.finish()


def test_xchg_the_whole_sequence(monkeypatch):
    """Steady -> heat shift -> KV growth step -> prefill room with the chain open -> hand-back -> steady, with the continuous exchange: invariants at every boundary, every lane
    load answered, the heat order on the 5090 at the end, nothing on the CPU."""
    rig = Rig(monkeypatch, plan_thread=False, xchg=True, host_latency=4)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    rig.run(6)
    _grow_to(rig, 5)
    rig.run(12)
    rig.heat[:, 6] = 3.5
    rig.heat[:, 3] = 0.1
    rig.chain_open = True
    _set_transient(rig, 400)
    assert rig.ex.k == 3
    rig.run(20)
    rig.chain_open = False
    rig.ex.handback_start("prefill-done")
    rig.ex.handback_mark_end()
    _set_transient(rig, 0)
    rig.settle()
    assert rig.ex.k == 5 and rig.d.job is None and not rig.bx.flights and not rig.bx.switched
    rig.heat[:, 0] = 0.2
    rig.settle()
    want = _by_heat_target(rig)
    assert _on_host(rig) == {k for k, t in want.items() if t == H}
    assert not (np.asarray(rig.w.mirror.tier_of) == C).any()
    rig.finish()


def test_xchg_in_a_decode_run_the_exchange_goes_on_at_every_round_while_a_switch_waits_for_its_boundary(monkeypatch):
    """7.2 step 12 (P2B87: ~3 executor boundaries per second
    under load -- from a switch's launch until the RUN's pause committed it nothing was collected or launched). In a decode RUN (a switch commits only 3 rounds after its launch)
    the executor's boundary runs at EVERY round: while layer 0's exchange waits for its commit, the other layer's exchange is launched and its cards' answers are collected; the
    heat order is reached; the invariants hold at every round."""
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.commit_lag = 3
    rig.d.skips.clear()
    rig.heat[0, 7] = 20.0                                        # layer 0 first ...
    for _ in range(2):
        rig.boundary()
    rig.heat[1, 8] = 15.0                                        # ... layer 1 turns hot while layer 0's switch is still waiting for its boundary
    t0 = BX.STATS["ticks"]
    waited = 0
    for _ in range(12):
        if rig.d.job is not None and BX.STATS.get("xchg_launched", 0) and any(f.xchg and f.moves and f.moves[0][0] == 1 for f in rig.bx.flights):
            waited += 1                                          # layer 1's exchange is in flight WHILE a switch job is out
        rig.boundary()
    assert rig.d.skips.get("bufswap_inflight_ticks", 0) > 0, "the executor's boundary did not run while its switch waited for the RUN's boundary"
    assert waited > 0, "no exchange of another layer was launched while a switch job was out"
    rig.settle()
    want = _by_heat_target(rig)
    assert _on_host(rig) == {k for k, t in want.items() if t == H}
    rig.finish()


def test_xchg_a_round_of_the_decode_run_is_decode_whatever_the_stale_prefill_flag_says(monkeypatch):
    """7.2 step 13 (P2B89: ticks +460 for 424 decode rounds, but prefill_skips 82.8 % -- the prefill-chain flag is only refreshed between two RUNs, so the decode RUN after a
    prefill read "prefill open" for its whole length and the exchange did nothing). With the chain flag still open, the rounds of the decode RUN (``_run_tick``) exchange: the hot
    expert reaches the 5090; outside the RUN the open flag still stops everything (the test above)."""
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.chain_open = True                                        # the flag of the prefill before this RUN: stale, nobody refreshes it inside the RUN
    rig.d._run_tick = True                                       # ... and these boundaries are consumed rounds of the decode RUN
    p0, x0 = BX.STATS.get("prefill_skips", 0), BX.STATS.get("xchg_launched", 0)
    rig.settle()
    assert BX.STATS.get("prefill_skips", 0) == p0, "a decode RUN round was treated as prefill"
    assert BX.STATS.get("xchg_launched", 0) > x0 and all((l, 7) in _on_host(rig) for l in range(rig.L))
    rig.d._run_tick = False
    rig.chain_open = False
    rig.finish()


def test_xchg_a_scan_that_ends_at_its_budget_goes_on_behind_the_layer_it_stopped_at(monkeypatch):
    """formhp-xchg-rotate-1120 (P2B94: 42-60 % of the exchange scans ended at their share of the boundary; every scan began at layer 0): with a
    budget that lets a scan look at ONE layer, the hot expert of the LAST layer still gets its exchange -- the next scan starts behind the layer the one before
    it ended at. (Before: layer 0 again, every time; the layers behind the stop were never reached.)"""
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    assert rig.L >= 2
    last = rig.L - 1
    rig.bx.take_budget_s = 1e-9                                  # one layer per scan
    n0 = BX.STATS.get("xchg_budget_stops", 0)
    rig.heat[last, 8] = 15.0                                     # only the last layer has something to exchange
    for _ in range(60):
        rig.boundary()
        if (last, 8) in _on_host(rig):
            break
    assert (last, 8) in _on_host(rig), "the scan never reached the last layer"
    assert BX.STATS.get("xchg_budget_stops", 0) > n0             # ... although every scan ended at its budget
    rig.bx.take_budget_s = 0.012
    rig.settle()
    rig.finish()


def _spares_calls(monkeypatch, lazy):
    """A settled rig, 40 boundaries with a changing heat total but nothing to exchange, then two hot experts: -> (row lists asked while idle, final placement)."""
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_XCHG_LAZY", "1" if lazy else "0")
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    calls = [0]
    real = SC.CascadeSwapDriver._spares

    def counted(self_, l, tier, taken=None):
        calls[0] += 1
        return real(self_, l, tier, taken)

    monkeypatch.setattr(SC.CascadeSwapDriver, "_spares", counted)
    T0 = np.asarray(rig.w.mirror.tier_of).copy()
    for i in range(40):
        rig.heat += 1e-6                                         # the decode keeps counting: every boundary is a new scan (the signature moves)
        rig.boundary()
    assert np.array_equal(T0, np.asarray(rig.w.mirror.tier_of)) and not BX.STATS.get("failed_groups")
    idle = calls[0]
    rig.heat[0, 7] = 20.0
    rig.heat[rig.L - 1, 8] = 15.0
    rig.settle()
    placed = (np.asarray(rig.w.mirror.tier_of).copy(), _on_host(rig))
    rig.finish()
    return idle, placed


def test_xchg_a_full_card_with_nothing_to_exchange_is_passed_without_its_row_list(monkeypatch):
    """formhp-xchg-lazy-1120: the scan asked the driver's spare rule (Python sets + a list over every row) for every card of every layer at every boundary. With the
    estimate (rows - experts - targeted rows, one numpy pass) a full card whose hottest candidate does not beat its coldest resident costs no row list; the exchanges
    that DO go out and the placement they reach are the same."""
    idle_lazy, placed_lazy = _spares_calls(monkeypatch, lazy=True)
    idle_old, placed_old = _spares_calls(monkeypatch, lazy=False)
    assert idle_old >= 40 * 2 and idle_lazy * 2 <= idle_old, (idle_lazy, idle_old)        # less than half the row lists while nothing is to exchange (rig: 84 against 240)
    assert np.array_equal(placed_lazy[0], placed_old[0]) and placed_lazy[1] == placed_old[1]   # the same heat order either way


@pytest.mark.parametrize("one_look", [True, False])
def test_xchg_a_card_that_lost_its_only_free_row_to_the_quarantine_gets_another_one(monkeypatch, one_look):
    """The spare rule knows rows that an estimate from the tables does not (quarantined / locked). The one look at all rows is that rule: the next scan sends the card's coldest expert away. Where there
    is no such look (no library, another driver's rule) the shortcut is skipped every XCHG_EXACT_EVERY-th scan, and that one does."""
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_XCHG_LAZY", "1")
    monkeypatch.setattr(SC, "slot_quarantine_on", lambda: True)
    assert PM._native_lib(wait=True) is not None
    if not one_look:
        monkeypatch.setattr(BX.BufSwapHost, "_rows_now", lambda self, *a: None)
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    free = SC.CascadeSwapDriver._spares(rig.d, 0, H, set())
    assert len(free) == 1
    rig.d._slotq = {(0, H): frozenset(free)}
    n0, n = BX.STATS.get("xchg_buffer_restores", 0), 0
    for n in range(1, BX.XCHG_EXACT_EVERY + 5):
        rig.heat += 1e-6
        rig.boundary()
        if BX.STATS.get("xchg_buffer_restores", 0) > n0:
            break
    assert BX.STATS.get("xchg_buffer_restores", 0) > n0, "the card without a usable row never got its coldest expert moved down"
    assert n <= 2 or not one_look


def test_xchg_a_record_that_is_not_in_the_ring_is_fetched_in_the_background_and_the_group_goes_out_whole_later(monkeypatch):
    """formhp-xchg-ringwait-1120 (P2B97 6ad6be0be5: 0.86 ms per card order + 1.02 ms per 5090 load on the scheduler thread = two thirds of the exchange scans'
    time -- the ring lease read the record's 2.6 MiB from the file and waited): a group whose records are not in the ring posts NOTHING (no half-posted group,
    no row reserved), the ring reads them in the background, and the group goes out at a later boundary; the heat order is reached all the same."""
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    asked = {}

    def ready_or_prefetch(keys, _r=None):
        ok = True
        for k in keys:
            k = (int(k[0]), int(k[1]))
            asked[k] = asked.get(k, 0) + 1
            if asked[k] < 3:                                     # the background read takes two boundaries
                ok = False
        return ok

    for ring in rig.rings.values():
        ring.ready_or_prefetch = ready_or_prefetch
    leases0 = sum(r.leases for r in rig.rings.values())
    w0 = BX.STATS.get("ring_waits", 0)
    rig.heat[0, 7] = 20.0
    rig.boundary()
    assert BX.STATS.get("ring_waits", 0) > w0, "the group did not wait for its records"
    assert sum(r.leases for r in rig.rings.values()) == leases0 and not rig.bx.flights      # nothing posted, nothing leased, no row reserved
    rig.settle()
    want = _by_heat_target(rig)
    assert _on_host(rig) == {k for k, t in want.items() if t == H}
    assert all(n >= 3 for n in asked.values())
    rig.finish()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-xchg-fresh-1120: the exchange ranks with max(usage, share in the fresh decode heat) -- a new light load does not wait for the old heavy
# load's lookups to decay (P2B97: one new session, 47 -> 50 -> 64 % on the 5090 over three minutes, ~80 % possible)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _with_fresh(rig, fresh_w):
    ex = rig.d.executor
    ex.heat_fresh_dec = np.zeros((rig.L, rig.E), np.float64)
    ex._fresh_decay = lambda idx, now: None
    ex.clock = time.monotonic
    rig.bx.fresh_w, rig.bx.fresh_min, rig.bx.fresh_min_e = float(fresh_w), 100.0, 4.0
    return ex


def test_xchg_fresh_the_blend_in_numbers():
    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    bx.fresh_w, bx.fresh_min, bx.fresh_min_e = 2.0, 512.0, 4.0
    H = np.array([[100.0, 50.0, 10.0, 0.0], [100.0, 50.0, 10.0, 0.0], [100.0, 50.0, 10.0, 0.0]])
    F = np.array([[0.0, 0.0, 0.0, 600.0],          # layer 0: all of the fresh lookups on the expert the usage has never seen
                  [0.0, 0.0, 0.0, 300.0],          # layer 1: fewer than fresh_min fresh lookups -- the usage alone
                  [0.0, 3.0, 0.0, 597.0]])         # layer 2: an expert with 3 fresh lookups gets no fresh score (noise)
    ex = SimpleNamespace(heat_fresh_dec=F, _fresh_decay=lambda idx, now: None, clock=lambda: 0.0)
    out = bx._heat_with_fresh(ex, H)
    assert out[0].tolist() == [100.0, 50.0, 10.0, 2.0 * 600.0]          # share 1.0 x max(usage total 160, fresh total 600) x w
    assert out[1].tolist() == H[1].tolist()
    assert out[2, 1] == 50.0 and out[2, 3] == pytest.approx(2.0 * 600.0 * 597.0 / 600.0)
    assert BX.STATS["xchg_fresh_layers"] == 2 and BX.STATS["xchg_fresh_led"] == 2
    bx.fresh_w = 0.0
    assert bx._heat_with_fresh(ex, H) is H                              # off: the usage as it is
    assert bx._heat_with_fresh(SimpleNamespace(), H) is H               # an executor without the fresh heat


def test_xchg_fresh_a_new_light_load_reaches_the_5090_while_the_old_heavy_usage_still_outweighs_it(monkeypatch):
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.heat *= 1000.0                                           # the old load: a heavy usage (the residents' counts in the thousands)
    rig.settle()
    ex = _with_fresh(rig, fresh_w=0.0)                           # first WITHOUT the fresh heat
    T = np.asarray(rig.w.mirror.tier_of)
    off = [e for e in range(rig.E) if int(T[0, e]) != H]
    x = min(off, key=lambda e: float(rig.heat[0, e]))            # the coldest expert of layer 0 by the usage, not on the 5090
    rig.heat[0, x] = 0.0                                         # ... the old load never used it
    ex.heat_fresh_dec[0, x] = 500.0                              # the new session routes half of its layer-0 lookups to it
    ex.heat_fresh_dec[0, off[0] if off[0] != x else off[1]] += 500.0
    for _ in range(30):
        rig.heat += 1e-6
        rig.boundary()
    assert (0, x) not in _on_host(rig), "by the usage alone the new load's expert must not come up (the case before)"
    rig.bx.fresh_w = 2.0
    for _ in range(60):
        rig.heat += 1e-6
        rig.boundary()
        if (0, x) in _on_host(rig):
            break
    assert (0, x) in _on_host(rig), "the expert the new load routes NOW did not reach the 5090"
    assert BX.STATS.get("xchg_fresh_led", 0) >= 1
    rig.settle()                                                 # ... and the placement comes to rest (no ping-pong between the two heats)
    assert (0, x) in _on_host(rig)
    rig.finish()


def test_xchg_fresh_a_single_fresh_lookup_promotes_nothing(monkeypatch):
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.heat *= 1000.0
    rig.settle()
    ex = _with_fresh(rig, fresh_w=2.0)
    T = np.asarray(rig.w.mirror.tier_of)
    on = [e for e in range(rig.E) if int(T[0, e]) == H]
    off = [e for e in range(rig.E) if int(T[0, e]) != H]
    x = min(off, key=lambda e: float(rig.heat[0, e]))
    rig.heat[0, x] = 0.0
    ex.heat_fresh_dec[0, on] = 200.0                             # the fresh load is on the residents ...
    ex.heat_fresh_dec[0, x] = 1.0                                # ... and ONE stray lookup on a cold expert: scaled by the heavy usage total it would look hot
    before = _on_host(rig)
    for _ in range(40):
        rig.heat += 1e-6
        rig.boundary()
    assert _on_host(rig) == before and (0, x) not in _on_host(rig)
    rig.finish()
