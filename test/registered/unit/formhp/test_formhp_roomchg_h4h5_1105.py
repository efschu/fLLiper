# SPDX-License-Identifier: Apache-2.0
"""formhp-roomchg-1105 (CPU only) Hebel 4 + 5.

Hebel 4 -- the 48 layer plans of a grow (230ci: 28 ms per grow) leave the grow's path:
  (1) ``plan_layer_shrink`` (list reads instead of numpy scalars) is IDENTICAL to the verbatim old form on random layers (victims,
      standby, conversions, moves, short, blocked, preferred, diag minus the new key);
  (2) ``LayerShrink.order_used`` is exact: any permutation of the heat order behind it leaves the plan unchanged; ``heat_order`` equals
      Python's sort (ties, +-0);
  (3) the plan cache: ``plan_ahead`` on the prediction path, the grow takes a layer's plan only when every input is equal -- the
      grow's record, map and mirror are IDENTICAL to a grow that planned itself; any changed input (holder, tier map, heat prefix,
      level, busy rows) is a miss and planned afresh; off = no cache.
Hebel 5 -- adoption leaves the grow's path:
  (4) the room RAM copy's running job is adopted at the round edge in slices (``pump``), each finished expert exactly once, the end
      adopts the rest and drops the claims of unfinished rows as before;
  (5) a grow does not stop (join) the running room copy: it adopts what is finished and plans AROUND the rows still being written
      (danger direction: no conversion / standby flip onto a busy row); switch off = stop + adopt as before;
  (6) the KV-AHEAD copy-down's finished batches are adopted in slices at the round edge with the same result as at the end.
"""
from __future__ import annotations

import os
import random
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
import test_formhp_roomcopy_1030 as rct  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_copy as rcm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

H, C, P1, P2 = ke.TIER_HOST, ke.TIER_CPU, ke.TIER_PEER1, ke.TIER_PEER2


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """test_formhp_roomcopy_1030's world settings (its autouse fixture does not reach this module)."""
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_RAM_COPY_MIB", raising=False)
    monkeypatch.setenv(rcm.LANES_ENV, "1")
    rcm.reset_rate()
    yield
    ke.set_boot_tokens(None)
    ke.install(None)
    rcm.reset_rate()


# ---------------------------------------------------------------------------------------------------------------------
# the plan before formhp-roomchg-1105, verbatim (reference; docstring dropped)
# ---------------------------------------------------------------------------------------------------------------------
def _old_plan_layer_shrink(tier_row: np.ndarray, slot_row: np.ndarray, cpu_row_row: np.ndarray, heat_row: np.ndarray,
                      k_new: int, holder: dict, n_rows: int, *, max_convert: int = 0,
                      has_bytes: object = None, protect: object = None,
                      standby_band: float = 1.0, locked: object = None) :
    tier_row = np.asarray(tier_row)
    host = [int(e) for e in np.nonzero(tier_row == ke.TIER_HOST)[0].tolist()]
    out = ke.LayerShrink()
    lk = {int(x) for x in (locked or ()) if 0 <= int(x) < int(k_new)} - {int(slot_row[e]) for e in host}
    n_drop = max(0, len(host) - (int(k_new) - len(lk)))
    p_exp, p_slot, p_row = protect if protect is not None else (frozenset(), frozenset(), frozenset())
    ref = ke._referenced_rows(tier_row, cpu_row_row)
    standby = {e: r for r, e in holder.items() if r not in ref and 0 <= r < n_rows and tier_row[e] == ke.TIER_HOST
               and (has_bytes is None or has_bytes(int(r))) and r not in p_row}
    free_rows = sorted(r for r in range(n_rows) if r not in ref and not (r in holder and tier_row[holder[r]] == ke.TIER_HOST)
                       and r not in p_row)
    heat = np.asarray(heat_row, dtype=np.float64)
    order = sorted((e for e in host if e not in p_exp), key=lambda e: (float(heat[e]), e))
    victims: list = []
    converts = 0
    if float(standby_band) > 1.0 and n_drop > 0 and order:
        n_band = min(len(order), max(n_drop, int(np.ceil(float(standby_band) * n_drop))))
        band_l = order[:n_band]
        have = [e for e in band_l if e in standby]
        if len(have) > 0:
            strict = set(order[:n_drop])
            take = have[:n_drop]
            out.preferred = sum(1 for e in take if e not in strict)
            tset = set(take)
            order = take + [e for e in order if e not in tset]
    for e in order:
        if len(victims) == n_drop:
            break
        if e in standby:
            victims.append(e)
        elif converts < min(int(max_convert), len(free_rows)):
            # formhp-convfree-1027 (formb118 cb68843089: "IndexError: pop from empty list" in a chunk-room grow
            # -- a victim was chosen per convert while free_rows held fewer rows; the kvprotect rows made the list shorter):
            # one free CPU row per converted victim, the rest is ``short`` (named)
            victims.append(e)
            converts += 1
    out.short = n_drop - len(victims)
    seen_rows = ({int(r) for r in ref} | set(free_rows) | {int(r) for r in standby.values()} | {int(r) for r in p_row})
    out.diag = {"host": len(host), "drop": n_drop, "k": int(k_new), "standby": len(standby), "free": len(free_rows), "rows": int(n_rows),
                "ref": len(ref), "prot": len(p_row), "budget": int(max_convert),
                # review 78 (4): rows no category holds (not referenced by a CPU expert, not free, no usable standby, not a swap job's) -- > 0 is a LEAK
                # the layer floor would hide (a row whose write window never closed, a holder entry without bytes ...); 0 = the row pool is simply full
                "unacc": max(0, int(n_rows) - len({r for r in seen_rows if 0 <= r < int(n_rows)}))}
    for e in victims:
        if e in standby:
            r = standby[e]
            out.demote.append((e, int(slot_row[e]), r))
        else:
            r = free_rows.pop(0)
            out.demote.append((e, int(slot_row[e]), r))
            out.convert.append((e, int(slot_row[e]), r))
    vic = set(victims)
    k = int(k_new)
    # review 26.10. B1: the holes are EVERY slot below k no surviving host expert holds -- the victims' slots and the slots
    # an earlier change left empty (a refill the cascade cut short) -- and the tail moves even when nothing is demoted
    held = ({int(slot_row[e]) for e in host if e not in vic} | {int(s) for s in p_slot}  # a job's destination is no hole
            | lk)  # formhp-nanlong-1104 v3: a locked slot is no hole
    holes = [s for s in range(k) if s not in held]
    out.blocked = len({int(slot_row[e]) for e in host if e in p_exp and int(slot_row[e]) >= k}
                      | {int(s) for s in p_slot if int(s) >= k})
    tail = sorted((int(slot_row[e]), e) for e in host if e not in vic and e not in p_exp and int(slot_row[e]) >= k)
    for (src, e), dst in zip(tail, holes):
        out.move.append((e, src, dst))
    out.short += max(0, len(tail) - len(holes))  # cannot happen when the victims are complete; named if it does
    return out


def _rand_layer(rng, E=64):
    tier = np.array([rng.choice([H, H, H, C, C, P1, P2]) for _ in range(E)], np.uint8)
    host = [e for e in range(E) if tier[e] == H]
    slots = list(range(len(host) + rng.randrange(0, 4)))
    rng.shuffle(slots)
    slot = np.full(E, -1, np.int16)
    for e, s in zip(host, slots):
        slot[e] = s
    cpu = [e for e in range(E) if tier[e] == C]
    n_rows = len(cpu) + rng.randrange(0, 40)
    rows = rng.sample(range(n_rows), len(cpu))
    row = np.full(E, -1, np.int32)
    for e, r in zip(cpu, rows):
        row[e] = r
    holder = {}
    for r in rng.sample(range(n_rows), min(n_rows, rng.randrange(0, n_rows + 1))):
        holder[r] = rng.randrange(E)
    heat = np.array([rng.choice([0.0, -0.0, 1.0, 2.0, rng.random(), rng.random() * 5]) for _ in range(E)], np.float64)
    k_new = rng.randrange(1, max(2, len(host) + 2))
    prot = None
    if rng.random() < 0.3:
        prot = (frozenset(rng.sample(host, min(len(host), 2))), frozenset(rng.sample(range(len(slots) + 2), 2)),
                frozenset(rng.sample(range(n_rows), min(n_rows, 2))))
    locked = rng.sample(range(k_new + 2), rng.randrange(0, 3))
    bad = set(rng.sample(range(n_rows), min(n_rows, rng.randrange(0, 4))))
    return dict(tier_row=tier, slot_row=slot, cpu_row_row=row, heat_row=heat, k_new=k_new, holder=holder, n_rows=n_rows,
                max_convert=rng.choice([0, 1, 3, 1 << 30]), has_bytes=(lambda r, _b=bad: r not in _b), protect=prot,
                standby_band=rng.choice([1.0, 1.5, 2.0, 3.0]), locked=locked)


def _key(p):
    return (p.demote, p.convert, p.move, p.short, p.blocked, p.preferred, dict(p.diag))


# ---------------------------------------------------------------------------------------------------------------------
# (1) identical plans
# ---------------------------------------------------------------------------------------------------------------------
def test_plan_layer_shrink_identical_to_the_old_form():
    rng = random.Random(11)
    for _ in range(1500):
        a = _rand_layer(rng)
        args = (a["tier_row"], a["slot_row"], a["cpu_row_row"], a["heat_row"], a["k_new"], dict(a["holder"]), a["n_rows"])
        kw = dict(max_convert=a["max_convert"], has_bytes=a["has_bytes"], protect=a["protect"], standby_band=a["standby_band"],
                  locked=a["locked"])
        assert _key(ke.plan_layer_shrink(*args, **kw)) == _key(_old_plan_layer_shrink(*args, **kw))


# ---------------------------------------------------------------------------------------------------------------------
# (2) order_used and heat_order
# ---------------------------------------------------------------------------------------------------------------------
def test_order_used_is_exact_the_order_behind_it_does_not_matter():
    rng = random.Random(12)
    n_dep = 0
    for _ in range(800):
        a = _rand_layer(rng)
        kw = dict(max_convert=a["max_convert"], has_bytes=a["has_bytes"], protect=a["protect"], standby_band=a["standby_band"],
                  locked=a["locked"])
        p = ke.plan_layer_shrink(a["tier_row"], a["slot_row"], a["cpu_row_row"], a["heat_row"], a["k_new"], dict(a["holder"]),
                                 a["n_rows"], **kw)
        m = p.order_used
        order = ke.heat_order(a["tier_row"], a["heat_row"], a["protect"][0] if a["protect"] else ())
        tail = order[m:]
        if len(tail) < 2:
            continue
        rest = tail[:]
        rng.shuffle(rest)
        # a heat that keeps the first m in place and puts the rest in a new order (all strictly above the prefix)
        h2 = np.array(a["heat_row"], copy=True)
        top = max([float(a["heat_row"][e]) for e in order[:m]] + [0.0]) + 10.0
        for i, e in enumerate(rest):
            h2[e] = top + i
        assert ke.heat_order(a["tier_row"], h2, a["protect"][0] if a["protect"] else ())[:m] == order[:m]
        p2 = ke.plan_layer_shrink(a["tier_row"], a["slot_row"], a["cpu_row_row"], h2, a["k_new"], dict(a["holder"]),
                                  a["n_rows"], **kw)
        assert _key(p2) == _key(p), m
        n_dep += 1
    assert n_dep > 100


def test_heat_order_equals_the_python_sort():
    rng = random.Random(13)
    for _ in range(400):
        a = _rand_layer(rng)
        pe = a["protect"][0] if a["protect"] else frozenset()
        host = [int(e) for e in np.nonzero(a["tier_row"] == H)[0]]
        want = sorted((e for e in host if e not in pe), key=lambda e: (float(a["heat_row"][e]), e))
        assert ke.heat_order(a["tier_row"], a["heat_row"], pe) == want
    t = np.array([H, H, H], np.uint8)
    assert ke.heat_order(t, np.array([1.0, float("nan"), 0.0])) is None


# ---------------------------------------------------------------------------------------------------------------------
# (3) the plan cache
# ---------------------------------------------------------------------------------------------------------------------
def _cache_world():
    w = kt._world()
    w.ex.clock = lambda: 1000.0
    return w


def _snap(w):
    return (np.array(w.mirror.tier_of).tolist(), np.array(w.mirror.slot_of).tolist(), np.array(w.mirror.cpu_row).tolist(),
            [p.tolist() for p in w.pub], {l: dict(h) for l, h in w.ex.holder.items()}, w.ex.k)


def _target(w, tokens):
    k = w.ex.k_for(tokens)
    w.ex._ahead = {"k": int(k), "victims": {}, "standing": False, "urgent": True, "t_set": 1000.0, "why": "test", "t_ready": None,
                   "ladder_since": {}, "next_scan": 0.0, "urgent_until": 0.0}
    return k


def test_grow_with_the_plan_cache_is_identical_to_planning_itself(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)   # no copy-down in this world
    a, b = _cache_world(), _cache_world()
    _target(a, 7000)
    assert a.ex.plan_ahead(now=1000.0).startswith("plans")
    ca = a.ex.grow(7000)
    cb = b.ex.grow(7000)
    assert "plan_cache=hit:2,miss:0" in ca.note, ca.note
    assert "plan_cache" not in cb.note
    assert _snap(a) == _snap(b)
    assert (ca.demoted, ca.moved, ca.standby, ca.converted) == (cb.demoted, cb.moved, cb.standby, cb.converted)
    assert a.ex.__dict__.get("_plan_cache") is None          # the map changed: no plan of the old map stays


@pytest.mark.parametrize("change", ["holder", "tier", "heat", "level", "busy"])
def test_any_changed_input_is_a_miss_and_planned_afresh(monkeypatch, change):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    a, b = _cache_world(), _cache_world()
    _target(a, 7000)
    a.ex.plan_ahead(now=1000.0)
    for w in (a, b):
        if change == "holder":
            w.ex.holder[0].pop(4, None)                         # the coldest victim's (expert 1) standby copy is gone
        elif change == "tier":
            for m in (w.mirror,):
                m.tier_of[0][1], m.slot_of[0][1] = P1, 2      # expert 1 left the 5090
            w.live.tier_of[0][1], w.live.slot_of[0][1] = P1, 2
        elif change == "heat":
            w.heat[0][:] = [0, 9, 1, 8, 2, 7, 0, 0, 0, 5, 6, 4]  # the cold end of layer 0 reordered
        elif change == "busy":
            w.ex._copy_busy_rows = (lambda: {0: {8}})          # a running room copy writes row 8 (expert 5's copy)
    tokens = 7000 if change != "level" else 5000
    ca, cb = a.ex.grow(tokens), b.ex.grow(tokens)
    assert "miss:" in ca.note and "miss:0" not in ca.note, ca.note
    assert _snap(a) == _snap(b)
    assert (ca.demoted, ca.moved, ca.standby, ca.converted) == (cb.demoted, cb.moved, cb.standby, cb.converted)


def test_plan_cache_off_is_the_old_path(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_PLAN_AHEAD", "0")
    a = _cache_world()
    _target(a, 7000)
    assert a.ex.plan_ahead(now=1000.0) is None and not a.ex.__dict__.get("_plan_cache")
    assert "plan_cache" not in a.ex.grow(7000).note


def test_plan_ahead_skips_a_standing_target_and_is_rate_limited(monkeypatch):
    a = _cache_world()
    k = a.ex.k_for(7000)
    a.ex._ahead = {"k": int(k), "victims": {}, "standing": True, "t_set": 1000.0, "why": "test", "t_ready": None,
                   "ladder_since": {}, "next_scan": 0.0, "urgent_until": 0.0}
    assert a.ex.plan_ahead(now=1000.0) is None
    a.ex._ahead["standing"] = False
    assert a.ex.plan_ahead(now=1000.0) is not None
    assert a.ex.plan_ahead(now=1000.5) is None                 # within plan_ahead_min_s
    assert "kept=2" in a.ex.plan_ahead(now=1002.0)             # nothing changed: incremental, no layer planned again


# ---------------------------------------------------------------------------------------------------------------------
# (4) + (5) the room RAM copy: slices at the round edge, the grow keeps the job running
# ---------------------------------------------------------------------------------------------------------------------
def _running_rc_world(monkeypatch, n_done):
    """A room copy job in flight: the source blocks after ``n_done`` experts."""
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    gate = threading.Event()

    class Src(rct.FakeSource):
        def fill(self, row, l, e):
            if len(self.calls) >= n_done:
                assert gate.wait(10.0)
            return super().fill(row, l, e)

    w = rct._world(background=True, source=Src())
    assert w.rc.pump() == "started"
    job = w.rc.job
    for _ in range(500):
        if len(job["done"]) >= n_done:
            break
        threading.Event().wait(0.01)
    assert len(job["done"]) == n_done
    return w, job, gate


def test_pump_adopts_the_running_job_in_slices_each_expert_once(monkeypatch):
    w, job, gate = _running_rc_world(monkeypatch, 2)
    assert w.rc.pump() == "running"
    assert job["adopted_i"] == 2 and len(w.store.adopted) == 2       # adopted at the round edge, the job still runs
    busy = w.rc.busy_rows()
    adopted_rows = {(l, r) for l, r in w.store.adopted}
    assert not any((l, r) in adopted_rows for l, rs in busy.items() for r in rs)
    gate.set()
    job["thread"].join(5.0)
    w.rc.pump()                                                       # the end: the rest, once
    assert w.rc.job is None and len(w.store.adopted) == len(job["done"])
    assert len(set(w.store.adopted)) == len(w.store.adopted)         # no row adopted twice


def test_slices_off_adopts_at_the_end_only(monkeypatch):
    monkeypatch.setenv(rcm.ADOPT_SLICE_ENV, "0")
    w, job, gate = _running_rc_world(monkeypatch, 2)
    assert w.rc.pump() == "running" and not w.store.adopted
    gate.set()
    job["thread"].join(5.0)
    w.rc.pump()
    assert len(w.store.adopted) == len(job["done"])


def test_grow_keeps_the_room_copy_running_and_plans_around_its_rows(monkeypatch):
    w, job, gate = _running_rc_world(monkeypatch, 1)
    stopped = []
    real_stop = w.rc.stop
    w.rc.stop = lambda: stopped.append(1) or real_stop()
    busy = w.rc.busy_rows()
    assert busy and sum(len(v) for v in busy.values()) >= 1
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: None)
    w.ex.max_convert = 1 << 30
    l0, _e0, r0, _sc0 = job["done"][0]
    ch = w.ex.grow(7000)
    assert not stopped and w.rc.job is job and not job["stop"].is_set()   # no join, no stop
    assert (l0, r0) in w.store.adopted                                     # what was finished is adopted by the grow
    for l, rs in busy.items():
        for r in rs:
            assert r not in w.ex.holder[l] or (l, r) in w.store.adopted     # no flip / conversion onto a row still being written
            if (l, r) not in w.store.adopted:                                   # a finished row the grow adopted may be flipped onto
                assert all(int(w.mirror.cpu_row[l][e]) != r for e in range(12) if int(w.mirror.tier_of[l][e]) == C)
    gate.set()
    job["thread"].join(5.0)
    w.rc.pump()
    assert w.rc.job is None
    assert ch.demoted > 0


def test_grow_keep_off_stops_and_adopts_as_before(monkeypatch):
    monkeypatch.setenv(rcm.KEEP_ON_GROW_ENV, "0")
    w, job, gate = _running_rc_world(monkeypatch, 1)
    monkeypatch.setattr(ke, "AHEAD_JOIN_S", 0.05)
    with pytest.raises(ke.ElasticRefused, match="room RAM copy is finishing"):
        w.ex.grow(7000)
    gate.set()
    job["thread"].join(5.0)


# ---------------------------------------------------------------------------------------------------------------------
# (6) KV-AHEAD copy-down slices
# ---------------------------------------------------------------------------------------------------------------------
def test_kv_ahead_slices_equal_the_adoption_at_the_end(monkeypatch):
    def run(slices):
        monkeypatch.setenv(rcm.ADOPT_SLICE_ENV, "5" if slices else "0")
        w = kt._world()
        ex = w.ex
        for l in range(w.L):
            ex.holder[l].clear()
        ex.store.adopt_row = lambda l, r, sc: None
        items = [(l, e, int(w.mirror.slot_of[l][e]), 3 + e, (1.0, 1.0, 1.0)) for l in range(w.L) for e in (1, 3)]
        job = {"items": [it[:4] for it in items], "done": list(items[:2]), "written": [(it[0], it[3]) for it in items],
               "stop": threading.Event(), "finished": threading.Event(), "error": None, "t0": 0.0, "bytes": 0, "dropped": 0,
               "ms": 1.0, "k": 3, "standing": False}
        ex._ahead_job = job
        ex._ahead = None
        ex.ahead_pump(now=0.0)                                   # running: slices adopt the first two
        mid = {l: dict(h) for l, h in ex.holder.items()}
        job["done"].extend(items[2:])
        job["finished"].set()
        ex.ahead_pump(now=0.0)                                   # finished: the rest
        return mid, {l: dict(h) for l, h in ex.holder.items()}, ex.counters["ahead_rows"]

    mid_s, end_s, n_s = run(True)
    mid_o, end_o, n_o = run(False)
    assert end_s == end_o and n_s == n_o == 4
    assert sum(len(h) for h in mid_s.values()) == 2 and sum(len(h) for h in mid_o.values()) == 0
