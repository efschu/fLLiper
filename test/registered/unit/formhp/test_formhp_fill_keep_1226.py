# SPDX-License-Identifier: Apache-2.0
"""FORMHP-FILL-KEEP: prompts one behind the other. Each takes room from the 5090's experts again and stops the fill that is giving the last room back; what that fill has copied stays
(flliper/srt/formhp_kv_elastic.HostKvElastic._fill_keep, ._grow). The executor, its fill thread and its tables are the real ones; the card's memory is a torch block with every expert's own numbers."""
from __future__ import annotations

import logging
import os
import re
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, C = ke.TIER_HOST, ke.TIER_CPU
FIELDS = ("w13", "w2", "s13", "s2", "gs13", "gs2")
LAYERS, EXPERTS, SLOTS, LOW, BATCH = 3, 40, 24, 14, 2         # a prompt's room leaves LOW of a layer's SLOTS places
BOOT, HIGH = 1000, 1000 + 10 * (SLOTS - LOW) * 100 * LAYERS   # the room is a K/V stage here: one byte per ten tokens, 100 bytes a place


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for name in ("FLLIPER_FORMHP_FILL_KEEP", "FLLIPER_FORMHP_FILL_GROW_HOLD", "FLLIPER_FORMHP_HANDBACK_FILL_BATCH"):
        monkeypatch.delenv(name, raising=False)
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def value(l, e):
    return 1000.0 * l + e + 1


class Store:
    """The 5090's places (one torch row each, filled with the expert's own number) and the rows in host RAM, with their write counters."""

    def __init__(self):
        self.host = types.SimpleNamespace(blocks={l: types.SimpleNamespace(**{f: torch.full((SLOTS, 2), -1.0) for f in FIELDS}) for l in range(LAYERS)})
        self.cpu = {l: [types.SimpleNamespace(v=value(l, e)) for e in range(EXPERTS)] for l in range(LAYERS)}
        self.seq = {}
        self.mover = None

    def row_seq(self, l, r):
        return self.seq.get((l, r), 0)

    def write_host_rows(self, l, addrs, fields, exact):
        for f in FIELDS:
            getattr(self.host.blocks[l], f)[torch.tensor(addrs)] = fields[f]
        return True

    def write(self, tier, l, addr, staged):
        assert tier == H
        for f in FIELDS:
            getattr(self.host.blocks[l], f)[addr] = staged[0][f][0]


class Mover:
    """The copy to the card, a batch at a time: ``let(n)`` lets n batches through, the next one stands in the middle until the job is told to stop (it is the batch under way) or for ``slow`` s behind that."""

    mode, batch = "gpu", BATCH

    def __init__(self):
        self.go, self.slow, self.ex, self.standing = threading.Semaphore(0), 0.0, None, threading.Event()

    def let(self, n):
        self.go.release(n)

    def cpu_to_marlin_stacked(self, rows):
        while not self.go.acquire(timeout=0.001):
            self.standing.set()
            job = self.ex._fill_job
            if job is not None and job.get("stop") is not None and job["stop"].is_set():
                time.sleep(self.slow)
                break
        self.standing.clear()
        v = torch.tensor([[r.v, r.v] for r in rows])
        return {f: v.clone() for f in FIELDS}, torch.zeros(len(rows), 2)


class Spans:
    available = True

    def set_spans(self, ptr, spans, now):
        return 0

    def info(self, ptr):
        return None


def world(hosts=4, seed=7):
    """A card on which ``hosts`` experts a layer are left (a long prompt had taken the rest), every place mapped again."""
    tier, slot, row = np.full((LAYERS, EXPERTS), C, np.uint8), np.full((LAYERS, EXPERTS), -1, np.int16), np.tile(np.arange(EXPERTS, dtype=np.int32), (LAYERS, 1))
    st, holder = Store(), {l: {r: r for r in range(EXPERTS)} for l in range(LAYERS)}
    for l in range(LAYERS):
        for e in range(hosts):
            tier[l, e], slot[l, e], row[l, e] = H, e, -1
            for f in FIELDS:
                getattr(st.host.blocks[l], f)[e] = value(l, e)
    heat = np.random.default_rng(seed).permuted(np.tile(np.arange(EXPERTS, dtype=np.float64), (LAYERS, 1)), axis=1)
    live, mirror = ExpertTierMap(torch.from_numpy(tier.copy()), torch.from_numpy(slot.copy()), torch.from_numpy(row.copy())), TierTables(tier.copy(), slot.copy(), row.copy())
    arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", SLOTS, SLOTS, 100, SLOTS * 100), True) for l in range(LAYERS)], SLOTS, 100, Spans())
    arena.freed = lambda k: (SLOTS - k) * 100 * LAYERS

    class Kv:
        need = staticmethod(lambda tokens, boot: (tokens - boot) // 10)
        mapped = staticmethod(lambda tokens: tokens // 10)
        map = staticmethod(lambda tokens: 0)

    w = types.SimpleNamespace(store=st, live=live, mirror=mirror, heat=heat, pub=[], holds=[], busy=[None], peer=(tier.copy(), slot.copy(), row.copy()))
    w.ex = ke.HostKvElastic(live_map=live, mirror=mirror, heat=lambda: heat, store=st, publish=lambda cells: w.pub.append(np.array(cells)), ready=lambda: w.busy[0], arena=arena, kv=Kv(),
                            boot_tokens=BOOT, holder=holder, background=True)
    w.ex.hold, w.ex.fill_batch, w.ex.room_quiet = w.holds.append, BATCH, True
    st.mover = w.mover = Mover()
    st.mover.ex = w.ex
    return w


def hosts(w):
    return int((np.asarray(w.mirror.tier_of) == H).sum())


def whole(w):
    """Every expert is where the tables say with its own numbers, the card's tables are the host's, and a partner card that took the records one by one holds the same."""
    t, s, r = (np.asarray(x) for x in (w.mirror.tier_of, w.mirror.slot_of, w.mirror.cpu_row))
    assert np.array_equal(t, w.live.tier_of.numpy()) and np.array_equal(s, w.live.slot_of.numpy()) and np.array_equal(r, w.live.cpu_row.numpy())
    for l in range(LAYERS):
        on = np.nonzero(t[l] == H)[0].tolist()
        assert len({int(s[l, e]) for e in on}) == len(on) and all(int(s[l, e]) < w.ex.arena.rows_of(l, w.ex.k) for e in on)      # (the levels are not the same depth in every layer)
        for e in range(EXPERTS):
            if e in on:
                assert all(float(getattr(w.store.host.blocks[l], f)[int(s[l, e])][0]) == value(l, e) for f in FIELDS), (l, e)
            else:
                assert w.store.cpu[l][int(r[l, e])].v == value(l, e), (l, e)
    pt, ps, pr = (x.copy() for x in w.peer)
    for rec in w.pub:
        assert len({(int(c[0]), int(c[1])) for c in rec}) == len(rec), "one record names an expert twice"
        for l, e, tier, slot, row in rec.tolist():
            pt[l, e], ps[l, e], pr[l, e] = tier, slot, row
    assert np.array_equal(pt, t) and np.array_equal(ps[t == H], s[t == H]) and np.array_equal(pr[t == C], r[t == C])


def fill(w, batches, to=BOOT):
    """The pass is through: its room goes back and the fill copies ``batches`` batches, then it is in the middle of the next one (None: it runs to its end and lands)."""
    w.mover.let(10 ** 6 if batches is None else batches)
    w.ex.shrink(to)
    if batches is None:
        t0 = time.time()
        while w.ex._fill_job is not None or w.ex._want_fill:
            w.ex.fill_free()
            time.sleep(0.0005)
            assert time.time() - t0 < 20.0, (w.ex._fill_job, w.ex._want_fill)
        w.mover.go = threading.Semaphore(0)
        return
    job, t0 = w.ex._fill_job, time.time()
    while not (job["pos"] >= batches and w.mover.standing.is_set()) and not job["finished"].is_set():
        time.sleep(0.0005)
        assert time.time() - t0 < 20.0


def series(w, n, batches):
    """``n`` prompts one behind the other: (experts on the card in each pass, records sent by each grow)."""
    on, sent = [], []
    for _ in range(n):
        p = len(w.pub)
        w.ex.grow(HIGH)
        assert w.ex.k == LOW
        on.append(hosts(w))
        sent.append(len(w.pub) - p)
        whole(w)
        fill(w, batches)
    return on, sent


# -- twenty-six prompts ---------------------------------------------------------------------------------------------------------------------------------------------------
def test_26_prompts_one_behind_the_other_leave_as_many_experts_on_the_card_as_a_single_one(monkeypatch, caplog):
    alone = world()
    fill(alone, None)                                                                  # nobody disturbs it: the card is full
    assert hosts(alone) == LAYERS * SLOTS
    one = series(alone, 1, 1)[0][0]
    assert one == LAYERS * LOW
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w = world()
        w.ex.want_fill("start")
        on, sent = series(w, 26, 3)                                                    # each fill gets three batches through before the next prompt comes
        w.ex.grow(HIGH)
        assert hosts(w) == one and on[8:] == [one] * 18 and on == sorted(on)
        assert max(sent) == 1                                                          # the partner cards take one record at a time
        whole(w)
    c = w.ex.counters
    assert c["fill_keep_copied"] == c["fill_keep_kept"] + c["fill_keep_thrown"] and c["fill_keep_kept"] >= LAYERS * LOW - 12
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-FILL-KEEP")]
    assert re.search(r"a fill stopped by grow: \d+ expert\(s\) copied, \d+ stay on the card, \d+ thrown away .*\| since the start: \d+ copied, \d+ kept, \d+ thrown away in \d+ stopped fills$", line[-1]), line[-1]
    fill(w, None)
    assert hosts(w) == LAYERS * SLOTS
    whole(w)

    monkeypatch.setenv("FLLIPER_FORMHP_FILL_KEEP", "0")                                # before: the card stays as empty as the first prompt left it
    was = world()
    was.ex.room_quiet = False
    for _ in range(26):
        for _try in range(2):                                                          # refused once for the batch under way
            try:
                was.ex.grow(HIGH)
                break
            except ke.ElasticRefused as exc:
                assert "finishing a batch" in str(exc)
                was.ex._fill_job["finished"].wait(5.0)
                was.ex.fill_free()
        assert hosts(was) == LAYERS * 4
        fill(was, 3)


def test_without_the_order_the_last_layers_never_get_their_turn(monkeypatch):
    """Layer by layer a fill begins with the first layers' upper places, which the next prompt takes again: three batches are gone before it reaches the second layer."""
    monkeypatch.setattr(ke, "fill_order", lambda batches, rows0=None: list(batches))
    w = world()
    w.ex.want_fill("start")
    on, _sent = series(w, 26, 3)
    assert on[-1] < LAYERS * LOW


@pytest.mark.parametrize("batches", [1, 2, 5, 9, 14])
def test_wherever_the_fill_is_stopped(batches):
    """Few and many batches: experts copied into the rows that go (they move below, or go back), beside victims of the grow itself."""
    w = world(hosts=9, seed=batches)
    on, sent = series(w, 12, batches)
    assert max(sent) == 1 and on == sorted(on) and on[-1] == LAYERS * LOW


# -- the stop itself ------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_grow_waits_for_the_batch_under_way_instead_of_being_refused(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_HEAT_LADDER", "0")
    w = world()
    w.ex.grow(HIGH)
    fill(w, 4)
    w.mover.slow = 0.004                                                               # a batch takes some ms
    w.ex.grow(HIGH)                                                                    # the first try
    assert w.ex.counters["fill_stop_waited"] == 1 and "fill_grow_hold_set" not in w.ex.counters and hosts(w) == 4 * LAYERS + 5 * BATCH
    whole(w)
    fill(w, 2)
    w.mover.slow = 0.2                                                                 # a batch that hangs: refused as before, and nothing is lost by it
    with pytest.raises(ke.ElasticRefused, match="finishing a batch"):
        w.ex.grow(HIGH)
    w.ex._fill_job["finished"].wait(5.0)
    was = hosts(w)
    assert w.ex.fill_free() is None and w.ex._fill_job["kept"] and hosts(w) == was     # the tick between the two tries: it stands, held for the grow
    assert w.holds[-1] is True
    w.ex.grow(HIGH)
    assert hosts(w) == was + 3 * BATCH
    whole(w)


def test_beside_a_decode_nobody_waits_for_the_batch():
    w = world()
    w.ex.grow(HIGH)
    fill(w, 2)
    w.ex.room_quiet, w.mover.slow = False, 0.05
    t0 = time.perf_counter()
    with pytest.raises(ke.ElasticRefused, match="finishing a batch"):
        w.ex.grow(HIGH)
    assert time.perf_counter() - t0 < 0.03 and "fill_stop_waited" not in w.ex.counters


def test_a_stopped_fill_lands_by_itself_when_the_room_is_not_taken_after_all():
    w = world()
    w.ex.grow(HIGH)
    fill(w, 5)
    w.ex.clock = lambda: 100.0
    w.ex._ahead = {"k": LOW, "why": "chunk room", "t_set": 100.0}                       # a prompt's room is on its way
    w.ex._fill_job["stop"].set()
    w.ex._fill_job["finished"].wait(5.0)
    was, sent = hosts(w), len(w.pub)
    for _ in range(3):
        assert w.ex.fill_free() is None and w.ex._fill_job["kept"] and hosts(w) == was
    w.busy[0] = "the last table record is not acked by both peers yet"
    w.ex._ahead = None
    assert w.ex.fill_free() is None and hosts(w) == was                                # the partner cards are not ready for a record
    w.busy[0] = None
    ch = w.ex.fill_free()
    assert ch.promoted == 6 * BATCH and hosts(w) == was + 6 * BATCH and len(w.pub) == sent + 1 and w.ex._want_fill      # the rest is owed
    whole(w)


def test_a_grow_that_is_refused_behind_the_stop_leaves_the_stopped_fill_to_land(monkeypatch):
    w = world()
    w.ex.grow(HIGH)
    fill(w, 5)
    w.ex.max_cells = 10
    with pytest.raises(ke.ElasticRefused, match="do not fit one record"):
        w.ex.grow(HIGH)
    w.ex.max_cells = 8192
    assert w.ex._fill_job["kept"] and w.ex.k == SLOTS
    was = hosts(w)
    assert w.ex.fill_free().promoted == 6 * BATCH and hosts(w) == was + 6 * BATCH
    whole(w)


@pytest.mark.parametrize("why", ["a failed map-up", "shrink that unmaps host rows"])
def test_rows_that_lose_their_pages_keep_nothing(why):
    w = world()
    w.ex.grow(HIGH)
    fill(w, 5)
    w.ex._fill_job["stop"].set()
    w.ex._fill_job["finished"].wait(5.0)
    assert w.ex._fill_settle("grow", keep=True) is None and w.ex._fill_job["kept"]
    was = hosts(w)
    assert w.ex._fill_settle(why, block=True) is None and w.ex._fill_job is None and w.ex._want_fill and hosts(w) == was
    whole(w)


def test_a_failed_map_up_is_no_stop():
    pipe = ke._MapPipe(range(LAYERS))
    w = world()
    w.ex.grow(HIGH)
    fill(w, 3)
    job = w.ex._fill_job
    job["pipe"] = pipe
    pipe.failed = True
    job["stop"].set()
    job["finished"].wait(5.0)
    assert w.ex._fill_settle("grow", keep=True) is None and w.ex._fill_job is None


def test_what_somebody_else_wrote_or_owns_meanwhile_does_not_land():
    w = world()
    w.ex.grow(HIGH)
    fill(w, 5)
    w.ex._fill_job["stop"].set()
    w.ex._fill_job["finished"].wait(5.0)
    assert w.ex._fill_settle("grow", keep=True) is None
    job = w.ex._fill_job
    (l0, e0, _r), (l1, e1, _r1) = job["landed"][0], job["landed"][-1]
    s1 = job["cells"][-1][3]
    w.store.seq[(l0, e0)] = 2                                                          # its row in host RAM was written behind the copy
    w.ex.protect = lambda: {l1: (frozenset(), frozenset({s1}), frozenset())}           # a swap job has taken that place for itself
    was = hosts(w)
    w.ex.fill_free()
    assert hosts(w) == was + 6 * BATCH - 2 and w.mirror.tier_of[l0][e0] == C and w.mirror.tier_of[l1][e1] == C


def test_the_exchange_takes_no_place_a_fill_has_copied_into():
    """Free on the map, but not free: a load that begins there and is given up again leaves another expert's bytes, and the fill's experts would land on them. No hold is needed for it."""
    from flliper.srt.layers.moe.formhp_swap_cascade import CascadeSwapDriver

    w = world()
    w.ex.grow(HIGH)
    ke.install(w.ex)
    drv = types.SimpleNamespace(executor=types.SimpleNamespace(tables=w.mirror), _cap=lambda l, tier: w.ex.arena.rows_of(l, w.ex.k), _lent_tier_code=lambda: 99, _slotq={})

    def spares(l):
        return set(CascadeSwapDriver._spares(drv, l, H))

    def free(l):
        return set(range(w.ex.arena.rows_of(l, w.ex.k))) - {int(s) for s in w.mirror.slot_of[l][w.mirror.tier_of[l] == H]}

    assert all(spares(l) == free(l) for l in range(LAYERS))
    fill(w, 5)
    planned = {l: {s for ll, part in w.ex._fill_job["batches"] if ll == l for _e, _r, s in part} for l in range(LAYERS)}
    assert all(planned[l] and spares(l) == free(l) - planned[l] for l in range(LAYERS))
    w.ex._fill_job["stop"].set()
    w.ex._fill_job["finished"].wait(5.0)
    assert w.ex._fill_settle("grow", keep=True) is None and w.ex._fill_job["kept"]
    copied = {l: {int(c[3]) for c in w.ex._fill_job["cells"] if c[0] == l} for l in range(LAYERS)}
    assert sum(map(len, copied.values())) == 6 * BATCH and all(copied[l] < planned[l] and spares(l) == free(l) - copied[l] for l in range(LAYERS)), (copied, planned)
    assert w.ex.fill_free() is not None and w.ex._fill_job is None
    assert all(spares(l) == free(l) for l in range(LAYERS))


def test_a_grow_that_moves_experts_but_takes_no_level_keeps_no_copy(monkeypatch):
    """Its plan does not know the copies, so an expert may move onto one of them. When that expert goes on to another place before the copies land, the place is free again and holds the wrong bytes."""
    w = world()
    w.ex.grow(HIGH)
    fill(w, None)
    w.ex.grow(HIGH)                                                                     # LOW experts a layer on the card, in the lower places
    fill(w, 5, to=BOOT + 10)                                                            # .. all levels but one come back, and of that one the K/V takes a single byte
    job = w.ex._fill_job
    job["stop"].set()
    job["finished"].wait(5.0)
    l, e, _t, s, _r = job["cells"][0]
    who = int(np.nonzero(np.asarray(w.mirror.tier_of[l]) == H)[0][0])
    plan = ke.plan_layer_shrink

    def moves(*a, **kw):
        p = plan(*a, **kw)
        if not moves.done:
            moves.done = True
            p.move.append((who, int(w.mirror.slot_of[l][who]), int(s)))
        return p

    moves.done = False
    monkeypatch.setattr(ke, "plan_layer_shrink", moves)
    k = w.ex.k
    w.ex.grow(BOOT + 100)                                                               # paid out of the rest of that level
    assert w.ex.k == k and moves.done and int(w.mirror.slot_of[l][who]) == int(s) and w.ex._fill_job is None and w.ex._want_fill
    whole(w)


def test_a_decode_at_the_gate_gets_what_was_copied_but_never_a_booked_place():
    w = world()
    w.ex.grow(HIGH)
    fill(w, 5)
    w.ex.clock = lambda: 100.0
    w.ex._fill_job["stop"].set()
    w.ex._fill_job["finished"].wait(5.0)
    assert w.ex._fill_settle("grow", keep=True) is None
    w.ex._fill_grow_hold_begin("finishing a batch")
    assert "retry" in w.ex._fill_held_for_room()
    w.ex._gate_active = True
    assert w.ex._fill_held_for_room() is None
    w.ex._pf2b_rows = {0: 1}
    assert "PF2b rows booked" in w.ex._fill_held_for_room()
    w.ex._pf2b_rows = None
    was = hosts(w)
    assert w.ex.fill_free() is not None and hosts(w) == was + 6 * BATCH


def test_copies_that_are_still_on_their_way_are_waited_for_ahead_of_the_plan(monkeypatch):
    """The batches are issued, the card is not through with them: the grow asks their event once and only then reads what landed."""
    class Ev:
        waited = 0

        def query(self):
            return self.waited > 0

        def synchronize(self):
            self.waited += 1

    evs = []

    class Lane(ke._FillLane):
        def record(self):
            evs.append(Ev())
            return evs[-1]

        def order_after(self, ev):
            assert ev is evs[-1]

    monkeypatch.setattr(ke, "_FillLane", Lane)
    checked = ke.HostKvElastic._fill_checked
    monkeypatch.setattr(ke.HostKvElastic, "_fill_checked", lambda self, job: (evs[-1].query() or pytest.fail("read before it was there")) and checked(self, job))
    monkeypatch.setenv("FLLIPER_FORMHP_KV_HEAT_LADDER", "0")
    w = world()
    w.ex.grow(HIGH)
    fill(w, 5)
    w.ex.grow(HIGH)
    assert evs[-1].waited == 1 and hosts(w) == 4 * LAYERS + 6 * BATCH
    whole(w)


# -- the order --------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_every_layers_hottest_first_and_the_rows_that_came_back_last(monkeypatch):
    part = lambda l, first: (l, [(100 * l + s, s, s) for s in range(first, first + 2)])  # noqa: E731
    jobs = [part(0, 0), part(0, 2), part(0, 4), part(1, 0), part(1, 2), part(2, 6)]
    assert [(l, p[0][2]) for l, p in ke.fill_order(jobs)] == [(0, 0), (1, 0), (2, 6), (0, 2), (1, 2), (0, 4)]
    assert [(l, p[0][2]) for l, p in ke.fill_order(jobs, {0: 4, 1: 3, 2: 0})] == [(0, 0), (1, 0), (0, 2), (0, 4), (1, 2), (2, 6)]
    monkeypatch.setenv("FLLIPER_FORMHP_KV_HEAT_LADDER", "0")                            # every layer gives up the same depth
    w = world(hosts=1)
    w.ex.grow(HIGH)
    fill(w, 5)
    w.ex.grow(HIGH)
    tiers = np.asarray(w.mirror.tier_of)
    assert [int((tiers[l] == H).sum()) for l in range(LAYERS)] == [5, 5, 5]             # six batches of two over three layers, not the first layer's six
    for l in range(LAYERS):
        cold = [w.heat[l][e] for e in range(1, EXPERTS) if tiers[l][e] == C]
        assert min(w.heat[l][e] for e in range(1, EXPERTS) if tiers[l][e] == H) > max(cold)


def test_rows_that_had_their_pages_do_not_wait_for_the_map_up():
    pipe, stop, rows0 = ke._MapPipe([0, 1]), threading.Event(), {0: 4, 1: 4}
    old, new = (1, [(7, 7, 2), (8, 8, 3)]), (1, [(9, 9, 3), (10, 10, 4)])
    assert ke.fill_pages_ready(pipe, old, rows0, stop) and pipe.waits == 0
    got = []
    t = threading.Thread(target=lambda: got.append(ke.fill_pages_ready(pipe, new, rows0, stop)))
    t.start()
    time.sleep(0.02)
    assert not got
    pipe.layer_done(1)
    t.join(2.0)
    assert got == [True] and not ke.fill_pages_ready(ke._MapPipe([1]), new, None, types.SimpleNamespace(is_set=lambda: True))
    pipe.failed = True
    assert not ke.fill_pages_ready(pipe, old, rows0, stop)


def test_a_thread_that_waits_for_pages_sees_a_stop_at_once():
    pipe, stop = ke._MapPipe([0]), threading.Event()
    done = []
    t = threading.Thread(target=lambda: done.append((ke.fill_pages_ready(pipe, (0, [(1, 1, 1)]), None, stop), time.perf_counter())))
    t.start()
    time.sleep(0.01)
    t0 = time.perf_counter()
    stop.set()
    pipe.wake()
    t.join(2.0)
    assert done[0][0] is False and done[0][1] - t0 < 0.03


# -- one record -----------------------------------------------------------------------------------------------------------------------------------------------------------
def test_one_record_names_an_expert_once():
    kept, landed = [(0, 1, H, 5, -1), (0, 2, H, 6, -1), (1, 3, H, 7, -1), (1, 4, H, 8, -1)], [(0, 1, 11), (0, 2, 12), (1, 3, 13), (1, 4, 14)]
    grow = [(0, 2, H, 0, -1), (1, 3, C, -1, 13), (1, 4, C, -1, 40), (0, 9, C, -1, 19)]
    cells, stays = ke.fill_kept_merge(kept, landed, grow)
    assert cells == [(0, 1, H, 5, -1), (0, 2, H, 0, -1), (1, 4, C, -1, 40), (0, 9, C, -1, 19)]      # moved on; back where it came from (the map says so already); back into another row; the grow's own
    assert stays == [(0, 1, 11), (0, 2, 12)]


def test_the_switch_is_known_everywhere(monkeypatch):
    from flliper.srt import environ, formhp_pf2b_switches as SW

    assert "FLLIPER_FORMHP_FILL_KEEP" in SW.NAMES and environ.envs.FLLIPER_FORMHP_FILL_KEEP.get() is True and ke.fill_keep_on()
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_KEEP", "0")
    assert not ke.fill_keep_on()
