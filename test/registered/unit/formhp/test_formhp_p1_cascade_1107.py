# SPDX-License-Identifier: Apache-2.0
"""formhp-p1cascade-1107 (Plan 5K P1, host part): the swap cascade of a five-card form stays alive.

Boots 230v5k..l (07.11., 4 of 4): ``FORMHP-SWAP DISABLED (state staging_up, job 1): RuntimeError: direct lanes: no allocation of layer 0 on
seat 2 @ formhp_swap_direct.py:906:_layout <- _ft_layer <- _moves_build <- _read_moves <- read_fields`` ~2 min after READY, jobs=0 for the rest
of the boot, the 5090 computes ~6 (bs1) / ~29 (bs6) experts per layer instead of 33 / 93.

(1) a seat WITHOUT a lane (mail-only / laneless) is never named a direct leg (PREPARE, DOWN write, audit read);
(2) an error of one seat's lane locks THAT seat (FORMHP-SWAP SEAT-OFF, tier STATIC), never the cascade;
(3) TIER-COST per card class. CPU only."""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import STATIC_CLASS, tier_class_table  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

L, E = 3, 20
SEAT_TIERS = {1: 0, 2: 1, 4: 2, 5: 3}   # two 3080-class lane seats, two external seats (tier codes 4 / 5)


@pytest.fixture
def env(monkeypatch):
    for k in (sc.STATIC_SEATS_ENV, sc.SEAT_OFF_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_RING_ADAPT", "0")
    return monkeypatch


def _lanes(seats=(0, 1)):
    """DirectLanes of the 3080 seats only (the V100 seats have no allocation here: layouts are keyed by the BAR1 seat list)."""
    lay = {s: {l: {"w13": (16, 8)} for l in range(L)} for s in seats}
    return sd.DirectLanes(lay, write=lambda *a: None, read=lambda *a: None, fence=lambda s: None, sync=lambda d: None)


def _driver(tier_class, bar=None, mail_only=frozenset()):
    """A real CascadeSwapDriver shell (its methods run as in production) with the attributes the tested paths read."""
    codes = (TIER_HOST, 1, 2, 4, 5)
    tier_of = np.array([[codes[e % 5] for e in range(E)] for _ in range(L)], np.int32)
    slot_of = np.array([[e // 5 for e in range(E)] for _ in range(L)], np.int32)
    heat = np.array([[float(e) for e in range(E)] for _ in range(L)])
    rows = {"n": 0}

    def cpu_row_for(l, e, taken):
        rows["n"] += 1
        return 100 + rows["n"], False

    d = object.__new__(sc.CascadeSwapDriver)
    d.settings = types.SimpleNamespace(ring_slots=2)
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of), heat=heat,
                                       cfg=types.SimpleNamespace(pinned={}, tier_class=tuple(tier_class)),
                                       tuner=types.SimpleNamespace(tier_class={t: int(c) for t, c in enumerate(tier_class)}))
    d.seat_of_tier = dict(SEAT_TIERS)
    d._spare_counts = lambda tier: np.zeros(L, np.int64)
    d._cpu_row_for = cpu_row_for
    d.mailbox = types.SimpleNamespace(bar=bar)
    d.mail_only_seats = frozenset(mail_only)
    d.seats_off = frozenset()
    d.skips = {}
    d.disabled = None
    d.job, d.state = None, d.IDLE
    d._in_commit, d._commit_dirty, d._prerow = False, False, None
    d._cancel = False
    d._bg_error = d._up_error = None
    d._prerow_drop = lambda why: None
    d._plan_cancel = lambda: None
    d._up_idle = lambda: True
    return d


def _staging(d, state=None):
    import threading

    d.job = types.SimpleNamespace(id=1)
    d.state = state or d.STAGING_UP
    d._done = threading.Event()
    d._done.set()
    d._tick_ev = threading.Event()
    return d


def _seat_error(seat=2):
    try:
        _lanes()._layout(seat, 0)
    except sd.SeatLaneError as exc:
        return exc
    raise AssertionError("no SeatLaneError")


# ======================================================================================================================================
# (1) the lanes know their seats; a laneless seat is never named a direct leg
# ======================================================================================================================================
def test_lane_error_is_the_old_message_and_names_the_seat():
    exc = _seat_error(2)
    assert isinstance(exc, RuntimeError) and exc.seat == 2
    assert "direct lanes: no allocation of layer 0 on seat 2" in str(exc)         # the 230v5l text, unchanged
    lanes = _lanes()
    assert lanes.has_seat(0) and lanes.has_seat(1) and not lanes.has_seat(2) and not lanes.has_seat(3)
    assert sc.seat_has_lane(lanes, 1) and not sc.seat_has_lane(lanes, 2)
    assert sc.seat_has_lane(object(), 7)                                            # lanes without the question: as before


def _prepare_world(d, items):
    sent = []
    d.job = types.SimpleNamespace(id=7, flip=True, up=items, bup=[], cup_direct=set())
    d.control = types.SimpleNamespace(send=lambda cells, digest, kind, job: sent.append(np.asarray(cells)))
    d.live_map = None
    d._note_record = lambda: None
    return sent


def test_prepare_names_direct_only_for_seats_with_a_lane(env, monkeypatch):
    """Before: every CPU-bound UP item of a flip job got DIRECT_K0 -- seat 2's first read raised (230v5l job 1)."""
    monkeypatch.setattr(sc, "tier_map_digest", lambda m: 0)
    d = _driver(tier_class_table(4, ()), bar=_lanes(), mail_only={2, 3})
    #        (seat, k, layer, expert, peer, spare, dest tier, dest addr)
    items = [(0, 0, 0, 5, 1, 0, TIER_CPU, 101), (2, 0, 0, 3, 4, 0, TIER_CPU, 102), (3, 1, 0, 4, 5, 0, TIER_CPU, 103)]
    sent = _prepare_world(d, items)
    d._send_prepare()
    assert d.job.cup_direct == {(0, 5)}                       # seat 0 (a 3080 with a lane); seats 2 / 3 go through the host mailbox
    cells = sent[0]
    k = {int(c[1]): int(c[4]) for c in cells}                  # expert -> k
    assert k[5] >= sd.DIRECT_K0 and k[3] < sd.DIRECT_K0 and k[4] < sd.DIRECT_K0


def test_prepare_does_not_depend_on_the_mail_only_set_alone(env, monkeypatch):
    """The lanes decide, not only the driver's mail-only set: a seat the lanes do not know (a swapping seat nobody listed) is mailbox too."""
    monkeypatch.setattr(sc, "tier_map_digest", lambda m: 0)
    d = _driver(tier_class_table(4, ()), bar=_lanes(), mail_only=frozenset())
    sent = _prepare_world(d, [(1, 0, 0, 6, 2, 0, TIER_CPU, 101), (2, 0, 0, 3, 4, 0, TIER_CPU, 102)])
    d._send_prepare()
    assert d.job.cup_direct == {(0, 6)}
    assert sent


def test_three_card_prepare_is_unchanged(env, monkeypatch):
    monkeypatch.setattr(sc, "tier_map_digest", lambda m: 0)
    d = _driver(tier_class_table(2, ()), bar=_lanes())
    _prepare_world(d, [(0, 0, 0, 5, 1, 0, TIER_CPU, 101), (1, 0, 0, 6, 2, 0, TIER_CPU, 102)])
    d._send_prepare()
    assert d.job.cup_direct == {(0, 5), (0, 6)}


def test_peer_cpu_direct_asks_the_seat():
    lanes = _lanes()
    assert sc._peer_cpu_direct(lanes) and sc._peer_cpu_direct(lanes, 0) and not sc._peer_cpu_direct(lanes, 2)


# ======================================================================================================================================
# (2) one seat's error locks that seat
# ======================================================================================================================================
def test_a_seat_lane_error_locks_only_that_seat(env, caplog):
    d = _staging(_driver(tier_class_table(4, ())))
    exc = _seat_error(2)
    assert sc.static_partner_tiers(d) == frozenset()
    with caplog.at_level(logging.ERROR):
        d._disable(exc)
    assert d.disabled is None                                  # the cascade lives
    assert d.state == d.IDLE and d.job is None                 # the job is dropped (staging changed no map)
    assert d.seats_off == frozenset({2}) and d.skips["seat_off"] == 1
    assert sc.static_partner_tiers(d) == frozenset({4})        # ONE concept: the tier is STATIC now (class table + tuner copy)
    assert d.executor.cfg.tier_class[4] == STATIC_CLASS and d.executor.tuner.tier_class[4] == STATIC_CLASS
    assert d.executor.cfg.tier_class[1] == 1 and d.executor.cfg.tier_class[2] == 1 and d.executor.cfg.tier_class[5] == 1
    line = [r.getMessage() for r in caplog.records if sc.SEAT_OFF_MARK in r.getMessage() and "seat=2" in r.getMessage()]
    assert len(line) == 1 and "tier=4" in line[0] and "job 1 dropped in staging_up" in line[0]
    assert "formhp_swap_direct.py:" in line[0] and "_layout" in line[0]        # named with the raising line
    assert not [r for r in caplog.records if "FORMHP-SWAP DISABLED" in r.getMessage()]


def test_the_locked_seat_is_never_a_ring_card_again(env):
    d = _staging(_driver(tier_class_table(4, ())))
    srcs = lambda: {int(m[2]) for m in sc.CascadeSwapDriver._ring_moves(d, lambda seat: True)}   # noqa: E731
    assert srcs() == {TIER_HOST, 1, 2, 4, 5}
    d._disable(_seat_error(2))
    assert srcs() == {TIER_HOST, 1, 2, 5}                      # tier 4 gone, the V100-class neighbour tier 5 keeps swapping
    d._disable(_staging(d) and _seat_error(3))
    assert d.seats_off == frozenset({2, 3}) and srcs() == {TIER_HOST, 1, 2}
    assert d.disabled is None


def test_staging_down_is_recovered_too(env):
    d = _staging(_driver(tier_class_table(4, ())), state=None)
    d.state = d.STAGING_DOWN
    d._disable(_seat_error(2))
    assert d.disabled is None and d.seats_off == frozenset({2})


@pytest.mark.parametrize("state", ["PREPARED", "COMMITTING"])
def test_a_published_record_is_never_dropped(env, state):
    d = _staging(_driver(tier_class_table(4, ())))
    d.state = getattr(d, state)
    d._disable(_seat_error(2))
    assert d.disabled is not None and "no allocation of layer 0 on seat 2" in d.disabled   # the old whole-cascade disable
    assert d.seats_off == frozenset()


def test_inside_the_commit_and_with_a_worker_in_flight_the_old_disable_stays(env):
    d = _staging(_driver(tier_class_table(4, ())))
    d._in_commit = True
    d._disable(_seat_error(2))
    assert d.disabled is not None and d.seats_off == frozenset()
    d2 = _staging(_driver(tier_class_table(4, ())))
    d2._done.clear()
    d2._done.wait = lambda t=None: False
    d2._disable(_seat_error(2))
    assert d2.disabled is not None


def test_other_errors_and_unknown_seats_still_disable(env):
    d = _staging(_driver(tier_class_table(4, ())))
    d._disable(RuntimeError("something else"))
    assert d.disabled is not None
    d2 = _staging(_driver(tier_class_table(4, ())))
    d2._disable(_seat_error(9))                                 # a seat the driver has no tier for
    assert d2.disabled is not None and d2.seats_off == frozenset()


def test_the_cause_chain_is_followed(env):
    d = _staging(_driver(tier_class_table(4, ())))
    try:
        try:
            _lanes()._layout(2, 0)
        except sd.SeatLaneError as inner:
            raise ValueError("wrapped by a worker") from inner
    except ValueError as outer:
        d._disable(outer)
    assert d.disabled is None and d.seats_off == frozenset({2})


def test_switch_off_is_the_old_disable(env):
    env.setenv(sc.SEAT_OFF_ENV, "0")
    d = _staging(_driver(tier_class_table(4, ())))
    d._disable(_seat_error(2))
    assert d.disabled is not None and d.seats_off == frozenset()
    assert d.executor.cfg.tier_class == tier_class_table(4, ())


def test_data_mismatch_stays_a_whole_cascade_disable():
    """A corruption signal is not a lane-layout question: the CHECKSUM MISMATCH raises are plain RuntimeError."""
    import inspect

    src = inspect.getsource(sd.DirectLanes)
    assert "raise SeatLaneError(int(seat), f\"direct lanes: no allocation" in src
    assert "raise SeatLaneError(int(seat), f\"FORMHP-SWAP-P2P-CHECKSUM" not in src


def test_set_tier_static_changes_the_class_once():
    ex = types.SimpleNamespace(cfg=types.SimpleNamespace(tier_class=tier_class_table(4, ())))
    assert sc.set_tier_static(ex, 5) is True and ex.cfg.tier_class[5] == STATIC_CLASS
    assert sc.set_tier_static(ex, 5) is False and sc.set_tier_static(ex, 99) is False


def test_on_line_and_feature_effect(env, caplog):
    from flliper.srt import feature_effect as fe

    d = _staging(_driver(tier_class_table(4, ())))
    caplog.set_level(logging.INFO)
    d._disable(_seat_error(2))
    f = fe._FEATURES.get(sc.P1_FE)
    assert f is not None and f.hyp.metric == "host_experts_med" and f.hyp.lower_is_better is False
    # the summary window books jobs/min, the seats off, and the recorder's host experts
    rec = tc.TierCostRecorder("k", layers=2, top_k=1, max_decode_rows=8, every=1, path="/nonexistent/x.json")
    rec.last_host_stats = (31.0, 40)
    tc.arm(rec)
    try:
        d.jobs_done = 5
        d._p1_effect(60.0, 2)
    finally:
        tc.disarm()
    d.skips["commit_first_now"] = 2
    assert f.counters.get("jobs") == 3.0 and f.counters.get("seats_off_now") == 1.0


# ======================================================================================================================================
# the tuner's clock feed must not die on a STATIC partner (class 3)
# ======================================================================================================================================
def test_tuner_clock_feed_survives_a_static_partner():
    from flliper.srt.layers.moe.formhp_swap_tune import SwapTuner

    tcl = {t: int(c) for t, c in enumerate(tier_class_table(4, (2, 3)))}
    lk = {"n": 0}

    def lookups():
        lk["n"] += 100
        return {0: lk["n"], 1: lk["n"], 2: lk["n"], 3: lk["n"], 4: lk["n"], 5: lk["n"]}   # the static tiers 4 / 5 have lookups

    t = SwapTuner(sc.CascadeSettings(), layers=4, lookups_fn=lookups, tier_class=tcl)
    t.rounds = 10
    t.on_clock({"span_ms": 20.0, "host_tier_ms": 5.0, "peer_rtt_layer_us": 150.0, "cpu_rtt_layer_us": 600.0, "layers": 4})
    t.rounds = 20
    t.on_clock({"span_ms": 20.0, "host_tier_ms": 5.0, "peer_rtt_layer_us": 150.0, "cpu_rtt_layer_us": 600.0, "layers": 4})   # KeyError: 3 before
    assert t.clock_samples >= 1


# ======================================================================================================================================
# (3) TIER-COST per card class
# ======================================================================================================================================
class _Card:
    def __init__(self, kernel="marlin", act="bf16", link=0.0):
        self.kernel, self.act_dtype, self.link_gbs = kernel, act, link


CARDS = [_Card(), _Card(), _Card("sm70_nvfp4_fp16", "fp16", 11.1), _Card("sm70_nvfp4_fp16", "fp16", 3.3)]


def test_card_classes_are_generic_properties_not_names():
    assert [tc.card_class(c) for c in CARDS] == ["marlin/bf16", "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"]
    assert tc.peer_classes_of(CARDS) == {1: "marlin/bf16", 2: "marlin/bf16", 4: "sm70_nvfp4_fp16/fp16", 5: "sm70_nvfp4_fp16/fp16/slowlink"}
    assert tc.peer_classes_of(CARDS[:2]) == {}                         # the three-card form: one class -> the pooled fit


def _recorder(classes=True, Lyr=6, prev=None):
    return tc.TierCostRecorder("k", layers=Lyr, top_k=1, max_decode_rows=200, every=1, previous=prev, path="/nonexistent/tc.json",
                               peer_classes=tc.peer_classes_of(CARDS) if classes else None)


def _drive(rec, rng, lines=12, Lyr=6):
    """Every line: per layer the 3080 class touches d3 experts (time 60 + 6 d3), the late class d4 (time 150 + 14 d4), pooled rtt = the latest."""
    for _ in range(lines):
        rows, tiers = [], []
        legs = {"seat_n_layers": list(range(Lyr)), "seat_n": []}
        pooled = []
        for l in range(Lyr):
            d3, d4, d5 = int(rng.integers(3, 20)), int(rng.integers(3, 20)), int(rng.integers(2, 10))
            row = np.zeros(128)
            tier = np.zeros(128, np.int64)
            tier[:] = TIER_CPU
            idx = 0
            for t, n in ((1, d3), (2, max(1, d3 - 1)), (4, d4), (5, d5), (TIER_HOST, int(rng.integers(5, 30))),
                         (TIER_CPU, int(rng.integers(2, 12)))):
                for _k in range(n):
                    row[idx] = 1.0
                    tier[idx] = t
                    idx += 1
            rec.on_row(l, row, tier)
            s0, s1 = 60.0 + 6.0 * d3, 60.0 + 6.0 * max(1, d3 - 1)
            s2, s3 = 150.0 + 14.0 * d4, 220.0 + 30.0 * d5
            legs["seat_n"].append([s0, s1, s2, s3])
            pooled.append(max(s0, s1, s2, s3) * 1e3)
        rec.on_clock([pooled], [[500e3] * Lyr], [4e6 + 1e5 * l for l in range(Lyr)], seat_legs=[legs])
    return rec


def test_classes_are_fitted_on_their_own_seats_and_the_reference_is_not_polluted():
    rng = np.random.default_rng(5)
    rec = _drive(_recorder(), rng)
    ent = rec.entry()
    assert ent is not None and ent["peer_ref_class"] == "marlin/bf16"
    ref = ent["peer"]
    assert abs(ref["per_expert_us"] - 6.0) < 0.6 and abs(ref["fixed_us"] - 60.0) < 8.0          # the 3080s' own cost
    cl = tc.class_costs(ent)
    assert set(cl) == {"marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"}
    assert abs(cl["sm70_nvfp4_fp16/fp16"][1] - 14.0) < 1.5 and abs(cl["sm70_nvfp4_fp16/fp16/slowlink"][1] - 30.0) < 3.0
    assert cl["sm70_nvfp4_fp16/fp16/slowlink"][0] > cl["sm70_nvfp4_fp16/fp16"][0] > cl["marlin/bf16"][0]   # the slow link has the dearest fixed part
    pooled = _drive(_recorder(classes=False), np.random.default_rng(5)).entry()["peer"]               # the old form on the same data
    assert pooled["per_expert_us"] > 2 * ref["per_expert_us"] or pooled["fixed_us"] > 2 * ref["fixed_us"]  # the pollution this removes


def test_three_card_form_is_byte_identical_to_the_pooled_fit():
    rng = np.random.default_rng(9)
    a = _drive(_recorder(classes=False), rng).entry()
    assert "peer_classes" not in a and "peer_ref_class" not in a and set(a) >= {"host", "peer", "cpu"}
    assert tc.class_costs(a) == {}


def test_multi_class_without_seat_legs_keeps_the_pooled_peer_fit():
    rng = np.random.default_rng(11)
    rec = _recorder()
    for _ in range(12):
        for l in range(6):
            n = int(rng.integers(2, 30))
            tier = rng.choice([TIER_HOST, 1, 2, 4, 5, TIER_CPU], size=n)
            rec.on_row(l, np.ones(n), tier)
        rec.on_clock([[(150.0 + 7 * i) * 1e3 for i in range(6)]], [[(400.0 + 30 * i) * 1e3 for i in range(6)]],
                     [4e6 + 3e5 * rng.random()])                          # no seat legs (the call site not wired / a replay without them)
    ent = rec.entry()
    assert ent is not None and "peer_classes" not in ent and ent["peer"]["status"] in ("fit", "kept")


def test_the_store_roundtrip_carries_the_class_sums(tmp_path):
    rng = np.random.default_rng(13)
    p = str(tmp_path / "tc.json")
    rec = _drive(_recorder(), rng)
    rec.path = p
    assert rec.publish() is not None
    prev = tc.lookup("k", p)
    assert prev is not None and "peer_classes" in prev
    nxt = tc.TierCostRecorder("k", layers=6, top_k=1, max_decode_rows=200, every=1, previous=prev, path=p,
                              peer_classes=tc.peer_classes_of(CARDS))
    assert all(nxt.carried[k] >= 0 for k in nxt.keys) and nxt.fits["peer:sm70_nvfp4_fp16/fp16"].n >= 0
    costs = tc.costs_from_entry(prev, "k", p)            # the planner's reference costs stay the 3080 class
    assert costs.peer_us > 0 if hasattr(costs, "peer_us") else True


def test_recorder_for_reads_the_classes_from_the_card_description(monkeypatch):
    from flliper.srt import formhp_topology as topo

    monkeypatch.setenv(topo.PEER_CARDS_ENV,
                       "name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
                       "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:14:00.0;"
                       "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:11:00.0")
    boot = types.SimpleNamespace(inputs=types.SimpleNamespace(budgets_mib=(31000, 19000, 19000, 14000, 14000)))
    got = tc._classes_from_env(boot)
    assert got == {1: "marlin/bf16", 2: "marlin/bf16", 4: "sm70_nvfp4_fp16/fp16", 5: "sm70_nvfp4_fp16/fp16/slowlink"}
    monkeypatch.delenv(topo.PEER_CARDS_ENV)
    assert tc._classes_from_env(boot) == {}


# ======================================================================================================================================
# T2 #11: the first COMMIT part of a staged job goes out at once (the cadence stays for the parts that follow)
# ======================================================================================================================================
def _cadence_driver(state):
    d = _driver(tier_class_table(4, ()))
    d.state = state
    d.job = types.SimpleNamespace(id=1)
    d.ticks = 100
    d._last_record_tick = 99           # one boundary since the last record: the cadence (12) says "not yet"
    d._replay_tick = True
    d._flush, d.hold = False, None
    d._everything = lambda job=None: False
    return d


def test_the_first_commit_part_of_a_staged_job_is_due_at_once(env):
    env.delenv("FLLIPER_FORMHP_SWAP_COMMIT_FIRST_NOW", raising=False)
    env.delenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", raising=False)
    d = _cadence_driver(None)
    d.state = d.STAGING_UP
    for _ in range(5):                                                                # post-wait, tick, repeats after a refusal ask again
        assert d._commit_due() is True
    assert "commit_first_now" not in d.skips                                          # asking books nothing (review A2)
    d.records_sent = 3
    d._commit_body = lambda: setattr(d, "records_sent", 3)                            # refused: no record went out
    d._commit()
    assert "commit_first_now" not in d.skips
    d._commit_body = lambda: setattr(d, "records_sent", int(d.records_sent) + 1)      # the first part really goes out
    d._commit()
    d._commit()                                                                       # a second call of the same job books nothing more
    assert d.skips["commit_first_now"] == 1
    d2 = _cadence_driver(None)
    d2.state = d2.COMMITTING
    assert d2._commit_due() is False                                                  # the parts that follow keep the cadence
    d2._last_record_tick = 80
    assert d2._commit_due() is True


def test_commit_first_now_switch_off_waits_for_the_cadence(env):
    env.setenv("FLLIPER_FORMHP_SWAP_COMMIT_FIRST_NOW", "0")
    env.delenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", raising=False)
    d = _cadence_driver(None)
    d.state = d.STAGING_UP
    assert d._commit_due() is False


# ======================================================================================================================================
# T2 #12: the paced staging wakes when the link turns free, not only at the next round boundary
# ======================================================================================================================================
from flliper.srt.layers.moe import formhp_link_pace as lp  # noqa: E402


def _sampler(rates):
    """A LinkSampler over fake NVML reads: ``rates`` is a list the test mutates -> (tx, rx) GB/s of the host and one peer."""
    cards = {"host": "h", "peer1": "p"}
    s = lp.LinkSampler(cards, read=lambda h: (rates[0], rates[1]), ceiling=lambda h, c: 20.0, period_s=0.05)
    return s


def test_sampler_fires_wake_on_the_free_edge_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC", "0.5")
    rates = [15.0, 15.0]                        # busy: above half of 20 GB/s
    s = _sampler(rates)
    hits = []
    s.wake = lambda: hits.append(1)
    s.sample_once()
    assert hits == []                           # busy, no edge
    rates[:] = [1.0, 1.0]
    s.sample_once()
    assert len(hits) == 2 and s.wakes == 2      # busy -> free: one wake per stage (down, up)
    s.sample_once()
    s.sample_once()
    assert s.wakes == 2                         # free -> free: the level fires nothing
    rates[:] = [15.0, 1.0]                      # TX busy on both cards: down (the host's TX) and up (the peer's TX) busy
    s.sample_once()
    rates[:] = [1.0, 1.0]
    s.sample_once()
    assert s.wakes == 4                         # both stages turned free again: two more edges


def test_paced_staging_wakes_on_a_free_link_instead_of_waiting_for_the_boundary(env):
    import threading
    import time

    env.setenv("FLLIPER_FORMHP_SWAP_WALL_DUTY", "0")
    env.setenv("FLLIPER_FORMHP_SWAP_LINK_PACE", "1")
    d = _driver(tier_class_table(4, ()))
    d.settings = types.SimpleNamespace(lfu=False, stage_budget_ms=0.5, background=True, stage_idle_s=3.0)
    d.pace_waits = 0
    d._tick_ev = threading.Event()
    d._cancel = False
    d.job = None
    d._staging_urgent = lambda urgent: False
    calls = {"n": 0}

    class _Smp:
        def free(self, stage):
            calls["n"] += 1
            return calls["n"] >= 2         # the first look (before the clear) says busy, the second (after it) says free: the edge came in between

    d._link_sampler = lambda: _Smp()
    done = []

    def fn(it):
        time.sleep(0.003)                  # more than the 0.5 ms budget: the next unit hits the pace wait
        done.append(it)

    t0 = time.perf_counter()
    d._paced([1, 2], fn, link="up")
    assert done == [1, 2] and time.perf_counter() - t0 < 1.0     # not stage_idle_s (3 s) for a boundary that never comes
    assert d.link_wake_hits == 1 and d.pace_waits == 1


# ======================================================================================================================================
# the cold experts: a hot expert on a CPU RESERVE row is lifted by the heat ladder once the cascade lives; STATIC partners are not touched
# ======================================================================================================================================
def test_a_hot_cpu_row_expert_is_promoted_and_static_partners_are_left_alone():
    tcl = tier_class_table(4, (2, 3))           # tiers 4 / 5 STATIC
    tier_row = [0, 0, 0, 0, 1, 1, 2, 2, 4, 4, 5, 5, 3, 3]
    heat = np.array([50.0, 60.0, 70.0, 80.0, 40.0, 45.0, 30.0, 35.0, 5.0, 6.0, 4.0, 3.0, 9000.0, 1.0])
    st = sc.CascadeSettings()
    plans = sc.plan_cascade_layer(heat, 10.0, tier_row, st, tier_class=tcl, class_pairs=sc.ADJACENT_CLASS_PAIRS)
    assert plans, "the cascade planned nothing for a 9000-lookup expert on the CPU tier"
    assert any(int(p.promote) == 12 and int(p.promote_from) == TIER_CPU for p in plans)       # the hot CPU-row expert goes up
    assert all(int(p.promote_from) not in (4, 5) and int(p.demote_from) not in (4, 5) for p in plans)   # STATIC tiers are no source / victim


def test_partner_free_homes_counts_only_swapping_tiers_above_the_ring_seed(env):
    d = _driver(tier_class_table(4, (2, 3)))
    spare = {TIER_HOST: np.zeros(L, np.int64), 1: np.full(L, 5), 2: np.full(L, 2), 4: np.full(L, 50), 5: np.full(L, 50)}
    d._spare_counts = lambda tier: spare[int(tier)]
    assert d.partner_free_homes() == {1: 3 * L, 2: 0}                  # tiers 4 / 5 are STATIC: their places are nobody's target


def test_on_line_names_the_switches_and_the_effect(env):
    line = sc.p1_on_line()
    assert line.startswith("FORMHP-SWAP SEAT-OFF on:") and "swap-cascade-p1" in line and "FLLIPER_FORMHP_SWAP_SEAT_OFF=1" in line
    assert "COMMIT_FIRST_NOW=1" in line
    env.setenv(sc.SEAT_OFF_ENV, "0")
    env.setenv("FLLIPER_FORMHP_SWAP_COMMIT_FIRST_NOW", "0")
    off = sc.p1_on_line()
    assert "SEAT_OFF=0 (OFF)" in off and "COMMIT_FIRST_NOW=0(OFF)" in off


# ======================================================================================================================================
# the measured per-class speed reaches the planner (peer_margin_scale / peer_bw), as an event, never for a STATIC tier
# ======================================================================================================================================
def test_measured_scale_needs_per_lookup_evidence_the_per_expert_fits_alone_give_none():
    """formhp-classcost-lookup-1107: the per-DISTINCT route is gone (230v7e: it priced the V100 below the 3080 at d <= 5); the per-lookup scale is tested in
    test_formhp_classcost_lookup_1107 / test_formhp_cascade_x4cost_1107."""
    rec = _drive(_recorder(), np.random.default_rng(5))
    cost = rec.class_window_costs()
    assert cost is not None and set(cost) == {"marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"}      # the window costs stay as information
    assert cost["marlin/bf16"] < cost["sm70_nvfp4_fp16/fp16"] < cost["sm70_nvfp4_fp16/fp16/slowlink"]
    assert rec.measured_scale() is None and rec.scale_detail() is None
    assert _recorder().measured_scale() is None
    assert _drive(_recorder(classes=False), np.random.default_rng(5)).measured_scale() is None


def test_the_driver_takes_the_measured_scale_and_leaves_static_tiers_alone(env, caplog):
    d = _driver(tier_class_table(4, (3,)))                              # seat 3 (tier 5) STATIC
    d.executor.peer_margin_scale = {4: 0.7, 5: 0.3}                      # the boot's link-rate guess
    caplog.set_level(logging.INFO)
    assert d.on_measured_scale({1: 1.0, 2: 1.0, 4: 0.4, 5: 0.2}, {"a": 100.0}) is True
    assert d.executor.peer_margin_scale == {1: 1.0, 2: 1.0, 4: 0.4} and d.executor.peer_bw == {1: 1.0, 2: 1.0, 4: 0.4}
    assert [r for r in caplog.records if "FORMHP-SWAP-TIER-SCALE" in r.getMessage()]
    assert d.on_measured_scale({1: 1.0, 2: 1.0, 4: 0.41}, {}) is False   # < 5 %: stored, no new line, no change count
    assert d.skips["scale_updates"] == 2 and d.skips["scale_changes"] == 1
    env.setenv("FLLIPER_FORMHP_SWAP_MEASURED_SCALE", "0")
    assert d.on_measured_scale({4: 0.1}, {}) is False and d.executor.peer_margin_scale[4] == 0.41


def test_publish_hands_no_scale_to_a_subscriber_without_per_lookup_evidence(tmp_path):
    got = []
    tc.subscribe(lambda scale, costs: got.append(dict(scale)))
    try:
        rec = _drive(_recorder(), np.random.default_rng(5))
        rec.path = str(tmp_path / "tc.json")
        got.clear()
        assert rec.publish() is not None
    finally:
        tc._LISTENERS.clear()
    assert got == []                                                       # no per-lookup scale yet: the planner keeps the scale it had (the event has nothing to say)


# ======================================================================================================================================
# review A1: the clock hands the seat legs to TIER-COST (the per-class fits had 0 points before)
# ======================================================================================================================================
def test_graphclock_hands_the_seat_legs_to_tier_cost(monkeypatch):
    from flliper.srt import formhp_graphclock as gc
    import test_formhp_graphclock_1026 as base   # the stamps builder of the clock tests (a sibling module, as the other formhp tests import: also works where the repo root is no package)

    got = []
    monkeypatch.setattr(tc, "publish_clock", lambda *a, **k: got.append((a, k)))
    lines = []
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=1, rank=0, seats=4, door_stats=lambda: (100, 1_000_000, 50_000, 1), emit=lines.append)
    X, Dm = base._table(3)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(Dm)
    X_stamped = clk.xchg_trace
    X_stamped[:, gc.SEATS_STAMPED] = 1
    for l in range(3):                                           # every seat saw its partial between REQ_STORED and WAIT_OK
        rs = int(X[l, gc.REQ_STORED])
        for s_ in range(4):
            clk.seat_trace[l, s_] = rs + 100_000 * (s_ + 1)
    clk.before_replay()
    clk.after_replay()
    assert got, "TIER-COST was not fed at all"
    args, kw = got[-1]
    legs = kw.get("seat_legs")
    assert legs and legs[0] and legs[0]["seat_n_layers"] == [0, 1, 2]                 # before the fix: the call had no seat_legs
    assert [round(v) for v in legs[0]["seat_n"][0]] == [100, 200, 300, 400]           # us per seat, layer 0


def test_seat_legs_reach_the_class_fits_through_publish_clock(tmp_path):
    rec = _recorder()
    tc.arm(rec)
    try:
        rng = np.random.default_rng(1)
        Lyr = 6
        for _ in range(3):
            for l in range(Lyr):
                n = int(rng.integers(8, 30))
                rec.on_row(l, np.ones(n), rng.choice([TIER_HOST, 1, 2, 4, 5, TIER_CPU], size=n))
            legs = {"seat_n_layers": list(range(Lyr)), "seat_n": [[100.0, 100.0, 300.0, 500.0]] * Lyr}
            tc.publish_clock([[200e3] * Lyr], [[400e3] * Lyr], [4e6], seat_legs=[legs])
    finally:
        tc.disarm()
    assert rec.fits["peer:sm70_nvfp4_fp16/fp16"].n > 0 and rec.fits["peer:sm70_nvfp4_fp16/fp16/slowlink"].n > 0   # 0 points before the fix


def test_a_dropped_driver_unsubscribes_itself_from_tier_cost():
    """review A3: the listener list holds weak references -- a driver that is gone does not stay alive through its bound method."""
    import gc as pygc
    import weakref

    tc._LISTENERS.clear()
    d = _driver(tier_class_table(4, ()))
    tc.subscribe(d.on_measured_scale)
    tc.subscribe(d.on_measured_scale)                          # twice: once
    assert len(tc._LISTENERS) == 1
    w = weakref.ref(d)
    del d
    pygc.collect()
    assert w() is None                                         # not kept alive by the module list
    assert tc._listeners_alive() == [] and tc._LISTENERS == []  # and the dead reference is gone from the list
