# SPDX-License-Identifier: Apache-2.0
"""formhp-roomstand-1028: the chunk room of a long fresh prompt stands BEFORE its first chunk. CPU only.

A/B on the same salted probe (bench_formb.py --skip-decode; formb154 b9ac7eed6 ``boot_..._1028_165920``, formb111 bfd0ecd62b
``boot_..._1028_172601``): no code regression, the loss is the chunk width -- most chunks ran at 1088-2624 rows / 1291-2032
tok/s. FORMHP-CHUNK-ROOM asked for the whole room at the first chunk ("give 1823 MiB ... for a 6720-row chunk") and was
refused "KV-AHEAD: 705 of 769 victim(s) have no CPU copy yet" (formb111 "1176 of 1248") for 8-9 chunks: the copies
of the previous room had gone with the RESERVE release (hold_s=5) and a prediction made at arrival has no lead time.

Pinned (CPU only, one file, plain pytest, never -n):

  * repro formb111: no long prefill pending, the release runs, then a long prompt asks for its room -- the old code released
    every standby copy and refused the room (KV-AHEAD: the chunk runs narrow); now the STANDING room (the full-cap chunk's room
    before the boot's first lend) keeps its victims' copies and the room FLIPS them (converted=0);
  * the standing room is the largest room lent within FLLIPER_FORMHP_KV_ROOM_STANDING_S; none within it = none;
  * a standing target holds no give-back for the decode (DEADBAND) and drives no ladder swap; a pending one still does;
  * a pending long prefill is priced as before (not standing); FLLIPER_FORMHP_KV_ROOM_STANDING=0 = the old prediction;
  * formb154 ``FORMHP-ROOM-HANDBACK ms=10153.6 ... why=last-chunk``: a hand-back opened at one prompt's last chunk
    is closed (INTERRUPTED) when the next long prompt reuses the lent room -- the line no longer times the reuse.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_hostram_1027 as hr  # noqa: E402
import test_formhp_swapfast_1027 as SF  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H = ke.TIER_HOST
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)  # nothing is converted on the scheduler thread
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    monkeypatch.setattr(ke, "AHEAD_ROOM_STEP", 1)  # the fake card counts bytes in hundreds
    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, *a, **k: int(rows) // 10)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_ROOM_STANDING", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_ROOM_STANDING_S", raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _world():
    """hostram's fake card: 2 layers, host experts 0..5 in slots 0..5 with standby copies in reserve rows 3..8 (as after the
    boot fill), CPU experts 9..11 in rows 0..2; arena 6 slots of 100 bytes per layer."""
    w = hr._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    w.ex.commits = lambda: 0
    w.t = t
    return w


def _fit(cap=4096):
    """The chunk fit as the scheduler holds it: the last measured free VRAM is the near-OOM line exactly, so a full-cap chunk
    lacks effective_need(cap) = cap // 10 bytes (capped at ROOM_MAX_ARENA_FRAC of the arena)."""
    return types.SimpleNamespace(cap=cap, page=64, _avail=CF.NEAR_OOM_MIB * CF.MIB, sample=None, demand_mib_per_row=None,
                                 demand_fit=lambda: None)


def _sched(waiting=(), fit=None):
    mk = lambda i, n: types.SimpleNamespace(rid=f"r{i}", origin_input_ids=[0] * n, output_ids=[], prefix_indices=[])
    return types.SimpleNamespace(chunked_req=None, waiting_queue=[mk(i, n) for i, n in enumerate(waiting)],
                                 _formhp_chunk_fit=_fit() if fit is None else fit)


_MS = types.SimpleNamespace(air_tokens=0, stage_tokens=(1000,), _smallest_holding=lambda look: 0)
_CEN = types.SimpleNamespace(used=0, incoming=0)


def _copies(ex, l):
    tier = np.asarray(ex.mirror.tier_of[l])
    return {e: r for r, e in ex.holder[l].items() if int(tier[e]) == H}


# ------------------------------------------------------------------------------------------------------------------------------
# 1. the repro: the first long prompt after a pause
# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_formb111_the_first_long_prompt_flips_its_room_instead_of_running_narrow():
    """RED on the old code: idle tick (nothing pending) -> no KV-AHEAD target -> the release takes all 12 standby copies ->
    the long prompt's room is refused 'KV-AHEAD: 4 of 4 victim(s) have no CPU copy yet' and its chunks run narrow."""
    w = _world()
    ex = w.ex
    ke.ahead_tick(_sched(), ex, _MS, _CEN, now=100.0)  # the pause before the probe: nothing pending
    ex.release_reserve(now=101.0, hold_s=5.0, every_s=0.0)
    rep = ex.release_reserve(now=107.0, hold_s=5.0, every_s=0.0)
    victims = ex._victims_for(4)
    for l in range(w.L):  # the standing room's victims kept their copies, the other rows went back to the OS
        assert set(victims[l]) <= set(_copies(ex, l)), (l, victims[l], _copies(ex, l))
    assert rep["rows"] == 4  # formhp-aheadkeep-1028: the band (coldest 2 x n_drop: e1, e3, e5, e4) keeps e5 / e4 too
    w.t["now"] = 108.0
    ch = ex.set_transient(300)  # the long prompt's first chunk asks for its room
    assert ch.direction == "grow" and ch.converted == 0 and ch.standby == ch.demoted == 4 and ex.k == 4


def test_without_the_standing_room_the_same_pause_releases_the_copies_and_refuses_the_room(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ROOM_STANDING", "0")
    w = _world()
    ex = w.ex
    ke.ahead_tick(_sched(), ex, _MS, _CEN, now=100.0)
    assert ex._ahead is None
    ex.release_reserve(now=101.0, hold_s=5.0, every_s=0.0)
    assert ex.release_reserve(now=107.0, hold_s=5.0, every_s=0.0)["rows"] == 12
    w.t["now"] = 108.0
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD: 4 of 4 victim"):
        ex.set_transient(300)


# ------------------------------------------------------------------------------------------------------------------------------
# 2. what the standing room is
# ------------------------------------------------------------------------------------------------------------------------------
def test_standing_room_is_the_largest_lend_within_the_window(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ROOM_STANDING_S", "60")
    w = _world()
    ex = w.ex
    assert ex.standing_room_bytes() is None  # no lend this boot: the caller seeds the full-cap room
    assert ke.predict_room(_sched(), ex, now=100.0) == (300, True)  # 4096 // 10 capped at 0.25 x 1200
    ex.set_transient(200)
    assert ex.standing_room_bytes(now=110.0) == 200
    assert ke.predict_room(_sched(), ex, now=110.0) == (200, True)
    assert ex.standing_room_bytes(now=161.0) == 0  # nothing lent within 60 s: no standing room, its copies may go
    assert ke.predict_room(_sched(), ex, now=161.0) == (0, True)


def test_a_pending_long_prefill_is_priced_as_before_and_is_not_standing():
    w = _world()
    ex = w.ex
    room, standing = ke.predict_room(_sched(waiting=(2048,)), ex, now=100.0)
    assert room == 2048 // 10 and standing is False
    assert ke.predict_room_bytes(_sched(waiting=(2048,)), ex) == 2048 // 10
    ke.ahead_tick(_sched(waiting=(2048,)), ex, _MS, _CEN, now=100.0)
    assert ex._ahead is not None and not ex._ahead["standing"] and "standing" not in ex._ahead["why"]


# ------------------------------------------------------------------------------------------------------------------------------
# 3. a standing target holds nothing and drives no ladder
# ------------------------------------------------------------------------------------------------------------------------------
def test_a_standing_target_holds_no_give_back_and_drives_no_ladder():
    w = _world()
    ex = w.ex
    ex.set_transient(300)
    assert ex.k == 4
    w.t["now"] += 11.0  # past the room hold window
    ex.ahead_target(3, why="standing room", standing=True)
    assert ex.ahead_victims() == {}  # the cascade's ladder does not see it
    ch = ex.set_transient(0)  # the decode gets its experts back: not held by the standing prediction
    assert ch.direction == "shrink" and ex.transient == 0 and ex.counters["room_held"] == 0
    w2 = _world()
    w2.ex.set_transient(300)
    w2.t["now"] += 11.0
    w2.ex.ahead_target(3, why="room 400")  # a PENDING prefill's prediction holds it, as before
    assert w2.ex.ahead_victims() != {}
    with pytest.raises(ke.ElasticRefused, match="a further grow is predicted"):
        w2.ex.set_transient(0)


def test_a_stage_grow_is_never_marked_standing():
    w = _world()
    ex = w.ex
    ms = types.SimpleNamespace(air_tokens=0, stage_tokens=(1000, 2000), _smallest_holding=lambda look: 1)
    ke.ahead_tick(_sched(), ex, ms, _CEN, now=100.0)  # the stage alone needs a grow: its ladder and holds stay
    assert ex._ahead is not None and ex._ahead["standing"] is False


# ------------------------------------------------------------------------------------------------------------------------------
# 4. the hand-back is not timed through the next prompt's reuse
# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_formb154_a_reused_room_closes_the_open_hand_back(caplog):
    w = _world()
    ex = w.ex
    ex.set_transient(300)
    ex.handback_start("last-chunk")  # prompt A's last chunk opens the hand-back
    with caplog.at_level("INFO", logger=ke.logger.name):
        hb = ex.handback_reuse()  # prompt B's first decision finds the room still lent
    assert hb is not None and hb["interrupted"] and ex._handback is None and ex.transient == 300
    assert any("INTERRUPTED by a new long prefill reuses the room" in r.getMessage() for r in caplog.records)
    assert ex.handback_reuse() is None  # nothing open
    ex.handback_start("prefill-done")
    ex.set_transient(0)
    if ex.lent_pending()[0]:
        # formhp-ackroom-1028 (review of 0b31e235f, qwen_last_nf_1028_8.md (3)): repaid, but lent rows still wait for their
        # fill -- a new long prefill closes the line too (before: it stayed open and timed the next request)
        assert ex.handback_reuse()["interrupted"] and ex._handback is None
    else:
        assert ex.handback_reuse() is None  # every row back: the hand-back's own check closes it


def test_chunk_fit_room_closes_the_hand_back_when_a_new_long_prompt_comes(monkeypatch):
    card = SF._Card(free_mib=9000, general_cache_mib=100)
    ex = SF._elastic(card, transient_mib=2000)
    calls = []
    ex.handback_reuse = lambda why="a new long prefill reuses the room": calls.append(why)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f = CF.ChunkFit(16384, 64)
    f._avail = card.free
    f.room(16384, 9000, decode_live=False, long_queued=False)  # B: a long rest, the held room fits it as it is
    assert calls == ["a new long prefill reuses the room"]
    calls.clear()
    f.room(16384, 0, decode_live=True, long_queued=False)  # the prefill ended: the give-back, no reuse
    assert calls == []


# ------------------------------------------------------------------------------------------------------------------------------
# 5. under agent load (formb154 ``boot_..._1028_173136``): the decode's side of the lend
# ------------------------------------------------------------------------------------------------------------------------------
def test_decode_balance_numbers_from_formb154_agent_load():
    """Line a = 744 ms, b = 120.9 ms / 1k tokens; a 15442-row rest at 1728 vs 5056 rows: 9 vs 4 chunks -> saves 5 x 744 = 3720
    ms against 0.32 x (4 x 744 + 0.1209 x 15442) = 1549 ms of the decode's extra cold share: lent."""
    saved, cost = CF.decode_balance(5, 5056, 15442, line=(744.0, 0.1209))
    assert saved == pytest.approx(3720.0) and cost == pytest.approx(0.32 * (4 * 744.0 + 0.1209 * 15442), rel=1e-6)
    assert saved > cost
    saved, cost = CF.decode_balance(2, 16384, 17000, line=(100.0, 0.5))  # tiny fixed part, steep line: refused
    assert saved <= cost
    assert CF.decode_balance(5, 5056, 15442, line=None) is None or CF.chunk_line() is not None


def test_a_decode_refuses_a_lend_that_does_not_pay_and_nothing_decoding_lends(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST", "0")  # formhp-paket-p-1104: this pins the old gates (a long rest now gets the long-rest room, test_formhp_paket_p_1104)
    card = SF._Card(free_mib=1500, general_cache_mib=100)
    ex = SF._elastic(card, transient_mib=0)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: (100.0, 0.5))
    monkeypatch.setattr(CF, "chunk_fixed_ms", lambda points=None: None)  # no room_balance: the deadband + decode decide
    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, *a, **k: int(rows) * (MIB // 4))  # 0.25 MiB per row
    f = CF.ChunkFit(16384, 64)
    f._avail = card.free
    f.room(1024, 17000, decode_live=True, long_queued=False)
    assert f.room_decode_refusals == 1 and ex.transient == 0 and "decode-balance" in f._room_said[1]
    f2 = CF.ChunkFit(16384, 64)
    f2._avail = f._avail
    f2.room(1024, 17000, decode_live=False, long_queued=False)  # nothing decodes: the original goal, the room is asked for
    assert f2.room_decode_refusals == 0 and f2._room_said is not None and "decode-balance" not in str(f2._room_said[1])


def test_repro_formb154_an_owed_rest_is_never_held_by_the_stabilization_window():
    """The hand-back closed owed (2079.5 MiB); 'DEADBAND: room kept 2079 MiB, held within the last 10 s'
    while 5 requests decoded; the rows came back. RED on the old code."""
    w = _world()
    ex = w.ex
    ex.set_transient(300)
    w.t["now"] += 2.0  # well inside the 10 s window
    ex.room_owed = True  # the prefill is done; the card could not pay the rows at the last chunk
    ch = ex.set_transient(0)
    assert ch.direction == "shrink" and ex.transient == 0


def test_repro_formb154_a_stage_grow_takes_the_owed_room_before_it_demotes_an_expert():
    """2168 MiB owed, the stage grow deferred 19 s on 432 victims, then grow 111->100 and at once shrink 100->117.
    RED on the old code: the stage grow demotes 2 experts per layer for bytes the room already freed."""
    w = _world()
    ex = w.ex
    ex.set_transient(300)  # k 6 -> 4 (slots of 100 bytes per layer, 2 layers)
    assert ex.k == 4
    ex.room_owed = True
    ch = ex.grow(3000, why="stage")  # the stage needs (3000 - 1000) // 10 = 200 bytes more
    assert ch.demoted == 0 and ex.k == 4 and ex.tokens == 3000
    assert ex.transient == 100  # 200 of the owed 300 went to the KV
    w2 = _world()
    w2.ex.set_transient(300)
    ch2 = w2.ex.grow(3000, why="stage")  # the room is IN USE (not owed): it stays, the stage demotes as before
    assert ch2.demoted > 0 and w2.ex.transient == 300


def test_review_c02ad0efe_the_lend_keep_floor_bounds_the_result(monkeypatch):
    """qwen_last_nf_1028_2.md (1): a plan keep below the floor came back unbounded (min(keep, max(floor, ...)))."""
    f = CF.ChunkFit(16384, 64)
    f._lend_avail0 = 10 << 30
    floor = ((max(CF.NEAR_OOM_MIB, CF._swap_hard_mib()) + CF.LEND_KEEP_OOM_STEP_MIB) * MIB + CF.user_reserve_bytes()
             + CF.handback_stage_bytes())  # the staging's hard line + user reserve + booked room + OOM step
    assert f.lend_keep_bytes(100 * MIB, 0) == floor  # a small plan keep is lifted to the floor
    assert f.lend_keep_bytes(floor + 900 * MIB, 0) == floor + 900 * MIB  # a plan keep above it stays
    f._lend_avail0 = floor + 300 * MIB
    assert f.lend_keep_bytes(floor + 900 * MIB, 200 * MIB) == floor + 100 * MIB  # lowered to the pre-lend avail, not below
    f._lend_avail0 = floor - 300 * MIB
    assert f.lend_keep_bytes(floor + 900 * MIB, 0) == floor  # the pre-lend avail never takes it under the floor


# ------------------------------------------------------------------------------------------------------------------------------
# 6. ChunkFit.room's failure branches (qwen_last_nf_1028_6.md): a refusal vs a map failure, the halving on "no CPU row"
# ------------------------------------------------------------------------------------------------------------------------------
def _grow_fit(monkeypatch, set_transient):
    card = SF._Card(free_mib=1500, general_cache_mib=100)
    ex = SF._elastic(card, transient_mib=0)
    ex.set_transient = set_transient
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    monkeypatch.setattr(CF, "chunk_fixed_ms", lambda points=None: None)
    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, *a, **k: int(rows) * (MIB // 4))
    f = CF.ChunkFit(16384, 64)
    f._avail = card.free
    return f, ex


def test_room_a_refused_grow_retries_next_decision_a_map_failure_waits(monkeypatch):
    calls = []

    def refuse(n):
        calls.append(n)
        raise ke.ElasticRefused("the last table record is not acked by both peers yet")

    f, ex = _grow_fit(monkeypatch, refuse)
    f.room(1024, 17000, decode_live=False, long_queued=False)
    assert calls and "ElasticRefused: the last table record" in f._room_said[1]
    assert f._room_retry_t == 0.0 or f._room_retry_t <= __import__("time").monotonic()  # a refusal arms no retry wait
    # a give-back whose map fails (not a refusal): the retry wait is armed, the residue wait cleared
    card = SF._Card(free_mib=9000, general_cache_mib=100)
    ex2 = SF._elastic(card, transient_mib=2000)

    def map_fail(n):
        raise RuntimeError("tms_set_spans rc=2")

    ex2.set_transient = map_fail
    monkeypatch.setattr(ke, "installed", lambda: ex2)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f2 = CF.ChunkFit(16384, 64)
    f2._avail = card.free
    f2._room_wait_held = 123
    f2.room(16384, 0, decode_live=True, long_queued=False)
    assert "RuntimeError: tms_set_spans rc=2" in f2._room_said[1]
    assert f2._room_retry_t > __import__("time").monotonic() + CF.ROOM_RETRY_S - 5 and f2._room_wait_held is None


def test_room_no_cpu_row_takes_what_the_slots_can_give_halving_each_try(monkeypatch):
    asked = []

    def partial(n):
        asked.append(n)
        if len(asked) == 1 or n > 1000 * MIB:
            raise ke.ElasticRefused("6 experts of layer 3 have no CPU row")
        return types.SimpleNamespace(ms=1.0)

    f, ex = _grow_fit(monkeypatch, partial)
    f.room(1024, 17000, decode_live=False, long_queued=False)
    full = asked[0]
    assert len(asked) >= 2 and all(b < a for a, b in zip(asked[1:], asked[2:]))  # halved each try
    assert asked[-1] <= 1000 * MIB and asked[-1] >= CF.ROOM_MIN_STEP_MIB * MIB
    assert "ok (partial" in f._room_said[1] and "full refused" in f._room_said[1] and f.last_room_grow
    assert full > asked[-1]


# ------------------------------------------------------------------------------------------------------------------------------
# qwen_last_nf_1028_10.md (a) + (d): the decode balance APPROVES a lend; predict_room's fallbacks
# ------------------------------------------------------------------------------------------------------------------------------
def test_a_decode_lends_when_the_saved_chunks_pay_its_cold_share(monkeypatch):
    """formb154's numbers (line a = 744 ms, b = 120.9 ms / 1k tokens): a 17000-row rest at 1024 vs 16384 rows saves 15 chunks
    = 11160 ms against 0.32 x (2 x 744 + 0.1209 x 17000) = 1134 ms -- lent while the decode runs, no refusal."""
    card = SF._Card(free_mib=1500, general_cache_mib=100)
    ex = SF._elastic(card, transient_mib=0)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: (744.0, 0.1209))
    monkeypatch.setattr(CF, "chunk_fixed_ms", lambda points=None: None)
    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, *a, **k: int(rows) * (MIB // 4))
    f = CF.ChunkFit(16384, 64)
    f._avail = card.free
    saved, cost = CF.decode_balance(15, 16384, 17000)
    assert saved > cost
    f.room(1024, 17000, decode_live=True, long_queued=False)
    assert f.room_decode_refusals == 0 and ex.transient > 0 and f.last_room_grow


def test_predict_room_fallbacks(monkeypatch):
    w = _world()
    ex = w.ex
    # a failing pending prediction: none (0, not standing) -- never an exception into the tick
    monkeypatch.setattr(ke, "_room_for_rows", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no fit")))
    assert ke.predict_room(_sched(waiting=(9000,)), ex) == (0, False)
    monkeypatch.undo()
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, *a, **k: int(rows) // 10)
    # no chunk fit and no lend this boot: standing, nothing to stand on
    nofit = types.SimpleNamespace(chunked_req=None, waiting_queue=[], _formhp_chunk_fit=None)
    assert ke.predict_room(nofit, ex) == (0, True)
    # a chunk fit, no lend yet this boot: the full-cap chunk's room seeds the standing room
    room, standing = ke.predict_room(_sched(), ex)
    assert standing is True and room == ke._room_for_rows(_fit(), ex, 4096) > 0
    # the standing room switched off: nothing
    monkeypatch.setattr(ke, "room_standing_on", lambda: False)
    assert ke.predict_room(_sched(), ex) == (0, False)
    monkeypatch.setattr(ke, "room_standing_on", lambda: True)
    # a broken standing memory: none
    monkeypatch.setattr(ex, "standing_room_bytes", lambda now=None: (_ for _ in ()).throw(ValueError("x")))
    assert ke.predict_room(_sched(), ex) == (0, False)
