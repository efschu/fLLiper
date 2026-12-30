# SPDX-License-Identifier: Apache-2.0
"""qwen-1223 (FORMHP-CHUNK-SHORT): a short question is not kept waiting for memory it does not take, nor for housekeeping.

Start 12b (73bcc007f2), 23.12.2026, 64 prompt passes of up to 2 048 rows: 97 ms of planning in the median (the Mistral: 11 to 13), 7.3 s in all. Three causes, each pinned here:

* a question of 46 tokens, the server at rest: priced 465 MiB, taken 10 (PDFLIP-VRAM-PEAK phase=chunk rows=46 transient_mib=10). For the 465 the 5090 gave 144 experts to the CPU, 106 ms;
* the hard line was mended in FRONT of a pass the card carried as it stood (20 passes, 119 ms on average) -- what lacked there was booked, not taken;
* a RESERVE row was unpinned in front of the request that ended the pause (12 of 26 short questions, 100 to 130 ms).

The household, the arena, the chunk fit's price and the peak window are the real ones; the card's figures are the test's."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import importlib.util
import sys

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_pf2b_switches as S
from flliper.srt import formhp_vram_haus as vh
from flliper.srt.environ import envs
from flliper.srt.model_executor import vram_peak_window as vpw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
MIB = 1 << 20


def _load(name, rel):
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RM = _load("_chunk_short_room", "test_formhp_qwen_seat_room_1223.py")
HR = _load("_chunk_short_host", "test_formhp_hostram_1027.py")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_SHORT", raising=False)
    monkeypatch.setitem(ke._INSTALLED, "ex", ke._INSTALLED["ex"])
    kept = list(cf.SHORT_TOOK), list(cf._ACTIVE_FIT)
    cf.SHORT_TOOK.clear()
    yield
    cf.SHORT_TOOK.clear()
    cf.SHORT_TOOK.extend(kept[0])
    cf._ACTIVE_FIT[:] = kept[1]
    RM.fs.reset_for_tests()
    vh.reset_for_tests()


# ------------------------------------------------------------------------------------------------------------------------------------------- the price
def _short(took=(10, 9, 10), rows=46):
    for t in took:
        cf.note_short_pass(rows, t * MIB)


def test_a_pass_that_takes_more_than_its_price_says_so(caplog, monkeypatch):
    """qwen-1224: start 16e, one pass in 587: 147 MiB, priced at 86."""
    _short((11, 9, 10))                                                                      # the next one: 2 x 11 + 64
    with caplog.at_level("WARNING"):
        _short((86,), rows=63)
        assert not [r for r in caplog.records if "FORMHP-CHUNK-SHORT" in r.getMessage()]     # as much as it was priced at
        cf.SHORT_TOOK.clear()
        _short((11, 9, 10))
        _short((147,), rows=63)
    said = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-SHORT" in r.getMessage()]
    assert len(said) == 1 and "63 rows took 147 MiB, 61 more than the 86" in said[0]
    assert cf.short_pass_bytes(63) == 2 * 147 * MIB + cf.SHORT_ROOM                          # and the next one is priced by it
    caplog.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_SHORT", "0")
    _short((900,))
    assert not [r for r in caplog.records if "FORMHP-CHUNK-SHORT" in r.getMessage()]         # the formula priced it: another line's matter


def test_three_measured_passes_price_the_next_one():
    old = cf._effective_raw(64, None)
    _short((10, 9))
    assert cf.short_pass_bytes(64) is None and cf._effective_raw(64, None) == old          # two say nothing yet
    _short((10,))
    assert cf.short_pass_bytes(46) == cf.short_pass_bytes(64) == 2 * 10 * MIB + cf.SHORT_ROOM
    assert cf._effective_raw(64, None) == 84 * MIB < old
    assert cf.short_pass_bytes(65) is None and cf.short_pass_bytes(0) is None               # a wider pass does not run in the decode window
    assert cf._effective_raw(65, None) >= old
    _short((300,))
    assert cf.short_pass_bytes(64) == 600 * MIB + cf.SHORT_ROOM and cf._effective_raw(64, None) == old      # the dearest of the last eight; never above the formula
    _short((9,) * cf.SHORT_KEEP)
    assert cf.short_pass_bytes(64) == 18 * MIB + cf.SHORT_ROOM                              # ... which is forgotten in time


def test_the_price_memo_sees_a_new_price_and_the_switch(monkeypatch):
    ver = cf.SMALL_MEASURED["ver"]
    _short((10, 9))
    first = cf.SMALL_MEASURED["ver"]
    _short((9,))
    assert cf.SMALL_MEASURED["ver"] > first >= ver
    same = cf.SMALL_MEASURED["ver"]
    _short((9, 10))
    assert cf.SMALL_MEASURED["ver"] == same                                                 # the same dearest one: nothing to work out again
    _short((700,), rows=2048)
    assert 700 * MIB not in cf.SHORT_TOOK                                                   # a wide pass is no sample
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_SHORT", "0")
    assert cf.short_pass_bytes(64) is None
    assert "FLLIPER_FORMHP_CHUNK_SHORT" in S.NAMES and envs.FLLIPER_FORMHP_CHUNK_SHORT.get() is False


def test_the_passes_own_peak_window_is_the_sample(monkeypatch):
    """The real ``_close`` of a chunk window: what the pass had above what was allocated at its start, nothing of what ran before."""
    monkeypatch.setattr(vpw, "_stats", lambda cuda: (44753 * MIB, 46396 * MIB, 44739 * MIB, 46396 * MIB, 0, 0))
    card = types.SimpleNamespace(reset_peak_memory_stats=lambda: None, mem_get_info=lambda: (1319 * MIB, 32111 * MIB))
    st = dict(vpw._STATE)
    try:
        for rows, start in ((46, 44743), (46, 44743), (2048, 40000), (30, 44745)):
            vpw._STATE.update(t0=1.0, start_alloc=start * MIB, free_start=0, rounds=0, retries0=0, ooms0=0)
            assert "phase=chunk" in vpw._close(card, 0, "chunk", f" rows={rows}", rows=rows)
        vpw._STATE.update(t0=1.0, start_alloc=44743 * MIB, free_start=0, rounds=3, retries0=0, ooms0=0)
        vpw._close(card, 0, "round")                                                        # a decode window is no pass
        vpw._STATE.update(t0=1.0, start_alloc=None, free_start=None, rounds=0, retries0=0, ooms0=0)
        vpw._close(card, 0, "chunk", " rows=46", rows=46)                                   # nobody knows where it began
    finally:
        vpw._STATE.clear()
        vpw._STATE.update(st)
    assert [t // MIB for t in cf.SHORT_TOOK] == [10, 10, 8]


# --------------------------------------------------------------------------------------------------------------------- the line is mended behind the pass
def _decided(rows, took=(10, 9, 10)):
    """A real fit whose decision of ``rows`` rows has not run yet."""
    _short(took)
    fit = cf.ChunkFit(16384, 64)
    fit._pend, fit._pend_run, fit._pend_t = rows, None, None
    return fit


def _under(monkeypatch, short, free):
    w = RM._World(monkeypatch, over=2000.0, grown=3)
    RM._under(w, monkeypatch, short=short, free=free)
    monkeypatch.setattr(vh, "boot_holds_surplus", lambda: False)
    monkeypatch.setattr(w.ex, "clear_rows_for", lambda mib: ("no_place", "nobody finds a place"), raising=False)
    w.ex._surplus_due = None
    return w


def test_a_recorded_pass_is_not_priced_by_the_ring_of_the_one_before_it(monkeypatch):
    """The Qwen's and the Nano's short passes run as recordings: through ``formhp_pfpool.graph_replay_measured``, with no scope of their own, and their chunk window closes like any other's. MUTANT (what the pass before had experts
    of host RAM in stays there): 40 MiB were taken, 0 are written down, and the next pass is priced at the 64 every price has on top."""
    from flliper.srt import formhp_pfpool as pool

    monkeypatch.setattr(pool, "_NOW", dict.fromkeys(pool._NOW, 0))
    monkeypatch.setattr(cf, "SHORT_STAGES", dict.fromkeys(cf.SHORT_STAGES, 0))
    card, took = types.SimpleNamespace(reset_peak_memory_stats=lambda: None, mem_get_info=lambda: (1319 * MIB, 32111 * MIB)), [0]
    monkeypatch.setattr(vpw, "_stats", lambda cuda: ((1000 + took[0]) * MIB, 2000 * MIB, 1000 * MIB, 2000 * MIB, 0, 0))
    st = dict(vpw._STATE)

    def ends(rows, mib):
        took[0] = mib
        vpw._STATE.update(t0=1.0, start_alloc=1000 * MIB, free_start=0, rounds=0, retries0=0, ooms0=0)
        assert "phase=chunk" in vpw._close(card, 0, "chunk", f" rows={rows}", rows=rows)

    try:
        with pool.pass_scope(31, True):
            cf.note_short_stage(66 * MIB, True)
        ends(31, 78)
        assert list(cf.SHORT_TOOK) == [12 * MIB]                                              # its ring apart
        for rows in (46, 64):
            assert pool.graph_replay_measured(rows, 64, lambda: "out") == "out"
            ends(rows, 40)
        assert list(cf.SHORT_TOOK) == [12 * MIB, 40 * MIB, 40 * MIB] and cf.short_pass_bytes(46) == 144 * MIB
        assert cf.SHORT_STAGES == {"passes": 3, "ring": 1, "ring_most": 66 * MIB, "calls": 0, "calls_most": 0}
    finally:
        vpw._STATE.clear()
        vpw._STATE.update(st)


def test_a_short_pass_that_fits_goes_first_and_the_rows_behind_it(monkeypatch):
    w = _under(monkeypatch, short=506.0, free=854.0)
    fit = _decided(64)
    assert cf.pend_short() and cf.pend_price_floor_mib() == pytest.approx(84.0)
    cap, before = w.ex.arena.k_cap, w.tiers()
    w.boss.surplus_event("room_landed")
    assert w.ex.arena.k_cap == cap and (w.tiers() == before).all() and w.boss.counters["under_line_pass_first"] == 1
    assert w.ex._surplus_due == "room_landed" and w.ex._surplus_behind_pass == vh.PASS_FIRST_TICKS and not w.boss.counters.get("surplus_under_line")
    fit.note_forward(8, 46)                                                                 # it was launched
    w.ex.surplus_deliver()
    assert w.ex.arena.k_cap < cap and w.boss.counters["surplus_under_line"] == 1 and w.ex._surplus_due is None


@pytest.mark.parametrize("rows, free, why", [(64, 483.0, "under the physical line with it"), (2048, 5000.0, "a wider pass"), (64, None, "the driver was not read")])
def test_everything_else_makes_room_first_as_before(monkeypatch, rows, free, why):
    w = _under(monkeypatch, short=506.0, free=free)
    _decided(rows)
    cap = w.ex.arena.k_cap
    w.boss.surplus_event("room_landed")
    assert w.ex.arena.k_cap < cap and not w.boss.counters.get("under_line_pass_first"), why


def test_no_pass_or_the_switch_off_is_as_before(monkeypatch):
    w = _under(monkeypatch, short=506.0, free=854.0)
    fit = _decided(64)
    fit._pend = None
    cap = w.ex.arena.k_cap
    w.boss.surplus_event("room_landed")
    assert w.ex.arena.k_cap < cap                                                           # nobody waits
    w = _under(monkeypatch, short=506.0, free=854.0)
    _decided(64)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_SHORT", "0")
    cap = w.ex.arena.k_cap
    w.boss.surplus_event("room_landed")
    assert w.ex.arena.k_cap < cap


# ----------------------------------------------------------------------------------------------------------------- housekeeping waits behind a first token
def _mode(extend):
    return types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: extend))


@pytest.mark.parametrize("queue, half, last, want", [([1], None, None, True), ([], object(), None, True), ([], None, _mode(True), True), ([], None, _mode(False), False), ([], None, None, False)])
def test_who_waits_for_a_first_token(queue, half, last, want):
    assert ke.first_token_waits(types.SimpleNamespace(waiting_queue=queue, chunked_req=half, last_batch=last)) is want


@pytest.mark.parametrize("switch", [None, "1", "0"])
def test_who_waits_is_told_whatever_a_short_pass_is_priced_at(monkeypatch, switch):
    """qwen-1224 (main): the start's profile had the price switched off, and with it the answer -- "nobody", with a question in the queue: a row was unpinned in front of it, ticks of 94 to 239 ms (start 16g2)."""
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_SHORT", raising=False) if switch is None else monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_SHORT", switch)
    for queue, half, last, want in (([1], None, None, True), ([], object(), None, True), ([], None, _mode(True), True), ([], None, _mode(False), False), ([], None, None, False)):
        assert ke.first_token_waits(types.SimpleNamespace(waiting_queue=queue, chunked_req=half, last_batch=last)) is want
    w = HR._world()
    ex = w.ex
    ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0)
    for t, queue, want in ((100.0, [1], 0), (101.0, [1], 0), (102.0, [], 12)):                   # what the KV tick does with it: the rows go when nobody waits any more
        ex._first_token_waits = ke.first_token_waits(types.SimpleNamespace(waiting_queue=queue, chunked_req=None, last_batch=None))
        rep = ex.release_reserve(now=t, hold_s=10.0, every_s=0.0 if t == 100.0 else 1e9)
        assert (rep or {"rows": 0})["rows"] == want


def test_a_reserve_row_is_unpinned_behind_the_first_token():
    w = HR._world()
    ex = w.ex
    ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0)
    ex._first_token_waits = True
    rep = ex.release_reserve(now=100.0, hold_s=10.0, every_s=1e9)
    assert rep is None or rep["rows"] == 0
    rep = ex.release_reserve(now=101.0, hold_s=10.0, every_s=0.0)
    assert rep["rows"] == 0 and "first token" in rep["skipped"] and rep["candidates"] > 0 and w.store.released == []
    ex._first_token_waits = False
    assert ex.release_reserve(now=102.0, hold_s=10.0, every_s=1e9)["rows"] == 12            # the next tick takes them: the look waited, it was not lost


def test_a_host_short_of_memory_does_not_wait():
    """Short of more than the step it gives on top (nemochonk-1224: below that the give waits, too -- test_formhp_release_share_1224)."""
    w = HR._world()
    w.ex._first_token_waits, w.ex._host_give = True, {"need": 2 * ke.host_give_step_bytes() + 1, "t": 0.0, "given": 0, "rows": 0}
    assert "first token" not in w.ex._release_skip()


def test_the_tick_holds_the_give_of_a_short_pass_until_its_token_is_out_and_no_longer():
    """The lines of the real ``scheduler_tick`` that call the two."""
    seen = []
    ex = types.SimpleNamespace(_surplus_due="room_landed", surplus_deliver=lambda: seen.append("give"))
    src = open(ke.__file__, encoding="utf-8").read()
    body = src[src.index("        _sdel = getattr(ex, \"surplus_deliver\", None)"):src.index("        _tk = _rgk.span_next(\"kv_release\", _tk)")]
    code = compile("\n".join(z[8:] for z in body.splitlines()), "tick", "exec")

    def tick(queue=(), last=None):
        seen.clear()
        sched = types.SimpleNamespace(waiting_queue=list(queue), chunked_req=None, last_batch=last)
        exec(code, {"ex": ex, "sched": sched, "first_token_waits": ke.first_token_waits, "release_tick": lambda e: seen.append(("release", e._first_token_waits))})
        return list(seen)

    assert tick(queue=[1]) == ["give", ("release", True)]                                   # nobody was let past: a remembered event is somebody's, delivered as before
    ex._surplus_behind_pass = vh.PASS_FIRST_TICKS
    assert tick(last=_mode(True)) == [("release", True)]                                    # launched, the token is not out
    assert tick() == ["give", ("release", False)] and ex._surplus_behind_pass == 0
    ex._surplus_behind_pass = vh.PASS_FIRST_TICKS
    assert [tick(queue=[1])[0] for _ in range(3)] == [("release", True), ("release", True), "give"]        # a queue that never empties starves no seat of its event
