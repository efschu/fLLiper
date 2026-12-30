# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (FORMHP-ROOM-VA): a seat that opens while a prompt's large room stands leaves the prompt's passes what they take beside their pool.

A lend with the second mapping leaves only its top 1 200 MiB to the driver; the rest stays mapped for the pass pool. A seat pair takes 702 MiB from the driver -- before the second mapping it took them out of
the lent room and the next pass was narrower, now it took what the pass needs BESIDE its pool: one pair 408 -> under the 400-MiB floor, two pairs an out-of-memory (read in the code 23.12., start 9
runs without the mapping for it).

The arena of the 5090 as the Qwen has it (48 layers, 117 MiB a level, 2-MiB pages), the real allocator, the real holder and the real seat check; the card's memory is what they leave. Numbers of run 8:
911 MiB free of which 768 are the room's, 702 MiB a pair, 502 MiB outside a wide pass, 403 MiB side books.
  * one pair, two pairs, before a pass: the room gives whole levels, the pass's peak stays above the floor, the rest of the room is still one piece (MUTANT: without the give 0 or less are left);
  * in the MIDDLE of a pass: the seat gets levels no buffer lies in; where buffers lie everywhere it waits, and the pass's end rings it;
  * a reading that is missing speaks against nobody; what the experts' rows on the way take is counted once."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_room_va_1223 as RV  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_room_va as rva  # noqa: E402
from flliper.srt import formhp_seats as fs  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
_fresh = RV._fresh
MIB, G, LAYERS, BOOT = 1 << 20, 2 << 20, 48, 144
FIELDS = (("w13", 1638400), ("w2", 819200), ("s13", 65536), ("s2", 32768))      # 2.4375 MiB an expert, 117 MiB a level
ROOM, PAIR, OUTSIDE, FLOOR, BASE = 6912 * MIB, 702 * MIB, 502 * MIB, 400 * MIB, 143 * MIB
FILL, AHEAD, STAGE = 84 * MIB, 63 * MIB, 256 * MIB
BOOKS = FILL + AHEAD + STAGE


class Rig:
    """The 5090 with its arena; ``seats`` = bytes opened seats took; ``pass_`` = what the running pass took from the driver so far."""

    def __init__(self, monkeypatch, alias, base=BASE, lend=True):
        self.base = base
        w = RV.PK._real_world()
        self.ex, self.card, self.alias = w.ex, RV.Card(), alias
        ts, base = [], 1 << 32
        for l in range(LAYERS):
            for name, rb in FIELDS[:2]:
                alloc = RV.V.align_up(BOOT * rb, G)
                ts.append(ke._RowTensor(l, name, base, RV.V.RowTensorGeom(f"L{l}.{name}", BOOT, BOOT, rb, alloc), True))
                base += alloc + G
            off = RV.V.align_up(BOOT * FIELDS[2][1], G)
            alloc = off + RV.V.align_up(BOOT * FIELDS[3][1], G)
            for (name, rb), at in zip(FIELDS[2:], (0, off)):
                ts.append(ke._RowTensor(l, name, base + at, RV.V.RowTensorGeom(f"L{l}.{name}", BOOT, BOOT, rb, alloc), True, off=at))
            base += alloc + G
        self.ar = self.ex.arena = ke.ArenaRows(ts, BOOT, G, self.card)
        for b, size, ms in self.ar._allocs:
            self.card.set_spans(b, self.ar._plan(size, ms, BOOT), True)
        self.ex._k_cache.clear()
        self.ex.k = BOOT
        monkeypatch.setenv(rva.ENV_TOP, "1200")
        monkeypatch.setenv("FLLIPER_FORMHP_KV_ROOM_HOLD_S", "0")                   # (no ten seconds' wait before a room goes back)
        assert self.ex.room_va_build(self.card) is None
        ke.install(self.ex)
        self.whole, self.seats, self.pass_ = self.card.used(), 0, 0
        for k, v in dict(is_available=lambda: True, mem_get_info=lambda *_: (self.free(), 32607 * MIB)).items():
            monkeypatch.setattr(torch.cuda, k, v)
        monkeypatch.setattr(pp, "outside_price_bytes", lambda rows, fresh=None: OUTSIDE)
        monkeypatch.setattr(pp, "_outside_price_learned", lambda rows, fresh=None: OUTSIDE)
        monkeypatch.setattr(pp, "on", lambda: True)
        monkeypatch.setattr(cf, "fill_transient_bytes", lambda: FILL)
        monkeypatch.setattr(cf, "side_transient_bytes", lambda: (AHEAD, STAGE))
        monkeypatch.setattr(cf, "books_laid_bytes", lambda torch=None: 0)
        if lend:
            self.lend()

    def lend(self, room=ROOM, ctx=(64, 71234, 14376, 64)):
        self.ex.room_ctx = ctx
        self.ex.set_transient(room)
        self.ex.room_ctx = None

    def free(self):
        return self.base + self.whole - self.card.used() - self.seats - self.pass_

    def peak(self):
        """What is left when the pass has everything it takes from the driver."""
        return self.free() - OUTSIDE - BOOKS

    def piece(self):
        """The largest block the pool still gets (and gives back)."""
        lo, hi = 0, 8192
        while hi - lo > 8:
            mid = (lo + hi) // 2
            p = self.alias.lib.fhpr_malloc(mid * MIB, 0, None)
            if p and self.alias.live_bytes() >= mid * MIB:
                self.alias.lib.fhpr_free(p, mid * MIB, 0, None)
                lo = mid
            else:
                hi = mid
        return lo


@pytest.fixture
def rig(monkeypatch, _fresh):
    r = Rig(monkeypatch, _fresh)
    held = r.ar.alias_held_bytes()
    assert 5600 * MIB < held < 5900 * MIB and 1100 * MIB < r.free() - BASE < 1400 * MIB       # a level frees 112-117 MiB: the scales' pages hold twenty rows
    assert r.peak() >= FLOOR and r.piece() * MIB > held - 16 * MIB                 # the lend as it is meant: the driver has the pass's share, the pool one piece
    return r


@pytest.mark.parametrize("pairs", [1, 2, 3])
def test_before_a_pass_the_room_gives_back_what_the_seats_took(rig, pairs, caplog):
    held = rig.ar.alias_held_bytes()
    rig.seats = pairs * PAIR
    assert rig.peak() < FLOOR                                                   # what the pass would have found (two pairs: less than nothing)
    fit = cf.ChunkFit(16384, 64)
    with caplog.at_level("INFO"):
        fit._pre_chunk_returns(torch, 60000, False)                             # in front of every pass, before the card is read
    gone = held - rig.ar.alias_held_bytes()
    assert rig.peak() >= FLOOR and rig.peak() - FLOOR < 240 * MIB and gone > (pairs - 1) * PAIR       # what was missing, in whole levels (96-144 MiB each), and no more
    assert rig.piece() * MIB > held - gone - 16 * MIB                            # the pool still has one piece
    assert "FORMHP-ROOM-VA YIELD pass:" in caplog.text and rig.alias.total_bytes() == rig.ar.alias_held_bytes()
    n = rig.card.gone
    fit._pre_chunk_returns(torch, 60000, False)
    assert rig.card.gone == n                                                   # the next pass: nothing is missing any more
    _home(rig)                                                                  # and the room goes home whole: every page of the experts is there again


def _home(rig):
    rig.seats = 0
    rig.ex.set_transient(0)                                                     # (no expert stood in these rows: nothing to fetch back, the pages alone come home, on the map thread)
    m = rig.ex.__dict__.get("_mapup")
    if m is not None:
        m["fut"].result(60)
        rig.ex.mapup_finish()
    assert int(rig.ar.rows_on) == BOOT and rig.card.used() == rig.whole and not rig.ar._alias_hold and rig.ar._hold_band is None and rig.alias.total_bytes() == 0


def test_mutant_without_the_give_the_pass_has_nothing_left(rig, monkeypatch):
    monkeypatch.setattr(ke.HostKvElastic, "room_yield_for", lambda self, *a: 0.0)
    rig.seats = 2 * PAIR
    cf.ChunkFit(16384, 64)._pre_chunk_returns(torch, 60000, False)
    assert rig.peak() < 0


def test_the_pass_before_is_waited_for_and_a_give_that_falls_short_is_a_warning(rig, monkeypatch, caplog):
    looks = []
    monkeypatch.setattr(pp, "fence_open", lambda: looks.append(1) or len(looks) < 5)
    monkeypatch.setattr(pp, "fence_wait", lambda timeout_s=5.0: len(looks) >= 5)
    rig.seats = PAIR
    with caplog.at_level("INFO"):
        assert rig.ex.room_yield_for(0.0, "pass") > 0.0 and len(looks) == 5         # the card was still at it for four looks
    assert rig.peak() >= FLOOR and not [r for r in caplog.records if r.levelname == "WARNING" and "YIELD" in r.getMessage()]
    rig.seats += PAIR
    monkeypatch.setattr(ke.ArenaRows, "room_va_yield", lambda self, n, **k: 0)
    with caplog.at_level("INFO"):
        assert rig.ex.room_yield_for(0.0, "pass") == 0.0
    assert [r for r in caplog.records if r.levelname == "WARNING" and "YIELD pass" in r.getMessage()] and rig.ex.counters["room_yield_short"] == 1


# ---------------------------------------------------------------------------------------------------- a seat in the middle of a pass
def _seat(rig, monkeypatch, need_open):
    """The seat runtime's own check, the pass's need open in the ledger as CHUNK-FIT holds it."""
    monkeypatch.setattr(vl, "open_need_in_room_mib", lambda: need_open)
    monkeypatch.setattr(vl, "open_need_beyond_room_mib", lambda: 0.0)
    rt = fs.SeatRuntime.__new__(fs.SeatRuntime)
    rt.driver_free = lambda: rig.free() / MIB
    rt.torch_cache_returnable = lambda: 0.0
    monkeypatch.setattr(fs.SeatRuntime, "_phys_floor_mib", staticmethod(lambda: FLOOR / MIB))
    monkeypatch.setattr(fs, "_RT", rt)
    rt.rung, rt._blocked_n, rt._blocked_mib = [], 2, {0: PAIR / MIB}             # two requests wait for this pair: the bell (formhp_seats.note_rows_cleared, pd-v100 1223) asks for them again
    monkeypatch.setattr(rt, "event", lambda why: rt.rung.append(why), raising=False)
    return rt


def _pool(rig, mib):
    """The running pass's pool: one block of ``mib`` in the held rows (it places from the top)."""
    p = rig.alias.lib.fhpr_malloc(int(mib) * MIB, 0, None)
    assert p and rig.alias.live_bytes() >= int(mib) * MIB
    return lambda: rig.alias.lib.fhpr_free(p, int(mib) * MIB, 0, None)


@pytest.mark.parametrize("pairs", [1, 2])
def test_in_the_middle_of_a_pass_the_seat_gets_levels_no_buffer_lies_in(rig, monkeypatch, pairs):
    rt = _seat(rig, monkeypatch, 4505.0)
    monkeypatch.setitem(pp._PASS, "active", True)
    done = _pool(rig, 3400)
    held = rig.ar.alias_held_bytes()
    ok, why = rt._phys_fits(pairs * PAIR / MIB)
    assert ok, why
    rig.seats += pairs * PAIR                                                   # the map thread lays its pages while the pass runs
    assert rig.peak() >= FLOOR and rig.alias.live_bytes() >= 3400 * MIB          # the pass gets everything it still takes, and its own blocks were not touched
    assert held - rig.ar.alias_held_bytes() >= pairs * PAIR - 130 * MIB and not rt.rung
    done()


def test_buffers_everywhere_the_seat_waits_and_the_pass_rings_it(rig, monkeypatch, caplog):
    rt = _seat(rig, monkeypatch, 4505.0)
    monkeypatch.setitem(pp._PASS, "active", True)
    done = _pool(rig, rig.ar.alias_held_bytes() // MIB - 40)
    held, n = rig.ar.alias_held_bytes(), rig.card.gone
    with caplog.at_level("INFO"):
        ok, why = rt._phys_fits(PAIR / MIB)
        assert not ok and "of the room lent to the open prompt pass" in why and "the pass's end rings the seat" in why
        assert rig.ar.alias_held_bytes() == held and rig.card.gone == n and rig.peak() >= FLOOR   # nothing moved under the pass
        done()
        monkeypatch.setitem(pp._PASS, "active", False)
        monkeypatch.setattr(vl, "open_need_in_room_mib", lambda: 0.0)              # its hold has left the ledger
        pp._seat_bell()
    assert rt.rung == ["redistribute"] and "is over: rung after" in caplog.text   # SeatRuntime._waiter: the refused ask is open again, the decode RUN that read "full" ends for it
    pp._seat_bell()
    assert rt.rung == ["redistribute"]                                          # once
    ok, _why = rt._phys_fits(PAIR / MIB)
    assert ok
    rig.seats += PAIR
    cf.ChunkFit(16384, 64)._pre_chunk_returns(torch, 60000, False)
    assert rig.peak() >= FLOOR                                                  # and the next pass has its share again


def test_the_real_pass_scope_rings_at_its_end(monkeypatch):
    rung = []
    monkeypatch.setattr(pp, "on", lambda: False)
    monkeypatch.setattr(fs, "pass_ended", lambda: rung.append(bool(pp._PASS["active"])))
    with pp.pass_scope(4096, True):
        assert not rung
    assert rung == [False]
    with pytest.raises(RuntimeError):
        with pp.pass_scope(4096, True):
            raise RuntimeError("a pass that failed")
    assert rung == [False, False]


def test_note_rows_cleared_is_the_bell_where_it_exists(rig, monkeypatch):
    rt, n = _seat(rig, monkeypatch, 4505.0), []
    monkeypatch.setattr(fs, "note_rows_cleared", lambda: n.append(1), raising=False)
    rt._pass_wait_t = 1.0
    fs.pass_ended(), fs.pass_ended()
    assert n == [1] and not rt.rung
    monkeypatch.setattr(fs, "note_rows_cleared", lambda: 1 // 0, raising=False)
    rt._pass_wait_t = 1.0
    fs.pass_ended()                                                             # named, never raised into the pass


# -------------------------------------------------------------------------------------------------------------------- the figures
def test_no_census_in_front_of_a_pass_that_lacks_nothing_and_what_is_laid_counts_once(rig, monkeypatch):
    asked = []
    monkeypatch.setattr(cf, "books_laid_bytes", lambda torch=None: asked.append(1) or STAGE)
    fit = cf.ChunkFit(16384, 64)
    for _ in range(3):
        fit._pre_chunk_returns(torch, 60000, False)
    assert not asked and rig.card.gone > 0 and not rig.ex.counters.get("room_yields")
    rig.seats = rig.free() - (OUTSIDE + FLOOR + BOOKS - STAGE)                   # exactly enough, the staging lies on the card already
    n = rig.card.gone
    assert rig.ex.room_yield_for(0.0, "pass") == 0.0 and asked and rig.card.gone == n
    rig.seats += MIB
    assert rig.ex.room_yield_for(0.0, "pass") > 0.0


def test_the_share_is_the_passs_booking_and_the_last_one_when_nothing_can_be_read(rig, monkeypatch):
    assert rig.ex.room_pass_share_mib() == (OUTSIDE + BOOKS) / MIB
    real = ke._alias_outside_inputs
    monkeypatch.setattr(ke, "_alias_outside_inputs", lambda rows: (0, 0, 0))
    assert rig.ex.room_pass_share_mib() == (OUTSIDE + BOOKS) / MIB                 # the last one
    del rig.ex._room_share
    assert rig.ex.room_pass_share_mib() == 0.0                                  # never one: it speaks against nobody
    n = rig.card.gone
    rig.seats = 2 * PAIR
    assert rig.ex.room_yield_for(0.0, "pass") == 0.0 and rig.card.gone == n      # and nothing moves on a guess
    monkeypatch.setattr(ke, "_alias_outside_inputs", real)
    monkeypatch.setattr(cf, "ceiling_mapup_pending_bytes", lambda: 936 * MIB)
    assert rig.ex.room_pass_share_mib() == (OUTSIDE + BOOKS) / MIB                 # the experts' rows on their way: _phys_fits takes them off itself
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: 1 // 0)
    assert rig.ex.room_pass_share_mib() == OUTSIDE / MIB
    monkeypatch.setattr(ke.HostKvElastic, "_side_books_open", staticmethod(lambda laid=True: 1 // 0))
    assert rig.ex.room_yield_for(0.0, "pass") == 0.0                             # named, the pass is sized on what the card has


def test_without_a_room_on_the_second_mapping_nobody_is_asked(rig, monkeypatch):
    _home(rig)
    assert rig.ex.room_pass_share_mib() is None and rig.ex.room_yield_for(702.0, "seat") == 0.0 and rig.ar.room_va_yield(PAIR) == 0
    rt = _seat(rig, monkeypatch, 768.0)
    assert rt._pass_room_mib() == 768.0                                         # a small lend, all of it at the driver: the pass's whole need, as before
    ke.install(None)
    assert rt._pass_room_mib() == 768.0 and fs._room_ex("room_pass_share_mib") is None


def test_the_give_goes_on_from_the_other_end_and_makes_the_kept_pool_go_when_nothing_runs(rig, monkeypatch):
    lvl = 100 * MIB
    top = _pool(rig, 1000)                                                      # at the top
    assert 3 * lvl <= rig.ar.room_va_yield(3 * lvl) < 5 * lvl
    lo, hi = rig.ar._hold_band
    assert int(rig.ar.rows_on) + 2 <= lo <= int(rig.ar.rows_on) + 4 and hi == rig.ar.room_va.k_hi       # from the low end
    top()
    low = []
    while True:                                                                 # fill it from the top until the low end is taken, then free the top half
        p = rig.alias.lib.fhpr_malloc(256 * MIB, 0, None)
        if not p or rig.alias.live_bytes() < (len(low) + 1) * 256 * MIB:
            break
        low.append(p)
    for p in low[: len(low) // 2]:
        rig.alias.lib.fhpr_free(p, 256 * MIB, 0, None)
    got = rig.ar.room_va_yield(4 * lvl)
    assert got >= 4 * lvl and rig.ar._hold_band[0] == lo and hi - 5 <= rig.ar._hold_band[1] < hi
    released = []
    monkeypatch.setattr(ke, "_ra_release_pool", lambda why: (released.append(why), [rig.alias.lib.fhpr_free(p, 256 * MIB, 0, None) for p in low[len(low) // 2:]]))
    rest = rig.ar.alias_held_bytes()
    assert rig.ar.room_va_yield(rest, pool_may_go=False) < rest and not released
    rest = rig.ar.alias_held_bytes()
    q = _pool(rig, rig.piece() - 8)                                             # nothing is free
    assert rig.ar.room_va_yield(lvl, pool_may_go=False) == 0 and not released and rig.ar.alias_held_bytes() == rest
    monkeypatch.setattr(ke, "_ra_release_pool", lambda why: (released.append(why), q()))
    assert rig.ar.room_va_yield(lvl) > 0 and released == ["room-va-yield"]        # and nobody runs: the kept pool goes, the driver gets the last level
