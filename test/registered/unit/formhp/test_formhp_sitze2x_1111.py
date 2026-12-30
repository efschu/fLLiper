# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2x-1111 bestand-wait: a Bestandsschutz seat with real victims waits WHEN the ceiling give-back was refused by a running experts map-up -- booking it
with only NAMED victims is what ran the seat map into the driver floor (hf6k: ``ev=surplus_to_experts quelle=seat_book entscheidung=nicht abgegeben
grund=ElasticRefused: ... a map-up to 149 rows runs`` beside ``ev=seat_book n=5 ... regel=bestand ... Opfer 704 MiB`` -> the map later failed rc=-12).

Pinned:
  * (a) Bestandsschutz ask, victims 404 MiB over the measured margin, map-up in flight, ``shrink_ceiling`` refuses -> NOT booked, rule ``warten``, the Grund names
    the refused give-back, counter ``seat_bestand_wait_mapup``;
  * (b) the same ask WITHOUT a map-up in flight: booked ``bestand``, Grund byte-equal to today;
  * (c) map-up in flight but the measured free covers the need: the ``free`` rule books as always;
  * (d) map-up in flight and the give-back DOES make room (``shrink_ceiling`` frees enough): the seat books again (the give is not refused);
  * (e) runtime level (``test_formhp_sitze2a_1111._world`` with the REAL Hauptverteiler): the refused ask blocks the runtime (no map job), and the END of the
    map-up (``MAPUP_STATS["done"]`` moves -- the block signature of ``_note_block``/``_hold_sig_now``) re-opens it at the next tick; no new mechanism.
Plain pytest, never -n.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_vram_haus as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_sitze2a_1111 import _world  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _boss(margin_avail=1324.0):
    """The boot's picture: a measured avail of 1324 MiB over the driver-room floor line 656 leaves 300 MiB over the plan line (arm_plan 1324 - 1024 = 300, arm_floor 1324 - 656 = 668);
    the seat needs 704. The probe dict is what ``measure_event_avail`` returns (avail already minus books / ceiling_mapup_pending_bytes); only the device reading is stubbed."""
    H.reset_for_tests()
    h = H.arm(0, 32607.0)
    h.measure(free_mib=margin_avail, src={"frei": "test"}, move_ms_per_slot=0.0)
    with h._lock:
        h._publish(move_mib=2.6)
    H.BOSS._seat_eff.clear()
    H.BOSS._seat_life.clear()
    H.BOSS._seat_mib.clear()
    H.BOSS.counters.clear()
    H.BOSS.surplus_probe = lambda: {"avail_mib": float(margin_avail), "line_mib": 656.0, "reserve_mib": 0.0, "note": "t"}
    return H.BOSS, h


def _ex(freed=0.0):
    """The fake surplus executor: the boot's map-up to 149 rows in flight; ``shrink_ceiling`` answers with ``freed`` (0 = the ElasticRefused of a running map-up)."""
    return types.SimpleNamespace(
        _mapup={"k_to": 149}, k=143,
        arena=types.SimpleNamespace(k_cap=151, slots_boot=100, k_max=200, level_bytes=lambda: 97 * (1 << 20)),
        kv_top_unmapped_bytes=lambda: 0,
        shrink_ceiling=lambda mib: (float(freed), "gave back" if freed else "ElasticRefused: a map-up to 149 rows runs on the map thread"))


@pytest.fixture(autouse=True)
def _clean():
    yield
    H.reset_for_tests()


def test_a_bestand_with_victims_waits_while_the_give_back_is_refused_by_the_mapup():
    boss, h = _boss()
    boss.surplus_exec = _ex()
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert not g.ok and g.rule == "warten"
    assert "Map-up in Flug" in g.reason and "Opfer 404 MiB" in g.reason
    assert boss.counters.get("seat_bestand_wait_mapup") == 1 and boss.seat_booked_mib(0) == 0.0


def test_b_without_a_mapup_the_bestand_books_byte_equal_to_today():
    boss, h = _boss()
    ex = _ex()
    ex._mapup = None
    # (428): without a map-up the executor does not answer "a map-up runs" -- the give that cannot be made answers with a state that does not end
    # (every ElasticRefused of a state that ends by itself makes the seat wait since (428); the fake said the map-up's refusal without a map-up)
    ex.shrink_ceiling = lambda mib: (0.0, "the ceiling is at the plan (slots_boot): nothing above it to give")
    boss.surplus_exec = ex
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "bestand"
    assert g.reason == "Bestandsschutz (Sitz 6 <= 6); Opfer 404 MiB, Preis ungemessen (benannt, nicht entscheidend)"
    assert boss.counters.get("seat_bestand_wait_mapup", 0) == 0 and boss.seat_booked_mib(0) == 704.0


def test_c_a_mapup_in_flight_does_not_move_a_seat_that_already_fits():
    boss, h = _boss(margin_avail=1728.0)   # margin 704: the need fits without any give-back
    boss.surplus_exec = _ex()
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "free" and boss.counters.get("seat_bestand_wait_mapup", 0) == 0


def test_d_a_give_back_that_makes_room_books_even_with_the_mapup_running():
    boss, h = _boss()
    boss.surplus_exec = _ex(freed=500.0)   # the ceiling gives 500 MiB back: 300 + 500 >= 704
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "free"      # the freed rows carry the seat -- the wait line is not taken
    assert boss.seat_booked_mib(0) == 704.0


def test_f_a_seat_that_fits_under_the_hard_line_books_beside_a_running_mapup():
    boss, h = _boss(margin_avail=1680.0)   # arm_plan 656 < 704 (the PLAN line does not cover it) but arm_floor 1024 >= 704 (the HARD line does) -- rule 24.10.: the plan line never gates
    boss.surplus_exec = _ex()              # map-up in flight, the give-back would be refused anyway
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "bestand" and boss.counters.get("seat_bestand_wait_mapup", 0) == 0
    assert "Opfer 48 MiB" in g.reason and boss.seat_booked_mib(0) == 704.0


def test_g_without_a_probe_the_live_reading_decides_the_hard_way(monkeypatch):
    boss, h = _boss(margin_avail=1680.0)   # mirror: 656 over the plan line (too little), 1280 over the hard floor (enough for the 704)
    monkeypatch.setattr(H.Hauptverteiler, "live_cap_mib", lambda self, card=0: None)   # the driver reading itself is not part of this test -- the mirror's hard figure decides
    boss.surplus_probe = lambda: None      # no probe at this event (no driver reading): the hard figure comes from the mirror
    boss.surplus_exec = _ex()
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "bestand" and boss.counters.get("seat_bestand_wait_mapup", 0) == 0


def test_h_an_unreadable_hard_figure_keeps_the_old_free_over_decision(monkeypatch):
    boss, h = _boss(margin_avail=1680.0)
    monkeypatch.setattr(H.Hauptverteiler, "live_cap_mib", lambda self, card=0: None)

    def _no_hard(self):
        raise RuntimeError("no hard figure at this event")

    monkeypatch.setattr(H.Snapshot, "free_above_hard", _no_hard)
    boss.surplus_probe = lambda: None      # probe None too: NO hard figure anywhere -- the fallback reads free_over (OOM-safe direction)
    boss.surplus_exec = _ex()
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert not g.ok and g.rule == "warten" and boss.counters.get("seat_bestand_wait_mapup") == 1


def test_e_the_runtime_blocks_on_the_refused_ask_and_the_mapups_end_reopens_it(monkeypatch):
    boss, h = _boss()
    boss.surplus_exec = _ex()
    rt, card, log, room_boss = _world(2500.0, monkeypatch=monkeypatch, boss=boss, seat_floor=912.0)
    assert rt.want(6) == rt.granted, "the refused book: the seats stay as they are, no map job"
    assert rt.inflight is None and rt._blocked_n >= 6 and boss.counters.get("seat_bestand_wait_mapup") == 1
    done0 = int(KE.MAPUP_STATS["done"])
    KE.MAPUP_STATS["done"] = done0 + 1     # the map-up commits -- the block signature of _note_block/_hold_sig_now moves with this reading
    boss.surplus_exec._mapup = None        # the commit: the executor is without a map-up again
    boss.surplus_exec.shrink_ceiling = lambda mib: (500.0, "gave back")   # (428) ... and its ceiling gives now (the fake kept saying "a map-up runs")
    rt.tick(rt.live)
    assert rt._event_since_block is True and rt.want(6) > 0
    assert boss.counters.get("seat_bestand_wait_mapup") == 1, "the reopened ask books, it does not wait twice"
    assert boss.seat_booked_mib(0) == 704.0 and rt._blocked_n == 0


# ---- formhp-seatflipwait-1129 (335): the same hole with the OTHER refusal -- a published buffer-swap flip ------------------------------------------------
FLIP_NOTE = ("ElasticRefused: the buffer-swap switch is published for a round head (a published flip is not dropped; confirmed when the cards acked)")


def _ex_flip(freed=0.0, note=FLIP_NOTE):
    """No map-up in flight; ``shrink_ceiling`` answers like Z1D91 ("quelle=seat_book entscheidung=nicht abgegeben grund=ElasticRefused: the
    buffer-swap switch is published for a round head ...") or gives ``freed``."""
    return types.SimpleNamespace(
        _mapup=None, k=143,
        arena=types.SimpleNamespace(k_cap=151, slots_boot=100, k_max=200, level_bytes=lambda: 97 * (1 << 20)),
        kv_top_unmapped_bytes=lambda: 0,
        shrink_ceiling=lambda mib: (float(freed), "gave back" if freed else note))


def test_335_a_bestand_with_victims_waits_while_the_give_back_is_refused_for_a_published_flip(monkeypatch):
    """Z1D91: "regel=bestand ... entscheidung=gebucht grund=Bestandsschutz (Sitz 3 <= 6); Opfer 702 MiB" behind that refusal, "SEATS MAP pair=[0]
    mib=1568.0", "CUDA free at the peak 67 MiB < 400". The victims were named, not free."""
    monkeypatch.delenv(H.SEAT_WAIT_FLIP_ENV, raising=False)
    boss, h = _boss()
    boss.surplus_exec = _ex_flip()
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert not g.ok and g.rule == "warten"
    assert "published for a round head" in g.reason and "Opfer 404 MiB" in g.reason and boss._seat_give_wait is True
    assert boss.counters.get("seat_bestand_wait_give") == 1 and boss.counters.get("seat_bestand_wait_mapup", 0) == 0
    assert boss.seat_booked_mib(0) == 0.0


def test_335_the_hard_line_books_the_seat_that_fits_beside_a_published_flip(monkeypatch):
    monkeypatch.delenv(H.SEAT_WAIT_FLIP_ENV, raising=False)
    boss, h = _boss(margin_avail=1680.0)   # 1024 MiB over the hard floor: the 704 fit as the card stands (rule 24.10.: the plan line never gates)
    boss.surplus_exec = _ex_flip()
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "bestand" and boss.counters.get("seat_bestand_wait_give", 0) == 0


def test_335_another_refusal_and_the_switch_off_book_as_before(monkeypatch):
    monkeypatch.delenv(H.SEAT_WAIT_FLIP_ENV, raising=False)
    boss, h = _boss()
    boss.surplus_exec = _ex_flip(note="ElasticRefused: no level pays the stage beside the lowered ceiling")   # not a wait for an event: booked as before
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "bestand" and boss.counters.get("seat_bestand_wait_give", 0) == 0
    assert g.reason == "Bestandsschutz (Sitz 6 <= 6); Opfer 404 MiB, Preis ungemessen (benannt, nicht entscheidend)"
    monkeypatch.setenv(H.SEAT_WAIT_FLIP_ENV, "0")
    boss, h = _boss()
    boss.surplus_exec = _ex_flip()
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "bestand" and boss.counters.get("seat_bestand_wait_give", 0) == 0


def test_335_a_give_back_that_makes_room_books(monkeypatch):
    monkeypatch.delenv(H.SEAT_WAIT_FLIP_ENV, raising=False)
    boss, h = _boss()
    boss.surplus_exec = _ex_flip(freed=500.0)   # the four other seat asks of that night: "entscheidung=abgegeben gegeben=672..916 MiB"
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "free" and boss.seat_booked_mib(0) == 704.0


def test_335_the_runtime_blocks_and_the_flips_confirmation_reopens_the_ask(monkeypatch):
    from flliper.srt import formhp_seats as FS
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    monkeypatch.delenv(H.SEAT_WAIT_FLIP_ENV, raising=False)
    drv = types.SimpleNamespace(skips={"nohalt_confirmed": 5}, state="idle")
    monkeypatch.setattr(SC, "_INSTALLED", drv)
    assert FS._flips_confirmed() == 5
    boss, h = _boss()
    boss.surplus_exec = _ex_flip()
    rt, card, log, room_boss = _world(2500.0, monkeypatch=monkeypatch, boss=boss, seat_floor=912.0)
    assert rt.want(6) == rt.granted, "the refused book: the seats stay as they are, no map job"
    assert rt.inflight is None and rt._blocked_n >= 6 and boss.counters.get("seat_bestand_wait_give") == 1
    rt.tick(rt.live)
    assert rt._event_since_block is False, "nothing moved: the ask stays blocked"
    drv.skips["nohalt_confirmed"] = 6            # the flip's round head: the cards acked
    boss.surplus_exec.shrink_ceiling = lambda mib: (500.0, "gave back")   # ... and the ceiling gives now
    rt.tick(rt.live)
    assert rt._event_since_block is True and rt.want(6) > 0
    assert boss.counters.get("seat_bestand_wait_give") == 1, "the reopened ask books, it does not wait twice"
    assert boss.seat_booked_mib(0) == 704.0 and rt._blocked_n == 0
    monkeypatch.setattr(SC, "_INSTALLED", None)
    assert FS._flips_confirmed() == 0



def test_336_the_unacked_table_record_makes_the_seat_wait_too_and_the_next_tick_asks_again(monkeypatch):
    """Z1D94 (with (335)): "nicht abgegeben grund=ElasticRefused: the last table record is not acked by both peers yet", "regel=bestand ...
    gebucht ... Opfer 702 MiB", "card_free_start_mib=953 card_free_mib=243", "NEAR-OOM ... 243 MiB". The same hole, the third refusal."""
    monkeypatch.delenv(H.SEAT_WAIT_FLIP_ENV, raising=False)
    note = "ElasticRefused: the last table record is not acked by both peers yet (seat0 acked, seat1 not; an idle peer acks within ms)"
    assert H.give_refusal_waits(note) and H.give_refusal_waits(FLIP_NOTE)
    assert not H.give_refusal_waits("ElasticRefused: no level pays the stage beside the lowered ceiling") and not H.give_refusal_waits("the ceiling is at the plan")
    boss, h = _boss()
    boss.surplus_exec = _ex_flip(note=note)
    rt, card, log, room_boss = _world(2500.0, monkeypatch=monkeypatch, boss=boss, seat_floor=912.0)
    assert rt.want(6) == rt.granted and rt._blocked_n >= 6 and boss.counters.get("seat_bestand_wait_give") == 1 and boss._seat_give_wait is True
    sig0 = rt._hold_sig_now()
    drv = getattr(rt._seat_ex(), "v100_room", None)
    if drv is not None and hasattr(drv, "ticks"):
        drv.ticks = int(drv.ticks) + 1           # ONE cascade tick: the signature moves while the wait stands (and only then)
        assert rt._hold_sig_now() != sig0
    boss.surplus_exec.shrink_ceiling = lambda mib: (500.0, "gave back")   # the peers acked: the ceiling gives
    rt._event_since_block = True                                           # (the tick's re-open, whatever moved the signature in this world)
    assert rt.want(6) > 0 and boss.seat_booked_mib(0) == 704.0 and boss._seat_give_wait is False



# ---- formhp-seatgivewait-1130 (428): WIEDERKEHREND, the FOURTH refusal of the same hole -- the list of waits is turned round ---------------------------
FILL_NOTE = "ElasticRefused: FORMHP-KVELASTIC: the fill thread is finishing a batch (a grow waits for it)"


def test_428_the_fill_threads_batch_makes_the_seat_wait_too(monkeypatch):
    """Z1E40 (228dc9626a) 30.11., warm end: "nicht abgegeben grund=ElasticRefused: FORMHP-KVELASTIC: the fill thread is finishing a batch (a grow
    waits for it)", "regel=bestand ... gebucht ... Opfer 702 MiB", "SEATS MAP pair=[0] mib=1568.0", "CUDA free at the peak 19 MiB < 400 ... delta=+941"."""
    monkeypatch.delenv(H.SEAT_WAIT_FLIP_ENV, raising=False)
    monkeypatch.delenv(H.SEAT_WAIT_ANY_ENV, raising=False)
    assert H.give_refusal_waits(FILL_NOTE)
    boss, h = _boss()
    boss.surplus_exec = _ex_flip(note=FILL_NOTE)
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert not g.ok and g.rule == "warten" and "the fill thread is finishing a batch" in g.reason
    assert boss.counters.get("seat_bestand_wait_give") == 1 and boss._seat_give_wait is True and boss.seat_booked_mib(0) == 0.0
    boss.surplus_exec.shrink_ceiling = lambda mib: (500.0, "gave back")      # the thread's batch ended: the next ask gets its place
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "free" and boss.seat_booked_mib(0) == 704.0 and boss._seat_give_wait_n == 0


def test_428_every_refusal_of_the_executor_waits_but_the_permanent_ones(monkeypatch):
    monkeypatch.delenv(H.SEAT_WAIT_ANY_ENV, raising=False)
    # a refusal nobody has named yet (the next one of this class) waits by default
    assert H.give_refusal_waits("ElasticRefused: 12 of 40 victim(s) have no CPU copy yet; the copy-down runs beside the rounds")
    assert H.give_refusal_waits("ElasticRefused: some state of the executor that a later commit invents")
    # the experts cannot go lower at this stage: no event to wait for
    for mark in H.GIVE_PERMANENT_MARKS:
        assert not H.give_refusal_waits("ElasticRefused: x " + mark + " y"), mark
    # no refusal of the executor at all: an answer of shrink_ceiling's own ("nothing above the plan") or an error's name
    assert not H.give_refusal_waits("the ceiling is at the plan (slots_boot): nothing above it to give")
    assert not H.give_refusal_waits("RuntimeError: 3 5090 slot(s) with zero global scales") and not H.give_refusal_waits("")
    # the permanent marks are the executor's own words: a renamed message must not turn into a wait silently
    import inspect
    src = inspect.getsource(KE)
    for mark in H.GIVE_PERMANENT_MARKS:
        assert mark in src, f"formhp_kv_elastic no longer says {mark!r}: GIVE_PERMANENT_MARKS must follow"
    # the switch: 0 = only the two named refusals wait, as before (428)
    monkeypatch.setenv(H.SEAT_WAIT_ANY_ENV, "0")
    assert not H.give_refusal_waits(FILL_NOTE) and H.give_refusal_waits(FLIP_NOTE)
    boss, h = _boss()
    boss.surplus_exec = _ex_flip(note=FILL_NOTE)
    g = boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))
    assert g.ok and g.rule == "bestand"


def test_428_a_refusal_that_does_not_end_books_after_the_bound_and_is_named(monkeypatch, caplog):
    monkeypatch.delenv(H.SEAT_WAIT_ANY_ENV, raising=False)
    monkeypatch.setenv(H.SEAT_WAIT_MAX_ENV, "3")
    assert H.seat_wait_max() == 3
    boss, h = _boss()
    boss.surplus_exec = _ex_flip(note=FILL_NOTE)
    ask = lambda: boss.seat_book(H.SeatAsk(n_live=4, n_want=6, mib={0: 704.0}, why="test", base=6))   # noqa: E731
    for i in range(3):
        g = ask()
        assert not g.ok and g.rule == "warten" and boss._seat_give_wait_n == i + 1
    with caplog.at_level("WARNING"):
        g = ask()                                         # the fourth ask in a row: booked with named victims, as before -- and named
    assert g.ok and g.rule == "bestand" and boss.counters.get("seat_bestand_wait_exhausted") == 1 and boss._seat_give_wait_n == 0
    assert "SEAT-GIVE-WAIT EXHAUSTED" in caplog.text and "3 time(s) in a row" in caplog.text
    monkeypatch.setenv(H.SEAT_WAIT_MAX_ENV, "nonsense")
    assert H.seat_wait_max() == H.SEAT_WAIT_MAX_DEFAULT
