# SPDX-License-Identifier: Apache-2.0
"""formhp-stage-claim-1111 + review fixes F1/F2/F3/F5/F7/F8 (Swap-Staging: the Pauschalposten becomes an asked, event-bound claim).
The job ASKS ``Hauptverteiler.stage_book`` for its staging room at the launch -- AFTER ``_build_items`` / ``_assign_k`` (neither allocates VRAM;
review F1: a refusal inside the build must not leave a standing claim) -- and everything that ends the launch after the accepted ask hands the
booking back (try/except net: ``_stage_claim_clear('launch failed')``). The shadows of the named homes are dropped AFTER the accepted ask, never
before (refusal keeps them; review F1). Accepted booking IS the cap of the staging room: ``set_pass_stage_book(bytes)`` (review F2 -- the room
``staging_room_bytes`` already takes ``min(room, pass_stage_cap_bytes())``), and the job's size counts BOTH halves, mailbox / BAR1 and
``job.local`` / ``dev_land`` (CPU -> host rows are real VRAM on the host card). The ceiling: chunk_fit's book when it stands, else the job's OWN
cap ``FLLIPER_FORMHP_STAGE_CLAIM_CAP_MIB`` (default 256) -- KEEP_STAGE=0 gives 0 and 0 does NOT mean 'no cap' (review F2). Refusal = nothing
started + a ROOM-WANT wish (``lendack.want(who='stage')``): the next job start is held, the re-ask happens ONLY at a release event --
``stage_release`` through ``_stage_claim_clear``, ``note_kv_grow``, ``on_prefill_chain_end`` (review F3); the boss line of the refusal is
throttled like the driver's (first 3, then every 32nd -- review F3). The decision runs under the card's ``_decide_lock`` and raises the need by
everything standing on the card: booked seats, the lent ROOM, kept regions, the card's USER RESERVE (rule 24.10.), through the real
``arena_may_claim`` path (review F5). Refusal is its own type ``StageRefusedError(BuildRefusedError)``: the five launch callers keep their
build counters, the staging counts ``skips['stage_refused']`` alone (review F8). ``close()`` gives the claim back (review F7). chunk_fit stays
the owner's page -- called through ``getattr`` only, tested against a stub. CPU only.
"""

from __future__ import annotations

import os
import sys
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_lendack as ld  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

D = sc.CascadeSwapDriver
HOST_CARD = 0                                   # _card_of_tier(TIER_HOST)


def setup_function(_f):
    vh.reset_for_tests()
    vh._LOG.keep_lines = 200
    cf.set_user_reserve_mib(0)


def _stub_cf(monkeypatch, calls, cap_bytes=64 << 20):
    cf_stub = types.SimpleNamespace(stage_claim_set=lambda mib, why="": calls.append(("set", float(mib), str(why))),
                                    stage_claim_clear=lambda why="": calls.append(("clear", str(why))),
                                    stage_book_bytes=lambda: int(cap_bytes))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_chunk_fit", cf_stub)
    return cf_stub


def _drv2(**kw):
    """Driver for the launch protocol: staging halves are plain list counts, the heavy seams are stubbed."""
    d = object.__new__(D)
    d.skips = {}
    d.executor = types.SimpleNamespace()
    d.ticks = 0
    d.next_job = 3
    d.job = None
    d.state = D.IDLE
    d.disabled = None
    d.holder = None
    d.settings = types.SimpleNamespace(background=True, cpu_bulk=False)
    d.mailbox = types.SimpleNamespace(xfer={}, codec=types.SimpleNamespace(for_layer=lambda l: types.SimpleNamespace(nbytes=2 * 2 ** 20)),
                                      bar=None, slots=8)
    d.store = types.SimpleNamespace(mover=types.SimpleNamespace(d2h_pinned=0, d2h_pageable=0, d2h_calls=0))
    d.control = types.SimpleNamespace(acked=lambda: True, acked_nowait=lambda: True, send=lambda *a, **k: None)
    d._ack_ok = lambda: True
    d._overlap_ok = lambda job: False
    d._run_bg = lambda *a: None
    d._send_prepare = lambda: None
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def _job2(n_down=3, n_up=0, n_local=0, **kw):
    j = sc._Job(3, [], {}, 0, 0)
    j.down = [(1, 0, l, e, 1, e) for l, e in enumerate(range(n_down))]
    j.up = [(1, 0, l, e, 1, e) for l, e in enumerate(range(n_up))]
    j.local = [(l, e, 1, e, 3, e) for l, e in enumerate(range(n_local))]
    j.bdown = []
    j.bup = []
    j.dev_land = []
    for k, v in kw.items():
        setattr(j, k, v)
    return j


# --------------------------------------------------------------------------------- the Hauptverteiler decision (BOSS side)
def test_stage_book_books_the_post_only_while_the_claim_stands(monkeypatch):
    vh.arm(0, 32607.0)                                                     # an armed card so konten() shows it
    monkeypatch.setattr(vh.BOSS, "arena_may_claim", lambda card, mib: (True, ""))
    assert vh.BOSS.stage_book(HOST_CARD, 40.0, why="swap") == (True, "")
    assert vh.BOSS.stage_booked_mib(0) == 40.0 and vh.BOSS.konten()[0]["posten"]["swap-staging"] == 40.0     # Posten rides while the claim stands
    vh.BOSS.stage_release(0, why="commit")
    assert vh.BOSS.stage_booked_mib(0) == 0.0 and "swap-staging" not in vh.BOSS.konten()[0]["posten"]
    vh.BOSS.stage_release(0, why="again")                                        # idempotent: nothing happens twice
    assert vh.BOSS.counters["stage_book_ok"] == 1 and vh.BOSS.counters["stage_release"] == 1
    assert not any("ev=stage_book" in ln for ln in vh._LOG.lines)                # accepted: no boss line


def test_refused_boss_line_is_throttled_like_the_drivers(monkeypatch):
    monkeypatch.setattr(vh.BOSS, "arena_may_claim", lambda card, mib: (False, "unter der Bodenlinie"))
    for k in range(5):
        assert vh.BOSS.stage_book(0, 30.0, why="ring") == (False, "unter der Bodenlinie")
    lines = [ln for ln in vh._LOG.lines if "ev=stage_book" in ln]
    assert len(lines) == 3 and vh.BOSS.counters["stage_book_refused"] == 5       # first three, then every 32th -- never one line per round


def test_the_real_arena_path_raises_the_need_by_standing_posts_and_the_reserve(monkeypatch):
    """Review F5: no patched judge -- the decision runs over ``arena_may_claim`` and the ask is raised by EVERYTHING that already
    stands on the card: booked seats, the lent ROOM, kept regions, the card's USER RESERVE (rule 24.10.)."""
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_vram_ledger", None)      # the chunk_fit keep is the reserve figure here
    h = vh.arm(0, 20480.0)
    h.measure(live_free_mib=1000.0, hard_floor_mib=400.0, owners={"room": 50.0})   # live - floor = 600 MiB above the hard line
    cf.set_user_reserve_mib(50)                                                    # The reserve keeps functioning
    vh.BOSS._seat_mib[0] = 100.0                                                   # standing seat bytes on this card
    vh.BOSS.keep_region(1, 0, 50.0, "test")                                        # a kept region of this card stands too
    orig = vh.BOSS.arena_may_claim                                                 # the REAL judge stays: a probe only records what reaches it
    seen: list = []

    def probe(card: int, mib: float):
        seen.append(float(mib))
        return orig(card, mib)

    monkeypatch.setattr(vh.BOSS, "arena_may_claim", probe)
    held = vh.BOSS.seat_booked_mib(0) + vh.BOSS.kept_mib(0) + float(h.snapshot.room_mib()) + vh.BOSS._card_reserve_mib(0)
    assert held >= 200.0                                                           # seats + kept + reserve at least (the lent room counts when it stuck)
    ok0, why0 = vh.BOSS.stage_book(0, 40.0, why="swap")
    # formhp-stagelive-1117 : what stands on the card is out of its live free already -- the ask is raised by the USER's reserve alone
    reserve = vh.BOSS._card_reserve_mib(0)
    assert reserve == 50.0
    assert seen[0] == 40.0 + reserve and ok0 is True and ok0 == (orig(0, seen[0]))[0]
    vh.BOSS.stage_release(0, why="commit")
    ok1, why1 = vh.BOSS.stage_book(0, 551.0, why="swap")                           # 600 MiB above the hard line, 50 of them reserved: one MiB too many
    assert seen[1] == 551.0 + reserve and ok1 is False and "live free" in why1      # refuses by the REAL wording -- the reserve tipped it
    assert vh.BOSS.counters["stage_book_refused"] == 1
    monkeypatch.setenv("FLLIPER_FORMHP_STAGE_BOOK_LIVE", "0")                      # the form before: everything standing is counted a second time
    vh.BOSS.stage_book(0, 40.0, why="swap")
    assert seen[2] == 40.0 + held
    vh.BOSS.stage_release(0, why="commit")


# --------------------------------------------------------------------------------- the launch protocol (review F1 / F3)
def test_the_ask_follows_build_and_assign_and_the_late_failure_hands_the_booking_back(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    calls: list = []
    _stub_cf(monkeypatch, calls, cap_bytes=64 << 20)
    monkeypatch.setattr(D, "_build_items", lambda drv, job: calls.append(("build",)))
    monkeypatch.setattr(sc, "_assign_k", lambda job: calls.append(("assign",)))
    monkeypatch.setattr(vh.BOSS, "arena_may_claim", lambda card, mib: (True, ""))
    d = _drv2()
    d._launch(_job2(n_down=3))                                # three experts x 2 MiB
    assert [c[0] for c in calls[:3]] == ["build", "assign", "set"]      # review F1: the ASK sits after both (they allocate no VRAM), before the job opens
    assert calls[2][1] == 6.0
    assert vh.BOSS.stage_booked_mib(HOST_CARD) == 6.0                  # the account carries the SAME figure ...
    assert sc._PASS_STAGE_BOOK["bytes"] == int(round(6.0 * (1 << 20)))  # ... and the booking IS the cap of the staging room (review F2)
    d._overlap_ok = lambda job: (_ for _ in ()).throw(RuntimeError("late seam failure"))     # anything after the accepted ask fails
    try:
        d._launch(_job2(n_down=3))
    except RuntimeError:
        pass
    assert calls[-1] == ("clear", "launch failed")                     # the review F1 net: a late end hands the booking back
    assert vh.BOSS.stage_booked_mib(HOST_CARD) == 0.0 and sc._PASS_STAGE_BOOK["bytes"] is None


def test_a_build_refusal_leaves_no_claim_and_a_staging_refusal_sets_the_wish(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    calls: list = []
    _stub_cf(monkeypatch, calls)
    monkeypatch.setattr(D, "_build_items", lambda drv, job: (_ for _ in ()).throw(sc.BuildRefusedError("lane too narrow")))
    d = _drv2()
    try:
        d._launch(_job2())                                             # review F1: the build refused BEFORE the ask -> nothing to leak
    except sc.BuildRefusedError:
        pass
    assert calls == [] and vh.BOSS.stage_booked_mib(HOST_CARD) == 0.0
    monkeypatch.setattr(D, "_build_items", lambda drv, job: None)
    monkeypatch.setattr(sc, "_assign_k", lambda job: None)
    monkeypatch.setattr(vh.BOSS, "arena_may_claim", lambda card, mib: (False, "kein Raum über der Planlinie"))
    d = _drv2()
    try:
        d._launch(_job2())
    except sc.StageRefusedError as exc:                                # review F8: its own type, counted by the ask alone
        assert "kein Raum über der Planlinie" in str(exc)
    else:
        raise AssertionError("the refused ask must end the launch")
    assert d.skips == {"stage_refused": 1} and d.job is None           # nothing started; no build-refusal counter involved
    assert calls == [] and float(getattr(d, "room_wanted", 0.0)) > 0.0     # review F3: the wish stands -- the NEXT job start is held
    # formhp-stageplan-1117: a wish that only the refused staging set stops no planning (a job that needs no 5090 staging goes on; one that asks again is refused at
    # its ask); with the switch off it holds the next job as before, the room's own job excepted
    assert ld.defer(d, "job", _job2()) is False
    monkeypatch.setenv("FLLIPER_FORMHP_STAGE_HOLD_PLANS", "0")
    assert ld.defer(d, "job", _job2()) is True and ld.defer(d, "job", _job2(room="out")) is False   # ROOM-WANT form: the room's own job goes on
    d._stage_claim_clear("release")                                    # the release event ends the wish: exactly one re-ask window
    assert ld.defer(d, "job", _job2()) is False


def test_our_own_ceiling_stands_when_keep_stage_closes_the_book(monkeypatch):
    """Review F2: ``stage_book_bytes()`` == 0 (KEEP_STAGE=0) must NOT mean 'no ceiling' -- the job asks its size, at most
    ``FLLIPER_FORMHP_STAGE_CLAIM_CAP_MIB`` (choice made here, default 256 MiB)."""
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_STAGE_CLAIM_CAP_MIB", "8")
    calls: list = []
    _stub_cf(monkeypatch, calls, cap_bytes=0)                          # KEEP_STAGE=0: chunk_fit's book answers 0
    monkeypatch.setattr(D, "_build_items", lambda drv, job: None)
    monkeypatch.setattr(sc, "_assign_k", lambda job: None)
    monkeypatch.setattr(vh.BOSS, "arena_may_claim", lambda card, mib: (True, ""))
    d = _drv2()
    d._launch(_job2(n_down=20, n_up=10))                               # 30 experts x 2 MiB = 60 -> own cap 8
    assert calls == [("set", 8.0, "swap")]
    d = _drv2()
    d._launch(_job2(n_down=2, n_up=1, n_local=1))                      # 4 x 2 MiB = 8 stays 8: local/dev_land rows count too (review F2)
    assert calls[1] == ("set", 8.0, "swap")


def test_the_shadow_flip_asks_nothing_and_close_hands_the_claim_back(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    calls: list = []
    _stub_cf(monkeypatch, calls)
    monkeypatch.setattr(vh.BOSS, "arena_may_claim", lambda card, mib: (True, ""))
    monkeypatch.setattr(D, "_build_items", lambda drv, job: None)
    monkeypatch.setattr(sc, "_assign_k", lambda job: None)
    d = _drv2()
    d._launch(_job2(shadow_flip=True))                                # the flip's COMMIT lands on ready shadows: no staging half, no ask
    assert calls == [] and d.state == D.STAGING_UP
    d._launch(_job2())                                                 # the plain job asks AFTER build/assign ...
    assert calls == [("set", 6.0, "swap")]
    d._commit_fence = lambda: None                                     # review F7: closing hands the claim back
    d._thread = None
    d._prerow_drop = lambda why: None
    d._plan_cancel = lambda: None
    d.close()
    assert calls[-1] == ("clear", "close") and vh.BOSS.stage_booked_mib(HOST_CARD) == 0.0


def test_every_job_end_site_hands_the_claim_back_and_the_refusal_is_its_own_type():
    src = open(sc.__file__, encoding="utf-8").read()
    jobs = src.count("self.job = None")                                                                 # every site that ends a job
    assert jobs == 20 and src.count("self._stage_claim_clear(") == jobs + 2                             # one clear per site + close()'s + the launch-net
    for site in ("_commit_finish", "_nack_drop", "_scale_nack_drop", "_stale_drop", "_nonfinite_drop", "_map_bound_drop", "yield_to_kv", "_disable",
                 "_lane_drop", "_stage_nack_apply", "_oom_recover", "_seat_off_recover", "drop_room_back", "_room_remap", "_fill_finish", "_capacity_drop", "_undone_drop", "_out_closed", "close"):
        assert f'self._stage_claim_clear("{site}")' in src, site
    assert src.count("except StageRefusedError as exc:") == src.count("except BuildRefusedError as exc:") == 5     # every caller separates it (review F8)
    assert src.count("set_pass_stage_book(int(round(ask * (1 << 20))))") == 1                   # the booking is the cap (review F2)
    assert src.count("_lendack.want(self, who=\"stage\")") == 1                                 # the wish on refusal (review F3)
    vh_src = open(vh.__file__, encoding="utf-8").read()
    assert vh_src.count("def _card_reserve_mib(") == 1 and vh_src.count("arena_may_claim(c, need + held + reserve)") == 1
