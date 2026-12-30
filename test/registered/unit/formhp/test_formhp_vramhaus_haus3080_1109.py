# SPDX-License-Identifier: Apache-2.0
"""formhp-haus3080-1109: the three defects of the VRAM household seen live in boot 230v7x6 (image rev 4a0f9ca61,
``boot_weg2_dkrnfnvfp4bbar1sw311091007_4a0f9ca619_1109_100728.D.log``, card 0 = RTX 5090, cards 1/2 = RTX 3080, 3/4 = V100).

DEFECT 1: only "FORMHP-VRAMHAUS ARMED card=0/3/4" -- the 3080 households were armed at their first ASK (PF2b, inactive).
    Pinned: the board's attach (``formhp_peer_vram.attach_host``) arms card 1 and card 2 with their plan-ledger lines; V100 cards are left to their mirror.
DEFEKT 2a LEIH-ETA: "323 Opfer x gemessene ms/Zug 109943 ms" = 323 x the LAST job's job_ms / moves (job 1 move 340 ms); the same minute's 96-move jobs ran
    150-450 ms. Pinned: the move cost is a least-squares line over the jobs (fixed + per move); a grant's slots are converted to moves (1 slot = 1068 MiB
    carried 323 victims; "slots 1 ... max 15 ms").
DEFEKT 2b PF2B-REGIONS: "FORMHP-PF2B-REGIONS NOT opened on rank 0/1/2" while the ledger booked 2146 / 1058 MiB -> SELFTEST over-booked -2279 / -1363 and
    CHUNK-FIT "physical room 173 MiB". Pinned: boot_open rebooks the entry to what opened (0 = released).
EPISODE-DECODE (optimisation: lend/return churn beside the decode; the reported bs6 drop was a measuring error): "grant room 10441->4272 (-6170) surplus back", the give-back did not land, the
    episode kept 10441 MiB standing beside 6 decoding seats (POST-RETURN cold ratio 15.23). Pinned: a decode batch beside a standing room above the
    last grant ends the episode; within the grant it stands as before.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_boot as pbt  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

VRAMHAUS_ON = True
MIB = 1 << 20

# 230v7x6 relocation jobs (moves, dauer ms) in the 60 s before (the "ev=relocation" lines 7427..18414), and the refusal at 12983:
# "(323 Opfer x gemessene ms/Zug 109943 ms) nicht vor den schmalen Pässen für den Rest (1541 ms)" right after "job=... moves=1 ... dauer=340 ms"
JOBS_X6 = [(96, 217.0), (1, 197.0), (96, 211.0), (57, 128.0), (22, 114.0), (5, 95.0), (42, 113.0), (5, 57.0), (30, 164.0), (13, 95.0),
           (6, 98.0), (7, 93.0), (8, 115.0), (8, 98.0), (5, 69.0), (9, 91.0), (15, 83.0), (10, 960.0), (1, 201.0), (28, 765.0), (10, 121.0),
           (1, 53.0), (20, 88.0), (15, 434.0), (32, 122.0), (21, 431.0), (43, 306.0), (46, 464.0), (22, 118.0), (8, 463.0), (1, 340.0)]


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    for k in ("FLLIPER_FORMHP_VRAMHAUS_PEER", "FLLIPER_FORMHP_VRAMHAUS_EPISODE_DECODE", "FLLIPER_FORMHP_PF2B_REGIONS_REBOOK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", "0")   # formhp-7xb5-1109 F5: this file pins the EPISODE-DECODE rules (the room stands / trims beside a decode batch); the F5 rule is test_formhp_vramhaus_f5_1109.py
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()


def _haus5090():
    clk = _Clock()
    s = vh._LineSink()
    s.keep_lines = 400
    h = vh.Haushalt(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=clk, sink=s)
    h.measure(free_mib=1197.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0}, slot_mib=1068.0, room_ceiling_mib=10441.0, partner_free_places=2000)
    return h, clk


# ---------------------------------------------------------------------------------------------------------------------------------------------
# DEFEKT 2a: LEIH-ETA
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_repro_x6_the_last_one_move_job_became_the_rate():
    """Before: move_ms_per_slot = the last job's 340 ms / 1 move -> 323 x 340 = 109820 ms expected for the victims."""
    h, _clk = _haus5090()
    for i, (m, ms) in enumerate(JOBS_X6):
        h.note_relocation(job_id=100 + i, room="-", to_v100=m, to_peer=0, to_cpu=0, moves=m, job_ms=ms, rounds=5)
    exp, _src = h.move_cost(323)
    assert exp < 5000.0, f"323 victims priced at {exp:.0f} ms (the single 1-move job's latency as a per-move rate)"
    assert h.snapshot.move_ms_per_slot < 20.0 and h.snapshot.move_fixed_ms > 50.0


def test_fit_is_fixed_plus_per_move_and_degenerates_to_the_throughput():
    a, b = vh.fit_move_cost([(1, 100.0), (101, 300.0), (201, 500.0)])
    assert a == pytest.approx(98.0) and b == pytest.approx(2.0)
    assert vh.fit_move_cost([(192, 5720.0)]) == (0.0, pytest.approx(5720.0 / 192))       # one job: the old single-job rate
    assert vh.fit_move_cost([(96, 200.0), (96, 300.0), (96, 250.0)]) == (0.0, pytest.approx(750.0 / 288))  # no spread: throughput
    assert vh.fit_move_cost([]) == (0.0, 0.0)


def test_refusal_expects_the_line_not_the_last_job():
    h, _clk = _haus5090()
    for i, (m, ms) in enumerate(JOBS_X6):
        h.note_relocation(job_id=100 + i, room="-", to_v100=m, to_peer=0, to_cpu=0, moves=m, job_ms=ms, rounds=5)
    _w, _b, why = h.room_refused("victims", True, rest_rows=192 * 5, victims=323)
    assert "ms fix +" in why or "ms/Zug" in why
    assert "109943" not in why and "x gemessene ms/Zug" not in why


def test_grant_max_wait_counts_moves_not_slots():
    """230v7x6: "grant room 0->1068 (+1068) ... slots 1 opfer partner=1 ... warte=victims-moved max 15 ms" for a lend that moved 323 victims."""
    h, _clk = _haus5090()
    h.measure(move_ms_per_slot=2.0, move_fixed_ms=100.0, move_mib=1068.0 / 323.0)
    g = h.pass_start(vh.Ask("chunk-room", 629.0, rows=192))
    assert g.lend_slots == 1 and g.to_partner == 1
    assert g.max_wait_ms == pytest.approx(100.0 + 323 * 2.0)
    assert "zuege=323" in h.sink.lines[-1]


def test_unknown_move_size_keeps_the_slot_arithmetic():
    h, _clk = _haus5090()
    h.measure(move_ms_per_slot=2.0)
    g = h.pass_start(vh.Ask("chunk-room", 629.0, rows=192))
    assert g.max_wait_ms == pytest.approx(2.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# EPISODE-DECODE (optimisation)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _relend(h):
    h.note_relocation(job_id=1, room="back", to_v100=0, to_peer=0, to_cpu=0, moves=752, job_ms=1346.0, rounds=37)
    h.note_relocation(job_id=2, room="out", to_v100=298, to_peer=0, to_cpu=0, moves=298, job_ms=9627.0, rounds=230)


def test_repro_x6_a_decode_batch_beside_the_surplus_room_kept_it():
    h, clk = _haus5090()
    _relend(h)
    h.measure(free_mib=8427.0, owners={vh.ROOM: 10441.0})
    g = h.pass_start(vh.Ask("chunk-room", 3010.0, rows=5568))         # "grant room 10441->4272 (-6170) surplus back"
    assert g.room_target_mib < 10441.0
    r = h.pass_end(True, event=1, room_mib=10441.0, episode_open=True)  # the give-back did not land: 10441 still held
    assert r.stand
    clk.t += 0.2
    r = h.decode_break(room_mib=10441.0, episode_open=True)            # 6 seats decode beside it
    # formhp-vramboss-1109 F3 (review-haus3080-1109): only the SURPLUS above the grant goes back, the grant stands for the episode's next pass
    assert r.stand and r.give_mib == pytest.approx(10441.0 - g.room_target_mib), "the surplus room stood beside the decode"
    assert h.snapshot.room_mib() == pytest.approx(g.room_target_mib) and h.standing()
    assert h.counters.get("episode_decode_surplus") == 1 and h.counters.get("episode_decode_trim") == 1
    assert "above the last grant" in h.sink.lines[-1] and "only the surplus" in h.sink.lines[-1]
    # the next pass of the same episode re-lends at most what the trim's measured free lacks -- never the whole grant again (no back job + out job
    # of the full room per pass); the free after the trim landed = 8427 - the surplus
    h.measure(free_mib=8427.0 - r.give_mib)
    g2 = h.pass_start(vh.Ask("chunk-room", 3010.0, rows=5568))
    assert g2.room_delta_mib < g.room_target_mib


def test_f3_boss_off_returns_the_whole_room_as_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS", "0")
    h, clk = _haus5090()
    _relend(h)
    h.measure(free_mib=8427.0, owners={vh.ROOM: 10441.0})
    h.pass_start(vh.Ask("chunk-room", 3010.0, rows=5568))
    assert h.pass_end(True, event=1, room_mib=10441.0, episode_open=True).stand
    clk.t += 0.2
    r = h.decode_break(room_mib=10441.0, episode_open=True)
    assert not r.stand and r.give_mib == pytest.approx(10441.0)


def test_f3_hooks_trim_the_room_to_the_kept_bytes():
    import inspect

    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_scheduler_hooks as hk

    src = inspect.getsource(hk)
    assert "haus_keep_bytes=_keep" in src and "_hr.stand and float(getattr(_hr, \"give_mib\", 0.0) or 0.0) > 0" in src
    assert "haus_keep_bytes" in inspect.signature(cf.ChunkFit.room).parameters
    assert 'want, cause = min(int(held), max(0, int(haus_keep_bytes))), "vramhaus-surplus"' in inspect.getsource(cf.ChunkFit.room)


def test_a_room_inside_the_grant_still_stands_beside_the_decode():
    h, clk = _haus5090()
    _relend(h)
    h.measure(free_mib=1197.0, owners={vh.ROOM: 0.0})
    g = h.pass_start(vh.Ask("chunk-room", 3813.0, rows=3072))
    room = g.room_target_mib
    assert room > 0
    assert h.pass_end(True, event=1, room_mib=room, episode_open=True).stand
    clk.t += 0.2
    assert h.decode_break(room_mib=room, episode_open=True).stand
    assert h.counters.get("episode_decode_surplus", 0) == 0


def test_switch_off_keeps_the_old_episode(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_EPISODE_DECODE", "0")
    h, clk = _haus5090()
    _relend(h)
    h.measure(free_mib=8427.0, owners={vh.ROOM: 10441.0})
    h.pass_start(vh.Ask("chunk-room", 3010.0, rows=5568))
    assert h.pass_end(True, event=1, room_mib=10441.0, episode_open=True).stand
    clk.t += 0.2
    assert h.decode_break(room_mib=10441.0, episode_open=True).stand


# ---------------------------------------------------------------------------------------------------------------------------------------------
# DEFEKT 1: 3080 households armed at boot
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _ledger_with_plan(monkeypatch):
    b = lambda tot, res: types.SimpleNamespace(total_mib=tot, user_reserve_mib=res, floor_mib=res + 400)  # noqa: E731
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_vram_ledger",
                        types.SimpleNamespace(plan=lambda: types.SimpleNamespace(cards=[b(32607, 0), b(20480, 0), b(20480, 0), b(14500, 0),
                                                                                          b(14500, 0)])))


def test_repro_x6_no_3080_household_without_an_ask(monkeypatch):
    _ledger_with_plan(monkeypatch)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", types.SimpleNamespace(view=lambda c: {"free": 0.0, "ret": 0.0, "rounds": 0.0}))
    assert 1 not in vh._CARDS and 2 not in vh._CARDS                    # nothing asked: today no household exists


def test_board_attach_arms_both_3080_households_with_their_lines(monkeypatch):
    _ledger_with_plan(monkeypatch)
    from flliper.srt import formhp_peer_vram as pv

    share = types.SimpleNamespace(stats=[[0.0] * 64 for _ in range(5)])
    monkeypatch.setattr(pv, "_cols", lambda: types.SimpleNamespace(**{k: i for i, k in enumerate(
        ("ST_PV_FREE", "ST_PV_RET", "ST_PV_A", "ST_PV_B", "ST_PV_AMAX", "ST_PV_LASTMIN", "ST_PV_NEAR", "ST_PV_TRIMS", "ST_PV_TRIMMIB", "ST_PV_TRIMMS",
         "ST_PV_ROUNDS", "ST_PV_NEAR_T", "ST_PV_SUB", "ST_PV_SBLOB", "ST_CAP", "ST_PV_RING", "ST_PV_PHYS", "ST_PV_STG_MEAS", "ST_PV_STG_BOUND"))}))
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    vh.register_v100(3, lambda: (0, 0), total_mib=16144.0)
    vh.register_v100(4, lambda: (0, 0), total_mib=16144.0)
    pv.attach_host(share)
    try:
        assert set(vh._PEERS_AT_BOOT) == {1, 2}
        for c in (1, 2):
            s = vh._CARDS[c].snapshot
            assert s.total_mib == 20480 and s.plan_line_mib == vh.PLAN_FREE_MIB and s.hard_floor_mib == 400
        assert 3 not in vh._CARDS and 4 not in vh._CARDS                # the V100 mirror arms them at their published word
        armed = [ln for ln in vh._LOG.lines if ln.startswith("FORMHP-VRAMHAUS ARMED card=1 ") or ln.startswith("FORMHP-VRAMHAUS ARMED card=2 ")]
        assert len(armed) == 2, vh._LOG.lines[-6:]
        assert any("PEER card=1 armed at boot" in ln for ln in vh._LOG.lines)
        # an unpublished row (0 / 0 rounds) is no measurement: the free stays unread (stale -> OOM-safe direction)
        assert vh._CARDS[1].snapshot.free_t < 0
        share.stats[1][0], share.stats[1][1], share.stats[1][10] = 2500.0, 900.0, 3.0   # the peer's first round start published
        assert vh.get(1).snapshot.free_mib == 3400.0
    finally:
        pv.detach_host()


def test_register_peers_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_PEER", "0")
    assert vh.register_peers([1, 2]) == ()
    assert not vh._CARDS


def test_partner_tick_folds_the_boot_armed_3080(monkeypatch):
    _ledger_with_plan(monkeypatch)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", types.SimpleNamespace(view=lambda c: {"free": 3000.0, "ret": 0.0, "rounds": 5.0}))
    assert vh.register_peers([1, 2]) == (1, 2)
    seen = []
    from flliper.srt import feature_effect_lines as fel

    monkeypatch.setattr(fel, "vram_haushalt_card", lambda card, e: seen.append((card, e.get("armed_at_boot"), e.get("free_mib"))))
    assert vh.partner_effect_tick(now=1e9) == 2
    assert sorted(seen) == [(1, 1.0, 3000.0), (2, 1.0, 3000.0)]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# DEFEKT 2b: PF2b regions booked = what opened
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Led:
    def __init__(self, name, mib):
        import threading

        self._lock = threading.Lock()
        self.entries = {name: types.SimpleNamespace(name=name, mib=float(mib), phase="load", source="plan")}

    def release(self, name):
        self.entries.pop(name, None)

    def book(self, name, mib, phase="serve", source=""):
        self.entries[name] = types.SimpleNamespace(name=name, mib=float(mib), phase=phase, source=source)


def test_repro_x6_regions_not_opened_but_booked():
    led = _Led("runtime: pf2b stage regions (formhp_pf2b_boot)", 2146.0)
    assert pbt.rebook_ledger(0, 0, "not opened: formhp-pf2b-credit: precondition", ledger=led) == (2146.0, 0.0)
    assert "runtime: pf2b stage regions (formhp_pf2b_boot)" not in led.entries
    assert pbt.REBOOK["mib"] == pytest.approx(2146.0)


def test_peer_entry_rebooks_to_the_opened_bytes():
    led = _Led("pf2b stage regions", 1058.0)
    assert pbt.rebook_ledger(1, 979 * MIB, "opened", ledger=led) == (1058.0, 979.0)
    assert led.entries["pf2b stage regions"].mib == pytest.approx(979.0) and led.entries["pf2b stage regions"].phase == "load"


def test_rebook_switch_off_keeps_the_plan(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS_REBOOK", "0")
    led = _Led("pf2b stage regions", 1058.0)
    assert pbt.rebook_ledger(1, 0, "x", ledger=led) is None
    assert led.entries["pf2b stage regions"].mib == 1058.0


def test_boot_open_failure_releases_the_booking(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")   # the boot regions (emergency switch; default per episode, nothing at boot)
    led = _Led("runtime: pf2b stage regions (formhp_pf2b_boot)", 2146.0)
    from flliper.srt import formhp_vram_ledger as fvl

    monkeypatch.setattr(fvl, "current", lambda: led)
    monkeypatch.setattr(pbt, "all_owner_geometry", lambda g: types.SimpleNamespace(owners=(0, 1, 2)))
    monkeypatch.setattr(pbt, "capacity_specs", lambda *a, **k: {"credit": types.SimpleNamespace(name="formhp-pf2b-credit", sizes=(12288,) * 3,
                                                                                                 edges=((0, 1),))})
    monkeypatch.setattr(pbt, "open_regions", lambda *a, **k: (None, "formhp-pf2b-credit: precondition: edges ... do not name valid owners"))
    assert pbt.boot_open(types.SimpleNamespace(cpu_group=None, unique_name="tp"), None, types.SimpleNamespace(), rank=0, tp_world=3) is None
    assert "runtime: pf2b stage regions (formhp_pf2b_boot)" not in led.entries


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review-haus3080-1109
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_review_f2_negative_slope_never_prices_moves_free():
    """F2: one slow 1-move job beside equal 96-move jobs gave slope <= 0 -> (mean, 0): 323 moves priced like one job (~250 ms)."""
    a, b = vh.fit_move_cost([(1, 340.0), (96, 200.0), (96, 210.0)])
    assert b > 0.0, "a move costs bytes: the per-move part is never 0 with moves measured"
    assert a + 323 * b > 600.0


def test_review_f1_opened_regions_book_their_vmm_allocation(monkeypatch):
    """F1: the rebook booked the payload sizes; vmm_alloc rounds each region to the 2 MiB granule (non-owners hold a one-granule dummy)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")   # the boot regions (emergency switch; default per episode, nothing at boot)
    gran = 2 * MIB
    specs = {"hand": types.SimpleNamespace(name="hand", sizes=(5 * MIB + 7, 3 * MIB, 3 * MIB), edges=((1, 0),)),
             "credit": types.SimpleNamespace(name="formhp-pf2b-credit", sizes=(196608,) * 3, edges=((0, 1),))}
    rup = lambda n: ((n + gran - 1) // gran) * gran  # noqa: E731
    regs = {k: types.SimpleNamespace(own=(1, 1, rup(s.sizes[0])), tensor=None) for k, s in specs.items()}
    bw = types.SimpleNamespace(regions=regs)
    assert pbt.opened_bytes(bw, specs, 0) == rup(5 * MIB + 7) + rup(196608)
    led = _Led("runtime: pf2b stage regions (formhp_pf2b_boot)", 2146.0)
    from flliper.srt import formhp_vram_ledger as fvl

    monkeypatch.setattr(fvl, "current", lambda: led)
    monkeypatch.setattr(pbt, "all_owner_geometry", lambda g: types.SimpleNamespace(owners=(0, 1, 2)))
    monkeypatch.setattr(pbt, "capacity_specs", lambda *a, **k: specs)
    monkeypatch.setattr(pbt, "open_regions", lambda *a, **k: (pbt.BootWindows(rank=0, tp_world=3, specs=dict(specs), regions=regs, device=None), ""))
    monkeypatch.setattr(pbt, "planned_bytes", lambda *a, **k: 2146 * MIB)
    monkeypatch.setattr(pbt, "publish_household", lambda specs: {})
    try:
        assert pbt.boot_open(types.SimpleNamespace(cpu_group=None, unique_name="tp"), None, types.SimpleNamespace(window_bytes=1), rank=0,
                             tp_world=3) is not None
        assert led.entries["runtime: pf2b stage regions (formhp_pf2b_boot)"].mib == pytest.approx((rup(5 * MIB + 7) + rup(196608)) / MIB)
    finally:
        pbt.reset_for_tests()
