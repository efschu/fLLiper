# SPDX-License-Identifier: Apache-2.0
"""formhp-lendcopy2-1030 FORMHP-ROOM-RAM-COPY: the lend band keeps a permanent host-RAM copy (Basalt's lend region). CPU only.

formb196
 -> ten 64-row chunks (cause A). Basalt expert_source.cpp:912-918/1204: the lend
region's experts are kept in RAM too, filled from the file -- a lend frees the slot, the give-back is H2D only.

Pinned here:
  * the band's copies come from HOST STORAGE (the source; no host-slot read = no D2H) and make the room's lend a FLIP
    (converted=0, not one host-slot read across copy + lend);
  * the hand-back after a lend -- also with a cascade swap of a lent expert while lent -- leaves every slot / row with its own
    expert's bytes; the real bytes: store pread == checkpoint repack == the boot's CPU form, and the return conversion
    (ggml -> Marlin) of a RAM copy is bit-identical to the boot's Marlin of the same expert;
  * KEPT CURRENT: a swap that brings a new expert into the band (cascade commit) gets its copy before the next lend; mutants
    (no re-pick at a commit, the band picked once) make that fail;
  * the row protocol: an in-flight job's rows are no free row (``_standby_of``), are the cascade's claimed rows, are kept from
    the RESERVE release; a map edit stops the job (one expert, adopt) or names why it must wait; an expert that left the 5090
    meanwhile gets no claim; a row the map references is never adopted; an error turns the copy off by name;
  * the band's copies are never released, a copy outside the band is; the KV-AHEAD copy-down leaves band experts alone;
  * rank uniformity: no control record, no ``ready()``; switch off = the old form;
  * the lend price knows the cheap lend: the copy-wait eta runs at the RAM copy's rate, the measured lend cost is the flip cost
    (conversions taken out) plus the conversions the band coverage predicts; the host-RAM ledger names the standing post.
"""

from __future__ import annotations

import logging
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import test_formhp_kv_elastic_1026 as kt
from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_room_copy as rcm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, C, P1, P2 = ke.TIER_HOST, ke.TIER_CPU, ke.TIER_PEER1, ke.TIER_PEER2


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_RAM_COPY_MIB", raising=False)
    # formhp-rc2-1104: this file pins the SINGLE-lane order (coldest first, fail_at = the n-th call); the default is 2 lanes (their own tests:
    # test_formhp_rc_1104)
    monkeypatch.setenv(rcm.LANES_ENV, "1")
    rcm.reset_rate()
    yield
    ke.set_boot_tokens(None)
    ke.install(None)
    rcm.reset_rate()


class FakeSource:
    """Host storage: the expert's own bytes (value = expert, the CPU-row convention of the kv_elastic fake)."""

    def __init__(self, block: threading.Event = None, fail_at: int = -1):
        self.calls = []
        self.flushes = 0
        self.block = block
        self.fail_at = fail_at
        self.entered = threading.Event()  # formhp-h3-1105: the job starts asynchronously -- tests wait for its first expert

    def fill(self, row, l, e):
        self.entered.set()
        if self.block is not None:
            assert self.block.wait(5.0)
        if len(self.calls) == self.fail_at:
            raise OSError("store read failed (test)")
        self.calls.append((l, e))
        row.v = float(e)
        return (1.0, 1.0, 1.0)

    def flush(self):
        self.flushes += 1


def _world(band=600, background=False, source=None):
    """kv_elastic's fake card (2 layers, host 0..5 heat [9,1,8,2,7,3], peers 6..8 heat 0, CPU 9..11 in rows 0..2, rows 3..8
    free) with LAZY RESERVE (no copy at boot), a counted host-slot read (= the card's D2H in production), a clock, commits."""
    w = kt._world()
    for l in range(w.L):
        w.ex.holder[l].clear()
    st = w.store
    st.adopted = []
    st.host_reads = []
    base_read = st.read

    def read(tier, l, addr):
        if tier == H:
            st.host_reads.append((l, addr))
        return base_read(tier, l, addr)

    def adopt_row(l, r, scales):
        st.adopted.append((l, r))

    def copy_row_bytes(l, r, g):  # the KV-AHEAD copy-down's write (its read was a host-slot read)
        st.cpu[l][r].v = float(g) - 1000 * l
        return 1

    st.read = read
    st.adopt_row = adopt_row
    st.copy_row_bytes = copy_row_bytes
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    w.t = t
    w.n_commits = [0]
    w.ex.commits = lambda: w.n_commits[0]
    w.src = source if source is not None else FakeSource()
    w.rc = rcm.RoomRamCopy(w.ex, w.src, background=background, band_bytes=band)
    w.ex.room_copy = w.rc
    return w


def _copies(ex, l):
    tier = np.asarray(ex.mirror.tier_of[l])
    return {e: r for r, e in ex.holder[l].items() if int(tier[e]) == H}


def _fill_band(w):
    assert w.rc.pump() == "started"
    w.t["now"] += rcm.SCAN_S + 0.1
    assert w.rc.pump() == "ready"  # adopted, re-picked: nothing missing
    return w


def _move(w, l, e, tier, slot=-1, row=-1):
    """A cascade COMMIT's map edit of one expert (live + mirror)."""
    for m in (w.mirror,):
        m.tier_of[l][e], m.slot_of[l][e], m.cpu_row[l][e] = tier, slot, row
    w.live.tier_of[l][e], w.live.slot_of[l][e], w.live.cpu_row[l][e] = tier, slot, row


# ------------------------------------------------------------------------------------------------------------------------------
# the copy and the lend
# ------------------------------------------------------------------------------------------------------------------------------
def test_band_copied_from_host_storage_makes_the_lend_a_flip_without_d2h():
    w = _world()
    _fill_band(w)
    assert w.rc.band == {0: [1, 3, 5], 1: [1, 3, 5]} and w.rc.coverage() == 1.0
    assert w.src.calls == [(0, 1), (1, 1), (0, 3), (1, 3), (0, 5), (1, 5)]  # coldest first across layers
    for l in range(2):
        cp = _copies(w.ex, l)
        assert set(cp) == {1, 3, 5}
        assert all(w.store.cpu[l][r].v == float(e) for e, r in cp.items())  # each copy holds its own expert's bytes
    assert w.store.host_reads == []  # the copy read no host slot: no card, no D2H
    assert sorted(w.store.adopted) == sorted((l, r) for l in range(2) for r in _copies(w.ex, l).values())
    ch = w.ex.set_transient(600)  # the chunk room lends 3 slots per layer
    assert (ch.k_to, ch.demoted, ch.converted, ch.standby) == (3, 6, 0, 6)
    assert w.store.host_reads == []  # the lend flipped: not one host-slot read
    assert {l: sorted(d) for l, d in w.ex.lent.items()} == {0: [1, 3, 5], 1: [1, 3, 5]}
    kt._host_bytes_match(w)


def test_without_the_copy_the_same_lend_reads_the_host_slots():
    """The control: the same lend with no band copy converts its victims off the host slots (the D2H the copy removes)."""
    w = _world()
    w.ex.room_copy = None
    with pytest.raises(ke.ElasticRefused, match="no CPU copy yet"):
        w.ex.set_transient(600)  # sync bound 0, no price: refused (the 64-row chunk of formb196)
    # formhp-kvahead-1110 (K2): the refusal itself starts the copy-down (before, the next tick's pump did); it reads every victim off its host slot
    assert w.ex._ahead is not None and w.ex.ahead_pump() in (None, "started")
    assert len(w.store.host_reads) == 6


def test_hand_back_after_a_lend_is_bit_identical_also_with_a_swap_while_lent():
    w = _world()
    _fill_band(w)
    w.ex.set_transient(600)
    # a cascade COMMIT while lent: lent expert 5 (now CPU, row r5) goes to the 3080 (slot 2 of P1 is free), peer expert 6
    # comes down to the CPU tier into a spare row -- the vacated row keeps 5's bytes (holder), 6's row gets 6's bytes
    for l in range(2):
        r5 = int(w.mirror.cpu_row[l][5])
        r6 = next(r for r in range(9) if r not in ke._referenced_rows(w.mirror.tier_of[l], w.mirror.cpu_row[l])
                  and w.ex.holder[l].get(r) is None)
        _move(w, l, 5, P1, slot=2)
        w.store.cpu[l][r6].v = 6.0
        _move(w, l, 6, C, row=r6)
        w.ex.holder[l][r5] = 5
        w.ex.holder[l][r6] = 6
    w.n_commits[0] += 1
    w.t["now"] += rcm.SCAN_MIN_S + 0.05
    w.rc.pump()  # re-picked at the commit while lent (the band is below k now: nothing to copy, nothing broken)
    w.ex.set_transient(0)  # the hand-back: rows back, the hottest CPU experts staged
    assert w.ex.land() is not None
    kt._host_bytes_match(w)  # every host slot holds its expert's bytes, every CPU row its expert's
    w.t["now"] += rcm.SCAN_S + 0.1
    w.rc.pump()
    w.t["now"] += rcm.SCAN_S + 0.1
    w.rc.pump()
    assert w.rc.coverage() == 1.0
    for l in range(2):
        for e, r in _copies(w.ex, l).items():
            if e in w.rc.band_set.get(l, ()):
                assert w.store.cpu[l][r].v == float(e), (l, e, r)


def _swap_in_then_lend(w):
    """A cascade swap brings peer expert 7 (heat 0: the coldest) onto host slot 3 and host expert 3 to the 3080 -- the band
    changes; before the next lend the new member must have its copy (else the lend converts it off the host slot)."""
    _fill_band(w)
    for l in range(2):
        _move(w, l, 3, P1, slot=1)
        _move(w, l, 7, H, slot=3)
        w.store.put_host(l, 3, 7)
    w.n_commits[0] += 1
    w.t["now"] += rcm.SCAN_MIN_S + 0.05  # inside SCAN_S: only the commit can trigger the re-pick
    w.rc.pump()
    w.rc.pump()
    for l in range(2):
        cp = _copies(w.ex, l)
        assert 7 in cp and w.store.cpu[l][cp[7]].v == 7.0
    ch = w.ex.set_transient(600)
    assert ch.converted == 0 and w.store.host_reads == []


def test_a_swap_into_the_band_is_copied_before_the_next_lend():
    _swap_in_then_lend(_world())


def test_mutant_no_repick_at_a_commit_fails(monkeypatch):
    monkeypatch.setattr(rcm.RoomRamCopy, "_signature", lambda self: (0,))
    with pytest.raises((AssertionError, ke.ElasticRefused)):
        _swap_in_then_lend(_world())


def test_mutant_band_picked_once_fails(monkeypatch):
    real = rcm.RoomRamCopy._scan

    def once(self):
        if getattr(self, "_mut_done", False):
            return []
        self._mut_done = True
        return real(self)

    monkeypatch.setattr(rcm.RoomRamCopy, "_scan", once)
    with pytest.raises((AssertionError, ke.ElasticRefused)):
        _swap_in_then_lend(_world())


def test_a_burst_of_commits_costs_one_scan_per_scan_min_s():
    w = _world()
    _fill_band(w)
    n0 = w.rc.counters["scans"]
    for _ in range(5):  # five commits within SCAN_MIN_S
        w.n_commits[0] += 1
        w.t["now"] += rcm.SCAN_MIN_S / 10
        w.rc.pump()
    assert w.rc.counters["scans"] == n0
    w.t["now"] += rcm.SCAN_MIN_S
    w.rc.pump()
    assert w.rc.counters["scans"] == n0 + 1


def test_a_copy_the_cascade_overwrote_is_built_again():
    w = _world()
    _fill_band(w)
    r = _copies(w.ex, 0)[3]
    w.ex.holder[0].pop(r)  # the cascade's _launch drops the claim of a spare row it stages into
    w.store.cpu[0][r].v = 99.0
    w.n_commits[0] += 1
    w.t["now"] += rcm.SCAN_MIN_S + 0.05
    w.rc.pump()
    w.rc.pump()
    cp = _copies(w.ex, 0)
    assert 3 in cp and w.store.cpu[0][cp[3]].v == 3.0


# ------------------------------------------------------------------------------------------------------------------------------
# the row protocol
# ------------------------------------------------------------------------------------------------------------------------------
def test_in_flight_rows_are_reserved_claimed_protected_and_a_map_edit_stops_the_job(monkeypatch):
    go = threading.Event()
    w = _world(background=True, source=FakeSource(block=go))
    assert w.rc.pump() == "started"
    assert w.rc.source.entered.wait(5)  # formhp-h3-1105: the job runs on the persistent worker -- wait for its first expert
    res = {l: set(v) for l, v in w.rc.reserved.items()}
    assert res == {0: {3, 4, 5}, 1: {3, 4, 5}}
    for l in range(2):
        tier_row, _s, cpu_row_row = w.ex._rows(l)
        free = w.ex._standby_of(l, tier_row, cpu_row_row)[2]
        assert not (set(free) & res[l])  # no free row for a grow / copy-down / prestage
        assert res[l] <= w.ex.claimed_rows()[l]  # the cascade's cpu_rows_claimed
    assert {(l, r) for l in res for r in res[l]} <= w.ex._ahead_protected()  # the RESERVE release keeps them
    monkeypatch.setattr(ke, "AHEAD_JOIN_S", 0.05)
    why = w.ex.ahead_stop()
    assert why and "room RAM copy is finishing" in why  # the expert in hand did not end: the map edit waits
    go.set()
    w.rc.job["thread"].join(5.0)
    assert w.ex.ahead_stop() is None and w.rc.job is None and w.rc.reserved == {}
    assert len(w.store.adopted) == 1  # the one expert it finished was adopted, the rest never written


def test_expert_that_left_the_5090_gets_no_claim_and_a_referenced_row_is_never_adopted(caplog):
    go = threading.Event()
    w = _world(background=True, source=FakeSource(block=go))
    w.rc.pump()
    job = w.rc.job
    (l0, e0, r0), (l1, e1, r1) = job["items"][0], job["items"][1]
    go.set()
    job["thread"].join(5.0)
    _move(w, l0, e0, P1, slot=2)  # left the 5090 meanwhile
    _move(w, l1, 9, C, row=r1)  # a bypassed reservation: the map routes CPU expert 9 to the row the job wrote
    w.rc.pump()
    assert w.ex.holder[l0].get(r0) is None and w.rc.counters["spare"] >= 1
    assert w.rc.counters["home_hit"] == 1 and (l1, r1) not in w.store.adopted
    assert any("routes an expert to" in rec.message for rec in caplog.records)


def test_an_error_turns_the_copy_off_by_name_and_drops_the_claims(caplog):
    w = _world(source=FakeSource(fail_at=2))
    assert w.rc.pump() == "started"
    l2, _e2, r2 = w.rc.job["items"][2]  # the item that failed: its window was opened, no byte complete
    w.ex.holder[l2][r2] = 0  # a claim set on that row meanwhile
    w.rc.pump()
    assert w.rc.broken.startswith("OSError") and not w.rc.alive()
    assert w.ex.holder[l2].get(r2) is None  # the unfinished row keeps no claim
    assert any("OFF for this boot" in rec.message for rec in caplog.records)
    assert w.rc.pump() is None


def test_band_copies_are_never_released_a_copy_outside_the_band_is():
    w = _world()
    _fill_band(w)
    for l in range(2):
        w.store.cpu[l][8].v = 0.0
        w.ex.holder[l][8] = 0  # a standby copy of the HOTTEST host expert: outside the band
        for r in range(3, 9):
            row = w.store.cpu[l][r]
            row._reserve, row._filled = True, True
            row.gu, row.down = torch.zeros(4, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)
    released = []
    w.store.release_cpu_row = lambda l, r: released.append((l, r)) or 8
    w.ex.quiet = lambda: True
    w.ex.release_reserve(now=w.t["now"], hold_s=1.0, every_s=0.0)
    w.t["now"] += 2.0
    w.ex.release_reserve(now=w.t["now"], hold_s=1.0, every_s=0.0)
    band_rows = {(l, r) for l in range(2) for e, r in _copies(w.ex, l).items() if e in (1, 3, 5)}
    assert band_rows and not (band_rows & set(released))
    assert {(0, 8), (1, 8)} <= set(released)


def test_the_kv_ahead_copy_down_leaves_band_experts_to_the_ram_copy():
    w = _world()
    w.rc._scan()  # the band is known; no copy built yet
    w.ex.ahead_target(3, why="room", urgent=True)
    assert w.ex.ahead_pump() == "ready"
    assert w.store.host_reads == [] and w.rc.counters["ahead_skipped"] == 6


def test_no_control_record_no_ready_rank_uniform():
    w = _world()
    calls = []
    w.ex.ready = lambda *a, **k: calls.append(1)
    _fill_band(w)
    assert w.pub == [] and calls == []


def test_switch_off_is_the_old_form(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="flliper.srt.formhp_room_copy")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "0")
    w = _world()
    assert w.rc.pump() is None and w.src.calls == [] and not w.rc.covers(0, 1) and w.rc.protected() == set()
    assert rcm.build_for_host(w.ex, "/nonexistent") is None
    assert any("OFF (FLLIPER_FORMHP_ROOM_RAM_COPY=0)" in rec.message for rec in caplog.records)
    assert rcm.ledger_gib(10.0) == 0.0


def test_switch_default_on():
    from flliper.srt.environ import envs

    os.environ.pop("FLLIPER_FORMHP_ROOM_RAM_COPY", None)
    assert envs.FLLIPER_FORMHP_ROOM_RAM_COPY.get() is True and rcm.room_ram_copy_on()
    assert float(envs.FLLIPER_FORMHP_ROOM_RAM_COPY_MIB.get()) == 0.0


def test_the_tick_pumps_and_a_raising_pump_is_named_once(caplog):
    w = _world()
    assert ke.room_copy_tick(w.ex) == "started"

    def boom(*a, **k):
        raise RuntimeError("x")

    w.rc.pump = boom
    assert ke.room_copy_tick(w.ex) is None and w.rc.broken.startswith("RuntimeError")
    assert sum("OFF for this boot" in rec.message for rec in caplog.records) == 1


# ------------------------------------------------------------------------------------------------------------------------------
# the price
# ------------------------------------------------------------------------------------------------------------------------------
def test_copy_wait_eta_runs_at_the_ram_copy_rate(monkeypatch):
    w = _world()
    ke.install(w.ex)
    monkeypatch.setattr(ke, "copydown_ms_per_victim", lambda: (2.2, "measured"))
    monkeypatch.setattr(ke, "convert_ms_per_victim", lambda: (1.4, "measured"))
    rcm.note_rate(100, 50.0)  # 0.5 ms per expert
    ok, why = cf.copy_wait_price(500, 64, 34635, 16384, 64, line=(290.0, 0.00015))
    assert "room RAM copy eta 250 ms at 0.50 ms/victim" in why
    w.ex.room_copy = None
    _ok, why0 = cf.copy_wait_price(500, 64, 34635, 16384, 64, line=(290.0, 0.00015))
    assert "copy-down eta 1100 ms at 2.20 ms/victim" in why0


def test_lend_conversions_predicted_from_the_band_coverage(monkeypatch):
    w = _world()
    monkeypatch.setattr(ke, "convert_ms_per_victim", lambda: (2.0, "measured"))
    w.rc._scan()  # band known, nothing copied: coverage 0
    assert w.rc.coverage() == 0.0
    # 600 B = 6 expert slots (100 B per slot of one layer) -> 6 victims, all uncovered x 2 ms
    assert cf.lend_conversion_ms(w.ex, 600) == pytest.approx(12.0)
    _fill_band(w)
    assert cf.lend_conversion_ms(w.ex, 600) == pytest.approx(0.0)
    w.ex.room_copy = None
    assert cf.lend_conversion_ms(w.ex, 600) is None


def test_measured_lend_cost_is_the_flip_cost_plus_predicted_conversions(monkeypatch):
    w = _world()
    _fill_band(w)
    monkeypatch.setattr(ke, "convert_ms_per_victim", lambda: (2.0, "measured"))
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: 0.0)
    fit = cf.ChunkFit(16384, 64)
    chg = types.SimpleNamespace(ms=500.0, converted=100)
    fit._note_lend(chg)
    w.ex.last_handback = {"shrink_ms": 50.0, "fill_ms": 30.0, "ms": 0.0, "lent_mib": 0.0}
    fit._fold_handback(w.ex)
    assert fit.room_cost_split is True
    assert fit.room_cost_ms == pytest.approx(500.0 + 50.0 + 30.0 - 100 * 2.0)  # the 100 conversions taken out
    monkeypatch.setattr(cf, "chunk_fixed_ms", lambda: 300.0)
    assert fit.room_balance(2, fit._lend_conv_ms(w.ex, 600))[1] == pytest.approx(380.0)  # covered band: + 0 ms
    w.rc.covered = 0  # nothing covered: the lend of 600 B adds 6 x 2 ms
    assert fit.room_balance(2, fit._lend_conv_ms(w.ex, 600))[1] == pytest.approx(392.0)
    # without the copy the measured cost keeps its conversions (the old model, a fresh EMA)
    w.ex.room_copy = None
    fit._note_lend(chg)
    w.ex.last_handback = {"shrink_ms": 50.0, "fill_ms": 30.0, "ms": 0.0, "lent_mib": 0.0}
    fit._fold_handback(w.ex)
    assert fit.room_cost_split is False and fit.room_cost_ms == pytest.approx(580.0)
    assert fit._lend_conv_ms(w.ex, 600) == 0.0


def test_room_ceiling_is_the_cap_ceiling(monkeypatch):
    w = _world()
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LEND_PCT", "50")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_KEEP_SLOTS", "1")
    assert cf.room_ceiling_bytes(w.ex) == 600  # 50 % of the 1200 B boot arena (keeping 1 slot = 200 B)
    rc = rcm.RoomRamCopy(w.ex, FakeSource())
    assert rc.target_bytes() == 600
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY_MIB", "1")
    assert rc.target_bytes() == 2**20


# ------------------------------------------------------------------------------------------------------------------------------
# the host-RAM ledger
# ------------------------------------------------------------------------------------------------------------------------------
def test_ledger_names_the_standing_post(monkeypatch):
    from flliper.srt import formhp_plan as fp
    from test_formhp_hostram2_1027 import _formb94_plan

    on = fp.host_ram_ledger(_formb94_plan(), ple_gib=None, ple_backend="checkpoint", pinned_cache_gib=6.0, host_copies_gib=10.0)
    assert on["items_gib"]["room_ram_copy_gib"] == pytest.approx(8.5)  # LEND_PCT 85 % of the host copies
    assert on["items_gib"]["host_copies_gib"] == pytest.approx(1.5) and on["classes"]["room_ram_copy_gib"] == "anon"
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "0")
    off = fp.host_ram_ledger(_formb94_plan(), ple_gib=None, ple_backend="checkpoint", pinned_cache_gib=6.0, host_copies_gib=10.0)
    assert "room_ram_copy_gib" not in off["items_gib"] and off["items_gib"]["host_copies_gib"] == pytest.approx(10.0)
    assert on["total_gib"] == pytest.approx(off["total_gib"])  # the peak is unchanged
    assert on["boot_gib"] == pytest.approx(off["boot_gib"] + 8.5)  # standing from the first tick
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY_MIB", "2048")
    assert rcm.ledger_gib(10.0) == pytest.approx(2.0)


# ------------------------------------------------------------------------------------------------------------------------------
# the real bytes: store pread == checkpoint repack == boot CPU form; the return conversion is bit-identical
# ------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def boot(tmp_path_factory):
    from test_formhp_construct_nvfp4_wp11b import make_boot

    return make_boot(tmp_path_factory.mktemp("roomcopy"))


def _reserve_rows(boot):
    """Production RESERVE rows (append_reserve_rows: 64-byte stride, private anonymous mapping, no byte yet)."""
    from flliper.srt import formhp_construct as fc
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source

    ca = fc.build_cpu_arenas(SyntheticNvfp4Source(), boot.tables)
    n0 = {l: len(v) for l, v in ca.items()}
    ke.append_reserve_rows(ca, boot.tables)
    return ca, n0


def _host_expert(boot, l=0):
    tier = np.asarray(boot.tables.tier_of[l])
    return int(np.nonzero(tier == H)[0][0])


def test_real_bytes_store_checkpoint_and_bit_identical_return(boot, tmp_path):
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_store as cs
    from flliper.srt.layers.moe.formhp_swap_cascade import MARLIN_FIELDS, ExpertLayoutMover, native_to_payload
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source

    src = SyntheticNvfp4Source()
    st = cs.CpuTierStore(str(tmp_path / "store"), "k1", boot.num_layers, boot.num_experts)
    cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, standby=True, store=st, threads=2)  # every expert in the store
    ca, n0 = _reserve_rows(boot)
    l, e = 0, _host_expert(boot)
    ref = k.expert_from_native_projections(*(lambda ne: (ne.gate, ne.up, ne.down))(src.native_expert(l, e)))
    # (1) the store: pread straight into a production reserve row, crc-checked
    rs = rcm.RowSource(cs.CpuTierStore(str(tmp_path / "store"), "k1", boot.num_layers, boot.num_experts), None)
    row = ca[l][n0[l]]
    sc = rs.fill(row, l, e)
    assert torch.equal(row.gu, ref.gu) and torch.equal(row.down, ref.down) and sc == (ref.sg, ref.su, ref.sd)
    assert rs.stats["store"] == 1 and rs.stats["ckpt"] == 0
    # (2) a corrupted record: crc miss -> the checkpoint, same bytes
    rec = st.geom.rec
    with open(st.bin_path(l), "r+b") as f:
        f.seek(e * rec + 100)
        b = f.read(1)
        f.seek(e * rec + 100)
        f.write(bytes([b[0] ^ 0xFF]))
    rs2 = rcm.RowSource(cs.CpuTierStore(str(tmp_path / "store"), "k1", boot.num_layers, boot.num_experts),
                        SyntheticNvfp4Source(), write_through=False)
    row2 = ca[l][n0[l] + 1]
    sc2 = rs2.fill(row2, l, e)
    assert rs2.stats["crc_bad"] == 1 and rs2.stats["ckpt"] == 1
    assert torch.equal(row2.gu, ref.gu) and torch.equal(row2.down, ref.down) and sc2 == sc
    # (3) the return: the RAM copy converted to Marlin (the hand-back's conversion, host mover) == the boot's Marlin
    row.sg, row.su, row.sd = sc
    fields, exact = ExpertLayoutMover(mode="cpu").cpu_to_marlin_stacked([row])
    orig_f, orig_x = native_to_payload(src.native_expert(l, e))
    for f in MARLIN_FIELDS:
        assert torch.equal(fields[f][0:1], orig_f[f]), f
    assert tuple(float(x) for x in exact[0].tolist()) == pytest.approx(orig_x, rel=0, abs=0)


def test_checkpoint_path_writes_through_into_the_store(boot, tmp_path):
    from flliper.srt.layers.moe import formhp_cpu_store as cs
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source

    st = cs.CpuTierStore(str(tmp_path / "s2"), "k2", boot.num_layers, boot.num_experts)
    cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, standby=False, store=st, threads=2)  # host experts NOT stored
    ca, n0 = _reserve_rows(boot)
    l, e = 0, _host_expert(boot)
    assert st.index(l)[e, 0] == 0
    rs = rcm.RowSource(cs.CpuTierStore(str(tmp_path / "s2"), "k2", boot.num_layers, boot.num_experts), SyntheticNvfp4Source())
    rs.fill(ca[l][n0[l]], l, e)
    rs.flush()
    assert rs.stats["ckpt"] == 1 and rs.stats["written"] == 1
    rs3 = rcm.RowSource(cs.CpuTierStore(str(tmp_path / "s2"), "k2", boot.num_layers, boot.num_experts), None)
    rs3.fill(ca[l][n0[l] + 1], l, e)  # the next copy reads the store
    assert rs3.stats["store"] == 1
    assert torch.equal(ca[l][n0[l]].gu, ca[l][n0[l] + 1].gu) and torch.equal(ca[l][n0[l]].down, ca[l][n0[l] + 1].down)
    rs.close()
    rs3.close()


def test_no_source_for_an_expert_is_named():
    rs = rcm.RowSource(None, None)
    with pytest.raises(LookupError, match="no checkpoint source"):
        rs.fill(types.SimpleNamespace(gu=torch.zeros(4, dtype=torch.uint8), down=torch.zeros(4, dtype=torch.uint8)), 0, 1)


# ------------------------------------------------------------------------------------------------------------------------------
# formhp-hostkonto-reserve-1130 (426): a give below the host account's floor is not written back by this pump
# ------------------------------------------------------------------------------------------------------------------------------
def test_426_band_copies_given_below_the_hosts_floor_are_not_written_again_until_the_host_has_room(monkeypatch, caplog):
    """Device Z1E54 = (425) "HOST-GIVE over ... 1337 row(s) = 3525 MiB given" "ROOM-RAM-COPY copy rows=1006 ...
    mib=2652.5" "ready band=4590 covered=4590": the pump wrote every released copy again, from the store."""
    from flliper.srt import formhp_host_konto as hk
    from flliper.srt import formhp_kv_elastic as ke

    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_HOST_GIVE_STEP_MIB", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_STANDING_HEADROOM_MIB", "0")
    avail = [10_000]
    w = _world()
    w.ex.host_konto = hk.HostKonto(avail_fn=lambda: avail[0], floor_bytes=1000)
    _fill_band(w)
    for l in range(2):
        for r in _copies(w.ex, l).values():
            row = w.store.cpu[l][r]
            row._reserve, row._filled = True, True
            row.gu, row.down = torch.zeros(4, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)
    released = []

    def release(l, r):
        released.append((l, r))
        w.store.cpu[l][r]._filled = False
        return 8

    w.store.release_cpu_row = release
    w.ex.quiet = lambda: True
    n_src = len(w.src.calls)
    assert w.ex.release_reserve(now=w.t["now"], hold_s=1.0, every_s=0.0)["candidates"] == 0, "the band protects its copies"
    avail[0] = 0                                        # the host is below its floor: the band's copies go first
    w.t["now"] += 0.5
    rep = w.ex.release_reserve(now=w.t["now"], hold_s=1.0, every_s=0.0)
    assert rep["rows"] == 6 and len(released) == 6 and w.ex._host_tight and all(not _copies(w.ex, l) for l in range(2))
    with caplog.at_level("INFO"):
        for _ in range(4):                              # ticks and scans pass: nothing is written again
            w.t["now"] += rcm.SCAN_S + 0.1
            assert w.rc.pump() == "host tight"
        assert len(w.src.calls) == n_src and w.rc.job is None and w.rc.counters["host_tight"] == 4
        avail[0] = 10_000                               # the host has room again (seen at the next release scan)
        w.t["now"] += 6.0
        w.ex.release_reserve(now=w.t["now"], hold_s=1.0, every_s=0.0)
        assert not w.ex._host_tight
        assert w.rc.pump() == "started"                 # the band fills again
    assert len(w.src.calls) > n_src
    assert "HOLD host tight" in caplog.text and "the host has room again" in caplog.text
    assert ke.host_give_on()
