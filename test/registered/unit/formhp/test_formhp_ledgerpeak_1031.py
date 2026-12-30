# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpartial-1031: the host card's VRAM ledger reports a REAL free peak and books the chunk need against the lent room.

Log boot_weg2_dkrnfnvfp4bbar1sw310310008_c95f469666_1031_000906.D.log (formb214, c95f46966), TP0, 5090 (NVML 32607 MiB):

1. PEAK WINDOW -- l.21961 "NEAR-OOM ... CUDA free at the peak -7503 MiB ... used=40110 ... chunk room lent (held) 68 |
   torch allocated 33731 reserved 35072": the prefill pass's reserved peak (44402 MiB, l.21950 PDFLIP-VRAM-PEAK, pool full, 8792 MiB
   of expert rows lent) was charged at the free VRAM read AFTER the pool went and "FORMHP-KVELASTIC shrink ... arena_mib=+8792.0"
   mapped the rows back. Real free at the peak: 1289 MiB (l.21950 card_free_mib=1289). Nine such lines in that boot.
2. LENT COVER -- l.22217 "NEAR-OOM ... 115 MiB ... booked=31311 used=32492 delta=+1181 open scopes={prefill chunk
   (FORMHP-CHUNK-FIT need) 9467, chunk room lent (held) 8746}": the need beyond the lent room (9467 - 8746) was priced by
   CHUNK-FIT, not unbooked -- the unbooked part is 460 MiB. l.21739: need 3835 + kept pass pool 5774 vs room 8787 ->
   367 MiB. formb213 l.3230 "delta=+723 ... {prefill chunk need 1037}" with no room open: nothing unbooked.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import pytest

from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_vram_ledger as vl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MIB = 1 << 20
NVML = 32607
BOOKED = 31311


@pytest.fixture(autouse=True)
def _store(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER", raising=False)
    vl.set_plan(None)
    vl._CARD["ledger"] = None
    yield
    vl.set_plan(None)
    vl._CARD["ledger"] = None


class Mem:
    """free / allocated / reserved / reserved-peak in MiB (the peak is the process counter: it only moves when set)."""

    def __init__(self, free, alloc, reserved, peak=None):
        self.free, self.alloc, self.reserved = free, alloc, reserved
        self.peak = reserved if peak is None else peak

    def free_total(self):
        return int(self.free * MIB), int(32111 * MIB)

    def stats(self):
        return int(self.alloc * MIB), int(self.reserved * MIB), int(self.peak * MIB)


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def _ledger(mem):
    b = vl.CardBooking(card=0, role="host", total_mib=NVML, user_reserve_mib=0, oom_step_mib=640, oom_note="",
                       remainder_mib=0, remainder_note="", side_mib={})
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=NVML, booking=b, key="k", boot="t", mem=mem,
                        clock=Clock(), async_io=False)
    led.book("plan", BOOKED, "load")
    led.serve_t0 = 0.0  # past the first-serve self-test
    vl._CARD["ledger"] = led
    return led


def _near(led):
    return [ln for ln in led.lines if "NEAR-OOM" in ln]


# ---------------------------------------------------------------------------------------------------------------------
# 1. PEAK WINDOW
# ---------------------------------------------------------------------------------------------------------------------
def _hand_back_state():
    """After the pass: the pool went (reserved 35072), the peak counter still holds the pass's 44402, the rows not yet mapped."""
    return Mem(free=1827 + 8792, alloc=33731, reserved=35072, peak=44402)


def test_repro_formb214_minus_7503_without_a_window_close_is_the_old_reading():
    """The pre-fix arithmetic, kept as the reference: one reading after the rows were mapped back."""
    mem = _hand_back_state()
    mem.free = 1827  # the shrink mapped 8792 MiB of rows (non-torch) back
    led = _ledger(mem)
    led.watch("prefill", force=True)
    assert any("CUDA free at the peak -7503 MiB" in ln for ln in _near(led)), led.lines


def test_window_closed_before_the_arena_map_reports_the_real_free_peak():
    mem = _hand_back_state()
    led = _ledger(mem)
    KE._ledger_close_window("arena rows 42->113")  # ArenaRows.set_rows, right before the map
    mem.free = 1827
    led.watch("prefill", force=True)
    assert not _near(led), led.lines  # free at the peak 1289 MiB (l.21950 card_free_mib=1289): no near-OOM
    assert led.window_closes == 1
    assert not any("free at the peak -" in ln or "free_at_peak=-" in ln for ln in led.lines)


def test_unhooked_arena_growth_after_the_peak_is_not_charged_to_it():
    """A mapper without the hook: the reading that would be impossible (free < 0) takes the non-torch growth out of the peak."""
    mem = _hand_back_state()
    led = _ledger(mem)
    mem.peak = mem.reserved
    led.watch("prefill", force=True)  # an earlier reading: non-torch bytes known
    Clock.t += 1.0
    mem.peak = 44402  # the pass's peak since that reading
    mem.free = 1827  # ... then the rows were mapped without a close
    led.watch("prefill", force=True)
    assert not any("free at the peak -" in ln for ln in led.lines), led.lines
    assert led.unhooked_out_mib == pytest.approx(8792, abs=1)


def test_a_room_that_went_and_came_back_between_two_readings_is_no_near_oom():
    """Start 90, 29.12., a V100: 809 MiB free, torch 238; between two readings a stage took 1 576 MiB of expert rows and gave them back, torch had 1 176 meanwhile. MUTANT (only a growth is seen): "free at the peak -129 MiB"."""
    mem = Mem(free=825, alloc=56, reserved=236)
    led = _ledger(mem)
    led.watch("serve", force=True)
    Clock.t += 1.0
    mem.free, mem.alloc, mem.reserved, mem.peak = 809, 96, 238, 1176
    led.watch("serve", force=True)
    assert not _near(led) and not any("free_at_peak=-" in ln for ln in led.lines), led.lines
    assert led.peaks_elsewhere == 1 and led.unhooked_out_mib == 0
    Clock.t += 1.0
    mem.peak = 238 + 700                                       # (what does fit beside the rest stays a reading: 109 MiB were free then)
    led.watch("serve", force=True)
    assert any("CUDA free at the peak 109 MiB" in ln for ln in _near(led)), led.lines
    assert led.peaks_elsewhere == 1


def test_a_real_near_oom_peak_is_still_reported():
    """l.22217: free 115 MiB at a peak with no non-torch change -- reported as it is."""
    mem = Mem(free=1971, alloc=33919, reserved=43324, peak=45180)
    led = _ledger(mem)
    led.watch("prefill", force=True)
    assert any("CUDA free at the peak 115 MiB" in ln for ln in _near(led)), led.lines


def test_unhooked_growth_never_lowers_a_possible_reading():
    mem = Mem(free=3000, alloc=33000, reserved=40000)
    led = _ledger(mem)
    led.watch("prefill", force=True)
    Clock.t += 1.0
    mem.peak = 42700  # +2700 MiB reserved peak, then 1000 MiB non-torch mapped: free now 2000 -> 2000 - 2700 < 0? no: 2000 - 2700
    mem.free = 3000 - 1000 + 900  # free now 2900: uncharged reading 2900 - 2700 = 200 (possible) -> kept, not credited
    led.watch("prefill", force=True)
    assert any("CUDA free at the peak 200 MiB" in ln for ln in _near(led)), led.lines
    assert led.unhooked_out_mib == 0


# ---------------------------------------------------------------------------------------------------------------------
# 2. LENT COVER
# ---------------------------------------------------------------------------------------------------------------------
def _unbooked(led):
    return [ln for ln in led.lines if "UNBOOKED" in ln]


def test_repro_formb214_need_beyond_the_room_is_booked():
    mem = Mem(free=NVML - 32492 - 496, alloc=33919, reserved=43324)  # used 32492 (NVML - CUDA free - driver 496 counted)
    mem.free = NVML - 32492  # the ledger reads used = NVML - CUDA free
    led = _ledger(mem)
    vl.hold("chunk room lent (held)", 8746, lent=True)
    vl.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 9467, lent=True)
    led.watch("prefill", force=True)
    ub = _unbooked(led)
    assert ub and "delta=+460" in ub[-1], led.lines  # before: +1181


def test_kept_pass_pool_is_a_use_the_room_covers(monkeypatch):
    # formhp-paketr-1103: the LENT COVER arithmetic alone (the measured cache rest beside it: test_formhp_paketr_1103)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", "0")
    mem = Mem(free=NVML - 32500, alloc=33946, reserved=44102)
    led = _ledger(mem)
    vl.hold("chunk room lent (held)", 8787, lent=True)
    vl.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 3835, lent=True)
    vl.hold("kept pass pool (FORMHP-PFPOOL)", 5774, lent=True)
    led.watch("prefill", force=True)
    ub = _unbooked(led)
    assert ub and "delta=+367" in ub[-1], led.lines  # before: +1189


def test_first_prefill_need_without_a_room_is_booked_formb213():
    mem = Mem(free=NVML - (BOOKED + 723), alloc=33640, reserved=36136)
    led = _ledger(mem)
    vl.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 1037, lent=True)
    led.watch("prefill", force=True)
    assert not _unbooked(led), led.lines  # before: "UNBOOKED ... delta=+723"


def test_room_held_between_passes_with_the_pool_kept_reads_exact(monkeypatch):
    """Decode between chunks: the room's rows unmapped (8746 MiB less use), the kept pool (8122) inside it -> delta 0."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST", "0")  # formhp-paketr-1103: the LENT COVER sum alone
    mem = Mem(free=NVML - (BOOKED - 8746 + 8122), alloc=33700, reserved=43300)
    led = _ledger(mem)
    vl.hold("chunk room lent (held)", 8746, lent=True)
    vl.hold("kept pass pool (FORMHP-PFPOOL)", 8122, lent=True)
    led.watch("decode", force=True)
    assert not _unbooked(led), led.lines
    assert led.booked_mib("serve") == pytest.approx(BOOKED - 8746 + 8122)


def test_arena_and_kv_page_maps_close_the_window_first(monkeypatch):
    """The two mappers of the host card's non-torch bytes call the close BEFORE they map (a no-op row count does not)."""
    from types import MethodType, SimpleNamespace

    seen = []
    monkeypatch.setattr(KE, "_ledger_close_window", lambda why: seen.append(why))
    monkeypatch.setattr(KE, "roomalias_on", lambda: False)      # formhp-roomalias-1111: the room's second mapping has tests of its own (and state this stand-in has not)
    arena = SimpleNamespace(rows_on=42, takes_rows=lambda k: False, pre_unmap=None, on_rows=None, tensors=[],
                            _elastic_layers=[], spans=None, _zero_guards=lambda o, n: 0,  # formhp-ggufpad-1031 (03cdfc896) hook
                            _room_alias_commit=lambda k, old_on: None,
                            _floor={}, _floor_next={}, slots_boot=72)  # formhp-lendrows-1102: set_rows reads the floors bare
    # formhp-mapup-fast-1107 (88a56b79c) split apply_plans into wrapper + _apply_plans_body; the wrapper dispatches through
    # self._apply_plans_body, so a bare stand-in must carry the REAL body bound to itself (not a stub: the real map path runs)
    arena._apply_plans_body = MethodType(KE.ArenaRows._apply_plans_body, arena)
    assert KE.ArenaRows.set_rows(arena, 113) == 0 and arena.rows_on == 113
    assert seen == ["arena rows 42->113"]
    KE.ArenaRows.set_rows(arena, 113)  # unchanged: nothing maps, no close
    assert seen == ["arena rows 42->113"]
    pages = SimpleNamespace(born=[], spans=None, _plan=lambda g, t: None)
    assert KE.KvPages.map(pages, 131072) == 0
    assert seen[-1] == "kv pages 131072 tokens"
