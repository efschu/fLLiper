"""formhp-widenfit-1102 (review 70): the fresh-pool floor is the robust line a + b x rows over the WIDEN-PEAK samples, never below a
COMPARABLE-width pass's ratio, the old max ratio only as the named fallback -- no sample is ignored, a narrow pass no longer inflates wide
widths. Plus the chunk-width FEATURE-EFFECT line (search vs full scan of the same price).

RED on 851a05484 with the R1 boot's window (boot_..._862730a3c3_1102_193243, the 16 WIDEN-PEAK samples up, among them id=89
1024 rows 5721 MiB = 5.5872 MiB/row): every fresh width was priced >= 5.59 MiB/row (8192 rows: 45.8 GB), the prompt ran in 1792-row
chunks with 8-9 GB avail."""

from __future__ import annotations

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_chunkwidth_effect as cw
from flliper.srt import formhp_pfpool as pp

MIB = 2**20
# (rows, net MiB) of WIDEN-PEAK ids 17..93 (id 90 measured 0: no sample), in log order
BOOT_193243_WINDOW = [(1176, 514), (1035, 381), (1741, 942), (1050, 327), (1984, 959), (1118, 452), (1128, 458), (1388, 588), (1175, 560),
                      (1152, 449), (1152, 708), (9728, 7020), (8305, 6784), (1024, 5721), (1728, 1367), (1792, 663)]
# the five samples review named (ids 72, 87, 89, 92, 93): ratios 0.7217 / 0.8169 / 5.5872@1024 / 0.7912 / 0.3700
FIVE_PASSES = [(9728, 7020), (8305, 6784), (1024, 5721), (1728, 1367), (1792, 663)]
# formb227 NVFP4 (boot_..._1031_213049): id=6 11200 rows +10700 MiB, id=10 10752 rows +10436 MiB; the 10816-row WIDEN after them OOMed
FORMB227 = [(3584, 2100), (7627, 4900), (11200, 10700), (10752, 10436)]


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_FIT", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_BEYOND", "0")  # formhp-pbmin-1104: this file pins the ratchet rule (beyond it: test_formhp_pbmin_1104)
    monkeypatch.setattr(pp, "_WIDEN", [])
    monkeypatch.setattr(pp, "_WIDEN_PTS", [])
    monkeypatch.setattr(pp, "_WIDEN_WIDE", [])
    monkeypatch.setattr(pp, "_WIDEN_FIT_SAID", {"key": None})


def _feed(pts):
    for rows, net in pts:
        pp.note_widen_peak(rows, int(net * MIB), 0)


def test_boot_193243_window_envelope_prices_wide_widths_and_covers_every_pass(monkeypatch):
    _feed(BOOT_193243_WINDOW)
    # v5 (review A1): the slope is the upper median of the 4 widest passes' ratios (9728 / 8305 / 1984 / 1792 rows:
    # 0.370 / 0.483 / 0.722 / 0.817 -> 0.722 = 7020 / 9728), no longer the smallest (0.370)
    r_up = 7020 / 9728
    f8192, src = pp.widen_floor(8192)
    assert src == "envelope" and f8192 == pytest.approx(5721 + r_up * (8192 - 1024))   # the rare peak as a FIXED part
    assert f8192 < 5721 / 1024 * 8192 / 4                                              # not the outlier's ratio x rows (45.8 GB)
    f16, src16 = pp.widen_floor(16384)
    assert src16 in ("envelope", "line") and f16 >= 5721 + r_up * (16384 - 1024) - 1e-6
    assert pp.widen_floor(20000) == (float("inf"), "ratchet")                             # > 2 x the widest pass (9728)
    for rows, net in BOOT_193243_WINDOW:                                                  # Review 70b MUST 1: no pass under-priced
        assert pp.widen_floor(rows)[0] >= net - 1e-6, (rows, net)
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_FIT", "0")
    assert pp.widen_floor(8192) == (pytest.approx(5721 / 1024 * 8192), "max")   # RED: the old floor, 45.8 GB at 8192 rows


def test_five_samples_envelope():
    _feed(FIVE_PASSES)
    assert pp.widen_line() is None   # below the robust line's gate (8 points)
    f8192, src = pp.widen_floor(8192)   # widest 4: 9728 / 8305 / 1792 / 1728 -> ratios 0.370 / 0.722 / 0.791 / 0.817, upper median 0.791
    assert src == "envelope" and f8192 == pytest.approx(5721 + (1367 / 1728) * (8192 - 1024))
    assert pp.widen_floor(16384)[1] == "envelope"


def test_formb227_oom_width_keeps_its_protection_after_aging_out():
    _feed(FORMB227)
    assert pp.widen_floor(10816)[0] >= 10436.0
    _feed([(1000 + i, 450 + i) for i in range(16)])   # 16 narrow passes: the 16-ring forgets formb227's wide ones
    assert all(r < 2000 for r, _n, _k in pp._WIDEN_PTS)
    f, src = pp.widen_floor(10816)                    # the widest slot keeps them (review 70b MUST 1)
    assert f >= 10436.0, (f, src)


def test_narrow_only_outlier_no_longer_seals():
    """Review 70b MUST 2: narrow-only samples with a 5.59 MiB/row outlier sealed every wider width under the max fallback."""
    _feed([(1024, 5721), (1100, 500), (1200, 550)])
    f, src = pp.widen_floor(2048)   # the outlier's 5.59 MiB/row is the LARGEST ratio: the upper median of 3 is the middle one (550 / 1200)
    assert src == "envelope" and f == pytest.approx(5721 + 550 / 1200 * (2048 - 1024))
    assert f < 5721 / 1024 * 2048 * 0.6
    assert pp.widen_floor(2401) == (float("inf"), "ratchet")   # one step: at most 2 x the widest pass


def test_ratios_without_points_take_the_old_max():
    pp._WIDEN[:] = [0.656, 0.7116]   # a hermetic fixture sets only the ratios
    assert pp.widen_floor(4096) == (pytest.approx(0.7116 * 4096), "max")


def test_price_parts_uses_the_floor_and_the_ratchet_is_unaffordable(monkeypatch):
    _feed(BOOT_193243_WINDOW)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda rows: True)
    monkeypatch.setattr(pp, "on", lambda: True)
    z = pp.price_parts(8192)
    assert z["widen"] == int(pp.widen_floor_mib(8192) * MIB)
    assert pp.price_parts(20480)["widen"] == pp._UNAFFORDABLE_BYTES


def test_binary_search_lands_narrower_than_the_scan_on_a_kept_boundary_drop():
    """The premise of the chunk-width line: a price that DROPS at the kept pool's rows_max (credit min(free, pool) below, whole x share
    above) gives a non-contiguous feasible set; the search can return narrower than the scan -- never wider than its own price admits."""
    page, cap, kept = 64, 16384, 4096
    budget_b = 8000 * MIB

    def need(r: int) -> int:
        if r <= kept:
            return int(500 * MIB) if r <= 2048 else int(9000 * MIB)   # inside the kept pool: a band the capped credit does not cover
        return int((1.5 * r - 3171 + 243) * MIB)                      # fresh: its price less the wholly free credit -- lower at 4160

    got = cf.fit_rows(cap, budget_b + cf.plan_line_mib() * MIB, page, None, need=need)
    scan = max(r for r in range(page, cap + 1, page) if need(r) <= budget_b)
    assert need(got) <= budget_b       # never too wide: what the search returns fits
    assert got == 2048 and scan == 7232  # too narrow: the mid 4096 hit the kept band, the scan finds the fresh width


@pytest.fixture
def _fe(monkeypatch):
    monkeypatch.setenv(cw.ENV, "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    cw.reset_for_tests()
    fe.tick()
    yield t
    fe.reset_for_tests()


def _line(t):
    t["now"] += fe.window_s() + 1.0
    lines = [ln for ln in fe.tick() if f"name={cw.NAME} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_chunk_width_line_search_short_is_an_impl_gap(_fe):
    assert cw.note(1792, 1792, lambda: 8192, "widen_floor", "max", now=0.0) == 8192
    assert cw.note(1792, 1792, lambda: 8192, "widen_floor", "max", now=1.0) is None   # the scan runs at most every SCAN_EVERY_S
    ln = _line(_fe)
    assert "metric=width_use=search_rows/scan_rows" in ln and "verdict=IMPL_GAP" in ln
    assert "search_short=1" in ln and "next_refused_by=widen_floor:2" in ln and "widen_floor_src=max:2" in ln


def test_chunk_width_line_ok_when_the_search_finds_the_scan(_fe):
    cw.note(8192, 8192, lambda: 8192, "fresh_pool", "line", now=0.0)
    ln = _line(_fe)
    assert "verdict=OK" in ln and "search_short=0" in ln and "widen_floor_src=line:1" in ln


def test_the_prefill_form_is_a_dimension(monkeypatch):
    """Qwen-9 review (formhp_pfpool.fresh_floor_mib: the pool of a fresh pass follows the prefill FORM): a sequential 1024-row outlier is
    no evidence for a wavefront pass, and a wide wavefront pass's ratio is the comparable evidence of its own form."""
    monkeypatch.setattr(pp, "planned_form", lambda rows: (1, int(rows)) if int(rows) < 4096 else (2, int(rows) // 2))
    _feed(BOOT_193243_WINDOW)
    assert {p[2] for p in pp._WIDEN_PTS} == {1, 2}
    f8192, src = pp.widen_floor(8192)      # K=2: the 9728 / 8305 passes are its evidence, the K=1 outlier's fixed part is not
    assert src in ("comparable", "line") and 6784 / 8305 * 8192 - 1e-6 <= f8192 < 7000, (f8192, src)
    f1024, _ = pp.widen_floor(1024)        # K=1: the 1024-row peak binds its own form and width
    assert f1024 >= 5721 - 1e-6


def test_peak_over_floor_is_harm(_fe):
    cw.note_peak(9000.0, 8000.0)   # a fresh pass took more than the floor that priced it
    ln = _line(_fe)
    assert "verdict=HARM" in ln and "peak_over_floor_max=1.12" in ln and "preboot_rows=1792" in ln


@pytest.fixture(autouse=True)
def _first_imports_undone():
    """The flliper modules a test of this file imports lazily for the first time (a real ChunkFit.decide / room, the cold stream's
    PrefillClock -- with the REAL torch as their module global) are taken out of sys.modules and their package again afterwards: a later
    test that installs a fake torch (pfpool_fix_1030's ``_card``) imports them fresh, as it would have without this file. Without it
    pfpool_fix_1030::test_the_price_stays_monotone_with_the_credit and ::test_the_price_memo_follows_the_lend failed after the peer-cap
    test (reproduced 2x; strand 4b: popping all newly imported modules fixes it, no single package group does)."""
    import sys

    before = set(sys.modules)
    yield
    for name in sorted(set(sys.modules) - before, key=len, reverse=True):
        if not name.startswith("flliper."):
            continue
        sys.modules.pop(name, None)
        parent, _, leaf = name.rpartition(".")
        pkg = sys.modules.get(parent)
        if pkg is not None and getattr(pkg, leaf, None) is not None:
            try:
                delattr(pkg, leaf)
            except AttributeError:
                pass


def _decide_with_peer(monkeypatch, peer_rows):
    import torch

    import test_formhp_chunk_fit_1026 as C

    # the real torch with its cuda readings stubbed (no sys.modules swap: a module first imported inside decide would keep the
    # fake as its global torch for the rest of the session -- prefill2's tests then failed on '_Torch has no attribute device')
    for name in ("mem_get_info", "memory_reserved", "memory_allocated", "max_memory_reserved", "max_memory_allocated",
                 "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, getattr(C._Torch.cuda, name))
    monkeypatch.setattr(cf, "plan_need_bytes", C.plan)
    got = []
    monkeypatch.setattr(cw, "note", lambda s, f, scan, why, src, now=None: got.append((int(s), int(f), why)))
    fit = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(fit, "_peer_cap", lambda r: (min(int(r), peer_rows), " peer1 binds" if int(r) > peer_rows else ""))
    rows = fit.decide(forward_ct=5)
    return rows, got


def test_the_peer_cap_wins_over_the_host_floor_and_is_named_on_the_chunk_width_line(monkeypatch):
    """formhp-widenfit-1103 x formhp-peervram-1102: the peer card's cap is the last min of decide (after the floor, the ratchet, the
    guards) -- the binding card wins, the chunk-width line gets the final (capped) width and the reason peer_cap, the search/scan metric
    stays the host card's price (a peer cap is no IMPL_GAP)."""
    rows, got = _decide_with_peer(monkeypatch, 1024)
    assert len(got) == 1
    search, final, why = got[0]
    assert final == 1024 and search > final and why == "peer_cap"
    rows2, got2 = _decide_with_peer(monkeypatch, 1 << 20)   # the peer carries everything: the host-side reason as before
    assert got2[0][2] != "peer_cap" and got2[0][1] == rows2


def test_peer_cap_reason_on_the_line(_fe):
    cw.note(8192, 1024, lambda: 8192, "peer_cap", "line", now=0.0)
    ln = _line(_fe)
    assert "next_refused_by=peer_cap:1" in ln and "final_rows_p50=1024" in ln and "verdict=OK" in ln


def test_a_host_near_oom_is_harm_on_the_chunk_width_line(_fe):
    """The NEAR-OOM count is a HARM criterion of the chunk-width line -- for a prefill round AFTER the first ones
    (v6, review of v5 (3)): free at the peak 123 MiB, delta +1686, outside-torch 1292 MiB (230ap2's figures)."""
    from flliper.srt import formhp_outside_torch as ot

    ot.reset_for_tests()
    ot._ST["begun"] = ot.ROUNDS + 5
    cw.note(1216, 1216, lambda: 1216, "widen_floor", "max", now=0.0)
    cw.note_near_oom(123.0, 1686.0, 1292.0, phase="prefill")
    ln = _line(_fe)
    ot.reset_for_tests()
    assert "verdict=HARM" in ln and "near_oom=1" in ln and "near_oom_width=1" in ln and "near_oom_free_min=123" in ln
    assert "near_oom_delta_max=1686" in ln and "near_oom_outside_torch_max=1292" in ln


def test_v6_a_first_round_or_decode_near_oom_is_not_the_widths_harm(_fe):
    """Review of v5 (3): 230an / 230ao3 / 230ap2 hit NEAR-OOM in round 0 by a spike OUTSIDE torch (lazy module loads, first-call
    workspaces) before any WIDEN-PEAK sample -- counted on the line, not HARM of the width; a decode-phase NEAR-OOM neither (RED on v5)."""
    from flliper.srt import formhp_outside_torch as ot

    ot.reset_for_tests()
    ot._ST["begun"] = 1                                      # round 0 of the process
    cw.note(1216, 1216, lambda: 1216, "widen_floor", "max", now=0.0)
    cw.note_near_oom(123.0, 1686.0, 1292.0, phase="prefill")
    ot._ST["begun"] = ot.ROUNDS + 5
    cw.note_near_oom(150.0, 900.0, 1000.0, phase="decode")
    ln = _line(_fe)
    ot.reset_for_tests()
    assert "verdict=OK" in ln and "near_oom=2" in ln and "near_oom_width=0" in ln, ln
    assert "near_oom_first_rounds=1" in ln and "near_oom_not_prefill=1" in ln, ln


def test_outside_torch_instrument_logs_the_first_rounds_only(monkeypatch, caplog):
    import logging

    import torch

    from flliper.srt import formhp_outside_torch as ot

    ot.reset_for_tests()
    state = {"free": 2000 * MIB, "res": 30000 * MIB}
    total = 32000 * MIB
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (state["free"], total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: state["res"])
    with caplog.at_level(logging.INFO, logger=ot.logger.name):
        for r in range(5):
            ot.begin(r)
            if r == 0:
                state["free"] -= 1300 * MIB          # round 0: 1.3 GB appear outside torch (the lazy-load hypothesis)
            ot.end(r, 596)
    lines = [x.getMessage() for x in caplog.records if "FORMHP-OUTSIDE-TORCH" in x.getMessage()]
    assert len(lines) == ot.ROUNDS
    assert "round=0" in lines[0] and "grow=+1300 MiB" in lines[0] and "grow=+0 MiB" in lines[1]
    ot.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------
# v5 (review of v4: A1 OOM direction, A2 ratchet x room, A3 scheduler cost, A4 outside-torch wall / rank)
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_a1_an_under_measured_wide_pass_is_not_the_slope():
    """Review A1 (RED on v4: 2500 MiB): a WIDEN-PEAK sample is reserved growth, the allocator cache at the pass start serves
    allocations without a cudaMalloc -- (8192, 400) is an under-measured wide pass beside two honest 0.88 MiB/row ones. The smallest
    ratio made it the slope; the upper median keeps the honest one: 900 + 900/1024 x (16384 - 1024) = 14400 MiB."""
    _feed([(1024, 900), (2048, 1800), (8192, 400)])
    f, src = pp.widen_floor(16384)
    assert f >= 14400.0 - 1e-6, (f, src)
    for rows, net in [(1024, 900), (2048, 1800), (8192, 400)]:
        assert pp.widen_floor(rows)[0] >= net - 1e-6


def test_a1_a_side_book_that_nets_a_wide_pass_to_zero_is_not_the_slope():
    """The review's third probe: side books ~ gross (net 10 MiB at 8192 rows) -- the same lower-bound sample, the same slope rule."""
    _feed([(1024, 900), (2048, 1800)])
    pp.note_widen_peak(8192, 9000 * MIB, 8990 * MIB)
    assert pp.widen_floor(16384)[0] >= 14400.0 - 1e-6


def test_a1_v6_a_superlinear_peak_keeps_the_widest_pass_ratio():
    """Review of v5 (A1, under-price direction; probe rv94_probe/a1.py): a superlinear peak y = 300 + 0.25 x + 2e-5 x^2 (QSA logits
    ~ rows x ctx, workspaces) has its largest ratio at the widest pass -- the upper median dropped it (16384 rows priced 7145 MiB, RED on
    v5). v6: the widest pass's own ratio is a floor of the slope -> at least 2 x the 8192-row peak (the envelope at the widest pass's
    own ratio over one ratchet step). The truth (9765 MiB) is beyond what a linear envelope bounds -- the ratchet limits that step."""
    q = lambda x: 300 + 0.25 * x + 2e-5 * x * x   # noqa: E731
    xs = [1024, 1536, 2048, 3072, 4096, 5120, 6144, 8192]
    _feed([(x, q(x)) for x in xs])
    f16, src = pp.widen_floor(16384)
    assert f16 >= 2 * q(8192) - 1e-6 and f16 > 7145.0 + 1.0, (f16, src)
    assert pp.widen_slope(list(pp._WIDEN_WIDE)) == pytest.approx(q(8192) / 8192)
    for x in xs:                                   # every measured pass covered at its own width
        assert pp.widen_floor(x)[0] >= q(x) - 1e-6


def test_a1_the_slope_is_the_upper_median():
    # v6: max(upper median, the widest pass's own ratio)
    assert pp.widen_slope([(1000, 50, 1), (2000, 1800, 1), (1500, 1320, 1), (8192, 400, 1)]) == pytest.approx(0.88)   # of 4: two low
    assert pp.widen_slope([(1024, 5721, 1), (1100, 500, 1), (1200, 550, 1)]) == pytest.approx(550 / 1200)   # a narrow rare peak: never
    assert pp.widen_slope([(1000, 300, 1), (2000, 1800, 1)]) == pytest.approx(0.9)      # of 2: the larger (here the widest too)
    assert pp.widen_slope([(4096, 4096 * 0.4, 1)]) == pytest.approx(0.4)
    assert pp.widen_slope([(1000, 300, 1), (2000, 800, 1), (3000, 1500, 1), (8000, 7200, 1)]) == pytest.approx(0.9)   # median 0.5 < the widest
    assert pp.widen_slope([]) == 0.0


def test_a2_the_ratchet_rows_follow_the_widest_fresh_pass(monkeypatch):
    assert pp.widen_ratchet_rows() is None              # no fresh pass measured: no ratchet
    _feed(BOOT_193243_WINDOW)
    assert pp.widen_ratchet_rows() == 2 * 9728
    assert pp.widen_floor(2 * 9728)[1] != "ratchet" and pp.widen_floor(2 * 9728 + 1)[1] == "ratchet"
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_FIT", "0")
    assert pp.widen_ratchet_rows() is None


def _room_ex():
    from flliper.srt import formhp_kv_elastic as KE  # noqa: F401 -- the module the room asks

    calls = []

    class Ex:
        transient = 0
        k = 124
        arena = type("A", (), {"slots_boot": 132, "mapped": staticmethod(lambda k: 40000 * MIB)})()

        def set_transient(self, n):
            calls.append(n // MIB)
            self.transient = n

    return Ex(), calls


def _ratchet_price(lim, mib_per_row=0.5):
    def eff(rows, *a, **k):
        return pp._UNAFFORDABLE_BYTES if int(rows) > lim else int(mib_per_row * int(rows) * MIB)
    return eff


def test_a2_the_room_is_priced_at_the_ratchet_not_at_the_full_target(monkeypatch):
    """Review A2 (RED on v4): beyond the ratchet the price is 2^60 -> lack ~ 2^60 -> want = the room cap (the 85 % ceiling
    without a measured line) for a width the ratchet refuses. v5 prices the room at the ratchet's widest page multiple (8192 rows
    here: 4096 MiB at 0.5 MiB/row) -- the lend is that width's lack, not the ceiling."""
    from flliper.srt import formhp_kv_elastic as KE

    ex, calls = _room_ex()
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(pp, "widen_ratchet_rows", lambda: 8192)
    monkeypatch.setattr(cf, "effective_need_bytes", _ratchet_price(8192))
    fit = cf.ChunkFit(16384, 64)
    fit._avail = 3000 * MIB
    fit.room(64, 248772)
    assert calls, "the room grew"
    lack = 4096 - (3000 - cf.plan_line_mib())
    assert calls[-1] <= lack + 1, (calls[-1], lack)     # v4: the ceiling (34000 MiB of the 40000 MiB arena)
    assert fit.room_ratchet_clamps >= 1
    assert fit._room_ratchet_target(16384, 248772) == 8192
    assert fit._room_ratchet_target(4096, 248772) == 4096   # inside the ratchet: the target as before


def test_a2_a_finite_price_beyond_the_ratchet_rows_is_not_clamped(monkeypatch):
    """A kept pool that covers the target keeps its price finite (not a fresh pass): the room keeps the full target."""
    monkeypatch.setattr(pp, "widen_ratchet_rows", lambda: 8192)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: int(0.5 * int(rows) * MIB))
    fit = cf.ChunkFit(16384, 64)
    assert fit._room_ratchet_target(16384, 248772) == 16384


def test_a3_the_chunk_width_scan_is_coarse_and_skipped_at_the_cap(monkeypatch):
    """Review A3: 256 price calls every 5 s on the scheduler thread -> at most SCAN_COARSE + one grid step, none at the cap."""
    fit = cf.ChunkFit(16384, 64)
    n_calls = []
    feasible = lambda r: r <= 7232 or 8700 <= r <= 9300   # noqa: E731 -- a non-contiguous feasible set (kept-boundary drop)

    def need_fn(hull):
        def need(r):
            n_calls.append(r)
            return 0 if feasible(r) else 1 << 50
        return need

    monkeypatch.setattr(fit, "_need_fn", need_fn)
    assert fit._scan_rows(1 << 40, None, 16384) == 16384 and not n_calls     # the search found the cap: no scan
    got = fit._scan_rows(1 << 40, None, 2048)
    full = max(r for r in range(64, 16385, 64) if feasible(r))
    assert got == full == 9280 and len(n_calls) <= fit.SCAN_COARSE + 16, (got, len(n_calls))
    n_calls.clear()
    assert fit._scan_rows(1 << 40, None, 7232) >= 7232


def test_a3_widen_floor_over_a_scan_stays_in_the_scheduler_budget():
    import time

    _feed(BOOT_193243_WINDOW)
    t = time.perf_counter()
    for r in range(64, 16385, 64 * 8):   # the coarse scan's 32 widths
        pp.widen_floor(r)
    assert (time.perf_counter() - t) * 1e3 < 10.0


def test_a4_outside_torch_is_rank_0_only(monkeypatch):
    import torch

    from flliper.srt import formhp_outside_torch as ot

    ot.reset_for_tests()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (2000 * MIB, 32000 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 30000 * MIB)
    for r in range(3):
        ot.begin(r, rank=1)
        assert ot.end(r, 596, rank=1) is None        # a peer neither logs nor uses up the rounds
    assert ot.end(0, 1, rank=0) is None              # no begin of rank 0 yet
    ot.begin(0, rank=0)
    assert "round=0 n=1/3" in ot.end(0, 596, rank=0)
    ot.reset_for_tests()


def test_a4_outside_torch_runs_after_the_round_wall(monkeypatch):
    """Review A4: end() ran before ``wall = ...`` and its reading landed in note_prefill_round's wall of rounds 0-2."""
    import time
    import types

    from flliper.srt import formhp_outside_torch as ot
    from flliper.srt import formhp_pdconc_tsafe as ts
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    class _NoSpans:
        def __init__(self, cuda):
            pass

        def resolve(self):
            return {}

        def mark(self):
            return None

    monkeypatch.setattr(CS, "_Spans", _NoSpans)
    monkeypatch.setattr(ts, "stream_sync", lambda *a, **k: None)
    monkeypatch.setattr(ot, "begin", lambda *a, **k: None)
    walls = []
    monkeypatch.setattr(cf, "note_prefill_round", lambda tokens, wall: walls.append(float(wall)))
    clk = CS.PrefillClock(rank=0, emit=lambda s: None)
    clk.emit_bw = lambda s: None
    for slow in (0.0, 0.5):   # the first window pays the lazy imports of end_window's instruments: a warm-up, then the measured one
        monkeypatch.setattr(ot, "end", lambda *a, _s=slow, **k: time.sleep(_s))
        clk.begin_window(0, 596, types.SimpleNamespace(is_cuda=True))
        clk.end_window()
    assert len(walls) == 2 and walls[1] < 250.0, walls   # v4: >= 500 ms (the reading inside the wall)
