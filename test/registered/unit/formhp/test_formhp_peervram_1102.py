# SPDX-License-Identifier: Apache-2.0
"""formhp-peervram-1102 (v3, reviews 74 / 74b): the two 3080s' VRAM in a prefill chunk (230ai peers 3 / 13 MiB free at the peak, 230ag 152 peer NEAR-OOM
lines). The peer card's measured price LINE (a + b x rows, upper residual, formhp_peak_watch) bounds the chunk fit's width at the PLAN line (1 GB + user
reserve; the HARD line only as a named soft fallback), a SEED prices an unmeasured peer, the binding card is named, the peer trims its allocator cache (timed) at round start, and FEATURE-EFFECT peer-vram-fit / peer-vram-trim report it. CPU only: the
driver and allocator reads are the module's test hook (a fake ``torch.cuda``)."""

from __future__ import annotations

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_peak_watch as PW  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def plan_first(monkeypatch):
    """formhp-a3width-1110 (b): these tests state the plan-FIRST arithmetic of formhp-peervram-1102 (a peer is planned to the plan line, the hard line only when the plan
    line gives < 1 page). Since (b) the plan line is soft at run time by default (FLLIPER_FORMHP_PEER_SOFT_PLAN, test_formhp_a3width_1110.py states that rule); the switch off
    is the bisect form these tests keep pinning."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SOFT_PLAN", "0")

MIB = 1 << 20


class Cuda:
    """``torch.cuda`` of a peer card as the module reads it: driver free, allocator reserved / allocated, the process-wide peak counter."""

    def __init__(self, free, reserved, allocated, total=20480, returns=None):
        self.free, self.reserved, self.allocated, self.total = free * MIB, reserved * MIB, allocated * MIB, total * MIB
        self.returns = (reserved - allocated) * MIB if returns is None else returns * MIB
        self.peak = self.allocated
        self.empties = 0

    def mem_get_info(self, *a, **k):
        return self.free, self.total

    def memory_allocated(self, *a, **k):
        return self.allocated

    def memory_reserved(self, *a, **k):
        return self.reserved

    def max_memory_allocated(self, *a, **k):
        return self.peak

    def max_memory_reserved(self, *a, **k):
        return self.reserved

    def reset_peak_memory_stats(self, *a, **k):
        self.peak = self.allocated

    def empty_cache(self):
        self.empties += 1
        self.free += self.returns
        self.reserved -= self.returns
        self.returns = 0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None
    pv._P.update(watch=None, samples=pv.deque(maxlen=pv.WINDOW_ROUNDS), minfree=None, near=0, trims=0, trim_mib=0, trim_ms=0.0, said_b=0.0, n=0, last_free=None)
    cf.CACHE_TRIM.update(n=0, mib=0, t=-1e9, skipped_side=0)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0))
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")       # the formhp conftest plans to 400; this feature's target is the 1-GB plan line
    import flliper.srt.feature_effect_lines as fel

    for d in fel._PV_LAST.values():
        d.update({1: 0.0, 2: 0.0})
    yield
    fe.reset_for_tests()
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None


def board():
    return types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64))


def card(monkeypatch, *a, **k):
    c = Cuda(*a, **k)
    pv.MEM["cuda"] = c
    return c


def test_the_board_columns_are_appended_after_the_rate_columns():
    assert PC.ST_M_N == 12 and PC.N_ST == 35                              # formhp-peernearoom-1103: + ST_PV_NEAR_T; formhp-peerroom-1104: + 4 room columns; -fix: + 2 staging
    cols = [PC.ST_PV_FREE, PC.ST_PV_RET, PC.ST_PV_A, PC.ST_PV_B, PC.ST_PV_LASTMIN, PC.ST_PV_NEAR, PC.ST_PV_TRIMS, PC.ST_PV_TRIMMIB, PC.ST_PV_TRIMMS,
            PC.ST_PV_ROUNDS, PC.ST_PV_AMAX, PC.ST_PV_NEAR_T]
    assert cols == list(range(13, 25)) and len(set(cols)) == 12


# ----------------------------------------------------------------------------------------------------- peer: trim (timed, own switch)
def test_the_230ai_peer_state_is_trimmed_at_round_start_timed_and_published(monkeypatch):
    """TP1: free 3 MiB, torch allocated 345, reserved 2602 (cache 2257): the cache goes back, the card has ~2260 MiB again."""
    c = card(monkeypatch, free=3, reserved=2602, allocated=345)
    b = board()
    pv.attach_peer(b, 1, "cpu")
    got = pv.round_start(now=100.0)
    assert c.empties == 1 and got is not None and got[0] >= 2200, got
    assert b.stats[1, PC.ST_PV_FREE] == got[0] and b.stats[1, PC.ST_PV_TRIMS] == 1 and b.stats[1, PC.ST_PV_TRIMMIB] >= 2200
    assert b.stats[1, PC.ST_PV_TRIMMS] >= 0.0                              # the trim's ms is on the board (a cudaFree is a device sync)


def test_no_trim_while_the_card_has_room_and_the_trim_is_rate_limited(monkeypatch):
    c = card(monkeypatch, free=3000, reserved=2602, allocated=345)
    b = board()
    pv.attach_peer(b, 1, "cpu")
    pv.round_start(now=100.0)
    assert c.empties == 0 and b.stats[1, PC.ST_PV_FREE] == 3000 and b.stats[1, PC.ST_PV_RET] >= 2200
    low = card(monkeypatch, free=3, reserved=2602, allocated=345, returns=800)    # a trim that returns little: the next round must not retry at once
    pv.round_start(now=200.0)
    pv.round_start(now=201.0)
    assert low.empties == 1


def test_the_trim_has_its_own_switch_and_the_figures_are_still_published(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_VRAM_TRIM", "0")
    c = card(monkeypatch, free=3, reserved=2602, allocated=345)
    b = board()
    pv.attach_peer(b, 1, "cpu")
    pv.round_start(now=100.0)
    assert c.empties == 0 and b.stats[1, PC.ST_PV_FREE] == 3 and b.stats[1, PC.ST_PV_RET] >= 2200 and b.stats[1, PC.ST_PV_TRIMS] == 0


def test_round_start_never_raises_without_a_board_or_on_a_broken_read(monkeypatch):
    assert pv.round_start() is None                                       # not attached
    pv.attach_peer(board(), 1, "cpu")
    bad = card(monkeypatch, free=3, reserved=2602, allocated=345)
    bad.mem_get_info = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("driver gone"))
    assert pv.round_start() is None


# ----------------------------------------------------------------------------------------------------- peer: the round's transient (peak watch)
def test_another_components_peak_reset_inside_the_round_does_not_truncate_the_transient(monkeypatch):
    """Review 74 MUST 2. RED with the raw counter: forward_peak / vram_peak_window re-base ``reset_peak_memory_stats`` inside the round; the 500 MiB
    peak of an earlier window is gone from ``max_memory_allocated`` and the round reads 100 MiB."""
    c = card(monkeypatch, free=2000, reserved=900, allocated=345)
    b = board()
    pv.attach_peer(b, 1, "cpu")
    pv.prefill_begin()
    c.peak = c.allocated + 500 * MIB
    c.reset_peak_memory_stats()                                          # a rival re-base (the wrapped function folds into our open watch first)
    c.peak = c.allocated + 100 * MIB
    assert (c.max_memory_allocated() - c.allocated) == 100 * MIB             # what a raw max_memory_allocated read would have returned: 100, not 500
    out = pv.prefill_end(768)
    assert out == pytest.approx(500.0), out
    assert b.stats[1, PC.ST_PV_ROUNDS] == 1


def test_our_round_does_not_truncate_a_rival_window(monkeypatch):
    c = card(monkeypatch, free=2000, reserved=900, allocated=345)
    pv.attach_peer(board(), 1, "cpu")
    rival = PW.open_watch(c)
    c.peak = c.allocated + 300 * MIB
    pv.prefill_begin()                                                   # our open re-bases the counter: the rival's 300 MiB was folded first
    c.peak = c.allocated + 50 * MIB
    pv.prefill_end(768)
    assert PW.read(rival, c)[0] - c.allocated >= 300 * MIB


# ----------------------------------------------------------------------------------------------------- peer: the price line
def rounds(b, model, rows_list):
    c = card(None, free=2000, reserved=900, allocated=345)
    pv.attach_peer(board_ := board(), 1, "cpu")
    for rows in rows_list:
        pv.prefill_begin()
        c.peak = c.allocated + int(model(rows) * MIB)
        pv.prefill_end(rows)
    return board_


@pytest.mark.usefixtures("plan_first")
def test_the_price_line_carries_a_fixed_part_and_the_width_is_not_sealed_by_max_mib_per_row():
    """Review 74 MUST 3. A 340 MiB fixed part at 64 rows is 5.3 MiB/row: max(MiB/row) over the rounds would price 4096 rows at 21 GiB and seal the
    width; the line a + b x rows prices them at 340 + 0.5 x 4096."""
    import flliper.srt.formhp_peer_vram as m

    model = lambda r: 340.0 + 0.5 * r   # noqa: E731
    pts = [(r, model(r)) for r in (64, 96, 192, 320, 500, 700, 768, 900, 1100, 1500)]
    a, bb, amax = m.fit_price(pts)
    assert bb == pytest.approx(0.5, abs=0.01) and a == pytest.approx(340.0, abs=15.0) and amax >= a
    assert max(mib / r for r, mib in pts) > 5.0                           # the old price: 5.3 MiB per row
    brd = rounds(None, model, [64, 96, 192, 320, 500, 700, 768, 900, 1100, 1500])
    assert brd.stats[1, PC.ST_PV_B] == pytest.approx(0.5, abs=0.01) and brd.stats[1, PC.ST_PV_A] >= 330.0
    pv.attach_host(brd)
    brd.stats[1, PC.ST_PV_FREE], brd.stats[1, PC.ST_PV_RET] = 400.0, 2400.0
    brd.stats[2, PC.ST_PV_FREE], brd.stats[2, PC.ST_PV_RET] = 400.0, 2400.0
    rows, note, binding = pv.cap_rows(8192, 64)
    assert rows == int((400 + 2400 - 1024 - brd.stats[1, PC.ST_PV_A]) / brd.stats[1, PC.ST_PV_B]) // 64 * 64 and rows > 2000, (rows, note)


def test_the_upper_residual_covers_the_worst_recent_rounds():
    import flliper.srt.formhp_peer_vram as m

    # Eight rounds on the line (residual 100), two worse ones (+180, +260). Theil-Sen keeps b near 0.5 (most pair slopes are 0.5, the outliers pull both ways),
    # so the sorted residuals are about 100 x 8, 180, 260. q0.9 of 10 values = index int(0.9 * 9 + 0.5) = 8 -> 180: above the median (100), below the maximum (260):
    # it covers 9 of the 10 rounds and skips only the single worst. (v3 first drew 9 rounds with ONE outlier: there index 7 is still 100, so "a > 100" could
    # not hold -- a test-world fault, the code follows its docstring.)
    pts = [(r, 0.5 * r + 100.0) for r in (100, 200, 300, 400, 500, 600, 700, 800)] + [(450, 0.5 * 450 + 180.0), (650, 0.5 * 650 + 260.0)]
    a, bb, amax = m.fit_price(pts)
    covered = sum(1 for r, mib in pts if a + bb * r >= mib - 1e-6)
    res = sorted(mib - bb * r for r, mib in pts)                          # invariants of the quantile, whatever pairs the slope gate keeps
    assert abs(bb - 0.5) < 0.05 and abs(a - res[8]) < 1e-9 and a > res[5] + 50.0 and a < res[9] - 20.0 and covered == 9, (a, bb, covered, res)
    assert amax >= a and all(amax + bb * r >= mib - 1e-6 for r, mib in pts)   # the maximum positive residual covers EVERY round (the hard-line intercept)


def test_no_line_below_the_robust_gate_and_short_rounds_do_not_price():
    import flliper.srt.formhp_peer_vram as m

    assert m.fit_price([(100, 200.0), (200, 300.0)]) is None              # < 8 rounds
    assert m.fit_price([(500 + i, 300.0) for i in range(10)]) is None     # no width spread
    c = card(None, free=2000, reserved=900, allocated=345)
    b = board()
    pv.attach_peer(b, 1, "cpu")
    pv.prefill_begin()
    c.peak = c.allocated + 900 * MIB
    pv.prefill_end(57)                                                    # a 57-row round measures a fixed part, not a price
    assert b.stats[1, PC.ST_PV_ROUNDS] == 0 and b.stats[1, PC.ST_PV_A] == 0


def test_the_ledgers_peak_aware_free_and_near_oom_count_are_published_at_the_round_end(monkeypatch):
    card(monkeypatch, free=2000, reserved=900, allocated=345)
    b = board()
    pv.attach_peer(b, 2, "cpu")
    pv.note_ledger(2, 337.0)
    pv.note_ledger(2, 3.0)
    pv.note_ledger(2, 900.0)
    pv.note_ledger(1, 1.0)                                                # another card's evaluation is not ours
    pv.prefill_begin()
    pv.prefill_end(768)
    assert b.stats[2, PC.ST_PV_LASTMIN] == 3.0 and b.stats[2, PC.ST_PV_NEAR] == 2


# ----------------------------------------------------------------------------------------------------- host: width at the HARD line
def peers(b, p1=None, p2=None):
    for card_, v in ((1, p1), (2, p2)):
        if v is None:
            continue
        free, ret, a, bb = v[:4]
        b.stats[card_, PC.ST_PV_FREE], b.stats[card_, PC.ST_PV_RET] = free, ret
        b.stats[card_, PC.ST_PV_A], b.stats[card_, PC.ST_PV_B], b.stats[card_, PC.ST_PV_ROUNDS] = a, bb, 12 if (a or bb) else 0
        b.stats[card_, PC.ST_PV_AMAX] = v[4] if len(v) > 4 else a
        b.stats[card_, PC.ST_PV_LASTMIN] = free


@pytest.mark.usefixtures("plan_first")
def test_the_binding_peer_cuts_the_width_page_aligned_and_is_named():
    b = board()
    peers(b, p1=(2200.0, 0.0, 100.0, 0.8), p2=(1800.0, 0.0, 100.0, 0.8))   # (free - 1024 plan line - 100) / 0.8: 1345 / 845 rows
    pv.attach_host(b)
    rows, note, binding = pv.cap_rows(4096, 64)
    assert (rows, binding) == (832, "peer2") and rows % 64 == 0, (rows, binding)
    assert "peer2 binds 832 rows" in note and "plan line = 776 MiB" in note and "measured price 100 + 0.8000 MiB/row, 12 rounds" in note


@pytest.mark.usefixtures("plan_first")
def test_no_prefill_standstill_the_plan_line_first_and_the_hard_line_as_a_named_soft_fallback():
    """Review 74 MUST 1 / 74b (a): free 403 at rest + 300 MiB trimmable = 703 MiB: the plan line (1024) leaves nothing (one page on every 248k prompt);
    the width then comes from the HARD line (303 MiB), named as the fallback. With the cache trimmed to 2200 MiB the plan line carries it."""
    b = board()
    peers(b, p1=(403.0, 300.0, 0.0, 0.5), p2=(403.0, 300.0, 0.0, 0.5))
    pv.attach_host(b)
    rows, note, binding = pv.cap_rows(8192, 64)
    assert binding == "peer1" and rows == int(303 / 0.5) // 64 * 64 == 576, (rows, note)
    assert "HARD line (soft fallback: the plan line gives < 1 page)" in note and (403 + 300 - 1024) / 0.5 < 0
    peers(b, p1=(2200.0, 0.0, 0.0, 0.5), p2=(2200.0, 0.0, 0.0, 0.5))
    rows2, note2, _ = pv.cap_rows(8192, 64)
    assert rows2 == int((2200 - 1024) / 0.5) // 64 * 64 and "plan line =" in note2 and "HARD" not in note2


@pytest.mark.usefixtures("plan_first")
def test_the_hard_line_fallback_uses_the_maximum_positive_residual_not_the_quantile():
    """Review 74b (b): where the HARD line is the target the intercept must cover every measured round."""
    b = board()
    peers(b, p1=(700.0, 0.0, 100.0, 0.5, 300.0), p2=(5000.0, 0.0, 100.0, 0.5, 300.0))
    pv.attach_host(b)
    rows, note, binding = pv.cap_rows(8192, 64)
    assert binding == "peer1" and rows == 64 and "BELOW ONE PAGE" in note, (rows, note)      # (700 - 400 - 300) / 0.5 = 0 with amax 300; with q0.9 (100) it would be 400
    peers(b, p1=(1500.0, 0.0, 100.0, 0.5, 300.0), p2=(5000.0, 0.0, 100.0, 0.5, 300.0))
    rows2, _n2, _b2 = pv.cap_rows(8192, 64)
    assert rows2 == int((1500 - 1024 - 100) / 0.5) // 64 * 64                                  # the plan line takes the planning intercept (q0.9)


@pytest.mark.usefixtures("plan_first")
def test_an_unmeasured_peer_is_priced_by_the_named_seed_and_a_measured_line_replaces_it(monkeypatch):
    monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.4))
    b = board()
    peers(b, p1=(2400.0, 0.0, 0.0, 0.0), p2=(8000.0, 0.0, 0.0, 0.0))     # nothing measured yet on either card; peer2 has the room, peer1 binds
    pv.attach_host(b)
    rows, note, binding = pv.cap_rows(8192, 64)
    assert binding == "peer1" and "seed price 0 + 0.4000 MiB/row (COMPUTED, not measured" in note and rows == int((2400 - 1024) / 0.4) // 64 * 64
    peers(b, p1=(2400.0, 0.0, 50.0, 0.2), p2=(8000.0, 0.0, 0.0, 0.0))     # peer1 measured its line: it replaces the seed ON THAT CARD
    rows2, note2, binding2 = pv.cap_rows(8192, 64)
    assert binding2 == "peer1" and "measured price 50 + 0.2000 MiB/row" in note2 and "seed price" not in note2 and rows2 > rows
    assert rows2 == int((2400 - 1024 - 50) / 0.2) // 64 * 64
    # the other direction (the v3 run's red line, a test-world fault): a card that still has NO line is priced by the seed and may be the binding one even
    # though its neighbour measured -- the note names the price the binding card was priced by
    peers(b, p1=(2400.0, 0.0, 50.0, 0.2), p2=(3400.0, 0.0, 0.0, 0.0))
    rows3, note3, binding3 = pv.cap_rows(8192, 64)
    assert binding3 == "peer2" and "seed price 0 + 0.4000 MiB/row (COMPUTED, not measured" in note3 and rows3 == int((3400 - 1024) / 0.4) // 64 * 64


def test_a_peer_that_published_nothing_is_not_priced_and_no_model_means_no_cap():
    b = board()
    pv.attach_host(b)
    assert pv.cap_rows(4096, 64) == (4096, "", None)                      # no free published
    peers(b, p1=(2000.0, 0.0, 0.0, 0.0))                                  # free known, nothing measured, no seed (patched to 0): nothing to price with
    assert pv.cap_rows(4096, 64) == (4096, "", None)


def test_a_chunk_is_never_refused_a_budget_under_one_pages_price_runs_one_page_and_says_so():
    b = board()
    peers(b, p1=(300.0, 0.0, 400.0, 0.5), p2=(2000.0, 0.0, 400.0, 0.5))   # free 300 < hard line 400: budget -100
    pv.attach_host(b)
    rows, note, binding = pv.cap_rows(4096, 64)
    assert (rows, binding) == (64, "peer1") and "BELOW ONE PAGE" in note and "HARD line" in note
    assert pv.cap_rows(512, 64)[0] == 64


# ----------------------------------------------------------------------------------------------------- chunk fit
@pytest.mark.usefixtures("plan_first")
def test_the_chunk_fit_takes_the_peer_width_names_the_card_and_each_switch_is_its_own(monkeypatch):
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [(t, 394.0 + 0.168 * t) for t in (64, 200, 900, 4000, 16384)])
    f = cf.ChunkFit(16384, 64)
    b = board()
    peers(b, p1=(1500.0, 0.0, 0.0, 0.9), p2=(1400.0, 0.0, 0.0, 0.9))
    pv.attach_host(b)
    rows, note = f._peer_cap(8192)
    assert rows == (1400 - 1024) / 0.9 // 64 * 64 and "peer2 binds" in note
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_VRAM_TRIM", "0")               # the trim switch does not switch the cap
    assert f._peer_cap(8192)[0] == rows
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_VRAM_FIT", "0")
    assert f._peer_cap(8192) == (8192, "")                                # the cap switch: the host-only width


def test_decide_calls_the_peer_cap_for_every_decision_before_the_floor_is_recorded():
    import inspect

    src = inspect.getsource(cf.ChunkFit.decide)
    i = src.index("self._peer_cap(")
    assert src.index("_drop_option") < i < src.index("if not pending:"), "the peer cap must come after the host-side width and before the decision is recorded"


def test_the_peer_executor_ledger_clock_and_host_runtime_are_wired():
    import inspect

    from flliper.srt import formhp_vram_ledger as vl

    assert "_pv.note_ledger(self.card, free_peak)" in inspect.getsource(vl.CardLedger._evaluate)
    assert "_pv.round_start()" in inspect.getsource(PC.PeerColdExecutor.idle_tick)
    assert "_pv.attach_peer(share, self.card, self.device)" in inspect.getsource(PC.PeerColdExecutor.__init__)
    assert "_pv.prefill_begin()" in inspect.getsource(PC.PeerPrefillClock.begin) and "_pv.prefill_end(" in inspect.getsource(PC.PeerPrefillClock.end)
    assert "_pv.attach_host(share)" in inspect.getsource(PC.HostPeerCold.__init__)


# ----------------------------------------------------------------------------------------------------- FEATURE-EFFECT
def _lines(name):
    now = time.monotonic()
    fe._STATE["t0"] = now
    return [ln for ln in fe.tick(now + 61) if f" name={name} " in ln]


def _kv(line):
    return dict(t.partition("=")[::2] for t in line.split()[1:])


@pytest.mark.usefixtures("plan_first")
def test_effect_fit_ok_with_the_binding_card_price_source_and_the_line():
    b = board()
    peers(b, p1=(2400.0, 0.0, 120.0, 0.8), p2=(2000.0, 0.0, 120.0, 0.8))
    pv.attach_host(b)
    pv.cap_rows(8192, 64)
    pv.cap_rows(8192, 64)
    kv = _kv(_lines("peer-vram-fit")[0])
    assert kv["verdict"] == "OK" and kv["metric"] == "peer_min_free_mib" and kv["target"] == "400" and kv["bind_peer2"] == "2"
    assert kv["near_oom_delta"] == "0" and kv["model_priced"] == "0" and kv["one_page"] == "0" and kv["hard_fallback"] == "0"
    assert kv["a_p50_peer2"] == "120" and float(kv["b_p50_peer1"]) == pytest.approx(0.8)


@pytest.mark.usefixtures("plan_first")
def test_effect_fit_names_the_seed_and_the_first_measured_rounds_seed_over_measured_ratio_and_the_hard_fallback(monkeypatch):
    monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.4))
    b = board()
    peers(b, p1=(2400.0, 0.0, 0.0, 0.0), p2=(2400.0, 0.0, 0.0, 0.0))
    pv.attach_host(b)
    pv.cap_rows(8192, 64)                                                  # both priced by the seed
    peers(b, p1=(2400.0, 0.0, 50.0, 0.2), p2=(500.0, 100.0, 50.0, 0.2))   # peer1 measured (seed / measured = 0.4 / 0.2 = 2), peer2 needs the hard fallback
    pv.cap_rows(8192, 64)
    kv = _kv(_lines("peer-vram-fit")[0])
    assert kv["model_priced"] == "2" and kv["hard_fallback"] == "1" and float(kv["seed_over_measured_peer1"]) == pytest.approx(2.0)


def test_effect_fit_harm_on_a_near_oom_impl_gap_under_the_hard_line_and_no_effect_without_a_peer():
    b = board()
    peers(b, p1=(2400.0, 0.0, 0.0, 0.5), p2=(2000.0, 0.0, 0.0, 0.5))
    pv.attach_host(b)
    b.stats[1, PC.ST_PV_NEAR] = 3
    b.stats[1, PC.ST_PV_LASTMIN] = 3
    pv.cap_rows(8192, 64)
    kv = _kv(_lines("peer-vram-fit")[0])
    assert kv["verdict"] == "HARM" and kv["near_oom_delta"] == "3"
    fe.reset_for_tests()
    b2 = board()
    peers(b2, p1=(350.0, 0.0, 0.0, 0.5), p2=(2000.0, 0.0, 0.0, 0.5))
    pv.attach_host(b2)
    pv.cap_rows(8192, 64)
    assert _kv(_lines("peer-vram-fit")[0])["verdict"] == "IMPL_GAP"
    fe.reset_for_tests()
    pv.attach_host(board())
    pv.cap_rows(4096, 64)
    assert _lines("peer-vram-fit") == []                                  # no peer published: no data, no line


def test_effect_trim_reports_count_ms_and_returned_mib_and_flags_a_slow_trim():
    b = board()
    peers(b, p1=(2000.0, 0.0, 0.0, 0.5), p2=(2000.0, 0.0, 0.0, 0.5))
    b.stats[1, PC.ST_PV_TRIMS], b.stats[1, PC.ST_PV_TRIMMIB], b.stats[1, PC.ST_PV_TRIMMS] = 2, 4200, 12.5
    pv.attach_host(b)
    pv.cap_rows(8192, 64)
    kv = _kv(_lines("peer-vram-trim")[0])
    assert kv["verdict"] == "OK" and kv["trims"] == "2" and kv["returned_mib"] == "4200" and float(kv["trim_ms_max"]) == pytest.approx(12.5)
    fe.reset_for_tests()
    b.stats[1, PC.ST_PV_TRIMS], b.stats[1, PC.ST_PV_TRIMMS] = 3, 180.0
    pv.cap_rows(8192, 64)
    assert _kv(_lines("peer-vram-trim")[0])["verdict"] == "IMPL_GAP"


def test_a_decision_without_a_board_or_with_every_peer_measured_never_asks_the_model_price(monkeypatch):
    """v3.1 (31 foreign kv_elastic tests failed in the 21-file run): ``cap_rows`` asked ``model_price`` on EVERY decision, and that lookup imports
    ``formhp_plan`` -> ``formhp_control``; the first decision under a torch-stubbed CHUNK-FIT test bound the stub into ``formhp_control.torch`` for the
    process. The seed is read only for a card without a line of its own (or once, for the ratio of the first measured line)."""
    import sys

    asked = []
    monkeypatch.setattr(pv, "model_price", lambda: (asked.append(1), (0.0, 0.4))[1])
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_plan", raising=False)
    pv.detach_host()
    assert pv.cap_rows(4096, 64) == (4096, "", None) and not asked and "flliper.srt.formhp_plan" not in sys.modules      # no board: nothing priced, nothing imported
    b = board()
    peers(b, p1=(2400.0, 0.0, 50.0, 0.2), p2=(8000.0, 0.0, 40.0, 0.3))
    pv.attach_host(b)
    pv.cap_rows(8192, 64)
    assert len(asked) == 1                                    # once, for the seed / measured ratio of the first measured lines (effect line) -- not per card
    pv.cap_rows(8192, 64)
    assert len(asked) == 1, "the ratios are known: no further decision asks the model price"


# ----------------------------------------------------------------------------------------------------- the module's log lines format (230ao3: TypeError)
def _logger_format_defects(path):
    """Every ``logger.<level>("... %x ...", args...)`` call of ``path`` whose literal format has a different number of %-placeholders than arguments.
    ``logging`` swallows a formatting TypeError at emit time (the line is lost, stderr gets a traceback), so only ``LogRecord.getMessage()`` or this
    count finds it before a boot does."""
    import ast
    import re

    def lit(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            a, b = lit(n.left), lit(n.right)
            return None if a is None or b is None else a + b
        if isinstance(n, ast.JoinedStr):
            return None
        return None

    bad = []
    for n in ast.walk(ast.parse(open(path).read())):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "logger"
                and n.func.attr in ("debug", "info", "warning", "error", "exception", "critical") and n.args):
            fmt = lit(n.args[0])
            if fmt is None or any(isinstance(a, ast.Starred) for a in n.args[1:]):
                continue
            want = len(re.findall(r"%[-+ #0-9.]*[a-zA-Z]", fmt.replace("%%", "")))      # "%%" is a literal percent sign, not a placeholder
            if want != len(n.args) - 1:
                bad.append((n.lineno, want, len(n.args) - 1))
    return bad


def test_every_literal_log_format_of_the_peer_vram_files_has_as_many_placeholders_as_arguments():
    import flliper.srt.formhp_peer_vram as m

    assert _logger_format_defects(m.__file__) == []
    assert _logger_format_defects(cf.__file__) == []


def test_the_price_line_formats_with_real_arguments(caplog):
    """230ao3 log lines 7543 / 7571 / 19405 / 29418: 'TypeError: not all arguments converted during string formatting' -- 13 arguments for 12
    placeholders; the line was lost. Here every PEERVRAM record of an 8-round fit is formatted the way a handler does it."""
    import logging

    with caplog.at_level(logging.INFO, logger=pv.logger.name):
        rounds(None, lambda rows: 100.0 + 0.5 * rows, [100, 200, 300, 400, 500, 600, 700, 800])
    recs = [r for r in caplog.records if "price line" in r.msg]
    assert recs, "the 8th round must say the price line"
    for r in recs:
        msg = r.getMessage()                                             # raises TypeError on a placeholder / argument mismatch
        assert "a=" in msg and "a_max=" in msg and "b=0.50" in msg and "over 8 prefill rounds" in msg, msg
