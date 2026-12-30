# SPDX-License-Identifier: Apache-2.0
"""formhp-dcgate-1109: DEVCOLLECT runs only where it saves host time -- one way per prefill pass, chosen by the pass's width.

7xb2 ran the device collect on EVERY prefill pass (``is_prefill_window``: rows > max_decode_rows). The measured break-even (devtools/dcgate_breakeven.py,
PREFILLCLOCK collect_ms of the 7w5 boots against the 7xa / 7xb2 boots) is 641 rows: below it the ready-order host collect of 7w5 costs as much or less
than the ~50 ms the device collect's queueing costs per pass. ``FormhpExchangeV2._dc_pass_route`` decides ONCE per round; ``FLLIPER_FORMHP_SE5_DEVCOLLECT``
stays on by default.

Safety (the 7xa crash hung on wave prefill + DEVCOLLECT, xwincredit): a pass must never be half device, half host -- the slot credit identifies a window by
(round, layer, chunk), the round's links end in ``devcollect_round_end``. Pinned on the harness of test_formhp_xwin_credit_1109 (four seats, one slow; the CPU build of the stream ops, the chain runs on the calling thread -- the deferred card model lands what the slot holds at QUEUE time,
so it cannot check sums or headers, and the queued-only hazard itself is pinned by test_formhp_xwin_credit_1109): alternating widths round after round, every pass one way, no seat sees another header, totals exact, credits out, no link left over; the
mutants "the way flips between two chunks of one pass" / "the way follows the chunk's own rows" are caught. Plus: the threshold is read once per pass, 0 =
no gate, DEVCOLLECT=0 books no pass, the default is 641, FEATURE-EFFECT se5-dcgate, and the PREFILLCLOCK appendix names its field ``dc_issue_ms``."""

from __future__ import annotations

import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from test_formhp_xwin_credit_1109 import (  # noqa: E402,F401  (fixtures: the module-scoped CPU lib, the CPU switch, the card model)
    H, LAYER, PEERS, SLOW, _allow_cpu, _cpu_lib, _req, _world,
)

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_dcgate_effect as E  # noqa: E402
from flliper.srt import formhp_se5_effect as SE  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as FX  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2, plan_chunks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MIN_ROWS = 16          # the test threshold: a pass of 8 rows (one chunk) is narrow, 24 rows (three chunks of 8) is wide
NARROW, WIDE = 8, 24


@pytest.fixture(autouse=True)
def _threshold(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", str(MIN_ROWS))


class PassSeats:
    """Four peer threads over a list of passes [(round, n_chunks)]: each reads request k of its pass and answers with its partial; the SLOW seat lags."""

    def __init__(self, exs, passes, lag=0.02):
        self.errors = []
        self.ths = [threading.Thread(target=self._run, args=(exs[p], p, passes, lag if p == SLOW else 0.0), daemon=True) for p in PEERS]
        for t in self.ths:
            t.start()

    def _run(self, ex, p, passes, lag):
        import time

        try:
            for rnd, n in passes:
                for k in range(n):
                    if lag:
                        time.sleep(lag)
                    ex.await_request(rnd, LAYER, k, deadline_s=8.0)
                    ex.send_partial(torch.full((8, H), float(p)), rnd, LAYER, k, n, deadline_s=8.0)
        except BaseException as exc:  # noqa: BLE001
            self.errors.append((p, type(exc).__name__, str(exc)[:160]))

    def join(self, t=12.0):
        for th in self.ths:
            th.join(t)
        return self.errors


def _run_pass(host, geo, rnd, rows):
    """One prefill pass (one window) as the blocking path drives it: put k < depth, collect k, put k + depth. Returns (plan, total)."""
    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    n = plan.n_chunks
    total = torch.zeros(rows, H)
    h, ids, w = _req()
    for k in range(min(geo.buffer_depth, n)):
        for p in PEERS:
            host.place_request_chunk(p, h, ids, w, rnd, LAYER, k, n, deadline_s=8.0)
    for k in range(n):
        host.collect_chunk(rnd, LAYER, k, plan, total, deadline_s=8.0)
        if k + geo.buffer_depth < n:
            for p in PEERS:
                host.place_request_chunk(p, h, ids, w, rnd, LAYER, k + geo.buffer_depth, n, deadline_s=8.0)
    return plan, total


def _one_way(host, plan):
    """The pass's links as queued BEFORE its end: every chunk x seat (device) or none (host)."""
    return len(host._dc()["links"]) in (0, plan.n_chunks * len(PEERS))


WIDTHS = [NARROW, WIDE, NARROW, WIDE, WIDE, NARROW, NARROW, WIDE]


@pytest.mark.parametrize("depth", [2, 4])
def test_alternating_widths_every_pass_takes_one_way_and_no_slot_or_credit_state_mixes(depth):
    geo, exs = _world(depth=depth)
    host = exs[0]
    seats = PassSeats(exs, [(r, plan_chunks(w, 8).n_chunks) for r, w in enumerate(WIDTHS)])
    n_dev = n_host = 0
    host_chunks = 0
    for rnd, rows in enumerate(WIDTHS):
        plan, total = _run_pass(host, geo, rnd, rows)
        dev = rows >= MIN_ROWS
        assert _one_way(host, plan), f"round {rnd}: a pass half device, half host ({len(host._dc()['links'])} links of {plan.n_chunks * len(PEERS)})"
        assert len(host._dc()["links"]) == (plan.n_chunks * len(PEERS) if dev else 0)
        assert host.dcgate_take_pass() == (rows, dev) and host.dcgate_take_pass() is None   # booked once per pass
        line = host.devcollect_round_end()
        if dev:
            n_dev += 1
            assert line is not None and line.startswith(f"FORMHP-SE5-DEVCOLLECT round={rnd} chunks={plan.n_chunks} links={plan.n_chunks * len(PEERS)} ")
        else:
            n_host += 1
            host_chunks += plan.n_chunks
            assert line is None   # a narrow pass is no fallback: nothing named, nothing counted
        assert host._dc()["links"] == []
        assert torch.equal(total, torch.full((rows, H), 10.0)), f"round {rnd}: the sum of the four seats is wrong"
        last = plan.n_chunks - 1
        use = host._use(rnd, LAYER, last)
        for p in PEERS:   # the credit of the pass's last chunk is out, whichever way collected it
            assert exs[p]._read_u32(geo.peer_part_consumed_flag(last % geo.buffer_depth)) == use
        assert host.dc_slot_pending(PEERS, rnd, LAYER, last) == []
    assert seats.join() == [], "a seat saw another header than the one it awaited"
    st = host._dc()
    assert st["gate_passes"] == {"device": n_dev, "host": n_host}
    assert st["fallback_chunks"] == 0
    assert host.stats.get("ready_collects", 0) == host_chunks   # the narrow passes took the ready-order host collect of 7w5, chunk for chunk
    assert st["chunks"] == sum(plan_chunks(w, 8).n_chunks for w in WIDTHS if w >= MIN_ROWS)


def _flip_each_chunk(self, round_no, rows):
    """MUTANT: the way flips on every call (every chunk): device, host, device ..."""
    self._mut = getattr(self, "_mut", 0) + 1
    return self._mut % 2 == 1


def _follow_the_chunk_rows(self, round_no, rows):
    """MUTANT: the way follows the rows of what is left of the pass instead of the pass (the call carries the pass's rows; each call takes 8 off)."""
    self._mut = getattr(self, "_mut", 0) + 1
    return int(rows) - 8 * (self._mut - 1) >= MIN_ROWS


@pytest.mark.parametrize("mutant", [None, "flip", "rows"], ids=["pass-fixed", "mutant-way-flips-between-chunks", "mutant-way-follows-the-chunk-rows"])
def test_a_way_changed_in_the_middle_of_a_pass_is_caught(monkeypatch, mutant):
    if mutant == "flip":
        monkeypatch.setattr(FormhpExchangeV2, "_dc_pass_route", _flip_each_chunk)
    elif mutant == "rows":
        monkeypatch.setattr(FormhpExchangeV2, "_dc_pass_route", _follow_the_chunk_rows)
    geo, exs = _world(depth=4)
    host = exs[0]
    seats = PassSeats(exs, [(0, 3)])
    plan, total = _run_pass(host, geo, 0, WIDE)
    mixed = not _one_way(host, plan)
    host.devcollect_round_end()
    seats.join()
    if mutant:
        assert mixed, "the mutant must be seen: part of the pass queued on the seat chains, part collected at the host"
    else:
        assert not mixed and len(host._dc()["links"]) == 0
        assert host._dc()["gate_passes"] == {"device": 1, "host": 0}


def test_the_threshold_is_read_once_per_pass(monkeypatch):
    geo, exs = _world()
    host = exs[0]
    assert host._dc_pass_route(0, WIDE) is True
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", "100")      # changed between two chunks of the same pass: the pass keeps its way
    assert host._dc_pass_route(0, WIDE) is True
    assert host._dc_pass_route(1, WIDE) is False                              # the next pass takes the new threshold
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", "16")
    assert host._dc_pass_route(1, WIDE) is False                              # ... and keeps it
    assert host._dc_pass_route(1, NARROW) is False and host._dc_pass_route(2, NARROW) is False
    assert host._dc_pass_route(1, 200) is True                                # a reused round number with ANOTHER width is another pass, decided afresh
    assert host._dc()["gate_passes"] == {"device": 2, "host": 3}


@pytest.mark.parametrize("value,rows,want", [("0", 1, True), ("-5", 1, True), ("641", 640, False), ("641", 641, True), ("641", 8000, True)])
def test_threshold_edges_zero_means_no_gate(monkeypatch, value, rows, want):
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", value)
    geo, exs = _world()
    assert exs[0]._dc_pass_route(7, rows) is want


def test_the_default_threshold_is_the_measured_break_even(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", raising=False)
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS.get() == 641 == FX.DC_MIN_ROWS_DEFAULT == FX._env_int("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", 0)
    assert envs.FLLIPER_FORMHP_SE5_DEVCOLLECT.get() is True      # DEVCOLLECT itself stays ON by default: only its field of use is set


def test_devcollect_switched_off_books_no_pass(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "0")
    geo, exs = _world()
    host = exs[0]
    seats = PassSeats(exs, [(0, 3)])
    plan, total = _run_pass(host, geo, 0, WIDE)
    assert seats.join() == [] and torch.equal(total, torch.full((WIDE, H), 10.0))
    assert host.dcgate_take_pass() is None and "gate_passes" not in host._dc()   # the gate is only asked once DEVCOLLECT could run


def test_decode_window_is_never_gated():
    geo, exs = _world()
    host = exs[0]
    assert exs[1].geometry.max_decode_rows == 4
    assert host.dcgate_take_pass() is None
    assert host._dc().get("gate") is None


# ---------------------------------------------------------------------------------------------------------------------------- FEATURE-EFFECT se5-dcgate
@pytest.fixture
def _fe(monkeypatch):
    fe._FEATURES.pop(E.NAME, None)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_EFFECT", "1")
    yield
    fe._FEATURES.pop(E.NAME, None)


def test_effect_books_passes_per_way_ms_per_way_and_the_saved_ms(_fe):
    # a device pass of 2000 rows, collect 50 ms + 5 ms end wait: the host collect's prior of that class (212.2) minus 55
    assert E.note_pass(2000, True, 50.0, 5.0) == pytest.approx(212.2 - 55.0)
    # a host pass of 100 rows, collect 30 ms: the device collect's prior of that class (50.1) minus 30
    assert E.note_pass(100, False, 30.0) == pytest.approx(50.1 - 30.0)
    f = fe._FEATURES[E.NAME]
    verdict, why, extra = E._verdict(f, 60.0)
    assert verdict == "OK"
    assert "passes_dev=1 passes_host=1" in extra and "saved_ms_sum=177.3" in extra and "saved_ms_dev=157.2" in extra and "saved_ms_host=20.1" in extra
    assert "dev_ms_p50=55.0" in extra and "host_ms_p50=30.0" in extra and "min_rows=16" in extra
    line = fe.line_for(f, 60.0)
    assert line.startswith("FEATURE-EFFECT name=se5-dcgate ") and "metric=saved_ms_per_pass" in line and "verdict=OK" in line


def test_effect_says_harm_when_the_chosen_way_cost_more_than_the_other_ways_prior(_fe):
    E.note_pass(700, True, 120.0, 30.0)      # a device pass of 700 rows at 150 ms where the host collect's prior is 53.7
    verdict, why, extra = E._verdict(fe._FEATURES[E.NAME], 60.0)
    assert verdict == "HARM" and "cost_96_ms_more" in why


def test_effect_priors_cover_every_width_and_the_switch(_fe, monkeypatch):
    assert E.prior_ms(E.PRIOR_HOST_MS, 1) == 44.5 and E.prior_ms(E.PRIOR_HOST_MS, 641) == 53.7 and E.prior_ms(E.PRIOR_HOST_MS, 10 ** 6) == 581.6
    assert E.prior_ms(E.PRIOR_DEV_MS, 64) == 49.0 and E.prior_ms(E.PRIOR_DEV_MS, 65) == 50.1
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_EFFECT", "0")
    assert E.note_pass(2000, True, 50.0) is None and E.NAME not in fe._FEATURES


# ---------------------------------------------------------------------------------------------------------------------------- the doubled log field
ROUND_LINE = ("FORMHP-SE5-DEVCOLLECT round=319 chunks=48 links=192 modes=memop:192 issue_ms=48.1 end_wait_ms=0.2 hdr_unchecked=0 fallback_chunks=0 "
              "fallback_total=0 selftest=ok pendfree_held_max_mib=58.4 per_row=0.456 pf_tickets=48 pf_polls=48")


def test_the_prefillclock_appendix_names_its_field_dc_issue_ms():
    seg = SE.prefillclock_segment(ROUND_LINE)
    assert seg.startswith("devcollect=chunks=48,links=192,modes=memop:192,dc_issue_ms=48.1,end_wait_ms=0.2,")
    assert seg.endswith("pf_tickets=48,pf_polls=48") and ",issue_ms=" not in seg and " " not in seg
    assert SE.parse_round_line(ROUND_LINE) == (48, 0)      # the standalone round line keeps ``issue_ms=`` (its consumers read it by that name)


def test_a_last_match_reader_gets_the_cold_issue_not_the_device_collects():
    """What pfk_analysis.py did (KV.findall, a dict: the LAST match wins): with the head's ``issue_ms=4.4`` and the appendix the old way it read 48.1."""
    import re

    kv = re.compile(r"(\w+)=(-?[\d.]+)")
    head = "FORMHP-PREFILLCLOCK rank=0 round=319 tokens=128 wall_ms=320.0 collect_ms=46.4 issue_ms=4.4 assign_ms=0.1 windows=48"
    old = head + " " + "devcollect=" + ROUND_LINE.split(" ", 2)[2].replace(" ", ",")
    new = head + " " + SE.prefillclock_segment(ROUND_LINE)
    assert {k: float(v) for k, v in kv.findall(old)}["issue_ms"] == 48.1       # the defect
    got = {k: float(v) for k, v in kv.findall(new)}
    assert got["issue_ms"] == 4.4 and got["dc_issue_ms"] == 48.1               # the fix: both readable, none overwritten
