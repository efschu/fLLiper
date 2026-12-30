"""formhp-tuisignal-1109: zwei Werte fuer das Server-TUI, fuer die es im Log keine Quelle gab:

(1) V100-Peers: ``FORMHP-CARDLOAD card=peer3|peer4 ... busy_pct=..`` aus der RoundClock des Peers (formhp_peer_roundclock.RoundClock, stdlib only; der
    Peer laeuft mit ``python -I`` und importiert nie flliper). Format wie ``formhp_cardload.format_line``; ein Takt pro Fenster (256 Runden), keine neue
    Uhr pro Runde.
(2) FORMHP-TIER-HITS (formhp_tier_hits.py): die Decode-Lookups je Tier, eine Zeile je 64 gedrainte Runden, aus dem ``tier_lookups`` des Cascade-
    Executors (kein Geraetezugriff, kein Sync), getickt vom Drain des Heat-Observers.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import os
os.environ.setdefault("FLLIPER_FORMHP_CENTRAL_PLACE", "0")   # formhp-central-1118: these pin the OLD planners (the bisect path)
import re

import numpy as np
import pytest

from flliper.srt import formhp_tier_hits as TH

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
PY = os.path.join(ROOT, "python", "flliper")
MOE = os.path.join(PY, "srt", "layers", "moe")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load_rc():
    spec = importlib.util.spec_from_file_location("rc_standalone", os.path.join(MOE, "formhp_peer_roundclock.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load_rc()
TUI_RX = re.compile(r"FORMHP-CARDLOAD card=(\w+) .*? busy_pct=(\d+) spin_pct=(\d+)")      # as a terminal display reads the line


# ----------------------------------------------------------------------------------------------------------------------------------
# (1) V100 peers: FORMHP-CARDLOAD from the RoundClock
# ----------------------------------------------------------------------------------------------------------------------------------
def _trace(layers=4, wait=2000, idle0=1000, comp=3000, put=300):
    """A complete ordered [L, 8] trace (ns): per layer WAIT_ENTER < WAIT_OK < COPY_END < STORE_ENTER < REQ_STORED."""
    t, now = [], 10_000
    for l in range(layers):
        we = now
        wo = we + (idle0 if l == 0 else wait)
        ce = wo + 100
        se = ce + comp
        rs = se + put
        row = [0] * 8
        row[RC.WAIT_ENTER], row[RC.WAIT_OK], row[RC.COPY_END], row[RC.STORE_ENTER], row[RC.REQ_STORED] = we, wo, ce, se, rs
        t.append(row)
        now = rs + 10
    return t


def _clock_with(card, every=8, wall_per_round_s=0.040, replay_ms=37.0, rounds=None):
    out, t = [], [0.0]
    rc = RC.RoundClock(rank=3, seat=2, kind="v100-sxm2-16gb", every=every, layers=4, emit=out.append, clock=lambda: t[0])
    rc.cardload_card = card
    n = every if rounds is None else rounds
    for i in range(n):
        t[0] += wall_per_round_s
        rc.note_round(24, replay_ms)
        if i % 2 == 0:
            rc.note_trace(_trace(), 4)
    return rc, out


def test_cardload_line_for_a_v100_peer_has_the_tui_format_and_the_measured_busy_share():
    rc, out = _clock_with("peer3")
    cl = [l for l in out if l.startswith("FORMHP-CARDLOAD ")]
    assert len(cl) == 1 and len(out) == 3                      # ROUNDCLOCK + FEATURE-EFFECT + exactly one CARDLOAD per window
    m = TUI_RX.search(cl[0])
    assert m and m.group(1) == "peer3"
    # compute 4 x 3000 ns = 0.012 ms ... the fixture's trace is tiny: build the expectation from the same numbers instead
    comp_ms, put_ms = 4 * 3000 / 1e6, 4 * 300 / 1e6
    period = 40.0                                              # wall per round 40 ms, replay 37 ms -> 7.5 % outside
    busy = 100.0 * (comp_ms + put_ms) / period
    assert int(m.group(2)) == round(busy) and int(m.group(3)) == round(100 - busy - 100 * 3.0 / 40.0)
    kv = dict(re.findall(r"(\w+)=(\S+)", cl[0].split(" (")[0]))
    assert kv["card"] == "peer3" and kv["rank"] == "3" and float(kv["period_ms"]) == pytest.approx(40.0, abs=0.01)
    assert float(kv["outside_ms"]) == pytest.approx(3.0, abs=0.01) and float(kv["outside_pct"]) == pytest.approx(7.5, abs=0.5)


def test_cardload_key_order_equals_the_hosts_line_and_pct_sum_is_100():
    from flliper.srt.formhp_cardload import format_line

    host = format_line("peer1", 1, {"period_ms": 40.0, "busy_pct": 30.0, "spin_pct": 60.0, "outside_pct": 10.0, "compute_ms": 10.0, "xfer_ms": 2.0,
                                    "spin_ms": 24.0, "outside_ms": 4.0}, legend=False)
    mine = RC.cardload_line("peer1", 1, 100, 4000.0, 36.0, 10.0, 2.0)
    keys = lambda s: [k for k, _ in re.findall(r"(\w+)=(\S+)", s.split(" (")[0])]  # noqa: E731
    assert keys(mine) == keys(host)
    v = dict(re.findall(r"(\w+)=(\S+)", mine.split(" (")[0]))
    assert abs(float(v["busy_pct"]) + float(v["spin_pct"]) + float(v["outside_pct"]) - 100.0) <= 1.5      # rounding of three integers


def test_cardload_period_after_a_pause_falls_back_to_the_replay_p50():
    # 256 rounds took 20 s (a decode pause inside the window): per round 78 ms > 4 x 15 ms -> the period is the replay, not the pause
    line = RC.cardload_line("peer4", 4, 256, 20000.0, 15.0, 6.0, 1.0)
    v = dict(re.findall(r"(\w+)=(\S+)", line.split(" (")[0]))
    assert float(v["period_ms"]) == 15.0 and float(v["outside_pct"]) == 0.0 and v["busy_pct"] == "47"
    # a clean window: per round 16 ms against replay 15 ms
    line = RC.cardload_line("peer4", 4, 256, 4096.0, 15.0, 6.0, 1.0)
    v = dict(re.findall(r"(\w+)=(\S+)", line.split(" (")[0]))
    assert float(v["period_ms"]) == 16.0 and v["busy_pct"] == "44"


def test_no_cardload_line_without_the_card_name_or_without_a_sampled_round():
    rc, out = _clock_with(None)
    assert not [l for l in out if l.startswith("FORMHP-CARDLOAD")] and len(out) == 2     # the 3080 path (own CARDLOAD) is unchanged
    out2, t = [], [0.0]
    rc = RC.RoundClock(rank=3, seat=2, kind="v", every=4, layers=4, emit=out2.append, clock=lambda: t[0])
    rc.cardload_card = "peer3"
    for _ in range(4):
        t[0] += 0.04
        rc.note_round(8, 37.0)                                  # no trace sample at all
    assert not [l for l in out2 if l.startswith("FORMHP-CARDLOAD")]


def test_v100_peer_names_its_card_and_stays_flliper_free():
    src = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
    assert 'self.rclk.cardload_card = "peer%d" % (self.seat + 1)' in src           # seat 2 -> peer3, seat 3 -> peer4 (formhp_placement.tier_name)
    from flliper.srt.formhp_placement import peer_tier, tier_name

    assert [tier_name(peer_tier(s)) for s in range(4)] == ["peer1", "peer2", "peer3", "peer4"] and [peer_tier(s) for s in range(4)] == [1, 2, 4, 5]
    tree = ast.parse(open(os.path.join(MOE, "formhp_peer_roundclock.py")).read())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert mods <= {"__future__", "collections", "os", "time", "typing"}, mods                     # stdlib only: the peer runs with python -I and imports no flliper


# ----------------------------------------------------------------------------------------------------------------------------------
# (2) FORMHP-TIER-HITS
# ----------------------------------------------------------------------------------------------------------------------------------
class FakeExec:
    def __init__(self):
        self.tier_lookups = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    def add(self, **kw):
        for k, v in kw.items():
            self.tier_lookups[{"host": 0, "peer1": 1, "peer2": 2, "cpu": 3, "peer3": 4, "peer4": 5}[k]] += v


def test_window_line_has_the_deltas_per_tier_and_the_real_round_count():
    ex, out = FakeExec(), []
    th = TH.TierHits(ex, every=64, emit=out.append)
    assert th.tick(100) is None                                  # the first call only takes the baseline (+ the ON line)
    assert out and out[0].startswith("FORMHP-TIER-HITS ON")
    ex.add(host=300, peer1=100, peer2=90, peer3=70, peer4=150)
    assert th.tick(150) is None                                  # 50 rounds: not yet
    ex.add(host=100, peer1=20, peer3=10, peer4=40, cpu=5)
    line = th.tick(170)                                          # 70 rounds since 100 (the drain is not every round: real numbers count)
    assert line and line in out
    kv = dict(re.findall(r"(\w+)=(\S+)", line.split(" (")[0]))
    assert (kv["rank"], kv["rounds"]) == ("0", "70")
    assert [int(kv[k]) for k in ("host", "peer1", "peer2", "cpu", "peer3", "peer4")] == [400, 120, 90, 5, 80, 190]
    assert int(kv["lookups"]) == 400 + 120 + 90 + 5 + 80 + 190
    # the next window starts from this snapshot (deltas, not cumulative)
    ex.add(host=7)
    line2 = th.tick(240)
    kv2 = dict(re.findall(r"(\w+)=(\S+)", line2.split(" (")[0]))
    assert kv2["host"] == "7" and kv2["lookups"] == "7" and kv2["peer4"] == "0" and kv2["rounds"] == "70"


def test_names_are_the_placement_names_for_the_five_cards():
    ex, out = FakeExec(), []
    th = TH.TierHits(ex, every=2, emit=out.append)
    th.tick(0)
    ex.add(host=1, peer1=2, peer2=3, cpu=4, peer3=5, peer4=6)
    line = th.tick(2)
    keys = [k for k, _ in re.findall(r"(\w+)=(\S+)", line.split(" (")[0])][3:]
    assert keys == ["host", "peer1", "peer2", "cpu", "peer3", "peer4"]
    assert "peer3 / peer4 = V100 a / b = tiers 4 / 5 = ranks 3 / 4" in line


def test_quiet_without_decode_lookups_and_restart_of_the_round_numbers():
    ex, out = FakeExec(), []
    th = TH.TierHits(ex, every=8, emit=out.append)
    th.tick(10)
    assert th.tick(30) is None and th.lines == 0                 # a window of prefill / idle: no lookups, no line
    ex.add(host=5)
    assert th.tick(40) is not None and th.lines == 1
    ex.add(host=5)
    assert th.tick(3) is None                                    # round numbers went back (restart): window restarts, no negative rounds
    ex.add(host=9)
    line = th.tick(12)
    assert "rounds=9 lookups=9" in line


def test_without_round_numbers_every_call_is_a_round_and_a_broken_executor_never_raises():
    ex, out = FakeExec(), []
    th = TH.TierHits(ex, every=4, emit=out.append)
    th.tick()
    for _ in range(3):
        ex.add(peer3=2)
        assert th.tick() is None
    ex.add(peer3=2)
    assert "peer3=8" in th.tick() and "rounds=4" in out[-1]
    th.executor = object()                                       # no tier_lookups
    assert th.tick() is None
    th.executor = types_boom()
    assert th.tick(100000) is None and th.skipped >= 1


def types_boom():
    class B:
        @property
        def tier_lookups(self):
            raise RuntimeError("boom")

    return B()


def test_switch_zero_is_off_and_env_is_registered(monkeypatch):
    from flliper.srt.environ import envs

    assert int(envs.FLLIPER_FORMHP_TIER_HITS.get()) == 64
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_HITS", "0")
    assert TH.make(FakeExec()) is None
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_HITS", "16")
    assert TH.make(FakeExec()).every == 16
    monkeypatch.delenv("FLLIPER_FORMHP_TIER_HITS")
    assert TH.make(FakeExec()).every == 64


def test_module_has_no_device_access_and_no_sync():
    src = open(os.path.join(PY, "srt", "formhp_tier_hits.py")).read()
    tree = ast.parse(src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert not mods & {"torch", "triton", "ctypes", "threading"}, mods
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"cuda", "synchronize", "cpu", "item", "numpy", "record_event", "wait_stream", "tolist"}, attrs


def test_the_observer_drain_ticks_it_after_observe_rows_and_a_cascade_less_executor_has_none(caplog):
    torch = pytest.importorskip("torch")
    from flliper.srt.formhp_construct import ExecutorObserver

    class Ex(FakeExec):
        tables = None

        def observe_rows(self, mn):
            self.add(host=int(mn.sum()))

    caplog.set_level(logging.INFO)
    obs = ExecutorObserver(Ex(), 8)
    assert obs.tier_hits is not None
    heat = torch.ones(3, 8)
    for r in range(0, 200, 3):                                   # a drain that comes every third round, like the RUN's lagging stats event
        obs.counts_all(heat, rnd=r)
    msgs = [r.getMessage() for r in caplog.records if "FORMHP-TIER-HITS" in r.getMessage()]
    assert msgs[0].startswith("FORMHP-TIER-HITS ON") and len(msgs) >= 3
    assert all(re.search(r"rounds=(6[3-9]|7\d) lookups=\d+ host=\d+", m) for m in msgs[1:]), msgs[1:3]
    # an executor without the cascade's counters: nothing attached, nothing logged
    class Plain:
        pass

    assert ExecutorObserver(Plain(), 8).tier_hits is None


def test_the_drain_call_is_one_branch_after_observe_rows():
    src = open(os.path.join(PY, "srt", "formhp_construct.py")).read()
    i = src.index("            observe_rows(mn)\n")      # (formhp-heatcum-1120: the round-clock advance of a multi-round take sits between the two)
    seg = src[i: i + 900]
    assert "th = self.tier_hits" in seg
    assert "th.tick(rnd)" in seg and seg.index("th.tick(rnd)") < seg.index("return")


def test_a2_an_executor_without_observe_rows_gets_no_recorder_and_one_off_line(caplog):
    pytest.importorskip("torch")
    from flliper.srt.formhp_construct import ExecutorObserver

    class SwapLike:                                  # SwapExecutor: has tier_lookups, no observe_rows
        tier_lookups = {0: 0, 1: 0}

    caplog.set_level(logging.INFO)
    obs = ExecutorObserver(SwapLike(), 8)
    assert obs.tier_hits is None
    off = [r.getMessage() for r in caplog.records if "FORMHP-TIER-HITS OFF by=no_observe_rows" in r.getMessage()]
    assert len(off) == 1 and "SwapLike" in off[0]


def test_a3_the_common_tick_returns_before_any_counting():
    ex, out = FakeExec(), []
    th = TH.TierHits(ex, every=64, emit=out.append)
    th.tick(100)
    calls = th._calls
    for r in range(101, 164):
        assert th.tick(r) is None
    assert th._calls == calls                         # 63 drained rounds inside the window: no counting, no snapshot
    ex.add(host=3)
    assert th.tick(164) is not None
    assert "scheduler thread" in open(os.path.join(PY, "srt", "formhp_tier_hits.py")).read()


def test_review_hint_v100_busy_is_the_p50_of_compute_plus_put():
    out, t = [], [0.0]
    rc = RC.RoundClock(rank=3, seat=2, kind="v", every=4, layers=4, emit=out.append, clock=lambda: t[0])
    rc.cardload_card = "peer3"
    # two sampled rounds with different splits but the same compute+put: p50(c)+p50(p) differs from p50(c+p)
    for i, (c, p) in enumerate(((1000, 9000), (9000, 1000), (1000, 1000), (1000, 1000))):
        t[0] += 0.01
        rc.note_round(8, 8.0)
        rc.note_terms({"wait": 0.0, "idle": 0.0, "compute": c / 1e3 * 0.4, "put": p / 1e3 * 0.4, "span": 8.0})
    cl = [l for l in out if l.startswith("FORMHP-CARDLOAD")]
    assert len(cl) == 1
    v = dict(re.findall(r"(\w+)=(\S+)", cl[0].split(" (")[0]))
    fe = [l for l in out if l.startswith("FEATURE-EFFECT name=peer-roundclock")][0]
    card_p50 = float(re.search(r" p50=(\S+)", fe).group(1))
    assert float(v["period_ms"]) > 0 and int(v["busy_pct"]) == round(100 * card_p50 / float(v["period_ms"]))
    assert card_p50 == pytest.approx(4.0, abs=0.01)                # p50 of the sums (4, 4, 0.8, 0.8) = 4; the sum of the two p50s would be 0.8
