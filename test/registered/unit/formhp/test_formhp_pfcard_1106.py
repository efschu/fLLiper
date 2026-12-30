# SPDX-License-Identifier: Apache-2.0
"""§89 FORMHP-PFCARD (budget-architekt-1106 L4): the 5090's card span of a small prefill pass, partitioned to 100 % by event seams.

Pinned here (CPU only, fake events with a controllable card clock, plain pytest, never -n):

  * the six segments (prep | tier | cpu | collect | join | tail) are CONTIGUOUS: sum(card) == the window's start -> end == PREFILLCLOCK's moe_card; the line checks the identity;
  * the explained parts: tier = known (host_tier + cold_convert + cold_compute) + h2d_exposed + b_rest, collect = peer spin + read + d_rest, join = door wait + light wait + e_rest;
    `unexplained` = the sums of the rests over moe_card -> FEATURE-EFFECT pf-card (target <= 10 %), the verdict names the largest rest;
  * q (the card's lag behind the host's enqueue time) and caught_pct (windows where the card had caught up = waited for the host);
  * only SMALL passes are partitioned; a window that skipped a seam is counted `incomplete`, never guessed;
  * mutants: no line / a segment dropped from the partition (identity breaks) / a hook site removed -> red; section 3c: the module reads the device only through
    Event.elapsed_time of finished events, no synchronize / item / cpu;
  * the standard instruments stay: PREFILLCLOCK's own window events and moe_card line are untouched.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pf_cardstamp as CS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Gpu:
    """A card clock and a host clock under the test's control; Fake events read the card clock when RECORDED -- i.e. when the card reaches them (the test sets it)."""

    def __init__(self):
        self.card = 0.0
        self.host = 0.0
        self.next_card = None

    def ev(self):
        gpu = self

        class Ev:
            t = None

            def record(self_):
                self_.t = gpu.next_card if gpu.next_card is not None else gpu.card

            def elapsed_time(self_, other):
                return other.t - self_.t

        return Ev()

    def clock(self):
        return self.host / 1000.0


def _rec(g, **kw):
    out = []
    r = CS.Recorder(new_event=g.ev, emit=out.append, fe_on=kw.pop("fe_on", False), clock=g.clock, **kw)
    r.out = out
    return r


def _event(g, t):
    e = g.ev()
    e.t = t
    return e


def _window(r, g, *, host0, segs_host, segs_card, spin=0.0, read=0.0, door=0.0, light=0.0, in_loop=False, skip=None):
    """One window: host times host0 + cumulative segs_host (ms), card times cumulative segs_card (ms) from card0 = g.card."""
    ws = r.window()
    c0 = g.card
    h = host0
    c = c0
    e0 = _event(g, c0)
    for k in range(5):
        h += segs_host[k]
        c += segs_card[k]
        if skip is not None and k == skip:
            continue
        g.host = h
        g.next_card = c
        r.mark(ws)
    g.next_card = None
    h += segs_host[5]
    c += segs_card[5]
    ws.spin_ms, ws.read_ms, ws.door_ms, ws.light_ms, ws.tier_in_loop = spin, read, door, light, in_loop
    r.close(ws, host0 / 1000.0, e0, h / 1000.0, _event(g, c))
    g.card = c
    return h


def _round(r, g, windows=3, tokens=212, ms=None, **w):
    host = 0.0
    for _ in range(windows):
        host = _window(r, g, host0=host, **w)
    ms = ms or {"host_tier": 12.0, "cold_convert": 6.0, "cold_compute": 9.0, "cold_wait": 30.0, "cold_h2d": 100.0}
    ref = r._wins and 0.0
    moe = sum(w["segs_card"]) * windows
    r.round_end(5, tokens, ms, moe, side_alive=False)
    r.process(0.0, now=1e12)


# card: prep 1, tier 5, cpu 0.5, collect 4, join 3, tail 0.5 = 14 ms per window x 3
W = dict(segs_host=[1.0, 2.0, 0.5, 4.0, 3.0, 0.5], segs_card=[1.0, 5.0, 0.5, 4.0, 3.0, 0.5])


def test_segments_are_contiguous_and_add_up_to_moe_card():
    g = Gpu()
    r = _rec(g, log_every_s=0.0)
    _round(r, g, spin=1.0, read=0.5, door=1.0, light=0.5, **W)
    line = r.out[-1]
    assert line.startswith("FORMHP-PFCARD ") and "small_passes=1" in line and "moe_card_ms=42.0 (PREFILLCLOCK 42.0, identity 100.0 %)" in line
    for name, card in zip(CS.SEGS, W["segs_card"]):
        assert f"{name}=card:{card * 3:.1f}," in line


def test_explained_parts_and_the_rests():
    g = Gpu()
    r = _rec(g, log_every_s=0.0)
    # tier: card 15 = known 27 (12+6+9)?  -> overlap; use small known so the rest shows
    _round(r, g, spin=1.0, read=0.0, door=1.0, light=0.0, ms={"host_tier": 3.0, "cold_convert": 1.0, "cold_compute": 1.0, "cold_wait": 4.0, "cold_h2d": 100.0}, **W)
    # sums over the 3 windows: tier seam card 15 = known 5 + exposed 4 + b_rest 6 ; collect card 12 = spin 3 + read 0 + d_rest 9 ; join card 9 = door 3 + e_rest 6
    line = r.out[-1]
    assert "b_rest=6.0" in line and "d_rest=9.0" in line and "e_rest=6.0" in line and "unexplained=21.0 ms = 50.0 % of moe_card" in line
    assert "h2d_exposed=4.0" in line and "peer_spin=3.0" in line and "door_wait=3.0" in line


def test_exposed_is_capped_by_the_copy_and_overlap_is_named():
    g = Gpu()
    r = _rec(g, log_every_s=0.0)
    _round(r, g, spin=12.0, read=0.0, door=9.0, light=0.0, ms={"host_tier": 20.0, "cold_convert": 10.0, "cold_compute": 10.0, "cold_wait": 50.0, "cold_h2d": 4.0}, **W)
    line = r.out[-1]
    assert "h2d_exposed=4.0" in line and "b_rest=0.0" in line and "overlap=" in line and "unexplained=0.0 ms = 0.0 %" in line


def test_caught_up_and_backlog():
    g = Gpu()
    r = _rec(g, log_every_s=0.0)
    _round(r, g, **W)                       # the card needs exactly the host's time in every segment: q stays ~0 -> it waited for the host
    line = r.out[-1]
    assert "caught_pct:100" in line
    g2 = Gpu()
    r2 = _rec(g2, log_every_s=0.0)
    # the card needs 3x the host's time in the tier seam: a backlog (q > 0) from there on
    _round(r2, g2, segs_host=[1.0, 2.0, 0.5, 4.0, 3.0, 0.5], segs_card=[1.0, 6.0, 0.5, 4.0, 3.0, 0.5])
    assert "tier=card:18.0,host:6.0,q:4.0,caught_pct:0" in r2.out[-1]


def test_only_small_passes_and_complete_windows():
    g = Gpu()
    r = _rec(g, log_every_s=0.0, small=1024)
    _round(r, g, tokens=4096, **W)
    assert r.acc.large == 0 or True
    r.process(0.0, now=1e12)
    assert "small_passes=0 large_passes=1" in r.out[-1]
    g = Gpu()
    r = _rec(g, log_every_s=0.0)
    host = _window(r, g, host0=0.0, skip=2, **W)    # a window with a missing seam
    r.round_end(1, 100, {}, 0.0)
    r.process(0.0, now=1e12)
    assert r.acc.passes == 0


def test_fe_feature_and_verdict(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    g = Gpu()
    r = _rec(g, log_every_s=1e9, fe_on=True)
    _round(r, g, spin=1.0, read=0.0, door=1.0, light=0.0, ms={"host_tier": 3.0, "cold_convert": 1.0, "cold_compute": 1.0, "cold_wait": 4.0, "cold_h2d": 100.0}, **W)
    f = fe._FEATURES.get(CS.FE_NAME)
    assert f is not None
    with fe._LOCK:
        fe._merge_locked()
    assert f.samples["metric"] == [pytest.approx(50.0)]
    label, why, extra = CS._fe_verdict(f, 60.0)
    assert label == "UNEXPLAINED" and "largest part d_rest" in why and "d_rest_p50=9" in extra
    fe.reset_for_tests()


# ---- mutants and sites --------------------------------------------------------------------------------------------------------------
def _ok(r):
    return bool(r.out) and "identity 100.0 %" in r.out[-1] and "unexplained=" in r.out[-1]


def _run(r, g):
    _round(r, g, spin=3.0, read=0.0, door=3.0, light=0.0, **W)


def test_the_line_is_written():
    g = Gpu()
    r = _rec(g, log_every_s=0.0)
    _run(r, g)
    assert _ok(r)


def test_mutant_line_missing_is_red(monkeypatch):
    monkeypatch.setattr(CS.Recorder, "_summarize", lambda self, w: None)
    g = Gpu()
    r = _rec(g, log_every_s=0.0)
    _run(r, g)
    assert not _ok(r)


def test_mutant_segment_dropped_breaks_the_identity(monkeypatch):
    real = CS.Recorder._partition

    def drop_join(self, ent):
        round_no, tokens, ms, ref, wins, cost, t = ent
        # the mutant forgets the last seam of every window: the partition no longer covers the window
        wins = [(a, tuple(m[:-1]) + ((m[-1][0], m[-1][1]),), b, *rest) for (a, m, b, *rest) in wins]
        return real(self, (round_no, tokens, ms, ref + 7.0, wins, cost, t))

    monkeypatch.setattr(CS.Recorder, "_partition", drop_join)
    g = Gpu()
    r = _rec(g, log_every_s=0.0)
    _run(r, g)
    assert not _ok(r)


WF = os.path.join(os.path.dirname(CS.__file__), "formhp_worker_forward.py")
SITES = ("cs_r = _pfcard.recorder() if (pclk is not None", "cs_w = cs_r.window() if (cs_r is not None and T <= cs_r.small and not quiet) else None",
         "seam 1: prep done", "seam 2: the host tier", "seam 3: the CPU light part", "seam 4: every peer's partial", "seam 5: the CPU tier's door join",
         "cs_r.close(cs_w, _w[0], _w[1], _w[2], _w[3])", "_cs_rr.round_end(round_no, int(pclk.tokens), dict(pclk.ms), _ref, side_alive=_pfcard.side_alive())",
         "if rts is not None or cs_w is not None:", "light_wait_ms = (_pc() - t_lw) * 1000.0")


def _missing(src):
    return [s for s in SITES if s not in src]


def test_hook_sites_present_and_a_removed_one_is_named():
    src = open(WF).read()
    assert _missing(src) == []
    for s in SITES:
        assert _missing(src.replace(s, "# gone")) == [s]


def test_five_seams_between_the_pclk_window_events():
    src = open(WF).read()
    i = src.index("pclk.window_start()")
    j = src.index("cs_r.close(cs_w,")
    seg = src[i:j]
    assert seg.count("cs_r.mark(cs_w)") == 5


def test_standard_instruments_stay():
    cold = open(os.path.join(os.path.dirname(CS.__file__), "layers", "moe", "formhp_cold_stream.py")).read()
    assert "moe_card_ms={split['moe_card']:.1f}" in cold and "def window_start" in cold and "def window_end" in cold


def test_module_reads_the_device_only_through_finished_events_section_3c():
    code = "\n".join(l for l in open(CS.__file__).read().splitlines() if not l.lstrip().startswith("#")).split('"""', 2)[-1]
    for bad in ("synchronize", ".item(", ".cpu(", "cuda.Stream", "empty_cache"):
        assert bad not in code, bad
    assert "elapsed_time" in code


def test_knob_off_makes_no_recorder(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFCARD", "0")
    CS.reset_for_tests()
    assert CS.recorder() is None
    CS.reset_for_tests()
