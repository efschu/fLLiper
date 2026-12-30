# SPDX-License-Identifier: Apache-2.0
"""formhp-r4effect-1102 (review 63): (d) the FEATURE-EFFECT line ``name=r4_roomcopy_nanscale`` per 60-s window incl. the scheduler-thread
stall metric per site, (a) a staging SCALE-NONFINITE quarantines the expert so the swap planner skips it. CPU only, plain pytest."""
from __future__ import annotations

import logging
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_rcstop_race_1102 as q3  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_quarantine as fq  # noqa: E402
from flliper.srt import formhp_r4_effect as r4  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe.formhp_control import FormhpControlError  # noqa: E402

NAN = float("nan")


from flliper.srt import feature_effect as fe  # noqa: E402

EX = None   # the feeder needs no executor: the counters are fed at the event, the quarantine size comes from the registry


def _fields(line):
    """The framework's line as key -> value (values carry no spaces: ``why`` / ``cost`` use underscores)."""
    assert line.startswith("FEATURE-EFFECT ")
    out = {}
    for tok in line.split()[1:]:
        k_, _, v = tok.partition("=")
        out[k_] = v
    return out


def _close(add=61.0):
    """Close the framework's window ``add`` s after it opened; -> the R4 line's fields (None when no line)."""
    now = time.monotonic()
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + add) if " name=r4_roomcopy_nanscale " in ln]
    return _fields(lines[0]) if lines else None


def _open():
    fe._STATE["t0"] = time.monotonic()


# ------------------------------------------------------------------------------------------------ (d) the line
def test_the_line_is_the_frameworks_with_the_spec_fields_and_closes_only_after_the_window():
    r4.LEDGER.wait("land", 0.2)
    now = time.monotonic()
    fe._STATE["t0"] = now
    assert fe.tick(now + 59.0) == []
    lines = fe.tick(now + 61.0)
    f = _fields([ln for ln in lines if " name=r4_roomcopy_nanscale " in ln][0])
    assert [k for k in list(f) if k != "physics_src"][:12] == ["name", "active", "metric", "p50", "p90", "max", "n", "target", "physics", "cost", "verdict", "why"]  # final framework adds physics_src after physics (review 65)
    assert f["name"] == "r4_roomcopy_nanscale" and f["verdict"] == "OK" and f["target"] == "5.00"
    assert f["physics"] in ("unknown", "0.00"), f["physics"]   # no derived bound (final API: unknown; before review 65: 0.0)
    assert fe.tick(now + 62.0) == [] or all(" name=r4_roomcopy_nanscale " not in ln for ln in fe.tick(now + 62.0))


def test_the_line_carries_every_metric_the_review_names():
    for _ in range(3):
        r4.LEDGER.nonfinite(47, 9) if _ < 2 else r4.LEDGER.nonfinite(47, 10)
    for _ in range(3):
        r4.LEDGER.unadopted()
    for _ in range(5):
        r4.LEDGER.defer("land")
    r4.LEDGER.settled("land")
    fq.add(47, 9, "x")
    fq.add(47, 10, "y")
    _open()
    for s_, ms in (("land", 0.1), ("fill_free", 0.3), ("grow", 40.0), ("shrink", 12.0), ("kv_shrink", 8.0)):
        r4.LEDGER.wait(s_, ms)
    f = _close()
    assert f["scale_nonfinite"] == "3" and f["named"] == "47:9+47:10"
    assert (f["rows_unadopted"], f["quarantine"], f["edit_deferred"]) == ("3", "2", "5")
    assert (f["wait_max_land"], f["wait_max_fill_free"]) == ("0.10", "0.30")
    assert (f["wait_max_grow"], f["wait_max_shrink"], f["wait_max_kv_shrink"]) == ("40.00", "12.00", "8.00")
    assert f["joins_over_500ms"] == "0" and f["nonfinite_live"] == "0" and f["setter_refused"] == "0"
    assert f["metric"] == "edit_wait_ms_nowait_sites" and f["max"] == "0.30" and f["n"] == "2"


def test_counters_are_per_window():
    r4.LEDGER.unadopted()
    r4.LEDGER.unadopted()
    r4.LEDGER.wait("land", 0.1)
    f1 = _close()
    r4.LEDGER.unadopted()
    r4.LEDGER.wait("land", 0.1)
    f2 = _close()
    assert (f1["rows_unadopted"], f2["rows_unadopted"]) == ("2", "1")


@pytest.mark.parametrize("site,ms,verdict", [
    ("land", 0.4, "OK"), ("fill_free", 4.9, "OK"), ("land", 12.0, "IMPL_GAP"), ("fill_free", 400.0, "IMPL_GAP"),
    ("grow", 450.0, "OK"),            # a join under 500 ms is measured, not a gap
    ("shrink", 900.0, "IMPL_GAP"), ("kv_shrink", 2000.0, "IMPL_GAP")])
def test_verdict_per_site(site, ms, verdict):
    r4.LEDGER.wait(site, ms)
    f = _close()
    assert f["verdict"] == verdict, f


def test_a_long_join_is_counted_and_a_window_with_only_a_grow_still_emits_a_line():
    r4.LEDGER.wait("grow", 700.0)
    f = _close()
    assert f is not None and f["joins_over_500ms"] == "1" and f["verdict"] == "IMPL_GAP" and f["n"] == "1"


def test_a_deferral_that_never_settles_is_an_impl_gap_and_a_settled_one_reports_its_age(monkeypatch):
    t = {"now": 1000.0}
    monkeypatch.setattr(r4.LEDGER, "clock", lambda: t["now"])
    r4.LEDGER.defer("land")
    t["now"] += 2.5
    r4.LEDGER.settled("land")
    f = _close()
    assert f["defer_age_ms_max"] == "2500" and f["verdict"] == "IMPL_GAP"
    r4.LEDGER.defer("fill_free")                      # next window: deferred at its end, never settled
    t["now"] += 60.0
    f = _close()
    assert float(f["defer_age_ms_max"]) >= 60000 and f["verdict"] == "IMPL_GAP"
    r4.LEDGER.settled("fill_free")                    # settled late: that window still reports the age
    assert _close()["verdict"] == "IMPL_GAP"
    r4.LEDGER.wait("land", 0.1)
    assert _close()["verdict"] == "OK"                # and the next quiet window is clean


def test_the_line_goes_through_the_logger_and_without_data_there_is_no_line(caplog):
    assert _close() is None
    r4.LEDGER.wait("land", 0.1)
    with caplog.at_level(logging.INFO, logger=fe.logger.name):
        _close()
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("FEATURE-EFFECT name=r4_roomcopy_nanscale ")]


def test_the_evaluator_regex_parses_every_extra_key_and_value():
    """Review 65 of the framework: the evaluator reads ``(\\w+)=(\\S+)``; no key with '/', no value with a space."""
    import re

    r4.LEDGER.wait("land", 0.1)
    r4.LEDGER.nonfinite(1, 2)
    now = time.monotonic()
    fe._STATE["t0"] = now
    line = [ln for ln in fe.tick(now + 61) if " name=r4_roomcopy_nanscale " in ln][0]
    kv = dict(re.findall(r"(\w+)=(\S+)", line))
    for k_ in ("scale_nonfinite", "named", "setter_refused", "rows_unadopted", "quarantine", "edit_deferred", "wait_max_kv_shrink",
               "joins_over_500ms", "defer_age_ms_max", "nonfinite_live", "verdict", "window_s"):
        assert k_ in kv, (k_, line)
    assert kv["named"] == "1:2"


# ------------------------------------------------------------------------------------------------ wiring: the sites feed it
def _fresh_window():
    r4.LEDGER.reset(full=True)


def test_ahead_stop_sites_are_timed_per_site():
    w = q3._mkrc(background=True, slow_first=0.2)
    assert w.rc.pump() == "started"
    for site in ("shrink", "kv_shrink"):   # the blocking form joins the slow expert (~0.2 s) -> its wait is on the site
        _fresh_window()
        w2 = q3._mkrc(background=True, slow_first=0.15)
        assert w2.rc.pump() == "started" and w2.src.entered.wait(10.0)      # (a loaded box starts the thread late: a stop in front of it waits for nothing)
        assert w2.ex.ahead_stop(site) is None
        assert max(fe._FEATURES[r4.NAME].samples.get(site, [0])) >= 80.0, (site, fe._FEATURES[r4.NAME].samples)
    # formhp-roomchg-1105 Hebel 5: the grow keeps the room RAM copy running (adopts what is finished, plans around the rest) -- its
    # site is timed too, without the join
    _fresh_window()
    w3 = q3._mkrc(background=True, slow_first=0.15)
    assert w3.rc.pump() == "started"
    assert w3.ex.ahead_stop("grow") is None and w3.rc.job is not None
    assert max(fe._FEATURES[r4.NAME].samples.get("grow", [1e9])) < 80.0, fe._FEATURES[r4.NAME].samples
    w3.rc.job["thread"].join(5.0)
    assert "ahead_stop(\"grow\")" in __import__("inspect").getsource(ke.HostKvElastic._grow)
    assert "ahead_stop(\"shrink\")" in __import__("inspect").getsource(ke.HostKvElastic.shrink)
    assert 'ahead_stop("kv_shrink")' in __import__("inspect").getsource(ke)


def test_the_nowait_gate_records_its_wait_the_deferral_and_the_settle():
    w = q3._mkrc(background=True, slow_first=0.3)
    assert w.rc.pump() == "started"
    ex = w.ex
    assert ex.ahead_stop_nowait("land") is not None                  # inside an expert: deferred, not joined
    assert fe._FEATURES[r4.NAME].counters["edit_deferred"] == 1 and r4.LEDGER._defer_t is not None
    assert max(fe._FEATURES[r4.NAME].samples["land"]) < 50.0         # no join: ms, not the expert's 300 ms
    deadline = time.time() + 5
    while time.time() < deadline and ex.ahead_stop_nowait("fill_free") is not None:
        time.sleep(0.02)
    assert r4.LEDGER._defer_t is None and max(fe._FEATURES[r4.NAME].samples["defer_age_ms"]) > 0.0
    assert max(fe._FEATURES[r4.NAME].samples["fill_free"]) < 50.0


def test_fill_free_drives_the_frameworks_window_clock(monkeypatch):
    w = q3._mkrc()
    ticks = []
    monkeypatch.setattr(fe, "tick", lambda now=None: ticks.append(now) or [])
    w.ex.want_fill("test")
    w.ex.fill_free()
    assert ticks, "fill_free never reached the window clock (the line would only close when a pass of the prefill gap starts)"


def test_the_conversion_time_setter_refusal_is_counted_without_an_expert():
    g = k.ExpertGGML(gu=torch.zeros(2, 2, dtype=torch.uint8), down=torch.zeros(2, dtype=torch.uint8), sg=1.0, su=1.0, sd=1.0)
    with pytest.raises(FormhpControlError):
        g.sg = NAN
    assert fe._FEATURES[r4.NAME].counters["setter_refused"] == 1


# ------------------------------------------------------------------------------------------------ (a) staging quarantine
class _Row:
    def __init__(self):
        self.gu = torch.zeros(4, dtype=torch.uint8)
        self.down = torch.zeros(3, dtype=torch.uint8)
        self.sg = self.su = 1.5
        self.sd = 2.5


def _store(n=4):
    rows = [_Row() for _ in range(n)]
    return SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows}), rows


def _staged(v, sg=2.0, su=2.0, sd=3.0):
    return types.SimpleNamespace(gu=torch.full((4,), v, dtype=torch.uint8), down=torch.full((3,), v, dtype=torch.uint8),
                                 sg=sg, su=su, sd=sd)


def test_a_staging_scale_nonfinite_quarantines_the_named_expert_and_names_it_in_the_line():
    st, rows = _store()
    with pytest.raises(FormhpControlError, match="expert=11"):
        st.check_cpu_row(0, 1, _staged(5, sg=NAN), 11)
    assert (0, 11) in fq.QUARANTINE and r4.LEDGER._named == ["0:11"] and fe._FEATURES[r4.NAME].counters["scale_nonfinite"] == 1
    st.check_cpu_row(0, 1, _staged(5), 12)       # a finite expert is not quarantined
    assert (0, 12) not in fq.QUARANTINE
    with pytest.raises(FormhpControlError):      # callers that cannot name the expert still refuse; nothing quarantined
        st.check_cpu_row(0, 2, _staged(5, sd=float("inf")))
    assert set(fq.QUARANTINE) == {(0, 11)}


def test_the_executor_shares_the_registry_so_the_kv_ahead_victim_filter_sees_it():
    w = q3._mkrc()
    assert w.ex.quarantine is fq.QUARANTINE
    st, _rows = _store()
    with pytest.raises(FormhpControlError):
        st.check_cpu_row(0, 1, _staged(5, sg=NAN), 3)
    assert (0, 3) in w.ex.quarantine


def test_the_planner_pins_a_quarantined_expert_no_victim_pick_no_swap_in():
    """RED before (no quarantine in the planner): the hot CPU expert 4 was planned up again every round and its job dropped again."""
    s = SC.CascadeSettings(period_rounds=16, decay=0.75, min_observations=1, max_swaps_per_layer=4, slots_per_peer=8,
                           background=False, summary_every_s=0.0, policy="gated", z=0.0, hysteresis=0.0, min_gain=0.0)
    row = np.array([SC.TIER_HOST, SC.TIER_HOST, SC.TIER_PEER1, SC.TIER_PEER1, SC.TIER_CPU, SC.TIER_CPU])
    heat = np.array([1.0, 2.0, 50.0, 40.0, 900.0, 0.0])
    free = SC.plan_cascade_layer(heat, 1.0, row, s, pinned=SC._with_quarantine(0, None), max_swaps=4)
    assert any(w.promote == 4 for w in free), [(w.promote, w.demote) for w in free]
    fq.add(0, 4, "staging: non-finite scales")
    pinned = SC._with_quarantine(0, None)
    assert pinned == frozenset({4})
    got = SC.plan_cascade_layer(heat, 1.0, row, s, pinned=pinned, max_swaps=4)
    assert all(4 not in (w.promote, w.demote) for w in got), [(w.promote, w.demote) for w in got]
    assert SC._with_quarantine(0, frozenset({1})) == frozenset({1, 4})
    assert SC._with_quarantine(1, frozenset({1})) == frozenset({1}) and SC._with_quarantine(1, None) is None


def test_both_planner_entry_points_union_the_quarantine():
    import inspect

    assert "_with_quarantine(layer, self._pinned(layer))" in inspect.getsource(SC.CascadeExecutor.plan_layer)
    assert "_with_quarantine(l, base_pin(l))" in inspect.getsource(SC)


def test_the_flip_spare_row_gate_quarantines_every_named_expert():
    job = types.SimpleNamespace(id=7, moves=[], flip_cpu=[(0, 5, 21, None), (0, 6, 22, None), (1, 2, 23, None)])
    owner = types.SimpleNamespace()
    vals = {21: (1.0, 1.0, 1.0), 22: (NAN, 1.0, 1.0), 23: (1.0, float("inf"), 1.0)}
    orig = SC._row_scales
    SC._row_scales = lambda sc3: sc3
    try:
        job.flip_cpu = [(l, r, e, vals[e]) for l, r, e, _ in job.flip_cpu]
        with pytest.raises(FormhpControlError):
            SC.CascadeSwapDriver._flip_cpu_scales(owner, job)
    finally:
        SC._row_scales = orig
    assert set(fq.QUARANTINE) == {(0, 22), (1, 23)} and fe._FEATURES[r4.NAME].counters["scale_nonfinite"] == 2
