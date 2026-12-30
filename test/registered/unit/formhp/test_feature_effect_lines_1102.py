# SPDX-License-Identifier: Apache-2.0
"""formhp-feffect-1102: the FEATURE-EFFECT lines of the strands' features (pdconc deadline, CHUNK-FIT ledger ceiling, KV streaming, ARENA-DROP)
-- one call from each owning module into feature_effect_lines (CPU, no GPU).

Figures from the boots: bdb387c77 in 190234 priced 109 of 110 passes with the seed a=290 ms; the KV
stream ring hit 96 % in 145213; ARENA-DROP with a blocking write-back drain ~120 ms a drop.
"""

from __future__ import annotations

import os
import re

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import feature_effect_lines as fel

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

CLOCK = {"t": 0.0}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    CLOCK["t"] = 0.0
    monkeypatch.setattr(fe, "_clock", lambda: CLOCK["t"])
    fe.reset_for_tests()
    fel._KV_PREV.clear()
    yield
    fe.reset_for_tests()


def _line(name):
    lines = [ln for ln in fe.tick(now=60.0) if f"name={name} " in ln]
    assert len(lines) == 1, lines
    return dict(re.findall(r"(\w+)=(\S+)", lines[0]))


def _promise(**kw):
    p = {"rows": 1920, "deadline": 600.0, "bound": 1200.0, "pred": 900.0, "rule": "deadline", "a": 290.0, "b": 0.2, "n": 12,
         "src": "measured_n=12_robust"}
    p.update(kw)
    return p


def test_pdconc_seed_after_warmup_is_harm():
    """190234: 109 of 110 passes priced with the seed line although rounds were measured."""
    fe.tick(now=0.0)
    for _ in range(10):
        fel.pdconc_pass(1920, 900.0, _promise(src="seed", n=40), 300.0)
    f = _line("pdconc-deadline")
    assert f["verdict"] == "HARM" and f["seed_after_warmup"] == "10" and f["srcs"] == "seed:10"


def test_pdconc_a_wall_far_from_its_prediction_is_an_impl_gap_and_the_floor_is_derived():
    fe.tick(now=0.0)
    for _ in range(8):
        fel.pdconc_pass(1920, 1800.0, _promise(pred=900.0, a=847.0, deadline=600.0), 1200.0)
    f = _line("pdconc-deadline")
    assert f["verdict"] == "IMPL_GAP" and f["pred_err_p50"] == "1.00"
    assert f["physics"] == "247" and f["physics_src"].startswith("max(0,a-deadline)")   # 847 - 600: no chunk ends before its fixed part


def test_pdconc_passes_within_the_deadline_are_ok():
    fe.tick(now=0.0)
    for _ in range(8):
        fel.pdconc_pass(1920, 580.0, _promise(pred=560.0), -20.0)
    assert _line("pdconc-deadline")["verdict"] == "OK"


def test_pdconc_call_site_feeds_the_line(monkeypatch):
    from flliper.srt import formhp_pdconc as pc

    fe.tick(now=0.0)
    pc._PROMISE.clear()
    pc._PROMISE.update(_promise())
    pc._pass_vs_promise(1920, 700.0, "")
    f = _line("pdconc-deadline")
    assert f["passes"] == "1" and f["p50"] == "100"                                  # over = 700 - 600


def test_chunk_fit_ceiling_pessimistic_share_is_an_impl_gap():
    fe.tick(now=0.0)
    for _ in range(5):
        fel.chunk_fit(4000 << 20, 5000 << 20, True, 3000, False, 16128)
    for _ in range(5):
        fel.chunk_fit(4800 << 20, 5000 << 20, False, 0, False, 16128)
    f = _line("chunk-fit-ceiling")
    assert f["verdict"] == "IMPL_GAP" and f["pessimistic"] == "5" and f["ceiling_bound"] == "5" and f["physics"] == "1.00"


def test_chunk_fit_without_a_physical_room_is_no_effect_and_full_room_is_ok():
    fe.tick(now=0.0)
    fel.chunk_fit(4000 << 20, None, False, 0, True, 4096)
    f = _line("chunk-fit-ceiling")
    assert f["verdict"] == "NO_EFFECT" and f["anchor_unmeasured"] == "1"
    for _ in range(4):
        fel.chunk_fit(4900 << 20, 5000 << 20, True, 100, False, 16128)
    assert dict(re.findall(r"(\w+)=(\S+)", fe.tick(now=120.0)[0]))["verdict"] == "OK"


def test_kv_stream_overflow_is_harm_and_the_rates_are_deltas():
    fe.tick(now=0.0)
    fel.kvstream(96.0, 90, 140, 0, 10, 100, 1 << 30, 2 << 30, now=0.0)
    fel.kvstream(96.5, 100, 140, 0, 15, 200, 2 << 30, 2 << 30, now=10.0)
    f = _line("kv-stream")
    assert f["verdict"] == "OK" and f["ring_drops"] == "5" and f["uplink_resolve_mib_s_p50"] == "102" and f["physics"] == "unknown"
    fel.kvstream(80.0, 140, 140, 1, 20, 300, 3 << 30, 2 << 30, now=20.0)
    assert dict(re.findall(r"(\w+)=(\S+)", fe.tick(now=120.0)[0]))["verdict"] == "HARM"


def test_arena_drop_lost_pages_are_harm_and_slow_drops_a_gap():
    fe.tick(now=0.0)
    for _ in range(5):
        fel.arena_drop(64, 64, 120.0, 64, 0, 0)
    f = _line("arena-drop")
    assert f["verdict"] == "IMPL_GAP" and f["freed_share"] == "1.00" and f["drops"] == "5"
    fel.arena_drop(4, 2, 0.3, 1, 0, 2)
    assert dict(re.findall(r"(\w+)=(\S+)", fe.tick(now=120.0)[0]))["verdict"] == "HARM"


def test_the_call_sites_are_in_the_owning_modules():
    root = os.path.dirname(fe.__file__)
    src = {p: open(os.path.join(root, p)).read() for p in ("formhp_chunk_fit.py", "formhp_kvstream.py", "mem_cache/pool_host/arena_pool.py")}
    assert "_fel.chunk_fit(int(avail), _fe_room, bool(ceil_note), int(_fe_gap), bool(anchor_note), int(self.cap))" in src["formhp_chunk_fit.py"]
    assert "_fel.kvstream(hit, tot[\"max_need\"], slots, tot[\"overflow\"], tot[\"ring_drops\"], tot[\"misses\"], miss_b, stg_b)" in src["formhp_kvstream.py"]
    assert "_fel.arena_drop(need, len(cands), (time.perf_counter() - _fe_t0) * 1e3" in src["mem_cache/pool_host/arena_pool.py"]
