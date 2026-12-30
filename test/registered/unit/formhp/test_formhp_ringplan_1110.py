# SPDX-License-Identifier: Apache-2.0
"""formhp-ringplan-1110: the VRAM plan books the resident K/V ring (FORMHP-KVSTREAM) for the SEATS the boot builds, not for a fixed 6.

Defect (7xc, 10.11.): ``FormHPPosts.measured_formb`` priced ``geo.kv_ring_bytes()`` with the default ``n_q_max=48`` (6 seats x 8 draft rows) while the ring build
(``model_runner_kv_cache_mixin``) uses ``max_running_requests x speculative_num_draft_tokens`` -- an 8-seat boot built 32960 pages (1.56 GiB) against a PLAN line of
1195 MiB: ~398 MiB too little on the 5090, ~2 GiB at 16 seats. One rule now (``formhp_kvstream.n_q_max_of``) feeds both; FLLIPER_FORMHP_KV_STREAM_SLOTS still wins."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_kvstream as ks
from flliper.srt import formhp_plan as fp

ROOT = Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt"
LAYERS, ROW_INT8, ROW_FP8 = 12, 528, 512  # attention layers of the test geometry; int8 row = 2 x 256 + 2 x 8 groups x 2 B per layer
CAP_PAGES = 515  # ceil(2051 / 4) + 2


def _geo():
    from flliper.srt.formhp_model_geometry import SEED

    return dataclasses.replace(SEED, attn_layers=LAYERS, kv_heads=2, head_dim=256, indexer_kv_heads=1, indexer_head_dim=128, kind="geometry",
                               index_budget=2048, index_ratio=4)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM_SLOTS", raising=False)


def _row_int8(geo) -> int:
    from flliper.srt import formhp_kvint8 as ki

    return ki.geometry(geo.kv_heads, geo.head_dim).row_bytes


def _live_ring(geo, seats: int, draft: int) -> int:
    """The ring the pool builds: ``configure(n_q_max, cap)`` slots, ``ring_bytes(plan, layers, row)`` -- the build's own two functions, not the plan's."""
    from flliper.srt import formhp_kvint8 as ki

    cap = int(geo.index_budget) + int(geo.index_ratio) - 1
    plan = ks.configure(ks.n_q_max_of(seats, draft), cap, int8_geometry=ki.geometry(geo.kv_heads, geo.head_dim))
    return ks.ring_bytes(plan, geo.attn_layers, _row_int8(geo))


def _planned(seats, draft, geo=None) -> int:
    return fp.FormHPPosts.measured_formb(0.0, context_tokens=4096, geometry=geo or _geo(), ring_seats=(seats, draft)).kv_ring_bytes


# ------------------------------------------------------------------------------------------------------------------ the numbers
def test_the_int8_row_is_528_bytes():
    assert _row_int8(_geo()) == ROW_INT8


@pytest.mark.parametrize("seats,pages,expected", [(6, 24720, 1253007360), (8, 32960, 1670676480), (16, 65920, 3341352960)])
def test_plan_ring_equals_the_live_ring_formula(seats, pages, expected):
    geo = _geo()
    assert pages == seats * 8 * CAP_PAGES
    assert expected == LAYERS * 2 * pages * 4 * ROW_INT8  # recomputed against the geometry by hand
    assert _planned(seats, 8, geo) == expected  # the plan books it
    assert _live_ring(geo, seats, 8) == expected  # the pool builds it
    assert _planned(seats, 8, geo) == _live_ring(geo, seats, 8)


def test_8_seats_book_398_mib_more_than_the_old_6_seat_plan():
    assert (_planned(8, 8) - _planned(6, 8)) >> 20 == 398
    assert (_planned(16, 8) - _planned(6, 8)) / 2**30 > 1.9


def test_one_rule_for_the_build_and_the_plan():
    """The ring build and the plan call the SAME function; its defaults are the build's old inline ones (6 seats, 1 draft row)."""
    assert ks.n_q_max_of(8, 8) == 64 and ks.n_q_max_of(6, 8) == 48
    assert ks.n_q_max_of(None, None) == 6 and ks.n_q_max_of(0, 0) == 6 and ks.n_q_max_of(4, None) == 4
    sa = type("SA", (), {"max_running_requests": 8, "speculative_num_draft_tokens": 8})()
    assert ks.n_q_max_of_server_args(sa) == 64
    mix = (ROOT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert "_formhp_kvstream.n_q_max_of_server_args(_sa)" in mix
    assert 'getattr(_sa, "max_running_requests", None) or 6' not in mix  # no second, inline copy of the rule
    plan = (ROOT / "formhp_plan.py").read_text()
    assert "_ks.n_q_max_of(ring_seats[0], ring_seats[1])" in plan


def test_boot_inputs_seats_reach_the_plan(monkeypatch):
    """solve_boot_plan -> measured_formb: the BootInputs' ring_seats are handed in, not dropped."""
    got = {}
    orig = fp.FormHPPosts.measured_formb.__func__

    def spy(cls, *a, **kw):
        got["ring_seats"] = kw.get("ring_seats")
        return orig(cls, *a, **kw)

    monkeypatch.setattr(fp.FormHPPosts, "measured_formb", classmethod(spy))
    fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), ring_seats=(8, 8)))
    assert got["ring_seats"] == (8, 8)


# ------------------------------------------------------------------------------------------------------------------ the slots knob keeps its priority
def test_stream_slots_env_wins_over_the_seats(monkeypatch):
    geo = _geo()
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_SLOTS", "5120")
    want = LAYERS * 2 * 5120 * 4 * ROW_INT8
    for seats in (6, 8, 16):
        assert _planned(seats, 8, geo) == want
    p = fp.FormHPPosts.measured_formb(0.0, context_tokens=4096, geometry=geo, ring_seats=(8, 8))
    assert "FLLIPER_FORMHP_KV_STREAM_SLOTS=5120" in p.source_of("kv_ring_bytes")[1]


# ------------------------------------------------------------------------------------------------------------------ the plan line names the basis
def test_source_note_names_n_q_max_and_seats():
    note = fp.FormHPPosts.measured_formb(0.0, context_tokens=4096, geometry=_geo(), ring_seats=(8, 8)).source_of("kv_ring_bytes")[1]
    assert "n_q_max 64 = 8 seats (max_running_requests) x 8 draft rows (speculative_num_draft_tokens)" in note
    lines = fp.post_source_lines(fp.FormHPPosts.measured_formb(0.0, context_tokens=4096, geometry=_geo(), ring_seats=(8, 8)))
    assert any("kv_ring_bytes" in ln and "n_q_max 64" in ln for ln in lines)


def test_unknown_seats_are_named_not_silently_48(caplog):
    with caplog.at_level(logging.WARNING, logger=fp.logger.name):
        p = fp.FormHPPosts.measured_formb(0.0, context_tokens=4096, geometry=_geo())
    assert p.kv_ring_bytes == _planned(6, 8)  # the old 48-row figure, but labelled
    assert "n_q_max 48 ASSUMED" in p.source_of("kv_ring_bytes")[1]
    assert any("FORMHP-RINGPLAN" in r.getMessage() and "ASSUMPTION" in r.getMessage() for r in caplog.records)


def test_not_streamed_books_no_ring(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "0")
    assert _planned(8, 8) == 0


def test_ring_plan_line_reports_an_under_booking():
    assert "equal" in ks.ring_plan_line(1670676480, 1670676480, 64)
    line = ks.ring_plan_line(1253007360, 1670676480, 64)
    assert "UNDER-BOOKED by 398 MiB" in line and "n_q_max 64" in line
    assert "over-booked" in ks.ring_plan_line(1670676480, 1253007360, 48)


# ------------------------------------------------------------------------------------------------------------------ the pack scratch does not depend on n_q
def test_int8_pack_scratch_is_row_count_free():
    import inspect

    from flliper.srt.formhp_model_geometry import ModelGeometry

    assert "n_q" not in inspect.signature(ModelGeometry.kv_int8_pack_scratch_bytes).parameters
    assert fp.FormHPPosts.measured_formb(0.0, geometry=_geo(), ring_seats=(6, 8)).kv_int8_pack_bytes == \
        fp.FormHPPosts.measured_formb(0.0, geometry=_geo(), ring_seats=(16, 8)).kv_int8_pack_bytes


# ------------------------------------------------------------------------------------------------------------------ the callers hand the seats in
def test_callers_pass_the_seats():
    cons = (ROOT / "formhp_construct.py").read_text()
    assert "ring_seats=inputs.ring_seats" in cons
    assert 'ring_seats=(getattr(sp, "max_running_requests", None), getattr(sp, "speculative_num_draft_tokens", None))' in cons and "sp = planned(sa, model_dir)" in cons
    assert "ring_seats=(sa.max_running_requests, sa.speculative_num_draft_tokens)" in (ROOT / "pdflip" / "propose_formhp.py").read_text()


def test_mutant_fixed_48_is_red():
    """The defect shape: a plan that ignores the seats (n_q_max default 48) differs from the live ring at 8 and 16 seats; the check above would be red."""
    geo = _geo()
    old = geo.kv_ring_bytes(n_q_max=48)
    assert old == _live_ring(geo, 6, 8)
    assert old != _live_ring(geo, 8, 8) and old != _live_ring(geo, 16, 8)
