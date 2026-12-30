# SPDX-License-Identifier: Apache-2.0
"""formhp-accept-1026: (A) the per-position acceptance curve tool, (B) the draft-hole warning throttle.

(A) ``accept_curve``: the conditional curve, the like-for-like capped accept and the round-weighted grouping, against
numbers checked by hand, plus a parse of a REAL formb21 line (boot 12:15 bs6) so the regex follows the log format.

(B) ``DraftKVSlotMapper._log_holes``: formb22 (26.10.) logged 271 hole warnings (276032 rows) for ONE
draft-cold request, because the old throttle counted ROWS (a cold window is up to 2048 rows per round). The throttle is
by time now: the first hole at once, then one line per interval, with the totals exact.
"""

from __future__ import annotations

import logging
import os
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.speculative import accept_curve as ac
from flliper.srt.speculative import dflash_solo_pool as sp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Real line, boot_weg2_dkrnfnvfp4bbar1sw310261215_..._1026_121537.D.log (6 seats), shortened after the histogram.
REAL = (
    "[2026-10-26 12:20:08 TP0] SPEC-ACCEPT-PROFILE rid=0b11fdabf5ee470ead1af347478d00fe draft_cold=yes prompt=85204 "
    "rounds=235 accept_length=2.77 correct_drafts_hist=[67, 64, 39, 27, 14, 13, 6, 5] share=0:0.285 | head64 rounds=64"
)
ARGV = "argv: /opt/venv/bin/python -m flliper.launch_server --model-path /m --max-running-requests 6 --port 1\n"


def test_accept_length_includes_bonus_and_cap():
    h = [67, 64, 39, 27, 14, 13, 6, 5]
    assert round(ac.accept_length(h), 2) == 2.77  # the logged value (2.766 exactly)
    # cap=3 (a block-4 drafter): k>3 counted as 3 correct drafts
    expect = (67 * 1 + 64 * 2 + 39 * 3 + (27 + 14 + 13 + 6 + 5) * 4) / 235
    assert ac.accept_length(h, 3) == pytest.approx(expect)
    assert ac.accept_length([]) is None


def test_conditional_curve_by_hand():
    # 100 rounds: 40 stop at 0, 30 at 1, 30 reach 2 (hist [40,30,30]): p0 = 60/100, p1 = 30/60, p2 = 0/30
    h = [40, 30, 30]
    assert ac.reached_counts(h) == [100, 60, 30]
    assert ac.conditional_curve(h) == pytest.approx([0.6, 0.5, 0.0])
    assert ac.conditional_curve([0, 0]) == [None, None]


def test_geometric_p_roundtrip():
    k_max = 7
    for p in (0.3, 0.57, 0.9):
        acc = sum(p**i for i in range(k_max + 1))
        assert ac.geometric_p(acc, k_max) == pytest.approx(p, abs=1e-6)
    assert ac.geometric_p(1.0, 7) is None and ac.geometric_p(9.0, 7) is None


def test_parse_real_line_and_seats():
    reqs = list(ac.parse_log("x.log", text=ARGV + REAL + "\nnoise\n"))
    assert len(reqs) == 1
    r = reqs[0]
    assert (r["seats"], r["cold"], r["prompt"], r["rid"]) == (6, True, 85204, "0b11fdab")
    assert r["hist"] == [67, 64, 39, 27, 14, 13, 6, 5] and r["ts"] == "2026-10-26 12:20:08"
    # no argv echo -> seats None, not a guess
    assert next(ac.parse_log("y.log", text=REAL))["seats"] is None


def test_groups_are_round_weighted_not_mean_of_means():
    a = {"seats": 1, "cold": False, "prompt": 65, "hist": [10, 0], "rid": "a"}  # 10 rounds, accept 1.0
    b = {"seats": 1, "cold": False, "prompt": 70, "hist": [0, 990], "rid": "b"}  # 990 rounds, accept 2.0
    g = ac.group_requests([a, b], ["seats", "cold"])
    (key, grp), = g.items()
    assert key == (1, False) and grp["requests"] == 2 and grp["hist"] == [10, 990]
    assert ac.accept_length(grp["hist"]) == pytest.approx(1.99)  # not (1.0 + 2.0) / 2
    # prompt classes
    g2 = ac.group_requests([a, {**b, "prompt": 9000}], ["prompt"])
    assert set(g2) == {("0-255",), ("4096-32767",)}


def test_main_text_table(tmp_path, capsys):
    log = tmp_path / "boot.D.log"
    log.write_text(ARGV + REAL + "\n")
    assert ac.main([str(log), "--by", "seats,cold", "--cap", "3"]) == 0
    out = capsys.readouterr().out
    assert "6/True" in out and "2.77" in out
    empty = tmp_path / "e.log"
    empty.write_text("nothing\n")
    assert ac.main([str(empty)]) == 1


# ---------------------------------------------------------------- (B) hole warning throttle


def _mapper(sync_free=False):
    return sp.DraftKVSlotMapper(num_global_slots=1000, num_draft_slots=16, ctx_cap=64, device="cpu", sync_free=sync_free)


def _hole_reads(m, rounds, rows=2048):
    # translate_read of a fully unmapped window, as a draft-cold request does each round
    for _ in range(rounds):
        m.translate_read(torch.arange(1, rows + 1, dtype=torch.int64) % 1000 + 1)


def test_cold_window_warns_once_per_interval_not_per_round(caplog):
    m = _mapper()
    with mock.patch.object(sp.time, "monotonic", side_effect=[100.0, 100.5, 101.0, 105.0, 111.0, 111.2]), caplog.at_level(
        logging.WARNING, logger=sp.logger.name
    ):
        _hole_reads(m, 6, rows=64)
    warns = [r for r in caplog.records if "unmapped prefix slots" in r.getMessage()]
    assert len(warns) == 2  # t=100.0 (first) and t=111.0 (>= 10 s later); the other four are folded in
    assert "64 unmapped prefix slots read since the last line (1 translate call(s)" in warns[0].getMessage()
    assert "256 unmapped prefix slots read since the last line (4 translate call(s)" in warns[1].getMessage()
    assert m.holes_read_total == 6 * 64  # the totals stay exact
    assert "PDFLIP DRAFT-COLD" in warns[0].getMessage()  # names the expected cause


def test_old_row_count_throttle_would_have_flooded(caplog):
    """The regression: 2048 rows per round crossed the old 1000-row threshold on EVERY round."""
    m = _mapper()
    with caplog.at_level(logging.WARNING, logger=sp.logger.name):
        _hole_reads(m, 50, rows=2048)  # real clock: 50 reads inside well under one interval
    warns = [r for r in caplog.records if "unmapped prefix slots" in r.getMessage()]
    assert len(warns) == 1 and m.holes_read_total == 50 * 2048


def test_interval_env_zero_logs_every_read(caplog, monkeypatch):
    monkeypatch.setenv(sp.HOLE_LOG_INTERVAL_ENV, "0")
    m = _mapper()
    with caplog.at_level(logging.WARNING, logger=sp.logger.name):
        _hole_reads(m, 3, rows=8)
    assert len([r for r in caplog.records if "unmapped prefix slots" in r.getMessage()]) == 3


def test_bad_interval_env_falls_back(monkeypatch):
    monkeypatch.setenv(sp.HOLE_LOG_INTERVAL_ENV, "soon")
    assert sp._hole_log_interval_s() == sp._DEFAULT_HOLE_LOG_INTERVAL_S


def test_sync_free_mapper_shares_the_throttle(caplog):
    m = _mapper(sync_free=True)
    with caplog.at_level(logging.WARNING, logger=sp.logger.name):
        for total in (100, 300, 700):  # three device snapshots of a growing counter
            m._note_holes(total)
    warns = [r for r in caplog.records if "unmapped prefix slots" in r.getMessage()]
    assert len(warns) == 1 and "sync-free mapper" in warns[0].getMessage()
    assert m.holes_read_total == 700


# ---------------------------------------------------------------- (C) HICACHE-DRAFT-TIER under Form B

import types as _types

import flliper.srt.pdflip.launcher as L

_TIER_ENV = "FLLIPER_PDFLIP_HICACHE_DRAFT_TIER"


@pytest.fixture
def _spec_form_guard(monkeypatch):
    monkeypatch.delenv(_TIER_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_PDFLIP_DRAFT_ON_P", raising=False)
    saved = dict(L._SPEC_FORM)
    try:
        yield
    finally:
        L._SPEC_FORM.clear()
        L._SPEC_FORM.update(saved)


def _install_form(form, formhp, path):
    L.apply_spec_form(
        _types.SimpleNamespace(
            spec_form=form, dflash_draft_path=str(path), dflash_block=8, dflash_window=2048,
            formhp=formhp, dflash_produce_on_p="off",
        )
    )


def test_form_b_dflash_auto_resolves_tier_on(_spec_form_guard, tmp_path):
    """formhp-accept-1026: a Form B D computes its own draft rows, so the draft tier has a writer. auto -> on, and an
    ``on`` writes nothing into the rank environment (the ranks read unset/auto/on as 'the tier as before')."""
    _install_form("DFLASH", True, tmp_path)
    tier, why = L.resolve_hicache_draft_tier()
    assert tier == "on" and "Form B" in why
    assert L.hicache_draft_tier_env() == {}
    assert "HICACHE-DRAFT-TIER: on" in L.hicache_draft_tier_line()


def test_form_b_explicit_off_still_wins(_spec_form_guard, monkeypatch, tmp_path):
    _install_form("DFLASH", True, tmp_path)
    monkeypatch.setenv(_TIER_ENV, "off")
    assert L.resolve_hicache_draft_tier() == ("off", f"{_TIER_ENV}=off (operator)")
    assert L.hicache_draft_tier_env() == {_TIER_ENV: "off"}


def test_other_forms_keep_the_24_09_resolution(_spec_form_guard, tmp_path):
    """The flip forms (27B DFLASH without --formhp, NF NEXTN) have no draft writer: auto stays off there, and a Form B
    with the MTP drafter (mirror pool, no window) keeps the old row too."""
    _install_form("DFLASH", False, tmp_path)  # 27B flip form, P computes no draft
    assert L.resolve_hicache_draft_tier() == ("off", "auto: group P has no draft producer")
    _install_form("NEXTN", True, tmp_path)  # Form B, MTP drafter
    assert L.resolve_hicache_draft_tier() == ("off", "auto: group P has no draft producer")
    _install_form("NEXTN", False, tmp_path)
    assert L.resolve_hicache_draft_tier()[0] == "off"
    assert L.hicache_draft_tier_env() == {_TIER_ENV: "off"}
