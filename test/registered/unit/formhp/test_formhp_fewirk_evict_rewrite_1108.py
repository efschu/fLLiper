# SPDX-License-Identifier: Apache-2.0
"""formhp-fewirkung-1108 (evict-rewrite): the silent-default effect line. Every eviction write books into the FEATURE-EFFECT
window (observe + counters), so ONE aggregate line per window names how often the feature saw a write and what share of its
pages already sat in L3 -- even when no single write crossed the BIG thresholds (boot 230v7m: 0 lines, every write stayed
small). Counting only; the eviction call itself and the per-big-write line are unchanged. CPU only.
"""

from __future__ import annotations

import logging
import os
import types
from collections import OrderedDict

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.pdflip import evict_rewrite_effect as ere  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CLOCK = {"t": 0.0}


class _Backend:
    def __init__(self, keys, eviction=True):
        self._evictor = types.SimpleNamespace(_lru=OrderedDict((k, 1) for k in keys), _eviction_enabled=eviction)

    def _suffix_for_key(self, key):
        return ("", None)


def _tree(written, backend):
    calls = []

    def write_backup(node, write_back=False, kv_only_if_mamba_refused=False):
        calls.append((node, write_back, kv_only_if_mamba_refused))
        return written

    return types.SimpleNamespace(write_backup=write_backup,
                                 cache_controller=types.SimpleNamespace(storage_backend=backend)), calls


def _node(pages, l3_present=False):
    return types.SimpleNamespace(id=7, hash_value=[f"h{i}" for i in range(pages)], l3_present=l3_present,
                                 children={}, component_data=[])


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setenv(ere.ENV, "1")
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    CLOCK["t"] = 0.0
    monkeypatch.setattr(fe, "_clock", lambda: CLOCK["t"])
    ere.reset_for_tests()
    fe.reset_for_tests()
    yield
    ere.reset_for_tests()
    fe.reset_for_tests()


def _close_window():
    CLOCK["t"] = 61.0
    return fe.tick(now=61.0)


def _fe_line(name):
    lines = [ln for ln in _close_window() if f"name={name} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_small_writes_still_close_with_an_aggregate_line(caplog):
    """Three small writes (none BIG): the per-write line stays quiet, the window closes with ONE aggregate line naming the counts."""
    backend = _Backend(["h0", "h2"])   # 2 of 3 pages in L3
    tree, calls = _tree(3 * 64, backend)
    with caplog.at_level(logging.INFO, logger=ere.logger.name):
        for _ in range(3):
            ere.measured_write_backup(tree, _node(3))
    assert len(calls) == 3
    assert not [r for r in caplog.records if ere.MARK in r.getMessage()], "small writes keep printing no per-write line"
    ln = _fe_line("evict-rewrite")
    assert "window_n=3" in ln and "boot_n=3" in ln, ln
    assert "window_pages=9" in ln and "window_l3_pages=6" in ln and "window_l3_share_pct=67" in ln, ln
    assert "window_big=0" in ln, ln
    assert "name=evict-rewrite" in ln and "metric=evict_write_ms" in ln, ln


def test_counters_grow_per_intervention():
    """Each successful write bumps TOT and the FEATURE-EFFECT window by one (mutant 'kein Zaehlen': window_n would be 0/no line)."""
    tree, _ = _tree(64, _Backend(["h0"]))
    ere.measured_write_backup(tree, _node(1))
    assert ere.TOT["n"] == 1
    f = fe._FEATURES["evict-rewrite"]
    assert f.seen.get("metric") == 1 and f.counters["pages"] == 1.0 and f.counters["l3_pages"] == 1.0
    ere.measured_write_backup(tree, _node(1))
    assert ere.TOT["n"] == 2 and fe._FEATURES["evict-rewrite"].seen.get("metric") == 2


def test_no_index_window_names_the_missing_index():
    """Without a readable L3 index the line still comes, calling out why the share is unknown."""
    tree, _ = _tree(64, _Backend(["h0"], eviction=False))
    ere.measured_write_backup(tree, _node(1))
    ln = _fe_line("evict-rewrite")
    assert "verdict=NO_L3_INDEX" in ln and "window_n=1" in ln, ln


def test_refused_write_books_nothing():
    """A refused backup (written == 0) is not an intervention: nothing counts, no record is even created."""
    tree, _ = _tree(0, _Backend([]))
    ere.measured_write_backup(tree, _node(400))
    assert ere.TOT["n"] == 0
    CLOCK["t"] = 61.0
    assert [ln for ln in fe.tick(now=61.0) if "name=evict-rewrite " in ln] == []


def test_feature_effect_off_creates_no_record_at_all(monkeypatch):
    """A34 alignment (as in d_seat_vram._kvcopy_fe): with FEATURE-EFFECT switched off the booking returns before the
    registration -- same output as before (no lines), plus no stray record."""
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "0")
    tree, calls = _tree(64, _Backend(["h0"]))
    ere.measured_write_backup(tree, _node(1))
    assert len(calls) == 1 and ere.TOT["n"] == 1   # the measurement itself still runs, unchanged
    assert "evict-rewrite" not in fe._FEATURES
    CLOCK["t"] = 61.0
    assert fe.tick(now=61.0) == []


def test_switch_off_behaves_exactly_as_before(monkeypatch, caplog):
    """``FLLIPER_PDFLIP_EVICT_REWRITE_EFFECT=0``: the plain call, TOT untouched, no FEATURE-EFFECT record, no line."""
    monkeypatch.setenv(ere.ENV, "0")
    tree, calls = _tree(500 * 64, _Backend([]))
    with caplog.at_level(logging.INFO, logger=ere.logger.name):
        assert ere.measured_write_backup(tree, _node(500)) == 500 * 64
    assert len(calls) == 1 and ere.TOT["n"] == 0
    assert not [r for r in caplog.records if ere.MARK in r.getMessage()]
    CLOCK["t"] = 61.0
    assert [ln for ln in fe.tick(now=61.0) if "name=evict-rewrite " in ln] == []


def test_skip_estimate_is_the_l3_share_of_the_write_ms_and_named_an_estimate(monkeypatch, caplog):
    """Review fewirkung-1108 A-2 / A-T (mutant M5 ``est = 0`` -> red): a 300-ms write of 3 pages, 2 of them in L3, books the
    ESTIMATE 200 ms of what a skip (not built) would save -- under names that say estimate, never "saved"."""
    clk = {"t": 0.0}

    def _pc():
        return clk["t"]

    monkeypatch.setattr(ere, "time", types.SimpleNamespace(perf_counter=_pc))
    tree, _ = _tree(3 * 64, _Backend(["h0", "h2"]))

    def write_backup(node, write_back=False, kv_only_if_mamba_refused=False):
        clk["t"] += 0.300                       # the write takes 300 ms (>= BIG_MS: the per-write line too)
        return 3 * 64

    tree.write_backup = write_backup
    with caplog.at_level(logging.INFO, logger=ere.logger.name):
        ere.measured_write_backup(tree, _node(3))
    assert abs(ere.TOT["est_skip_ms"] - 200.0) < 1e-6 and abs(ere.TOT["ms"] - 300.0) < 1e-6
    ln = _fe_line("evict-rewrite")
    assert "window_est_saved_if_skip_ms=200" in ln and "boot_est_saved_if_skip_ms=200" in ln and "boot_write_ms=300" in ln, ln
    assert "time_saved_by_l3_ms" not in ln and "window_save_ms" not in ln and "time_since_boot_ms" not in ln, ln
    assert "est._200_ms" in ln and "not_built" in ln, ln
    big = [r.getMessage() for r in caplog.records if ere.MARK in r.getMessage()]
    assert len(big) == 1 and "write_ms=300 est_saved_if_skip_ms=200" in big[0], big
    assert "total_write_ms=300 total_est_saved_if_skip_ms=200" in big[0] and " save_ms=" not in big[0], big
