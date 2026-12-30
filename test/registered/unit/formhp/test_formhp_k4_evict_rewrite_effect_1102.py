"""FEATURE-EFFECT evict-rewrite (pdflip/evict_rewrite_effect.py): the eviction's write is timed and attributed
(share of its pages already in L3 by the owner's in-memory index), and nothing about the decision changes."""

from __future__ import annotations

import logging
import types
from collections import OrderedDict

import pytest

from flliper.srt.pdflip import evict_rewrite_effect as ere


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
    ere.reset_for_tests()


def test_same_call_same_result_and_l3_share_logged(caplog):
    backend = _Backend([f"h{i}" for i in range(0, 300, 2)])   # every second page in L3
    tree, calls = _tree(300 * 64, backend)
    node = _node(300)
    with caplog.at_level(logging.INFO, logger=ere.logger.name):
        assert ere.measured_write_backup(tree, node) == 300 * 64
    assert calls == [(node, True, True)]   # the eviction's exact write_backup call
    lines = [r.getMessage() for r in caplog.records if ere.MARK in r.getMessage()]
    assert len(lines) == 1
    assert "pages=300 l3_pages=150 l3_share_pct=50" in lines[0] and "l3_present=0" in lines[0]
    assert ere.TOT["n"] == 1 and ere.TOT["l3_pages"] == 150 and ere.TOT["l3_known_pages"] == 300


def test_no_index_reads_minus_one():
    tree, _ = _tree(64, _Backend(["h0"], eviction=False))
    ere.measured_write_backup(tree, _node(1))
    assert ere.l3_pages(tree, _node(1)) == -1
    assert ere.TOT["l3_known_pages"] == 0 and ere.TOT["n"] == 1


def test_refused_write_not_accounted(caplog):
    tree, _ = _tree(0, _Backend([]))
    with caplog.at_level(logging.INFO, logger=ere.logger.name):
        assert ere.measured_write_backup(tree, _node(400)) == 0
    assert ere.TOT["n"] == 0 and not [r for r in caplog.records if ere.MARK in r.getMessage()]


def test_small_fast_write_counted_without_line(caplog):
    tree, _ = _tree(64, _Backend(["h0"]))
    with caplog.at_level(logging.INFO, logger=ere.logger.name):
        ere.measured_write_backup(tree, _node(1))
    assert ere.TOT["n"] == 1 and ere.TOT["l3_pages"] == 1
    assert not [r for r in caplog.records if ere.MARK in r.getMessage()]


def test_switch_off_plain_call(monkeypatch, caplog):
    monkeypatch.setenv(ere.ENV, "0")
    tree, calls = _tree(500 * 64, _Backend([]))
    with caplog.at_level(logging.INFO, logger=ere.logger.name):
        assert ere.measured_write_backup(tree, _node(500)) == 500 * 64
    assert len(calls) == 1 and ere.TOT["n"] == 0
    assert not [r for r in caplog.records if ere.MARK in r.getMessage()]
