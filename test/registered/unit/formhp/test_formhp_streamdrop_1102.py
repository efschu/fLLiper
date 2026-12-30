# SPDX-License-Identifier: Apache-2.0
"""formhp-streamdrop-1102: a pass on another CUDA stream than the one that cut the kept pass pool drops that pool (like a WIDEN). CPU only, plain pytest.

230y (card 0, CUDA OOM in GDN chunk_fwd_o, 48 MiB wanted / 1 MiB free): 30 passes of 3968-4032 rows ran on the PDCONC side thread's stream and re-used one
kept pool of 2834 MiB (PASS grow_mib=0); the next pass -- 4014 rows, 2 requests, ``FORMHP-PDCONC side ... end=serial``, ``PFGRAPH reason=bs=2`` -- ran on the scheduler's
stream. CHUNK-FIT had priced it ``need=677 MiB = pool 3365 - credit 2688 MiB`` against free 2271 MiB; but torch serves an allocation only from free blocks of its own
stream, so the 2834 MiB sat idle and the pass cut ~2866 MiB (0.7142 MiB/row x 4014) beside it -- 595 MiB more than the card had. Pinned: the pool is dropped when the
pass's stream differs (its wholly free bytes return at the empty before the pass: what the credit assumed), re-used when it is the same, and the switch restores the old way.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_pfpool_fix_1030 import MIB, env  # noqa: E402,F401 -- fixture
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

SIDE, MAIN = 0x77, 0x55  # the PDCONC side thread's stream and the scheduler's forward stream


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    pp._POOL_STREAM["h"] = None
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_STREAM_DROP", raising=False)
    yield
    pp._POOL_STREAM["h"] = None
    pp._EMPTY["want"] = False


def _pass(fake, rows, pool_mib, stream):
    fake.cuda.tls.stream = stream
    with pp.pass_scope(rows, True) as used:
        assert used
        pp._KEPT["pass"].set(pool_mib, pool_mib)  # the pool after the pass: all free again


def test_repro_230y_a_pass_on_the_scheduler_stream_drops_the_pool_the_side_thread_cut(env, caplog):
    import logging

    fake, log = env
    _pass(fake, 4032, 2834, SIDE)
    old = pp._KEPT["pass"]
    for _ in range(29):  # the 29 side passes: the pool is re-used, nothing dropped
        _pass(fake, 3968, 2834, SIDE)
    assert pp._KEPT["pass"] is old and pp.STATS["made"] == 1 and pp.STATS.get("stream_drops", 0) == 0
    n_empty = [e[0] for e in log].count("empty_cache")
    with caplog.at_level(logging.INFO):
        _pass(fake, 4014, 2866, MAIN)  # the 2-request pass, 4014 <= the lend's widest 4032 rows
    assert pp._KEPT["pass"] is not old and pp.STATS["made"] == 2  # RED on the old code: the old pool stayed and the pass cut its own beside it
    assert pp.STATS["stream_drops"] == 1
    assert [e[0] for e in log].count("empty_cache") == n_empty + 1  # its wholly free bytes go back before the pass (the empty after the drop)
    assert any("STREAM-DROP" in r.getMessage() and "4014 rows" in r.getMessage() for r in caplog.records)
    assert pp._POOL_STREAM["h"] == MAIN  # the new pool is cut on the pass's stream: the next pass of this stream re-uses it
    _pass(fake, 4014, 2866, MAIN)
    assert pp.STATS["made"] == 2 and pp.STATS["stream_drops"] == 1


def test_the_230y_numbers_the_credit_assumed_the_pool_the_pass_could_not_use():
    """The decision: pool 3365 MiB, credit 2688, need 677, free 2271. The pass cut 0.7142 x 4014 = 2866 MiB: without the drop it drew 2866 from a card with 2271 free
    (595 MiB short = the OOM); with the drop the 2834 MiB the pool held come back first (5105 free) and the pass draws 2866 -- the credit's own assumption."""
    free, pool_old, cut = 2271 * MIB, 2834 * MIB, int(0.7142 * 4014 * MIB)
    assert cut > free  # no drop: OOM
    assert free + pool_old >= cut + 400 * MIB  # drop: fits beside the near-OOM line


def test_the_same_stream_and_an_unknown_stream_keep_the_pool(env):
    fake, _log = env
    _pass(fake, 4032, 2834, SIDE)
    old = pp._KEPT["pass"]
    _pass(fake, 3968, 2834, SIDE)
    assert pp._KEPT["pass"] is old
    assert pp._widen(3968, None) is False and pp._KEPT["pass"] is old  # stream unknown: no stream rule
    assert pp._widen(3968, SIDE) is False and pp.STATS.get("stream_drops", 0) == 0


def test_a_wider_pass_still_widens_and_is_not_counted_as_a_stream_drop(env):
    fake, _log = env
    _pass(fake, 4032, 2834, SIDE)
    old = pp._KEPT["pass"]
    _pass(fake, 9000, 6000, SIDE)  # wider than the lend's widest: WIDEN as before
    assert pp._KEPT["pass"] is not old and pp.STATS["widened"] == 1 and pp.STATS.get("stream_drops", 0) == 0


def test_notaus_keeps_the_pool_beside_the_new_cut_and_release_forgets_the_stream(env, monkeypatch):
    fake, _log = env
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_STREAM_DROP", "0")
    _pass(fake, 4032, 2834, SIDE)
    old = pp._KEPT["pass"]
    _pass(fake, 4014, 2866, MAIN)
    assert pp._KEPT["pass"] is old and pp.STATS.get("stream_drops", 0) == 0  # as 15913e71a
    assert pp._POOL_STREAM["h"] == MAIN
    pp.release("test")
    assert pp._POOL_STREAM["h"] is None


def test_review_the_legacy_default_stream_is_a_real_stream(env):
    """review 02.11. MUST: a pass on stream 0 (never routed into the pool) after a pool cut on the side stream is a mismatch"""
    fake, _log = env
    _pass(fake, 4032, 2834, SIDE)
    old = pp._KEPT["pass"]
    assert pp._widen(3968, 0) is True and "pass" not in pp._KEPT and pp.STATS.get("stream_drops", 0) == 1
    assert old is not None
