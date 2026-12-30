# SPDX-License-Identifier: Apache-2.0
"""formhp-v100ack-1111: the host prints the ack latency PER SEAT from the peers' ACK-TS (HostControl._ack_lat_line). One line per PREPARE / LAND, a COMMIT only when slow
or among the first few; seats without a usable ACK-TS are counted, not printed; independent of the feature-effect side; never raises."""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _hc(kind, n_sent=490, t_sent=1000.0):
    h = object.__new__(fc.HostControl)
    h.t_sent, h.n_sent, h.last_kind = t_sent, n_sent, kind
    return h


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if "ACK-LAT" in r.getMessage()]


def test_a_prepare_line_names_every_seats_latency(caplog):
    h = _hc(fc.KIND_PREPARE)
    with caplog.at_level(logging.INFO, logger=fc.__name__):
        h._ack_lat_line({0: 1000.012, 1: 1000.015, 2: 1004.501, 3: 1004.52})       # the two V100 seats at 4.5 s: the number the log lacked
    ls = _lines(caplog)
    assert len(ls) == 1
    assert "record 490 PREPARE" in ls[0] and "seat0=12.0" in ls[0] and "seat2=4501.0" in ls[0] and "seat3=4520.0" in ls[0] and "unusable=0" in ls[0], ls


def test_b_unusable_seats_are_counted_not_printed(caplog):
    h = _hc(fc.KIND_LAND)
    with caplog.at_level(logging.INFO, logger=fc.__name__):
        h._ack_lat_line({0: 1000.02, 1: None, 2: None})
        h._ack_lat_line({0: None})                                                   # nothing usable: no line
    ls = _lines(caplog)
    assert len(ls) == 1 and "LAND" in ls[0] and "seat0=20.0" in ls[0] and "seat1" not in ls[0] and "unusable=2" in ls[0]


def test_c_a_commit_is_logged_only_when_slow_or_among_the_first(caplog):
    h = _hc(fc.KIND_COMMIT)
    with caplog.at_level(logging.INFO, logger=fc.__name__):
        for _ in range(fc.ACK_LAT_FIRST):
            h._ack_lat_line({0: 1000.005})
        n_first = len(_lines(caplog))
        h._ack_lat_line({0: 1000.005})                                               # fast and past the first records: silent
        n_fast = len(_lines(caplog))
        h._ack_lat_line({0: 1000.005, 1: 1000.0 + (fc.ACK_LAT_SLOW_MS + 5) / 1e3})   # slow: logged
    assert n_first == fc.ACK_LAT_FIRST and n_fast == n_first and len(_lines(caplog)) == n_first + 1


def test_d_book_prints_the_line_without_the_feature_effect_side_and_never_raises(monkeypatch, caplog):
    h = _hc(fc.KIND_PREPARE)
    monkeypatch.setattr(fc, "_ack_fe", lambda: None)                                  # no feature-effect: the old _ack_book returned before anything
    with caplog.at_level(logging.INFO, logger=fc.__name__):
        h._ack_book({0: 1000.03})
    assert len(_lines(caplog)) == 1
    h2 = object.__new__(fc.HostControl)                                               # a broken double: no t_sent -> the instrument stays silent, no raise
    h2._ack_lat_line({0: 1.0})
    h2._ack_book({0: 1.0})


def test_e_mutant_without_the_call_in_ack_book_prints_nothing(monkeypatch, caplog):
    h = _hc(fc.KIND_PREPARE)
    monkeypatch.setattr(fc, "_ack_fe", lambda: None)
    monkeypatch.setattr(fc.HostControl, "_ack_lat_line", lambda self, ts: None)       # the mutant: _ack_book does not print
    with caplog.at_level(logging.INFO, logger=fc.__name__):
        h._ack_book({0: 1000.03})
    assert not _lines(caplog)
