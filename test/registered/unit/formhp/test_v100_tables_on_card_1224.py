# SPDX-License-Identifier: Apache-2.0
"""v100-1224: the minute's look at a V100 reads its two tables back from the card. Before, every record wrote every layer it named anew: a wrong entry was gone a moment later and nobody heard of it. Now a record
writes what changes, so an entry that is wrong -- a store of another stream that came late, a writer nobody knows of -- has to be found: named, and written again at the next round boundary. What a record has just
written and the card has not carried out yet is no difference: the same entries have to say the same wrong thing a second time."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_v100_record_rows_1224 as RR  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_copies as VC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
sim, cards = RR.sim, RR.cards
HOST, P1, VB = RR.HOST, RR.P1, RR.VB


def _said(caplog, level):
    return [r.getMessage() for r in caplog.records if VC.MARK in r.getMessage() and r.levelname == level]


def _boundary(c):
    """The member's round boundary as the runtime runs it: the lane has its own thread, so nothing else is done here."""
    BP._PEER[id(c.data)] = NS(_poller=object())
    try:
        BP.peer_tick(c.data)
    finally:
        del BP._PEER[id(c.data)]


@pytest.mark.parametrize("way", ["1", "0"])
def test_records_of_every_kind_leave_what_was_written(cards, monkeypatch, way):
    monkeypatch.setenv(RR.ENV, way)
    c = cards()
    h = RR.Trades(c, 3, asks=True)
    for _ in range(6):
        h.trade()
        h.swing(4)
        c.look(), c.look()
        h.settle()
        h.read()
        assert VC.on_card(c.lane) == {}
    assert h.switched >= 8


def test_a_wrong_entry_is_named_the_second_time_and_written_again(cards, monkeypatch, caplog):
    monkeypatch.setenv(RR.ENV, "1")
    c = cards()
    assert c.record((0, 60, HOST, 3, -1), (4, 61, P1, 4, -1)) is None
    g, ids = RR.tables(c)
    c.x.g2l[2, 5], c.x.g2l[4, 200], c.pass_._id_table[1][3] = -1, 7, 99
    c.lane._look_at = 0.0
    with caplog.at_level("INFO"):
        assert VC.look(c.lane, now=100.0) is None and not _said(caplog, "ERROR") and not c.data.__dict__.get("_to_rewrite")
        assert VC.look(c.lane, now=100.0 + VC.AGAIN_S - 0.01) is None
        got = VC.look(c.lane, now=100.0 + VC.AGAIN_S)
    assert got["differs"] == 3
    (err,), (line,) = _said(caplog, "ERROR"), _said(caplog, "INFO")
    assert "3 entries say something else than was written there" in err and "layer 2, expert 5: -1 instead of 5" in err and "layer 4, expert 200: 7 instead of -1" in err and "layer 1, row 3: 99 instead of 3" in err
    assert line.endswith("; its tables on the card: 3 entries differ")
    _boundary(c)
    now = RR.tables(c)
    assert np.array_equal(now[0], g) and all(np.array_equal(now[1][l], ids[l]) for l in ids) and VC.on_card(c.lane) == {}
    assert not c.data.__dict__.get("_to_rewrite")
    caplog.clear()
    with caplog.at_level("INFO"):
        assert VC.look(c.lane, now=1e6)["differs"] == 0
    assert not _said(caplog, "ERROR") and _said(caplog, "INFO")[0].endswith("; its tables on the card: as written")


def test_what_is_still_on_its_way_is_no_difference(cards, monkeypatch, caplog):
    """A record's copies the card has not carried out at the first look, others at the second: no entry says the same wrong thing twice."""
    monkeypatch.setenv(RR.ENV, "1")
    c = cards()
    c.lane._look_at = 0.0
    c.x.g2l[2, 5] = -1
    with caplog.at_level("INFO"):
        assert VC.look(c.lane, now=100.0) is None
        c.x.g2l[2, 5], c.x.g2l[3, 6] = 5, -1
        got = VC.look(c.lane, now=100.0 + VC.AGAIN_S)
    assert got["differs"] == 0 and not _said(caplog, "ERROR") and not c.data.__dict__.get("_to_rewrite")
    c.lane._look_at = 0.0
    with caplog.at_level("INFO"):                               # (3, 6) again and again: now it is the first of two
        assert VC.look(c.lane, now=200.0) is None and VC.look(c.lane, now=200.0 + VC.AGAIN_S)["differs"] == 1


def test_a_boundary_without_a_finding_writes_nothing(cards, monkeypatch):
    c = cards()
    monkeypatch.setattr(VC, "rewrite", lambda hooks: pytest.fail("nothing was found wrong"))
    _boundary(c)


def test_a_loader_without_the_tables_is_looked_at_as_before(cards, monkeypatch):
    c = cards()
    del c.data._hooks
    assert VC.on_card(c.lane) == {}
    c.lane._look_at = 0.0
    assert VC.look(c.lane, now=5.0)["differs"] == 0
