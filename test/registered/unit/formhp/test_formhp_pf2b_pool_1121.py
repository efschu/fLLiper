# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (4): the host side of a raw fill (formhp_pf2b_pool.RawFill) -- a burst of form records onto one card's lane.

The episode's placement and its put-back are the same act: many records, one card. Pinned on the REAL lane board and the REAL 3080 loader (toy arena
blocks, CPU): every record lands in its row, the burst never asks more of the ring than its window nor more of the lane than its free slots, a record
that still has to be read from the file does not hold the others, and what could not land is named.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_rawland_1121 as RL  # noqa: E402
from flliper.srt import formhp_pf2b_pool as PO  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402

REC = RL.REC


class _Store:
    """The form ring as the host sees it: record k of the toy ring is expert (k // 4, k % 4). ``slow`` = keys whose first ask starts a background
    read (not ready); ``bad`` = keys without a readable record."""

    def __init__(self, slow=(), bad=()):
        self.slow, self.bad = set(slow), set(bad)
        self.asked, self.leased, self.held = [], [], []

    @staticmethod
    def k(key):
        return int(key[0]) * 4 + int(key[1])

    def ready_or_prefetch(self, keys):
        key = tuple(keys[0])
        self.asked.append(key)
        if key in self.slow:
            self.slow.discard(key)
            return False
        return True

    def lease(self, keys):
        out = []
        for key in keys:
            key = tuple(key)
            self.leased.append(key)
            out.append(None if key in self.bad else (self.k(key) * REC, REC))
        return out

    def hold(self, layer, expert, holder):
        self.held.append(((int(layer), int(expert)), holder))


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.010
        return self.t


def _items():
    # the records of layer 0 and 1 (experts 0..3) into rows 0..3 of layer 2 and rows 2..5 of layer 1: 8 rows of other layers
    return [(0, e, 2, e) for e in range(4)] + [(1, e, 1, 2 + e) for e in range(4)]


def _want(items):
    return {(dl, dr): [_Store.k((sl, se)) + 1] * REC for sl, se, dl, dr in items}


def _check_rows(r, items, skip=()):
    for (dl, dr), want in _want(items).items():
        if (dl, dr) in skip:
            continue
        assert r.blocks[dl].w[dr].tolist() == want, f"layer {dl} row {dr} does not carry its record"


def test_a_burst_lands_every_record_in_its_row_and_reports_the_pace(monkeypatch):
    r = RL._rig(monkeypatch)
    st = _Store()
    f = PO.RawFill(r.board, 0, st, window=64, gid=7, clock=_Clock())
    assert f.submit(_items()) == 8
    out = f.wait(5.0, step=r.pl.at_round)
    assert out["done"] == 8 and out["failed"] == 0 and out["open"] == 0 and out["waiting"] == 0 and not out["timed_out"]
    _check_rows(r, _items())
    assert r.data._shadow == {} and r.pl.raw_done == 8, "the fill booked a row"
    assert out["mib"] == pytest.approx(8 * REC / (1 << 20)) and out["wall_ms"] > 0 and out["gib_s"] > 0
    assert [k for k, _h in st.held] == [(sl, se) for sl, se, _dl, _dr in _items()] and all(h.query() for _k, h in st.held)
    line = f.line("FILL", "3080a")
    assert line.startswith("FORMHP-PF2B-LAYERBOUND FILL card=3080a seat=0 rows=8 done=8 failed=0") and "first_failures" not in line


def test_never_more_than_the_window_asked_of_the_ring_and_unanswered(monkeypatch):
    r = RL._rig(monkeypatch)
    f = PO.RawFill(r.board, 0, _Store(), window=3)
    f.submit(_items())
    worst = 0
    for _ in range(40):
        done = f.pump()
        worst = max(worst, len(f._open))
        assert len(f._open) <= 3
        r.pl.at_round()
        if done:
            break
    assert f.finished() and worst == 3 and f.result()["done"] == 8
    _check_rows(r, _items())


def test_never_more_than_the_lanes_free_command_slots(monkeypatch):
    r = RL._rig(monkeypatch)
    small = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 4) // 8, np.int64), 1, 4, create=True)       # a lane of 4 command slots
    pl = RL.BP.PeerBufferLoader(r.data, small, 0, r.ring, stream=None)
    f = PO.RawFill(small, 0, _Store(), window=64)
    f.submit(_items())
    out = f.wait(5.0, step=pl.at_round)
    assert out["done"] == 8 and out["lane_full"] >= 1
    _check_rows(r, _items())


def test_a_record_still_being_read_does_not_hold_the_ones_behind_it(monkeypatch):
    r = RL._rig(monkeypatch)
    st = _Store(slow={(0, 0), (1, 1)})
    f = PO.RawFill(r.board, 0, st, window=64)
    f.submit(_items())
    f.pump()                                               # the first pass: the two slow ones are being read, the six others are on the lane
    assert f.stats["posted"] == 6 and f.stats["ring_waits"] == 2 and [it.state for it in f.items][:2] == [PO.WAIT, PO.POSTED]
    out = f.wait(5.0, step=r.pl.at_round)
    assert out["done"] == 8 and out["ring_waits"] == 2
    _check_rows(r, _items())


def test_a_record_the_ring_cannot_give_is_named_and_the_rest_lands(monkeypatch):
    r = RL._rig(monkeypatch)
    f = PO.RawFill(r.board, 0, _Store(bad={(1, 2)}), window=64)
    f.submit(_items())
    out = f.wait(5.0, step=r.pl.at_round)
    assert out["done"] == 7 and out["failed"] == 1 and out["open"] == 0
    assert f.failures() == ["(1, 2) -> layer 1 row 4: the form ring has no readable record of it"]
    _check_rows(r, _items(), skip={(1, 4)})
    assert int(r.blocks[1].w[4].sum()) == 0                # nothing was written to the row of the missing record
    assert "first_failures=" in f.line("FILL", "3080a")


def test_a_row_the_cards_gate_refuses_is_named_with_the_cards_word(monkeypatch):
    r = RL._rig(monkeypatch, bad={(2, 3)})                 # the scale gate of layer 2 row 3 says no
    f = PO.RawFill(r.board, 0, _Store(), window=64)
    f.submit(_items())
    out = f.wait(5.0, step=r.pl.at_round)
    assert out["done"] == 7 and out["failed"] == 1
    assert f.failures() == [f"(0, 3) -> layer 2 row 3: the card answered FAIL (aux {LN.AUX_GATE})"]


def test_a_card_that_does_not_answer_ends_the_wait_by_its_deadline_not_by_a_hang(monkeypatch):
    r = RL._rig(monkeypatch)
    clk = _Clock()
    f = PO.RawFill(r.board, 0, _Store(), window=64, clock=clk)
    f.submit(_items()[:3])
    out = f.wait(0.2, step=lambda: None)                   # nobody serves the lane
    assert out["timed_out"] and out["done"] == 0 and out["open"] == 3 and out["posted"] == 3
    out = f.wait(5.0, step=r.pl.at_round)                  # the card comes: the same burst finishes
    assert not out["timed_out"] and out["done"] == 3


def test_fill_and_put_back_are_the_same_act_and_leave_the_rows_as_they_were(monkeypatch):
    r = RL._rig(monkeypatch)
    for row in range(4):                                   # the decode's content of layer 2: its own experts 0..3 (records 8..11)
        r.blocks[2].w[row].copy_(r.ring[(8 + row) * REC: (9 + row) * REC])
    before = r.blocks[2].w.clone()
    fill = PO.RawFill(r.board, 0, _Store(), window=64, gid=1)
    fill.submit([(0, e, 2, e) for e in range(4)])
    assert fill.wait(5.0, step=r.pl.at_round)["done"] == 4 and not torch.equal(r.blocks[2].w, before)
    back = PO.RawFill(r.board, 0, _Store(), window=64, gid=2)
    back.submit([(2, e, 2, e) for e in range(4)])
    assert back.wait(5.0, step=r.pl.at_round)["done"] == 4
    assert torch.equal(r.blocks[2].w, before) and r.data._shadow == {} and r.data._shadow_at == {}


def test_an_empty_burst_is_finished_at_once():
    f = PO.RawFill(object(), 0, object())
    assert f.finished() and f.result()["n"] == 0 and f.result()["gib_s"] == 0.0


def test_a_direct_burst_reads_through_its_own_lease_and_lets_the_readers_run_ahead(monkeypatch):
    """formhp-pf2b-layerbound-1121 (14): the caller of an episode's placement has nothing else to do -- it never asks-and-skips (device Z1B40: 0.28 GiB/s per card,
    501 032 ring waits in 2106 pumps), its lease reads the record and the ring's background readers are told the records in front of it."""
    r = RL._rig(monkeypatch)
    st = _Store(slow={(0, 0), (1, 1)})                   # "slow" = not in the ring yet: a polled burst would wait for them
    ahead = []
    st.prefetch = lambda keys, limit=None: ahead.append((list(keys), limit)) or len(keys)
    f = PO.RawFill(r.board, 0, st, window=64, direct=True, ahead=4)
    f.submit(_items())
    f.pump()
    assert f.stats["posted"] == 8 and f.stats["ring_waits"] == 0 and st.asked == [], "a direct burst asked the ring and skipped"
    assert ahead and ahead[0][0] == [(0, 1), (0, 2), (0, 3), (1, 0)] and ahead[0][1] == 4, "the records IN FRONT of the one this thread reads"
    assert {k for ks, _l in ahead for k in ks} == {(sl, se) for sl, se, _dl, _dr in _items()[1:]} and all(len(k) <= 4 for k, _l in ahead)
    out = f.wait(5.0, step=r.pl.at_round)
    assert out["done"] == 8 and out["failed"] == 0
    _check_rows(r, _items())
