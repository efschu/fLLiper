# SPDX-License-Identifier: Apache-2.0
"""The copies of experts in host RAM go behind the rounds that may read them, and nobody waits for that (formhp_kv_elastic.HostKvElastic._release_round_ends).

A recorded round reads the experts nobody has on a card out of the rows the tables named when it was launched. A swap takes an expert out of such a row while the round is on the card; with host RAM short the row was
given back at the next tick, and the round's last layers read zero pages. Now the rows go one round later. The release runs on the scheduler's thread, so it may not stand: it asks whether the mark has passed, and swaps,
rooms and rounds go on in between.

The executor and its tables are the server's own (the world of test_formhp_hostram_1027); the card is a queue of rounds, each reads its rows at its END, and whoever waits for one raises."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_hostram_1027 import C, H, P1, _host_bytes_match, _reset_boot, _world  # noqa: E402,F401

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ROW = 9                                                      # a reserve row of its own in every layer; experts 6 and 7 live on a partner card and come and go


def _stands(*_a, **_k):
    raise AssertionError("the scheduler's thread stands and waits for a round")


class Server:
    def __init__(self, monkeypatch, tight=True):
        monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: None)
        self.w = _world()
        self.ex, self.store, self.t = self.w.ex, self.w.store, 100.0
        for l in range(self.w.L):
            assert len(self.store.cpu[l]) == ROW
            self.store.cpu[l].append(types.SimpleNamespace(v=-1.0, _reserve=True, _filled=False))
        self.sent = self.launched = self.done = 0
        self.rounds, self.wrong, self.held = [], [], []
        self.ex.forward_stream = types.SimpleNamespace(record_event=self._mark)
        self.ex.records = lambda: self.sent
        self.ex.hold = lambda on: self.held.append(bool(on))
        if tight:                                            # less host RAM than the account wants to keep: a copy nobody needs goes at the next look
            self.ex.host_konto = types.SimpleNamespace(avail=lambda: 0, floor_bytes=1 << 20, note_post=lambda *a: None)

    # -- the card -------------------------------------------------------------------------------------------------------------------
    def _mark(self, _event):
        at = self.launched
        return types.SimpleNamespace(query=lambda: self.done >= at, synchronize=_stands, wait=_stands)

    def launch(self):
        """A round goes onto the card and reads, by its end, the rows the tables name now."""
        m = self.ex.mirror
        self.rounds.append([(l, int(e), int(m.cpu_row[l, e])) for l in range(self.w.L) for e in np.nonzero(np.asarray(m.tier_of[l]) == C)[0]])
        self.launched += 1

    def end(self):
        for l, e, r in self.rounds.pop(0):
            if self.store.cpu[l][r].v != float(e):
                self.wrong.append((l, e, r, self.store.cpu[l][r].v))
        self.done += 1

    # -- the swaps: every change of the tables is a record --------------------------------------------------------------------------
    def _cell(self, l, e, tier, slot, row):
        m = self.ex.mirror
        m.tier_of[l, e], m.slot_of[l, e], m.cpu_row[l, e] = tier, slot, row
        for t, v in ((self.w.live.tier_of, tier), (self.w.live.slot_of, slot), (self.w.live.cpu_row, row)):
            t[l, e] = v
        self.sent += 1

    def to_ram(self, l, e, r, write=True):
        self.ex.holder[l].pop(r, None)
        if write:
            self.store.write(C, l, r, 1000 * l + float(e))
        self._cell(l, e, C, -1, r)

    def to_card(self, l, e, slot=5):
        self._cell(l, e, P1, slot, -1)

    def tick(self, dt=1.0):
        self.t += dt
        return self.ex.release_reserve(now=self.t, hold_s=5.0, every_s=1e9)

    def ask(self):
        """The host account asks: the rows are looked at anew."""
        self.ex.host_give_request(1)
        return self.tick()


def _a_swap_beside_a_round(s):
    s.to_ram(0, 6, ROW)
    s.launch()                                               # it reads expert 6 out of the row
    s.to_card(0, 6)                                          # .. and the swap takes the expert out of it: nobody names the row now


def test_a_row_goes_behind_the_round_that_reads_it(monkeypatch):
    s = Server(monkeypatch)
    _a_swap_beside_a_round(s)
    rep = s.ask()
    assert rep["rows"] == 0 and "still on the card" in rep["skipped"] and not s.store.released
    assert "still on the card" in s.tick()["skipped"]        # asked again at every tick
    s.end()
    assert not s.wrong, f"the round has read rows that were given back: {s.wrong}"
    rep = s.tick()
    assert rep["rows"] > 0 and not rep["skipped"] and (0, ROW) in s.store.released


def test_without_the_mark_the_round_reads_zero_pages(monkeypatch):
    """What the case above is worth."""
    s = Server(monkeypatch)
    monkeypatch.setattr(ke.HostKvElastic, "_release_round_ends", lambda self, cand: "")
    _a_swap_beside_a_round(s)
    assert s.ask()["rows"] > 0 and (0, ROW) in s.store.released
    s.end()
    assert s.wrong == [(0, 6, ROW, -999.0)]


def test_swaps_rooms_and_rounds_go_on_while_rows_wait(monkeypatch):
    """Two rounds are always on the card and every one of them brings a swap; a room is lent and given back in between. Nobody stands, the swaps are never told to hold, and the rows go as soon as one round has passed
    without a swap -- while the next ones run."""
    s = Server(monkeypatch)
    s.launch()
    _a_swap_beside_a_round(s)
    s.ask()
    for k in range(12):
        s.launch()
        (s.to_ram if k % 2 else s.to_card)(1, 7, *((ROW,) if k % 2 else (1,)))
        if k == 5:
            held, grown = list(s.held), s.ex.grow(7000)      # the room of a prompt: the executor's own change of the tables
            s.sent += 1
            assert grown.demoted == 6 and s.held in (held, held + [False])
        rep = s.tick()
        assert rep["rows"] == 0 and rep["skipped"]
        s.end()
        assert not s.wrong and len(s.rounds) == 2
    assert s.launched == 14 and True not in s.held
    gone = []
    for _ in range(4):                                       # no swap from here on, the rounds do not stop
        s.launch()
        gone.append((s.tick() or {"rows": 0})["rows"])
        s.end()
        assert len(s.rounds) == 2
    assert not s.wrong and sum(gone) > 0 and (0, ROW) in s.store.released, gone
    _host_bytes_match(s.w)


def test_a_row_that_came_and_went_in_between_waits_for_its_last_reader(monkeypatch):
    """Named again without a write (an expert goes onto the copy that lies there) and dropped again before the first mark was looked at: the round launched in between reads the row."""
    s = Server(monkeypatch)
    _a_swap_beside_a_round(s)
    s.ask()                                                  # the mark behind the first round
    s.end()
    s.to_ram(0, 6, ROW, write=False)
    s.launch()
    s.to_card(0, 6)
    rep = s.tick()
    assert rep["rows"] == 0 and "still on the card" in rep["skipped"]
    s.end()
    assert not s.wrong and s.tick()["rows"] > 0


def test_the_mark_stands_while_the_partners_have_not_answered_yet(monkeypatch):
    """A swap is acknowledged some three rounds behind its record, and where swaps are densest the next one comes two rounds later. The mark is set at the record: when everything else says yes it has passed."""
    s = Server(monkeypatch)
    _a_swap_beside_a_round(s)
    s.ask()
    s.end()
    s.launch()
    s.to_ram(1, 7, ROW)
    s.to_card(1, 7)
    s.ex.quiet = lambda: False
    assert "busy" in s.tick()["skipped"] and not s.store.released
    s.launch()
    s.end()                                                  # the round of that time is over, a newer one runs
    s.ex.quiet = lambda: True
    assert s.tick()["rows"] > 0 and not s.wrong and len(s.rounds) == 1


def test_a_row_the_tables_drop_behind_their_record_gets_a_mark_of_its_own(monkeypatch):
    """A land is announced to the partners first and the host's tables take its cells at a later round's head: the row goes out of them without a new record."""
    s = Server(monkeypatch)
    s.to_ram(0, 6, ROW)
    s.sent += 1                                              # the land that takes expert 6 out of the row is announced
    s.launch()
    s.ask()                                                  # other rows are free: a mark behind this round
    s.end()
    s.launch()                                               # reads the row still
    s.to_card(0, 6)
    s.sent -= 1                                              # .. the tables take the land's cells, nothing is sent for that
    rep = s.ask()
    assert rep["rows"] == 0 and "still on the card" in rep["skipped"]
    s.end()
    assert not s.wrong and s.tick()["rows"] > 0 and (0, ROW) in s.store.released


def test_a_row_somebody_took_meanwhile_stays(monkeypatch):
    s = Server(monkeypatch)
    _a_swap_beside_a_round(s)
    s.ask()
    s.end()
    s.to_ram(0, 7, ROW)
    for _ in range(3):
        s.tick()
    assert not s.wrong and s.store.released and (0, ROW) not in s.store.released and s.store.cpu[0][ROW].v == 7.0


def test_every_record_is_counted_and_nobody_waits_in_the_code():
    import inspect

    assert "ex.records = lambda: int(getattr(ctl, \"n_sent\"" in inspect.getsource(ke.build_for_host)
    src = inspect.getsource(ke.HostKvElastic._release_round_ends).split('"""')[2]
    assert ".query()" in src and "synchronize" not in src and ".wait" not in src and "hold" not in src and "lock" not in src
    rel = inspect.getsource(ke.HostKvElastic.release_reserve)
    assert rel.count("self._release_round_ends(") == 2 and rel.count("self._release_piece(") == 2      # in front of both ways to a release


@pytest.mark.parametrize("hold", [5.0])
def test_with_ram_to_spare_nothing_changes(monkeypatch, hold):
    """Behind the hold the round is long over: the same rows at the same tick as ever."""
    s = Server(monkeypatch, tight=False)
    s.launch()
    s.end()
    assert s.ex.release_reserve(now=0.0, hold_s=hold, every_s=0.0)["candidates"] == 0
    rep = s.ex.release_reserve(now=hold + 1.0, hold_s=hold, every_s=0.0)
    assert rep["rows"] == 12 and not rep["skipped"]
