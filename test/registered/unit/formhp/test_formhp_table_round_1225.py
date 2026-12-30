# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-TABLE-ROUND): every change of the expert table names the round from which it holds, every card answers with the round before which it took it over, and the two are compared.

The maps' fingerprints say that all tables are the same in the end. They say nothing about the rounds in between: a card that is a round late or early sums that round with another table than the 5090, one round later everything
agrees, and nobody says a word. Here the answers are counted for as long as the server runs, and one that differs is an ERROR line with the rounds it concerns.

The world is test_formhp_flip_record_stream_1222's: the real host runtime, two real partner runtimes on their threads, the real control channel, exact sums -- so that each count can be held against what was really summed."""
from __future__ import annotations

import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_blind_arm_1225 as BA  # noqa: E402
from test_formhp_flip_record_stream_1222 import _env, fabric_window_pointers, sim, world  # noqa: E402, F401
from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.formhp_placement import TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")
FR = BA.FR


def _flip(world, lib, **kw):  # noqa: F811
    f = BA._flip(world, lib, **kw)
    f.hc.round_fn = lambda: int(f.host.round_no)                             # (formhp_construct)
    return f


def _send(f, cells):
    """The K/V ladder, a switch of an idle server: the 5090's table, then the record; the sender names no round."""
    FC.apply_cells(f.tm, cells)
    f.hc.send(cells, FC.tier_map_digest(f.tm))


def _header(f):
    p = f.w.world.peers[min(f.w.world.peers)]
    return [int(x) for x in FC.hdr_words(p.exchange, f.hc.layout.inbox_header)]


def _wrong(caplog):
    return [m.getMessage() for m in caplog.records if m.getMessage().startswith("FORMHP-TABLE-ROUND WRONG")]


def test_every_way_a_table_changes_is_answered_with_its_round(sim, world, fabric_window_pointers, caplog):  # noqa: F811
    f = _flip(world, sim)
    with caplog.at_level("ERROR"):
        for i in range(2):
            FR._armed(f)
            woken = f.hc.peer_wakes
            _send(f, f.cells(tier=TIER_PEER2 if i else TIER_PEER1))          # without a RUN
            assert _header(f)[2] == FC.KIND_COMMIT | FC.KIND_F_ROUND_ACK and _header(f)[6] == f.host.round_no
            assert f.hc.peer_wakes == woken + 1                              # (a card asleep in front of its next request is let go, as for a record without a round)
            f.settled(f.hc.n_sent)                                           # taken over at once: no round has to come for it
            assert not f.round(3).bad
            woken = f.hc.peer_wakes
            BA._published(f, ahead=2)                                        # in a RUN, at its round
            assert f.hc.peer_wakes == woken                                  # (rounds are on the cards: no foreign write beside their requests)
            assert not f.round(3).bad
            f.edit()
            assert not f.round(3).bad
            f.settled(f.hc.n_sent)
            BA._published(f, ahead=3)                                        # in a RUN that ends first
            assert f.hc.restamp_now()
            f.edit()
            assert not f.round(3).bad
            f.settled(f.hc.n_sent)
    assert f.hc.table_rounds == {"same": 12, "early": 0, "late": 0, "unsaid": 0} and not _wrong(caplog)
    f.w.close()


def test_a_card_that_is_a_round_late_is_named_with_the_round_it_summed_with_the_old_table(sim, world, fabric_window_pointers, caplog):  # noqa: F811
    """The cards armed blind beside a record that the RUN's end made due (test_formhp_blind_arm_1225): what nobody said then."""
    f = _flip(world, sim, tick_s=5.0)
    for gr in f.grs.values():
        gr.reads_stamp = False
    f.round(3)
    BA._published(f, ahead=3)
    r = int(f.host.round_no)
    assert f.hc.restamp_now()
    f.edit()
    with caplog.at_level("ERROR"):
        assert f.round(3, check=False).bad
        assert not f.round(3).bad
        f.settled(1)
    assert f.hc.table_rounds == {"same": 0, "early": 0, "late": 2, "unsaid": 0}
    said = _wrong(caplog)
    assert len(said) == 2 and all(f"before round {r + 1}, the 5090 before round {r} -- round(s) {r}..{r} were summed with the old table on this card" in m for m in said), said


def test_a_card_that_is_a_round_early_is_named(sim, world, fabric_window_pointers, caplog):  # noqa: F811
    f = _flip(world, sim)
    peer = f.w.world.peers[max(f.w.world.peers)]
    fn = peer.control.round_fn
    peer.control.round_fn = lambda: int(fn()) + 1                            # it takes a record over one round before its time; its rounds' numbers are right
    FR._armed(f)
    cells = f.cells(tier=TIER_PEER2)
    f.pending = cells
    f.hc.send(cells, FC.tier_map_digest(f.tm, extra=np.asarray(cells, np.int64)), stamp=int(f.host.round_no) + 1)
    r, t0 = int(f.host.round_no), time.monotonic()
    while not peer.control.n_applied:                                        # (its own look at the inbox finds the record due)
        assert time.monotonic() - t0 < 5.0
        time.sleep(0.002)
    with caplog.at_level("ERROR"):
        assert f.round(3, check=False).bad
        f.edit()
        f.round(3, check=False)
        f.settled(1)
    assert f.hc.table_rounds == {"same": 1, "early": 1, "late": 0, "unsaid": 0}
    assert len(_wrong(caplog)) == 1 and f"changed its expert table before round {r}, the 5090 before round {r + 1} -- round(s) {r}..{r} were summed with the new table" in _wrong(caplog)[0]


@pytest.mark.parametrize("late", [False, True])
def test_the_answer_of_a_v100_that_comes_later_is_compared_with_its_own_records_round(sim, world, fabric_window_pointers, caplog, late):  # noqa: F811
    """``verify`` does not wait for a V100 (``lazy_seats``); its answer is looked at when it is there, maybe behind the next record's."""
    f = _flip(world, sim)
    seat = 1
    f.hc.lazy_seats = f.hc.member_seats = frozenset({seat})
    f.host.after_layer0 = lambda: None                                       # (this test asks itself)
    peer = f.w.world.peers[sorted(f.w.world.peers)[seat]]
    real, open_ = peer.control.apply_pending, []
    peer.control.apply_pending = lambda: real() if open_ else 0              # the card is busy: it does not get to its boundary's records
    if not late:
        FR._armed(f)
    cells = f.cells(tier=TIER_PEER1)                                         # (between the 5090 and the 3080: the sums do not depend on the V100)
    r = int(f.host.round_no)
    _send(f, cells)
    with caplog.at_level("ERROR"):
        if late:
            f.round(3)
            t0 = time.monotonic()
            while not f.hc.verify(block=False):
                assert time.monotonic() - t0 < 5.0
                time.sleep(0.002)
            assert f.hc._late and f.hc.table_rounds == {"same": 1, "early": 0, "late": 0, "unsaid": 0}
        open_.append(1)
        f.round(3)
        t0 = time.monotonic()
        while not f.hc.acked() and time.monotonic() - t0 < 5.0:
            time.sleep(0.002)
        f.hc.verify(block=False)
        f.hc._check_late()
    want = {"same": 1, "early": 0, "late": 1, "unsaid": 0} if late else {"same": 2, "early": 0, "late": 0, "unsaid": 0}
    assert f.hc.table_rounds == want and not f.hc._late and not f.hc._late_from, f.hc.table_rounds
    if late:
        assert len(_wrong(caplog)) == 1 and f"seat {seat} " in _wrong(caplog)[0] and f"the 5090 before round {r} " in _wrong(caplog)[0]


def test_another_map_is_still_a_divergence_and_a_refusal_a_refusal(sim, world, fabric_window_pointers):  # noqa: F811
    f = _flip(world, sim)
    d = bytes(range(8))
    assert f.hc._round_said(0, 1, 1, 7, bytes([255] * 8), d) == bytes([255] * 8)       # (what verify and _check_late raise on)
    assert f.hc._round_said(0, 1, 1, 7, FC.NACK_FP, d) == FC.NACK_FP
    assert f.hc.table_rounds is None
    assert f.hc._round_said(0, 1, 1, 7, d, d) == d and f.hc.table_rounds["unsaid"] == 1                    # a card that names no round
    f.w.close()


@pytest.mark.parametrize("why", ["switched off", "stamps off", "no round source", "forbidden", "a card without rounds", "lanes", "a V100 beside the rank world", "the trial ended", "a PF2b swap", "round 0"])
def test_who_must_not_or_cannot_name_a_round_sends_the_old_record(sim, world, fabric_window_pointers, monkeypatch, why):  # noqa: F811
    f = _flip(world, sim)
    hc, kw = f.hc, {}
    if why == "switched off":
        monkeypatch.setenv(FC.TABLE_ROUND_ENV, "0")
    elif why == "stamps off":
        monkeypatch.setenv("FLLIPER_FORMHP_ROUND_STAMP", "0")
    elif why == "no round source":
        hc.round_fn = None
    elif why == "forbidden":
        hc.stamp_forbidden = "hand-back"
    elif why == "a card without rounds":
        hc.peers_stamp_ok = False
    elif why == "lanes":
        hc.gate = lambda: None
    elif why == "a V100 beside the rank world":
        hc.lazy_seats = frozenset({1})
    elif why == "the trial ended":
        hc.round_trial_off = "seat 1 says round 5, the host round 6"
    elif why == "a PF2b swap":
        kw["job"] = FC.PF2B_COMMIT_JOB
    elif why == "round 0":
        hc.round_fn = lambda: 0
    FR._armed(f)
    cells = f.cells()
    FC.apply_cells(f.tm, cells)
    hc.send(cells, FC.tier_map_digest(f.tm), **kw)
    words = _header(f)
    assert words[2] == FC.KIND_COMMIT and words[6] == words[7] == 0 and hc._holds_from is None
    hc.lazy_seats = frozenset()
    f.settled(1)
    assert hc.table_rounds is None
    f.w.close()


def test_a_strict_record_is_the_senders_own_and_not_counted_twice(sim, world, fabric_window_pointers):  # noqa: F811
    f = _flip(world, sim)
    FR._armed(f)
    f.switch_during(3, 1)
    f.round(3)
    f.settled(1)
    assert f.hc.round_acks_ok == 2 and f.hc.table_rounds is None
    f.w.close()


def test_the_round_that_comes_next_is_the_senders_word_at_a_pause(sim, world, fabric_window_pointers):  # noqa: F811
    """At a pause Python's own count may still lie behind the engine's: the sender says which round waits there."""
    f = _flip(world, sim)
    BA._published(f, ahead=3)
    r = int(f.host.round_no)
    f.hc.round_fn = lambda: r - 1
    assert f.hc.restamp_now(r)
    f.edit()
    assert not f.round(3).bad
    f.settled(1)
    assert f.hc.table_rounds == {"same": 2, "early": 0, "late": 0, "unsaid": 0}
    f.w.close()


@pytest.mark.parametrize("in_front", [True, False])
def test_a_switch_that_goes_out_at_a_pause_with_a_round_still_to_begin_is_named(sim, world, fabric_window_pointers, caplog, in_front):  # noqa: F811
    """A pause that is reached has rounds in front of it that the 5090 launched and the other cards have not begun (test_formhp_flip_pause_1226). ``in_front``: the record is made due there, as it once was; else behind them
    (``RunDriver.post_flush``)."""
    f = _flip(world, sim)
    BA._published(f, ahead=3)
    r = int(f.host.round_no)                                                 # launched with the old table; the pause waits in front of the next one
    with caplog.at_level("ERROR"):
        if in_front:
            assert f.hc.restamp_now(r + 1)
            assert f.round(3, check=False).bad                               # experts that are nobody's in it
        else:
            assert not f.round(3).bad
            assert f.hc.restamp_now(r + 1)
        f.edit()                                                             # (the 5090's own edit lies behind what it launched, either way)
        assert not f.round(3).bad
        f.settled(1)
    said = _wrong(caplog)
    assert f.hc.table_rounds == {"same": 0 if in_front else 2, "early": 2 if in_front else 0, "late": 0, "unsaid": 0} and len(said) == (2 if in_front else 0)
    assert all(f"changed its expert table before round {r}, the 5090 before round {r + 1} -- round(s) {r}..{r} were summed with the new table" in m for m in said), said
    f.w.close()


def test_the_switch_is_live_and_the_summary_carries_the_counts():
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    assert FC.TABLE_ROUND_ENV in SW.NAMES and FC.table_round_on()
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.commit_ev_stats = {k: 0 for k in ("ev1", "sync1", "ev2", "sync2", "fences", "fence_ms")}
    d.control = types.SimpleNamespace(table_rounds={"same": 40, "early": 1, "late": 2, "unsaid": 3})
    assert ",table_rounds=40/1/2/3" in d._commit_ev_fmt()
    d.control.table_rounds = None
    assert "table_rounds" not in d._commit_ev_fmt()
