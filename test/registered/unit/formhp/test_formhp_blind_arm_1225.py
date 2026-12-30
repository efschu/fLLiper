# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-HELD-RECORD): a card that is armed beside a record for a LATER round sees it when the host makes it due at once.

A switch in a decode RUN goes out two rounds ahead, stamped for its round. When the RUN ends or pauses before that round, the host makes the record due at once (``HostControl.restamp_now``) and turns its own table over at the
same moment. The cards were armed for the very next round already -- "blind": told not to watch the inbox, because the kernel could not read a stamp once. It can (nemochonk-1222), the arming did not know. A request that came
before the card's Python looked at the inbox (every 2 ms) was computed with the OLD table while the host sent it by the new one: an expert that moved to the card counted nowhere, one that left it twice, and nobody said a word --
the card's table is right one round later.

The world is test_formhp_flip_record_stream_1222's: the real host runtime, two real 3080 runtimes on their threads, the real control channel, the armed wait compiled from the kernel's own source; every round's sums are exact."""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_flip_record_stream_1222 as FR  # noqa: E402
from test_formhp_flip_record_stream_1222 import _env, fabric_window_pointers, sim, sim_mutant, world  # noqa: E402, F401
from flliper.srt.formhp_placement import TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
pg = FR.pg


def _flip(world, lib, tick_s=0.3):  # noqa: F811
    """The cards of a start: armed ahead, their kernel watches the inbox. ``tick_s``: how long until their Python looks by itself -- 2 ms on the device, and a request may come at any moment of them."""
    f = FR.Flip(world, lib)
    for gr in f.grs.values():
        gr.reads_stamp = pg.reads_stamp(lib)
        gr.liveness_every_s = tick_s
    f.round(3)                                                               # (armed anew with it)
    return f


def _published(f, ahead=2, **kw):
    """A switch as a RUN sends it: during a round, for the head ``ahead`` rounds on, without the round's word in the ack. -> its cells"""
    cells = f.cells(**kw)
    f.pending = cells

    def send():
        f.hc.send(cells, FC.tier_map_digest(f.tm, extra=np.asarray(cells, np.int64)), stamp=int(f.host.round_no) + ahead)

    assert not f.round(3, at={1: send}).bad                                  # on the old table, everywhere
    FR._armed(f)                                                             # .. and every card is armed for the next round, the record in its inbox
    return cells


@pytest.mark.parametrize("tier", [TIER_PEER1, TIER_PEER2])
def test_the_run_ends_before_the_records_round_and_the_next_round_comes_at_once(sim, world, fabric_window_pointers, tier):  # noqa: F811
    f = _flip(world, sim)
    for i in range(3):
        _published(f, ahead=3, tier=tier)
        assert f.hc.restamp_now()                                            # the RUN's end: due at once
        f.edit()                                                             # .. and the host's own table turns over with it
        res = f.round(3, check=False)                                        # the next round's first request, before any card's Python has looked
        assert not res.bad, f"switch {i}: {len(res.bad)} of 6 layers of the next round were summed with two tables"
        f.spoil_vacated()
        f.settled(i + 1)
        assert not f.round(3).bad
    f.w.close()


def test_a_pause_of_the_run_is_no_other_case_and_the_counter_names_what_it_saved(sim, world, fabric_window_pointers, caplog):  # noqa: F811
    """Behind a pause the RUN goes on within the same millisecond. Every such round is given up unconsumed and served on the new table: the counter's third figure is what a blind wait would have summed wrongly."""
    f = _flip(world, sim)
    n0 = {r: dict(gr.held) for r, gr in f.grs.items()}
    with caplog.at_level("INFO"):
        for i in range(2):
            _published(f, ahead=2 + i)
            assert f.hc.restamp_now()
            f.edit()
            assert not f.round(3, check=False).bad
            f.settled(i + 1)
    for r, gr in f.grs.items():
        d = {k: gr.held[k] - n0[r][k] for k in gr.held}
        assert d["arms"] >= 2 and d["idle"] + d["request"] == 2, d            # whichever came first on that card: the record or the request
        assert "held=" in gr.clock.line() if gr.clock is not None and gr.clock.line() else True
    said = [m.getMessage() for m in caplog.records if "FORMHP-HELD-RECORD" in m.getMessage()]
    assert len(said) == sum(gr.held["request"] - n0[r]["request"] for r, gr in f.grs.items())
    f.w.close()


def test_a_request_that_is_there_before_the_record_is_seen_is_given_up_and_counted(sim, world, fabric_window_pointers, caplog):  # noqa: F811
    """The idle wait does not look (or has not looked again yet): the request path does, behind the request's own flag. Unconsumed, taken over, served."""
    f = _flip(world, sim)
    for gr in f.grs.values():
        gr.idle_ctrl_event = None
    f.round(3)
    _published(f)
    assert f.hc.restamp_now()
    f.edit()
    with caplog.at_level("INFO"):
        assert not f.round(3, check=False).bad
    f.settled(1)
    assert [dict(gr.held) for gr in f.grs.values()] == [{"arms": 1, "idle": 0, "request": 1}] * 2
    assert len([m for m in caplog.records if "FORMHP-HELD-RECORD" in m.getMessage() and "(1 so far" in m.getMessage()]) == 2
    f.w.close()


def test_the_idle_card_takes_the_record_the_moment_it_is_due(sim, world, fabric_window_pointers):  # noqa: F811
    """No request behind it: the kernel lets go by itself. (The card's Python would look in 5 s here, 2 ms on the device.)"""
    f = _flip(world, sim, tick_s=5.0)
    _published(f)
    time.sleep(0.1)
    assert not f.hc.acked()                                                  # held: nobody lets go for a record of a later round
    assert f.hc.restamp_now()
    f.edit()
    t0 = time.monotonic()
    f.settled(1)
    assert time.monotonic() - t0 < 2.0 and all(gr.held["idle"] == 1 and gr.held["request"] == 0 for gr in f.grs.values())
    assert not f.round(3).bad
    f.w.close()


def test_a_record_for_a_later_round_gives_no_round_up(sim, world, fabric_window_pointers):  # noqa: F811
    """What the blind arm was for: the rounds before the record's own run through, armed ones too, and the record is taken over at its boundary."""
    f = _flip(world, sim)
    d0 = f.declined()
    for i in range(3):
        _published(f, tier=TIER_PEER2 if i % 2 else TIER_PEER1)
        assert not f.hc.acked() and all(gr._armed_blind is False and gr._armed_held for gr in f.grs.values())
        assert not f.round(3).bad                                            # still the old table, everywhere
        f.edit()
        f.spoil_vacated()
        assert not f.round(3).bad                                            # its own round: the new one
        f.settled(i + 1)
    assert f.declined() == d0 and all(gr.held["idle"] == gr.held["request"] == 0 and gr.held["arms"] >= 3 for gr in f.grs.values())
    f.w.close()


def test_nothing_goes_out_beside_a_record_that_is_held_or_has_just_become_due(sim, world, fabric_window_pointers):  # noqa: F811
    """One record at a time: a change of the K/V ladder (no stamp) is refused untouched as long as a card has not taken over the one before, held or due -- no card is ever blind to it."""
    f = _flip(world, sim)
    _published(f)
    more = f.cells(tier=TIER_PEER2)
    n = f.hc.n_sent
    with pytest.raises(FC.FormhpPublishBusy):
        f.hc.send(more, FC.tier_map_digest(f.tm, extra=np.asarray(more, np.int64)))
    assert f.hc.n_sent == n
    assert f.hc.restamp_now()
    f.edit()
    f.settled(n)
    f.pending = more
    f.hc.send(more, FC.tier_map_digest(f.tm, extra=np.asarray(more, np.int64)))
    f.edit()
    assert not f.round(3, check=False).bad                                   # .. and behind it at once
    f.settled(n + 1)
    f.w.close()


def test_a_library_that_cannot_read_the_stamp_is_armed_blind_as_before(sim, world, fabric_window_pointers):  # noqa: F811
    f = _flip(world, sim)
    gr = next(iter(f.grs.values()))
    ctl = gr.peer.control
    flag = int(ctl.layout.inbox_flag)
    for reads, held, want in ((True, True, flag), (True, False, flag), (False, True, -1), (False, False, flag)):
        gr.reads_stamp = reads
        ctl.ctl_off = lambda _h=held: -1 if _h else flag                     # (a record for a later round lies in the inbox, or none)
        assert gr._arm_words()[0] == want and gr._armed_blind is (want == -1) and gr._armed_held is held
    del ctl.ctl_off
    gr.reads_stamp = True
    f.w.close()


def test_mutant_a_blind_card_sums_that_round_with_two_tables(sim, world, fabric_window_pointers):  # noqa: F811
    """The error itself, kept as the proof that the cases above can see it."""
    f = _flip(world, sim, tick_s=5.0)
    for gr in f.grs.values():
        gr.reads_stamp = False
    f.round(3)
    _published(f)
    assert f.hc.restamp_now()
    f.edit()
    assert f.round(3, check=False).bad


def test_the_library_says_it_and_the_start_asks(sim):  # noqa: F811
    import inspect

    assert pg.reads_stamp(sim) and not pg.reads_stamp(object())
    assert "gr.reads_stamp = reads_stamp(L)" in inspect.getsource(pg.attach_peer_graph)
