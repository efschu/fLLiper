# SPDX-License-Identifier: Apache-2.0
"""formhp-dqh-idle-1103: an empty running set evaluates the queue head immediately (idle_evals), the decode throttle stays.

Start minute of boot 230aq (boot_weg2_dkrnfnvfp4bbar1sw311030244_66060f0908_1103_024438.D.log): six heads arrived
while NOTHING decoded (PDFLIP D-HEAD-HOLD held_total 1..64 at waiting=6 running=0 within the first
second) and the window's phase-choice read p50=11538 / p90=16928 ms with free_seat_waits=104 -- the hold throttled
the re-evaluation exactly when no decode round needed protecting. The fix: ``should_hold`` passes on an empty running
set (term 2 of the fingerprint) and counts it in ``idle_evals``; with a running set the throttle behaves as before
(held increments, held line names idle_evals beside held_total). RED on HEAD: an armed fingerprint with running=()
holds True until the 17-tick bound. GREEN: immediate False + idle_evals=1, held stays 0; the decode case unchanged."""

from __future__ import annotations

from flliper.srt.pdflip.d_head_hold import DHeadHold


def _hold():
    return DHeadHold(group_d=True, token_cut=lambda: True)


def _fp(running):
    # exactly what fingerprint() returns: (head, waiting, running, landed, generation)
    return ("h1", ("h1", "h2"), tuple(running), (), 7)


def test_idle_running_evaluates_immediately():
    h = _hold()
    f = _fp(())
    h.note_pass(fp=f, built_nothing=True)  # arm on a pass that built nothing
    assert h.should_hold(f) is False       # HEAD shape: True (held) -- the idle card waited out the throttle
    assert h.state.held == 0
    assert h.state.idle_evals == 1


def test_decode_running_still_throttles():
    h = _hold()
    f = _fp(("r0",))
    h.note_pass(fp=f, built_nothing=True)
    assert h.should_hold(f) is True        # beside a running decode the hold behaves as before
    assert h.state.held == 1
    assert h.state.idle_evals == 0


def test_idle_evals_named_on_the_hold_line(caplog):
    import logging

    h = _hold()
    idle = _fp(())
    live = _fp(("r0",))
    h.note_pass(fp=idle, built_nothing=True)
    h.should_hold(idle)                    # idle: evaluated, counted, not held
    with caplog.at_level(logging.INFO):
        h.note_pass(fp=live, built_nothing=True)
        assert h.should_hold(live) is True  # decode: held, status line emitted
    assert h.state.idle_evals == 1 and h.state.held_total == 1
    assert "idle_evals=1" in caplog.text
