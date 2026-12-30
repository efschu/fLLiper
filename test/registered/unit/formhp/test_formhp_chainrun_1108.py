# SPDX-License-Identifier: Apache-2.0
"""formhp-peerrtt-1108: the prefill chain (formhp-ringback6-1108) ends when the Form B decode RUN consumed rounds since it opened.

230v7t (3c1fe87c1, boot ..._1108_154743): bs6 decoded with a waiting queue the whole time (#queue-req > 0), so ``_pfw`` stayed
true; the RUN sets ``last_batch = None`` at its end (formhp_round_run_sched "the run queued no result"), so ``_last_batch_decoded`` never saw a decode
round -- the chain never ended at a decode: chain_kicks 68 -> 78 in 6 min, chain_hold 49 -> 149, the 3080 -> 5090 refill stood at 456..662 moves (230v7s
in the same phase: 500 -> 1315). The 5090 held 44 host experts per layer at bs6 (58 after the release), peer_wait 13.25 ms per round (8.55 after),
effective round bs6 46.8 ms (43.3 after). Pinned (CPU only):
  * a moved RUN round count ends the chain through ``handback_tick`` although a prefill waits and ``last_batch`` is None; the end is ONE event for the
    listeners (RED without the fix: the chain stays open);
  * the lendack room hold ends at the same event (A1: "never reaching into the decode");
  * a pure prefill chain (no RUN round between its passes) stays open -- ringback6's ping-pong guard is kept;
  * without a RUN state (``_cxxrun`` absent) nothing changes (last_batch only);
  * a chain opened without a count takes its baseline at the next tick;
  * the effect is counted (``chain_end_run`` on the swap summary line).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import sys
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_lendack as la  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    la.reset_for_tests()
    yield
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    la.reset_for_tests()


def _sched(rounds=None, waiting=True):
    s = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(cap=16384), waiting_queue=[object()] if waiting else [], chunked_req=None,
                              last_batch=None)
    if rounds is not None:
        s._cxxrun = types.SimpleNamespace(rounds=rounds)
    return s


def _tick(sched, ex=None):
    ex = ex if ex is not None else types.SimpleNamespace(lendack_drv=None, transient=0, _handback=None, _owed_tail=None)
    try:
        hooks.handback_tick(sched, ex)
    except Exception:  # noqa: BLE001 -- the stand-ins carry only what the chain needs; its event runs before the rest of the tick
        pass


def test_a_run_that_consumed_rounds_ends_the_chain_beside_a_waiting_queue():
    kicks = []
    cf.add_chain_end_listener(lambda: kicks.append(1))
    s = _sched(rounds=100)
    cf.note_prefill_chain_open(hooks._run_rounds(s))   # chunk_fit_width: a pass is sized
    _tick(s)
    assert cf.prefill_chain_open() and kicks == []    # a prefill waits, no RUN round since: the chain runs on
    s._cxxrun.rounds = 164                            # the RUN decoded 64 rounds; it left last_batch None
    _tick(s)
    assert not cf.prefill_chain_open() and kicks == [1] and cf._CHAIN["ends_run"] == 1
    _tick(s)
    assert kicks == [1]                               # ONE event per chain (the queue still waits: the next pass opens the next chain)
    assert cf.prefill_chain_open() and cf._CHAIN["r0"] == 164


def test_the_lendack_hold_ends_at_the_run_rounds_too():
    d = types.SimpleNamespace(room_wanted=0.0, skips={})
    ex = types.SimpleNamespace(lendack_drv=d, transient=0, _handback=None, _owed_tail=None)
    s = _sched(rounds=7)
    cf.note_prefill_chain_open(hooks._run_rounds(s))
    la.want(d)
    _tick(s, ex)
    assert d.room_wanted > 0.0                        # the chain goes on: a prefill waits, no decode round ran
    s._cxxrun.rounds = 8
    _tick(s, ex)
    assert d.room_wanted == 0.0 and la.STATS["cleared_chain_end"] == 1   # a RUN round ran: the hold never reaches into the decode


def test_a_pure_prefill_chain_stays_open_between_its_passes():
    kicks = []
    cf.add_chain_end_listener(lambda: kicks.append(1))
    s = _sched(rounds=40)
    for _ in range(3):                                # three passes of one chain, the decode paused (prefill first): the count does not move
        cf.note_prefill_chain_open(hooks._run_rounds(s))
        _tick(s)
    assert cf.prefill_chain_open() and kicks == [] and cf._CHAIN["ends_run"] == 0


def test_without_a_run_state_only_last_batch_counts():
    s = _sched(rounds=None)
    assert hooks._run_rounds(s) is None
    cf.note_prefill_chain_open(hooks._run_rounds(s))
    _tick(s)
    assert cf.prefill_chain_open()
    s.last_batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_decode=lambda: True))
    _tick(s)
    assert not cf.prefill_chain_open() and cf._CHAIN["ends_run"] == 0


def test_a_chain_opened_without_a_count_takes_its_baseline_at_the_next_tick():
    cf.note_prefill_chain_open()                      # an older caller: no count
    assert cf.note_prefill_chain(True, False, 5) is False and cf._CHAIN["r0"] == 5
    assert cf.note_prefill_chain(True, False, 5) is False
    assert cf.note_prefill_chain(True, False, 6) is True and cf._CHAIN["ends_run"] == 1


def test_the_effect_is_on_the_swap_summary_and_the_sizing_passes_the_count():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    cf._CHAIN["ends_run"] = 3
    assert sc._chain_ends_run() == 3
    src = open(sc.__file__).read()
    assert "chain_end_run={_chain_ends_run()}" in src
    hsrc = open(hooks.__file__).read()
    assert "_cfo.note_prefill_chain_open(_run_rounds(self))" in hsrc
