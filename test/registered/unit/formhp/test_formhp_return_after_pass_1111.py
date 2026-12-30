# SPDX-License-Identifier: Apache-2.0
"""formhp-return-after-pass-1111 (C(b)):
the whole prefill room goes back after a pass as soon as a decode round runs -- also between the chunks of ONE long prompt.

Boot 034501: 5456 MiB held 112 s, 8378 MiB 173 s, 10472 MiB 178 s (the 5090's host_slots 4645 -> 3155); in the window 217 decode rounds ran
beside 62 pass starts and the household's tick never gave the room back: a long prompt is prefilled in chunks, ``chunked_req`` stays set across the whole prompt, and
``handback_tick`` (``if chunked_req is not None: return``) as well as the decode launch gate (``_handback_gate_body``: ``chunked_req is None``) skipped the household for
every decode round between the chunks. Prefill and decode run serial: the room is no chunk's property across a decode round, the next chunk's pass_start lends it again.

Pinned here (each red without the change):
* a chunked prompt, a decode round ran since the last pass was sized -> the tick goes on to the household and gives the WHOLE room back (state not standing, hand-back
  started); the switch off = the early return of before;
* the decode launch gate also reaches the household while a prompt is chunked (decode batch about to launch -> decode break, room back before the launch);
* pure prefill with no decode round between two chunks keeps the early return (nothing to give back FOR);
* the cost line: FORMHP-VRAMHAUS RELEND-COST (p50 / p90 of the ask -> landing spans, how often the return was taken out of the chunked early return), once per throttle.
"""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_lendack as la  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

VRAMHAUS_ON = True
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_RETURN_AFTER_PASS", raising=False)
    vh.reset_for_tests()
    hooks._HAUS_EV.update(n=0, force=False)
    hooks.RETURN_AFTER_PASS["chunked_break"] = 0
    hooks._RAP["on"] = None                                  # the switch reader is cached: every test reads it afresh
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    la.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    yield
    hooks._RAP["on"] = None
    vh.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False


class _TickFit:
    cap = 16384

    def __init__(self):
        self.rooms = []
        self.cleared = []

    def clear_pending(self, why=""):
        self.cleared.append(why)
        self._pend = None

    def room(self, cap, rows, **kw):
        self.rooms.append((cap, rows, kw))


def _world(monkeypatch, chunked=True, n_short=1, rounds=100):
    """the tick fixture of test_formhp_vramhaus_1108 (episode rule ON, a 6091 MiB room standing in the account), with a CHUNKED prompt."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_EPISODE", "1")
    monkeypatch.setattr(hooks, "_side_pause", lambda *_a, **_k: False)
    monkeypatch.setattr(hooks, "_longrest_holds", lambda: False)
    monkeypatch.setattr(hooks, "_after_room", lambda *_a, **_k: None)
    monkeypatch.setattr(hooks, "_foreign_lazy_on", lambda: False)
    monkeypatch.setattr(hooks, "decode_waits", lambda _s: True)
    fit = _TickFit()
    s = types.SimpleNamespace(_formhp_chunk_fit=fit, waiting_queue=[object()], chunked_req=object() if chunked else None, last_batch=None,
                              _cxxrun=types.SimpleNamespace(rounds=rounds))
    ex = types.SimpleNamespace(lendack_drv=None, transient=6091 * MIB, _handback=None, _owed_tail=None, starts=[])
    ex.handback_start = lambda why: ex.starts.append(why)
    ex.handback_mark_end = lambda: None
    monkeypatch.setattr(hooks, "long_prefill_waiting", lambda self, gate=None, tick=False, min_rows=None: 0 if min_rows is None else n_short)
    cf.note_prefill_chain_open(hooks._run_rounds(s))        # the pass was sized: the chain opens at the RUN's round count
    h = vh.arm(0, 32607)
    h.measure(owners={vh.ROOM: 6091.0}, free_mib=2000.0)
    return s, ex, fit, h


def test_a_decode_round_between_two_chunks_gives_the_whole_room_back_while_the_prompt_is_chunked(monkeypatch):
    s, ex, fit, h = _world(monkeypatch)
    s._cxxrun.rounds = 101                                   # the decode RUN consumed a round since the last pass was sized
    hooks._HAUS_EV["n"] = 1
    did = hooks.handback_tick(s, ex)
    assert did == "give-back", did
    assert fit.rooms and fit.rooms[-1][1] == 0 and ex.starts == ["prefill-done"]
    assert not h.standing() and float(h.snapshot.owners.get(vh.ROOM, 0.0)) == 0.0     # nothing stands: the room is 0 for the decode
    assert hooks.RETURN_AFTER_PASS["chunked_break"] == 1


def test_the_switch_off_is_the_chunked_early_return_of_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_RETURN_AFTER_PASS", "0")
    s, ex, fit, h = _world(monkeypatch)
    s._cxxrun.rounds = 101
    hooks._HAUS_EV["n"] = 1
    assert hooks.handback_tick(s, ex) is None
    assert not fit.rooms and ex.starts == [] and hooks.RETURN_AFTER_PASS["chunked_break"] == 0


def test_pure_prefill_without_a_decode_round_between_the_chunks_keeps_the_early_return(monkeypatch):
    s, ex, fit, h = _world(monkeypatch)                      # rounds unchanged: no decode round since the pass was sized
    hooks._HAUS_EV["n"] = 1
    assert hooks.handback_tick(s, ex) is None
    assert not fit.rooms and ex.starts == [] and hooks.RETURN_AFTER_PASS["chunked_break"] == 0


def test_the_decode_launch_gate_reaches_the_household_while_a_prompt_is_chunked_also_when_the_state_is_in_use(monkeypatch):
    """Review of 78a7479e7d (1): in a split prompt the state is never STANDING (``note_pass`` sets IN_USE when a pass is sized), so a gate that asks the household only for
    ``_hh.standing()`` let the first decode round of every chunk gap run beside the full room and returned it at the next tick. With a chunked prompt, the switch on and a room
    lent, the gate calls the tick whatever the state is. (The old test forced STANDING and hid the gap.)"""
    s, ex, fit, h = _world(monkeypatch)
    h.state = vh.IN_USE                                      # what note_pass leaves in a split prompt
    assert not h.standing()
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: False)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)    # a decode / verify batch about to launch
    did = hooks._handback_gate_body(s, object())
    assert did == "give-back" and fit.rooms and fit.rooms[-1][1] == 0 and ex.starts == ["prefill-done"]
    assert not h.standing() and float(h.snapshot.owners.get(vh.ROOM, 0.0)) == 0.0


def test_the_gate_with_the_switch_off_leaves_a_chunked_prompts_room_alone(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_RETURN_AFTER_PASS", "0")
    s, ex, fit, h = _world(monkeypatch)
    h.state = vh.IN_USE
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: False)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)
    assert hooks._handback_gate_body(s, object()) != "give-back" and not fit.rooms


def test_a_decided_pass_keeps_the_early_return_F_caps_its_price(monkeypatch):
    """Review of 78a7479e7d (2): with a decided-but-not-run pass (``_fit._pend``) or a launch in flight (``_launch_rows``) the chunked path does not go to the household --
    F (ChunkFit.room's pend cap) gives back only the room ABOVE that pass's price."""
    for attr, val in (("_pend", 4096), ("_launch_rows", 512)):
        s, ex, fit, h = _world(monkeypatch)
        setattr(fit, attr, val)
        s._cxxrun.rounds = 101
        hooks._HAUS_EV["n"] = 1
        assert hooks.handback_tick(s, ex) is None and not fit.rooms and ex.starts == [], attr
        assert hooks.RETURN_AFTER_PASS["chunked_break"] == 0


def test_the_switch_is_read_once_and_cached(monkeypatch):
    calls = []
    real = os.environ.get

    def spy(k, d=None):
        if k == "FLLIPER_FORMHP_RETURN_AFTER_PASS":
            calls.append(k)
        return real(k, d)

    monkeypatch.setattr(os.environ, "get", spy)
    assert hooks._return_after_pass_on() is True
    n = len(calls)
    for _ in range(5):
        assert hooks._return_after_pass_on() is True
    assert len(calls) == n                                   # no further read after the first


def test_the_relend_cost_line_is_said_once_per_throttle_with_the_percentiles(monkeypatch, caplog):
    s, ex, fit, h = _world(monkeypatch)
    hooks.RETURN_AFTER_PASS["chunked_break"] = 7
    with caplog.at_level(logging.INFO, logger=vh.logger.name):
        for ms in (40.0, 60.0, 220.0):
            h._grant_t = h.clock() - ms / 1e3
            h._note_granted(100.0)
    lines = [r.getMessage() for r in caplog.records if "RELEND-COST" in r.getMessage()]
    assert len(lines) == 1, lines                            # the throttle: one line, not one per landing
    assert "p50=" in lines[0] and "p90=" in lines[0] and "returns taken out of the chunked early return: 7" in lines[0]
    h.clock = lambda c=h.clock: c() + vh.RELEND_LINE_S + 1.0
    h._grant_t = h.clock() - 0.05
    with caplog.at_level(logging.INFO, logger=vh.logger.name):
        h._note_granted(100.0)
    assert len([r for r in caplog.records if "RELEND-COST" in r.getMessage()]) == 2


def test_the_decode_launchs_wait_at_the_gate_is_measured_in_the_relend_cost_line(monkeypatch, caplog):
    """The return before a decode round must not stop the decode: the gate's wait (``handback_gate`` -> ``ms``) is measured and named in RELEND-COST,
    so the next boot shows what the return after every pass costs the decode (int8 DSTALL: hand_back_waits=2, decode_wait_ms_all_hand_backs=28 in 0.9 s)."""
    s, ex, fit, h = _world(monkeypatch)
    h.state = vh.IN_USE
    ex._handback = {"gate_t0": None}
    ex.handback_gate = lambda room_step=None, budget_ms=None: {"why": "released:price", "ms": 28.0, "stage": "map-up", "rounds": 1}
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: True)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)
    assert hooks._handback_gate_body(s, object()) == "released:price"
    assert h._gate_waits == [28.0]
    with caplog.at_level(logging.INFO, logger=vh.logger.name):
        h._grant_t = h.clock() - 0.05
        h._note_granted(100.0)
    line = [r.getMessage() for r in caplog.records if "RELEND-COST" in r.getMessage()][0]
    assert "decode waited at the hand-back gate n=1 p50=28 p90=28 max=28 ms" in line, line


def test_the_gate_counts_a_decided_pass_as_cleared_when_it_launches_a_decode_batch(monkeypatch):
    """Follow-up (review on 23e57a7d0e): the decode gate runs before handback_pre_run, which clears ``_pend`` for a non-extend batch. A pass the admission decided in the
    same iteration (``_pend`` set) and a decode batch built after all: with the gate's ``force`` the room goes back at once (this one round does not run beside it);
    without ``force`` (the tick) a decided pass still holds the early return (F caps its price)."""
    s, ex, fit, h = _world(monkeypatch)
    fit._pend = 4096                                         # decided in this iteration, not run
    h.state = vh.IN_USE
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: False)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)
    did = hooks._handback_gate_body(s, object())              # force=True inside the gate body
    assert did == "give-back" and fit.rooms and fit.rooms[-1][1] == 0 and ex.starts == ["prefill-done"]
    s2, ex2, fit2, h2 = _world(monkeypatch)                  # the tick (no force) with a decided pass keeps the early return
    fit2._pend = 4096
    s2._cxxrun.rounds = 101
    hooks._HAUS_EV["n"] = 1
    assert hooks.handback_tick(s2, ex2) is None and not fit2.rooms


def test_the_gate_clears_the_decided_pass_before_it_asks_the_household(monkeypatch):
    """Follow-up 3 (review on 47f5b56852): with _pend still set at the gate, F's _pend_price_floor holds the decided pass's price (GBs) in front of the give-back for exactly this
    decode round. The batch at the gate is a decode / verify batch: ``clear_pending`` runs there, a line before handback_pre_run would."""
    s, ex, fit, h = _world(monkeypatch)
    fit._pend = 4096
    h.state = vh.IN_USE
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: False)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)
    hooks._handback_gate_body(s, object())
    assert fit.cleared == ["decode batch at the gate"] and fit._pend is None


def test_an_extend_batch_at_the_gate_keeps_its_decided_pass(monkeypatch):
    """The gate never clears the decision of an EXTEND batch (a prefill launches under it): ``_long_forward`` batches take the non-household path."""
    s, ex, fit, h = _world(monkeypatch)
    fit._pend = 4096
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: False)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: True)
    hooks._handback_gate_body(s, object())
    assert fit.cleared == [] and fit._pend == 4096
