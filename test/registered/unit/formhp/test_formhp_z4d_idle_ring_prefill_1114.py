# SPDX-License-Identifier: Apache-2.0
"""formhp-z4d-1114 (Z4D, review of Z4C17 = review_Z4C17.md): the idle advance and a prefill-only forward plan no ring-park job and no pair (heat) job; the effect is counted and named.

METAL (Z4B17 boot ..._d3c02df2ad_1114_190632.D.log): after the last decode job=90..141 -- 52 ring-park jobs (FORMHP-VRAMHAUS kind=ring-park trigger=ring-gpu, FORMHP-SWAP job=N
moves=96 pairs=0): the 3080s' idle load LL4B5 left in place (its gate sat behind ``_ring_launch``). ``_ring_moves`` parks "the COLDEST experts" -- a re-placement by heat, which the rule
 (NF FORM B 12.11.) allows during the decode only. Room jobs (out / ladder / back) and the return at the decode start stay.
(Boot ..._835753537e_1114_195538 shows what the pair gate alone did: after the request end the 3080s fell to P8 / 20-25 W, 22 s after the last job.)

The real ``_plan_body`` / ``idle_tick`` / ``scheduler_idle_tick`` / ``cascade_wake.step`` of a bare driver (``object.__new__``), helpers stubbed. FAKE (CPU, no card). Every docstring names the MUTANT it kills.
"""
from __future__ import annotations

import logging
import os
import threading
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402


class _Reached(Exception):
    """the pair plan's first step was reached"""


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (sc.IDLE_NO_HEAT_PLAN_ENV, sc.IDLE_NO_RING_PARK_ENV, sc.IDLE_NO_HEAT_PREFILL_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sc, "static_partner_tiers", lambda d: ())
    monkeypatch.setattr(sc, "_plan_bar", lambda mb: None)


def _driver(aux, nodecode=True, dev_busy=False, prefill_only=False):
    d = object.__new__(sc.CascadeSwapDriver)
    d.skips = {}
    d.prewait_stats = {}
    d.backlog, d._last_took = 5, 3
    d._bpfix_said = True
    d._idle = True
    d._nodecode = nodecode
    d._dev_busy = dev_busy
    d._prefill_only = prefill_only
    d.settings = SimpleNamespace(idle_push=True, background=True)
    d.launched = []
    d.urgent_now = lambda: False
    d._aux_step = lambda: aux
    d._aux_local = lambda: False
    d._flip_on = lambda: True
    d._flip_off_named = True
    d._lp_pending = None
    d._aux_fx = None

    def _take_pre(unbounded):
        raise _Reached(unbounded)

    d._take_pre = _take_pre
    d._ring_launch = lambda moves, caps: d.launched.append(("ring", len(moves))) or True
    d._aux_check_moves = lambda mv: None
    d._check_flip = lambda mv: None
    d._aux_apply_fx = lambda: None
    d._ring_back_take_trim = lambda r: r
    d.mailbox = SimpleNamespace(slots=8, bar=None)
    return d


RING = (True, None, [(0, 0, 0, 0, 0, 0)])


def test_1_no_decode_no_ring_park_job(caplog):
    """Idle advance (``_nodecode``), the plan thread offers a ring: no ring job is launched, the pair gate then ends the plan (backlog 0); counted and NAMED on one line.
    MUTANT: the ring gate dropped -> ``launched == [('ring', 1)]`` -> red; MUTANT: counter / line missing -> red."""
    d = _driver(RING)
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        d._plan_body()
    assert d.launched == []
    assert d.skips["idle_no_ring_park"] == 1 and d.skips["idle_no_heat_plan"] == 1 and d.backlog == 0 and d._last_took == 0
    lines = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-IDLE-GATE" in r.getMessage()]
    assert any("cut=ring" in x for x in lines) and any("cut=heat" in x for x in lines), lines
    assert sc._idle_gate_fmt(d) == " idle_gate=heat:1,ring:1,prefill:0,placer:0"


def test_2_during_the_decode_the_ring_is_planned_as_before():
    """A running decode batch (``_nodecode`` False): the ring job is launched at the round boundary (the decode keeps its spares). MUTANT: the ring gate always on -> red."""
    d = _driver(RING, nodecode=False)
    d._plan_body()
    assert d.launched == [("ring", 1)] and "idle_no_ring_park" not in d.skips


def test_3_the_ring_switch_zero_is_the_idle_plan_of_before(monkeypatch):
    """FLLIPER_FORMHP_IDLE_NO_RING_PARK=0: the ring job is launched at idle. MUTANT: the switch is ignored -> red."""
    monkeypatch.setenv(sc.IDLE_NO_RING_PARK_ENV, "0")
    d = _driver(RING)
    d._plan_body()
    assert d.launched == [("ring", 1)] and "idle_no_ring_park" not in d.skips


def test_4_a_room_job_still_goes_before_the_ring_gate(monkeypatch):
    """What the next decode start needs stays: a room move set (back) offered together with a ring is launched at idle, the ring behind it is not asked. MUTANT: the ring gate placed before the room
    job (it is cut off too) -> ``launched`` stays empty -> red."""
    d = _driver((True, ([(0, 0, 0, 0, 0, 0)], "back"), [(0, 0, 0, 0, 0, 0)]))
    monkeypatch.setattr(sc.CascadeSwapDriver, "_launch_moves", lambda self, moves, kind, extra=None: self.launched.append(("room", kind)) or True)
    d._lent_park_book = lambda lp: None
    d._plan_body()
    assert d.launched == [("room", "back")] and "idle_no_ring_park" not in d.skips


def test_5_the_summary_carries_the_totals():
    """``idle_gate=`` rides on FORMHP-SWAP-SUMMARY (the line that speaks once rounds run again), so the next decode's window shows the idle episode's cuts. MUTANT: the token removed from ``_summary``
    -> red."""
    import inspect

    assert "_idle_gate_fmt(self)" in inspect.getsource(sc.CascadeSwapDriver._summary)
    d = SimpleNamespace(skips={"idle_no_heat_plan": 7, "idle_no_ring_park": 3, "idle_prefill_nodecode": 2})
    assert sc._idle_gate_fmt(d) == " idle_gate=heat:7,ring:3,prefill:2,placer:0"


# ---------------------------------------------------------------------------------------------------------------------
# prefill-only forward
# ---------------------------------------------------------------------------------------------------------------------
def _idle_driver(seen):
    d = object.__new__(sc.CascadeSwapDriver)
    d.disabled = None
    d.state = d.IDLE
    d.skips = {}
    d.jobs_done = 0
    d.backlog = d._last_took = 0
    d._last_round_t = -1e9
    d.settings = SimpleNamespace(seed_round_s=0.01)
    d.executor = SimpleNamespace(tuner=None)
    d.host = SimpleNamespace(next_layer=0, lanes=None)
    d.device = torch.device("cpu")
    d.idle_ticks = d.ticks = 0
    d._tick_ev = threading.Event()
    d.edit_ahead = lambda: False
    d._advance = lambda: seen.append(d.__dict__.get("_nodecode"))
    d._advance_chain = d._advance
    return d


def test_6_a_prefill_only_forward_is_no_decode():
    """``device_busy=True`` with ``_prefill_only`` (no decode batch, a prefill in flight) -> ``_nodecode`` True while the step runs; with a decode (``_prefill_only`` False) -> False; cleared after.
    MUTANT: ``_prefill_only`` ignored -> [False, False] -> red."""
    seen = []
    d = _idle_driver(seen)
    d._prefill_only = True
    d.idle_tick(running=False, safe=True, device_busy=True)
    d._prefill_only = False
    d.idle_tick(running=False, safe=True, device_busy=True)
    assert seen == [True, False], seen
    assert d._nodecode is False


def test_7_the_prefill_switch_zero_counts_a_prefill_as_busy(monkeypatch):
    """FLLIPER_FORMHP_IDLE_NO_HEAT_PREFILL=0: a prefill-only forward is ``device_busy`` as before. MUTANT: the switch is ignored -> red."""
    monkeypatch.setenv(sc.IDLE_NO_HEAT_PREFILL_ENV, "0")
    seen = []
    d = _idle_driver(seen)
    d._prefill_only = True
    d.idle_tick(running=False, safe=True, device_busy=True)
    assert seen == [False]


def test_8_the_prefill_cut_is_counted_as_prefill(caplog):
    """The pair gate, reached with a forward in flight that is only a prefill, names the cut ``prefill`` (and still counts the pair plan cut). MUTANT: always ``heat`` -> red."""
    d = _driver((False, None, None), dev_busy=True, prefill_only=True)
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        d._plan_body()
    assert d.skips["idle_prefill_nodecode"] == 1 and d.skips["idle_no_heat_plan"] == 1
    assert any("cut=prefill" in r.getMessage() for r in caplog.records)
    d2 = _driver((False, None, None), dev_busy=False, prefill_only=True)   # a stale flag without a busy device is plain idle
    d2._plan_body()
    assert d2.skips.get("idle_prefill_nodecode", 0) == 0 and d2.skips["idle_no_heat_plan"] == 1


class _Batch:
    def __init__(self, empty=True, extend=False, name=None):
        self._e = empty
        self.forward_mode = SimpleNamespace(is_extend=lambda: extend or name in ("MIXED", "TARGET_VERIFY"), name=name or ("EXTEND" if extend else "DECODE"))

    def is_empty(self):
        return self._e


def test_9_what_counts_as_prefill_only():
    """``_prefill_only_in_flight``: a running decode batch -> False; empty batch + chunked request -> True; empty batch + last batch in extend -> True; last batch decode -> False; nothing -> False;
    unreadable -> False. MUTANT: the running-batch test dropped (a decode batch counts as prefill: Z2 heat plans cut during the decode) -> red."""
    f = sc._prefill_only_in_flight
    assert f(SimpleNamespace(running_batch=_Batch(empty=False), chunked_req=object(), last_batch=_Batch(False, True))) is False
    assert f(SimpleNamespace(running_batch=_Batch(), chunked_req=object(), last_batch=None)) is True
    assert f(SimpleNamespace(running_batch=_Batch(), chunked_req=None, last_batch=_Batch(False, True))) is True
    assert f(SimpleNamespace(running_batch=_Batch(), chunked_req=None, last_batch=_Batch(False, False))) is False
    # Z4E review 6: ``is_extend()`` is also true for MIXED and the speculative TARGET_VERIFY (a decode of this MTP server) -- neither is "only a prefill"
    assert f(SimpleNamespace(running_batch=_Batch(), chunked_req=None, last_batch=_Batch(False, name="TARGET_VERIFY"))) is False
    assert f(SimpleNamespace(running_batch=_Batch(), chunked_req=None, last_batch=_Batch(False, name="MIXED"))) is False
    assert f(SimpleNamespace(running_batch=_Batch(), chunked_req=None, last_batch=_Batch(False, name="SPLIT_PREFILL"))) is True
    assert f(SimpleNamespace(running_batch=None, chunked_req=None, last_batch=None)) is False
    assert f(object()) is False


def test_10_scheduler_idle_tick_hands_the_fact_to_the_driver(monkeypatch):
    """``scheduler_idle_tick`` sets ``d._prefill_only`` from the scheduler's state before the advance: a decode batch -> False, a chunked prefill alone -> True, nothing in flight -> False (never stale).
    MUTANT: the assignment removed -> the attribute is missing -> red."""
    d = SimpleNamespace(idle_tick=lambda running=False: False, _nan_restart_due=None)
    monkeypatch.setattr(sc, "_INSTALLED", d)
    monkeypatch.setitem(sc._EVENTS, "armed", False)
    monkeypatch.setattr(sc, "idle_inflight_on", lambda: True)
    monkeypatch.setattr(sc, "_idle_inflight_fe", lambda *a, **k: None, raising=False)
    inflight = {"v": True}
    monkeypatch.setattr(sc, "_forward_in_flight", lambda s: inflight["v"])
    sc.scheduler_idle_tick(SimpleNamespace(running_batch=_Batch(empty=False), chunked_req=None, last_batch=None))
    assert d._prefill_only is False
    sc.scheduler_idle_tick(SimpleNamespace(running_batch=_Batch(), chunked_req=object(), last_batch=None))
    assert d._prefill_only is True
    inflight["v"] = False
    sc.scheduler_idle_tick(SimpleNamespace(running_batch=_Batch(), chunked_req=object(), last_batch=None))
    assert d._prefill_only is False   # nothing in flight (device idle): the stale True of the call before is gone


# ---------------------------------------------------------------------------------------------------------------------
# Z2 guard (review point 4): the wake step hands ``running`` as ``device_busy``
# ---------------------------------------------------------------------------------------------------------------------
def test_11_cascade_wake_step_running_is_device_busy_so_the_decode_keeps_its_pair_plans(monkeypatch):
    """``cascade_wake.step(running=True)`` with ``edit_ahead()`` False runs ``idle_tick(device_busy=True)`` -> ``_nodecode`` False (a decode / forward in flight plans pairs: Z2); ``running=False`` ->
    True. MUTANT: ``device_busy=False`` in ``step`` -> [True, True] -> red (the pair plans of the decode would be cut)."""
    monkeypatch.setattr(cw, "take", lambda: 1)
    seen = []
    d = _idle_driver(seen)
    d._prefill_only = False
    cw.step(None, d, True, d.idle_tick, 0.01)
    cw.step(None, d, False, d.idle_tick, 0.01)
    assert seen == [False, True], seen
