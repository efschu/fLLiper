# SPDX-License-Identifier: Apache-2.0
"""formhp-decodeidle-1108 CHAIN HOLD: inside an open prefill chain the chunk room is kept for the next pass instead of the prefill-done give-back.

230v7t (3c1fe87c1, boot ..._1108_154743) READY+5..+25: 34 of 265 room lends (FORMHP-LEND-VICTIMS why=room) came right after a prefill-done give-back
(FORMHP-ROOM-HANDBACK) with NO decode round between (DECODE-HOST-SPLIT tag=run); 230v7s 32/295. ``long_prefill_waiting`` counts only requests with
>= ROOM_MIN_ROWS (1024) uncached rows, the lend side lends for a 249-row rest that does not fit 64 rows (FORMHP_ROOM_SMALL_REST) -- the two disagree, the
room went back and was lent again for the next request of the same chain (the re-lend was refused while the return's map-up ran, the request
prefilled in 64-row chunks). Pinned (CPU only):
  * an open chain (a prefill waits, no decode round since it opened) and a request the next pass prefills: the room is held, no give-back;
  * the first RUN round ends the chain: the next tick gives the room back (the hold never reaches into the decode);
  * no admitted request (gate / seats): give-back as before; a long request: the long path as before;
  * a request that decodes right after (decode_waits): give-back as before -- the pinned formb99 rule of formhp-handback-1027;
  * the switch FLLIPER_FORMHP_ROOM_CHAINHOLD=0 restores the give-back;
  * ``long_prefill_waiting(min_rows=...)``: the default stays ROOM_MIN_ROWS;
  * the effect is counted (holds / reused / ended) and a sized pass closes a held episode as reused.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_lendack as la  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    la.reset_for_tests()
    hooks._CHAINHOLD_SW.clear()
    hooks.CHAINHOLD.update(holds=0, episodes=0, reused=0, ended=0)
    hooks._CHAINHOLD_ST["held"] = False
    monkeypatch.delenv(hooks.CHAINHOLD_ENV, raising=False)
    # the neighbours of the give-back that need a live scheduler: stand-ins
    monkeypatch.setattr(hooks, "_side_pause", lambda *_a, **_k: False)
    monkeypatch.setattr(hooks, "_longrest_holds", lambda: False)
    monkeypatch.setattr(hooks, "_after_room", lambda *_a, **_k: None)
    monkeypatch.setattr(hooks, "_foreign_lazy_on", lambda: False)
    monkeypatch.setattr(hooks, "decode_waits", lambda _s: False)   # no request decodes right after (all seats in the chain)
    yield
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    la.reset_for_tests()
    hooks._CHAINHOLD_SW.clear()


class _Fit:
    cap = 16384

    def __init__(self):
        self.rooms = []

    def room(self, cap, rows, **kw):
        self.rooms.append((cap, rows, kw))


def _setup(monkeypatch, rounds=100, n_short=1, n_long=0):
    fit = _Fit()
    s = types.SimpleNamespace(_formhp_chunk_fit=fit, waiting_queue=[object()], chunked_req=None, last_batch=None,
                              _cxxrun=types.SimpleNamespace(rounds=rounds))
    ex = types.SimpleNamespace(lendack_drv=None, transient=4, _handback=None, _owed_tail=None, starts=[])
    ex.handback_start = lambda why: ex.starts.append(why)
    ex.handback_mark_end = lambda: None
    seen = {"short": n_short, "long": n_long}

    def lpw(self, gate=None, tick=False, min_rows=None):
        return seen["long"] if min_rows is None else seen["long"] + seen["short"]

    monkeypatch.setattr(hooks, "long_prefill_waiting", lpw)
    cf.note_prefill_chain_open(hooks._run_rounds(s))   # chunk_fit_width: a pass was sized, the chain is open
    return s, ex, fit, seen


def test_an_open_chain_keeps_the_room_for_the_next_pass(monkeypatch):
    s, ex, fit, _ = _setup(monkeypatch)
    did = hooks.handback_tick(s, ex)
    assert did.startswith("held: prefill chain open") and fit.rooms == [] and ex.starts == []
    assert hooks.CHAINHOLD["holds"] == 1 and hooks.CHAINHOLD["episodes"] == 1


def test_the_first_run_round_ends_the_chain_and_the_room_goes_back(monkeypatch):
    s, ex, fit, _ = _setup(monkeypatch)
    hooks.handback_tick(s, ex)
    s._cxxrun.rounds = 101                              # the RUN decoded a round (prefill-first: the waiting request was not taken)
    did = hooks.handback_tick(s, ex)
    assert did == "give-back" and fit.rooms and fit.rooms[-1][1] == 0 and ex.starts == ["prefill-done"]
    assert hooks.CHAINHOLD["ended"] == 1 and hooks.CHAINHOLD["reused"] == 0


def test_no_admitted_request_gives_the_room_back_as_before(monkeypatch):
    s, ex, fit, _ = _setup(monkeypatch, n_short=0)      # the gate / the seats take nobody this pass
    assert hooks.handback_tick(s, ex) == "give-back" and hooks.CHAINHOLD["holds"] == 0


def test_a_long_request_keeps_the_old_long_path(monkeypatch):
    s, ex, fit, _ = _setup(monkeypatch, n_short=0, n_long=1)
    did = hooks.handback_tick(s, ex)
    assert did.startswith("held: 1 long prefill(s) waiting") and hooks.CHAINHOLD["holds"] == 0


def test_an_empty_queue_gives_the_room_back(monkeypatch):
    s, ex, fit, _ = _setup(monkeypatch)
    s.waiting_queue = []
    assert hooks.handback_tick(s, ex) == "give-back" and hooks.CHAINHOLD["holds"] == 0


def test_the_switch_restores_the_give_back(monkeypatch):
    monkeypatch.setenv(hooks.CHAINHOLD_ENV, "0")
    s, ex, fit, _ = _setup(monkeypatch)
    assert hooks.handback_tick(s, ex) == "give-back" and hooks.CHAINHOLD["holds"] == 0


def test_a_sized_pass_takes_a_held_room_as_reused(monkeypatch):
    s, ex, fit, _ = _setup(monkeypatch)
    hooks.handback_tick(s, ex)
    hooks._chainhold_close(True)                        # chunk_fit_width of the next pass
    assert hooks.CHAINHOLD["reused"] == 1 and hooks.CHAINHOLD["ended"] == 0 and not hooks._CHAINHOLD_ST["held"]
    src = open(hooks.__file__).read()
    assert "_chainhold_close(True)  # formhp-decodeidle-1108" in src


def test_min_rows_default_stays_room_min_rows(monkeypatch):
    from flliper.srt import formhp_room_gate as RG

    monkeypatch.setattr(RG, "pass_begin", lambda _s: (_ for _ in ()).throw(RuntimeError("no gate")))
    rows = {"a": 249, "b": 2048}
    monkeypatch.setattr(cf, "uncached_rows", lambda r: rows[r])
    s = types.SimpleNamespace(waiting_queue=["a", "b"])
    assert hooks.long_prefill_waiting(s) == 1                  # only the 2048-row request is long (ROOM_MIN_ROWS 1024)
    assert hooks.long_prefill_waiting(s, min_rows=1) == 2      # the chain hold asks for any request the next pass prefills


def test_a_request_that_decodes_next_keeps_the_formb99_give_back(monkeypatch):
    s, ex, fit, _ = _setup(monkeypatch)
    monkeypatch.setattr(hooks, "decode_waits", lambda _s: True)   # the prefilled request decodes next (formhp-handback-1027 pin)
    assert hooks.handback_tick(s, ex) == "give-back" and hooks.CHAINHOLD["holds"] == 0
