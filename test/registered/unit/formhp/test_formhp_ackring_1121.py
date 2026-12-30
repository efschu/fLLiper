# SPDX-License-Identifier: Apache-2.0
"""formhp-ackring-1121: a change that waits on a record the armed peers hold asks for the IDLE ring at once.

Boot Z1B36 (02a86c75b1) 21.11., ONE session: its decode ended with a no-halt switch published for a round head; its next request
(71 k new tokens) needed a KV grow; the grow waited for the switch (``nohalt_wait_ack`` 78 159 ticks), the 3080s -- armed for a round that never
came -- did not ack, the admission refused 1301 times (ADMISSION-WEDGE, 57 s). It ended only at the scheduler's no-batch edge, which counts
ITERATIONS (1281 of them; each ran the whole admission, ~43 ms). Now the waiter names the event and the next no-batch iteration rings IDLE.
CPU only.
"""
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_peerwake as W
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.managers.scheduler_components import idle_sleeper as S


class _Rec:
    def __init__(self):
        self.codes = []

    def ring(self, code):
        self.codes.append(code)

    def announce(self, *a, **k):          # the capability the loop registers once per process (not what is pinned here)
        return None


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    S._RING_ASAP[0] = None
    for k in S.RING_ASAP_STATS:
        monkeypatch.setitem(S.RING_ASAP_STATS, k, 0)
    monkeypatch.delenv(S.RING_TICKS_ENV, raising=False)
    yield
    S._RING_ASAP[0] = None


def _sleeper(monkeypatch, ring=True):
    rec = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec)
    sl = S.IdleSleeper(sockets=[])
    sl.poller = types.SimpleNamespace(poll=lambda ms: [])
    if ring:
        sl.enable_peer_ring()
    return sl, rec


def test_the_ask_rings_idle_at_the_next_no_batch_iteration_and_busy_at_the_next_batch(monkeypatch):
    sl, rec = _sleeper(monkeypatch)
    for _ in range(5):
        sl.reset(no_batch=True)
    assert rec.codes == [], "the counted edge is 8 x 160 iterations away"
    S.ring_idle_asap("nohalt_kv_wait")
    sl.reset(no_batch=True)
    assert rec.codes == [W.CODE_IDLE] and S.RING_ASAP_STATS["rung"] == 1 and S._RING_ASAP[0] is None
    for _ in range(3000):                                # the phase goes on: IDLE is said once, the counted edge does not ring a second time
        sl.reset(no_batch=True)
    assert rec.codes == [W.CODE_IDLE]
    sl.reset()                                           # the batch: BUSY first, as after every IDLE
    assert rec.codes == [W.CODE_IDLE, W.CODE_BUSY]


def test_without_an_ask_the_counted_edge_is_what_it_was(monkeypatch):
    sl, rec = _sleeper(monkeypatch)
    for _ in range(8 * 160):
        sl.reset(no_batch=True)
    assert rec.codes == []
    sl.reset(no_batch=True)
    assert rec.codes == [W.CODE_IDLE] and S.RING_ASAP_STATS["rung"] == 0


def test_a_batch_that_comes_first_drops_the_ask(monkeypatch):
    sl, rec = _sleeper(monkeypatch)
    S.ring_idle_asap("nohalt_kv_wait")
    sl.reset()                                           # a batch runs: its round head serves the record
    assert rec.codes == [] and S._RING_ASAP[0] is None and S.RING_ASAP_STATS["dropped_by_batch"] == 1
    sl.reset(no_batch=True)
    assert rec.codes == [], "a stale ask rang IDLE in a later no-batch phase"


def test_an_ask_while_the_peers_are_idle_already_or_in_a_loop_that_never_rings_is_void(monkeypatch):
    sl, rec = _sleeper(monkeypatch)
    S.ring_idle_asap("a")
    sl.reset(no_batch=True)
    S.ring_idle_asap("b")                                # IDLE was said in this phase
    sl.reset(no_batch=True)
    assert rec.codes == [W.CODE_IDLE] and S._RING_ASAP[0] is None and S.RING_ASAP_STATS["rung"] == 1
    sl2, rec2 = _sleeper(monkeypatch, ring=False)        # a loop that never rings BUSY must never ring IDLE
    S.ring_idle_asap("c")
    sl2.reset(no_batch=True)
    assert rec2.codes == [] and S._RING_ASAP[0] is None


def test_the_ring_is_named_in_the_log(monkeypatch, caplog):
    import logging

    sl, _rec = _sleeper(monkeypatch)
    S.ring_idle_asap("nohalt_kv_wait")
    with caplog.at_level(logging.INFO, logger=S.logger.name):
        sl.reset(no_batch=True)
    assert any("FORMHP-PEERWAKE ack ring #1 (nohalt_kv_wait)" in r.getMessage() and "the counted edge would ring at 1281" in r.getMessage()
               for r in caplog.records)


def _yield(monkeypatch, *, running, state_after="staging"):
    """``CascadeSwapDriver._nohalt_yield`` on a published switch whose cards do not ack (the confirm leaves the job open)."""
    monkeypatch.setattr(SC.CascadeSwapDriver, "_nohalt_confirm", lambda self, job: None)
    monkeypatch.setattr(SC, "NOHALT_KV_ACK_WAIT_S", 0.0)
    drv = types.SimpleNamespace(running=running, post=types.SimpleNamespace(done=0))
    job = types.SimpleNamespace(nohalt={"drv": drv, "seq": 5})
    me = types.SimpleNamespace(skips={}, state=state_after, IDLE="idle")
    return SC.CascadeSwapDriver._nohalt_yield(me, job), me


def test_a_kv_change_that_waits_on_a_published_switch_with_no_run_asks_for_the_ring(monkeypatch):
    why, me = _yield(monkeypatch, running=None)
    assert why and "published for a round head" in why
    assert S._RING_ASAP[0] == "nohalt_kv_wait" and me.skips["nohalt_kv_ring_asked"] == 1 and me.skips["nohalt_kv_wait"] == 1


def test_inside_a_decode_run_the_round_head_comes_by_itself_no_ring_is_asked(monkeypatch):
    why, me = _yield(monkeypatch, running=object())
    assert why and S._RING_ASAP[0] is None and "nohalt_kv_ring_asked" not in me.skips


def test_a_switch_that_confirmed_asks_for_nothing(monkeypatch):
    why, me = _yield(monkeypatch, running=None, state_after="idle")
    assert why is None and S._RING_ASAP[0] is None and "nohalt_kv_wait" not in me.skips
