# SPDX-License-Identifier: Apache-2.0
"""(416) formhp-vram-yield-1130: "Abgeben (Karte, MiB)" / "Weiter" -- the card is given to another user of it, the text server pauses
without a deadline, and goes on when the memory is free again (CPU, no torch).

The card is the image phase's test model with the day's numbers (free 1119 MiB, room ceiling 12578, mirrored dense block 2600, 28 layers
of 133 MiB for the spill file); the executor is the REAL one (``formhp_image_exec.ImagePhaseExec``) over that model's hands, so the order
of the release and of the way back is the phase's own. ``other`` is the MiB another process holds on the card."""
from __future__ import annotations

import logging

import pytest

from flliper.srt import formhp_image_exec as IX
from flliper.srt import formhp_image_phase as IP
from flliper.srt import formhp_vram_yield as VY
from flliper.srt.managers.io_struct import (
    AbortReq,
    FlushCacheReqInput,
    ImageGenReqInput,
    TokenizedGenerateReqInput,
    VramYieldReqInput,
    VramYieldReqOutput,
)
from flliper.srt.managers.scheduler_components import request_receiver as RR

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

LAYER, CEILING, PLAN_LINE = 133.0, 12578.0, 1024.0


class Card:
    """The 5090 as the executor's hands see it, with another process beside the server."""

    def __init__(self, free=1119.0):
        self.own_free = float(free)     # what the driver would show without the other process
        self.other = 0.0                # MiB another process holds
        self.room = self.dense_out = self.booked = 0.0
        self.mirror_out, self.rest_layers_out, self.held = False, 0, False
        self.ev = []
        self.names = ("image-phase", "image part")
        self.fail_reload = 0            # the dense reload raises this many times

    @property
    def free(self):
        return self.own_free - self.other

    def hands(self):
        c = self

        def sources():
            return IP.host_sources(lend_cap_mib=max(0.0, CEILING - c.room), dense_mirror_mib=0.0 if c.mirror_out else 2600.0,
                                   dense_rest_mib=(28 - c.rest_layers_out) * LAYER, dense_layer_mib=LAYER)

        def exchange_hold(on):
            c.ev.append(("hold", bool(on)))
            c.held = bool(on)

        def room_ask(need, full_arena=False):
            assert c.held
            target = max(c.room, min(CEILING, c.room + float(need) + PLAN_LINE - c.free))
            c.own_free += target - c.room
            c.room = target
            c.ev.append(("room", target))
            return c.room

        def room_back():
            assert c.dense_out == 0.0, "the room went back over missing dense weights"
            assert c.free - c.room >= 0.0, "the room's rows were mapped into a card another process still holds"
            c.ev.append(("room_back",))
            c.own_free -= c.room
            c.room = 0.0

        def dense_release(mirrored, rest_mib):
            layers = min(28, int(-(-float(rest_mib) // LAYER))) if rest_mib > 0.0 else 0
            got = (2600.0 if mirrored else 0.0) + layers * LAYER
            c.ev.append(("dense_out", bool(mirrored), layers))
            c.mirror_out, c.rest_layers_out = bool(mirrored), layers
            c.dense_out += got
            c.own_free += got
            return got

        def dense_reload():
            c.ev.append(("dense_back",))
            if c.fail_reload > 0:
                c.fail_reload -= 1
                raise RuntimeError("DenseReloadFailed: the driver has no pages")
            c.own_free -= c.dense_out
            c.dense_out, c.mirror_out, c.rest_layers_out = 0.0, False, 0

        def book(mib):
            c.ev.append(("book", c.names[1], float(mib)))
            c.booked = float(mib)

        def set_consumer(consumer="", ledger_name=""):
            c.names = (consumer or "image-phase", ledger_name or "image part")

        def no_model(*a, **k):
            raise AssertionError("a yield never touches the image model")

        return IX.Hands(lambda: c.free, sources, exchange_hold, lambda: True, room_ask, room_back, dense_release, dense_reload, book,
                        no_model, no_model, no_model, no_model, set_consumer=set_consumer)


class ScriptEnd(BaseException):
    """The hold asked for more messages than the test scripted (a BaseException: the hold's own net must not swallow it)."""


def _Work(rid):
    """A text request as the origin sees it (only its type and rid matter here; the required fields are filled with None)."""
    import msgspec

    required = [f.name for f in msgspec.structs.fields(TokenizedGenerateReqInput) if f.required]
    return TokenizedGenerateReqInput(**{n: None for n in required}, rid=rid)


class World:
    """A yield over the card model, a scripted tokenizer socket, the answers collected."""

    def __init__(self, card=None, script=(), peer=None):
        self.peer = peer
        self.card = card or Card()
        self.t = [1000.0]
        self.script = [list(x) if isinstance(x, (list, tuple)) else x for x in script]
        self.answers, self.health, self.windows = [], [], []
        self.intake = RR.IntakeHold()
        self.ex = IX.ImagePhaseExec(self.card.hands(), clock=self._clock)
        self.exec_error = None
        self.y = VY.VramYield(VY.Seams(exec_of=self._exec_of, pull=self._pull, intake=self.intake, split=RR.intake_hold_split,
                                       answer=lambda req, out: self.answers.append((req, out)), answer_health=self.health.append,
                                       is_health=lambda r: str(getattr(r, "rid", "") or "").startswith("HEALTH_CHECK"),
                                       free_now=lambda: self.card.free, load=lambda: (1, 2), close_window=self.windows.append,
                                       card_id=lambda: "GPU-test", clock=lambda: self.t[0], peer=self.peer))

    def _clock(self):
        self.t[0] += 0.001
        return self.t[0]

    def _exec_of(self):
        if self.exec_error is not None:
            raise self.exec_error
        return self.ex

    def _pull(self, timeout_ms):
        self.t[0] += timeout_ms / 1e3
        if not self.script:
            raise ScriptEnd("the hold read past the script")
        step = self.script.pop(0)
        if callable(step):
            return list(step() or ())
        return list(step)


def _yield(mib=8000, card=0, rid="y1"):
    return VramYieldReqInput(action="yield", card=card, mib=mib, rid=rid)


def _resume(rid="r1", reply=True):
    return VramYieldReqInput(action="resume", card=0, rid=rid, reply=reply)


def _query(rid="q1"):
    return VramYieldReqInput(action="query", card=0, rid=rid)


# ---- the front's half ----------------------------------------------------------------------------------------------------------------------
def test_the_http_body_of_a_command():
    r = VY.request_from_body("yield", {"card": 0, "mib": 8000})
    assert (r.action, r.card, r.mib, r.reply) == ("yield", 0, 8000, True)
    assert VY.request_from_body("resume", {}).card == 0 and VY.request_from_body("query", None).action == "query"
    for bad in ({"mib": 0}, {"mib": "8000"}, {"mib": True}, {"mib": 8000.5}, {"mib": 8000, "card": -1}, {"mib": 8000, "card": "0"}, {}):
        with pytest.raises(ValueError):
            VY.request_from_body("yield", bad)
    with pytest.raises(ValueError):
        VY.request_from_body("stop", {})


def test_the_front_answers_what_must_not_wait_behind_a_yield_in_flight():
    """The communicator carries one call; a yield's call can be in flight for as long as a running request takes."""
    assert VY.front_gate(_yield(), {}, 10.0) == (None, None)
    fl = {"action": "yield", "card": 0, "mib": 8000, "t": 100.0}
    out, send = VY.front_gate(_query(), fl, 130.0)
    assert out.success and send is None and out.state["state"] == "waiting" and out.state["waiting_s"] == 30.0 and out.state["asked_mib"] == 8000
    out, send = VY.front_gate(_resume(), fl, 130.0)
    assert out.success and "withdrawn" in out.message
    assert isinstance(send, VramYieldReqInput) and (send.action, send.reply) == ("resume", False)      # no answer may come back for it
    out, send = VY.front_gate(_yield(4000), fl, 130.0)
    assert not out.success and send is None and "one command at a time" in out.message


# ---- the origin's intake hold --------------------------------------------------------------------------------------------------------------
def test_new_work_waits_at_the_origin_and_enters_in_its_order():
    h = RR.IntakeHold()
    a, b, img = _Work("a"), _Work("b"), ImageGenReqInput(prompt="x", rid="img")
    probe, flush, y = _Work("HEALTH_CHECK_1"), FlushCacheReqInput(), _yield()
    passed = RR.intake_hold_split(h, [a, flush, img, probe, y, b])
    assert passed == [flush, probe, y]                         # control requests, the health probe and the yield's own pass
    assert h.held == [a, img, b] and h.counters["held"] == 3
    # the client of 'img' goes away: its abort passes and the held request does not run later
    ab = AbortReq(rid="img")
    assert RR.intake_hold_split(h, [ab]) == [ab]
    assert h.held == [a, b] and h.counters["dropped_by_abort"] == 1
    assert h.take() == [a, b] and h.held == [] and h.counters["released"] == 2


# ---- the intake --------------------------------------------------------------------------------------------------------------------------
def test_a_yield_is_queued_and_new_work_waits_from_then_on(caplog):
    w = World()
    with caplog.at_level(logging.INFO):
        assert w.y.handle(_yield(8000)) is None                # answered when the memory is free
    assert w.intake.on and len(w.y.queue) == 1
    assert "ASK card=0 mib=8000" in caplog.text and "running 1, waiting 2" in caplog.text
    out = w.y.handle(_query())
    assert out.success and out.state["state"] == "waiting" and out.state["asked_mib"] == 8000
    out = w.y.handle(_yield(4000, rid="y2"))
    assert not out.success and "already waiting" in out.message and len(w.y.queue) == 1


def test_what_is_refused_at_the_intake_is_named(monkeypatch):
    w = World()
    out = w.y.handle(_yield(8000, card=1))                 # no partner card known to this process
    assert not out.success and "no such card" in out.message and not w.intake.on and not w.y.queue
    w.exec_error = RuntimeError("no KVELASTIC executor in this process")
    out = w.y.handle(_yield(8000))
    assert not out.success and "no KVELASTIC executor" in out.message and not w.intake.on
    w.exec_error = None
    monkeypatch.setenv(VY.ENV, "0")
    out = w.y.handle(_yield(8000))
    assert not out.success and "switched off" in out.message and not w.intake.on


def test_the_state_of_an_idle_server_says_what_the_card_could_give():
    w = World()
    st = w.y.handle(_query()).state
    assert st["state"] == "idle" and st["free_mib"] == 1119 and st["card_uuid"] == "GPU-test"
    assert st["giveable_mib"] == round(1119 + 12578 + 2600 + 28 * LAYER - 400)
    out = w.y.handle(_resume())
    assert out.success and "nothing is given" in out.message


def test_a_resume_withdraws_a_yield_that_still_waits(caplog):
    w = World()
    w.y.handle(_yield(8000))
    with caplog.at_level(logging.INFO):
        out = w.y.handle(_resume())
    assert out.success and "withdrawn" in out.message
    assert not w.intake.on and not w.y.queue and w.card.ev == []          # nothing was given
    (req, ans), = w.answers                                                   # the yield's own call is answered: it did not happen
    assert req.rid == "y1" and not ans.success and "withdrawn" in ans.message and "WITHDRAWN" in caplog.text
    # the front's withdrawal carries reply=False: the module's entry sends no second answer for it (see VY.handle)


# ---- the card is given, held, taken back ---------------------------------------------------------------------------------------------------
def test_the_card_is_given_held_and_taken_back(caplog):
    text1, text2, probe = _Work("t1"), _Work("t2"), _Work("HEALTH_CHECK_9")
    w = World(script=[[text1], [probe], [_query()], [text2], [], [_resume()]])
    w.y.handle(_yield(8000))
    with caplog.at_level(logging.INFO):
        w.y.on_idle()
    c = w.card
    # the release is the phase's own order, booked under the yield's name; the way back mirrors it
    assert c.ev == [("hold", True), ("room", 7905.0), ("book", VY.LEDGER_NAME, 8000.0), ("book", VY.LEDGER_NAME, 0.0), ("room_back",),
                    ("hold", False)]
    assert c.names == (VY.CONSUMER, VY.LEDGER_NAME)
    (yreq, yans), (qreq, qans), (rreq, rans) = w.answers
    assert yreq.rid == "y1" and yans.success and yans.state["state"] == "held" and yans.state["free_mib"] == 9024
    assert yans.state["free_at_handover_mib"] == 9024 and yans.state["free_before_mib"] == 1119 and yans.state["released_mib"] == 7905
    assert qans.success and qans.state["state"] == "held" and qans.state["requests_waiting_at_origin"] == 1
    assert rreq.rid == "r1" and rans.success and rans.state["state"] == "idle" and "goes on" in rans.message
    assert w.health == [probe]                                                # a paused server answers its health probes alive
    assert w.intake.held == [text1, text2] and not w.intake.on                # the work enters in its arrival order now
    assert w.windows == ["vram yield over"] and w.y.held is None and c.free == 1119.0 and c.booked == 0.0
    assert "GIVEN card=0 asked=8000 MiB: free now 9024 MiB" in caplog.text and "PAUSED until 'resume' -- no deadline" in caplog.text
    assert "BACK card=0" in caplog.text and "2 request(s) that waited at the origin enter now" in caplog.text


def test_a_large_yield_takes_the_dense_weights_too():
    w = World(script=[[_resume()]])
    w.y.handle(_yield(15000))
    w.y.on_idle()
    names = [e[0] for e in w.card.ev]
    assert names == ["hold", "room", "dense_out", "book", "book", "dense_back", "room_back", "hold"]
    assert w.answers[0][1].state["free_mib"] >= 15400 and w.answers[0][1].state["dense_mib"] > 0
    assert w.card.free == 1119.0


def test_the_way_back_waits_for_the_other_process_without_a_deadline(caplog):
    """'Weiter' while the other process still holds the memory: nothing is taken back, named with both numbers, tried again by itself."""
    w = World()

    def take():                     # the other process allocates what it was given
        w.card.other = 8000.0

    def leave():                    # ... and ends, later
        w.card.other = 0.0

    w.script = [take, [_resume()], [_query()], [], [], leave, [], [], [], [], [], [], [], [], [], [], []]
    w.y.handle(_yield(8000))
    with caplog.at_level(logging.INFO):
        w.y.on_idle()
    (_y, yans), (_r, rans), (_q, qans) = w.answers
    assert yans.success
    assert not rans.success and "8000 MiB are still in use by another process" in rans.message and "nothing is taken back" in rans.message
    assert "card 0 has 1024 MiB free now and had 9024 at the hand-over" in rans.message
    assert qans.state["state"] == "resuming" and "still in use" in qans.state["not_back_because"]
    # taken back by the retries once the memory was free -- and never before (the model's room_back asserts it)
    assert w.card.free == 1119.0 and w.y.held is None and not w.intake.on
    assert w.y.counters["resume_refused"] == 1 and w.y.counters["back_retries"] >= 1 and w.y.counters["resumed"] == 1
    assert caplog.text.count("RESUME NOT YET") == 1                          # the retries are silent


@pytest.mark.parametrize("free_before", [321.0, 40.0, 399.0])
def test_419_a_card_that_was_below_the_hard_line_before_the_yield_is_taken_back(free_before):
    """Device Z1E46 30.11.: the card had 321 MiB free BEFORE the yield; nobody else used it; every resume was refused with "would leave
    321 (hard line 400)" and the server stayed paused. The way back restores the card as it was -- the line is not its business."""
    w = World(card=Card(free=free_before), script=[[_resume()]])
    w.y.handle(_yield(12000))
    w.y.on_idle()
    (_y, yans), (_r, rans) = w.answers
    assert yans.success and yans.state["free_before_mib"] == round(free_before)
    assert rans.success and rans.state["state"] == "idle", rans.message
    assert w.card.free == free_before and w.y.held is None and not w.intake.on


def test_419_below_the_line_before_and_another_process_still_there_is_refused():
    w = World(card=Card(free=321.0))

    def take():
        w.card.other = 500.0

    def leave():
        w.card.other = 0.0

    w.script = [take, [_resume()], [], leave, [], [], [], [], [], [], [], [], [], [], [], []]
    w.y.handle(_yield(12000))
    w.y.on_idle()
    (_y, _ya), (_r, rans) = w.answers
    assert not rans.success and "500 MiB are still in use by another process" in rans.message and "had 321 free before the yield" in rans.message
    assert w.card.free == 321.0 and w.y.held is None          # ... and taken back by the retries once it left


def test_a_failed_step_of_the_way_back_keeps_the_server_paused_and_is_retried():
    c = Card()
    c.fail_reload = 2
    w = World(card=c, script=[[_resume()], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []])
    w.y.handle(_yield(15000))
    w.y.on_idle()
    (_y, _ya), (_r, rans) = w.answers
    assert not rans.success and "a step of the way back failed" in rans.message and rans.state["state"] == "restoring"
    assert [e[0] for e in c.ev].count("dense_back") == 3 and c.free == 1119.0 and w.y.held is None
    assert [e[0] for e in c.ev][-2:] == ["room_back", "hold"]               # the room went back only behind the dense weights


def test_a_yield_the_card_cannot_pay_changes_nothing():
    w = World()
    w.y.handle(_yield(30000))
    w.y.on_idle()
    (req, ans), = w.answers
    assert not ans.success and "SHORT by" in ans.message and w.card.ev == []
    assert not w.intake.on and not w.y.queue and w.y.held is None and ans.state["state"] == "idle"


def test_a_second_yield_and_a_silent_resume_during_the_hold():
    w = World(script=[[_yield(2000, rid="y2")], [_resume(reply=False)]])
    w.y.handle(_yield(8000))
    w.y.on_idle()
    (_y, _ya), (y2, y2ans) = w.answers                                        # the silent resume got no answer
    assert y2.rid == "y2" and not y2ans.success and "given already" in y2ans.message and "resume first" in y2ans.message
    assert w.y.held is None and w.card.free == 1119.0


def test_the_hold_does_not_end_by_an_error(monkeypatch, caplog):
    monkeypatch.setattr(VY.time, "sleep", lambda s: None)

    def boom():
        raise RuntimeError("socket hiccup")

    w = World(script=[boom, [_resume()]])
    w.y.handle(_yield(8000))
    with caplog.at_level(logging.INFO):
        w.y.on_idle()
    assert w.y.held is None and w.card.free == 1119.0 and "the hold's loop raised (RuntimeError: socket hiccup)" in caplog.text


def test_the_held_line_is_said_without_a_resume(caplog):
    w = World(script=[[] for _ in range(700)] + [[_resume()]])               # 700 x 100 ms = 70 s of hold
    w.y.handle(_yield(8000))
    with caplog.at_level(logging.INFO):
        w.y.on_idle()
    assert caplog.text.count("HELD card=0 asked=8000 MiB") == 1 and "no resume yet" in caplog.text


# ---- the executor and the hands say who the phase is for -----------------------------------------------------------------------------------
def test_an_image_phase_resets_the_yields_names():
    c = Card()
    ex = IX.ImagePhaseExec(c.hands())
    assert ex.begin(0, 0, need_mib=2000.0, load=False, consumer=(VY.CONSUMER, VY.LEDGER_NAME)) and c.names == (VY.CONSUMER, VY.LEDGER_NAME)
    assert ex.consumer == VY.CONSUMER and ex.end()
    assert ex.begin(0, 0, need_mib=2000.0, load=False) and c.names == ("image-phase", "image part") and ex.consumer == "" and ex.end()


def test_the_real_hands_book_a_yield_under_its_own_name(monkeypatch):
    from flliper.srt import formhp_image_hands as IH
    from flliper.srt import formhp_vram_ledger as VL

    seen = []
    monkeypatch.setattr(VL, "hold", lambda name, mib, **kw: seen.append((name, float(mib))))
    rh = IH.RealHands(sched=object())
    rh.loaded_once, rh.residue_mib = True, 384.0                              # the image part's standing residue of an earlier image
    rh.book(0.0)
    assert seen == [(IH.LEDGER_NAME, 384.0)]
    rh.set_consumer(VY.CONSUMER, VY.LEDGER_NAME)
    rh.book(8000.0)
    rh.book(0.0)
    assert seen[1:] == [(VY.LEDGER_NAME, 8000.0), (VY.LEDGER_NAME, 0.0)] and rh.consumer == VY.CONSUMER
    rh.set_consumer()
    assert (rh.consumer, rh.ledger_name) == (IH.ROOM_CONSUMER, IH.LEDGER_NAME)
    assert callable(rh.hands().set_consumer)


def test_the_modules_entry_sends_no_answer_for_a_message_without_reply():
    class Chan:
        socket = object()

    class Sched:
        pass

    s = Sched()
    s.ipc_channels = type("I", (), {"send_to_tokenizer": Chan()})()
    w = World()
    s.__dict__["_vram_yield"] = w.y
    assert isinstance(VY.handle(s, _query()), VramYieldReqOutput)
    w.y.handle(_yield(8000))
    assert VY.handle(s, _resume(reply=False)) is None and not w.y.queue      # withdrawn, the one answer went to the yield's own call
    assert len(w.answers) == 1 and "withdrawn" in w.answers[0][1].message
    follower = Sched()
    follower.ipc_channels = type("I", (), {"send_to_tokenizer": type("C", (), {"socket": None})()})()
    assert VY.handle(follower, _query()) is None                               # a follower rank does nothing


# ---- the receiver itself: held work never reaches the wire, and comes first when the hold ends ---------------------------------------------
class _Sock:
    def __init__(self):
        self.items = []

    def pop(self):
        import zmq

        if not self.items:
            raise zmq.ZMQError()
        return self.items.pop(0)

    def poll(self, timeout_ms):
        return bool(self.items)


def _receivers():
    import types

    sent = []

    def broadcast(data, rank, dist_group=None, src=0, **_kw):
        if rank == src:
            sent.append(list(data) if data is not None else data)
            return data
        return list(sent[-1])

    def one(rank, tok):
        ps = types.SimpleNamespace(pp_rank=0, pp_size=1, tp_size=2, tp_rank=rank, attn_tp_rank=rank, attn_tp_size=2, attn_cp_rank=0,
                                   attn_cp_size=1, attn_dp_rank=0)
        args = types.SimpleNamespace(enable_dp_attention=False, enable_phase_flip=False, language_only=False, encoder_transfer_backend=None)
        return RR.SchedulerRequestReceiver(
            recv_from_tokenizer=tok, recv_from_rpc=_Sock(), recv_skipper=None, input_blocker=None, mm_receiver=None, ps=ps,
            tp_group=types.SimpleNamespace(rank=rank, ranks=[0, 1]), tp_cpu_group=object(), attn_tp_group=None, attn_tp_cpu_group=None,
            attn_cp_group=None, attn_cp_cpu_group=None, world_group=None, server_args=args,
            model_config=types.SimpleNamespace(is_multimodal=False), max_recv_per_poll=-1, stream_output=lambda *a, **k: None,
            get_last_forward_mode=lambda: None)

    tok = _Sock()
    return tok, one(0, tok), one(1, _Sock()), sent, broadcast


def test_held_work_never_reaches_the_wire_and_enters_first_when_the_hold_ends(monkeypatch):
    tok, origin, peer, sent, broadcast = _receivers()
    monkeypatch.setattr(RR, "sock_recv", lambda sock, _flags=None: sock.pop())
    monkeypatch.setattr(RR, "broadcast_pyobj", broadcast)
    monkeypatch.setattr(RR, "unwrap_shm_features", lambda _r: None)

    def intake(items):
        tok.items = list(items)
        got0 = origin.recv_requests()
        return [getattr(r, "rid", None) or type(r).__name__ for r in got0], [getattr(r, "rid", None) or type(r).__name__ for r in peer.recv_requests()]

    y = _yield()
    assert intake([_Work("a"), y]) == (["a", "y1"], ["a", "y1"])             # no hold yet: everything enters
    origin.intake_hold.on = True                                               # the yield was dispatched: the hold is on
    assert intake([_Work("b"), FlushCacheReqInput(), _Work("c")]) == (["FlushCacheReqInput"], ["FlushCacheReqInput"])
    assert [r.rid for r in origin.intake_hold.held] == ["b", "c"]
    assert intake([]) == ([], [])                                              # held work stays held while the hold is on
    # the scheduler thread holds the card and reads the socket itself: nothing is broadcast by that read
    tok.items = [_Work("d"), _resume()]
    n = len(sent)
    msgs = origin.pull_origin_held(0)
    assert [getattr(m, "rid", None) for m in msgs] == ["d", "r1"] and len(sent) == n and origin.pull_origin_held(0) == []
    assert RR.intake_hold_split(origin.intake_hold, [msgs[0]]) == []
    origin.intake_hold.on = False                                              # the card is back
    assert intake([_Work("e")]) == (["b", "c", "d", "e"], ["b", "c", "d", "e"])   # arrival order, on every rank alike
    assert origin.intake_hold.held == [] and peer.intake_hold.held == []


# ---- the front: one call in flight, and what must not wait behind it -----------------------------------------------------------------------
def test_the_front_serves_a_query_and_a_withdrawal_while_the_yields_call_is_in_flight():
    import asyncio

    from flliper.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

    class Front:
        vram_yield = TokenizerControlMixin.vram_yield

        def __init__(self):
            self.sent, self.unanswered, self.gate = [], [], None

        def auto_create_handle_loop(self):
            pass

        def _dispatch_to_scheduler(self, obj):
            self.unanswered.append(obj)

        async def vram_yield_communicator(self, obj):
            self.sent.append(obj)
            if obj.action == "yield":
                await self.gate.wait()                                         # the scheduler waits for the requests before it
                return [VramYieldReqOutput(success=False, message="withdrawn by a resume")]
            return [VramYieldReqOutput(success=True, message="from the scheduler")]

    async def run():
        f = Front()
        f.gate = asyncio.Event()
        task = asyncio.ensure_future(f.vram_yield(_yield(8000)))
        await asyncio.sleep(0)
        q = await f.vram_yield(_query())
        assert q.success and q.state["state"] == "waiting" and len(f.sent) == 1          # answered by the front, nothing sent
        second = await f.vram_yield(_yield(4000, rid="y2"))
        assert not second.success and len(f.sent) == 1
        r = await f.vram_yield(_resume())
        assert r.success and "withdrawn" in r.message and len(f.sent) == 1
        (msg,) = f.unanswered
        assert (msg.action, msg.reply) == ("resume", False)                    # the scheduler answers the yield's call, not this message
        f.gate.set()
        out = await task
        assert not out.success and f.__dict__["_vram_yield_inflight"] == {}
        q2 = await f.vram_yield(_query())                                      # nothing in flight any more: the scheduler answers
        assert q2.message == "from the scheduler" and len(f.sent) == 2

    asyncio.run(run())


# ---- the three endpoints -------------------------------------------------------------------------------------------------------------------
def test_the_endpoints_answer_200_409_400_and_are_admin_routes(monkeypatch):
    import asyncio
    import json
    import types

    from flliper.srt.entrypoints import http_server as HS
    from flliper.srt.utils.auth import AuthLevel

    seen = []

    class TM:
        async def vram_yield(self, obj):
            seen.append((obj.action, obj.card, obj.mib))
            if obj.action == "resume":
                return VramYieldReqOutput(success=False, message="FORMHP-VRAM-YIELD: card 0 has 1024 MiB free now ...", state={"state": "resuming"})
            return VramYieldReqOutput(success=True, message="ok", state={"state": "held", "free_mib": 9024})

    monkeypatch.setattr(HS, "_global_state", types.SimpleNamespace(tokenizer_manager=TM()))

    def req(body=b"", query=None):
        async def _body():
            return body

        return types.SimpleNamespace(body=_body, query_params=dict(query or {}))

    def call(fn, *a, **k):
        resp = asyncio.run(fn(*a, **k))
        return resp.status_code, json.loads(resp.body)

    code, out = call(HS.vram_yield, req(b'{"card": 0, "mib": 8000}'))
    assert code == 200 and out["success"] and out["state"]["free_mib"] == 9024
    code, out = call(HS.vram_resume, req(b""))                                # an empty body = card 0
    assert code == 409 and not out["success"] and "1024 MiB free" in out["message"] and out["state"]["state"] == "resuming"
    code, out = call(HS.vram_state, req(query={"card": "0"}))
    assert code == 200 and out["state"]["state"] == "held"
    assert seen == [("yield", 0, 8000), ("resume", 0, 0), ("query", 0, 0)]
    code, out = call(HS.vram_yield, req(b'{"card": 0}'))                      # no MiB: the caller's body, nothing reaches the scheduler
    assert code == 400 and "mib=None" in out["message"] and len(seen) == 3
    code, out = call(HS.vram_yield, req(b"{not json"))
    assert code == 400 and len(seen) == 3
    # a command that pauses the whole text server is an admin route (loopback trusted, else the admin key -- utils/auth.py)
    for fn in (HS.vram_yield, HS.vram_resume, HS.vram_state):
        assert getattr(fn, "_auth_level", None) == AuthLevel.ADMIN_OPTIONAL
    paths = {r.path: sorted(r.methods) for r in HS.app.routes if getattr(r, "path", "").startswith("/vram/")}
    assert paths == {"/vram/yield": ["POST"], "/vram/resume": ["POST"], "/vram/state": ["GET"]}


# ---- (421) the partner cards: a V100's tail residents yield (released on the card), a 3080 cannot ------------------------------------------
class Peer:
    """The partner cards as the Hauptverteiler and the exchange's driver show them (numbers of Z1E45: 3080 free 791, v100a 3033,
    v100b 6595 MiB). A room: out (the LEND is on the wire) -> lent -> home (the RETURN is out, the residents come home) -> gone."""

    def __init__(self):
        self.kinds = {1: "pool", 2: "pool", 3: "release", 4: "release", 5: "moves", 6: "unready"}
        self.base = {1: 791.0, 2: 791.0, 3: 3033.0, 4: 6595.0, 5: 5000.0, 6: 5000.0}
        self.ceil = {3: 5000.0, 4: 4000.0}
        self.rooms, self.other, self.ev = {}, {}, []
        self.lent_after = 2             # looks until the card acked the LEND
        self.nack = False               # the card refuses the LEND: the room disappears
        self.late_nack = False          # the host counted the LEND acked, the card's OWN (late) answer is a refusal: the room stands
        self.lend_refused = ""          # the Hauptverteiler starts no room
        self.on_wire = True             # the LEND left (it cannot be recalled); False = the channel never took it
        self.home_after = 2             # looks until the residents are home
        self.back_refused = 0
        self.lost = False
        self.busy, self.stands = None, False    # what the exchange between the cards has under way; does it stand clear (test_formhp_vram_yield_exchange_1228: the real one)

    def clear(self):
        self.stands = True
        return self.busy

    def go_on(self):
        self.stands = False

    def cards(self):
        return sorted(self.kinds)

    def kind(self, c):
        return self.kinds.get(int(c))

    def free(self, c):
        r = self.rooms.get(int(c))
        return self.base[int(c)] + (r["mib"] if r and r["state"] == "lent" else 0.0) - self.other.get(int(c), 0.0)

    def ceiling(self, c):
        return self.ceil.get(int(c))

    def lend(self, c, mib):
        assert self.stands and self.busy is None, "rows are asked of a card while the exchange has a copy under way"
        self.ev.append(("lend", int(c), round(float(mib))))
        if self.lend_refused:
            return False, self.lend_refused
        self.rooms[int(c)] = {"mib": float(mib), "state": "out", "n": 0, "left": 0}
        return True, ""

    def step(self, c):
        r = self.rooms.get(int(c))
        if r is None or r["state"] == "home":
            return None                 # the Hauptverteiler's book holds no room (never started / refused / its RETURN was accepted)
        if r["state"] == "out":
            r["n"] += 1
            if r["n"] >= self.lent_after:
                if self.nack:
                    del self.rooms[int(c)]
                    return None
                r["state"] = "lent"
                if self.late_nack:
                    r["mib"] = 0.0          # nothing left the card
                    return "refused"
        return "refused" if (self.late_nack and r["state"] == "lent") else r["state"]

    def back(self, c):
        self.ev.append(("back", int(c)))
        r = self.rooms.get(int(c))
        if r is None or r["state"] == "home":
            return True
        if self.back_refused > 0:
            self.back_refused -= 1
            return False
        if r["state"] == "out":
            if self.on_wire:
                return False            # a LEND on the wire cannot be recalled: asked again after its ack
            del self.rooms[int(c)]      # nothing left the host: the room is simply closed
            return True
        r["state"], r["left"] = "home", self.home_after
        return True

    def home(self, c, wait_s):
        r = self.rooms.get(int(c))
        if self.lost:
            return False, "LOST: the card cannot bring its residents home"
        if r is None:
            return True, ""
        if r["state"] != "home":
            return False, f"its RETURN is not out (room {r['state']})"
        r["left"] -= 1
        if r["left"] <= 0:
            del self.rooms[int(c)]
            return True, ""
        return False, "its RETURN is return-sent"


def test_421_a_v100_gives_through_its_yield_room_and_resume_is_answered_when_everyone_is_home(caplog):
    p = Peer()
    p.home_after = 3
    #            the LEND's ack is out | the hold: work, a query, the resume | the residents are still on their way
    w = World(peer=p, script=[[], [_Work("t1")], [_query()], [_resume()], []])
    assert w.y.handle(_yield(8000, card=4)) is None and w.intake.on
    with caplog.at_level(logging.INFO):
        w.y.on_idle()                                   # 8000 + line 400 - free 6595 = 1805 MiB of rows; the thread stands until it is over
    (yreq, yans), (_q, qans), (_r, rans) = w.answers
    assert p.ev == [("lend", 4, 1805), ("back", 4)]
    assert yans.success and yans.state["card"] == 4 and yans.state["free_mib"] == 8400 and yans.state["free_before_mib"] == 6595
    assert yans.state["released_mib"] == 1805 and "card 4 gives 8000 MiB: 8400 MiB are free now, the text server" in yans.message
    assert qans.state["state"] == "held" and qans.state["card"] == 4 and qans.state["requests_waiting_at_origin"] == 1
    # the resume's answer came only AFTER the residents were home (three looks), with the way back's time -- and only then is the intake open
    assert rans.success and rans.state["card"] == 4 and rans.state["back_ms"] >= 0 and p.rooms == {}
    assert not w.intake.on and [r.rid for r in w.intake.held] == ["t1"] and w.y.held is None and not w.y.pending() and not p.stands
    assert w.card.ev == [] and w.windows == [], "a V100's yield never touches the 5090 (nor its ledger window)"
    assert w.y.counters["resume_refused"] == 0, "residents on their way home are not a refusal"
    assert "RELEASING card=4 mib=8000" in caplog.text and "GIVEN card=4 asked=8000 MiB: free now 8400 MiB" in caplog.text
    assert "BACK card=4" in caplog.text


def test_421_enough_free_already_releases_no_row():
    p = Peer()
    w = World(peer=p, script=[[_resume()]])
    w.y.handle(_yield(4000, card=4))                    # 4000 + 400 <= 6595 free
    w.y.on_idle()
    (_y, yans), (_r, rans) = w.answers
    assert yans.success and yans.state["free_mib"] == 6595 and yans.state["released_mib"] == 0 and rans.success
    assert p.ev == [("back", 4)] and p.rooms == {} and not p.stands      # nothing was lent; the way back finds nothing to return


def test_421_what_a_partner_card_cannot_give_is_named():
    p = Peer()
    w = World(peer=p)
    out = w.y.handle(_yield(4000, card=1))              # a 3080
    assert not out.success and "a 3080" in out.message and "BAR1" in out.message and "never unmapped" in out.message and not w.intake.on
    assert "no such card" in w.y.handle(_yield(4000, card=7)).message
    assert "only by moving its experts away" in w.y.handle(_yield(4000, card=5)).message
    assert "reported no release geometry" in w.y.handle(_yield(4000, card=6)).message
    w.y.handle(_yield(9000, card=3))                    # v100a: 9000 + 400 - 3033 = 6367 MiB of rows, its tails release 5000
    w.y.on_idle()
    (_y, ans), = w.answers
    assert not ans.success and "SHORT by 1367 MiB" in ans.message and p.ev == [] and not w.intake.on and not w.y.queue and not p.stands


@pytest.mark.parametrize("how", ["no-room", "nack", "late-nack", "never-sent", "ack-late"])
def test_421_a_release_that_does_not_come_is_refused_and_the_room_is_home_before_anything_runs(how):
    p = Peer()
    w = World(peer=p)
    w.script = [[] for _ in range(4000)]                # 10 ms a look: 30 s are 3000 looks
    if how == "no-room":
        p.lend_refused = "Schwanz unmoeglich: 1805 MiB nicht zu loesen"
    elif how == "nack":
        p.nack = True
    elif how == "late-nack":
        p.late_nack = True
    elif how == "never-sent":
        p.lent_after, p.on_wire = 10 ** 9, False
    else:
        p.lent_after = 3100                             # the ack comes after the 30 s
    w.y.handle(_yield(8000, card=4))
    w.y.on_idle()
    (_y, ans), = w.answers
    assert not ans.success and not w.intake.on and not w.y.queue and w.y.lending is None and w.y.held is None
    assert p.rooms == {} and not p.stands, "no room stays out behind a refused yield, and the exchange goes on"
    if how == "no-room":
        assert "did not start -- Schwanz unmoeglich" in ans.message
    elif how == "nack":
        assert "the card refused the release" in ans.message
    elif how == "late-nack":    # the books said lent: the room was RETURNED and awaited before the refusal was answered
        assert "the card refused the release" in ans.message and p.ev == [("lend", 4, 1805), ("back", 4)]
    elif how == "never-sent":
        assert "not lent 30 s after its LEND went out" in ans.message and p.ev == [("lend", 4, 1805), ("back", 4)]
    else:   # the LEND could not be recalled: its ack was awaited, THEN the room returned and its residents awaited
        assert "not lent 30 s" in ans.message and p.ev == [("lend", 4, 1805), ("back", 4), ("back", 4)]


def test_421_the_way_back_of_a_v100_waits_for_the_other_process_too():
    p = Peer()
    p.lent_after = 1
    w = World(peer=p)

    def take():
        p.other[4] = 7000.0                             # the other process took 7000 of the 8000 MiB it was given

    def leave():
        p.other[4] = 0.0

    w.script = [take, [_resume()], [], leave] + [[] for _ in range(16)]
    w.y.handle(_yield(8000, card=4))
    w.y.on_idle()
    (_y, _ya), (_r, rans) = w.answers
    # backing the 1805 MiB of slots again would leave the card below zero: refused. (A process that holds LESS than the card had free
    # before the yield does not stand in the way back's way -- the slots fit beside it.)
    assert not rans.success and "card 4 has 1400 MiB free now and had 8400 at the hand-over: 7000 MiB are still in use" in rans.message
    assert p.ev.count(("back", 4)) == 1 and w.y.held is None and p.rooms == {}     # taken back once, by the retries, after the other left
    assert w.y.counters["resume_refused"] == 1


def test_421_a_resume_while_the_lend_is_out_withdraws_the_yield_and_the_room_goes_home_first():
    p = Peer()
    p.lent_after = 3
    w = World(peer=p, script=[[_resume("rX")], [], [], []])
    w.y.handle(_yield(8000, card=4))
    w.y.on_idle()
    (yreq, yans), (rreq, rans) = w.answers
    assert yreq.rid == "y1" and not yans.success and "withdrawn by a resume while card 4 was being released" in yans.message
    assert rreq.rid == "rX" and rans.success and "withdrawn" in rans.message
    assert p.ev == [("lend", 4, 1805), ("back", 4)] and p.rooms == {} and not w.intake.on and w.y.held is None and not p.stands
    assert w.y.counters["withdrawn"] == 1 and w.y.counters["refused"] == 0 and w.y.counters["given"] == 0


def test_421_a_card_that_cannot_bring_its_residents_home_keeps_the_server_paused_by_name():
    p = Peer()
    p.lent_after = 1
    w = World(peer=p, script=[[_resume()], [_query()]])
    w.y.handle(_yield(8000, card=4))
    p_lost = []

    def lose():
        p.lost = True
        p_lost.append(1)
        return [_resume("r2")]

    w.script = [lose, [_query()]]
    with pytest.raises(ScriptEnd):                      # the hold never ends: the script runs out while it still stands
        w.y.on_idle()
    (_y, _ya), (_r2, r2ans), (_q, qans) = w.answers
    assert not r2ans.success and "LOST" in r2ans.message and "stays paused" in r2ans.message
    assert qans.state["state"] == "restoring" and "LOST" in qans.state["not_back_because"] and w.intake.on and w.y.held is not None


def test_421_the_state_lists_every_card():
    p = Peer()
    st = World(peer=p).y.handle(_query()).state
    assert st["cards"]["1"] == {"kind": "3080", "can_yield": False, "free_mib": 791, "why_not": "rows are bound into the 5090 through BAR1 and never unmapped"}
    assert st["cards"]["3"] == {"kind": "V100", "can_yield": True, "free_mib": 3033, "giveable_mib": 3033 + 5000 - 400}
    assert st["cards"]["4"]["giveable_mib"] == 6595 + 4000 - 400 and st["card"] == 0 and st["giveable_mib"] > 0
    assert st["cards"]["5"]["can_yield"] is False and "exchange jobs" in st["cards"]["5"]["why_not"]
    assert st["cards"]["6"]["why_not"] == "no release geometry reported"


# ---- (423) the existing way's three gaps for a yield to another user --------------------------------------------------------------------------
def test_423_the_away_mark_is_the_yield_mark_plus_no_preload():
    from flliper.srt import formhp_peer_rows as PR

    plain = PR.rows_cells(5, {3: 64, 7: 0}, yield_=True)
    away = PR.rows_cells(5, {3: 64, 7: 0}, yield_=True, away=True)
    assert plain[:, 1].tolist() == [PR.YIELD_ROWS_MARK] * 2 and away[:, 1].tolist() == [PR.YIELD_AWAY_MARK] * 2
    assert (plain[:, [0, 2, 3, 4]] == away[:, [0, 2, 3, 4]]).all() and PR.YIELD_AWAY_MARK not in (PR.YIELD_ROWS_MARK, PR.LB_ROWS_MARK, -1)
    assert PR.rows_cells(5, {3: 64}, away=True)[:, 1].tolist() == [-1], "away without yield_ is no mark of its own"


def test_423_a_demand_arenas_tail_is_planned_by_its_residents_not_by_its_free_slots():
    """Z1E50, v100b: the geometric price took a tail of free slots (heat 0) -- 185 residents, 814 MiB instead of 2831."""
    import numpy as np

    from flliper.srt import formhp_v100_room as VR

    L, E, cap, eb, tier = 2, 64, 16, 1000, 5
    tier_of = np.full((L, E), 0, np.int16)
    slot_of = np.full((L, E), -1, np.int32)
    # layer 0: 4 residents in the LOW slots 0..3, the 12 top slots free; layer 1: full (16 residents)
    tier_of[0, :4], slot_of[0, :4] = tier, np.arange(4)
    tier_of[1, :16], slot_of[1, :16] = tier, np.arange(16)
    heat = np.ones((L, E), np.float32)
    geo_yield = lambda l, n: int(n) * eb                              # noqa: E731 -- the geometry: every slot of a tail counts

    def residents_yield(l, n):                                        # what the cascade's residents_only prices
        occ = np.zeros(cap, np.int64)
        sl = slot_of[l][tier_of[l] == tier]
        occ[sl] = 1
        return int(occ[::-1][: int(n)].sum()) * eb

    need = 8 * eb
    kept_g, _h, moves_g = VR.peer_tail_plan(tier_of, slot_of, heat, tier, [cap, cap], eb, need, 0, yield_fn=geo_yield)
    kept_r, _h, moves_r = VR.peer_tail_plan(tier_of, slot_of, heat, tier, [cap, cap], eb, need, 0, yield_fn=residents_yield)
    assert kept_g == {0: 8} and moves_g == 0, "the geometric price takes 8 FREE slots: no resident leaves, nothing is freed on a demand arena"
    assert moves_r == 8 and sum(residents_yield(l, cap - k) for l, k in kept_r.items()) >= need, "by residents: 8 residents leave"


def test_424_a_way_back_that_raises_still_answers_the_resume_and_is_tried_again():
    """Z1E51: the way back raised inside the first resume -- the retries brought the card back, the request was never answered and the
    front said "a resume of card 4 is on its way" for good."""
    p = Peer()
    p.lent_after = 1
    w = World(peer=p)
    real_home, n = p.home, [0]

    def home(c, wait_s):
        n[0] += 1
        if n[0] == 1:
            raise AttributeError("'NoneType' object has no attribute 'get'")
        return real_home(c, wait_s)

    p.home = home
    w.script = [[_resume()]] + [[] for _ in range(30)]
    w.y.handle(_yield(8000, card=4))
    w.y.on_idle()
    (_y, _ya), (rreq, rans) = w.answers
    assert rreq.rid == "r1" and not rans.success and "the way back raised AttributeError" in rans.message and "stays paused" in rans.message
    assert w.y.held is None and p.rooms == {} and not w.intake.on, "the retries brought the card back"
