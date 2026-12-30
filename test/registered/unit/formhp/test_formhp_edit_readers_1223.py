# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: the exchange's live edit in the idle step waits for the ROUNDS that may still read, not for the whole card (CascadeSwapDriver._edit_readers).

Device, start 11 of 23.12. (8aff78c6f8): 34 of 172 short prompts waited 111 ms in the planner, 20 of 44 stacks of a slow loop stood in ``idle_tick -> torch.cuda.synchronize``.

THE WORLD is test_formhp_xchg_batch_1223's: the real driver, executor and tables from their constructors, the 5090's compute stream as a queue that is worked off in order and may be rounds behind the
host, every row with a content, every expert of every layer read in every round. The edit put in front of the driver is the hardest one: two experts of the 5090 change rows IN PLACE and the map follows on
the stream -- a round that is still under way with the old map reads the wrong expert."""
import importlib.util
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_lane as fl  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("_er_world", Path(__file__).with_name("test_formhp_xchg_batch_1223.py"))
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)
D = SC.CascadeSwapDriver


def _lanes():
    def rt():
        return types.SimpleNamespace(_cursor=types.SimpleNamespace(next_layer=0, round=0, broken=None),
                                     tier_map=types.SimpleNamespace(tier_of=types.SimpleNamespace(device=torch.device("cpu"))),
                                     exchange=types.SimpleNamespace(window=torch.zeros(4, dtype=torch.uint8), geometry=types.SimpleNamespace(max_decode_rows=4)))

    return fl.HostLanes(rt(), rt())


@pytest.fixture
def w(monkeypatch):
    """The server between two requests: rounds launched, a job of the exchange one step before its live edit."""
    monkeypatch.delenv("FLLIPER_FORMHP_EDIT_READERS", raising=False)
    w = X.World(monkeypatch, seed=3)
    d, cards = w.d, w.cards
    monkeypatch.setattr(fl, "_HOST", _lanes())
    d.control.after_send = lambda *a, **k: None
    monkeypatch.setattr(X.Stream, "wait_stream", None, raising=False)            # (what tells a torch stream from an event)
    d.device, d.forward_stream = torch.device("cuda", 0), cards.main
    cards.cur = w.sched_stream = X.Stream(cards, own=True)                       # the scheduler's thread stands on a stream of its own
    w.card_waits, w.edits, w.threads = [], [], []
    monkeypatch.setattr(SC._bs, "predrain", lambda dev, blocking=True: w.card_waits.append("stream"))

    def whole_card(dev=None):
        w.card_waits.append("card")
        cards.idle()

    SC.torch.cuda.synchronize = whole_card
    monkeypatch.setattr(SC.threading, "Thread", lambda target, **k: types.SimpleNamespace(start=lambda: w.threads.append(target)))
    rung = w.rung = []
    monkeypatch.setattr(SC, "_cascade_event", rung.append)

    def edit():
        l, row = 1, cards.rows[X.H][1]
        a, b = int(row[0]), int(row[1])
        row[0], row[1] = b, a                                                    # the bytes, in place, now
        d.executor.tables.slot_of[l][a], d.executor.tables.slot_of[l][b] = 1, 0
        old, cards.cur = cards.cur, cards.main
        cards.edit([(l, a, X.H, 1, 0), (l, b, X.H, 0, 0)])                       # the map, in the order of the stream
        cards.cur = old
        w.edits.append(cards.under_way())
        d.state = d.IDLE

    monkeypatch.setattr(d, "_advance", edit)
    monkeypatch.setattr(d, "_advance_chain", edit)
    d.state, d.job = d.COMMITTING, types.SimpleNamespace(id=1, path={}, up=[], bup=[], flip=True, land_sent=True)
    yield w
    X.TG.reset_for_tests()


def _rounds(w, n):
    for _ in range(n):
        w.cards.launch(w.host.round_no)
        w.host.round_no += 1


def _step(w):
    return w.d.idle_tick(running=False, safe=True, device_busy=False)


def test_the_edit_waits_for_the_rounds_under_way_and_the_loop_goes_on(w):
    _rounds(w, 2)
    assert _step(w) is True and not w.edits and w.d.state == w.d.COMMITTING      # not yet; the job stays where it is
    assert w.cards.host_waits == 0 and w.card_waits == [] and len(w.threads) == 1 and w.d.skips["edit_readers"] == 1
    assert _step(w) is True and len(w.threads) == 1                              # one waiter, however often the loop comes by
    w.cards.step(X.L + 2)                                                        # the first of the two rounds is through
    assert _step(w) is True and not w.edits
    w.threads[0]()                                                               # its event: the second one is through too
    assert w.rung == ["fence"] and not w.cards.q
    _step(w)
    assert w.edits == [0]
    _rounds(w, 2)
    w.cards.idle()
    assert not w.cards.wrong and w.card_waits == [] and w.d.skips["edit_no_stop"] == 1


def test_mutant_an_edit_that_asks_nobody_is_a_wrong_read(w, monkeypatch):
    monkeypatch.setattr(D, "_edit_readers", lambda self, dev: [])
    _rounds(w, 2)
    _step(w)
    w.cards.idle()
    assert w.edits == [2] and w.cards.wrong and "should hold expert" in w.cards.wrong[0]


def test_copies_under_way_do_not_hold_the_planner(w):
    """The exchange's next batch, a return after a prompt, the K/V's copies: streams of their own."""
    w.cards.copies.append(types.SimpleNamespace(done=False, mark=types.SimpleNamespace(done=False)))
    _step(w)
    assert w.edits == [0] and w.card_waits == [] and w.cards.host_waits == 0 and not w.threads
    w.cards.copies.clear()


def _one_lane_only(w, monkeypatch):
    monkeypatch.setattr(fl, "_HOST", None)
    w.d.control.after_send = None


@pytest.mark.parametrize("lanes, who", [(2, "rounds"), (2, "a prompt's pass"), (2, "replay"), (2, "lane P"), (2, "this thread"), (1, "rounds"), (1, "a prompt's pass"), (1, "replay"), (1, "this thread")])
def test_every_reader_of_the_map_is_asked(w, monkeypatch, lanes, who):
    """One reader at a time is not through: no edit, no wait, its end rings. (The list of the readers: _edit_readers.)"""
    if lanes == 1:
        _one_lane_only(w, monkeypatch)
    ev = types.SimpleNamespace(done=False)
    ev.query, ev.synchronize = lambda: ev.done, lambda: setattr(ev, "done", True)
    if who == "replay":
        w.host.replay_done_event = ev
    elif who == "lane P":
        fl._HOST.p_end_event = ev
    elif who in ("rounds", "a prompt's pass"):                                   # one stream for both, and the ranges of a wide pass hand each other the baton on it
        _rounds(w, 1)
        w.cards.step(1 if who == "rounds" else 3)
    else:
        w.sched_stream.own = False                                               # the thread's own stream holds the rounds
        w.d.forward_stream = X.Stream(w.cards, own=True)
        _rounds(w, 1)
    assert _step(w) is True and not w.edits and len(w.threads) == 1 and w.card_waits == [] and w.cards.host_waits == 0
    w.threads[0]()
    _step(w)
    assert w.edits == [0] and w.card_waits == []


def test_a_forward_that_is_not_taken_over_yet_is_no_idle_step(w, monkeypatch):
    """The first door: a result in the overlap queue, a chunk between two passes, a batch -- the scheduler says "running" and the live edit is put off, whatever the streams say."""
    from flliper.srt.managers.schedule_batch import ScheduleBatch

    seen = []
    monkeypatch.setattr(SC, "_INSTALLED", w.d)
    monkeypatch.setitem(SC._EVENTS, "armed", False)
    monkeypatch.setattr(w.d, "idle_tick", lambda running=False: seen.append(running) or False)
    idle = dict(enable_overlap=True, last_batch=None, result_queue=[], chunked_req=None, waiting_queue=[], forward_stream=w.cards.main)
    for k, v in (("nothing", None), ("result_queue", [object()]), ("last_batch", types.SimpleNamespace(is_empty=lambda: False, forward_mode=None)), ("chunked_req", object())):
        SC.scheduler_idle_tick(types.SimpleNamespace(**{"running_batch": ScheduleBatch(reqs=[]), **idle, **({} if v is None else {k: v})}))
    assert seen == [False, True, True, True]


def test_every_switch_of_the_exchange_counts_for_the_copies_that_read_homes(monkeypatch):
    """KV-AHEAD's thread reads homes of the 5090 beside everything else and drops a batch that saw a commit. What it asks is the driver's ``jobs_done``: a switch that did not count would let a half-new row through."""
    x = X.World(monkeypatch, seed=1)
    n = 0
    for _ in range(120):
        sent, done = x.d.control.n_sent, x.d.jobs_done
        x.round()
        assert (x.d.control.n_sent > sent) == (x.d.jobs_done > done)
        n += x.d.control.n_sent - sent
    assert n > 10 and not x.cards.wrong
    import inspect

    from flliper.srt import formhp_kv_elastic as KE

    assert 'ex.commits = lambda: int(getattr(drv, "jobs_done", 0) or 0)' in inspect.getsource(KE)
    X.TG.reset_for_tests()


@pytest.mark.parametrize("why", ["switched off", "asked to yield", "rows copied ahead", "a place swap of PF2b", "no forward stream", "a record nobody orders", "commit events off",
                                 "one lane, commit events off", "one lane, not at the safe point"])
def test_where_the_readers_are_not_known_the_whole_card_is_waited_for(w, monkeypatch, why):
    d = w.d
    if why == "switched off":
        monkeypatch.setenv("FLLIPER_FORMHP_EDIT_READERS", "0")
    elif why == "asked to yield":
        d._cancel = True
    elif why == "rows copied ahead":
        d._prerow = object()
    elif why == "a place swap of PF2b":
        d._pf2b_swap = types.SimpleNamespace(state="commit_moved")
    elif why == "no forward stream":
        d.forward_stream = None
    elif why == "a record nobody orders":
        d.control.after_send = None
    else:
        if why.startswith("one lane"):
            _one_lane(w, monkeypatch)
        if why.endswith("commit events off"):
            monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_EVENTS", "0")
        else:
            real = D._edit_readers
            monkeypatch.setattr(D, "_edit_readers", lambda self, dev: (setattr(self, "_s2", False), real(self, dev))[1])
    _rounds(w, 2)
    _step(w)
    assert w.card_waits == ["stream", "card"] and w.edits == [0] and not w.threads
    _rounds(w, 1)
    w.cards.idle()
    assert not w.cards.wrong


def _one_lane(w, monkeypatch):
    """The Qwen and the 95B: nobody but the scheduler's thread launches a round. The edit goes out on that thread's own stream and is waited for there (test_formhp_relocev_s2_1109: the flip without lanes calls
    apply_cells, stream.synchronize, send in this order), so the 5090's map is new the moment the step returns; the 3080 switches at its next round boundary. The edit here is a pair of the last layer that
    changes places between the two, its bytes lie in the free rows already: a round under way that has not come to that layer asks the 3080 for an expert it does not have yet."""
    d, cards, l = w.d, w.cards, X.L - 1
    monkeypatch.setattr(fl, "_HOST", None)
    d.control.after_send = None
    x, y = int(cards.rows[X.H][l, 0]), int(cards.rows[X.A][l, 0])                # one of the 5090's, one of the 3080's
    free = {t: X.ROWS[t] - 1 for t in (X.H, X.A)}

    def edit():
        cards.rows[X.H][l, free[X.H]], cards.rows[X.A][l, free[X.A]] = y, x
        cards.booked[X.A][(l, x)] = free[X.A]
        cells = [(l, x, X.A, free[X.A], 0), (l, y, X.H, free[X.H], 0)]
        cards._edit(X.np.asarray(cells, int))
        d.control.send(cells, None, kind=X.FC.KIND_COMMIT)
        w.edits.append(cards.under_way())
        d.state = d.IDLE

    monkeypatch.setattr(d, "_advance", edit)
    monkeypatch.setattr(d, "_advance_chain", edit)


def test_one_lane_asks_the_rounds_and_nobody_else(w, monkeypatch):
    """Start 16g2, 24.12.2026: the next question waited 47 to 425 ms for a card-wide wait that stood for the recurrent states' copies."""
    _one_lane(w, monkeypatch)
    w.cards.copies.append(types.SimpleNamespace(done=False, mark=types.SimpleNamespace(done=False)))      # a state on its way to the host
    _rounds(w, 2)
    w.cards.step(2)
    assert _step(w) is True and not w.edits and len(w.threads) == 1 and w.d.skips["edit_readers"] == 1     # the rounds: behind them, without a wait
    assert w.cards.host_waits == 0 and w.card_waits == []
    w.threads[0]()
    _step(w)
    assert w.edits == [0] and w.card_waits == [] and w.d.skips["edit_no_stop"] == 1 and "edit_card" not in w.d.skips
    _rounds(w, 2)
    w.cards.idle()
    assert not w.cards.wrong


def test_mutant_one_lane_that_does_not_ask_the_rounds_is_a_wrong_read(w, monkeypatch):
    _one_lane(w, monkeypatch)
    monkeypatch.setattr(D, "_edit_readers", lambda self, dev: [])
    _rounds(w, 2)
    w.cards.step(2)                                                              # the first of them is in its layers
    _step(w)
    w.cards.idle()
    assert w.edits == [2] and "that card does not have it" in w.cards.wrong[0]


def test_the_summary_says_how_the_idle_edits_went(w, monkeypatch):
    _rounds(w, 1)
    _step(w)
    w.threads[0]()
    _step(w)
    w.d.state = w.d.COMMITTING
    monkeypatch.setenv("FLLIPER_FORMHP_EDIT_READERS", "0")
    _step(w)
    txt = w.d._safepoint_fmt()
    assert "edit_free=1,edit_behind_rounds=1,edit_card=1/" in txt and "ms," in txt, txt


def test_the_scheduler_hands_its_forward_stream_over(w, monkeypatch):
    from flliper.srt.managers.schedule_batch import ScheduleBatch

    sched = types.SimpleNamespace(running_batch=ScheduleBatch(reqs=[]), last_batch=None, result_queue=[], chunked_req=None, waiting_queue=[], forward_stream=w.cards.main)
    w.d.forward_stream = None
    monkeypatch.setattr(SC, "_INSTALLED", w.d)
    monkeypatch.setitem(SC._EVENTS, "armed", False)
    monkeypatch.setattr(w.d, "idle_tick", lambda running=False: False)
    SC.scheduler_idle_tick(sched)
    assert w.d.forward_stream is w.cards.main


def test_the_waiter_behind_the_last_flip_is_the_same_one(w):
    """_fence_notify_arm: the homes the last flip vacated are written again when its copies are through -- the same sleeper, never two at a time."""
    d, ev = w.d, types.SimpleNamespace(done=False)
    ev.query, ev.synchronize = lambda: ev.done, lambda: setattr(ev, "done", True)
    d._commit_pending = [(ev, ())]
    assert not d._fence_open()
    d._fence_notify_arm()
    d._fence_notify_arm()
    assert len(w.threads) == 1 and not ev.done
    w.threads[0]()
    assert ev.done and d._fence_open() and w.rung == ["fence"]
    d._fence_notify_arm()
    assert len(w.threads) == 2
