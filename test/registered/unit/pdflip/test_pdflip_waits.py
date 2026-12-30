# SPDX-License-Identifier: Apache-2.0
"""Nobody in a change waits for ever, and nobody in silence: every wait of the way from card to card (pdflip/direct_legs.py, pdflip/direct_handover.py) and of the workers of a leg has an end with a name.
What is waited for here never comes, or comes only when the one that waits has not taken away what it needs for it."""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_pdflip_direct_handover as H  # noqa: E402
from flliper.srt.managers.scheduler_components import weight_updater as WU  # noqa: E402
from flliper.srt.pdflip import bar1_lanes as b1  # noqa: E402
from flliper.srt.pdflip import direct_handover as DH  # noqa: E402
from flliper.srt.pdflip import direct_legs as DL  # noqa: E402
from flliper.srt.pdflip import host_pause, pause_overlap  # noqa: E402
from flliper.srt.pdflip.deposit_lookahead import LaneLookahead  # noqa: E402
from flliper.srt.pdflip import votes as V  # noqa: E402
from flliper.srt.pdflip.votes import votes  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def said(caplog, level="ERROR"):
    return [r.getMessage() for r in caplog.records if r.levelname == level and "PDFLIP-WAIT" in r.getMessage()]


# -- the wait itself ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_wait_ends_as_soon_as_it_may_and_says_nothing(caplog):
    it, t0 = threading.Event(), time.monotonic()
    threading.Timer(0.3, it.set).start()
    assert host_pause.until(it.wait, 60, "x") is True and 0.2 < time.monotonic() - t0 < 5
    assert host_pause.until(it.wait, 0, "x") is True, "what is so already needs no time"
    assert not said(caplog) and not said(caplog, "WARNING")


def test_a_wait_that_is_given_up_says_for_whom_it_was(caplog, monkeypatch):
    monkeypatch.setattr(host_pause, "SAID_EVERY_S", 0.3)
    t0 = time.monotonic()
    assert host_pause.until(threading.Event().wait, 1.0, "the piece, for its lane", step_s=0.02) is False
    assert 0.9 < time.monotonic() - t0 < 5
    assert len(said(caplog)) == 1 and said(caplog)[0].endswith(": the piece, for its lane") and "given up after 1." in said(caplog)[0]
    assert 2 <= len(said(caplog, "WARNING")) <= 3 and all("for at most 1: the piece, for its lane" in x for x in said(caplog, "WARNING"))


def test_what_a_wait_can_ask():
    gate = threading.Event()
    threads = [threading.Thread(target=gate.wait, args=(20,), daemon=True) for _ in range(2)]
    for t in threads:
        t.start()
    pool = concurrent.futures.ThreadPoolExecutor(1)
    fut = pool.submit(lambda: gate.wait(20) and 1 / 0)
    assert not host_pause.ended(*threads)(0.01) and not host_pause.resolved(fut)(0.01)
    gate.set()
    assert host_pause.until(host_pause.ended(*threads), 20, "x") and host_pause.until(host_pause.resolved(fut), 20, "x"), "an error is an end as well"
    assert host_pause.ended()(0)
    pool.shutdown()


# -- the parcels of a card on its lanes ---------------------------------------------------------------------------------------------------------------------------------------------------
TAGS = ["w0", "w1", "w2", "w3"]


class Leg:
    """The leg of a card that gives: parcels for two other cards on lanes 0 and 1, whose turn is behind piece ``behind`` of the weights; the pieces from ``FIRST`` on are for the other cards."""

    FIRST = 2

    def __init__(self, monkeypatch, behind=FIRST, own=True, deposit=None, carry=None, own_done=lambda: {}, budget_s=2.0):
        self.did, self.wu, self.free = [], H.updater(), []
        monkeypatch.setattr(DL, "BUDGET_S", budget_s)
        monkeypatch.setattr(DH, "sheet_from", lambda _wire: NS(takers=[0, 1, 2], comes_behind=lambda _s: behind, n=1, rows=5))
        monkeypatch.setattr(DL, "_carry", lambda *_a, **_k: carry or self.carry)
        monkeypatch.setattr(DL, "_flag_dir", lambda _wu: "")
        monkeypatch.setattr(b1, "take_flag", lambda *_a, **_k: own_done())
        giver = DH.Giver(0, [1], None, [], [], NS(device=torch.device("cpu")))
        giver.descs = lambda _sheet, r: [r]
        real, giver.free = giver.free, lambda: self.free.append(1) or real()
        H.has(self.wu, _pdflip_rank=lambda: 0, _pdflip_cocard_peer_alive=lambda: True)
        type(self.wu)._pdflip_sleep_tag_order = TAGS
        self.wu.scheduler = NS(_direct_giver=giver)
        self.deposit = deposit or (lambda tag, lane: None)
        DL.give(self.wu, NS(epoch="7.1", direct={"sheet": 1}), None)
        self.lanes = LaneLookahead(TAGS, [0, 1], self._piece, ahead=1, held=(lambda tag: TAGS.index(tag) >= self.FIRST) if own else None, budget_s=20)
        DL.lanes_apart(self.wu, self.lanes)

    def carry(self, _s, r, pieces, failed):
        try:
            self.did.append((r - 1, "parcel", pieces()))
        except DH.Refused as exc:
            failed(str(exc))

    def _piece(self, tag, lane):
        DL.lane_over(self.wu, lane, tag)
        self.deposit(tag, lane)
        if TAGS.index(tag) >= self.FIRST:
            self.did.append((lane, tag))
        DL.piece_over(self.wu, tag, lane)

    def on(self, lane):
        return [x[1] for x in self.did if x[0] == lane]

    def rest(self, frm=0):
        """The leg's own thread, from piece ``frm`` on, to its end."""
        for i in range(frm, len(TAGS)):
            self.lanes.join_tag(i)
            self.lanes.advance(i)
        self.lanes.close()
        return DL.given_all(self.wu)


def test_a_staging_at_the_first_piece_gets_the_room_of_parcels_whose_turn_is_later(monkeypatch):
    """The first piece stays on the card, and its staging has no room beside the parcels. Their turn on the lanes is behind the third, which goes without this one. While the leg's thread waits for
    them, the lanes' workers still find whom they have to tell, and the fourth piece still waits for the parcel."""
    leg = Leg(monkeypatch)
    leg.lanes.start()
    t0 = time.monotonic()
    assert DL.given_for_room(leg.wu, 15.0) is True and time.monotonic() - t0 < 10
    assert leg.free == [1] and not hasattr(leg.wu.scheduler, "_direct_giving")
    assert leg.rest() is False, "there is nothing left to wait for"
    assert leg.on(0) == leg.on(1) == ["w2", "parcel", "w3"]
    assert DL.given_for_room(leg.wu, 15.0) is False


def test_where_the_lanes_come_no_further_than_the_next_piece_nobody_waits_for_himself(monkeypatch):
    leg = Leg(monkeypatch, own=False)
    leg.lanes.start()
    t0 = time.monotonic()
    assert DL.given_for_room(leg.wu, 15.0) is False and time.monotonic() - t0 < 1 and not leg.free
    leg.lanes.join_tag(0)
    leg.lanes.advance(0)                                                   # the leg is at the second piece: now the lanes may take the third
    assert DL.given_for_room(leg.wu, 15.0) is True and leg.free == [1]
    assert leg.rest(1) is False and leg.on(0) == ["w2", "parcel", "w3"]


def test_without_workers_the_turn_is_the_callers_own(monkeypatch):
    leg = Leg(monkeypatch)
    leg.wu.scheduler._direct_giving.workers = None
    t0 = time.monotonic()
    assert DL.given_for_room(leg.wu, 15.0) is False and time.monotonic() - t0 < 1
    DL.piece_over(leg.wu, "w1")
    assert DL.given_for_room(leg.wu, 0.1) is False
    DL.piece_over(leg.wu, "w2")                                            # on all lanes at once
    assert DL.given_for_room(leg.wu, 15.0) is True
    first = Leg(monkeypatch, behind=-1)                                    # in front of all pieces
    assert DL.given_for_room(first.wu, 15.0) is True


def test_behind_a_lane_that_has_failed_no_staging_waits(monkeypatch, caplog):
    """The parcel's turn there never comes. The staging hears it at once, the leg's thread hears the error where it joins the piece, and the parcel is called off by name."""
    def deposit(tag, lane):
        if (tag, lane) == ("w1", 1):
            raise RuntimeError("lane 1 is gone")
    leg = Leg(monkeypatch, deposit=deposit, budget_s=0.2)
    leg.lanes.start()
    t0 = time.monotonic()
    assert DL.given_for_room(leg.wu, 60.0) is False and time.monotonic() - t0 < 10
    assert hasattr(leg.wu.scheduler, "_direct_giving")
    with pytest.raises(RuntimeError, match="lane 1 is gone"):
        leg.rest()
    leg.lanes.close()
    leg.wu.scheduler._direct_giving.thread.join(20)
    assert leg.on(0) == ["w2", "parcel"] and leg.on(1) == [] and leg.free == [1]
    assert any("the parcel for rank 2, for its turn on the lane" in x for x in said(caplog))
    assert "its turn on the lane, behind a piece of the weights, has not come within 0 s" in caplog.text


def test_a_staging_that_has_waited_enough_only_looks(monkeypatch, caplog):
    gate = threading.Event()
    leg = Leg(monkeypatch, behind=-1, own_done=lambda: gate.wait(20) or None)
    t0 = time.monotonic()
    assert DL.given_for_room(leg.wu, 0.0) is False and DL.given_for_room(leg.wu, -3.0) is False and time.monotonic() - t0 < 1 and not said(caplog)
    gate.set()
    leg.wu.scheduler._direct_giving.thread.join(20)
    assert DL.given_for_room(leg.wu, -3.0) is True


def test_a_parcel_somebody_may_still_read_is_heard_at_the_end_of_the_leg(monkeypatch):
    """The rank on this card has not said that it is done with its own. The staging goes without that room, and the leg does not end as if nothing were."""
    leg = Leg(monkeypatch, behind=-1, own_done=lambda: None)
    assert DL.given_for_room(leg.wu, 15.0) is False and leg.free == []
    with pytest.raises(RuntimeError, match="rank 0 did not say that it has done with its parcel"):
        DL.given_all(leg.wu)


def test_what_never_leaves_a_lane_holds_nobody_for_ever(monkeypatch, caplog):
    gate = threading.Event()
    leg = Leg(monkeypatch, behind=-1, carry=lambda _s, r, _pieces, _failed: r == 2 and gate.wait(60), budget_s=0.05)
    time.sleep(0.1)
    assert DL.given_for_room(leg.wu, 0.2) is False
    DL.lane_over(leg.wu, 0, "w2")
    with pytest.raises(RuntimeError, match=r"card 0: the parcel in front of the weights is still on lane p1 after 0 s"):
        DL.lane_over(leg.wu, 1, "w2")
    with pytest.raises(RuntimeError, match=r"card 0: after \d s these lanes have not carried their parcel: \['p1'\]"):
        DL.given_all(leg.wu)
    assert [x.split(": ", 2)[2] for x in said(caplog)] == ["the staging of a piece of the weights, for the room of the parcels", "the weights, for the parcel in front of them on lane p1",
                                                           "the end of this leg, for the parcels"]
    gate.set()
    leg.wu.scheduler._direct_giving.thread.join(20)
    assert DL.given_all(leg.wu) is True


# -- the group that wakes -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _taker(monkeypatch, places=None, lane=lambda: None, budget_s=0.05):
    monkeypatch.setattr(DL, "BUDGET_S", budget_s)
    taker = DH.Taker(1, NS(items=[], givers=[{"stage": 0}], n=1, rows=5))
    taker.descs = lambda _giver: []
    wu = H.updater()
    wu.scheduler = NS(_direct_taker=taker)
    taker.start(lambda *_a: lane(), lambda: None, places)
    return wu, taker


def test_whoever_touches_the_pool_waits_for_its_first_pages_and_no_longer_than_that(monkeypatch, caplog):
    gate = threading.Event()
    wu, taker = _taker(monkeypatch, places=lambda: gate.wait(60))
    with pytest.raises(RuntimeError, match="rank 1: the places of what comes are still being mapped after 0 s, and nobody else may touch the pool"):
        DL.missing(wu)
    assert "rank 1: the pool, for the places of what comes from card to card" in said(caplog)[0]
    gate.set()
    assert host_pause.until(taker.placed.wait, 20, "x") and DL.missing(wu) is None


def test_a_pool_somebody_still_writes_into_is_not_called_mapped(monkeypatch, caplog):
    gate = threading.Event()
    wu, taker = _taker(monkeypatch, lane=lambda: gate.wait(60))
    why = DL.arrived(wu)
    assert "rank 1: what comes from card to card is not through after 1 s, and is still written into the pool" in why.replace("after 0 s", "after 1 s") and taker.threads
    assert "rank 1: the pool, for what comes from card to card" in said(caplog)[0]
    gate.set()
    monkeypatch.setattr(DL, "BUDGET_S", 2.0)
    assert DL.arrived(wu) == "" and not taker.threads


# -- the workers of a leg ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_pause_that_does_not_come_back_ends_the_leg_by_name(monkeypatch):
    monkeypatch.setattr(pause_overlap, "BUDGET_S", 0.3)
    gate, over = threading.Event(), pause_overlap.PauseOverlap([])
    over.submit("w3", lambda: gate.wait(60))
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="the pause of w3 is not back after 0 s"):
        over.close()
    assert time.monotonic() - t0 < 10
    gate.set()
    well = pause_overlap.PauseOverlap([])
    well.submit("w3", lambda: None)
    well.close()
    assert [t for t in threading.enumerate() if t.name.startswith("pdflip-pause") and t in well._ex._threads and t.is_alive()] == []


def test_a_collect_that_does_not_come_back_ends_the_wake_by_name():
    gate, pool = threading.Event(), concurrent.futures.ThreadPoolExecutor(3)
    futs = [("w0", pool.submit(lambda: 1)), ("w1", pool.submit(lambda: 1 / 0)), ("w2", pool.submit(gate.wait, 60))]
    t0 = time.monotonic()
    wrong = WU._pdflip_join_collects(futs, pool, 0.3)
    assert time.monotonic() - t0 < 10 and [t for t, _e in wrong] == ["w1", "w2"]
    assert isinstance(wrong[0][1], ZeroDivisionError) and "the collect of w2 has not ended within 0 s" in str(wrong[1][1])
    gate.set()
    pool = concurrent.futures.ThreadPoolExecutor(1)
    assert WU._pdflip_join_collects([("w0", pool.submit(time.sleep, 0.2))], pool) == [] and not any(t.is_alive() for t in pool._threads)


#: one rank of a group whose own deadline is two hours. It votes once with the other; then it is silent, or gone, or it is the one that waits
VOTER = """
import datetime, os, sys, time
import torch.distributed as dist
from flliper.srt.pdflip import votes as V
V._BEHIND_RANK_0_S = 1.0
votes = V.votes
rank, folder, absent, how, at = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
dist.init_process_group("gloo", init_method=f"file://{folder}/store", rank=rank, world_size=2)
group = dist.new_group([0, 1], backend="gloo", timeout=datetime.timedelta(hours=2))
V.meet(group, "the start", 60.0)
first = votes(group, rank == 0, "the first", 60.0)
time.sleep(1.0 if rank == absent else 0.0)                   # late, and not too late
print(first, votes(group, True, "the second", 60.0), flush=True)
if rank == absent:
    time.sleep(60 if how == "silent" else 0)
    os._exit(0)
t0 = time.monotonic()
try:
    votes(group, True, "the third", 2.0) if at == "a vote" else V.meet(group, "the third", 2.0)
except Exception as exc:
    print(f"{time.monotonic() - t0:.1f}|{type(exc).__name__}|{exc}", flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("at", ["a vote", "a fence"])
@pytest.mark.parametrize("how", ["silent", "gone"])
@pytest.mark.parametrize("absent", [0, 1])
def test_no_rank_waits_for_ever_for_another(tmp_path, absent, how, at):
    """Two processes. A monitored barrier would bound rank 0 alone: where that one is silent, the other would wait as long as the group may, two hours."""
    ranks = [subprocess.Popen([sys.executable, "-c", VOTER, str(r), str(tmp_path), str(absent), how, at], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for r in (0, 1)]
    try:
        out, err = ranks[1 - absent].communicate(timeout=100)
        both, _, third = out.partition("\n")
        assert both == "[True, False] [True, True]", (out, err[-600:])
        took, kind, why = third.strip().split("|", 2)
        if how == "silent":
            said = {("a vote", 0): "PDFLIP-VOTES rank 1 of 2, the third: no word from rank 0 within 2 s", ("a vote", 1): "PDFLIP-VOTES rank 0 of 2, the third: no word from rank 1 within 2 s",
                    ("a fence", 0): "PDFLIP-VOTES rank 1, the third: rank 0 has not answered within 3 s; where it was there itself, its own line says", ("a fence", 1): "[Rank 0]: Ranks 1 failed to pass monitoredBarrier in 2000 ms"}[at, absent]
            assert 1.9 < float(took) < 30 and why.startswith(said) and kind == ("RuntimeError" if (at, absent) == ("a fence", 1) else "TimeoutError"), third
        else:
            assert kind in ("RuntimeError", "TimeoutError", "DistBackendError") and float(took) < 30, third
    finally:
        for r in ranks:
            r.kill()
            r.communicate()


class Word:
    """One rank's word on its way, for :func:`votes` without a process group: it is there after so many looks, or never (None), or it ends with an error."""

    def __init__(self, of: "Words", r: int):
        self.of, self.r, self.looks = of, r, 0

    def is_completed(self):
        self.looks += 1
        late = self.of.late.get(self.r, 0)
        return late is not None and self.looks > late

    def wait(self, timeout=None):
        late = self.of.late.get(self.r, 0)
        self.of.did.append((self.r, "slice" if timeout is not None else "again"))
        if timeout is not None and self.r in self.of.late:
            time.sleep(min(0.01, timeout.total_seconds()))
            raise RuntimeError("Operation timed out!")
        if self.r in self.of.broken:
            raise RuntimeError("Connection closed by peer")
        self.of.said[self.r].fill_(int(self.r != 1))


class Words:
    def __init__(self, monkeypatch, late=(), broken=(), world=3):
        self.late, self.broken, self.said, self.did = dict(late), broken, {}, []
        dist = torch.distributed
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: world)
        monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
        monkeypatch.setattr(dist, "get_global_rank", lambda _group, r: 10 + r)
        monkeypatch.setattr(dist, "broadcast", self.broadcast)

    def broadcast(self, word, src, group=None, async_op=False):
        assert group == "the ranks" and async_op and int(word) == int(src == 10)
        self.said[src - 10] = word
        return Word(self, src - 10)


@pytest.mark.parametrize("ends", ["with every word", "with an error"])
@pytest.mark.parametrize("late", [0, 1, 3])
def test_a_word_that_comes_as_a_slice_runs_out_is_heard(monkeypatch, ends, late):
    """The wait goes in slices. The last rank's word may come between the end of one and the look whether it is there: the vote has succeeded, and nobody may take the slice's end for its failure."""
    w = Words(monkeypatch, late={2: late}, broken=(2,) if ends == "with an error" else ())
    if ends == "with an error":
        with pytest.raises(RuntimeError, match="Connection closed by peer"):
            votes("the ranks", True, "x", 5.0)
    else:
        assert votes("the ranks", True, "x", 5.0) == [True, False, True]
    assert w.did == [(0, "slice"), (1, "slice")] + [(2, "slice")] * (late + 1) + [(2, "again")]


@pytest.mark.parametrize("missing", [(1,), (2,), (1, 2)])
def test_a_vote_that_is_given_up_names_itself_and_who_was_missing(monkeypatch, caplog, missing):
    Words(monkeypatch, late=dict.fromkeys((0, *missing)))                 # (nobody has asked for this rank's own word yet)
    with pytest.raises(TimeoutError) as gone:
        votes("the ranks", True, "the end of a wake leg", 0.3)
    why = f"PDFLIP-VOTES rank 0 of 3, the end of a wake leg: no word from rank {missing[0]} within 0 s" + (" (of rank 2 nothing is known, the word would come behind that)" if len(missing) > 1 else "")
    assert str(gone.value) == why and any(r.levelname == "ERROR" and r.getMessage() == f"PDFLIP-VOTES ERROR {why}" for r in caplog.records)


@pytest.mark.parametrize("late", [{2: 1}, {0: None, 2: 0}])
def test_the_last_word_that_comes_behind_the_last_look_still_counts(monkeypatch, caplog, late):
    """The wait has been given up, and at the count of who is missing nobody is: the vote has every word, whether or not this rank's own has been fetched by then."""
    Words(monkeypatch, late=late)
    monkeypatch.setattr(V, "until", lambda done, _s, _what: done(0.0))
    assert votes("the ranks", True, "x", 5.0) == [True, False, True] and not [r for r in caplog.records if r.levelname == "ERROR"]


def test_where_another_rank_has_ended_the_change_nobody_waits_for_the_budget(monkeypatch):
    Words(monkeypatch, late={2: None})
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="not waited for any longer, another rank has ended this change: D rank 2, its lane is gone"):
        votes("the ranks", True, "x", 60.0, lambda: "D rank 2, its lane is gone" if time.monotonic() - t0 > 0.3 else "")
    assert time.monotonic() - t0 < 10
    Words(monkeypatch)
    assert votes("the ranks", True, "x", 5.0, lambda: "D rank 2, its lane is gone") == [True, False, True], "every word is there: the fence of the leg says the rest"


#: a leg of three ranks as the updater runs one: they meet at its end, then comes its fence
LEG = """
import datetime, os, sys, time
from types import SimpleNamespace as NS
import torch.distributed as dist
from flliper.srt.managers.scheduler_components import weight_updater as WU
rank, folder, how = int(sys.argv[1]), sys.argv[2], sys.argv[3]
dist.init_process_group("gloo", init_method=f"file://{folder}/store", rank=rank, world_size=3)
group, world = (dist.new_group([0, 1, 2], backend="gloo", timeout=datetime.timedelta(hours=2)) for _ in range(2))   # the TP group's and the whole group's are two
WU.PDFLIP_GROUP_FENCE_BUDGET_S = 40.0


class Rank(WU.SchedulerWeightUpdaterManager):
    __slots__ = ()
    _pdflip_rank = lambda self: rank
    _pdflip_group_name = lambda self: "D"
    _pdflip_fence_is_armed = lambda self: True
    _pdflip_card_uuid = lambda self: "a card"

    @WU._pdflip_group_stop_on_leg_failure
    def leg(self, _req):
        if rank == 1 and how == "one is late":
            time.sleep(5.0)
        if rank == 1 and how == "one has failed":
            raise RuntimeError("its lane is gone")
        self._pdflip_tp_here("the end of a wake leg", 1.5 if how == "one is late" else 60.0)
        self._pdflip_group_fence("the wake")


wu = object.__new__(Rank)
wu.tp_cpu_group, wu.scheduler, wu.pdflip_fence_raised, wu._pdflip_flip_index_now = group, NS(world_group=NS(cpu_group=world), ps=NS(pp_size=1)), False, 7
WU.votes(group, True, "the start", 120.0)
t0 = time.monotonic()
try:
    wu.leg(None)
    print("goes on")
except Exception as exc:
    print(f"{time.monotonic() - t0:.1f}|{type(exc).__name__}|" + str(exc).replace(chr(10), " "))
sys.stdout.flush()
os._exit(0)
"""


@pytest.mark.parametrize("how", ["all come", "one is late", "one has failed"])
def test_where_one_rank_gives_up_every_rank_ends(tmp_path, how):
    """Three processes. Two give up on the third, which comes later and finds their words: it goes on to the fence, and there it hears that the others have ended. Where the third has failed, the others do
    not wait for the budget."""
    env = {**os.environ, "FLLIPER_PDFLIP_XCHG_BOOT": f"waits{os.getpid()}{time.monotonic_ns() % 10 ** 9}"}
    ranks = [subprocess.Popen([sys.executable, "-c", LEG, str(r), str(tmp_path), how], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) for r in range(3)]
    try:
        got = [r.communicate(timeout=200) for r in ranks]
        said_ = [out.strip().splitlines()[-1] for out, _err in got]
        if how == "all come":
            assert said_ == ["goes on"] * 3, [err[-900:] for _out, err in got]
            return
        assert "goes on" not in said_, (said_, [err[-900:] for _out, err in got])
        took, kinds, why = zip(*(x.split("|", 2) for x in said_))
        assert kinds == ("PdFlipRankDisagree",) * 3 and max(map(float, took)) < 30, said_
        reason = "the end of a wake leg: no word from rank 1 within 2 s" if how == "one is late" else "RuntimeError: its lane is gone"
        assert all(reason in x for x in why), why
        if how == "one is late":                                      # each says it for itself, and names nobody for certain who was there
            for r in (0, 2):
                (own,) = [z for z in got[r][1].splitlines() if f"PDFLIP-VOTES ERROR PDFLIP-VOTES rank {r} of 3, the end of a wake leg: " in z]
                assert "no word from rank 1 within 2 s" in own and ("no word from rank 2" not in own), own
    finally:
        for r in ranks:
            r.kill()


def test_the_ranks_of_a_change_wait_for_each_other_with_a_deadline(monkeypatch):
    """The votes, the two places where a leg begins and ends, and the fence. A rank may wait longer inside its leg than the fence does, and it is the one that knows why."""
    import inspect

    did = []
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 3)
    monkeypatch.setattr(WU, "votes", lambda group, mine, what, budget_s, aborted: did.append((group, mine, what, budget_s)) or [mine, True, not aborted()])
    wu = H.has(H.updater(), _pdflip_rank=lambda: 0, _pdflip_group_name=lambda: "D")
    wu.tp_cpu_group, wu._pdflip_flip_index_now = "the ranks", -1
    assert wu._pdflip_kv_group_all(True, "x") is True and wu._pdflip_kv_group_all(False, "x") is False and wu._pdflip_kv_group_verdict(True, "9.7") is True
    s = WU.PDFLIP_GROUP_FENCE_BUDGET_S
    assert did == [("the ranks", True, "x", s), ("the ranks", False, "x", s), ("the ranks", True, "the kv_cache resume, epoch 9.7", s)]
    wu._pdflip_tp_here("the end", 7)
    assert did.pop() == ("the ranks", True, "the end", 7)
    alone = []
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: alone.append(group))
    wu._pdflip_tp_here("the end", 7)
    assert alone == ["the ranks"] and len(did) == 3
    real = type(wu).__mro__[1]
    legs, fence = (inspect.getsource(inspect.unwrap(getattr(real, n))) for n in ("release_memory_occupation", "_pdflip_group_fence_impl"))
    assert legs.count("self._pdflip_tp_here(") == 1 and "torch.distributed.barrier(" not in legs and "meet(cpu_group, " in fence and "monitored_barrier(" not in fence
    wake = inspect.getsource(inspect.unwrap(real.resume_memory_occupation))
    assert wake.count("self._pdflip_tp_here(") == 1 and "torch.distributed.barrier(" not in wake


def test_the_walk_over_the_store_is_waited_for_aloud(monkeypatch, caplog):
    """It waits for nobody and takes as long as the store is large, so nothing ends it."""
    monkeypatch.setattr(host_pause, "SAID_EVERY_S", 0.3)
    walk = threading.Thread(target=time.sleep, args=(0.8,))
    wu = H.updater()
    wu.pdflip_store_rescan_thread = walk
    walk.start()
    wu._pdflip_join_store_rescan("the next sleep")
    assert not walk.is_alive() and wu.pdflip_store_rescan_thread is None
    assert any("PDFLIP-STORE-RESCAN the next sleep: the walk over the L3 store of the last wake" in x for x in said(caplog, "WARNING"))
