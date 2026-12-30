# SPDX-License-Identifier: Apache-2.0
"""A new owner plan of the CPU tier's zero-copy share does not reach a round that is on the card.

The host decides which card reads which CPU row and tells the 3080s with every round which of two tables it goes by. Its own table lies on the 5090 and is written on the scheduler's stream; in front of
that stream stands the round's read-done event, which a recorded decode round sets before its replay. Here the round is a queue of layers: a layer splits its lookups when the card gets there, and who
waits for the forward stream lets it finish. Whatever the plan does, every lookup is computed by exactly one of the door, the 5090 and the two 3080s."""

import types

import numpy as np
import pytest
import torch

import test_formhp_zc3_1027 as W
from flliper.srt.layers.moe import formhp_graph_ops as GO
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.srt.speculative import formhp_round_record as RR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

LAYERS, ROWS = 4, 16                 # (sixteen CPU rows a layer: the 3080s take nine of them, the door keeps the rest)


class Stream:
    cuda_stream = 0

    def __init__(self, name, log):
        self.name, self.log, self.todo = name, log, []

    def go(self, n=None):
        for _ in range(len(self.todo) if n is None else n):
            self.todo.pop(0)()

    def wait_stream(self, other):
        self.log.append((self.name, "waits for", other.name))
        other.go()


class Rig:
    """Host tables, board and a scheduler whose stream is current, as in the event loop."""

    def __init__(self, monkeypatch, heat=None):
        self.log = []
        self.arenas, self.sh, self.zc, tier, row, h = W._world(L=LAYERS, R=ROWS)
        self.fwd, self.beside, self.sched_stream = (Stream(n, self.log) for n in ("forward", "beside", "sched"))
        self.sched = types.SimpleNamespace(forward_stream=self.fwd)
        self.exe = types.SimpleNamespace(heat=h if heat is None else heat, tables=types.SimpleNamespace(tier_of=tier, cpu_row=row))
        monkeypatch.setattr(SC, "_INSTALLED", types.SimpleNamespace(executor=self.exe), raising=False)
        monkeypatch.setattr(RR, "beside_streams", lambda: [self.beside])
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: self.sched_stream)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: (self.log.append(("host", "waits for", "the card")), self.fwd.go(), self.beside.go()))
        monkeypatch.setattr(Z, "_INSTALLED", self.zc)
        self.asked = []                                                   # FORMHP-RAM-SEATS: the seats the put is told of, and whether the card's table gives a partner rows by then
        monkeypatch.setattr(GO, "ask_ram_seats", lambda seats, lib=None, stream=None: self.asked.append((int(seats), bool((self.zc.owner.cpu() >= Z.OWNER_PEER1).any()))))
        self.zc.device = types.SimpleNamespace(type="cuda", index=0)     # (its tables are the processor's: every write is there at once, as on a stream that waits for nothing)
        self.zc.door_measure_fn = lambda: dict(W.BS6_DOOR)
        self.zc._stage_measured = False
        self.zc.last_rows = 48
        plan = self.zc.plan
        self.zc.plan = lambda *a, **k: (self.log.append("plan"), plan(*a, **k))[1]

    def tick(self, due=True):
        self.zc.rounds = int(getattr(self.zc, "_last_plan_round", 0)) + (self.zc.plan_every if due else 0)
        Z.scheduler_tick(self.sched)

    def launch(self, rnd, slots):
        """A round goes to the card: announced now, its layers whenever the card gets to them. -> how often every lookup was computed"""
        self.zc.announce(rnd)
        done = {}
        for l in range(LAYERS):
            self.fwd.todo.append(lambda l=l: done.__setitem__(l, sum((x >= 0).astype(int) for x in W._partition(self.zc, self.sh, rnd, l, slots[l], True))))
        return done


def other_rows(h):
    """The same experts, their order by heat turned round: what a 3080 had goes to the door, and the other way round."""
    h = h.copy()
    h[:, -ROWS:] = h[:, -ROWS:][:, ::-1]
    return h


@pytest.mark.parametrize("done_before", range(LAYERS + 1))
def test_a_plan_beside_a_running_round_leaves_every_lookup_with_one(monkeypatch, done_before):
    r = Rig(monkeypatch)
    r.tick()
    old = r.zc.owner_h.copy()
    assert {Z.OWNER_PEER1, Z.OWNER_PEER2} <= set(old.ravel().tolist()), "the 3080s have rows"
    slots = np.random.default_rng(done_before).integers(-1, ROWS, size=(LAYERS, 6, W.TOPK)).astype(np.int32)
    done = r.launch(7, slots)
    r.fwd.go(done_before)
    r.exe.heat = other_rows(r.exe.heat)
    r.tick()
    assert ((r.zc.owner_h == Z.OWNER_CPU) != (old == Z.OWNER_CPU)).any(), "rows changed hands between the door and a 3080"
    r.fwd.go()
    for l in range(LAYERS):
        assert np.array_equal(done[l], (slots[l] >= 0).astype(int)), f"layer {l}: lookups computed {sorted(set(done[l][slots[l] >= 0].tolist()))} times"


def test_the_put_is_told_who_owns_rows_ahead_of_the_table_that_says_so(monkeypatch):
    r = Rig(monkeypatch)
    r.tick()
    assert r.asked == [(0b11, False)]


def test_the_next_round_goes_by_the_new_table(monkeypatch):
    r = Rig(monkeypatch)
    r.tick()
    r.exe.heat = other_rows(r.exe.heat)
    r.tick()
    slots = np.random.default_rng(3).integers(0, ROWS, size=(LAYERS, 6, W.TOPK)).astype(np.int32)
    done = r.launch(8, slots)
    r.fwd.go()
    assert all((done[l] == 1).all() for l in range(LAYERS))


def test_the_plan_waits_for_both_streams_of_the_round_and_only_a_plan_waits(monkeypatch):
    r = Rig(monkeypatch)
    r.tick()
    r.log.clear()
    r.tick(due=False)
    assert r.log == [], "nothing is written: nothing waits"
    r.tick()
    assert r.log == [("sched", "waits for", "forward"), ("sched", "waits for", "beside"), "plan"]


def test_a_scheduler_that_names_no_stream_waits_for_the_card(monkeypatch):
    r = Rig(monkeypatch)
    r.sched = types.SimpleNamespace()
    r.tick()
    assert r.log == [("host", "waits for", "the card"), "plan"]


def test_off_a_card_nothing_waits(monkeypatch):
    r = Rig(monkeypatch)
    r.zc.device = torch.device("cpu")
    r.tick()
    assert r.log == ["plan"]


def test_a_recorded_round_really_sets_its_event_before_the_replay():
    """What makes the wait necessary: should the runner one day record it behind the replay, this file's reason is gone."""
    import inspect

    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as R

    src = inspect.getsource(R)
    body = src[src.index("publish_read_done = forward_batch.forward_mode.is_decode()"):]
    assert body.index("self.model_runner.war_fastpath_read_done_event = read_done") < body.index("self.backend.replay(")


# ------------------------------------------------------------------------------------------------- a row that is rewritten while a plan's tables are still on their way
class OnTheCard:
    """A table on the card: what the scheduler's stream copies into it is there when that stream gets to it (and is read then, out of the page-locked mirror); a fill of another thread is there at once."""

    is_cuda = False

    def __init__(self, t, stream):
        self.t, self.stream = t, stream

    def copy_(self, src, non_blocking=False):
        self.stream.todo.append(lambda: self.t.copy_(src))

    def __getitem__(self, i):
        return self.t[i]

    def cpu(self):
        return self.t                                                     # (what has got there by now)


class Mark:
    """An event: through when its stream has got to it."""

    def __init__(self):
        self.through = True

    def record(self, stream):
        self.through = False
        stream.todo.append(lambda: setattr(self, "through", True))

    def query(self):
        return self.through


@pytest.fixture()
def behind_a_pass(monkeypatch):
    """A plan was made while a prompt's pass is on the card: its tables lie on the scheduler's stream, behind that pass. -> (the rig, a row the 5090 may read, one a card owns)"""
    r = Rig(monkeypatch)
    r.zc._push_ev = Mark()
    r.tick()
    for name in ("owner", "zc_ok", "tab_gu", "tab_dn", "tab_sg", "tab_su", "tab_sd", "stage_par"):
        setattr(r.zc, name, OnTheCard(getattr(r.zc, name), r.sched_stream))
    r.sched_stream.wait_stream = lambda other: None                        # (the pass: nothing on this stream is there before it ends)
    r.tick()
    assert r.sched_stream.todo and r.zc._push_on_its_way()
    owned = tuple(int(x) for x in np.argwhere(np.isin(r.zc.owner_h, (Z.OWNER_PEER1, Z.OWNER_PEER2)))[0])
    free = tuple(int(x) for x in np.argwhere(r.zc.owner_h == Z.OWNER_CPU)[0])
    return r, free, owned


def _rewrite(r, at, scale=0.5):
    """The side thread takes a standby copy over (``RoomRamCopy.side_adopt``)."""
    e = r.arenas[at[0]][at[1]]
    e.sg = e.su = e.sd = scale
    Z.row_rewritten(e)


@pytest.mark.parametrize("copied_first", [False, True])
def test_a_push_that_arrives_late_does_not_give_a_rewritten_row_back(behind_a_pass, copied_first):
    """``copied_first``: the copy had read the mirror already when the row was rewritten, and arrives behind the fill."""
    r, free, owned = behind_a_pass
    if copied_first:
        mirrors = [(r.zc.zc_ok.t, r.zc._zcok_t.clone()), (r.zc.owner.t, r.zc._owner_t.clone())]
        for at in (free, owned):
            _rewrite(r, at)
        r.sched_stream.todo[:] = [lambda t=t, m=m: t.copy_(m) for t, m in mirrors] + r.sched_stream.todo[-1:]
    else:
        for at in (free, owned):
            _rewrite(r, at)
    r.sched_stream.go()                                                    # the pass is through, the tables arrive
    r.zc.announce(9)                                                       # .. and the next round is launched
    for at in (free, owned):
        assert int(r.zc.zc_ok[at]) == 0, "the 5090 would compute the new expert with the scale of the one before"
        assert int(r.zc.owner[at]) == Z.OWNER_CPU and r.sh.zc_owner[:, at[0], at[1]].tolist() == [Z.OWNER_CPU] * 2, "nobody would compute it"
    assert not r.zc._late and int(r.zc.zc_ok.t.sum()) == LAYERS * ROWS - 2


def test_the_next_plan_reads_the_row_again_and_nothing_is_left_over(behind_a_pass):
    r, free, _owned = behind_a_pass
    _rewrite(r, free, 0.25)
    assert r.zc._late == {free}
    r.tick()                                                               # (a plan before anybody asked: its own tables bring what the row holds now)
    r.sched_stream.go()
    r.zc.announce(9)
    assert not r.zc._late and int(r.zc.zc_ok[free]) == 1 and float(r.zc.tab_sg[free]) == 0.25


def test_no_push_on_its_way_nothing_to_do_again(behind_a_pass):
    r, free, _owned = behind_a_pass
    r.sched_stream.go()
    _rewrite(r, free)
    assert not r.zc._late and int(r.zc.zc_ok[free]) == 0


def test_a_run_begins_with_the_rows_settled():
    """The rounds of a RUN are announced by the engine, not by ``announce``: its program is made behind the same look."""
    import inspect

    from flliper.srt import formhp_graph_window as GW

    src = inspect.getsource(GW.FormhpGraphRuntime.run_plan)
    assert src.index("zc.settle_rows()") < src.index("sel = int(zc._sel)")
