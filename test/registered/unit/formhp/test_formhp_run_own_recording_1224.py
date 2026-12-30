# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-RUN-WRONG-ROW): a decode RUN goes on from its own requests' lengths, whatever recording an earlier batch used.

Start 16h (d31ce7837c), 24.12.2026. one decode round ran in Python, for a request without temperature. From then on every sampling request began its first RUN with its own recording and every further one
with the greedy one's: from the length that request had ended with, at that position, on the cells the row's table held there. The answers were wrong (pd-v100: long lists going round in circles, a conversation that
forgot its task) until the server was stopped. Only the RUNs' ends could show it, on: two rounds each, why=length. Where the earlier request was the SHORTER one not even they did.

The real offer, engine, gate and event loop over the simulated card of test_formhp_cxxrun_s2b2_1105, with two recordings for the same number of rows: one for greedy batches, one for sampling ones, each with outputs of its
own. Every token is held against the reference, which is what the pure Python rounds give."""
from __future__ import annotations

import logging
import os
import random
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_cxxrun_s2b2_1105 as S  # noqa: E402
import test_formhp_decodeown_s2_switch_1107 as S2  # noqa: E402
from flliper.srt import formhp_pool_rebuild as R  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
L, _fresh, ROWS, BLOCK = S.L, S._fresh, S.ROWS, S.BLOCK
SAMPLING = ("selacc",)


@pytest.fixture(autouse=True)
def _door():
    R.reset_for_tests()
    yield
    R.reset_for_tests()


class Twin:
    """The recording for sampling batches: the same tail over statics and outputs of its own; everything else is the world's."""

    OWN = ("t_pl", "t_slpv", "t_rpi", "t_sl", "out", "commit", "nsl", "bonus32", "bonus64", "nsl64", "ch_bonus", "ch_nsl")

    def __init__(self, world):
        self.__dict__["world"] = world
        for n in self.OWN:
            self.__dict__[n] = torch.zeros_like(getattr(world, n))

    def __getattr__(self, name):
        return getattr(self.__dict__["world"], name)

    def _tail(self):
        S.World._tail(self)

    def _chain(self):
        S.World._chain(self)

    def _resolve(self):
        S.World._resolve(self)

    def _relay_stash(self):
        S.World._relay_stash(self)


def _sampling(greedy):
    t = torch.ones(ROWS)
    return types.SimpleNamespace(is_all_greedy=greedy, temperatures=t, top_ks=t.to(torch.int64), top_ps=t, min_ps=t * 0)


class Two:
    """A world of the rig with a second recording."""

    def __init__(self, L, **k):
        super().__init__(L, **k)
        t = self.twin = Twin(self)
        wr = int(self.word_ring.ctypes.data)
        tail = rl.Program(keep=[t])
        tail.add(rl.Op(rl.OP_STAGE64, a=wr, b=0, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=8, name="stage.epoch"))
        tail.add(rl.Op(rl.OP_H2D, a=int(self.epoch_dev.data_ptr()), b=wr, n=8, flags=rl.F_RING_B, ring_stride=8, user=8, name="h2d.epoch"))
        tail.add(rl.Op(rl.OP_GRAPH, a=self.drv.register(t._tail), name="seg.tail"))
        tail.add(rl.Op(rl.OP_GRAPH, a=self.drv.register(t._chain), name="seg.chain"))
        for op in self.ring.ops(t.out, t.commit, t.bonus32, t.nsl, ROWS):
            tail.add(op)
        cmd = rl.Program(keep=[t])
        for op in [rl.Op(rl.OP_GRAPH, a=self.drv.register(t._resolve), name="py.resolve"), *self.prep_ops, rl.Op(rl.OP_GRAPH, a=self.drv.register(self._py_draft), name="py.draft"), *self.verify_ops,
                   *tail.ops, rl.Op(rl.OP_GRAPH, a=self.drv.register(t._relay_stash), name="py.relay")]:
            cmd.add(op)
        self.eng.set_program(2, cmd)
        self.greedy_te, self.greedy_key = self.te, self.tkey
        self.samp_key = self.tkey[:4] + (SAMPLING,)
        self.samp_te = types.SimpleNamespace(key=self.samp_key, state="armed", program=tail, rec=None, selector_after=("sel", "q"), outs=(t.out, t.commit, t.nsl, t.bonus32, t.bonus64, t.nsl64),
                                             statics=[t.t_pl, t.t_slpv, t.t_rpi, t.t_sl], static_names=["prefix_lens", "seq_lens_pre_verify", "req_pool_indices", "seq_lens"],
                                             lead={"words": 2, "i0": 3, "i1": 4, "bonus": t.ch_bonus, "nsl": t.ch_nsl})
        self.greedy_te.key = self.greedy_key
        self.ct.entries[self.samp_key] = self.samp_te
        self.used = []                                                            # per started RUN: whose recording
        self.run._card_stands = lambda src: not self.py_rounds or self.py_rounds[-1] in self.done       # the simulated card has no stream to ask: is today's last round through (a RUN's rounds are when it has ended)

        real = self.w.cxxrun_offer

        def offer(batch):
            got = real(batch)
            if self.run.cur is not None:
                self.used.append("greedy" if self.run.cur.te is self.greedy_te else "sampling")
            return got

        self.w.cxxrun_offer = offer

    def _own_te(self, batch):
        return self.greedy_te if batch.sampling_info.is_all_greedy else self.samp_te

    def run_round(self, batch):
        """A Python round of this batch: its own recording, and the worker says so."""
        greedy = batch.sampling_info.is_all_greedy
        run, te, key = self.eng.run_command, self.greedy_te if greedy else self.samp_te, self.greedy_key if greedy else self.samp_key
        self.eng.run_command = lambda pid, epoch, **k: run(1 if greedy else 2, epoch, **k)
        try:
            res = super().run_round(batch)
        finally:
            self.eng.run_command = run
        eager = bool(getattr(batch, "return_logprob", False))                      # (every row's logprob: the tail runs in Python as well, over no recording)
        self.ct.last_engine_key = None if eager else key
        self.w._draft_chain.pending.outs_of = None if eager else te
        if getattr(batch.sampling_info, "logit_bias", None) is not None:
            self.w._cxxrun_prev = (S.DKEY, "sampling_adjust")                      # (as the worker's verify start says it: no RUN for this batch)
        return res


class World(Two, S.World):
    pass


class SwitchWorld(Two, S2.SwitchWorld):
    """.. in which requests leave and join inside a RUN."""


class Req(S.Req):
    to_finish = None

    def finished(self):
        return self.to_finish is not None or super().finished()


def _requests(n, starts, max_tokens):
    out = []
    for i, start in enumerate(starts):
        r = Req(10 * n + i, (3, 5)[i], start, max_tokens)
        r.track_slots, r.next_track, r.first_bonus = [10 + 2 * i, 11 + 2 * i], 0, 5 + 4 * i
        r.output_ids = [r.first_bonus]                                            # (the prefill's token; ``out`` begins behind it)
        out.append(r)
    return out


def _answer(w, reqs, greedy, python_first, stop_at=None, penalty=False, bias=False, logprobs=None):
    """One batch from its prefill's end to its own: the real event loop over a scheduler that hands this batch on. ``stop_at`` = a client goes away after so many tokens of request 0. ``logprobs`` = [(from, to)] in
    tokens of request 0: for as long somebody in the batch asks for logprobs."""
    from flliper.srt.managers.scheduler import Scheduler

    w.reqs, w.batch = reqs, S.Batch(reqs)
    w.batch.sampling_info = _sampling(greedy)
    if penalty:
        w.batch.sampling_info.penalizer_orchestrator = types.SimpleNamespace(is_required=True)      # (no round of this drafter counts it: it runs like any other, FORMHP-PENALTY-RUN)
    if bias:
        w.batch.sampling_info.logit_bias = torch.zeros(1)                                           # (no RUN: every round of it runs in Python)
    for r in reqs:
        w.fm.new_seq_lens_buf[r.req_pool_idx], w.fm.output_tokens_buf[r.req_pool_idx] = r.kv_committed_len, r.first_bonus
    w._skip_next[0] = python_first
    s = S.StubScheduler(w)
    s.is_generation = True
    real = s.process_batch_result

    def process(batch, result):
        real(batch, result)
        for r in reqs:
            r.output_ids = [r.first_bonus, *r.out]
        if stop_at is not None and len(reqs[0].out) >= stop_at and not reqs[0].finished():
            reqs[0].set_finish_with_abort("the client went away")
        if logprobs is not None:
            was, w.batch.return_logprob = bool(getattr(w.batch, "return_logprob", False)), any(a <= len(reqs[0].out) < b for a, b in logprobs)
            if was != w.batch.return_logprob:
                w.changes = [*getattr(w, "changes", ()), (len(w.used), len(w.py_rounds))]

    s.process_batch_result = process
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    return s


def _is_the_reference(reqs, starts):
    ref = S.ref_streams(400, bonus=(5, 9), length=starts)
    for i, r in enumerate(reqs):
        assert len(r.out) >= 40 and r.out == ref[i][: len(r.out)], f"request {r.rid}: token {next((j for j, (a, b) in enumerate(zip(r.out, ref[i])) if a != b), -1)} of {len(r.out)} is not the Python rounds'"


def _is_the_long_reference(reqs, starts):
    ref = S.ref_streams(4 * max(len(r.out) for r in reqs), bonus=(5, 9), length=starts)
    for i, r in enumerate(reqs):
        assert r.out == ref[i][: len(r.out)], f"request {r.rid}: token {next((j for j, (a, b) in enumerate(zip(r.out, ref[i])) if a != b), -1)} of {len(r.out)} is not the Python rounds'"


@pytest.fixture
def world(L, monkeypatch):
    made = []

    def make(grant=12):
        monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", str(grant))
        dfr.WRONG_ROWS[0] = 0
        w = World(L)
        made.append(w)
        return w

    yield make
    for w in made:
        w.close()


#: (greedy, first round in Python, lengths, a pass of another prompt in between)
G, T = True, False
CASES = {
    "the device's: greedy in python, then sampling": [(G, True, (900, 1200), 0), (T, False, (100, 200), 0)],
    ".. the earlier request was the shorter one: nothing in the log": [(G, True, (100, 200), 0), (T, False, (900, 1200), 0)],
    "both in python first": [(G, True, (900, 1200), 0), (T, True, (100, 200), 0)],
    "the other way round": [(T, True, (900, 1200), 0), (G, False, (100, 200), 0)],
    "nobody in python behind the first": [(T, True, (300, 400), 0), (G, False, (100, 200), 0), (T, False, (700, 150), 0), (G, False, (640, 90), 0), (T, False, (77, 1000), 0)],
    "a prompt given up in between": [(G, True, (900, 1200), 0), (T, False, (100, 200), 5), (G, False, (500, 60), 2), (T, True, (30, 1500), 1)],
}


@pytest.mark.parametrize("name", list(CASES))
def test_every_answer_is_what_the_python_rounds_give(world, name, caplog):
    w = world()
    for n, (greedy, python_first, starts, between) in enumerate(CASES[name]):
        w.w._fwd_seq += between                                                       # forwards of a prompt that was given up: they leave no token for anybody
        reqs, at = _requests(n, starts, 160), len(w.used)
        _answer(w, reqs, greedy, python_first)
        _is_the_reference(reqs, starts)
        assert len(w.used) - at >= 2 and set(w.used[at:]) == {"greedy" if greedy else "sampling"}, w.used[at:]
    assert not w.mismatch, w.mismatch[:3]
    n = w.run.counts
    assert dfr.WRONG_ROWS[0] == 0 and "FORMHP-RUN-WRONG-ROW" not in caplog.text
    assert n.get("rows_read", 0) + n.get("rows_unread", 0) == len(w.used) and n.get("rows_unread", 0) <= len(w.py_rounds)      # every start was looked at but those with a Python round on the card
    assert not any(r.why == "length" for r in w.runs), [(r.why, r.rounds) for r in w.runs]


@pytest.mark.parametrize("bounds", ["1", "0"], ids=["a run over every checkpoint", "a run ends at the second one"])
@pytest.mark.parametrize("greedy", [T, G], ids=["with a temperature", "without"])
def test_rounds_in_python_in_the_middle_of_an_answer_change_nothing(world, monkeypatch, caplog, greedy, bounds):
    """A short request that asks for logprobs comes beside a long one, three times in one answer: its rounds and the long one's run in Python, the tail as well, and the RUN goes on behind them. The long one's last token,
    its length, the row its next checkpoint goes to and the draft that waits on the card are the ones the change found: every token is the Python rounds', no draft is an old one, and each RUN is the batch's own kind."""
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_BOUNDS", bounds)
    w = world(grant=40)
    _answer(w, _requests(0, (640, 90), 120), G if greedy is T else T, True)                 # (somebody of the other kind before it: his recording is the last one used)
    at = len(w.used)
    w.changes, reqs = [], _requests(1, (900, 1200), 2600)
    _answer(w, reqs, greedy, False, logprobs=[(60, 700), (1100, 1600), (2000, 2500)])       # (each longer than the RUN that is on its way when it begins, and the one offered behind it)
    _is_the_long_reference(reqs, (900, 1200))
    assert len(w.changes) == 6 and not w.mismatch, (w.changes, w.mismatch[:3])
    runs, rounds = [c[0] for c in w.changes], [c[1] for c in w.changes]
    for a, b in ((0, 1), (2, 3), (4, 5)):                                                  # while somebody asks for logprobs: rounds in Python, no RUN begins
        assert rounds[b] > rounds[a] and runs[b] == runs[a], (w.changes, w.run.counts)
    assert runs[0] > at and runs[2] > runs[1] and runs[4] > runs[3] and len(w.used) > runs[5]       # .. and in front of it, in between and behind it the RUN had them
    assert set(w.used[at:]) == {"greedy" if greedy else "sampling"}, (w.used[at:], w.changes)
    assert dfr.WRONG_ROWS[0] == 0 and "FORMHP-RUN-WRONG-ROW" not in caplog.text and not any(r.why == "length" and r.rounds <= 3 for r in w.runs)


def test_a_client_that_goes_away_while_it_is_written_to_and_a_long_run_behind_it(world):
    w = world(grant=300)
    reqs = _requests(0, (900, 1200), 2000)
    _answer(w, reqs, G, True, stop_at=60)
    _is_the_reference(reqs, (900, 1200))
    w.w._fwd_seq += 3
    reqs = _requests(1, (100, 200), 900)
    at = len(w.runs)
    _answer(w, reqs, T, False)
    _is_the_reference(reqs, (100, 200))
    assert max(r.rounds for r in w.runs[at:]) >= 100 and dfr.WRONG_ROWS[0] == 0, [(r.why, r.rounds) for r in w.runs[at:]]


class KBatch(S2.SBatch):
    """A batch whose sampling state follows its requests (``Req.greedy``), as merge and filter make it."""

    def __init__(self, reqs):
        super().__init__(reqs)
        self._kinds()

    def _kinds(self):
        self.sampling_info = _sampling(all(r.greedy for r in self.reqs))

    def filter_batch(self, keep_indices=None, **k):
        super().filter_batch(keep_indices, **k)
        self._kinds()

    def merge_batch(self, other):
        super().merge_batch(other)
        self._kinds()


def _a_leaves_and_c_joins(L, kinds, right=True):
    from flliper.srt.managers.scheduler import Scheduler

    w = SwitchWorld(L, max_tokens=420)
    w.run._card_stands = lambda src: not w.py_rounds or w.py_rounds[-1] in w.done
    w.reqs[0].max_tokens = 40
    c = S2.W.Req(2, 7, 150, 400)
    c.first_bonus, c.track_slots, c.next_track = 13, [20, 21], 0
    for r, k in zip((*w.reqs, c), kinds):
        r.greedy = k
        r.output_ids = [{0: 5, 1: 9, 2: 13}[r.rid]]
    w.fm.new_seq_lens_buf[7], w.fm.output_tokens_buf[7] = 150, 13
    s = S2.SwitchStub(w, KBatch([c]), 30)
    w.consumed_fn = lambda: len(s.log)
    s.batch = w.batch = KBatch(w.reqs)
    s.reqs = w.reqs
    w._skip_next[0] = True                                                            # the first round in Python: from here on the worker's memory names the first pair's recording
    real = s.process_batch_result

    def process(batch, result):
        real(batch, result)
        for r in batch.reqs:
            r.output_ids = [r.output_ids[0], *r.out]

    s.process_batch_result = process
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    w.close()
    os.close(w.pipe_r)
    w.pipe_w.close()
    if not right:
        return s, w, c
    S2._replay(s.log, {0: (5, 100), 1: (9, 200), 2: (13, 150)}, pre_rounds=len(w.py_rounds))
    assert not w.mismatch and w.run.counts["rows_first"] == len(w.used)
    return s, w, c


@pytest.mark.parametrize("kinds", [(G, G, T), (T, G, G), (T, T, G), (G, T, T)], ids=["a sampling one joins two greedy ones", "the sampling one leaves", "a greedy one joins", "mixed to the end"])
def test_requests_of_both_kinds_at_once_leaving_and_joining_inside_a_run(L, monkeypatch, kinds, caplog):
    """a and b run, a leaves (its client goes away or it is done), c takes the seat, in another request row: the RUN goes over to the recording of the new pair -- and the RUNs behind it stay with that one."""
    from flliper.srt.speculative import formhp_df_switch as SW

    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "30")
    dfr.WRONG_ROWS[0] = 0
    real, held = SW._compose, []
    monkeypatch.setattr(SW, "_compose", lambda *a: (real(*a), held.append(R.disk_waits()))[0])
    for _ in range(8):                                                                    # a's last two rounds are the time c has; on a slow host the stand-in's scheduler misses them, and ends with the RUN
        _s, w, c = _a_leaves_and_c_joins(L, kinds)
        if w.run.counts.get("switch_activated", 0):
            break
    first, then = ("greedy" if all(kinds[:2]) else "sampling"), ("greedy" if all(kinds[1:]) else "sampling")
    assert w.run.counts.get("switch_activated", 0) >= 1 and len(w.runs) >= 3 and w.used[0] == first and w.used[-1] == then, (w.used, w.run.counts)
    assert len(c.out) >= 100 and not w.mismatch and dfr.WRONG_ROWS[0] == 0 and "FORMHP-RUN-WRONG-ROW" not in caplog.text
    assert w.run.counts["rows_first"] == len(w.used) and not R.closed() and R.disk_waits() is None
    assert w.run.counts.get("rows_switch", 0) == w.run.counts["switch_activated"], "every change inside a RUN was looked at"
    assert held and set(held) == {"a-run's-first-round"}, "and until then no page went to the disk store"


@pytest.mark.parametrize("of", ["the row that leaves", "an earlier round"])
def test_a_change_inside_a_run_that_goes_on_from_other_lengths_ends_the_requests(L, monkeypatch, caplog, of):
    """b stays, a leaves, c joins. The successor takes b's length and last token from the row a had, or from what the composition before had left somewhere else: the first round behind the change says
    it, b and c end with an error instead of a wrong answer, and the server cleans up. Until now only the start of a RUN was looked at."""
    from flliper.srt.speculative import formhp_df_switch as SW

    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "30")
    dfr.WRONG_ROWS[0] = 0
    stale = (torch.full((8,), 120, dtype=torch.int64), torch.full((8,), 5, dtype=torch.int64))
    real = SW.survivor_sources

    def planted(te, surv, n_join):
        if of == "the row that leaves":
            return real(te, [1 - i for i in surv], n_join)
        return [(int(stale[0].data_ptr()) + 8 * int(i), int(stale[1].data_ptr()) + 8 * int(i)) for i in surv] + [None] * int(n_join)

    monkeypatch.setattr(SW, "survivor_sources", planted)
    for _ in range(8):
        s, w, c = _a_leaves_and_c_joins(L, (G, G, G), right=False)
        if dfr.WRONG_ROWS[0]:
            break
        R.reset_for_tests()
    assert dfr.WRONG_ROWS[0] == 1 and w.run.disabled and R.disk_closed()
    said = [x.getMessage() for x in caplog.records if "FORMHP-RUN-WRONG-ROW" in x.getMessage()]
    assert "the first behind a change inside the RUN" in said[0]
    assert all(q.to_finish is not None and "FORMHP-RUN-WRONG-ROW" in q.to_finish.message for q in (w.reqs[1], c)), "nobody gets an answer that went on from there"


def _changed(lengths, at=120, ended=()):
    """The consumer meets the first round of a successor: ``lengths`` = (what the request has, what the round says) per row. ``ended`` = {row: rounds up to and with that first one which the card computed for it behind its end}."""
    run = dfr.DfRun.__new__(dfr.DfRun)
    run.counts, run.disabled, run._lag0 = {}, None, 700
    run._len0, run._len0_from = None, None
    now, last = [0], {i: at - int(n) for i, n in dict(ended).items()}                       # .. the last round the host counted for it
    reqs = [types.SimpleNamespace(rid=f"r{i}", kv_committed_len=a, to_finish=None, finished=lambda i=i: i in last and now[0] >= last[i]) for i, (a, _b) in enumerate(lengths)]
    left = types.SimpleNamespace(rid="left", kv_committed_len=711, to_finish=None, finished=lambda: now[0] >= at - 7)
    new = dict(te=None, de=None, ple=None, ak=None, bs=len(reqs), per_round=16, ak_widths=None, ak_keys=None, batch=types.SimpleNamespace(reqs=reqs), delta=1, lead_n=8)
    asked: list = []
    cur = types.SimpleNamespace(comps={3: new}, m=types.SimpleNamespace(_alloc_ub_total=0, _host_free_lb=0), block=8, first=20, tkey=(1,), te=None, ent=types.SimpleNamespace(driver=types.SimpleNamespace(request=asked.append)),
                                batch=types.SimpleNamespace(reqs=[*reqs[:1], left, *reqs[1:]]), ended={})
    for r in range(at - 9, at + 1):                                                          # (as ``DfRun.result`` does it: what is in front of round ``r`` is processed)
        now[0] = r - 1
        run._note_ended(cur, r)
    run._activate(cur, 3, at)
    return run, cur, types.SimpleNamespace(round=at, nsl=torch.tensor([b for _a, b in lengths])), asked


@pytest.mark.parametrize("rows", [((1000, 1001),), ((1000, 1008), (77, 80), (24830, 24836))])
def test_the_same_rows_with_new_bounds_are_looked_at_once_and_go_on(rows):
    run, cur, out, asked = _changed(rows)
    run._first_round_right(cur, out)
    assert run.counts == {"switch_activated": 1, "rows_switch": 1} and run._len0 is None and run._len0_from is None and not asked and not run.disabled


@pytest.mark.parametrize("rows", [((1000, 1040),), ((1000, 980),), ((1000, 1004), (77, 1005)), ((24830, 520),)])
def test_a_row_at_another_length_behind_a_change_is_found(rows, monkeypatch, caplog):
    """The rounds in front are all consumed: what the requests may have been behind at the RUN's start (700 tokens here) is not allowed for any more."""
    monkeypatch.setattr(dfr, "_end_without_a_trace", lambda r: setattr(r, "to_finish", "error"))
    dfr.WRONG_ROWS[0] = 0
    run, cur, out, asked = _changed(rows)
    run._first_round_right(cur, out)
    assert dfr.WRONG_ROWS[0] == 1 and asked == ["wrong_row"] and run.disabled and all(r.to_finish == "error" for r in cur.batch.reqs)
    assert "round 120, the first behind a change inside the RUN," in caplog.text


@pytest.mark.parametrize("each", [8, 1], ids=["whole blocks", "a token a round"])
@pytest.mark.parametrize("rounds", [1, 2, 3, 4, 5, 6])
def test_a_request_that_ended_while_the_change_was_on_its_way_is_no_foreign_row(rounds, each):
    """A change is composed some rounds ahead. A request that ends in these rounds is one of the new rows, the card computes on, the host stops counting: on e1d660cac9 four whole blocks were 32 tokens where 26 were allowed, and
    seven answers ended with an error."""
    run, cur, out, asked = _changed(((1000, 1004), (776, 776 + rounds * each), (5000, 5008)), ended={1: rounds})
    run._first_round_right(cur, out)
    assert run.counts == {"switch_activated": 1, "rows_switch": 1} and not asked and not run.disabled
    assert set(cur.ended) == ({id(cur.batch.reqs[1])}), "kept for the row that is still one, not for the one that left"


def test_the_bounds_of_a_running_row_are_what_they_were_and_an_ended_one_s_grow_with_its_rounds():
    run, cur, _out, _asked = _changed(((1000, 1004), (776, 808), (5000, 5008)), ended={1: 4})
    assert run._len0 == [(992, 1026), (768, 826), (4992, 5026)]                              # (one block below the count, two and a bit above what the open rounds can bring)


@pytest.mark.parametrize("rows", [((653, 816), (776, 808), (5000, 5008)), ((1000, 1027), (776, 808), (5000, 5008)), ((1000, 991), (776, 808), (5000, 5008)), ((1000, 1004), (776, 827), (5000, 5008)), ((1000, 1004), (776, 767), (5000, 5008))],
                         ids=["a running row at another one's length", "a running row a token above its bound", ".. and below it", "the ended row further than its rounds go", "the ended row behind its own end"])
def test_beside_a_request_that_ended_a_foreign_row_is_found_like_before(rows, monkeypatch, caplog):
    monkeypatch.setattr(dfr, "_end_without_a_trace", lambda r: setattr(r, "to_finish", "error"))
    dfr.WRONG_ROWS[0] = 0
    run, cur, out, asked = _changed(rows, ended={1: 4})
    run._first_round_right(cur, out)
    assert dfr.WRONG_ROWS[0] == 1 and asked == ["wrong_row"] and run.disabled and all(r.to_finish == "error" for r in cur.batch.reqs)
    assert " ".join(f"{a}/{b}" + ("(ended)" if i == 1 else "") for i, (a, b) in enumerate(rows)) in caplog.text, "the line says every row"


def test_two_requests_end_one_shortly_behind_the_other_inside_a_run(L, monkeypatch, caplog):
    """The real offer, engine, gate and event loop: a leaves and c joins, and b ends while that change is on its way, on text the drafter guesses to the last token. The card goes on with b's row for four whole blocks -- its
    own row, nothing is mixed up: every round is the reference's. Nobody ends with an error, and the RUN stays on."""
    from flliper.srt.managers.scheduler import Scheduler

    caplog.set_level(logging.INFO, logger=dfr.logger.name)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "60"), monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_LAG", "4")
    real = S2.W.round_fn

    def whole(bonus, length, **k):
        toks, n = real(bonus, length, **k)[0], len(bonus)
        return toks, [BLOCK] * n, [toks[i * BLOCK + BLOCK - 1] for i in range(n)], [int(x) + BLOCK for x in length]

    monkeypatch.setattr(S2.W, "round_fn", whole)
    dfr.WRONG_ROWS[0], behind = 0, []
    for _ in range(12):                                                                   # (how far the card is ahead when b ends is the host's speed: again until it was four rounds)
        w = SwitchWorld(L, max_tokens=420)
        w.run._card_stands = lambda src, w=w: not w.py_rounds or w.py_rounds[-1] in w.done
        w.gpu_s, w.reqs[0].max_tokens, b = 0.01, 40, w.reqs[1]
        c = S2.W.Req(2, 7, 150, 400)
        c.first_bonus, c.track_slots, c.next_track = 13, [20, 21], 0
        for r in (*w.reqs, c):
            r.greedy, r.output_ids = True, [{0: 5, 1: 9, 2: 13}[r.rid]]
        w.fm.new_seq_lens_buf[7], w.fm.output_tokens_buf[7] = 150, 13
        s = S2.SwitchStub(w, KBatch([c]), 24)
        w.consumed_fn = lambda s=s: len(s.log)
        s.batch = w.batch = KBatch(w.reqs)
        s.reqs = w.reqs
        process, look, seen = s.process_batch_result, w.run._first_round_right, []

        def ends(batch, result, s=s, b=b, process=process):
            st = s.__dict__.get("_cxxrun")
            if st is not None and len(st.comps) > 1 and batch is not st.batch and not b.finished():
                b.max_tokens = len(b.out) + 1                                              # the engine has gone over to the new rows, the consumer has not: b's last token is in this round
            return process(batch, result)

        def looked(cur, out, look=look, seen=seen):
            if w.run._len0_from is not None:
                seen.append([(int(r.kv_committed_len), int(n), bool(r.finished())) for r, n in zip(cur.batch.reqs, out.nsl.tolist())])
            return look(cur, out)

        s.process_batch_result, w.run._first_round_right = ends, looked
        th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
        th.start()
        th.join(120.0)
        assert not th.is_alive(), "event_loop_overlap did not finish"
        w.close(), os.close(w.pipe_r), w.pipe_w.close()
        assert dfr.WRONG_ROWS[0] == 0 and not w.run.disabled and "FORMHP-RUN-WRONG-ROW" not in caplog.text, seen
        assert w.run.counts.get("rows_switch", 0) == w.run.counts.get("switch_activated", 0) and not w.mismatch and all(getattr(r, "to_finish", None) is None for r in (*w.reqs, c))
        S2._replay(s.log, {0: (5, 100), 1: (9, 200), 2: (13, 150)}, pre_rounds=len(w.py_rounds))
        behind = [rows for rows in seen if any(e and n - a == 4 * BLOCK for a, n, e in rows)]
        if behind:
            break
        R.reset_for_tests()
    assert behind, "the case did not come about"


def test_a_thousand_runs_and_the_check_never_strikes(L, monkeypatch, caplog):
    """What a day brings, by chance: pairs of either kind and mixed ones, one with a logit bias (Python rounds, a sampling state of its own), one with a penalty (it runs like any other), clients that go away, other request
    rows, prompts given up in between."""
    caplog.set_level(logging.INFO, logger=dfr.logger.name)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRANT", "4")
    dfr.WRONG_ROWS[0] = 0
    w, rnd, n, stops, penalties, biases = World(L), random.Random(1224), 0, 0, 0, 0
    try:
        while len(w.used) < 1000:
            n += 1
            kinds, starts = rnd.choice([(G, G), (T, T), (G, T), (T, G)]), (rnd.randrange(30, 3000), rnd.randrange(30, 3000))
            reqs = _requests(n, starts, rnd.randrange(60, 260))
            for r, row in zip(reqs, rnd.sample(range(1, 8), 2)):
                r.req_pool_idx = row
            w.w._fwd_seq += rnd.choice([0, 0, 0, 1, 7])
            stop = rnd.randrange(60, 200) if rnd.random() < 0.3 else None
            stops, pen, bias = stops + (stop is not None), rnd.random() < 0.1, rnd.random() < 0.1
            penalties, biases = penalties + pen, biases + bias
            _answer(w, reqs, all(kinds), rnd.random() < 0.3, stop_at=stop, penalty=pen, bias=bias)
            _is_the_reference(reqs, starts)
    finally:
        w.close()
    c = w.run.counts
    said = [m for m in caplog.messages if "FORMHP-RUN-ROWS" in m]
    print(f"{len(w.used)} RUNs, {n} pairs, {stops} given up, {len(w.py_rounds)} Python rounds; {said[-1]}")
    assert dfr.WRONG_ROWS[0] == 0 and "FORMHP-RUN-WRONG-ROW" not in caplog.text and not w.mismatch and c["rows_read"] >= 0.97 * len(w.used) and len(said) >= 3
    assert c["rows_first"] == len(w.used) and not R.closed() and R.disk_waits() is None       # every RUN's first round was looked at, and none is left open
    assert w.used.count("greedy") >= 100 and w.used.count("sampling") >= 100 and penalties >= 5 and biases >= 5 and stops >= 10 and len(w.py_rounds) >= 100


# ------------------------------------------------------------------------------------------------------------------------ what each guard does by itself
def _forgetful(w, guards=()):
    """The state of before: a RUN does not say which recordings it ran, and none of the guards looks (but those named)."""
    real = w.w.cxxrun_end

    def end(batch, e):
        prev, key = w.w.__dict__.get("_cxxrun_prev"), w.ct.last_engine_key
        ndi = real(batch, e)
        w.w.__dict__["_cxxrun_prev"], w.ct.last_engine_key = prev, key
        if "recording" not in guards and w.w._draft_chain.pending is not None:
            w.w._draft_chain.pending.outs_of = w.ct.entries.get(key)
        return ndi

    w.w.cxxrun_end = end
    if "sampling" not in guards:
        w.run._same_sampling = lambda batch, tkey: True
    if "in front" not in guards:
        w.run._rows_wrong = lambda *a: ""
    if "first round" not in guards:
        w.run._first_round_right = lambda cur, out: setattr(w.run, "_len0", None)


@pytest.mark.parametrize("starts", [((900, 1200), (100, 200)), ((100, 200), (900, 1200))], ids=["longer before", "shorter before"])
def test_as_it_was_the_answer_is_wrong(world, starts):
    w = world()
    _forgetful(w)
    _answer(w, _requests(0, starts[0], 160), G, True)
    reqs = _requests(1, starts[1], 160)
    _answer(w, reqs, T, False)
    with pytest.raises(AssertionError, match="is not the Python rounds'"):
        _is_the_reference(reqs, starts[1])
    assert w.used[-1] == "greedy" and dfr.WRONG_ROWS[0] == 0                              # (and nobody said a word)
    short = [r for r in w.runs if r.why == "length" and r.rounds <= 3]
    assert bool(short) == (starts[0][0] > starts[1][0])                                  # the log's only sign, and only this way round


def test_a_card_that_comes_to_a_stand_during_the_offer_is_looked_at_before_the_run_starts(world, caplog, monkeypatch):
    """The chained draft of the last round is on the card when an offer begins, and gone when it ends."""
    monkeypatch.setattr(dfr, "ROWS_WAIT_S", 5.0)                                          # (3 ms on the rig; a full test box does not get the simulated card's thread through in that time)
    w = world()
    _forgetful(w, guards=("in front",))
    real, looks = w.run._rows_wrong, []

    def look(*a, wait_s=0.0):
        looks.append(wait_s)
        return real(*a, wait_s=wait_s) if wait_s else None

    w.run._rows_wrong = look
    _answer(w, _requests(0, (900, 1200), 160), G, True)
    reqs = _requests(1, (100, 200), 160)
    _answer(w, reqs, T, False)
    _is_the_reference(reqs, (100, 200))
    assert looks[:2] == [0.0, dfr.ROWS_WAIT_S] and w.run.counts["rows_late"] >= 3 and "rows_unread" not in w.run.counts
    assert dfr.WRONG_ROWS[0] >= 1 and "FORMHP-RUN-WRONG-ROW" in caplog.text and w.run.disabled is None and not R.closed()      # refused in front: no cell was written, nobody's request ends


@pytest.mark.parametrize("guard", ["sampling", "recording", "in front"])
def test_every_guard_by_itself_keeps_the_answer_right_and_says_so(world, guard, caplog):
    w = world()
    _forgetful(w, guards=(guard,))
    _answer(w, _requests(0, (100, 200), 160), G, True)
    reqs = _requests(1, (900, 1200), 160)
    _answer(w, reqs, T, False)
    _is_the_reference(reqs, (900, 1200))
    said = [r for r in caplog.records if "FORMHP-RUN-WRONG-ROW" in r.getMessage()]
    assert said and all(r.levelno == logging.ERROR for r in said) and dfr.WRONG_ROWS[0] >= 1


def test_a_token_that_names_no_recording_starts_the_next_run_from_the_requests_rows(world, caplog):
    """A round went past the tail (which would have forgotten the key): nobody says whose outputs hold the lengths. No wrong row, just no short cut."""
    w = world()
    _forgetful(w)
    real = w.w.cxxrun_end

    def end(batch, e):
        ndi = real(batch, e)
        w.w._draft_chain.pending.outs_of = None
        return ndi

    w.w.cxxrun_end = end
    _answer(w, _requests(0, (100, 200), 160), G, True)
    reqs = _requests(1, (900, 1200), 160)
    _answer(w, reqs, T, False)
    _is_the_reference(reqs, (900, 1200))
    assert dfr.WRONG_ROWS[0] == 0 and "FORMHP-RUN-WRONG-ROW" not in caplog.text and w.used[-1] == "sampling"


def test_the_last_guard_ends_the_request_with_an_error_instead_of_a_wrong_answer(world, caplog):
    """The card still computes when the RUN starts: nobody looks in front of it. The first round's own result says it."""
    w = world()
    _forgetful(w, guards=("first round",))
    _answer(w, _requests(0, (100, 200), 160), G, True)
    reqs = _requests(1, (900, 1200), 160)
    _answer(w, reqs, T, False)
    assert all("FORMHP-RUN-WRONG-ROW" in r.to_finish.message and int(r.to_finish.status_code) == 503 and r.skip_radix_cache_insert and not r.aborted for r in reqs) and w.run.disabled      # both: the other's cells may be hit
    assert [r for r in caplog.records if "FORMHP-RUN-WRONG-ROW" in r.getMessage()]
    assert R.closed() and R.disk_closed() and "decode RUN computed at another request's position" in R._ST["why"]      # the server cleans up before anybody gets a place (test_formhp_run_wrong_cells_1224)
    wrong = _requests(2, (77, 1000), 80)
    _answer(w, wrong, T, True)                                                           # the server goes on, in Python rounds
    _is_the_reference(wrong, (77, 1000))


def test_the_card_is_waited_for_at_the_offers_end_only_and_the_last_token_counts(world, monkeypatch):
    w = world()
    del w.run._card_stands
    bonus = types.SimpleNamespace(tolist=lambda: [5, 9])
    te = types.SimpleNamespace(outs=[None] * 4 + [bonus, types.SimpleNamespace(is_cuda=True, tolist=lambda: pytest.fail("read while a round is on the card"))], key=w.greedy_key)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(query=lambda: False))
    assert w.run._rows_wrong(w.batch, te, None, BLOCK, 0) is None and w.run._rows_wrong(w.batch, te, None, BLOCK, 0, wait_s=0.002) is None and "rows_read" not in w.run.counts
    asked = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(query=lambda: asked.append(1) or len(asked) > 3))
    te.outs[5] = types.SimpleNamespace(is_cuda=True, tolist=lambda: [100, 200])
    assert w.run._rows_wrong(w.batch, te, None, BLOCK, 0, wait_s=1.0) == "" and len(asked) == 4      # it comes to a stand while the offer waits
    assert w.run._rows_wrong(w.batch, te, None, BLOCK, 0) == ""
    te.outs[5] = types.SimpleNamespace(is_cuda=True, tolist=lambda: [100, 200 + 2 * BLOCK + 3])
    assert "row 1 of 2" in w.run._rows_wrong(w.batch, te, None, BLOCK, 0) and w.run._rows_wrong(w.batch, te, None, BLOCK, BLOCK) == ""
    te.outs[5] = types.SimpleNamespace(is_cuda=True, tolist=lambda: [100, 200])
    for r, t in zip(w.batch.reqs, (5, 8)):
        r.origin_input_ids, r.output_ids = [0] * r.kv_committed_len, [t]
    assert "row 1 of 2" in w.run._rows_wrong(w.batch, te, None, BLOCK, 0) and "goes on behind token 9, the request's last is 8" in w.run._rows_wrong(w.batch, te, None, BLOCK, 0)
    w.batch.reqs[1].output_ids = [9]
    assert w.run._rows_wrong(w.batch, te, None, BLOCK, 0) == ""
    te.static_names, te.statics = ["prefix_lens", "req_pool_indices"], [torch.zeros(ROWS), torch.tensor([3, 4])]
    assert "works on the request rows [3, 4], the batch's are [3, 5]" in w.run._rows_wrong(w.batch, te, None, BLOCK, 0)
    te.statics[1] = torch.tensor([3, 5])
    assert w.run._rows_wrong(w.batch, te, None, BLOCK, 0) == ""


def test_a_run_never_samples_with_somebody_elses_figures(world):
    """The key's own temperatures and the rest are written at the RUN's start; what does not fit is a refusal with a name, not the figures of the batch before."""
    w = world()
    w.samp_te.static_names, w.samp_te.statics = [*w.samp_te.static_names, "temperatures"], [*w.samp_te.statics, torch.full((ROWS,), 0.25)]
    _answer(w, _requests(0, (900, 1200), 160), G, True)
    _answer(w, _requests(1, (100, 200), 60), T, False)
    assert w.samp_te.statics[-1].tolist() == [1.0] * ROWS
    w.samp_te.statics[-1] = torch.full((ROWS, 1), 0.25)
    reqs = _requests(2, (77, 1000), 60)
    _answer(w, reqs, T, False)
    _is_the_reference(reqs, (77, 1000))
    assert w.run.counts.get("key_unarmed", 0) >= 1 and w.used.count("sampling") >= 1 and dfr.WRONG_ROWS[0] == 0


def test_every_run_of_the_kind_has_its_line(world, caplog):
    w = world()
    _forgetful(w)
    caplog.set_level(logging.INFO)
    _answer(w, _requests(0, (900, 1200), 160), G, True)
    _answer(w, _requests(1, (100, 200), 160), T, False)
    short = [r for r in w.runs if r.why == "length" and 0 < r.rounds <= 3]
    said = [m for m in caplog.messages if "FORMHP-CXXRUN rank=" in m and "why=length" in m]
    assert len(short) >= 6 and len(said) >= len(short)
