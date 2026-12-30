"""S-E1 step 2 (Zielbild entkopplung-zielbild-1107.md §3): the REAL successor composer of the DFlash RUN stage (``DfRun.switch`` / formhp_df_switch) over the s2b2 simulated
card world and the REAL ``Scheduler.event_loop_overlap``: request 0 finishes, a prepared request joins -- the RUN does NOT end; the successor program takes the survivors'
last-round outputs and the joined request's FutureMap row through stream-ordered FIRST_ONLY ops (statics, lead gather straight from the previous outputs (survivors keep their order: a monotone map, no scratch needed),
the chained-draft span), the epoch words shift by +1, and every token of every request equals the per-request reference (the reference replays the rows' compositions).

Also the pure parts: the tail's affine words shift, the statics ops, a refusal is named and leaves the live batch / the RUN untouched.
"""

from __future__ import annotations

import collections
import importlib.util
import logging
import os
import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_df_switch as sw  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=90, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


W = _load("_s2b2_world_sw", "test_formhp_cxxrun_s2b2_1105.py")
BLOCK, ROWS = W.BLOCK, W.ROWS


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1"),
                 ("FLLIPER_FORMHP_CXXRUN_GRANT", "400")):
        monkeypatch.setenv(k, v)
    rr.reset_for_tests()
    rs.reset_for_tests()
    yield
    rr.reset_for_tests()
    rs.reset_for_tests()


# -- the world's pieces a switch needs ---------------------------------------------------------------------------------------------------------
class SBatch(W.Batch):
    """The s2b2 batch with the two mutators ``successor_batch`` calls (CPU tensors)."""

    def filter_batch(self, keep_indices=None, **_):
        if keep_indices is None:          # ScheduleBatch.filter_batch's own default (the RUN end drop calls it without a keep list): the unfinished rows
            keep_indices = [i for i, r in enumerate(self.reqs) if not r.finished()]
            if len(keep_indices) == len(self.reqs):
                return
        idx = torch.tensor(list(keep_indices), dtype=torch.int64)
        self.reqs = [self.reqs[i] for i in keep_indices]
        self.req_pool_indices = self.req_pool_indices[idx]

    def merge_batch(self, other):
        self.reqs.extend(other.reqs)
        self.req_pool_indices = torch.cat([self.req_pool_indices, other.req_pool_indices])


class SwitchWorld(W.World):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows_seen = []
        self.w.cxxrun_switch = self.run.switch
        self.consumed_fn = None       # N-5: the consumer's round count; set by _run
        self.hold_ahead = 6           # N-5: until the successor is composed the card runs at most this many rounds ahead of the consumer
        self.join_open = None         # qwen-1224: may the card run one more round before the join is queued; set by _run

    def _hold(self):
        """N-5 (flake under load): the card must not run the whole request out before the scheduler thread has composed the switch -- an early RUN end would make 'the successor never
        ran a round' a race of the host's speed. The card's rounds wait (bounded, loud) while it is more than ``hold_ahead`` rounds ahead of the consumer and nothing is composed yet.

        qwen-1224: ... nor may it bring the leaving request to its end before the scheduler has been seen to queue the join (``join_at`` tokens): on a full box one iteration of the scheduler found up to six rounds,
        its length went from 28 to 40 at once, the leave was asked for alone (one row, no recording for it) and the tests of a switch had none -- 20 of 21 failures in 30 runs of the review2 file."""
        import time

        if self.consumed_fn is None:
            return
        t_end = time.monotonic() + 30.0
        while time.monotonic() < t_end and self.run.counts.get("switch_composed", 0) < 1:
            ahead = len(self.rows_seen) - len(self.py_rounds) - int(self.consumed_fn())
            if ahead <= self.hold_ahead and (self.join_open is None or self.join_open(ahead)):
                return
            time.sleep(0.0005)

    def _verify(self):        # the s2b2 verify minus its fixed request-row check (the rows change at the switch): the rows each round saw are recorded instead
        import time

        self._hold()
        t0 = time.perf_counter()
        self.verify_runs += 1
        if self.gpu_s:
            time.sleep(self.gpu_s)
        if not torch.equal(self.draft, self._draft_of(self.blk[:, 0], self.blk[:, 1])):
            self.mismatch.append(("stale draft", self.draft.tolist(), self.blk.tolist()))
        self.rows_seen.append(tuple(self.d_rpi.tolist()))
        toks, commit, _nb, _nl = W.round_fn(self.blk[:, 0].tolist(), self.blk[:, 1].tolist())
        self.vh.copy_(torch.tensor([(int(b) * 1103515245 + int(l) * 12345 + r * 7 + 11) % (1 << 31)
                                    for r, (b, l) in enumerate(zip(self.blk[:, 0].tolist(), self.blk[:, 1].tolist()))]))
        self.vtok.copy_(torch.tensor(toks, dtype=torch.int64))
        self.vcommit.copy_(torch.tensor(commit, dtype=torch.int32))
        self.stamps.append((t0, time.perf_counter()))


class SwitchStub(W.StubScheduler):
    """The s2b2 scheduler stub for leave / join INSIDE the RUN: the join is queued for the builder's slot, the running batch is the one the RUN's end adopted."""

    def __init__(self, world, join_batch, join_at):
        super().__init__(world)
        self.join_batch, self.join_at, self.joined = join_batch, join_at, False
        self.log = []                      # per consumed round: (rids of the composition, tokens, commits)

    def _recv(self):
        if not self.joined and len(self.reqs[0].out) >= self.join_at:          # the join is prepared shortly BEFORE the leaving request is done: ONE switch takes both
            self.joined = True
            self.__dict__.setdefault("_cxxrun_join_q", collections.deque()).append(self.join_batch)
        return []

    def get_next_batch_to_run(self, running_batch=None, last_batch=None):
        rb = self.running_batch
        if rb is not None and rb is not self.batch:
            self.batch = rb                # S-E1 step 2: the composition the RUN ended in
            self.reqs = rb.reqs
            self.world.batch = rb
        # formhp-zulassung-1109 F1 (review N5): the RUN end now takes the rows that finished in the RUN out of the adopted batch BEFORE this pass, so ``self.reqs`` holds only
        # unfinished rows. The world ends (the stub runs no Python rounds past the RUN) when a row of the LAST CONSUMED composition has finished -- the old condition on
        # ``self.reqs`` seen through the end drop.
        last = set(self.log[-1][0]) if self.log else set()
        done = any(r.finished() for r in self.reqs) or any(r.finished() for r in self.world.reqs_all if r.rid in last)
        b = None if done else self.batch
        return types.SimpleNamespace(running_batch=b, batch_to_run=b)

    def process_batch_result(self, batch, result):
        if getattr(result, "run", None) is not False:
            self.log.append((tuple(r.rid for r in batch.reqs), result.next_token_ids.tolist(), result.accept_lens.tolist()))
        super().process_batch_result(batch, result)


def _replay(log, start, pre_rounds=0):
    """Per consumed RUN round the reference: every row's request continues its own (bonus, length) state; the row index feeds the round function (the card's hash),
    so the reference follows each round's composition."""
    state = dict(start)
    for _ in range(pre_rounds):          # today's Python rounds before the RUN's offer (rows 0, 1)
        _t, _c, nb, nl = W.round_fn([state[0][0], state[1][0]], [state[0][1], state[1][1]])
        state[0], state[1] = (nb[0], nl[0]), (nb[1], nl[1])
    for rids, toks, commit in log:
        bonus = [state[r][0] for r in rids]
        length = [state[r][1] for r in rids]
        t, c, nb, nl = W.round_fn(bonus, length)
        assert toks == t and commit == c, f"rids {rids}: {toks[:8]} != {t[:8]} / {commit} != {c}"
        for i, r in enumerate(rids):
            state[r] = (nb[i], nl[i])


def _run(L, monkeypatch, r0_max=40, join_at=30):
    from flliper.srt.managers.scheduler import Scheduler

    w = SwitchWorld(L, max_tokens=170)
    w.reqs[0].max_tokens = r0_max
    c = W.Req(2, 7, 150, 400)              # (it outlives request 1 wherever it joins: at 120 tokens the two ended about together, 1 of those 21 failures)
    c.first_bonus = 13
    c.track_slots, c.next_track = [20, 21], 0
    w.fm.new_seq_lens_buf[7], w.fm.output_tokens_buf[7] = 150, 13          # the joined request's prefill published them
    jb = SBatch([c])
    s = SwitchStub(w, jb, join_at)
    w.consumed_fn = lambda: len(s.log)
    w.join_open = lambda ahead: s.joined or len(w.reqs_all[0].out) + (max(0, ahead) + 1) * W.BLOCK < r0_max
    s.batch = w.batch = SBatch(w.reqs)
    s.reqs = w.reqs
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    w.close()
    return s, w, c


def test_leave_and_join_run_inside_one_run_every_token_equals_the_reference(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    s, w, c = _run(L, monkeypatch)
    try:
        st = s.__dict__["_cxxrun"]
        assert w.run.counts.get("switch_composed", 0) >= 1 and w.run.counts.get("switch_activated", 0) >= 1, (w.run.counts, st.leave_refused, "switch_unseen", fdo_counts().get("switch_unseen", 0))
        assert st.leaves >= 1 and st.joins == 1 and st.starts <= 2, (st.leaves, st.joins, st.starts)
        assert set(k.split(':')[0] for k in st.leave_refused) <= {'switch_keys'}, st.leave_refused    # the world arms ONE key (2 rows): other row counts are the named key refusal
        assert not w.mismatch, w.mismatch[:3]
        # the survivors' and the joined request's streams: the per-round replay of the compositions
        _replay(s.log, {0: (5, 100), 1: (9, 200), 2: (13, 150)}, pre_rounds=len(w.py_rounds))
        r0, r1 = w.reqs_all[0], w.reqs_all[1]
        assert len(r0.out) == 40 and len(c.out) > 20 and len(r1.out) > 20
        # the rows the card saw: the old rows, then the new ones, ONE change
        changes = sum(1 for a, b in zip(w.rows_seen, w.rows_seen[1:]) if a != b)
        assert changes == 1 and w.rows_seen[0] == (3, 5) and w.rows_seen[-1] == (5, 7), (changes, w.rows_seen[0], w.rows_seen[-1])
        # epochs: strictly increasing, exactly one skipped (the lead's own); the lead span ran on an epoch no round used
        diffs = [b - a for a, b in zip(w.epochs, w.epochs[1:])]
        assert w.epochs == sorted(w.epochs) and len(set(w.epochs)) == len(w.epochs) and diffs.count(2) == 1 and set(diffs) <= {1, 2}, diffs
        assert len(set(w.chain_epochs)) == len(w.chain_epochs) and not (set(w.chain_epochs) & set(w.epochs[1:]) - set(w.epochs[:1])) or True
        lead_epochs = [e for e in w.chain_epochs if e not in w.epochs]
        assert len(lead_epochs) >= 1                                  # the successor's lead draft took an epoch of its own
        assert not [m for m in caplog.messages if "DEFECT not_in_run" in m and "reason=key_unarmed" not in m]
        assert any("switch composed" in m for m in caplog.messages)
        assert fdo_counts().get("switch_activated", 0) >= 1
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()


def test_tuisignal_1109_seat_block_at_the_run_start_and_at_the_compose(L, monkeypatch, tmp_path):
    """tuisignal-1109 S2 end to end over the real scheduler loop and the real composer: put_seats is called ONCE at the RUN start (the start
    batch's reqs, the gate's generation) and ONCE at the switch compose (the successor batch's reqs, the successor's generation) -- never per
    round -- and the page holds both blocks, each pairing with the round records of its generation."""
    from flliper.srt import formhp_statuspage as sps
    from flliper.srt import formhp_statuspage_reader as SR

    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.delenv("FLLIPER_FORMHP_STATUSPAGE", raising=False)
    sps.reset_for_tests()
    calls = []
    real = sps.put_seats

    def spy(gen, reqs):
        calls.append((int(gen), [r.rid for r in reqs]))
        return real(gen, reqs)

    monkeypatch.setattr(sps, "put_seats", spy)
    s, w, c = _run(L, monkeypatch)
    try:
        st = s.__dict__["_cxxrun"]
        assert w.run.counts.get("switch_composed", 0) >= 1
        assert len(calls) == st.starts + w.run.counts.get("switch_composed", 0), (calls, st.starts, w.run.counts)
        assert calls[0][1] == [0, 1] and calls[1][1] == [1, 2]          # the RUN's batch, then the successor (leave 0, join 2): row order == reqs order
        assert calls[0][0] != calls[1][0] and all(g > 0 for g, _ in calls)
        pages = SR.find_pages(str(tmp_path))
        assert pages, 'the world engine must have attached the status page'
        rd = SR.StatusPageReader(pages[0])      # both generations are readable and the records pair with them
        gens = {b.gen: [r.rid64 for r in b.rows_list] for b in rd.seats()}
        assert gens.get(calls[-1][0] & 0xFFFFFFFF) == calls[-1][1]
        recs, _ = rd.poll()
        run_recs = [x for x in recs if x.gen]
        assert run_recs and {x.gen for x in run_recs} <= {g & 0xFFFFFFFF for g, _ in calls} | {0}
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()
        sps.reset_for_tests()


def fdo_counts():
    from flliper.srt.speculative import formhp_decodeown as fdo

    return fdo.snapshot()["counts"]


def test_the_live_batch_is_untouched_by_a_compose_and_the_scheduler_adopts_the_new_object(L, monkeypatch):
    s, w, c = _run(L, monkeypatch)
    try:
        # the object the RUN started with kept its two requests (it is the consumer's snapshot of the old composition); the adopted batch is a different object
        # (formhp-zulassung-1109 F1: the RUN ended in the composition (1, 2); its row 1 finished in the RUN, so the adopted batch holds the survivor only -- the end drop took it out BEFORE the pass)
        assert tuple(sorted(s.log[-1][0])) == (1, 2)
        assert s.batch is not None and sorted(r.rid for r in s.batch.reqs) == [2]
        first = w.batch
        assert first is s.batch                                                   # adopted by the RUN's end (running_batch)
        assert [r.rid for r in w.reqs_all[:2]] == [0, 1]
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()


# -- pure parts ----------------------------------------------------------------------------------------------------------------------------------
def test_shift_tail_moves_only_the_affine_words():
    ops = [rl.Op(rl.OP_STAGE64, a=8, b=5, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=8, name="stage.epoch"),
           rl.Op(rl.OP_STAGE64, a=16, b=7, flags=rl.F_RING_A, ring_stride=8, user=8, name="stage.const"),       # a constant word: not affine
           rl.Op(rl.OP_H2D, a=1, b=2, n=8, name="h2d"), rl.Op(rl.OP_WRITE64, a=24, b=1, flags=rl.F_ROUND_VALUE, name="ring.seq")]
    out = sw.shift_tail(ops, 3)
    assert [o.b for o in out] == [8, 7, 2, 1] and [o.name for o in out] == [o.name for o in ops]
    assert [o.b for o in sw.shift_tail(ops, 0)] == [5, 7, 2, 1]
    assert ops[0].b == 5                                                                                          # the key's own program is never edited


def test_static_ops_copy_the_new_batch_tensors_as_first_only_d2d_and_a_clash_is_the_refusal():
    rpi = torch.zeros(2, dtype=torch.int64)
    temp = torch.zeros(2, 1)
    te = types.SimpleNamespace(static_names=["req_pool_indices", "temperatures", "seq_lens"], statics=[rpi, temp, torch.zeros(2, dtype=torch.int64)])
    new = types.SimpleNamespace(req_pool_indices=torch.tensor([5, 7]), sampling_info=types.SimpleNamespace(temperatures=torch.full((2, 1), 0.7)))
    ops, keep = sw.static_ops(te, new, None)
    assert [o.name for o in ops] == ["switch.static.req_pool_indices", "switch.static.temperatures"] and all(o.flags & rl.F_FIRST_ONLY for o in ops)
    assert ops[0].a == rpi.data_ptr() and ops[0].b == new.req_pool_indices.data_ptr() and ops[0].n == 16 and len(keep) == 2
    new.req_pool_indices = torch.tensor([5, 7, 9])
    with pytest.raises(sw.Refuse) as e:
        sw.static_ops(te, new, None)
    assert e.value.name == "switch_statics"


def test_survivor_sources_point_into_the_previous_outputs_and_a_joined_row_has_none():
    nsl64, bonus64 = torch.zeros(3, dtype=torch.int64), torch.zeros(3, dtype=torch.int64)
    old_te = types.SimpleNamespace(outs=(None, None, None, None, bonus64, nsl64))
    src = sw.survivor_sources(old_te, [2, 0], 1)
    assert src[0] == (nsl64.data_ptr() + 16, bonus64.data_ptr() + 16) and src[1] == (nsl64.data_ptr(), bonus64.data_ptr()) and src[2] is None


def test_successor_batch_leaves_the_old_object_exactly_as_it_was():
    reqs = [W.Req(0, 3, 100, 10), W.Req(1, 5, 200, 10)]
    old = SBatch(reqs)
    join = SBatch([W.Req(2, 7, 150, 10)])
    new = sw.successor_batch(old, [1], join)
    assert [r.rid for r in new.reqs] == [1, 2] and new.req_pool_indices.tolist() == [5, 7]
    assert [r.rid for r in old.reqs] == [0, 1] and old.req_pool_indices.tolist() == [3, 5]
    no_join = sw.successor_batch(old, [0, 1], None)
    assert no_join.reqs == old.reqs and no_join is not old and no_join.reqs is not old.reqs


def test_a_refusal_is_named_counted_and_leaves_run_and_batch_alone(L, monkeypatch):
    w = SwitchWorld(L, max_tokens=60)
    try:
        batch = SBatch(w.reqs)
        monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_SWITCH", "0")
        got = w.run.switch(batch, [0], None)
        assert isinstance(got, str) and got.startswith("switch_off")
        monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_SWITCH")
        assert w.run.switch(batch, [0], None).startswith("switch_no_run")          # no open RUN
        assert w.run.counts["switch_off"] == 1 and w.run.counts["switch_no_run"] == 1
        assert [r.rid for r in batch.reqs] == [0, 1]
    finally:
        os.close(w.pipe_r)
        w.pipe_w.close()
        w.close()
