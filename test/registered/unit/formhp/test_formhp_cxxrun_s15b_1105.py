# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §15b (boot 230dd, 3bbd201b8): prep:bs4 RECORDED with ONE check PASS, then -- 2 s later, before any
further bs4 round -- prep:bs1 RECORDED and took the stage's ONE pending slot (``DfFull.pending = e``). bs4 stayed in ``checking`` with no
check round ever again (``after_load`` only looked at the pending key), the catch-up phases could not help CXXWARM BOOT FAIL
by=checking. The tail key of bs4 arming first was not the cause: its rounds still verify in Python (the prep check runs in that
verify's load_batch), only a RUN takes the verify, and a RUN needs the PASSED prep.

Fix: every recorded key in ``checking`` lives beside the others (``DfFull.checking``); a verify round checks the key of its own shape and
graph key, every other key checking on the runner counts a wait (bounded, then dead by name). The BOOT FAIL names seen / checks left /
waits / defers of a prep key."""

from __future__ import annotations

import logging
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

BLOCK = 8


class _FakeRec:
    def __init__(self, name, round_no, ring, **_k):
        self.prog, self.words = rl.Program(), []

    def __enter__(self):
        from flliper.srt.speculative import formhp_round_record as rrec

        rrec._TLS.rec = self
        return self

    def __exit__(self, *e):
        from flliper.srt.speculative import formhp_round_record as rrec

        rrec._TLS.rec = None
        return False

    def program(self):
        p = rl.Program()
        for op in self.prog.ops:
            p.add(op)
        return p

    def describe(self):
        return "fake"

    def undo_host_sets(self):
        pass


class _NoFence:
    def __enter__(self):
        return self

    def __exit__(self, *e):
        return False


def _cpu_world(monkeypatch):
    from flliper.srt.speculative import formhp_df_full as dff
    from flliper.srt.speculative import formhp_record_reads as rrd
    from flliper.srt.speculative import formhp_round_record as rrec

    monkeypatch.setattr(rrec, "Recorder", _FakeRec)
    monkeypatch.setattr(rrd, "HostInputFence", _NoFence)
    monkeypatch.setattr(dff, "_SNAP_DEVICE", "cpu")
    dff._PENDING.clear()


class _Prep:
    """One runner (the ONE decode cuda-graph runner of the target: every batch size replays through it), Python's load_batch per batch
    size into its own graph input buffer; the recorded prep of a key writes the same buffer from the key's statics."""

    def __init__(self, drv, sizes):
        self.drv = drv
        self.runner = types.SimpleNamespace(buffers=types.SimpleNamespace(**{f"x{b}": torch.zeros(b, dtype=torch.int64) for b in sizes}),
                                            attn_backend=None, _replay_graph_key=None)

    def gk(self, bs):
        return f"ShapeKey(size={bs}, stream_idx=None, variant_label=None)"

    def key(self, bs):
        return (bs, BLOCK, self.gk(bs))

    def round(self, st, bs, k, gk=None):
        """One Python verify round of batch size ``bs`` (the worker's order: set_live, the runner's load_batch + after_load, the
        recording after Python's launch)."""
        from flliper.srt.speculative import formhp_df_full as dff
        from flliper.srt.speculative import formhp_round_record as rrec

        batch = types.SimpleNamespace(seq_lens=torch.arange(bs, dtype=torch.int64) + 100 + k,
                                      req_pool_indices=torch.arange(bs, dtype=torch.int64))
        di = types.SimpleNamespace(bonus_tokens=torch.arange(bs, dtype=torch.int64) + 7 * k)
        if st.checking_for(bs):  # review T3 (06.11.): the worker's own coupling (dflash_worker_v2: checking_for the round's bs)
            st.set_live([batch.seq_lens, batch.req_pool_indices, di.bonus_tokens])
        self.runner._replay_graph_key = gk or self.gk(bs)  # replay_prepare (load_batch) sets it before the hook
        buf = getattr(self.runner.buffers, f"x{bs}")
        buf.copy_(batch.seq_lens)  # Python's load_batch
        p = dff.active_for(self.runner)
        if p is not None:
            p.after_load(self.runner, batch)
        assert torch.equal(buf, batch.seq_lens)  # the replay reads Python's bytes either way

        def record_fn():
            rec = rrec.active()
            sl = batch.seq_lens  # the key's static while recording
            rec.prog.add(rl.Op(rl.OP_GRAPH, a=self.drv.register(lambda: buf.copy_(sl)), name="seg.prep"))
            rec.prog.add(rl.Op(rl.OP_GRAPH, a=self.drv.register(lambda: None), name="graph.verify"))

        st.after_verify(self.key(bs), batch, self.runner, record_fn, 0, extra_items=[(di, "bonus_tokens")])


def test_a_second_recorded_key_never_takes_the_first_keys_check(monkeypatch, caplog):
    """The 230dd order: bs4 records + 1 check, bs1 records + both checks, THEN the next bs4 round -- it gives bs4 its second check."""
    from flliper.srt.speculative import formhp_df_full as dff

    caplog.set_level(logging.INFO)
    _cpu_world(monkeypatch)
    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=8, L=rl.lib(), spin_timeout_ns=int(5e9))
    try:
        w = _Prep(drv, (1, 4))
        st = dff.DfFull(types.SimpleNamespace(), lambda: eng)
        st.warmup = 2
        k = 0
        for _ in range(st.warmup + 2):  # warm-up, the recording, one check
            w.round(st, 4, k)
            k += 1
        a = st.entries[w.key(4)]
        assert a.state == "checking" and a.checks_left == 1 and a.passes == 1, (a.state, a.checks_left, a.dead)
        for _ in range(st.warmup + 1 + st.checks):  # bs1: warm-up, recorded WHILE bs4 still checks, both checks
            w.round(st, 1, k)
            k += 1
        b = st.entries[w.key(1)]
        assert b.state == "pass", (b.state, b.dead)
        assert a.state == "checking" and a.check_waits == 0  # §15c: rounds of another batch size cost bs4 no budget
        assert dff.active_for(w.runner) is st  # bs4 still checks on this runner: the runner's lookup stays
        w.round(st, 4, k)
        assert a.state == "pass" and a.passes == 2, (a.state, a.dead)
        assert st.pending is None and dff.active_for(w.runner) is None
        assert st.entry(w.key(4)) is a and st.entry(w.key(1)) is b and a.pid != b.pid
        assert sum("SELFTEST PASS key=(4," in m for m in caplog.messages) == 1
    finally:
        eng.close()
        dff._PENDING.clear()


def test_two_keys_checking_at_once_each_take_their_own_rounds(monkeypatch):
    """Interleaved rounds (bs4, bs1, bs4, bs1 ...) with both keys recorded: each check runs on a round of its own key."""
    from flliper.srt.speculative import formhp_df_full as dff

    _cpu_world(monkeypatch)
    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=8, L=rl.lib(), spin_timeout_ns=int(5e9))
    try:
        w = _Prep(drv, (1, 4))
        st = dff.DfFull(types.SimpleNamespace(), lambda: eng)
        st.warmup = 1
        for k in range(8):
            w.round(st, 4 if k % 2 == 0 else 1, k)
        a, b = st.entries[w.key(4)], st.entries[w.key(1)]
        assert a.state == "pass" and b.state == "pass", (a.state, a.dead, b.state, b.dead)
        assert a.passes == st.checks and b.passes == st.checks
        assert not st.checking and dff.active_for(w.runner) is None
    finally:
        eng.close()
        dff._PENDING.clear()


def test_same_shape_with_another_graph_key_is_a_wait_not_a_check(monkeypatch):
    """A round of the key's shape but another replay graph key (another variant of the same size) does not check the key -- it waits."""
    from flliper.srt.speculative import formhp_df_full as dff

    st = dff.DfFull.__new__(dff.DfFull)
    st.engine_fn = lambda: object()
    st.counts, st._said = {}, set()
    runner = types.SimpleNamespace(_replay_graph_key="ShapeKey(size=2, stream_idx=None, variant_label='lora')")
    e = dff.Entry((2, BLOCK, "ShapeKey(size=2, stream_idx=None, variant_label=None)"))
    e.state, e.statics, e.runner = "checking", [torch.zeros(2, dtype=torch.int64), torch.zeros(2, dtype=torch.int64)], runner
    st.pending, st.live_now, st.compare_extra = e, None, []
    snaps = []
    monkeypatch.setattr(dff, "snap_set", lambda r: snaps.append(r) or [])
    batch = types.SimpleNamespace(seq_lens=torch.zeros(2, dtype=torch.int64), req_pool_indices=torch.zeros(2, dtype=torch.int64))
    st.after_load(runner, batch)
    assert not snaps and e.check_waits == 1 and e.state == "checking"


def test_the_230de_order_prep_bs5_recorded_in_growbs_then_300_rounds_of_bs1_to_4_then_bs5_passes(monkeypatch):
    """230de (5f7eafcc7) prep:bs5 RECORDED in a growbs phase (the bs fell to 5 for a moment) CHECK PASS (1 left), then the
    CXXWARM phases bs1..bs4 -- "locked: 256 rounds without a round of its shape" -> BOOT FAIL. Rounds of another batch size can
    never check the key: they cost no budget (default MAX_CHECK_WAITS); the first bs5 round gives the second check."""
    from flliper.srt.speculative import formhp_df_full as dff

    _cpu_world(monkeypatch)
    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=8, L=rl.lib(), spin_timeout_ns=int(5e9))
    try:
        w = _Prep(drv, (1, 2, 3, 4, 5))
        st = dff.DfFull(types.SimpleNamespace(), lambda: eng)
        st.warmup = 2
        k = 0
        for _ in range(st.warmup + 2):  # growbs: bs5 warm-up, the recording, one check
            w.round(st, 5, k)
            k += 1
        a = st.entries[w.key(5)]
        assert a.state == "checking" and a.passes == 1
        assert dff.MAX_CHECK_WAITS < 300
        for j in range(300):  # the phases of bs1..bs4 (their own keys record and pass meanwhile)
            w.round(st, 1 + j % 4, k)
            k += 1
        assert a.state == "checking" and a.check_waits == 0, (a.state, a.dead, a.check_waits)
        assert all(st.entries[w.key(b)].state == "pass" for b in (1, 2, 3, 4))
        w.round(st, 5, k)
        assert a.state == "pass" and a.passes == 2, (a.state, a.dead)
    finally:
        eng.close()
        dff._PENDING.clear()


def test_waits_count_only_rounds_of_the_keys_batch_size_that_cannot_check_it(monkeypatch):
    """Bounded where it can be: a round of the key's OWN batch size that still does not check it (another replay graph key) is a wait --
    past MAX_CHECK_WAITS the key dies by name, never silently stuck. Rounds of other batch sizes never kill it."""
    from flliper.srt.speculative import formhp_df_full as dff

    _cpu_world(monkeypatch)
    monkeypatch.setattr(dff, "MAX_CHECK_WAITS", 3)
    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=8, L=rl.lib(), spin_timeout_ns=int(5e9))
    try:
        w = _Prep(drv, (1, 4))
        st = dff.DfFull(types.SimpleNamespace(), lambda: eng)
        st.warmup = 1
        for k in range(3):
            w.round(st, 4, k)
        a = st.entries[w.key(4)]
        assert a.state == "checking"
        for k in range(3, 3 + 10):
            w.round(st, 1, k)
        assert a.state == "checking" and a.check_waits == 0
        other = "ShapeKey(size=4, stream_idx=None, variant_label='lora')"
        for k in range(20, 20 + 3):
            w.round(st, 4, k, gk=other)  # bs4, but a round of another graph: no check, a wait
        assert a.state == "checking" and a.check_waits == 3
        w.round(st, 4, 30, gk=other)
        assert a.state == "dead" and "locked" in str(a.dead) and "batch size" in str(a.dead), (a.state, a.dead)
    finally:
        eng.close()
        dff._PENDING.clear()


def test_the_boot_fail_of_a_prep_key_names_checks_left_and_waits():
    from flliper.srt import formhp_cxxwarm as cw

    st = {"tail": {}, "prep": {"bs4/block8/g": "checking"},
          "prep_detail": {"bs4/block8/g": {"seen": 9, "checks_left": 1, "waits": 0, "defers": 0, "dead": ""}},
          "chain": "armed", "tail_bs_armed": [1], "prep_bs_pass": [1], "run_rounds": 3}
    miss = dict(cw.verdict(st, 1))
    assert miss["prep:bs4/block8/g"].startswith("checking (seen=9 checks_left=1 waits=0 defers=0")


def test_status_carries_the_prep_detail():
    from flliper.srt import formhp_cxxwarm as cw
    from flliper.srt.speculative import formhp_df_full as dff

    st = dff.DfFull.__new__(dff.DfFull)
    e = dff.Entry((4, BLOCK, "g"))
    e.state, e.seen, e.checks_left, e.check_waits = "checking", 9, 1, 5
    st.entries = {e.key: e}
    w = types.SimpleNamespace()
    w.__dict__["_cxx_df_full"] = st
    out = cw.status(w)
    assert out["prep"]["bs4/block8/g"] == "checking"
    assert out["prep_detail"]["bs4/block8/g"] == {"seen": 9, "checks_left": 1, "waits": 5, "defers": 0, "dead": ""}


# ---------------------------------------------------------------------------------------------------------------------------------
# over the real event_loop_overlap: the tail key of the batch size ARMED before its prep check -- the prep still finishes
# ---------------------------------------------------------------------------------------------------------------------------------
def test_tail_armed_before_the_prep_check_and_another_key_recorded_between_prep_still_passes(monkeypatch, caplog):
    import test_formhp_cxxrun_s14_1105 as s14
    import test_formhp_cxxrun_s2b2_1105 as w2

    from flliper.srt.speculative import formhp_df_full as dff
    from flliper.srt.speculative import formhp_round_run as rrun

    caplog.set_level(logging.INFO)
    rrun.reset_for_tests()
    t, tkey, calls = s14._tail_stage(monkeypatch, arm=True)  # the REAL CxxTail: warm-up, one self-test round, armed
    _cpu_world(monkeypatch)
    real_init = w2.World.__init__
    real_round = w2.World.run_round
    log = {"tail_armed_at": None, "prep_recorded_at": None, "prep_pass_at": None, "n": 0}

    def init(self, *a, **k):
        real_init(self, *a, **k)
        self.tail_stage = t
        self.prep = _Prep(self.drv, (1, w2.ROWS))
        self.dff_st = dff.DfFull(types.SimpleNamespace(), lambda: self.eng)
        self.dff_st.warmup = t.warmup + 3  # the prep key records only AFTER the tail key armed (the 230dd order)

    def run_round(self, batch):
        n = log["n"]
        log["n"] += 1
        st, a_key = self.dff_st, self.prep.key(w2.ROWS)
        self.prep.round(st, w2.ROWS, n)  # this round's Python verify (the prep check runs in its load_batch)
        a = st.entries.get(a_key)
        if a is not None and a.state == "checking" and log["prep_recorded_at"] is None:
            log["prep_recorded_at"] = n
        if a is not None and a.state == "checking" and a.passes == 1 and not st.entries.get(self.prep.key(1)):
            for j in range(st.warmup + 1):  # another batch size records while bs ROWS still checks (230dd: bs1 behind bs4)
                self.prep.round(st, 1, 1000 + j)
        if a is not None and a.state == "pass" and log["prep_pass_at"] is None:
            log["prep_pass_at"] = n
        out = real_round(self, batch)  # today's round: the REAL tail stage's decision + the armed command
        if t.entries.get(tkey) is not None and t.entries[tkey].state == "armed" and log["tail_armed_at"] is None:
            log["tail_armed_at"] = n
        return out

    monkeypatch.setattr(w2.World, "__init__", init)
    monkeypatch.setattr(w2.World, "run_round", run_round)
    try:
        s, w = w2._loop(rl.lib(), monkeypatch, run_on=False, max_tokens=160)
        w2._check_streams(w)
        st = w.dff_st
        a, b = st.entries[w.prep.key(w2.ROWS)], st.entries[w.prep.key(1)]
        print("CXXRUN-S15B", log, "a", a.state, a.passes, a.check_waits, "b", b.state, b.passes)
        assert log["tail_armed_at"] is not None and log["prep_recorded_at"] is not None
        assert log["tail_armed_at"] < log["prep_recorded_at"], log  # the tail key of the bs armed BEFORE the prep check
        assert a.state == "pass" and a.passes == st.checks, (a.state, a.dead)  # ... and the prep still passes
        assert log["prep_pass_at"] == log["prep_recorded_at"] + st.checks, log  # on the very next rounds of its shape
        assert b.state == "checking" and b.passes == 0  # the other key waits for ITS rounds (none came), it never took a's check
        assert t.entries[tkey].state == "armed"
    finally:
        dff._PENDING.clear()
