# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-verdictwatch-1201 (449): the host reads the stage cards' FAILED verdict BESIDE its pass.

Z1E75 (bcb365f770) 01.12., five cards, 126 243 tokens: both V100 "STAGE PASS FAILED ... graph capture for width 2048 nreq 2 at run
time is FORBIDDEN ... 0 wait(s) / arrival word(s) of its links released"; the host "FORWARD-HANG ... has not moved for 30.0s", its thread in
_first_appearance <- send_bytes <- FlagHandoffSender.put, 8 min until the restart by hand."""

import inspect
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_exec as EX


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(EX.VERDICT_WATCH_ENV, raising=False)
    monkeypatch.delenv(EX.VERDICT_WATCH_STEP_ENV, raising=False)
    EX.VERDICT_WATCH_STATS.update(passes=0, seen=0, released=0)


def _run(ranks=(1, 2, 3, 4), episode=7):
    return types.SimpleNamespace(episode=episode, _stage_ranks=lambda: list(ranks), stage_failed=None)


def test_449_a_look_that_sees_nothing_changes_nothing():
    run, rel = _run(), []
    w = EX.VerdictWatch(run, read=lambda: [], release=lambda: rel.append(1) or 5, step_s=0.01)
    assert w.tick() == 0 and w.tick() == 0
    assert run.stage_failed is None and rel == [] and w.rounds == 0     # no verdict: none of the host's waits is touched
    EX.stage_failed_check(run)                                          # the checkpoint lets the pass go on


def test_449_a_failed_verdict_sets_the_word_first_and_releases_every_look(caplog):
    run, order = _run(), []

    def release():
        order.append(("release", list(run.stage_failed or [])))        # the word stands BEFORE the first release
        return 3

    w = EX.VerdictWatch(run, read=lambda: [3, 4], release=release, step_s=0.01)
    with caplog.at_level("ERROR"):
        assert w.tick() == 3
    assert run.stage_failed == [3, 4] and order == [("release", [3, 4])]
    assert "VERDICT-WATCH: stage card(s) of rank [3, 4] FAILED their pass (END2 verdict)" in caplog.text
    assert w.tick() == 3 and w.tick() == 3                              # a put behind the release queues the next wait: written free again
    assert w.released == 9 and w.rounds == 3 and EX.VERDICT_WATCH_STATS == {"passes": 0, "seen": 1, "released": 9}
    with pytest.raises(EX.StageAbort) as ei:
        EX.stage_failed_check(run)
    assert "stage card(s) of rank [3, 4] FAILED their pass of episode 7 (END2 verdict, seen beside the host's pass)" in str(ei.value)


def test_449_a_release_that_raises_never_breaks_the_look():
    run = _run()

    def boom():
        raise RuntimeError("release refused")

    w = EX.VerdictWatch(run, read=lambda: [3], release=boom, step_s=0.01)
    assert w.tick() == 0 and run.stage_failed == [3] and w.rounds == 1


class _Sender:
    def __init__(self, gate=None):
        self.L = types.SimpleNamespace(hc_row_bytes=4)
        self.puts, self.gate = [], gate

    def put(self, seq, arg, hc, ids=None):
        if self.gate is not None:
            assert self.gate.wait(5.0), "the put stood: nobody wrote its wait free"
        self.puts.append(int(seq))


def test_449_the_state_puts_ask_the_checkpoint_before_every_put():
    snd, n = _Sender(), []
    assert EX.send_bytes(snd, 10, torch.zeros(10, dtype=torch.uint8), b"", check=lambda: n.append(len(snd.puts))) == 3
    assert snd.puts == [10, 11, 12] and n == [0, 1, 2]
    run = _run()
    snd2 = _Sender()

    def check():
        if len(snd2.puts) == 1:
            run.stage_failed = [4]
        EX.stage_failed_check(run)

    with pytest.raises(EX.StageAbort):
        EX.send_bytes(snd2, 0, torch.zeros(40, dtype=torch.uint8), b"", check=check)
    assert snd2.puts == [0]                                             # 10 puts were due: the pass ended behind the first
    assert EX.send_bytes(_Sender(), 0, torch.zeros(0, dtype=torch.uint8)) == 1      # without a checkpoint: the call of before


def test_449_the_measured_case_a_put_behind_a_wait_nobody_frees_ends_by_name():
    """The host's thread stands in a put (the gate = the credit wait of a slot the failed card never takes); the look beside the pass sees the
    verdict 60 ms later, writes the wait free, the next checkpoint raises."""
    run, gate, t0 = _run(), threading.Event(), time.perf_counter()
    failed_at = t0 + 0.06
    snd = _Sender(gate)
    w = EX.VerdictWatch(run, read=lambda: [3] if time.perf_counter() >= failed_at else [], release=lambda: gate.set() or 1, step_s=0.01).start()
    try:
        with pytest.raises(EX.StageAbort):
            EX.send_bytes(snd, 0, torch.zeros(40, dtype=torch.uint8), b"", check=lambda: EX.stage_failed_check(run))
    finally:
        w.stop()
    assert snd.puts == [0] and run.stage_failed == [3]
    assert 0.05 < time.perf_counter() - t0 < 2.0 and w.released >= 1
    assert EX.VERDICT_WATCH_STATS["passes"] == 1 and EX.VERDICT_WATCH_STATS["seen"] == 1


def test_449_the_verdict_words_are_read_from_the_end2_page(monkeypatch):
    asked = []

    def quorum(ranks, e):
        asked.append((list(ranks), int(e)))
        return types.SimpleNamespace(failed=[4])

    monkeypatch.setattr(EX.E2, "page", lambda: types.SimpleNamespace(quorum=quorum))
    assert EX.failed_stage_ranks(_run()) == [4] and asked == [([1, 2, 3, 4], 7)]
    assert EX.failed_stage_ranks(_run(ranks=())) == []                   # no stage card but the host's
    monkeypatch.setattr(EX.E2, "page", lambda: None)
    assert EX.failed_stage_ranks(_run()) == []                           # no END2 page
    monkeypatch.setattr(EX.E2, "page", lambda: (_ for _ in ()).throw(OSError("page gone")))
    assert EX.failed_stage_ranks(_run()) == []                           # unreadable: the pass goes on as before


def test_449_no_look_without_a_page_without_stage_ranks_or_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(EX.E2, "page", lambda: None)
    assert EX.verdict_watch_begin(_run()) is None
    monkeypatch.setattr(EX.E2, "page", lambda: types.SimpleNamespace(quorum=lambda r, e: types.SimpleNamespace(failed=[])))
    assert EX.verdict_watch_begin(_run(ranks=())) is None and EX.verdict_watch_begin(None) is None
    monkeypatch.setenv(EX.VERDICT_WATCH_ENV, "0")
    assert EX.verdict_watch_begin(_run()) is None
    monkeypatch.delenv(EX.VERDICT_WATCH_ENV)
    run = _run()
    run._release_own_waits = lambda: 0
    w = EX.verdict_watch_begin(run)
    try:
        assert isinstance(w, EX.VerdictWatch) and w._thread is not None and w._thread.is_alive()
    finally:
        w.stop()
    assert not w._thread.is_alive() and run.stage_failed is None


def test_449_the_step_follows_its_switch(monkeypatch):
    assert EX.verdict_watch_step_s() == 0.05
    monkeypatch.setenv(EX.VERDICT_WATCH_STEP_ENV, "200")
    assert EX.verdict_watch_step_s() == 0.2
    monkeypatch.setenv(EX.VERDICT_WATCH_STEP_ENV, "schnell")
    assert EX.verdict_watch_step_s() == 0.05
    monkeypatch.setenv(EX.VERDICT_WATCH_STEP_ENV, "0")
    assert EX.verdict_watch_step_s() == 0.005


def test_449_the_pass_asks_at_every_state_put_block_and_collect_and_stops_the_look():
    src = inspect.getsource(EX._PassRunner)
    for fn in ("_block", "_collect"):
        body = inspect.getsource(getattr(EX._PassRunner, fn))
        assert "self._failed_check()" in body, fn
    fa = inspect.getsource(EX._PassRunner._first_appearance)
    assert "check=self._failed_check" in fa and "self._failed_check()" in fa
    ex = inspect.getsource(EX._PassRunner.execute)
    assert "verdict_watch_begin" in ex and "finally" in ex and "_vw.stop()" in ex
    assert "stage_failed_check(self.run)" in src
