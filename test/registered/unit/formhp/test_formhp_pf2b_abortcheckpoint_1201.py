# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-abortcheckpoint-1201 (450): a V100 stage's abort word is set at the checkpoint that sees the host's ABORT inside a pass.

Z1E78 (addda16d63) 01.12.: v100b failed its pass, the host ended the pass 53 ms later; v100a "PASS-ABORT ... stage_threads_alive=1",
"got the abort word", "STOP ... steps_ms[start 29777 | ...]" -- the close thread stood in front of the
statement that sets the word, the stage thread behind a wait kernel with a 30-s cap."""

import threading
import types

import pytest

from flliper.srt import formhp_pf2b_stagesvc as SV


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(SV.ABORT_AT_CHECKPOINT_ENV, raising=False)


class _Alive:
    def is_alive(self):
        return True


def _svc(order, end_seen=True):
    svc = types.SimpleNamespace(card="v100a", rank=3, stuck=[], _pass_ep=2, _abort_sticky=False, _end_seen=lambda: end_seen,
                                _end2_apply=lambda e, why: order.append(("apply", int(e), why)))
    return svc


def _build(order, n=1, boom=False):
    def abort_waits():
        order.append("abort_word")
        if boom:
            raise RuntimeError("no gate")
        return n

    return types.SimpleNamespace(abort_waits=abort_waits)


def test_450_the_word_is_set_before_the_close_goes_to_k(caplog):
    order = []
    svc, b, th = _svc(order), _build(order), [_Alive()]
    with caplog.at_level("INFO"):
        assert SV.WorkerStageService._ended_mid_pass(svc, 2, th, b, []) is True
    assert order == ["abort_word", ("apply", 2, "ended mid-pass (END announced on the board)")]
    assert svc.stuck == [(2, th, b)] and svc._pass_ep is None and svc._abort_sticky is True
    assert "PASS-ABORT card=v100a rank=3 episode=2 at=checkpoint stage_threads_alive=1" in caplog.text
    assert "1 stage(s) of this card got the abort word AT THE CHECKPOINT" in caplog.text


def test_450_a_stage_without_a_word_says_nothing_and_a_raise_never_breaks_the_end(caplog):
    order = []
    with caplog.at_level("INFO"):
        assert SV.WorkerStageService._ended_mid_pass(_svc(order), 2, [_Alive()], _build(order, n=0), []) is True      # a 3080 stage
        assert SV.WorkerStageService._ended_mid_pass(_svc(order), 3, [_Alive()], _build(order, boom=True), []) is True
        assert SV.WorkerStageService._ended_mid_pass(_svc(order), 4, [_Alive()], types.SimpleNamespace(), []) is True  # a stand-in build
    assert [x for x in order if isinstance(x, tuple)] == [("apply", 2, "ended mid-pass (END announced on the board)"),
                                                          ("apply", 3, "ended mid-pass (END announced on the board)"),
                                                          ("apply", 4, "ended mid-pass (END announced on the board)")]
    assert "AT THE CHECKPOINT" not in caplog.text


def test_450_no_abort_seen_or_nothing_of_the_pass_alive_touches_nothing():
    order = []
    assert SV.WorkerStageService._ended_mid_pass(_svc(order, end_seen=False), 2, [_Alive()], _build(order), []) is False
    done = threading.Thread(target=lambda: None)
    done.start()
    done.join()
    assert SV.WorkerStageService._ended_mid_pass(_svc(order), 2, [done], _build(order), []) is False      # a normal pass whose threads ended
    assert order == []


def test_450_the_switch_leaves_the_word_to_the_close_thread(monkeypatch):
    monkeypatch.setenv(SV.ABORT_AT_CHECKPOINT_ENV, "0")
    order = []
    assert SV.abort_at_checkpoint_on() is False
    assert SV.WorkerStageService._ended_mid_pass(_svc(order), 2, [_Alive()], _build(order), []) is True
    assert order == [("apply", 2, "ended mid-pass (END announced on the board)")]


def test_450_the_gates_word_is_one_host_store():
    import inspect

    from flliper.srt import formhp_pf2b_compute_1cat as C1

    src = inspect.getsource(C1.CudaOps.request_abort)
    assert "self.abort_h[0] = 1" in src and "sync" not in src and "stream" not in src      # no device call: it cannot stand behind the card
