# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PROJECTION beside FORMHP-SHORT-READ: the rows of a short follow-up question are computed with the question's own strength.

The recorded decode rounds read a strength per seat (``Runtime.seats``), a prompt pass has one of its own (``pass_scale``). A short read is a prompt pass for the scheduler and recorded rounds for the card: what
the seats' buffer holds then is what the last decode round left in it, another conversation's strength. The rows would be wrong, and the cache would keep them under this one's name.

Real here: the projection's runtime and its writes, the short read, its refusals and its windows, the batches (test_formhp_short_read_1223's model). The model's rows depend on the strength they are computed with
as the real ones do: a pass takes the request's, a round the buffer's. CPU only."""
import inspect
import logging
import os
import pathlib
import re
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402

import test_formhp_short_read_1223 as T  # noqa: E402
from flliper.srt import projection as prj  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_projection_1225 import _batch, _layers, made, on  # noqa: E402, F401
from test_formhp_short_read_1223 import _env  # noqa: E402, F401 -- its fixture (autouse)

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
WHY = "another strength than the recorded rounds hold"


@pytest.fixture
def rt(on, monkeypatch):  # noqa: F811
    """The runtime, and the small model's rows with a strength in them."""
    r, of = prj.attach(_layers(on.base)), {}
    row, window, prompt_pass = T.Model.row, T.Model.window, T.Model.prompt_pass

    def with_strength(self, slot, pos, tok, state):
        s, h = row(self, slot, pos, tok, state)
        k = 1.0 - 0.3 * of.get(int(slot), 0.0)
        self.p.kv[self.p.req_to_token[slot, pos]] *= k
        return s * k, h * k

    def round_(self, win, *a, **kw):
        of.update({slot: float(r.seats[n]) for n, slot in enumerate(win.req_pool_indices.tolist())})
        try:
            return window(self, win, *a, **kw)
        finally:
            of.clear()

    def pass_(self, batch, *a, **kw):
        assert len({prj.scale_of(q) for q in batch.reqs}) == 1
        of.update({slot: prj.scale_of(q) for slot, q in zip(batch.req_pool_indices.tolist(), batch.reqs)})
        try:
            return prompt_pass(self, batch, *a, **kw)
        finally:
            of.clear()

    monkeypatch.setattr(T.Model, "row", with_strength)
    monkeypatch.setattr(T.Model, "window", round_)
    monkeypatch.setattr(T.Model, "prompt_pass", pass_)
    return r


@pytest.fixture(autouse=True)
def _launches_are_watched(monkeypatch):
    """The model runner asks before every round (``ModelRunner._forward_raw``); this file's worker stands for it."""
    target = T.Worker._target

    def asked(self, batch=None, forward_batch=None, is_verify=False, **kw):
        if is_verify:
            prj.at_launch(NS(forward_mode=forward_batch.batch.forward_mode, reqs=forward_batch.batch.reqs))
        return target(self, batch=batch, forward_batch=forward_batch, is_verify=is_verify, **kw)

    monkeypatch.setattr(T.Worker, "_target", asked)


def _follow_up(rt, before, asked, block, beside=None):
    """Rounds of ``before`` ran (() = none since the start), then a prompt pass of short rests with ``asked``. ``beside``: called at every window, with its number. -> (the pass's worker, the short read's, both
    results)"""
    (a, ba), (b, bb) = T._world([20] * len(asked), 8), T._world([20] * len(asked), 8)
    for batch in (ba, bb):
        for q, s in zip(batch.reqs, asked):
            q.projection_scale = s
    wa, wb = T.Worker(a, 8, block), T.Worker(b, 8, block)
    if before:
        rt.before_batch(_batch(ForwardMode.TARGET_VERIFY, *before))
    seats, n = rt.seats.tolist(), []
    ra = wa._target(ba)
    rt.before_batch(bb)                                                       # the scheduler's launch
    if beside is not None:
        wb.tick = lambda what: (n.append(what), beside(len(n)))
    rb = SR.forward(wb, bb, wb._target)
    assert beside is not None or rt.seats.tolist() == seats                   # rounds of others may run beside a prompt: nobody writes their buffer for it
    return wa, wb, ra, rb


@pytest.mark.parametrize("block", [False, True], ids=["chain", "block"])
@pytest.mark.parametrize("before, asked, rounds", [
    ((), (0.0,), True), ((), (1.0,), False),                                                                        # the first question of the start: the buffer holds 0
    ((0.0,), (0.0,), True), ((1.0,), (0.0,), False), ((0.0,), (1.0,), False),                                       # a plain one behind one with a strength, and the other way round
    ((1.0,), (1.0,), True), ((0.5,), (1.0,), False), ((1.0,), (0.5,), False), ((0.5,), (0.5,), True),               # two strengths above 0
    ((1.0,), (1.0, 1.0), True), ((1.0, 0.0), (1.0, 1.0), False),                                                    # two questions in one pass
    ((1.0, 0.0), (1.0,), True), ((1.0, 0.0), (0.0,), False), ((0.0, 1.0), (0.0,), True), ((0.0, 1.0), (1.0,), False)])      # sessions of different strengths write beside
def test_a_short_question_is_computed_with_its_own_strength(rt, before, asked, rounds, block):
    wa, wb, ra, rb = _follow_up(rt, before, asked, block)
    T._same(wa, wb, ra, rb)
    assert (wb.passes == 0 and len(wb.windows) > 0) if rounds else (wb.passes == 1 and not wb.windows and SR.STATS[WHY] == 1)
    assert rt.counts["wrong"] == 0


@pytest.mark.parametrize("before, asked", [((1.0,), (0.0,)), ((0.0,), (1.0,)), ((0.5,), (1.0,))])
def test_without_the_question_the_rows_are_another_models_and_the_log_says_so(rt, monkeypatch, caplog, before, asked):
    """MUTANT, and the state before: the short read does not ask -- a plain question behind a round of strength 1 gets that strength."""
    monkeypatch.setattr(prj, "rounds_read", lambda batch: True)
    with caplog.at_level(logging.ERROR, logger=prj.logger.name):
        wa, wb, ra, rb = _follow_up(rt, before, asked, False)
    assert wb.windows and not wb.passes and rt.counts["wrong"] == len(wb.windows)
    assert f"WRONG STRENGTH no. 1: a recorded round computes with {list(before)} what was asked for with {list(asked)}" in caplog.text
    with pytest.raises(AssertionError):
        T._same(wa, wb, ra, rb)


def test_a_strength_that_changes_between_the_question_and_a_window_is_named(rt, caplog):
    """Nobody does that (below); if somebody ever does, the log has it."""
    with caplog.at_level(logging.ERROR, logger=prj.logger.name):
        _wa, wb, _ra, _rb = _follow_up(rt, (1.0,), (1.0,), False, beside=lambda n: rt.write_seats([0.0]) if n == 1 else None)
    assert len(wb.windows) == 3 and rt.counts["wrong"] == 2 and "with [0.0] what was asked for with [1.0]" in caplog.text


def test_who_writes_the_buffers():
    """Three heads of a launch in the scheduler's thread, the prompt beside a decode (its own number, not the seats'), the RUN's offer. Another place would have to stand behind the question of a short read.
    formhp_rounds_ahead (DeepSeek-V4.1 alone: a model without ``rounds_ahead`` never gets there) asks in front of every step of the one request that decodes. A round of its own that is out reads the strength
    the buffer holds, so nothing is written; another request's was waited for when that one ended (``behind``, ``step``: ``Decode.close``). test_formhp_rounds_ahead_loop_1227
    .test_every_request_s_rounds_read_its_own_strength fails at a write under a round. Where several requests decode in one round it writes row by row instead (``Decode.rows``), in front of each launch and only when the
    round before has named its tokens; test_every_row_has_the_strength_of_its_own_request there fails when anybody writes in between. And the model does for a round the scheduler launches for one of several requests: its drafts
    are rows as well (test_deepseek_v41_together_1228.test_drafts_have_the_strength_of_their_request). A prompt of the same model that is read by its recorded rounds has a write in front of each of them (deepseek_v41_read): they
    stand where its pass would, on the forward stream and never beside the answers' rounds (test_deepseek_v41_read_1229.test_every_row_has_the_strength_of_its_own_request, .test_nobody_reads_by_rounds_beside_the_answers)."""
    srt, found = pathlib.Path(prj.__file__).resolve().parents[1], {}
    for p in srt.rglob("*.py"):
        if p.parent.name != "projection":
            n = len(re.findall(r"_projection\.before_(?:batch|run)\(", p.read_text(encoding="utf-8", errors="replace")))
            if n:
                found[p.name] = n
    assert found == {"scheduler.py": 3, "formhp_pdconc.py": 1, "formhp_df_run.py": 1, "formhp_rounds_ahead.py": 2, "deepseek_v41_server.py": 1, "deepseek_v41_read.py": 1}
    side = (srt / "formhp_pdconc.py").read_text(encoding="utf-8")
    assert "sched.model_worker.forward_extend_target(batch)" in side          # .. and it asks for the pass itself: no short read runs beside the rounds


def test_the_launch_is_held_against_its_requests(on, caplog):  # noqa: F811
    r, V, E = prj.attach(_layers(on.base)), ForwardMode.TARGET_VERIFY, ForwardMode.EXTEND
    prj.before_batch(_batch(V, 1.0, 0.0))
    prj.before_batch(_batch(E, 0.5))
    with caplog.at_level(logging.ERROR, logger=prj.logger.name):
        for fb in (_batch(V, 1.0, 0.0), _batch(V, 1.0), _batch(E, 0.0), NS(forward_mode=V, reqs=None), _batch(ForwardMode.IDLE, 0.3)):
            prj.at_launch(fb)                                                 # (a pass without a recording takes its requests' own number)
        prj.at_launch(_batch(E, 0.5), recorded_pass=True)
        prj.at_launch(_batch(V, 0.0, 0.0), recorded_pass=True)                # (a verify over the prompt's recorder: held as a round, above)
        assert r.counts["wrong"] == 0 and not caplog.records
        prj.at_launch(_batch(V, 0.0))
        prj.at_launch(_batch(E, 0.0), recorded_pass=True)
        assert r.counts["wrong"] == 2 and "a recorded prompt pass computes with [0.5] what was asked for with [0.0]" in caplog.text
        for _ in range(600):
            prj.at_launch(_batch(V, 0.0))
    assert r.counts["wrong"] == 602 and len(caplog.records) == 8 + 2          # the first eight, then every 256th
    prj.reset_for_tests()
    prj.at_launch(_batch(V, 0.0))                                             # a server without a projection


def test_the_model_runner_asks_before_it_launches():
    from flliper.srt.model_executor.model_runner import ModelRunner

    src = inspect.getsource(ModelRunner._forward_raw)
    ask, one = "_projection.at_launch(forward_batch)", "_projection.at_launch(forward_batch, recorded_pass=True)"
    assert src.count(ask) == src.count(one) == 1 and src.count("ret = self.decode_cuda_graph_runner.execute(") == src.count("ret = self.prefill_cuda_graph_runner.execute(") == 1
    assert src.index(ask) < src.index("ret = self.decode_cuda_graph_runner.execute(") < src.index(one) < src.index("ret = self.prefill_cuda_graph_runner.execute(")


def test_a_server_without_a_projection_asks_nothing(on):  # noqa: F811
    prj.reset_for_tests()
    _m, b = T._world([20], 8)
    assert prj.runtime() is None and prj.rounds_read(b) is True
