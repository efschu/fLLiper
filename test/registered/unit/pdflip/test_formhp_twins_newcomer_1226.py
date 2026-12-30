# SPDX-License-Identifier: Apache-2.0
"""R2z of the scheduler's rules (SCHEDULER_RULES.md, "Zwillinge") on a Form B host whose start names no group -- the 95B's and the 422B's.

A waiting request that shares its beginning with one whose prompt is being computed is planned when that pass is through and its result in the cache: only with the same beginning, at the longest until the first one
has read it, never when the card is free. Group D had it (``pdflip/d_twin_pass``); a host without a group computed the beginning twice, whether the two came together or one behind the other.

The bench is group D's (``test_pdflip_d_twin_result_first_1224``): the real loop, the real rule for the newcomer, a card and a clock. Its small planner asks the question such a host's admission asks for two in one
plan (``formhp_twins.left_out``); where the states of a step lie is told, not worked out -- that is ``test_formhp_twins_1224`` and ``test_pdflip_d_twin_end_1225``."""
from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_pdflip_d_twin_result_first_1224 as RF  # noqa: E402
from test_pdflip_d_twin_result_first_1224 import BIG, Clock, _big, _other, lines, rooms  # noqa: E402,F401  (rooms: a fixture)

from flliper.srt import formhp_twins as T  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.pdflip import d_twin_pass as tw  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _no_group(monkeypatch):
    import flliper.srt.runtime_context as rc
    from flliper.srt import formhp_detach
    from flliper.srt.pdflip import turn_anchor as ta

    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: True)
    for k in ("FLLIPER_PDFLIP_GROUP", T.ENV, tw.ENV, tw.ENV_MIN_TOKENS, tw.ENV_BRANCH, tw.ENV_RESULT_FIRST, tw.ENV_RUNNING):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(ta, "d_split_only_rank", lambda: False)
    monkeypatch.setattr(tw, "AFTER", {"first": 0, "taken": 0, "missed": 0, "tokens": 0})
    monkeypatch.setattr(T, "STATS", {"left_out": 0, "back": 0, "short": 0})
    monkeypatch.setattr(RF.Args, "page_size", 1)
    real = rc.get_server_args
    monkeypatch.setattr(rc, "get_server_args", lambda: RF.Args(real))
    monkeypatch.setattr(vh.BOSS, "pass_line", lambda: (Clock.FIX, Clock.ROW), raising=False)
    monkeypatch.setattr(T, "states_of", lambda r, page, slot, tree=None: tuple(getattr(r, "tracks", ())))

    left = []

    def asked(r, at, run):
        """The admission of ``Scheduler._get_new_batch_prefill_raw`` for one request."""
        assert not tw.waits(r, at, run), "group D's rule answered on a host without a group"
        r.prefix_indices = range(at)
        pool = types.SimpleNamespace(mamba_allocator=types.SimpleNamespace(available_size=lambda: 8))
        adder = types.SimpleNamespace(can_run_list=run)
        if not T.on() or not T.left_out(types.SimpleNamespace(page_size=1, req_to_token_pool=pool), adder, r):
            return False
        left.append(adder.formhp_twin_pass)
        return True

    class Marked(RF.Batch):
        def __init__(self, tag, mode, reqs=(), chunked=None):
            super().__init__(tag, mode, reqs, chunked)
            self.formhp_twin_pass = bool(left) and mode == "EXTEND"
            left.clear()

    monkeypatch.setattr(RF, "Batch", Marked)
    monkeypatch.setattr(RF, "tw", types.SimpleNamespace(**{**{k: getattr(tw, k) for k in dir(tw) if not k.startswith("__")}, "waits": asked}))


def _both(monkeypatch, at, **kw):
    """The same arrivals with the rule and without it. -> (with, without)"""
    out = []
    for said in ("auto", "0"):
        with monkeypatch.context() as m:
            m.setenv(T.ENV, said)
            out.append(Clock(m, [(t, make()) for t, make in at], **kw))
    return out


@pytest.mark.parametrize("seats", [0, 1])
@pytest.mark.parametrize("behind", [0.0, 14.0, 24.0, 60.0, 900.0])
def test_the_beginning_of_a_pair_is_computed_once(monkeypatch, caplog, rooms, behind, seats):  # noqa: F811
    """A client's pair, together or one behind the other. The first one does not notice; the second one computes its own 256 tokens behind the first one's pass instead of all of its 7 616."""
    caplog.set_level(logging.INFO)
    twice = 0
    for t0 in (1000.0 + 4.0 * k for k in range(10)):
        on, off = _both(monkeypatch, [(t0, lambda: _big("a", 600_000)), (t0 + behind, lambda: _big("b", 700_000))], seats=seats)
        assert on.took == {"a": [0], "b": [BIG]} and off.took["a"] == [0]
        assert on.first["a"] <= off.first["a"] + 1.0 and on.first["b"] <= off.first["b"] + 1.0, "nobody loses"
        assert 0.0 <= on.start["b"] - on.end["a"] < 45.0, "at once when the first one has read the beginning"
        if off.took["b"] == [0]:
            twice += 1
            assert off.end["b"] - on.end["b"] > 0.9 * (BIG * Clock.ROW - Clock.FIX - 45.0), "the rows that are not computed twice, less a pass of its own"
    assert (twice == 10) if behind <= 14.0 and not seats else (twice > 0) if behind < 60.0 else True, twice
    assert not lines(caplog, "MISSED") and T.STATS["short"] == 0


def test_a_free_card_makes_nobody_wait(monkeypatch, caplog, rooms):  # noqa: F811
    """The second one comes when the first one's answer is out: nothing to wait for, it is planned from the tree."""
    caplog.set_level(logging.INFO)
    on, off = _both(monkeypatch, [(1000.0, lambda: _big("a", 600_000)), (4000.0, lambda: _big("b", 700_000))])
    assert (on.start, on.end, on.first, on.took) == (off.start, off.end, off.first, off.took) and not lines(caplog, "RUNNING") and T.STATS["left_out"] == 0


@pytest.mark.parametrize("behind", [0.0, 14.0])
@pytest.mark.parametrize("why", ["another beginning", "another key"])
def test_who_shares_nothing_does_not_wait(monkeypatch, caplog, rooms, why, behind):  # noqa: F811
    """Planned as ever, to the millisecond. Another key = the same text at another strength of the projection, or another tenant's: never shared."""
    caplog.set_level(logging.INFO)

    def second():
        r = _other("b") if why == "another beginning" else _big("b", 700_000)
        r.extra_key = "abl" if why == "another key" else None
        return r

    on, off = _both(monkeypatch, [(1000.0, lambda: _big("a", 600_000)), (1000.0 + behind, second)])
    assert (on.start, on.end) == (off.start, off.end) and not lines(caplog, "RUNNING") and T.STATS["left_out"] == 0


@pytest.mark.parametrize("left", ["its states", "nothing"])
@pytest.mark.parametrize("when", [1.0, 14.0, 20.0, 700.0])
@pytest.mark.parametrize("behind", [0.0, 14.0])
def test_the_first_one_is_given_up_while_the_second_one_waits_for_it(monkeypatch, caplog, rooms, behind, when, left):  # noqa: F811
    """Stop is pressed on the first one. Its pass is on the card and runs to its end either way; behind it the second one is planned, whatever became of the first -- also where nothing of it reached the tree: then it
    computes its prompt itself, once, and a line says that it waited for nothing."""
    caplog.set_level(logging.INFO)
    a = _big("a", 600_000)
    stop = lambda: setattr(a, "to_finish", object())                                                                           # noqa: E731
    lo = Clock(monkeypatch, [(1000.0, a), (1000.0 + when, stop), (1000.0 + behind, _big("b", 700_000))], lays=left != "nothing")
    assert a.to_finish is not None and lo.took == {"a": [0], "b": [BIG if left != "nothing" else 0]}, "once planned, once computed"
    assert 0.0 <= lo.start["b"] - lo.end["a"] < 45.0, "the card was busy until then"
    said = lines(caplog, "MISSED") if behind else [r for r in caplog.records if "NOT THERE" in r.getMessage()]
    assert len(said) == int(left == "nothing")


@pytest.mark.parametrize("order", ["bc", "cb"])
def test_beside_the_newcomer_the_others_go_on(monkeypatch, caplog, rooms, order):  # noqa: F811
    caplog.set_level(logging.INFO)
    make = {"b": lambda: _big("b", 700_000), "c": lambda: _other("c")}
    on, off = _both(monkeypatch, [(1000.0, lambda: _big("a", 600_000))] + [(1014.0, make[x]) for x in order])
    assert on.took == {"a": [0], "b": [BIG], "c": [0]} and off.took["b"] == [0]
    assert on.start["c"] <= off.start["c"] and on.first["c"] < off.first["c"] and on.first["b"] < off.first["b"]


@pytest.mark.parametrize("group, twins, running, want", [(None, None, None, True), (None, "0", None, False), (None, None, "0", False), ("D", None, None, True), ("D", "0", None, True), ("P", None, None, False)])
def test_where_a_newcomer_waits(monkeypatch, group, twins, running, want):
    """One switch each: ``FLLIPER_FORMHP_TWINS`` for a host without a group, ZR-4's for group D, ``FLLIPER_PDFLIP_D_TWIN_RUNNING`` for this case on both. MUTANT: group P waits; the solo switch turns group D."""
    for k, v in (("FLLIPER_PDFLIP_GROUP", group), (T.ENV, twins), (tw.ENV_RUNNING, running)):
        monkeypatch.setenv(k, v) if v is not None else monkeypatch.delenv(k, raising=False)
    assert tw.newcomers_wait() is want
    if group == "D":
        monkeypatch.setenv(tw.ENV, "0")
        assert tw.newcomers_wait() is False
