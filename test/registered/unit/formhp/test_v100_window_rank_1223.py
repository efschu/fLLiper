# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (formhp_window_fork, "who goes first on the card"): in a recorded round of Mistral Large 5 the mixer's side of a window goes in front of the experts it runs beside.

On the CPU, with the REAL blocks, window, runner methods and clock of test_v100_window_fork_1223; streams are stand-ins with a priority.

  * the window asks for the stream that goes first only for a mixer's side, and only while the ranks are on; the order of its kernels stays what it was;
  * the stream it gets is the card's one for branches where the recorded chain runs one below it, else the window's own, which is kept for the other rank;
  * with ``ab`` every width is recorded in both ranks, the switch file's arm picks one between two rounds, and both are a fork for the clocks and the prices;
  * a line of the clock holds one rank and names it."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_v100_window_fork_1223 as F  # noqa: E402

from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_pdconc as P  # noqa: E402
from flliper.srt import formhp_window_fork as fk  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

rigs, world, env, windows, card = F.rigs, F.world, F.env, F.windows, F.card
RANK = fk.WINDOW.rank_env


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (fk.ENV, fk.ARM_ENV, RANK, "FLLIPER_FORMHP_BRANCH_FIRST", "FLLIPER_FORMHP_PDCONC_PRIO"):
        monkeypatch.delenv(k, raising=False)
    fk.reset_for_tests()
    yield
    fk.reset_for_tests()


# -- the window ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("word,first", [("1", True), ("0", False), ("ab", True)])
def test_the_real_window_asks_for_the_stream_that_goes_first(card, rigs, monkeypatch, word, first):
    monkeypatch.setenv(RANK, word)
    asked, side, branch = [], F._Stream("side", card.log), F._Stream("side", card.log)
    monkeypatch.setattr(gw.FormhpGraphWindow, "_shared_stream", lambda self, h, first=False: (asked.append(first), self.__dict__.setdefault("_side", side), branch if first else side)[2])
    log = F._record(card, rigs, monkeypatch)
    assert asked and set(asked) == {first}
    for l in range(F.kit.L):                                                                               # the order of the kernels is the fork's, whoever goes first
        i, j = log.index(("put", l)), log.index(("collect", l))
        assert [x for x in log[i: j + 1] if x != ("mix", None)] == [("put", l), "side waits for main", "-> side", ("mix", l), "-> main", "main waits for side", ("collect", l)]
    assert fk.take_strays() == ""
    fk.note_replay(1)
    assert (fk.replay_arm(), fk.replay_rank()) == (1, int(first))


def test_the_shared_expert_alone_keeps_its_stream():
    """A window whose side is not a mixer's (Qwen's shared expert) never asks for the first place."""
    import inspect

    src = inspect.getsource(gw.FormhpGraphWindow._run_window)
    assert "first=beside and _fork.beside_first()" in src


# -- the stream --------------------------------------------------------------------------------------------------------------------------------
class _S:
    span = (0, -3)

    @classmethod
    def priority_range(cls):
        return cls.span

    def __init__(self, priority=0, name=""):
        self.priority, self.name = priority, name


@pytest.fixture
def ranks(monkeypatch):
    """The real ``_shared_stream`` and ``branch_stream`` over stand-ins; ``.now`` = the recorded chain."""
    from flliper.srt import formhp_devorder as D
    from flliper.srt.layers.attention import formhp_commit_graph as cg

    w = types.SimpleNamespace(now=_S(-2, "chain"))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(torch.cuda, "Stream", _S)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: w.now)
    monkeypatch.setattr(D, "own_stream", lambda dev, *, priority="default": _S(-3 if priority == "high" else 0, "first"))
    monkeypatch.setattr(cg, "private_capture_stream", lambda dev: _S(0, "own"))
    monkeypatch.setattr(P, "_BRANCH", {})
    w.h = types.SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))
    w.ask = lambda win, first: gw.FormhpGraphWindow._shared_stream(win, w.h, first=first)
    return w


def test_the_stream_of_a_mixers_side(ranks, monkeypatch):
    a, b = types.SimpleNamespace(), types.SimpleNamespace()
    first = ranks.ask(a, True)
    assert (first.name, first.priority) == ("first", -3) and ranks.ask(b, True) is first                      # one a card, for every window
    own = ranks.ask(a, False)
    assert (own.name, own.priority) == ("own", 0) and ranks.ask(a, False) is own and ranks.ask(b, False) is not own
    assert ranks.ask(a, True) is first and ranks.ask(a, False) is own                                         # the second set of graphs finds the window's own
    ranks.now = _S(0, "an eager pass")
    assert ranks.ask(a, True) is own
    ranks.now = _S(-2, "chain")
    monkeypatch.setenv("FLLIPER_FORMHP_BRANCH_FIRST", "0")
    assert ranks.ask(a, True) is own


# -- two ranks in one start -------------------------------------------------------------------------------------------------------------------
class _Runner(F._Runner):
    """The real runner methods; a recording notes the rank its windows got."""

    def capture_one_shape(self, bs, forward, stream_idx=None, label=None):
        self.shapes.append((bs, label, "fork" if fk.on() else "old", "mixer" if fk.beside_first() else "experts"))
        if fk.on():
            fk.note_forked(fk.beside_first())
            fk.guard(0, (1,), (1,) if bs not in self.strays else (2,))

    def replay(self, bs):
        label, arm = super().replay(bs)
        return label, arm, fk.replay_rank()


def test_both_ranks_are_recorded_and_the_arm_picks_one(monkeypatch):
    monkeypatch.setenv(RANK, "ab")
    r = _Runner()
    r.capture((8, 7))
    assert r.shapes == [(8, None, "fork", "mixer"), (8, fk.INLINE, "fork", "experts"), (7, None, "fork", "mixer"), (7, fk.INLINE, "fork", "experts")]
    assert r._fork_orders == {8: (1, 0), 7: (1, 0)} and fk.both()
    assert r.replay(8) == (None, 1, 1)
    monkeypatch.setenv(fk.ARM_ENV, "0")
    assert r.replay(8) == (fk.INLINE, 1, 0)                                                                # still a fork: only the ranks are the old ones
    monkeypatch.setenv(fk.ARM_ENV, "1")
    assert r.replay(7) == (None, 1, 1)
    line = fk.say(r._fork_orders)
    assert "both ranks in 7,8" in line and "the mixer first on the card, the second set the experts" in line and "SELFTEST OK" in line


def test_by_default_one_set_with_the_mixer_first(monkeypatch):
    r = _Runner()
    r.capture((8,))
    assert r.shapes == [(8, None, "fork", "mixer")] and r.replay(8) == (None, 1, 1) and "; the mixer first on the card (" in fk.say(r._fork_orders)
    monkeypatch.setenv(RANK, "0")
    fk.reset_for_tests()
    r = _Runner()
    r.capture((8,))
    assert r.shapes == [(8, None, "fork", "experts")] and r.replay(8) == (None, 1, 0) and "; the experts first on the card (" in fk.say(r._fork_orders)


def test_the_comparison_of_the_orders_goes_before_the_one_of_the_ranks(monkeypatch):
    monkeypatch.setenv(RANK, "ab")
    monkeypatch.setenv(fk.ENV, "ab")
    r = _Runner()
    r.capture((8,))
    assert [s[:3] for s in r.shapes] == [(8, None, "fork"), (8, fk.INLINE, "old")]
    monkeypatch.setenv(fk.ARM_ENV, "0")
    assert r.replay(8) == (fk.INLINE, 0, None)
    monkeypatch.setenv(fk.ENV, "0")
    assert not fk.both() and not fk.on()


def test_a_stray_in_the_first_set_leaves_no_second(monkeypatch):
    monkeypatch.setenv(RANK, "ab")
    r = _Runner(strays=(8,))
    r.capture((8, 7))
    assert r._fork_orders == {8: (0,)} and [s[2] for s in r.shapes] == ["fork", "old", "old"]


# -- the clock -------------------------------------------------------------------------------------------------------------------------------
def test_a_line_holds_one_rank_and_names_it():
    lines = []
    c = F._clock(lines, per_line=2)
    if c.hostsplit is None:
        pytest.skip("no host split on this build")
    c.hostsplit.layer_set, c.hostsplit.side = frozenset(range(3)), True
    c._h_h = torch.zeros((3, 4), dtype=torch.int64)
    for i, first in enumerate((1, 1, 1, 0, 0)):
        X, D, H = F._tables(fork=True, t0=1_000_000 * (i + 1))
        for h, t in ((c._h_x, X), (c._h_d, D), (c._h_h, H)):
            h.copy_(torch.tensor(t)[:, : h.shape[1]])
        c._pending_arm, c._pending_first, c._pending_round = 1, first, 16 * i
        c._ingest(5.0, None, fresh=True)
    assert [(f"mixer_first={f}" in x, f"samples={n}" in x, "fork=1" in x) for x, f, n in zip(lines, (1, 1, 0), (2, 1, 2))] == [(True, True, True)] * 3 and len(lines) == 3
    assert all("price_held=peer:no_turns_of_the_3080s,host:window_fork" in x and F._med(x)["beside_ms"] > 0 for x in lines)        # both ranks: windows that hold a mixer


def test_the_words_and_the_registry(monkeypatch):
    from flliper.srt.environ import envs

    for v, m in (("", "1"), ("1", "1"), ("0", "0"), ("off", "0"), ("ab", "ab"), ("AB", "ab"), ("x", "1")):
        monkeypatch.setenv(RANK, v)
        assert fk.WINDOW.rank_mode() == m, v
    assert fk.DRAFT.rank_mode() == "0" and not fk.DRAFT.beside_first() and envs.FLLIPER_FORMHP_BRANCH_FIRST.get() is True
