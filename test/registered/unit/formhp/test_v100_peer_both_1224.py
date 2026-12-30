"""v100-1224: a partner card's round recorded BOTH ways, its experts in one kernel start and in the chain before it, and picked between two rounds by the switch file: the comparison of a gain below 0.5 ms
in one running server. CPU; the capture on the fake CUDA graphs of test_formhp_ladder3080b_1110.

  * off by default: nothing is recorded twice, nothing is booked, no line changes;
  * the second recording is made inside the old way of BOTH kinds of card, the first one outside it, and only for the rows asked for;
  * the switch: the C++ loop gets the other recording for exactly those rows, once a change, before the round is handed over; the clock's line holds rounds of one recording only and names it;
  * the plan books what is recorded; the live switch is one the file may set."""
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_ladder3080b_1110 as LAD  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_pf2b_switches as sw  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as v100  # noqa: E402
from flliper.srt.layers.moe import formhp_window_one as w1  # noqa: E402

BOOT = "FLLIPER_FORMHP_PEER_BOTH_ROWS"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(BOOT, raising=False)
    monkeypatch.delenv(pg.ONE_START_ENV, raising=False)
    yield
    assert v100._ONE_ASIDE == [0] and not w1.State.aside


def _world(monkeypatch, rows, both):
    fake, ev, lines = LAD._capture_world(monkeypatch, rows)
    ways = []
    for r, p in fake.programs.items():
        p.run = (lambda f, n: lambda: (ways.append((n, w1.State.aside, v100._ONE_ASIDE[0])), f())[1])(p.run, r)
    fake.both_rows, fake.chain_graphs, fake.one_start_now = tuple(both), {}, True
    fake.clock = pg.PeerGraphClock.__new__(pg.PeerGraphClock)
    fake.clock._recs, fake.clock._sampling = [], False
    return fake, ways, lines


def test_the_rows_asked_for_and_nothing_by_default(monkeypatch):
    rows = tuple(range(1, 65))
    assert pg.peer_both_rows(rows) == ()
    monkeypatch.setenv(BOOT, "64, 8,99")
    assert pg.peer_both_rows(rows) == (8, 64), "a row count nobody records is not recorded twice either"
    assert pg.ONE_START_ENV in sw.NAMES


def test_the_plan_books_a_round_recorded_both_ways_twice(monkeypatch):
    sa = LAD._sa(8)
    n = fc.peer_ladder_rungs_for(sa)
    monkeypatch.setenv(BOOT, "8,64")
    assert n > 8 and fc.peer_ladder_rungs_for(sa) == n + 2


def test_the_second_recording_is_made_the_old_way(monkeypatch):
    rows = (1, 8, 16, 64)
    fake, ways, lines = _world(monkeypatch, rows, (8, 64))
    pg.FormhpPeerGraphRuntime.capture(fake)
    assert sorted(fake.graphs) == list(rows) and sorted(fake.chain_graphs) == [8, 64]
    first, second = ways[: 2 * len(rows)], ways[2 * len(rows):]
    assert [w[0] for w in second] == [64, 64, 8, 8], "the largest first, a warm-up and the recording each"
    assert all(not a and not b for _, a, b in first) and all(a and b == 1 for _, a, b in second), "the old way of a 3080 and of a V100"
    assert fake.clock.recording == "one" and lines[0][0][2] == 6, "the pool line counts what was recorded"


def test_without_the_boots_word_a_round_is_recorded_once(monkeypatch):
    fake, ways, lines = _world(monkeypatch, (1, 8), ())
    pg.FormhpPeerGraphRuntime.capture(fake)
    assert not fake.chain_graphs and len(ways) == 4 and fake.clock.recording == "" and lines[0][0][2] == 2
    fake.exchange, fake.loop = types.SimpleNamespace(rank=1), None
    monkeypatch.setenv(pg.ONE_START_ENV, "0")
    pg.FormhpPeerGraphRuntime._follow_one_start(fake)
    assert fake.one_start_now, "nothing to switch"


def test_the_switch_hands_the_loop_the_other_recording_between_two_rounds(monkeypatch):
    calls = []
    fake = types.SimpleNamespace(graphs={r: f"one{r}" for r in (1, 8, 64)}, chain_graphs={8: "chain8", 64: "chain64"}, arm_graphs={r: f"arm{r}" for r in (1, 8, 64)}, one_start_now=True,
                                 exchange=types.SimpleNamespace(rank=3), clock=pg.PeerGraphClock.__new__(pg.PeerGraphClock),
                                 loop=types.SimpleNamespace(driver=types.SimpleNamespace(exec_handles=lambda a, b: (a, b)), set_graph=lambda r, a, b: calls.append((r, a, b))))
    fake.clock._recs, fake.clock._sampling = [{"old": 1}], True
    fake._round_graph = lambda r: pg.FormhpPeerGraphRuntime._round_graph(fake, r)
    follow = lambda: pg.FormhpPeerGraphRuntime._follow_one_start(fake)                       # noqa: E731
    follow()
    assert calls == [] and fake._round_graph(8) == "one8"
    monkeypatch.setenv(pg.ONE_START_ENV, "0")
    follow(), follow()
    assert calls == [(8, "arm8", "chain8"), (64, "arm64", "chain64")], "once a change, the rows recorded both ways only"
    assert fake._round_graph(8) == "chain8" and fake._round_graph(1) == "one1"
    assert fake.clock.recording == "chain" and fake.clock._recs == [] and not fake.clock._sampling, "no line mixes the two"
    monkeypatch.setenv(pg.ONE_START_ENV, "1")
    follow()
    assert calls[2:] == [(8, "arm8", "one8"), (64, "arm64", "one64")] and fake.clock.recording == "one"


def test_the_round_is_followed_where_it_is_handed_over():
    """Both drivers ask the switch before a round starts, and replay through the one place that knows the pick."""
    import inspect

    cpp, py = inspect.getsource(pg.FormhpPeerGraphRuntime._run_cpp), inspect.getsource(pg.FormhpPeerGraphRuntime._launch)
    assert cpp.index("_follow_one_start()") < cpp.index("lp.submit(") and py.index("_follow_one_start()") < py.index(".replay()")
    assert "self.graphs[rows].replay()" not in py and py.count("self._round_graph(rows)") == py.count(".replay()") == 2


def test_a_v100_pass_recorded_aside_is_not_the_one_start():
    import torch

    wk = types.SimpleNamespace(T=8)
    me = types.SimpleNamespace(one=object(), one_rungs=frozenset({8}))
    h, ids, w = torch.zeros(8, v100.H, dtype=torch.bfloat16), torch.zeros(8, v100.K, dtype=torch.int32), torch.zeros(8, v100.K)
    takes = lambda: v100.V100Experts._one_takes(me, wk, h, ids, w)                           # noqa: E731
    assert takes()
    with v100.one_aside():
        assert not takes()
    assert takes()
