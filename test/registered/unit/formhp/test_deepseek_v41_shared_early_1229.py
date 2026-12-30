"""ds41-1229: a recorded round's shared expert starts in front of the block's router (``FLLIPER_DS41_SHARED_EARLY``, deepseek_v41_server._begin, FormhpGraphWindow.begin).

On the CPU, with the model's own ``moe`` / ``_begin`` / ``_mixture`` around the REAL window program, its peers and its CPU door (the rig of test_formhp_worker_forward_wp11). The two kernels of the router run on a card only;
their stand-ins hand out the rig's routes.

  * a round in the new order = the round in the old one, bit for bit, and both are the sum of all experts and the shared one;
  * on a card (stand-ins for the streams): the side stream waits for the rows, the shared expert runs there, the router and the request follow on the main stream without a wait, and the main stream meets the side
    stream where it met it before; the router goes first on the card;
  * who does not start early: a round nobody records, the switch, a card without the side stream, a prompt's many rows, the drafter's blocks;
  * the guard sees a launch that strays to the main stream;
  * the clocks read a shared expert that was through before the request was out, and still refuse another replay's stamp."""
from __future__ import annotations

import contextlib
import functools
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
import formhp_wp11_kit as kit  # noqa: E402
import test_v100_wavefront_ml5_1221 as WF  # noqa: E402

from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_window_fork as fk  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.layers.moe import formhp_hostsplit as hs  # noqa: E402
from flliper.srt.models import deepseek_v41_dspark as DS  # noqa: E402
from flliper.srt.models import deepseek_v41_server as S  # noqa: E402
from flliper.srt.models import deepseek_v41_step as step  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="stage-a-test-cpu")

rigs = WF.rigs
T = 3


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")


class _World:
    """One rig, its recorded program, and the blocks' ``moe`` with the server's two methods behind it."""

    def __init__(self, rigs, monkeypatch, capturing=True):
        self.log, self.now, self.asked, self.nodes = [], [None], [], {"main": 0, "side": 0}
        self.main, self.side = _Stream("main", self.log), _Stream("side", self.log)
        self.now[0] = self.main
        rig = self.rig = rigs()
        state = gw.GraphState("cpu")
        be = gw.ReferenceGraphBackend(rig.host.exchange, rig.host.cpu_tier, state, deadline_s=60.0)
        put, collect = be.put_request, be.collect_peers
        be.put_request = lambda layer, *a: (self.log.append(("put", layer)), put(layer, *a))[1]
        be.collect_peers = lambda layer, *a: (self.log.append(("collect", layer)), collect(layer, *a))[1]
        self.graph = gw.FormhpGraphRuntime(rig.host, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: capturing)
        monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: rig.host)
        self.round, self.layer = 0, 0

        def score(x, w):
            self.log.append("score")
            return x

        def route(s, bias, k, scale):
            self.log.append("route")
            return kit.make_route(self.round, self.layer, int(s.shape[0]))

        monkeypatch.setattr(step.K, "score", score), monkeypatch.setattr(step.K, "route", route)
        monkeypatch.setattr(step.D, "small", lambda x: 0 < int(x.shape[0]) <= 16)
        host = types.SimpleNamespace(_experts=self._own)
        self.begin, self.mixture = functools.partial(S.DeepseekV41ForCausalLM._begin, host), functools.partial(S.DeepseekV41ForCausalLM._mixture, host)
        self.t = types.SimpleNamespace(cfg=types.SimpleNamespace(route_scale=1.0), get=lambda n: None, raw=lambda n: None, gated=self._shared)

    def _own(self, l, x, ids, w):
        return fw.formhp_host_routed(l, x.to(torch.bfloat16).contiguous(), ids, w.to(torch.float32)).float()

    def _shared(self, p, x):
        self.log.append(("shared", self.now[0].name))
        return x.float() * 0.25 + 1.0

    def streams(self, monkeypatch, side=True):
        @contextlib.contextmanager
        def on(stream):
            old, self.now[0] = self.now[0], stream
            try:
                yield
            finally:
                self.now[0] = old

        monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: self.now[0])
        monkeypatch.setattr(torch.cuda, "stream", on)
        monkeypatch.setattr(gw.FormhpGraphWindow, "_shared_stream", lambda w, h, first=False: (self.asked.append(first), self.side if side else None)[1])
        monkeypatch.setattr(gw, "_capturing", lambda: True)
        monkeypatch.setattr(fk, "tail", lambda stream: (self.nodes[stream.name],))
        return self

    def rows(self, l, n=T):
        return kit.make_h(self.round, l, n)

    def play(self, begin=True, n=T):
        """One round over all blocks; -> what every block's experts write."""
        self.graph.before_replay()
        out = []
        for self.layer in range(kit.L):
            x = self.rows(self.layer, n).float()
            out.append(step.moe(self.t, f"layers.{self.layer}.ffn.", x, x, kit.K, lambda *a: self.mixture(self.layer, *a), self.begin if begin else None))
        self.graph.after_replay()
        assert not self.rig.errors
        return out


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(fk.ENV, raising=False), monkeypatch.delenv(fk.WINDOW.rank_env, raising=False)
    monkeypatch.setattr(S, "SHARED_EARLY", True)
    fk.reset_for_tests()
    yield
    fk.reset_for_tests()


def test_the_new_order_computes_what_the_old_one_did(rigs, monkeypatch):
    got = {}
    for early in (True, False):
        with monkeypatch.context() as m:
            m.setattr(S, "SHARED_EARLY", early)
            w = _World(rigs, m).streams(m)
            got[early] = w.play()
    for l in range(kit.L):
        assert torch.equal(got[True][l], got[False][l])
        x = kit.make_h(0, l, T)
        ids, wts = kit.make_route(0, l, T)
        whole = kit.dense_reference(w.rig.W, l, x, ids, wts, with_shared=False) + x.float() * 0.25 + 1.0
        assert torch.allclose(got[True][l], whole, atol=1e-2 * float(whole.abs().max())) and float(whole.abs().max()) > 1.0


def test_the_shared_expert_runs_beside_the_router_and_the_request(rigs, monkeypatch):
    w = _World(rigs, monkeypatch).streams(monkeypatch)
    w.play()
    for l in range(kit.L):
        i, j = w.log.index(("put", l)), w.log.index(("collect", l))
        assert w.log[i - 4: j + 1] == ["side waits for main", ("shared", "side"), "score", "route", ("put", l), "main waits for side", ("collect", l)]
    assert w.asked == [False] * kit.L                                        # the window's own side stream, asked for once a block: the router goes first on the card
    assert fk.forked() == kit.L and fk.take_strays() == ""


def test_the_old_order_is_there_with_the_switch(rigs, monkeypatch):
    monkeypatch.setattr(S, "SHARED_EARLY", False)
    w = _World(rigs, monkeypatch).streams(monkeypatch)
    w.play()
    i, j = w.log.index(("put", 1)), w.log.index(("collect", 1))
    assert w.log[i - 2: j + 1] == ["score", "route", ("put", 1), "side waits for main", ("shared", "side"), "main waits for side", ("collect", 1)]
    assert w.asked == [fk.beside_first()] * kit.L


def test_the_second_set_of_a_start_that_compares_has_the_old_order(rigs, monkeypatch):
    """What is recorded in the second scope of the window's fork; the round behind it is the early one again."""
    w = _World(rigs, monkeypatch).streams(monkeypatch)
    fk.compare_launches()
    with fk.second_scope():
        w.play()
    i = w.log.index(("put", 1))
    assert w.log[i - 2: i + 3] == ["score", "route", ("put", 1), "side waits for main", ("shared", "side")]
    w.log.clear()
    w.play()
    i = w.log.index(("put", 1))
    assert w.log[i - 4: i + 1] == ["side waits for main", ("shared", "side"), "score", "route", ("put", 1)]


@pytest.mark.parametrize("early", [True, False])
def test_the_two_parts_go_on_as_they_are_to_who_writes_them(rigs, monkeypatch, early):
    """With deepseek_v41_round_turn's launch: the routed experts' rows and the shared expert's, whose sum is what the block wrote before; the rows in bf16 are not made again."""
    from flliper.srt.models.deepseek_v41_round_turn import Owed

    monkeypatch.setattr(S, "SHARED_EARLY", early)
    w = _World(rigs, monkeypatch).streams(monkeypatch)
    whole, mixture, sent = w.play(), w.mixture, []
    real = fw.formhp_host_routed
    monkeypatch.setattr(fw, "formhp_host_routed", lambda l, x, *a, **kw: (sent.append(x), real(l, x, *a, **kw))[1])
    w.mixture = lambda l, x, *a: mixture(l, x, *a, owe=Owed, xb=xbs.setdefault(l, x.to(torch.bfloat16)))
    xbs = {}
    w.round = 0
    parts = w.play()
    assert all(isinstance(p, Owed) and p.y.dtype == torch.bfloat16 and torch.equal(p.paid(), q) for p, q in zip(parts, whole))
    assert [x.data_ptr() for x in sent] == [xbs[l].data_ptr() for l in range(kit.L)]


def test_who_does_not_start_early(rigs, monkeypatch):
    like = torch.zeros(T, kit.H)
    with monkeypatch.context() as m:                                         # a round nobody records: the block in a row, on one stream
        w = _World(rigs, m, capturing=False).streams(m)
        assert w.begin(like, lambda: pytest.fail("launched")) is None
        w.play()
        assert w.log[:4] == ["score", "route", ("put", 0), ("collect", 0)] and ("shared", "main") in w.log and ("shared", "side") not in w.log
    with monkeypatch.context() as m:                                         # a card without the side stream: the window's own order
        w = _World(rigs, m).streams(m, side=False)
        assert w.begin(like, lambda: pytest.fail("launched")) is None
        w.play()
        assert w.log[:5] == ["score", "route", ("put", 0), ("shared", "main"), ("collect", 0)]
    with monkeypatch.context() as m:                                         # not the Form B host
        w = _World(rigs, m).streams(m)
        m.setattr(fw, "get_formhp_host_runtime", lambda: None)
        assert w.begin(like, lambda: pytest.fail("launched")) is None


def test_a_prompts_rows_and_the_drafters_blocks_keep_their_order(monkeypatch):
    log, x = [], torch.randn(20, 6)
    gate = torch.randn(9, 6)
    t = types.SimpleNamespace(cfg=types.SimpleNamespace(route_scale=1.0), get=lambda n: gate if n.endswith("weight") else torch.zeros(9), raw=lambda n: gate, gated=lambda p, y: (log.append("shared"), y)[1])
    step.moe(t, "layers.0.ffn.", x, x, 2, lambda x, ids, w, shared: (log.append("experts"), shared())[1], lambda *a: pytest.fail("a prompt's rows"))
    assert log == ["experts", "shared"]
    import inspect

    calls = [z for z in inspect.getsource(DS).splitlines() if "moe(t, f\"mtp." in z]
    assert calls and all("begin" not in z for z in calls)                    # (its experts are the card's own; no window, nobody waits for its router)


def test_a_launch_that_strays_to_the_main_stream_is_seen(rigs, monkeypatch):
    w = _World(rigs, monkeypatch).streams(monkeypatch)
    shared = w.t.gated

    def straying(p, x):
        if p.startswith("layers.2."):
            w.nodes["main"] += 1
        return shared(p, x)

    w.t.gated = straying
    w.play()
    assert fk.take_strays() == "a kernel of the mixer's part went to the main stream in 1 window(s): window 2"


def _stamps(side, request=1_000_000_000, own=1_000_090_000, end=1_000_120_000):
    x, d, h = [0] * 8, [0] * 8, [0] * hs.SLOTS
    x[1], d[1], x[2] = request - 5_000, request, end
    h[hs.SHARED_END], h[hs.MARLIN_END], h[hs.ADD_END] = side, own, own + 1_000
    return [x], [d], [h]


@pytest.mark.parametrize("side,beside,overlap", [(999_985_000, 0.0, 0.0), (1_000_000_000, 0.0, 0.0), (1_000_040_000, 40_000.0, 40_000.0)], ids=["before the request", "with it", "behind it"])
def test_the_clocks_read_a_shared_expert_that_began_early(side, beside, overlap):
    x, d, h = _stamps(side)
    assert fk.window_terms(x, d, h, [0], 1, False) == {"beside": beside, "own": 90_000.0, "overlap": overlap}
    got = hs.hostsplit_from_trace(x, d, h, 1, [0], 120_000.0, side=True)
    assert got["shared"] == pytest.approx(beside) and got["marlin"] == pytest.approx(90_000.0)


def test_the_clocks_still_refuse_another_replays_stamp():
    for back in (fk.BEGUN_NS + 1, 5_000_000):                                 # (5 ms: no round of all blocks is shorter)
        x, d, h = _stamps(1_000_000_000 - back)
        assert fk.window_terms(x, d, h, [0], 1, False) is None and hs.hostsplit_from_trace(x, d, h, 1, [0], 120_000.0, side=True) is None
    x, d, h = _stamps(0)
    assert hs.hostsplit_from_trace(x, d, h, 1, [0], 120_000.0, side=True) is None
