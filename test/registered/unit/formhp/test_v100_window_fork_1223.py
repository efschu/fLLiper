"""nemochonk-1223 (v100): a recorded decode round runs a block's experts beside its mixer (formhp_window_fork).

On the CPU, with the REAL Mistral blocks on the runtime's pools (GDP mixers, sparse MQA, K/V plain and in host RAM) and the REAL window program with its peers and
its CPU door (the rigs of test_v100_wavefront_ml5_1221 and test_formhp_graph_window_v1025):

  * a verify round in the new order = the same round in the old order: every hidden row, every state, every K/V row, bit for bit (the same kernels on the same inputs; the
    rig's experts are exact) -- one session, two sessions, a plain decode round;
  * what goes out first: request, then the mixer, then the collect; one request a window, all windows in order; a prefill pass, an eager window and the switch keep the old order;
  * on a card (stand-ins for the streams): the side stream waits for the request, the main stream waits for the side stream before it collects;
  * the guard: a node that the mixer's part leaves on the main stream is a stray; the runner records the width again in the old order and the boot's tally names it;
  * both orders in one boot: two graphs a width, the switch file's name picks one a round;
  * the clocks: marks from the copied stamps, mixer / experts / overlap of a round, one line an order;
  * the prices: a 3080's from its own clock over the board, the 5090's held in a forked round -- its sums and its slope stay (the swap's threshold reads them);
  * the switches: the orders are the boot's, the arm is the switch file's."""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
import formhp_wp11_kit as kit  # noqa: E402
import test_formhp_tiercost_s35_1106 as TC  # noqa: E402
import test_v100_wavefront_ml5_1221 as WF  # noqa: E402

from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_graphclock as gc_  # noqa: E402
from flliper.srt import formhp_peer_turn as pt  # noqa: E402
from flliper.srt import formhp_selftest_report as rep  # noqa: E402
from flliper.srt import formhp_window_fork as fk  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="stage-a-test-cpu")

rigs, world, env = WF.rigs, WF.world, WF.env
W = 4


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(fk.ENV, raising=False)
    monkeypatch.delenv(fk.ARM_ENV, raising=False)
    monkeypatch.delenv(fk.WINDOW.rank_env, raising=False)
    fk.reset_for_tests()
    yield
    fk.reset_for_tests()


@pytest.fixture
def windows(env, monkeypatch):
    """``env`` with the window's rows made exact as there, and the work beside the window handed on; ``env.log`` = what ran in which order."""
    env.log = []

    def exact_window(self, latent, ids, w, beside=None):
        lat = torch.clamp(torch.round(latent.float()[:, :kit.H] * 2.0), -3, 3).to(kit.DT).contiguous()
        out = fw.formhp_host_routed(self.formb_ordinal, lat, ids, torch.round(w.float() * 8.0) / 8.0, route_rows=fw.window_route_rows(), beside=beside).float()
        return torch.cat([out, torch.zeros(out.shape[0], int(latent.shape[1]) - kit.H)], dim=1)

    monkeypatch.setattr(M.LatentShortcutMoE, "routed_formb", exact_window)
    mix = M.MistralLarge5Block._pool_mix

    def logged(self, *a, **kw):
        env.log.append(("mix", getattr(getattr(self, "moe", None), "formb_ordinal", None)))
        return mix(self, *a, **kw)

    monkeypatch.setattr(M.MistralLarge5Block, "_pool_mix", logged)
    return env


def _graph(e, rig, *, capturing=True):
    """The recorded program on the rig's host; ``capturing`` = the state in which the program is recorded (its kernels run, as at a replay)."""
    rt = rig.host
    state = gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state, deadline_s=60.0)
    put, collect = be.put_request, be.collect_peers
    be.put_request = lambda layer, *a: (e.log.append(("put", layer)), put(layer, *a))[1]
    be.collect_peers = lambda layer, *a: (e.log.append(("collect", layer)), collect(layer, *a))[1]
    return gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: capturing)


def _round(e, graph, mode, reqs, starts, lens, spec_w=0):
    """One decode round of the pool body (ML5T's pass, through ``pool_body``), framed as a replay is."""
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    ids = torch.cat([e.tokens[a: a + n] for a, n in zip(starts, lens)])
    fb = ForwardBatch(forward_mode=getattr(ForwardMode, mode), batch_size=len(reqs), input_ids=ids, req_pool_indices=torch.tensor(reqs),
                      seq_lens=torch.tensor([a + n for a, n in zip(starts, lens)]),
                      out_cache_loc=torch.cat([e.r2t.req_to_token[r, a: a + n].to(torch.int64) for r, a, n in zip(reqs, starts, lens)]), seq_lens_sum=sum(lens))
    fb.positions = torch.cat([a + torch.arange(n) for a, n in zip(starts, lens)])
    if spec_w:
        fb.spec_info = types.SimpleNamespace(draft_token_num=spec_w, retrieve_next_token=None, retrieve_next_sibling=None)
    e.backend.init_forward_metadata(fb)
    if graph is not None:
        graph.before_replay()
    with forward_context(ForwardContext(attn_backend=e.backend)):
        out = e.model.pool_body(fb.input_ids, fb.positions, fb, None)
    if graph is not None:
        graph.after_replay()
    return out


def _everything(e, reqs, n):
    c = e.r2t.mamba_pool.mamba_cache
    return [t for r in reqs for t in WF._state(e, r, n)] + [c.intermediate_ssm.clone(), c.intermediate_conv_window[0].clone()]


def _prefilled(e, rigs, reqs, n, monkeypatch):
    for r in reqs:
        rig = rigs()
        WF._chunks(e, rig, r, n, [], monkeypatch)


CASES = [("TARGET_VERIFY", [1], [20], [W], W), ("TARGET_VERIFY", [1, 2], [20, 20], [2, 2], 2), ("DECODE", [1, 2, 3], [20, 20, 20], [1, 1, 1], 0)]


@pytest.mark.parametrize("mode,reqs,starts,lens,spec_w", CASES, ids=["one session", "two sessions", "decode"])
def test_a_forked_round_is_the_round_in_the_old_order(windows, rigs, monkeypatch, mode, reqs, starts, lens, spec_w):
    e, got = windows, {}
    for order in ("0", "1"):
        _prefilled(e, rigs, reqs, 20, monkeypatch)
        rig = rigs()
        e.cur[0] = rig.host
        graph = _graph(e, rig)
        monkeypatch.setenv(fk.ENV, order)
        e.log.clear()
        out = _round(e, graph, mode, reqs, starts, lens, spec_w)
        got[order] = ([out.clone()] + _everything(e, reqs, 20 + max(lens)), list(e.log))
        assert not rig.errors
    assert all(torch.equal(a, b) for a, b in zip(got["0"][0], got["1"][0])) and len(got["0"][0]) == len(got["1"][0]) > 5
    windows_of = {o: [x for x in log if x[1] is not None] for o, (_t, log) in got.items()}
    assert windows_of["0"] == [(what, l) for l in range(kit.L) for what in ("mix", "put", "collect")]
    assert windows_of["1"] == [(what, l) for l in range(kit.L) for what in ("put", "mix", "collect")]     # one open request, the windows in order
    assert fk.forked() == kit.L


def test_prefill_eager_windows_and_the_switch_keep_the_old_order(windows, rigs, monkeypatch):
    e = windows
    _prefilled(e, rigs, [1], 20, monkeypatch)
    assert fk.forked() == 0 and fk.on()                                                                 # a prefill pass, sequential
    rig = rigs()
    e.cur[0] = rig.host
    WF._body(e, 2, 0, 40)                                                                               # and as a wavefront
    assert fk.forked() == 0
    rig = rigs()
    e.cur[0] = rig.host
    graph = _graph(e, rig, capturing=False)
    e.log.clear()
    _round(e, None, "TARGET_VERIFY", [1], [20], [W], W)                                                 # an eager round of the program: no recording
    assert fk.forked() == 0 and [x for x in e.log if x[1] is not None][:3] == [("mix", 0), ("put", 0), ("collect", 0)]
    assert not graph.forks(W) and rig.host.round_no == 1
    graph.dry_depth = 1
    assert graph.forks(W) and not graph.forks(0) and not graph.forks(graph.max_rows + 1)                 # the warm-up forks as the recording does
    monkeypatch.setenv(fk.ENV, "0")
    assert not graph.forks(W) and not fw.host_window_forks(W)
    monkeypatch.delenv(fk.ENV)
    with fk.inline_scope():
        assert not graph.forks(W)
    assert graph.forks(W)
    fk.off("test")
    assert not graph.forks(W) and not fk.both()


def test_a_prefill_graph_and_a_wavefront_range_never_fork_even_while_something_is_recorded(windows, rigs, monkeypatch):
    rig = rigs()
    windows.cur[0] = rig.host
    _graph(windows, rig)
    assert fw.host_window_forks(W)
    with monkeypatch.context() as m:
        m.setattr(fw._pf, "active", lambda: True)
        assert not fw.host_window_forks(W)
    with monkeypatch.context() as m:
        m.setattr(fw._pfo, "current", lambda: (object(), 0))
        assert not fw.host_window_forks(W)
    windows.cur[0] = None                                                                               # not the Form B host
    assert not fw.host_window_forks(W)


def test_work_beside_a_window_that_is_not_recorded_is_refused(windows, rigs):
    rig = rigs()
    windows.cur[0] = rig.host
    _graph(windows, rig, capturing=False)
    with pytest.raises(fw.FormhpForwardError, match="not a recorded decode window"):
        fw.formhp_host_routed(0, torch.zeros(2, kit.H), torch.zeros(2, kit.K, dtype=torch.int64), torch.zeros(2, kit.K), beside=lambda: None)


# -- the streams and the guard -----------------------------------------------------------------------------------------------------------------------------
class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")


@pytest.fixture
def card(windows, monkeypatch):
    """Stand-ins for the card's two streams around the window program: which one is current, who waits for whom."""
    e = windows
    main, side = _Stream("main", e.log), _Stream("side", e.log)
    now = [main]

    @contextlib.contextmanager
    def on(stream):
        old, now[0] = now[0], stream
        e.log.append(f"-> {stream.name}")
        try:
            yield
        finally:
            now[0] = old
            e.log.append(f"-> {old.name}")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: now[0])
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(gw.FormhpGraphWindow, "_shared_stream", lambda self, h, first=False: side)
    monkeypatch.setattr(gw, "_capturing", lambda: True)
    nodes = {"main": 0}
    monkeypatch.setattr(fk, "tail", lambda stream: (nodes[stream.name],))
    e.now, e.nodes = now, nodes
    return e


def _record(e, rigs, monkeypatch):
    _prefilled(e, rigs, [1], 20, monkeypatch)
    rig = rigs()
    e.cur[0] = rig.host
    graph = _graph(e, rig)
    e.log.clear()
    _round(e, graph, "TARGET_VERIFY", [1], [20], [W], W)
    assert not rig.errors
    return e.log


def test_the_side_stream_runs_between_the_request_and_the_collect(card, rigs, monkeypatch):
    log = _record(card, rigs, monkeypatch)
    for l in range(kit.L):
        i, j = log.index(("put", l)), log.index(("collect", l))
        assert [x for x in log[i: j + 1] if x != ("mix", None)] == [("put", l), "side waits for main", "-> side", ("mix", l), "-> main", "main waits for side", ("collect", l)]
    assert fk.take_strays() == ""


def test_a_node_the_mixer_leaves_on_the_main_stream_is_a_stray(card, rigs, monkeypatch):
    mix = M.MistralLarge5Block._pool_mix

    def straying(self, *a, **kw):
        if getattr(getattr(self, "moe", None), "formb_ordinal", None) == 2:
            card.nodes["main"] += 1                                                                    # a library with a stream handle of its own
        return mix(self, *a, **kw)

    monkeypatch.setattr(M.MistralLarge5Block, "_pool_mix", straying)
    _record(card, rigs, monkeypatch)
    assert fk.forked() == kit.L and fk.take_strays() == "a kernel of the mixer's part went to the main stream in 1 window(s): window 2"
    assert fk.forked() == 0 and fk.take_strays() == ""


def test_tail_reads_the_recordings_last_nodes_and_is_blind_aloud(monkeypatch, caplog):
    states = types.SimpleNamespace(cudaStreamCaptureStatusActive=1)
    answer = [(0, 1, 77, 5, [9, 4], [], 2)]
    rt = types.SimpleNamespace(cudaStreamGetCaptureInfo=lambda h: answer[0], cudaStreamCaptureStatus=states)
    monkeypatch.setitem(sys.modules, "cuda", types.SimpleNamespace(bindings=types.SimpleNamespace(runtime=rt)))
    monkeypatch.setitem(sys.modules, "cuda.bindings", types.SimpleNamespace(runtime=rt))
    s = types.SimpleNamespace(cuda_stream=123)
    assert fk.tail(s) == (4, 9)
    answer[0] = (0, 0, 0, 0, None, None, 0)                                                             # not recording
    assert fk.tail(s) is None
    monkeypatch.setitem(sys.modules, "cuda.bindings", types.SimpleNamespace())
    with caplog.at_level(logging.WARNING):
        assert fk.tail(s) is None and fk.tail(s) is None
    assert sum("guard blind" in r.message for r in caplog.records) == 1
    fk.guard(0, None, (1,))                                                                             # a blind reading accuses nobody
    assert fk.take_strays() == "" and "UNCHECKED (guard blind)" in fk.say({8: (1,)})


# -- the runner --------------------------------------------------------------------------------------------------------------------------------------------
class _Runner:
    """What the decode runner's fork methods use of it; ``shapes`` = the recordings in order."""

    num_tokens_per_bs, ragged_verify_mode, _fork_orders = W, False, None
    _capture_fork_orders, _pick_fork_order = DecodeCudaGraphRunner._capture_fork_orders, DecodeCudaGraphRunner._pick_fork_order
    _make_graph_key, _capture_graph_size = DecodeCudaGraphRunner._make_graph_key, DecodeCudaGraphRunner._capture_graph_size

    def __init__(self, strays=()):
        self.shapes, self.strays = [], set(strays)

    def capture_one_shape(self, bs, forward, stream_idx=None, label=None):
        order = "fork" if fk.on() else "old"
        self.shapes.append((bs, label, order))
        if order == "fork":
            fk.note_forked()
            fk.guard(0, (1,), (1,) if bs not in self.strays else (2,))

    def capture(self, widths):
        for bs in widths:
            fk.take_strays()
            self.capture_one_shape(bs, None)
            self._capture_fork_orders(bs, None, None, None)

    def replay(self, bs):
        self._replay_graph_key = self._make_graph_key(bs)
        self._pick_fork_order()
        return self._replay_graph_key.variant_label, fk.replay_arm()


def test_one_order_a_width_by_default_and_both_when_asked(monkeypatch):
    r = _Runner()
    r.capture((8, 7))
    assert r.shapes == [(8, None, "fork"), (7, None, "fork")] and r._fork_orders == {8: (1,), 7: (1,)}
    monkeypatch.setenv(fk.ARM_ENV, "0")
    assert r.replay(8) == (None, 1)                                                                     # nothing else was recorded: the switch file has no second order
    monkeypatch.setenv(fk.ENV, "ab")
    r = _Runner()
    r.capture((8, 7))
    assert r.shapes == [(8, None, "fork"), (8, fk.INLINE, "old"), (7, None, "fork"), (7, fk.INLINE, "old")] and r._fork_orders == {8: (1, 0), 7: (1, 0)}
    assert r.replay(7) == (fk.INLINE, 0)
    monkeypatch.delenv(fk.ARM_ENV)
    assert r.replay(7) == (None, 1)
    line = fk.say(r._fork_orders)
    assert line.startswith("ML5-WINDOW-FORK SELFTEST OK") and "recorded widths 7,8, both orders in 7,8, the old order alone in -" in line


def test_a_stray_records_the_width_again_and_the_tally_names_it(monkeypatch):
    tally = rep.SelfTestTally()
    monkeypatch.setenv(fk.ENV, "ab")
    logging.getLogger("flliper").addHandler(tally)
    try:
        r = _Runner(strays=(7,))
        r.capture((8, 7, 6))
        line = fk.say(r._fork_orders)
    finally:
        logging.getLogger("flliper").removeHandler(tally)
    assert r.shapes == [(8, None, "fork"), (8, fk.INLINE, "old"), (7, None, "fork"), (7, None, "old"), (6, None, "old")]
    assert r._fork_orders == {8: (1, 0), 7: (0,)} and "SELFTEST OFF" in line and "the old order alone in 7" in line
    assert r.replay(8) == (None, 1) and r.replay(7) == (None, 0)
    assert {k[0] for k in tally.off} == {"ML5-WINDOW-FORK"}


class _RungRunner(_Runner):
    """A model with context rungs (DeepSeek-V4.1): ``graphs`` = {label: (what the last recording under it holds, the rung the model stood at)}, ``strays`` = rungs."""

    num_tokens_per_bs = 1
    _capture_model_rungs = DecodeCudaGraphRunner._capture_model_rungs

    def __init__(self, strays=()):
        super().__init__(strays)
        self.graphs, self.behind, self.at = {}, [], None
        self.model_runner = types.SimpleNamespace(model=self)

    @contextlib.contextmanager
    def decode_graph_rung(self, rung):
        old, self.at = self.at, rung
        try:
            yield
        finally:
            self.at = old

    def decode_graphs_captured(self):
        self.behind.append(dict(self.graphs))

    def capture_one_shape(self, bs, forward, stream_idx=None, label=None):
        order = "fork" if fk.on() else "old"
        stray = order == "fork" and self.at in self.strays
        self.shapes.append((label, order))
        self.graphs[label] = ("stray" if stray else order, self.at)
        if order == "fork":
            fk.note_forked()
            fk.guard(0, (1,), (2,) if stray else (1,))

    def capture(self, rungs):
        fk.take_strays()
        self._capture_model_rungs(1, None, None, tuple(rungs))

    def replay(self, rung):
        """(what the round's recording holds, the rung it was made at), the order the clocks are told."""
        self._replay_graph_key = self._make_graph_key(1, None, f"ctx{rung}")
        self._pick_fork_order()
        return self.graphs[self._replay_graph_key.variant_label], fk.replay_arm()


@pytest.mark.parametrize("stray,played", [
    (96, {96: ("old", 0), 48: ("old", 0), 32: ("old", 0)}),
    (48, {96: ("fork", 1), 48: ("old", 0), 32: ("old", 0)}),
    (32, {96: ("fork", 1), 48: ("fork", 1), 32: ("old", 0)}),
    (None, {96: ("fork", 1), 48: ("fork", 1), 32: ("fork", 1)})])
def test_a_stray_in_a_context_rung_is_never_replayed(stray, played):
    """The rung is recorded again under the label its rounds ask for, at its own width, before the model records what follows its rounds; the wider ones stay, the narrower ones never fork."""
    r = _RungRunner(strays=(stray,))
    r.capture((32, 96, 48))
    for rung in (32, 96, 48, 96, 32):
        order, arm = played[rung]
        assert r.replay(rung) == ((order, rung), arm)
    assert r.behind == [r.graphs] and set(r.graphs) == {"ctx32", "ctx48", "ctx96"}
    line = fk.say(r._fork_orders)
    if stray is None:
        assert "SELFTEST OK" in line and len(r.shapes) == 3 and "recorded widths ctx32,ctx48,ctx96" in line
    else:
        old = ",".join(sorted(f"ctx{k}" for k, v in played.items() if v[0] == "old"))
        assert "SELFTEST OFF" in line and f"the old order alone in {old};" in line and [s[0] for s in r.shapes].count(f"ctx{stray}") == 2 and len(r.shapes) == 4


def test_both_orders_of_every_context_rung(monkeypatch):
    """``ab``: the second order of a rung has a label of its own, at the same width; the switch file's arm picks between the two of the rung that is asked for."""
    monkeypatch.setenv(fk.ENV, "ab")
    r = _RungRunner(strays=(32,))
    r.capture((32, 96, 48))
    for arm, order in ((None, "fork"), ("0", "old")):
        if arm is not None:
            monkeypatch.setenv(fk.ARM_ENV, arm)
        for rung in (48, 96):
            assert r.replay(rung) == ((order, rung), int(order == "fork"))
        assert r.replay(32) == (("old", 32), 0)                    # (its fork had a stray: one recording)
    assert r._fork_orders == {"ctx96": (1, 0), "ctx48": (1, 0), "ctx32": (0,)}


def test_another_runner_is_left_alone():
    r = _Runner()
    r.capture_one_shape = lambda *a, **kw: r.shapes.append(a[0])                                         # the draft's: no window forks in it
    r.capture((8,))
    assert r.shapes == [8] and r._fork_orders is None and r.replay(8) == (None, None)


# -- the clocks --------------------------------------------------------------------------------------------------------------------------------------------
def _tables(L=3, *, fork=True, waited=(1,), t0=1_000_000):
    """The three stamp tables of one round, ns: put 4 us; the mixer's part 80 us, the experts 60 us (window 2: 40 / 90), collect 5 us or 30 us where this card waited."""
    X, D, H, t = [], [], [], t0
    for l in range(L):
        s = t + 4000
        beside, own = (40_000, 90_000) if l == 2 else (80_000, 60_000)
        join = s + (max(beside, own) if fork else own)
        enter = join + 2000
        seen = enter + (25_000 if l in waited else 500)
        ok = seen + 300
        X.append([t, s - 1000, enter, ok, ok + 700, seen, seen - 200, 1])
        D.append([s - 900, s, ok + 800, ok + 900, ok + 1200, 0, 0, 0])
        H.append([s + beside if fork else s + 100, s + own, join + 1500, 0])
        t = ok + 1200 + 30_000
    return X, D, H


def test_mixer_experts_and_their_overlap_of_a_round():
    X, D, H = _tables()
    got = fk.window_terms(X, D, H, (0, 1, 2), 3, False)
    assert got == {"beside": 200_000.0, "own": 210_000.0, "overlap": 160_000.0}
    assert fk.window_terms(X, D, H, (0, 2), 3, False) == {"beside": 180_000.0, "own": 225_000.0, "overlap": 150_000.0}      # two of three windows stamped: scaled
    H[1][0] = 0
    assert fk.window_terms(X, D, H, (0, 1, 2), 3, False) is None and fk.window_terms(X, D, H, (), 3, False) is None         # a torn sample, nothing stamped
    line = fk.line_part([{"arm": 1, "beside": {"beside": 2.5e6, "own": 2.0e6, "overlap": 1.75e6}}])
    assert line == "fork=1 mixer_first=- beside_ms=2.50/2.50 own_ms=2.00/2.00 overlap_ms=1.75/1.75" and "(" not in line                   # the line's reader stops at a bracket
    assert fk.line_part([{"arm": 0}]) == "fork=0 mixer_first=- beside_ms=- own_ms=- overlap_ms=-" and fk.line_part([{"arm": None}]).startswith("fork=- ")


class _Turns:
    def __init__(self, rounds, line=None):
        self.rounds, self.line, self.noted = rounds, line, []

    def get(self, rno):
        return self.rounds.get(rno)

    def note_line(self, ns):
        self.noted += ns

    def line_ns(self):
        return self.line


def _sample(fork, rno, waited=()):
    return {"fork": fork, "arm": fork, "rno": rno, "host_tier": 2.0e6, "peer_rtt_l": [90_000, 91_000, 92_000], "waited": list(waited)}


def test_a_waited_window_gives_the_seat_that_came_last():
    X, _D, _H = _tables()
    words = (gc_.REQ_STORED, gc_.WAIT_ENTER, gc_.WAIT_OK)
    got = fk.waited_legs(X, 3, gc_.SEAT_SEEN, gc_.SEATS_STAMPED, words, gc_.WAITED_NS)
    assert got == [(1, 0, X[1][5] - X[1][1])]
    X[1][7] = 0
    assert fk.waited_legs(X, 3, gc_.SEAT_SEEN, gc_.SEATS_STAMPED, words, gc_.WAITED_NS) == []


def test_the_prices_of_a_forked_round():
    turns = {16: {0: [50_000, 51_000, 52_000], 1: [40_000, 60_000, 41_000]}}
    # the 3080s' own time + the line's share; the 5090's price is held; the waited window only measures the line
    t = _Turns(turns, line=18_000)
    p = fk.prices([_sample(1, 16, [(1, 1, 79_000)])], t, 3)
    assert p["peer"] == [[68_000, 78_000, 70_000]] and p["host"] == [] and p["held"] == "host:window_fork" and p["src"] == "turn" and t.noted == [19_000]
    # the old order: the same source for the 3080s, its own clock for the 5090
    p = fk.prices([_sample(0, 16)], _Turns(turns, line=18_000), 3)
    assert p["peer"] == [[68_000, 78_000, 70_000]] and p["host"] == [2.0e6] and p["held"] == "" and p["src"] == "turn"
    # no board, or no line's share yet: a forked round adds nothing, an old one what this card saw
    assert fk.prices([_sample(1, 16)], None, 3)["held"] == "peer:no_turns_of_the_3080s,host:window_fork"
    assert fk.prices([_sample(1, 16)], _Turns(turns), 3)["held"] == "peer:line_share_unmeasured,host:window_fork"
    p = fk.prices([_sample(0, 16)], _Turns({}, line=18_000), 3)
    assert p["peer"] == [[90_000, 91_000, 92_000]] and p["src"] == "seen" and p["held"] == ""
    # a model without a fork, and a line without a sample: as ever
    p = fk.prices([dict(_sample(0, 16), arm=None)], _Turns(turns, line=18_000), 3)
    assert p["peer"] == [[90_000, 91_000, 92_000]] and p["host"] == [2.0e6] and p["src"] == "seen" and p["held"] == ""
    assert fk.prices([], _Turns(turns, line=18_000), 3)["held"] == ""


def test_the_board_hands_a_sampled_round_over_whole_or_not_at_all(tmp_path):
    d = str(tmp_path)
    w0, w1 = pt.Writer(0, 16, d), pt.Writer(1, 16, d)
    assert not w0.put(32, [50.0, 51.0, 52.0])                                                           # no host yet
    r = pt.Reader(3, 2, 16, d)
    w0._next_try = 0.0
    assert w0.put(32, [50.0, 51.5, 52.0]) and r.get(32) is None                                         # one seat is not a round
    assert w1.put(32, [40.0, 60.0, 41.0])
    assert r.get(32) == {0: [50_000, 51_500, 52_000], 1: [40_000, 60_000, 41_000]}
    assert r.get(48) is None and r.get(32 + 16 * pt._rt.DEPTH) is None                                  # not sampled yet; the slot holds an older round
    assert w0.put(32 + 16 * pt._rt.DEPTH, [1.0, 1.0, 1.0]) and r.get(32) is None                        # overwritten by a later one
    assert not w1.put(None, [1.0]) and not w1.put(64, [])
    for s in (0, 1):                                                                                    # a 3080 that samples every 8th round: its sample 20 is round 160, not 320
        assert pt.Writer(s, 8, d).put(160, [50.0, 51.0, 52.0])
    assert r.board.tag_live(20, 1, 0) == pt._rt.tag_of(20, 0) and r.get(320) is None
    assert r.line_ns() is None
    r.note_line([18_000, -5] * pt.LINE_MIN + [90_000])
    assert r.line_ns() == 18_000
    assert not pt.Writer(9, 16, d).put(32, [1.0])


def test_a_held_price_keeps_its_sums_and_its_slope(tmp_path):
    rng = np.random.default_rng(5)
    sums = {t: TC._sums(a, b, 64 * 4, rng, 0.5) for t, (a, b) in {"host": (42.0, 1.4), "peer": (76.0, 2.2), "cpu": (90.0, 24.0)}.items()}
    lines = []

    def feed(peer, host, held):
        rec = TC.tc.TierCostRecorder("k", layers=2, top_k=1, max_decode_rows=8, every=1, previous=TC._prev(host=(42.0, 1.4), peer=(76.0, 2.2), sums=sums, t=TC.time.time()),
                                     path=str(tmp_path / "s.json"), emit=lines.append)
        before = {t: rec.fits[t].to_list() for t in ("host", "peer")}
        slope = {t: rec.measured_slope(t) for t in ("host", "peer")}
        tier = np.array([0, 0, 1, 2, 3, 3, 3, 3])
        for l in range(2):
            rec.on_row(l, np.ones(8), tier)
        old, TC.tc._ACTIVE[:] = list(TC.tc._ACTIVE), [rec]
        try:
            TC.tc.publish_clock(peer, [[200e3, 200e3]], host, held=held)
        finally:
            TC.tc._ACTIVE[:] = old
        return rec, before, slope

    rec, before, slope = feed([], [], "peer:line_share_unmeasured,host:window_fork")
    assert {t: rec.fits[t].to_list() for t in before} == before and {t: rec.measured_slope(t) for t in slope} == slope
    assert all(s[0] is not None and s[1] is not None for s in slope.values()) and rec.host_invalid == 0
    assert "held=peer:line_share_unmeasured,host:window_fork" in lines[-1]
    rec, before, _s = feed([[80e3, 80e3]], [], "host:window_fork")                                      # the 3080s' own clock: a point a window
    assert rec.fits["host"].to_list() == before["host"] and rec.fresh["peer"].n == 2
    rec, before, _s = feed([[80e3, 80e3]], [88e3], "")
    assert rec.fresh["host"].n == 1 and rec.fresh["peer"].n == 2 and "held=-" in lines[-1]


class _Event:
    def __init__(self, t):
        self.t = t

    def elapsed_time(self, other):
        return other.t - self.t

    def query(self):
        return True


def _med(line):
    return {k: float(v.split("/")[0]) for k, v in gc_.parse_clock_line(line).items() if isinstance(v, str) and v.count("/") == 1 and v[0].isdigit()}


def _clock(lines, L=3, per_line=1):
    c = gc_.FormhpGraphClock(L, "cpu", every=1, per_line=per_line, rank=0, emit=lines.append)
    c._cardload, c._period, c._skew = False, None, None
    return c


def test_the_marks_come_from_the_copied_stamps_however_far_ahead_the_host_is():
    lines = []
    c = _clock(lines)
    X, D, _H = _tables(fork=False)
    c._h_x.copy_(torch.tensor(X)[:, : c._h_x.shape[1]])
    c._h_d.copy_(torch.tensor(D)[:, : c._h_d.shape[1]])
    c.hostsplit = None
    c._marks = {k: "stamp" for k in gc_.MARKS}
    end = D[-1][4]
    c._h_m = torch.tensor([X[0][0] - 700_000, X[0][0] - 1000, end + 1000, end + 401_000, end + 101_000, end + 201_000, end + 301_000, 0])
    c._pending, c._pending_replays, c._pending_round = (_Event(0.0), _Event(2.0), _Event(0.0)), 1, 16
    c._replays = 4                                                                                     # three more replays are out: no event of this one is left
    c.poll()
    f = _med(lines[0])
    assert "marks=1/1 marks_stale=0" in lines[0] and f["head_ms"] == pytest.approx(0.70, abs=0.01) and f["tail_ms"] == pytest.approx(0.40, abs=0.01)
    graph = 1.1 + (end + 1000 - (X[0][0] - 1000)) / 1e6
    assert f["edge_ms"] == pytest.approx(2.0 - graph, abs=0.011) and f["tail_head_ms"] == pytest.approx(0.10, abs=0.01)
    assert "unsplit_open_ms=-" not in lines[0]


def test_a_line_holds_one_order():
    lines = []
    c = _clock(lines, per_line=2)
    if c.hostsplit is None:
        pytest.skip("no host split on this build")
    c.hostsplit.layer_set, c.hostsplit.side = frozenset(range(3)), True
    c._h_h = torch.zeros((3, 4), dtype=torch.int64)
    for i, arm in enumerate((1, 1, 1, 0, 0)):
        X, D, H = _tables(fork=bool(arm), t0=1_000_000 * (i + 1))
        for h, t in ((c._h_x, X), (c._h_d, D), (c._h_h, H)):
            h.copy_(torch.tensor(t)[:, : h.shape[1]])
        c._pending_arm, c._pending_round = arm, 16 * i
        c._ingest(5.0, None, fresh=True)
    assert [("fork=1" in x, f"samples={n}" in x) for x, n in zip(lines, (2, 1, 2))] == [(True, True), (True, True), (False, True)]
    f = _med(lines[0])
    assert f["overlap_ms"] == pytest.approx(0.16) and f["beside_ms"] == pytest.approx(0.20) and "host_split_order=side" in lines[0] and "host_split_invalid=0" in lines[0]
    assert "price_held=peer:no_turns_of_the_3080s,host:window_fork" in lines[0]
    assert "overlap_ms=-" in lines[2] and "host_split_order=serial" in lines[2] and "host_split_invalid=0" in lines[2] and "price_src=seen" in lines[2]


def test_a_model_without_a_fork_keeps_its_clock_and_its_prices():
    """Qwen's window has a side stream as well (its shared expert): the split reads the side order, the 5090's price is written as ever."""
    lines = []
    c = _clock(lines)
    if c.hostsplit is None:
        pytest.skip("no host split on this build")
    c.hostsplit.layer_set, c.hostsplit.side = frozenset(range(3)), True
    c._h_h = torch.zeros((3, 4), dtype=torch.int64)
    X, D, H = _tables(fork=True)
    for h, t in ((c._h_x, X), (c._h_d, D), (c._h_h, H)):
        h.copy_(torch.tensor(t)[:, : h.shape[1]])
    c._pending_arm, c._pending_round = fk.replay_arm(), 16
    c._ingest(5.0, None, fresh=True)
    assert "fork=- " in lines[0] and "host_split_order=side" in lines[0] and "host_split_invalid=0" in lines[0] and "price_held=- " in lines[0] and "price_src=seen" in lines[0]


def test_without_the_side_stream_there_is_no_fork(monkeypatch):
    assert fk.on()
    monkeypatch.setenv("FLLIPER_FORMHP_SHARED_SIDE", "0")
    assert not fk.on()


def test_every_window_is_stamped_only_when_both_orders_are_recorded(monkeypatch):
    from flliper.srt.layers.moe import formhp_hostsplit as hs

    assert len(hs.hostsplit_from_env(28, "cpu").layer_set) < 28
    monkeypatch.setenv(fk.ENV, "ab")
    assert len(hs.hostsplit_from_env(28, "cpu").layer_set) == 28


# -- the switches ----------------------------------------------------------------------------------------------------------------------------
def test_only_the_arm_can_change_at_run_time():
    from flliper.srt import formhp_pf2b_switches as sw

    assert fk.ARM_ENV in sw.NAMES and fk.ENV not in sw.NAMES                                              # the orders are recorded at the boot


def test_the_words_of_the_switch(monkeypatch):
    for v, m in (("", "1"), ("1", "1"), ("0", "0"), ("off", "0"), ("ab", "ab"), ("AB", "ab"), ("both", "ab"), ("x", "1")):
        monkeypatch.setenv(fk.ENV, v)
        assert fk.mode() == m, v


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
