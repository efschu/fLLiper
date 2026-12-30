"""nemochonk-1223 (v100): a recorded draft pass runs the MTP block's experts beside its attention (formhp_window_fork.DRAFT).

On the CPU, with the REAL MTP block of Mistral Large 5 (small, random weights) on its rows by position and stand-ins for the card's streams:

  * a chain of draft passes (one row, several rows) in the new order = the same chain in the old one, bit for bit: the rows it returns, its K/V and its indexer rows;
  * where the halves run: router and experts on the side stream, attention and shared expert on the main one, the way up to the model width after both have met (Basalt
    v0.10.0, session_mtp.cpp:165-178);
  * what the side stream reads lives until they have met; no side stream is made while something is recorded;
  * only a recorded pass and its warm-up fork: an eager pass, a prefill graph and the switch keep the old order;
  * the guard and the runner: a node left on the main stream records the width again in the old order, and the boot's tally names it; the window's fork, its clocks and its prices
    do not notice the draft's."""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt import formhp_selftest_report as rep  # noqa: E402
from flliper.srt import formhp_window_fork as fk  # noqa: E402
from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.layers.attention import formhp_commit_graph as cg  # noqa: E402
from flliper.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner  # noqa: E402
from flliper.srt.model_executor.runner_utils.capture_mode import model_capture_mode  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")

D = fk.DRAFT


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for f in fk.FORKS:
        monkeypatch.delenv(f.env, raising=False)
    fk.reset_for_tests()
    yield
    fk.reset_for_tests()


class _Stream:
    def __init__(self, name, log):
        self.name, self.log, self.seen = name, log, None

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")
        if self.seen is not None:
            self.seen()


@pytest.fixture
def card(monkeypatch):
    """The card's streams as stand-ins: which one is current, who waits for whom, whether something is recorded."""
    e = types.SimpleNamespace(log=[], made=[], capturing=False, nodes=0)
    e.main = _Stream("main", e.log)
    now = [e.main]

    @contextlib.contextmanager
    def on(stream):
        old, now[0] = now[0], stream
        e.log.append(f"-> {stream.name}")
        try:
            yield
        finally:
            now[0] = old
            e.log.append(f"-> {old.name}")

    def make(device):
        assert not e.capturing, "a side stream made while something is recorded"
        e.made.append(str(device))
        return _Stream("side", e.log)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: now[0])
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: e.capturing)
    monkeypatch.setattr(cg, "private_capture_stream", make)
    monkeypatch.setattr(fk, "tail", lambda stream: (e.nodes,) if stream is e.main else (99,))
    e.now = now
    return e


@pytest.fixture(scope="module")
def head():
    torch.set_num_threads(2)
    cfg = mistral_large_5_config_from_params(R.small_params())
    h = M.MistralLarge5MTPHead(cfg, torch.float32)
    g = torch.Generator().manual_seed(5)
    for n, p in h.named_parameters():
        if p.dtype == torch.uint8:
            p.data.copy_(torch.randint(0, 256, p.shape, generator=g, dtype=torch.uint8) if "packed" in n else torch.randint(118, 124, p.shape, generator=g, dtype=torch.uint8))
        else:
            p.data.copy_(torch.randn(p.shape, generator=g) * (1.0 if p.dim() == 1 else p.shape[-1] ** -0.5))
    h.cfg_for_test = cfg
    return h


CTX, SLOT = 32, 2


def _chain(head, spans=((0, 1), (1, 5), (5, 6), (6, 12), (12, 21)), seed=6):
    """Draft passes over the rows ``spans`` of one request -> (the rows returned, its K/V rows, its indexer rows)."""
    g = torch.Generator().manual_seed(seed)
    d = head.cfg_for_test.hidden_size
    emb, hid = torch.randn(21, d, generator=g), torch.randn(21, d, generator=g)
    kv, ik = torch.zeros(3 * CTX, 2 * head.mixer.hd), torch.zeros(3 * CTX, head.mixer.indexer.dim)
    slots, outs = torch.tensor([SLOT]), []
    for a, b in spans:
        pos_t, slots_t = torch.arange(a, b), slots.repeat_interleave(b - a)
        outs.append(head.layer(head.fuse(emb[a:b], hid[a:b]), lambda x: head.mixer.decode_step(x, kv, ik, pos_t, slots_t, CTX)))
    return torch.cat(outs), kv, ik


@pytest.fixture
def forking(monkeypatch):
    """The CPU's rows count as a card's: a pass forks whenever the switch and the capture mode say so."""
    real = M._draft_pass_forks
    monkeypatch.setattr(M, "_draft_pass_forks", lambda x0: real(types.SimpleNamespace(is_cuda=True)))


# -- the arithmetic and the streams ----------------------------------------------------------------------------------------------------------------------------
def test_a_forked_chain_is_the_chain_in_the_old_order(head, card, forking):
    want = _chain(head)
    assert not card.log and D.forked() == 0                                                              # outside a recording: the block in a row
    with model_capture_mode():
        got = _chain(head)
    assert D.forked() == 5 and card.log.count("side waits for main") == 5
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert want[0].abs().sum() > 0 and want[1].abs().sum() > 0


def test_each_half_runs_on_its_stream_and_the_way_up_after_both(head, card, forking, monkeypatch):
    def noted(obj, name, what):
        real = getattr(obj, name)

        def run(*a, **kw):
            card.log.append(f"{what} on {card.now[0].name}")
            return real(*a, **kw)

        monkeypatch.setattr(obj, name, run, raising=False)

    for obj, name, what in ((head.moe, "route", "router"), (head.moe, "routed", "experts"), (head.mixer, "decode_step", "attention"), (head.moe, "shared_expert", "shared"),
                            (head.moe, "widened", "up"), (head.moe, "joined", "sum")):
        noted(obj, name, what)
    with model_capture_mode():
        _chain(head, spans=((0, 1),))
    assert card.log == ["side waits for main", "-> side", "router on side", "experts on side", "-> main", "attention on main", "shared on main", "main waits for side",
                        "up on main", "sum on main"]


def test_what_the_side_stream_reads_lives_until_both_have_met(card):
    alive = []
    x = torch.ones(3)
    ref = weakref.ref(x)

    def part(t):
        return lambda: t.sum()

    p = part(x)
    del x
    card.main.seen = lambda: alive.append(ref() is not None)
    a, b = D.beside(p, lambda: 7, "cuda:0", False)
    assert (float(a), b) == (3.0, 7) and alive == [True]


def test_the_side_stream_is_the_warm_ups_and_never_made_while_something_is_recorded(card):
    card.capturing = True
    assert D.beside(lambda: 1, lambda: 2, "cuda:0", True) == (1, 2)                                      # no warm-up made one: the old order, nothing counted
    assert card.made == [] and card.log == [] and D.forked() == 0
    card.capturing = False
    D.beside(lambda: 1, lambda: 2, "cuda:0", False)
    card.capturing = True
    D.beside(lambda: 1, lambda: 2, "cuda:0", True)
    assert card.made == ["cuda:0"] and D.forked() == 2 and card.log.count("main waits for side") == 2
    fk.reset_for_tests()
    card.capturing = False
    D.beside(lambda: 1, lambda: 2, "cuda:0", False)
    assert card.made == ["cuda:0", "cuda:0"]


# -- who forks ---------------------------------------------------------------------------------------------------------------------------------------------
def test_only_a_recorded_draft_pass_forks(monkeypatch):
    on, off = types.SimpleNamespace(is_cuda=True), types.SimpleNamespace(is_cuda=False)
    assert not M._draft_pass_forks(on)                                                                   # an eager pass
    with model_capture_mode():
        assert M._draft_pass_forks(on) and not M._draft_pass_forks(off)
        with D.inline_scope():
            assert not M._draft_pass_forks(on)
        monkeypatch.setattr(M._pfgraph, "active", lambda: True)
        assert not M._draft_pass_forks(on)                                                               # a prefill graph
        monkeypatch.undo()
        for word in ("0", "off", "false", "no"):
            monkeypatch.setenv(D.env, word)
            assert not M._draft_pass_forks(on)
        for word in ("1", "", "ab", "something"):                                                        # no second set of draft graphs: "ab" is the fork
            monkeypatch.setenv(D.env, word)
            assert M._draft_pass_forks(on) and not D.both() and D.mode() == "1"
        monkeypatch.setenv(fk.WINDOW.env, "0")
        assert M._draft_pass_forks(on)                                                                   # each fork has its own switch
        from flliper.srt.environ import envs

        monkeypatch.setattr(envs.FLLIPER_FORMHP_SHARED_SIDE, "get", lambda: False)
        assert not M._draft_pass_forks(on)


# -- the guard, the runner, the line -----------------------------------------------------------------------------------------------------------------------------
class _Runner:
    """What the runners' fork methods use of a draft runner; ``shapes`` = its recordings in order."""

    num_tokens_per_bs, ragged_verify_mode, _fork_orders, _fork_of = 4, False, None, None
    _capture_fork_orders, _pick_fork_order = DecodeCudaGraphRunner._capture_fork_orders, DecodeCudaGraphRunner._pick_fork_order
    _make_graph_key, _capture_graph_size = DecodeCudaGraphRunner._make_graph_key, DecodeCudaGraphRunner._capture_graph_size

    def __init__(self, card, strays=()):
        self.card, self.shapes, self.strays = card, [], set(strays)

    def capture_one_shape(self, bs, forward, stream_idx=None, label=None):
        self.shapes.append((bs, "fork" if D.on() else "old"))

        def experts():
            self.card.nodes += bs in self.strays                                                         # a library with a stream handle of its own

        if D.on():
            self.card.capturing = False
            D.beside(experts, lambda: None, "cuda:0", False)                                              # its warm-up
            self.card.capturing = True
            D.beside(experts, lambda: None, "cuda:0", True)
            self.card.capturing = False

    def capture(self, widths):
        for bs in widths:
            fk.recorded()
            self.capture_one_shape(bs, None)
            self._capture_fork_orders(bs, None, None, None)


def test_every_width_is_recorded_once_and_the_line_names_the_runner(card, monkeypatch):
    monkeypatch.setenv(D.env, "ab")
    r = _Runner(card)
    r.capture((8, 7))
    assert r.shapes == [(8, "fork"), (7, "fork")] and r._fork_orders == {8: (1,), 7: (1,)} and r._fork_of is D
    line = D.say(r._fork_orders, "EAGLEDraftCudaGraphRunner")
    assert line.startswith("ML5-DRAFT-FORK SELFTEST OK") and "recorded widths 7,8," in line and "of EAGLEDraftCudaGraphRunner; the guard read 2 draft passes" in line
    assert fk.WINDOW.arm_env not in line and fk.WINDOW.forked() == 0 and fk.replay_arm() is None         # the window's clocks see no fork


def test_a_stray_of_the_draft_leaves_the_windows_fork_on(card):
    tally = rep.SelfTestTally()
    logging.getLogger("flliper").addHandler(tally)
    try:
        r = _Runner(card, strays=(7,))
        r.capture((8, 7, 6))
        line = D.say(r._fork_orders)
    finally:
        logging.getLogger("flliper").removeHandler(tally)
    assert r.shapes == [(8, "fork"), (7, "fork"), (7, "old"), (6, "old")] and r._fork_orders == {8: (1,), 7: (0,)}
    assert "SELFTEST OFF" in line and "the old order alone in 7" in line and "draft pass 0" in D.off_why()
    assert {k[0] for k in tally.off} == {"ML5-DRAFT-FORK"} and not D.on() and fk.WINDOW.on()


def test_recorded_names_the_fork_whose_blocks_ran(card):
    assert fk.recorded() == (None, 0, "")
    fk.WINDOW.note_forked()
    assert fk.recorded() == (fk.WINDOW, 1, "")
    D.note_forked()
    D.guard(0, (1,), (2,))
    f, n, why = fk.recorded()
    assert f is D and n == 1 and "1 draft pass(s)" in why and fk.recorded() == (None, 0, "")


def test_the_draft_runners_read_their_forks():
    """The two draft runners record through the decode runner's loop (its ``recorded`` / ``_capture_fork_orders`` / ``say``)."""
    from flliper.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner as A
    from flliper.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner as B

    for c in (A, B):
        assert issubclass(c, DecodeCudaGraphRunner)
        for name in ("capture", "_capture_unhooked", "_capture_fork_orders"):
            assert getattr(c, name) is getattr(DecodeCudaGraphRunner, name)


def test_a_head_whose_experts_read_the_attentions_result_keeps_the_old_order(monkeypatch):
    """nemochonk-422b-1223: the 422B head ships no ``shortcut_moe_pre_norm`` -- router and experts read the residual AFTER the attention. MUTANT (fork
    anyway): "'LatentShortcutMoE' object has no attribute 'shortcut_norm'" at the draft's first warm-up."""
    monkeypatch.setattr(M, "_draft_pass_forks", lambda x0: True)
    monkeypatch.setattr(M, "_rms", lambda x, *a, **k: x)
    ran = []
    h = types.SimpleNamespace(routed_reads_input=False, attn_norm=None, norm=None, eps=0.0, moe=lambda a, b: ran.append("row") or a, _moe_rows=lambda x0, res, dt: (res, res),
                              _layer_forked=lambda x0, mix: ran.append("fork") or x0)
    M.MistralLarge5MTPHead.layer(h, torch.ones(1, 4), lambda x: x)
    h.routed_reads_input = True
    M.MistralLarge5MTPHead.layer(h, torch.ones(1, 4), lambda x: x)
    assert ran == ["row", "fork"]
