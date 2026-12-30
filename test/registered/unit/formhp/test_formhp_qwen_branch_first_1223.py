# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-QSA-BESIDE): in a recorded decode round the cell selection goes in front of the projections it runs beside -- the REAL capture stream, the REAL attention layer's forward, the REAL
choice of a product's kernel. No card: streams are stand-ins with a priority.

  * the ranks: the branches the greatest priority, the chain one below, the prefill's streams untouched; no rank of their own where the device has too few levels, for a prefill graph, a peer, or switched off;
  * the layer: fork, projections on the chain, the selection on the branch, one join, in that order, and the old stream where there are no ranks;
  * the projections keep the kernel timed beside a selection, for as long as they are computed and not longer, also when they fail;
  * the line says which case a start is in, by the figures of the ten starts of 23.12.2026, and by which kernels."""
from __future__ import annotations

import contextlib
import inspect
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pdconc as P  # noqa: E402
from flliper.srt.layers.attention.qsa import beside as B  # noqa: E402
from flliper.srt.layers.quantization import formhp_bf16_gemv as G  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


class Stream:
    span, log = (0, -3), []

    @classmethod
    def priority_range(cls):
        return cls.span

    def __init__(self, priority=0, device=None, name="stream"):
        self.priority, self.name = priority, name

    def wait_stream(self, other):
        Stream.log.append((self.name, "waits for", other.name))


@pytest.fixture
def card(monkeypatch):
    """A device with the 5090's range of priorities; ``now`` = the stream that is current."""
    for k in ("FLLIPER_FORMHP_BRANCH_FIRST", "FLLIPER_FORMHP_PDCONC_PRIO", "FLLIPER_FORMHP_BF16_ROWS_BESIDE", "FLLIPER_FORMHP_BF16_ROWS", "FLLIPER_FORMHP_BF16_GEMV"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    Stream.span, Stream.log = (0, -3), []
    w = types.SimpleNamespace(now=Stream(name="main"), made=[])

    @contextlib.contextmanager
    def on(stream):
        before, w.now = w.now, stream
        try:
            yield
        finally:
            w.now = before

    def own_stream(device, *, priority="default"):
        w.made.append((str(device), priority))
        return Stream(Stream.span[1] if priority == "high" else 0, name="branch")

    from flliper.srt import formhp_devorder as D

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: w.now)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(D, "own_stream", own_stream)
    monkeypatch.setattr(P, "_prio_named", [False])
    monkeypatch.setattr(P, "_BRANCH", {})
    B.reset_for_tests()
    G.reset()
    yield w
    B.reset_for_tests()
    G.reset()


def _chain():
    with P.decode_capture_scope():
        s = P.capture_stream(0)
    s.name = "main"
    return s


# ---- the ranks ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_branches_go_first_the_chain_one_below_and_both_in_front_of_the_prefill(card, caplog):
    caplog.set_level(logging.INFO, logger=P.logger.name)
    card.now = _chain()
    dev = torch.device("cuda", 0)
    s = P.branch_stream(dev)
    assert (s.priority, card.now.priority) == (-3, -2) and card.now.priority < 0
    assert P.branch_stream(dev) is s and card.made == [("cuda:0", "high")]                        # one a card, made once, never from torch's pool
    said = [r.getMessage() for r in caplog.records]
    assert sum("BRANCH-FIRST" in m and "priority -3" in m and "chain at -2" in m for m in said) == 1


@pytest.mark.parametrize("what", ["off", "no ranks at all", "two levels", "a prefill graph", "the greatest, an older capture", "not form b"])
def test_where_there_are_no_ranks_the_caller_keeps_its_stream(card, monkeypatch, what):
    if what == "off":
        monkeypatch.setenv("FLLIPER_FORMHP_BRANCH_FIRST", "0")
    elif what == "no ranks at all":
        monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_PRIO", "0")
    elif what == "two levels":
        Stream.span = (0, -1)
    if what in ("off", "two levels"):
        card.now = _chain()
        assert card.now.priority == Stream.span[1]                                                 # the chain keeps the greatest
    elif what == "the greatest, an older capture":
        card.now = Stream(-3, name="main")
    elif what == "not form b":
        card.now = Stream(-2, name="main")
        monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert P.branch_stream(torch.device("cuda", 0)) is None and card.made == []


def test_a_peer_and_a_prefill_capture_are_as_before(card):
    assert P.capture_stream(0) is None                                                             # outside the decode runner's scope
    with P.decode_capture_scope():
        assert P.capture_stream(1) is None


def test_a_stream_that_cannot_be_made_leaves_the_old_one(card, monkeypatch, caplog):
    from flliper.srt import formhp_devorder as D

    card.now = _chain()
    monkeypatch.setattr(D, "own_stream", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no more")))
    with caplog.at_level(logging.WARNING):
        assert P.branch_stream(torch.device("cuda", 0)) is None
    assert any("no more" in r.getMessage() for r in caplog.records)


# ---- the layer ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class _Hidden(torch.Tensor):
    """Rows whose ``device`` is a card."""


def _layer(card, monkeypatch, fails=False):
    from flliper.srt.models import qwen4_exp as qm

    me, log = object.__new__(qm.Qwen4ExpAttentionDecoderLayer), Stream.log
    torch.nn.Module.__init__(me)
    me.is_qsa, me.alt_stream, me.is_nextn = True, Stream(name="alt"), False
    me.qkv_proj = types.SimpleNamespace(weight=torch.zeros(13312, 2560, dtype=torch.bfloat16, device="meta"))
    me.indexer = types.SimpleNamespace(index_qk_proj=types.SimpleNamespace(weight=torch.zeros(640, 2560, dtype=torch.bfloat16, device="meta")))
    cells = types.SimpleNamespace(record_stream=lambda s: log.append(("cells", "kept for", s.name)))

    def way_in(**kw):
        log.append((card.now.name, "projections", G.BRANCH_BESIDE[0]))
        if fails:
            raise RuntimeError("planted")
        return torch.zeros(5, 8), torch.zeros(5, 8), torch.zeros(5, 8), None

    me._prepare_qkv_gate = way_in
    me._compute_qsa_topk_indices = lambda h, p, fb: (log.append((card.now.name, "selection", G.BRANCH_BESIDE[0])), cells)[1]
    me.attn = lambda q, k, v, fb, **kw: (log.append((card.now.name, "attention", kw.get("topk_indices") is cells)), torch.zeros(5, 8))[1]
    me.o_proj = lambda y: (torch.zeros(5, 32), None)
    monkeypatch.setattr(qm._l2pf, "mid", lambda owner, h: None)
    monkeypatch.setattr(qm, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(qm, "dense_mark", lambda name: None)
    fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend_without_speculative=lambda: False, is_target_verify=lambda: True))
    args = {"positions": torch.arange(5), "hidden_states": torch.zeros(5, 32), "forward_batch": fb}
    params = inspect.signature(qm.Qwen4ExpAttentionDecoderLayer.self_attention).parameters
    return lambda: me.self_attention(**{k: v for k, v in args.items() if k in params})


@pytest.mark.parametrize("ranked", [True, False], ids=["ranked", "switched off"])
def test_the_real_layer_forks_onto_the_branch_and_joins_it_once(card, monkeypatch, ranked):
    if not ranked:
        monkeypatch.setenv("FLLIPER_FORMHP_BRANCH_FIRST", "0")
    card.now = _chain()
    _layer(card, monkeypatch)()
    b = "branch" if ranked else "alt"
    assert Stream.log == [(b, "waits for", "main"), ("main", "projections", True), (b, "selection", False), ("main", "waits for", b), ("cells", "kept for", "main"), ("main", "attention", True)]
    assert B._S.ranks == ((-2, -3) if ranked else (-3, 0)) and B._S.shapes == {"projections": (13312, 2560), "selection": (640, 2560)}


def test_projections_that_fail_leave_no_mark_behind(card, monkeypatch):
    card.now = _chain()
    with pytest.raises(RuntimeError, match="planted"):
        _layer(card, monkeypatch, fails=True)()
    assert G.BRANCH_BESIDE == [False]


# ---- the projections' kernel ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _races(n, k, streaming, tile):
    for b, v in streaming.items():
        G._STREAM[(0, n, k, b)] = v
    G._DECISIONS[(0, n, k, G.bucket_of(8)[0])] = tile


def test_beside_a_selection_the_projections_keep_the_kernel_timed_there(card, monkeypatch):
    """The real choice (_stream): its winner alone serves everywhere but beside a branch; the switch gives it back."""
    from flliper.jit_kernel import bf16_rows as br

    x = types.SimpleNamespace(shape=(8, 2560), device=torch.device("cuda", 0))
    w = types.SimpleNamespace(shape=(13312, 2560))
    asked = []
    monkeypatch.setattr(br, "fits", lambda a, b: True)
    monkeypatch.setattr(br, "mm", lambda a, b, cfg: (asked.append(cfg), "streamed")[1])
    _races(13312, 2560, {8: ((1, 1, 20, 16), 40.7, 44.2)}, None)
    ask = lambda: G._stream(x, w, 8, 13312, 2560, x.device)  # noqa: E731
    assert ask() == "streamed" and asked == [(1, 1, 20, 16)]
    with B.projections(True):
        assert ask() is None and G.served(13312, 2560, 8) == "cuBLAS"
        with B.projections(False):
            assert ask() is None                                                                   # an inner call without a branch does not end the outer one's
        monkeypatch.setenv("FLLIPER_FORMHP_BF16_ROWS_BESIDE", "1")
        assert ask() == "streamed" and G.served(13312, 2560, 8) == "the streaming kernel (1, 1, 20, 16)"
    monkeypatch.delenv("FLLIPER_FORMHP_BF16_ROWS_BESIDE")
    assert ask() == "streamed" and G.BRANCH_BESIDE == [False]


# ---- the line -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _said(caplog):
    return [r.getMessage() for r in caplog.records if B.MARK in r.getMessage()]


@pytest.mark.parametrize("join,slow", [(4.1, False), (6.7, False), (7.0, False), (16.4, True), (18.2, True)])
def test_the_ten_starts_are_told_apart(card, caplog, join, slow):
    with caplog.at_level(logging.INFO):
        B.note(34.0, join, now=0.0)
    (m,) = _said(caplog)
    assert m.startswith(f"{B.MARK} {'SLOW' if slow else 'fast'}: the attention waits {join:.1f} us")


def test_the_line_comes_from_the_timed_rounds_and_again_when_the_case_changes(card, monkeypatch, caplog):
    """FORMHP-DENSECLOCK-FINE's own hand-over (indexer_effect.observe_fine) into the line, with the ranks and kernels of the graphs recorded."""
    from flliper.srt.layers.attention.qsa import indexer_effect as ie

    card.now = _chain()
    _layer(card, monkeypatch)()
    _races(13312, 2560, {8: ((1, 1, 20, 16), 40.7, 44.2), 64: None}, None)
    _races(640, 2560, {8: ((1, 1, 20, 16), 3.2, 4.4), 64: None}, ((64, 16, 128, 4, 4, 4), 5.7, 6.1))
    clock = [100.0]
    monkeypatch.setattr(B.time, "monotonic", lambda: clock[0])
    with caplog.at_level(logging.INFO):
        ie.observe_fine({"attn_block.qkv": 34.0, "attn_block.indexer_join": 2.0, "attn_block.attn": 90.0})
        (m,) = _said(caplog)
        assert "fast" in m and "chain -2, selection -3" in m and "projections 13312 x 2560: cuBLAS at 8 rows" in m and "selection 640 x 2560: the streaming kernel (1, 1, 20, 16) at 8 rows" in m
        B._S.rows = 64
        ie.observe_fine({"attn_block.qkv": 34.0, "attn_block.indexer_join": 3.0})                   # the same case: nothing
        clock[0] += 30
        ie.observe_fine({"attn_block.qkv": 34.0, "attn_block.indexer_join": 17.0})                  # one window within the first minute: nothing yet
        assert len(_said(caplog)) == 1
        clock[0] += 31
        ie.observe_fine({"attn_block.qkv": 34.0, "attn_block.indexer_join": 17.0})
    m = _said(caplog)
    assert len(m) == 2 and "SLOW" in m[1] and "the split-K tile (64, 16, 128, 4, 4, 4) at 64 rows" in m[1] and caplog.records[-1].levelno == logging.WARNING


def test_a_round_without_a_selection_beside_says_nothing(card, caplog):
    from flliper.srt.layers.attention.qsa import indexer_effect as ie

    with caplog.at_level(logging.INFO):
        ie.observe_fine({"attn_block.qkv": 34.0})
    assert _said(caplog) == []


def test_the_switches_are_registered_and_on_by_default():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_BRANCH_FIRST.get() is True and envs.FLLIPER_FORMHP_BF16_ROWS_BESIDE.get() is False
