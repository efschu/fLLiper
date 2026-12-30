# SPDX-License-Identifier: Apache-2.0
"""v100-1226 FORMHP-ROUTE-EDGE / FORMHP-ROUTE-SWAP: how near a row's last choice was, in the sketch's file and in the reader's words, and one choice turned round on purpose: that row of that layer and
nothing else, and only for a request that is called a probe. Real: the host's route (``_default_route``) with the model's top-k, the windows, the sketch, its file, the reader. CPU only."""
from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
from test_formhp_graph_window_v1025 import attach, world  # noqa: E402,F401
from test_v100_pass_sketch_1225 import files  # noqa: E402,F401
from test_v100_pass_tally_1225 import ROWS, rig, unexpected  # noqa: E402,F401

from flliper.srt import formhp_pass_tally as T  # noqa: E402
from flliper.srt import formhp_route_edge as R  # noqa: E402
from flliper.srt import formhp_worker_forward as FW  # noqa: E402
from flliper.srt.debug_utils import formhp_pass_compare as C  # noqa: E402
from flliper.srt.layers.moe.topk import fused_topk_torch_native  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(R.ENV, raising=False)
    monkeypatch.setattr(R, "_READ", {"text": "", "swaps": [], "blocks": [], "n": 0})
    T._HERE.edge = None
    yield
    T._HERE.edge = None


def _logits(like, layer, rows):
    g = torch.Generator().manual_seed(900 + 31 * like + layer)
    return (4.0 * torch.randn(rows, kit.E, generator=g)).to(torch.bfloat16)


class Block:
    """A layer's router and top-k: the numbers are given, the choice is made by the model's own top-k in torch."""

    def __init__(self, layer, like=0):
        self.layer_id, self.like = layer, like
        self.topk = lambda h, logits: self._topk(h, logits)
        self.topk.topk_config = types.SimpleNamespace(top_k=kit.K)

    def gate(self, h):
        return _logits(self.like, self.layer_id, int(h.shape[0])), None

    def _topk(self, h, logits):
        w, ids = fused_topk_torch_native(h, logits, kit.K, True)
        return types.SimpleNamespace(topk_ids=ids.to(torch.int32), topk_weights=w.to(torch.float32))


def _batch(*rids, mode=ForwardMode.EXTEND):
    return types.SimpleNamespace(forward_mode=mode, rids=list(rids))


def _pass(rig, fb, rows=ROWS, like=0):
    """A prompt's pass from the router on -> the ids every layer asked for."""
    asked = []
    for layer in range(kit.L):
        h = kit.make_h(like, layer, rows)
        ids, w = FW._default_route(Block(layer, like), h, fb)
        asked.append(ids.clone())
        rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
    return asked


def test_how_near_every_choice_was_is_in_the_file(rig, files):  # noqa: F811
    asked = _pass(rig, _batch("somebody"))
    (p,) = files(3)
    assert not p.failed and C.adds_up(p) == []
    for layer in range(kit.L):
        x = _logits(0, layer, ROWS).float()
        order = x.sort(-1, descending=True)
        e, v = p.edge(layer)
        assert e.shape == v.shape == (ROWS, 2)
        assert (v == order.values[:, kit.K - 1:kit.K + 1].double().numpy()).all(), "not the router's own numbers of the last one chosen and the first one left out"
        rows = np.arange(ROWS)
        assert (x.numpy()[rows, e[:, 0]] == v[:, 0]).all() and (x.numpy()[rows, e[:, 1]] == v[:, 1]).all()
        ids = asked[layer].numpy()
        assert (ids == e[:, :1]).any(-1).all() and not (ids == e[:, 1:]).any(-1).any()


def test_one_choice_turned_round_is_that_row_of_that_layer_and_nothing_else(rig, files, monkeypatch, caplog, capsys):  # noqa: F811
    fb = _batch("probe-streuung-1")
    plain = _pass(rig, fb)
    _pass(rig, fb)
    order = _logits(0, 1, ROWS).float()[ROWS - 1].argsort(descending=True).tolist()
    out, into = order[kit.K - 1], order[kit.K]
    monkeypatch.setenv(R.ENV, f"1:0:{out}:{into}")
    with caplog.at_level(logging.INFO):
        turned = _pass(rig, fb)
    monkeypatch.setenv(R.ENV, "")
    again = _pass(rig, fb)
    assert all(torch.equal(a, b) for a, b in zip(plain, again))
    for layer in range(kit.L):
        same = (plain[layer] == turned[layer]).all(-1)
        assert same[:-1].all() and bool(same[-1]) == (layer != 1), layer
    assert set(turned[1][-1].tolist()) == (set(plain[1][-1].tolist()) - {out}) | {into}
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith(R.MARK)] == [f"FORMHP-ROUTE-SWAP layer 1 row {ROWS - 1} of {ROWS} (probe-streuung-1): the router's numbers of expert {out} and expert {into} change places (no. 1)"]
    ps = files(12)
    e, v = ps[2].edge(1)
    f, u = ps[0].edge(1)
    assert e[-1].tolist() == [into, out] and v[-1].tolist() == u[-1].tolist() and (e[:-1] == f[:-1]).all(), "the row's last choice is the other one, with the same numbers"
    C.report(ps, 8.0)
    said = capsys.readouterr().out
    assert "1 of them chose other experts than the same row" in said and f"row {ROWS - 1}: round {ps[2].round} took {into} (" in said and f"took {out} (" in said


@pytest.mark.parametrize("why, fb, text", [
    ("a request of somebody else's", _batch("probe-1", "chatcmpl-7"), "0:0:{o}:{i}"), ("a round", _batch("probe-1", mode=ForwardMode.DECODE), "0:0:{o}:{i}"),
    ("another layer", _batch("probe-1"), "7:0:{o}:{i}"), ("a row that is not there", _batch("probe-1"), "0:4000:{o}:{i}"), ("not understood", _batch("probe-1"), "0:{o}:{i}"), ("an expert there is not", _batch("probe-1"), "0:0:{o}:4000"),
])
def test_nobody_elses_choice_is_touched(monkeypatch, caplog, why, fb, text):
    h, order = kit.make_h(0, 0, 20), _logits(0, 0, 20).float()[-1].argsort(descending=True).tolist()
    plain, _w = FW._default_route(Block(0), h, fb)
    monkeypatch.setenv(R.ENV, text.format(o=order[kit.K - 1], i=order[kit.K]))
    with caplog.at_level(logging.INFO):
        ids, _w = FW._default_route(Block(0), h, fb)
        FW._default_route(Block(0), h, fb)
    assert torch.equal(ids, plain), why
    assert [r.getMessage() for r in caplog.records].count(f"FORMHP-ROUTE-SWAP '{text.format(o=order[kit.K - 1], i=order[kit.K])}' is not <layer>:<row from the end>:<expert out>:<expert in>: left out") == (1 if why == "not understood" else 0)


def test_the_row_is_counted_from_the_end_and_several_may_be_asked_for(monkeypatch):
    x = _logits(0, 2, 20)
    was, (a, b), (c, d) = x.clone(), _logits(0, 2, 20).float()[19].argsort(descending=True).tolist()[3:5], _logits(0, 2, 20).float()[12].argsort(descending=True).tolist()[7:9]
    monkeypatch.setenv(R.ENV, f"2:0:{a}:{b}, 2:7:{c}:{d},1:0:2:4")
    assert R.turn(2, x, _batch("probe-1")) == 2
    assert x[19, a] == was[19, b] and x[19, b] == was[19, a] and x[12, c] == was[12, d] and x[12, d] == was[12, c]
    x[19, [a, b]], x[12, [c, d]] = was[19, [a, b]], was[12, [c, d]]
    assert torch.equal(x, was)
    monkeypatch.setenv(R.ENV, f"2:0:{b}:{a}")
    R.turn(2, x, _batch("probe-1"))
    assert torch.equal(x, was), "the one to come has the larger number already"


def test_the_requests_name_says_which_choice(rig, files, monkeypatch, caplog):  # noqa: F811
    """One switch for all of them: every layer's last choice is turned round by a request of its own."""
    monkeypatch.setenv(R.ENV, "edge")
    plain = _pass(rig, _batch("probe-streuung-9"))
    for layer in range(kit.L):
        for back in (0, 2):
            with caplog.at_level(logging.INFO):
                turned = _pass(rig, _batch(f"probe-edge-{layer}-{back}-ab12"))
            r = ROWS - 1 - back
            order = _logits(0, layer, ROWS).float()[r].argsort(descending=True).tolist()
            for x in range(kit.L):
                same = (plain[x].sort(-1).values == turned[x].sort(-1).values).all(-1)
                assert same.sum() == ROWS - (x == layer) and bool(same[r]) == (x != layer), (layer, back, x)
            assert set(turned[layer][r].tolist()) == set(order[:kit.K - 1]) | {order[kit.K]}
    assert sum(r.getMessage().startswith(R.MARK) for r in caplog.records) == 2 * kit.L and "the last expert chosen and the first left out change places" in caplog.text
    for name in ("probe-edge-99-0-x", "probe-edge-0-4000-x", "probe-edges-0-0", "chatcmpl-probe-edge-0-0-x"):
        assert all(torch.equal(a, b) for a, b in zip(plain, _pass(rig, _batch(name)))), name


def test_two_equal_numbers_are_told_apart_by_one_step(monkeypatch):
    x = torch.tensor([[1.0, 4.0, 3.0, 3.0, -2.0], [1.0, -4.0, -3.0, -3.0, -9.0]], dtype=torch.bfloat16)
    monkeypatch.setenv(R.ENV, "0:1:2:3,0:0:2:3")
    assert R.turn(0, x, _batch("probe-1")) == 2
    assert x[0, 3] == 3.0 and 3.0 > float(x[0, 2]) >= 2.96 and x[1, 3] == -3.0 and -3.0 > float(x[1, 2]) >= -3.04


def test_a_window_of_other_rows_takes_no_edge_and_the_reader_holds_the_ids_against_the_windows(rig, files, monkeypatch):  # noqa: F811
    """A pass in several ranges routes them one by one: what the router left behind is of one range, not of the window's rows."""
    monkeypatch.setenv("FLLIPER_FORMHP_PASS_SKETCH", "1")
    fb = _batch("probe-1")
    R.keep(_logits(0, 0, 9), torch.zeros((9, kit.K), dtype=torch.int32), fb)
    assert R.take(20) is None and R.take(9) is None, "it is taken once"
    R.keep(_logits(0, 0, 9), torch.zeros((9, kit.K), dtype=torch.int32), _batch("probe-1", mode=ForwardMode.TARGET_VERIFY))
    assert R.take(9) is None
    monkeypatch.setenv("FLLIPER_FORMHP_PASS_SKETCH", "0")
    R.keep(_logits(0, 0, 9), torch.zeros((9, kit.K), dtype=torch.int32), fb)
    assert R.take(9) is None and not R.on()
    monkeypatch.setenv("FLLIPER_FORMHP_PASS_SKETCH", "1")
    asked = _pass(rig, fb)
    (p,) = files(3)
    assert p.edge(0)[0] is not None and len(asked) == kit.L
    p.host["x"]["edge.ids"][0][0][1][3, 0] += 1
    if not (p.ids(0)[3] == p.host["x"]["edge.ids"][0][0][1][3, 0]).any():
        assert p.edge(0) == (None, None), "the edge of another window was taken for this one's"


# -- the blocks of a sparse layer --------------------------------------------------------------------------------------------------------------
def _choose(monkeypatch, rids, rows=5, keys=40, k=8, ends=None, slices=2):
    """The indexer's own choice for ``rows`` rows, two at a time -> (blocks every row chose, the sketch of the pass)."""
    from flliper.srt.layers.attention.qsa import qsa_indexer as Q

    monkeypatch.setattr(Q, "_qsa_prefill_row_chunk_size", lambda *a: slices)
    seen, real = [], Q.expand_qsa_block_indices
    monkeypatch.setattr(Q, "expand_qsa_block_indices", lambda blocks, *a, **kw: seen.append(blocks.clone()) or real(blocks, *a, **kw))
    T._HERE.p, T._HERE.batch = None, dict(head=dict(rids=list(rids)), states=[], pool=None, slots=None)
    p = T.window(True, 0, 0, 0, ROWS, 2)
    g = torch.Generator().manual_seed(5)
    q, keys_ = torch.randn(rows, 4, 16, generator=g), torch.randn(keys, 1, 16, generator=g)
    ends = torch.full((rows,), keys, dtype=torch.int32) if ends is None else torch.tensor(ends, dtype=torch.int32)
    me = types.SimpleNamespace(token_topk=4 * k, compress_ratio=4, block_topk=k, layer_id=15)
    Q.QSAIndexer.select_prefill_tokens(me, q, keys_, torch.zeros(rows, dtype=torch.int32), ends, torch.full((rows,), 4 * keys - 1), torch.full((rows,), 4 * keys))
    monkeypatch.setattr(Q, "expand_qsa_block_indices", real)
    assert not p.failed, p.failed
    T._HERE.p = T._HERE.batch = None
    return [set(x) - {-1} for x in torch.cat(seen).tolist()], p


def _kept(p, name):
    return [x for n, layer, _c, x in T._entries(p) if n == name and layer == 15]


def test_the_last_rows_blocks_and_every_blocks_number_are_kept(files, monkeypatch):  # noqa: F811
    rows, p = _choose(monkeypatch, ["somebody"], ends=[40, 40, 40, 40, 33])
    (blocks,), (scores,), (span,) = _kept(p, "blocks"), _kept(p, "scores"), _kept(p, "scores.span")
    assert blocks.shape == (1, 8) and scores.shape == (1, 40) and span.tolist() == [[0, 33]]
    order = np.argsort(-scores[0][:33], kind="stable")
    assert set(blocks[0].tolist()) == rows[-1] == set(order[:8].tolist())


@pytest.mark.parametrize("back", [0, 3])
def test_one_choice_of_a_block_turned_round(files, monkeypatch, back):  # noqa: F811
    plain, p = _choose(monkeypatch, ["probe-block-15-0-x"])                          # (without the switch the name does nothing)
    monkeypatch.setenv(R.ENV, "edge")
    turned, p1 = _choose(monkeypatch, [f"probe-block-15-{back}-x"])
    r = 4 - back
    assert [a == b for a, b in zip(plain, turned)] == [k != r for k in range(5)]
    if back == 0:
        s = _kept(p, "scores")[0][0]
        order = np.argsort(-s, kind="stable").tolist()
        assert plain[r] - turned[r] == {order[7]} and turned[r] - plain[r] == {order[8]}
        s1 = _kept(p1, "scores")[0][0]
        assert s1[order[8]] == s[order[7]] and s1[order[7]] == s[order[8]] and (np.delete(s1, order[7:9]) == np.delete(s, order[7:9])).all()
        out, into = order[2], order[20]
        monkeypatch.setenv(R.ENV, f"b15:0:{out}:{into}")
        forced, _p = _choose(monkeypatch, ["probe-streuung-3"])
        assert forced[r] == (plain[r] - {out}) | {into} and forced[:r] == plain[:r]
    monkeypatch.setenv(R.ENV, "edge")
    for rids in (["chatcmpl-1"], ["probe-block-14-0-x"], ["probe-block-15-9-x"], ["probe-edge-15-0-x"]):
        assert _choose(monkeypatch, rids)[0] == plain, rids


def test_a_row_that_sees_no_more_blocks_than_it_may_choose_has_no_choice(files, monkeypatch):  # noqa: F811
    monkeypatch.setenv(R.ENV, "edge")
    few = [40, 40, 40, 40, 8]
    assert _choose(monkeypatch, ["probe-block-15-0-x"], ends=few)[0] == _choose(monkeypatch, ["probe-streuung"], ends=few)[0]
    assert _choose(monkeypatch, ["probe-block-15-0-x"], keys=8)[0][-1] == set(range(8))


def test_the_reader_names_the_block_that_fell_out(files, monkeypatch):  # noqa: F811
    monkeypatch.setenv(R.ENV, "edge")
    ps = []
    for name in ("probe-a", "probe-b", "probe-block-15-0-x", "probe-c"):
        _rows, p = _choose(monkeypatch, [name])
        x = {}
        for n, layer, c, v in T._entries(p):
            x.setdefault(n, {}).setdefault(layer, []).append((c, v))
        ps.append(C.Pass(dict(head=dict(round=len(ps), rows=ROWS, t=0.0), x=x), {}))
    a, _s, _span = ps[0].blocks(15)
    b, s, _span = ps[2].blocks(15)
    (out,), (into,) = set(a.tolist()) - set(b.tolist()), set(b.tolist()) - set(a.tolist())
    got = C.block_changes(ps)
    assert got[0] == got[1] == got[3] == [] and got[2] == [f"layer 15: the last row lacks blocks {out} ({s[out]:.4f}, place 9); has {into} ({s[into]:.4f}, place 8)"]


def test_the_switch_is_live_and_off():
    from flliper.srt import formhp_pf2b_switches as W

    assert R.ENV in W.NAMES and not os.environ.get(R.ENV) and R.swaps() == []
