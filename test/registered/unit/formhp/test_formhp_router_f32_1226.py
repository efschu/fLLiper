# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUTER-F32 (qwen-1226): the switch between scores rounded to BF16 and scores as they were summed, in the two places the router runs, in a running server.

  * the fused kernel (Triton's interpreter runs the real source): off it writes bit for bit what it wrote, on the same sums unrounded, in every form of its router phase; nothing else of the read moves; the word that says which
    is nobody's to reset, a workspace that is made later has it, too;
  * the route step from Python: off the model's own router, on the same product with a float32 result; a router it does not know stays as it is;
  * whom it picks: of two experts one step of BF16 cannot tell apart, the larger one and not the one with the lower number;
  * a recorded prompt pass is replayed only while the switch stands as it stood; the scheduler tells the recorded rounds in front of a launch, once a change."""
from __future__ import annotations

import ast
import inspect
import logging
import os
import subprocess
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers import hc_read_fused as hr  # noqa: E402
from flliper.srt.layers.moe import formhp_router_f32 as rf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))
BF = torch.bfloat16


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(rf.ENV, raising=False)
    monkeypatch.setitem(rf._ST, "told", False), monkeypatch.setitem(rf._ST, "recorded", None), monkeypatch.setitem(rf._ST, "wrong", "")
    monkeypatch.setattr(hr.HcReadState, "work", {}), monkeypatch.setattr(hr.HcReadState, "router_f32", False)


# -- the kernel -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
_CODE = """
    import torch
    from flliper.srt.layers import hc_read_fused as hr
    DT = torch.bfloat16
    def q(w):
        s = (w.abs().amax(1) / 448.0).float()
        return (w / s[:, None]).to(torch.float8_e4m3fn), s
    g = torch.Generator().manual_seed(1226)
    hc, h, L, NE = 4, 512, 64, 64
    wd, sd = q(torch.randn(L, hc * h, generator=g) * 0.02); wu, su = q(torch.randn(hc * h, L, generator=g) * 0.3)
    nw, wi = (torch.randn(hc * h, generator=g) * 0.1).to(DT), (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
    wr, wg = (torch.randn(NE, h, generator=g) * 0.05).to(DT), (torch.randn(1, h, generator=g) * 0.05).to(DT)
    def read(x, **v):
        return hr.hc_read(x, None, nw, wd, sd, wu, su, wi, hc, h, 1e-6, native=False, router_w=wr, gate_w=wg, top_k=10, renormalize=True, **v)
    def copy(o):
        return {k: getattr(o, k).clone() for k in ("x", "mixed", "inj", "ids", "weights", "gate_sh", "logits")}
    def pick(lg):
        return lg.topk(10, dim=-1).indices.sort(-1).values
    out = []
    for T, v in ((6, dict(rowchunk=False, router_splits=1)), (6, dict(rowchunk=True, router_splits=1)), (20, dict(rowchunk=True, router_splits=2)), (20, dict(rowchunk=False, router_splits=2, dfast=True))):
        x = torch.randn(T, hc * h, generator=g).to(DT)
        off = copy(read(x, **v)); told = hr.set_router_f32(True); on = copy(read(x, **v)); again = copy(read(x, **v))
        hr.set_router_f32(False); back = copy(read(x, **v)); clean = hr.counters_clean("cpu")[0]
        cut = lambda t: (t.view(torch.int32) & ~0xFFFF).view(torch.float32)                     # (to BF16 the interpreter cuts off where a card rounds to the nearest)
        out.append((told, all(torch.equal(off[k], back[k]) for k in off), torch.equal(off["logits"], cut(off["logits"])), torch.equal(cut(on["logits"]), off["logits"]),
                    int((on["logits"] != off["logits"]).sum()) > T * NE // 2, all(torch.equal(on[k], off[k]) for k in ("x", "mixed", "inj", "gate_sh")), torch.equal(on["logits"], again["logits"]),
                    torch.equal(on["ids"].long().sort(-1).values, pick(on["logits"])), clean))
    hr.set_router_f32(True); hr.HcReadState.work.clear(); late = copy(read(x, **v))
    out.append(torch.equal(late["logits"], on["logits"]))
    print("RES", out)
"""


def test_the_fused_kernel_in_every_form_of_its_router_phase():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(_CODE)], env=env, capture_output=True, text=True, timeout=1500)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert lines, p.stdout[-1500:] + p.stderr[-3000:]
    got = ast.literal_eval(lines[0][4:])
    names = ("workspaces told", "off again = off, all of it", "off is rounded", "on, rounded, is off", "on is finer", "the rest of the read is untouched", "it stays on", "picked from what it wrote", "counters clean")
    for k, form in enumerate(got[:-1]):
        assert form[0] >= 1 and all(form[1:]), (k, dict(zip(names, form)))
    assert got[-1], "a workspace made while it is on"


# -- the route step from Python --------------------------------------------------------------------------------------------------------------------------------------------------------------
class _Gate(torch.nn.Module):
    def __init__(self, w, bias=None):
        super().__init__()
        self.weight, self.bias, self.calls = torch.nn.Parameter(w, requires_grad=False), bias, 0

    def forward(self, x):
        self.calls += 1
        return torch.nn.functional.linear(x.float(), self.weight.float()).to(self.weight.dtype), None


def _rows(n=40, h=64, e=32, seed=3):
    g = torch.Generator().manual_seed(seed)
    return _Gate((torch.randn(e, h, generator=g) * 0.2).to(BF)), torch.randn(n, h, generator=g).to(BF)


def test_the_route_step_rounds_or_does_not(monkeypatch):
    gate, h = _rows()
    off = rf.scores(gate, h)
    assert off.dtype == BF and gate.calls == 1
    monkeypatch.setenv(rf.ENV, "1")
    on = rf.scores(gate, h)
    assert on.dtype == torch.float32 and gate.calls == 1 and torch.equal(on.to(BF), off) and not torch.equal(on, off.float())
    for other in (_Gate(gate.weight.data, bias=torch.zeros(32)), _Gate(gate.weight.data.float())):
        assert rf.scores(other, h if other.weight.dtype == BF else h.float()).dtype == other.weight.dtype and other.calls == 1, "a router with a bias or another dtype is computed by itself"


def test_of_two_that_bf16_cannot_tell_apart_the_larger_one_gets_in(monkeypatch):
    from flliper.srt import formhp_worker_forward as fw

    w = torch.zeros(12, 64, dtype=BF)
    w[:, 0] = torch.tensor([5.0, 4.9375, 4.875, 4.8125, 4.75, 4.6875, 4.625, 4.5625, 4.5, 3.0, 3.0, 1.0])
    w[10, 1] = 2.0 ** -9                                                                     # expert 10 beats expert 9 by less than the step of BF16 at 3 (2 ** -6)
    h = torch.zeros(1, 64, dtype=BF)
    h[0, 0] = h[0, 1] = 1.0

    class TopK:
        topk_config, layer_id = types.SimpleNamespace(top_k=10), 0

        def __call__(self, _h, logits):
            p = torch.softmax(logits.float(), -1)
            order = sorted(range(12), key=lambda e: (-float(logits[0, e]), e))[:10]              # (a tie: the lowest number)
            return types.SimpleNamespace(topk_ids=torch.tensor([order]), topk_weights=p[:, order])

    mlp = types.SimpleNamespace(gate=_Gate(w), topk=TopK())
    assert sorted(fw._default_route(mlp, h, None)[0][0].tolist()) == list(range(10))
    monkeypatch.setenv(rf.ENV, "1")
    assert sorted(fw._default_route(mlp, h, None)[0][0].tolist()) == [*range(9), 10]


# -- what is recorded ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_recorded_prompt_pass_is_replayed_as_it_was_recorded(monkeypatch):
    from flliper.srt import formhp_pfgraph as pfg

    gate, h = _rows()
    assert rf.replays(), "nothing recorded: nothing to say against it"
    monkeypatch.setattr(rf, "_capturing", lambda: True)
    rf.scores(gate, h)
    monkeypatch.setattr(rf, "_capturing", lambda: False)
    assert rf.replays()
    monkeypatch.setenv(rf.ENV, "1")
    rf.scores(gate, h)
    assert not rf.replays(), "a pass from Python does not change what is recorded"
    monkeypatch.setenv(rf.ENV, "0")
    assert rf.replays()
    src = inspect.getsource(pfg)
    body = src[src.index("def _pf_eager_reason"):]
    assert body.index("if not replay_on():") < body.index("if not _router_f32.replays():") < body.index("return None")


def test_the_scheduler_tells_the_recorded_rounds_once_a_change(monkeypatch, caplog):
    from flliper.srt import formhp_scheduler_hooks as hooks

    hr._workspace("cpu", 16, 512, 64, 64, allocate=True), hr._workspace("cpu", 16, 512, 64, 0, allocate=True)
    word = lambda ne: int(hr.HcReadState.work[("cpu", 16, 512, 64, ne, BF)]["cnt"][hr.ROUTER_F32_WORD])  # noqa: E731
    sched = types.SimpleNamespace(forward_ct=1)
    batch = types.SimpleNamespace(reqs=[], forward_mode=types.SimpleNamespace(is_extend=lambda: False))
    monkeypatch.setattr(hooks._probes, "note_batch", lambda b: None)
    calls = []
    real = hr.set_router_f32
    monkeypatch.setattr(hr, "set_router_f32", lambda y: calls.append(y) or real(y))
    with caplog.at_level(logging.INFO, logger=rf.logger.name):
        hooks.chunk_fit_note_forward(sched, batch)
        assert not calls and word(64) == 0
        monkeypatch.setenv(rf.ENV, "1")
        for _ in range(3):
            hooks.chunk_fit_note_forward(sched, batch)
        assert calls == [True] and word(64) == 1 and word(0) == 0, "the read of an attention layer has no router"
        monkeypatch.delenv(rf.ENV)
        hooks.chunk_fit_note_forward(sched, batch)
    assert calls == [True, False] and word(64) == 0
    assert ["ON" in r.getMessage() for r in caplog.records if rf.MARK in r.getMessage()] == [True, False] and "1 workspaces" in caplog.text


def test_the_boot_s_self_test_has_the_last_word(monkeypatch, caplog):
    gate, h = _rows()
    monkeypatch.setenv(rf.ENV, "1")
    assert rf.on()
    rf.note_selftest("rows=8: scores vs fp64 tol_use=3.1")
    assert not rf.on() and rf.scores(gate, h).dtype == BF and not rf.follow(), "neither of the two places: they pick alike"
    assert "SELFTEST FAILED (rows=8" in caplog.text
    rf.note_selftest("")
    assert rf.on() and rf.follow()


@pytest.mark.parametrize("fault, says", [(None, ""), ("word", "scores vs fp64"), ("sum", "scores vs fp64"), ("pick", "top-k vs today's"), ("declined", "declined")])
def test_what_the_self_test_finds(fault, says):
    """``_f32_scores_wrong`` over a stand-in of the read: the sums, the word, the pick."""
    g = torch.Generator().manual_seed(9)
    x, w = torch.randn(8, 256, generator=g).to(BF), (torch.randn(40, 256, generator=g) * 0.2).to(BF)
    hr._workspace("cpu", 16, 512, 64, 40, allocate=True)
    ref, sab = x.double() @ w.double().t(), x.double().abs() @ w.double().abs().t()

    def topk(_m, lg):
        p, ids = torch.softmax(lg.float(), -1).topk(10, dim=-1)
        return ids.to(torch.int32), p / p.sum(-1, keepdim=True)

    def read():
        on = all(int(ws["cnt"][hr.ROUTER_F32_WORD]) for ws in hr.HcReadState.work.values())
        lg = x.float() @ w.float().t()
        lg = lg * (1 + 1e-4) if fault == "sum" else lg
        lg = lg if on and fault != "word" else lg.to(BF).float()
        ids, wt = topk(None, -lg if fault == "pick" else lg)
        return None if fault == "declined" else types.SimpleNamespace(logits=lg, ids=ids, weights=wt, mixed=x)

    why, _use = hr._f32_scores_wrong(read, ref, sab, topk)
    assert (says in why and bool(why) == bool(says)) and not hr.HcReadState.router_f32
    assert all(int(ws["cnt"][hr.ROUTER_F32_WORD]) == 0 for ws in hr.HcReadState.work.values()), "the word is back where it was"


def test_the_word_is_none_of_the_phases(monkeypatch):
    src = inspect.getsource(hr)
    used = {int(n) for n in __import__("re").findall(r"CNT \+ (\d+)\b", src)}
    assert hr.ROUTER_F32_WORD not in used and hr.ROUTER_F32_WORD < 16 and used <= set(range(8)) | {16, 32}
    assert "ROUTER_F32_WORD: tl.constexpr = %d," % hr.ROUTER_F32_WORD in src


def test_a_forced_choice_works_on_unrounded_scores(monkeypatch):
    """FORMHP-ROUTE-SWAP changes the scores in front of the pick: in float32, too."""
    from flliper.srt import formhp_route_edge as edge

    row = torch.tensor([3.0, 2.0000002, 2.0, 1.0], dtype=torch.float32)
    edge._change(row, torch.tensor([1, 2]))
    assert row.dtype == torch.float32 and row[2] > row[1] and row[[0, 3]].tolist() == [3.0, 1.0]
