# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-HC-PROMPT): the hyper-connections of a prompt pass through layers/hc_read_prompt -- the REAL GatedResidual, the REAL decoder-layer methods, and the kernels' own PTX
(nvcc, sm_120) in flliper.test.ptx_emulator. No card.

  * a half, a layer, two layers: the stream and the mixed rows against the FP64 form and beside today's chain; in place only where the stream is the reads' own; whole and in row blocks;
  * the boot's decision: the self-test passes on the layer's own weights and refuses planted faults (with an ERROR line, today's chain goes on); the timing picks a way per width, skips a width
    the card has no room for, and never times the host;
  * the switch, at the boot and in the middle of a pass; a stage card of the pipeline prefill stays with today's chain;
  * what the launcher is called with is what the C++ launcher declares, in that order.
"""
from __future__ import annotations

import logging
import os
import pathlib
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_hc_prompt_1223 as T  # noqa: E402  -- the PTX build and the runner of qwen's kernel test
from flliper.jit_kernel import hc_prompt_basalt as K  # noqa: E402
from flliper.srt.layers import hc_read_decode as D  # noqa: E402
from flliper.srt.layers import hc_read_fused as hr  # noqa: E402
from flliper.srt.layers import hc_read_prompt as P  # noqa: E402
from flliper.srt.layers import hyperconnection as H  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=300, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

needs_nvcc = T.needs_nvcc
HS, LR = 512, 64
CPU = torch.device("cpu")
JIT = K._jit_hc_prompt_module


# ---- the loaded module, its kernels in the interpreter ------------------------------------------------------------------------------------------------------------------------
class OnHost:
    """The JIT module's launchers with the C++ launchers' parameters (test_the_calls_are_the_launchers) and grids, the kernels' PTX run on the tensors' own memory."""

    def __init__(self, ptx):
        self.ptx, self.calls = ptx, []

    def _go(self, entry, grid, threads, args, dyn=0):
        from flliper.test.ptx_emulator import Kernel

        bufs, call, seen = {}, [], {}
        for a in args:
            if isinstance(a, torch.Tensor):
                assert a.is_contiguous() and a.data_ptr() % 16 == 0
                nm = seen.get(a.data_ptr())
                if nm is None:
                    nm = seen[a.data_ptr()] = f"b{len(bufs)}"
                    bufs[nm] = a.view(torch.uint8).reshape(-1).numpy()
                call.append(nm)
            else:
                call.append(a)
        Kernel(self.ptx, entry).run(grid, threads, call, bufs, dynamic_shared=dyn)

    def hc_prompt_read(self, x, x_out, bo, inj, write, w_norm, w_inject, eps, rs, xn, inj_out):
        self.calls.append(("read", int(x.shape[0]), bool(write), x_out.data_ptr() == x.data_ptr()))
        assert not write or inj.data_ptr() != inj_out.data_ptr()
        self._go("hc_read_kernelILb%dE" % write, (x.shape[0], 1), 1024, [x, x_out if write else 0, bo if write else 0, inj if write else 0, inj_out, w_norm, w_inject, eps, rs, xn])

    def hc_prompt_silu(self, down, lo):
        n = int(down.numel())
        self._go("hc_silu_kernel", (-(-n // 256), 1), 256, [down, lo, n])

    def hc_prompt_up_mix(self, lo, w_up, x, rs, w_norm, mixed):
        self.calls.append(("mix", int(x.shape[0])))
        self._go("hc_up_mix_kernel", (mixed.shape[1] // 32, -(-int(x.shape[0]) // 128)), 256, [lo, w_up, x, rs, w_norm, mixed, int(x.shape[0])], dyn=3 * (128 + 128) * 32 * 2)

    def hc_prompt_write(self, x, bo, inj, x_out):
        self.calls.append(("write", int(x.shape[0])))
        self._go("hc_write_kernel", (-(-int(x.numel()) // 256), 1), 256, [x, x_out, bo, inj, int(x.shape[0])])


def _gr(quantized, seed=0, combine=True, monkeypatch=None):
    """The model's own module on the CPU: ``quantized`` = the Form B host's mixers (ReplicatedLinear, bf16), else nn.Linear."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: CPU)
    monkeypatch.setattr(H, "hc_mixer_formhp_fp8_on", lambda: quantized)
    cfg = H.HyperConnectionConfig(hc_count=4, hidden_size=HS, params_dtype=torch.bfloat16, hc_lowrank=LR, hc_per_branch_norm=True, rms_norm_eps=1e-6)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        gr = H.GatedResidual(cfg, use_mix=True, use_combine=combine, quant_config=None, prefix="model.layers.0.attn_hyper_connection")
    finally:
        torch.set_default_dtype(old)
    assert gr._mix_quantized is quantized
    c = T._case((HS, LR), 1, seed=seed)
    with torch.no_grad():
        gr.hc_norm.weight.copy_(c["w_norm"])
        gr.input_mix_weight_down.weight.copy_(c["w_down"])
        gr.input_mix_weight_up.weight.copy_(c["w_up"])
        if combine:
            gr.block_inject_weight.weight.copy_(c["w_inject"])
    return gr


@pytest.fixture(autouse=True)
def _as_served():
    with torch.inference_mode():
        yield


@pytest.fixture
def host(monkeypatch):
    """Prompt rows count as the card's; the kernels run here; a fresh verdict."""
    mod = OnHost(T._ptx((HS, LR)) if T._nvcc() and T._tvm_includes() else "")
    monkeypatch.setattr(K, "_jit_hc_prompt_module", lambda n, lr: mod if (n, lr) == (HS, LR) else pytest.fail(f"module for {n}, {lr}"))
    monkeypatch.setattr(P, "_prompt_rows", lambda x: x.dim() == 2 and int(x.shape[0]) > hr.MAX_ROWS)
    monkeypatch.setattr(K, "unfit", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for k, v in (("ok", None), ("why", ""), ("cells", []), ("lowrank", 0), ("launches", 0)):
        monkeypatch.setattr(P.PromptState, k, v)
    monkeypatch.delenv(P.ENV, raising=False)
    return mod


def _armed(monkeypatch, cells=None):
    monkeypatch.setattr(P.PromptState, "ok", True)
    monkeypatch.setattr(P.PromptState, "lowrank", LR)
    monkeypatch.setattr(P.PromptState, "cells", cells if cells is not None else [P.Cell(512, 2.0, 1.0, 0)])


# ---- one half -----------------------------------------------------------------------------------------------------------------------------------------------------------------
@needs_nvcc
@pytest.mark.parametrize("quantized", [True, False])
def test_the_self_test_passes_on_the_real_module(host, monkeypatch, quantized):
    gr = _gr(quantized, monkeypatch=monkeypatch)
    ok, why = P.selftest(gr, CPU, rows=(65, 150), ways=((0,), (64,)))
    assert ok, why
    assert {c[3] for c in host.calls if c[0] == "read"} == {True, False}                          # in place and beside
    print(why)


class _LikeCublas(torch.nn.Module):
    """The down product as the card gives it: every value off by up to ``rel``, and off differently at another number of rows."""

    def __init__(self, lin, rel):
        super().__init__()
        self.lin, self.weight, self.rel = lin, lin.weight, rel

    def forward(self, x):
        out = self.lin(x)[0].float()
        g = torch.Generator().manual_seed(int(x.shape[0]))
        return (out * (1.0 + self.rel * (2.0 * torch.rand(out.shape, generator=g) - 1.0))).to(torch.bfloat16), None


@needs_nvcc
def test_a_product_that_is_itself_outside_the_contract_refuses_nobody(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    gr.input_mix_weight_down = _LikeCublas(gr.input_mix_weight_down, 0.4)
    ok, why = P.selftest(gr, CPU, rows=(70, 1030), ways=((0,), (520,)))
    assert ok, why
    today = [float(v) for v in re.findall(r"\(today rms=([0-9.]+)", why)]
    assert len(today) == 6 and min(today) > D.RMS, why                                             # today's chain is outside too: that is the case
    real = P.run
    for wrong in (lambda m: m * 1.25, lambda m: m * (1.0 + 2.0 ** -5), lambda m: m.index_fill(1, torch.tensor([9]), 0.0)):
        monkeypatch.setattr(P, "run", lambda g, x, pend, block=0, f=wrong: (lambda m, r: (f(m), r))(*real(g, x, pend, block)))
        ok, why = P.selftest(gr, CPU, rows=(70,), ways=((0,),))
        assert not ok and "mixed" in why


@needs_nvcc
def test_a_way_with_todays_mean_error_is_refused(host, monkeypatch):
    """Until 23.12. the new way was allowed 1.05 times the mean error of today's chain, which is more than twice its own: a kernel that lost half its precision passed."""
    gr, real = _gr(True, monkeypatch=monkeypatch), P.run
    ok, why = P.selftest(gr, CPU, rows=(70, 300), ways=((0,),))
    assert ok, why
    new = [float(v) for v in re.findall(r"error/sigma rms=([0-9.]+)", why)]
    assert max(new) < D.RMS, why

    def lossy(g, x, pend, block=0):
        m, r = real(g, x, pend, block)
        n = torch.randn(m.shape, generator=torch.Generator().manual_seed(int(x.shape[0])))
        want, sigma = D.exact(g, r.x, False)
        return (m.double() + 2.0 * sigma * n).to(torch.bfloat16), r

    monkeypatch.setattr(P, "run", lossy)
    ok, why = P.selftest(gr, CPU, rows=(70, 300), ways=((0,),))
    assert not ok and "mixed, error / sigma" in why, why


@needs_nvcc
def test_row_blocks_are_the_whole(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    x, bo = P._stream(gr, 150, CPU, 3)
    inj = torch.randn(150, 4)
    whole, r0 = P.run(gr, x, hr.HcPending(bo, inj), 0)
    host.calls.clear()
    parts, r1 = P.run(gr, x, hr.HcPending(bo, inj), 64)
    assert [c[1] for c in host.calls if c[0] == "read"] == [50, 50, 50]
    assert torch.equal(r0.x, r1.x) and torch.allclose(r0.inj, r1.inj, rtol=1e-5)
    assert float((whole.float() - parts.float()).abs().max()) <= 2.0 ** -6 * float(whole.float().abs().max())


FAULTS = {
    "the norm forgets its one": ("v[p][e] * rs * (1.0f + bfv(", "v[p][e] * rs * (0.0f + bfv("),
    "the half goes in with the neighbour's weight": ("sigm(inj[t * HC + c] / (float) HC)", "sigm(inj[t * HC + (c ^ 1)] / (float) HC)"),
    "the dots of the neighbouring stream": ("wi + j * D + k", "wi + (j ^ 1) * D + k"),
    "a stream mixed with another's scale": ("const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};", "const float rsc[HC] = {r4.x, r4.x, r4.z, r4.w};"),
    "tokens swapped in the mix": ("const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;", "const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + (g ^ 1);"),
    "silu of the undivided product": ("const float x = bfv(lo[i]) / (float) HC;", "const float x = bfv(lo[i]);"),
}


@needs_nvcc
@pytest.mark.parametrize("name", list(FAULTS))
def test_the_self_test_refuses_a_wrong_kernel(host, monkeypatch, caplog, name):
    old, new = FAULTS[name]
    with monkeypatch.context() as m:
        m.setattr(K, "_jit_hc_prompt_module", JIT)
        host.ptx = T._build((HS, LR), "-ptx", lambda text: text.replace(old, new) if old in text else pytest.fail(old))
    gr = _gr(True, monkeypatch=monkeypatch)
    monkeypatch.setattr(P, "TEST_ROWS", (70,))
    monkeypatch.setattr(P, "selftest", lambda g, d, _real=P.selftest: _real(g, d, rows=(70,), ways=((0,),)))
    monkeypatch.setattr(P, "_formb_peer", lambda: False)
    x, bo = P._stream(gr, 70, CPU, 3)
    with caplog.at_level(logging.INFO):
        mixed, res = gr.read(x, None)
    assert P.PromptState.ok is False and any(r.levelno == logging.ERROR and "self-test FAILED" in r.getMessage() for r in caplog.records)
    assert isinstance(res, tuple) and not isinstance(res, hr.HcReadRes)                            # today's chain went on
    want, _ = gr._mix_today(x)
    assert torch.equal(mixed, want)


# ---- the layers ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _layer(monkeypatch, i, quantized=True):
    """A decoder layer's own methods around its two real GatedResiduals; attention and experts are fixed row-wise maps."""
    from flliper.srt.models import qwen4_exp as M

    class Layer(M.Qwen4ExpLayerExtensionMixin):
        def __init__(self):
            self.layer_id, self.hc_count, self.hidden_size, self.ple, self.mlp = i, 4, HS, None, None
            self.attn_hyper_connection = _gr(quantized, seed=10 * i + 1, monkeypatch=monkeypatch)
            self.mlp_hyper_connection = _gr(quantized, seed=10 * i + 2, monkeypatch=monkeypatch)

        def __call__(self, hidden_states, residual):
            fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: False))
            h, r = self._prepare_qwen4_exp_attn(hidden_states, residual, fb, ple_batch=None)
            h = (torch.tanh(h.float()) * 0.7).to(torch.bfloat16)
            h, r = self._prepare_qwen4_exp_mlp(h, r, fb)
            h = (torch.sin(h.float()) * 0.9).to(torch.bfloat16)
            return self._postprocess_qwen4_exp_layer(h, r, fb)

    monkeypatch.setattr(M, "form_a_dense_is_unsharded", lambda: True)
    return Layer()


def _pass(layers, x, capture=()):
    """Qwen4ExpModel._qwen4_layer_loop's handling of a half that is not written yet."""
    h, r, aux = x, None, []
    for i, layer in enumerate(layers):
        h, r = layer(h, r)
        if isinstance(r, hr.HcPending) and (i + 1 >= len(layers) or i in capture):
            h, r = r.apply(h), None
        if i in capture:
            aux.append(h)
    return h, r, aux


def _exact(layers, x):
    """The layers in FP64, nothing rounded in between."""
    s = x.double()
    for layer in layers:
        for gr, f in ((layer.attn_hyper_connection, lambda v: torch.tanh(v) * 0.7), (layer.mlp_hyper_connection, lambda v: torch.sin(v) * 0.9)):
            g = s.unflatten(-1, (4, -1))
            z = (g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(-2) * (1.0 + gr.hc_norm.weight.double())
            a = (z @ gr.input_mix_weight_down.weight.double().t()) / 4
            gate = torch.sigmoid((a * torch.sigmoid(a)) @ gr.input_mix_weight_up.weight.double().t())
            out = f((gate * z).unflatten(-1, (4, -1)).mean(-2))
            w = 2 * torch.sigmoid(z @ gr.block_inject_weight.weight.double().t() / 4)
            s = (g + w.unsqueeze(-1) * out.unsqueeze(-2)).flatten(-2)
    return s


@needs_nvcc
def test_two_layers_through_the_prompt_kernels_are_the_layers(host, monkeypatch):
    layers = [_layer(monkeypatch, 0), _layer(monkeypatch, 1)]
    x, _ = P._stream(layers[0].attn_hyper_connection, 70, CPU, 9)
    kept = x.clone()
    monkeypatch.setenv(P.ENV, "0")
    _armed(monkeypatch)
    old, _r, _a = _pass(layers, x)
    assert host.calls == [("write", 70)] or not host.calls, host.calls                              # today's chain asks the kernels for nothing
    monkeypatch.setenv(P.ENV, "auto")
    host.calls.clear()
    new, r, aux = _pass(layers, x, capture=(0,))
    assert r is None and torch.equal(x, kept), "the pass wrote into the stream it was given"
    # layer 0: the first read has nothing to write, the second writes beside the caller's stream; the captured layer is written apart, so layer 1 starts over
    assert [c[1:] for c in host.calls if c[0] == "read"] == [(70, False, True), (70, True, False), (70, False, True), (70, True, False)]
    assert [c for c in host.calls if c[0] == "write"] == [("write", 70), ("write", 70)]
    exact = _exact(layers, x)
    e_new, e_old = (float((s.double() - exact).abs().mean()) for s in (new, old))
    assert e_new <= 1.05 * e_old, (e_new, e_old)
    alone, _r, _a = _pass(layers[:1], x)
    assert torch.equal(aux[0], alone), "a captured layer's rows changed behind its back"


@needs_nvcc
def test_without_a_capture_the_stream_is_written_in_place(host, monkeypatch):
    layers = [_layer(monkeypatch, i) for i in range(3)]
    x, _ = P._stream(layers[0].attn_hyper_connection, 66, CPU, 9)
    _armed(monkeypatch)
    out, r, _a = _pass(layers, x)
    # nothing to write, beside, then in place to the end
    assert [c[2:] for c in host.calls if c[0] == "read"] == [(False, True), (True, False)] + [(True, True)] * 4
    exact = _exact(layers, x)
    monkeypatch.setenv(P.ENV, "0")
    old, _r, _a = _pass(layers, x)
    assert float((out.double() - exact).abs().mean()) <= 1.05 * float((old.double() - exact).abs().mean())


@needs_nvcc
def test_the_switch_may_turn_in_the_middle_of_a_layer(host, monkeypatch):
    layer = _layer(monkeypatch, 0)
    x, _ = P._stream(layer.attn_hyper_connection, 70, CPU, 2)
    _armed(monkeypatch)
    ref, r, _ = _pass([layer], x)
    real, n = P.read, [0]

    def turning(gr, s, pending):
        n[0] += 1
        return real(gr, s, pending) if n[0] % 2 == want else None

    for want in (0, 1):
        n[0] = 0
        monkeypatch.setattr(P, "read", turning)
        got, r, _ = _pass([layer], x)
        assert r is None
        assert float((got.float() - ref.float()).abs().max()) <= 2.0 ** -5 * float(ref.float().abs().max())


# ---- the boot's decision ---------------------------------------------------------------------------------------------------------------------------------------------------------
class FakeCard:
    """A stream whose launches take what ``cost`` says; ``held``: how many holds end too early."""

    def __init__(self, held=0):
        self.t, self.held, self.early = 0.0, held, False

    def hold(self, steps):
        self.early, self.held = self.held > 0, self.held - 1

    def mark(self):
        return self.t

    def passed(self, mark):
        return self.early

    def us(self, a, b):
        return b - a


def _timed(monkeypatch, card, today, new):
    def f_today(gr, x, pending):
        assert isinstance(pending.normed, torch.Tensor)
        card.t += today(int(x.shape[0]))

    def f_run(gr, x, pending, block=0):
        assert pending.own
        card.t += new(int(x.shape[0]), block)

    monkeypatch.setattr(P, "today", f_today)
    monkeypatch.setattr(P, "run", f_run)


def test_the_faster_way_is_picked_per_width(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    card = FakeCard(held=1)
    monkeypatch.setattr(P, "BLOCKS", (0, 256, 128))
    _timed(monkeypatch, card, lambda n: 100.0 + n, lambda n, b: 200.0 + n * (0.5 if b == 0 else 0.4 if b == 256 else 0.6))
    cells, said = P.timing(gr, CPU, widths=(70, 300, 1000), card=card, room=1 << 40)
    assert [(c.rows, c.new, c.block) for c in cells] == [(70, False, 0), (300, True, 0), (1000, True, 256)], said
    assert "rows=70 today 0.170 ms" in said and "-> today" in said and "blocks of 256" in said
    monkeypatch.undo()


def test_the_nearest_width_decides(monkeypatch):
    cells = [P.Cell(512, 1.0, 2.0, 0), P.Cell(2048, 2.0, 1.0, 0), P.Cell(14336, 9.0, 4.0, 2048)]
    assert [P.cell_for(n, cells).rows for n in (65, 512, 1000, 1100, 5000, 6000, 16384, 40000)] == [512, 512, 512, 2048, 2048, 14336, 14336, 14336]
    assert P.cell_for(100, []) is None


def test_a_width_without_room_is_named_and_not_timed(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    card = FakeCard()
    _timed(monkeypatch, card, lambda n: 2.0, lambda n, b: 1.0)
    room = (P.FREE_MIB << 20) + 100 * P.TIME_BYTES_PER_ROW
    cells, said = P.timing(gr, CPU, widths=(70, 101), card=card, room=room)
    assert [c.rows for c in cells] == [70] and "rows=101 not timed" in said


def test_a_figure_with_the_host_in_it_decides_nothing(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    card = FakeCard(held=99)
    _timed(monkeypatch, card, lambda n: 2.0, lambda n, b: 1.0)
    cells, said = P.timing(gr, CPU, widths=(70,), card=card, room=1 << 40)
    assert cells[0].today_us is None and cells[0].new_us is None and not cells[0].new and "today ? ms" in said


@needs_nvcc
def test_the_first_prompt_pass_decides_and_later_ones_follow(host, monkeypatch, caplog):
    gr = _gr(True, monkeypatch=monkeypatch)
    x, bo = P._stream(gr, 80, CPU, 3)
    monkeypatch.setattr(P, "selftest", lambda g, d, _real=P.selftest: _real(g, d, rows=(66,), ways=((0,),)))
    monkeypatch.setattr(P, "timing", lambda g, d: ([P.Cell(80, 3.0, 1.0, 0), P.Cell(800, 1.0, 3.0, 0)], "80: new; 800: today"))
    monkeypatch.setattr(P, "_formb_peer", lambda: False)
    with caplog.at_level(logging.INFO):
        mixed, res = gr.read(x, None)
    said = [r.getMessage() for r in caplog.records]
    assert any(P.TAG in s and "self-test PASSED" in s for s in said) and any("card time: 80: new" in s for s in said)
    assert isinstance(res, hr.HcReadRes) and res.x is x and not res.own and P.PromptState.launches == 1
    x2, _ = P._stream(gr, 500, CPU, 3)
    assert P.read(gr, x2, None) is None                                                            # today's chain is faster there
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.setattr(P, "run", lambda *a: "new")
    assert P.read(gr, x2, None) == "new"
    monkeypatch.setenv(P.ENV, "0")
    assert P.read(gr, x, None) is None


@pytest.mark.parametrize("cells", [[], [P.Cell(512, None, None, 0)]])
def test_a_boot_that_can_time_nothing_says_so_and_takes_the_new_way(host, monkeypatch, caplog, cells):
    gr = _gr(True, monkeypatch=monkeypatch)
    x, _ = P._stream(gr, 70, CPU, 3)
    monkeypatch.setattr(P, "_formb_peer", lambda: False)
    monkeypatch.setattr(P, "selftest", lambda *a: (True, "ok"))
    monkeypatch.setattr(P, "timing", lambda *a: (cells, "?"))
    monkeypatch.setattr(P, "run", lambda *a: "new")
    with caplog.at_level(logging.ERROR):
        assert P.read(gr, x, None) == "new"
    assert any("UNTIMED" in r.getMessage() for r in caplog.records)


def test_nothing_is_decided_inside_a_capture(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(P, "decide", lambda *a: pytest.fail("a self-test inside a capture"))
    x, _ = P._stream(gr, 70, CPU, 3)
    assert P.read(gr, x, None) is None and P.PromptState.ok is None


def test_a_stage_card_and_an_unfit_module_stay_with_todays_chain(host, monkeypatch, caplog):
    from flliper.srt import formhp_worker_forward as wf

    gr = _gr(True, monkeypatch=monkeypatch)
    x, _ = P._stream(gr, 70, CPU, 3)
    monkeypatch.setattr(wf, "formhp_active", lambda: True)
    monkeypatch.setattr(wf, "_HOST_RT", None)
    assert P._formb_peer() is True
    with caplog.at_level(logging.WARNING):
        assert P.read(gr, x, None) is None
    assert P.PromptState.ok is False and any("stage card" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(wf, "_HOST_RT", object())
    assert P._formb_peer() is False
    monkeypatch.setattr(wf, "formhp_active", lambda: False)
    assert P._formb_peer() is False
    monkeypatch.setattr(K, "unfit", lambda *a: "8 streams")
    assert P._fits(gr, x) == "8 streams"
    assert "bf16" in P._fits(gr, x.float())


def test_a_self_test_that_cannot_run_is_no_pass(host, monkeypatch, caplog):
    gr = _gr(True, monkeypatch=monkeypatch)
    x, _ = P._stream(gr, 70, CPU, 3)
    monkeypatch.setattr(P, "_formb_peer", lambda: False)
    monkeypatch.setattr(P, "selftest", lambda *a: (_ for _ in ()).throw(RuntimeError("out of memory")))
    with caplog.at_level(logging.ERROR):
        mixed, res = gr.read(x, None)
    assert P.PromptState.ok is False and "out of memory" in P.PromptState.why and any(r.levelno == logging.ERROR for r in caplog.records)
    assert torch.equal(mixed, gr._mix_today(x)[0])


# ---- the last mixer, the write alone, decode rows ---------------------------------------------------------------------------------------------------------------------------------
@needs_nvcc
def test_the_last_mixer_takes_the_prompt_kernels_too(host, monkeypatch):
    gr = _gr(True, combine=False, monkeypatch=monkeypatch)
    x, _ = P._stream(gr, 70, CPU, 3)
    assert P.read(gr, x, None) is None and P.PromptState.ok is None                                # it does not decide
    _armed(monkeypatch)
    got, _ = gr.mix(x)
    want, _ = gr._mix_today(x)
    assert any(c[0] == "mix" for c in host.calls)
    assert float((got.float() - want.float()).abs().max()) <= 2.0 ** -5 * float(want.float().abs().max())


@needs_nvcc
def test_the_write_alone_and_its_torch_form_agree(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    x, bo = P._stream(gr, 70, CPU, 3)
    inj = torch.randn(70, 4) * 5
    torch_form = hr.apply_pending(x, bo, inj)
    assert not host.calls
    monkeypatch.setattr(P, "APPLY_ROWS", 32)
    assert torch.equal(hr.apply_pending(x, bo, inj), torch_form)                                   # in row blocks
    _armed(monkeypatch)
    got = hr.HcPending(bo, inj, True).apply(x)
    assert host.calls == [("write", 70)] and got is not x
    assert float((got == torch_form).float().mean()) > 0.999


def test_what_the_launchers_would_refuse_goes_the_old_way(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    _armed(monkeypatch)
    x, bo = P._stream(gr, 70, CPU, 3)
    inj = torch.zeros(70, 4)
    wide, tall = torch.zeros(70, 4 * HS + 8, dtype=torch.bfloat16), torch.zeros(HS, 70, dtype=torch.bfloat16)
    for s, pend in ((wide[:, :4 * HS], None), (x, hr.HcPending(tall.t(), inj)), (x, hr.HcPending(bo.float(), inj)), (x, hr.HcPending(bo, inj.double())), (x, hr.HcPending(bo[:66], inj))):
        assert P.read(gr, s, pend) is None
    assert P.write(wide[:, :4 * HS], bo, inj) is None and P.write(x, bo.float(), inj) is None and P.write(x, tall.t(), inj) is None
    assert not host.calls
    mixed, _res = gr.read(wide[:, :4 * HS], None)                                                  # and today's chain takes it
    assert mixed.shape == (70, HS)


def test_a_decode_window_unpacks_a_pending_half_that_says_whose_stream_it_is():
    """hc_read took ``bo, inj = pending``: a third field would have ended every decode round (found by test_hc_read_csplit_1028, 23.12.)."""
    import inspect

    src = inspect.getsource(hr.hc_read)
    assert "= pending\n" not in src and "pending[0], pending[1]" in src


def test_decode_rows_never_come_here(host, monkeypatch):
    gr = _gr(True, monkeypatch=monkeypatch)
    monkeypatch.setattr(P, "decide", lambda *a: pytest.fail("a decode window"))
    x, _ = P._stream(gr, 64, CPU, 3)
    assert P.read(gr, x, None) is None
    hr.HcPending(x[:, :HS], torch.zeros(64, 4)).apply(x)
    assert not host.calls


# ---- names ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_calls_are_the_launchers():
    """The stand-in's parameters are the C++ launcher's, by name and in order; what Python passes goes to the parameter it is meant for."""
    import inspect

    src = (pathlib.Path(K.__file__).parent / "csrc" / "hc" / "hc_prompt_basalt.cuh").read_text(encoding="utf-8")
    for fn in ("hc_prompt_read", "hc_prompt_silu", "hc_prompt_up_mix", "hc_prompt_write"):
        decl = re.search(r"\nvoid %s\((.*?)\) \{" % fn, src, re.S).group(1)
        assert [p.split()[-1] for p in decl.split(",")] == list(inspect.signature(getattr(OnHost, fn)).parameters)[1:], fn


def test_the_switch_is_registered_for_the_boot_and_the_running_server():
    from flliper.srt import formhp_pf2b_switches as S
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_HC_PROMPT.get() == "auto" and P.ENV in S.NAMES
    for v, w in (("0", "0"), ("off", "0"), ("1", "1"), ("auto", "auto"), ("", "auto")):
        os.environ[P.ENV] = v
        try:
            assert P.way() == w
        finally:
            del os.environ[P.ENV]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
