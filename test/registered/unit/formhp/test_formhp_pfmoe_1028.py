# SPDX-License-Identifier: Apache-2.0
"""formhp-pfmoe-1028: FORMHP-PFDENSE names the Form B MoE window (moe.window) and the rest of ``other`` without it.

formb164 PFDENSE: ``mlp`` never appeared -- the host's MoE window is a method call inside the decoder layer, no child module's
forward, so it sat in ``lin.other`` / ``attn.other`` (1718-2214 / 481-852 card ms a pass) together with the HC mixing. The window
(FormhpHostRuntime.moe_forward) now opens an explicit span. CPU only: card ms = host ms off a card.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from torch import nn

from flliper.srt import formhp_pfdense as PD


class _Sleep(nn.Module):
    def __init__(self, ms):
        super().__init__()
        self.ms = ms

    def forward(self, x):
        time.sleep(self.ms / 1000.0)
        return x


class Qwen4ExpLinearDecoderLayer(nn.Module):
    def __init__(self, pfd):
        super().__init__()
        self.linear_attn = _Sleep(2)
        self.pfd = pfd

    def forward(self, x):
        time.sleep(0.002)  # HC mixing: a method -> other_ex_moe
        tok = self.pfd.span_begin()
        time.sleep(0.008)  # the Form B MoE window: a method, no module
        self.pfd.span_end(tok)
        return self.linear_attn(x)


class _Inner(nn.Module):
    def __init__(self, pfd):
        super().__init__()
        self.layers = nn.ModuleList([Qwen4ExpLinearDecoderLayer(pfd) for _ in range(3)])

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


def _vals(line):
    return {kv.split("=")[0]: float(kv.split("=")[1].split("/")[0]) for kv in line.split() if "/" in kv and "=" in kv}


def test_moe_window_is_its_own_entry_and_other_ex_moe_is_the_rest(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFDENSE_EVERY", "1")
    d = PD.PfDense(cuda=False, emit=lambda s: None)
    m = _Inner(d)
    d.install(m)
    assert d.begin(4096)
    m(torch.zeros(1))
    v = _vals(d.end(4096))
    assert 22.0 <= v["moe.window"] < 40.0
    assert 4.5 <= v["other_ex_moe"] < 15.0
    assert v["lin.other"] >= v["moe.window"]


def test_span_outside_a_sampled_pass_records_nothing():
    d = PD.PfDense(cuda=False, emit=lambda s: None)
    assert d.span_begin() is None
    d.span_end(None)
    assert d._rec == []


def test_host_moe_forward_opens_the_span(monkeypatch):
    """FormhpHostRuntime.moe_forward wraps _window in the instrument's span (source contract: no runtime rig on CPU)."""
    import inspect

    from flliper.srt import formhp_worker_forward as WF

    src = inspect.getsource(WF.FormhpHostRuntime.moe_forward)
    assert "span_begin()" in src and "span_end(tok)" in src
    assert src.index("span_begin()") < src.index("self._window(") < src.index("span_end(tok)")
