# SPDX-License-Identifier: Apache-2.0
"""formhp-pfdense-1027: FORMHP-PFDENSE splits the host's prefill dense layers per decoder-layer child (sampled).

f8e2 round 222 (8212 rows) dense_card_ms 325.2 / between_host_ms 218.2 vs formb84 round 3155 (8768
rows) 429.2 / 326.4 -- no instrument named the sub-step. CPU only: card ms = host ms off a card.
"""

from __future__ import annotations

import contextvars
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from torch import nn

from flliper.srt import formhp_pfdense as PD
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Sleep(nn.Module):
    def __init__(self, ms):
        super().__init__()
        self.ms = ms

    def forward(self, x):
        time.sleep(self.ms / 1000.0)
        return x


class Qwen4ExpLinearDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_attn = _Sleep(4)
        self.mlp = _Sleep(2)

    def forward(self, x):
        time.sleep(0.003)  # the HC mixing / prepare: a method, not a module -> "other"
        return self.mlp(self.linear_attn(x))


class Qwen4ExpAttentionDecoderLayer(Qwen4ExpLinearDecoderLayer):
    pass


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Qwen4ExpLinearDecoderLayer(), Qwen4ExpLinearDecoderLayer(), Qwen4ExpAttentionDecoderLayer()])

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


def test_a_sampled_pass_splits_the_layers_by_child_and_names_other(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFDENSE_EVERY", "2")
    out = []
    d = PD.PfDense(cuda=False, emit=out.append)
    m = _Inner()
    assert d.install(m) == 3
    assert d.begin(4096) is True
    m(torch.zeros(1))
    line = d.end(4096)
    assert line.startswith("FORMHP-PFDENSE rows=4096 layers=3 ") and out == [line]
    vals = {kv.split("=")[0]: float(kv.split("=")[1].split("/")[0]) for kv in line.split() if "/" in kv and "=" in kv}
    assert 7.0 <= vals["lin.linear_attn"] < 12.0 and 3.5 <= vals["lin.mlp"] < 8.0 and 5.0 <= vals["lin.other"] < 12.0
    assert 3.5 <= vals["attn.linear_attn"] < 8.0
    # every 2nd pass: the next one is not sampled, and an unsampled pass records nothing
    assert d.begin(4096) is False and d.end() is None
    assert d.begin(512) is False  # below MIN_ROWS


def test_wavefront_ranges_pair_their_own_intervals(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFDENSE_EVERY", "1")
    d = PD.PfDense(cuda=False, emit=lambda s: None)
    m = _Inner()
    d.install(m)
    d.begin(8192)
    # two child contexts (the wavefront's ranges) interleave the pre/post of the same module
    lin = m.layers[0].linear_attn
    ca, cb = contextvars.copy_context(), contextvars.copy_context()
    ca.run(lambda: [h for h in lin._forward_pre_hooks.values()][0](lin, ()))
    cb.run(lambda: [h for h in lin._forward_pre_hooks.values()][0](lin, ()))
    time.sleep(0.004)
    ca.run(lambda: [h for h in lin._forward_hooks.values()][0](lin, (), None))
    cb.run(lambda: [h for h in lin._forward_hooks.values()][0](lin, (), None))
    line = d.end(8192)
    assert "lin.linear_attn=" in line and d.active is False


def test_env_off_installs_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFDENSE_EVERY", "0")
    assert PD.install(_Inner()) is None
    monkeypatch.setenv("FLLIPER_FORMHP_PFDENSE_EVERY", "8")
    assert PD.every() == 8


def test_the_sampled_pass_ends_after_the_forward_not_before(monkeypatch):
    """formhp-pfgil-1028: formb156 printed ``layers_card_ms=0.0 layers_host_ms=0.0`` on every sampled pass -- the line was
    closed in ``chunk_fit_note_forward``, which the scheduler calls right after ``forward_ct += 1``, i.e. BEFORE the forward ran.
    The pass ends in ``pfdense_end`` (after ``_run_batch_forward`` returned)."""
    from types import SimpleNamespace

    from flliper.srt import formhp_scheduler_hooks as H

    monkeypatch.setenv("FLLIPER_FORMHP_PFDENSE_EVERY", "1")
    inner = _Inner()
    d = PD.PfDense(cuda=False, emit=lambda s: None)
    d.install(inner)
    monkeypatch.setattr(PD, "_PFDENSE", d)
    mode = SimpleNamespace(is_extend=lambda: True)
    batch = SimpleNamespace(forward_mode=mode, extend_num_tokens=2048, reqs=[1])
    sched = SimpleNamespace(forward_ct=1)
    assert d.begin(2048)
    H.chunk_fit_note_forward(sched, batch)  # the scheduler's call before the forward
    assert d.active  # the pass is still open
    inner(torch.zeros(2, 4))  # the forward
    line = H.pfdense_end(sched, batch)
    assert not d.active and line is not None and "layers_card_ms=0.0" not in line
