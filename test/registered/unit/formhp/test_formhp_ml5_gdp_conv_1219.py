# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p4): the GDP mixer's PREFILL convolution goes through the runtime's kernel (``causal_conv1d_fn``, the one the GDN and
Mamba backends call) instead of the written-out float32 torch chain.

Why: the chain holds four float32 [T, 16 896] tensors at once -- device 19.12. ``FORMHP-PF-LAYERMEM rows=2082 ...
peak_over_start=733 MiB (0.352/row) ... physics=0.05-0.15 MiB/row verdict=above_physics`` -- and that peak is what the chunk fit
prices: Mistral's prefill ran in chunks of ~2 000 of 4 096 rows, and a pass costs ~0.6 s whatever its width between 1 989 and 2 245
rows.

The kernel itself needs a card (Triton); its arithmetic against the chain is measured there (``karte/prefill/nc_conv.py``). Pinned
here, on the CPU, is everything around it -- with the kernel's CONTRACT as a torch stand-in (channel-last rows, float32 taps, the
pool's conv-state layout [line, C, width - 1] read as the initial state and left as the new one):

* the mixer's output and the conv tail it leaves are the torch chain's, bit for bit, for a fresh sequence, a continued one, a
  sequence shorter than the tail, and a sequence cut into parts (what a tracked prefill does);
* the call: rows handed over transposed WITHOUT a copy, taps in float32 (a bfloat16 tap would round every product), one state line,
  ``has_initial_state`` = whether a tail exists, the lengths as host numbers;
* off a card, in float32, or with FLLIPER_ML5_GDP_CONV_KERNEL=0 the chain runs (what every other CPU test of the model runs).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
import nc_ref as R  # noqa: E402

from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.layers.attention.mamba import causal_conv1d as CC  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _standin(calls):
    """``causal_conv1d_fn``'s contract in torch (one sequence): x (C, T) channel-last, weight (C, width), conv_states [lines, C,
    width - 1] = the last inputs before x (read when has_initial_state, zeros otherwise) and afterwards the last inputs incl. x;
    each product in the wider type of row and tap, float32 sum in tap order, SiLU, stored in x's dtype."""

    def fn(x, weight, bias, query_start_loc=None, cache_indices=None, has_initial_state=None, conv_states=None, activation="silu",
           **kw):
        calls.append(dict(x=x, weight=weight, bias=bias, qsl=query_start_loc.tolist(), idx=cache_indices.tolist(),
                          init=has_initial_state.tolist(), lines=tuple(conv_states.shape), activation=activation, kw=dict(kw)))
        c, t = x.shape
        width = weight.shape[1]
        line = conv_states[int(cache_indices[0])]
        prior = line.to(x.dtype) if bool(has_initial_state[0]) else torch.zeros_like(line, dtype=x.dtype)
        seq = torch.cat((prior, x), dim=1)                               # (C, width - 1 + T)
        wide = torch.promote_types(x.dtype, weight.dtype)
        acc = torch.zeros(c, t, dtype=torch.float32)
        for j in range(width):
            acc = acc + (seq[:, j:j + t].to(wide) * weight[:, j:j + 1].to(wide)).float()
        line.copy_(seq[:, -(width - 1):].to(line.dtype))
        out = torch.empty_like(x)            # as the kernel's wrapper: x's strides (channel-last), so out.T is contiguous [T, C]
        out.copy_(F.silu(acc))               # the card kernel's own SiLU (x / (1 + exp(-x))) is measured there, against the chain
        return out

    return fn


@pytest.fixture
def mixer():
    torch.manual_seed(9)
    cfg = mistral_large_5_config_from_params(R.small_params())
    model = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    M.load_checkpoint(model, R.random_weights(R.small_params(), seed=11).items())
    blk = next(model.blocks[str(i)] for i in model.block_ids if isinstance(model.blocks[str(i)].mixer, M.GDPMixer))
    return cfg, blk.mixer


def _run(mix, x, parts, kernel, monkeypatch, calls=None):
    monkeypatch.setattr(M, "_gdp_conv_kernel_ok", lambda raw: kernel)
    if kernel:
        monkeypatch.setattr(CC, "causal_conv1d_fn", _standin(calls if calls is not None else []))
    state, outs, a = {}, [], 0
    with torch.no_grad():
        for n in parts:
            outs.append(mix(x[a:a + n], state))
            a += n
    return torch.cat(outs), state


@pytest.mark.parametrize("parts", [(40,), (1, 2, 37), (16, 24), (2,), (3, 1, 1, 35)])
def test_the_kernel_route_is_the_chain_bit_for_bit(mixer, monkeypatch, parts):
    cfg, mix = mixer
    x = torch.randn(sum(parts), cfg.hidden_size)
    ref, st_ref = _run(mix, x, parts, False, monkeypatch)
    calls = []
    got, st = _run(mix, x, parts, True, monkeypatch, calls)
    assert len(calls) == len(parts)
    # the convolution itself: the two routes on the same rows and tail, bit for bit (fresh and continued)
    monkeypatch.setattr(CC, "causal_conv1d_fn", _standin([]))
    raw = torch.randn(max(parts), cfg.gdp_conv_dim)
    for tail in (None, torch.randn(cfg.linear_conv_kernel_dim - 1, cfg.gdp_conv_dim)):
        (mk, tk), (mc, tc) = mix._conv_kernel(raw, tail), mix._conv_chain(raw, tail)
        assert torch.equal(mk, mc) and torch.equal(tk, tc) and mk.is_contiguous() and mk.shape == raw.shape
    # and the mixer around it (what follows the convolution reads the same values)
    assert (got - ref).abs().max() <= 1e-5 * ref.abs().max()
    assert torch.equal(st["conv"], st_ref["conv"]) and st["conv"].shape == (cfg.linear_conv_kernel_dim - 1, cfg.gdp_conv_dim)
    assert (st["S"] - st_ref["S"]).abs().max() <= 1e-5 * st_ref["S"].abs().max().clamp_min(1e-6)
    # parts or one pass: the same sequence (the kernel route carries the tail exactly as the chain does)
    whole, _ = _run(mix, x, (sum(parts),), True, monkeypatch)
    assert (whole - got).abs().max() < 1e-4


def test_the_call_hands_over_rows_without_a_copy_and_float32_taps(mixer, monkeypatch):
    cfg, mix = mixer
    x = torch.randn(12, cfg.hidden_size)
    calls = []
    _run(mix, x, (5, 7), True, monkeypatch, calls)
    c, w = cfg.gdp_conv_dim, cfg.linear_conv_kernel_dim
    first, second = calls
    assert tuple(first["x"].shape) == (c, 5) and tuple(second["x"].shape) == (c, 7)
    assert first["x"].stride(0) == 1 and first["x"].stride(1) == c            # channel-last: the [T, C] rows where they are
    assert first["weight"].dtype == torch.float32 and tuple(first["weight"].shape) == (c, w) and first["weight"].is_contiguous()
    assert first["weight"] is second["weight"]                                # built once a mixer
    assert first["bias"] is None and first["activation"] == "silu"
    assert first["lines"] == (1, c, w - 1) and first["idx"] == [0]
    assert first["init"] == [False] and second["init"] == [True]              # a fresh sequence starts from the empty tail
    assert first["qsl"] == [0, 5] and first["kw"] == {"seq_lens_cpu": [5]} and second["kw"] == {"seq_lens_cpu": [7]}
    taps = torch.cat((mix.q_conv1d, mix.k_conv1d, mix.v_conv1d), 0).float()
    assert torch.equal(first["weight"], taps)


def test_a_bf16_tap_would_round_every_product(mixer):
    """Why the taps go over in float32: the kernel multiplies in the wider type of row and tap. bf16 x bf16 is rounded to bf16 before
    the float32 sum -- not the chain's arithmetic."""
    torch.manual_seed(1)
    x = torch.randn(64, 200).to(torch.bfloat16)                               # (C, T)
    w = torch.randn(64, 4).to(torch.bfloat16)
    line = torch.zeros(1, 64, 3, dtype=torch.bfloat16)
    args = dict(query_start_loc=torch.tensor([0, 200]), cache_indices=torch.tensor([0]), has_initial_state=torch.tensor([False]))
    a = _standin([])(x, w.float(), None, conv_states=line.clone(), **args)
    b = _standin([])(x, w, None, conv_states=line.clone(), **args)
    seq32 = torch.cat((torch.zeros(64, 3), x.float()), 1)
    chain = sum(seq32[:, j:j + 200] * w.float()[:, j:j + 1] for j in range(4))
    chain = F.silu(chain).to(torch.bfloat16)
    assert (a != chain).float().mean() < 0.01                                 # float32 taps: the chain (sigmoid's last bit apart)
    assert (b != chain).float().mean() > 0.05                                 # bfloat16 taps: another number in many places


def test_the_chain_runs_off_a_card_in_float32_and_with_the_switch_off(monkeypatch):
    assert M.GDP_CONV_KERNEL is True                                          # new functions default ON
    cpu_bf16 = torch.zeros(2, 4, dtype=torch.bfloat16)
    assert not M._gdp_conv_kernel_ok(cpu_bf16)                                # no card: the chain
    fake = type("T", (), {"is_cuda": True, "dtype": torch.float32})()
    assert not M._gdp_conv_kernel_ok(fake)                                    # float32 model (the reference tests): the chain
    fake.dtype = torch.bfloat16
    assert M._gdp_conv_kernel_ok(fake)
    monkeypatch.setattr(M, "GDP_CONV_KERNEL", False)
    assert not M._gdp_conv_kernel_ok(fake)
