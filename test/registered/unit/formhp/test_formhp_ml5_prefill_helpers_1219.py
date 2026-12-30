# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p1): the Form B host's prefill helpers on Mistral Large 5 -- FORMHP-PFDENSE and FORMHP-L2PF walk the model's layers.

The standing Mistral server (boot 19.12., 4338ea578f) said ``FORMHP-PFDENSE install failed: AttributeError: '_FormbLayerView'
object has no attribute 'register_forward_pre_hook'`` and ``FORMHP-L2PF OFF: AttributeError: '_FormbLayerView' object has no attribute
'named_parameters' -- the windows keep the old order``: the model's Form B view ``layers`` is one plain object per MoE ordinal (28 over
40 blocks), both helpers were written against a decoder stack of modules. The helpers stay what they are; the model publishes

* ``decoder_layers`` -- the blocks themselves (what FORMHP-PFDENSE hooks, all of them, also the ones without a MoE), and
* per view the blocks that run from the previous MoE window to this one, as ``named_parameters()`` in the order the pass reads them
  (what FORMHP-L2PF prefetches after the previous window).

CPU, a small random model (``nc_ref.small_params``: blocks gdp+dense | gdp | attn+moe | gdp+moe | gdp | attn+moe | gdp+dense).
"""

from __future__ import annotations

import contextlib
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
import nc_ref as R  # noqa: E402

from flliper.srt import formhp_pfdense as PD  # noqa: E402
from flliper.srt.configs.mistral_large_5 import FFN_MOE, mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _model():
    torch.manual_seed(3)
    cfg = mistral_large_5_config_from_params(R.small_params())
    model = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    moe_blocks = [int(i) for i in model.block_ids if model.blocks[str(i)].spec.ffn == FFN_MOE]
    tiers = [nn.Identity() for _ in moe_blocks]
    views = M.formb_layer_views(model, moe_blocks, tiers)
    return cfg, model, moe_blocks, tiers, views


def test_a_view_is_the_blocks_from_the_previous_moe_window_to_its_own():
    _cfg, model, moe_blocks, tiers, views = _model()
    assert moe_blocks == [2, 3, 5] and model.block_ids == list(range(7))
    assert [[i for i, _b in v.span] for v in views] == [[0, 1, 2], [3], [4, 5]]
    assert model.layers is views and model.start_layer == 0
    # what the construction walks (form_a_moe_blocks: layer.mlp.experts) is untouched
    assert [v.mlp.experts for v in views] == tiers and [v.mlp.moe for v in views] == [model.blocks[str(b)].moe for b in moe_blocks]
    # the stack itself: every block, also the ones without a MoE and the ones after the last MoE window
    assert model.decoder_layers == [model.blocks[str(i)] for i in range(7)]
    assert not any(isinstance(v, nn.Module) for v in views)        # a view registers nothing in the module tree (no parameter twice)


def test_a_views_parameters_are_its_blocks_parameters_in_pass_order():
    _cfg, model, _moe_blocks, _tiers, views = _model()
    got = [(n, id(p)) for n, p in views[0].named_parameters()]
    want = [(f"blocks.{i}.{n}", id(p)) for i in (0, 1, 2) for n, p in model.blocks[str(i)].named_parameters()]
    assert got == want and len(got) > 30
    assert all(n.startswith("blocks.3.") for n, _p in views[1].named_parameters())
    names2 = [n for n, _p in views[2].named_parameters()]
    first5 = next(i for i, n in enumerate(names2) if n.startswith("blocks.5."))
    assert all(n.startswith("blocks.4.") for n in names2[:first5]) and all(n.startswith("blocks.5.") for n in names2[first5:])
    # every parameter of the blocks up to the last MoE block is in exactly one view
    seen = [id(p) for v in views for _n, p in v.named_parameters()]
    assert len(seen) == len(set(seen)) == sum(1 for i in range(6) for _ in model.blocks[str(i)].parameters())


@pytest.fixture
def P(monkeypatch):
    from flliper.srt import formhp_l2pf as p

    for k in ("FLLIPER_FORMHP_L2PF", "FLLIPER_FORMHP_L2PF_MIB", "FLLIPER_FORMHP_L2PF_CTAS", "FLLIPER_FORMHP_L2PF_MIN_KIB"):
        monkeypatch.delenv(k, raising=False)
    p.reset_for_tests()
    yield p
    p.reset_for_tests()


@pytest.mark.parametrize("forked", [True, False])
def test_what_the_card_reads_behind_a_wait_comes_first(monkeypatch, forked):
    """nemochonk-422b-1224: the way back of the window that waited, then the next ordinal's blocks; in a forked window the router and the way down in front of the mixer."""
    from flliper.srt import formhp_window_fork as fork

    monkeypatch.setattr(fork, "on", lambda: forked)
    _cfg, model, _moe, _tiers, views = _model()
    names = [n for n, _t in views[2].l2pf_reading(views[1])]
    assert names[0] == "blocks.3.moe.up_proj" and not any(n.startswith("blocks.3.") for n in names[1:]) and "blocks.5.moe.up_proj" not in names
    own = [f"blocks.{i}.{n}" for i in (4, 5) for n, _p in model.blocks[str(i)].named_parameters() if n != "moe.up_proj"]
    assert sorted(names[1:]) == sorted(own), "every weight of its own blocks once"
    five = [n[len("blocks.5."):] for n in names if n.startswith("blocks.5.")]
    assert [n for n in names if n.startswith("blocks.4.")] == own[: len(own) - len(five)] and all(n.startswith("blocks.4.") for n in names[1: 1 + len(own) - len(five)]), "the block before it as it is registered"
    if forked:
        assert five[:2] == ["moe.gate", "moe.down_proj"] and five[2:] == [n[len("blocks.5."):] for n in own if n.startswith("blocks.5.") and not n.endswith(("moe.gate", "moe.down_proj"))]
    else:
        assert five == [n[len("blocks.5."):] for n in own if n.startswith("blocks.5.")]
    by_name = dict(views[2].l2pf_reading(views[1]))
    assert by_name["blocks.3.moe.up_proj"].data_ptr() == model.blocks["3"].moe.up_proj.data_ptr() and by_name["blocks.5.moe.gate"].data_ptr() == model.blocks["5"].moe.gate.data_ptr()
    assert [n for n, _t in views[0].l2pf_reading(None)][0].startswith("blocks.0.")


@pytest.mark.parametrize("at_tail", [True, False])
def test_l2pf_arms_on_the_views_and_prefetches_the_next_blocks_first_bytes(P, monkeypatch, caplog, at_tail):
    """The real ``install`` + ``_prepare`` + ``before_tail`` / ``after_window`` over the model's views (kernel and streams are stand-ins): what the
    standing server refused with the AttributeError. At window o the ranges are the first bytes of the blocks that run before window o + 1, the
    routed experts' (empty) host parameters and the small tensors skipped. ``at_tail`` (qwen-v100-1223, the default): the fork right before the
    window's tail wait, at the most a third of the L2; else behind the window, the fixed budget."""
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF_AT_TAIL", "1" if at_tail else "0")
    _cfg, model, _moe_blocks, _tiers, views = _model()
    for v in views:                                                  # the Form B host: the routed experts live in the tier modules
        for n in M._TIER_FIELD:
            if n in v.mlp.moe._parameters:
                v.mlp.moe._parameters[n] = nn.Parameter(torch.empty(0, dtype=v.mlp.moe._parameters[n].dtype), requires_grad=False)
    assert P.install(model, [0, 1, 2]) == 3
    log = []

    class S:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            log.append(("wait", self.name, other.name))

    class K:
        @staticmethod
        def load():
            log.append(("load",))

        @staticmethod
        def prefetch(ranges, n, ctas):
            log.append(("pf", [(int(ranges[i, 0]), int(ranges[i, 1])) for i in range(int(n))]))

        AHEAD_RANGES = 12

        @staticmethod
        def ahead(ranges, ctl, said, put=0, over=0, blocks=16):
            log.append(("pf", [(int(a), int(n)) for a, n in ranges.tolist()]))
            assert int(ctl[0]) == 32 << 20 and (put, over) == (0, 0)

    @contextlib.contextmanager
    def ctx(stream):
        yield

    main, side = S("main"), S("side")
    monkeypatch.setattr(P, "_kernel", lambda: K)
    monkeypatch.setattr(P, "_cur", lambda d: main)
    monkeypatch.setattr(P, "_make_stream", lambda d: side)
    monkeypatch.setattr(P, "_stream_ctx", ctx)
    monkeypatch.setattr(P, "_l2_bytes", lambda d: 96 << 20)
    monkeypatch.setattr(P, "_capturing", lambda: False)
    monkeypatch.setattr(P, "_selftest", lambda k, st, d: log.append(("selftest",)))
    monkeypatch.setattr(P, "_selftest_ahead", lambda k, st, d: log.append(("selftest",)))
    monkeypatch.setattr(P, "_times", lambda k, st, d: "played")
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF_MIN_KIB", "1")
    h = types.SimpleNamespace(is_cuda=True, device=torch.device("cpu"))
    with caplog.at_level("INFO"):
        for layer in range(3):
            P.before_tail(3, layer, h)
            log.append(("tail", layer))
            P.after_window(3, layer, h)
    order = [e[0] for e in log if e[0] in ("pf", "tail")]
    assert order == (["pf", "tail", "pf", "tail", "tail"] if at_tail else ["tail", "pf", "tail", "pf", "tail"])
    assert not P._S.broken, P._S.why
    assert any("FORMHP-L2PF armed on cpu: 3 layers" in r.getMessage() for r in caplog.records)
    assert not any("FORMHP-L2PF OFF" in r.getMessage() for r in caplog.records)
    forks = [e[1] for e in log if e[0] == "pf"]
    assert len(forks) == 2 and log[-1] == ("wait", "main", "side")   # after windows 0 and 1; ONE join after the last
    budget, min_b = P.budget_bytes(torch.device("cpu")), 1 << 10
    for o, got in zip((1, 2), forks):
        tensors = views[o].l2pf_reading(views[o - 1]) if at_tail else [(n, p.data) for n, p in views[o].named_parameters()]
        want = P.plan_ranges(tensors, 96 << 20 if at_tail else budget, min_b, device=torch.device("cpu"), max_ranges=12 if at_tail else P.MAX_RANGES)
        assert got == want and 0 < len(got) <= 12
        # the first range is the first tensor of at least min_b bytes of the FIRST block of the span (what runs right after window o - 1); beside the wait: the way back of the window that waits
        first_big = (views[o - 1].span[-1][1].moe.up_proj if at_tail else next(p for _n, p in views[o].span[0][1].named_parameters() if p.numel() * p.element_size() >= min_b))
        assert got[0][0] == (first_big.data_ptr() + 15) & ~15
        # a budget smaller than the span's weights (the real model: 32 MiB of ~200 MiB a block) is cut inside them, in pass order
        small = P.plan_ranges(tensors, 20 << 10, min_b, device=torch.device("cpu"))
        assert sum(n for _a, n in small) == 20 << 10 and small[0][0] == got[0][0]
    # no range touches a routed-expert parameter of the host (they are empty there)
    assert all(p.numel() == 0 for v in views for n, p in v.mlp.moe.named_parameters() if n in M._TIER_FIELD)


class _Backend:
    """The runtime's hybrid backend as the block calls it: a mixer through ``forward`` (no module call)."""

    def forward(self, **kw):
        x = kw.get("mixed_qkv", kw.get("q"))
        return torch.zeros_like(x)


class _Mode:
    @staticmethod
    def is_idle():
        return False


def _pass(model, cfg, rows, window=None):
    """One pass of ``rows`` tokens through every block the way the pool path runs them (``MistralLarge5ForCausalLM.forward``)."""
    fb = types.SimpleNamespace(forward_mode=_Mode())
    streams = model.embed(torch.arange(rows) % cfg.vocab_size)
    for i in model.block_ids:
        blk = model.blocks[str(i)]
        if window is not None and blk.spec.ffn == FFN_MOE:
            blk.moe.forward = window                                  # the Form B window instead of the local experts
        streams = blk(streams, backend=_Backend(), forward_batch=fb)
    return streams


def test_pfdense_hooks_every_block_and_names_the_mixers_and_the_window(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFDENSE_EVERY", "1")
    cfg, model, _moe_blocks, _tiers, _views = _model()
    w = R.random_weights(R.small_params(), seed=11)
    M.load_checkpoint(model, w.items())
    out = []
    d = PD.PfDense(cuda=False, emit=out.append)
    monkeypatch.setattr(PD, "_PFDENSE", d)                            # the model's explicit spans find the instrument of the process
    assert d.install(model) == 7                                      # every block, not the 3 MoE views

    def window(shortcut, x, split=False):                             # the Form B window: an explicit span inside the moe child's forward
        tok = d.span_begin()
        y = torch.zeros_like(x)
        d.span_end(tok)
        return y

    with torch.no_grad():
        assert d.begin(2048) is True
        _pass(model, cfg, 6, window)
        line = d.end(2048)
    assert line.startswith("FORMHP-PFDENSE rows=2048 layers=7 ") and out == [line]
    f = {k: tuple(float(x) for x in v.split("/")) for k, v in (t.split("=") for t in line.split(" (")[0].split()[4:] if "=" in t and "/" in t)}
    assert {"layer.mixer_gdp", "layer.mixer_attn", "layer.moe", "layer.mlp", "moe.window", "layer.other", "other_ex_moe"} <= set(f)
    # the window ran inside the hooked ``moe`` child: it is that child's time and is NOT taken off ``other`` a second time
    assert f["moe.window"][1] <= f["layer.moe"][1] + 0.05
    assert abs(f["other_ex_moe"][1] - f["layer.other"][1]) < 0.05
    assert "moe.window@child" not in line
    # an unsampled pass costs the spans one flag check and records nothing
    with torch.no_grad():
        _pass(model, cfg, 6, window)
    assert d._rec == [] and d.end() is None


def test_pfdense_keeps_taking_a_window_that_is_a_method_of_the_layer_off_other(monkeypatch):
    """The Qwen form (no ``mlp`` module forward on the Form B host: the window is a method call inside the decoder layer) is unchanged:
    ``other_ex_moe = other - moe.window``."""
    import time

    monkeypatch.setenv("FLLIPER_FORMHP_PFDENSE_EVERY", "1")
    d = PD.PfDense(cuda=False, emit=lambda _l: None)

    class Layer(nn.Module):
        def forward(self, x):
            tok = d.span_begin()
            time.sleep(0.004)
            d.span_end(tok)
            time.sleep(0.002)
            return x

    inner = types.SimpleNamespace(layers=nn.ModuleList([Layer(), Layer()]))
    assert d.install(inner) == 2 and d.begin(4096)
    for l in inner.layers:
        l(torch.zeros(1))
    line = d.end(4096)
    f = {k: tuple(float(x) for x in v.split("/")) for k, v in (t.split("=") for t in line.split(" (")[0].split()[4:] if "=" in t and "/" in t)}
    assert f["moe.window"][1] >= 7.5 and f["layer.other"][1] >= 11.5
    assert abs(f["other_ex_moe"][1] - (f["layer.other"][1] - f["moe.window"][1])) < 0.2
