# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-DRAFTCLOCK, 42534e25c3): the REAL DFlash2 draft -- its layers, MLPs, convolutions, norms and its candidate head, built by their own constructors -- runs forward with the
clock on, with a clock that fails, and without one: the same numbers each time, every place stamped once and in the order the card passes them. Stood in for: what needs a card (attention, the RoPE
kernel, the activation kernel, the radix top-k)."""
from __future__ import annotations

import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "models"))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_dflash_draft_weight_names_stage2 as S  # noqa: E402  -- builds the real model on the CPU
from flliper.srt import formhp_tailclock as tc  # noqa: E402
from flliper.srt.models import dflash as m  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


class _Attn(torch.nn.Module):
    def __init__(self, layer_id):
        super().__init__()
        self.layer_id = layer_id

    def forward(self, q, k, v, forward_batch):
        return q.reshape(q.shape[0], -1)


class _Fn(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *a):
        return self.fn(*a)


@pytest.fixture
def draft():
    case = S._LoaderCase()
    case.setUp()
    try:
        with case._build(0, 1) as model:
            model.load_weights(list(S._checkpoint().items()))
            for i, layer in enumerate(model.layers):
                assert layer.self_attn.attn.layer_id == i
                layer.self_attn.attn = _Attn(i)
                layer.self_attn.rotary_emb = _Fn(lambda positions, q, k: (q, k))
                layer.mlp.act_fn = _Fn(lambda x: torch.nn.functional.silu(x.chunk(2, -1)[0]) * x.chunk(2, -1)[1])
            yield model
    finally:
        case.tearDown()


def _forward(model):
    g = torch.Generator().manual_seed(3)
    x = torch.randn(8, S.HIDDEN, generator=g, dtype=next(model.parameters()).dtype)
    out = model(None, torch.arange(8), None, input_embeds=x).hidden_states
    model.lm_head = types.SimpleNamespace(weight=torch.randn(S.VOCAB, S.HIDDEN, generator=g, dtype=x.dtype), org_vocab_size=S.VOCAB, tp_size=1)
    return out, model.compute_candidates(out)


def test_the_real_draft_runs_with_the_clock_and_stamps_every_place_in_order(draft, monkeypatch):
    monkeypatch.setattr(m, "_radix_topk", lambda logits, k: tuple(torch.topk(logits, k, dim=-1)))
    monkeypatch.setattr(tc, "_CLOCK", None)
    plain, (ids, vals) = _forward(draft)
    seen = []
    monkeypatch.setattr(tc, "_CLOCK", tc.TailClock("cpu", stamp_fn=lambda slot: None, emit=lambda line: None, draft_fn=seen.append))
    timed, (ids2, vals2) = _forward(draft)
    assert torch.equal(plain, timed) and torch.equal(ids, ids2) and torch.equal(vals, vals2)
    names = [tc.DRAFT[i] for i in seen]
    fine = [n for n in tc.DRAFT if n.startswith("l1_")]
    layers = len(draft.layers)
    assert layers >= tc.FINE_LAYER + 1 and draft.layers[0].attention_conv is not None
    assert names == ["map", "l0", *fine, "l1", *[f"l{i}" for i in range(2, layers) if f"l{i}" in tc.DRAFT], "norm", "head", "topk"], names


def test_a_clock_that_fails_breaks_nothing(draft, monkeypatch):
    monkeypatch.setattr(m, "_radix_topk", lambda logits, k: tuple(torch.topk(logits, k, dim=-1)))
    monkeypatch.setattr(tc, "_CLOCK", None)
    plain, _ = _forward(draft)

    def broken(slot):
        raise RuntimeError("no stream")

    monkeypatch.setattr(tc, "_CLOCK", tc.TailClock("cpu", stamp_fn=lambda slot: None, emit=lambda line: None, draft_fn=broken))
    assert torch.equal(plain, _forward(draft)[0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
