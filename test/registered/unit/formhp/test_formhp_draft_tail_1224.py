"""nemochonk-422b-1224: MistralLarge5MTP.forward sends an extend's rows through the pass pool (formhp_pfpool.tail_scope), its logits outside, and nothing else through it."""
import contextlib
import types

import pytest
import torch

from flliper.srt import formhp_pfpool as pp
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.models import mistral_large_5 as M
from flliper.srt.speculative import formhp_mtp_ring as R


def _run(monkeypatch, mode, ring=True):
    where, seen = {"in": False}, []

    @contextlib.contextmanager
    def tail(rows):
        seen.append(("tail", int(rows)))
        where["in"] = True
        try:
            yield True
        finally:
            where["in"] = False

    monkeypatch.setattr(pp, "tail_scope", tail)
    monkeypatch.setattr(R, "active", lambda: object() if ring else None)
    monkeypatch.setattr(M, "ring_mix", lambda mixer, x, pos, fb, mod: x * 2)
    from flliper.srt.model_executor import forward_context as fc

    monkeypatch.setattr(fc, "get_attn_backend", lambda: types.SimpleNamespace(forward=lambda q, **k: q * 2))
    head = types.SimpleNamespace(mixer=None, fuse=lambda e, h: (seen.append(("fuse", where["in"])), e + h)[1], layer=lambda x, mix: x + mix(x))
    me = types.SimpleNamespace(lm_head=object(), embed_tokens=torch.arange(12.0).reshape(6, 2), head=head, pool_state=True, config=types.SimpleNamespace(),
                               logits_processor=lambda ids, out, lm, fb: (seen.append(("logits", where["in"])), out.clone())[1])
    fb = types.SimpleNamespace(forward_mode=mode, spec_info=types.SimpleNamespace(hidden_states=torch.ones(3, 2)))
    return M.MistralLarge5MTP.forward(me, torch.tensor([1, 2, 5]), torch.arange(3), fb), seen


def test_an_extend_runs_in_the_pool_and_its_logits_do_not(monkeypatch):
    out, seen = _run(monkeypatch, ForwardMode.EXTEND)
    assert seen == [("tail", 3), ("fuse", True), ("logits", False)]
    assert torch.equal(out, 3 * (torch.arange(12.0).reshape(6, 2)[[1, 2, 5]] + 1))      # the arithmetic of the path before


@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.DRAFT_EXTEND_V2, ForwardMode.TARGET_VERIFY])
def test_a_decode_never_enters_it(monkeypatch, mode):
    out, seen = _run(monkeypatch, mode)
    assert seen == [("fuse", False), ("logits", False)]                                  # captured rounds: the graphs' own pools
    assert torch.equal(out, _run(monkeypatch, ForwardMode.EXTEND)[0])


def test_without_the_ring_the_path_is_the_old_one(monkeypatch):
    assert _run(monkeypatch, ForwardMode.EXTEND, ring=False)[1] == [("fuse", False), ("logits", False)]
