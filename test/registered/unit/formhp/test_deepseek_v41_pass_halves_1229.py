# SPDX-License-Identifier: Apache-2.0
"""A prompt's ordinary passes with their streams in fp16 through the lower blocks (``V41Text._lower``), alone and as ranges of a wavefront. As in test_deepseek_v41_pd_halves_1229 the launches are torch's and the streams keep all
their bits: a pass is held to the one with its streams in fp32, and conversations, askers that leave and passes that fail to what they are held to there."""
import types

import pytest
import torch
from test_deepseek_v41_keep_1227 import (  # noqa: F401
    chat,
    test_a_beginning_that_breaks_off,
    test_a_pass_that_fails_has_computed_nothing,
    test_a_place_in_the_middle_of_a_group,
    test_the_asker_leaves_in_the_middle_of_a_prompt,
    test_the_thinking_falls_out_of_the_next_prompt,
    test_through_the_runtime_s_own_admission,
    test_two_conversations_in_turn,
    test_with_tools_the_whole_answer_stays,
    text_of,
    toy,
)
from test_deepseek_v41_pd_halves_1229 import Launches
from test_deepseek_v41_step_1227 import VOCAB, first_of_equals, model, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_pd as PD
from flliper.srt.models import deepseek_v41_stage as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def halves(monkeypatch):
    monkeypatch.delenv(PD.ENV_HALVES, raising=False)
    x = Launches()
    monkeypatch.setattr(G, "HALF", torch.float32), monkeypatch.setattr(G, "streams", lambda device: x), monkeypatch.setattr(D, "HALF_ROWS", 8)
    return x


@pytest.mark.parametrize("cuts", [None, (0, 40, 100), (0, 32, 64, 100)])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("image", [False, True])
def test_a_pass_is_the_pass(cuts, tail, image, halves, monkeypatch):
    """Three passes of a prompt, the middle one as ranges, then single tokens: what comes out and what stays behind are those of the streams in fp32."""
    monkeypatch.setattr(D, "MIN_ROWS", 2)
    m, emb = model()
    ids = torch.randint(0, VOCAB, (160,), generator=torch.Generator().manual_seed(9))
    if image:
        monkeypatch.setattr(m, "pictured", lambda some: (some % 3 == 0) if len(some) > 1 else None)
        plain = m.bias                                           # (the small model has no bias of its own for them)
        monkeypatch.setattr(m, "bias", lambda l, image: plain(l, None) if image is None else plain(l, None) + 0.3 * image[:, None] * torch.arange(m.cfg.experts, device=image.device))
    ref, st, lower = D.V41State.new(m.cfg), D.V41State.new(m.cfg), max(m.cfg.kv_sources)
    m.wave = lambda T: types.SimpleNamespace(bounds=cuts, run=lambda *fs: [f() for f in fs]) if T == 100 and cuts else None
    for a, e in ((0, 30), (30, 130), (130, 160)):
        after = 160 - e if tail else None
        monkeypatch.setenv(PD.ENV_HALVES, "0")
        n = halves.reads
        want = m.rows(ids[a:e], ref, emb[ids[a:e]], after=after)
        assert halves.reads == n
        monkeypatch.delenv(PD.ENV_HALVES)
        got = m.rows(ids[a:e], st, emb[ids[a:e]], after=after)
        assert halves.reads - n == 2 * lower * (len(cuts) - 1 if cuts and e - a == 100 else 1) and halves.writes == halves.reads
        assert st.pos == ref.pos == e and got.shape == want.shape and float((want[-1] - got[-1]).norm()) <= 1e-2 * float(want[-1].norm())        # (zeros where a later pass has every row that counts)
    for s in m.cfg.kv_sources:
        n = 160 // m.cfg.ratios[s]
        assert float((st.keys[s][:n].float() - ref.keys[s][:n].float()).abs().mean()) <= 1e-2 * float(ref.keys[s][:n].float().abs().mean())
    n = halves.reads
    for i in range(10):
        want, got = (m.rows(ids[i:i + 1], s, emb[ids[i:i + 1]]) for s in (ref, st))
        assert float((want - got).norm() / want.norm()) < 2e-2, i
    assert halves.reads == n                                     # (a round's tokens go the way they went)


def test_who_goes_on_in_fp32(halves, monkeypatch):
    """A handful of tokens, a tool that listens at the blocks, a drafter that reads a lower one, a card without the launches."""
    m, _emb = model()
    assert m.halved(8) is halves and m.halved(7) is None
    with monkeypatch.context() as mp:
        mp.setattr(m, "tap", lambda *a: None)
        assert m.halved(8) is None
    with monkeypatch.context() as mp:
        mp.setattr(m, "taps", (0,))
        assert m.halved(8) is None
        mp.setattr(m, "taps", (max(m.cfg.kv_sources),))
        assert m.halved(8) is halves
    monkeypatch.setattr(G, "streams", lambda device: None)
    assert m.halved(8) is None


def test_a_pass_that_fails_holds_no_rows(chat, monkeypatch):  # noqa: F811
    """What it asked for of the Engram tables is nobody's (test_deepseek_v41_engram_1227: what that lets go of)."""
    text, asked = chat().text, []
    monkeypatch.setattr(text, "wave", lambda T: types.SimpleNamespace(bounds=(0, T // 2, T), run=lambda *fs: [f() for f in fs]))
    monkeypatch.setattr(text.engram, "forget", asked.append)
    ids = torch.tensor(text_of(60, 2))
    text.rows(ids, D.V41State.new(text.cfg), torch.zeros((60, text.cfg.hidden)))
    assert not asked
    monkeypatch.setattr(text, "_lower", lambda *a: (_ for _ in ()).throw(RuntimeError("no more")))
    with pytest.raises(RuntimeError, match="no more"):
        text.rows(ids, D.V41State.new(text.cfg), torch.zeros((60, text.cfg.hidden)))
    assert len(asked) == 1 and len(asked[0]) == 2
