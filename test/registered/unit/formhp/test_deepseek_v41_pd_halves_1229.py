# SPDX-License-Identifier: Apache-2.0
"""A prompt's wide pieces on the home card with their streams in the pipeline's form (``deepseek_v41_stage.Fed``): scaled rows from the embeddings on, one launch a sublayer. The tests of the pieces themselves, once more: whole
prompts, what the blocks above get, the state behind it, conversations, clients that go, images. The launches are torch's here and the streams keep all their bits, so that everything is held to what it is held to in fp32;
the kernels and their rounding: test_deepseek_v41_streams_1228, test_deepseek_v41_stage_1228."""
import pytest
import torch
from test_deepseek_v41_ahead_1227 import text_of
from test_deepseek_v41_images_1228 import *  # noqa: F401,F403
from test_deepseek_v41_keep_1227 import chat, toy  # noqa: F401
from test_deepseek_v41_pd_1228 import (  # noqa: F401
    test_a_conversation_goes_on,
    test_a_defect_computes_no_answer,
    test_memory_that_is_refused_behind_a_piece_leaves_the_state_as_it_was,
    test_one_piece_is_the_whole_prompt,
    test_other_cards_compute_what_they_hold,
    test_the_blocks_above_fail_and_the_pass_is_run_again,
    test_the_client_goes_while_the_middle_is_ahead,
    test_the_middle_and_the_end,
    test_the_rows_the_upper_blocks_get,
    test_the_state_is_the_other_ways,
    test_the_whole_prompt,
    test_what_a_piece_leaves,
    test_what_is_kept_of_a_prompt_is_what_the_other_way_keeps,
    wide,
)
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_pd as PD
from flliper.srt.models import deepseek_v41_stage as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")


class Launches:
    """``deepseek_v41_streams.Streams`` in torch, for streams of any width."""

    def __init__(self):
        self.reads = self.writes = 0

    fits = staticmethod(lambda n, d: n == 4)
    takes = staticmethod(lambda h: int(h.shape[1]) == 4)

    def read(self, h, scale, pre, fn, hc_scale, base, weight, c):
        self.reads += 1
        text = D.V41Text.__new__(D.V41Text)
        text.cfg, full = c, h.float() * scale[..., None]
        flat = full.flatten(1)
        own, post, comb = text.balance((flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + c.eps), hc_scale, base)
        return D.rms((pre[..., None] * full).sum(1), weight, c.eps).to(h.dtype), own, post, comb

    def write(self, h, scale, y, post, comb):
        self.writes += 1
        full = h.float() * scale[..., None]
        scale.copy_(G.narrow(post[..., None] * y.float()[:, None] + torch.einsum("tij,tid->tjd", comb, full), h))


@pytest.fixture(autouse=True)
def halves(monkeypatch):
    monkeypatch.delenv(PD.ENV_HALVES, raising=False)
    x = Launches()
    monkeypatch.setattr(G, "HALF", torch.float32), monkeypatch.setattr(G, "streams", lambda device: x)
    return x


def test_every_sublayer_of_a_piece_goes_through_the_launches(wide, halves, monkeypatch):  # noqa: F811
    """Two reads and two writes a block and range; with the switch at 0 none, and the pieces' answer is the same."""
    kinds, real = [], PD.Middle._kind
    monkeypatch.setattr(D, "HALF_ROWS", 1 << 30)                 # (the passes' own: test_deepseek_v41_pass_halves_1229)
    monkeypatch.setattr(PD.Middle, "_kind", lambda self: kinds.append(real(self)) or kinds[-1])
    x, ids, said = wide(48), text_of(100, 3), []
    x.learn(ids, 12)
    said.append(x.ask(ids, 12)[1])
    ranges = sum(len(PD.ranges_of(x.text.cfg, n, x.text.owed(max(x.text.cfg.kv_sources)) if a + n == 100 else 0)) - 1 for a, n, w in x.theirs if w)
    assert kinds and set(kinds) == {G.Fed} and halves.reads == halves.writes == 2 * max(x.text.cfg.kv_sources) * ranges
    monkeypatch.setenv(PD.ENV_HALVES, "0")
    kinds.clear()
    n = halves.reads
    y = wide(48)
    y.learn(ids, 12)
    said.append(y.ask(ids, 12)[1])
    assert set(kinds) == {PD.Piece} and halves.reads == n and said[0] == said[1]


def test_each_kind_has_its_own_bytes(wide, halves, monkeypatch):  # noqa: F811
    """What a token takes is learned for the kind of streams it was seen with."""
    m = wide(48).middle
    assert m.token_bytes == PD.HALF_TOKEN_BYTES
    m.token_bytes = 70 << 10
    monkeypatch.setenv(PD.ENV_HALVES, "0")
    assert m.token_bytes == PD.TOKEN_BYTES
    monkeypatch.delenv(PD.ENV_HALVES)
    assert m.token_bytes == 70 << 10
    monkeypatch.setattr(G, "streams", lambda device: None)       # (a card without the launches, or whose launches are wrong)
    assert m.token_bytes == PD.TOKEN_BYTES and m._kind() is PD.Piece


def test_a_piece_is_of_one_kind(wide, monkeypatch):  # noqa: F811
    """The switch falls between the look for a piece's width and the piece: it is computed as it was booked, and the next one is the other kind."""
    m = wide(48).middle
    assert m.next_piece(0, 100) > 0 and m._kind() is G.Fed
    monkeypatch.setenv(PD.ENV_HALVES, "0")
    assert m._kind() is G.Fed and m.token_bytes == PD.HALF_TOKEN_BYTES
    m.next_piece(0, 100)
    assert m._kind() is PD.Piece and m.token_bytes == PD.TOKEN_BYTES


def test_a_narrow_piece_does_not_teach_too_little(wide, monkeypatch):  # noqa: F811
    m = wide(48).middle
    c, m.card = m.cfg, "cuda:0"
    monkeypatch.setattr(m, "_rooms", lambda: 0), monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda card: 1000)
    for _ in range(12):
        m._learn_peak(0, 100)
    assert m.token_bytes == c.hidden * (c.hc * 2 + 6)


def test_the_streams_at_a_prompt_s_beginning(monkeypatch):
    """In fp16 as they are made: every stream is the embedding, to half a step of fp16 of the row's largest value."""
    monkeypatch.setattr(G, "HALF", torch.float16)
    x = torch.randn((37, 64), generator=torch.Generator().manual_seed(1)).to(torch.bfloat16) * 300
    h, scale = G.spread_out(x, 4, 8)
    assert h.dtype == torch.float16 and h.shape == (37, 4, 64) and scale.shape == (37, 4)
    assert float(((h.float() * scale[..., None]) - x.float()[:, None]).abs().max() / x.float().abs().max()) < 2 ** -11
