# SPDX-License-Identifier: Apache-2.0
"""The room a stage of DeepSeek-V4.1 gets for its work (``deepseek_v41_stage.Stage.bytes``, ``formhp_pd_tools.CardTools.sizes``) holds what its code takes, for every piece of a prompt: the code at the checkpoint's own sizes
without a card, through a copy of torch's allocator (``pd_books_1228``).

Two failures on the cards are found again here: a rehearsal without room for its sample, and a last piece whose last range was twice as wide as any other."""
from typing import NamedTuple

import pd_books_1228 as B
import pytest
import torch

from flliper.srt import formhp_pd_tools as TOOLS
from flliper.srt.formhp_pd_plan import Segment
from flliper.srt.models import deepseek_v41_pd as PD

MIB, END = B.MIB, 2549


class Packet(NamedTuple):
    piece: int
    segment: int
    first: int
    n: int
    tail: int


def taken(monkeypatch, blocks, pieces, first=0, v100=False, rehearsal=False, small=True):
    """(the list of what comes and goes, what the books are told: work with the joint kernel's buffers, the place of a piece) of a stage through ``pieces`` = [(tokens, how many of them end the prompt)]."""
    with monkeypatch.context() as m, B.card(m, v100, small) as c:
        stage, widest, whole, seg = c.stage, max(n for n, _t in pieces), first + sum(n for n, _t in pieces), Segment(1, blocks[0], blocks[-1] + 1)
        told = stage.bytes(blocks, widest, whole)
        room = {k: torch.empty(told[k], dtype=torch.uint8, device=B.CARD) for k in ("weights", "tables")}
        (supply, kernel), trace, at = B.supply(), B.Trace(), first
        trace.theirs(*room.values())
        with trace:
            stage.open(blocks, B.CARD, room, whole)
            kernel.open()
        for k, (n, tail) in enumerate(pieces, int(first > 0)):
            B.card.lanes = n * B.CFG.top_k // B.EXPERTS
            parts = {} if rehearsal else stage.sample(seg, n, B.CARD)
            trace.theirs(*parts.values())
            with trace:
                parts = stage.sample(seg, n, B.CARD) if rehearsal else parts
                supply.begin(blocks)
                on, home = stage.run(seg, Packet(k, 1, at, n, tail), parts, supply)
                supply.end()
                assert set(home) >= {f"window.{l}" for l in blocks} and on["h"].shape == (n, 4, 5120)
                del on, home, parts
            at += n
        stage.close(), kernel.close()
        return trace.log, told["work"] + int(kernel.bytes), told["link"]


def room_for(work):
    """The region ``CardTools.sizes`` makes of it, but for what small segments may take: torch gets it in one piece."""
    return work + work * TOOLS.SPLIT // 100 + TOOLS.SLACK - 64 * MIB


@pytest.mark.parametrize("blocks, first, v100, small", [((3,), 0, True, True), ((3,), 0, True, False), ((8,), 300000, False, True)])
def test_every_piece_of_a_prompt_has_room(monkeypatch, blocks, first, v100, small):
    """A block that reads, with the streams in fp16 and through fp32, and one that searches; the last piece, with the prompt's end, finds the memory as the ones before have left it."""
    log, work, _link = taken(monkeypatch, blocks, [(8192, 0), (8194, END)], first, v100, small=small)
    assert B.live(log)[0] <= work < 1.1 * B.live(log)[0]     # (the reserve is the allocator's alone)
    B.segments(log, room_for(work), primed=True)


def test_streams_in_fp16_are_booked_as_such(monkeypatch):
    """Two dozen MiB less than through fp32, at ranges of any width: the attention takes nearly as much as the copy of a range did."""
    booked = {}
    for n, small in ((512, True), (2048, True), (4096, True), (4096, False)):
        log, booked[n, small], _link = taken(monkeypatch, (3,), [(n, 0)], small=small)
        assert B.live(log)[0] <= booked[n, small]
    assert 20 * MIB <= booked[4096, False] - booked[4096, True] <= 40 * MIB


def test_an_end_in_one_range_has_none(monkeypatch):
    """The prompt's last 2549 rows as one range, as the host's own pieces have them: 3 800 rows instead of 1 900, 300 MiB for their streams in fp32."""
    edges = PD.edges
    monkeypatch.setattr(PD, "edges", lambda n, group, most, _tail=0: edges(n, group, most, END if n == 13462 else 0))
    log, work, _link = taken(monkeypatch, (3,), [(13460, 0), (13462, END)], small=False)
    with pytest.raises(B.Full, match="300 MiB asked"):       # (word for word what the card said, but for 2 MiB)
        B.segments(log, room_for(work))
    with pytest.raises(B.Full):                              # (nor has torch room for it where it gets all its memory in one piece)
        B.segments(log, room_for(work), primed=True)


def test_a_rehearsal_makes_its_sample_in_the_room(monkeypatch):
    log, work, link = taken(monkeypatch, (4,), [(2048, 0)], rehearsal=True, small=False)
    assert B.live(log)[0] <= work + link
    B.segments(log, room_for(work + link), primed=True)
    with pytest.raises(B.Full):
        B.segments(log, work)


def test_the_text_of_the_router_s_question_fits_its_post(monkeypatch):
    """What deepseek_v41_choice.states has on the host card at once, by the ways a server goes (98 MiB for 256 tokens; the torch forms, which nobody is served by, would take 297), against what the start books for it."""
    import sys
    import types

    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_choice as C

    words = types.ModuleType("tokenizers")
    words.Tokenizer = types.SimpleNamespace(from_file=lambda path: types.SimpleNamespace(encode=lambda text: types.SimpleNamespace(ids=list(range(5000)))))          # (a text longer than the question takes)
    with monkeypatch.context() as m, B.card(m):
        m.setitem(sys.modules, "tokenizers", words)
        plain = {n: torch.empty(v["shape"], dtype=v["dtype"], device=B.CARD) for n, v in B.names().items()}
        plain["norm.weight"] = torch.empty(5120, dtype=torch.float32, device=B.CARD)
        lin = lambda name, x: torch.empty((*x.shape[:-1], int(plain[name + ".svh"].shape[0])), dtype=torch.float16, device=x.device)  # noqa: E731
        get = lambda name: plain[name] if plain[name].dtype == torch.float32 else plain[name].float()  # noqa: E731
        text = D.V41Text(B.CFG, lin, get, None, B.CARD)
        text.raw, text.pictured = plain.__getitem__, lambda ids: None
        trace = B.Trace()
        trace.theirs(*plain.values())
        with trace:
            got = C.states(text, lambda ids: torch.empty((len(ids), 5120), dtype=torch.bfloat16, device=B.CARD), "a model")
        assert len(got) == 40 and all(tuple(v.shape) == (24, 5120) for v in got.values())
    most, booked = B.live(trace.log)[0], C.price_mib(B.CFG) * MIB
    assert 80 * MIB < most <= booked < 3 * most, (most // MIB, booked // MIB)
