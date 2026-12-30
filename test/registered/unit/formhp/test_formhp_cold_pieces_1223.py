"""nemochonk-422b-1222: the cold stream lands a layer's experts in pieces of a fixed size, whatever the prompt touches."""
import types

import pytest
import torch

from flliper.srt.layers.moe import formhp_cold_stream as CS

ROWS, W, T, K = list(range(100, 243)), 32, 50, 4       # 143 cold experts: nacht7's layer


@pytest.fixture
def cs(monkeypatch):
    c = object.__new__(CS.ColdStream) if hasattr(CS, "ColdStream") else None
    if c is None:
        cls = next(v for v in vars(CS).values() if isinstance(v, type) and hasattr(v, "_form_pieces"))
        c = object.__new__(cls)
    c.device, c.cuda, c.stats, c.sub_chunk_rows = torch.device("cpu"), False, {}, 16
    c._to_device = lambda t: t
    c.sizes, c.fail_at = [], None

    def grouped(layer, waves, w, cur):
        if c.fail_at is not None and len(c.sizes) == c.fail_at:
            return None
        c.sizes.append(sum(len(x) for x in waves))
        return torch.tensor([r for x in waves for r in x], dtype=torch.float32)

    def tier(mb, h, slot, weights):
        v = torch.where(slot >= 0, mb[slot.clamp(min=0).long()], torch.zeros(()))
        return (v * weights).sum(1, keepdim=True) * h

    c._form_grouped, c.tier_fn = grouped, tier
    c.spans, c._form_book = CS._Spans(False), lambda *a: None                  # (what the wave clock books per piece is not looked at here)
    codec = types.SimpleNamespace(fields=("gu", "down"), shapes={"gu": ((4150272,), torch.uint8), "down": ((4147200,), torch.uint8)})
    c.form_codec_fn = lambda layer: codec
    return c


def _in():
    g = torch.Generator().manual_seed(3)
    pos = torch.randint(-1, len(ROWS), (T, K), generator=g)
    h, w = torch.randint(1, 5, (T, 2), generator=g).float(), torch.randint(1, 5, (T, K), generator=g).float()
    val = torch.where(pos >= 0, torch.tensor(ROWS, dtype=torch.float32)[pos.clamp(min=0)], torch.zeros(()))
    return pos, h, w, (val * w).sum(1, keepdim=True) * h


def test_a_layer_goes_in_pieces_and_the_sum_is_the_layers(cs):
    pos, h, w, want = _in()
    out = torch.zeros(T, 2)
    assert cs._form_piece_waves(0, W) == 2 and cs._form_pieces(0, ROWS, W, pos, h, w, out, None) == 143
    assert cs.sizes == [64, 64, 15] and torch.equal(out, want)


def test_a_refused_record_leaves_exactly_the_rest(cs):
    pos, h, w, want = _in()
    out, cs.fail_at = torch.zeros(T, 2), 1
    got = cs._form_pieces(0, ROWS, W, pos, h, w, out, None)
    assert got == 64
    rows_b, pos_b, sg, sd = cs._form_rest(0, ROWS, list(range(got)), list(range(got, 143)), W, pos, h, w, out, None, None, None, ran=True)
    assert rows_b == ROWS[64:]
    v = torch.where(pos_b >= 0, torch.tensor(rows_b, dtype=torch.float32)[pos_b.clamp(min=0).long()], torch.zeros(()))
    assert torch.equal(out + (v * w).sum(1, keepdim=True) * h, want)
